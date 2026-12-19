"""A Muse Glimmer 1.5 INT4 pack (the QAT fractional_q4 release, exact) straight from the checkpoint, for
tools/convert/convert.py, with its DFlash 2 assistant (also packed INT4) as `dflash.*` tensors.

The release stores every quantized module as `<name>.weight_packed` (U8 [N, K/2]), `<name>.weight_scale` and
`<name>.weight_offset` (both F16 [N, K/256], the offset a fractional zero point); a value is
`(code + offset) * scale` in FP32, then BF16, per 256-value group, and q_proj / k_proj rows (scales and offsets
alike) are already in the Hugging Face half-split (rotate_half) order the dense stack's attention reads.  The
converter moves the groups into FRACQ4 blocks (type 47: per group, 132 bytes = FP16 scale, FP16 offset, 128 code
bytes, byte i holding column 2i in its low nibble and 2i+1 in its high) without requantizing, so the pack's
weights dequantize bit for bit to the trained values.

  gguf                every language-model tensor in the GGUF names, order and forms the engine reads:
                        token_embd.weight BF16 (the INT4 embedding dequantized once, streamed), output.weight
                        FRACQ4, output_norm.weight F32 (no "+1")
                        per layer: the four norms F32 with the "+1" folded in (input, post-attention block output,
                        pre-feedforward, post-feedforward block output), attn_q_norm F32 [qk_scale_factor / sqrt(2),
                        0 ...] and attn_k_norm F32 [1.0 ..., 0 ...] (both 256 wide; the release has no q / k norms),
                        attn_q FRACQ4 per head [query 128, zero 128, gate 128, zero 128], attn_k / attn_v with each
                        head's 128 source rows followed by 128 zero rows, and attn_output FRACQ4 with each source group
                        split into two 256-value head groups (the original 128 codes in the first half, zero code bytes
                        in the padded half).  FFN projections remain as stored; metadata uses key_length 256,
                        original_head_dim 128 and rope.dimension_count 128
  dflash.*            with --drafter, the assistant: fc.weight split into one FRACQ4 [H][H] block per target layer,
                        the norms F32 (no "+1"), the projections FRACQ4 as stored, the convolutions' base kernels F32
                        and their kernel projections Q8_0, the selector BF16
  tokenizer/*, meta   the tokenizer (the o200k split, as inkling2), the model metadata and the pack's meta

The vision tower is not part of the pack (the contract is the text model and its drafter).  Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_inkling2 as I2
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "museglimmer"
TEXT_TYPE = "muse_glimmer_text"
DRAFTER_ARCH = "DFlash2DraftModel"

TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "BF16": 30, "FRACQ4": 47}

# what the release fixes; a config that differs is refused rather than converted to something else
HEAD_DIM = 128
PADDED_HEAD_DIM = 2 * HEAD_DIM  # the dense stack's 256-wide padded attention geometry
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
QK_SCALE = 3.87
OUTPUT_MULTIPLIER = 0.19611613513818404
LOGIT_SOFTCAP = 20.0
SLIDING_WINDOW = 2048
ROPE_THETA = 500000.0

GROUP = 256                 # FRACQ4 values per block
BLOCK = 132                 # bytes per block: FP16 scale, FP16 offset, 128 code bytes
ROW_BYTES = 1 << 22         # a pack job writes about this many bytes
VISION_PREFIX = "model.vision_"
LICENSE = {"apache-2.0": "Apache License 2.0"}


# ------------------------------------------------------------------ the format
def fracq4_blocks(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> bytes:
    """FRACQ4 source rows -> their block bytes: `packed` [rows, K/2] U8 and `scale` / `offset` [rows, K/256]
    (any two-byte dtype; their bytes are preserved exactly) -> [rows, K/256, 132]: per group the FP16 scale, the
    FP16 offset, then 128 code bytes (byte i: column 2i in its low nibble, 2i+1 in its high)."""
    rows, half = packed.shape
    g = half // 128
    s = np.ascontiguousarray(scale).view(np.uint8).reshape(rows, g, 2)
    o = np.ascontiguousarray(offset).view(np.uint8).reshape(rows, g, 2)
    p = np.ascontiguousarray(packed).reshape(rows, g, 128)
    blk = np.empty((rows, g, BLOCK), np.uint8)
    blk[:, :, :2], blk[:, :, 2:4], blk[:, :, 4:] = s, o, p
    return blk.tobytes()


def fracq4_values(blocks: np.ndarray) -> np.ndarray:
    """FRACQ4 block bytes (last axis 132) -> their float32 values `(code + offset) * scale`, the low nibble the even
    column; a [rows, groups, 132] array gives [rows, groups, 256]."""
    b = np.ascontiguousarray(np.asarray(blocks, np.uint8))
    shape = b.shape[:-1]
    b = b.reshape(-1, BLOCK)
    s = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float32)
    o = np.ascontiguousarray(b[:, 2:4]).view("<f2").astype(np.float32)
    q = b[:, 4:]
    codes = np.empty((b.shape[0], GROUP), np.float32)
    codes[:, 0::2] = q & 15
    codes[:, 1::2] = q >> 4
    return ((codes + o) * s).reshape(shape + (GROUP,))


def dequant_fracq4(packed: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """FRACQ4 source rows -> their values `(code + offset) * scale` in float32 [rows, K] (the release's dequantization
    before it is rounded to BF16)."""
    rows, half = packed.shape
    K = half * 2
    g = K // GROUP
    codes = np.empty((rows, K), np.uint8)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    s = np.ascontiguousarray(scale, np.float32)
    o = np.ascontiguousarray(offset, np.float32)
    return ((codes.reshape(rows, g, GROUP).astype(np.float32) + o[:, :, None]) * s[:, :, None]).reshape(rows, K)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 values -> BF16 bits (little-endian u16), to nearest with ties to even, as torch's `.to(torch.bfloat16)`."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")


# ------------------------------------------------------------------ the pack jobs (run in worker processes)
def _pack_job(src, r0, nrows, c0, c1, g0, g1) -> np.ndarray:
    """`src`'s rows [r0, r0 + nrows), packed byte columns [c0, c1) and groups [g0, g1), as FRACQ4 blocks."""
    path, p_off, s_off, o_off, rows, half, g = src
    pm = np.memmap(path, np.uint8, "r", offset=p_off, shape=(rows, half))
    sm = np.memmap(path, np.uint8, "r", offset=s_off, shape=(rows, g * 2))
    om = np.memmap(path, np.uint8, "r", offset=o_off, shape=(rows, g * 2))
    ng = g1 - g0
    p = np.ascontiguousarray(pm[r0:r0 + nrows, c0:c1]).reshape(nrows, ng, 128)
    s = np.ascontiguousarray(sm[r0:r0 + nrows, g0 * 2:g1 * 2]).reshape(nrows, ng, 2)
    o = np.ascontiguousarray(om[r0:r0 + nrows, g0 * 2:g1 * 2]).reshape(nrows, ng, 2)
    blk = np.empty((nrows, ng, BLOCK), np.uint8)
    blk[:, :, :2], blk[:, :, 2:4], blk[:, :, 4:] = s, o, p
    return blk


def zero_fracq4_blocks(rows: int, groups: int) -> np.ndarray:
    """All-zero FRACQ4 blocks: zero FP16 scale and offset bits, and zero code bytes."""
    return np.zeros((rows, groups, BLOCK), dtype=np.uint8)


def _q_padded_job(qsrc, gsrc, h0: int, h1: int, hd: int) -> np.ndarray:
    """Q/gate rows as [query, zero, gate, zero] per head, preserving source blocks."""
    groups = qsrc[6]
    out = zero_fracq4_blocks((h1 - h0) * 4 * hd, groups)
    for h in range(h0, h1):
        dst = (h - h0) * 4 * hd
        out[dst:dst + hd] = _pack_job(qsrc, hd * h, hd, 0, qsrc[5], 0, groups)
        out[dst + 2 * hd:dst + 3 * hd] = _pack_job(gsrc, hd * h, hd, 0, gsrc[5], 0, groups)
    return out


def _pad_rows_job(src, h0: int, h1: int, hd: int) -> np.ndarray:
    """Append an all-zero hd-row block after each source head's hd rows."""
    groups = src[6]
    out = zero_fracq4_blocks((h1 - h0) * 2 * hd, groups)
    for h in range(h0, h1):
        dst = (h - h0) * 2 * hd
        out[dst:dst + hd] = _pack_job(src, hd * h, hd, 0, src[5], 0, groups)
    return out


def _pad_o_job(src, r0: int, nrows: int) -> np.ndarray:
    """Split each two-head source group into two padded 256-value head groups."""
    source = _pack_job(src, r0, nrows, 0, src[5], 0, src[6])
    out = zero_fracq4_blocks(nrows, 2 * src[6])
    # Both new groups retain the source scale/offset.  The first 64 code bytes hold
    # 128 values; the second 64 stay zero for the padded input columns.
    out[:, 0::2, :4] = source[:, :, :4]
    out[:, 1::2, :4] = source[:, :, :4]
    out[:, 0::2, 4:68] = source[:, :, 4:68]
    out[:, 1::2, 4:68] = source[:, :, 68:132]
    return out


def _emb_job(src, r0, nrows):
    """`src`'s embedding rows dequantized once, weightlessly RMS-normed, then BF16 bits."""
    path, p_off, s_off, o_off, rows, half, g = src
    pm = np.memmap(path, np.uint8, "r", offset=p_off, shape=(rows, half))
    sm = np.memmap(path, "<f2", "r", offset=s_off, shape=(rows, g))
    om = np.memmap(path, "<f2", "r", offset=o_off, shape=(rows, g))
    x = dequant_fracq4(np.ascontiguousarray(pm[r0:r0 + nrows]), np.ascontiguousarray(sm[r0:r0 + nrows]),
                       np.ascontiguousarray(om[r0:r0 + nrows]))
    if not np.isfinite(x).all():
        return "a non-finite value"
    x = x * np.float32(1.0) / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(RMS_EPS))
    return f32_to_bf16_bits(x).tobytes()


def _q8_job(path, off, shape, r0, nrows):
    """BF16 rows [r0, r0 + nrows) as Q8_0."""
    mm = np.memmap(path, "<u2", "r", offset=off, shape=shape)
    x = S._bf16_to_f32(np.ascontiguousarray(mm[r0:r0 + nrows])).reshape(-1)
    return S.q8_0(x) if np.isfinite(x).all() else "a non-finite value"


def _job(args):
    op = args[0]
    if op == "frac":
        _, src, r0, nrows, c0, c1, g0, g1 = args
        return _pack_job(src, r0, nrows, c0, c1, g0, g1).tobytes()
    if op == "q":       # per head: query rows, zero rows, gate rows, zero rows
        _, qsrc, gsrc, h0, h1, hd = args
        return _q_padded_job(qsrc, gsrc, h0, h1, hd).tobytes()
    if op == "pad_rows":
        _, src, h0, h1, hd = args
        return _pad_rows_job(src, h0, h1, hd).tobytes()
    if op == "pad_o":
        _, src, r0, nrows = args
        return _pad_o_job(src, r0, nrows).tobytes()
    if op == "emb":
        _, src, r0, nrows = args
        return _emb_job(src, r0, nrows)
    _, path, off, shape, r0, nrows = args
    return _q8_job(path, off, shape, r0, nrows)


def _check_chunk(name, b):
    if isinstance(b, str):
        raise S.ConvertError(f"{name}: {b}")
    return b


def _rows_for(per_row: int) -> int:
    """How many rows a pack job takes to write about ROW_BYTES."""
    return max(1, ROW_BYTES // max(1, per_row))


# ------------------------------------------------------------------ the model
class Tensor:
    """One tensor of the pack's `gguf` section: its GGUF name, type, shape (ne order [K, rows]) and how it is made."""

    def __init__(self, name, type_name, ne):
        self.name, self.type_name, self.ne = name, type_name, [int(x) for x in ne]
        self.type_id = TYPE_ID[type_name]
        self.op = "const"           # frac | emb | q8 | f32 | bf16 | const
        self.src = ()               # the source tuple(s) the op reads
        self.cols = None            # frac: (packed byte range, group range) within the source row
        self.value = None           # const: its value
        self.plus1 = False          # f32: the "+1" of a Basalt norm weight
        self.file = None            # bf16: (path, offset, size) of the source bytes, copied as they are

    def expected_bytes(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        if self.type_name == "FRACQ4":
            return self.ne[1] * (self.ne[0] // GROUP) * BLOCK
        if self.type_name == "Q8_0":
            return n // 32 * 34
        return {"F32": 4, "BF16": 2}[self.type_name] * n


def _check_text_config(ck: C.Checkpoint) -> dict:
    """The text config's fixed points and widths; a config that is not this release is refused."""
    c, tc = ck.config, ck.text
    if c.get("model_type") != "muse_glimmer":
        raise S.ConvertError(f"config.json: model_type {c.get('model_type')!r}, expected muse_glimmer")
    if "text_config" not in c:
        raise S.ConvertError("config.json: no text_config")
    if tc.get("model_type") != TEXT_TYPE:
        raise S.ConvertError(f"config.json: text_config model_type {tc.get('model_type')!r}, expected {TEXT_TYPE}")

    def want(key, value):
        if tc.get(key) != value:
            raise S.ConvertError(f"config.json: text_config {key} is {tc.get(key)!r}, expected {value!r}")

    want("head_dim", HEAD_DIM)
    want("rms_norm_eps", RMS_EPS)
    want("post_norm_eps", POST_NORM_EPS)
    want("qk_scale_factor", QK_SCALE)
    want("output_multiplier", OUTPUT_MULTIPLIER)
    want("final_logit_softcapping", LOGIT_SOFTCAP)
    want("sliding_window", SLIDING_WINDOW)
    rope = tc.get("rope_parameters", {})
    if rope.get("rope_theta", tc.get("rope_theta")) != ROPE_THETA:
        raise S.ConvertError(f"config.json: rope_theta {rope.get('rope_theta')!r}, expected {ROPE_THETA!r}")
    q = c.get("quantization_config") or {}
    if q.get("quant_method") != "fractional_q4" or q.get("bits") != 4 or q.get("group_size") != GROUP:
        raise S.ConvertError(f"config.json: quantization_config is not fractional_q4 with bits 4 and group size "
                             f"{GROUP}: {q}")

    dims = {"hidden": int(tc["hidden_size"]), "ff": int(tc["intermediate_size"]),
            "layers": int(tc["num_hidden_layers"]), "n_head": int(tc["num_attention_heads"]),
            "n_kv": int(tc["num_key_value_heads"]), "vocab": int(tc["vocab_size"]),
            "context": int(tc["max_position_embeddings"]), "qk": float(tc["qk_scale_factor"])}
    for key in ("hidden", "ff"):
        if dims[key] % GROUP:
            raise S.ConvertError(f"config.json: {key} {dims[key]} is not a multiple of {GROUP}")
    if dims["n_head"] * HEAD_DIM % GROUP:
        raise S.ConvertError(f"config.json: num_attention_heads x head_dim {dims['n_head'] * HEAD_DIM} is not a "
                             f"multiple of {GROUP}")
    kinds = tc["layer_types"]
    if len(kinds) != dims["layers"]:
        raise S.ConvertError(f"config.json: layer_types has {len(kinds)} entries for {dims['layers']} layers")
    pattern = ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(dims["layers"])]
    if kinds != pattern:
        raise S.ConvertError("config.json: layer_types is not three sliding_attention layers then a full_attention, "
                             "repeating")
    lrt = tc.get("layer_rope_theta")
    if not lrt or len(lrt) != dims["layers"]:
        raise S.ConvertError("config.json: layer_rope_theta is missing")
    for i in range(dims["layers"]):
        want_lrt = 0 if kinds[i] == "full_attention" else ROPE_THETA
        if lrt[i] != want_lrt:
            raise S.ConvertError(f"config.json: layer_rope_theta {lrt[i]} for layer {i} ({kinds[i]}), expected "
                                 f"{want_lrt}")
    return dims


class Plan:
    """The pack's `gguf` tensors in the order the engine reads them, each with how it is made.  The checkpoint's
    config and tensors are validated here (headers only), so a checkpoint that would convert to something else is
    refused before a byte is written."""

    ARCH = ARCH

    def __init__(self, ck: C.Checkpoint):
        self.ck = ck
        self.dims = _check_text_config(ck)
        H, FF, L = self.dims["hidden"], self.dims["ff"], self.dims["layers"]
        n_head, n_kv, V = self.dims["n_head"], self.dims["n_kv"], self.dims["vocab"]
        q_rows, k_rows = n_head * HEAD_DIM, n_kv * HEAD_DIM
        q_out_rows = n_head * 2 * PADDED_HEAD_DIM
        kv_out_rows = n_kv * PADDED_HEAD_DIM
        o_out_cols = n_head * PADDED_HEAD_DIM
        self.tensors: dict[str, Tensor] = {}
        missing: list[str] = []

        def ent(name, dt, shape):
            """ck.t[name] with its dtype and shape checked, or the name recorded as missing."""
            if name not in ck.t:
                missing.append(name)
                return None
            _, _, d, sh, _ = ck.t[name]
            if d != dt or sh != list(shape):
                raise S.ConvertError(f"{name} is {d} {sh}, expected {dt} {list(shape)}")
            return ck.t[name]

        def frac_src(base, rows, cols):
            """`<base>.weight_{packed,scale,offset}` [rows, cols] as a job source tuple (all three checked), or None."""
            e = (ent(base + ".weight_packed", "U8", (rows, cols // 2)),
                 ent(base + ".weight_scale", "F16", (rows, cols // GROUP)),
                 ent(base + ".weight_offset", "F16", (rows, cols // GROUP)))
            if None in e:
                return None
            return (str(e[0][0]), e[0][1], e[1][1], e[2][1], rows, cols // 2, cols // GROUP)

        def add(name, type_name, ne, op, src=(), cols=None, value=None, plus1=False):
            t = Tensor(name, type_name, ne)
            t.op, t.src, t.cols, t.value, t.plus1 = op, src, cols, value, plus1
            self.tensors[name] = t

        P = "model.language_model."
        # the embedding: dequantized once to BF16, streamed
        src = frac_src(P + "embed_tokens", V, H)
        add("token_embd.weight", "BF16", (H, V), "emb" if src else "const", src=(src,) if src else ())
        # the head: FRACQ4 as stored
        src = frac_src("lm_head", V, H)
        add("output.weight", "FRACQ4", (H, V), "frac" if src else "const", src=(src,) if src else ())
        # the final norm: F32 as stored, no "+1"
        e = ent(P + "norm.weight", "BF16", (H,))
        add("output_norm.weight", "F32", (H,), "f32", src=(P + "norm.weight",) if e else ())

        q_norm = np.zeros(PADDED_HEAD_DIM, np.float32)
        q_norm[:HEAD_DIM] = np.float32(self.dims["qk"] / np.sqrt(2.0))
        k_norm = np.zeros(PADDED_HEAD_DIM, np.float32)
        k_norm[:HEAD_DIM] = 1.0
        for l in range(L):
            p = f"{P}layers.{l}."
            for src_name, gname in (("input_layernorm.weight", "attn_norm.weight"),
                                    ("post_attention_layernorm.weight", "post_attention_norm.weight"),
                                    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
                                    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight")):
                e = ent(p + src_name, "BF16", (H,))
                add(f"blk.{l}.{gname}", "F32", (H,), "f32", src=(p + src_name,) if e else (), plus1=True)
            add(f"blk.{l}.attn_q_norm.weight", "F32", (PADDED_HEAD_DIM,), "const", value=q_norm)
            add(f"blk.{l}.attn_k_norm.weight", "F32", (PADDED_HEAD_DIM,), "const", value=k_norm)
            # attn_q: per head query[128], zero[128], gate[128], zero[128]
            qs = frac_src(p + "self_attn.q_proj", q_rows, H)
            gs = frac_src(p + "self_attn.gate_proj", q_rows, H)
            if qs and gs:
                add(f"blk.{l}.attn_q.weight", "FRACQ4", (H, q_out_rows), "q", src=(qs, gs))
            # K/V: each head's source rows followed by an all-zero head
            src = frac_src(p + "self_attn.k_proj", k_rows, H)
            add(f"blk.{l}.attn_k.weight", "FRACQ4", (H, kv_out_rows), "pad_rows" if src else "const",
                src=(src,) if src else ())
            src = frac_src(p + "self_attn.v_proj", k_rows, H)
            add(f"blk.{l}.attn_v.weight", "FRACQ4", (H, kv_out_rows), "pad_rows" if src else "const",
                src=(src,) if src else ())
            # O: split each source group into two padded head groups
            src = frac_src(p + "self_attn.o_proj", H, q_rows)
            add(f"blk.{l}.attn_output.weight", "FRACQ4", (o_out_cols, H), "pad_o" if src else "const",
                src=(src,) if src else ())
            for hf, gname in (("gate_proj", "ffn_gate.weight"), ("up_proj", "ffn_up.weight")):
                src = frac_src(p + f"mlp.{hf}", FF, H)
                add(f"blk.{l}.{gname}", "FRACQ4", (H, FF), "frac" if src else "const", src=(src,) if src else ())
            src = frac_src(p + "mlp.down_proj", H, FF)
            add(f"blk.{l}.ffn_down.weight", "FRACQ4", (FF, H), "frac" if src else "const", src=(src,) if src else ())

        # the release's other tensors: the vision tower, which this pack does not read
        known = {P + "embed_tokens", "lm_head", P + "norm"}
        for l in range(L):
            p = f"{P}layers.{l}."
            known |= {p + m for m in ("input_layernorm", "post_attention_layernorm",
                       "pre_feedforward_layernorm", "post_feedforward_layernorm",
                       "self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj",
                       "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                       "mlp.up_proj", "mlp.down_proj")}
        unknown = []
        for k in sorted(ck.t):
            if k.startswith(VISION_PREFIX):
                continue
            if re.sub(r"\.weight(_packed|_scale|_offset)?$", "", k) not in known:
                unknown.append(k)
        if unknown:
            raise S.ConvertError("checkpoint tensors with no GGUF counterpart: " + ", ".join(unknown[:8]))
        if missing:
            raise S.ConvertError(f"the checkpoint lacks {len(missing)} tensors the engine reads: "
                                 + ", ".join(missing[:8]))

    def make_kv(self, name: str | None) -> dict:
        return model_kv(self.ck, name)

    # ---- float tensors
    def float_bytes(self, name) -> bytes:
        t = self.tensors[name]
        if t.op == "const":
            value = np.asarray(t.value, dtype=np.float32)
            if value.ndim == 0:
                value = np.full(t.ne[0], value, dtype=np.float32)
            if value.shape != (t.ne[0],):
                raise S.ConvertError(f"{name}: constant has shape {value.shape}, expected {(t.ne[0],)}")
            return np.ascontiguousarray(value, dtype="<f4").tobytes()
        x = self.ck.values(t.src[0])
        if t.plus1:
            x = x + np.float32(1)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return np.ascontiguousarray(x, dtype="<f4").tobytes()

    # ---- quantized tensors, streamed
    def jobs(self, name):
        t = self.tensors[name]
        if t.op == "q":
            qsrc, gsrc = t.src
            ne0, ne1 = t.ne
            hd = HEAD_DIM
            n_heads = ne1 // (4 * hd)
            step = _rows_for(4 * hd * (ne0 // GROUP) * BLOCK)
            for h0 in range(0, n_heads, step):
                h1 = min(n_heads, h0 + step)
                yield ("q", qsrc, gsrc, h0, h1, hd)
            return
        if t.op == "pad_rows":
            src = t.src[0]
            ne0, ne1 = t.ne
            hd = HEAD_DIM
            n_heads = ne1 // (2 * hd)
            step = _rows_for(2 * hd * (ne0 // GROUP) * BLOCK)
            for h0 in range(0, n_heads, step):
                h1 = min(n_heads, h0 + step)
                yield ("pad_rows", src, h0, h1, hd)
            return
        if t.op == "pad_o":
            src = t.src[0]
            ne0, ne1 = t.ne
            step = _rows_for((ne0 // GROUP) * BLOCK)
            for r in range(0, ne1, step):
                yield ("pad_o", src, r, min(step, ne1 - r))
            return
        if t.op == "emb":
            src = t.src[0]
            ne0, ne1 = t.ne
            step = _rows_for(2 * ne0)
            for r in range(0, ne1, step):
                yield ("emb", src, r, min(step, ne1 - r))
            return
        if t.op == "frac":
            src = t.src[0]
            ne0, ne1 = t.ne
            step = _rows_for((ne0 // GROUP) * BLOCK)
            c0, c1, g0, g1 = t.cols or (0, src[5], 0, src[6])
            for r in range(0, ne1, step):
                yield ("frac", src, r, min(step, ne1 - r), c0, c1, g0, g1)

    def chunks(self, name, pool, depth: int = 32):
        for b in S.bounded_imap(pool, _job, self.jobs(name), depth):
            yield _check_chunk(name, b)


# ------------------------------------------------------------------ metadata
def model_kv(ck: C.Checkpoint, name: str | None) -> dict:
    """The GGUF metadata the engine reads, from config.json, the tokenizer files and the model card."""
    tc = ck.text
    A = ARCH + "."
    kinds = tc["layer_types"]
    rope = tc.get("rope_parameters", {})
    kv = {"general.architecture": ARCH, "general.type": "model"}
    if name:
        kv["general.name"] = name
    card = C.front_matter(ck.dir / "README.md")
    if "license" in card:
        kv["general.license"] = card["license"]
    kv.update({
        A + "block_count": int(tc["num_hidden_layers"]),
        A + "context_length": int(tc["max_position_embeddings"]),
        A + "embedding_length": int(tc["hidden_size"]),
        A + "feed_forward_length": int(tc["intermediate_size"]),
        A + "attention.head_count": int(tc["num_attention_heads"]),
        A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        A + "attention.key_length": PADDED_HEAD_DIM,
        A + "attention.original_head_dim": HEAD_DIM,
        A + "rope.dimension_count": HEAD_DIM,
        A + "attention.sliding_window": int(tc["sliding_window"]),
        A + "attention.sliding_window_pattern": [1 if k == "sliding_attention" else 0 for k in kinds],
        A + "attention.layer_norm_rms_epsilon": float(tc["rms_norm_eps"]),
        A + "attention.post_norm_epsilon": float(tc["post_norm_eps"]),
        A + "attention.q_scale": float(tc["qk_scale_factor"]),
        A + "rope.freq_base": float(rope.get("rope_theta", tc.get("rope_theta"))),
        A + "rope_layers": [1 if k == "sliding_attention" else 0 for k in kinds],
        A + "output_multiplier": float(tc["output_multiplier"]),
        A + "final_logit_softcapping": float(tc["final_logit_softcapping"]),
        "general.file_type": TYPE_ID["FRACQ4"],
        "general.quantization_version": 2,
    })
    kv.update(C.tokenizer_kv(ck, "museglimmer", I2.INKLING2_HF_SPLIT))
    return kv


# ------------------------------------------------------------------ the assistant (DFlash 2, packed INT4)
def _drafter_known(n_layers: int) -> set:
    """The assistant's tensor module names, as `re.sub(r"\\.weight(_packed|_scale|_offset)?$", "", k)` yields them."""
    known = {"fc", "hidden_norm", "norm", "candidate_selector.hidden_projection",
             "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
    for l in range(n_layers):
        p = f"layers.{l}."
        known |= {p + m for m in ("input_layernorm", "post_attention_layernorm",
                                  "self_attn.q_norm", "self_attn.k_norm",
                                  "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                  "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                                  "mlp.down_proj", "attention_conv.base_kernel",
                                  "attention_conv.kernel_projection", "mlp_conv.base_kernel",
                                  "mlp_conv.kernel_projection")}
    return known


class Drafter:
    """Muse Glimmer's assistant (a DFlash2DraftModel whose projections are packed INT4 like the model's) as
    `dflash.*` tensors: the projections FRACQ4 as stored, fc.weight split per target layer, the norms F32 (no
    "+1"), the convolutions' base kernels F32 and their kernel projections Q8_0, the selector BF16."""

    def __init__(self, d, ck: C.Checkpoint):
        self.dir = pathlib.Path(d)
        self.model = ck
        dck = C.Checkpoint(self.dir, single=True)      # the assistant is one model.safetensors
        self.dck = dck
        self.files = sorted(self.dir.glob("*.safetensors"))
        c = dck.config
        if c.get("architectures") != [DRAFTER_ARCH] or c.get("model_type") != "qwen3":
            raise S.ConvertError(f"{self.dir}: not a {DRAFTER_ARCH} (qwen3) assistant")
        dc = c.get("dflash_config") or {}
        for k, v in (("block_size", 16), ("mask_token_id", 201818), ("conv_kernel_size", 2),
                     ("conv_group_size", 16), ("selector_rank", 256), ("selector_top_k", 16)):
            if dc.get(k) != v:
                raise S.ConvertError(f"{self.dir}: dflash_config {k} is {dc.get(k)!r}, expected {v!r}")
        tc = ck.text
        H, FF, V, L = int(tc["hidden_size"]), int(tc["intermediate_size"]), int(tc["vocab_size"]), \
            int(tc["num_hidden_layers"])
        if int(c["hidden_size"]) != H or int(c["intermediate_size"]) != FF or int(c["vocab_size"]) != V:
            raise S.ConvertError(f"{self.dir}: the assistant's width, FFN or vocabulary differs from the model's")
        if int(c["head_dim"]) != HEAD_DIM:
            raise S.ConvertError(f"{self.dir}: head_dim is {c['head_dim']}, expected {HEAD_DIM}")
        if c.get("is_causal") is not False:
            raise S.ConvertError(f"{self.dir}: only the non-causal drafter is converted")
        n = int(c["num_hidden_layers"])
        kinds = c.get("layer_types") or []
        if len(kinds) != n or any(k != "sliding_attention" for k in kinds):
            raise S.ConvertError(f"{self.dir}: the assistant's layers are not all sliding_attention")
        targets = [int(t) for t in dc.get("target_layer_ids") or []]
        if len(targets) != n or any(t < 0 or t >= L for t in targets):
            raise S.ConvertError(f"{self.dir}: target_layer_ids do not name {n} of the model's {L} layers")
        if c.get("sliding_window") != SLIDING_WINDOW:
            raise S.ConvertError(f"{self.dir}: sliding_window is {c.get('sliding_window')!r}, expected "
                                 f"{SLIDING_WINDOW!r}")
        if c.get("rope_parameters", {}).get("rope_theta") != ROPE_THETA or c.get("rms_norm_eps") != RMS_EPS:
            raise S.ConvertError(f"{self.dir}: the assistant's RoPE or norm epsilon differs from the model's")
        q = c.get("quantization_config") or {}
        if q.get("quant_method") != "fractional_q4" or q.get("group_size") != GROUP:
            raise S.ConvertError(f"{self.dir}: the assistant is not fractional_q4 with group size {GROUP}: {q}")
        n_head, n_kv = int(c["num_attention_heads"]), int(c["num_key_value_heads"])
        q_rows, k_rows = n_head * HEAD_DIM, n_kv * HEAD_DIM
        rank = int(dc["selector_rank"])

        self.tensors: dict[str, Tensor] = {}
        missing: list[str] = []

        def ent(name, dt, shape):
            if name not in dck.t:
                missing.append(name)
                return None
            _, _, d, sh, _ = dck.t[name]
            if d != dt or (shape is not None and sh != list(shape)):
                raise S.ConvertError(f"{name} is {d} {sh}, expected {dt} {list(shape) if shape else ''}")
            return dck.t[name]

        def frac_src(base, rows, cols):
            e = (ent(base + ".weight_packed", "U8", (rows, cols // 2)),
                 ent(base + ".weight_scale", "F16", (rows, cols // GROUP)),
                 ent(base + ".weight_offset", "F16", (rows, cols // GROUP)))
            if None in e:
                return None
            return (str(e[0][0]), e[0][1], e[1][1], e[2][1], rows, cols // 2, cols // GROUP)

        def add(name, type_name, ne, op, src=(), cols=None):
            t = Tensor(name, type_name, ne)
            t.op, t.src, t.cols = op, src, cols
            self.tensors[name] = t

        # fc.weight: one [H][H] block per target layer, its columns split at j * H
        fc = frac_src("fc", H, n * H)
        if fc:
            for j in range(n):
                add(f"dflash.fc.{j}.weight", "FRACQ4", (H, H), "frac", src=(fc,),
                    cols=(j * H // 2, (j + 1) * H // 2, j * H // GROUP, (j + 1) * H // GROUP))
        for src_name, gname in (("hidden_norm.weight", "dflash.hidden_norm.weight"),
                                ("norm.weight", "dflash.norm.weight")):
            e = ent(src_name, "BF16", (H,))
            add(gname, "F32", (H,), "f32", src=(src_name,) if e else ())
        for l in range(n):
            p = f"layers.{l}."
            for src_name, gname, shape in (("input_layernorm.weight", "attn_norm.weight", (H,)),
                                           ("post_attention_layernorm.weight", "post_attention_norm.weight", (H,)),
                                           ("self_attn.q_norm.weight", "attn_q_norm.weight", (HEAD_DIM,)),
                                           ("self_attn.k_norm.weight", "attn_k_norm.weight", (HEAD_DIM,))):
                e = ent(p + src_name, "BF16", shape)
                add(f"dflash.blk.{l}.{gname}", "F32", shape, "f32", src=(p + src_name,) if e else ())
            for src_name, gname, rows, cols in (("self_attn.q_proj.weight", "attn_q.weight", q_rows, H),
                                                ("self_attn.k_proj.weight", "attn_k.weight", k_rows, H),
                                                ("self_attn.v_proj.weight", "attn_v.weight", k_rows, H),
                                                ("self_attn.o_proj.weight", "attn_output.weight", H, q_rows),
                                                ("mlp.gate_proj.weight", "ffn_gate.weight", FF, H),
                                                ("mlp.up_proj.weight", "ffn_up.weight", FF, H),
                                                ("mlp.down_proj.weight", "ffn_down.weight", H, FF)):
                e = frac_src(p + src_name[:-len(".weight")], rows, cols)
                add(f"dflash.blk.{l}.{gname}", "FRACQ4", (cols, rows), "frac" if e else "const",
                    src=(e,) if e else ())
            for conv, gname in (("attention_conv", "attn_conv"), ("mlp_conv", "ffn_conv")):
                e = ent(p + conv + ".base_kernel", "BF16", (2, 2, H))
                t = Tensor(f"dflash.blk.{l}.{gname}.base", "F32", (4 * H,))
                t.op, t.src = ("f32", (p + conv + ".base_kernel",)) if e else ("const", ())
                self.tensors[t.name] = t
            for conv, gname in (("attention_conv", "attn_conv"), ("mlp_conv", "ffn_conv")):
                e = ent(p + conv + ".kernel_projection.weight", "BF16", None)
                if e is not None:
                    shape = e[3]
                    if len(shape) != 2 or shape[1] != H:
                        raise S.ConvertError(f"{p}{conv}.kernel_projection.weight is {shape}; the conv projection "
                                             f"needs [R, {H}]")
                    add(f"dflash.blk.{l}.{gname}.weight", "Q8_0", (H, shape[0]), "q8",
                        src=((str(e[0]), e[1], tuple(shape)),))
        for src_name, gname, ne in (("candidate_selector.hidden_projection.weight", "dflash.selector.hidden.weight",
                                     (H, rank)),
                                    ("candidate_selector.predecessor_codebook", "dflash.selector.pred", (rank, V)),
                                    ("candidate_selector.successor_codebook", "dflash.selector.succ", (rank, V))):
            e = ent(src_name, "BF16", None)
            if e is not None:
                if list(reversed(e[3])) != list(ne):
                    raise S.ConvertError(f"{src_name} is {e[3]}, expected {list(reversed(ne))}")
                add(gname, "BF16", ne, "bf16")
                self.tensors[gname].file = (str(e[0]), e[1], e[4])
        unknown = []
        for k in sorted(dck.t):
            if re.sub(r"\.weight(_packed|_scale|_offset)?$", "", k) not in _drafter_known(n):
                unknown.append(k)
        if unknown:
            raise S.ConvertError(f"{self.dir}: drafter tensors with no counterpart: " + ", ".join(unknown[:8]))
        if missing:
            raise S.ConvertError(f"{self.dir}: the assistant lacks {len(missing)} tensors: " + ", ".join(missing[:8]))

    def kv(self) -> dict:
        c, dc = self.dck.config, self.dck.config["dflash_config"]
        A = ARCH + ".dflash."
        return {A + "block_count": int(c["num_hidden_layers"]),
                A + "block_size": int(dc["block_size"]),
                A + "mask_token_id": int(dc["mask_token_id"]),
                A + "target_layers": [int(t) for t in dc["target_layer_ids"]],
                A + "conv_kernel": int(dc["conv_kernel_size"]),
                A + "conv_group": int(dc["conv_group_size"]),
                A + "selector_rank": int(dc["selector_rank"]),
                A + "selector_top_k": int(dc["selector_top_k"]),
                A + "sliding_window": int(c["sliding_window"]),
                A + "attention.head_count": int(c["num_attention_heads"]),
                A + "attention.head_count_kv": int(c["num_key_value_heads"]),
                A + "attention.key_length": int(c["head_dim"]),
                A + "feed_forward_length": int(c["intermediate_size"]),
                A + "rope.freq_base": float(c["rope_parameters"]["rope_theta"]),
                A + "attention.layer_norm_rms_epsilon": float(c["rms_norm_eps"])}

    def values(self, name) -> np.ndarray:
        return self.dck.values(self.tensors[name].src[0])

    def float_bytes(self, name) -> bytes:
        x = self.values(name)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return np.ascontiguousarray(x, dtype="<f4").tobytes()

    def jobs(self, name):
        t = self.tensors[name]
        if t.op == "frac":
            src = t.src[0]
            ne0, ne1 = t.ne
            step = _rows_for((ne0 // GROUP) * BLOCK)
            c0, c1, g0, g1 = t.cols or (0, src[5], 0, src[6])
            for r in range(0, ne1, step):
                yield ("frac", src, r, min(step, ne1 - r), c0, c1, g0, g1)
            return
        if t.op == "q8":
            path, off, shape = t.src[0]
            ne0, ne1 = t.ne
            step = _rows_for(ne0 // 32 * 34)
            for r in range(0, ne1, step):
                yield ("q8", path, off, shape, r, min(step, ne1 - r))

    def chunks(self, name, pool, depth: int = 32):
        for b in S.bounded_imap(pool, _job, self.jobs(name), depth):
            yield _check_chunk(name, b)


# ------------------------------------------------------------------ the pack
def build(a, Job, fingerprint, die) -> None:
    """convert.py --checkpoint MUSE_GLIMMER_DIR [--drafter ASSISTANT_DIR] --out PACK."""
    def source_entry(p):
        return {"path": p.name, "size": p.stat().st_size,
                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}

    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = C.Checkpoint(a.checkpoint)
        plan = Plan(ck)
        name = a.name or "Muse-Glimmer-1.5-30B-INT4"
        kv = plan.make_kv(name)
        drafter = Drafter(a.drafter, ck) if getattr(a, "drafter", None) else None
        if drafter:
            kv.update(drafter.kv())
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names = [], []
            for n, info in plan.tensors.items():
                if info.op in ("frac", "q", "pad_rows", "pad_o", "emb", "q8"):
                    parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)))
                elif info.op == "bf16":
                    parts.append(info.file)
                else:
                    parts.append(plan.float_bytes(n))
                names.append(n)
            for n, info in (drafter.tensors.items() if drafter else []):
                if info.op in ("frac", "q8"):
                    parts.append(Stream(info.expected_bytes(), drafter.chunks(n, pool)))
                elif info.op == "bf16":
                    parts.append(info.file)
                else:
                    parts.append(drafter.float_bytes(n))
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            every = dict(plan.tensors, **(drafter.tensors if drafter else {}))
            for n, off in zip(names, offs):
                t_ = every[n]
                tens[n] = {"type": t_.type_name, "type_id": t_.type_id, "shape": [int(d) for d in t_.ne],
                           "bytes": t_.expected_bytes(), "offset": off}
            lic = kv.get("general.license", "")
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [source_entry(p) for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                **({"license": {"name": LICENSE.get(lic, lic)}} if lic else {}),
                **({"drafter": {"source": pathlib.Path(a.drafter).name,
                                "files": [source_entry(p) for p in drafter.files],
                                "form": "projections FRACQ4 as stored, fc per target layer, norms F32, conv base "
                                        "kernels F32, conv projections Q8_0, selector BF16"}} if drafter else {}),
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "fracq4": "FRACQ4 (type 47): per 256-value group, 132 bytes = FP16 scale, FP16 offset, 128 code "
                              "bytes (byte i holds column 2i in its low nibble and 2i+1 in its high); source codes, "
                              "scales and offsets are preserved without requantizing; attention padding adds zero "
                              "blocks and splits O-projection groups; a value is (code + offset) * scale in FP32, "
                              "then BF16",
                    "token_embd.weight": "the INT4 embedding dequantized once to BF16 (nearest even)",
                    "attn_q.weight": "per head: 128 query rows, 128 zero rows, 128 gate rows, 128 zero rows; "
                                     "K/V append 128 zero rows per head; O splits each source group into two "
                                     "256-value head groups with zero code bytes in the padded half",
                    "transforms": {"id": "source order preserved; attention padding transforms described above",
                                   "norm": "1.0 + value", "raw": "BF16 to F32",
                                   "q8_0": "ggml reference rounding"},
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s"
          f" -> {out}")