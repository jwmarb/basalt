"""Tests for checkpoint_museglimmer_int4.py (convert.py --checkpoint DIR [--drafter DIR], no --sections-from) on a
tiny synthetic fractional_q4 checkpoint: four layers (three sliding_attention then a full_attention) at hidden 512,
FF 512, vocab 512, four query heads of 128 and two key/value heads, every projection stored the release's way
(weight_packed U8 [N, K/2], weight_scale / weight_offset F16 [N, K/256]), and a two-layer packed-INT4 assistant over
target layers [1, 3].  The text model's attention heads are padded from 128 to 256 rows or columns, with zero-filled
padding and the original values preserved; the assistant stays at head_dim 128.  The pack's FRACQ4 blocks must
dequantize bit for bit to (code + offset) * scale, q_proj and gate_proj must interleave per head after padding, and
the four layer norms must carry Basalt's "+1".  The synthesized q / k norms, assistant fc split, conv mapping,
selector and Q8_0 weights must land where the contract puts them.

    python3 tools/convert/test_checkpoint_museglimmer_int4.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_museglimmer_int4.py'"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_inkling2 as I2  # noqa: E402
import checkpoint_museglimmer_int4 as MG  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile  # noqa: E402
from test_checkpoint import needs_regex, write_safetensors  # noqa: E402
import tokenizer  # the reference tokenizer of the pack's tokenizer/ directory

H = 512                    # hidden size: two FRACQ4 groups a row
FF = 512                   # dense intermediate size
VOCAB = 512
NHEAD, NKV, HD = 4, 2, 128
PADDED_HD = 2 * HD
Q_ROWS, K_ROWS = NHEAD * HD, NKV * HD
Q_PADDED_ROWS = NHEAD * 2 * PADDED_HD
KV_PADDED_ROWS = NKV * PADDED_HD
O_PADDED_COLS = NHEAD * PADDED_HD
LAYERS = 4                 # three sliding_attention then a full_attention
TARGETS = [1, 3]           # the assistant's two layers tap the model's 1st and 3rd
RANK = 256
GROUP, BLOCK = 256, 132

TEXT_CONFIG = {
    "model_type": "muse_glimmer_text", "hidden_size": H, "intermediate_size": FF,
    "num_hidden_layers": LAYERS, "num_attention_heads": NHEAD, "num_key_value_heads": NKV, "head_dim": HD,
    "vocab_size": VOCAB, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
    "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0, "sliding_window": 2048,
    "max_position_embeddings": 4096, "tie_word_embeddings": False,
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "layer_rope_theta": [500000.0] * 3 + [0],
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
}
BASE_CONFIG = {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
               "text_config": TEXT_CONFIG,
               "quantization_config": {"quant_method": "fractional_q4", "format": "packed", "bits": 4,
                                       "group_size": 256}}
TOKENS = ["hello", " world", "the", "a", "b", "c", "d", "e", "f", "g", "h", "i",
          "<|begin_of_text|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]


# ------------------------------------------------------------------ references, from the format's definition
def ref_blocks(codes: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """The FRACQ4 block bytes the source rows mean: per 256-value group, the FP16 scale, the FP16 offset, then 128
    code bytes (byte i: column 2i in its low nibble, 2i+1 in its high)."""
    rows, g = scale.shape
    blk = np.empty((rows, g, BLOCK), np.uint8)
    blk[:, :, :2] = np.ascontiguousarray(scale).view(np.uint8).reshape(rows, g, 2)
    blk[:, :, 2:4] = np.ascontiguousarray(offset).view(np.uint8).reshape(rows, g, 2)
    blk[:, :, 4:] = np.ascontiguousarray(codes).reshape(rows, g, 128)
    return blk


def ref_values(codes: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """`(code + offset) * scale` in float32, the low nibble the even column: [rows, K]."""
    rows, half = codes.shape
    K = half * 2
    q = np.empty((rows, K), np.float32)
    q[:, 0::2] = codes & 15
    q[:, 1::2] = codes >> 4
    s = np.asarray(scale, np.float32)[:, :, None]
    o = np.asarray(offset, np.float32)[:, :, None]
    return ((q.reshape(rows, K // GROUP, GROUP) + o) * s).reshape(rows, K)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, to nearest with ties to even."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")


def q8_values(blob: bytes, rows: int, cols: int):
    """A Q8_0 tensor of `rows` rows -> (values, per-value block step d)."""
    b = np.frombuffer(blob, np.uint8).reshape(rows * cols // 32, 34)
    d = np.ascontiguousarray(b[:, :2]).view("<f2").astype(np.float64).reshape(-1)
    q = b[:, 2:].view(np.int8).astype(np.float64)
    return (q * d[:, None]).reshape(rows, cols), np.repeat(d, 32).reshape(rows, cols)


# ------------------------------------------------------------------ the fixtures
class Fixture:
    """Writes the base checkpoint and keeps the values it holds."""

    def __init__(self, d: Path):
        self.rng = np.random.default_rng(7)
        self.v: dict[str, np.ndarray] = {}       # BF16 tensors as float32
        self.frac_src: dict[str, tuple] = {}         # name -> (codes, scale, offset)
        self.tens: dict = {}
        P = "model.language_model."
        self.frac(P + "embed_tokens", VOCAB, H)
        self.frac("lm_head", VOCAB, H)
        self.bf(P + "norm.weight", (H,))
        for l in range(LAYERS):
            p = f"{P}layers.{l}."
            for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                      "post_feedforward_layernorm"):
                self.bf(p + n + ".weight", (H,))
            self.frac(p + "self_attn.q_proj", Q_ROWS, H)
            self.frac(p + "self_attn.gate_proj", Q_ROWS, H)
            self.frac(p + "self_attn.k_proj", K_ROWS, H)
            self.frac(p + "self_attn.v_proj", K_ROWS, H)
            self.frac(p + "self_attn.o_proj", H, Q_ROWS)
            self.frac(p + "mlp.gate_proj", FF, H)
            self.frac(p + "mlp.up_proj", FF, H)
            self.frac(p + "mlp.down_proj", H, FF)
        write_safetensors(d / "model-00001-of-00001.safetensors", self.tens)
        (d / "config.json").write_text(json.dumps(BASE_CONFIG))
        (d / "README.md").write_text("---\nlicense: apache-2.0\nbase_model:\n- meta-models/Muse-Glimmer-1.5-30B\n---\n"
                                     "# card\n")
        vocab = {t: i for i, t in enumerate(TOKENS)}
        (d / "tokenizer.json").write_text(json.dumps({
            "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["c", "d"]], "ignore_merges": True},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": I2.INKLING2_HF_SPLIT}}, {"type": "ByteLevel"}]},
            "added_tokens": [{"id": 12 + i, "content": t, "special": True} for i, t in enumerate(TOKENS[12:])]}))
        (d / "tokenizer_config.json").write_text(json.dumps(
            {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": "<|begin_of_text|>",
             "add_bos_token": False, "chat_template": "{{ messages }}"}))

    def bf(self, name, shape):
        x = (self.rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        self.v[name] = x
        self.tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def frac(self, name, rows, cols):
        """A fractional_q4 module the release's way: random codes, FP16 scales and fractional offsets."""
        codes = self.rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
        scale = self.rng.uniform(0.001, 0.05, (rows, cols // GROUP)).astype(np.float16)
        offset = self.rng.uniform(-0.5, 0.5, (rows, cols // GROUP)).astype(np.float16)
        self.frac_src[name] = (codes, scale, offset)
        self.tens[name + ".weight_packed"] = ("U8", codes.shape, codes.tobytes())
        self.tens[name + ".weight_scale"] = ("F16", scale.shape, scale.tobytes())
        self.tens[name + ".weight_offset"] = ("F16", offset.shape, offset.tobytes())


def write_assistant(d: Path, H=H, FF=FF, VOCAB=VOCAB, n_head=NHEAD, n_kv=NKV, layers=len(TARGETS),
                    targets=TARGETS, edit=None) -> dict:
    """A tiny packed-INT4 DFlash 2 assistant at the fixture's widths; returns its BF16 values."""
    rng = np.random.default_rng(11)
    vals, tens = {}, {}
    q_rows, k_rows = n_head * HD, n_kv * HD

    def bf(name, shape):
        x = (rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        vals[name] = x
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def frac(name, rows, cols):
        codes = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
        scale = rng.uniform(0.001, 0.05, (rows, cols // GROUP)).astype(np.float16)
        offset = rng.uniform(-0.5, 0.5, (rows, cols // GROUP)).astype(np.float16)
        vals[name] = (codes, scale, offset)
        tens[name + ".weight_packed"] = ("U8", codes.shape, codes.tobytes())
        tens[name + ".weight_scale"] = ("F16", scale.shape, scale.tobytes())
        tens[name + ".weight_offset"] = ("F16", offset.shape, offset.tobytes())

    frac("fc", H, layers * H)
    bf("hidden_norm.weight", (H,))
    bf("norm.weight", (H,))
    bf("candidate_selector.hidden_projection.weight", (RANK, H))
    bf("candidate_selector.predecessor_codebook", (VOCAB, RANK))
    bf("candidate_selector.successor_codebook", (VOCAB, RANK))
    for l in range(layers):
        p = f"layers.{l}."
        bf(p + "input_layernorm.weight", (H,))
        bf(p + "post_attention_layernorm.weight", (H,))
        bf(p + "self_attn.q_norm.weight", (HD,))
        bf(p + "self_attn.k_norm.weight", (HD,))
        frac(p + "self_attn.q_proj", q_rows, H)
        frac(p + "self_attn.k_proj", k_rows, H)
        frac(p + "self_attn.v_proj", k_rows, H)
        frac(p + "self_attn.o_proj", H, q_rows)
        frac(p + "mlp.gate_proj", FF, H)
        frac(p + "mlp.up_proj", FF, H)
        frac(p + "mlp.down_proj", H, FF)
        for n in ("attention_conv", "mlp_conv"):
            bf(p + n + ".base_kernel", (2, 2, H))
            bf(p + n + ".kernel_projection.weight", (H // 16 * 4, H))
    cfg = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": H,
           "intermediate_size": FF, "num_hidden_layers": layers, "num_attention_heads": n_head,
           "num_key_value_heads": n_kv, "head_dim": HD, "vocab_size": VOCAB, "max_position_embeddings": 4096,
           "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
           "is_causal": False, "sliding_window": 2048, "layer_types": ["sliding_attention"] * layers,
           "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256,
                                   "format": "packed"},
           "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": list(targets),
                             "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": RANK,
                             "selector_top_k": 16}}
    if edit:
        edit(cfg)
    write_safetensors(d / "model.safetensors", tens)
    (d / "config.json").write_text(json.dumps(cfg))
    return vals


class Pack:
    """A converted pack: the `gguf` section's tensors by name and the meta."""

    def __init__(self, path: Path):
        self.mf = ModelFile(str(path))
        self.meta = json.loads(self.mf.read("meta"))
        self.gguf = self.mf.read("gguf")

    def raw(self, name: str) -> bytes:
        t = self.meta["tensors"][name]
        return self.gguf[t["offset"]:t["offset"] + t["bytes"]]

    def f32(self, name: str) -> np.ndarray:
        return np.frombuffer(self.raw(name), "<f4").reshape(list(reversed(self.meta["tensors"][name]["shape"])))

    def bf16(self, name: str) -> np.ndarray:
        u = np.frombuffer(self.raw(name), "<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(list(reversed(self.meta["tensors"][name]["shape"])))

    def frac(self, name: str) -> np.ndarray:
        """A FRACQ4 tensor as [rows, groups, 132] blocks (its meta shape is the ne order [K, rows])."""
        t = self.meta["tensors"][name]
        rows, K = t["shape"][1], t["shape"][0]
        return np.frombuffer(self.raw(name), np.uint8).reshape(rows, K // GROUP, BLOCK)


def base_names() -> list[str]:
    want = ["token_embd.weight", "output.weight", "output_norm.weight"]
    for l in range(LAYERS):
        want += [f"blk.{l}.{n}" for n in ("attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                                          "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                          "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                          "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")]
    return want


def drafter_names() -> list[str]:
    want = [f"dflash.fc.{j}.weight" for j in range(len(TARGETS))]
    want += ["dflash.hidden_norm.weight", "dflash.norm.weight"]
    for l in range(len(TARGETS)):
        want += [f"dflash.blk.{l}.{n}" for n in ("attn_norm.weight", "post_attention_norm.weight",
                                                 "attn_q_norm.weight", "attn_k_norm.weight", "attn_q.weight",
                                                 "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                                 "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                                 "attn_conv.base", "ffn_conv.base", "attn_conv.weight",
                                                 "ffn_conv.weight")]
    want += ["dflash.selector.hidden.weight", "dflash.selector.pred", "dflash.selector.succ"]
    return want


@needs_regex
class MuseGlimmerInt4Test(unittest.TestCase):
    """The whole path: convert.py on the synthetic checkpoint and its assistant, read back as a pack."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "ck").mkdir()
        (t / "dr").mkdir()
        cls.fx = Fixture(t / "ck")
        cls.adv = write_assistant(t / "dr")
        out = t / "x.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / "ck"), "--drafter",
                            str(t / "dr"), "--out", str(out), "--workers", "2"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.out = out
        cls.p = Pack(out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.fx, self.p = type(self).fx, type(self).p

    # ---- names, order, types
    def test_tensor_names_order_types(self):
        T = self.p.meta["tensors"]
        self.assertEqual(list(T), base_names() + drafter_names())
        H_, FF_, V = H, FF, VOCAB
        want = {
            "token_embd.weight": ("BF16", [H_, V]),
            "output.weight": ("FRACQ4", [H_, V]),
            "output_norm.weight": ("F32", [H_]),
            "blk.0.attn_q.weight": ("FRACQ4", [H_, Q_PADDED_ROWS]),
            "blk.0.attn_k.weight": ("FRACQ4", [H_, KV_PADDED_ROWS]),
            "blk.0.attn_v.weight": ("FRACQ4", [H_, KV_PADDED_ROWS]),
            "blk.0.attn_output.weight": ("FRACQ4", [O_PADDED_COLS, H_]),
            "blk.3.ffn_gate.weight": ("FRACQ4", [H_, FF_]),
            "blk.3.ffn_down.weight": ("FRACQ4", [FF_, H_]),
            "blk.0.attn_norm.weight": ("F32", [H_]),
            "blk.0.attn_q_norm.weight": ("F32", [PADDED_HD]),
            "dflash.fc.0.weight": ("FRACQ4", [H_, H_]),
            "dflash.fc.1.weight": ("FRACQ4", [H_, H_]),
            "dflash.hidden_norm.weight": ("F32", [H_]),
            "dflash.blk.0.attn_q.weight": ("FRACQ4", [H_, Q_ROWS]),
            "dflash.blk.0.attn_k.weight": ("FRACQ4", [H_, K_ROWS]),
            "dflash.blk.0.attn_output.weight": ("FRACQ4", [Q_ROWS, H_]),
            "dflash.blk.1.ffn_down.weight": ("FRACQ4", [FF_, H_]),
            "dflash.blk.0.attn_conv.base": ("F32", [4 * H_]),
            "dflash.blk.1.ffn_conv.base": ("F32", [4 * H_]),
            "dflash.blk.0.attn_conv.weight": ("Q8_0", [H_, H_ // 16 * 4]),
            "dflash.blk.1.ffn_conv.weight": ("Q8_0", [H_, H_ // 16 * 4]),
            "dflash.selector.hidden.weight": ("BF16", [H_, RANK]),
            "dflash.selector.pred": ("BF16", [RANK, V]),
            "dflash.selector.succ": ("BF16", [RANK, V]),
        }
        for n, (ty, ne) in want.items():
            self.assertEqual((T[n]["type"], T[n]["shape"]), (ty, ne), n)
        for n, t in T.items():
            self.assertEqual(len(self.p.raw(n)), t["bytes"], n)
            self.assertEqual(t["offset"] % TENSOR_ALIGN, 0, n)
            self.assertEqual(t["type_id"], MG.TYPE_ID[t["type"]], n)
            if t["type"] == "FRACQ4":
                self.assertEqual(t["type_id"], 47, n)

    # ---- FRACQ4: the blocks are the source's, and they dequantize exactly
    def check_fracq4(self, name, codes, scale, offset):
        """The pack's blocks are the source rows' blocks byte for byte, and dequantize to (code + offset) * scale."""
        want = ref_blocks(codes, scale, offset)
        np.testing.assert_array_equal(self.p.frac(name), want, name)
        got = MG.fracq4_values(self.p.frac(name)).reshape(codes.shape[0], -1)
        np.testing.assert_array_equal(bf16_bits(got), bf16_bits(ref_values(codes, scale, offset)), name)

    def test_fracq4_base(self):
        P, fx = "model.language_model.", self.fx
        self.check_fracq4("output.weight", *fx.frac_src["lm_head"])
        for l in (0, 3):
            p = f"{P}layers.{l}."
            self.check_fracq4(f"blk.{l}.ffn_gate.weight", *fx.frac_src[p + "mlp.gate_proj"])
            self.check_fracq4(f"blk.{l}.ffn_up.weight", *fx.frac_src[p + "mlp.up_proj"])
            self.check_fracq4(f"blk.{l}.ffn_down.weight", *fx.frac_src[p + "mlp.down_proj"])

    def test_q_gate_interleave_is_padded_per_head(self):
        """Each head is query[128], zero[128], gate[128], zero[128]."""
        fx, p = self.fx, self.p
        for l in (0, 3):
            P = f"model.language_model.layers.{l}."
            qb = ref_blocks(*fx.frac_src[P + "self_attn.q_proj"])
            gb = ref_blocks(*fx.frac_src[P + "self_attn.gate_proj"])
            want = np.zeros((Q_PADDED_ROWS, H // GROUP, BLOCK), np.uint8)
            for h in range(NHEAD):
                dst = h * 4 * HD
                want[dst:dst + HD] = qb[h * HD:(h + 1) * HD]
                want[dst + 2 * HD:dst + 3 * HD] = gb[h * HD:(h + 1) * HD]
            got = p.frac(f"blk.{l}.attn_q.weight")
            np.testing.assert_array_equal(got, want)
            got_values = MG.fracq4_values(got).reshape(Q_PADDED_ROWS, H)
            q_values = ref_values(*fx.frac_src[P + "self_attn.q_proj"])
            g_values = ref_values(*fx.frac_src[P + "self_attn.gate_proj"])
            zero = np.zeros((HD, H), np.float32)
            for h in range(NHEAD):
                dst = h * 4 * HD
                np.testing.assert_array_equal(got_values[dst:dst + HD], q_values[h * HD:(h + 1) * HD])
                np.testing.assert_array_equal(got_values[dst + HD:dst + 2 * HD], zero)
                np.testing.assert_array_equal(got_values[dst + 2 * HD:dst + 3 * HD],
                                              g_values[h * HD:(h + 1) * HD])
                np.testing.assert_array_equal(got_values[dst + 3 * HD:dst + 4 * HD], zero)

    def test_k_v_rows_are_padded_per_head(self):
        """Each KV head keeps its 128 source rows and appends 128 all-zero FRACQ4 rows."""
        fx, p = self.fx, self.p
        for l in range(LAYERS):
            P = f"model.language_model.layers.{l}."
            for gname, src in (("attn_k.weight", "self_attn.k_proj"), ("attn_v.weight", "self_attn.v_proj")):
                source = ref_blocks(*fx.frac_src[P + src])
                want = np.zeros((KV_PADDED_ROWS, H // GROUP, BLOCK), np.uint8)
                for h in range(NKV):
                    dst = h * 2 * HD
                    want[dst:dst + HD] = source[h * HD:(h + 1) * HD]
                got = p.frac(f"blk.{l}.{gname}")
                np.testing.assert_array_equal(got, want)
                got_values = MG.fracq4_values(got).reshape(KV_PADDED_ROWS, H)
                source_values = ref_values(*fx.frac_src[P + src])
                zero = np.zeros((HD, H), np.float32)
                for h in range(NKV):
                    dst = h * 2 * HD
                    np.testing.assert_array_equal(got_values[dst:dst + HD], source_values[h * HD:(h + 1) * HD])
                    np.testing.assert_array_equal(got_values[dst + HD:dst + 2 * HD], zero)

    def test_o_proj_splits_heads_and_preserves_values(self):
        """Each source group becomes two head groups; only the original 128 columns retain codes."""
        fx, p = self.fx, self.p
        for l in (0, 3):
            P = f"model.language_model.layers.{l}."
            source_blocks = ref_blocks(*fx.frac_src[P + "self_attn.o_proj"])
            got = p.frac(f"blk.{l}.attn_output.weight")
            self.assertEqual(got.shape, (H, O_PADDED_COLS // GROUP, BLOCK))
            values = MG.fracq4_values(got).reshape(H, O_PADDED_COLS)
            source_values = ref_values(*fx.frac_src[P + "self_attn.o_proj"]).reshape(H, NHEAD, HD)
            zero_codes = np.zeros((H, 64), np.uint8)
            for h in range(NHEAD):
                source_group = h // 2
                # A 128-value half is 64 packed code bytes; the second head's half moves to the first half.
                even = source_blocks[:, source_group, 4:68]
                odd = source_blocks[:, source_group, 68:132]
                expected = even if h % 2 == 0 else odd
                np.testing.assert_array_equal(got[:, h, 4:68], expected)
                np.testing.assert_array_equal(got[:, h, 68:], zero_codes)
                np.testing.assert_array_equal(got[:, h, :4], source_blocks[:, source_group, :4])
                np.testing.assert_array_equal(values[:, h * PADDED_HD:h * PADDED_HD + HD], source_values[:, h, :])

    def test_ffn_rows_are_not_reordered(self):
        """The unpadded FFN rows land in the release's order, row for row."""
        fx, p = self.fx, self.p
        for l in range(LAYERS):
            P = f"model.language_model.layers.{l}."
            for gname, src in (("ffn_gate.weight", "mlp.gate_proj"), ("ffn_up.weight", "mlp.up_proj"),
                               ("ffn_down.weight", "mlp.down_proj")):
                want = ref_blocks(*fx.frac_src[P + src])
                got = p.frac(f"blk.{l}.{gname}")
                self.assertEqual(got.shape, want.shape, (l, gname))
                for r in range(want.shape[0]):
                    np.testing.assert_array_equal(got[r], want[r])

    def test_token_embd_dequantized_and_normed_to_bf16(self):
        codes, scale, offset = self.fx.frac_src["model.language_model.embed_tokens"]
        raw = ref_values(codes, scale, offset)
        want = bf16_bits(raw / np.sqrt(np.mean(raw * raw, axis=1, keepdims=True) + np.float32(1e-5)))
        self.assertEqual(self.p.meta["tensors"]["token_embd.weight"]["type"], "BF16")
        np.testing.assert_array_equal(np.frombuffer(self.p.raw("token_embd.weight"), "<u2").reshape(VOCAB, H),
                                      want.reshape(VOCAB, H))

    # ---- norms
    def test_layer_norms_plus_one_output_norm_raw(self):
        fx, p = self.fx, self.p
        P = "model.language_model."
        for l in range(LAYERS):
            for src, name in (("input_layernorm.weight", "attn_norm.weight"),
                              ("post_attention_layernorm.weight", "post_attention_norm.weight"),
                              ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
                              ("post_feedforward_layernorm.weight", "post_ffw_norm.weight")):
                self.assertEqual(self.p.meta["tensors"][f"blk.{l}.{name}"]["type"], "F32")
                np.testing.assert_array_equal(p.f32(f"blk.{l}.{name}"),
                                              fx.v[P + f"layers.{l}." + src] + np.float32(1))
        np.testing.assert_array_equal(p.f32("output_norm.weight"), fx.v[P + "norm.weight"])

    def test_synthesized_q_k_norms(self):
        p = self.p
        want_q = np.zeros(PADDED_HD, np.float32)
        want_q[:HD] = np.float32(3.87 / np.sqrt(2.0))
        want_k = np.zeros(PADDED_HD, np.float32)
        want_k[:HD] = 1.0
        for l in range(LAYERS):
            np.testing.assert_array_equal(p.f32(f"blk.{l}.attn_q_norm.weight"), want_q)
            np.testing.assert_array_equal(p.f32(f"blk.{l}.attn_k_norm.weight"), want_k)
        for l in range(len(TARGETS)):
            self.assertEqual(p.meta["tensors"][f"dflash.blk.{l}.attn_q_norm.weight"]["shape"], [HD])
            self.assertEqual(p.meta["tensors"][f"dflash.blk.{l}.attn_k_norm.weight"]["shape"], [HD])

    # ---- the assistant
    def test_assistant_fc_split(self):
        codes, scale, offset = self.adv["fc"]
        for j in range(len(TARGETS)):
            c, s, o = (codes[:, j * H // 2:(j + 1) * H // 2], scale[:, j * H // GROUP:(j + 1) * H // GROUP],
                       offset[:, j * H // GROUP:(j + 1) * H // GROUP])
            self.check_fracq4(f"dflash.fc.{j}.weight", c, s, o)

    def test_assistant_projections(self):
        for l in range(len(TARGETS)):
            p = f"layers.{l}."
            for gname, src in (("attn_q.weight", "self_attn.q_proj"), ("attn_k.weight", "self_attn.k_proj"),
                               ("attn_v.weight", "self_attn.v_proj"), ("attn_output.weight", "self_attn.o_proj"),
                               ("ffn_gate.weight", "mlp.gate_proj"), ("ffn_up.weight", "mlp.up_proj"),
                               ("ffn_down.weight", "mlp.down_proj")):
                self.check_fracq4(f"dflash.blk.{l}.{gname}", *self.adv[p + src])

    def test_assistant_norms_raw(self):
        adv, p = self.adv, self.p
        np.testing.assert_array_equal(p.f32("dflash.hidden_norm.weight"), adv["hidden_norm.weight"])
        np.testing.assert_array_equal(p.f32("dflash.norm.weight"), adv["norm.weight"])
        for l in range(len(TARGETS)):
            np.testing.assert_array_equal(p.f32(f"dflash.blk.{l}.attn_norm.weight"),
                                          adv[f"layers.{l}.input_layernorm.weight"])
            np.testing.assert_array_equal(p.f32(f"dflash.blk.{l}.post_attention_norm.weight"),
                                          adv[f"layers.{l}.post_attention_layernorm.weight"])
            np.testing.assert_array_equal(p.f32(f"dflash.blk.{l}.attn_q_norm.weight"),
                                          adv[f"layers.{l}.self_attn.q_norm.weight"])
            np.testing.assert_array_equal(p.f32(f"dflash.blk.{l}.attn_k_norm.weight"),
                                          adv[f"layers.{l}.self_attn.k_norm.weight"])

    def test_assistant_conv(self):
        adv, p = self.adv, self.p
        for l in range(len(TARGETS)):
            for conv, gname in (("attention_conv", "attn_conv"), ("mlp_conv", "ffn_conv")):
                src = f"layers.{l}.{conv}.base_kernel"
                self.assertEqual(p.meta["tensors"][f"dflash.blk.{l}.{gname}.base"]["shape"], [4 * H])
                np.testing.assert_array_equal(p.f32(f"dflash.blk.{l}.{gname}.base"),
                                              adv[src].reshape(-1).astype(np.float32))
                wname = f"dflash.blk.{l}.{gname}.weight"
                self.assertEqual(p.meta["tensors"][wname]["type"], "Q8_0")
                rows = H // 16 * 4
                got, d = q8_values(p.raw(wname), rows, H)
                want = adv[f"layers.{l}.{conv}.kernel_projection.weight"].astype(np.float64)
                self.assertTrue((np.abs(got - want) <= d + 1e-12).all(), wname)

    def test_assistant_selector(self):
        adv, p = self.adv, self.p
        for src, name in (("candidate_selector.hidden_projection.weight", "dflash.selector.hidden.weight"),
                          ("candidate_selector.predecessor_codebook", "dflash.selector.pred"),
                          ("candidate_selector.successor_codebook", "dflash.selector.succ")):
            self.assertEqual(self.p.meta["tensors"][name]["type"], "BF16", name)
            np.testing.assert_array_equal(p.bf16(name), adv[src])

    # ---- metadata
    def test_gguf_kv(self):
        kv = self.p.meta["gguf_kv"]
        A = "museglimmer."
        want = {
            "general.architecture": "museglimmer", "general.license": "apache-2.0",
            A + "block_count": LAYERS, A + "context_length": 4096, A + "embedding_length": H,
            A + "feed_forward_length": FF, A + "attention.head_count": NHEAD,
            A + "attention.head_count_kv": NKV, A + "attention.key_length": PADDED_HD,
            A + "attention.original_head_dim": HD, A + "rope.dimension_count": HD,
            A + "attention.sliding_window": 2048,
            A + "attention.sliding_window_pattern": [1, 1, 1, 0],
            A + "attention.layer_norm_rms_epsilon": 1e-5, A + "attention.post_norm_epsilon": 1e-8,
            A + "attention.q_scale": 3.87, A + "rope.freq_base": 500000.0, A + "rope_layers": [1, 1, 1, 0],
            A + "output_multiplier": 0.19611613513818404, A + "final_logit_softcapping": 20.0,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "museglimmer",
            "tokenizer.ggml.eos_token_id": 15, "tokenizer.ggml.padding_token_id": 13,
            "tokenizer.ggml.bos_token_id": 12, "tokenizer.ggml.add_bos_token": False,
            "tokenizer.chat_template": "{{ messages }}",
        }
        for k, x in want.items():
            self.assertEqual(kv[k], x, k)
        D = A + "dflash."
        self.assertEqual(kv[D + "block_count"], len(TARGETS))
        self.assertEqual(kv[D + "block_size"], 16)
        self.assertEqual(kv[D + "mask_token_id"], 201818)
        self.assertEqual(kv[D + "target_layers"], TARGETS)          # unchanged, not shifted
        self.assertEqual(kv[D + "conv_kernel"], 2)
        self.assertEqual(kv[D + "conv_group"], 16)
        self.assertEqual(kv[D + "selector_rank"], RANK)
        self.assertEqual(kv[D + "selector_top_k"], 16)
        self.assertEqual(kv[D + "sliding_window"], 2048)
        self.assertEqual(kv[D + "attention.head_count"], NHEAD)
        self.assertEqual(kv[D + "attention.head_count_kv"], NKV)
        self.assertEqual(kv[D + "attention.key_length"], HD)
        self.assertEqual(kv[D + "feed_forward_length"], FF)
        self.assertEqual(kv[D + "rope.freq_base"], 500000.0)
        self.assertEqual(kv[D + "attention.layer_norm_rms_epsilon"], 1e-5)
        self.assertEqual(kv["tokenizer.ggml.merges"], ["a b", "c d"])
        self.assertEqual(kv["tokenizer.ggml.tokens"][:16], TOKENS)
        self.assertEqual(kv["tokenizer.ggml.token_type"][:12], [1] * 12)
        self.assertEqual(kv["tokenizer.ggml.token_type"][12:16], [3] * 4)
        self.assertEqual(kv["tokenizer.ggml.token_type"][16], 5)     # an id without a token is [PADn], unused

    def test_meta(self):
        meta = self.p.meta
        self.assertEqual(meta["format"], "basalt")
        self.assertEqual(meta["version"], 2)
        self.assertEqual(meta["arch"], "museglimmer")
        self.assertEqual(meta["name"], "Muse-Glimmer-1.5-30B-INT4")
        self.assertEqual(meta["license"]["name"], "Apache License 2.0")
        self.assertEqual(meta["converter"]["tool"], "tools/convert/convert.py")
        self.assertEqual([s["path"] for s in meta["sources"]], ["model-00001-of-00001.safetensors"])
        self.assertIn("fingerprint_sha256_first_last_64mib_and_size", meta["sources"][0])
        self.assertEqual(meta["drafter"]["source"], "dr")
        self.assertEqual([f["path"] for f in meta["drafter"]["files"]], ["model.safetensors"])
        self.assertEqual(meta["checkpoint"]["dir"], "ck")
        self.assertIn("fracq4", meta["checkpoint"])

    def test_sections(self):
        names = self.p.mf.names()
        for s in ("gguf", "meta", "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                  "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"):
            self.assertIn(s, names)
            self.assertTrue(self.p.mf.verify(s), s)
        cfg = json.loads(self.p.mf.read("tokenizer/tokenizer.json"))
        self.assertEqual(cfg["pre"], "museglimmer")
        self.assertEqual(cfg["pre_patterns"], tokenizer.PRE_PATTERNS["museglimmer"])


@needs_regex
class MuseGlimmerRefusalTest(unittest.TestCase):
    """The plan and the drafter refuse checkpoints they would convert wrongly; they read headers only."""

    def plan(self, edit=None, extra=None, drop=()):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx = Fixture(d)
            if extra:
                for k, v in extra.items():
                    fx.tens[k] = v
            for k in drop:
                fx.tens.pop(k, None)
            write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)
            if edit:
                cfg = json.loads((d / "config.json").read_text())
                edit(cfg)
                (d / "config.json").write_text(json.dumps(cfg))
            return MG.Plan(C.Checkpoint(d))

    def drafter(self, base_edit=None, adv_edit=None):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ck").mkdir()
            (t / "dr").mkdir()
            Fixture(t / "ck")
            write_assistant(t / "dr", edit=adv_edit)
            ck = C.Checkpoint(t / "ck")
            if base_edit:
                cfg = json.loads((t / "ck" / "config.json").read_text())
                base_edit(cfg)
                (t / "ck" / "config.json").write_text(json.dumps(cfg))
                ck = C.Checkpoint(t / "ck")
            return MG.Drafter(t / "dr", ck)
    def test_the_fixture_plans(self):
        t = self.plan().tensors
        self.assertIn("blk.3.attn_q.weight", t)
        self.assertEqual(t["output.weight"].type_name, "FRACQ4")

    def test_vision_tensors_are_skipped(self):
        self.plan(extra={"model.vision_tower.layers.0.attn.q_proj.weight": ("BF16", (8,), b"\0" * 16)})

    def test_unknown_tensor(self):
        with self.assertRaisesRegex(S.ConvertError, "no GGUF counterpart.*new_thing"):
            self.plan(extra={"model.language_model.layers.0.self_attn.new_thing.weight": ("BF16", (2,), b"\0" * 4)})

    def test_missing_tensor(self):
        with self.assertRaisesRegex(S.ConvertError, "lacks 1 tensors.*weight_scale"):
            self.plan(drop=("model.language_model.layers.2.self_attn.v_proj.weight_scale",))

    def test_wrong_model_type(self):
        with self.assertRaisesRegex(S.ConvertError, "model_type"):
            self.plan(edit=lambda c: c.update(model_type="llama"))

    def test_wrong_text_model_type(self):
        with self.assertRaisesRegex(S.ConvertError, "muse_glimmer_text"):
            self.plan(edit=lambda c: c["text_config"].update(model_type="qwen3_text"))

    def test_wrong_eps(self):
        with self.assertRaisesRegex(S.ConvertError, "rms_norm_eps"):
            self.plan(edit=lambda c: c["text_config"].update(rms_norm_eps=1e-6))

    def test_wrong_layer_pattern(self):
        with self.assertRaisesRegex(S.ConvertError, "layer_types"):
            self.plan(edit=lambda c: c["text_config"].update(layer_types=["sliding_attention"] * LAYERS))

    def test_wrong_layer_rope_theta(self):
        with self.assertRaisesRegex(S.ConvertError, "layer_rope_theta"):
            self.plan(edit=lambda c: c["text_config"].update(layer_rope_theta=[500000.0] * LAYERS))

    def test_wrong_quantization(self):
        with self.assertRaisesRegex(S.ConvertError, "fractional_q4"):
            self.plan(edit=lambda c: c["quantization_config"].update(group_size=128))

    def test_wrong_side_shape(self):
        with self.assertRaisesRegex(S.ConvertError, "weight_scale is F16"):
            self.plan(extra={"model.language_model.layers.0.mlp.gate_proj.weight_scale":
                             ("F16", (FF, H // GROUP + 1), b"\0" * 2 * FF * (H // GROUP + 1))})

    def test_assistant_width_mismatch(self):
        with self.assertRaisesRegex(S.ConvertError, "differs from the model's"):
            self.drafter(adv_edit=lambda c: c.update(hidden_size=H + 256))

    def test_assistant_config(self):
        with self.assertRaisesRegex(S.ConvertError, "block_size"):
            self.drafter(adv_edit=lambda c: c["dflash_config"].update(block_size=8))
        with self.assertRaisesRegex(S.ConvertError, "not a DFlash2DraftModel"):
            self.drafter(adv_edit=lambda c: c.update(architectures=["OtherModel"]))
        with self.assertRaisesRegex(S.ConvertError, "target_layer_ids"):
            self.drafter(adv_edit=lambda c: c["dflash_config"].update(target_layer_ids=[1, 99]))

    def test_assistant_missing_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ck").mkdir()
            (t / "dr").mkdir()
            Fixture(t / "ck")
            ck = C.Checkpoint(t / "ck")
            write_assistant(t / "dr")
            st = t / "dr" / "model.safetensors"
            head, base = S.read_safetensors_header(st)
            data = st.read_bytes()
            tens = {k: (v["dtype"], v["shape"], data[base + v["data_offsets"][0]:base + v["data_offsets"][1]])
                    for k, v in head.items() if k != "__metadata__"}
            tens["layers.0.mystery.weight"] = ("BF16", (4,), b"\0" * 8)
            write_safetensors(st, tens)
            with self.assertRaisesRegex(S.ConvertError, "no counterpart.*mystery"):
                MG.Drafter(t / "dr", ck)
            tens.pop("layers.0.mystery.weight")
            tens.pop("layers.1.self_attn.k_proj.weight_scale")
            write_safetensors(st, tens)
            with self.assertRaisesRegex(S.ConvertError, "lacks 1 tensors.*k_proj.weight_scale"):
                MG.Drafter(t / "dr", ck)


if __name__ == "__main__":
    unittest.main()