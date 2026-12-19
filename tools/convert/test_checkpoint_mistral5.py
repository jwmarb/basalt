"""End-to-end tests for tools/convert/checkpoint_mistral5.py and verify_mistral5.py: a synthetic mini Mistral 5 release (a
six-sublayer pattern with one DeltaProduct, one sparse attention, two MoE layers and a dense MLP, an MTP block, a two-layer
vision tower, a small Tekken file) is converted with convert.py --checkpoint; the pack's sections, tensor table, bit-exact MXFP4
experts, MXFP8 roundings and tokenizer are checked, and `convert.py --verify PACK --checkpoint DIR` accepts the pack and
refuses one with a flipped byte."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import multiprocessing
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_experts as E  # noqa: E402
import checkpoint_mistral5 as M  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ENTRY, HEADER, ModelFile  # noqa: E402
import verify_mistral5 as V  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

N_BYTE_TOKENS, N_MERGED = 256, 6


def params() -> dict:
    return {
        "dim": 128, "n_layers": 6, "head_dim": 128, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
        "norm_eps": 1e-05, "vocab_size": 1000 + N_BYTE_TOKENS + N_MERGED, "tied_embeddings": False, "max_position_embeddings": 4096,
        "nope": "nope", "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": "M*EME-",
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 128, "norm_eps": 1e-06, "sharing": "off,off,off,off,off,off"},
        "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1,
                "expert_latent_dim": 64, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 256,
                           "num_hidden_layers": 2, "num_attention_heads": 2, "spatial_merge_size": 2, "hidden_size": 128,
                           "num_channels": 3, "image_size": 56, "max_image_size": 56, "patch_size": 14, "rope_theta": 10000.0},
    }


def tekken() -> dict:
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": chr(i)} for i in range(N_BYTE_TOKENS)]
    for i, pair in enumerate([b"ab", b"bc", b"abc", b"cd", b"th", b"the"][:N_MERGED]):
        vocab.append({"rank": N_BYTE_TOKENS + i, "token_bytes": base64.b64encode(pair).decode(), "token_str": pair.decode()})
    names = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "<pad>"}
    specials = [{"rank": i, "token_str": names.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(1000)]
    return {"config": {"pattern": "\\p{L}+|\\p{N}+|\\s+|[^\\s\\p{L}\\p{N}]+", "num_vocab_tokens": 1000 + len(vocab),
                       "default_vocab_size": 1000 + len(vocab), "default_num_special_tokens": 1000, "version": "v15"},
            "vocab": vocab, "special_tokens": specials, "image": {"image_patch_size": 14, "max_image_size": 56, "spatial_merge_size": 2}}


class Recorder(M.Checkpoint):
    """A Checkpoint that only notes which tensors the conversion asks for (name, dtypes, shape)."""

    def __init__(self, prm):
        self.params, self.asked = prm, {}
        self.t = {}

    def need(self, name, dtype, shape=None):
        self.asked[name] = ((dtype,) if isinstance(dtype, str) else tuple(dtype), shape)
        return None


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    header, body = {}, bytearray()
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def bf16(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def forward_nvfp4(codes: np.ndarray, scales: np.ndarray):
    """Test-local numpy port of primitive-ai's forward NVFP4 transform: (codes U8 [rows, cols/2], MXFP4 E8M0 scales
    [rows, cols/32]) -> (codes unchanged, F8_E4M3 scales [rows, cols/16], FP32 weight_scale_2, raw k offsets)."""
    rows, half = codes.shape
    cols = half * 2
    s = np.asarray(scales, dtype=np.uint8)
    assert s.shape == (rows, cols // 32), (s.shape, rows, cols)
    assert int(s.max()) < 255, "E8M0 NaN scale"
    emax = int(s.max())
    scale2 = np.float32(2.0 ** (emax - 135))
    k = s.astype(np.int32) - emax + 8             # source block exponent relative to weight_scale_2
    sc = np.zeros(s.shape, dtype=np.uint8)
    exact = (k >= -9) & (k <= 8)
    norm = exact & (k >= -6)
    sc[norm] = ((k[norm] + 7) << 3).astype(np.uint8)
    sub = exact & (k < -6)
    sc[sub] = (1 << (k[sub] + 9)).astype(np.uint8)
    return codes.copy(), np.repeat(sc, 2, axis=1), scale2, k


def _ck_array(ck, name):
    _, _, dt, shape, _ = ck.t[name]
    raw = ck.raw(name)
    dtd = {"BF16": "<u2", "F32": "<f4", "U8": np.uint8, "F8_E4M3": np.uint8}[dt]
    return np.frombuffer(raw, dtype=dtd).reshape(shape).copy()


def _rewrite_checkpoint(src: pathlib.Path, dest: pathlib.Path, edit_tensors=None, edit_params=None) -> None:
    """Copy a synthetic checkpoint, optionally editing its tensor dict and params.json before writing it again."""
    ck = M.Checkpoint(src)
    tensors = {}
    for name in ck.t:
        _, _, dt, shape, _ = ck.t[name]
        tensors[name] = (dt, _ck_array(ck, name).reshape(shape))
    if edit_tensors is not None:
        edit_tensors(tensors)
    prm = ck.params
    if edit_params is not None:
        edit_params(prm)
    names = sorted(tensors)
    half = len(names) // 2
    dest.mkdir(parents=True, exist_ok=True)
    write_safetensors(dest / "consolidated-00001-of-00002.safetensors", {n: tensors[n] for n in names[:half]})
    write_safetensors(dest / "consolidated-00002-of-00002.safetensors", {n: tensors[n] for n in names[half:]})
    (dest / "params.json").write_text(json.dumps(prm))
    shutil.copyfile(src / "tekken.json", dest / "tekken.json")


def _copy_and_flip(src: pathlib.Path, dest: pathlib.Path, off: int, xor: int = 1) -> None:
    shutil.copyfile(src, dest)
    with open(dest, "r+b") as f:
        f.seek(off)
        b = f.read(1)
        f.seek(off)
        f.write(bytes([b[0] ^ xor]))


def make_nvfp4_checkpoint(src: pathlib.Path, dest: pathlib.Path) -> None:
    """A synthetic primitive-ai NVFP4 W4A16 checkpoint from make_release's MXFP4 release: every expert matrix's
    MXFP4 scales go through forward_nvfp4 (weight_scale -> F8_E4M3 [rows, cols/16], weight_scale_2 F32 [1]); every
    other tensor is copied byte for byte and params.json gets the forward transform's quantization fields."""
    ck = M.Checkpoint(src)
    g = M.Geometry(ck.params)
    prefixes = [f"layers.{i}." for i in g.moe] + (["mtp_layers.0."] if g.mtp else [])
    tensors = {}
    consumed = set()
    for p in prefixes:
        for e in range(g.n_expert):
            for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                base = f"{p}experts.{e}.{role}"
                codes = _ck_array(ck, base + ".weight")
                scales = _ck_array(ck, base + ".weight_scale")
                codes_f, scales4, scale2, _ = forward_nvfp4(codes, scales)
                consumed.update((base + ".weight", base + ".weight_scale"))
                tensors[base + ".weight"] = ("U8", codes_f.reshape(codes.shape))
                tensors[base + ".weight_scale"] = ("F8_E4M3", scales4.reshape(rows, cols // 16))
                tensors[base + ".weight_scale_2"] = ("F32", np.array([scale2], dtype="<f4"))
    for name in sorted(ck.t):
        if name in consumed:
            continue
        _, _, dt, shape, _ = ck.t[name]
        arr = _ck_array(ck, name).reshape(shape)
        tensors[name] = (dt, arr)
    dest.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    half = len(names) // 2
    write_safetensors(dest / "consolidated-00001-of-00002.safetensors", {n: tensors[n] for n in names[:half]})
    write_safetensors(dest / "consolidated-00002-of-00002.safetensors", {n: tensors[n] for n in names[half:]})
    prm = json.loads((src / "params.json").read_text())
    prm["quantization"] = {**(prm.get("quantization") or {}),
                           "routed_experts_qformat": "nvfp4", "routed_experts_source_qformat": "mxfp4",
                           "routed_experts_block_size_in": 16, "routed_experts_scale_format": "float8_e4m3fn",
                           "routed_experts_global_scale_format": "float32"}
    prm.setdefault("converted", {})["PackNvfp4RoutedExperts"] = True
    (dest / "params.json").write_text(json.dumps(prm))
    shutil.copyfile(src / "tekken.json", dest / "tekken.json")


def expert_matrix_masks(nvroot: pathlib.Path):
    """(prefix, expert, role, rows, cols, underflow mask) for every routed expert matrix in conversion order."""
    ck = M.Checkpoint(nvroot)
    g = M.Geometry(ck.params)
    prefixes = [f"layers.{i}." for i in g.moe] + (["mtp_layers.0."] if g.mtp else [])
    out = []
    for p in prefixes:
        for e in range(g.n_expert):
            for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                base = f"{p}experts.{e}.{role}"
                codes = np.frombuffer(ck.raw(base + ".weight"), np.uint8).reshape(rows, cols // 2)
                scales4 = np.frombuffer(ck.raw(base + ".weight_scale"), np.uint8).reshape(rows, cols // 16)
                scale2 = np.frombuffer(ck.raw(base + ".weight_scale_2"), "<f4")[0]
                _, _, under = E.nvfp4_to_mxfp4(codes, scales4, scale2, return_underflow=True)
                out.append((p, e, role, rows, cols, under.reshape(-1)))
    return out


def make_release(root: pathlib.Path, rng: np.random.Generator) -> None:
    prm = params()
    g = M.Geometry(prm)
    rec = Recorder(prm)
    M.Plan(rec, g, True)
    tensors = {}
    for name, (dtypes, shape) in rec.asked.items():
        dt = dtypes[0]
        if "qscale_weight" in name:
            tensors[name] = ("F32", np.ldexp(1.0, rng.integers(-6, -3, size=shape)).astype("<f4"))
        elif dt == "BF16":
            tensors[name] = ("BF16", bf16(rng.normal(0, 0.02, size=shape)))
        else:
            tensors[name] = ("F32", (1.0 + 0.1 * rng.normal(size=shape)).astype("<f4"))
    for p in [f"layers.{i}." for i in g.moe] + ["mtp_layers.0."]:
        for e in range(g.n_expert):
            for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                tensors[f"{p}experts.{e}.{role}.weight"] = ("U8", rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8))
                tensors[f"{p}experts.{e}.{role}.weight_scale"] = ("U8", rng.integers(100, 130, size=(rows, cols // 32), dtype=np.uint8))
    names = sorted(tensors)
    root.mkdir(parents=True, exist_ok=True)
    half = len(names) // 2
    write_safetensors(root / "consolidated-00001-of-00002.safetensors", {n: tensors[n] for n in names[:half]})
    write_safetensors(root / "consolidated-00002-of-00002.safetensors", {n: tensors[n] for n in names[half:]})
    (root / "params.json").write_text(json.dumps(prm))
    (root / "tekken.json").write_text(json.dumps(tekken()))


def convert(root: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out), "--workers", "2",
                           *extra], capture_output=True, text=True, check=False)


def verify(pack: pathlib.Path, root: pathlib.Path):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(pack), "--checkpoint", str(root), "--workers", "2"],
                          capture_output=True, text=True, check=False)


@needs_regex
class TestMistral5Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        base = pathlib.Path(cls.td.name)
        cls.root, cls.out = base / "ckpt", base / "mini.basalt"
        make_release(cls.root, np.random.default_rng(5))
        cls.proc = convert(cls.root, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_converts(self):
        self.assertEqual(self.proc.returncode, 0, f"stdout:\n{self.proc.stdout}\nstderr:\n{self.proc.stderr}")

    def test_sections_meta_and_layout(self):
        mf = ModelFile(str(self.out))
        for s in ("experts", "experts.layout", "gguf", "meta", "tokenizer/vocab.json", "tokenizer/merges.txt"):
            self.assertIn(s, mf.names())
        meta = json.loads(mf.read("meta"))
        kv = meta["gguf_kv"]
        self.assertEqual((meta["arch"], kv["mistral5.block_count"], kv["mistral5.layer_pattern"]), ("mistral5", 6, "M*EME-"))
        self.assertEqual(kv["mistral5.expert_layer_count"], 2)
        self.assertEqual(kv["mistral5.vision.block_count"], 2)
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 2)
        lines = [l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        blob = 128 * (64 // 32 * 17) + 64 * (128 // 32 * 17)
        self.assertEqual(lines, [f"{i} 39 39 {i * 4 * blob} {blob}" for i in range(3)])   # two MoE layers and the MTP block's
        self.assertEqual(mf.section("experts")[1], 3 * 4 * blob)
        for n in mf.names():
            self.assertTrue(mf.verify(n), n)

    def test_experts_are_the_releases_bits(self):
        mf = ModelFile(str(self.out))
        ck = M.Checkpoint(self.root)
        raw = mf.read("experts")
        blob = 128 * (64 // 32 * 17) + 64 * (128 // 32 * 17)
        for layer, prefix in enumerate(["layers.1.", "layers.3.", "mtp_layers.0."]):
            for e in (0, 3):
                up_c = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w1.weight"), np.uint8).reshape(128, 32)
                up_s = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w1.weight_scale"), np.uint8).reshape(128, 2)
                dn_c = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w2.weight"), np.uint8).reshape(64, 64)
                dn_s = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w2.weight_scale"), np.uint8).reshape(64, 4)
                from checkpoint_experts import mxfp4_rows
                want = mxfp4_rows(up_c, up_s).tobytes() + mxfp4_rows(dn_c, dn_s).tobytes()
                at = (layer * 4 + e) * blob
                self.assertEqual(raw[at:at + blob], want, f"{prefix} expert {e}")

    def test_tensor_table_forms(self):
        meta = json.loads(ModelFile(str(self.out)).read("meta"))
        t = meta["tensors"]
        self.assertEqual((t["blk.0.gdp_in"]["type"], t["blk.0.gdp_in"]["how"]), ("MXFP8", "mxfp8_own"))
        self.assertEqual((t["blk.1.attn_qkv"]["type"], t["blk.1.attn_qkv"]["how"]), ("MXFP8", "mxfp8_release"))
        self.assertEqual(t["blk.1.attn_qkv"]["bytes"], (256 + 128 + 128) * 132)   # q rows, k, v: a 128-column row is 132 bytes
        self.assertEqual(t["output"]["type"], "MXFP8")
        self.assertEqual(t["token_embd"]["type"], "BF16")
        self.assertEqual(t["blk.0.attn_norm"]["type"], "F32")
        self.assertEqual(t["v.blk.0.attn_qkv"]["type"], "BF16")
        for name, e in t.items():
            self.assertEqual(e["offset"] % M.TENSOR_ALIGN, 0, name)

    def test_mxfp8_with_the_releases_scales(self):
        ck = M.Checkpoint(self.root)
        mf = ModelFile(str(self.out))
        meta = json.loads(mf.read("meta"))
        off = meta["tensors"]["blk.1.attn_out"]["offset"]
        w = ck.values("layers.1.attention.wo.weight")
        s = ck.values("layers.1.attention.wo.qscale_weight")
        want = M.mxfp8_scaled(w, s)
        got = mf.read("gguf")[off:off + len(want)]
        self.assertEqual(got, want)

    def test_no_vision_leaves_the_tower_out(self):
        out = pathlib.Path(self.td.name) / "novision.basalt"
        self.assertEqual(convert(self.root, out, "--no-vision").returncode, 0)
        meta = json.loads(ModelFile(str(out)).read("meta"))
        self.assertFalse(any(n.startswith("v.") for n in meta["tensors"]))
        self.assertNotIn("mistral5.vision.block_count", meta["gguf_kv"])

    def test_verify_accepts_the_pack(self):
        r = verify(self.out, self.root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)

    def test_verify_refuses_a_flipped_byte_in_each_section_kind(self):
        mf = ModelFile(str(self.out))
        for section, at in (("experts", 100), ("gguf", mf.section("gguf")[1] - 5), ("tokenizer/vocab.json", 10)):
            with self.subTest(section=section):
                bad = pathlib.Path(self.td.name) / "bad.basalt"
                shutil.copyfile(self.out, bad)
                off = mf.section(section)[0] + at
                with open(bad, "r+b") as f:
                    f.seek(off)
                    b = f.read(1)
                    f.seek(off)
                    f.write(bytes([b[0] ^ 1]))
                r = verify(bad, self.root)
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn("FAIL", r.stdout)

    def test_verify_refuses_another_release(self):
        other = pathlib.Path(self.td.name) / "other"
        make_release(other, np.random.default_rng(6))
        r = verify(self.out, other)
        self.assertNotEqual(r.returncode, 0)



class TestNvfp4Inverse(unittest.TestCase):
    def test_pow2_decoders(self):
        for k in range(-9, 9):
            if k >= -6:
                byte = (k + 7) << 3
            else:
                byte = 1 << (k + 9)
            self.assertEqual(E.e4m3_pow2_log2(byte), k, hex(byte))
        for bad in (0x00, 0x80, 0x89, 0x7F, 0x49, 0x81):
            with self.assertRaises(S.ConvertError):
                E.e4m3_pow2_log2(bad)
        for k in (-126, -20, 0, 1, 127):
            self.assertEqual(E.f32_pow2_exponent(np.float32(2.0 ** k)), k)
        for k in (-149, -140, -127):
            self.assertEqual(E.f32_pow2_exponent(np.float32(2.0 ** k)), k)
        for bad in (0.0, -0.0, -1.0, 3.0, np.float32(1.5), np.float32(np.inf), np.float32(np.nan), 1e300):
            with self.assertRaises(S.ConvertError):
                E.f32_pow2_exponent(bad)

    def test_nvfp4_inverse_rejects_bad_inputs(self):
        codes = np.zeros((2, 32), dtype=np.uint8)
        _, scales4, scale2, _ = forward_nvfp4(codes, np.full((2, 2), 128, dtype=np.uint8))
        for bad_codes in (codes.astype(np.int8), codes.astype(np.int16), codes.reshape(-1), codes.reshape(1, 2, -1)):
            with self.assertRaises(S.ConvertError):
                E.nvfp4_to_mxfp4(bad_codes, scales4, scale2)
        with self.assertRaises(S.ConvertError):
            E.nvfp4_to_mxfp4(np.zeros((2, 20), dtype=np.uint8), np.zeros((2, 3), dtype=np.uint8), scale2)
        for bad_scales in (scales4.astype(np.int8), scales4[:, :2], np.zeros((2, 8), dtype=np.uint8),
                           np.zeros((1, 4), dtype=np.uint8)):
            with self.assertRaises(S.ConvertError):
                E.nvfp4_to_mxfp4(codes, bad_scales, scale2)
        # tiny subnormal weight_scale_2: 2^-140 gives emax -5
        with self.assertRaises(S.ConvertError):
            E.nvfp4_to_mxfp4(codes, scales4, np.float32(2.0 ** -140))
        # too large for FP32: struct.pack OverflowError wrapped as ConvertError
        with self.assertRaises(S.ConvertError):
            E.nvfp4_to_mxfp4(codes, scales4, 1e300)

    def test_nvfp4_inverse_round_trip(self):
        rng = np.random.default_rng(11)
        for emax in (120, 135, 150, 200):
            with self.subTest(emax=emax):
                rows, cols = 4, 64
                scales = np.array([[emax, emax - 1], [emax - 17, emax - 18],
                                   [emax - 9, emax - 25], [emax - 3, emax - 16]], dtype=np.uint8)
                # every nibble 0..15 appears in both low and high positions
                codes = (np.arange(rows * cols // 2, dtype=np.uint8).reshape(rows, cols // 2) * np.uint8(17))
                codes = (codes + rng.integers(0, 16, size=codes.shape, dtype=np.uint8)).astype(np.uint8)
                codes[0, :16] = np.arange(16, dtype=np.uint8) | (np.arange(15, -1, -1, dtype=np.uint8) << 4)
                codes_f, scales4, scale2, k = forward_nvfp4(codes, scales)
                self.assertEqual(scales4.shape, (rows, cols // 16))
                self.assertTrue(np.array_equal(scales4[:, 0::2], scales4[:, 1::2]))
                out_c, out_s, under = E.nvfp4_to_mxfp4(codes_f, scales4, scale2, return_underflow=True)
                expect_under = k < -9
                self.assertTrue(np.array_equal(under, expect_under))
                exact = ~expect_under
                self.assertTrue(np.array_equal(out_s[exact], scales[exact]))
                self.assertTrue(np.array_equal(out_c.reshape(rows, cols // 32, 16)[exact],
                                               codes.reshape(rows, cols // 32, 16)[exact]))
                if expect_under.any():
                    self.assertTrue((out_s[expect_under] == 127).all())
                    self.assertTrue((out_c.reshape(rows, cols // 32, 16)[expect_under] == 0).all())

        # rejections from anything the forward transform cannot produce
        codes = np.zeros((2, 32), dtype=np.uint8)
        scales = np.full((2, 2), 135, dtype=np.uint8)
        codes_f, scales4, scale2, k = forward_nvfp4(codes, scales)
        bad_pairs = scales4.copy()
        bad_pairs[0, 1] = 0x70
        with self.assertRaises(S.ConvertError):
            E.nvfp4_to_mxfp4(codes_f, bad_pairs, scale2)
        for bad_scale in (0x49, 0x7F, 0x81):
            bad_nonpow2 = np.full_like(scales4, bad_scale)
            with self.assertRaises(S.ConvertError):
                E.nvfp4_to_mxfp4(codes_f, bad_nonpow2, scale2)
        for bad_s2 in (0.0, -1.0, 3.0, np.float32(np.inf), np.float32(np.nan), np.float32(2.0 ** 120)):
            with self.assertRaises(S.ConvertError):
                E.nvfp4_to_mxfp4(codes_f, scales4, bad_s2)
        # e below 0 (emax < 17 with the smallest exact subnormal scale)
        small = np.full_like(scales4, 0x01)
        with self.assertRaises(S.ConvertError):
            E.nvfp4_to_mxfp4(codes_f, small, np.float32(2.0 ** (10 - 135)))
        # e > emax (exercised directly by a table entry above the E4M3 range; no valid E4M3 byte reaches it today)
        bad_lut = E._E4M3_K.copy()
        bad_lut[0x78] = 9
        with mock.patch.object(E, "_E4M3_K", bad_lut):
            with self.assertRaises(S.ConvertError):
                E.nvfp4_to_mxfp4(codes_f, scales4, scale2)


class TestNvfp4Checkpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        base = pathlib.Path(cls.td.name)
        cls.release, cls.nvroot = base / "ckpt", base / "nvckpt"
        cls.rel_pack, cls.nv_pack = base / "mini.basalt", base / "mini-nvfp4.basalt"
        make_release(cls.release, np.random.default_rng(5))
        make_nvfp4_checkpoint(cls.release, cls.nvroot)
        cls.rel_proc = convert(cls.release, cls.rel_pack)
        cls.nv_proc = convert(cls.nvroot, cls.nv_pack)
        cls.masks = expert_matrix_masks(cls.nvroot)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def _block_counts(self):
        mf = ModelFile(str(self.nv_pack))
        rmf = ModelFile(str(self.rel_pack))
        raw = mf.read("experts")
        rel = rmf.read("experts")
        self.assertEqual(len(raw), len(rel))
        conv = bytes([127]) + bytes(16)
        under_total = differing = 0
        at = 0
        first_non_under = None
        block_no = 0
        for p, e, role, rows, cols, mask in self.masks:
            n = mask.size
            for i in range(n):
                b = raw[at + i * 17:at + (i + 1) * 17]
                r = rel[at + i * 17:at + (i + 1) * 17]
                if mask[i]:
                    self.assertEqual(b, conv, f"{p} expert {e} {role} underflow block {i}")
                    under_total += 1
                    if r != conv:
                        differing += 1
                else:
                    self.assertEqual(b, r, f"{p} expert {e} {role} block {i}")
                    if first_non_under is None:
                        first_non_under = block_no
                block_no += 1
            at += n * 17
        self.assertEqual(at, len(raw))
        return under_total, differing, first_non_under

    def _nv_experts(self):
        ck = M.Checkpoint(self.nvroot)
        g = M.Geometry(ck.params)
        return ck, g, M.Experts(ck, g)

    def _first_block(self, under: bool) -> int:
        at = 0
        for *_, mask in self.masks:
            hit = np.flatnonzero(mask if under else ~mask)
            if hit.size:
                return at + int(hit[0])
            at += mask.size
        raise AssertionError("no such block")

    def test_nvfp4_converts_and_verifies(self):
        self.assertEqual(self.rel_proc.returncode, 0, self.rel_proc.stdout + self.rel_proc.stderr)
        self.assertEqual(self.nv_proc.returncode, 0, self.nv_proc.stdout + self.nv_proc.stderr)
        meta = json.loads(ModelFile(str(self.nv_pack)).read("meta"))
        self.assertIn("experts_nvfp4", meta["checkpoint"])
        self.assertNotIn("experts_mxfp4", meta["checkpoint"])
        self.assertIn("E4M3 scale 0", meta["checkpoint"]["experts_nvfp4"])
        self.assertEqual(meta["checkpoint"]["experts_nvfp4"],
                         "NVFP4 W4A16 (E2M1, F8_E4M3 per 16, FP32 per matrix) inverted bit-exact to ggml MXFP4 "
                         "type 39; source blocks with E4M3 scale 0 are zero codes at UE8M0 127")
        under_total, _, _ = self._block_counts()
        self.assertGreater(under_total, 0)
        self.assertIn(f"{under_total} underflow blocks", self.nv_proc.stdout)
        r = verify(self.nv_pack, self.nvroot)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)
        self.assertIn(f"{under_total} underflow blocks", r.stdout)

    def test_verify_release_cross_check(self):
        self.assertEqual(self.nv_proc.returncode, 0, self.nv_proc.stdout + self.nv_proc.stderr)
        expected_under, expected_diff, first_non_under = self._block_counts()
        self.assertGreater(expected_under, 0)
        self.assertGreater(expected_diff, 0)
        r = subprocess.run([sys.executable, str(HERE / "verify_mistral5.py"), str(self.nv_pack),
                            "--checkpoint", str(self.nvroot), "--release-pack", str(self.rel_pack),
                            "--workers", "2"], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)
        self.assertIn(f"{expected_under} underflow blocks, {expected_diff} differ from the release", r.stdout)
        # convert.py --verify forwards --release-pack to the same cross-check
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(self.nv_pack),
                            "--checkpoint", str(self.nvroot), "--release-pack", str(self.rel_pack),
                            "--workers", "2"], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"{expected_under} underflow blocks, {expected_diff} differ from the release", r.stdout)
        # --release-pack is refused for MXFP4 input
        r = subprocess.run([sys.executable, str(HERE / "verify_mistral5.py"), str(self.rel_pack),
                            "--checkpoint", str(self.release), "--release-pack", str(self.nv_pack),
                            "--workers", "2"], capture_output=True, text=True, check=False)
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        # direct cross-check reports the same counts
        ck, g, experts = self._nv_experts()
        with multiprocessing.Pool(2) as pool:
            got = V.cross_check_release(ModelFile(str(self.nv_pack)), ModelFile(str(self.rel_pack)),
                                         ck, g, experts, pool)
        self.assertEqual(got, (expected_under, expected_diff))
        # a flipped non-underflow block fails the cross-check
        bad = pathlib.Path(self.td.name) / "flipped.basalt"
        mf = ModelFile(str(self.nv_pack))
        off, _ = mf.section("experts")
        _copy_and_flip(self.nv_pack, bad, off + first_non_under * 17 + 3)
        with multiprocessing.Pool(2) as pool:
            with self.assertRaises(S.ConvertError):
                V.cross_check_release(ModelFile(str(bad)), ModelFile(str(self.rel_pack)), ck, g, experts, pool)
        # a release pack with a flipped non-underflow block makes verify fail the cross-check
        bad_rel = pathlib.Path(self.td.name) / "release-flipped.basalt"
        rel_off, _ = ModelFile(str(self.rel_pack)).section("experts")
        _copy_and_flip(self.rel_pack, bad_rel, rel_off + first_non_under * 17 + 3)
        self.assertFalse(V.verify(str(self.nv_pack), str(self.nvroot), 2, str(bad_rel)))

    def test_dialect_rejections_name_the_tensor(self):
        rows, cols = 128, 64   # layers.1.experts.*.w1: ff_exp x latent
        base = "layers.1.experts.0.w1"
        mixed_base = "layers.1.experts.1.w1"

        def mixed(t):
            t[f"{mixed_base}.weight_scale"] = ("U8", np.zeros((rows, cols // 32), np.uint8))
            del t[f"{mixed_base}.weight_scale_2"]

        def s2_beside(t):
            t[f"{base}.weight_scale"] = ("U8", np.zeros((rows, cols // 32), np.uint8))

        def unknown_scale(t):
            t[f"{base}.weight_scale"] = ("F32", np.zeros((rows, cols // 32), np.float32))

        def missing_scale(t):
            del t[f"{base}.weight_scale"]

        cases = (
            ("mixed", mixed, f"{mixed_base}.weight_scale"),
            ("s2-beside-mxfp4", s2_beside, f"{base}.weight_scale_2"),
            ("unknown-scale", unknown_scale, f"{base}.weight_scale"),
            ("missing-scale", missing_scale, f"{base}.weight_scale"),
        )
        for label, edit, offending in cases:
            with self.subTest(case=label):
                dest = pathlib.Path(self.td.name) / f"dialect-{label}"
                _rewrite_checkpoint(self.nvroot, dest, edit_tensors=edit)
                ck = M.Checkpoint(dest)
                with self.assertRaises(S.ConvertError) as cm:
                    M.Experts(ck, M.Geometry(ck.params))
                self.assertIn(offending, str(cm.exception))

    def test_qformat_mismatch_warns_and_tensors_decide(self):
        cases = ((self.release, "nvfp4", "mxfp4"), (self.nvroot, "mxfp4", "nvfp4"))
        for i, (src, q, dialect) in enumerate(cases):
            with self.subTest(src=src.name):
                dest = pathlib.Path(self.td.name) / f"qformat-{i}"

                def edit_params(prm, q=q):
                    prm.setdefault("quantization", {})["routed_experts_qformat"] = q

                _rewrite_checkpoint(src, dest, edit_params=edit_params)
                ck = M.Checkpoint(dest)
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    got = M.Experts(ck, M.Geometry(ck.params)).dialect
                self.assertEqual(got, dialect)
                self.assertIn("warning:", err.getvalue())
                self.assertIn(repr(q), err.getvalue())
                self.assertIn(dialect, err.getvalue())

    def test_cross_check_rejects_same_file_and_bad_release(self):
        ck, g, experts = self._nv_experts()
        nv = ModelFile(str(self.nv_pack))
        td = pathlib.Path(self.td.name)
        same_contents = td / "nv-copy-as-release.basalt"
        shutil.copyfile(self.nv_pack, same_contents)
        no_mxfp4 = td / "rel-no-mxfp4.basalt"
        shutil.copyfile(self.rel_pack, no_mxfp4)
        mf = ModelFile(str(self.rel_pack))
        off, _ = mf.section("meta")
        raw = mf.read("meta")
        patched = raw.replace(b'"experts_mxfp4"', b'"experts_mxfpX"')
        self.assertNotEqual(patched, raw)
        self.assertEqual(len(patched), len(raw))
        with open(no_mxfp4, "r+b") as f:
            f.seek(off)
            f.write(patched)
        with multiprocessing.Pool(2) as pool:
            for release in (same_contents, no_mxfp4):
                with self.subTest(release=release.name):
                    with self.assertRaises(S.ConvertError) as cm:
                        V.cross_check_release(nv, ModelFile(str(release)), ck, g, experts, pool)
                    self.assertIn("MXFP4 release pack", str(cm.exception))
            with self.assertRaises(S.ConvertError) as cm:
                V.cross_check_release(nv, ModelFile(str(self.nv_pack)), ck, g, experts, pool)
            self.assertIn("same file", str(cm.exception))
        with self.assertRaises(S.ConvertError):
            V.verify(str(self.nv_pack), str(self.nvroot), 2, str(self.nv_pack))

    def test_cross_check_rejects_corrupted_underflow_layout_and_sizes(self):
        ck, g, experts = self._nv_experts()
        td = pathlib.Path(self.td.name)
        mf = ModelFile(str(self.nv_pack))
        nv_off, _ = mf.section("experts")
        # underflow convention violation: a non-zero code byte in a candidate underflow block
        under_block = self._first_block(True)
        bad_under = td / "underflow-corrupt.basalt"
        _copy_and_flip(self.nv_pack, bad_under, nv_off + under_block * 17 + 3)
        with multiprocessing.Pool(2) as pool:
            with self.assertRaises(S.ConvertError) as cm:
                V.cross_check_release(ModelFile(str(bad_under)), ModelFile(str(self.rel_pack)), ck, g, experts, pool)
            self.assertIn("underflow block", str(cm.exception))
        # layout mismatch
        lay_off, _ = mf.section("experts.layout")
        bad_layout = td / "layout-bad.basalt"
        _copy_and_flip(self.nv_pack, bad_layout, lay_off + 1)
        with multiprocessing.Pool(2) as pool:
            with self.assertRaises(S.ConvertError) as cm:
                V.cross_check_release(ModelFile(str(bad_layout)), ModelFile(str(self.rel_pack)), ck, g, experts, pool)
            self.assertIn("experts.layout differs", str(cm.exception))
        # experts section size mismatch (patch the header entry's bytes field)
        bad_size = td / "size-bad.basalt"
        shutil.copyfile(self.nv_pack, bad_size)
        i = mf.names().index("experts")
        new_size = mf.section("experts")[1] - 17
        with open(bad_size, "r+b") as f:
            f.seek(HEADER.size + i * ENTRY.size + 72)
            f.write(struct.pack("<Q", new_size))
        with multiprocessing.Pool(2) as pool:
            with self.assertRaises(S.ConvertError) as cm:
                V.cross_check_release(ModelFile(str(bad_size)), ModelFile(str(self.rel_pack)), ck, g, experts, pool)
            self.assertIn("experts sizes differ", str(cm.exception))
        # candidate dialect is not NVFP4 (the CLI guard is separate)
        rck = M.Checkpoint(self.release)
        rg = M.Geometry(rck.params)
        rex = M.Experts(rck, rg)
        with multiprocessing.Pool(2) as pool:
            with self.assertRaises(S.ConvertError) as cm:
                V.cross_check_release(ModelFile(str(self.nv_pack)), ModelFile(str(self.rel_pack)), rck, rg, rex, pool)
            self.assertIn("not MXFP4", str(cm.exception))
        # candidate meta lacks experts_nvfp4 (a release pack as candidate, distinct file)
        no_nv = td / "rel-as-candidate.basalt"
        shutil.copyfile(self.rel_pack, no_nv)
        with multiprocessing.Pool(2) as pool:
            with self.assertRaises(S.ConvertError) as cm:
                V.cross_check_release(ModelFile(str(no_nv)), ModelFile(str(self.rel_pack)), ck, g, experts, pool)
            self.assertIn("not an NVFP4 checkpoint pack", str(cm.exception))

if __name__ == "__main__":
    unittest.main()
