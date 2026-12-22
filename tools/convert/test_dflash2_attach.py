"""The DFlash 2 drafter's rounding for the section: which tensors take which type, the Q8_0 bytes and the NVFP4 planes."""
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import checkpoint_experts as CE  # noqa: E402
import checkpoint_qwen35 as Q35  # noqa: E402
import dflash2_attach as D  # noqa: E402
from model_file import ModelFile, ModelWriter, undo_append  # noqa: E402
import model_sections as S  # noqa: E402


def bf16_rows(rows, cols, seed):
    w = (np.random.default_rng(seed).standard_normal((rows, cols)) * 0.02).astype(np.float32)
    return (w.view(np.uint32) >> 16).astype(np.uint16)


def planes(codes: np.ndarray, sc: np.ndarray) -> bytes:
    """NVFP4_PLANES bytes of codes [rows, K / 2] and UE4M3 scales [rows, K / 16] (nvfp4_planes.hpp's formula)."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    tiles = np.zeros(rows * cols // 16, np.uint8)
    r, q = np.meshgrid(np.arange(rows), np.arange(cols // 16), indexing="ij")
    tiles[((r // 128) * (cols // 64) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4] = sc
    return codes.tobytes() + tiles.tobytes()


class Rounding(unittest.TestCase):
    def test_types(self):
        self.assertEqual(D.stored_type("layers.0.self_attn.q_proj.weight", [2048, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("layers.3.mlp.down_proj.weight", [2048, 6144]), "Q8_0")
        self.assertEqual(D.stored_type("layers.0.self_attn.k_proj.weight", [100, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("fc.weight", [2048, 10240]), "Q8_0")
        self.assertEqual(D.stored_type("layers.1.mlp_conv.kernel_projection.weight", [512, 2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.hidden_projection.weight", [256, 2048]), "BF16")
        self.assertEqual(D.stored_type("layers.0.input_layernorm.weight", [2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.predecessor_codebook", [1024, 256]), "BF16")

    def test_q8_0(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))


class SectionTypes(unittest.TestCase):
    def test_fitting_group_takes_planes(self):
        tensors = {"layers.2.self_attn.q_proj.weight": {"shape": [256, 128]},
                   "layers.2.self_attn.k_proj.weight": {"shape": [128, 128]},
                   "layers.2.self_attn.v_proj.weight": {"shape": [128, 128]},
                   "layers.2.mlp.gate_proj.weight": {"shape": [384, 256]},
                   "layers.2.mlp.up_proj.weight": {"shape": [384, 256]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"NVFP4_PLANES"})

    def test_group_falls_back_as_a_whole(self):
        tensors = {"layers.0.self_attn.q_proj.weight": {"shape": [128, 2048]},
                   "layers.0.self_attn.k_proj.weight": {"shape": [100, 2048]},   # rows not in 128s
                   "layers.0.self_attn.v_proj.weight": {"shape": [128, 2048]},
                   "layers.0.mlp.gate_proj.weight": {"shape": [6144, 2048]},
                   "layers.0.mlp.up_proj.weight": {"shape": [6144, 96]}}         # K in 32s, not in 64s
        types = D.section_types(tensors)
        self.assertEqual([types["layers.0.self_attn." + n + "_proj.weight"] for n in "qkv"], ["Q8_0"] * 3)
        self.assertEqual([types["layers.0.mlp." + n + "_proj.weight"] for n in ("gate", "up")], ["Q8_0"] * 2)

    def test_independent_projections(self):
        tensors = {"fc.weight": {"shape": [2048, 10240]},                        # no layer prefix
                   "layers.0.self_attn.q_proj.weight": {"shape": [2048, 2048]},
                   "layers.0.self_attn.k_proj.weight": {"shape": [512, 2048]},
                   "layers.0.self_attn.v_proj.weight": {"shape": [512, 2048]},
                   "layers.0.self_attn.o_proj.weight": {"shape": [2048, 96]},    # K not in 64s
                   "layers.0.mlp.down_proj.weight": {"shape": [2048, 6240]}}    # K not in 64s
        types = D.section_types(tensors)
        self.assertEqual(types["fc.weight"], "NVFP4_PLANES")
        self.assertEqual([types["layers.0.self_attn." + n + "_proj.weight"] for n in "qkv"], ["NVFP4_PLANES"] * 3)
        self.assertEqual(types["layers.0.self_attn.o_proj.weight"], "Q8_0")
        self.assertEqual(types["layers.0.mlp.down_proj.weight"], "Q8_0")

    def test_other_tensors_stay_bf16(self):
        tensors = {"layers.1.mlp_conv.kernel_projection.weight": {"shape": [512, 2048]},
                   "layers.1.attention_conv.kernel_projection.weight": {"shape": [512, 2048]},
                   "candidate_selector.hidden_projection.weight": {"shape": [256, 2048]},
                   "layers.0.input_layernorm.weight": {"shape": [2048]},
                   "candidate_selector.predecessor_codebook": {"shape": [1024, 256]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"BF16"})

    def test_plane_shape_and_uniform_fallback(self):
        for shape in ([0, 64], [128, 0], [-128, 64], [128, -64]):
            self.assertFalse(D.nvfp4_fits(shape))
        tensors = {"layers.1.mlp.gate_proj.weight": {"shape": [128, 64]},
                   "layers.1.mlp.up_proj.weight": {"shape": [128, 48]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"BF16"})

    def test_fallback_chain(self):
        tensors = {"fc.weight": {"shape": [256, 48]},                            # K in neither 64s nor 32s
                   "layers.0.mlp.gate_proj.weight": {"shape": [256, 32]},        # K in 32s, not in 64s
                   "layers.0.mlp.up_proj.weight": {"shape": [256, 32]}}
        types = D.section_types(tensors)
        self.assertEqual(types["fc.weight"], "BF16")
        self.assertEqual([types["layers.0.mlp." + n + "_proj.weight"] for n in ("gate", "up")], ["Q8_0"] * 2)


class Nvfp4Planes(unittest.TestCase):
    def test_plane_bytes_match_the_hpp_formula(self):
        for rows, K, seed in ((128, 64, 3), (256, 128, 4)):
            raw = bf16_rows(rows, K, seed)
            blob, kind, scale = D.round_tensor("layers.0.self_attn.q_proj.weight", raw, [rows, K], "NVFP4_PLANES")
            self.assertEqual(kind, "NVFP4_PLANES")
            self.assertEqual(len(blob), rows * K // 64 * 36)
            f32 = S._bf16_to_f32(raw).reshape(rows, K)
            codes, sc, gs = CE.nvfp4_quantize(f32)
            self.assertEqual(blob, planes(codes, sc))
            self.assertEqual(scale, float(np.float32(gs)))
            self.assertEqual(scale, float(Q35.fp4q_global(float(np.abs(f32).max()))))

    def test_round_trip(self):
        rows, K = 256, 128
        raw = bf16_rows(rows, K, 5)
        blob, _, scale = D.round_tensor("fc.weight", raw, [rows, K], "NVFP4_PLANES")
        codes = np.frombuffer(blob[:rows * K // 2], np.uint8).reshape(rows, K // 2)
        r, g = np.meshgrid(np.arange(rows), np.arange(K // 16), indexing="ij")
        tiles = np.frombuffer(blob[rows * K // 2:], np.uint8)
        sc = tiles[((r // 128) * (K // 64) + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4]
        v = np.empty((rows, K), np.float64)
        v[:, 0::2], v[:, 1::2] = Q35.E2M1[codes & 15], Q35.E2M1[codes >> 4]
        recon = v * np.repeat(Q35.UE4M3[sc], 16, axis=1) * scale
        orig = S._bf16_to_f32(raw).reshape(rows, K).astype(np.float64)
        # each value lands within the E2M1 rounding step of its group's scale (a transposed plane or a wrong scale
        # would err by whole matrices, far past this)
        bound = 2.0 * np.repeat(Q35.UE4M3[sc], 16, axis=1) * scale
        self.assertTrue(np.all(np.abs(recon - orig) <= bound))

    def test_all_zeros_gets_the_scale_one(self):
        blob, kind, scale = D.round_tensor("fc.weight", np.zeros((128, 64), np.uint16), [128, 64], "NVFP4_PLANES")
        self.assertEqual((kind, scale), ("NVFP4_PLANES", 1.0))
        self.assertEqual(blob, bytes(128 * 64 // 64 * 36))


class SectionRecords(unittest.TestCase):
    def test_records(self):
        specs = [("fc.weight", 128, 64), ("layers.0.self_attn.q_proj.weight", 128, 128),
                 ("layers.0.self_attn.o_proj.weight", 128, 96),
                 ("layers.0.mlp_conv.kernel_projection.weight", 128, 128)]
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "drafter.bin"
            data, tensors = b"", {}
            for i, (name, rows, K) in enumerate(specs):
                raw = bf16_rows(rows, K, i + 1)
                tensors[name] = {"shape": [rows, K], "offset": len(data), "bytes": raw.nbytes}
                data += raw.tobytes()
            src.write_bytes(data)
            out = io.BytesIO()
            D.write_section(src, tensors, out)
            fc = tensors["fc.weight"]
            self.assertEqual((fc["type"], fc["bytes"]), ("NVFP4_PLANES", 128 * 64 // 64 * 36))
            self.assertIsInstance(fc["scale"], float)
            q = tensors["layers.0.self_attn.q_proj.weight"]
            self.assertEqual((q["type"], q["bytes"]), ("NVFP4_PLANES", 128 * 128 // 64 * 36))
            self.assertIsInstance(q["scale"], float)
            o = tensors["layers.0.self_attn.o_proj.weight"]
            self.assertEqual((o["type"], o["bytes"]), ("Q8_0", 128 * 96 // 32 * 34))
            self.assertNotIn("scale", o)
            conv = tensors["layers.0.mlp_conv.kernel_projection.weight"]
            self.assertEqual((conv["type"], conv["bytes"]), ("BF16", 128 * 128 * 2))
            self.assertNotIn("scale", conv)
            for t in tensors.values():
                self.assertEqual(t["offset"] % 256, 0)
            self.assertEqual(out.tell(), max(t["offset"] + t["bytes"] for t in tensors.values()))

    def test_q8_and_bf16_unchanged(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))
        # a shape that would fit the planes still takes stored_type's Q8_0 without a kind: the 3-arg callers are unchanged
        raw2 = bf16_rows(128, 128, 6)
        blob2, kind2, scale2 = D.round_tensor("layers.0.mlp.up_proj.weight", raw2, [128, 128])
        self.assertEqual((kind2, scale2), ("Q8_0", None))
        self.assertEqual(blob2, S.q8_0(S._bf16_to_f32(raw2)))
        norm = bf16_rows(1, 64, 7)
        self.assertEqual(D.round_tensor("layers.0.input_layernorm.weight", norm, [64]), (norm.tobytes(), "BF16", None))


class Rope(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(D.rope_theta({"rope_theta": 10000.0}), 10000.0)

    def test_rope_parameters(self):   # transformers 5
        self.assertEqual(D.rope_theta({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}), 10000.0)

    def test_refused(self):
        for cfg in ({}, {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}},
                    {"rope_theta": 1e4, "partial_rotary_factor": 0.5}):
            with self.assertRaises(SystemExit):
                D.rope_theta(cfg)

class Staged(unittest.TestCase):
    def test_read_by_name_then_removed(self):
        """The section's bytes are read back by name while the context is open (which a NamedTemporaryFile open with
        delete on close refuses on Windows), and the file is gone after it."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with D.staged_file(Path(d), ".dflash2-") as f:
                f.write(b"section bytes")
                f.close()
                with open(f.name, "rb") as r:
                    self.assertEqual(r.read(), b"section bytes")
                name = f.name
            self.assertFalse(Path(name).exists())
            with self.assertRaises(RuntimeError), D.staged_file(Path(d), ".dflash2-") as f:
                name = f.name
                raise RuntimeError
            self.assertFalse(Path(name).exists())


# the real pack's mistral5.layer_pattern: 72 sublayers (M=32, *=8, E=28, -=4); its 40 M and * entries are the mixers
# that the drafter's target_layer_ids index, not block_count's 72
M5_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def draft_config(targets, H=128, vocab=64, layers=5):
    """A DFlash2DraftModel config at the synthetic pack's widths, shaped like the released drafter's."""
    return {"hidden_size": H, "vocab_size": vocab, "num_hidden_layers": layers, "intermediate_size": H * 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "sliding_window": 512,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "partial_rotary_factor": 1.0, "is_causal": False,
            "layer_types": ["sliding_attention"] * layers, "block_size": 16,
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {"block_size": 16, "target_layer_ids": targets, "num_target_layers": 40,
                              "mask_token_id": vocab - 1, "attention_mode": "gqa", "conv_kernel_size": 2,
                              "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                              "output_multiplier": 1.0, "final_logit_softcapping": None, "projector_type": None,
                              "attention_sink_bias": False, "attention_value_scale": None}}


def draft_tensors(path, layers, H, targets):
    """Every name wanted() reads as small zero BF16 tensors; fc.weight is [H, H * targets], as the record checks it."""
    shapes = {"fc.weight": [H, H * targets], "hidden_norm.weight": [H], "norm.weight": [H],
              "candidate_selector.hidden_projection.weight": [H // 2, H],
              "candidate_selector.predecessor_codebook": [16, 32], "candidate_selector.successor_codebook": [16, 32]}
    for i in range(layers):
        p = f"layers.{i}."
        shapes |= {p + "input_layernorm.weight": [H], p + "post_attention_layernorm.weight": [H],
                   p + "self_attn.q_proj.weight": [H, H], p + "self_attn.k_proj.weight": [H, H],
                   p + "self_attn.v_proj.weight": [H, H], p + "self_attn.o_proj.weight": [H, H],
                   p + "self_attn.q_norm.weight": [32], p + "self_attn.k_norm.weight": [32],
                   p + "mlp.gate_proj.weight": [H * 2, H], p + "mlp.up_proj.weight": [H * 2, H],
                   p + "mlp.down_proj.weight": [H, H * 2], p + "attention_conv.base_kernel": [8],
                   p + "attention_conv.kernel_projection.weight": [H // 2, H], p + "mlp_conv.base_kernel": [8],
                   p + "mlp_conv.kernel_projection.weight": [H // 2, H]}
    assert set(shapes) == D.wanted(layers)
    head, data = {}, b""
    for name, shape in shapes.items():
        raw = bytes(2 * math.prod(shape))
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


class Mistral5Attach(unittest.TestCase):
    """--drafter --into: the guard names both architectures, the kv reads are per-arch, and the bound on
    target_layer_ids is the pattern's 40 mixers, not mistral5.block_count's 72."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = self.t / "p.basalt"
        self.kv = {"general.architecture": "mistral5", "mistral5.embedding_length": 128,
                   "mistral5.vocab_size": 64, "mistral5.layer_pattern": M5_PATTERN,
                   "tokenizer.ggml.tokens": [f"<t{i}>" for i in range(64)]}
        self.write_pack()
        self.d = self.t / "drafter"
        self.d.mkdir()
        self.draft([4, 12, 20, 28, 36])

    def tearDown(self):
        self.tmp.cleanup()

    def write_pack(self, kv=None):
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", b"d" * 100)
        w.add_bytes("meta", json.dumps({"gguf_kv": self.kv if kv is None else kv, "sources": []}).encode())
        w.close()

    def draft(self, targets):
        self.write_config(draft_config(targets))
        draft_tensors(self.d / "model.safetensors", 5, 128, len(targets))

    def write_config(self, cfg):
        (self.d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    def args(self, **kw):
        d = dict(into=str(self.pack), drafter=str(self.d), undo_dir=str(self.t / "undo"))
        d.update(kw)
        return type("A", (), d)()

    def test_the_drafter_joins_and_records_every_key_at_the_mixers_bound(self):
        D.add_dflash2(self.args())
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("dflash2") and m.verify("meta"))
        self.assertEqual(m.read("dense"), b"d" * 100)   # no other section moves
        rec = json.loads(m.read("meta"))["dflash2"]
        self.assertEqual(set(rec), {"section", "format", "layers", "block", "mask_token_id", "target_layers",
                                    "window", "causal", "heads", "kv_heads", "head_dim", "ff", "rope_theta", "eps",
                                    "conv_group", "rank", "top_k", "tensors", "bytes"})
        self.assertEqual(rec["target_layers"], [4, 12, 20, 28, 36])
        self.assertEqual(set(rec["tensors"]), D.wanted(5))

    def test_a_target_id_past_the_mixers_is_refused(self):
        for bad in (40, 70):    # 70 would pass the wrong bound of block_count's 72
            with self.subTest(target=bad):
                self.draft([4, 12, bad])
                with self.assertRaises(SystemExit) as e:
                    D.add_dflash2(self.args())
                self.assertIn("the target's 40 layers", str(e.exception))
                self.assertFalse((self.t / "undo").exists())

    def test_a_third_architecture_is_refused_naming_both_allowed(self):
        self.write_pack({"general.architecture": "hy4flash", "hy4flash.block_count": 24})
        with self.assertRaises(SystemExit) as e:
            D.add_dflash2(self.args())
        self.assertIn("qwen4exp", str(e.exception))
        self.assertIn("mistral5", str(e.exception))
        self.assertFalse((self.t / "undo").exists())

    def test_a_qwen4exp_pack_still_takes_the_drafter(self):
        self.write_pack({"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 128,
                         "qwen4exp.vocab_size": 64, "qwen4exp.block_count": 72})
        D.add_dflash2(self.args())
        rec = json.loads(ModelFile(str(self.pack)).read("meta"))["dflash2"]
        self.assertEqual(rec["target_layers"], [4, 12, 20, 28, 36])

    def test_vocab_without_a_token_list_takes_the_packs_own_key(self):
        self.write_pack({k: v for k, v in self.kv.items() if k != "tokenizer.ggml.tokens"})
        D.add_dflash2(self.args())
        rec = json.loads(ModelFile(str(self.pack)).read("meta"))["dflash2"]
        self.assertEqual(set(rec["tensors"]), D.wanted(5))

    def test_a_mask_token_outside_the_vocabulary_is_refused(self):
        before = self.pack.read_bytes()
        for mask in (-1, 64, 999):
            with self.subTest(mask=mask):
                cfg = draft_config([4, 12, 20, 28, 36])
                cfg["dflash_config"]["mask_token_id"] = mask
                self.write_config(cfg)
                with self.assertRaises(SystemExit) as e:
                    D.add_dflash2(self.args())
                self.assertIn("mask_token_id", str(e.exception))
                self.assertIn("[0, 64)", str(e.exception))
                self.assertFalse((self.t / "undo").exists())
        self.assertEqual(self.pack.read_bytes(), before)

    def test_an_incomplete_config_names_the_missing_key(self):
        valid = draft_config([4, 12, 20, 28, 36])
        cases = [
            ("dflash_config", None), ("num_hidden_layers", None), ("hidden_size", None),
            ("target_layer_ids", "dflash_config"), ("mask_token_id", "dflash_config"),
            ("block_size", "both"), ("sliding_window", None), ("num_attention_heads", None),
            ("num_key_value_heads", None), ("head_dim", None), ("intermediate_size", None),
            ("conv_group_size", "dflash_config"), ("selector_rank", "dflash_config"),
            ("selector_top_k", "dflash_config"),
        ]
        for key, where in cases:
            with self.subTest(key=key):
                cfg = json.loads(json.dumps(valid))
                if where is None:
                    del cfg[key]
                elif where == "dflash_config":
                    del cfg["dflash_config"][key]
                else:
                    del cfg[key]
                    del cfg["dflash_config"][key]
                self.write_config(cfg)
                with self.assertRaises(SystemExit) as e:
                    D.add_dflash2(self.args())
                self.assertNotIsInstance(e.exception, KeyError)
                self.assertIn(key, str(e.exception))
                self.assertFalse((self.t / "undo").exists())

    def test_undo_restores_the_pack_bit_for_bit(self):
        before = self.pack.read_bytes()
        D.add_dflash2(self.args())
        self.assertNotEqual(self.pack.read_bytes(), before)
        undo_append(str(self.pack), str(self.t / "undo"))
        self.assertEqual(self.pack.read_bytes(), before)
        self.assertNotIn("dflash2", ModelFile(str(self.pack)).names())

if __name__ == "__main__":
    unittest.main()
