"""checkpoint.py on a Qwen4-MoE checkpoint at the geometry of the tiny reference models (transformers' Qwen4MoeConfig, see
testdata/qwen4moe_tiny.json): every tensor of the config, built from qwen4moe_spec, goes through the same readers as
Flash-Next's. The checkpoint stores BF16 dense tensors and NVFP4 experts, the layout of NVIDIA's exports.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen4moe.py'"""
import json
import multiprocessing
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import bf16, write_safetensors  # noqa: E402

FIXTURE = json.loads((Path(__file__).resolve().parent / "testdata" / "qwen4moe_tiny.json").read_text())
PREFIX = "model.language_model."


def build(d: Path, variant: str = "base", seed: int = 0, drop=(), experts: str = "nvfp4",
          table: str = "bf16", mtp: bool = False, vision: bool = False):
    """Writes the variant's checkpoint (config, tokenizer, one shard) and returns (spec, values of the BF16 tensors).
    `experts`: "nvfp4" (random codes), "bf16" (per-expert BF16 matrices) or "fused" (transformers' fused BF16 tensors);
    the BF16 experts' values are in the returned dict.
    `table`: the n-gram table as BF16 shards ("bf16") or as FP8 shards with one per-tensor scale, whose dtype the
    suffix names ("fp8-bf16", "fp8-f32"). `mtp` adds a draft layer (transformers' fused expert matrices) and `vision`
    suffix names ("fp8-bf16", "fp8-f32", "fp8-f16", the last to be refused). `mtp` adds a draft layer (transformers'
    fused expert matrices) and `vision` a Qwen3-VL tower: the two sections a released Qwen4 checkpoint carries beside
    the language model."""
    cfg = FIXTURE[variant]["config"]
    spec = Q.Spec.from_text_config(cfg)
    rng = np.random.default_rng(seed)
    tens, vals = {}, {}
    ple_stems = {PREFIX + f"layers.{l}.ple.ple_embedding." for l in spec.ple_layers}
    for name, shape in spec.tensors().items():
        if name in drop:
            continue
        if ".mlp.experts." in name and experts != "nvfp4":
            x = (rng.integers(-64, 64, size=shape) / 512).astype(np.float32)
            vals[name] = x
            if experts == "bf16":
                tens[name] = ("BF16", shape, bf16(x).tobytes())
        elif ".mlp.experts." in name:
            rows, cols = shape
            p = name[:-len("weight")]
            tens[p + "weight"] = ("U8", (rows, cols // 2), rng.integers(0, 256, (rows, cols // 2), np.uint8).tobytes())
            tens[p + "weight_scale"] = ("F8_E4M3", (rows, cols // 16), rng.integers(1, 0x70, (rows, cols // 16), np.uint8).tobytes())
            tens[p + "weight_scale_2"] = ("F32", (), np.float32(0.01).tobytes())
        elif table != "bf16" and ".ngram_embedding.shard_" in name:
            rows, cols = shape
            # E4M3 codes below the NaN pair, so the table decodes: the converter refuses a non-finite value
            tens[name] = ("F8_E4M3", (rows, cols), rng.integers(0, 0x7B, (rows, cols), np.uint8).tobytes())
        elif any(name.startswith(x) for x in ple_stems) and name.rsplit(".", 1)[1] in (
                "layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            layer = int(name[len(PREFIX + "layers."):].split(".")[0])
            t = spec.ple_layers.index(layer)
            x = {"layer_multipliers": spec.ple_multipliers(t), "ngram_heads_vocab_sizes": spec.ple_head_vocab(t)[0],
                 "ngram_heads_offsets": spec.ple_head_vocab(t)[1]}[name.rsplit(".", 1)[1]]
            tens[name] = ("I64", shape, np.array(x, "<i8").tobytes())
        else:
            x = (rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
            vals[name] = x
            tens[name] = ("BF16", shape, bf16(x).tobytes())
    if experts == "fused":
        for l in range(spec.layers):
            p = PREFIX + f"layers.{l}.mlp.experts."
            gu = np.stack([np.concatenate([vals[f"{p}{e}.gate_proj.weight"], vals[f"{p}{e}.up_proj.weight"]]) for e in range(spec.experts)])
            dn = np.stack([vals[f"{p}{e}.down_proj.weight"] for e in range(spec.experts)])
            tens[p + "gate_up_proj"] = ("BF16", gu.shape, bf16(gu).tobytes())
            tens[p + "down_proj"] = ("BF16", dn.shape, bf16(dn).tobytes())
    if table != "bf16":     # one scale for the whole table, of the named dtype
        for l in spec.ple_layers:
            stem = PREFIX + f"layers.{l}.ple.ple_embedding.ngram_embedding."
            dt, raw = (("BF16", bf16(np.array([PLE_SCALE], np.float32))) if table == "fp8-bf16" else
                       ("F32", np.array([PLE_SCALE], "<f4")) if table == "fp8-f32" else
                       ("F16", np.array([PLE_SCALE], "<f2")))
            tens[stem + "weight_scale"] = (dt, [1], raw.tobytes())
    if mtp:
        tens.update(mtp_tensors(spec, rng))
    if vision:
        tens.update(vision_tensors(spec.hidden, rng))
    write_safetensors(d / "model-00001-of-00001.safetensors", tens)
    cfg = dict(cfg)
    conf = {"text_config": cfg, "image_token_id": 7, "model_type": "qwen4_moe"}
    if vision:
        conf["vision_config"] = {"model_type": "qwen4_moe_vision", "depth": VISION_DEPTH, "hidden_size": VISION_H,
                                 "intermediate_size": VISION_FF, "num_heads": VISION_HEADS, "patch_size": 16,
                                 "temporal_patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": spec.hidden,
                                 "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": []}
        (d / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    (d / "config.json").write_text(json.dumps(conf))
    return spec, vals


PLE_SCALE = 2.0 ** -6     # the n-gram table's per-tensor scale, as the FP8 variants store it (exact in BF16)
VISION_DEPTH, VISION_H, VISION_FF, VISION_HEADS = 2, 1152, 4304, 16


def mtp_tensors(spec, rng):
    """A draft layer as transformers saves it (Qwen4's released checkpoints): every projection by name and the experts
    in the fused gate_up_proj / down_proj pair, one layer at the model's own widths."""
    t = {"mtp.fc_embedding.weight": (spec.hidden, spec.hidden), "mtp.fc_hidden.weight": (spec.hidden, spec.hidden),
         "mtp.pre_fc_norm_embedding.weight": (spec.hidden,), "mtp.pre_fc_norm_hidden.weight": (spec.hc_dim,),
         "mtp.layers.0.mlp.experts.gate_up_proj": (spec.experts, 2 * spec.moe_ff, spec.hidden),
         "mtp.layers.0.mlp.experts.down_proj": (spec.experts, spec.hidden, spec.moe_ff)}
    for pfx, inject in (("mtp.hyper_connection_mixer.", False), ("mtp.layers.0.attn_hyper_connection.", True),
                        ("mtp.layers.0.mlp_hyper_connection.", True)):
        t.update(spec.hc_tensors(pfx, inject=inject))
    t.update({"mtp.layers.0." + k: v for k, v in spec.mixer_tensors(Q.QSA).items()})
    t.update({"mtp.layers.0." + k: v for k, v in spec.moe_tensors().items() if ".experts." not in k})
    return {n: ("BF16", s, bf16((rng.integers(-64, 64, size=s) / 64).astype(np.float32)).tobytes())
            for n, s in t.items()}


def vision_tensors(out_hidden, rng):
    """A small Qwen3-VL tower (the shape Qwen4 releases carry, `model.visual.*`), projecting to `out_hidden`."""
    h, ff = VISION_H, VISION_FF
    t = {"model.visual.patch_embed.proj.weight": (h, 3, 2, 16, 16), "model.visual.patch_embed.proj.bias": (h,),
         "model.visual.pos_embed.weight": (2304, h),
         "model.visual.merger.linear_fc1.weight": (4 * h, 4 * h), "model.visual.merger.linear_fc1.bias": (4 * h,),
         "model.visual.merger.linear_fc2.weight": (out_hidden, 4 * h), "model.visual.merger.linear_fc2.bias": (out_hidden,),
         "model.visual.merger.norm.weight": (h,), "model.visual.merger.norm.bias": (h,)}
    for l in range(VISION_DEPTH):
        p = f"model.visual.blocks.{l}."
        t.update({p + "attn.qkv.weight": (3 * h, h), p + "attn.qkv.bias": (3 * h,),
                  p + "attn.proj.weight": (h, h), p + "attn.proj.bias": (h,),
                  p + "mlp.linear_fc1.weight": (ff, h), p + "mlp.linear_fc1.bias": (ff,),
                  p + "mlp.linear_fc2.weight": (h, ff), p + "mlp.linear_fc2.bias": (h,),
                  p + "norm1.weight": (h,), p + "norm1.bias": (h,),
                  p + "norm2.weight": (h,), p + "norm2.bias": (h,)})
    return {n: ("BF16", s, bf16((rng.integers(-64, 64, size=s) / 64).astype(np.float32)).tobytes())
            for n, s in t.items()}


def tokenizer_files(d: Path, vocab: int, compat: bool = False, template: str | None = None,
                    ignore_merges: bool = False):
    """The checkpoint's tokenizer files. With `compat`, the Hugging Face tokenizer (and the chat template) sit in
    tokenizer-compat/ and the root's names hold the stub a download tool leaves: Qwen4's root tokenizer.json is
    tiktoken's, which this converter does not read. Qwen4's compat tokenizer sets `ignore_merges`."""
    tokens = {chr(0x100 + i): i for i in range(vocab - 3)}
    added = [{"id": vocab - 3 + i, "content": c, "special": True} for i, c in enumerate(("<|end|>", "<|a|>", "<|b|>"))]
    tj = {"model": {"type": "BPE", "vocab": tokens, "merges": [], "ignore_merges": ignore_merges},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}, {"type": "ByteLevel"}]},
          "added_tokens": added}
    tcfg = json.dumps({"eos_token": "<|end|>", "pad_token": "<|end|>", "add_bos_token": False})
    if not compat:
        (d / "tokenizer.json").write_text(json.dumps(tj))
        (d / "tokenizer_config.json").write_text(tcfg)
        if template is not None:
            (d / "chat_template.jinja").write_text(template)
        return
    (d / "tokenizer-compat").mkdir(exist_ok=True)
    (d / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps(tj))
    (d / "tokenizer-compat" / "tokenizer_config.json").write_text(tcfg)
    (d / "tokenizer.json").write_text("Entry not found")
    (d / "tokenizer_config.json").write_text(tcfg)
    if template is not None:
        (d / "tokenizer-compat" / "chat_template.jinja").write_text(template)
        (d / "chat_template.jinja").write_text("Entry not found")


class Qwen4MoeCheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.spec, self.v = build(self.d)
        self.ck = C.Checkpoint(self.d)

    def dense(self, **kw):
        return C.CheckpointDense(self.ck, **kw)

    def test_every_dense_tensor_is_read_and_the_set_is_complete(self):
        dn = self.dense()
        s = self.spec
        self.assertEqual(dn.tensors["blk.3.attn_q.weight"].ne, [s.hidden, s.q_rows])
        self.assertEqual(dn.tensors["blk.0.attn_qkv.weight"].ne, [s.hidden, s.gdn_conv_channels])
        self.assertEqual(dn.tensors["blk.3.indexer.k_proj.weight"].ne, [s.hidden, s.idx_dim])
        self.assertEqual(dn.tensors["blk.3.indexer.q_proj.weight"].ne, [s.hidden, s.idx_heads * s.idx_dim])
        self.assertNotIn("blk.0.attn_q.weight", dn.tensors)
        self.assertNotIn("blk.3.attn_qkv.weight", dn.tensors)
        self.assertIn("blk.0.ple_key.weight", dn.tensors)
        self.assertNotIn("blk.1.ple_key.weight", dn.tensors)

    def test_missing_qsa_tensor_is_refused(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, drop=(PREFIX + "layers.3.self_attn.indexer.index_qk_proj.weight",))
        with self.assertRaisesRegex(S.ConvertError, "indexer.k_proj"):
            C.CheckpointDense(C.Checkpoint(d))

    def test_gdn_heads_follow_the_tiny_geometry(self):
        s = self.spec
        dn = self.dense(q6k=False)
        L = PREFIX + "layers.0.linear_attn."
        heads = S.gdn_block_source(s.gdn_v_heads, s.gdn_k_heads)
        np.testing.assert_array_equal(heads, [0, 2, 1, 3])      # value head h meets key head h % 2, the checkpoint has k * 2 + r
        self.assertEqual(dn.bytes("blk.0.ssm_alpha.weight").tobytes(), bf16(self.v[L + "in_proj_a.weight"][heads]).tobytes())
        a = self.v[L + "A_log"]
        np.testing.assert_array_equal(dn.bytes("blk.0.ssm_a").view("<f4"),
                                      (-np.exp(a.astype(np.float64))).astype(np.float32)[heads])
        first = 2 * s.gdn_key_width
        conv = self.v[L + "conv1d.weight"][:, 0, :]
        np.testing.assert_array_equal(dn.bytes("blk.0.ssm_conv1d.weight").view("<f4").reshape(-1, s.gdn_conv),
                                      conv[S.gdn_index(s.gdn_conv_channels, first, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)])
        with multiprocessing.Pool(2) as pool:
            z = b"".join(dn.chunks("blk.0.attn_gate.weight", pool))
            o = b"".join(dn.chunks("blk.0.ssm_out.weight", pool))
            qkv = b"".join(dn.chunks("blk.0.attn_qkv.weight", pool))
        idx = S.gdn_index(s.gdn_value_width, 0, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)
        self.assertEqual(z, S.q8_0(self.v[L + "in_proj_z.weight"][idx].reshape(-1)))
        self.assertEqual(o, S.q8_0(np.ascontiguousarray(self.v[L + "out_proj.weight"][:, idx]).reshape(-1)))
        rows = S.gdn_index(s.gdn_conv_channels, first, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)
        self.assertEqual(qkv, S.q8_0(self.v[L + "in_proj_qkv.weight"][rows].reshape(-1)))

    def test_experts_are_repacked(self):
        ex = C.CheckpointExperts(self.ck)
        s = self.spec
        self.assertEqual((ex.n_layers, ex.n_expert), (s.layers, s.experts))
        with multiprocessing.Pool(2) as pool:
            blob = b"".join(ex.chunks(pool, group=s.experts))
        self.assertEqual(len(blob), ex.total)

    def test_metadata(self):
        tokenizer_files(self.d, s_vocab := self.spec.vocab)
        (self.d / "generation_config.json").write_text(json.dumps({"top_k": 20}))
        kv = C.model_kv(self.ck, 18, "tiny")
        m = self.spec.meta()
        for k, v in m.items():
            if k in ("qwen4exp.context_length",):
                continue
            self.assertEqual(kv[k], v if not isinstance(v, float) else float(np.float32(v)), k)
        self.assertEqual(kv["qwen4exp.expert_weights_norm"], True)
        self.assertEqual(kv["qwen4exp.ssm.output_gate_activation"], "silu")
        self.assertEqual(kv["qwen4exp.rope.mrope_interleaved"], True)
        self.assertEqual(kv["qwen4exp.full_attention_interval"], 4)
        self.assertEqual(kv["qwen4exp.ple.layer_multipliers"], self.spec.ple_multipliers(0)[:self.spec.ple_ngram])
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), s_vocab)

    def test_sigmoid_variant_metadata(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, "sigmoid")
        tokenizer_files(d, 512)
        kv = C.model_kv(C.Checkpoint(d), 18, None)
        self.assertEqual((kv["qwen4exp.expert_weights_norm"], kv["qwen4exp.ssm.output_gate_activation"]), (False, "sigmoid"))

    def test_several_ple_layers_each_have_a_table(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        spec, vals = build(d, "deep")
        tokenizer_files(d, 512)
        ck = C.Checkpoint(d)
        kv = C.model_kv(ck, 18, None)
        self.assertEqual(kv["qwen4exp.ple.layers"], list(spec.ple_layers))
        for t in range(len(spec.ple_layers)):
            q = "qwen4exp.ple." + (f"{t}." if t else "")
            self.assertEqual(kv[q + "layer_multipliers"], spec.ple_multipliers(t), q)
            self.assertEqual(kv[q + "head_vocab_sizes"], spec.ple_head_vocab(t)[0], q)
            ple = C.ple_table(ck, spec.ple_head_dim, layer=spec.ple_layers[t])
            self.assertEqual(ple.rows, spec.ple_rows(t))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ple.chunks(pool))
            L = PREFIX + f"layers.{spec.ple_layers[t]}.ple.ple_embedding.ngram_embedding."
            want = b"".join(S.q8_0(vals[L + f"shard_{i}.weight"].reshape(-1)) for i in range(spec.ple_parts))
            self.assertEqual(got, want)

    def test_ple_table_from_bf16_shards(self):
        s = self.spec
        ple = C.ple_table(self.ck, s.ple_head_dim)
        self.assertIsInstance(ple, C.PleFloat)
        self.assertEqual((ple.rows, ple.nbytes), (s.ple_rows(0), s.ple_rows(0) * s.ple_head_dim // 32 * 34))
        with multiprocessing.Pool(2) as pool:
            got = b"".join(ple.chunks(pool))
        L = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        want = b"".join(S.q8_0(self.v[L + f"shard_{i}.weight"].reshape(-1)) for i in range(s.ple_parts))
        self.assertEqual(got, want)


class Bf16ExpertsTest(unittest.TestCase):
    """A BF16 checkpoint's experts are quantized to NVFP4 by the converter: the same blobs from per-expert matrices and
    from transformers' fused tensors, and each matrix is nvfp4_quantize's own result."""

    def blobs(self, experts):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts=experts)
            ex = C.CheckpointExperts(C.Checkpoint(d))
            self.assertTrue(ex.quantized)
            with multiprocessing.Pool(2) as pool:
                return spec, vals, ex, b"".join(ex.chunks(pool, group=spec.experts))

    def test_per_expert_and_fused_agree_and_follow_the_quantizer(self):
        spec, vals, ex, per = self.blobs("bf16")
        _, _, _, fused = self.blobs("fused")
        self.assertEqual(len(per), ex.total)
        self.assertEqual(per, fused)
        p = PREFIX + "layers.0.mlp.experts.1."
        w = vals[p + "up_proj.weight"]
        codes, sc, s2 = C.nvfp4_quantize(w)
        want = C.nvfp4_rows(codes, sc).tobytes()
        off = ex.blob * 1 + spec.moe_ff * S.nvfp4_row_bytes(spec.hidden)      # expert 1 of layer 0, after its gate rows
        self.assertEqual(per[off:off + len(want)], want)
        tail = np.frombuffer(per[ex.blob * 2 - S.NVFP4_TAIL:ex.blob * 2], "<f4")
        self.assertEqual(tail[1], s2)

    def test_quantizer_round_trip(self):
        rng = np.random.default_rng(1)
        w = (rng.normal(size=(16, 128)) * 0.02).astype(np.float32)
        codes, sc, s2 = C.nvfp4_quantize(w)
        v = np.empty(w.shape, np.float32)
        v[:, 0::2], v[:, 1::2] = C.E2M1[codes & 15], C.E2M1[codes >> 4]
        got = v * np.repeat(C.E4M3[sc], 16, axis=1) * s2
        self.assertLess(np.sqrt(((got - w) ** 2).mean() / (w ** 2).mean()), 0.12)
        self.assertEqual(float(s2), np.float32(np.abs(w).max() / (6 * 448)))

    def test_e4m3_encode_is_round_to_nearest_even(self):
        x = np.array([0, 2.0 ** -10, 1.0625, 1.1875, 460.0], np.float64)    # 1.0625 and 1.1875 are ties
        self.assertEqual(C.e4m3_encode(x).tolist(), [0, 0, 56, 58, 126])
        every = C.E4M3[:0x7F].astype(np.float64)
        self.assertEqual(C.e4m3_encode(every).tolist(), list(range(0x7F)))

    def test_mixed_experts_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, experts="bf16")
            ck = C.Checkpoint(d)
            ck.t.pop(PREFIX + "layers.1.mlp.experts.0.gate_proj.weight")
            with self.assertRaises(S.ConvertError):
                C.CheckpointExperts(ck)


class StandalonePackTest(unittest.TestCase):
    """`convert.py --checkpoint DIR --out PACK` for a Qwen4-MoE checkpoint: no BASE pack, no drafter or vision sections,
    every width from the config."""

    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertTrue({"dense", "dense.index", "experts", "experts.layout", "gguf", "hc8", "meta"} <= names)
            self.assertFalse([n for n in names if n.startswith(("mtp/", "vision/"))])
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            self.assertEqual(kv["qwen4exp.expert_count"], spec.experts)
            self.assertEqual((meta["mtp"], meta["vision"], meta["checkpoint"]["sections_from"]), (None, None, None))
            ple = meta["tensors"]["per_layer_token_embd.weight"]
            self.assertEqual(ple["shape"], [spec.ple_head_dim, spec.ple_rows(0)])
            self.assertEqual(meta["tensors"]["blk.3.attn_q.weight"]["shape"], [spec.hidden, spec.q_rows])


class Qwen4TokenizerTest(unittest.TestCase):
    """Qwen4's tokenizer.json sets ignore_merges (tiktoken-encoded) and may sit in tokenizer-compat/: the pack names `qwen4`."""

    def kv(self, compat: bool, ignore_merges: bool):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            tj = json.loads((d / "tokenizer.json").read_text())
            tj["model"]["ignore_merges"] = ignore_merges
            if compat:
                (d / "tokenizer-compat").mkdir()
                (d / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps(tj))
                (d / "tokenizer.json").unlink()
            else:
                (d / "tokenizer.json").write_text(json.dumps(tj))
            return C.tokenizer_kv(C.Checkpoint(d), n_vocab=spec.vocab)

    def test_ignore_merges_names_qwen4(self):
        self.assertEqual(self.kv(False, True)["tokenizer.ggml.pre"], "qwen4")

    def test_compat_directory_is_read(self):
        self.assertEqual(self.kv(True, True)["tokenizer.ggml.pre"], "qwen4")

    def test_without_ignore_merges_it_stays_qwen35(self):
        self.assertEqual(self.kv(False, False)["tokenizer.ggml.pre"], "qwen35")


class NoPleTest(unittest.TestCase):
    """A Qwen4-MoE config without per-layer embeddings (ple_layer_ids empty, transformers' default): a pack without the n-gram
    table and without any ple key."""

    def test_pack_without_ple(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "nople")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertNotIn("per_layer_token_embd.weight", meta["tensors"])
            self.assertEqual([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.") and k != "qwen4exp.ple.eos_token_id"
                              and k != "qwen4exp.ple.image_token_id"], [])
            self.assertEqual(meta["conversions"]["tensors"], [])


class SeveralPleLayersPackTest(unittest.TestCase):
    def test_pack_has_a_table_per_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "deep")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            t = json.loads(ModelFile(str(out)).read("meta"))["tensors"]
            for k in range(len(spec.ple_layers)):
                name = "per_layer_token_embd.weight" if k == 0 else f"per_layer_token_embd.{k}.weight"
                self.assertEqual(t[name]["shape"], [spec.ple_head_dim, spec.ple_rows(k)], name)


class DensePackTest(unittest.TestCase):
    """transformers' dense `qwen4` (tiny config pinned to its checkpoint): a qwen4exp pack (as llama.cpp converts it) with a gated MLP in each layer
    and no experts, drafter, vision or n-gram sections."""

    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "dense")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertTrue({"dense", "dense.index", "gguf", "hc8", "meta"} <= names)
            self.assertFalse([n for n in names if n.startswith(("experts", "mtp/", "vision/"))])
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            self.assertEqual(kv["qwen4exp.feed_forward_length"], spec.dense_ff)
            self.assertEqual(kv["qwen4exp.block_count"], spec.layers)
            self.assertFalse([k for k in kv if ".expert" in k or ".ple." in k])
            t = meta["tensors"]
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(t["blk.0.ffn_gate.weight"]["shape"], [spec.hidden, spec.dense_ff])
            self.assertEqual(t["blk.3.ffn_down.weight"]["shape"], [spec.dense_ff, spec.hidden])
            self.assertFalse([n for n in t if "ffn_gate_inp" in n or "shexp" in n])
            self.assertIsNone(meta["checkpoint"]["experts"])

    def test_missing_mlp_tensor_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, "dense", drop=(PREFIX + "layers.2.mlp.up_proj.weight",))
            with self.assertRaisesRegex(S.ConvertError, "ffn_up"):
                C.CheckpointDense(C.Checkpoint(d))


class Fp8PleTableTest(unittest.TestCase):
    """A checkpoint that stores the n-gram table as FP8 shards with one per-tensor scale: Qwen's FP8 releases write
    that scale in BF16, the NVFP4 releases in FP32. Both route to PleFp8, whose rows are the pack's own blocks at the
    n-gram head's width (128 at a 2048 hidden size, not Flash-Next's 160); any other form is refused."""

    def check(self, table, quant, rows_of):
        """The table's reader and its rows, compared with the same codes passed through the row builder by hand."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d, table=table)
            ck = C.Checkpoint(d)
            ple = C.ple_table(ck, spec.ple_head_dim, quant=quant)
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ple.chunks(pool))
            stem = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
            want = b"".join(rows_of(ck.raw(stem + f"shard_{i}.weight"), PLE_SCALE) for i in range(spec.ple_parts))
            self.assertEqual(got, want)
            return spec, ck, ple

    def test_fp8_shards_with_a_bf16_scale(self):
        spec, ck, ple = self.check("fp8-bf16", "q8_0", S.fp8_rows_to_q8_0)
        self.assertIsInstance(ple, S.PleFp8)
        self.assertEqual(ck.t[PREFIX + "layers.0.ple.ple_embedding.ngram_embedding.weight_scale"][2], "BF16")
        self.assertAlmostEqual(ple.scale, PLE_SCALE, places=9)
        self.assertEqual((ple.rows, ple.dim), (spec.ple_rows(0), spec.ple_head_dim))
        self.assertEqual(ple.nbytes, ple.rows * spec.ple_head_dim // 32 * 34)
        self.assertEqual(ple.conversion["dst_type"], "Q8_0")

    def test_fp8_shards_with_an_fp32_scale(self):
        spec, ck, ple = self.check("fp8-f32", "q8_0", S.fp8_rows_to_q8_0)
        self.assertIsInstance(ple, S.PleFp8)
        self.assertEqual(ck.t[PREFIX + "layers.0.ple.ple_embedding.ngram_embedding.weight_scale"][2], "F32")
        self.assertAlmostEqual(ple.scale, PLE_SCALE, places=9)
        self.assertEqual(ple.rows, spec.ple_rows(0))

    def test_iq4_nl_rows_and_the_conversion_record(self):
        spec, ck, ple = self.check("fp8-f32", "iq4_nl", S.fp8_rows_to_iq4_nl)
        self.assertEqual(ple.type_name, "IQ4_NL")
        self.assertEqual(ple.nbytes, ple.rows * spec.ple_head_dim // 32 * 18)
        self.assertEqual(ple.conversion["dst_type"], "IQ4_NL")
        self.assertIn("IQ4_NL", ple.conversion["method"])

    def test_a_scale_of_another_form_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d, table="fp8-f16")
            with self.assertRaisesRegex(S.ConvertError, "BF16 or FP32"):
                C.ple_table(C.Checkpoint(d), spec.ple_head_dim)

class CompatTokenizerTest(unittest.TestCase):
    """A Qwen4 release keeps the Hugging Face tokenizer and its chat template in tokenizer-compat/, and a download
    tool may leave the root's names as a stub: the pack takes the tokenizer's own directory, root stubs and all."""

    TEMPLATE = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"

    def kv(self, compat: bool, root_template: bool = False):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab, compat=compat, template=self.TEMPLATE, ignore_merges=True)
            if compat and root_template:      # a template in the root wins only when it is the root's own tokenizer
                (d / "chat_template.jinja").write_text("the root's template")
            return C.tokenizer_kv(C.Checkpoint(d), n_vocab=spec.vocab)

    def test_compat_tokenizer_and_template_are_read(self):
        kv = self.kv(True)
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen4")
        self.assertEqual(kv["tokenizer.chat_template"], self.TEMPLATE)

    def test_a_root_template_never_overrides_the_compat_tokenizer(self):
        self.assertEqual(self.kv(True, root_template=True)["tokenizer.chat_template"], self.TEMPLATE)

    def test_a_root_template_still_wins_for_a_root_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab, template=self.TEMPLATE)
            (d / "chat_template.jinja").write_text("the root's template")
            self.assertEqual(C.tokenizer_kv(C.Checkpoint(d), n_vocab=spec.vocab)["tokenizer.chat_template"],
                             "the root's template")

    def test_a_stub_tokenizer_is_named_as_the_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d)
            (d / "tokenizer.json").write_text("Entry not found")
            with self.assertRaisesRegex(S.ConvertError, "tokenizer.json"):
                C.tokenizer_kv(C.Checkpoint(d), n_vocab=512)


A3B_META = {   # the widths RadixArk/Qwen4-35B-A3B-NVFP4 states, which the engine's third built shape must match
    "qwen4exp.embedding_length": 2048, "qwen4exp.attention.head_count": 16,
    "qwen4exp.attention.head_count_kv": 2, "qwen4exp.attention.key_length": 256,
    "qwen4exp.ssm.time_step_rank": 32, "qwen4exp.ssm.group_count": 16, "qwen4exp.ssm.state_size": 128,
    "qwen4exp.attention.indexer.key_length": 128, "qwen4exp.attention.indexer.head_count": 4,
    "qwen4exp.attention.indexer.top_k": 2048, "qwen4exp.expert_feed_forward_length": 512,
    "qwen4exp.expert_shared_feed_forward_length": 512, "qwen4exp.hyper_connection.low_rank": 256,
    "qwen4exp.hyper_connection.count": 4, "qwen4exp.rope.dimension_count": 64,
    "qwen4exp.expert_used_count": 8, "qwen4exp.embedding_length_per_layer_input": 128,
}


class A3bShapeTest(unittest.TestCase):
    """The Qwen4-35B-A3B widths (the a3b variant: 2048 / 16 heads / 32 value heads / 128-wide indexer and n-gram rows
    / 512-wide experts / 256 hyper-connection rank) at four layers, with the three sections that release carries: an
    FP8 n-gram table with an FP32 scale, a fused BF16 draft layer and a Qwen3-VL tower."""

    def meta(self, quant="q8_0"):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "a3b", table="fp8-f32", mtp=True, vision=True)
            tokenizer_files(d, spec.vocab, compat=True, template=self.TEMPLATE, ignore_merges=True)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint",
                                  str(d), "--out", str(out), "--ple-q", quant, "--workers", "2"],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            return spec, json.loads(mf.read("meta")), set(mf.names())

    TEMPLATE = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"

    def test_the_geometry_is_the_built_a3b_shape(self):
        spec, meta, _ = self.meta()
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "qwen4exp")
        for k, v in A3B_META.items():
            self.assertEqual(kv[k], v, k)
        self.assertEqual(kv["qwen4exp.ple.layers"], [1])
        self.assertEqual(kv["qwen4exp.rope.dimension_sections"], [11, 11, 10, 0])
        self.assertEqual(kv["qwen4exp.ssm.output_gate_activation"], "sigmoid")
        self.assertEqual(kv["qwen4exp.expert_weights_norm"], True)
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen4")
        self.assertEqual(kv["tokenizer.chat_template"], self.TEMPLATE)
        self.assertEqual(meta["checkpoint"]["experts"]["format"], "nvfp4")
        self.assertEqual(meta["conversions"]["tensors"][0]["dst_type"], "Q8_0")

    def test_the_three_sections_of_the_release_are_in_the_pack(self):
        spec, meta, names = self.meta("iq4_nl")
        self.assertTrue({"mtp/dense", "mtp/dense.index", "mtp/experts", "vision/mmproj", "vision/text_vocab"} <= names)
        self.assertEqual(meta["mtp"]["from"], "checkpoint mtp.*")
        self.assertEqual(meta["mtp"]["expert_format"], "q2_0")
        self.assertIn("qwen3vl_merger", meta["vision"]["from"])
        ple = meta["tensors"]["per_layer_token_embd.weight"]
        self.assertEqual(ple["shape"], [128, spec.ple_rows(0)])
        self.assertEqual((ple["type"], ple["type_id"]), ("IQ4_NL", 20))
        self.assertEqual(meta["conversions"]["tensors"][0]["dst_type"], "IQ4_NL")
        self.assertEqual(meta["gguf_kv"]["tokenizer.chat_template"], self.TEMPLATE)

    def test_the_drafter_names_its_tensors_as_the_engine_reads_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, "a3b", mtp=True)
            mtp = C.CheckpointMtp(C.Checkpoint(d))
            list(mtp.dense_chunks())      # the index is written as the dense section is laid out
            short = [line.split()[0] for line in mtp.dense_index().decode().splitlines()]
            for n in ("fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_hidden.weight",
                      "self_attn.q_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.q_layernorm.weight",
                      "self_attn.indexer.k_layernorm.weight", "attn_hyper_connection.hc_norm.weight",
                      "mlp.gate.weight", "mlp.shared_expert.down_proj.weight",
                      "hyper_connection_mixer.input_mix_weight_up.weight"):
                self.assertIn(n, short, n)
            self.assertEqual(mtp.expert_bytes, 16 * 3 * (2048 * 512 * 18 // 64))


if __name__ == "__main__":
    unittest.main()
