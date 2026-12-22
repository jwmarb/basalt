"""The mistral5 verifier's DFlash 2 drafter checks: which packs carry a drafter, a source record against the file it
names, what verify() says with and without --drafter, and the dflash2 section's bytes against the drafter's tensors
rounded again.  Built synthetically; the end-to-end path is convert.py --verify --checkpoint --drafter.

    conda run -n basalt python -m unittest tools.convert.test_verify_mistral5 -v"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import convert_job  # noqa: E402
import dflash2_attach as D  # noqa: E402
import model_sections as S  # noqa: E402
import verify_mistral5 as V  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402


def bf16(arr: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    """A BF16 safetensors file: the header's data offsets against the body."""
    header, body = {}, bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def write_pack(path: pathlib.Path, sections: dict, files: dict | None = None) -> None:
    """A pack of the sections given, each from bytes (`sections`) or from a file (`files`)."""
    w = ModelWriter(str(path))
    for name, data in sections.items():
        w.add_bytes(name, data)
    for name, src in (files or {}).items():
        w.add_file(name, str(src))
    w.close()


def write_release(root: pathlib.Path) -> None:
    """A directory M.Checkpoint takes: params.json, tekken.json and one (empty) consolidated shard."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text("{}")
    (root / "tekken.json").write_text("{}")
    write_safetensors(root / "consolidated-00001-of-00001.safetensors", {})


def draft_config(layers: int = 2, H: int = 256, targets: list[int] | tuple[int, ...] = (0, 1), ff: int = 512,
                 vocab: int = 64) -> dict:
    return {"hidden_size": H, "vocab_size": vocab, "num_hidden_layers": layers, "intermediate_size": ff,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "sliding_window": 512,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "partial_rotary_factor": 1.0, "is_causal": False,
            "layer_types": ["sliding_attention"] * layers, "block_size": 16, "architectures": ["DFlash2DraftModel"],
            "dflash_config": {"block_size": 16, "target_layer_ids": list(targets), "num_target_layers": 40,
                              "mask_token_id": vocab - 1, "attention_mode": "gqa", "conv_kernel_size": 2,
                              "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                              "output_multiplier": 1.0, "final_logit_softcapping": None, "projector_type": None,
                              "attention_sink_bias": False, "attention_value_scale": None}}



def drafter_tensors(layers: int, H: int, targets: list[int], ff: int, rng: np.random.Generator) -> dict:
    """Every tensor wanted() reads, as random BF16: the projections wide enough for the planes and the Q8_0 too."""
    shapes = {"fc.weight": [H, H * len(targets)], "hidden_norm.weight": [H], "norm.weight": [H],
              "candidate_selector.hidden_projection.weight": [H // 2, H],
              "candidate_selector.predecessor_codebook": [16, 32], "candidate_selector.successor_codebook": [16, 32]}
    for i in range(layers):
        p = f"layers.{i}."
        shapes |= {p + "input_layernorm.weight": [H], p + "post_attention_layernorm.weight": [H],
                   p + "self_attn.q_proj.weight": [H, H], p + "self_attn.k_proj.weight": [H, H],
                   p + "self_attn.v_proj.weight": [H, H], p + "self_attn.o_proj.weight": [H, 96],
                   p + "self_attn.q_norm.weight": [32], p + "self_attn.k_norm.weight": [32],
                   p + "mlp.gate_proj.weight": [ff, H], p + "mlp.up_proj.weight": [ff, H],
                   p + "mlp.down_proj.weight": [H, ff], p + "attention_conv.base_kernel": [8],
                   p + "attention_conv.kernel_projection.weight": [H // 2, H], p + "mlp_conv.base_kernel": [8],
                   p + "mlp_conv.kernel_projection.weight": [H // 2, H]}
    assert set(shapes) == D.wanted(layers)
    return {n: bf16(rng.normal(0, 0.02, size=s).astype(np.float32)) for n, s in shapes.items()}


def write_drafter(folder: pathlib.Path, rng: np.random.Generator, layers: int = 2, H: int = 256,
                  targets: list[int] | tuple[int, ...] = (0, 1), ff: int = 512, vocab: int = 64) -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / V.DRAFTER_SOURCE
    write_safetensors(path, drafter_tensors(layers, H, list(targets), ff, rng))
    cfg = draft_config(layers=layers, H=H, targets=targets, ff=ff, vocab=vocab)
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return path


def dflash2_section(src: pathlib.Path, cfg: dict, hidden: int, vocab: int, n_layers: int) -> tuple[dict, bytes]:
    """meta.dflash2's record and the section's bytes, built with dflash2_attach's own record and write_section."""
    rec = D.dflash2_record(src, cfg, hidden, vocab, n_layers)
    out = io.BytesIO()
    D.write_section(src, rec["tensors"], out)
    rec["bytes"] = out.tell()
    return rec, out.getvalue()

class DrafterCarried(unittest.TestCase):
    def test_the_section_the_record_or_the_source_each_carry_one(self):
        rec = {"dflash2": {"section": D.SECTION}}
        self.assertTrue(V.carries_drafter(rec, ["meta", D.SECTION]))
        self.assertTrue(V.carries_drafter(rec, ["meta", "gguf"]))
        self.assertTrue(V.carries_drafter({"sources": [{"path": V.DRAFTER_SOURCE}]}, ["meta"]))
        self.assertFalse(V.carries_drafter({"sources": [{"path": "consolidated-00001-of-00001.safetensors"}]},
                                           ["meta", "gguf"]))
        self.assertFalse(V.carries_drafter({}, ["meta", "gguf"]))


class SourceMatching(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_file_matches_its_record(self):
        p = self.t / "model.safetensors"
        p.write_bytes(bytes(range(256)) * 7)
        rec = convert_job.source_record(p)
        self.assertTrue(V.source_matches(rec, p))

    def test_a_changed_byte_a_grown_file_or_a_lies_about_size_does_not(self):
        p = self.t / "model.safetensors"
        p.write_bytes(bytes(range(256)) * 7)
        rec = convert_job.source_record(p)
        b = bytearray(p.read_bytes())
        b[100] ^= 1
        p.write_bytes(bytes(b))
        self.assertFalse(V.source_matches(rec, p))
        p.write_bytes(bytes(range(256)) * 8)
        self.assertFalse(V.source_matches(rec, p))
        self.assertFalse(V.source_matches({**rec, "size": rec["size"] - 1}, p))
        self.assertFalse(V.source_matches({**rec, "fingerprint_sha256_first_last_64mib_and_size": "0" * 64}, p))


class DrafterGate(unittest.TestCase):
    """What verify() says about a pack's drafter before it reads the release: the three cases, as S.ConvertError."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = pathlib.Path(self.tmp.name)
        self.rel = self.t / "release"
        write_release(self.rel)
        self.draft = self.t / "drafter"
        self.draft.mkdir()
        write_drafter(self.draft, np.random.default_rng(3))

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, name: str, *, section: bool, source: bool) -> pathlib.Path:
        meta = {"arch": "mistral5", "sources": []}
        if source:
            meta["sources"].append(convert_job.source_record(self.draft / V.DRAFTER_SOURCE))
        if section:
            meta["dflash2"] = {"section": D.SECTION, "bytes": 0, "tensors": {}}
        p = self.t / name
        files = {D.SECTION: self.draft / V.DRAFTER_SOURCE} if section else None
        write_pack(p, {"meta": json.dumps(meta, separators=(",", ":")).encode(), "gguf": b"gguf"}, files)
        return p

    def run_verify(self, pack: pathlib.Path, drafter: str | None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            return V.verify(str(pack), str(self.rel), drafter)

    def test_a_pack_carrying_a_drafter_without_one_is_told_to_pass_it(self):
        for section, source in ((True, True), (True, False), (False, True)):
            with self.subTest(section=section, source=source):
                with self.assertRaisesRegex(S.ConvertError, "--drafter DIR"):
                    self.run_verify(self.pack("carry.basalt", section=section, source=source), None)

    def test_a_pack_carrying_one_refuses_a_drafter_that_is_not_there(self):
        with self.assertRaisesRegex(S.ConvertError, "no model.safetensors"):
            self.run_verify(self.pack("carry.basalt", section=True, source=True), str(self.t / "elsewhere"))

    def test_a_pack_without_one_refuses_a_drafter(self):
        with self.assertRaisesRegex(S.ConvertError, "has no dflash2 section: --drafter is not needed"):
            self.run_verify(self.pack("plain.basalt", section=False, source=False), str(self.draft))

    def test_a_plain_pack_reports_its_sources_as_today(self):
        # no drafter of its own: the release's files are asked for and an extra source stays a problem of its own
        p = self.t / "extra.basalt"
        write_pack(p, {"meta": json.dumps({"arch": "mistral5", "sources": [{"path": "other.safetensors"}]},
                                         separators=(",", ":")).encode()})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                V.verify(str(p), str(self.rel))
            except (KeyError, S.ConvertError):
                pass                       # the stub pack has no tensor table to plan against
        self.assertIn("FAIL consolidated-00001-of-00001.safetensors: not a source of the pack", buf.getvalue())
        self.assertIn("FAIL other.safetensors: a source of the pack the release lacks", buf.getvalue())
        self.assertNotIn("--drafter", buf.getvalue())

class Dflash2Section(unittest.TestCase):
    """The section against the drafter it was built from: the record's settings, tensor set, shapes and offsets,
    and every tensor rounded again and compared."""

    H, VOCAB, TARGETS, N_LAYERS = 256, 64, (0, 1), 10
    KV = {"mistral5.embedding_length": H, "mistral5.vocab_size": VOCAB,
          "mistral5.layer_pattern": "M-" * N_LAYERS}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = pathlib.Path(self.tmp.name)
        self.d = self.t / "drafter"
        self.src = write_drafter(self.d, np.random.default_rng(4), layers=2, H=self.H, targets=self.TARGETS,
                                 ff=512, vocab=self.VOCAB)
        self.cfg = json.loads((self.d / "config.json").read_text())
        self.rec, self.bytes = dflash2_section(self.src, self.cfg, self.H, self.VOCAB, self.N_LAYERS)

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, name: str, rec: dict | None, blob: bytes | None,
             flip: tuple[str, int] | None = None) -> ModelFile:
        if flip is not None and blob is not None:
            b = bytearray(blob)
            t = rec["tensors"][flip[0]]
            b[t["offset"] + flip[1]] ^= 1
            blob = bytes(b)
        files = {}
        if blob is not None:
            staged = self.t / f"{name}.section"
            staged.write_bytes(blob)
            files[D.SECTION] = staged
        p = self.t / f"{name}.basalt"
        meta = {"arch": "mistral5", "gguf_kv": dict(self.KV), "dflash2": rec}
        write_pack(p, {"meta": json.dumps(meta, separators=(",", ":")).encode()}, files)
        return ModelFile(str(p))

    def check(self, m: ModelFile, src: pathlib.Path | None = None) -> tuple[list[str], int]:
        meta = json.loads(m.read("meta"))
        problems: list[str] = []
        n = V.check_dflash2(meta, m, self.src if src is None else src, problems.append)
        return problems, n

    def test_the_section_matches_the_drafter_it_came_from(self):
        types = {t["type"] for t in self.rec["tensors"].values()}
        self.assertEqual(types, {"BF16", "Q8_0", "NVFP4_PLANES"})
        problems, n = self.check(self.pack("good", self.rec, self.bytes))
        self.assertEqual(problems, [])
        self.assertEqual(n, len(self.rec["tensors"]))

    def test_a_flipped_byte_is_named_per_tensor(self):
        name = "layers.0.self_attn.q_proj.weight"
        problems, _ = self.check(self.pack("bad", self.rec, self.bytes, flip=(name, 3)))
        self.assertEqual(problems, [f"dflash2 {name}: bytes differ from the rounding of the drafter's tensor"])

    def test_a_record_that_disagrees_about_type_size_or_scale_is_named(self):
        name = "layers.1.mlp.gate_proj.weight"
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"][name]["type"] = "BF16"
        problems, _ = self.check(self.pack("type", rec, self.bytes))
        self.assertEqual(len(problems), 1)
        self.assertIn("the record has BF16", problems[0])
        self.assertIn(name, problems[0])
        q8 = "layers.0.self_attn.o_proj.weight"
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"][q8]["bytes"] += 1
        problems, _ = self.check(self.pack("size", rec, self.bytes))
        self.assertTrue(any(f"dflash2 {q8}: the record has Q8_0" in p and "the rounding gives Q8_0" in p
                            for p in problems), problems)
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"]["fc.weight"]["scale"] = 2.0
        problems, _ = self.check(self.pack("scale", rec, self.bytes))
        self.assertEqual(problems, [f"dflash2 fc.weight: the record's scale 2.0, the rounding gives "
                                    f"{self.rec['tensors']['fc.weight']['scale']!r}"])

    def test_a_tensor_the_source_lacks_and_a_section_shorter_than_its_record_are_named(self):
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"]["layers.9.missing.weight"] = {"shape": [1, 32], "offset": 0, "bytes": 2, "type": "BF16"}
        problems, _ = self.check(self.pack("lacks", rec, self.bytes))
        self.assertIn(f"dflash2 layers.9.missing.weight: the drafter's {V.DRAFTER_SOURCE} lacks it", problems)
        self.assertIn("dflash2 layers.9.missing.weight: the record lists a tensor wanted() does not read", problems)
        rec = json.loads(json.dumps(self.rec))
        rec["bytes"] = self.rec["bytes"] + 256
        problems, _ = self.check(self.pack("short", rec, self.bytes))
        self.assertIn(f"dflash2: {self.rec['bytes']} bytes of tensors in a section of {rec['bytes']}", problems)
        self.assertIn(f"dflash2: the record says {rec['bytes']} bytes, the section has {self.rec['bytes']}", problems)

    def test_a_wrong_setting_in_the_record_is_named(self):
        for key, wrong in (("target_layers", [0, 2]), ("window", 1024), ("causal", True),
                           ("heads", 8), ("kv_heads", 4), ("head_dim", 64), ("ff", 1024),
                           ("rope_theta", 500000.0), ("eps", 1e-6), ("conv_group", 8),
                           ("rank", 128), ("top_k", 8), ("mask_token_id", 5), ("block", 32),
                           ("layers", 3)):
            with self.subTest(key=key):
                rec = json.loads(json.dumps(self.rec))
                rec[key] = wrong
                problems, _ = self.check(self.pack(f"setting-{key}", rec, self.bytes))
                self.assertTrue(any(f"the record's {key} is {wrong!r}" in p for p in problems), problems)

    def test_a_record_missing_a_tensor_is_named(self):
        rec = json.loads(json.dumps(self.rec))
        name = "layers.1.mlp.down_proj.weight"
        del rec["tensors"][name]
        problems, _ = self.check(self.pack("missing", rec, self.bytes))
        self.assertIn(f"dflash2 {name}: the record lacks the tensor", problems)

    def test_a_wrong_shape_offset_or_overlap_is_named(self):
        name = "layers.0.self_attn.q_proj.weight"
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"][name]["shape"] = [128, 128]
        problems, _ = self.check(self.pack("shape", rec, self.bytes))
        self.assertIn(f"dflash2 {name}: the record's shape [128, 128], the drafter's [256, 256]", problems)
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"][name]["offset"] += 1
        problems, _ = self.check(self.pack("align", rec, self.bytes))
        self.assertIn(f"dflash2 {name}: offset {self.rec['tensors'][name]['offset'] + 1} is not 256-byte aligned",
                      problems)
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"][name]["offset"] = self.rec["bytes"] + 256
        problems, _ = self.check(self.pack("bounds", rec, self.bytes))
        self.assertTrue(any(f"dflash2 {name}: [" in p and "lies past the" in p for p in problems), problems)
        rec = json.loads(json.dumps(self.rec))
        rec["tensors"][name]["offset"] = self.rec["tensors"]["fc.weight"]["offset"]
        problems, _ = self.check(self.pack("overlap", rec, self.bytes))
        self.assertTrue(any("overlaps" in p for p in problems), problems)

    def test_a_missing_section_and_a_null_meta_are_problems_not_exceptions(self):
        problems, n = self.check(self.pack("nosection", self.rec, None))
        self.assertEqual(n, 0)
        self.assertIn(f"dflash2: meta.dflash2 is present but the pack has no {D.SECTION} section", problems)
        problems, n = self.check(self.pack("nullmeta", None, self.bytes))
        self.assertEqual(n, 0)
        self.assertEqual(problems, ["dflash2: meta.dflash2 is null; the section has no record"])


class VerifyDrafterSection(unittest.TestCase):
    """verify() over a converted mini Mistral 5 pack with a DFlash 2 section: failures are printed as FAIL, not raised,
    and the clean pack still verifies."""

    @classmethod
    def setUpClass(cls):
        import shutil
        import test_checkpoint_mistral5 as T
        cls.tmp = tempfile.TemporaryDirectory()
        cls.t = pathlib.Path(cls.tmp.name)
        cls.rel = cls.t / "release"
        cls.base = cls.t / "base.basalt"
        T.make_release(cls.rel, np.random.default_rng(11))
        r = T.convert(cls.rel, cls.base)
        if r.returncode != 0:
            raise RuntimeError(f"mini mistral5 conversion failed:\n{r.stdout}\n{r.stderr}")
        meta = json.loads(ModelFile(str(cls.base)).read("meta"))
        kv = meta["gguf_kv"]
        hidden = int(kv["mistral5.embedding_length"])
        tokens = kv.get("tokenizer.ggml.tokens")
        vocab = len(tokens) if isinstance(tokens, list) else int(kv["mistral5.vocab_size"])
        n_layers = sum(c in "M*" for c in kv["mistral5.layer_pattern"])
        if n_layers < 2:
            raise RuntimeError(f"mini release has {n_layers} mixer layers; target_layer_ids [0] needs at least 2")
        cls.drafter = cls.t / "drafter"
        cls.src = write_drafter(cls.drafter, np.random.default_rng(12), layers=2, H=hidden,
                                targets=[0], ff=hidden * 2, vocab=vocab)
        cls.pack = cls.t / "with_dflash2.basalt"
        shutil.copyfile(cls.base, cls.pack)
        args = type("A", (), dict(into=str(cls.pack), drafter=str(cls.drafter), undo_dir=str(cls.t / "undo")))()
        D.add_dflash2(args, convert_job.source_record)
        cls.rec = json.loads(ModelFile(str(cls.pack)).read("meta"))["dflash2"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rewrite(self, name: str, *, drop: tuple[str, ...] = (), edit_meta=None) -> pathlib.Path:
        m = ModelFile(str(self.pack))
        meta = json.loads(m.read("meta"))
        if edit_meta is not None:
            edit_meta(meta)
        out = self.t / f"{name}.basalt"
        w = ModelWriter(str(out))
        for section in m.names():
            if section in drop:
                continue
            if section == "meta":
                w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
            else:
                p, off, size = m.at(section)
                w.add_file(section, str(p), off, size)
        w.close()
        return out

    def verify_pack(self, pack: pathlib.Path) -> tuple[bool, str]:
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(pack),
                            "--checkpoint", str(self.rel), "--drafter", str(self.drafter), "--workers", "2"],
                           capture_output=True, text=True, check=False, timeout=120)
        return r.returncode == 0, r.stdout + r.stderr

    def test_the_clean_pack_verifies_with_the_drafter(self):
        ok, out = self.verify_pack(self.pack)
        self.assertTrue(ok, out)
        self.assertIn("OK", out)
        self.assertIn(f"{D.SECTION}: {len(self.rec['tensors'])} tensors rounded again from the drafter", out)

    def test_a_null_meta_with_the_section_and_drafter_fails(self):
        p = self.rewrite("nullmeta", edit_meta=lambda meta: meta.__setitem__("dflash2", None))
        ok, out = self.verify_pack(p)
        self.assertFalse(ok, out)
        self.assertIn("FAIL dflash2: meta.dflash2 is null", out)

    def test_meta_without_the_section_fails_without_a_traceback(self):
        p = self.rewrite("nosection", drop=(D.SECTION,))
        ok, out = self.verify_pack(p)
        self.assertFalse(ok, out)
        self.assertIn(f"FAIL dflash2: meta.dflash2 is present but the pack has no {D.SECTION} section", out)
        self.assertNotIn("Traceback", out)

class VerifyCommandLine(unittest.TestCase):
    """convert.py's --verify gate: --drafter is allowed for a mistral5 checkpoint and refused for the others."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_convert(self, *args: str) -> str:
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), *args], capture_output=True, text=True,
                           check=False, timeout=120)
        return r.stdout + r.stderr

    def test_a_mistral5_checkpoint_takes_a_drafter(self):
        ck = self.t / "ck"
        ck.mkdir()
        (ck / "params.json").write_text("{}")
        (ck / "tekken.json").write_text("{}")
        out = self.run_convert("--verify", str(self.t / "no.basalt"), "--checkpoint", str(ck),
                               "--drafter", str(self.t / "nope"))
        self.assertNotIn("takes nothing else but --workers", out)

    def test_another_checkpoint_still_refuses_it(self):
        ck = self.t / "qwen"
        ck.mkdir()
        (ck / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))
        out = self.run_convert("--verify", str(self.t / "no.basalt"), "--checkpoint", str(ck),
                               "--drafter", str(self.t / "nope"))
        self.assertIn("takes nothing else but --workers", out)


if __name__ == "__main__":
    unittest.main()