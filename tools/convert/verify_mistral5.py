"""Read a mistral5 pack built from Mistral's consolidated release or an NVFP4 checkpoint back against that
source/checkpoint: this file as a command, or tools/convert/convert.py --verify PACK --checkpoint DIR.

  * every section's SHA-256 (the header's) against its bytes, and the section alignments;
  * the release's files (names, sizes, fingerprints), `params.json` and `tekken.json` against what the meta records;
  * the tensor table against the plan the converter makes of the release (names, types, shapes, sizes, offsets);
  * every tensor of `gguf` and every expert of `experts` against the conversion repeated from the release (the roundings
    are deterministic), the experts layout and the tokenizer sections against theirs.
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_mistral5 as M  # noqa: E402
import convert_job  # noqa: E402
from checkpoint_experts import nvfp4_to_mxfp4  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile  # noqa: E402


def _underflow_job(args):
    """Underflow masks of one "experts_nvfp4" job's matrices, flattened in Experts.jobs order, or a message."""
    out = []
    for label, spec in args[1]:
        for (wp, woff), (sp, soff), (tp, toff), rows, cols in spec:
            codes = np.frombuffer(M._pread(wp, woff, rows * cols // 2), np.uint8).reshape(rows, cols // 2)
            scales4 = np.frombuffer(M._pread(sp, soff, rows * cols // 16), np.uint8).reshape(rows, cols // 16)
            scale2 = np.frombuffer(M._pread(tp, toff, 4), "<f4")[0]
            try:
                _, _, under = nvfp4_to_mxfp4(codes, scales4, scale2, return_underflow=True)
            except S.ConvertError as err:
                return f"{label}: {err}"
            out.append(under.reshape(-1))
    return out


def _check_release_pack(release: ModelFile) -> None:
    """The release side of the cross-check must be an MXFP4 release build, not another NVFP4 pack."""
    rmeta = json.loads(release.read("meta"))
    rckpt = rmeta.get("checkpoint") or {}
    if "experts_mxfp4" not in rckpt or "experts_nvfp4" in rckpt:
        raise S.ConvertError(f"{release.path}: --release-pack must be an MXFP4 release pack "
                             "(meta.checkpoint needs experts_mxfp4 and not experts_nvfp4)")


def cross_check_release(candidate, release, ck, g, experts, pool):
    """Compare an NVFP4 checkpoint pack `candidate` with an MXFP4 release pack `release`: both experts layouts and sizes
    must match and the release must be an MXFP4 pack, not the candidate (or another NVFP4 pack). Walks every expert
    matrix in Experts.jobs order and the 17-byte ggml blocks in order. Non-underflow blocks must be byte-equal;
    underflow blocks in the candidate must be UE8M0 127 then 16 zero bytes (else a convention violation). Counts the
    underflow blocks and separately those whose release block differs. Returns (underflow_blocks, differing_blocks).
    Raises S.ConvertError on a mismatch or violation."""
    candidate = candidate if isinstance(candidate, ModelFile) else ModelFile(str(candidate))
    release = release if isinstance(release, ModelFile) else ModelFile(str(release))
    if os.path.realpath(candidate.path) == os.path.realpath(release.path):
        raise S.ConvertError("release cross-check: the candidate and the release pack are the same file")
    if experts.dialect != "nvfp4":
        raise S.ConvertError("--release-pack applies to an NVFP4 checkpoint, not MXFP4")
    meta = json.loads(candidate.read("meta"))
    if "experts_nvfp4" not in (meta.get("checkpoint") or {}):
        raise S.ConvertError(f"{candidate.path}: not an NVFP4 checkpoint pack (meta.checkpoint has no experts_nvfp4)")
    _check_release_pack(release)
    for name in ("experts", "experts.layout"):
        if name not in candidate.sections or name not in release.sections:
            raise S.ConvertError(f"release cross-check: {name} is missing from the candidate or the release")
    want_layout = experts.layout_text()
    if candidate.read("experts.layout") != want_layout or release.read("experts.layout") != want_layout:
        raise S.ConvertError("release cross-check: experts.layout differs between the candidate, the release or the plan")
    csize, rsize = candidate.section("experts")[1], release.section("experts")[1]
    if csize != rsize or csize != experts.total:
        raise S.ConvertError(f"release cross-check: experts sizes differ (candidate {csize}, release {rsize}, "
                             f"plan {experts.total})")
    cpath, coff, _ = candidate.at("experts")
    rpath, roff, _ = release.at("experts")
    cmap = np.memmap(cpath, dtype=np.uint8, mode="r")
    rmap = np.memmap(rpath, dtype=np.uint8, mode="r")
    conv = np.zeros(17, dtype=np.uint8)
    conv[0] = 127
    underflow_blocks = differing_blocks = 0
    cpos = rpos = 0
    for masks in S.bounded_imap(pool, _underflow_job, experts.jobs(), 8):
        if isinstance(masks, str):
            raise S.ConvertError(masks)
        for under in masks:
            n = under.size
            length = n * 17
            cb = np.frombuffer(cmap[coff + cpos:coff + cpos + length], np.uint8).reshape(n, 17)
            rb = np.frombuffer(rmap[roff + rpos:roff + rpos + length], np.uint8).reshape(n, 17)
            if under.any():
                ub = cb[under]
                ok = (ub == conv).all(axis=1)
                if not ok.all():
                    local = int(np.flatnonzero(~ok)[0])
                    block = cpos // 17 + int(np.flatnonzero(under)[local])
                    raise S.ConvertError(f"release cross-check: candidate underflow block {block} is not UE8M0 127 "
                                         "with zero codes")
                underflow_blocks += int(under.sum())
                differing_blocks += int((rb[under] != conv).any(axis=1).sum())
            if (~under).any():
                diff = (cb[~under] != rb[~under]).any(axis=1)
                if diff.any():
                    local = int(np.flatnonzero(diff)[0])
                    block = cpos // 17 + int(np.flatnonzero(~under)[local])
                    raise S.ConvertError(f"release cross-check: non-underflow expert block {block} differs from the release")
            cpos += length
            rpos += length
    if cpos != experts.total or rpos != experts.total:
        raise S.ConvertError(f"release cross-check: walked {cpos} candidate / {rpos} release bytes, expected {experts.total}")
    print(f"  release cross-check: {underflow_blocks} underflow blocks, {differing_blocks} differ from the release",
          flush=True)
    return underflow_blocks, differing_blocks


def verify(pack: str, checkpoint: str, workers: int = 16, release_pack: str | None = None) -> bool:
    import hashlib
    import tokenizer
    t0 = time.time()
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != M.ARCH:
        raise S.ConvertError(f"{pack}: arch {meta.get('arch')!r}, not {M.ARCH}")
    if release_pack is not None:
        if os.path.realpath(pack) == os.path.realpath(release_pack):
            raise S.ConvertError(f"{pack}: --release-pack must be a different pack than the candidate")
        if "experts_nvfp4" not in (meta.get("checkpoint") or {}):
            raise S.ConvertError(f"{pack}: --release-pack applies to a pack built from an NVFP4 checkpoint")
        _check_release_pack(ModelFile(release_pack))
    ck = M.Checkpoint(checkpoint)
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; source {len(ck.files)} shards, {len(ck.t)} tensors")
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))

    # the source/checkpoint the pack names
    have = {s["path"]: s for s in meta.get("sources", [])}
    for p in ck.files:
        s = have.pop(p.name, None)
        if s is None:
            bad(f"{p.name}: not a source of the pack")
        elif s["size"] != p.stat().st_size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
            bad(f"{p.name}: differs from the source/checkpoint the pack records")
    for name in have:
        bad(f"{name}: a source of the pack the source/checkpoint lacks")
    for key, f in (("params_sha256", "params.json"), ("tekken_sha256", "tekken.json")):
        if meta["checkpoint"][key] != hashlib.sha256((ck.dir / f).read_bytes()).hexdigest():
            bad(f"{f}: differs from the one the pack was built from")
    if meta.get("params") != ck.params:
        bad("meta.params differs from the source/checkpoint's params.json")

    # the tensor table against the plan
    g = M.Geometry(ck.params)
    vision = any(n.startswith("v.") for n in meta["tensors"])
    plan = M.Plan(ck, g, vision)
    experts = M.Experts(ck, g)
    if [i[0] for i in plan.items] != list(meta["tensors"]):
        bad("the tensor table's names or order differ from the source/checkpoint's plan")
    kv = M.model_kv(ck, g, meta["name"], vision)

    gpath, goff, _ = m.at("gguf")
    epath, eoff, _ = m.at("experts")
    gmap = np.memmap(gpath, dtype=np.uint8, mode="r")
    emap = np.memmap(epath, dtype=np.uint8, mode="r")

    def same(label, got: bytes, at_map, at):
        want = at_map[at:at + len(got)]
        if len(want) != len(got) or not np.array_equal(np.frombuffer(got, np.uint8), want):
            bad(f"{label}: bytes differ from the conversion of the source/checkpoint")
            return False
        return True

    if m.read("experts.layout") != experts.layout_text():
        bad("experts.layout differs from the source/checkpoint's")
    with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(max(1, workers)) as pool:
        tokenizer.extract_metadata(kv, pathlib.Path(tmp))   # as the converter does: it adds the tokenizer's keys to kv
        if kv != meta["gguf_kv"]:
            bad("meta.gguf_kv differs from the one the source/checkpoint gives")
        for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
            if m.read(f"tokenizer/{p.name}") != p.read_bytes():
                bad(f"tokenizer/{p.name}: differs from the source/checkpoint's")
        at = eoff
        underflow_blocks = 0
        for result in S.bounded_imap(pool, M._job, experts.jobs(), 8):
            if isinstance(result, str):
                raise S.ConvertError(result)
            if isinstance(result, tuple):
                blob, count = result
                underflow_blocks += count
            else:
                blob = result
            same("experts", blob, emap, at) or bad_stop(problems)
            at += len(blob)
        if at - eoff != experts.total:
            bad(f"experts: {at - eoff} bytes verified, the layout has {experts.total}")
        nv = f"; {underflow_blocks} underflow blocks zeroed to UE8M0 127 with zero codes" if experts.dialect == "nvfp4" else ""
        print(f"  experts: {experts.total} bytes repeated from the source/checkpoint{nv}", flush=True)
        if release_pack is not None:
            if experts.dialect != "nvfp4":
                raise S.ConvertError("--release-pack applies to an NVFP4 checkpoint, not MXFP4")
            try:
                cross_check_release(m, ModelFile(release_pack), ck, g, experts, pool)
            except S.ConvertError as e:
                bad(str(e))
        for name, type_name, shape, fn, how in plan.items:
            t = meta["tensors"].get(name)
            nbytes = M.Plan.type_bytes(type_name, shape)
            if t is None or t["type"] != type_name or t["shape"] != list(reversed(shape)) or t["bytes"] != nbytes:
                bad(f"{name}: type, shape or size differs from the plan")
                continue
            if t["offset"] % TENSOR_ALIGN:
                bad(f"{name}: not aligned")
            if isinstance(fn, tuple):
                at = goff + t["offset"]
                for blob in S.bounded_imap(pool, M._job, plan.mx_jobs(fn), 8):
                    if isinstance(blob, str):
                        raise S.ConvertError(f"{name}: {blob}")
                    if not same(name, blob, gmap, at):
                        break
                    at += len(blob)
            else:
                same(name, fn(), gmap, goff + t["offset"])
        print(f"  gguf: {len(plan.items)} tensors repeated from the source/checkpoint", flush=True)
    print(f"{'OK' if not problems else 'FAILED: %d problems' % len(problems)} ({time.time() - t0:.0f} s)")
    return not problems


def bad_stop(problems):
    """A first mismatch in the experts is enough: the rest would only repeat it."""
    raise S.ConvertError(f"{len(problems)} problem(s); stopped at the first expert that differs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--checkpoint", required=True, help="the source/checkpoint directory the pack was built from")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--release-pack", metavar="PACK.basalt",
                    help="compare an NVFP4 pack's experts against this MXFP4 release pack (rejected for MXFP4 input)")
    a = ap.parse_args()
    try:
        sys.exit(0 if verify(a.pack, a.checkpoint, a.workers, a.release_pack) else 1)
    except S.ConvertError as e:
        print("error:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
