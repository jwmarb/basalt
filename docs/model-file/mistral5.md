# Mistral 5 Nano pack

The pack (`Mistral-5-Nano-Preview-MXFP4.basalt`) is built from Mistral's consolidated release alone
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, Mistral 5 Ecosystem Open-Weight License): `consolidated-*.safetensors`,
`params.json` and `tekken.json`. The MTP drafter's block is in the release. [checkpoint_mistral5.py](../../tools/convert/checkpoint_mistral5.py)
is what `convert.py --checkpoint` runs on a directory that holds `params.json` and `tekken.json`; `--drafter` and `--head`
do not apply.

The built pack is on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

To convert it yourself:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 \
  --local-dir Mistral-5-Nano-Preview
python3 tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview \
  --out Mistral-5-Nano-Preview-MXFP4.basalt --workers 16
```

`--no-vision` leaves the image encoder out; `--name` sets the name the API reports. The conversion reads the release once,
holds no tensor whole, and takes a few minutes on a machine with enough cores and a fast disk.

## What the file holds

The model has 72 blocks (32 DeltaProduct mixers, 8 sparse attention, 28 MoE and 4 dense MLP) and the MTP block.

| Part | Format |
| --- | --- |
| Routed experts of the 28 MoE layers and the MTP block (512 a layer, top 10, hidden 3,072, expert width 4,096, latent 768) | MXFP4, the release's bits, packed unchanged |
| Sparse attention projections, indexer queries | MXFP8 under the release's own block-32 scales |
| Shared experts, dense MLPs, MTP input projection | MXFP8 under the release's own block-32 scales |
| DeltaProduct mixer projections | MXFP8, the smallest power-of-two scale per 32 values |
| Output head | MXFP8, the smallest power-of-two scale per 32 values (the drafter screens with a 2-bit copy of it made at load; the main model verifies) |
| Token embedding, routers, latent projections, decay and beta projections, indexer keys and head weights | BF16, as stored |
| Norms, short convolutions, decay terms, residual streams' read, write and retain logits, router biases | F32 |
| Vision tower, merger and adapter | BF16, as stored |

## NVFP4 W4A16 input

The same converter also accepts primitive-ai's NVFP4 W4A16 repack of the release
(`NemoChonk-Nano-95B-A7B-Preview-NVFP4A16`). Only the routed experts' tensors differ:

| Tensor | Stored form |
| --- | --- |
| `{p}experts.{e}.{w1,w2}.weight` | U8 `[rows, cols/2]`, E2M1 nibble pairs, low nibble the earlier element |
| `{p}experts.{e}.{w1,w2}.weight_scale` | F8_E4M3 `[rows, cols/16]`, one scale per 16 values, two adjacent blocks per source 32-value block |
| `{p}experts.{e}.{w1,w2}.weight_scale_2` | F32 `[1]`, one per matrix, stored as-is |

`p` is each MoE layer's prefix (and `mtp_layers.0.` for the MTP block). MXFP4 packs instead have U8
`weight_scale [rows, cols/32]` and no `weight_scale_2`; the converter requires every expert matrix to use one dialect.
`params.json`'s `quantization.routed_experts_qformat` is checked against the tensors when present, but the tensors
decide: a disagreement prints a `warning:` on stderr instead of refusing the checkpoint.

Forward, per matrix: `emax` is the largest source E8M0 scale byte, `weight_scale_2 = 2^(emax - 127) / 256 =
2^(emax - 135)`, and a source 32-value block with exponent `e` becomes two NVFP4 blocks whose E4M3 scale is
`2^(e - emax + 8)`. That is exact while `e >= emax - 17` (below it the E4M3 scale underflows to 0), and the packed code
bytes are left unchanged.

The inverse recovers the MXFP4 (type 39) pack bit-exact:

- `k = log2(weight_scale_2)`, `emax = k + 135`, requiring `0 <= emax <= 254` and an exact FP32 power of two.
- Every pair of adjacent E4M3 scale bytes (the two 16-value halves of a 32-value block) must be equal. A nonzero byte must be an exact positive power of two `2^k`
  (normal exponent with zero mantissa, or a one-hot subnormal), giving `e = k + emax - 8`.
- Require `0 <= e <= 254`, `e <= emax` and `emax - e <= 17`; emit E8M0 byte `e` and copy the 16 code bytes unchanged.
- A zero E4M3 scale pair is the underflowed block: emit E8M0 byte 127 and zero the block's 32 E2M1 codes.

Conversion and `--verify` report how many blocks the underflow convention zeroed (19,703,425 for the real NVFP4
checkpoint); `--release-pack` also counts separately those whose MXFP4 release block differs.

Anything the forward transform could not produce (unequal paired scales, a non-power-of-two E4M3 byte, a bad
`weight_scale_2`, an out-of-range exponent, mixed dialects) is refused. The emitted pack is ordinary MXFP4: the
`experts` layout is unchanged, type 39 `[w1 | w2]` with no gate and no tail, and `meta.checkpoint.experts_nvfp4`
records the convention. No new pack type, layout or engine version is introduced.

## Sections

- `experts`, `experts.layout`: the routed experts of the 28 MoE layers and of the MTP block (last), 512 to a layer, one MXFP4
  (ggml type 39, 17 bytes per 32 values) blob per expert in `[up | down]` order (there is no gate matrix), packed bit for bit
  from the release's E2M1 nibbles and UE8M0 block scales (or, from an NVFP4 checkpoint, inverted bit-exact as
  described above). `experts.layout` has one `layer gu_type d_type offset blob_bytes`
  line per layer after a header line.
- `gguf`: every other tensor under Basalt's `mistral5` names, each in one form (`meta.tensors` gives type, shape, size and how
  it was made):
  - MXFP8 (type 46, four UE8M0 scales then 128 E4M3 codes per 128 values), rounded once from BF16: under the release's
    own block-32 scales for the sparse attention's projections, the indexer's queries, the shared experts, the dense MLPs and
    the MTP input projection (`mxfp8_release`); under the smallest power-of-two scale per 32 values that brings the largest
    magnitude within 448 for the DeltaProduct projections and the output head (`mxfp8_own`).
  - BF16 as stored: the token embedding, the routers, the latent projections, the decay and beta projections, the indexer's
    keys and head weights, and the vision tower, merger and adapter.
  - F32: norms, the short convolutions, decay terms, the residual streams' read, write and retain logits, router biases.
- `tokenizer/*`: the vocabulary, merges, token types and a tokenizer file, from `tekken.json` (the byte-level ranks as
  merges; the 1,000 control tokens first).
- `meta`: the model's settings from `params.json` (`gguf_kv`), the tensor table, the sources (file names, sizes and a
  fingerprint of each shard), the hashes of `params.json` and `tekken.json`, and the license.

There is no `vision/mmproj` section: the image encoder's tensors (`v.*`) are in `gguf`, and the engine stages them from there.
How each tensor rounds and what it costs in quality: [precision](../precision/mistral5.md).

## Verify

```sh
python3 tools/convert/convert.py --verify Mistral-5-Nano-Preview-MXFP4.basalt --checkpoint Mistral-5-Nano-Preview --workers 16
```

reads the pack back against the source it was built from and writes nothing: every section's SHA-256, the sources and the
two JSON files against `meta`, the tensor table against the converter's plan of the source, every expert and every tensor
repeated from the source (the roundings are deterministic) and compared byte for byte, the experts layout, and the
tokenizer sections. `--checkpoint` may be either the consolidated release or the NVFP4 W4A16 checkpoint the pack was built
from; for an NVFP4 pack it also reports the number of underflow blocks zeroed by the convention. It exits 0 when
everything agrees.

For a pack built from the NVFP4 checkpoint, `--release-pack` additionally compares its experts against the MXFP4 release
pack (refused if the candidate is MXFP4, if the release is not an MXFP4 release pack, or if candidate and release are the
same file):

```sh
python3 tools/convert/convert.py --verify Mistral-5-Nano-Preview-NVFP4.basalt \
  --checkpoint NemoChonk-Nano-95B-A7B-Preview-NVFP4A16 \
  --release-pack Mistral-5-Nano-Preview-MXFP4.basalt --workers 16
```

The same check is available standalone as
`tools/convert/verify_mistral5.py PACK --checkpoint DIR [--release-pack RELEASE.basalt] [--workers N]`.
`tools/convert/test_checkpoint_mistral5.py` converts and verifies a small synthetic release and shows that a flipped byte
in any section kind is refused.
