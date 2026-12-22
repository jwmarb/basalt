# Mistral 5 Nano pack

The pack (`Mistral-5-Nano-Preview-MXFP4.basalt`) is built from Mistral's consolidated release alone
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, Mistral 5 Ecosystem Open-Weight License): `consolidated-*.safetensors`,
`params.json` and `tekken.json`. The MTP drafter's block is in the release. [checkpoint_mistral5.py](../../tools/convert/checkpoint_mistral5.py)
is what `convert.py --checkpoint` runs on a directory that holds `params.json` and `tekken.json`; `--head`
does not apply, and `--drafter` does not apply to `--checkpoint` conversion for a Mistral 5 release: a DFlash 2 block
drafter attaches to a built pack as its `dflash2` section instead (`--drafter DIR --into PACK.basalt`, below), and
`--verify PACK.basalt --checkpoint DIR --drafter DIR` checks the attached section.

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

## Sections

- `experts`, `experts.layout`: the routed experts of the 28 MoE layers and of the MTP block (last), 512 to a layer, one MXFP4
  (ggml type 39, 17 bytes per 32 values) blob per expert in `[up | down]` order (there is no gate matrix), packed bit for bit
  from the release's E2M1 nibbles and UE8M0 block scales. `experts.layout` has one `layer gu_type d_type offset blob_bytes`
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
- `dflash2` (optional): a DFlash 2 block drafter attached to a built pack with
  `python3 tools/convert/convert.py --drafter DFLASH2_DIR --into PACK.basalt --undo-dir DIR` (`--roll-back` restores the
  pack). Its `fc`, attention and MLP projections are NVFP4_PLANES where their dimensions fit (rows a multiple of 128, K
  of 64; a layer's `q`, `k` and `v`, and its `gate` and `up`, only together), else Q8_0 where the columns are a
  multiple of 32, else BF16; the convolutions' kernels, the candidate selector and the norms BF16 as stored, as
  `tools/convert/dflash2_attach.py` rounds them. `meta.dflash2` records the drafter's geometry (target layers, block
  width, sliding window) and each tensor's type, offset and bytes; the drafter's `model.safetensors` joins the sources.
  `convert.py --verify PACK --checkpoint DIR --drafter DFLASH2_DIR` rounds every tensor again from that file and
  compares it byte for byte.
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

reads the pack back against the release it was built from and writes nothing: every section's SHA-256, the sources and the
two JSON files against `meta`, the tensor table against the converter's plan of the release, every expert and every tensor
repeated from the release (the roundings are deterministic) and compared byte for byte, the experts layout, and the
tokenizer sections. A pack with a `dflash2` section takes `--drafter DFLASH2_DIR` as well: the drafter's
`model.safetensors` is checked against the pack's sources and every tensor of `dflash2` is rounded again from it and
compared byte for byte; without `--drafter`, verify refuses a pack carrying the section. It exits 0 when everything
agrees. `tools/convert/test_checkpoint_mistral5.py` converts and verifies a small synthetic release and shows that a
flipped byte in any section kind is refused; `tools/convert/test_verify_mistral5.py` does the same for the drafter's
section checks.
