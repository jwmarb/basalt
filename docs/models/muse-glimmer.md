# Muse Glimmer 1.5 30B INT4

Architecture id `museglimmer`: a dense, text-only 30B model with 52 layers, hidden width 6,656,
FFN width 19,968, 32 query heads and 2 key/value heads. The converter pads each attention head to
256 values for the dense stack; the rotary width remains 128. The packed DFlash 2 drafter is optional
at conversion time and is used by default when present (`--spec 16`).

## Context and hardware limits

This MVP supports **text only** and `--max-context` up to **2048**. Larger requests are
capped at 2048: the pack's sliding window is 2048, so within this cap the sliding and full-attention
layers have the same visible history. The release's longer context and vision tower are not enabled.
The model is intended for the native **sm_86 FRACQ4 INT4 kernels**.

Two cards can run **peer** mode: the main card runs every layer and decodes, while the second reads
the last layers of long prompts in **512-token chunks**. Peer mode requires a context greater than
**1024 tokens** (two chunks); shorter reads stay on the main card. Up to **eight cards** can run
**split** mode, dividing layers and their KV/state. Multi-GPU KV moves **fp16 and int8** cells only;
`nvfp4` and `k8v5` remain single-card. The text-only and **direct/no-graph** behavior is unchanged:
FRACQ4 products use stream-ordered scratch, so this adapter always takes the direct path and does not
capture CUDA graphs for the model or its drafter.

## Convert a pack

The source repositories are
[`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
and its packed DFlash 2 assistant,
[`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant).
Download them into local directories, then run:

```sh
python3 tools/convert/convert.py \
  --checkpoint /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --drafter /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --out Muse-Glimmer-1.5-30B-INT4.basalt
```

Omit `--drafter` for a target-only pack. The converter writes FRACQ4 type 47 weights without
requantizing their source codes, scales and offsets. Attention padding, the centered norms, the
BF16 token embedding and the drafter's Q8_0 convolution projections are prepared by the converter;
the adapter reads that layout directly. No converter changes are needed for this adapter.

Run the resulting pack with the usual command, for example `basalt serve PACK`, with one GPU, or select
`gpu-mode peer` on two cards / `gpu-mode split` on up to eight. The context remains capped at 2048.
Use `--spec 0` for plain decoding or the default `--spec 16` with the packed drafter.
