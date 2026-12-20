# Muse Glimmer 1.5 30B INT4

Architecture id `museglimmer`: a dense, text-only 30B model with 52 layers, hidden width 6,656,
FFN width 19,968, 32 query heads and 2 key/value heads. The converter pads each attention head to
256 values for the dense stack; the rotary width remains 128. The packed DFlash 2 drafter is optional
at conversion time and is used by default when present (`--spec 16`).

## Context and hardware limits

This build supports **text only** and the pack's **1,048,576-token** context (`--max-context` is
clamped to the pack's `context_length`). The 52 attention layers use Muse's real per-layer attention
pattern: 39 sliding-window layers with a 2,048-token window and RoPE, and 13 global full-attention
layers without RoPE. Sliding layers keep ring caches (window plus one attention tile) instead of the
full context, so long contexts only scale the 13 global layers' KV cache. The vision tower is not
enabled. The model is intended for the native **sm_86 FRACQ4 INT4 kernels**.

Two cards can run **peer** mode: the main card runs every layer and decodes, while the second reads
the last layers of long prompts in **512-token chunks**. Peer mode requires a context greater than
**1024 tokens** (two chunks); shorter reads stay on the main card. Up to **eight cards** can run
**split** mode, dividing layers and their KV/state. Sliding-window attention supports **fp16 and
int8** KV only; `nvfp4` and `k8v5` are refused for Muse, and the shared KV pool is disabled in favor
of per-layer caches. The text-only and **direct/no-graph** behavior is unchanged: FRACQ4 products use
stream-ordered scratch, so this adapter always takes the direct path and does not capture CUDA graphs
for the model or its drafter.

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
`gpu-mode peer` on two cards / `gpu-mode split` on up to eight. Use `--spec 0` for plain decoding or
the default `--spec 16` with the packed drafter. Very long contexts make the 13 global layers' KV
cache large; use `--kv int8` and a layer split to fit them across cards.
