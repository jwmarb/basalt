# Qwen4-MoE

Qwen4-MoE is Hugging Face transformers' `qwen4_moe`: the Qwen4-Exp architecture (Gated DeltaNet and QSA layers, hyper-connections,
per-layer n-gram embeddings, routed experts and a shared one) with the QSA indexer on and widths of its own. It is the
architecture [Flash-Next](qwen38-flash-next.md) runs, so a Qwen4-MoE pack is a `qwen4exp` pack and builds with
`-DBASALT_MODELS=qwen4exp`. The **Qwen4-35B-A3B** shape is checked against the published
[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) release (see *The NVFP4 release's pack*),
whose config keys are pinned in `tools/convert/testdata/qwen4_35b_a3b.json`. Parity of the numbers against transformers is
checked on small randomly initialized models.

## Pack

```sh
python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]
```

The checkpoint is a safetensors release under transformers' tensor names: NVFP4 (per-expert matrices), BF16 (per-expert matrices,
or transformers' fused `gate_up_proj` and `down_proj`) or E4M3 with 128 x 128 block scales (`weight_scale_inv`); BF16 and FP8 experts
are quantized to NVFP4 by the converter with Model Optimizer's rule, dense tensors to Q6_K or Q8_0. The n-gram table may be NVFP4, FP8,
BF16 or F32, sharded or one tensor. A checkpoint with `model.visual.*` gets the vision sections (the Qwen3-VL tower as a
`qwen3vl_merger` projector, which needs its `preprocessor_config.json`; `--no-vision` leaves them out), and one with `mtp.*` tensors
gets the drafter's (dense tensors by name, Q2_0 expert blobs at the model's widths). The metadata carries the config's widths, the
top-k, the router's normalization, the GDN output gate activation and the rope layout. A config with no per-layer embeddings (`ple_layer_ids` empty, the transformers default) converts
to a pack without the n-gram table; a config with several PLE layers gets one table per layer (`per_layer_token_embd.weight`,
`per_layer_token_embd.1.weight`, ...), with the hash constants of the k-th table under `qwen4exp.ple.<k>.`. The engine feeds one PLE layer, the
second, with rows a sixteenth of the hidden size, and refuses any other.

The converter also reads transformers' dense `qwen4` (the same layers with a gated MLP, no experts and no PLE), and a dense GGUF
from llama.cpp's converter, into a `qwen4exp` pack: `ffn_gate`, `ffn_up` and `ffn_down` in each layer, `qwen4exp.feed_forward_length`,
with no `expert_count` and no experts section. The engine then builds no expert cache, RAM copy, pool or peers, and every path (verify
windows, prompt path, single token) runs the gated MLP in place of the router and the experts; a dense model runs on one GPU. Packs from
llama.cpp's Qwen4 GGUFs convert too: its merged `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` weights are split back.

## What the engine takes

One binary runs every built shape. The widths that make a shape (hidden size, attention heads, GDN value heads, indexer head width,
expert width, hyper-connection rank) must be one row of the table below together; the load picks the shape from the pack's metadata
and refuses any other, naming the built ones. The kernels that hold those widths as compile-time constants are built once per shape and called through
the active one, so Flash-Next runs the code it always ran. The layer count, the expert count and the indexer's budget come from the
pack, as do the top-k (1 to 10) and the hash constants of the n-gram embedding.

| | Flash-Next | Qwen4-MoE (transformers defaults) | Qwen4-35B-A3B (NVFP4 release) |
| --- | --- | --- | --- |
| Width, heads | 2560, 24 | 2048, 16 | 2048, 16 |
| GDN value heads | 48 | 32 | 32 |
| Indexer head width | 128 | 256 | 128 |
| Expert width | 640 | 512 | 512 |
| Hyper-connection rank | 320 | 320 | 256 |
| Experts, top-k | 512, 10 | from the pack | 256, 8 (from the pack) |
| GDN output gate | sigmoid | `output_gate_type`, else `hidden_act` (silu) | sigmoid; read from the pack |
| Router top-k normalization | yes | `norm_topk_prob` | yes; read from the pack |
| PLE | the second layer, 160-wide rows | none by default; 128-wide rows on the second layer | the second layer, 128-wide rows |

The Qwen4-35B-A3B row is that release's own config, read off the checkpoint: 40 layers, 256 experts per layer at top-k 8, a
1,048,576 context, the n-gram table on the second layer; its indexer kernels are Flash-Next's 128-wide ones and its attention
kernels Qwen4-MoE's 16-head ones. The routers have warp kernels for 512 or 256 experts and 10 or 8 picks, a generic kernel for any other.
The 2048-wide shapes run on the generic window path: the fused hyper-connection read, the mid chain and the other Flash-Next-only fast
paths stay off for them. The drafter runs at their widths (its fused read stays Flash-Next's).

## Parity

Parity is measured with the [quality suite](../precision/quality-suite.md): a reference file of top-K log-probabilities from
transformers over random token streams, scored with `basalt-bench --quality`. The reference model is built from the pack's own
dequantized weights, so what is left is the engine's arithmetic. The tiny models have a few layers and experts, at each shape's widths.

## The NVFP4 release's pack

The release converts to a 42 GiB pack: 16.9 GiB of NVFP4 routed experts (`experts` and its `experts.layout`, 256 per layer over
40 layers, each blob ending in the FP32 `{s_gate, s_up, s_down}` scales), a Q8_0 n-gram table of 128 x 160,003,584 rows
(`per_layer_token_embd.weight`, 20.3 GiB), 1.1 GiB of Q6_K dense tensors, the Qwen3-VL tower (`vision/mmproj`, 861 MiB, with
`vision/text_vocab`) and the Q2_0 drafter (`mtp/dense`, `mtp/experts`).

Checked on it, on two RTX 5060 Ti (16 GB each) at 4,096 cells and KV int8: the widths above are pinned in
`tools/convert/testdata/qwen4_35b_a3b.json` and asserted by `ReleasedA3bTest`; the shape is a row of `qwen4exp_meta_test`; the
split path holds all 16.9 GiB of experts in the two cards' VRAM, prefills 231 tokens in 248 ms and decodes 32 tokens in
306-318 ms (100-104 tok/s, the drafter accepting 12 of 21 and 12 of 23 drafts), where one card streams the experts from RAM and takes 536 ms (60 tok/s).
`--gpu-mode split` needs the engine's expert profile, `data/profiles/qwen4exp-40x256.prof`. Its `meta` records the FP32
per-tensor scale of the release's FP8 n-gram table (`conversions.tensors[0].scale`), and it carries the template
tokenizer-compat ships (`tokenizer/chat_template.jinja`, 11,373 B): the release ships it nowhere else, so a pack built
without that fix has no template and the engine refuses the load.

Not checked: quality-suite parity of these numbers against transformers, which has no reference run for a release it never shipped.
