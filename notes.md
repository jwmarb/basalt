# Qwen4-35B-A3B NVFP4 -> Basalt engine

Release `qwen4-35b-a3b-nvfp4`: 47 GB in 11 safetensors shards. 256 experts per layer at top-k 8 over 40 layers, GDN value heads
32, QSA indexer `key_length` 128, hyper-connection rank 256, 2048-wide, 1,048,576 context, an FP8 n-gram table of 160,003,584
rows 128 wide, a Qwen3-VL tower and an MTP drafter.

Pack `models/Qwen4-35B-A3B-NVFP4-DQ6_K.basalt` (42 GiB), built with `convert.py --checkpoint qwen4-35b-a3b-nvfp4 --out ...` and
the defaults (dense Q6_K, n-gram rows Q8_0). `-DQ6_K` names the dense projections' format, as `docs/models/qwen38-flash-next.md:10`
defines it; upstream ships no Q6_K, so the suffix is a build parameter, not a release variant.

## The engine's half (106cac10, 26 files)

- `include/basalt/models/qwen4exp/shape.hpp`: a third row `kA3b{2048, 16, 32, 128, 512, 256}` = embd, heads, GDN value heads,
  indexer head width, expert width, hyper-connection rank; `kShapes[]` and `kShapeCount = 3`; `select_shape` picks the row from
  the pack's geometry and refuses any other, naming the built ones.
- Every kernel that holds a width as a compile-time constant is instantiated per shape and called through the active one:
  `prefill/kernels.cu` (includes `kernels_body.inc` three times, `static_assert(kShapeCount == 3)`), `kernels/native_router.cu`
  (512 or 256 experts at 10 or 8 picks, plus the generic), `kernels/native_qsa_indexer.cu` (the 128-wide copies),
  `kernels/qsa_{dec_attn,dec_fused,decode_attn,prompt_attn}.cu` (the 16-head attention), `kernels/fused_gr.cu` +
  `fused_gr_body.inc` (the rank from the shape).
- Host code that reads the active shape: `decode/layer.cpp`, `decode/verify/record_layer.cpp`, `decode/mtp/forward.cpp`,
  `prefill/{routing,combine}.cpp`, `prefill/common.hpp`, `load/model.cpp`, `meta.hpp` (+ the headers `geometry.hpp`,
  `kernels/native_router.hpp`, `prefill/kernels.hpp`, `decode/layout.hpp`).
- `meta.hpp` takes the router's pick count (`expert_used_count`, 1 to 10) and `hyper_connection.low_rank` from the pack.
- Tests: `tests/models/qwen4exp/meta_test.cpp` (`a3b()` and `a3b_release()`, the latter "its full key set, as the converter
  writes it"), `kernels/hc_fused_parity.cpp`, `kernels/route_prior_parity.cpp`.

## The converter's half (e8b94147)

- `tools/convert/checkpoint.py`: `hf_tokenizer_dir()` picks the tokenizer directory by content (`d` or `d/tokenizer-compat`, a
  download tool may leave a stub `tokenizer.json`), and `tokenizer_kv()` reads the template from the tokenizer's own directory --
  "the template travels with the tokenizer it is rendered by".
- `tools/convert/model_sections.py`: `PleFp8` takes the per-tensor scale as BF16 **or** FP32 (this release's is FP32),
  `fp8_rows_to_q8_0` / `fp8_rows_to_iq4_nl` work at the tensor's own `dim` (128 here, not the engine's 160-wide `PLE_DIM`), and
  `conversion["method"]` names the format actually written.
- Tests: `test_checkpoint_qwen4moe.py` 31 OK (FP8 scales both dtypes, the IQ4_NL record, tokenizer-compat, the release's pack),
  `test_qwen4moe_spec.py` 15 OK (`ReleasedA3bTest`), `ctest -R qwen4exp_meta_test` 1/1 Passed.

## Measured on this box (2x RTX 5060 Ti 16 GB, 64 GB DDR4, KV int8, 4,096 cells, `--spec 4`)

| | 2 cards, `--gpu-mode split` | 1 card |
| --- | --- | --- |
| experts | 16.9 GiB in the two cards' VRAM (8.45 each), 2.99 GiB VRAM left | 0 in VRAM, streamed from RAM; 690 MiB left |
| prefill 231 tokens | 247.6-249.8 ms (925-933 tok/s) | 468.8 ms (493 tok/s) |
| decode 32 tokens | 306.2-318.4 ms (100-104 tok/s), two runs | 535.9 ms -- 60 tok/s |
| MTP drafts accepted | 12 of 21, 17 of 30, 8 of 9 | 8 of 11, 30 of 30, 5 of 6 |
| output | continues the prompt (`-35B-A3B-N`, spelling the name) | coherent, different first tokens |

- `--gpu-mode split` requires the engine's expert profile: "a layer split across GPUs needs a model with an expert profile".
  Its name is `qwen4exp-40x256` (`profile_key` = `arch-block_count x expert_count`), now `data/profiles/qwen4exp-40x256.prof`
  (the format `--serve --expert-profile-save` writes).
- `--spec` needs the profile-filled VRAM tier. Without a profile, one card plans "1.94 GiB free, 700 MiB reserved -> 0 slots"
  and refuses; `--expert-cache 384 --vram-reserve-mib 256 --max-context 512` yields a 384-slot tier, but the tier still has to be
  profile-filled to start the verify path.
- The n-gram table streams from the SSD (`--ple-io direct`, the default): PLE 16.2 ms inside the 230-token prefill, the table
  never enters VRAM.
- First request after the load costs 19.8 s wall (graph capture, the per-card hyper-connection staged checks).
- `bin/basalt --model ... --tokens-file ...` (plain generate, no server) also runs: 230-token prefill in 829 ms, 277 tok/s.

## Not checked

- Quality-suite parity against transformers: the release has no reference run.
- The release's 1,048,576 context: two 16 GB cards hold a small fraction of it.
- The vision tower and the drafter beyond the short prompts above.
