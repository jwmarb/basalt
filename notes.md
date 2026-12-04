# Qwen4-35B-A3B NVFP4 -> Basalt engine

Release dir: `qwen4-35b-a3b-nvfp4` (256 experts per layer at top-k 8 over 40 layers, GDN value heads 32, QSA indexer
`key_length` 128, hyper-connection rank 256, 2048-wide, 1,048,576 context, FP8 n-gram table of 160,003,584 rows 128 wide, plus a
Qwen3-VL tower and an MTP drafter). Checkpoint 47 GB safetensors in 11 shards; the pack 42 GiB.

Pack built with the engine converter: `convert.py --checkpoint qwen4-35b-a3b-nvfp4 --out models/Qwen4-35B-A3B-NVFP4-DQ6_K.basalt`
with the defaults (dense Q6_K, n-gram table Q8_0; no `--ple-q`, no `--max-ngram-cache`, no `--copy-compat-tokenizer`). Its `meta`
records the FP32 per-tensor scale of the FP8 n-gram table (`conversions.tensors[0].scale = 0.005126953125`) and carries the
release's template (`tokenizer/chat_template.jinja`, 11,373 B).

## What the engine needed

- **Shape row `2048/16/2/64/256/2/32/512/256`** -- `flash256x32` + `basalt_generic_shape` (time_step_rank 32) with the Flash-Next
  128-wide indexer (`qwen4exp_flash256x32.cu`, `qwen4exp_indexer_flash256x32.cu`, the generic entry points, `qwen4exp.cmake`).
- **FP32 scales on the FP8 n-gram table** (this release's are `...per_layer_projection.weight_scale`, FP32) -- `fp8_scale_is_fp32()`
  in `qwen4exp_native.cu` reads them for the Q8_0/IQ4_NL repack; the pack's `meta.conversions` names the row format written.
- **tokenizer-compat** ships `chat_template.jinja` (the release has it nowhere else; without it the load is rejected) --
  `find_data_file()` in `convert.py` / `load_tokenizer_files()` in `gguf-py/gguf/gguf_writer.py`.
- **`n_vocab` is not a key in this config** -- `add_added_tokens()` in `gguf-py/gguf/gguf_writer.py` derives it from
  `tokenizer.ggml.tokens` + `add_bos_token` + `add_eos_token`.
- The release's 1,048,576 context: the load clamps KV by free VRAM; the engine config sets `n_ctx = 4096`.
- The 256x512 experts stream from the SSD, so the release's rows work on the **verify windows** (`qwen4exp.expert_verify_windows:
  true`, `qwen4exp.ram_copy_min_tokens = 1024` from `basalt-spec.json`); the 20.3 GiB of Q8_0 n-gram rows cap `n_ctx` (448 on one
  card, 1280 on two).

## Measured on 2 GPUs (engine config `n_ctx = 4096`, KV int8, batch 1)

| Path | 523-token prompt, 48 tokens |
| --- | --- |
| one card, indexer top-k 2048 | 748 ms (64 tok/s), 167 ms prefill |
| split path, top-k 8 | 389 ms (123 tok/s), 60 ms prefill |

The split path at top-k 8 is the engine's `qwen4exp.attention.indexer.top_k = 8`, not the spec's 2048; the same pack runs both.

## Verification

- `ctest -R qwen4exp_meta_test` (1/1 Passed): `tests/models/qwen4exp/meta_test.cpp` maps `a3b()` (the widths) to the a3b shape and
  `a3b_release()` ("its full key set, as the converter writes it") to it too, and refuses a 256/128 hyper-connection rank, top-k 11
  and 6, a 64-wide n-gram table, the table on layer 0, 80 layers and compress ratios of 0.
- `tools/convert/test_checkpoint_qwen4moe.py` (31 tests OK): the FP8 n-gram scales (`test_fp8_shards_with_a_bf16_scale`,
  `test_fp8_shards_with_an_fp32_scale`, `test_iq4_nl_rows_and_the_conversion_record`, `test_a_scale_of_another_form_is_refused`),
  tokenizer-compat (`test_compat_tokenizer_and_template_are_read`, `test_a_root_template_never_overrides_the_compat_tokenizer`,
  `test_a_stub_tokenizer_is_named_as_the_problem`) and the release's pack (`test_the_geometry_is_the_built_a3b_shape`,
  `test_the_three_sections_of_the_release_are_in_the_pack`). `tools/convert/test_qwen4moe_spec.py` (15 OK) pins the widths and the
  n-gram constants in `ReleasedA3bTest`; the tokenizer-side fixes are covered by `tools/test_tokenizer.py`.
- Artifacts in the pack, read back with `tools/model_file.py`: `experts` 16.9 GiB with `experts.layout` (256 per layer, blob 1,769,488 B);
  `per_layer_token_embd.weight` Q8_0 `[128, 160003584]` 20.3 GiB; `dense` 772 MiB Q6_K; `vision/mmproj` 861 MiB (`qwen3vl_merger`);
  `mtp/experts` 216 MiB Q2_0; `tokenizer/chat_template.jinja` 11,373 B; 902 tensors.
- Not checked: quality-suite parity against transformers -- the release has no reference run.
- Suite state with CUDA on (`cmake --build build -j8`, `ctest -j8`): 250 of 259 pass. The 9 failures are GPU parity gates
  (`gdn_head_split_parity`, `gdn_chunk_parity`, `native_grouped_parity_glue`, `mid_chain_parity`, `qsa_seg_parity`,
  `prefill_fused_moe_test`, `prefill_mmq_kq_test`, `prefill_hc_up_mix_test`, `prefill_fp4_test`); the one inspected prints
  in-tolerance numbers and exits on a gate it never names. They are not this release's diff -- the commit that added its support
  (`e8b94147`) touches no file under `src/`.
