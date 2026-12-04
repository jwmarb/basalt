# notes

## Qwen4-35B-A3B-NVFP4 -> .basalt

Checkpoint: `/home/joseph/models/qwen4-35b-a3b-nvfp4` (11 shards, 44 GiB).
Pack: `models/Qwen4-35B-A3B-NVFP4-DQ6_K.basalt` (45 GiB, converted with `--ple-q iq4_nl`).

Non-obvious findings, fixed in `e8b94147`:

- **This release's n-gram table keeps its per-tensor `weight_scale` in FP32.**
  `model_sections.PleFp8` (reached through `ple_table`) read the FP8 shards' scale
  as BF16 only, as Qwen's FP8 releases store it that way; the scale dtype is now
  taken from the tensor, and a scale that is neither is refused.
- **The Hugging Face tokenizer is in `tokenizer-compat/`, the root's is tiktoken's.**
  The old choice in `tokenizer_kv` was by which file exists, so the root's tiktoken
  `tokenizer.json` won and the chat template that lives next to the HF tokenizer was
  dropped. `hf_tokenizer_dir` now picks the directory whose `tokenizer.json` is a
  byte-level BPE, and the template is read from that same directory.
- **The pack's conversion record stated `Q8_0` rows even under `--ple-q iq4_nl`.**
  `PLE_FP8_METHOD` records the row format that was actually written, so a
  `qwen4moe_spec.json` consumer sees the truth.
- Pins for the release are in `tools/convert/testdata/qwen4_35b_a3b.json`
  (160,003,584 n-gram rows and the release's own hashing constants), and
  `tests/models/qwen4exp/meta_test.cpp` covers the third built width set.

Tests: `cd tools/convert && python3 -m unittest test_checkpoint_qwen4moe test_qwen4moe_spec`
-> 46 tests, OK. The C++ `meta_test.cpp` change is in the same commit; `bin/basalt` here
predates it, so that test was not rebuilt.

## Local serving config

Served as `qwen4-35b-a3b` through the gateway: `basalt-inc/serve.sh` entry,
`/home/joseph/proxy-10006.py` (proxy :10006 -> engine :8136), `basalt-inc/models.yaml`
(`Qwen4-35b-a3b-inc`, `tensor_parallel_size: 2`, `max_loras: 1`), engine config
`/home/joseph/qwen4/basalt_config.json` with its `.prof` profiles.

Validated through the gateway, not just a status check: `:10006/start` reached
`running` in ~83 s and one chat completion returned `content: "6"` with
`reasoning_content` populated (39 prompt / 19 completion tokens, HTTP 200). A cold swap
costs ~2-3 min: the previous model is stopped, ~24 GiB is freed, then the engine loads
and warms up.
