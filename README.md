# ALDRISE Engine DSV41 V2 (`v2.0.0-w61-serving`)

Pure C++17 / CUDA 13 inference engine and zero-Python OpenAI + Anthropic HTTP/SSE server for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **`4×` (`--tp-size 4`) NVIDIA DGX Spark (`GB10 sm_121a`)** nodes connected over switchless Dual-Rail `400G` ConnectX-7 RoCE v2.

> **Private Checkpoint (`v2.0.0-w61-serving`):** Verified strictly offline against 100% unmodified stock `DeepSeek-V4.1-Flash-1214` target weights — Pure-FP8 dense prefill & decode (`DEC_FP4=0`, `W50_PF_DENSE_FP4=0`, `W50_PF_SHARED_FP4=0`), native routed MXFP4, native BF16 `lm_head`, exact NSA KV cache, full `1M` (`1,048,576`) context & output support, and a standalone pure-C++17 OpenAI + Anthropic serving frontend requiring **zero Python proxy**.

---

## Verified Strictly-Offline Performance (`4× Headless DGX Spark GB10`, `TP = 4`, Pure Native FP8)

All numbers below were measured strictly offline on `4×` headless NVIDIA DGX Sparks (`GB10 sm_121a`, `128 GiB` unified LPDDR5X each) with `configs/golden_w60_flags.json` (`DEC_FP4=0`, `FastBoot` packed cache ready in `40.1 s`, `4/4` pack hits):

| Benchmark | Measured Result | Notes |
|---|---:|---|
| **B=1 Code Decode (`T=0.0`)** | **`118.1 tok/s`** median | Range `115.1–123.1 tok/s` (`125.2–127.3` peak), **`5/5` output gates PASS** |
| **B=1 Prose Decode (`T=0.0`)** | **`76.1–78.1 tok/s`** median | Range `70.0–102.5 tok/s`, **`5/5` output gates PASS** |
| **B=1 Structured Decode (`T=0.0`)** | **`161.5–165.2 tok/s`** median | Range `155.8–209.8 tok/s` (`198.7` med on `w59_r1`), **`5/5` output gates PASS** |
| **Cold Prefill (`32K`)** | **`17,640 tok/s`** (`1.858 s`) | Warm replay **`10–14 ms`** (`2.40M–3.43M tok/s`) |
| **Cold Prefill (`64K`)** | **`18,483 tok/s`** (`3.546 s`) | Warm replay **`21–25 ms`** (`2.88M–3.19M tok/s`) |
| **Cold Prefill (`131K`)** | **`18,493 tok/s`** (`7.087 s`) | Warm replay **`44–47 ms`** (`2.90M–2.95M tok/s`) |
| **Cold Prefill (`262K`)** | **`17,864 tok/s`** (`14.67 s`) | Warm replay **`55–78 ms`** (`3.92M–4.79M tok/s`) |
| **Staggered C4 (`4× 15.5K` in, `400` out)** | **`13.21–14.66 s`** wall (`12.56 s` best med) | **`max_gap = 0.72–0.74 s`**; `100%` complete |
| **C8 Concurrent Code (`8×` streams)** | **`283.2 tok/s`** median agg (`311.3` peak) | Median stream **`46.3 tok/s`** (`317.1` med / `328.1` peak on `w54`) |
| **2-Hop Needles (`16K–128K`)** | **`24 / 24`** (`100%`, `79.6 s`) | Exact retrieval across all 4 depths |
| **Exact Prompt NLL Fidelity** | **`short 1.333273` / `32K 0.558886`** | `55,014` scored tokens, **`0` non-finite**, `0.000000 Δ` |
| **Basic Output Gates** | **`15 / 15 PASS`** | Zero non-finite outputs, `0-ULP` HeadScreen parity |
| **Cold Boot Time (`FastBoot`)** | **`40.1 s`** | `4/4` per-rank packed weight cache hits |

### Realistic 5-Tier Cold Code-Edit Throughput (`100` to `5,000` Lines, `DSV41_COPY_WIDE_MAX=4096`)

| Tier | File Size | Output Tokens | Decode Throughput | E2E Throughput |
|---|---:|---:|---:|---:|
| **Tiny** | `100` lines | `897` (`stop`) | **`173.5 tok/s`** | `124.2 tok/s` |
| **Small** | `300` lines | `3,876` (`stop`) | **`381.3 tok/s`** | `303.6 tok/s` |
| **Medium** | `700` lines | `32,768` | **`268.6 tok/s`** | `248.4 tok/s` |
| **Large** | `1,500` lines | `15,418` (`stop`) | **`363.6 tok/s`** | `315.4 tok/s` |
| **Huge** | `5,000` lines | `32,768` | **`5,013.1 tok/s`** | `3,411.8 tok/s` |

---

## Architecture Highlights (V2 Waves 55–61)

- **Standalone Zero-Python C++17 Serving Stack (`include/v2_chat_template.h`, `src/http_server.cpp`, `include/v2_prompt_logprobs.cuh`):**
  - **Exact DeepSeek-V4.1 Chat Template (`52/52` Jinja2 differential parity):** Native C++17 renderer handling `reasoning_effort`, `enable_thinking` / `thinking` / `thinking_mode`, `drop_thinking`, `tools`, multi-turn `tool_calls` with out-of-order `tool` result reordering, `developer` → `system` folding, `response_format`, and title-generation detection — with zero Python runtime or proxy.
  - **Streaming `<think>` Split & Native DSML Tool-Call Parsing:** Incremental `ThinkStreamSplitter` (`reasoning_content` vs `content`) and `DsmlToolStreamFilter` parsing native DeepSeek DSML tool invocations cleanly into OpenAI `tool_calls` (`finish_reason: "tool_calls"`) and Anthropic `tool_use` blocks (`stop_reason: "tool_use"`) in both JSON and SSE streaming modes.
  - **Native Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`):** Full JSON and Anthropic SSE lifecycle (`message_start` → `content_block_start`/`delta`/`stop` for `thinking`, `text`, and `tool_use` → `message_delta` → `message_stop`) with Anthropic CORS headers (`x-api-key`, `anthropic-version`, `anthropic-beta`), `thinking.budget_tokens`, `stop_sequences`, and prefix-cache `cache_read_input_tokens`.
  - **Exact First-Token `top_logprobs` (`0..20`) & `stop` Sequences:** Opt-in cross-TP exact first-token `logprobs` / `top_logprobs` (`0..20`, FP64 softmax `sum_exp`, zero extra VRAM, zero overhead when off, identical across cold, warm-replay, and SSE paths) + incremental `StopSequenceFilter` across `/v1/completions`, `/v1/chat/completions`, and `/v1/messages` + `stream_options.include_usage` + `POST /tokenize` (`prompt` or `messages`).
  - **Prometheus `/metrics` & Opt-In Think Guard (default OFF):** vLLM-compatible `GET /metrics` exposition (`vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, `vllm:prefix_cache_hits_total`, `vllm:spec_decode_num_accepted_tokens_total`, `dsv41_batch:*`), native `cache_salt` isolation, `64 MiB` HTTP request cap for full `1M` context, and lockstep opt-in thinking caps/loop-break (`max_think_tokens` / `thinking.budget_tokens`, `DSV41_MAX_THINK_TOKS=0`, `DSV41_THINK_LOOP_BREAK=0`, `DSV41_MIN_THINK_BREAK=640`).
- **`0-ULP` 4-Bit Empirical-Cubic `g16` HeadScreen (`DSV41_W60_HEAD_PCA=1`, `src/head_screen.cu`):**
  - Replaces the `170.9 MiB` INT8 screen with a `95.3 MiB` (`-75.6 MiB` VRAM) 4-bit Empirical-Cubic `g16` FP16-MMA screen + 16-segment outward-rounded Cauchy-Schwarz bounds + cross-rank global lower bound (`v2_allmax_top1`) + warp-granular `0-ULP` BF16 refiner (`12.7 ms` GPU init, zero `.pack` rebuild).
  - Cuts live decode head latency from `0.87 ms → 0.51 ms` (`-360` to `-382 µs/step`) with verified `0` token / `0` ULP diffs across `18,304` single-rank + `4,576` full-vocab checks and `15/15` bit-exact RigMark outputs.
- **3-Tier `B=5/7/15` Dynamic Drafting & Hot-Swappable Overlays (`src/dspark_drafter.cu`, `src/engine_tp3.cu`, `src/weight_loader_tp3.cpp`):**
  - 4-bucket per-slot CUDA graph cache (`kRowGraphCache=4`) supporting `DSV41_DRAFT_DYN_TIERS=5,7,15`, `DSV41_DRAFT_DYN_THR=2,4`, `DSV41_DRAFT_DYN_PATHS=1,0,0`, plus `FastBoot`-invariant hot overrides (`DSV41_MTP_OVERLAY_HOT`, `DSV41_CF_MLP_HOT`, `DSV41_DSPARK_BLOCK_SIZE_HOT`).
  - `W56–W58` unified Blackwell decode MoE (`DSV41_W58_MOE_M511=1` dynamic work-queue `gate_up_w58_dynq` + exact-`M` `down_w58_single` for `M=5..16`), `W57` RDMA spin-sync + cancel (`DSV41_W57_SPIN_SYNC=1`, `DSV41_W57_RDMA_CANCEL=1`), and `W57` SAM pricing.
- **Correctness, Context & Hardening Fixes:**
  - Full **`1M` (`1,048,576`) output context** support (`src/http_server.cpp` removes legacy `65,536` output clamp; respects `engine.max_seq_len()`).
  - `active_tags` Engram hot-table pinning (`src/engram_tp3.cu`), wide `mx_cap = 48` fix, `Dual-SAM` early-exit (`14.1 ms → 28.7 µs`), `should_take_copy_fastpath` `copy_hit_ema` & wide-copy pricing guard, `fork_mask` pre-existing runner-up credit, per-width `B1_LAYER_PROF`, sparse key CTA setup pruning (`src/kernels_nsa_mhc.cu`), stray TCP control-port startup hardening (PR `#7`), and HTTP `400` validation for oversized prompts (PR `#8`).

---

## Build

Requires Ubuntu 24.04 ARM64 (`aarch64`), CUDA 13.0+ (`/usr/local/cuda`), `g++` (C++17), `make`, and `libibverbs-dev`:

```bash
make -j$(nproc) all bin/w2b_ring_test bin/test_v2_chat_template bin/test_w61_serving_hooks
```

Verify RDMA ring collectives and Wave 61 serving unit suites locally (no cluster required):

```bash
DSV41_V2_RING_LOOPBACK=1 ./bin/w2b_ring_test
./bin/test_v2_chat_template
./bin/test_w61_serving_hooks
```

---

## Engram Packing (One-Time Per Rank)

```bash
./bin/pack_engram --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --out-dir /path/to/local/engram --tp-size 4 --rank <0..3>
```

---

## Launch (`TP = 4`)

Use the cluster helper with `configs/golden_w60_flags.json`:

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --preset-json configs/golden_w60_flags.json \
  --port 21888
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
