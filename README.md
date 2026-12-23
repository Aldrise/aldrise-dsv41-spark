# ALDRISE Engine DSV41 V2 (`v2.0.1`)

[![ALDRISE Engine DSV41 V2](assets/aldrise-dsv41-v2-release.gif)](https://aldrise.com/assets/aldrise-dsv41-v2-release.mp4)

[Watch full 1080p60 release video](https://aldrise.com/assets/aldrise-dsv41-v2-release.mp4) · [Technical Release Notes](https://aldrise.com/releases/dsv41-v2/) · [Optional HuggingFace Overlay](https://huggingface.co/ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121)

Pure C++17 / CUDA 13 inference engine and zero-Python OpenAI + Anthropic HTTP/SSE server for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **`4×` (`--tp-size 4`) NVIDIA DGX Spark (`GB10 sm_121a`)** nodes connected over Dual-Rail `400G` ConnectX-7 RoCE v2 (both switchless direct-ring and switched `TOPO_MESH_4` fabrics).

> **100% Strict Native Target Precision (`v2.0.1` Default):** Runs unmodified stock `DeepSeek-V4.1-Flash-1214` weights with **zero FP4 target activations anywhere** — Pure-FP8 dense projections (`PF_DENSE_FP4=0`, `PF_SHARED_FP4=0`, `PF_WOA_FP4=0`, `PF_ATTN_KV_FP4=0`, `PF_WQB_NVF4_Q=0`), native `MXFP8 × MXFP4` routed MoE in both prefill and decode (`DSV41_W72_PF_MOE_NATIVE=1`, `DSV41_PF_MOE_FP4=0`, `DEC_FP4=0`, `FP4_MODE=0`, `DSV41_W50_DEC_FP4_WIDE=0`), native BF16 `lm_head` (`129,280` vocab), native BF16 ReduceScatter wire (`DSV41_V2_RS_FP8=0`), exact BF16/MXFP8 NSA KV cache, and `0-ULP` reversible `FP8H-P2144` / `BF16X-A5` weight codecs; MXFP4 sparse indexer + optional FP4 drafter (`DSV41_DRAFT_FP4=79`).
>
> **Zero-Rebuild `.pack` Cache Compatibility (`v2.0.0 → v2.0.1`):** `configs/golden_w72_flags.json` defaults to `DSV41_PF_MOE_FP4=0` + `DSV41_W72_PF_MOE_NATIVE=1` for fresh clusters. On existing `v2.0.0` clusters with read-only pre-built `.pack` caches, export `DSV41_PF_MOE_FP4=1` alongside `DSV41_W72_PF_MOE_NATIVE=1` to reuse your `.pack` files verbatim (`include/v2_packed_cache_flags.h` unchanged) while unconditionally forcing strict-native `MXFP8 × MXFP4` routed-MoE prefill math.

---

## Verified Strictly-Offline Performance (`4× Headless DGX Spark GB10`, `TP = 4`, `v2.0.1`)

All numbers below were measured strictly offline across the full 7-lane offline suite on `4×` headless NVIDIA DGX Sparks (`GB10 sm_121a`, `128 GiB` unified LPDDR5X each) with the `v2.0.1` strict-native preset (`configs/golden_w72_flags.json`, stock CUDA 13.0, unmodified stock target weights, `FastBoot` ready in `28.05 s`, `4/4` pack hits, bundled `assets/cfmlp_1214_w58_b15.bin` + `assets/vocab_lut_49152.bin` + optional lossless `fp8_u11_spark_super.safetensors` drafter overlay):

| Benchmark | Measured Result (`v2.0.1`) | Notes |
|---|---:|---|
| **Prompt-Logprob NLL Fidelity** | **`0.871365`** overall | **`short 1.296022` / `32K 0.553487`**, **`0`** non-finite (100% strict native target math) |
| **2-Hop Needles (`16K–131K`)** | **`24 / 24`** (`100%`) | Exact retrieval across all depths (`16K`, `32K`, `65K`, `131K`) |
| **Quality Suite** | **`10 / 12`** | Strict-native `T=0.0` evaluation |
| **B=1 Prose Decode (`T=0.0`)** | **`85.6 tok/s`** | RigMark **`5/5` output gates PASS** |
| **B=1 Code Decode (`T=0.0`)** | **`116.7 tok/s`** | RigMark **`5/5` output gates PASS** |
| **B=1 Structured Decode (`T=0.0`)** | **`174.7 tok/s`** | RigMark **`5/5` output gates PASS** (`15/15` total) |
| **Cold Prefill (`8K`, `cached_tokens=0`)** | **`14,861 tok/s`** | Strict-native `MXFP8 × MXFP4` routed MoE |
| **Cold Prefill (`32K`, `cached_tokens=0`)** | **`18,044 tok/s`** | Peak **`18,139 tok/s`**; warm replay **`0.014 s`** |
| **Cold Prefill (`65K`, `cached_tokens=0`)** | **`18,652 tok/s`** | Strict-native `MXFP8 × MXFP4` routed MoE |
| **Cold Prefill (`131K`, `cached_tokens=0`)** | **`18,836 tok/s`** | Peak **`18,849 tok/s`** |
| **Cold Prefill (`262K`, `cached_tokens=0`)** | **`18,611 tok/s`** | Warm replay **`0.064 s`** (**`4.08M tok/s`**) |
| **Concurrent Throughput (`C=1 / 2 / 4 / 8`)** | **`83.0 / 119.9 / 175.2 / 267.8 tok/s`** | Continuous batching across `4×` GB10 |
| **Staggered C4 (`4× 15.5K` in, `400` out)** | **`15.31 s`** median wall *(best **`14.99 s`** rep 3)* | **`max_gap = 1.06 s`**; `100%` complete |
| **60K `"Thinking OFF → ON"` KV Cache Reuse** | **`59,835 / 59,836` (`99.998%`)** | TTFT **`3,644 ms → 116.0 ms` (`31.4×` speedup)** |
| **SieveTok ARM NEON BPE Tokenizer** | **`290 MB/s` code / `1,720 MB/s` JSON** (`1.87 GB/s` steady) | **`0` mismatches across `453,975` tokens** (`61/61` HF exact) |
| **Cold Boot Time (`FastBoot`)** | **`28.05 s`** | `4/4` per-rank packed weight cache hits |
| **Unit & Static Audits** | **6/6 suites PASS (`280+201+8+7`), `LOCAL>0: 0`** | `0` compiler warnings across all `4,833` compiled `sm_121a` device functions |

### Audited 5-Tier Cold Code-Edit Throughput (`100` to `5,000` Lines, AST-Verified, `cached_tokens=0`, `32K` Cap, `v2.0.1`)

| Tier | File Size | Output Tokens | TTFT | Decode Throughput | E2E Throughput |
|---|---:|---:|---:|---:|---:|
| **Tiny** (`parcel_quote.py`) | `100` lines | `954` (`stop`) | `0.654 s` | **`144.8 tok/s`** | `131.8 tok/s` |
| **Small** (`dispatch.ts`) | `300` lines | `4,576` (`stop`) | `0.494 s` | **`381.8 tok/s`** | `366.8 tok/s` |
| **Medium** (`telemetry.cpp`) | `700` lines | `9,058` (`stop`) | `0.729 s` | **`513.3 tok/s`** | `493.0 tok/s` |
| **Large** (`fulfillment.py`) | `1,500` lines | `15,389` (`stop`) | `1.069 s` | **`860.4 tok/s`** | `811.9 tok/s` |
| **Huge** (`operations.py`) | `5,000` lines | `32,768` (`length`) | `2.982 s` | **`5,579.8 tok/s`** | **`3,700.1 tok/s`** |

---

## What's New in `v2.0.1` (Waves 71–73 + Critical Correctness Hardening)

- **Strict-Native Prefill & Decode Kernels (`DSV41_W72_PF_MOE_NATIVE=1`):**
  - Eliminates dynamic FP4 routed-MoE prefill activations (`DSV41_PF_MOE_FP4=0`, `DSV41_V2_RS_FP8=0`, `DSV41_W50_DEC_FP4_WIDE=0`) while matching or exceeding `v2.0.0` speed via Wave 72/73 Blackwell kernels: `W73_W13=4`, `W73_WOA_CUSTOM=3`, `W73_SHARED_FUSED=2`, `W73_DENSE_SMEMA=2`, `W73_DSPARK_TC_ATTN=1`, `W73_OWNER_BANDOV=1`, `W73_MHCA_OPT=5`, `W73_SP64=5`, `W73_RS_MHC_L2OPT=7`, `W73_WOB_SLICES=2`, `W73_IDX_OVERLAP=2`, and DP-tree + `DRAFT_CHAIN2` speculation.
  - **Cyclic-Sharded Zero-RDMA Pruned Draft Head (`DSV41_W71_DRAFT_VOCAB_PRUNE=3`, `DSV41_W73_PRUNE3_CYCLIC=1`):** Ships relative `assets/vocab_lut_49152.bin` (`49,152` static tokens + `2,048` dynamic OOV slots) and `assets/cfmlp_1214_w58_b15.bin` with balanced per-rank cyclic sharding.
- **Critical Correctness & Long-Context Fixes:**
  - **P0 Long-Context Bounded-Prefill Indexing Fix (`topk_row_off = j_off`, resolves #11):** Addresses `d_topk_idxs_` in full chunk coordinates across `v2_index_mxfp4`, `v2_index_mxfp4_tail`, `v2_index_legacy`, `v2_attn_apply`, and `v2_attn_apply_to_woa` so late layers (`L21–39`) that skip prefix rows never read an earlier token's top-k list.
  - **3 Critical Prefill MoE CUDA Data-Race Fixes (`include/v2_tma_moe.cuh`):** Fixes synchronization/data races in `k_split_tiles_64`, `w13_64x192`, and `w2_tile_y_128`.
  - **`>376K..1M` Context Indexer SMEM Overflow Fix (`include/v2_mxfp4_index.cuh`):** Dynamically spills bitsets to global scratch when shared memory bounds would otherwise overflow at `>376K..1M` context lengths.
  - **Wide-Verify `M=65..128` Safety Fix (`include/v2_decode_moe.cuh`) & 3 Defense-in-Depth Fixes:** Extends decode MoE down-projection dispatch cleanly through `M=96/128`, and hardens `mxfp4_score_main_q8`, `down_fused_w66_zs_bandov_kernel`, and `include/v2_lean_rdma.cuh`.
  - **Community Fixes (credit `@Blackwellboy`):**
    - Packed-prefill Engram user-prefetch isolation (`text_key` + `set_packed`, fixes #10).
    - Batch-mode follow-up safety after `logprobs` or 1-token repeat requests (`batch_run_exclusive` & `batch_warm_restore_local`, fixes #12).
    - Per-bank `slot_hist_cap(b)` bounds check in `compute_hash_provisional_tree_batch` for `>135K` bank-0 chats under concurrency (fixes #13).
- **HTTP/1.1 Chunked Streaming & Incremental Tool Calls (`src/http_server.cpp`, `include/v2_chat_template.h`):**
  - RFC 9112 `Transfer-Encoding: chunked` SSE responses (`X-Accel-Buffering: no`), `Expect: 100-continue` handling, chunked POST request body decoding, true incremental streaming deltas for OpenAI `tool_calls` and Anthropic `tool_use` blocks, and opt-in `DSV41_THINK_LOOP_BREAK` (default `0`).

---

## Core Architecture Highlights (V2 Waves 55–73)

- **SieveTok ARM NEON BPE Tokenizer (`include/neon_bpe_dsv41.hpp`):** Boot-time BPE-verified exact 2B/8B/16B single-token sieves + bit-parallel ARM NEON `vqtbl1q_u8` 64B ASCII pre-tokenizer (exact Unicode 15.0 scalar fallback) + stateless per-call L2-resident miss dedup cache (`1.63×–2.63×` faster tokenization up to `1.87 GB/s`, `61/61` HuggingFace `AutoTokenizer` differential prompts with `0` mismatches across `453,975` tokens).
- **Switched-Fabric `TOPO_MESH_4` & `DSV41_ROCE_CIDR` (`src/rdma_tp3_dsv41.cu`, `include/v2_lean_rdma.cuh`):** Supports custom RoCE subnets (`DSV41_ROCE_CIDR`) and synthesizes a balanced dual-rail logical 4-node ring on switched 1/2/4-port fabrics so V2 collectives and continuous batching stay active alongside direct switchless `/24` rings.
- **Standalone Zero-Python C++17 Serving Stack (`include/v2_chat_template.h`, `src/http_server.cpp`, `include/v2_prompt_logprobs.cuh`):**
  - Single-pass JSON DOM parse (eliminates double full-DOM parsing on `64K–262K` payloads), `30 s` `SO_SNDTIMEO` with bounded `poll(POLLOUT)` retry, multi-rank `top_p`/`top_k` lockstep batch draft sync, and `max_think_tokens` preservation across warm cache replays.
  - **Exact DeepSeek-V4.1 Chat Template (`52/52` Jinja2 differential parity):** Native C++17 renderer handling `reasoning_effort`, `enable_thinking` / `thinking` / `thinking_mode`, `drop_thinking`, `tools`, multi-turn `tool_calls` with out-of-order `tool` result reordering, `developer` → `system` folding, `response_format`, and title-generation detection — with zero Python runtime or proxy.
  - **Streaming `<think>` Split & Incremental Native DSML Tool-Call Parsing:** Incremental `ThinkStreamSplitter` (`reasoning_content` vs `content`) and `DsmlToolStreamFilter` streaming native DeepSeek DSML tool invocations live into OpenAI `tool_calls` (`finish_reason: "tool_calls"`) and Anthropic `tool_use` blocks (`stop_reason: "tool_use"`) in both JSON and SSE modes.
  - **Native Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`):** Full JSON and Anthropic SSE lifecycle (`message_start` → `content_block_start`/`delta`/`stop` for `thinking`, `text`, and `tool_use` → `message_delta` → `message_stop`) with Anthropic CORS headers (`x-api-key`, `anthropic-version`, `anthropic-beta`), `thinking.budget_tokens`, `stop_sequences`, and prefix-cache `cache_read_input_tokens`.
  - **Exact First-Token `top_logprobs` (`0..20`) & `stop` Sequences:** Opt-in cross-TP exact first-token `logprobs` / `top_logprobs` (`0..20`, FP64 softmax `sum_exp`, zero extra VRAM, zero overhead when off, identical across cold, warm-replay, and SSE paths) + incremental `StopSequenceFilter` across `/v1/completions`, `/v1/chat/completions`, and `/v1/messages` + `stream_options.include_usage` + `POST /tokenize` (`prompt` or `messages`).
  - **OpenMetrics / Prometheus `/metrics` & Opt-In Think Guard (default OFF):** Standard OpenMetrics / Prometheus `GET /metrics` exposition (prompt/generation token counters, prefix cache queries/hits, speculative draft/accept counters, and `dsv41_batch:*` gauges), native `cache_salt` isolation, `64 MiB` HTTP request cap for full `1M` context, and lockstep opt-in thinking caps/loop-break (`max_think_tokens` / `thinking.budget_tokens`, `DSV41_MAX_THINK_TOKS=0`, `DSV41_THINK_LOOP_BREAK=0`, `DSV41_MIN_THINK_BREAK=640`).
- **`0-ULP` 4-Bit Empirical-Cubic `g16` HeadScreen (`DSV41_W60_HEAD_PCA=1`, `src/head_screen.cu`):**
  - `95.3 MiB` 4-bit Empirical-Cubic `g16` FP16-MMA screen + 16-segment outward-rounded Cauchy-Schwarz bounds + cross-rank global lower bound (`v2_allmax_top1`) + warp-granular `0-ULP` BF16 refiner (`12.7 ms` GPU init, zero `.pack` rebuild), verified `0` token / `0` ULP diffs across `18,304` single-rank + `4,576` full-vocab checks.
- **Dynamic Drafting & Hot-Swappable Overlays (`src/dspark_drafter.cu`, `src/engine_tp3.cu`, `src/weight_loader_tp3.cpp`):**
  - 4-bucket per-slot CUDA graph cache (`kRowGraphCache=4`), DP-tree + `DRAFT_CHAIN2` speculation (`DSV41_W73_B1_MAX_DRAFT=30`), plus `FastBoot`-invariant hot overrides (`DSV41_MTP_OVERLAY_HOT`, `DSV41_CF_MLP_HOT`, `DSV41_DSPARK_BLOCK_SIZE_HOT`).
  - Full **`1M` (`1,048,576`) context & output** support, `active_tags` Engram hot-table pinning, `Dual-SAM` early-exit, `99.998%` Thinking OFF → ON 60K KV prefix reuse (`DSV41_STABLE_THINKING_PREFIX=1`), and HTTP `400` validation for oversized prompts.

---

## Build

Requires Ubuntu 24.04 ARM64 (`aarch64`), CUDA 13.0+ (`/usr/local/cuda`), `g++` (C++17), `make`, and `libibverbs-dev`:

```bash
make -j$(nproc) all bin/w2b_ring_test bin/test_v2_chat_template bin/test_w61_serving_hooks bin/test_w70_sievetok_serving
```

Verify RDMA ring collectives, SieveTok NEON BPE, switched-fabric `TOPO_MESH_4` discovery, and serving unit suites locally (no cluster required):

```bash
DSV41_V2_RING_LOOPBACK=1 ./bin/w2b_ring_test
./bin/test_v2_chat_template
./bin/test_w61_serving_hooks
./bin/test_w70_sievetok_serving /path/to/DeepSeek-V4.1-Flash-1214/tokenizer.json
```

---

## Engram Packing (One-Time Per Rank)

```bash
./bin/pack_engram --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --out-dir /path/to/local/engram --tp-size 4 --rank <0..3>
```

---

## Optional Speculative Drafter Overlay (`fp8_u11_spark_super.safetensors`)

ALDRISE DSV41 V2 runs 100% standalone on unmodified stock `DeepSeek-V4.1-Flash-1214` weights (zero extra downloads required). For higher speculative acceptance on multi-turn thinking, code, and structured outputs while keeping the target model 100% lossless (`0.000000 Δ` NLL, zero `.pack` rebuild), you can optionally download our hot-swappable MTP overlay (`fp8_u11_spark_super.safetensors`, `7.39 GiB` / `7,933,131,648` B, SHA-256 `59c4db4dbc3ea2b8bbf80710b3646a1e9f1d1f21ad84a05a29df285cb84d8fc8`) from [`ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121`](https://huggingface.co/ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121). See [scripts/download_dsv41_overlay.md](scripts/download_dsv41_overlay.md) and [SHA256SUMS.overlays](SHA256SUMS.overlays).

---

## Launch (`TP = 4`)

### Standard / Strict-Native Benchmark Preset (`configs/golden_w72_flags.json`)

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --preset-json configs/golden_w72_flags.json \
  --port 21888
```

> **Reusing existing `v2.0.0` read-only `.pack` caches:** Prefix the command above with `DSV41_PF_MOE_FP4=1` (while `DSV41_W72_PF_MOE_NATIVE=1` stays set in `configs/golden_w72_flags.json`) to hit existing `v2.0.0` packed caches while unconditionally forcing strict-native `MXFP8 × MXFP4` prefill math.

### Interactive Coding Agent Preset (`configs/interactive_agent_flags.json`)

Builds on the `v2.0.1` strict-native base (`DSV41_W72_PF_MOE_NATIVE=1`, `DSV41_PF_MOE_FP4=0`) and enables `DSV41_PREFIX_SLOTS=2` (`DSV41_PREFIX_POOL_MIB=2560`, isolating background title-gen calls without evicting your active chat KV cache while auto-clamping safely to `1` slot at `1M` context), `DSV41_STABLE_THINKING_PREFIX=1` (`99.998%` Thinking OFF → ON 60K KV reuse), and opt-in think caps (`DSV41_MAX_THINK_TOKS=16384`, `DSV41_THINK_BUDGET_CAP=1`, `DSV41_THINK_LOOP_BREAK=1`):

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --mtp-overlay ~/.cache/aldrise/dsv41/overlays/fp8_u11_spark_super.safetensors \
  --preset-json configs/interactive_agent_flags.json \
  --port 21888
```

### Switched RoCE v2 Clusters (`TOPO_MESH_4` & `DSV41_ROCE_CIDR`)

On switched 1-, 2-, or 4-port ConnectX-7 RoCE v2 fabrics using custom subnets, pass `DSV41_ROCE_CIDR` (comma-separated CIDRs; `aldrise_cluster.sh` automatically forwards all `DSV41_*` environment overrides to every rank):

```bash
DSV41_ROCE_CIDR=172.20.0.0/16 \
./scripts/aldrise_cluster.sh start \
  --nodes spark0,spark1,spark2,spark3 \
  --head-ip 172.20.1.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --preset-json configs/golden_w72_flags.json \
  --port 21888
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
