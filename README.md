# ALDRISE Engine DSV41 V2 (`v2.0.0`)

[![ALDRISE Engine DSV41 V2](assets/aldrise-dsv41-v2-release.gif)](https://aldrise.com/assets/aldrise-dsv41-v2-release.mp4)

[Watch full 1080p60 release video](https://aldrise.com/assets/aldrise-dsv41-v2-release.mp4) · [Technical Release Notes](https://aldrise.com/releases/dsv41-v2/) · [Optional HuggingFace Overlay](https://huggingface.co/ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121)

Pure C++17 / CUDA 13 inference engine and zero-Python OpenAI + Anthropic HTTP/SSE server for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **`4×` (`--tp-size 4`) NVIDIA DGX Spark (`GB10 sm_121a`)** nodes connected over Dual-Rail `400G` ConnectX-7 RoCE v2 (both switchless direct-ring and switched `TOPO_MESH_4` fabrics).

> **Stock Target Weights & Exact Precision Scope (`v2.0.0`):** Runs 100% unmodified stock `DeepSeek-V4.1-Flash-1214` weights (native FP8 dense + native checkpoint MXFP4 routed experts + native BF16 `lm_head`, exact native NSA KV cache, `0-ULP` reversible `FP8H-P2144` / `BF16X-A5` weight codecs). **Decode (`rows <= 64`) is 100% lossless native FP8/BF16 (`DEC_FP4=0`, `FP4_MODE=0`).** **Prefill precision note (`configs/golden_w70_flags.json`):** dense prefill projections stay Pure-FP8 (`PF_DENSE_FP4=0`, `PF_SHARED_FP4=0`, `PF_WOA_FP4=0`, `PF_ATTN_KV_FP4=0`, `PF_WQB_NVF4_Q=0`), while `v2.0.0`'s benchmark preset enables **`DSV41_PF_MOE_FP4=1`** (dynamic `MXFP4 × MXFP4` routed-MoE prefill activations for `rows > 64` + FP8 wire `V2_RS_FP8=1` / `V2_KV_AG_FP8=1` on layers `2..38`, yielding **`+0.0050` prompt NLL vs reference** — `short 1.300468` / `32K 0.556989`, `11/12` Quality, `24/24` needles). **For strict zero-FP4-activation prefill (`MXFP8 × MXFP4` routed MoE via `v2_tma_moe.cuh`), set `DSV41_PF_MOE_FP4=0 DSV41_V2_RS_FP8=0 DSV41_V2_KV_AG_FP8=0`** (becoming the default in `v2.0.1`). Also ships **SieveTok ARM NEON BPE** (`1.72 GB/s` cold JSON / `0` mismatches across `453,975` tokens), **`99.998%` (`59,835 / 59,836`) Thinking OFF → ON 60K KV reuse** (`116 ms` TTFT), switched `TOPO_MESH_4` + `DSV41_ROCE_CIDR`, full `1M` context & output, `0` warnings, `LOCAL>0: 0` across `3,902` CUDA device functions, and a standalone zero-Python C++17 OpenAI + Anthropic server.

---

## Verified Strictly-Offline Performance (`4× Headless DGX Spark GB10`, `TP = 4`, `v2.0.0`)

All numbers below were measured strictly offline on `4×` headless NVIDIA DGX Sparks (`GB10 sm_121a`, `128 GiB` unified LPDDR5X each) with `configs/golden_w70_flags.json` (unmodified stock weights, lossless FP8/BF16 decode `DEC_FP4=0`, Pure-FP8 dense prefill, dynamic `MXFP4×MXFP4` routed-MoE prefill `DSV41_PF_MOE_FP4=1`, exact NSA KV, stock CUDA 13.0, `FastBoot` ready in `~28.0 s`, `4/4` pack hits; set `DSV41_PF_MOE_FP4=0` for strict `MXFP8×MXFP4` prefill activations):

| Benchmark | Measured Result (`v2.0.0`) | Notes |
|---|---:|---|
| **B=1 Code Decode (`T=0.0`)** | **`119.4 tok/s`** median | Range `112.7–126.7 tok/s`, **`5/5` output gates PASS** |
| **B=1 Prose Decode (`T=0.0`)** | **`72.8–79.8 tok/s`** median | Range `72.2–95.2 tok/s`, **`5/5` output gates PASS** |
| **B=1 Structured Decode (`T=0.0`)** | **`205.7 tok/s`** median | Range `160.7–216.4 tok/s` (`9.55 tok/ev`), **`5/5` gates PASS** |
| **Cold Prefill (`8K`)** | **`13,173–13,533 tok/s`** | Warm replay **`4–7 ms`** (`1.92M tok/s`) |
| **Cold Prefill (`32K`)** | **`17,850–18,151 tok/s`** | Warm replay **`11–13 ms`** (`3.08M tok/s`) |
| **Cold Prefill (`65K`)** | **`18,775–18,947 tok/s`** | Warm replay **`15–23 ms`** (`4.51M tok/s`) |
| **Cold Prefill (`131K`)** | **`18,917–19,079 tok/s`** | Warm replay **`27–42 ms`** (`4.95M tok/s`) |
| **Cold Prefill (`262K`)** | **`18,311–18,384 tok/s`** | Warm replay **`54–66 ms`** (`4.88M tok/s`) |
| **Staggered C4 (`4× 15.5K` in, `400` out)** | **`15.17–15.43 s`** median wall *(best `14.90 s`)* | **`max_gap = 1.11–1.39 s`**; `100%` complete |
| **Concurrent Throughput (`C1 / C2 / C4 / C8`)** | **`81.6–95.9 / 113.9 / 168.0–173.9 / 250.7–270.3 tok/s`** | Spike-free `C8` TTFT **`0.453–0.504 s`** |
| **60K `"Thinking OFF → ON"` KV Cache Reuse** | **`59,835 / 59,836` (`99.998%`)** | TTFT **`3,644 ms → 116.0 ms` (`31.4×` speedup!)** |
| **SieveTok ARM NEON BPE Tokenizer** | **`290 MB/s` code / `1,720 MB/s` JSON** (`1.87 GB/s` steady) | **`0` mismatches across `453,975` tokens** (`61/61` HF exact) |
| **2-Hop Needles (`16K–128K`)** | **`24 / 24`** (`100%`) | Exact retrieval across all 4 depths |
| **Prompt NLL Fidelity (`DSV41_PF_MOE_FP4=1`)** | **`short 1.300468` / `32K 0.556989`** | **`0` non-finite** (`+0.0050` vs reference from dynamic MXFP4 routed-MoE prefill activations; set `DSV41_PF_MOE_FP4=0` for strict `MXFP8×MXFP4` prefill) |
| **Cold Boot Time (`FastBoot`)** | **`28.05 s`** | `4/4` per-rank packed weight cache hits |
| **Unit & Static Audits** | **7/7 suites PASS (`201+276+33+8+7`), `LOCAL>0: 0`** | `0` warnings across all `3,902` device functions |

### Realistic 5-Tier Cold Code-Edit Throughput (`100` to `5,000` Lines, `DSV41_COPY_WIDE_MAX=4096`, `v2.0.0`)

| Tier | File Size | Output Tokens | TTFT | Decode Throughput |
|---|---:|---:|---:|---:|
| **Tiny** (`parcel_quote.py`) | `100` lines | `978` (`stop`) | `0.702 s` | **`169.5 tok/s`** |
| **Small** (`dispatch.ts`) | `300` lines | `4,797` (`stop`) | `0.593 s` | **`171.6 tok/s`** |
| **Medium** (`telemetry.cpp`) | `700` lines | `9,072` (`stop`) | `0.850 s` | **`174.9 tok/s`** |
| **Large** (`fulfillment.py`) | `1,500` lines | `15,500` (`stop`) | `1.125 s` | **`180.2 tok/s`** |
| **Huge** (`operations.py`) | `5,000` lines | `32,768` (`length`) | `3.007 s` | **`252.7 tok/s`** |

---

## Architecture Highlights (V2 Waves 55–70)

- **SieveTok ARM NEON BPE Tokenizer (`include/neon_bpe_dsv41.hpp`):** Boot-time BPE-verified exact 2B/8B/16B single-token sieves + bit-parallel ARM NEON `vqtbl1q_u8` 64B ASCII pre-tokenizer (exact Unicode 15.0 scalar fallback) + stateless per-call L2-resident miss dedup cache (`1.63×–2.63×` faster tokenization up to `1.87 GB/s`, `61/61` HuggingFace `AutoTokenizer` differential prompts with `0` mismatches across `453,975` tokens).
- **Switched-Fabric `TOPO_MESH_4` & `DSV41_ROCE_CIDR` (`src/rdma_tp3_dsv41.cu`, `include/v2_lean_rdma.cuh`):** Supports custom RoCE subnets (`DSV41_ROCE_CIDR`) and synthesizes a balanced dual-rail logical 4-node ring on switched 1/2/4-port fabrics so V2 collectives and continuous batching stay active alongside direct switchless `/24` rings.
- **Wave 70 Kernel & Batch Upgrades:** `shared_w2` `FP8H KT=64` + `.pack`-invariant `FP8H`/`BF16X` weight codecs (`0-ULP` lossless weight compression, `0.000000 Δ` NLL vs uncompressed baseline), multi-CTA `par192` router+plan (`M=1..64`), `W66_ATTN_OV`, `W68_ENG_WKV`, 2-stream `tc_gate_up`, dynamic `PCTree` + `PCTREE_FUSE1=2`, dynamic `DraftArgs` `slot_rings` (eliminates 16-entry CUDA graph LRU thrash), post-accept selective `seed_scratch`, vectorized `blockIdx.z = slot` short-prefill attention (`960 → 120` launches), smart `PACKED_COALESCE_MS`, and `99.998%` Thinking OFF → ON 60K KV prefix reuse (`DSV41_STABLE_THINKING_PREFIX=1` or per-request `"stable_thinking_prefix": true`).
- **Standalone Zero-Python C++17 Serving Stack (`include/v2_chat_template.h`, `src/http_server.cpp`, `include/v2_prompt_logprobs.cuh`):**
  - Single-pass JSON DOM parse (eliminates double full-DOM parsing on `64K–262K` payloads), `30 s` `SO_SNDTIMEO` with bounded `poll(POLLOUT)` retry, multi-rank `top_p`/`top_k` lockstep batch draft sync, and `max_think_tokens` preservation across warm cache replays.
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

## Optional Speculative Drafter Overlay (`fp8_u9_spark_think.safetensors`)

ALDRISE DSV41 V2 runs 100% standalone on unmodified stock `DeepSeek-V4.1-Flash-1214` weights (zero extra downloads required). For higher speculative acceptance on multi-turn thinking, code, and structured outputs while keeping the target model 100% lossless (`0.000000 Δ` NLL, zero `.pack` rebuild), you can optionally download our hot-swappable MTP overlay from [`ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121`](https://huggingface.co/ALDRISE/DeepSeek-V4.1-Flash-1214-ALDRISE-SM121). See [scripts/download_dsv41_overlay.md](scripts/download_dsv41_overlay.md) and [SHA256SUMS.overlays](SHA256SUMS.overlays).

---

## Launch (`TP = 4`)

### Standard / Benchmark Preset (`configs/golden_w70_flags.json`)

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --preset-json configs/golden_w70_flags.json \
  --port 21888
```

### Interactive Coding Agent Preset (`configs/interactive_agent_flags.json`)

Enables `DSV41_PREFIX_SLOTS=2` (`DSV41_PREFIX_POOL_MIB=2560`, isolating background title-gen calls without evicting your active chat KV cache while auto-clamping safely to `1` slot at `1M` context), `DSV41_STABLE_THINKING_PREFIX=1` (`99.998%` Thinking OFF → ON 60K KV reuse), and opt-in think caps (`DSV41_MAX_THINK_TOKS=16384`, `DSV41_THINK_BUDGET_CAP=1`, `DSV41_THINK_LOOP_BREAK=1`):

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --mtp-overlay ~/.cache/aldrise/dsv41/overlays/fp8_u9_spark_think.safetensors \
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
  --preset-json configs/golden_w70_flags.json \
  --port 21888
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
