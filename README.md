# ALDRISE Engine DSV41 V2 (`v2.0.0-w54-checkpoint`)

Pure C++17 / CUDA 13 inference engine and OpenAI-compatible HTTP/SSE server for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **`4×` (`--tp-size 4`) NVIDIA DGX Spark (`GB10 sm_121a`)** nodes connected over switchless Dual-Rail `400G` ConnectX-7 RoCE v2.

> **Private Checkpoint (`v2.0.0-w54-checkpoint`):** Verified strictly offline against stock unmodified `DeepSeek-V4.1-Flash-1214` target weights (native routed MXFP4, native FP8 dense decode `DEC_FP4=0`, native BF16 `lm_head`, exact KV cache).

---

## Verified Offline Performance (`4× Headless DGX Spark GB10`, `TP = 4`, Pure Native FP8 Decode)

All numbers below were measured strictly offline on `4×` headless NVIDIA DGX Sparks (`GB10 sm_121a`, `128 GiB` unified memory each) with `configs/golden_w54_flags.json` (`DEC_FP4=0`, `FastBoot` packed cache ready in `38.1 s`):

| Benchmark | Measured Result | Notes |
|---|---:|---|
| **32K Cold Prefill** | **`18,436 tok/s`** (`1.777 s`) | Peak `18,485 tok/s`; warm replay **`10–12 ms`** (`2.69M–3.37M tok/s`) |
| **64K Cold Prefill** | **`19,293 tok/s`** (`3.397 s`) | Peak `19,449 tok/s`; warm replay **`23 ms`** (`2.88M tok/s`) |
| **128K Cold Prefill** | **`19,479 tok/s`** (`6.729 s`) | Peak `19,507 tok/s`; warm replay **`41 ms`** (`3.20M tok/s`) |
| **262K Cold Prefill** | **`18,832 tok/s`** (`13.92 s`) | Warm replay **`59–63 ms`** (`4.17M–4.46M tok/s`) |
| **Staggered C4 (`4× 15.5K` in, `400` out)** | **`12.55 s`** median wall | Rounds `12.09 / 12.55 / 14.39 s`; **`max_gap = 0.693–0.715 s`**; `100%` complete |
| **C8 Concurrent Code (`8×` streams)** | **`317.1 tok/s`** median agg | Rounds `317.1 / 328.1 / 299.7 tok/s`; median stream **`49.65 tok/s`** |
| **B=1 Structured Decode** | **`162.7 tok/s`** median | Range `153.9–163.9 tok/s`, **`5/5` output gates PASS** |
| **B=1 Code Decode** | **`107.9 tok/s`** median | Range `103.7–114.4 tok/s`, **`5/5` output gates PASS** |
| **B=1 Prose Decode** | **`69.7 tok/s`** median | Range `68.5–78.8 tok/s`, **`5/5` output gates PASS** |
| **Basic Output Gates** | **`15 / 15 PASS`** | Zero non-finite outputs |
| **Exact Prompt NLL Fidelity** | **`short 1.3438` / `32K 0.5823`** | `55,014` scored tokens, **`0` non-finite** |
| **Cold Boot Time (`FastBoot`)** | **`38.1 s`** | `4/4` per-rank packed weight cache hits |

---

## Architecture Highlights (V2 Wave 54)

- **Native Blackwell `sm_121a` Prefill & Decode Compute:**
  - `evict_first.v8.u32` streaming FP8 dense decode kernels (`M = 1..64`) saturating `242–247 GB/s` of GB10 LPDDR5X bandwidth (`src/kernels_fp8_sm12x.cu`).
  - L2-friendly streaming MXFP4 Tensor Core MoE (`mma.sync.aligned.m16n8k64...kind::mxf8f6f4`) with `GroupN=1` (`235–239 GB/s` at `M = 28..64`), fused `W53` `B=1` MoE (`224–234 GB/s`), and cuBLAS/fast router (`0.86 ms` across `M = 4..64`) (`include/v2_decode_moe_tc.cuh`, `include/v2_decode_moe.cuh`, `src/kernels_mxfp4_moe.cu`).
  - `W54` zero-spill NSA decode attention (`k_sparse_attn_mma_w54`, `w54_bf16_mma_gemv` for compressor/indexer projections, fused `k_split_norm_qkv_quant` removing 48 launches/step) (`src/kernels_nsa_mhc.cu`).
  - Native TMA MXFP4 prefill MoE with multi-band 64B-aligned wire padding (`DSV41_W54_PREFILL_ALIGN=1`) and overlapped `kv_ag` / `wq_b_full` / 2-slice `fp8_ag` (`src/v2_prefill.inl`, `include/v2_tma_moe.cuh`).
- **Switchless Dual-Rail `400G` ConnectX-7 RoCE v2 Collectives (`include/v2_lean_rdma.cuh`):**
  - Lockless ConnectX-7 Thread Domains (`ibv_alloc_td` + `ibv_create_qp_ex` + `912 B` inline), amortized send-CQ draining, batch CQ polling, 2-phase Reduce-Scatter + AllGather `decode_owner` for `M = 16..64`, and pipelined multi-band Scatter/Gather.
  - Compact shard-only Engram GPU exchange (`DSV41_W54_ENG_GPU=1`, cutting per-rank wire traffic `3.65×` from `63,488 → 17,408 B/tok/L`) + async background `decode_worker` (`DSV41_W53_ENGRAM_FAST=1`, cutting cold NVMe Engram exposure `16–30×`) (`src/engram_tp3.cu`).
- **Continuous Batching, Adaptive Speculative Trees & FastBoot:**
  - Chunked prefill interleaving (`8192`-row chunks), `kMaxPackedRows = 64`, `128`-entry CUDA graph cache, closed-loop online marginal-`tok/s` batch controller (`DSV41_WF_ADAPTIVE=1`), shared-SAM cross-stream drafting, and 3-layer MTP speculative tree drafting with MMA-lane-ordered FP8 Markov piggybacking (`src/batch_engine.inl`, `include/v2_batch_scheduler.h`, `src/dspark_drafter.cu`).
  - Per-rank `.pack` cache (`include/v2_packed_cache.h`) cutting cluster startup from minutes to `~38 s` (`1M` KV bank + warm prefix replay pool).

---

## Build

Requires Ubuntu 24.04 ARM64 (`aarch64`), CUDA 13.0+ (`/usr/local/cuda`), `g++` (C++17), `make`, and `libibverbs-dev`:

```bash
make -j$(nproc) all bin/w2b_ring_test
```

Verify RDMA ring collectives locally in loopback mode (no cluster required):

```bash
DSV41_V2_RING_LOOPBACK=1 ./bin/w2b_ring_test
```

---

## Engram Packing (One-Time Per Rank)

```bash
./bin/pack_engram --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --out-dir /path/to/local/engram --tp-size 4 --rank <0..3>
```

---

## Launch (`TP = 4`)

Use the cluster helper with `configs/golden_w54_flags.json`:

```bash
./scripts/aldrise_cluster.sh start \
  --nodes localhost,10.77.1.2,10.77.2.2,10.77.3.2 \
  --head-ip 10.77.0.1 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --preset-json configs/golden_w54_flags.json \
  --port 21888
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
