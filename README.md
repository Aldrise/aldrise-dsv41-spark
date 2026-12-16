# ALDRISE Engine DSV41 (`v0.1.0-alpha`)

Pure C++17 / CUDA 13 inference engine and OpenAI-compatible HTTP/SSE server for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** across **`3×` (`--tp-size 3`) or `4×` (`--tp-size 4`) NVIDIA DGX Spark (`GB10 sm_121a`)** nodes at **100% stock checkpoint precision** (zero Python runtime, zero extra weight/cache quantization, zero expert dropping, 100% bit-exact greedy equivalence).

> **Alpha Release Note (`v0.1.0-alpha`):** Private testing build for `3×` and `4×` DGX Spark clusters connected over ConnectX-7 RoCE v2 (`100G` single-rail or `200G` dual-rail).

---

## Key Capabilities

- **100% Stock Target Checkpoint Precision:**
  - Native block-`[32, 32]` FP8 (`E4M3 + UE8M0`) dense, attention, shared-expert, and Engram projections via `cuBLASLt` `NVFP8` + custom `sm_121a` kernels.
  - Native block-`32` MXFP4 (`E2M1 + UE8M0`) routed MoE (`384` routed experts, `top_k = 6`) via `mma.sync.aligned.m16n8k64.row.col.f32.e4m3.e2m1.f32.kind::mxf8f6f4`.
  - Native stock **BF16** target `lm_head` with FP32 dot-product accumulation, native NSA (Compressed MLA + Sliding Window + FP8 Lightning Indexer), 4-stream `mHC` residual manifold mixing, and L1/L14 Engram tables (`1.5 GiB` persistent GPU hot cache + async `io_uring` NVMe miss prefetch).
  - Exact 3-layer MTP speculative tree drafter + online `Dual-SAM` suffix automaton with **100% bit-exact greedy verification**.
- **Zero-Config RoCE v2 Auto-Topology (`TP = 3` & `TP = 4`):**
  - Automatically discovers active local RoCE v2 IBVerbs NICs, GID indices, and `/24` IPv4 subnets at startup — no hardcoded interface names (`rocep1s0f0`) or `gid_index` flags required.
  - Automatically selects optimal collectives for the detected physical wiring:
    - **`TOPO_MESH_3`** — `3× Sparks` wired in a `0 ↔ 1 ↔ 2 ↔ 0` triangle ring or via a RoCE switch (1-hop simultaneous direct AllGather for decode; 1-hop 3-shard Owner Scatter/Broadcast for prefill).
    - **`TOPO_HUB_3`** — `3× Sparks` wired in an `A ↔ Hub ↔ B` 3-of-4 chain with *any* rank (`0`, `1`, or `2`) acting as the center Hub (4-slice pipelined RoCE prefill collectives + lock-free atomic ARM reduction pool).
    - **`TOPO_RING_4` / `TOPO_MESH_4`** — `4× Sparks` wired in a Dual-Rail `200G` square ring (`0 ↔ 1 ↔ 2 ↔ 3 ↔ 0`, any rank ordering) or via a RoCE switch.

---

## Measured Stock-Precision Performance (`GB10 sm_121a`, Single Stream)

| Workload (`temperature = 0`, Default Out-of-the-Box Params) | `3× DGX Sparks` (`TP = 3`) | `4× DGX Sparks` (`TP = 4` Ring) |
|---|---:|---:|
| **Per-Spark Used / Free UMA (`128 GiB` total)** | `109 GiB` / `12 GiB` free | **`85 GiB` / `35–36 GiB` free** |
| **`3.8K` Prefill (`3,830` tok)** | `2,059 – 2,132 tok/s` | **`2,334 – 2,345 tok/s`** |
| **`2.1K` Prefill (`2,057` tok)** | `1,813 tok/s` | **`2,124 tok/s`** |
| **UE5.8 C++ Code Edit (`429` in → `384` out)** | `121.2 tok/s` (`104.9` e2e) | **`129.4 tok/s` (`113.6` e2e)** |
| **UE5.8 Heavy Refactor (`397` in → `384` out)** | `114.4 tok/s` (`99.8` e2e) | **`119.6 tok/s` (`105.9` e2e)** |
| **C++ From-Scratch Code Gen (`128–384` out)** | `87.4 – 90.7 tok/s` | **`87.1 – 99.1 tok/s`** |
| **Prose Generation (`320` out)** | `41.9 – 44.0 tok/s` | **`45.5 – 46.1 tok/s`** |
| **Raw `M = 1` Unspeculated Baseline** | `32.8 tok/s` (`30.5 ms`) | **`34.3 tok/s` (`29.2 ms`)** |

---

## Prerequisites

- **Hardware:** `3×` or `4×` NVIDIA DGX Spark (`GB10`, `128 GiB` unified memory each) interconnected via ConnectX-7 RoCE v2 (`100G` or dual-rail `200G` direct-attach DACs or RoCE switch).
- **Software on each Spark:**
  - Ubuntu 24.04 ARM64 (`aarch64`), NVIDIA Driver + **CUDA 13.0+** (`/usr/local/cuda`)
  - `g++` (C++17), `make`, `libibverbs-dev` (`sudo apt-get install -y build-essential libibverbs-dev`)
  - Passwordless SSH between nodes if using `scripts/aldrise_cluster.sh`
- **Checkpoint:** Stock Hugging Face [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`48` safetensor shards + `config.json` + `model.safetensors.index.json` + `tokenizer.json`), accessible on each node via local NVMe or read-only NFSv4.2 mount.

---

## 1. Build

Build on one Spark (no model weights required at compile time) and sync the repo (or `bin/` + `assets/`) to identical paths on all Sparks:

```bash
make -j4
```

This produces two standalone binaries:
- `bin/aldrise_dsv41` — Main multi-node `TP = 3 / TP = 4` CUDA inference engine & OpenAI HTTP/SSE server
- `bin/pack_engram` — Pure C++17 Engram shard packer (`< 36 MiB` RSS, `POSIX_FADV_DONTNEED` page-cache safe)

---

## 2. Pack Per-Rank Local NVMe Engram Shards (One-Time Setup)

Layers `1` and `14` use massive static Engram embedding tables (`~384M` rows × `264B`). Each rank stores only its disjoint `1 / TP` slice on **local NVMe** (`~63 GiB` total per Spark for `TP = 3`, or `~47.2 GiB` per Spark for native `TP = 4`):

### Option A — Pack each rank directly on its own Spark (recommended)
Run on **Rank `R`** (`R = 0, 1, 2` for `3× Sparks`, or `R = 0, 1, 2, 3` for `4× Sparks`):

```bash
# For 3x Sparks (--tp-size 3):
./bin/pack_engram --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --out-dir /path/to/local/engram --tp-size 3 --rank <R>

# For 4x Sparks (--tp-size 4):
./bin/pack_engram --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --out-dir /path/to/local/engram --tp-size 4 --rank <R>
```

*(Note: If you already packed `3`-way `r{0,1,2}of3.bin` shards and want to test `--tp-size 4` without re-packing, copy `r0of3.bin` to both Rank `0` and Rank `3`, `r1of3.bin` to Rank `1`, and `r2of3.bin` to Rank `2` — `--tp-size 4` automatically detects `r*of3.bin` and splits `r0of3.bin` into disjoint halves across Ranks `0` and `3` with zero copying.)*

To verify packed shards at any time:
```bash
./bin/pack_engram --verify --out-dir /path/to/local/engram --tp-size 3 --rank <R>
```

---

## 3. Launch the Cluster

### Turn-Key Multi-Node Launcher (`scripts/aldrise_cluster.sh`)

**`3× DGX Sparks` (`TP = 3` — 3-Spark ring, switched, or 3-of-4 hub chain):**
```bash
./scripts/aldrise_cluster.sh start \
  --nodes spark1,spark2,spark3 \
  --head-ip <SPARK1_LAN_OR_ROCE_IP> \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --port 21888
```

**`4× DGX Sparks` (`TP = 4` — 4-Spark square ring or switched):**
```bash
./scripts/aldrise_cluster.sh start \
  --nodes spark1,spark2,spark3,spark4 \
  --head-ip <SPARK1_LAN_OR_ROCE_IP> \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --engram-dir /path/to/local/engram \
  --port 21888
```

Check status or stop cleanly:
```bash
./scripts/aldrise_cluster.sh status --nodes spark1,spark2,spark3
./scripts/aldrise_cluster.sh stop   --nodes spark1,spark2,spark3
```

### Manual Per-Node Launch
If your nodes use different local `--model-dir` or `--engram-dir` paths, run directly on each node (`TP = 3` or `TP = 4`):

```bash
# Rank 0 (HTTP API Head):
./bin/aldrise_dsv41 --tp-size 3 --rank 0 --head-ip <RANK0_IP> --rdma-port 29540 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --engram-dir /path/to/engram \
  --tokmap assets/engram_tokmap.bin --host 0.0.0.0 --port 21888

# Ranks 1 .. TP-1 (Workers):
./bin/aldrise_dsv41 --tp-size 3 --rank <R> --head-ip <RANK0_IP> --rdma-port 29540 \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --engram-dir /path/to/engram \
  --tokmap assets/engram_tokmap.bin
```

On startup, every rank logs its auto-discovered RoCE v2 topology, for example:
- `[DSV41_RDMA] rank=0/3 ready: mode=TOPO_MESH_3 ...` (3-Spark triangle ring / switch)
- `[DSV41_RDMA] rank=1/3 ready: mode=TOPO_HUB_3 hub=1 peers=[r0(2x),r2(2x)] ...` (3-Spark line chain)
- `[DSV41_RDMA] rank=0/4 ready: mode=TOPO_RING_4 (4-Spark Square Ring) peers=[r1(2x),r3(2x)] ...`

---

## 4. OpenAI-Compatible HTTP/SSE API

Endpoints exposed on Rank 0 (`http://<HEAD_IP>:21888`):
- `GET  /health`
- `GET  /v1/models`
- `POST /v1/chat/completions` (streaming `"stream": true` SSE and non-streaming JSON, `"enable_thinking": true|false`)
- `POST /v1/completions`

### Quick Verification Request
```bash
curl -s http://127.0.0.1:21888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "messages": [{"role": "user", "content": "Write a lock-free C++20 SpscRing<T, N> header. Code only."}],
    "max_tokens": 256,
    "temperature": 0.0
  }' | python3 -m json.tool
```

Responses include an engine `"timings"` object reporting exact `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, `draft_steps`, `drafted_tokens`, `accepted_tokens`, and `sam_hits`.

---

## Repository Layout

- `include/` — Unified engine headers, `TP = 3 / TP = 4` constants, fused `mHC` and NSA RoPE/quant inline headers
- `src/rdma_tp3_dsv41.cu` — Auto-configuring IBVerbs RoCE v2 transport (`TOPO_MESH_3`, `TOPO_HUB_3`, `TOPO_RING_4`, `TOPO_MESH_4`)
- `src/kernels_fp8_sm12x.cu` — Block-`[32, 32]` FP8 `E4M3 + UE8M0` `cuBLASLt` + fused activation quantization kernels
- `src/kernels_mxfp4_moe.cu` — Native `sm_121a` MXFP4 (`E2M1 + UE8M0`) routed MoE + fused SwiGLU/Top-6 router kernels
- `src/kernels_nsa_mhc.cu` — Native Sparse Attention (Compressed MLA + SWA + FP8 Lightning Indexer) + 4-stream `mHC` kernels
- `src/engram_tp3.cu` — Sharded L1/L14 Engram runtime (`1.5 GiB` persistent GPU hot cache + async `io_uring` NVMe miss loader)
- `src/dspark_drafter.cu` — CUDA-Graph-captured 3-layer MTP speculative tree drafter
- `src/dual_sam.cpp` — Online prompt + context Suffix Automaton (`Dual-SAM`) n-gram drafter
- `src/weight_loader_tp3.cpp` — Streaming zero-page-cache safetensors loader (`TP = 3` & `TP = 4` sharding)
- `src/engine_tp3.cu` — Unified prefill, `M = 1` graph decode, and `M = 16` tree verification runtime
- `src/http_server.cpp` — Zero-dependency C++17 OpenAI HTTP/SSE server & DeepSeek V4.1 BPE/chat-template tokenizer
- `tools/pack_engram.cpp` — Standalone pure C++17 Engram shard packer & verifier
- `scripts/aldrise_cluster.sh` — Turn-key `3×` / `4×` DGX Spark cluster launcher
- `assets/engram_tokmap.bin` — Precomputed `129,280 → 99,092` canonical Engram token compression table

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
