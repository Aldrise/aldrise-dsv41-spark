#include "dsv41_aldrise.cuh"

#include <cuda_fp8.h>
#include <cstdio>

namespace aldrise_dsv41 {

namespace {

[[maybe_unused]] constexpr int S1_N_TILES = 12;
constexpr int S2_N_TILES = 80;
constexpr int BN_TILE = 64;
constexpr int MAX_EXPERTS_CAP = 384;
constexpr int MAX_TOPK_CAP = 6;
constexpr int MAX_CHUNKS_CAP = 4096;

struct TileDesc {
    int32_t e;
    int32_t pair_start;
    int32_t count;
};

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t quant_scale_u8(float amax) {
    amax = fmaxf(amax, 1e-4f);
    return float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
}

__global__ void quant_x_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int M, int K
) {
    int nb = K / 32;
    int total = M * nb;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g >= total) return;
    int row = g / nb;
    int blk = g - row * nb;
    int idx = row * K + blk * 32 + lane;
    float v = __bfloat162float(x[idx]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t sc = quant_scale_u8(amax);
    float sf = ue8m0_to_float(sc);
    float q = v / sf;
    x_fp8[idx] = f32_to_e4m3(q);
    if (lane == 0) x_scale[row * nb + blk] = sc;
}

__global__ void router_gemm_small_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ logits,
    int M, int E, int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * (blockDim.x >> 5) + wid;
    if (e >= E) return;
    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (int64_t)e * K);
    int chunks = K / 8;
    for (int chunk = lane; chunk < chunks; chunk += 32) {
        uint4 wv = wrow[chunk];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __bfloat1622float2(wb[i]);
            wf[2 * i] = p.x;
            wf[2 * i + 1] = p.y;
        }
        for (int m = 0; m < M; ++m) {
            const uint4* xrow = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
            uint4 xv = xrow[chunk];
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(xb[i]);
                s += wf[2 * i] * p.x + wf[2 * i + 1] * p.y;
            }
            acc[m] += s;
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) logits[(int64_t)m * E + e] = v;
    }
}

__global__ void router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int32_t* __restrict__ counts,
    int M, int E, int K
) {
    __shared__ float s_score[4][MAX_EXPERTS_CAP];
    __shared__ float s_key[4][MAX_EXPERTS_CAP];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= M) return;
    float* score = s_score[wid];
    float* key = s_key[wid];
    for (int e = lane; e < E; e += 32) {
        float z = logits[(int64_t)row * E + e];
        float sp = (z > 20.0f) ? z : log1pf(expf(z));
        float sc = sqrtf(sp);
        score[e] = sc;
        key[e] = sc + bias[e];
    }
    __syncwarp();
    float chosen_score[MAX_TOPK_CAP];
    int chosen_idx[MAX_TOPK_CAP];
    #pragma unroll
    for (int k = 0; k < MAX_TOPK_CAP; ++k) {
        chosen_score[k] = 0.0f;
        chosen_idx[k] = 0;
    }
    #pragma unroll
    for (int k = 0; k < MAX_TOPK_CAP; ++k) {
        if (k >= K) break;
        float best = -INFINITY;
        int best_e = 0;
        for (int e = lane; e < E; e += 32) {
            float kv = key[e];
            bool better = (kv > best) || (kv == best && e < best_e);
            if (kv > -INFINITY && better) {
                best = kv;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if ((ov > best) || (ov == best && oe < best_e)) {
                best = ov;
                best_e = oe;
            }
        }
        chosen_idx[k] = best_e;
        chosen_score[k] = score[best_e];
        if (lane == 0) key[best_e] = -INFINITY;
        __syncwarp();
    }
    if (lane == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) sum += chosen_score[k];
        }
        float inv = ROUTED_SCALE_FACTOR / (sum + 1e-20f);
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) {
                int e = chosen_idx[k];
                topk_idx[(int64_t)row * K + k] = e;
                topk_w[(int64_t)row * K + k] = chosen_score[k] * inv;
                if (counts) atomicAdd(&counts[e], 1);
            }
        }
    }
}

__global__ void bucket_prefix_kernel(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    TileDesc* __restrict__ tile_list,
    int32_t* __restrict__ total_chunks,
    int32_t* __restrict__ task_counters,
    int E, int tile_m
) {
    __shared__ int32_t s_wcnt[16];
    __shared__ int32_t s_wchk[16];
    __shared__ int32_t s_base_c[16];
    __shared__ int32_t s_base_k[16];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int c = (tid < E) ? counts[tid] : 0;
    if (tid < MAX_EXPERTS_CAP) counts[tid] = 0;
    if (tid < 2) task_counters[tid] = 0;
    int nch = (c > 0) ? (c + tile_m - 1) / tile_m : 0;
    int vc = c;
    int vk = nch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int uc = __shfl_up_sync(0xffffffffu, vc, off);
        int uk = __shfl_up_sync(0xffffffffu, vk, off);
        if (lane >= off) { vc += uc; vk += uk; }
    }
    if (lane == 31) {
        s_wcnt[wid] = vc;
        s_wchk[wid] = vk;
    }
    __syncthreads();
    if (wid == 0) {
        int oc = (lane < 16) ? s_wcnt[lane] : 0;
        int ok = (lane < 16) ? s_wchk[lane] : 0;
        int pc = oc;
        int pk = ok;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int uc = __shfl_up_sync(0xffffffffu, pc, off);
            int uk = __shfl_up_sync(0xffffffffu, pk, off);
            if (lane >= off) { pc += uc; pk += uk; }
        }
        if (lane < 16) {
            s_base_c[lane] = pc - oc;
            s_base_k[lane] = pk - ok;
        }
        if (lane == 15) {
            offsets[E] = pc;
            total_chunks[0] = pk;
        }
    }
    __syncthreads();
    if (tid < E) {
        int exc = s_base_c[wid] + (vc - c);
        int exk = s_base_k[wid] + (vk - nch);
        offsets[tid] = exc;
        cursor[tid] = exc;
        int p = exc;
        int rem = c;
        int tc = exk;
        while (rem > 0) {
            int take = rem < tile_m ? rem : tile_m;
            tile_list[tc].e = tid;
            tile_list[tc].pair_start = p;
            tile_list[tc].count = take;
            ++tc;
            p += take;
            rem -= take;
        }
    }
}

__global__ void bucket_scatter_kernel(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ sorted_row,
    float* __restrict__ sorted_w,
    int num_pairs, int K
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_pairs) return;
    int row = p / K;
    int e = topk_idx[p];
    int pos = atomicAdd(&cursor[e], 1);
    sorted_row[pos] = row;
    sorted_w[pos] = topk_w[p];
}

// Fused single-CTA router Top-K + prefix scan + bucket scatter for M <= 16 (zero global counts/cursor traffic,
// zero local-memory stack, eliminates 86 kernel launches per decode+draft round).
__global__ __launch_bounds__(512)
void router_topk_bucket_small_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    TileDesc* __restrict__ tile_list,
    int32_t* __restrict__ total_chunks,
    int32_t* __restrict__ task_counters,
    int32_t* __restrict__ sorted_row,
    float* __restrict__ sorted_w,
    int M, int E, int K, int tile_m
) {
    __shared__ int32_t s_counts[MAX_EXPERTS_CAP];
    __shared__ int32_t s_cursor[MAX_EXPERTS_CAP];
    __shared__ int32_t s_pair_e[16 * MAX_TOPK_CAP];
    __shared__ float   s_pair_w[16 * MAX_TOPK_CAP];
    __shared__ int32_t s_wcnt[16];
    __shared__ int32_t s_wchk[16];
    __shared__ int32_t s_base_c[16];
    __shared__ int32_t s_base_k[16];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..15 (one warp per token row 0..M-1)
    const int lane = tid & 31;

    if (tid < MAX_EXPERTS_CAP) s_counts[tid] = 0;
    if (tid < 2) task_counters[tid] = 0;
    __syncthreads();

    if (wid < M) {
        float r_sc[12];
        float r_key[12];
        #pragma unroll
        for (int q = 0; q < 12; ++q) {
            const int e = q * 32 + lane;
            if (e < E) {
                const float z = logits[(int64_t)wid * E + e];
                const float sp = (z > 20.0f) ? z : log1pf(expf(z));
                const float sc = sqrtf(sp);
                r_sc[q] = sc;
                r_key[q] = sc + bias[e];
            } else {
                r_sc[q] = 0.0f;
                r_key[q] = -INFINITY;
            }
        }

        int my_idx = 0;
        float my_sc = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) {
                float best = -INFINITY;
                int best_e = 0;
                float best_sc = 0.0f;
                #pragma unroll
                for (int q = 0; q < 12; ++q) {
                    const int e = q * 32 + lane;
                    const float kv = r_key[q];
                    const bool better = (kv > best) || (kv == best && e < best_e);
                    if (kv > -INFINITY && better) {
                        best = kv;
                        best_e = e;
                        best_sc = r_sc[q];
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                    const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                    if ((ov > best) || (ov == best && oe < best_e)) {
                        best = ov;
                        best_e = oe;
                    }
                }
                const float win_sc = __shfl_sync(0xffffffffu, best_sc, best_e & 31);
                if (lane == k) {
                    my_idx = best_e;
                    my_sc = win_sc;
                }
                #pragma unroll
                for (int q = 0; q < 12; ++q) {
                    if (q * 32 + lane == best_e) r_key[q] = -INFINITY;
                }
            }
        }

        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_TOPK_CAP; ++k) {
            if (k < K) sum += __shfl_sync(0xffffffffu, my_sc, k);
        }
        if (lane < K) {
            const int pid = wid * K + lane;
            s_pair_e[pid] = my_idx;
            s_pair_w[pid] = my_sc * (ROUTED_SCALE_FACTOR / (sum + 1e-20f));
            atomicAdd(&s_counts[my_idx], 1);
        }
    }
    __syncthreads();

    const int c = (tid < E) ? s_counts[tid] : 0;
    const int nch = (c > 0) ? (c + tile_m - 1) / tile_m : 0;
    int vc = c;
    int vk = nch;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int uc = __shfl_up_sync(0xffffffffu, vc, off);
        const int uk = __shfl_up_sync(0xffffffffu, vk, off);
        if (lane >= off) { vc += uc; vk += uk; }
    }
    if (lane == 31) {
        s_wcnt[wid] = vc;
        s_wchk[wid] = vk;
    }
    __syncthreads();

    if (wid == 0) {
        const int oc = (lane < 16) ? s_wcnt[lane] : 0;
        const int ok = (lane < 16) ? s_wchk[lane] : 0;
        int pc = oc;
        int pk = ok;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int uc = __shfl_up_sync(0xffffffffu, pc, off);
            const int uk = __shfl_up_sync(0xffffffffu, pk, off);
            if (lane >= off) { pc += uc; pk += uk; }
        }
        if (lane < 16) {
            s_base_c[lane] = pc - oc;
            s_base_k[lane] = pk - ok;
        }
        if (lane == 15) {
            total_chunks[0] = pk;
        }
    }
    __syncthreads();

    if (tid < E) {
        const int exc = s_base_c[wid] + (vc - c);
        const int exk = s_base_k[wid] + (vk - nch);
        s_cursor[tid] = exc;
        int p = exc;
        int rem = c;
        int tc = exk;
        while (rem > 0) {
            const int take = rem < tile_m ? rem : tile_m;
            tile_list[tc].e = tid;
            tile_list[tc].pair_start = p;
            tile_list[tc].count = take;
            ++tc;
            p += take;
            rem -= take;
        }
    }
    __syncthreads();

    const int num_pairs = M * K;
    if (tid < num_pairs) {
        const int e = s_pair_e[tid];
        const int pos = atomicAdd(&s_cursor[e], 1);
        sorted_row[pos] = tid / K;
        sorted_w[pos] = s_pair_w[tid];
    }
}

// Fused shared-expert SwiGLU + BF16 grid round + block-32 E4M3(UE8M0) activation quantization.
__global__ void shared_swiglu_quant_fp8_kernel(
    const float* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int M, int inter_tp
) {
    const int nb = inter_tp >> 5;
    const int total_groups = M * nb;
    const int wg = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int row = wg / nb;
    const int blk = wg - row * nb;
    const int col = blk * 32 + lane;
    const float* rptr = gate_up + (size_t)row * (2 * inter_tp);
    const float g = fminf(rptr[col], SWIGLU_LIMIT);
    const float u = fminf(fmaxf(rptr[inter_tp + col], -SWIGLU_LIMIT), SWIGLU_LIMIT);
    const float y = (g / (1.0f + expf(-g))) * u;
    const float val = __bfloat162float(__float2bfloat16_rn(y));
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const uint8_t sc = quant_scale_u8(amax);
    const float inv_s = 1.0f / ue8m0_to_float(sc);
    const float qv = fminf(fmaxf(val * inv_s, -448.0f), 448.0f);
    out_fp8[(size_t)row * inter_tp + col] = f32_to_e4m3(qv);
    if (lane == 0) out_scale[(size_t)row * nb + blk] = sc;
}

template <int INTER_TP = 768>
__global__ void stage1_swiglu_quant_kernel(
    const float* __restrict__ gate_part,
    const float* __restrict__ up_part,
    const float* __restrict__ sorted_w,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    int pairs, int splitk
) {
    constexpr int NBLK = INTER_TP / 32;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total = pairs * NBLK;
    int g = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g >= total) return;
    int p = g / NBLK;
    int b = g - p * NBLK;
    int n = b * 32 + lane;
    float gv = 0.0f;
    float uv = 0.0f;
    for (int sk = 0; sk < splitk; ++sk) {
        int64_t off = ((int64_t)sk * pairs + p) * INTER_TP + n;
        gv += gate_part[off];
        uv += up_part[off];
    }
    float gg = fminf(gv, SWIGLU_LIMIT);
    float uu = fminf(fmaxf(uv, -SWIGLU_LIMIT), SWIGLU_LIMIT);
    float y = (gg / (1.0f + expf(-gg))) * uu * sorted_w[p];
    __nv_bfloat16 yb = __float2bfloat16_rn(y);
    float yv = __bfloat162float(yb);
    float amax = fabsf(yv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t sc = quant_scale_u8(amax);
    float sf = ue8m0_to_float(sc);
    inter_fp8[(int64_t)p * INTER_TP + n] = f32_to_e4m3(yv / sf);
    if (lane == 0) inter_scale[(int64_t)p * NBLK + b] = sc;
}

template <int TILE_M, int SPLITK, int INTER_TP = 768>
__global__ void moe_stage1_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const TileDesc* __restrict__ tile_list,
    const int32_t* __restrict__ total_chunks,
    const int32_t* __restrict__ sorted_row,
    const float* __restrict__ sorted_w,
    const uint8_t* __restrict__ w1_weight,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_weight,
    const uint8_t* __restrict__ w3_scale,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    float* __restrict__ gate_part,
    float* __restrict__ up_part,
    int num_pairs,
    int32_t* __restrict__ task_counter
) {
    constexpr int MT = TILE_M / 16;
    constexpr int KC = 128;
    constexpr int SA_S = 2 * KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 16;
    constexpr int KCH = 2560 / KC;
    constexpr int KCH_PART = KCH / SPLITK;
    constexpr int A_BYTES = TILE_M * SA_S;
    constexpr int B_BYTES = 128 * SB_S;
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + A_BYTES;
    uint8_t* s_As = s_B + B_BYTES;
    uint8_t* s_Bs = s_As + TILE_M * KBL;
    int32_t* s_row = reinterpret_cast<int32_t*>(s_Bs + 128 * KBL);
    float* s_w = reinterpret_cast<float*>(s_row + TILE_M);
    __shared__ int s_task;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int t4 = lane & 3;

    constexpr int S1_TILES = INTER_TP / BN_TILE;
    constexpr int SCALE_N = INTER_TP / 32;
    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        int total = (*total_chunks) * S1_TILES * SPLITK;
        int task = s_task;
        if (task >= total) break;

        int chunk = task / (S1_TILES * SPLITK);
        int rem = task - chunk * (S1_TILES * SPLITK);
        int nt = rem / SPLITK;
        int sk = rem - nt * SPLITK;
        TileDesc td = tile_list[chunk];
        int e = td.e;
        int pstart = td.pair_start;
        int cnt = td.count;

        for (int i = tid; i < cnt; i += blockDim.x) {
            int pi = pstart + i;
            s_row[i] = sorted_row[pi];
            if (SPLITK == 1) s_w[i] = sorted_w[pi];
        }
        __syncthreads();

        float accg[MT][4];
        float accu[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                accg[mt][r] = 0.0f;
                accu[mt][r] = 0.0f;
            }
        }

        const uint8_t* w1w_e = w1_weight + (int64_t)e * INTER_TP * 2560;
        const uint8_t* w3w_e = w3_weight + (int64_t)e * INTER_TP * 2560;
        const uint8_t* w1s_e = w1_scale + (int64_t)e * INTER_TP * 160;
        const uint8_t* w3s_e = w3_scale + (int64_t)e * INTER_TP * 160;

        {
            const int kc0 = sk * KCH_PART;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 3;
                const int seg = idx & 7;
                const int mat = r >> 6;
                const int row = r & 63;
                const int grow = nt * BN_TILE + row;
                const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                const uint4 v = __ldcs(reinterpret_cast<const uint4*>(
                    base + (int64_t)grow * 2560 + kc0 * KC + seg * 16));
                *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = v;
            }
            if (tid < 128) {
                const int mat = tid >> 6;
                const int row = tid & 63;
                const int grow = nt * BN_TILE + row;
                const uint8_t* sp = ((mat == 0) ? w1s_e : w3s_e) + (int64_t)grow * 160 + kc0 * KBL;
                *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = *reinterpret_cast<const uint2*>(sp);
            }
            #pragma unroll
            for (int it = 0; it < MT; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 4;
                if (r < cnt) {
                    const int seg = idx & 15;
                    const int tok = s_row[r];
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        x_fp8 + (int64_t)tok * 5120 + kc0 * (2 * KC) + seg * 16));
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                }
            }
            if (tid < cnt) {
                const int tok = s_row[tid];
                *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                    *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + kc0 * KBL);
            }
            __syncthreads();
        }

        for (int lkc = 0; lkc < KCH_PART; ++lkc) {
            uint4 pf_b[4];
            uint2 pf_bs = make_uint2(0, 0);
            uint4 pf_a  = make_uint4(0, 0, 0, 0);
            uint2 pf_as = make_uint2(0, 0);
            if (lkc + 1 < KCH_PART) {
                const int nkc = sk * KCH_PART + lkc + 1;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    const int mat = r >> 6;
                    const int row = r & 63;
                    const int grow = nt * BN_TILE + row;
                    const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                    pf_b[it] = __ldcs(reinterpret_cast<const uint4*>(
                        base + (int64_t)grow * 2560 + nkc * KC + seg * 16));
                }
                if (tid < 128) {
                    const int mat = tid >> 6;
                    const int row = tid & 63;
                    const int grow = nt * BN_TILE + row;
                    const uint8_t* sp = ((mat == 0) ? w1s_e : w3s_e) + (int64_t)grow * 160 + nkc * KBL;
                    pf_bs = *reinterpret_cast<const uint2*>(sp);
                }
                if constexpr (TILE_M == 16) {
                    const int r = tid >> 4;
                    if (r < cnt) {
                        const int seg = tid & 15;
                        const int tok = s_row[r];
                        pf_a = __ldg(reinterpret_cast<const uint4*>(
                            x_fp8 + (int64_t)tok * 5120 + nkc * (2 * KC) + seg * 16));
                    }
                    if (tid < cnt) {
                        const int tok = s_row[tid];
                        pf_as = *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + nkc * KBL);
                    }
                }
            }

            #pragma unroll
            for (int kb = 0; kb < KBL; ++kb) {
                const int kbyte = kb * 16;
                const int col_local = wid * 8 + gid;
                const int rg = col_local;
                const int ru = 64 + col_local;
                const uint16_t g_lo = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + t4 * 2);
                const uint16_t g_hi = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t bg0 = cvt_e2m1x4_to_e4m3x4(g_lo);
                const uint32_t bg1 = cvt_e2m1x4_to_e4m3x4(g_hi);
                const uint16_t u_lo = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + t4 * 2);
                const uint16_t u_hi = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t bu0 = cvt_e2m1x4_to_e4m3x4(u_lo);
                const uint32_t bu1 = cvt_e2m1x4_to_e4m3x4(u_hi);
                const uint8_t sbg = s_Bs[rg * KBL + kb];
                const uint8_t sbu = s_Bs[ru * KBL + kb];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (MT > 1) {
                        if (mt * 16 >= cnt) break;
                    }
                    const int r0 = mt * 16 + gid;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint8_t sa0 = s_As[r0 * KBL + kb];
                    const uint8_t sa8 = s_As[r1 * KBL + kb];
                    const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        accg[mt][0], accg[mt][1], accg[mt][2], accg[mt][3],
                        a0, a1, a2, a3, bg0, bg1, sa_lane, sa_lane, sbg);
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        accu[mt][0], accu[mt][1], accu[mt][2], accu[mt][3],
                        a0, a1, a2, a3, bu0, bu1, sa_lane, sa_lane, sbu);
                }
            }
            __syncthreads();

            if (lkc + 1 < KCH_PART) {
                const int nkc = sk * KCH_PART + lkc + 1;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = pf_b[it];
                }
                if (tid < 128) {
                    *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = pf_bs;
                }
                if constexpr (TILE_M == 16) {
                    const int r = tid >> 4;
                    if (r < cnt) {
                        const int seg = tid & 15;
                        *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = pf_a;
                    }
                    if (tid < cnt) {
                        *reinterpret_cast<uint2*>(s_As + tid * KBL) = pf_as;
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < MT; ++it) {
                        const int idx = it * 256 + tid;
                        const int r = idx >> 4;
                        if (r < cnt) {
                            const int seg = idx & 15;
                            const int tok = s_row[r];
                            const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                                x_fp8 + (int64_t)tok * 5120 + nkc * (2 * KC) + seg * 16));
                            *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                        }
                    }
                    if (tid < cnt) {
                        const int tok = s_row[tid];
                        *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                            *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + nkc * KBL);
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (SPLITK == 1) {
            float* s_Y = reinterpret_cast<float*>(smem);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if constexpr (MT > 1) {
                    if (mt * 16 >= cnt) break;
                }
                int r0 = mt * 16 + gid;
                int r1 = r0 + 8;
                int col0 = wid * 8 + 2 * t4;
                int cols[2] = {col0, col0 + 1};
                int rows[2] = {r0, r1};
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    int row = rows[ri];
                    if (row < cnt) {
                        float w = s_w[row];
                        #pragma unroll
                        for (int ci = 0; ci < 2; ++ci) {
                            int reg = ri * 2 + ci;
                            float g = fminf(accg[mt][reg], SWIGLU_LIMIT);
                            float u = fminf(fmaxf(accu[mt][reg], -SWIGLU_LIMIT), SWIGLU_LIMIT);
                            float y = (g / (1.0f + expf(-g))) * u * w;
                            __nv_bfloat16 yb = __float2bfloat16_rn(y);
                            s_Y[row * BN_TILE + cols[ci]] = __bfloat162float(yb);
                        }
                    }
                }
            }
            __syncthreads();
            for (int idx = wid; idx < cnt * 2; idx += 8) {
                int row = idx >> 1;
                int b = idx & 1;
                float y = s_Y[row * BN_TILE + b * 32 + lane];
                float amax = fabsf(y);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                }
                uint8_t sc = quant_scale_u8(amax);
                float sf = ue8m0_to_float(sc);
                uint8_t qb = f32_to_e4m3(y / sf);
                int64_t pair = (int64_t)(pstart + row);
                inter_fp8[pair * INTER_TP + nt * BN_TILE + b * 32 + lane] = qb;
                if (lane == 0) inter_scale[pair * SCALE_N + nt * 2 + b] = sc;
            }
        } else {
            int64_t split_stride = (int64_t)num_pairs * INTER_TP;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if constexpr (MT > 1) {
                    if (mt * 16 >= cnt) break;
                }
                int r0 = mt * 16 + gid;
                int r1 = r0 + 8;
                int col0 = wid * 8 + 2 * t4;
                int gcol = nt * BN_TILE + col0;
                if (r0 < cnt) {
                    int64_t off = (int64_t)sk * split_stride + (int64_t)(pstart + r0) * INTER_TP + gcol;
                    *reinterpret_cast<float2*>(gate_part + off) = make_float2(accg[mt][0], accg[mt][1]);
                    *reinterpret_cast<float2*>(up_part + off)   = make_float2(accu[mt][0], accu[mt][1]);
                }
                if (r1 < cnt) {
                    int64_t off = (int64_t)sk * split_stride + (int64_t)(pstart + r1) * INTER_TP + gcol;
                    *reinterpret_cast<float2*>(gate_part + off) = make_float2(accg[mt][2], accg[mt][3]);
                    *reinterpret_cast<float2*>(up_part + off)   = make_float2(accu[mt][2], accu[mt][3]);
                }
            }
        }
    }
}

template <int KBL>
struct PfScaleChunk;
template <>
struct PfScaleChunk<8> { uint2 v; };
template <>
struct PfScaleChunk<6> { uint16_t v0, v1, v2; };

template <int KBL>
__device__ __forceinline__ PfScaleChunk<KBL> load_scale_chunk(const uint8_t* p);
template <>
__device__ __forceinline__ PfScaleChunk<8> load_scale_chunk<8>(const uint8_t* p) {
    PfScaleChunk<8> r;
    r.v = *reinterpret_cast<const uint2*>(p);
    return r;
}
template <>
__device__ __forceinline__ PfScaleChunk<6> load_scale_chunk<6>(const uint8_t* p) {
    PfScaleChunk<6> r;
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    r.v0 = p16[0]; r.v1 = p16[1]; r.v2 = p16[2];
    return r;
}

template <int KBL>
__device__ __forceinline__ void store_scale_chunk(uint8_t* dst, const PfScaleChunk<KBL>& c);
template <>
__device__ __forceinline__ void store_scale_chunk<8>(uint8_t* dst, const PfScaleChunk<8>& c) {
    *reinterpret_cast<uint2*>(dst) = c.v;
}
template <>
__device__ __forceinline__ void store_scale_chunk<6>(uint8_t* dst, const PfScaleChunk<6>& c) {
    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
    d16[0] = c.v0; d16[1] = c.v1; d16[2] = c.v2;
}

template <int TILE_M, int INTER_TP = 768>
__global__ void moe_stage2_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_scale,
    const TileDesc* __restrict__ tile_list,
    const int32_t* __restrict__ total_chunks,
    const int32_t* __restrict__ sorted_row,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ out_partial_f32,
    int32_t* __restrict__ task_counter
) {
    constexpr int MT = TILE_M / 16;
    constexpr int PACKED_K2 = INTER_TP / 2;       // 384 (TP=3) or 288 (TP=4)
    constexpr int SCALE_K2  = INTER_TP / 32;      // 24  (TP=3) or 18  (TP=4)
    constexpr int KC = (INTER_TP == 576) ? 96 : 128;
    constexpr int SA_S = 2 * KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 16;                  // 8 (TP=3) or 6 (TP=4)
    constexpr int KCH = PACKED_K2 / KC;           // 3
    constexpr int B_U4_ROW = KC / 16;             // 8 or 6
    constexpr int B_U4_TOT = 64 * B_U4_ROW;       // 512 or 384
    constexpr int A_U4_ROW = (2 * KC) / 16;       // 16 or 12
    constexpr int A_BYTES = TILE_M * SA_S;
    constexpr int B_BYTES = 64 * SB_S;
    constexpr int SC_BYTES_ALIGNED = ((TILE_M * KBL + 64 * KBL + 15) & ~15);
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + A_BYTES;
    uint8_t* s_As = s_B + B_BYTES;
    uint8_t* s_Bs = s_As + TILE_M * KBL;
    int32_t* s_row = reinterpret_cast<int32_t*>(s_As + SC_BYTES_ALIGNED);
    __shared__ int s_task;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int t4 = lane & 3;

    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        int total = (*total_chunks) * S2_N_TILES;
        int task = s_task;
        if (task >= total) break;

        int chunk = task / S2_N_TILES;
        int nt = task - chunk * S2_N_TILES;
        TileDesc td = tile_list[chunk];
        int e = td.e;
        int pstart = td.pair_start;
        int cnt = td.count;

        for (int i = tid; i < cnt; i += blockDim.x) {
            s_row[i] = sorted_row[pstart + i];
        }
        __syncthreads();

        float acc[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[mt][r] = 0.0f;
        }

        const uint8_t* w2w_e = w2_weight + (int64_t)e * 5120 * PACKED_K2;
        const uint8_t* w2s_e = w2_scale + (int64_t)e * 5120 * SCALE_K2;

        {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                if (idx < B_U4_TOT) {
                    const int r = idx / B_U4_ROW;
                    const int seg = idx - r * B_U4_ROW;
                    const int grow = nt * BN_TILE + r;
                    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(
                        w2w_e + (int64_t)grow * PACKED_K2 + seg * 16));
                    *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = v;
                }
            }
            if (tid < 64) {
                const int grow = nt * BN_TILE + tid;
                store_scale_chunk<KBL>(s_Bs + tid * KBL,
                    load_scale_chunk<KBL>(w2s_e + (int64_t)grow * SCALE_K2));
            }
            #pragma unroll
            for (int it = 0; it < MT; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx / A_U4_ROW;
                if (r < cnt) {
                    const int seg = idx - r * A_U4_ROW;
                    const int pi = pstart + r;
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_fp8 + (int64_t)pi * INTER_TP + seg * 16));
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                }
            }
            if (tid < cnt) {
                const int pi = pstart + tid;
                store_scale_chunk<KBL>(s_As + tid * KBL,
                    load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2));
            }
            __syncthreads();
        }

        for (int kc = 0; kc < KCH; ++kc) {
            uint4 pf_b[2] = {make_uint4(0,0,0,0), make_uint4(0,0,0,0)};
            PfScaleChunk<KBL> pf_bs{};
            uint4 pf_a  = make_uint4(0, 0, 0, 0);
            PfScaleChunk<KBL> pf_as{};
            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    if (idx < B_U4_TOT) {
                        const int r = idx / B_U4_ROW;
                        const int seg = idx - r * B_U4_ROW;
                        const int grow = nt * BN_TILE + r;
                        pf_b[it] = __ldcs(reinterpret_cast<const uint4*>(
                            w2w_e + (int64_t)grow * PACKED_K2 + nkc * KC + seg * 16));
                    }
                }
                if (tid < 64) {
                    const int grow = nt * BN_TILE + tid;
                    pf_bs = load_scale_chunk<KBL>(w2s_e + (int64_t)grow * SCALE_K2 + nkc * KBL);
                }
                if constexpr (TILE_M == 16) {
                    const int r = tid / A_U4_ROW;
                    if (r < cnt) {
                        const int seg = tid - r * A_U4_ROW;
                        const int pi = pstart + r;
                        pf_a = __ldg(reinterpret_cast<const uint4*>(
                            inter_fp8 + (int64_t)pi * INTER_TP + nkc * (2 * KC) + seg * 16));
                    }
                    if (tid < cnt) {
                        const int pi = pstart + tid;
                        pf_as = load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2 + nkc * KBL);
                    }
                }
            }

            #pragma unroll
            for (int kb = 0; kb < KBL; ++kb) {
                const int kbyte = kb * 16;
                const int col_local = wid * 8 + gid;
                const uint16_t w_lo = *reinterpret_cast<const uint16_t*>(s_B + col_local * SB_S + kbyte + t4 * 2);
                const uint16_t w_hi = *reinterpret_cast<const uint16_t*>(s_B + col_local * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t b0 = cvt_e2m1x4_to_e4m3x4(w_lo);
                const uint32_t b1 = cvt_e2m1x4_to_e4m3x4(w_hi);
                const uint8_t sb = s_Bs[col_local * KBL + kb];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (MT > 1) {
                        if (mt * 16 >= cnt) break;
                    }
                    const int r0 = mt * 16 + gid;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint8_t sa0 = s_As[r0 * KBL + kb];
                    const uint8_t sa8 = s_As[r1 * KBL + kb];
                    const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a0, a1, a2, a3, b0, b1, sa_lane, sa_lane, sb);
                }
            }
            __syncthreads();

            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    if (idx < B_U4_TOT) {
                        const int r = idx / B_U4_ROW;
                        const int seg = idx - r * B_U4_ROW;
                        *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = pf_b[it];
                    }
                }
                if (tid < 64) {
                    store_scale_chunk<KBL>(s_Bs + tid * KBL, pf_bs);
                }
                if constexpr (TILE_M == 16) {
                    const int r = tid / A_U4_ROW;
                    if (r < cnt) {
                        const int seg = tid - r * A_U4_ROW;
                        *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = pf_a;
                    }
                    if (tid < cnt) {
                        store_scale_chunk<KBL>(s_As + tid * KBL, pf_as);
                    }
                } else {
                    #pragma unroll
                    for (int it = 0; it < MT; ++it) {
                        const int idx = it * 256 + tid;
                        const int r = idx / A_U4_ROW;
                        if (r < cnt) {
                            const int seg = idx - r * A_U4_ROW;
                            const int pi = pstart + r;
                            const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                                inter_fp8 + (int64_t)pi * INTER_TP + nkc * (2 * KC) + seg * 16));
                            *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) = v;
                        }
                    }
                    if (tid < cnt) {
                        const int pi = pstart + tid;
                        store_scale_chunk<KBL>(s_As + tid * KBL,
                            load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2 + nkc * KBL));
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if constexpr (MT > 1) {
                if (mt * 16 >= cnt) break;
            }
            int r0 = mt * 16 + gid;
            int r1 = r0 + 8;
            int col0 = wid * 8 + 2 * t4;
            int glob_n0 = nt * BN_TILE + col0;
            if (r0 < cnt) {
                int tok = s_row[r0];
                float* dst = out_partial_f32 + (int64_t)tok * 5120 + glob_n0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                atomicAdd(reinterpret_cast<float2*>(dst), make_float2(acc[mt][0], acc[mt][1]));
#else
                atomicAdd(dst, acc[mt][0]);
                atomicAdd(dst + 1, acc[mt][1]);
#endif
            }
            if (r1 < cnt) {
                int tok = s_row[r1];
                float* dst = out_partial_f32 + (int64_t)tok * 5120 + glob_n0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                atomicAdd(reinterpret_cast<float2*>(dst), make_float2(acc[mt][2], acc[mt][3]));
#else
                atomicAdd(dst, acc[mt][2]);
                atomicAdd(dst + 1, acc[mt][3]);
#endif
            }
        }
    }
}

// Prefill Stage-1 kernel: TILE_M=128, BN1=32 (2x4 2D warp tiling: 2 M-warps x 4 N-warps, 46.6 KB smem -> 2 CTAs/SM!),
// cutting duplicate MXFP4 w1/w3 weight reloads by >2x on 1K..4K+ prefill with register-prefetched weights.
__global__ __launch_bounds__(256, 2)
[[maybe_unused]] void moe_stage1_prefill128_b32_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const TileDesc* __restrict__ tile_list,
    const int32_t* __restrict__ total_chunks,
    const int32_t* __restrict__ sorted_row,
    const float* __restrict__ sorted_w,
    const uint8_t* __restrict__ w1_weight,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3_weight,
    const uint8_t* __restrict__ w3_scale,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    int32_t* __restrict__ task_counter
) {
    constexpr int TILE_M = 128;
    constexpr int BN1 = 32;
    constexpr int S1_B32_NTILES = 768 / BN1; // 24
    constexpr int KC = 128;
    constexpr int SA_S = 2 * KC + 16; // 272
    constexpr int SB_S = KC + 16;     // 144
    constexpr int KBL = KC / 16;      // 8
    constexpr int KCH = 2560 / KC;    // 20
    constexpr int A_BYTES = TILE_M * SA_S; // 34,816
    constexpr int B_BYTES = 64 * SB_S;     //  9,216 (32 gate + 32 up)
    extern __shared__ uint8_t smem[];
    uint8_t* s_A = smem;
    uint8_t* s_B = s_A + A_BYTES;
    uint8_t* s_As = s_B + B_BYTES;
    uint8_t* s_Bs = s_As + TILE_M * KBL;
    int32_t* s_row = reinterpret_cast<int32_t*>(s_Bs + 64 * KBL);
    float* s_w = reinterpret_cast<float*>(s_row + TILE_M);
    __shared__ int s_task;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7
    const int wm  = wid >> 2;  // 0..1 (rows 0..63 vs 64..127)
    const int wn  = wid & 3;   // 0..3 (cols 0..7, 8..15, 16..23, 24..31)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        const int total = (*total_chunks) * S1_B32_NTILES;
        const int task = s_task;
        if (task >= total) break;

        const int chunk = task / S1_B32_NTILES;
        const int nt = task - chunk * S1_B32_NTILES;
        const TileDesc td = tile_list[chunk];
        const int e = td.e;
        const int pstart = td.pair_start;
        const int cnt = td.count;

        if (tid < cnt) {
            const int pi = pstart + tid;
            s_row[tid] = sorted_row[pi];
            s_w[tid] = sorted_w[pi];
        }
        __syncthreads();

        float accg[4][4];
        float accu[4][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                accg[mt][r] = 0.0f;
                accu[mt][r] = 0.0f;
            }
        }

        const uint8_t* w1w_e = w1_weight + (int64_t)e * 768 * 2560;
        const uint8_t* w3w_e = w3_weight + (int64_t)e * 768 * 2560;
        const uint8_t* w1s_e = w1_scale + (int64_t)e * 768 * 160;
        const uint8_t* w3s_e = w3_scale + (int64_t)e * 768 * 160;
        const int u4_cnt = cnt << 4;

        {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 3;      // 0..63
                const int seg = idx & 7;
                const int mat = r >> 5;      // 0..1
                const int row = r & 31;      // 0..31
                const int grow = nt * BN1 + row;
                const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) =
                    __ldcs(reinterpret_cast<const uint4*>(base + (int64_t)grow * 2560 + seg * 16));
            }
            if (tid < 64) {
                const int mat = tid >> 5;
                const int row = tid & 31;
                const int grow = nt * BN1 + row;
                const uint8_t* sp = ((mat == 0) ? w1s_e : w3s_e) + (int64_t)grow * 160;
                *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = *reinterpret_cast<const uint2*>(sp);
            }
            for (int idx = tid; idx < u4_cnt; idx += 256) {
                const int r = idx >> 4;
                const int seg = idx & 15;
                const int tok = s_row[r];
                *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) =
                    __ldg(reinterpret_cast<const uint4*>(x_fp8 + (int64_t)tok * 5120 + seg * 16));
            }
            if (tid < cnt) {
                const int tok = s_row[tid];
                *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                    *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160);
            }
            __syncthreads();
        }

        for (int kc = 0; kc < KCH; ++kc) {
            uint4 pf_b[2];
            uint2 pf_bs = make_uint2(0, 0);
            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    const int mat = r >> 5;
                    const int row = r & 31;
                    const int grow = nt * BN1 + row;
                    const uint8_t* base = (mat == 0) ? w1w_e : w3w_e;
                    pf_b[it] = __ldcs(reinterpret_cast<const uint4*>(
                        base + (int64_t)grow * 2560 + nkc * KC + seg * 16));
                }
                if (tid < 64) {
                    const int mat = tid >> 5;
                    const int row = tid & 31;
                    const int grow = nt * BN1 + row;
                    const uint8_t* sp = ((mat == 0) ? w1s_e : w3s_e) + (int64_t)grow * 160 + nkc * KBL;
                    pf_bs = *reinterpret_cast<const uint2*>(sp);
                }
            }

            #pragma unroll
            for (int kb = 0; kb < KBL; ++kb) {
                const int kbyte = kb * 16;
                const int col_local = wn * 8 + gid; // 0..31
                const int rg = col_local;
                const int ru = 32 + col_local;
                const uint16_t g_lo = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + t4 * 2);
                const uint16_t g_hi = *reinterpret_cast<const uint16_t*>(s_B + rg * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t bg0 = cvt_e2m1x4_to_e4m3x4(g_lo);
                const uint32_t bg1 = cvt_e2m1x4_to_e4m3x4(g_hi);
                const uint16_t u_lo = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + t4 * 2);
                const uint16_t u_hi = *reinterpret_cast<const uint16_t*>(s_B + ru * SB_S + kbyte + 8 + t4 * 2);
                const uint32_t bu0 = cvt_e2m1x4_to_e4m3x4(u_lo);
                const uint32_t bu1 = cvt_e2m1x4_to_e4m3x4(u_hi);
                const uint8_t sbg = s_Bs[rg * KBL + kb];
                const uint8_t sbu = s_Bs[ru * KBL + kb];
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int m_base = wm * 64 + mt * 16;
                    if (m_base >= cnt) break;
                    const int r0 = m_base + gid;
                    const int r1 = r0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                    const uint8_t sa0 = s_As[r0 * KBL + kb];
                    const uint8_t sa8 = s_As[r1 * KBL + kb];
                    const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        accg[mt][0], accg[mt][1], accg[mt][2], accg[mt][3],
                        a0, a1, a2, a3, bg0, bg1, sa_lane, sa_lane, sbg);
                    sm12x_mma_m16n8k32_fp8_ue8m0(
                        accu[mt][0], accu[mt][1], accu[mt][2], accu[mt][3],
                        a0, a1, a2, a3, bu0, bu1, sa_lane, sa_lane, sbu);
                }
            }
            __syncthreads();

            if (kc + 1 < KCH) {
                const int nkc = kc + 1;
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 3;
                    const int seg = idx & 7;
                    *reinterpret_cast<uint4*>(s_B + r * SB_S + seg * 16) = pf_b[it];
                }
                if (tid < 64) {
                    *reinterpret_cast<uint2*>(s_Bs + tid * KBL) = pf_bs;
                }
                for (int idx = tid; idx < u4_cnt; idx += 256) {
                    const int r = idx >> 4;
                    const int seg = idx & 15;
                    const int tok = s_row[r];
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) =
                        __ldg(reinterpret_cast<const uint4*>(
                            x_fp8 + (int64_t)tok * 5120 + nkc * (2 * KC) + seg * 16));
                }
                if (tid < cnt) {
                    const int tok = s_row[tid];
                    *reinterpret_cast<uint2*>(s_As + tid * KBL) =
                        *reinterpret_cast<const uint2*>(x_scale + (int64_t)tok * 160 + nkc * KBL);
                }
                __syncthreads();
            }
        }

        float* s_Y = reinterpret_cast<float*>(smem);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int m_base = wm * 64 + mt * 16;
            if (m_base >= cnt) break;
            const int r0 = m_base + gid;
            const int r1 = r0 + 8;
            const int col0 = wn * 8 + 2 * t4;
            const int rows[2] = {r0, r1};
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int row = rows[ri];
                if (row < cnt) {
                    const float w = s_w[row];
                    #pragma unroll
                    for (int ci = 0; ci < 2; ++ci) {
                        const int reg = ri * 2 + ci;
                        const float g = fminf(accg[mt][reg], SWIGLU_LIMIT);
                        const float u = fminf(fmaxf(accu[mt][reg], -SWIGLU_LIMIT), SWIGLU_LIMIT);
                        const float y = (g / (1.0f + expf(-g))) * u * w;
                        s_Y[row * BN1 + col0 + ci] = __bfloat162float(__float2bfloat16_rn(y));
                    }
                }
            }
        }
        __syncthreads();

        for (int row = wid; row < cnt; row += 8) {
            const float y = s_Y[row * BN1 + lane];
            float amax = fabsf(y);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const uint8_t sc = quant_scale_u8(amax);
            const uint8_t qb = f32_to_e4m3(y / ue8m0_to_float(sc));
            const int64_t pair = (int64_t)(pstart + row);
            inter_fp8[pair * 768 + nt * BN1 + lane] = qb;
            if (lane == 0) inter_scale[pair * 24 + nt] = sc;
        }
    }
}

// Prefill Stage-2 zero-weight-reload expert kernel: holds the ENTIRE [64, PACKED_K2] MXFP4 w2 slice + [64, SCALE_K2] scales
// of (expert e, N-tile nt) in shared memory ONCE and streams ALL [offsets[e]..offsets[e+1]) tokens
// in 64-row batches (2 CTAs/SM, 1.000x w2 DRAM reads at ANY sequence length for both TP=3 and TP=4!).
template <int INTER_TP = 768>
__global__ __launch_bounds__(256, 2)
void moe_stage2_prefill_expert_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_scale,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_row,
    const uint8_t* __restrict__ w2_weight,
    const uint8_t* __restrict__ w2_scale,
    float* __restrict__ out_partial_f32,
    int E,
    int32_t* __restrict__ task_counter
) {
    constexpr int TILE_M = 64;
    constexpr int MT = 4;
    constexpr int PACKED_K2 = INTER_TP / 2;       // 384 or 288
    constexpr int SCALE_K2  = INTER_TP / 32;      // 24 or 18
    constexpr int KC = (INTER_TP == 576) ? 96 : 128;
    constexpr int SA_S = 2 * KC + 16;
    constexpr int SB_S = KC + 16;
    constexpr int KBL = KC / 16;                  // 8 or 6
    constexpr int KCH = PACKED_K2 / KC;           // 3
    constexpr int B_U4_ROW = KC / 16;             // 8 or 6
    constexpr int B_U4_TOT = 64 * B_U4_ROW;       // 512 or 384
    constexpr int A_U4_ROW = (2 * KC) / 16;       // 16 or 12
    constexpr int B_ALL_BYTES = KCH * 64 * SB_S;
    constexpr int A_BYTES = TILE_M * SA_S;
    constexpr int SC_ALL_ALIGNED = ((64 * SCALE_K2 + TILE_M * KBL + 15) & ~15);
    extern __shared__ uint8_t smem[];
    uint8_t* s_B_all = smem;
    uint8_t* s_A = s_B_all + B_ALL_BYTES;
    uint8_t* s_Bs_all = s_A + A_BYTES;
    uint8_t* s_As = s_Bs_all + 64 * SCALE_K2;
    int32_t* s_row = reinterpret_cast<int32_t*>(s_Bs_all + SC_ALL_ALIGNED);
    __shared__ int s_task;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int total = E * S2_N_TILES;

    while (true) {
        __syncthreads();
        if (tid == 0) s_task = atomicAdd(task_counter, 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total) break;

        const int e = task / S2_N_TILES;
        const int nt = task - e * S2_N_TILES;
        const int p0 = offsets[e];
        const int p1 = offsets[e + 1];
        if (p0 >= p1) continue;

        const uint8_t* w2w_e = w2_weight + (int64_t)e * 5120 * PACKED_K2;
        const uint8_t* w2s_e = w2_scale + (int64_t)e * 5120 * SCALE_K2;

        #pragma unroll
        for (int kc = 0; kc < KCH; ++kc) {
            uint8_t* s_Bk = s_B_all + kc * (64 * SB_S);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = it * 256 + tid;
                if (idx < B_U4_TOT) {
                    const int r = idx / B_U4_ROW;
                    const int seg = idx - r * B_U4_ROW;
                    const int grow = nt * BN_TILE + r;
                    *reinterpret_cast<uint4*>(s_Bk + r * SB_S + seg * 16) =
                        __ldcs(reinterpret_cast<const uint4*>(
                            w2w_e + (int64_t)grow * PACKED_K2 + kc * KC + seg * 16));
                }
            }
        }
        if (tid < 64) {
            const int grow = nt * BN_TILE + tid;
            const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(w2s_e + (int64_t)grow * SCALE_K2);
            uint16_t* dp16 = reinterpret_cast<uint16_t*>(s_Bs_all + tid * SCALE_K2);
            #pragma unroll
            for (int u = 0; u < SCALE_K2 / 2; ++u) dp16[u] = sp16[u];
        }
        __syncthreads();

        for (int pstart = p0; pstart < p1; pstart += TILE_M) {
            const int cnt = (p1 - pstart < TILE_M) ? (p1 - pstart) : TILE_M;
            if (tid < cnt) {
                s_row[tid] = sorted_row[pstart + tid];
            }

            float acc[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[mt][r] = 0.0f;
            }

            const int u4_cnt = cnt * A_U4_ROW;
            #pragma unroll
            for (int kc = 0; kc < KCH; ++kc) {
                for (int idx = tid; idx < u4_cnt; idx += 256) {
                    const int r = idx / A_U4_ROW;
                    const int seg = idx - r * A_U4_ROW;
                    const int pi = pstart + r;
                    *reinterpret_cast<uint4*>(s_A + r * SA_S + seg * 16) =
                        __ldg(reinterpret_cast<const uint4*>(
                            inter_fp8 + (int64_t)pi * INTER_TP + kc * (2 * KC) + seg * 16));
                }
                if (tid < cnt) {
                    const int pi = pstart + tid;
                    store_scale_chunk<KBL>(s_As + tid * KBL,
                        load_scale_chunk<KBL>(inter_scale + (int64_t)pi * SCALE_K2 + kc * KBL));
                }
                __syncthreads();

                const uint8_t* s_Bk = s_B_all + kc * (64 * SB_S);
                const int col_local = wid * 8 + gid;
                #pragma unroll
                for (int kb = 0; kb < KBL; ++kb) {
                    const int kbyte = kb * 16;
                    const uint16_t w_lo = *reinterpret_cast<const uint16_t*>(s_Bk + col_local * SB_S + kbyte + t4 * 2);
                    const uint16_t w_hi = *reinterpret_cast<const uint16_t*>(s_Bk + col_local * SB_S + kbyte + 8 + t4 * 2);
                    const uint32_t b0 = cvt_e2m1x4_to_e4m3x4(w_lo);
                    const uint32_t b1 = cvt_e2m1x4_to_e4m3x4(w_hi);
                    const uint8_t sb = s_Bs_all[col_local * SCALE_K2 + kc * KBL + kb];
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        if (mt * 16 >= cnt) break;
                        const int r0 = mt * 16 + gid;
                        const int r1 = r0 + 8;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + t4 * 4);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + t4 * 4);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_A + r0 * SA_S + kb * 32 + 16 + t4 * 4);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_A + r1 * SA_S + kb * 32 + 16 + t4 * 4);
                        const uint8_t sa0 = s_As[r0 * KBL + kb];
                        const uint8_t sa8 = s_As[r1 * KBL + kb];
                        const uint8_t sa_lane = (t4 & 1) ? sa8 : sa0;
                        sm12x_mma_m16n8k32_fp8_ue8m0(
                            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                            a0, a1, a2, a3, b0, b1, sa_lane, sa_lane, sb);
                    }
                }
                __syncthreads();
            }

            const int col0 = wid * 8 + 2 * t4;
            const int glob_n0 = nt * BN_TILE + col0;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (mt * 16 >= cnt) break;
                const int r0 = mt * 16 + gid;
                const int r1 = r0 + 8;
                if (r0 < cnt) {
                    const int tok = s_row[r0];
                    float* dst = out_partial_f32 + (int64_t)tok * 5120 + glob_n0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                    atomicAdd(reinterpret_cast<float2*>(dst), make_float2(acc[mt][0], acc[mt][1]));
#else
                    atomicAdd(dst, acc[mt][0]);
                    atomicAdd(dst + 1, acc[mt][1]);
#endif
                }
                if (r1 < cnt) {
                    const int tok = s_row[r1];
                    float* dst = out_partial_f32 + (int64_t)tok * 5120 + glob_n0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                    atomicAdd(reinterpret_cast<float2*>(dst), make_float2(acc[mt][2], acc[mt][3]));
#else
                    atomicAdd(dst, acc[mt][2]);
                    atomicAdd(dst + 1, acc[mt][3]);
#endif
                }
            }
            __syncthreads();
        }
    }
}

size_t smem_stage1(int tile_m) {
    if (tile_m == 128) {
        return (size_t)128 * 272 + 64 * 144 + 128 * 8 + 64 * 8 + 128 * 4 + 128 * 4; // 46,592 B
    }
    int kc = 128;
    int kbl = kc / 16;
    size_t A = (size_t)tile_m * (2 * kc + 16);
    size_t B = 128 * (kc + 16);
    size_t As = (size_t)tile_m * kbl;
    size_t Bs = 128 * kbl;
    size_t rows = (size_t)tile_m * 4;
    size_t w = (size_t)tile_m * 4;
    size_t y = (size_t)tile_m * BN_TILE * 4;
    size_t total = A + B + As + Bs + rows + w;
    return total > y ? total : y;
}

size_t smem_stage2(int tile_m, int inter_tp) {
    int kc = (inter_tp == 576) ? 96 : 128;
    int scale_k2 = inter_tp / 32;
    int kbl = kc / 16;
    if (tile_m > 16) {
        size_t sc_all = ((64 * scale_k2 + 64 * kbl + 15) & ~15);
        return (size_t)3 * 64 * (kc + 16) + 64 * (2 * kc + 16) + sc_all + 64 * 4;
    }
    size_t A = (size_t)tile_m * (2 * kc + 16);
    size_t B = 64 * (kc + 16);
    size_t sc = ((tile_m * kbl + 64 * kbl + 15) & ~15);
    size_t rows = (size_t)tile_m * 4;
    return A + B + sc + rows;
}

} // namespace

struct Mxfp4MoeWorkspace::Impl {
    int max_rows = 0;
    int tp_size = 3;
    int inter_tp = MOE_INTER_TP;
    int num_sms = 0;
    cublasHandle_t cublas = nullptr;

    float* d_logits = nullptr;
    int32_t* d_topk_idx = nullptr;
    float* d_topk_w = nullptr;
    int32_t* d_counts = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_cursor = nullptr;
    int32_t* d_sorted_row = nullptr;
    float* d_sorted_w = nullptr;
    TileDesc* d_tile_list = nullptr;
    int32_t* d_total_chunks = nullptr;
    int32_t* d_task_counter = nullptr;

    uint8_t* d_x_fp8 = nullptr;
    uint8_t* d_x_scale = nullptr;
    uint8_t* d_inter_fp8 = nullptr;
    uint8_t* d_inter_scale = nullptr;

    float* d_shared_gate = nullptr;
    float* d_shared_up = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float* d_gate_part = nullptr;
    float* d_up_part = nullptr;
    int decode_max_pairs = 0;

    size_t total_bytes = 0;
};

Mxfp4MoeWorkspace::Mxfp4MoeWorkspace() : impl_(nullptr), bytes_(0) {}

Mxfp4MoeWorkspace::~Mxfp4MoeWorkspace() { shutdown(); }

cudaError_t Mxfp4MoeWorkspace::init(int max_rows, int tp_size) {
    if (impl_) shutdown();
    if (max_rows <= 0 || (tp_size != 3 && tp_size != 4)) return cudaErrorInvalidValue;
    Impl* im = new Impl();
    im->max_rows = max_rows;
    im->tp_size = tp_size;
    im->inter_tp = tp_moe_inter(tp_size);
    const int inter_tp = im->inter_tp;
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    im->num_sms = sms > 0 ? sms : 48;

    size_t max_pairs = (size_t)max_rows * MAX_TOPK_CAP;
    size_t bytes = 0;
    auto alloc = [&](void** p, size_t n) -> cudaError_t {
        cudaError_t e = cudaMalloc(p, n);
        if (e == cudaSuccess) bytes += n;
        return e;
    };
    cudaError_t err = cudaSuccess;
#define MOE_ALLOC(ptr, count, type) do { err = alloc((void**)&(ptr), (size_t)(count) * sizeof(type)); if (err != cudaSuccess) break; } while (0)
    do {
        MOE_ALLOC(im->d_logits, (size_t)max_rows * MAX_EXPERTS_CAP, float);
        MOE_ALLOC(im->d_topk_idx, max_pairs, int32_t);
        MOE_ALLOC(im->d_topk_w, max_pairs, float);
        MOE_ALLOC(im->d_counts, MAX_EXPERTS_CAP, int32_t);
        MOE_ALLOC(im->d_offsets, MAX_EXPERTS_CAP + 1, int32_t);
        MOE_ALLOC(im->d_cursor, MAX_EXPERTS_CAP, int32_t);
        MOE_ALLOC(im->d_sorted_row, max_pairs, int32_t);
        MOE_ALLOC(im->d_sorted_w, max_pairs, float);
        MOE_ALLOC(im->d_tile_list, MAX_CHUNKS_CAP, TileDesc);
        MOE_ALLOC(im->d_total_chunks, 1, int32_t);
        MOE_ALLOC(im->d_task_counter, 2, int32_t);
        MOE_ALLOC(im->d_x_fp8, (size_t)max_rows * HIDDEN_DIM, uint8_t);
        MOE_ALLOC(im->d_x_scale, (size_t)max_rows * (HIDDEN_DIM / 32), uint8_t);
        MOE_ALLOC(im->d_inter_fp8, max_pairs * inter_tp, uint8_t);
        MOE_ALLOC(im->d_inter_scale, max_pairs * (inter_tp / 32), uint8_t);
        MOE_ALLOC(im->d_shared_gate, (size_t)max_rows * 2 * inter_tp, float);
        im->d_shared_up = nullptr;
        MOE_ALLOC(im->d_shared_inter, (size_t)max_rows * inter_tp, __nv_bfloat16);
        im->decode_max_pairs = (max_rows < 32 ? max_rows : 32) * MAX_TOPK_CAP;
        MOE_ALLOC(im->d_gate_part, (size_t)im->decode_max_pairs * inter_tp * 4, float);
        MOE_ALLOC(im->d_up_part, (size_t)im->decode_max_pairs * inter_tp * 4, float);
    } while (false);
#undef MOE_ALLOC

    if (err == cudaSuccess) {
        cudaMemset(im->d_counts, 0, MAX_EXPERTS_CAP * sizeof(int32_t));
        cudaMemset(im->d_task_counter, 0, 2 * sizeof(int32_t));
    }
    if (err == cudaSuccess) {
        cublasStatus_t cst = cublasCreate(&im->cublas);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            err = cudaErrorUnknown;
        } else {
            void* wa = nullptr;
            void* wb = nullptr;
            float* wc = nullptr;
            if (cudaMalloc(&wa, 16 * 32 * sizeof(__nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&wb, 16 * 32 * sizeof(__nv_bfloat16)) == cudaSuccess &&
                cudaMalloc(&wc, 16 * 16 * sizeof(float)) == cudaSuccess) {
                float one = 1.0f, zero = 0.0f;
                cublasGemmEx(im->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             16, 16, 32, &one,
                             wa, CUDA_R_16BF, 32,
                             wb, CUDA_R_16BF, 32,
                             &zero, wc, CUDA_R_32F, 16,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cudaDeviceSynchronize();
            }
            if (wa) cudaFree(wa);
            if (wb) cudaFree(wb);
            if (wc) cudaFree(wc);
        }
    }
    if (err != cudaSuccess) {
        if (im->cublas) cublasDestroy(im->cublas);
        delete im;
        return err;
    }
    cudaFuncSetAttribute(moe_stage1_kernel<64, 1, 768>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage1_kernel<64, 1, 576>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage2_prefill_expert_kernel<768>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(moe_stage2_prefill_expert_kernel<576>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         cudaSharedmemCarveoutMaxShared);
    im->total_bytes = bytes;
    impl_ = im;
    bytes_ = bytes;
    return cudaSuccess;
}

void Mxfp4MoeWorkspace::shutdown() {
    if (!impl_) return;
    Impl* im = impl_;
    if (im->cublas) cublasDestroy(im->cublas);
    cudaFree(im->d_logits);
    cudaFree(im->d_topk_idx);
    cudaFree(im->d_topk_w);
    cudaFree(im->d_counts);
    cudaFree(im->d_offsets);
    cudaFree(im->d_cursor);
    cudaFree(im->d_sorted_row);
    cudaFree(im->d_sorted_w);
    cudaFree(im->d_tile_list);
    cudaFree(im->d_total_chunks);
    cudaFree(im->d_task_counter);
    cudaFree(im->d_x_fp8);
    cudaFree(im->d_x_scale);
    cudaFree(im->d_inter_fp8);
    cudaFree(im->d_inter_scale);
    cudaFree(im->d_shared_gate);
    cudaFree(im->d_shared_up);
    cudaFree(im->d_shared_inter);
    cudaFree(im->d_gate_part);
    cudaFree(im->d_up_part);
    delete im;
    impl_ = nullptr;
    bytes_ = 0;
}

cudaError_t Mxfp4MoeWorkspace::forward_tp3(
    const __nv_bfloat16* x_norm,
    const LayerMoeWeights& moe,
    Fp8GemmWorkspace& fp8_ws,
    float* out_partial_f32,
    int M,
    cudaStream_t s
) {
    if (!impl_) return cudaErrorInvalidValue;
    Impl* im = impl_;
    if (M <= 0) return cudaSuccess;
    if (M > im->max_rows) return cudaErrorInvalidValue;
    int E = moe.num_experts;
    int K = moe.topk;
    if (E <= 0 || E > MAX_EXPERTS_CAP || K <= 0 || K > MAX_TOPK_CAP) return cudaErrorInvalidValue;
    if (moe.routed.inter_dim != im->inter_tp || moe.routed.hidden_dim != HIDDEN_DIM) return cudaErrorInvalidValue;
    int num_pairs = M * K;
    if (num_pairs > im->max_rows * MAX_TOPK_CAP) return cudaErrorInvalidValue;

    int qblocks = (M * (HIDDEN_DIM / 32) + 7) / 8;
    quant_x_kernel<<<qblocks, 256, 0, s>>>(x_norm, im->d_x_fp8, im->d_x_scale, M, HIDDEN_DIM);

    if (M <= 16) {
        int rblocks = (E + 7) / 8;
        router_gemm_small_kernel<<<rblocks, 256, 0, s>>>(
            x_norm, moe.gate_weight, im->d_logits, M, E, HIDDEN_DIM);
    } else {
        float alpha = 1.0f;
        float beta = 0.0f;
        cublasStatus_t st = cublasSetStream(im->cublas, s);
        if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        st = cublasGemmEx(
            im->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            E, M, HIDDEN_DIM,
            &alpha,
            moe.gate_weight, CUDA_R_16BF, HIDDEN_DIM,
            x_norm, CUDA_R_16BF, HIDDEN_DIM,
            &beta,
            im->d_logits, CUDA_R_32F, E,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    }

    int tile_m = (M <= 32) ? 16 : 64;
    if (M <= 16) {
        router_topk_bucket_small_kernel<<<1, 512, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_tile_list, im->d_total_chunks,
            im->d_task_counter, im->d_sorted_row, im->d_sorted_w,
            M, E, K, tile_m);
    } else {
        int tblocks = (M + 3) / 4;
        router_topk_kernel<<<tblocks, 128, 0, s>>>(
            im->d_logits, moe.gate_bias, im->d_topk_idx, im->d_topk_w, im->d_counts, M, E, K);

        bucket_prefix_kernel<<<1, 512, 0, s>>>(
            im->d_counts, im->d_offsets, im->d_cursor, im->d_tile_list, im->d_total_chunks,
            im->d_task_counter, E, tile_m);

        int sblocks = (num_pairs + 255) / 256;
        bucket_scatter_kernel<<<sblocks, 256, 0, s>>>(
            im->d_topk_idx, im->d_topk_w, im->d_cursor, im->d_sorted_row, im->d_sorted_w, num_pairs, K);
    }

    cudaError_t err = fp8_ws.gemm_prequant_f32_out(
        im->d_x_fp8, im->d_x_scale, moe.shared_w13, im->d_shared_gate, M, s);
    if (err != cudaSuccess) return err;
    uint8_t* sh_fp8 = fp8_ws.act_fp8_buf();
    uint8_t* sh_sc  = fp8_ws.act_scale_buf();
    const int inter_tp = im->inter_tp;
    int sh_groups = M * (inter_tp / 32);
    shared_swiglu_quant_fp8_kernel<<<(sh_groups + 7) / 8, 256, 0, s>>>(
        im->d_shared_gate, sh_fp8, sh_sc, M, inter_tp);
    err = fp8_ws.gemm_prequant_f32_out(sh_fp8, sh_sc, moe.shared_w2, out_partial_f32, M, s);
    if (err != cudaSuccess) return err;

    int max_chunks_upper;
    if (tile_m == 16) {
        max_chunks_upper = (E < num_pairs) ? E : num_pairs;
        if (max_chunks_upper < 1) max_chunks_upper = 1;
    } else {
        max_chunks_upper = E + (num_pairs + tile_m - 1) / tile_m + 2;
    }
    if (max_chunks_upper > MAX_CHUNKS_CAP) max_chunks_upper = MAX_CHUNKS_CAP;

    size_t sm1 = smem_stage1(tile_m);
    size_t sm2 = smem_stage2(tile_m, inter_tp);
    int bps1 = (int)(100 * 1024 / (sm1 + 256));
    int bps2 = (int)(100 * 1024 / (sm2 + 256));
    if (bps1 > 4) bps1 = 4;
    if (bps2 > 6) bps2 = 6;
    if (bps1 < 1) bps1 = 1;
    if (bps2 < 1) bps2 = 1;
    int grid_cap1 = im->num_sms * bps1;
    int grid_cap2 = im->num_sms * bps2;
    const int s1_ntiles = inter_tp / BN_TILE;

    auto launch_for_inter = [&](auto tag) -> cudaError_t {
        constexpr int ITP = decltype(tag)::value;
        if (tile_m == 16) {
            int s1_tasks_upper = max_chunks_upper * s1_ntiles * 4;
            int grid1 = s1_tasks_upper < grid_cap1 ? s1_tasks_upper : grid_cap1;
            if (grid1 < 1) grid1 = 1;
            int splitk = 4;
            if (num_pairs > im->decode_max_pairs) return cudaErrorInvalidValue;
            moe_stage1_kernel<16, 4, ITP><<<grid1, 256, sm1, s>>>(
                im->d_x_fp8, im->d_x_scale, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_row, im->d_sorted_w,
                moe.routed.w1_weight, moe.routed.w1_scale,
                moe.routed.w3_weight, moe.routed.w3_scale,
                im->d_inter_fp8, im->d_inter_scale,
                im->d_gate_part, im->d_up_part, num_pairs, im->d_task_counter);
            int sq_blocks = (num_pairs * (ITP / 32) + 7) / 8;
            stage1_swiglu_quant_kernel<ITP><<<sq_blocks, 256, 0, s>>>(
                im->d_gate_part, im->d_up_part, im->d_sorted_w,
                im->d_inter_fp8, im->d_inter_scale, num_pairs, splitk);

            int s2_tasks_upper = max_chunks_upper * S2_N_TILES;
            int grid2 = s2_tasks_upper < grid_cap2 ? s2_tasks_upper : grid_cap2;
            if (grid2 < 1) grid2 = 1;
            moe_stage2_kernel<16, ITP><<<grid2, 256, sm2, s>>>(
                im->d_inter_fp8, im->d_inter_scale, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_row, moe.routed.w2_weight, moe.routed.w2_scale,
                out_partial_f32, im->d_task_counter + 1);
        } else {
            int s1_tasks_upper = max_chunks_upper * s1_ntiles;
            int grid1 = s1_tasks_upper < grid_cap1 ? s1_tasks_upper : grid_cap1;
            if (grid1 < 1) grid1 = 1;
            moe_stage1_kernel<64, 1, ITP><<<grid1, 256, sm1, s>>>(
                im->d_x_fp8, im->d_x_scale, im->d_tile_list, im->d_total_chunks,
                im->d_sorted_row, im->d_sorted_w,
                moe.routed.w1_weight, moe.routed.w1_scale,
                moe.routed.w3_weight, moe.routed.w3_scale,
                im->d_inter_fp8, im->d_inter_scale,
                nullptr, nullptr, num_pairs, im->d_task_counter);

            int s2_tasks_upper = E * S2_N_TILES;
            int grid2 = s2_tasks_upper < grid_cap2 ? s2_tasks_upper : grid_cap2;
            if (grid2 < 1) grid2 = 1;
            moe_stage2_prefill_expert_kernel<ITP><<<grid2, 256, sm2, s>>>(
                im->d_inter_fp8, im->d_inter_scale, im->d_offsets,
                im->d_sorted_row, moe.routed.w2_weight, moe.routed.w2_scale,
                out_partial_f32, E, im->d_task_counter + 1);
        }
        return cudaGetLastError();
    };

    if (inter_tp == 576) {
        return launch_for_inter(std::integral_constant<int, 576>{});
    }
    return launch_for_inter(std::integral_constant<int, 768>{});
}

} // namespace aldrise_dsv41
