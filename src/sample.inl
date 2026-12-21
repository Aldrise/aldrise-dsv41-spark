// Only exact BF16 target scores enter this path. Never apply a greedy
// certificate to noisy logits. Exchange the winning double without rounding.
namespace coupled {
struct Pick {double score; int id;};
__device__ __forceinline__ Pick better(Pick a, Pick b) {
    return b.score>a.score || (b.score==a.score && b.id<a.id) ? b : a;
}
__device__ inline Pick reduce(Pick q) {
    __shared__ Pick s[8];
    for(int p=16;p;p/=2)
        q=better(q,{__shfl_down_sync(0xffffffff,q.score,p),__shfl_down_sync(0xffffffff,q.id,p)});
    if(threadIdx.x%32==0) s[threadIdx.x/32]=q;
    __syncthreads();
    if(!threadIdx.x) for(int i=1;i<8;i++)q=better(q,s[i]);
    return q;
}
constexpr int panels=96;
__global__ void gumbel(const DeviceStepState* step,const float* logits,Pick* chunks,
                       int stride,int valid,int start) {
    const int m=blockIdx.y;
    Pick q{-INFINITY,0x7fffffff};
    const unsigned pos=step->positions[m]+1;
    for(int v=blockIdx.x*256+threadIdx.x;v<valid;v+=256*panels) {
        const double z=double(logits[(size_t)m*stride+v])+double(step->temperature)*noise(step->seed,pos,start+v);
        q=better(q,{z,start+v});
    }
    q=reduce(q);
    if(threadIdx.x==0) chunks[m*panels+blockIdx.x]=q;
}
__global__ void gumbel_batch(const DeviceStepState* batch_steps,
                             const int32_t* row_slot,
                             const int32_t* row_local,
                             const float* logits,Pick* chunks,
                             int stride,int valid,int start) {
    const int m=blockIdx.y;
    const int bank=row_slot[m];
    const int loc=row_local[m];
    const DeviceStepState* st=batch_steps+bank;
    const double temp=double(st->temperature);
    const uint64_t seed=st->seed;
    const unsigned pos=unsigned(st->positions[loc])+1u;
    Pick q{-INFINITY,0x7fffffff};
    for(int v=blockIdx.x*256+threadIdx.x;v<valid;v+=256*panels) {
        double z=double(logits[(size_t)m*stride+v]);
        if(temp>0.0) z+=temp*noise(seed,pos,unsigned(start+v));
        q=better(q,{z,start+v});
    }
    q=reduce(q);
    if(threadIdx.x==0) chunks[m*panels+blockIdx.x]=q;
}
// Five exact integer-valued floats per rank. Other ranks contribute zero.
__global__ void wire(const Pick* chunks,float* buffer,int rank,int tp) {
    const int row=blockIdx.x, t=threadIdx.x;
    Pick q{-INFINITY,0x7fffffff};
    if(t<panels)q=chunks[row*panels+t];
    q=reduce(q);
    if(t==0){
        float* b=buffer+row*5*tp;
        for(int i=0;i<5*tp;i++)b[i]=0;
        auto bits=uint64_t(__double_as_longlong(q.score));
        for(int i=0;i<4;i++)b[5*rank+i]=float((bits>>(i*16))&65535);
        b[5*rank+4]=float(q.id);
    }
}
__global__ void finish(const float* buffer,int tp,Top1Pair* out) {
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    Pick q{-INFINITY,0x7fffffff};
    for(int r=0;r<tp;r++){
        const float* b=buffer+5*(row*tp+r);
        uint64_t bits=0;
        for(int i=0;i<4;i++)bits|=uint64_t(b[i])<<(16*i);
        q=better(q,{__longlong_as_double((long long)bits),int(b[4])});
    }
    out[row]={float(q.score),q.id};
}

// ============================================================================
// Wave 63: Exact TP4 Top-K / Top-P Coupled Gumbel-Max Sampling Kernels
// Zero impact on unrestricted T>0 (top_p==1.0 && top_k==0).
// ============================================================================
constexpr int kTop64K = 64;
constexpr int kTop64Stride = 132; // [max_r, sum_exp_r, 64*(val, id), 2 pad] (4-float aligned!)

__device__ __forceinline__ bool fpair_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// One CTA (256 threads) per row. Computes local max_r, min_r, sum_exp_r(inv_T),
// and 100% exact local Top-64 (val, global_id) sorted descending via 512-wide bitonic compaction.
__global__ __launch_bounds__(256)
void k_top64_stats(const float* __restrict__ logits, int stride, int valid, int start,
                   const float* __restrict__ row_inv_t, int rank, int tp,
                   float* __restrict__ out_buf) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* x = logits + (size_t)row * stride;
    const float inv_t = row_inv_t[row];

    // 1) Exact local max_r and min_r
    float lmax = -INFINITY, lmin = INFINITY;
    for (int v = tid; v < valid; v += 256) {
        const float val = x[v];
        if (val > lmax) lmax = val;
        if (val < lmin) lmin = val;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
    }
    __shared__ float smx[8], smn[8];
    if (lane == 0) { smx[wid] = lmax; smn[wid] = lmin; }
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? smx[lane] : -INFINITY;
        float mn = (lane < 8) ? smn[lane] : INFINITY;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        }
        if (lane == 0) { smx[0] = mx; smn[0] = mn; }
    }
    __syncthreads();
    const float row_max = smx[0];
    const float row_min = smn[0];

    // 2) Exact local sum_exp = sum exp((L - row_max) * inv_t)
    float lsum = 0.f;
    if (inv_t > 0.f && isfinite(row_max)) {
        for (int v = tid; v < valid; v += 256) {
            lsum += expf((x[v] - row_max) * inv_t);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        if (lane == 0) smx[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smx[lane] : 0.f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) smx[0] = s;
        }
    } else {
        if (tid == 0) smx[0] = 1.f;
    }
    __syncthreads();
    const float row_sum_exp = smx[0];

    // 3) 100% exact single-pass Top-64 with 512-element bitonic compaction
    __shared__ float s_val[512];
    __shared__ int   s_id[512];
    __shared__ int   s_cnt;
    __shared__ float s_cut_v;
    __shared__ int   s_cut_i;

    s_val[tid] = -INFINITY;
    s_id[tid]  = 0x7fffffff;
    s_val[tid + 256] = -INFINITY;
    s_id[tid + 256]  = 0x7fffffff;
    if (tid == 0) { s_cnt = kTop64K; s_cut_v = -INFINITY; s_cut_i = 0x7fffffff; }
    __syncthreads();

    auto bitonic_compact_512 = [&]() {
        // Fill unused tail [s_cnt..511] with -INFINITY
        const int cur_n = min(s_cnt, 512);
        if (tid >= cur_n) { s_val[tid] = -INFINITY; s_id[tid] = 0x7fffffff; }
        if (tid + 256 >= cur_n) { s_val[tid + 256] = -INFINITY; s_id[tid + 256] = 0x7fffffff; }
        __syncthreads();
        // Standard 512-element bitonic sort descending by fpair_better
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = tid + pass * 256;
                    const int ixj = i ^ j;
                    if (ixj > i) {
                        const bool asc = ((i & k) != 0); // false => descending for [0..511] at k=512
                        const float vi = s_val[i], vj = s_val[ixj];
                        const int   ii = s_id[i],  ij = s_id[ixj];
                        const bool swap_it = asc ? fpair_better(vi, ii, vj, ij)
                                                 : fpair_better(vj, ij, vi, ii);
                        if (swap_it) {
                            s_val[i] = vj; s_id[i] = ij;
                            s_val[ixj] = vi; s_id[ixj] = ii;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            s_cnt = kTop64K;
            s_cut_v = s_val[kTop64K - 1];
            s_cut_i = s_id[kTop64K - 1];
        }
        __syncthreads();
    };

    for (int base = 0; base < valid; base += 256) {
        const int v = base + tid;
        if (v < valid) {
            const float val = x[v];
            const int gid = start + v;
            if (fpair_better(val, gid, s_cut_v, s_cut_i)) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < 512) {
                    s_val[slot] = val;
                    s_id[slot]  = gid;
                }
            }
        }
        __syncthreads();
        if (s_cnt >= 256) bitonic_compact_512();
    }
    if (s_cnt > kTop64K) bitonic_compact_512();

    // Zero all rank slices for this row, then publish this rank's slice
    float* row_base = out_buf + (size_t)row * tp * kTop64Stride;
    const int tot_f = tp * kTop64Stride;
    for (int i = tid; i < tot_f; i += 256) row_base[i] = 0.f;
    __syncthreads();
    float* my = row_base + (size_t)rank * kTop64Stride;
    if (tid == 0) {
        my[0] = isfinite(row_max) ? row_max : -1e30f;
        my[1] = row_sum_exp;
        my[130] = isfinite(row_min) ? row_min : -1e30f;
        my[131] = 0.f;
    }
    if (tid < kTop64K) {
        my[2 + 2 * tid]     = isfinite(s_val[tid]) ? s_val[tid] : -1e30f;
        my[2 + 2 * tid + 1] = (s_id[tid] < 0x7fffffff) ? float(s_id[tid]) : -1.f;
    }
}

// Fallback kernel for rare ultra-flat rows where global Top-256 did not reach top_p or top_k > 64.
// Writes [cnt_gt, mass_gt, cnt_eq, mass_eq] per fallback row into out_buf (zero-padded for allreduce).
__global__ __launch_bounds__(256)
void k_count_mass_above_tau(const float* __restrict__ logits, int stride, int valid,
                            const int* __restrict__ fb_rows, const float* __restrict__ fb_max_l,
                            const float* __restrict__ fb_inv_t, const float* __restrict__ fb_tau,
                            float* __restrict__ out_buf) {
    const int fi = blockIdx.x;
    const int row = fb_rows[fi];
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const float* x = logits + (size_t)row * stride;
    const float max_l = fb_max_l[fi];
    const float inv_t = fb_inv_t[fi];
    const float tau   = fb_tau[fi];

    float c_gt = 0.f, m_gt = 0.f, c_eq = 0.f, m_eq = 0.f;
    for (int v = tid; v < valid; v += 256) {
        const float val = x[v];
        if (val > tau) {
            c_gt += 1.f;
            m_gt += expf((val - max_l) * inv_t);
        } else if (val == tau) {
            c_eq += 1.f;
            m_eq += expf((val - max_l) * inv_t);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        c_gt += __shfl_xor_sync(0xffffffffu, c_gt, o);
        m_gt += __shfl_xor_sync(0xffffffffu, m_gt, o);
        c_eq += __shfl_xor_sync(0xffffffffu, c_eq, o);
        m_eq += __shfl_xor_sync(0xffffffffu, m_eq, o);
    }
    __shared__ float s4[8][4];
    if (lane == 0) { s4[wid][0] = c_gt; s4[wid][1] = m_gt; s4[wid][2] = c_eq; s4[wid][3] = m_eq; }
    __syncthreads();
    if (wid == 0 && lane < 4) {
        float acc = 0.f;
        for (int w = 0; w < 8; ++w) acc += s4[w][lane];
        out_buf[fi * 4 + lane] = acc;
    }
}

// Masked exact FP64 Coupled Gumbel-Max over L_v >= fb_tau[fi] for rare fallback rows.
__global__ void k_gumbel_masked(const float* __restrict__ logits, int stride, int valid, int start,
                                const int* __restrict__ fb_rows, const uint64_t* __restrict__ fb_seeds,
                                const unsigned* __restrict__ fb_pos, const float* __restrict__ fb_temps,
                                const float* __restrict__ fb_tau, Pick* __restrict__ chunks) {
    const int fi = blockIdx.y;
    const int row = fb_rows[fi];
    const double temp = double(fb_temps[fi]);
    const uint64_t seed = fb_seeds[fi];
    const unsigned pos = fb_pos[fi];
    const float tau = fb_tau[fi];
    Pick q{-INFINITY, 0x7fffffff};
    for (int v = blockIdx.x * 256 + threadIdx.x; v < valid; v += 256 * panels) {
        const float lv = logits[(size_t)row * stride + v];
        if (lv >= tau) {
            double z = double(lv);
            if (temp > 0.0) z += temp * noise(seed, pos, unsigned(start + v));
            q = better(q, {z, start + v});
        }
    }
    q = reduce(q);
    if (threadIdx.x == 0) chunks[fi * panels + blockIdx.x] = q;
}
}
