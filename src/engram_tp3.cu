#include "dsv41_aldrise.cuh"

#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <errno.h>
#include <fcntl.h>
#include <future>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <linux/io_uring.h>
#include <thread>
#include <unistd.h>

namespace aldrise_dsv41 {
namespace {

static constexpr uint64_t kEngramMagic = 0x31344E4531565344ULL;
static constexpr int kEngramHeaderBytes = 4096;
static constexpr int kEngramRowBytes = 264;
static constexpr int kEngramEntryBytes = 272;
static constexpr int kPreadThreads = 16;

__host__ __device__ __forceinline__ uint64_t engram_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float engram_e4m3_to_float(uint8_t v) {
    uint32_t s = (v >> 7) & 1u;
    uint32_t e = (v >> 3) & 0xFu;
    uint32_t m = v & 7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float f = float(m) * 0.001953125f;
        return s ? -f : f;
    }
    if (e == 15u && m == 7u) {
        return __uint_as_float(0x7fc00000u | (s << 31));
    }
    uint32_t bits = ((e + 120u) << 23) | (m << 20) | (s << 31);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int engram_probe_tag(const uint64_t* tags, uint32_t mask, uint64_t tag) {
    uint32_t idx = uint32_t(engram_splitmix64(tag)) & mask;
    for (uint32_t i = 0; i <= mask; ++i) {
        uint64_t t = tags[idx];
        if (t == 0ULL) return -1;
        if (t == tag) return int(idx);
        idx = (idx + 1u) & mask;
    }
    return -1;
}

struct EngramHashConsts {
    int64_t mult[2][4];
    uint32_t primes[2][24];
    uint32_t offsets[2][24];
    int32_t pad_id;
};

__global__ void engram_apply_patch_kernel(const EngramStagingPatch* patch,
                                          uint64_t* tags, uint8_t* fp8, uint8_t* scales) {
    uint32_t i = blockIdx.x;
    if (i >= patch->count) return;
    uint32_t slot = patch->slot_idx[i];
    if (threadIdx.x == 0) tags[slot] = patch->row_tag[i];
    const uint8_t* src = patch->fp8_data[i];
    uint8_t* dst = fp8 + (size_t)slot * 256u;
    for (uint32_t k = threadIdx.x; k < 256u; k += blockDim.x) dst[k] = src[k];
    if (threadIdx.x < 8u) scales[(size_t)slot * 8u + threadIdx.x] = patch->scales[i][threadIdx.x];
}

__global__ void engram_lookup_dequant_kernel(const uint32_t* hash_ids,
                                             const uint64_t* tags,
                                             const uint8_t* fp8,
                                             const uint8_t* scales,
                                             uint32_t cap_mask,
                                             uint32_t lo, uint32_t hi,
                                             int M,
                                             __nv_bfloat16* out) {
    int col_global = blockIdx.x;
    if (col_global >= M * ENGRAM_HASH_COLS) return;
    int m = col_global / ENGRAM_HASH_COLS;
    int c = col_global - m * ENGRAM_HASH_COLS;
    uint32_t row = hash_ids[col_global];
    __nv_bfloat16* dst = out + (size_t)m * ENGRAM_FLAT_DIM + (size_t)c * ENGRAM_HEAD_DIM;
    int slot = -1;
    if (row >= lo && row < hi) {
        uint64_t tag = uint64_t(row) + 1ULL;
        slot = engram_probe_tag(tags, cap_mask, tag);
    }
    if (slot < 0) {
        for (int j = threadIdx.x; j < ENGRAM_HEAD_DIM; j += blockDim.x) {
            dst[j] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const uint8_t* w = fp8 + (size_t)slot * 256u;
    const uint8_t* sc = scales + (size_t)slot * 8u;
    for (int j = threadIdx.x; j < ENGRAM_HEAD_DIM; j += blockDim.x) {
        uint8_t sb = sc[j >> 5];
        float v = engram_e4m3_to_float(w[j]) * ue8m0_to_float(sb);
        dst[j] = __float2bfloat16_rn(v);
    }
}

__global__ void engram_hash_kernel(const DeviceStepState* step,
                                   const int32_t* comp_hist,
                                   const int32_t* tokmap,
                                   const EngramHashConsts* hc,
                                   int slot,
                                   int M_graph,
                                   uint32_t* out) {
    int r = blockIdx.x;
    if (r >= M_graph) return;
    int col = threadIdx.x;
    if (col >= ENGRAM_HASH_COLS) return;
    int32_t pos = step->positions[r];
    int32_t start_pos = step->start_pos;
    int32_t t[4];
    bool blocked = false;
    for (int shift = 0; shift < 4; ++shift) {
        int32_t p = pos - shift;
        int32_t c = -1;
        if (p >= 0) {
            if (p < start_pos) {
                c = comp_hist[p];
            } else {
                int a = r;
                while (a >= 0 && step->positions[a] != p) a = step->parent[a];
                if (a >= 0) {
                    int32_t tok = step->tokens[a];
                    if (tok >= 0 && tok < VOCAB_SIZE) c = tokmap[tok];
                }
            }
        }
        blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
        t[shift] = blocked ? hc->pad_id : c;
    }
    int ng = col >> 3;
    int64_t prod0 = int64_t(t[0]) * hc->mult[slot][0];
    uint64_t rolling = uint64_t(prod0);
    for (int i = 1; i <= ng + 1; ++i) {
        int64_t pr = int64_t(t[i]) * hc->mult[slot][i];
        rolling ^= uint64_t(pr);
    }
    uint32_t prime = hc->primes[slot][col];
    uint32_t val = uint32_t(rolling % uint64_t(prime)) + hc->offsets[slot][col];
    out[r * ENGRAM_HASH_COLS + col] = val;
}

__device__ __forceinline__ float engram_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void engram_gate_kernel(__nv_bfloat16* h,
                                   const __nv_bfloat16* wkv_out,
                                   const __nv_bfloat16* q_weight,
                                   const __nv_bfloat16* k_weight,
                                   int M) {
    int row_copy = blockIdx.x;
    int m = row_copy >> 2;
    if (m >= M) return;
    int c = row_copy & 3;
    __nv_bfloat16* hrow = h + ((size_t)m * 4u + (size_t)c) * HIDDEN_DIM;
    const __nv_bfloat16* krow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* vrow = wkv_out + (size_t)m * ENGRAM_WKV_OUT + (size_t)4u * HIDDEN_DIM;
    const __nv_bfloat16* qrow = q_weight + (size_t)c * HIDDEN_DIM;
    const __nv_bfloat16* krow_w = k_weight + (size_t)c * HIDDEN_DIM;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        float hf = __bfloat162float(hrow[d]);
        float kf = __bfloat162float(krow[d]);
        float w = __bfloat162float(qrow[d]) * __bfloat162float(krow_w[d]);
        h2 += hf * hf;
        k2 += kf * kf;
        dot += hf * w * kf;
    }
    __shared__ float sh[3][8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    h2 = engram_warp_sum(h2);
    k2 = engram_warp_sum(k2);
    dot = engram_warp_sum(dot);
    if (lane == 0) {
        sh[0][warp] = h2;
        sh[1][warp] = k2;
        sh[2][warp] = dot;
    }
    __syncthreads();
    if (warp == 0) {
        float v0 = (lane < 8) ? sh[0][lane] : 0.0f;
        float v1 = (lane < 8) ? sh[1][lane] : 0.0f;
        float v2 = (lane < 8) ? sh[2][lane] : 0.0f;
        v0 = engram_warp_sum(v0);
        v1 = engram_warp_sum(v1);
        v2 = engram_warp_sum(v2);
        if (lane == 0) {
            const float inv_dim = 1.0f / 5120.0f;
            const float inv_sqrt_dim = 0.01397542486240752f;
            float rstd = rsqrtf(v0 * inv_dim + 1e-20f) * rsqrtf(v1 * inv_dim + 1e-20f);
            float dval = v2 * rstd * inv_sqrt_dim;
            float s = copysignf(sqrtf(fmaxf(fabsf(dval), 1e-6f)), dval);
            sh[0][0] = 1.0f / (1.0f + expf(-s));
        }
    }
    __syncthreads();
    float gate = sh[0][0];
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        float hf = __bfloat162float(hrow[d]);
        float vf = __bfloat162float(vrow[d]);
        hrow[d] = __float2bfloat16_rn(hf + gate * vf);
    }
}

struct ColdRow {
    uint64_t tag;
    uint8_t data[kEngramRowBytes];
};

__global__ void engram_apply_bulk_patch_kernel(const ColdRow* __restrict__ rows,
                                               const uint32_t* __restrict__ slot_idx,
                                               uint32_t count,
                                               uint64_t* __restrict__ tags,
                                               uint8_t* __restrict__ fp8,
                                               uint8_t* __restrict__ scales) {
    const uint32_t i = blockIdx.x;
    if (i >= count) return;
    const uint32_t slot = slot_idx[i];
    const uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        reinterpret_cast<uint64_t*>(fp8 + (size_t)slot * 256u)[tid] =
            reinterpret_cast<const uint64_t*>(rows[i].data)[tid];
    }
    if (tid == 0u) {
        tags[slot] = rows[i].tag;
        *reinterpret_cast<uint64_t*>(scales + (size_t)slot * 8u) =
            *reinterpret_cast<const uint64_t*>(rows[i].data + 256u);
    }
}

class IoRing {
public:
    IoRing() = default;
    ~IoRing() { destroy(); }
    IoRing(const IoRing&) = delete;
    IoRing& operator=(const IoRing&) = delete;

    bool init(unsigned entries) {
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        fd_ = int(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd_ < 0) return false;
        qd_ = p.sq_entries;
        size_t sqsz = p.sq_off.array + size_t(p.sq_entries) * sizeof(unsigned);
        size_t cqsz = p.cq_off.cqes + size_t(p.cq_entries) * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cqsz > sqsz) sqsz = cqsz;
            cqsz = sqsz;
        }
        sqptr_ = ::mmap(nullptr, sqsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
        if (sqptr_ == MAP_FAILED) { sqptr_ = nullptr; destroy(); return false; }
        sqsz_ = sqsz;
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cqptr_ = sqptr_;
        } else {
            cqptr_ = ::mmap(nullptr, cqsz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
            if (cqptr_ == MAP_FAILED) { cqptr_ = nullptr; destroy(); return false; }
            cqsz_ = cqsz;
        }
        size_t sqesz = size_t(p.sq_entries) * sizeof(struct io_uring_sqe);
        void* sp = ::mmap(nullptr, sqesz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES);
        if (sp == MAP_FAILED) { destroy(); return false; }
        sqes_ = reinterpret_cast<struct io_uring_sqe*>(sp);
        sqes_sz_ = sqesz;
        char* sqb = reinterpret_cast<char*>(sqptr_);
        char* cqb = reinterpret_cast<char*>(cqptr_);
        sq_head_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.head);
        sq_tail_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.tail);
        sq_mask_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<unsigned*>(sqb + p.sq_off.array);
        cq_head_ = reinterpret_cast<unsigned*>(cqb + p.cq_off.head);
        cq_tail_ = reinterpret_cast<unsigned*>(cqb + p.cq_off.tail);
        cq_mask_ = reinterpret_cast<unsigned*>(cqb + p.cq_off.ring_mask);
        cqes_ = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);
        return true;
    }

    void destroy() {
        if (sqes_) { ::munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cqptr_ && cqptr_ != sqptr_) ::munmap(cqptr_, cqsz_);
        cqptr_ = nullptr;
        if (sqptr_) { ::munmap(sqptr_, sqsz_); sqptr_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    unsigned qd() const { return qd_; }

    bool read_batch(int fd, const uint64_t* tags, uint64_t lo, ColdRow* out,
                    size_t base, size_t cnt) {
        unsigned tail = *sq_tail_;
        for (size_t j = 0; j < cnt; ++j) {
            size_t i = base + j;
            unsigned slot = (tail + unsigned(j)) & (*sq_mask_);
            struct io_uring_sqe* sqe = &sqes_[slot];
            std::memset(sqe, 0, sizeof(*sqe));
            uint64_t row = tags[i] - 1ULL;
            off_t off = off_t(kEngramHeaderBytes + (row - lo) * uint64_t(kEngramRowBytes));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = fd;
            sqe->off = off;
            sqe->addr = uint64_t(out[i].data);
            sqe->len = kEngramRowBytes;
            sqe->user_data = i;
            sq_array_[slot] = slot;
            out[i].tag = tags[i];
        }
        __atomic_store_n(sq_tail_, tail + unsigned(cnt), __ATOMIC_RELEASE);
        unsigned submitted = 0;
        while (submitted < unsigned(cnt)) {
            int rc = int(::syscall(__NR_io_uring_enter, fd_, unsigned(cnt) - submitted, 0u, 0u, nullptr, 0));
            if (rc < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            submitted += unsigned(rc);
        }
        size_t got = 0;
        while (got < cnt) {
            unsigned head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
            unsigned ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (head == ctail) {
                int rc = int(::syscall(__NR_io_uring_enter, fd_, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0));
                if (rc < 0 && errno != EINTR) return false;
                continue;
            }
            while (head != ctail && got < cnt) {
                struct io_uring_cqe cqe = cqes_[head & (*cq_mask_)];
                if (cqe.res != kEngramRowBytes) return false;
                head++;
                got++;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        return true;
    }

private:
    int fd_ = -1;
    unsigned qd_ = 0;
    void* sqptr_ = nullptr;
    void* cqptr_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqsz_ = 0;
    size_t cqsz_ = 0;
    size_t sqes_sz_ = 0;
    unsigned* sq_head_ = nullptr;
    unsigned* sq_tail_ = nullptr;
    unsigned* sq_mask_ = nullptr;
    unsigned* sq_array_ = nullptr;
    unsigned* cq_head_ = nullptr;
    unsigned* cq_tail_ = nullptr;
    unsigned* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};

class PreadPool {
public:
    struct Job {
        int fd;
        const uint64_t* tags;
        uint64_t lo;
        ColdRow* out;
        size_t n;
        std::atomic<size_t> next;
        std::atomic<int> fail;
    };

    void start() {
        rings_.clear();
        rings_.resize(kPreadThreads);
        for (int i = 0; i < kPreadThreads; ++i) {
            rings_[i] = std::unique_ptr<IoRing>(new IoRing());
            if (!rings_[i]->init(1024u)) rings_[i].reset();
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = false;
            job_ = nullptr;
            job_epoch_ = 0;
            finished_ = 0;
            workers_.reserve(kPreadThreads);
            for (int i = 0; i < kPreadThreads; ++i) {
                workers_.emplace_back([this, i]() { worker_loop(size_t(i)); });
            }
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (workers_.empty()) { rings_.clear(); return; }
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& t : workers_) t.join();
        workers_.clear();
        rings_.clear();
    }

    bool run(int fd, const uint64_t* tags, uint64_t lo, ColdRow* out, size_t n) {
        if (n == 0) return true;
        Job j;
        j.fd = fd;
        j.tags = tags;
        j.lo = lo;
        j.out = out;
        j.n = n;
        j.next.store(0, std::memory_order_relaxed);
        j.fail.store(0, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lk(mtx_);
        job_ = &j;
        job_epoch_++;
        cv_start_.notify_all();
        cv_done_.wait(lk, [this]() { return job_ == nullptr; });
        return j.fail.load(std::memory_order_relaxed) == 0;
    }

private:
    void process_pread(Job* j) {
        for (;;) {
            size_t i = j->next.fetch_add(1, std::memory_order_relaxed);
            if (i >= j->n) break;
            uint64_t row = j->tags[i] - 1ULL;
            off_t off = off_t(kEngramHeaderBytes + (row - j->lo) * uint64_t(kEngramRowBytes));
            uint8_t* dst = j->out[i].data;
            size_t got = 0;
            while (got < kEngramRowBytes) {
                ssize_t r = ::pread(j->fd, dst + got, size_t(kEngramRowBytes) - got, off + off_t(got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (r == 0) break;
                got += size_t(r);
            }
            j->out[i].tag = j->tags[i];
            if (got != kEngramRowBytes) {
                j->fail.store(1, std::memory_order_relaxed);
                break;
            }
        }
    }

    void process_uring(Job* j, IoRing* ring) {
        size_t batch = size_t(ring->qd());
        if (batch == 0) { process_pread(j); return; }
        for (;;) {
            if (j->fail.load(std::memory_order_relaxed)) break;
            size_t base = j->next.fetch_add(batch, std::memory_order_relaxed);
            if (base >= j->n) break;
            size_t cnt = std::min(batch, j->n - base);
            if (!ring->read_batch(j->fd, j->tags, j->lo, j->out, base, cnt)) {
                j->fail.store(1, std::memory_order_relaxed);
                break;
            }
        }
    }

    void worker_loop(size_t index) {
        std::unique_lock<std::mutex> lk(mtx_);
        uint64_t seen = 0;
        for (;;) {
            cv_start_.wait(lk, [this, seen]() { return stop_ || (job_ != nullptr && job_epoch_ != seen); });
            if (stop_) break;
            seen = job_epoch_;
            Job* j = job_;
            IoRing* ring = (index < rings_.size()) ? rings_[index].get() : nullptr;
            lk.unlock();
            if (ring) process_uring(j, ring);
            else process_pread(j);
            lk.lock();
            finished_++;
            if (finished_ == int(workers_.size())) {
                finished_ = 0;
                job_ = nullptr;
                cv_done_.notify_one();
            }
        }
    }

    std::vector<std::unique_ptr<IoRing>> rings_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    Job* job_ = nullptr;
    uint64_t job_epoch_ = 0;
    int finished_ = 0;
    bool stop_ = false;
};

} // namespace

struct EngramTp3Runtime::Impl {
    struct SlotFile {
        int fd = -1;
        uint64_t file_lo = 0;
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t rows = 0;
        uint64_t size = 0;
        int layer = 0;
    };

    int rank = 0;
    int tp_size = 3;
    bool initialized = false;
    int max_seq_len = 0;
    int hist_cap = 0;
    int max_rows = MAX_PREFILL_CHUNK;
    int cap = 1;
    uint32_t cap_mask = 0;
    int32_t pad_comp_id = ENGRAM_PAD_TOKEN;
    std::vector<int32_t> tokmap;
    std::vector<int32_t> comp_hist;
    SlotFile files[2];
    uint32_t offsets[2][24];

    std::vector<uint64_t> shadow_tags[2];
    // Entries the current batch has looked up or inserted. When the table is full, an insert may
    // only replace an entry that is not marked, so it never evicts a row the same batch still reads.
    std::vector<uint32_t> shadow_pin[2];
    uint32_t shadow_epoch[2] = {0u, 0u};

    uint64_t* d_tags[2] = {nullptr, nullptr};
    uint8_t* d_fp8[2] = {nullptr, nullptr};
    uint8_t* d_scales[2] = {nullptr, nullptr};
    EngramStagingPatch* d_patch_buf[2] = {nullptr, nullptr};
    EngramStagingPatch* h_patch_buf[2] = {nullptr, nullptr};
    cudaEvent_t patch_ev[2] = {nullptr, nullptr};
    bool patch_pending[2] = {false, false};

    __nv_bfloat16* d_embed_local = nullptr;
    __nv_bfloat16* d_embed_global = nullptr;
    __nv_bfloat16* d_wkv_out = nullptr;
    uint32_t* d_hash_ids = nullptr;
    uint32_t* h_hash_pinned = nullptr;
    uint32_t* h_hash_slot[2] = {nullptr, nullptr};
    uint32_t* d_hash_slot[2] = {nullptr, nullptr};
    ColdRow*  h_bulk_rows[2] = {nullptr, nullptr};
    ColdRow*  d_bulk_rows[2] = {nullptr, nullptr};
    uint32_t* h_bulk_slots[2] = {nullptr, nullptr};
    uint32_t* d_bulk_slots[2] = {nullptr, nullptr};
    cudaEvent_t bulk_ev[2] = {nullptr, nullptr};
    bool bulk_pending[2] = {false, false};
    std::vector<uint64_t> slot_miss_vec[2];
    std::future<bool> slot_future[2];
    int slot_prefetched_start[2] = {-1, -1};
    int slot_prefetched_M[2] = {-1, -1};
    size_t slot_prefetched_n[2] = {0, 0};
    cudaEvent_t hash_ev = nullptr;
    bool hash_pending = false;
    int32_t* d_comp_hist = nullptr;
    int32_t* h_comp_pinned = nullptr;
    int32_t* d_tokmap = nullptr;
    EngramHashConsts* d_hash_const = nullptr;

    std::vector<uint64_t> scratch_miss;
    std::vector<ColdRow> cold_rows;
    PreadPool pool;
    size_t bytes = 0;

    ~Impl() { shutdown(); }

    void wait_slot_prefetch(int s) {
        if (slot_future[s].valid()) {
            slot_future[s].wait();
            slot_future[s] = std::future<bool>();
        }
        slot_prefetched_start[s] = -1;
        slot_prefetched_M[s] = -1;
        slot_prefetched_n[s] = 0;
    }

    void wait_all_prefetch() {
        wait_slot_prefetch(0);
        wait_slot_prefetch(1);
    }

    void free_events() {
        if (hash_ev) { cudaEventDestroy(hash_ev); hash_ev = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (patch_ev[s]) { cudaEventDestroy(patch_ev[s]); patch_ev[s] = nullptr; }
            if (bulk_ev[s]) { cudaEventDestroy(bulk_ev[s]); bulk_ev[s] = nullptr; }
        }
        hash_pending = false;
        patch_pending[0] = patch_pending[1] = false;
        bulk_pending[0] = bulk_pending[1] = false;
    }

    void shutdown() {
        wait_all_prefetch();
        pool.stop();
        pool_started = false;
        cudaDeviceSynchronize();
        free_events();
        for (int s = 0; s < 2; ++s) {
            if (h_patch_buf[s]) { cudaFreeHost(h_patch_buf[s]); h_patch_buf[s] = nullptr; }
            if (d_patch_buf[s]) { cudaFree(d_patch_buf[s]); d_patch_buf[s] = nullptr; }
            if (h_hash_slot[s]) { cudaFreeHost(h_hash_slot[s]); h_hash_slot[s] = nullptr; d_hash_slot[s] = nullptr; }
            if (h_bulk_rows[s]) { cudaFreeHost(h_bulk_rows[s]); h_bulk_rows[s] = nullptr; d_bulk_rows[s] = nullptr; }
            if (h_bulk_slots[s]) { cudaFreeHost(h_bulk_slots[s]); h_bulk_slots[s] = nullptr; d_bulk_slots[s] = nullptr; }
            if (d_tags[s]) { cudaFree(d_tags[s]); d_tags[s] = nullptr; }
            if (d_fp8[s]) { cudaFree(d_fp8[s]); d_fp8[s] = nullptr; }
            if (d_scales[s]) { cudaFree(d_scales[s]); d_scales[s] = nullptr; }
            shadow_tags[s].clear();
            shadow_tags[s].shrink_to_fit();
            shadow_pin[s].clear();
            shadow_pin[s].shrink_to_fit();
            slot_miss_vec[s].clear();
        }
        if (h_hash_pinned) { cudaFreeHost(h_hash_pinned); h_hash_pinned = nullptr; }
        if (h_comp_pinned) { cudaFreeHost(h_comp_pinned); h_comp_pinned = nullptr; }
        if (d_embed_local) { cudaFree(d_embed_local); d_embed_local = nullptr; }
        if (d_embed_global) { cudaFree(d_embed_global); d_embed_global = nullptr; }
        if (d_wkv_out) { cudaFree(d_wkv_out); d_wkv_out = nullptr; }
        if (d_hash_ids) { cudaFree(d_hash_ids); d_hash_ids = nullptr; }
        if (d_comp_hist) { cudaFree(d_comp_hist); d_comp_hist = nullptr; }
        if (d_tokmap) { cudaFree(d_tokmap); d_tokmap = nullptr; }
        if (d_hash_const) { cudaFree(d_hash_const); d_hash_const = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (files[s].fd >= 0) { ::close(files[s].fd); files[s].fd = -1; }
        }
        tokmap.clear();
        comp_hist.clear();
        scratch_miss.clear();
        cold_rows.clear();
        bytes = 0;
        initialized = false;
    }

    bool pool_started = false;

    int32_t map_token(int32_t tok) const {
        if (tok < 0 || tok >= int32_t(tokmap.size())) return -1;
        return tokmap[size_t(tok)];
    }

    int shadow_find(int slot, uint64_t tag) const {
        const auto& v = shadow_tags[slot];
        uint32_t idx = uint32_t(engram_splitmix64(tag)) & cap_mask;
        for (uint32_t i = 0; i < uint32_t(cap); ++i) {
            uint64_t t = v[idx];
            if (t == 0ULL) return -1;
            if (t == tag) return int(idx);
            idx = (idx + 1u) & cap_mask;
        }
        return -1;
    }

    // Start a new lookup batch: clears every pin in O(1).
    void shadow_begin_batch(int slot) {
        if (++shadow_epoch[slot] == 0u) {
            std::fill(shadow_pin[slot].begin(), shadow_pin[slot].end(), 0u);
            shadow_epoch[slot] = 1u;
        }
    }

    // shadow_find() that also pins a hit, so a later insert in the same batch cannot evict it.
    int shadow_find_pin(int slot, uint64_t tag) {
        int idx = shadow_find(slot, tag);
        if (idx >= 0) shadow_pin[slot][size_t(idx)] = shadow_epoch[slot];
        return idx;
    }

    int shadow_insert(int slot, uint64_t tag) {
        auto& v = shadow_tags[slot];
        auto& pin = shadow_pin[slot];
        const uint32_t ep = shadow_epoch[slot];
        uint32_t idx = uint32_t(engram_splitmix64(tag)) & cap_mask;
        for (uint32_t i = 0; i < uint32_t(cap); ++i) {
            if (v[idx] == 0ULL) {
                v[idx] = tag;
                pin[idx] = ep;
                return int(idx);
            }
            idx = (idx + 1u) & cap_mask;
        }
        // Table full: replace the first entry, from the home slot on, that this batch does not use.
        // The table has no empty slots now, so the device probe (engram_probe_tag) walks until it
        // finds the tag wherever it lands. Only if the batch alone fills the table do we fall back to
        // the home slot (the old behaviour).
        const uint32_t home = uint32_t(engram_splitmix64(tag)) & cap_mask;
        idx = home;
        for (uint32_t i = 0; i < uint32_t(cap); ++i) {
            if (pin[idx] != ep) break;
            idx = (idx + 1u) & cap_mask;
        }
        if (pin[idx] == ep) idx = home;
        v[idx] = tag;
        pin[idx] = ep;
        return int(idx);
    }

    inline void emit_hash(int slot, const int32_t t[4], uint32_t* out24) const {
        int64_t prod[4];
        for (int s = 0; s < 4; ++s) prod[s] = int64_t(t[s]) * ENGRAM_MULTIPLIERS[slot][s];
        uint64_t rolling = uint64_t(prod[0]);
        for (int ng = 0; ng < 3; ++ng) {
            rolling ^= uint64_t(prod[ng + 1]);
            for (int h = 0; h < 8; ++h) {
                int col = ng * 8 + h;
                uint32_t p = ENGRAM_PRIMES[slot][ng][h];
                out24[col] = uint32_t(rolling % uint64_t(p)) + offsets[slot][col];
            }
        }
    }

    void compute_hash_from_hist(int slot, int start_pos, int M, uint32_t* out) const {
        for (int r = 0; r < M; ++r) {
            int32_t pos = int32_t(start_pos + r);
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0 && p < int32_t(comp_hist.size())) c = comp_hist[size_t(p)];
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    void compute_hash_provisional(int slot, const int32_t* host_tokens, int start_pos, int M, uint32_t* out) const {
        for (int r = 0; r < M; ++r) {
            int32_t pos = int32_t(start_pos + r);
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0) {
                    if (p < start_pos) {
                        if (p < int32_t(comp_hist.size())) c = comp_hist[size_t(p)];
                    } else {
                        int idx = p - start_pos;
                        if (idx >= 0 && idx < M) c = map_token(host_tokens[idx]);
                    }
                }
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    void compute_hash_provisional_tree(int slot, const DeviceStepState& hs, uint32_t* out) const {
        const int M = hs.rows;
        const int32_t start_pos = hs.start_pos;
        for (int r = 0; r < M; ++r) {
            int32_t pos = hs.positions[r];
            int32_t t[4];
            bool blocked = false;
            for (int shift = 0; shift < 4; ++shift) {
                int32_t p = pos - shift;
                int32_t c = -1;
                if (p >= 0) {
                    if (p < start_pos) {
                        if (p < int32_t(comp_hist.size())) c = comp_hist[size_t(p)];
                    } else {
                        int a = r;
                        int guard = 0;
                        while (a >= 0 && a < M && hs.positions[a] != p && guard < MAX_VERIFY_ROWS) {
                            a = hs.parent[a];
                            ++guard;
                        }
                        if (a >= 0 && a < M && hs.positions[a] == p) c = map_token(hs.tokens[a]);
                    }
                }
                blocked = blocked || (pos < shift) || (p < 0) || (c < 0);
                t[shift] = blocked ? pad_comp_id : c;
            }
            emit_hash(slot, t, out + (size_t)r * ENGRAM_HASH_COLS);
        }
    }

    void gather_misses(int slot, const uint32_t* hash_ids, size_t ncols) {
        scratch_miss.clear();
        shadow_begin_batch(slot);
        uint64_t lo = files[slot].lo;
        uint64_t hi = files[slot].hi;
        for (size_t i = 0; i < ncols; ++i) {
            uint64_t row = uint64_t(hash_ids[i]);
            if (row >= lo && row < hi) {
                uint64_t tag = row + 1ULL;
                if (shadow_find_pin(slot, tag) < 0) scratch_miss.push_back(tag);
            }
        }
        if (scratch_miss.size() > 1) {
            std::sort(scratch_miss.begin(), scratch_miss.end());
            scratch_miss.erase(std::unique(scratch_miss.begin(), scratch_miss.end()), scratch_miss.end());
        }
    }

    bool fetch_misses(int slot) {
        size_t n = scratch_miss.size();
        cold_rows.resize(n);
        if (n == 0) return true;
        return pool.run(files[slot].fd, scratch_miss.data(), files[slot].file_lo, cold_rows.data(), n);
    }

    cudaError_t insert_prefill_misses(int slot, cudaStream_t s) {
        size_t n = cold_rows.size();
        size_t done = 0;
        while (done < n) {
            size_t cnt = std::min(n - done, size_t(EngramStagingPatch::MAX_PATCHES));
            if (patch_pending[slot]) {
                cudaError_t e = cudaEventSynchronize(patch_ev[slot]);
                if (e != cudaSuccess) return e;
                patch_pending[slot] = false;
            }
            EngramStagingPatch* hp = h_patch_buf[slot];
            hp->count = uint32_t(cnt);
            for (size_t j = 0; j < cnt; ++j) {
                uint64_t tag = scratch_miss[done + j];
                int idx = shadow_insert(slot, tag);
                hp->slot_idx[j] = uint32_t(idx);
                hp->row_tag[j] = tag;
                std::memcpy(hp->fp8_data[j], cold_rows[done + j].data, 256);
                std::memcpy(hp->scales[j], cold_rows[done + j].data + 256, 8);
            }
            cudaError_t e = cudaMemcpyAsync(d_patch_buf[slot], hp, sizeof(EngramStagingPatch),
                                            cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) return e;
            e = cudaEventRecord(patch_ev[slot], s);
            if (e != cudaSuccess) return e;
            patch_pending[slot] = true;
            engram_apply_patch_kernel<<<EngramStagingPatch::MAX_PATCHES, 64, 0, s>>>(
                d_patch_buf[slot], d_tags[slot], d_fp8[slot], d_scales[slot]);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            done += cnt;
        }
        return cudaSuccess;
    }

    cudaError_t build_prepare_patch(int slot, const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
        wait_slot_prefetch(slot);
        uint32_t hashes[MAX_VERIFY_ROWS * ENGRAM_HASH_COLS];
        compute_hash_provisional(slot, host_tokens, start_pos, M, hashes);
        gather_misses(slot, hashes, size_t(M) * ENGRAM_HASH_COLS);
        size_t n = scratch_miss.size();
        if (n > size_t(EngramStagingPatch::MAX_PATCHES)) return cudaErrorInvalidValue;
        if (n > 0 && !fetch_misses(slot)) return cudaErrorInvalidValue;
        if (n == 0) {
            cudaError_t e = cudaMemsetAsync(d_patch_buf[slot], 0, sizeof(uint32_t), s);
            return e;
        }
        if (patch_pending[slot]) {
            cudaError_t e = cudaEventSynchronize(patch_ev[slot]);
            if (e != cudaSuccess) return e;
            patch_pending[slot] = false;
        }
        EngramStagingPatch* hp = h_patch_buf[slot];
        hp->count = uint32_t(n);
        for (size_t j = 0; j < n; ++j) {
            uint64_t tag = scratch_miss[j];
            int idx = shadow_insert(slot, tag);
            hp->slot_idx[j] = uint32_t(idx);
            hp->row_tag[j] = tag;
            std::memcpy(hp->fp8_data[j], cold_rows[j].data, 256);
            std::memcpy(hp->scales[j], cold_rows[j].data + 256, 8);
        }
        cudaError_t e = cudaMemcpyAsync(d_patch_buf[slot], hp, sizeof(EngramStagingPatch),
                                        cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(patch_ev[slot], s);
        if (e != cudaSuccess) return e;
        patch_pending[slot] = true;
        return cudaSuccess;
    }

    bool init(int tp_rank, const char* packed_engram_dir, const char* tokmap_bin_path,
              int max_seq_len_in, int hot_mib, int tp_size_in) {
        if (initialized) shutdown();
        if ((tp_size_in != 3 && tp_size_in != 4) || tp_rank < 0 || tp_rank >= tp_size_in) return false;
        if (!packed_engram_dir || !tokmap_bin_path) return false;
        if (max_seq_len_in <= 0 || hot_mib <= 0) return false;
        rank = tp_rank;
        tp_size = tp_size_in;
        max_seq_len = max_seq_len_in;
        hist_cap = max_seq_len + MAX_VERIFY_ROWS + 8;
        max_rows = MAX_PREFILL_CHUNK;

        int tfd = ::open(tokmap_bin_path, O_RDONLY | O_CLOEXEC);
        if (tfd < 0) {
            std::fprintf(stderr, "EngramTp3Runtime: cannot open tokmap %s\n", tokmap_bin_path);
            return false;
        }
        struct stat tst;
        if (::fstat(tfd, &tst) != 0 || tst.st_size < 8) {
            ::close(tfd);
            return false;
        }
        size_t tsize = size_t(tst.st_size);
        std::vector<uint8_t> raw(tsize);
        size_t got = 0;
        while (got < tsize) {
            ssize_t r = ::pread(tfd, raw.data() + got, tsize - got, off_t(got));
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += size_t(r);
        }
        ::close(tfd);
        if (got != tsize) return false;
        uint32_t vocab_len = 0, compressed_size = 0;
        std::memcpy(&vocab_len, raw.data(), 4);
        std::memcpy(&compressed_size, raw.data() + 4, 4);
        if (vocab_len != uint32_t(VOCAB_SIZE) || compressed_size != uint32_t(ENGRAM_COMPRESSED_V)) return false;
        if (tsize < 8u + size_t(vocab_len) * 4u) return false;
        tokmap.resize(vocab_len);
        std::memcpy(tokmap.data(), raw.data() + 8, size_t(vocab_len) * 4u);
        for (uint32_t i = 0; i < vocab_len; ++i) {
            if (tokmap[i] < 0 || uint32_t(tokmap[i]) >= compressed_size) return false;
        }
        pad_comp_id = tokmap[size_t(ENGRAM_PAD_TOKEN)];

        for (int slot = 0; slot < 2; ++slot) {
            int layer = slot == 0 ? 1 : 14;
            files[slot].layer = layer;
            char path[2048];
            std::snprintf(path, sizeof(path), "%s/engram-l%d-r%dof%d.bin", packed_engram_dir, layer, rank, tp_size);
            int fd = ::open(path, O_RDONLY | O_CLOEXEC);
            bool split_r0of3_for_tp4 = false;
            int backing_r3 = rank;
            if (fd < 0 && tp_size == 4) {
                // Zero-copy TP=4 reuse of existing 3-way packed Engram files:
                // Rank 0 & Rank 3 split r0of3.bin into disjoint halves [file_lo, mid) and [mid, file_hi);
                // Rank 1 serves r1of3.bin; Rank 2 serves r2of3.bin -> 100% disjoint union covering all rows!
                backing_r3 = (rank == 3) ? 0 : rank;
                std::snprintf(path, sizeof(path), "%s/engram-l%d-r%dof3.bin", packed_engram_dir, layer, backing_r3);
                fd = ::open(path, O_RDONLY | O_CLOEXEC);
                split_r0of3_for_tp4 = (fd >= 0);
            }
            if (fd < 0) {
                std::fprintf(stderr, "EngramTp3Runtime: cannot open %s\n", path);
                return false;
            }
            files[slot].fd = fd;
            struct stat st;
            if (::fstat(fd, &st) != 0) return false;
            uint8_t hdr[kEngramHeaderBytes];
            size_t hg = 0;
            while (hg < size_t(kEngramHeaderBytes)) {
                ssize_t r = ::pread(fd, hdr + hg, size_t(kEngramHeaderBytes) - hg, off_t(hg));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                hg += size_t(r);
            }
            uint64_t f[6];
            std::memcpy(f, hdr, sizeof(f));
            uint64_t magic = f[0], hlayer = f[1], file_lo = f[2], file_hi = f[3], rows = f[4], row_bytes = f[5];
            if (magic != kEngramMagic || hlayer != uint64_t(layer) || row_bytes != uint64_t(kEngramRowBytes)) return false;
            if (rows != ENGRAM_NUM_ROWS[slot]) return false;
            uint64_t exp_denom = split_r0of3_for_tp4 ? 3ULL : uint64_t(tp_size);
            uint64_t exp_num   = split_r0of3_for_tp4 ? uint64_t(backing_r3) : uint64_t(rank);
            uint64_t exp_lo = rows * exp_num / exp_denom;
            uint64_t exp_hi = rows * (exp_num + 1ULL) / exp_denom;
            if (file_lo != exp_lo || file_hi != exp_hi || file_hi <= file_lo || file_hi > rows) return false;
            uint64_t expected_size = uint64_t(kEngramHeaderBytes) + (file_hi - file_lo) * uint64_t(kEngramRowBytes);
            if (uint64_t(st.st_size) != expected_size) return false;
            uint64_t active_lo = file_lo;
            uint64_t active_hi = file_hi;
            if (split_r0of3_for_tp4 && (rank == 0 || rank == 3)) {
                uint64_t mid = file_lo + (file_hi - file_lo) / 2ULL;
                if (rank == 0) active_hi = mid;
                else           active_lo = mid;
            }
            files[slot].file_lo = file_lo;
            files[slot].lo = active_lo;
            files[slot].hi = active_hi;
            files[slot].rows = rows;
            files[slot].size = expected_size;
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }

        uint64_t budget = uint64_t(hot_mib) * 1024ULL * 1024ULL / 2ULL;
        uint64_t maxcap = budget / uint64_t(kEngramEntryBytes);
        if (maxcap < 1024ULL) maxcap = 1024ULL;
        uint64_t c = 1ULL;
        while (c * 2ULL <= maxcap) c *= 2ULL;
        cap = int(c);
        cap_mask = uint32_t(c - 1ULL);

        for (int slot = 0; slot < 2; ++slot) {
            shadow_tags[slot].assign(size_t(cap), 0ULL);
            shadow_pin[slot].assign(size_t(cap), 0u);
            shadow_epoch[slot] = 0u;
        }

        for (int slot = 0; slot < 2; ++slot) {
            uint32_t acc = 0u;
            for (int ng = 0; ng < 3; ++ng) {
                for (int h = 0; h < 8; ++h) {
                    int col = ng * 8 + h;
                    offsets[slot][col] = acc;
                    acc += ENGRAM_PRIMES[slot][ng][h];
                }
            }
        }

        auto ck = [](cudaError_t e, const char* what) -> bool {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "EngramTp3Runtime init failed (%s): %s\n", what, cudaGetErrorString(e));
                return false;
            }
            return true;
        };
        auto alloc_dev = [&](void** p, size_t n, const char* what) -> bool {
            if (!ck(cudaMalloc(p, n), what)) return false;
            bytes += n;
            return true;
        };

        size_t max_bulk = size_t(max_rows) * ENGRAM_HASH_COLS;
        for (int slot = 0; slot < 2; ++slot) {
            if (!alloc_dev(reinterpret_cast<void**>(&d_tags[slot]), size_t(cap) * sizeof(uint64_t), "d_tags")) return false;
            if (!alloc_dev(reinterpret_cast<void**>(&d_fp8[slot]), size_t(cap) * 256, "d_fp8")) return false;
            if (!alloc_dev(reinterpret_cast<void**>(&d_scales[slot]), size_t(cap) * 8, "d_scales")) return false;
            if (!ck(cudaMemset(d_tags[slot], 0, size_t(cap) * sizeof(uint64_t)), "memset tags")) return false;
            if (!alloc_dev(reinterpret_cast<void**>(&d_patch_buf[slot]), sizeof(EngramStagingPatch), "d_patch")) return false;
            if (!ck(cudaMemset(d_patch_buf[slot], 0, sizeof(EngramStagingPatch)), "memset patch")) return false;
            if (!ck(cudaMallocHost(reinterpret_cast<void**>(&h_patch_buf[slot]), sizeof(EngramStagingPatch)), "h_patch")) return false;
            if (!ck(cudaEventCreateWithFlags(&patch_ev[slot], cudaEventDisableTiming), "patch event")) return false;
            if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_hash_slot[slot]), max_bulk * sizeof(uint32_t), cudaHostAllocMapped), "h_hash_slot")) return false;
            if (!ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_hash_slot[slot]), h_hash_slot[slot], 0), "d_hash_slot")) return false;
            if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_bulk_rows[slot]), max_bulk * sizeof(ColdRow), cudaHostAllocMapped), "h_bulk_rows")) return false;
            if (!ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_bulk_rows[slot]), h_bulk_rows[slot], 0), "d_bulk_rows")) return false;
            if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_bulk_slots[slot]), max_bulk * sizeof(uint32_t), cudaHostAllocMapped), "h_bulk_slots")) return false;
            if (!ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_bulk_slots[slot]), h_bulk_slots[slot], 0), "d_bulk_slots")) return false;
            if (!ck(cudaEventCreateWithFlags(&bulk_ev[slot], cudaEventDisableTiming), "bulk event")) return false;
            slot_miss_vec[slot].reserve(max_bulk);
        }

        size_t flat_elems = size_t(max_rows) * ENGRAM_FLAT_DIM;
        size_t wkv_elems = size_t(max_rows) * ENGRAM_WKV_OUT;
        if (!alloc_dev(reinterpret_cast<void**>(&d_embed_local), flat_elems * sizeof(__nv_bfloat16), "embed_local")) return false;
        if (!alloc_dev(reinterpret_cast<void**>(&d_embed_global), flat_elems * sizeof(__nv_bfloat16), "embed_global")) return false;
        if (!alloc_dev(reinterpret_cast<void**>(&d_wkv_out), wkv_elems * sizeof(__nv_bfloat16), "wkv_out")) return false;
        if (!alloc_dev(reinterpret_cast<void**>(&d_hash_ids), size_t(max_rows) * ENGRAM_HASH_COLS * sizeof(uint32_t), "hash_ids")) return false;
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&h_hash_pinned), size_t(max_rows) * ENGRAM_HASH_COLS * sizeof(uint32_t)), "h_hash")) return false;
        if (!ck(cudaEventCreateWithFlags(&hash_ev, cudaEventDisableTiming), "hash event")) return false;

        if (!alloc_dev(reinterpret_cast<void**>(&d_comp_hist), size_t(hist_cap) * sizeof(int32_t), "comp_hist")) return false;
        if (!ck(cudaMemset(d_comp_hist, 0, size_t(hist_cap) * sizeof(int32_t)), "memset comp_hist")) return false;
        comp_hist.assign(size_t(hist_cap), 0);
        if (!ck(cudaMallocHost(reinterpret_cast<void**>(&h_comp_pinned),
                               size_t(hist_cap) * sizeof(int32_t)), "comp_hist pinned")) return false;
        std::memset(h_comp_pinned, 0, size_t(hist_cap) * sizeof(int32_t));

        if (!alloc_dev(reinterpret_cast<void**>(&d_tokmap), size_t(VOCAB_SIZE) * sizeof(int32_t), "tokmap")) return false;
        if (!ck(cudaMemcpy(d_tokmap, tokmap.data(), size_t(VOCAB_SIZE) * sizeof(int32_t), cudaMemcpyHostToDevice), "upload tokmap")) return false;

        EngramHashConsts hc_host;
        std::memset(&hc_host, 0, sizeof(hc_host));
        for (int slot = 0; slot < 2; ++slot) {
            for (int s = 0; s < 4; ++s) hc_host.mult[slot][s] = ENGRAM_MULTIPLIERS[slot][s];
            for (int ng = 0; ng < 3; ++ng) {
                for (int h = 0; h < 8; ++h) {
                    int col = ng * 8 + h;
                    hc_host.primes[slot][col] = ENGRAM_PRIMES[slot][ng][h];
                    hc_host.offsets[slot][col] = offsets[slot][col];
                }
            }
        }
        hc_host.pad_id = pad_comp_id;
        if (!alloc_dev(reinterpret_cast<void**>(&d_hash_const), sizeof(EngramHashConsts), "hash consts")) return false;
        if (!ck(cudaMemcpy(d_hash_const, &hc_host, sizeof(EngramHashConsts), cudaMemcpyHostToDevice), "upload hash consts")) return false;

        scratch_miss.reserve(size_t(max_rows) * ENGRAM_HASH_COLS);
        cold_rows.reserve(size_t(max_rows) * ENGRAM_HASH_COLS);
        pool.start();
        pool_started = true;
        if (!ck(cudaDeviceSynchronize(), "init sync")) return false;
        initialized = true;
        return true;
    }

    bool prepare_slot_bulk(int slot, int start_pos, int M, size_t& out_n) {
        compute_hash_from_hist(slot, start_pos, M, h_hash_slot[slot]);
        auto& mv = slot_miss_vec[slot];
        mv.clear();
        shadow_begin_batch(slot);
        const uint64_t lo = files[slot].lo;
        const uint64_t hi = files[slot].hi;
        const size_t ncols = size_t(M) * ENGRAM_HASH_COLS;
        const uint32_t* hids = h_hash_slot[slot];
        for (size_t i = 0; i < ncols; ++i) {
            const uint64_t row = uint64_t(hids[i]);
            if (row >= lo && row < hi) {
                const uint64_t tag = row + 1ULL;
                if (shadow_find_pin(slot, tag) < 0) mv.push_back(tag);
            }
        }
        if (mv.size() > 1) {
            std::sort(mv.begin(), mv.end());
            mv.erase(std::unique(mv.begin(), mv.end()), mv.end());
        }
        const size_t n = mv.size();
        out_n = n;
        if (n == 0) return true;
        if (!pool.run(files[slot].fd, mv.data(), files[slot].file_lo, h_bulk_rows[slot], n)) return false;
        uint32_t* bslots = h_bulk_slots[slot];
        for (size_t j = 0; j < n; ++j) {
            bslots[j] = uint32_t(shadow_insert(slot, mv[j]));
        }
        return true;
    }

    void launch_slot_prefetch_async(int slot, int start_pos, int M) {
        wait_slot_prefetch(slot);
        if (files[slot].fd < 0 || M <= 0 || M > MAX_PREFILL_CHUNK) return;
        if (bulk_pending[slot]) {
            cudaEventSynchronize(bulk_ev[slot]);
            bulk_pending[slot] = false;
        }
        slot_prefetched_start[slot] = start_pos;
        slot_prefetched_M[slot] = M;
        slot_prefetched_n[slot] = 0;
        slot_future[slot] = std::async(std::launch::async, [this, slot, start_pos, M]() -> bool {
            return prepare_slot_bulk(slot, start_pos, M, slot_prefetched_n[slot]);
        });
    }

    cudaError_t reset() {
        if (!initialized) return cudaErrorNotReady;
        wait_all_prefetch();
        if (hash_pending) {
            cudaError_t e = cudaEventSynchronize(hash_ev);
            if (e != cudaSuccess) return e;
            hash_pending = false;
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (patch_pending[slot]) {
                cudaError_t e = cudaEventSynchronize(patch_ev[slot]);
                if (e != cudaSuccess) return e;
                patch_pending[slot] = false;
            }
            if (bulk_pending[slot]) {
                cudaError_t e = cudaEventSynchronize(bulk_ev[slot]);
                if (e != cudaSuccess) return e;
                bulk_pending[slot] = false;
            }
        }
        // Keep the 1.5 GiB GPU Engram hot cache (shadow_tags + d_tags/d_fp8/d_scales)
        // persistent across requests: Engram table rows are immutable static weights!
        return cudaSuccess;
    }

    cudaError_t record_tokens(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M <= 0) return cudaSuccess;
        if (!host_tokens) return cudaErrorInvalidValue;
        if (start_pos < 0 || start_pos + M > hist_cap) return cudaErrorInvalidValue;
        wait_all_prefetch();
        for (int i = 0; i < M; ++i) {
            int32_t cid = map_token(host_tokens[i]);
            comp_hist[size_t(start_pos + i)] = cid;
            if (h_comp_pinned) h_comp_pinned[size_t(start_pos + i)] = cid;
        }
        const int32_t* src = h_comp_pinned ? (h_comp_pinned + start_pos)
                                           : (comp_hist.data() + start_pos);
        cudaError_t e = cudaMemcpyAsync(d_comp_hist + start_pos, src,
                                        size_t(M) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) {
            // Overlap L1 (slot 0) hash + io_uring SSD prefetch with embed + Layer 0 GPU execution!
            launch_slot_prefetch_async(0, start_pos, M);
        }
        return e;
    }

    cudaError_t forward_prefill(int slot, const LayerEngramWeights& weights,
                                Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                int start_pos, int M, __nv_bfloat16* h_stream, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M <= 0) return cudaSuccess;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M > MAX_PREFILL_CHUNK) return cudaErrorInvalidValue;
        if (start_pos < 0 || start_pos + M > hist_cap) return cudaErrorInvalidValue;
        if (!weights.q_weight || !weights.k_weight || !h_stream) return cudaErrorInvalidValue;

        size_t n_miss = 0;
        if (slot_future[slot].valid() &&
            slot_prefetched_start[slot] == start_pos &&
            slot_prefetched_M[slot] == M) {
            const bool ok = slot_future[slot].get();
            slot_future[slot] = std::future<bool>();
            if (!ok) return cudaErrorUnknown;
            n_miss = slot_prefetched_n[slot];
        } else {
            wait_slot_prefetch(slot);
            if (bulk_pending[slot]) {
                cudaError_t se = cudaEventSynchronize(bulk_ev[slot]);
                if (se != cudaSuccess) return se;
                bulk_pending[slot] = false;
            }
            if (!prepare_slot_bulk(slot, start_pos, M, n_miss)) return cudaErrorUnknown;
        }

        cudaError_t e = cudaSuccess;
        if (n_miss > 0) {
            engram_apply_bulk_patch_kernel<<<uint32_t(n_miss), 32, 0, s>>>(
                d_bulk_rows[slot], d_bulk_slots[slot], uint32_t(n_miss),
                d_tags[slot], d_fp8[slot], d_scales[slot]);
            e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        engram_lookup_dequant_kernel<<<M * ENGRAM_HASH_COLS, 64, 0, s>>>(
            d_hash_slot[slot], d_tags[slot], d_fp8[slot], d_scales[slot], cap_mask,
            uint32_t(files[slot].lo), uint32_t(files[slot].hi), M, d_embed_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(bulk_ev[slot], s);
        if (e != cudaSuccess) return e;
        bulk_pending[slot] = true;

        if (slot == 0) {
            // Overlap L14 (slot 1) hash + io_uring SSD prefetch behind Layers 1..13 GPU + RoCE execution!
            launch_slot_prefetch_async(1, start_pos, M);
        }

        e = comm.allreduce_bf16(d_embed_local, d_embed_global, M * ENGRAM_FLAT_DIM, s);
        if (e != cudaSuccess) return e;
        e = fp8_ws.gemm_bf16_out(d_embed_global, weights.wkv, d_wkv_out, M, s);
        if (e != cudaSuccess) return e;
        engram_gate_kernel<<<M * 4, 256, 0, s>>>(h_stream, d_wkv_out, weights.q_weight, weights.k_weight, M);
        return cudaGetLastError();
    }

    cudaError_t build_prepare_patch_tree(int slot, const DeviceStepState& hs, cudaStream_t s) {
        wait_slot_prefetch(slot);
        uint32_t hashes[MAX_VERIFY_ROWS * ENGRAM_HASH_COLS];
        compute_hash_provisional_tree(slot, hs, hashes);
        gather_misses(slot, hashes, size_t(hs.rows) * ENGRAM_HASH_COLS);
        size_t n = scratch_miss.size();
        if (n > size_t(EngramStagingPatch::MAX_PATCHES)) return cudaErrorInvalidValue;
        if (n > 0 && !fetch_misses(slot)) return cudaErrorInvalidValue;
        if (n == 0) {
            return cudaMemsetAsync(d_patch_buf[slot], 0, sizeof(uint32_t), s);
        }
        if (patch_pending[slot]) {
            cudaError_t e = cudaEventSynchronize(patch_ev[slot]);
            if (e != cudaSuccess) return e;
            patch_pending[slot] = false;
        }
        EngramStagingPatch* hp = h_patch_buf[slot];
        hp->count = uint32_t(n);
        for (size_t j = 0; j < n; ++j) {
            uint64_t tag = scratch_miss[j];
            int idx = shadow_insert(slot, tag);
            hp->slot_idx[j] = uint32_t(idx);
            hp->row_tag[j] = tag;
            std::memcpy(hp->fp8_data[j], cold_rows[j].data, 256);
            std::memcpy(hp->scales[j], cold_rows[j].data + 256, 8);
        }
        cudaError_t e = cudaMemcpyAsync(d_patch_buf[slot], hp, sizeof(EngramStagingPatch),
                                        cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(patch_ev[slot], s);
        if (e != cudaSuccess) return e;
        patch_pending[slot] = true;
        return cudaSuccess;
    }

    bool prepare_patch_tree(const DeviceStepState& hs, cudaStream_t s) {
        if (!initialized) return false;
        const int M = hs.rows;
        if (M < 0 || M > MAX_VERIFY_ROWS) return false;
        if (hs.start_pos < 0 || hs.start_pos + MAX_VERIFY_ROWS > hist_cap) return false;
        if (M == 0) {
            for (int slot = 0; slot < 2; ++slot) {
                if (cudaMemsetAsync(d_patch_buf[slot], 0, sizeof(uint32_t), s) != cudaSuccess) return false;
            }
            return true;
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (build_prepare_patch_tree(slot, hs, s) != cudaSuccess) return false;
        }
        return true;
    }

    bool prepare_patch(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
        if (!initialized) return false;
        if (M < 0 || M > MAX_VERIFY_ROWS) return false;
        if (M > 0 && !host_tokens) return false;
        if (start_pos < 0 || start_pos + M > hist_cap) return false;
        if (M == 0) {
            for (int slot = 0; slot < 2; ++slot) {
                if (cudaMemsetAsync(d_patch_buf[slot], 0, sizeof(uint32_t), s) != cudaSuccess) return false;
            }
            return true;
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (build_prepare_patch(slot, host_tokens, start_pos, M, s) != cudaSuccess) return false;
        }
        return true;
    }

    void commit_tokens(const int32_t* accepted_tokens, int start_pos, int accepted_count,
                       cudaStream_t s = 0) {
        if (!initialized || accepted_count <= 0 || !accepted_tokens) return;
        if (start_pos < 0 || start_pos + accepted_count > hist_cap) return;
        for (int i = 0; i < accepted_count; ++i) {
            int32_t cid = map_token(accepted_tokens[i]);
            comp_hist[size_t(start_pos + i)] = cid;
            if (h_comp_pinned) h_comp_pinned[size_t(start_pos + i)] = cid;
        }
        const int32_t* src = h_comp_pinned ? (h_comp_pinned + start_pos)
                                          : (comp_hist.data() + start_pos);
        cudaMemcpyAsync(d_comp_hist + start_pos, src,
                        size_t(accepted_count) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s);
    }

    cudaError_t forward_graph(int slot, const LayerEngramWeights& weights,
                              Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                              const DeviceStepState* d_step, int M_graph,
                              __nv_bfloat16* h_stream, cudaStream_t s) {
        if (!initialized) return cudaErrorNotReady;
        if (M_graph <= 0) return cudaSuccess;
        if (slot < 0 || slot > 1) return cudaErrorInvalidValue;
        if (M_graph > MAX_VERIFY_ROWS) return cudaErrorInvalidValue;
        if (!weights.q_weight || !weights.k_weight || !h_stream || !d_step) return cudaErrorInvalidValue;
        engram_apply_patch_kernel<<<EngramStagingPatch::MAX_PATCHES, 64, 0, s>>>(
            d_patch_buf[slot], d_tags[slot], d_fp8[slot], d_scales[slot]);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        engram_hash_kernel<<<M_graph, 32, 0, s>>>(d_step, d_comp_hist, d_tokmap, d_hash_const, slot, M_graph, d_hash_ids);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        engram_lookup_dequant_kernel<<<M_graph * ENGRAM_HASH_COLS, 64, 0, s>>>(
            d_hash_ids, d_tags[slot], d_fp8[slot], d_scales[slot], cap_mask,
            uint32_t(files[slot].lo), uint32_t(files[slot].hi), M_graph, d_embed_local);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = comm.allreduce_bf16(d_embed_local, d_embed_global, M_graph * ENGRAM_FLAT_DIM, s);
        if (e != cudaSuccess) return e;
        e = fp8_ws.gemm_bf16_out(d_embed_global, weights.wkv, d_wkv_out, M_graph, s);
        if (e != cudaSuccess) return e;
        engram_gate_kernel<<<M_graph * 4, 256, 0, s>>>(h_stream, d_wkv_out, weights.q_weight, weights.k_weight, M_graph);
        return cudaGetLastError();
    }
};

EngramTp3Runtime::EngramTp3Runtime() : impl_(new Impl()) {}
EngramTp3Runtime::~EngramTp3Runtime() {
    if (impl_) {
        impl_->shutdown();
        delete impl_;
        impl_ = nullptr;
    }
}

bool EngramTp3Runtime::init(int tp_rank, const char* packed_engram_dir, const char* tokmap_bin_path,
                            int max_seq_len, int hot_mib, int tp_size) {
    if (!impl_) impl_ = new Impl();
    bool ok = impl_->init(tp_rank, packed_engram_dir, tokmap_bin_path, max_seq_len, hot_mib, tp_size);
    bytes_ = impl_->bytes;
    return ok;
}

void EngramTp3Runtime::shutdown() {
    if (impl_) {
        impl_->shutdown();
        bytes_ = 0;
    }
}

void EngramTp3Runtime::reset() {
    if (impl_) impl_->reset();
}

cudaError_t EngramTp3Runtime::prefill_record_tokens(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->record_tokens(host_tokens, start_pos, M, s);
}

cudaError_t EngramTp3Runtime::forward_engram_prefill(int slot_0_or_1, const LayerEngramWeights& weights,
                                                     Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                                     int start_pos, int M, __nv_bfloat16* h_stream, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->forward_prefill(slot_0_or_1, weights, fp8_ws, comm, start_pos, M, h_stream, s);
}

bool EngramTp3Runtime::prepare_step_patch(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s) {
    if (!impl_) return false;
    return impl_->prepare_patch(host_tokens, start_pos, M, s);
}

bool EngramTp3Runtime::prepare_step_patch_tree(const DeviceStepState& hs, cudaStream_t s) {
    if (!impl_) return false;
    return impl_->prepare_patch_tree(hs, s);
}

void EngramTp3Runtime::commit_tokens_host(const int32_t* accepted_tokens, int start_pos,
                                          int accepted_count, cudaStream_t s) {
    if (impl_) impl_->commit_tokens(accepted_tokens, start_pos, accepted_count, s);
}

cudaError_t EngramTp3Runtime::forward_engram_graph(int slot_0_or_1, const LayerEngramWeights& weights,
                                                   Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                                   const DeviceStepState* d_step, int M_graph,
                                                   __nv_bfloat16* h_stream, cudaStream_t s) {
    if (!impl_) return cudaErrorNotReady;
    return impl_->forward_graph(slot_0_or_1, weights, fp8_ws, comm, d_step, M_graph, h_stream, s);
}

} // namespace aldrise_dsv41
