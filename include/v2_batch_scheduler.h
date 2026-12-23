#pragma once
// ============================================================================
// ALDRISE Engine DSV41 V2 — Wave 30 Continuous Batching Scheduler (B = 1..8)
//
// Header-only, CUDA-free CPU core shared by:
//   * src/http_server.cpp     (multi-threaded acceptor + per-request token queue)
//   * src/engine_tp3.cu       (Rank-0 lockstep TP=4 batch scheduler)
//   * src/batch_engine.inl    (batched prefill-admit + M_total decode step)
//   * src/rdma_tp3_dsv41.cu   (BatchStepCmd Rank-0 -> Ranks 1..3 broadcast)
//   * wave30_batch_conc/test_batch_scheduler.cpp (CPU unit tests)
//
// Design invariants:
//   1. B=1 fast path: when exactly one stream is active the engine keeps the
//      untouched single-stream CUDA-graph decode_loop (zero regression).
//   2. Batch decode packs M_total = sum_b (1 + k_pad) rows.  Every active slot
//      uses the same padded rows_per_slot = 1 + k_uniform so the per-(B,k)
//      CUDA graph layout is stable across rounds.  `valid_drafts` can be
//      smaller (output budget / context room) without changing the layout.
//   3. Admission prefills exactly ONE chunk (<= prefill_chunk_rows <= 16K,
//      ~0.85 s) between decode rounds; the first sampled anchor token is
//      streamed to the client immediately (before the first verify round).
//   4. Every decode round is fully deterministic on Rank 0 from broadcast
//      BatchStepCmd bytes; Ranks 1..3 rebuild the identical layout and verify
//      tree locally (lockstep, CRC checked).
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace aldrise_dsv41 {

#ifndef ALDRISE_FIRST_TOKEN_LOGPROBS_DEFINED
#define ALDRISE_FIRST_TOKEN_LOGPROBS_DEFINED
struct FirstTokenLogprobs {
    int32_t chosen_id = -1;
    float chosen_logprob = 0.0f;
    int num_top = 0; // 0..20
    int32_t top_ids[20]{};
    float top_logprobs[20]{};
    bool valid = false;
};
#endif

namespace batch {

// ----------------------------------------------------------------------------
// 0. Compile-time bounds
// ----------------------------------------------------------------------------
static constexpr int kMaxBatch          = 8;   // DSV41_MAX_BATCH = 1..8
static constexpr int kMaxDraftPerSlot   = 12;  // Wave 46: water-filling per-slot k cap
static constexpr int kMaxRowsPerSlot    = kMaxDraftPerSlot + 1; // anchor + drafts
static constexpr int kMaxPackedRows     = 64;  // Wave 52-A: hot packed verify width (v2_decode_moe::MaxM=128, tc_out=64)
static constexpr int kMaxPromptChunk    = 32768;
static constexpr int kDefaultSmallRows  = 16;  // B <= 4 row budget  -> k=5,4,3,3
static constexpr int kDefaultLargeRows  = 32;  // B >= 5 row budget  -> k=3
static constexpr int kServerMaxBatch    = kMaxBatch;

// StepControlCmd BEGIN flag (op=1) selecting the batch prefill path.
static constexpr int kCmdFlagBatchBegin = 32;

// BatchStepCmd wire identity / operation codes (new control type 5).
static constexpr uint32_t kBatchCmdMagic = 0x44535634u; // "DSV4"
static constexpr uint32_t kBatchOpStop    = 0;
static constexpr uint32_t kBatchOpDraft   = 2;  // Rank0 -> all: run per-slot drafts
static constexpr uint32_t kBatchOpDecode  = 3;  // Rank0 -> all: verify + commit
static constexpr uint32_t kBatchOpRetire  = 4;  // Rank0 -> all: retire banks
static constexpr uint32_t kBatchOpWarm    = 5;  // Rank0 -> all: restore warm prompt snapshot
static constexpr uint32_t kBatchOpPrefillPacked = 6; // Wave 37B: packed multi-slot short prefill
static constexpr uint32_t kBatchOpDraftAndDecode = 7; // Wave 50: fused draft+decode opcode
static constexpr uint32_t kBatchOpPrefillPackedChunk = 8; // Wave 70: packed multi-slot C4 chunk prefill

// Wave 50: flag in BatchStepCmd::pad[0] instructing all ranks to run
// lockstep post-commit batch_draft_worker for the next round (2->1 TCP/round).
static constexpr uint32_t kBatchCmdFlagPreDraftNext = 1u;

// FIX B: per-bank context capacity. Bank 0 owns the full --max-seq-len
// (up to 1,048,576); banks 1..max_batch-1 own at most this many positions.
static constexpr int kDefaultBatchSlotCap = 135168;

inline int batch_slot_cap_default() {
    static const int cap = [] {
        const char* e = std::getenv("DSV41_BATCH_SLOT_MAX_SEQ");
        int v = (e && e[0]) ? std::atoi(e) : kDefaultBatchSlotCap;
        if (v < 1024) v = kDefaultBatchSlotCap;
        return v;
    }();
    return cap;
}

// Wave 35: chunk cap while another stream is decoding (keeps C4 visible
// inter-token gap <= ~0.7 s). Cold prefill lane (decoding_count == 0) keeps
// the full prefill_chunk_rows for maximum throughput.
static constexpr int kDefaultInterleaveChunk = 16384;
inline int batch_interleave_chunk_default() {
    static const int v = [] {
        const char* e = std::getenv("DSV41_BATCH_INTERLEAVE_CHUNK");
        int x = (e && e[0]) ? std::atoi(e) : kDefaultInterleaveChunk;
        return x > 0 ? x : kDefaultInterleaveChunk;
    }();
    return v;
}

// Wave 35: single-stream B=1 remaining-budget helper (BUG 3).
// decode_loop counts the pre-emitted anchor as output token 0 when
// skip_first is true (batch_single_token_cb drops it), so the budget passed
// to decode_loop must add 1 for that dropped token.
inline int single_stream_budget(int max_tokens, int output_count, bool skip_first) {
    const int remaining = max_tokens - output_count;
    if (remaining <= 0) return 0;
    return remaining + (skip_first ? 1 : 0);
}

// Per-slot plan flags.
static constexpr int kPlanFlagUseDspark   = 1;
static constexpr int kPlanFlagUseDualSam  = 2;
static constexpr int kPlanFlagAdaptive    = 4;
static constexpr int kPlanFlagIgnoreEos   = 8;
static constexpr int kPlanFlagVerifyCut   = 16;
static constexpr int kPlanFlagDraftSvd    = 32;
static constexpr int kPlanFlagStartsInThink = 64;   // Wave 61-B: prompt ends inside open <think>
static constexpr int kPlanFlagPrefixCache  = 256; // packed prefill: save warm snapshot
static constexpr int kPlanFlagFirstChunk   = 512; // Wave 70: packed chunk prefill first chunk (reset bank)
static constexpr int kPlanFlagLastChunk    = 1024; // Wave 70: packed chunk prefill last chunk (sample anchor)

// ----------------------------------------------------------------------------
// 1. Lightweight request / streaming / metrics types
// ----------------------------------------------------------------------------
struct SamplingConfig {
    int      max_tokens = 256;
    bool     ignore_eos = false;
    int      eos_token_id = 1;
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    int      top_k = 0;
    uint64_t seed = 0;
    int      min_draft = 1;
    int      max_draft = 12;
    bool     use_dspark = true;
    bool     use_dual_sam = true;
    bool     adaptive_draft = true;
    float    confidence_threshold = 0.35f;
    bool     prefix_cache = true;
    int      fork_depth = 0;
    bool     verify_cut = false;
    bool     draft_svd = false;
    bool     echo_logprobs = false;
    int      chat_top_logprobs = -1; // -1 = off, 0..20 = exact first-token logprob + top-K
    bool     starts_in_think = false;
    int      max_think_tokens = 0;   // > 0 = per-request reasoning token cap
    std::string cache_salt;
};
using RequestConfig = SamplingConfig;

struct BatchMetrics {
    int    prompt_tokens = 0;
    int    output_tokens = 0;
    int    decode_rounds = 0;
    int    drafted_tokens = 0;
    int    accepted_tokens = 0;
    int    sam_hits = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double tokenize_ms = 0.0;
    double cache_prepare_ms = 0.0;
    int    prefix_cached_tokens = 0;
};

enum RequestState : int {
    kReqQueued = 0,
    kReqPrefilling = 1,
    kReqDecoding = 2,
    kReqDone = 3,
    kReqFailed = 4,
};

// One HTTP generation request.  Connection thread(s) wait on cv / token_queue
// while the scheduler thread pushes tokens; there is NO cross-stream mutex.
struct Request {
    uint64_t id = 0;
    std::vector<int32_t> prompt_ids;
    SamplingConfig cfg;
    BatchMetrics metrics;

    // Scheduler-owned fields (only the engine thread mutates them).
    std::atomic<int> state{int(kReqQueued)};
    int bank = -1;
    bool exclusive = false;    // FIX A: run via single-stream generate() (T>0 / echo_logprobs / warm hit)
    int prompt_len = 0;
    int prefill_next = 0;      // next prompt token index to prefill
    int pos = 0;               // absolute position of current anchor token
    int anchor_pos = 0;        // pos - 1 (DSpark tap position)
    int32_t anchor = -1;       // first sampled token (emitted at admission)
    int output_count = 0;      // tokens handed to the client so far
    bool anchor_emitted = false;
    int rounds = 0;
    int last_plan_k = 0;

    // Virtual/real timestamps (milliseconds) for telemetry and gap math.
    int64_t enqueue_ms = 0;
    int64_t admit_ms = 0;
    int64_t prefill_done_ms = 0;
    int64_t finish_ms = 0;
    std::vector<int64_t> token_times_ms; // one entry per emitted token

    // Streaming queue.
    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> token_queue;
    std::vector<int32_t> emitted_tokens; // capture for non-streaming JSON
    bool finished = false;
    bool failed = false;
    bool finish_notified = false;
    std::string finish_reason;           // "stop" | "length" | "cancel"
    std::atomic<bool> cancel_requested{false};
    // FIX A: exact prompt_logprobs produced by the exclusive single-stream path.
    std::vector<float> prompt_logprobs;
    // Wave 61-B: exact first-token logprobs produced by the exclusive single-stream path.
    FirstTokenLogprobs first_logprobs;

    void push_token(int32_t tok, int64_t t_ms) {
        std::lock_guard<std::mutex> lk(mu);
        token_queue.push_back(tok);
        emitted_tokens.push_back(tok);
        token_times_ms.push_back(t_ms);
        cv.notify_all();
    }

    // Wave 50: emit an entire verified round under ONE lock + ONE futex wakeup.
    void push_tokens_batch(const int32_t* toks, int n, int64_t t_ms) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < n; ++i) {
            token_queue.push_back(toks[i]);
            emitted_tokens.push_back(toks[i]);
            token_times_ms.push_back(t_ms);
        }
        cv.notify_one();
    }

    // Drain all currently queued tokens into `out` with a single wait.
    bool wait_tokens(std::vector<int32_t>& out, int timeout_ms = 50) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            return !token_queue.empty() || finished || failed;
        });
        if (token_queue.empty()) return false;
        while (!token_queue.empty()) {
            out.push_back(token_queue.front());
            token_queue.pop_front();
        }
        return true;
    }

    // Non-blocking drain of all currently queued tokens.
    void drain_tokens(std::vector<int32_t>& out) {
        std::lock_guard<std::mutex> lk(mu);
        while (!token_queue.empty()) {
            out.push_back(token_queue.front());
            token_queue.pop_front();
        }
    }

    // Block until a token arrives or the request finishes/cancels.
    // Returns true with a token; false when finished and queue empty.
    bool wait_token(int32_t& tok, int timeout_ms = 50) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            return !token_queue.empty() || finished || failed;
        });
        if (!token_queue.empty()) {
            tok = token_queue.front();
            token_queue.pop_front();
            return true;
        }
        return false;
    }

    bool is_finished() const {
        std::lock_guard<std::mutex> lk(mu);
        return finished || failed;
    }

    void finish(const char* reason, bool fail, int64_t t_ms) {
        {
            std::lock_guard<std::mutex> lk(mu);
            // Optional offline parity receipt includes the true HTTP stream,
            // even across interruptions, batch resizing and solo drains.
            static const bool trace_ids = [] {
                const char* v = std::getenv("DSV41_BATCH_TRACE_IDS");
                return v && std::atoi(v) != 0;
            }();
            if (trace_ids && !finished) {
                uint64_t key = 14695981039346656037ULL;
                for (int32_t tok : prompt_ids) key = (key ^ uint32_t(tok)) * 1099511628211ULL;
                std::string ids;
                for (int32_t tok : emitted_tokens) ids += " " + std::to_string(tok);
                std::fprintf(stderr, "[BATCH_IDS] prompt=%016llx len=%zu bank=%d%s\n",
                             (unsigned long long)key, prompt_ids.size(), bank, ids.c_str());
            }
            finished = true;
            failed = fail;
            finish_reason = fail ? "error" : (reason ? reason : "stop");
            finish_ms = t_ms;
            cv.notify_all();
        }
        state.store(fail ? int(kReqFailed) : int(kReqDone), std::memory_order_release);
    }

    bool cancelled() const { return cancel_requested.load(std::memory_order_acquire); }
    void cancel() { cancel_requested.store(true, std::memory_order_release); }

    // Max gap between consecutive token emissions (and from admission to first).
    int64_t max_visible_gap_ms() const {
        if (token_times_ms.empty()) return 0;
        int64_t worst = token_times_ms.front() - admit_ms;
        for (size_t i = 1; i < token_times_ms.size(); ++i)
            worst = std::max(worst, token_times_ms[i] - token_times_ms[i - 1]);
        return worst;
    }
};

using RequestPtr = std::shared_ptr<Request>;

// ----------------------------------------------------------------------------
// 2. Multi-producer single-consumer request queue (HTTP threads -> engine)
// ----------------------------------------------------------------------------
class RequestQueue {
public:
    void push(RequestPtr r) {
        if (!r) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) return;
            q_.push_back(std::move(r));
            approx_size_.store(q_.size(), std::memory_order_release);
        }
        cv_.notify_one();
    }

    RequestPtr try_pop() {
        std::lock_guard<std::mutex> lk(mu_);
        if (q_.empty()) return nullptr;
        RequestPtr r = std::move(q_.front());
        q_.pop_front();
        approx_size_.store(q_.size(), std::memory_order_release);
        return r;
    }

    // Wave 37B: pop up to max_n consecutive non-exclusive short requests from
    // the queue front that fit the supplied free banks and total token budget.
    // Returns 0 (and pops nothing) unless at least two requests qualify.
    template <class PickBank>
    int pop_packed_short(int max_n, int max_prompt, int max_total,
                         std::vector<int> free_banks,
                         std::vector<RequestPtr>& out_reqs,
                         std::vector<int>& out_banks,
                         PickBank pick_bank) {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_n < 2 || q_.empty()) return 0;
        std::vector<int> banks;
        std::vector<RequestPtr> chosen;
        int total = 0;
        auto fb = free_banks;
        for (size_t i = 0; i < q_.size() && int(chosen.size()) < max_n; ++i) {
            const RequestPtr& r = q_[i];
            if (!r || r->exclusive) break;
            const int L = int(r->prompt_ids.size());
            // Below four tokens not every TP4 rank owns a row. Keep the
            // checkpoint (<=16) and the two solo MoE dispatches separate.
            if (L <= 16 || L > max_prompt || total + L > max_total) break;
            if (!chosen.empty() && (L > 64) != (chosen.front()->prompt_ids.size() > 64))
                break;
            const int idx = pick_bank(*r, fb);
            if (idx < 0) break;
            banks.push_back(fb[size_t(idx)]);
            fb.erase(fb.begin() + idx);
            chosen.push_back(r);
            total += L;
        }
        if (chosen.size() < 2) return 0;
        q_.erase(q_.begin(), q_.begin() + std::ptrdiff_t(chosen.size()));
        approx_size_.store(q_.size(), std::memory_order_release);
        for (auto& r : chosen) out_reqs.push_back(std::move(r));
        for (int b : banks) out_banks.push_back(b);
        return int(chosen.size());
    }

    // Wave 70: pop 2..max_n consecutive non-exclusive chunk-eligible requests
    // (prompt_len in (min_prompt, max_prompt]) from the queue front for cross-slot
    // packed 8K/5.3K chunk prefill (staggered C4). Returns 0 unless >= 2 qualify.
    template <class PickBank>
    int pop_packed_chunk_admit(int max_n, int min_prompt, int max_prompt,
                               std::vector<int> free_banks,
                               std::vector<RequestPtr>& out_reqs,
                               std::vector<int>& out_banks,
                               PickBank pick_bank) {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_n < 2 || q_.empty()) return 0;
        std::vector<int> banks;
        std::vector<RequestPtr> chosen;
        auto fb = free_banks;
        for (size_t i = 0; i < q_.size() && int(chosen.size()) < max_n; ++i) {
            const RequestPtr& r = q_[i];
            if (!r || r->exclusive) break;
            const int L = int(r->prompt_ids.size());
            if (L <= min_prompt || L > max_prompt) break;
            const int idx = pick_bank(*r, fb);
            if (idx < 0) break;
            banks.push_back(fb[size_t(idx)]);
            fb.erase(fb.begin() + idx);
            chosen.push_back(r);
        }
        if (chosen.size() < 2) return 0;
        q_.erase(q_.begin(), q_.begin() + std::ptrdiff_t(chosen.size()));
        approx_size_.store(q_.size(), std::memory_order_release);
        for (auto& r : chosen) out_reqs.push_back(std::move(r));
        for (int b : banks) out_banks.push_back(b);
        return int(chosen.size());
    }

    // Wait for a request or close/timeout.  Returns false on timeout or close.
    bool wait_pop(RequestPtr& out, int timeout_ms, const std::atomic<bool>* stop) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            return closed_ || !q_.empty() || (stop && stop->load(std::memory_order_acquire));
        });
        if (!q_.empty()) {
            out = std::move(q_.front());
            q_.pop_front();
            approx_size_.store(q_.size(), std::memory_order_release);
            return true;
        }
        return false;
    }

    // Peek at the queue head without popping (exclusive / warm-hit routing).
    RequestPtr peek() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.empty() ? RequestPtr{} : q_.front();
    }

    // Non-blocking peek: does a queued request exist? (Lock-free!)
    bool has_pending() const {
        return approx_size_.load(std::memory_order_acquire) != 0;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.size();
    }

    bool empty() const { return size() == 0; }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    void reopen() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = false;
    }

    bool closed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return closed_;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        q_.clear();
        approx_size_.store(0, std::memory_order_release);
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<RequestPtr> q_;
    std::atomic<size_t> approx_size_{0};
    bool closed_ = false;
};

// ----------------------------------------------------------------------------
// 3. Compact lockstep TP broadcast command (new ctrl type 5)
// ----------------------------------------------------------------------------
// Wave 50: heterogeneous batch tree metadata (topological: 0 <= parent[r] < r).
struct SlotTreeNode {
    int32_t token = 0;      // draft token (row 0 = anchor, ignored by verifier)
    int8_t  parent = -1;    // -1 for root (r==0), else 0 <= parent < r
    int8_t  depth = 0;      // 0 for root; pos(r) = a.pos + depth
};

struct SlotTreeMeta {
    uint8_t  n_nodes = 0;                       // 0 = linear chain, == rows = tree
    int8_t   parent[kMaxRowsPerSlot] = {};      // -1 for node 0
    int8_t   depth[kMaxRowsPerSlot]  = {};      // 0 for node 0
    uint16_t anc_mask[kMaxRowsPerSlot] = {};    // bit j set iff j is ancestor of r (or j==r)

    void set_linear(int rows) {
        if (rows < 0) rows = 0;
        if (rows > kMaxRowsPerSlot) rows = kMaxRowsPerSlot;
        n_nodes = uint8_t(rows);
        for (int r = 0; r < rows; ++r) {
            parent[r] = int8_t(r - 1);
            depth[r] = int8_t(r);
            anc_mask[r] = uint16_t((1u << (r + 1)) - 1u);
        }
        for (int r = rows; r < kMaxRowsPerSlot; ++r) {
            parent[r] = 0;
            depth[r] = 0;
            anc_mask[r] = 0;
        }
    }

    void recompute_anc_mask() {
        const int n = std::min(int(n_nodes), kMaxRowsPerSlot);
        for (int r = 0; r < n; ++r) {
            const int p = int(parent[r]);
            if (p < 0 || p >= r) {
                parent[r] = -1;
                depth[r] = 0;
                anc_mask[r] = uint16_t(1u << r);
            } else {
                depth[r] = int8_t(int(depth[p]) + 1);
                anc_mask[r] = uint16_t(anc_mask[p] | uint16_t(1u << r));
            }
        }
        for (int r = n; r < kMaxRowsPerSlot; ++r) anc_mask[r] = 0;
    }

    bool valid_for_rows(int rows) const {
        if (n_nodes != uint8_t(rows) || rows < 1 || rows > kMaxRowsPerSlot) return false;
        if (parent[0] != -1 || depth[0] != 0) return false;
        for (int r = 1; r < rows; ++r) {
            const int p = int(parent[r]);
            if (p < 0 || p >= r) return false;
            if (int(depth[r]) != int(depth[p]) + 1) return false;
        }
        return true;
    }
};

struct alignas(32) BatchSlotPlan {
    int32_t active = 0;        // 1 if slot participates in this round
    int32_t bank = -1;         // active KV/NSA/Engram bank 0..7
    int32_t pos = 0;           // absolute position of anchor token
    int32_t rows = 1;          // padded rows = 1 + k_uniform
    int32_t valid_drafts = 0;  // usable draft rows (<= rows-1)
    int32_t anchor_token = -1; // row 0 token
    int32_t draft_tokens[kMaxDraftPerSlot] = {};
    int32_t row_offset = 0;    // packed global row offset
    int32_t min_draft = 1;
    int32_t max_draft = 12;
    int32_t fork_depth = 0;
    int32_t flags = 0;         // kPlanFlag*
    int32_t reserved = 0;
    uint64_t seed = 0;
    float    temperature = 0.0f;
    float    top_p = 1.0f; // 0.0f or >= 1.0f means unrestricted (1.0f)
    // Packed SlotTreeMeta replacing int32_t reserved2[8] (exact 32 bytes!).
    uint8_t tree_n_nodes = 0;                  // 0 = linear chain, == rows = tree
    int8_t  tree_parent[kMaxRowsPerSlot] = {}; // -1 for root (0), else 0 <= p < r
    int8_t  tree_depth[kMaxRowsPerSlot]  = {}; // 0 for root
    uint8_t tree_pad[1] = {};
    int32_t top_k = 0;                         // 0 = unrestricted
};
static_assert(sizeof(BatchSlotPlan) == 160, "BatchSlotPlan wire size must stay 160 bytes");

struct alignas(64) BatchStepCmd {
    uint32_t magic = kBatchCmdMagic;
    uint32_t op = kBatchOpStop;
    uint32_t epoch = 0;
    uint32_t n_slots = 0;
    int32_t  total_rows = 0;
    int32_t  stop_flag = 0;
    int32_t  pad[10] = {};
    BatchSlotPlan slots[kMaxBatch];
    uint32_t crc = 0;
};

static_assert(sizeof(BatchSlotPlan) <= 160, "BatchSlotPlan must stay compact");
static_assert(sizeof(BatchStepCmd) <= 1536, "BatchStepCmd must stay a small TCP control msg");

inline uint32_t batch_crc32(const void* data, size_t nbytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < nbytes; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

inline void finalize_batch_cmd(BatchStepCmd& cmd) {
    cmd.magic = kBatchCmdMagic;
    cmd.crc = 0;
    cmd.crc = batch_crc32(&cmd, offsetof(BatchStepCmd, crc));
}

inline bool validate_batch_cmd(const BatchStepCmd& cmd) {
    if (cmd.magic != kBatchCmdMagic) return false;
    if (cmd.n_slots > uint32_t(kMaxBatch)) return false;
    if (cmd.total_rows < 0 || cmd.total_rows > kMaxPackedRows) return false;
    if (cmd.op == kBatchOpDecode || cmd.op == kBatchOpDraft || cmd.op == kBatchOpDraftAndDecode) {
        for (uint32_t i = 0; i < cmd.n_slots && i < uint32_t(kMaxBatch); ++i) {
            const BatchSlotPlan& p = cmd.slots[i];
            if (!p.active) continue;
            if (p.rows < 1 || p.rows > kMaxRowsPerSlot) return false;
            if (p.valid_drafts < 0 || p.valid_drafts > kMaxDraftPerSlot) return false;
            if (p.row_offset < 0 || p.row_offset + p.rows > kMaxPackedRows) return false;
            if (p.tree_n_nodes != 0 && p.tree_n_nodes != uint8_t(p.rows)) return false;
        }
    }
    const uint32_t want = batch_crc32(&cmd, offsetof(BatchStepCmd, crc));
    return want == cmd.crc;
}

inline std::vector<uint8_t> serialize_batch_cmd(const BatchStepCmd& cmd) {
    std::vector<uint8_t> out(sizeof(BatchStepCmd));
    std::memcpy(out.data(), &cmd, sizeof(BatchStepCmd));
    return out;
}

inline bool deserialize_batch_cmd(const uint8_t* data, size_t nbytes, BatchStepCmd& out) {
    if (!data || nbytes != sizeof(BatchStepCmd)) return false;
    std::memcpy(&out, data, sizeof(BatchStepCmd));
    return validate_batch_cmd(out);
}

// ----------------------------------------------------------------------------
// 4. Scheduler state / configuration / deterministic packing plan
// ----------------------------------------------------------------------------
struct SchedulerConfig {
    int max_batch = kMaxBatch;
    int max_packed_rows = kMaxPackedRows;
    int small_b_row_budget = kDefaultSmallRows;
    int large_b_row_budget = kDefaultLargeRows;
    int max_k_batch = 5; // B <= 4 default cap (capacity kMaxDraftPerSlot=6 via DSV41_BATCH_K)
    int max_k_large_b = 3;              // B >= 5 cap (3)
    int max_seq_len = 135168;
    // FIX B: banks 1..max_batch-1 cap (bank 0 always gets max_seq_len).
    int batch_slot_cap = kDefaultBatchSlotCap;
    int prefill_chunk_rows = kMaxPromptChunk;
    int interleave_chunk_rows = kDefaultInterleaveChunk; // cap when decoding_count() > 0
    bool single_stream_fast_path = true; // B_active == 1 uses untouched decode_loop
    bool interleave_prefill_chunks = true;
    // Wave 37B: batch >=2 queued short prompts into one packed prefill pass.
    bool packed_short_prefill = true;
    int packed_short_max_prompt = 1024;
    int packed_short_max_total = 2048;
    // Wave 70: cross-slot packed chunk prefill for staggered C4 (opt-in by engine).
    bool packed_chunk_prefill = false;
    int packed_chunk_max_total = 16384;
    int packed_chunk_max_slots = 3;
    int packed_chunk_max_prompt = 65536;
};

struct PackedShortPlan {
    int n = 0;
    int banks[kMaxBatch] = {};
    int lens[kMaxBatch] = {};
    int chunk_start[kMaxBatch] = {};
    int prompt_lens[kMaxBatch] = {};
    bool first_chunk[kMaxBatch] = {};
    bool last_chunk[kMaxBatch] = {};
    RequestPtr reqs[kMaxBatch];
};

// Uniform padded draft width for the active batch.  B=2..4 use the 16-row
// budget (k=5,4,3,3 -> 12,15,16,16 rows); B=5..8 use the 32-row budget with
// k capped at 3 (20,24,28,32 rows).  B=1 is the untouched fast path.
// Wave 35: DSV41_BATCH_K="k2,k3,...,k8" (or a single value for all B>=2;
// 0 disables drafting for that batch width). Parsed once.
inline const std::vector<int>& batch_k_overrides() {
    static const std::vector<int> vals = [] {
        std::vector<int> v;
        const char* e = std::getenv("DSV41_BATCH_K");
        if (!e || !e[0]) return v;
        const char* p = e;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == '\t') ++p;
            if (!*p) break;
            char* end = nullptr;
            long x = std::strtol(p, &end, 10);
            if (end == p) break;
            v.push_back(int(x));
            p = end;
        }
        return v;
    }();
    return vals;
}

inline int batch_k_override(int active_count) {
    if (active_count < 2) return -1;
    const auto& v = batch_k_overrides();
    if (v.empty()) return -1;
    if (v.size() == 1) return v[0];
    int idx = active_count - 2;
    if (idx < 0) idx = 0;
    if (idx >= int(v.size())) idx = int(v.size()) - 1;
    return v[size_t(idx)];
}

// Wave 37B: DSV41_BATCH_K_TABLE="k2,k3,...,k8" selects a per-width table
// (e.g. "3,3,3,2,2,2,2") for live A/B sweeps without recompiling. The
// single-value DSV41_BATCH_K override still wins when set.
inline const std::vector<int>& batch_k_table_overrides() {
    static const std::vector<int> vals = [] {
        std::vector<int> v;
        const char* e = std::getenv("DSV41_BATCH_K_TABLE");
        if (!e || !e[0]) return v;
        const char* p = e;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == '\t') ++p;
            if (!*p) break;
            char* end = nullptr;
            long x = std::strtol(p, &end, 10);
            if (end == p) break;
            v.push_back(int(x));
            p = end;
        }
        return v;
    }();
    return vals;
}

inline int batch_k_table_override(int active_count) {
    if (active_count < 2) return -1;
    const auto& v = batch_k_table_overrides();
    if (v.empty()) return -1;
    int idx = active_count - 2;
    if (idx < 0) idx = 0;
    if (idx >= int(v.size())) idx = int(v.size()) - 1;
    return v[size_t(idx)];
}

inline int choose_batch_k(int active_count, const SchedulerConfig& cfg) {
    if (active_count <= 0) return 0;
    if (active_count == 1) {
        int k = cfg.small_b_row_budget - 1;
        k = std::max(1, std::min(k, cfg.max_k_batch));
        while (k > 0 && (1 + k) > cfg.max_packed_rows) --k;
        return k;
    }
    // Wave 36: measured GB10 40L uniform-routing scalar MoE grows ~linearly in
    // rows while tau(k) is sublinear, so the throughput-maximizing draft width
    // collapses from the old 3..5 table to k=2 for every B=2..8
    // (DSV41_BATCH_K still overrides per B; 0 disables drafting).
    //   uniform: B=4 k2 113 tok/s vs k3 103 / k5 94
    //   corr-pool: B=4 k2 192 tok/s vs k3 205 / k5 181
    static const int kDefaultByB[9] = {0, 5, 2, 2, 2, 2, 2, 2, 2};
    const bool small = active_count <= 4;
    const int cap = std::min(cfg.max_k_batch,
                             small ? cfg.max_k_batch : cfg.max_k_large_b);
    int k = (active_count >= 2 && active_count <= 8)
                ? kDefaultByB[active_count]
                : std::max(1, cfg.large_b_row_budget / active_count - 1);
    if (k > cap) k = cap;
    const int tv = batch_k_table_override(active_count);
    if (tv >= 0) k = std::min(tv, kMaxDraftPerSlot);
    const int ov = batch_k_override(active_count);
    if (ov >= 0) k = std::min(ov, kMaxDraftPerSlot);
    while (k > 0 && active_count * (1 + k) > cfg.max_packed_rows) --k;
    if (k < 0) k = 0;
    return k;
}

struct SlotState {
    bool active = false;
    int bank = -1;
    RequestPtr req;
    bool prefilling = false;
    int prefill_next = 0;      // next prompt token index
    int rows_per_slot = 0;     // padded rows in last/current plan
    int valid_drafts = 0;
    int pos = 0;               // absolute position of anchor token
    int anchor_pos = 0;        // pos - 1
    int32_t anchor = -1;
    bool anchor_emitted = false;
    int rounds = 0;
    int64_t last_round_ms = 0;
};

struct SlotDecodePlan {
    int bank = -1;
    RequestPtr req;
    int rows = 1;          // padded rows (1 + k_uniform)
    int valid_drafts = 0;  // usable draft rows for acceptance walk
    int row_offset = 0;    // packed global row offset
    int pos = 0;           // anchor position
    int32_t anchor = -1;
    int32_t draft_tokens[kMaxDraftPerSlot] = {};
    uint64_t seed = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    int min_draft = 1;
    int max_draft = 12;
    int fork_depth = 0;
    int flags = 0;
    int eos_token_id = 1;
    bool ignore_eos = false;
    bool anchor_emitted = true; // false when resuming from a paused B=1 loop
    int output_budget_remaining = 0;
    int max_think_tokens = 0;
    SlotTreeMeta tree;          // Wave 50: optional heterogeneous tree topology
};

struct BatchDecodePlan {
    uint32_t epoch = 0;
    int n_slots = 0;
    int total_rows = 0;
    int k_uniform = 0;
    std::vector<SlotDecodePlan> slots;
};

struct DecodeOutcome {
    int bank = -1;
    int accepted_rows = 0;            // 1..rows (committed model rows)
    int32_t accepted_tokens[kMaxRowsPerSlot] = {};
    int32_t bonus_token = -1;         // target top1 after accepted chain
    std::vector<int32_t> emitted;     // tokens actually streamed this round
    bool stop = false;
    bool eos_stop = false;
    std::string finish_reason = "stop";
};

struct AdmitDecision {
    bool ok = false;
    int bank = -1;
    int chunk_start = 0;
    int chunk_rows = 0;
    bool last_chunk = false;
};

struct RoundDecision {
    enum Kind { kIdle, kAdmitChunk, kSingleStreamDecode, kBatchDecode, kExclusiveRun, kAdmitPackedShort, kAdmitPackedChunk } kind = kIdle;
    RequestPtr req;          // kExclusiveRun: dequeued exclusive request
    int bank = -1;
    int chunk_start = 0;
    int chunk_rows = 0;
    bool last_chunk = false;
    bool first_chunk = false;   // Wave 62: true on admission chunk (even when chunk_start > 0)
    int prefix_source = 0;      // Wave 62: prefix::cold / prefix::prompt / prefix::live
    BatchDecodePlan plan;
    PackedShortPlan packed;
};

// Pure deterministic layout + accept-walk helpers (also used by unit tests).
inline int plan_valid_drafts(const Request& req, int k_uniform, int max_seq_len,
                             int pos, int max_draft_cfg, bool anchor_emitted = true) {
    if (k_uniform <= 0) return 0;
    const int remaining = req.cfg.max_tokens - req.output_count;
    if (remaining <= 0) return 0;
    // Bonus token is always streamed after the accept walk, so reserve 1;
    // reserve one more for the anchor when resuming from a paused B=1 loop.
    const int budget = std::max(0, remaining - 1 - (anchor_emitted ? 0 : 1));
    const int ctx_room = std::max(0, max_seq_len - 1 - pos);
    int v = std::min({k_uniform, max_draft_cfg, budget, ctx_room});
    return std::max(0, v);
}

// Greedy linear-chain acceptance walk.  `top1` points to row_offset entries:
// top1[r] is the target top-1 token of packed row r.  Row 0 is the anchor
// (always accepted); draft row i (1..valid_drafts) is accepted iff the target
// top-1 of row i-1 equals the planned token at row i.
inline DecodeOutcome verify_linear_slot(const SlotDecodePlan& sp,
                                        const int32_t* top1_rows) {
    DecodeOutcome out;
    out.bank = sp.bank;
    out.accepted_tokens[0] = sp.anchor;
    int cur = 0;
    const int max_acc_rows = 1 + std::max(0, std::min(sp.valid_drafts, sp.rows - 1));
    while (cur + 1 < max_acc_rows) {
        const int32_t target = top1_rows[cur];
        if (target != sp.draft_tokens[cur]) break;
        ++cur;
        out.accepted_tokens[cur] = sp.draft_tokens[cur - 1];
    }
    out.accepted_rows = cur + 1;
    out.bonus_token = top1_rows[cur];
    return out;
}

// Wave 50: 100% lossless greedy tree verifier (identical target distribution
// to linear M=1). Guarantees depth[out_row_ids[k]] == k for every accepted row.
// When `tr.n_nodes != sp.rows` (or topology is invalid), falls back cleanly to
// the linear chain parent[r] = r - 1.
inline DecodeOutcome verify_tree_slot(const SlotDecodePlan& sp,
                                      const SlotTreeMeta& tr,
                                      const int32_t* top1_rows,
                                      int32_t* out_row_ids) {
    DecodeOutcome o{};
    o.bank = sp.bank;
    o.accepted_rows = 1;
    o.accepted_tokens[0] = sp.anchor;
    if (out_row_ids) out_row_ids[0] = 0;
    const bool use_tree = tr.valid_for_rows(sp.rows);
    const int max_node = std::min(sp.rows, 1 + std::max(0, std::min(sp.valid_drafts, sp.rows - 1)));
    int cur = 0;
    for (;;) {
        const int32_t target_tok = top1_rows[cur];
        int match_child = -1;
        for (int r = cur + 1; r < max_node; ++r) {
            const int p = use_tree ? int(tr.parent[r]) : (r - 1);
            if (p == cur && sp.draft_tokens[r - 1] == target_tok) {
                match_child = r;
                break;
            }
        }
        if (match_child < 0) {
            o.bonus_token = target_tok;
            break;
        }
        o.accepted_tokens[o.accepted_rows] = target_tok;
        if (out_row_ids) out_row_ids[o.accepted_rows] = match_child;
        ++o.accepted_rows;
        cur = match_child;
    }
    return o;
}

// Emit the accepted drafts + bonus token into the request, honoring EOS and
// max_tokens.  Mutates req output_count / token queue and fills outcome stop.
inline void emit_outcome_to_request(const SlotDecodePlan& sp, DecodeOutcome& o,
                                    Request& req, int64_t t_ms) {
    (void)sp;
    auto emit_one = [&](int32_t tok) -> bool {
        if (!req.cfg.ignore_eos && tok == req.cfg.eos_token_id) {
            o.stop = true;
            o.eos_stop = true;
            o.finish_reason = "stop";
            return false;
        }
        if (req.output_count >= req.cfg.max_tokens) {
            o.stop = true;
            o.finish_reason = "length";
            return false;
        }
        req.push_token(tok, t_ms);
        req.output_count++;
        o.emitted.push_back(tok);
        if (req.output_count >= req.cfg.max_tokens) {
            o.stop = true;
            o.finish_reason = "length";
            return false;
        }
        return true;
    };
    if (!sp.anchor_emitted) {
        if (!emit_one(o.accepted_tokens[0])) return;
    }
    for (int i = 1; i < o.accepted_rows; ++i) {
        if (!emit_one(o.accepted_tokens[i])) return;
    }
    if (!o.stop) {
        if (!emit_one(o.bonus_token)) return;
    }
}

// Emit the first sampled anchor immediately after prefill completes.
inline void emit_first_anchor_slot(const SlotDecodePlan& sp, Request& req,
                                   int64_t t_ms, bool& retired,
                                   std::string& reason) {
    retired = false;
    reason = "stop";
    if (!req.cfg.ignore_eos && sp.anchor == req.cfg.eos_token_id) {
        req.finish_reason = "stop";
        retired = true;
        return;
    }
    if (req.output_count < req.cfg.max_tokens) {
        req.push_token(sp.anchor, t_ms);
        req.output_count++;
    }
    if (req.output_count >= req.cfg.max_tokens) {
        req.finish_reason = "length";
        reason = "length";
        retired = true;
    }
}

// Build a BatchSlotPlan (draft phase: draft tokens empty) from slot plan.
inline BatchSlotPlan make_slot_plan(const SlotDecodePlan& sp) {
    BatchSlotPlan p;
    p.active = 1;
    p.bank = sp.bank;
    p.pos = sp.pos;
    p.rows = sp.rows;
    p.valid_drafts = sp.valid_drafts;
    p.anchor_token = sp.anchor;
    for (int i = 0; i < kMaxDraftPerSlot; ++i) p.draft_tokens[i] = sp.draft_tokens[i];
    p.row_offset = sp.row_offset;
    p.min_draft = sp.min_draft;
    p.max_draft = sp.max_draft;
    p.fork_depth = sp.fork_depth;
    p.flags = sp.flags;
    p.reserved = sp.max_think_tokens;
    p.seed = sp.seed;
    p.temperature = sp.temperature;
    p.top_p = sp.top_p;
    p.top_k = sp.top_k;
    p.tree_n_nodes = sp.tree.n_nodes;
    if (sp.tree.n_nodes > 0 && sp.tree.n_nodes <= kMaxRowsPerSlot) {
        for (int r = 0; r < kMaxRowsPerSlot; ++r) {
            p.tree_parent[r] = sp.tree.parent[r];
            p.tree_depth[r] = sp.tree.depth[r];
        }
    }
    return p;
}

inline BatchStepCmd make_draft_cmd(const BatchDecodePlan& plan, uint32_t epoch) {
    BatchStepCmd cmd{};
    cmd.magic = kBatchCmdMagic;
    cmd.op = kBatchOpDraft;
    cmd.epoch = epoch;
    cmd.n_slots = uint32_t(plan.n_slots);
    cmd.total_rows = plan.total_rows;
    for (int i = 0; i < plan.n_slots && i < kMaxBatch; ++i)
        cmd.slots[i] = make_slot_plan(plan.slots[size_t(i)]);
    finalize_batch_cmd(cmd);
    return cmd;
}

inline BatchStepCmd make_decode_cmd(const BatchDecodePlan& plan, uint32_t epoch,
                                    const std::vector<std::array<int32_t, kMaxDraftPerSlot>>& drafts,
                                    const std::vector<int>& valid_drafts) {
    BatchStepCmd cmd{};
    cmd.magic = kBatchCmdMagic;
    cmd.op = kBatchOpDecode;
    cmd.epoch = epoch;
    cmd.n_slots = uint32_t(plan.n_slots);
    cmd.total_rows = plan.total_rows;
    for (int i = 0; i < plan.n_slots && i < kMaxBatch; ++i) {
        cmd.slots[i] = make_slot_plan(plan.slots[size_t(i)]);
        if (size_t(i) < drafts.size()) {
            for (int j = 0; j < kMaxDraftPerSlot; ++j)
                cmd.slots[i].draft_tokens[j] = drafts[size_t(i)][size_t(j)];
        }
        if (size_t(i) < valid_drafts.size())
            cmd.slots[i].valid_drafts = valid_drafts[size_t(i)];
    }
    finalize_batch_cmd(cmd);
    return cmd;
}

// Rebuild the Rank-0 layout from a broadcast decode command (Ranks 1..3).
inline BatchDecodePlan plan_from_decode_cmd(const BatchStepCmd& cmd) {
    BatchDecodePlan plan;
    plan.epoch = cmd.epoch;
    plan.n_slots = int(cmd.n_slots);
    plan.total_rows = cmd.total_rows;
    int off = 0;
    for (int i = 0; i < plan.n_slots && i < kMaxBatch; ++i) {
        const BatchSlotPlan& p = cmd.slots[i];
        if (!p.active) continue;
        SlotDecodePlan sp;
        sp.bank = p.bank;
        sp.rows = p.rows;
        sp.valid_drafts = p.valid_drafts;
        sp.row_offset = p.row_offset;
        sp.pos = p.pos;
        sp.anchor = p.anchor_token;
        for (int j = 0; j < kMaxDraftPerSlot; ++j) sp.draft_tokens[j] = p.draft_tokens[j];
        sp.seed = p.seed;
        sp.temperature = p.temperature;
        sp.top_p = (p.top_p > 0.0f && p.top_p <= 1.0f) ? p.top_p : 1.0f;
        sp.top_k = std::max(0, p.top_k);
        sp.min_draft = p.min_draft;
        sp.max_draft = p.max_draft;
        sp.fork_depth = p.fork_depth;
        sp.flags = p.flags;
        sp.max_think_tokens = p.reserved;
        sp.eos_token_id = 1;
        sp.ignore_eos = (p.flags & kPlanFlagIgnoreEos) != 0;
        if (p.tree_n_nodes == uint8_t(p.rows) && p.rows >= 1 && p.rows <= kMaxRowsPerSlot) {
            sp.tree.n_nodes = p.tree_n_nodes;
            for (int r = 0; r < kMaxRowsPerSlot; ++r) {
                sp.tree.parent[r] = p.tree_parent[r];
                sp.tree.depth[r] = p.tree_depth[r];
            }
            sp.tree.recompute_anc_mask();
            if (!sp.tree.valid_for_rows(p.rows)) sp.tree = SlotTreeMeta{};
        }
        off += p.rows;
        plan.slots.push_back(sp);
    }
    if (plan.total_rows != off) plan.total_rows = off;
    return plan;
}

// Stable 64-bit signature of the packed row layout (active banks, rows,
// offsets) used as the batch CUDA-graph capture cache key.
inline uint64_t layout_signature(const BatchDecodePlan& plan) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(uint64_t(plan.n_slots));
    mix(uint64_t(plan.total_rows));
    for (const auto& sp : plan.slots) {
        mix(uint64_t(uint32_t(sp.bank)));
        mix(uint64_t(uint32_t(sp.rows)));
        mix(uint64_t(uint32_t(sp.row_offset)));
    }
    return h;
}

// ----------------------------------------------------------------------------
// 5. BatchScheduler: deterministic Rank-0 policy
// ----------------------------------------------------------------------------
class BatchScheduler {
public:
    explicit BatchScheduler(const SchedulerConfig& cfg = SchedulerConfig{}) : cfg_(cfg) {
        for (auto& s : slots_) { s = SlotState{}; }
    }

    void configure(const SchedulerConfig& cfg) { cfg_ = cfg; }
    const SchedulerConfig& config() const { return cfg_; }

    // FIX B: bank 0 = full context, banks 1.. = min(max_seq_len, batch_slot_cap).
    int bank_cap(int b) const {
        if (b <= 0) return cfg_.max_seq_len;
        return std::min(cfg_.max_seq_len, cfg_.batch_slot_cap);
    }

    int active_count() const {
        int n = 0;
        for (const auto& s : slots_) if (s.active) ++n;
        return n;
    }
    int decoding_count() const {
        int n = 0;
        for (const auto& s : slots_) if (s.active && !s.prefilling) ++n;
        return n;
    }
    int prefilling_count() const {
        int n = 0;
        for (const auto& s : slots_) if (s.active && s.prefilling) ++n;
        return n;
    }
    const SlotState& slot(int bank) const { return slots_[size_t(bank)]; }
    SlotState& slot(int bank) { return slots_[size_t(bank)]; }
    int find_free_bank() const {
        for (int b = 0; b < cfg_.max_batch; ++b)
            if (!slots_[size_t(b)].active) return b;
        return -1;
    }

    // FIX B + Wave 62: pick a free bank whose capacity fits `need_tokens`.
    // Pass 1 picks the first UNPROTECTED bank (preferring compact banks 1..7
    // over 0 when asymmetric, so cold prefix_cache=false requests reuse Bank 1's
    // already-captured B=1 CUDA graphs with zero recapture overhead!).
    // Pass 2 (only if all free banks hold cached warm/live prefixes) evicts the
    // least-recently-used protected bank so active conversations survive bursts.
    int find_free_bank_for(int need_tokens, uint32_t protected_banks = 0) const {
        if (need_tokens <= 0 || need_tokens > cfg_.max_seq_len) return -1;
        if (cfg_.max_batch > 1 && need_tokens > bank_cap(1)) {
            if (!slots_[0].active && need_tokens <= bank_cap(0)) return 0;
            return -1;
        }
        auto pick_range = [&](int lo, int hi) -> int {
            for (int b = lo; b < hi; ++b) {
                if (!slots_[size_t(b)].active && need_tokens <= bank_cap(b) &&
                    !(protected_banks & (1u << b))) {
                    return b;
                }
            }
            int best = -1;
            int64_t best_use = INT64_MAX;
            for (int b = lo; b < hi; ++b) {
                if (!slots_[size_t(b)].active && need_tokens <= bank_cap(b)) {
                    if (bank_last_use_[size_t(b)] < best_use) {
                        best_use = bank_last_use_[size_t(b)];
                        best = b;
                    }
                }
            }
            return best;
        };
        if (cfg_.max_batch > 1 && bank_cap(0) > bank_cap(1)) {
            const int b = pick_range(1, cfg_.max_batch);
            if (b >= 0) return b;
            if (!slots_[0].active && need_tokens <= bank_cap(0)) return 0;
            return -1;
        }
        return pick_range(0, cfg_.max_batch);
    }

    // Wave 62: true when the scheduler is ready to admit a new queued request
    // (no prefill chunk already in progress, and not interleaving a decode).
    bool can_admit_new_now() const {
        if (cfg_.interleave_prefill_chunks && last_round_was_prefill_ &&
            decoding_count() >= 1)
            return false;
        if (prefilling_count() > 0) return false;
        return true;
    }

    // Wave 62: admit the queued head request onto a specific inactive bank
    // starting at `keep` cached prefix tokens (`prefix_source`: prompt/live).
    RoundDecision admit_with_prefix(RequestQueue* queue, int bank, int keep,
                                    int prefix_source, int64_t now_ms = 0) {
        RoundDecision d;
        if (!queue || bank < 0 || bank >= cfg_.max_batch || slots_[size_t(bank)].active)
            return d;
        RequestPtr req = queue->try_pop();
        if (!req) return d;
        const int P = int(req->prompt_ids.size());
        if (keep < 0 || keep >= P) {
            keep = 0;
            prefix_source = 0;
        }
        const bool streaming_decode = decoding_count() >= 1;
        const int chunk_cap = streaming_decode
            ? std::min(std::max(1, cfg_.prefill_chunk_rows),
                       std::max(1, cfg_.interleave_chunk_rows))
            : std::max(1, cfg_.prefill_chunk_rows);
        SlotState& s = slots_[size_t(bank)];
        s = SlotState{};
        s.active = true;
        s.bank = bank;
        s.req = req;
        s.prefilling = true;
        s.prefill_next = keep;
        req->bank = bank;
        req->state.store(int(kReqPrefilling), std::memory_order_release);
        req->prompt_len = P;
        req->prefill_next = keep;
        req->metrics.prefix_cached_tokens = keep;
        req->admit_ms = req->admit_ms ? req->admit_ms
                                      : (now_ms > 0 ? now_ms : req->enqueue_ms);
        const int rows = std::min(P - keep, chunk_cap);
        d.kind = RoundDecision::kAdmitChunk;
        d.bank = bank;
        d.chunk_start = keep;
        d.chunk_rows = rows;
        d.last_chunk = (keep + rows >= P);
        d.first_chunk = true;
        d.prefix_source = prefix_source;
        last_round_was_prefill_ = true;
        return d;
    }

    // Complete a prefill chunk; returns true if request retired immediately.
    bool on_prefill_chunk_done(int bank, int chunk_rows, int32_t anchor,
                               int64_t t_ms, bool& retired, std::string& reason) {
        retired = false;
        reason = "stop";
        SlotState& s = slots_[size_t(bank)];
        if (!s.active || !s.req) return false;
        Request& req = *s.req;
        s.prefill_next += chunk_rows;
        req.prefill_next = s.prefill_next;
        req.metrics.prompt_tokens = req.prompt_len;
        if (s.prefill_next < req.prompt_len) return false; // more chunks
        s.prefilling = false;
        s.pos = req.prompt_len;
        s.anchor_pos = s.pos - 1;
        s.anchor = anchor;
        req.pos = s.pos;
        req.anchor_pos = s.anchor_pos;
        req.anchor = anchor;
        req.metrics.prefill_ms = double(t_ms - req.admit_ms);
        req.prefill_done_ms = t_ms;
        req.state.store(int(kReqDecoding), std::memory_order_release);

        // Stream the first sampled token immediately.
        SlotDecodePlan sp;
        sp.bank = bank;
        sp.pos = s.pos;
        sp.anchor = anchor;
        sp.ignore_eos = req.cfg.ignore_eos;
        sp.eos_token_id = req.cfg.eos_token_id;
        emit_first_anchor_slot(sp, req, t_ms, retired, reason);
        if (retired) {
            req.metrics.output_tokens = req.output_count;
            req.finish(reason.c_str(), false, t_ms);
            req.finish_reason = reason;
            release_bank(bank);
            return true;
        }
        s.anchor_emitted = true;
        req.anchor_emitted = true;
        s.last_round_ms = t_ms;
        req.metrics.output_tokens = req.output_count;
        return false;
    }

    // Wave 35: pick the normal decode round (B=1 fast path when one stream
    // is decoding, packed verify otherwise) and clear the prefill marker.
    RoundDecision decode_round(uint32_t epoch) {
        last_round_was_prefill_ = false;
        RoundDecision d;
        const int n = decoding_count();
        if (n == 1 && cfg_.single_stream_fast_path) {
            for (int b = 0; b < cfg_.max_batch; ++b) {
                if (slots_[size_t(b)].active && !slots_[size_t(b)].prefilling) {
                    d.kind = RoundDecision::kSingleStreamDecode;
                    d.bank = b;
                    return d;
                }
            }
        }
        if (n >= 1) return build_decode_round(epoch);
        d.kind = RoundDecision::kIdle;
        return d;
    }

    // Decide the next scheduler round and mutate slots accordingly.
    // `queue` supplies pending HTTP requests; pass nullptr for pure decode.
    // `protected_banks`: bitmask of inactive banks holding cached warm/live KV
    // prefixes (preferred to preserve over unprotected free banks).
    RoundDecision next_round(RequestQueue* queue, uint32_t epoch, int64_t now_ms = 0,
                             uint32_t protected_banks = 0) {
        RoundDecision d;
        // FIX A: exclusive requests (T>0 / echo_logprobs / warm replay) run
        // alone through the single-stream generate() path. While one is
        // waiting at the queue head, stop admitting new requests and drain
        // active batch slots to zero first.
        RequestPtr head;
        if (queue) head = queue->peek();
        const bool head_exclusive = head && head->exclusive;
        if (head_exclusive && active_count() == 0) {
            RequestPtr req = queue->try_pop();
            if (req) {
                d.kind = RoundDecision::kExclusiveRun;
                d.req = req;
                last_round_was_prefill_ = false;
                return d;
            }
        }
        // Wave 35 (BUG 4.2): smooth C4 interleaving. After any prefill chunk,
        // if at least one stream is decoding, emit exactly ONE decode round
        // before the next prefill chunk (including a newly arrived request).
        if (cfg_.interleave_prefill_chunks && last_round_was_prefill_ &&
            decoding_count() >= 1) {
            // If another stream still has prefill chunks pending or a new
            // request is queued, run exactly one packed decode round (returns
            // immediately) instead of the B=1 fast path which streams until a
            // queue arrival.
            if (prefilling_count() > 0 || (queue && queue->has_pending())) {
                last_round_was_prefill_ = false;
                return build_decode_round(epoch);
            }
            return decode_round(epoch);
        }
        const bool streaming_decode = decoding_count() >= 1;
        const int chunk_cap = streaming_decode
            ? std::min(std::max(1, cfg_.prefill_chunk_rows),
                       std::max(1, cfg_.interleave_chunk_rows))
            : std::max(1, cfg_.prefill_chunk_rows);
        // 1. Pending prefill chunk(s) for already-admitted requests.
        // Wave 70: if >=2 slots are simultaneously prefilling with matching
        // last-chunk parity (so bounded 21L prefill applies cleanly to non-last
        // chunks), pack their chunks into one shared-weight MoE pass (C4 win).
        if (cfg_.packed_chunk_prefill && cfg_.packed_chunk_max_total >= 2048) {
            std::vector<int> pref_banks;
            for (int b = 0; b < cfg_.max_batch; ++b) {
                const SlotState& s = slots_[size_t(b)];
                if (s.active && s.prefilling && s.req) pref_banks.push_back(b);
            }
            if (pref_banks.size() >= 2) {
                const int n_cand = std::min(int(pref_banks.size()),
                                            std::clamp(cfg_.packed_chunk_max_slots, 2, kMaxBatch));
                const int per_cap = std::max(
                    256, std::min(chunk_cap, (cfg_.packed_chunk_max_total / n_cand) & ~255));
                auto try_group = [&](bool want_last) -> bool {
                    std::vector<int> grp;
                    for (int b : pref_banks) {
                        const SlotState& s = slots_[size_t(b)];
                        if ((s.prefill_next & 3) != 0) continue;
                        const int remain = s.req->prompt_len - s.prefill_next;
                        const bool is_last = (remain <= per_cap);
                        if (is_last == want_last) grp.push_back(b);
                        if (int(grp.size()) >= n_cand) break;
                    }
                    if (grp.size() < 2) return false;
                    const int ng = int(grp.size());
                    const int gcap = std::max(
                        256, std::min(chunk_cap, (cfg_.packed_chunk_max_total / ng) & ~255));
                    int tot_pad = 0;
                    for (int i = 0; i < ng; ++i) {
                        const SlotState& s = slots_[size_t(grp[size_t(i)])];
                        const int remain = s.req->prompt_len - s.prefill_next;
                        const int rows = std::min(remain, gcap);
                        tot_pad += (rows + 3) & ~3;
                    }
                    if (tot_pad > cfg_.packed_chunk_max_total) return false;
                    d.kind = RoundDecision::kAdmitPackedChunk;
                    d.packed.n = ng;
                    for (int i = 0; i < ng; ++i) {
                        const int b = grp[size_t(i)];
                        const SlotState& s = slots_[size_t(b)];
                        const int remain = s.req->prompt_len - s.prefill_next;
                        const int rows = std::min(remain, gcap);
                        d.packed.banks[i] = b;
                        d.packed.chunk_start[i] = s.prefill_next;
                        d.packed.lens[i] = rows;
                        d.packed.prompt_lens[i] = s.req->prompt_len;
                        d.packed.first_chunk[i] = (s.prefill_next == 0);
                        d.packed.last_chunk[i] = (s.prefill_next + rows >= s.req->prompt_len);
                        d.packed.reqs[i] = s.req;
                    }
                    last_round_was_prefill_ = true;
                    return true;
                };
                // Prioritize finishing final chunks first so streams enter decode earlier.
                if (try_group(true) || try_group(false)) return d;
            }
        }
        for (int b = 0; b < cfg_.max_batch; ++b) {
            SlotState& s = slots_[size_t(b)];
            if (!s.active || !s.prefilling || !s.req) continue;
            const int remain = s.req->prompt_len - s.prefill_next;
            const int rows = std::min(remain, chunk_cap);
            d.kind = RoundDecision::kAdmitChunk;
            d.bank = b;
            d.chunk_start = s.prefill_next;
            d.chunk_rows = rows;
            d.last_chunk = (s.prefill_next + rows >= s.req->prompt_len);
            last_round_was_prefill_ = true;
            return d;
        }
        // 2. Admit a new queued request into a free bank (skipped while an
        // exclusive request is waiting so active batch slots drain to 0).
        if (queue && !queue->empty() && !head_exclusive) {
            auto build_free_banks = [&]() {
                std::vector<int> free_banks;
                auto append_ordered = [&](int lo, int hi) {
                    std::vector<int> prot;
                    for (int b = lo; b < hi; ++b) {
                        if (slots_[size_t(b)].active) continue;
                        if (protected_banks & (1u << b)) prot.push_back(b);
                        else free_banks.push_back(b);
                    }
                    std::sort(prot.begin(), prot.end(), [&](int a, int b) {
                        return bank_last_use_[size_t(a)] < bank_last_use_[size_t(b)];
                    });
                    for (int b : prot) free_banks.push_back(b);
                };
                if (cfg_.max_batch > 1 && bank_cap(0) > bank_cap(1)) {
                    append_ordered(1, cfg_.max_batch);
                    if (!slots_[0].active) free_banks.push_back(0);
                } else {
                    append_ordered(0, cfg_.max_batch);
                }
                return free_banks;
            };
            if (cfg_.packed_short_prefill && cfg_.packed_short_max_prompt > 0) {
                std::vector<int> free_banks = build_free_banks();
                if (free_banks.size() >= 2) {
                    std::vector<RequestPtr> preqs;
                    std::vector<int> pbanks;
                    const int n = queue->pop_packed_short(
                        kMaxBatch, cfg_.packed_short_max_prompt,
                        cfg_.packed_short_max_total, free_banks, preqs, pbanks,
                        [&](const Request& r, const std::vector<int>& fb) -> int {
                            const int need = int(r.prompt_ids.size()) + r.cfg.max_tokens;
                            for (size_t i = 0; i < fb.size(); ++i)
                                if (need <= bank_cap(fb[i])) return int(i);
                            return -1;
                        });
                    if (n >= 2) {
                        d.kind = RoundDecision::kAdmitPackedShort;
                        d.packed.n = n;
                        for (int i = 0; i < n; ++i) {
                            RequestPtr& req = preqs[size_t(i)];
                            const int b = pbanks[size_t(i)];
                            SlotState& s = slots_[size_t(b)];
                            s = SlotState{};
                            s.active = true;
                            s.bank = b;
                            s.req = req;
                            s.prefilling = true;
                            req->bank = b;
                            req->state.store(int(kReqPrefilling), std::memory_order_release);
                            req->prompt_len = int(req->prompt_ids.size());
                            req->prefill_next = 0;
                            req->admit_ms = req->admit_ms ? req->admit_ms
                                                          : (now_ms > 0 ? now_ms : req->enqueue_ms);
                            s.prefill_next = 0;
                            d.packed.banks[i] = b;
                            d.packed.chunk_start[i] = 0;
                            d.packed.lens[i] = req->prompt_len;
                            d.packed.prompt_lens[i] = req->prompt_len;
                            d.packed.first_chunk[i] = true;
                            d.packed.last_chunk[i] = true;
                            d.packed.reqs[i] = req;
                        }
                        last_round_was_prefill_ = true;
                        return d;
                    }
                }
            }
            // Wave 70: admit 2..3 queued long requests together as a cross-slot
            // packed chunk prefill (e.g. staggered C4 streams 1, 2, 3 arriving
            // while stream 0 prefills -> 82 MoE layers instead of 183!).
            if (cfg_.packed_chunk_prefill && cfg_.packed_chunk_max_total >= 2048) {
                std::vector<int> free_banks = build_free_banks();
                if (free_banks.size() >= 2) {
                    const int max_n = std::clamp(cfg_.packed_chunk_max_slots, 2, kMaxBatch);
                    std::vector<RequestPtr> preqs;
                    std::vector<int> pbanks;
                    const int n = queue->pop_packed_chunk_admit(
                        max_n, cfg_.packed_short_max_prompt, cfg_.packed_chunk_max_prompt,
                        free_banks, preqs, pbanks,
                        [&](const Request& r, const std::vector<int>& fb) -> int {
                            const int need = int(r.prompt_ids.size()) + r.cfg.max_tokens;
                            for (size_t i = 0; i < fb.size(); ++i)
                                if (need <= bank_cap(fb[i])) return int(i);
                            return -1;
                        });
                    if (n >= 2) {
                        const int per_cap = std::max(
                            256, std::min(chunk_cap, (cfg_.packed_chunk_max_total / n) & ~255));
                        d.kind = RoundDecision::kAdmitPackedChunk;
                        d.packed.n = n;
                        for (int i = 0; i < n; ++i) {
                            RequestPtr& req = preqs[size_t(i)];
                            const int b = pbanks[size_t(i)];
                            SlotState& s = slots_[size_t(b)];
                            s = SlotState{};
                            s.active = true;
                            s.bank = b;
                            s.req = req;
                            s.prefilling = true;
                            req->bank = b;
                            req->state.store(int(kReqPrefilling), std::memory_order_release);
                            req->prompt_len = int(req->prompt_ids.size());
                            req->prefill_next = 0;
                            req->admit_ms = req->admit_ms ? req->admit_ms
                                                          : (now_ms > 0 ? now_ms : req->enqueue_ms);
                            s.prefill_next = 0;
                            const int rows = std::min(req->prompt_len, per_cap);
                            d.packed.banks[i] = b;
                            d.packed.chunk_start[i] = 0;
                            d.packed.lens[i] = rows;
                            d.packed.prompt_lens[i] = req->prompt_len;
                            d.packed.first_chunk[i] = true;
                            d.packed.last_chunk[i] = (rows >= req->prompt_len);
                            d.packed.reqs[i] = req;
                        }
                        last_round_was_prefill_ = true;
                        return d;
                    }
                }
            }
            RequestPtr qreq = queue->peek();
            const int need = qreq ? (int(qreq->prompt_ids.size()) + qreq->cfg.max_tokens) : 0;
            const int b = find_free_bank_for(need, protected_banks);
            if (b >= 0) {
                RequestPtr req = queue->try_pop();
                if (req) {
                    SlotState& s = slots_[size_t(b)];
                    s = SlotState{};
                    s.active = true;
                    s.bank = b;
                    s.req = req;
                    s.prefilling = true;
                    req->bank = b;
                    req->state.store(int(kReqPrefilling), std::memory_order_release);
                    req->prompt_len = int(req->prompt_ids.size());
                    req->prefill_next = 0;
                    req->admit_ms = req->admit_ms ? req->admit_ms
                                                  : (now_ms > 0 ? now_ms : req->enqueue_ms);
                    s.prefill_next = 0;
                    const int rows = std::min(req->prompt_len, chunk_cap);
                    d.kind = RoundDecision::kAdmitChunk;
                    d.bank = b;
                    d.chunk_start = 0;
                    d.chunk_rows = rows;
                    d.last_chunk = (rows >= req->prompt_len);
                    d.first_chunk = true;
                    d.prefix_source = 0;
                    last_round_was_prefill_ = true;
                    return d;
                }
            }
        }
        // 3. Decode round (B=1 fast path is returned separately).
        if (decoding_count() >= 1) return decode_round(epoch);
        d.kind = RoundDecision::kIdle;
        return d;
    }

    BatchDecodePlan build_decode_plan(uint32_t epoch) const {
        BatchDecodePlan plan;
        plan.epoch = epoch;
        int active = 0;
        for (const auto& s : slots_) if (s.active && !s.prefilling) ++active;
        if (active <= 0) return plan;
        const int k = choose_batch_k(active, cfg_);
        plan.k_uniform = k;
        // Context-room clamp: uniform padded rows must fit every active slot.
        int k_ctx = k;
        for (const auto& s : slots_) {
            if (!s.active || s.prefilling || !s.req) continue;
            const int room = std::max(0, bank_cap(s.bank) - 1 - s.pos);
            k_ctx = std::min(k_ctx, room);
        }
        const int rows = 1 + std::max(0, k_ctx);
        int off = 0;
        for (const auto& s : slots_) {
            if (!s.active || s.prefilling || !s.req) continue;
            if (plan.n_slots >= cfg_.max_batch) break;
            SlotDecodePlan sp;
            sp.bank = s.bank;
            sp.req = s.req;
            sp.rows = rows;
            sp.row_offset = off;
            sp.pos = s.pos;
            sp.anchor = s.anchor;
            const SamplingConfig& c = s.req->cfg;
            sp.seed = c.seed;
            sp.temperature = c.temperature;
            sp.top_p = c.top_p;
            sp.top_k = c.top_k;
            sp.min_draft = c.min_draft;
            sp.max_draft = c.max_draft;
            sp.fork_depth = 0; // batch mode uses the linear primary Markov path
            sp.flags = (c.use_dspark ? kPlanFlagUseDspark : 0) |
                       (c.use_dual_sam ? kPlanFlagUseDualSam : 0) |
                       (c.adaptive_draft ? kPlanFlagAdaptive : 0) |
                       (c.ignore_eos ? kPlanFlagIgnoreEos : 0) |
                       (c.verify_cut ? kPlanFlagVerifyCut : 0) |
                       (c.draft_svd ? kPlanFlagDraftSvd : 0) |
                       (c.starts_in_think ? kPlanFlagStartsInThink : 0);
            sp.max_think_tokens = c.max_think_tokens;
            sp.eos_token_id = c.eos_token_id;
            sp.ignore_eos = c.ignore_eos;
            sp.anchor_emitted = s.anchor_emitted;
            sp.output_budget_remaining = std::max(0, c.max_tokens - s.req->output_count);
            sp.valid_drafts = plan_valid_drafts(*s.req, k_ctx, bank_cap(s.bank),
                                                s.pos, c.max_draft, s.anchor_emitted);
            off += rows;
            plan.slots.push_back(sp);
        }
        plan.n_slots = int(plan.slots.size());
        plan.total_rows = off;
        plan.k_uniform = std::max(0, rows - 1);
        return plan;
    }

    // Fill draft tokens from a completed draft phase into the plan and build
    // the decode command.  Sanitizes invalid tokens and clamps valid_drafts.
    BatchStepCmd build_decode_cmd(BatchDecodePlan& plan, uint32_t epoch,
                                  const std::vector<std::array<int32_t, kMaxDraftPerSlot>>& drafts) {
        std::vector<std::array<int32_t, kMaxDraftPerSlot>> clean(plan.slots.size());
        std::vector<int> valid(plan.slots.size());
        for (size_t i = 0; i < plan.slots.size(); ++i) {
            SlotDecodePlan& sp = plan.slots[i];
            int v = sp.valid_drafts;
            clean[i].fill(0);
            for (int j = 0; j < sp.rows - 1 && j < kMaxDraftPerSlot; ++j) {
                const int32_t tok = (i < drafts.size()) ? drafts[i][size_t(j)] : 0;
                if (j < v) {
                    if (tok < 0 || tok >= 129280) { v = j; break; }
                    sp.draft_tokens[j] = tok;
                    clean[i][size_t(j)] = tok;
                } else {
                    clean[i][size_t(j)] = 0;
                }
            }
            sp.valid_drafts = v;
            valid[i] = v;
        }
        return make_decode_cmd(plan, epoch, clean, valid);
    }

    // Verify all slots against global packed top-1 tokens (pure).
    std::vector<DecodeOutcome> verify_decode_plan(const BatchDecodePlan& plan,
                                                  const std::vector<int32_t>& top1_rows) const {
        std::vector<DecodeOutcome> out;
        out.reserve(plan.slots.size());
        for (const auto& sp : plan.slots) {
            if (sp.row_offset + sp.rows > int(top1_rows.size())) {
                DecodeOutcome bad;
                bad.bank = sp.bank;
                bad.stop = true;
                bad.finish_reason = "error";
                out.push_back(bad);
                continue;
            }
            out.push_back(verify_linear_slot(sp, top1_rows.data() + sp.row_offset));
        }
        return out;
    }

    // Apply verified outcomes: emit tokens, update slot/request state, retire.
    void apply_decode_outcomes(const BatchDecodePlan& plan,
                               std::vector<DecodeOutcome>& outcomes,
                               int64_t t_ms) {
        for (size_t i = 0; i < plan.slots.size() && i < outcomes.size(); ++i) {
            const SlotDecodePlan& sp = plan.slots[i];
            DecodeOutcome& o = outcomes[i];
            SlotState& s = slots_[size_t(sp.bank)];
            if (!s.active || !s.req) continue;
            Request& req = *s.req;
            o.emitted.clear();
            emit_outcome_to_request(sp, o, req, t_ms);
            // Update committed stream position/anchor (all accepted rows).
            s.pos += o.accepted_rows;
            s.anchor_pos = s.pos - 1;
            s.anchor = o.bonus_token;
            s.rounds++;
            req.pos = s.pos;
            req.anchor_pos = s.anchor_pos;
            req.anchor = s.anchor;
            req.rounds++;
            req.metrics.decode_rounds++;
            req.metrics.drafted_tokens += plan.k_uniform;
            req.metrics.accepted_tokens += std::max(0, o.accepted_rows - 1);
            req.metrics.output_tokens = req.output_count;
            req.metrics.decode_ms += double(t_ms - s.last_round_ms);
            s.last_round_ms = t_ms;
            // EOS on the bonus token also terminates before it is emitted.
            if (!o.stop && !req.cfg.ignore_eos && o.bonus_token == req.cfg.eos_token_id) {
                o.stop = true;
                o.eos_stop = true;
                o.finish_reason = "stop";
            }
            if (o.stop || req.output_count >= req.cfg.max_tokens) {
                if (!o.stop) { o.stop = true; o.finish_reason = "length"; }
                req.finish_reason = o.finish_reason.empty() ? "stop" : o.finish_reason;
                req.metrics.output_tokens = req.output_count;
                req.finish(req.finish_reason.c_str(), o.finish_reason == "error", t_ms);
                release_bank(sp.bank);
            } else {
                s.anchor_emitted = true;
                req.anchor_emitted = true;
                req.last_plan_k = plan.k_uniform;
            }
        }
    }

    // Update slot state after an engine single-stream (fast-path) burst.
    // `emitted` tokens were delivered, `new_pos`/`new_anchor` reflect ctx after
    // the decode_loop round or pause; `finished` retires the slot immediately.
    void record_single_stream_progress(int bank, int emitted, int new_pos,
                                       int32_t new_anchor, bool finished,
                                       int64_t t_ms, bool eos_stop = false,
                                       bool anchor_emitted = true) {
        SlotState& s = slots_[size_t(bank)];
        if (!s.active || !s.req) return;
        Request& req = *s.req;
        s.pos = new_pos;
        s.anchor_pos = new_pos - 1;
        s.anchor = new_anchor;
        s.rounds++;
        req.pos = new_pos;
        req.anchor_pos = new_pos - 1;
        req.anchor = new_anchor;
        req.rounds++;
        req.metrics.output_tokens = req.output_count;
        req.metrics.decode_ms += double(t_ms - s.last_round_ms);
        s.last_round_ms = t_ms;
        (void)emitted;
        if (finished || eos_stop || req.output_count >= req.cfg.max_tokens || req.cancelled()) {
            const char* reason = req.cancelled() ? "cancel" :
                                 (req.output_count >= req.cfg.max_tokens ? "length" : "stop");
            req.finish_reason = reason;
            req.finish(reason, false, t_ms);
            release_bank(bank);
            return;
        }
        s.anchor_emitted = anchor_emitted;
        req.anchor_emitted = anchor_emitted;
        s.pos = new_pos;
    }

    void release_bank(int bank) {
        if (bank < 0 || bank >= cfg_.max_batch) return;
        slots_[size_t(bank)] = SlotState{};
        slots_[size_t(bank)].bank = bank;
        bank_last_use_[size_t(bank)] = ++bank_use_clock_;
    }

    // Cancel every active/queued request (server shutdown).
    void cancel_all(int64_t t_ms) {
        for (auto& s : slots_) {
            if (!s.active) continue;
            if (s.req) {
                s.req->finish("cancel", false, t_ms);
            }
            s = SlotState{};
        }
    }

    std::vector<int64_t> active_token_counts() const {
        std::vector<int64_t> out(size_t(cfg_.max_batch), 0);
        for (int b = 0; b < cfg_.max_batch; ++b) {
            if (slots_[size_t(b)].active && slots_[size_t(b)].req)
                out[size_t(b)] = slots_[size_t(b)].req->output_count;
        }
        return out;
    }

private:
    RoundDecision build_decode_round(uint32_t epoch) const {
        RoundDecision d;
        d.kind = RoundDecision::kBatchDecode;
        d.plan = build_decode_plan(epoch);
        return d;
    }

    SchedulerConfig cfg_;
    SlotState slots_[kMaxBatch];
    bool last_round_was_prefill_ = false;
    int64_t bank_last_use_[kMaxBatch] = {};
    int64_t bank_use_clock_ = 0;
};

// ----------------------------------------------------------------------------
// 6. Scheduling math helpers for tests / telemetry
// ----------------------------------------------------------------------------
struct GapStats {
    int64_t max_inter_token_gap_ms = 0; // max gap between consecutive tokens
    int64_t max_first_token_ms = 0;     // max (first token - admission)
    int64_t max_queue_ms = 0;           // max (first token - enqueue)
    double  mean_inter_token_ms = 0.0;
};

inline GapStats compute_gap_stats(const std::vector<RequestPtr>& reqs) {
    GapStats st;
    int64_t total = 0, count = 0;
    for (const auto& r : reqs) {
        if (!r || r->token_times_ms.empty()) continue;
        st.max_first_token_ms = std::max(st.max_first_token_ms,
                                         r->token_times_ms.front() - r->admit_ms);
        st.max_queue_ms = std::max(st.max_queue_ms,
                                   r->token_times_ms.front() - r->enqueue_ms);
        for (size_t i = 1; i < r->token_times_ms.size(); ++i) {
            const int64_t gap = r->token_times_ms[i] - r->token_times_ms[i - 1];
            st.max_inter_token_gap_ms = std::max(st.max_inter_token_gap_ms, gap);
            total += gap;
            ++count;
        }
    }
    st.mean_inter_token_ms = count ? double(total) / double(count) : 0.0;
    return st;
}

// Wave 50: Rank-0 cross-slot shared output suffix pool (100% lossless!).
// Bounded ring of the last `kCap` committed tokens across all banks, separated
// by sentinel `-2` whenever the bank switches so matches never cross stream
// boundaries. O(hits) hash-chained lookup keeps runtime < 20 us/round.
class SharedSuffixPool {
public:
    static constexpr int32_t kSentinel = -2;
    static constexpr size_t  kCap      = 65536;
    static constexpr size_t  kHashSize = 65536; // power of 2
    static constexpr size_t  kHashMask = kHashSize - 1;
    static constexpr int     kMaxProbe = 48;

    SharedSuffixPool() { reset(); }

    void reset() {
        buf_.assign(kCap, kSentinel);
        head_.assign(kHashSize, -1);
        prev_.assign(kCap, -1);
        slot_abs_.assign(kCap, 0);
        write_ = 0;
        filled_ = 0;
        total_written_ = 0;
        last_bank_ = -1;
    }

    void append(int bank, const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        if (last_bank_ != -1 && bank != last_bank_) {
            push_raw(kSentinel, /*index=*/false);
        }
        for (int i = 0; i < n; ++i) {
            if (toks[i] < 0) continue;
            push_raw(toks[i], /*index=*/true);
        }
        last_bank_ = bank;
    }

    void append_separator() {
        if (filled_ > 0 && last_raw() != kSentinel) {
            push_raw(kSentinel, /*index=*/false);
        }
        last_bank_ = -1;
    }

    size_t size() const { return filled_; }

    // Finds the longest exact suffix match ending at hist[hist_len - 1]
    // (requiring >= min_match, never crossing kSentinel) and copies up to
    // max_out continuation tokens into out_toks. Returns count copied.
    int query(const int32_t* hist, int hist_len,
              int32_t* out_toks, int max_out,
              int min_match = 5, int* out_ml = nullptr) const {
        if (out_ml) *out_ml = 0;
        if (!hist || !out_toks || max_out <= 0 || hist_len < min_match || filled_ < size_t(min_match + 1))
            return 0;
        const int32_t t0 = hist[hist_len - 1];
        const int32_t t1 = hist[hist_len - 2];
        const int32_t t2 = hist[hist_len - 3];
        if (t0 < 0 || t1 < 0 || t2 < 0) return 0;

        // Logical position range currently valid in ring: [lo, hi)
        const uint64_t hi = total_written_;
        const uint64_t lo = (hi > kCap) ? (hi - kCap) : 0;
        const uint32_t h = hash3(t2, t1, t0);
        int slot = head_[h];
        int best_ml = 0;
        uint64_t best_end = 0;
        int probes = 0;
        const int max_check = std::min(hist_len, 32);

        while (slot >= 0 && probes++ < kMaxProbe) {
            const uint64_t end_pos = slot_abs_[size_t(slot)];
            if (end_pos < lo + 2 || end_pos + 1 >= hi) break;
            if (at_abs(end_pos) == t0 && at_abs(end_pos - 1) == t1 && at_abs(end_pos - 2) == t2) {
                int ml = 3;
                while (ml < max_check && end_pos >= lo + uint64_t(ml)) {
                    const int32_t bt = at_abs(end_pos - uint64_t(ml));
                    const int32_t ht = hist[hist_len - 1 - ml];
                    if (bt < 0 || ht < 0 || bt != ht) break;
                    ++ml;
                }
                if (ml > best_ml && at_abs(end_pos + 1) >= 0) {
                    best_ml = ml;
                    best_end = end_pos;
                    if (best_ml >= 24) break;
                }
            }
            const int nxt = prev_[size_t(slot)];
            if (nxt == slot) break;
            if (nxt >= 0 && slot_abs_[size_t(nxt)] >= end_pos) break;
            slot = nxt;
        }
        if (best_ml < min_match) return 0;
        int copied = 0;
        for (int k = 1; k <= max_out; ++k) {
            const uint64_t p = best_end + uint64_t(k);
            if (p >= hi) break;
            const int32_t tok = at_abs(p);
            if (tok < 0) break;
            out_toks[copied++] = tok;
        }
        if (out_ml) *out_ml = best_ml;
        return copied;
    }

private:
    static uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint32_t x = uint32_t(a) * 0x9e3779b1u ^ uint32_t(b) * 0x85ebca77u ^ uint32_t(c) * 0xc2b2ae3du;
        x ^= x >> 16;
        return x & uint32_t(kHashMask);
    }

    int32_t at_abs(uint64_t p) const { return buf_[size_t(p & (kCap - 1))]; }
    int32_t last_raw() const { return at_abs(total_written_ - 1); }

    void push_raw(int32_t tok, bool index) {
        const size_t idx = write_;
        const uint64_t abs_pos = total_written_;
        buf_[idx] = tok;
        slot_abs_[idx] = abs_pos;
        prev_[idx] = -1;
        if (index && abs_pos >= 2) {
            const int32_t t1 = at_abs(abs_pos - 1);
            const int32_t t2 = at_abs(abs_pos - 2);
            if (t1 >= 0 && t2 >= 0) {
                const uint32_t h = hash3(t2, t1, tok);
                prev_[idx] = head_[h];
                head_[h] = int(idx);
            }
        }
        write_ = (write_ + 1) & (kCap - 1);
        ++total_written_;
        if (filled_ < kCap) ++filled_;
    }

    std::vector<int32_t>  buf_;
    std::vector<int>      head_;
    std::vector<int>      prev_;
    std::vector<uint64_t> slot_abs_;
    size_t   write_ = 0;
    size_t   filled_ = 0;
    uint64_t total_written_ = 0;
    int      last_bank_ = -1;
};

// Wave 50: Water-filling heterogeneous batch tree builder.
// Evaluates BOTH depth extensions (c_eff = 1.00) AND 1-level top2 sibling
// forks (c_eff = 0.35, Wave 43C logistic calibration when gap < 0.8) inside a
// fixed M_budget row cap (e.g. 24 on C8). Also supports attaching `mtp[0]` as
// a root sibling fork when `shared_sam_` overrides draft[0].
struct WfTreeSlotInput {
    int     bank = 0;
    int     max_v = 0;                           // max non-root draft nodes allowed
    int     chain_len = 0;                       // length of primary chain (<= kMaxDraftPerSlot)
    int32_t chain_tok[kMaxDraftPerSlot] = {};    // primary chain tokens (MTP or SAM)
    float   chain_pstep[kMaxDraftPerSlot] = {};  // conditional P(tok[j] | reached j-1)
    float   chain_gap[kMaxDraftPerSlot] = {};    // logit gap for top2 pricing
    int32_t top2_tok[kMaxDraftPerSlot] = {};     // runner-up token at depth j (or root fork!)
    int32_t alt_root_tok = -1;                   // e.g. mtp[0] when shared_sam overrides root
    float   alt_root_p = 0.0f;                   // probability of alt_root_tok
    bool    has_top2[kMaxDraftPerSlot] = {};     // true iff top2_tok[j] is valid & != chain_tok[j]
    int     remaining = 0;                       // Wave 68: optional remaining output budget (0 = ignore)
    // Wave 73-r27: Optional root top-3 sibling + 2nd-beam chain under root top-2.
    int32_t root_top3_tok = -1;                  // 3rd-best root token (depth 1 sibling)
    float   root_top3_gap = 10.0f;               // logit(top1[0]) - logit(top3[0])
    int     fork_chain_len = 0;                  // 2nd-beam length under top2[0] (0..kMaxDraftPerSlot-1)
    int32_t fork_chain_tok[kMaxDraftPerSlot] = {};   // depth 2, 3, ... tokens under top2[0]
    float   fork_chain_pstep[kMaxDraftPerSlot] = {}; // conditional P(fork_tok[d] | reached parent)
};

struct WfTreeSlotOutput {
    int          rows = 1;
    int          valid_drafts = 0;
    int32_t      draft_tokens[kMaxDraftPerSlot] = {};
    SlotTreeMeta tree;
    int          n_forks = 0;
};

// Wave 73-r15/r23/r24 (Cut 1): Auto-Bifurcated Drain Sync for C=8 and Staggered C=4.
// - Staggered B<=4 (B in 2..4 && spread >= b4_stag_gap): immediately engages LRPT +
//   rem_gate + tiered leader cap + trailer boost so staggered/heterogeneous streams
//   converge to <=0.25s spread (eliminating B=3/2/1 tail) without dead-row bucket bloat.
// - Simultaneous B>=5 (C=8): 3-phase smooth drain (Phase 1 zero throttling; Phase 2
//   gentle mid_gamma + soft cap; Phase 3 drain_rem tiered leader cap without starvation).
struct WfDrainSyncCfg {
    bool  enabled = false;
    int   drain_rem = 96;
    int   lead_gap = 16;
    int   lead_min_add = 2;
    float drain_gamma = 2.5f;
    float trailer_gate_scale = 0.55f;
    float pre_gamma = 0.0f;
    int   mid_gap = 24;
    float mid_gamma = 1.0f;
    bool  allow_zero = false;
    // Wave 73-r24: dedicated staggered/heterogeneous B<=4 sync parameters.
    int   b4_stag_gap = 20;
    float b4_stag_gamma = 3.5f;
    float b4_stag_rem_gate = 1.8f;
    int   b4_stag_lead_gap = 20;
    int   b4_stag_lead_max = 2;
    float b4_stag_trailer_scale = 0.72f;
    // Wave 73-r42: gate b4_stag leader braking (slot_lead_cap & rem_gate) to min_rem <= drain_rem
    // (0 = legacy immediate braking; e.g. 128 accelerates trailers from Round 1 without braking leaders).
    int   b4_stag_drain_rem = 0;
};

inline float wf_fork_prob_given_miss(float p_top1, float gap) {
    // Wave 43C calibrated P(top2 | miss), matching v2_tree_spec.h:130-136.
    const double c = std::max(1e-6, std::min(1.0 - 1e-6, double(p_top1)));
    const double g = std::max(0.0, std::min(10.0, double(gap)));
    const double l = std::log(c / (1.0 - c));
    const double r = 1.0 / (1.0 + std::exp(0.3907 - 0.6926 * l + 0.1561 * g));
    return float(std::max(0.001, std::min(0.999, r)));
}

inline int build_waterfill_tree_plan(const std::vector<WfTreeSlotInput>& in,
                                     int M_budget,
                                     float wf_min_p,
                                     bool enable_forks,
                                     float fork_cost,
                                     float fork_gap_max,
                                     int vocab_size,
                                     std::vector<WfTreeSlotOutput>& out,
                                     bool pad_to_bucket = true,
                                     int max_fork_depth = 2,
                                     float swap_tail_thr = 0.0f,
                                     float rem_gamma = 0.0f,
                                     float rem_gate = 0.0f,
                                     float pad_min_p = -1.0f,
                                     int lead_cap_gap = 0,
                                     int lead_cap_max_add = 3,
                                     const float* bucket_fwd_ms = nullptr,
                                     float draft_ms_est = 2.9f,
                                     const WfDrainSyncCfg* drain_cfg = nullptr) {
    const int B = int(in.size());
    out.assign(size_t(B), WfTreeSlotOutput{});
    if (B <= 0) return 0;
    M_budget = std::max(B, std::min(M_budget, kMaxPackedRows));
    const float c_fork = std::max(0.10f, std::min(1.0f, fork_cost));

    struct CandNode {
        int32_t tok = 0;
        int8_t  parent = -1;
        int8_t  depth = 0;
        float   gain = 0.0f;
        float   cost = 1.0f;
        bool    is_fork = false;
    };
    struct SlotStateWF {
        std::vector<CandNode> nodes; // index 0 = root (unused draft)
        int chain_added = 0;         // next primary chain index j (0..chain_len-1)
        int chain_node[kMaxDraftPerSlot] = {}; // node index of primary depth j (for forks!)
        float chain_psurv[kMaxDraftPerSlot] = {};
        bool fork_added[kMaxDraftPerSlot] = {};
        bool alt_root_added = false;
        // Wave 73-r27: root top-3 sibling + 2nd-beam continuation state under top2[0].
        bool root_top3_added = false;
        int  root_top2_node = -1;
        float root_top2_gain = 0.0f;
        int  fork_chain_added = 0;
        int  fork_chain_node[kMaxDraftPerSlot] = {};
        float fork_chain_psurv[kMaxDraftPerSlot] = {};
    };
    std::vector<SlotStateWF> st(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) {
        st[size_t(i)].nodes.push_back(CandNode{0, -1, 0, 1.0f, 0.0f, false});
        float cum = 1.0f;
        for (int j = 0; j < in[size_t(i)].chain_len && j < kMaxDraftPerSlot; ++j) {
            cum *= in[size_t(i)].chain_pstep[j];
            st[size_t(i)].chain_psurv[j] = cum;
            st[size_t(i)].chain_node[j] = -1;
        }
        // Conservative 0.92x discount on Markov-conditioned 2nd-beam probs (shared MTP base logits).
        float fcum = 0.92f;
        for (int fk = 0; fk < in[size_t(i)].fork_chain_len && fk < kMaxDraftPerSlot; ++fk) {
            fcum *= in[size_t(i)].fork_chain_pstep[fk];
            st[size_t(i)].fork_chain_psurv[fk] = fcum;
            st[size_t(i)].fork_chain_node[fk] = -1;
        }
    }

    int max_rem = 0;
    int min_rem = 1 << 30;
    const bool drain_enabled = (drain_cfg != nullptr && drain_cfg->enabled);
    if (drain_enabled || rem_gamma > 0.0f || rem_gate > 0.0f || lead_cap_gap > 0) {
        for (int i = 0; i < B; ++i) {
            const int r = in[size_t(i)].remaining;
            if (r > max_rem) max_rem = r;
            if (r > 0 && r < min_rem) min_rem = r;
        }
    }
    const bool b4_stag_active = drain_enabled && B >= 2 && B <= 4 && drain_cfg->b4_stag_gap > 0 &&
                                max_rem > 0 && min_rem < (1 << 29) &&
                                (max_rem - min_rem) >= drain_cfg->b4_stag_gap;
    const bool b4_stag_brake = b4_stag_active &&
                               (drain_cfg->b4_stag_drain_rem <= 0 || min_rem <= drain_cfg->b4_stag_drain_rem);
    const bool drain_active = drain_enabled && !b4_stag_active && max_rem > 0 && min_rem < (1 << 29) &&
                              min_rem <= drain_cfg->drain_rem && max_rem > min_rem;
    const bool mid_active = drain_enabled && !b4_stag_active && !drain_active && drain_cfg->mid_gap > 0 &&
                            max_rem > 0 && min_rem < (1 << 29) &&
                            (max_rem - min_rem) >= drain_cfg->mid_gap;
    const float eff_rem_gamma = drain_enabled
        ? (b4_stag_active ? drain_cfg->b4_stag_gamma
                          : (drain_active ? drain_cfg->drain_gamma
                                          : (mid_active ? drain_cfg->mid_gamma : drain_cfg->pre_gamma)))
        : rem_gamma;
    const float eff_rem_gate = drain_enabled
        ? (b4_stag_brake ? drain_cfg->b4_stag_rem_gate : 0.0f)
        : rem_gate;
    const int eff_lead_gap = drain_enabled
        ? (b4_stag_active ? std::max(1, drain_cfg->b4_stag_lead_gap)
                          : (drain_active ? std::max(1, drain_cfg->lead_gap)
                                          : (mid_active ? std::max(1, drain_cfg->mid_gap) : 0)))
        : lead_cap_gap;
    auto slot_lead_cap = [&](int rem) -> int {
        if (eff_lead_gap <= 0 || max_rem <= 0 || rem <= 0) return kMaxDraftPerSlot;
        const int lead = max_rem - rem;
        if (b4_stag_active) {
            if (!b4_stag_brake) return kMaxDraftPerSlot;
            if (lead >= 3 * eff_lead_gap) {
                return (rem <= 64 && drain_cfg->allow_zero)
                    ? 0 : std::max(1, drain_cfg->b4_stag_lead_max - 1);
            }
            if (lead >= 2 * eff_lead_gap) {
                return (rem <= 96) ? std::max(1, drain_cfg->b4_stag_lead_max - 1)
                                   : std::max(1, drain_cfg->b4_stag_lead_max);
            }
            if (lead >= eff_lead_gap) {
                return (rem <= 96) ? std::max(1, drain_cfg->b4_stag_lead_max)
                                   : std::max(2, drain_cfg->b4_stag_lead_max + 1);
            }
            return kMaxDraftPerSlot;
        }
        if (drain_active) {
            if (drain_cfg->allow_zero && lead >= 3 * eff_lead_gap && rem <= 48) return 0;
            if (lead >= 2 * eff_lead_gap) return std::max(0, drain_cfg->lead_min_add);
            if (lead >= eff_lead_gap) return std::max(1, drain_cfg->lead_min_add + 1);
            return kMaxDraftPerSlot;
        }
        if (mid_active) {
            if (lead >= 2 * eff_lead_gap) return std::max(2, drain_cfg->lead_min_add + 1);
            if (lead >= eff_lead_gap) return std::max(3, drain_cfg->lead_min_add + 2);
            return kMaxDraftPerSlot;
        }
        return (lead >= eff_lead_gap) ? lead_cap_max_add : kMaxDraftPerSlot;
    };
    const int drain_trailer_lead = (b4_stag_active || drain_active || mid_active)
        ? std::max(0, eff_lead_gap / 2) : -1;
    const float drain_trailer_scale = b4_stag_active
        ? std::max(0.30f, std::min(1.0f, drain_cfg->b4_stag_trailer_scale))
        : (drain_active
            ? std::max(0.20f, std::min(1.0f, drain_cfg->trailer_gate_scale))
            : (mid_active ? 0.5f * (1.0f + std::max(0.20f, std::min(1.0f, drain_cfg->trailer_gate_scale))) : 1.0f));
    int total = B;
    struct HistStep {
        int slot = -1;
        int chain_j = -1;
        int fork_j = -1;
        bool alt_root = false;
        bool root_top3 = false;
        int fork_cont_k = -1;
        float gain = 0.0f;
    };
    std::vector<HistStep> hist;
    if (bucket_fwd_ms) hist.reserve(size_t(std::max(0, M_budget - B)));
    auto pick_best = [&](float min_score, bool ignore_lead_cap = false) -> bool {
        int best_slot = -1;
        float best_score = -1.0f;
        CandNode best_cand{};
        int best_chain_j = -1;
        int best_fork_j = -1;
        bool best_alt_root = false;
        bool best_root_top3 = false;
        int best_fork_cont_k = -1;

        for (int i = 0; i < B; ++i) {
            const auto& si = in[size_t(i)];
            const auto& sw = st[size_t(i)];
            const int added = int(sw.nodes.size()) - 1;
            if (added >= si.max_v || added >= kMaxDraftPerSlot) continue;
            if (!ignore_lead_cap && added >= slot_lead_cap(si.remaining)) {
                continue;
            }
            const float w_rem = (eff_rem_gamma > 0.0f && max_rem > 0 && si.remaining > 0)
                ? std::pow(float(si.remaining) / float(max_rem), eff_rem_gamma)
                : 1.0f;
            float min_score_i = (eff_rem_gate > 0.0f && min_score > 0.0f && max_rem > 0 && si.remaining > 0)
                ? std::min(0.75f, min_score / std::max(0.20f, std::pow(float(si.remaining) / float(max_rem), eff_rem_gate)))
                : min_score;
            if ((b4_stag_active || drain_active || mid_active) && min_score_i > 0.0f && si.remaining > 0 &&
                (max_rem - si.remaining) <= drain_trailer_lead) {
                min_score_i *= drain_trailer_scale;
            }

            // Candidate 1: next primary depth extension.
            const int j = sw.chain_added;
            if (j < si.chain_len && j < kMaxDraftPerSlot) {
                const int32_t tok = si.chain_tok[j];
                if (tok >= 0 && tok < vocab_size) {
                    const float gain = sw.chain_psurv[j];
                    const float eff_gain = gain / 1.0f;
                    const float score = eff_gain * w_rem;
                    if (eff_gain >= min_score_i && score > best_score) {
                        best_score = score;
                        best_slot = i;
                        const int8_t par = (j == 0) ? int8_t(0) : int8_t(sw.chain_node[j - 1]);
                        best_cand = CandNode{tok, par, int8_t(j + 1), gain, 1.0f, false};
                        best_chain_j = j;
                        best_fork_j = -1;
                        best_alt_root = false;
                        best_root_top3 = false;
                        best_fork_cont_k = -1;
                    }
                }
            }

            if (enable_forks) {
                // Candidate 2: alternate root fork (e.g. mtp[0] when shared_sam overrides root).
                if (!sw.alt_root_added && si.alt_root_tok >= 0 && si.alt_root_tok < vocab_size &&
                    si.chain_len > 0 && si.alt_root_tok != si.chain_tok[0] && sw.chain_added >= 1) {
                    const float gain = std::max(0.01f, si.alt_root_p);
                    const float eff_gain = gain / c_fork;
                    const float score = eff_gain * w_rem;
                    if (eff_gain >= min_score_i && score > best_score) {
                        best_score = score;
                        best_slot = i;
                        best_cand = CandNode{si.alt_root_tok, 0, 1, gain, c_fork, true};
                        best_chain_j = -1;
                        best_fork_j = -1;
                        best_alt_root = true;
                        best_root_top3 = false;
                        best_fork_cont_k = -1;
                    }
                }
                // Candidate 3: 1-level top2 sibling fork at root..max_fork_depth-1.
                const int max_fork_j = std::min(std::max(1, max_fork_depth), sw.chain_added);
                for (int fj = 0; fj < max_fork_j; ++fj) {
                    if (sw.fork_added[fj] || !si.has_top2[fj]) continue;
                    const int32_t t2 = si.top2_tok[fj];
                    if (t2 < 0 || t2 >= vocab_size || t2 == si.chain_tok[fj]) continue;
                    if (si.chain_gap[fj] >= fork_gap_max) continue;
                    if (fj == 0 && sw.alt_root_added && t2 == si.alt_root_tok) continue;
                    const float p_surv_parent = (fj == 0) ? 1.0f : sw.chain_psurv[fj - 1];
                    const float p1 = si.chain_pstep[fj];
                    const float p2_given_miss = wf_fork_prob_given_miss(p1, si.chain_gap[fj]);
                    const float gain = p_surv_parent * std::max(0.0f, 1.0f - p1) * p2_given_miss;
                    const float eff_gain = gain / c_fork;
                    const float score = eff_gain * w_rem;
                    if (eff_gain >= min_score_i && score > best_score) {
                        best_score = score;
                        best_slot = i;
                        const int8_t par = (fj == 0) ? int8_t(0) : int8_t(sw.chain_node[fj - 1]);
                        best_cand = CandNode{t2, par, int8_t(fj + 1), gain, c_fork, true};
                        best_chain_j = -1;
                        best_fork_j = fj;
                        best_alt_root = false;
                        best_root_top3 = false;
                        best_fork_cont_k = -1;
                    }
                }
                // Candidate 4 (Wave 73-r27): Root top-3 sibling fork (depth 1, after top2[0]).
                if (!sw.root_top3_added && sw.fork_added[0] &&
                    si.root_top3_tok >= 0 && si.root_top3_tok < vocab_size &&
                    si.chain_len > 0 && si.root_top3_tok != si.chain_tok[0] &&
                    (!si.has_top2[0] || si.root_top3_tok != si.top2_tok[0]) &&
                    (!sw.alt_root_added || si.root_top3_tok != si.alt_root_tok) &&
                    si.root_top3_gap < fork_gap_max * 1.4f) {
                    const float p1 = si.chain_pstep[0];
                    const float p2_hit = std::max(0.0f, 1.0f - p1) *
                                         wf_fork_prob_given_miss(p1, si.chain_gap[0]);
                    const float p_miss12 = std::max(0.0f, 1.0f - p1 - p2_hit);
                    const float p3_cond = 0.78f * wf_fork_prob_given_miss(p1, si.root_top3_gap);
                    const float gain = p_miss12 * p3_cond;
                    const float eff_gain = gain / c_fork;
                    const float score = eff_gain * w_rem;
                    if (eff_gain >= min_score_i && score > best_score) {
                        best_score = score;
                        best_slot = i;
                        best_cand = CandNode{si.root_top3_tok, 0, 1, gain, c_fork, true};
                        best_chain_j = -1;
                        best_fork_j = -1;
                        best_alt_root = false;
                        best_root_top3 = true;
                        best_fork_cont_k = -1;
                    }
                }
                // Candidate 5 (Wave 73-r27): 2nd-beam depth continuation under top2[0]
                // (root -> top2[0] -> next1 -> next2 -> next3, up to 3 continuations).
                const int fk = sw.fork_chain_added;
                if (sw.root_top2_node > 0 && fk < si.fork_chain_len &&
                    fk < 3 && fk < kMaxDraftPerSlot) {
                    const int32_t ftok = si.fork_chain_tok[fk];
                    if (ftok >= 0 && ftok < vocab_size) {
                        const int8_t par = (fk == 0) ? int8_t(sw.root_top2_node)
                                                     : int8_t(sw.fork_chain_node[fk - 1]);
                        if (par > 0) {
                            const float gain = sw.root_top2_gain * sw.fork_chain_psurv[fk];
                            const float c_cont = std::min(1.0f, c_fork + 0.10f);
                            const float eff_gain = gain / c_cont;
                            const float score = eff_gain * w_rem;
                            if (eff_gain >= min_score_i && score > best_score) {
                                best_score = score;
                                best_slot = i;
                                best_cand = CandNode{ftok, par, int8_t(fk + 2), gain, c_cont, true};
                                best_chain_j = -1;
                                best_fork_j = -1;
                                best_alt_root = false;
                                best_root_top3 = false;
                                best_fork_cont_k = fk;
                            }
                        }
                    }
                }
            }
        }

        if (best_slot < 0) return false;
        auto& sw = st[size_t(best_slot)];
        const int new_idx = int(sw.nodes.size());
        sw.nodes.push_back(best_cand);
        if (best_chain_j >= 0) {
            sw.chain_node[best_chain_j] = new_idx;
            sw.chain_added = best_chain_j + 1;
        } else if (best_alt_root) {
            sw.alt_root_added = true;
        } else if (best_fork_j >= 0) {
            sw.fork_added[best_fork_j] = true;
            if (best_fork_j == 0) {
                sw.root_top2_node = new_idx;
                sw.root_top2_gain = best_cand.gain;
            }
        } else if (best_root_top3) {
            sw.root_top3_added = true;
        } else if (best_fork_cont_k >= 0) {
            sw.fork_chain_node[best_fork_cont_k] = new_idx;
            sw.fork_chain_added = best_fork_cont_k + 1;
        }
        if (bucket_fwd_ms) {
            hist.push_back(HistStep{best_slot, best_chain_j, best_fork_j, best_alt_root,
                                    best_root_top3, best_fork_cont_k, best_cand.gain});
        }
        ++total;
        return true;
    };

    if (bucket_fwd_ms) {
        // Wave 72-r12 (Block C4): Exact Bucket-EMA Waterfill.
        // Run priority queue up to M_budget (min_score=0.03f), record unweighted E_acc[m],
        // and select bk* = argmax E_acc[bk] / (draft_ms_est + bucket_fwd_ms[bk]) over valid buckets.
        while (total < M_budget) {
            if (!pick_best(0.03f, false)) break;
        }
        static const bool drop_b8_hump = [] {
            const char* e = std::getenv("DSV41_W70_DROP_B8_HUMP");
            return !(e && e[0] == '0' && !e[1]);
        }();
        static const int kBucketsAll[] = {8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64};
        static const int kBucketsNoHump[] = {8, 12, 16, 20, 24, 36, 40, 48, 56, 64};
        const bool skip_hump = drop_b8_hump && B >= 7;
        const int* bks = skip_hump ? kBucketsNoHump : kBucketsAll;
        const int nbks = skip_hump ? int(sizeof(kBucketsNoHump) / sizeof(int))
                                   : int(sizeof(kBucketsAll) / sizeof(int));
        float E_acc[kMaxPackedRows + 1];
        E_acc[B] = float(B);
        for (int k = 0; k < int(hist.size()) && (B + k + 1) <= kMaxPackedRows; ++k) {
            E_acc[B + k + 1] = E_acc[B + k] + hist[size_t(k)].gain;
        }
        auto eval_bk = [&](int bk) -> float {
            const float fms = (bk >= 1 && bk <= kMaxPackedRows && bucket_fwd_ms[bk] > 1.0f)
                ? bucket_fwd_ms[bk]
                : (22.0f + 1.05f * float(bk));
            return E_acc[bk] / std::max(1.0f, draft_ms_est + fms);
        };
        int best_bk = B;
        float best_rate = eval_bk(B);
        bool any_std_bk = false;
        for (int bi = 0; bi < nbks; ++bi) {
            const int bk = bks[bi];
            if (bk < B || bk > total) continue;
            any_std_bk = true;
            const float r = eval_bk(bk);
            if (r > best_rate) {
                best_rate = r;
                best_bk = bk;
            }
        }
        if (!any_std_bk && total > B) {
            const float r = eval_bk(total);
            if (r > best_rate) {
                best_rate = r;
                best_bk = total;
            }
        }
        // Unwind insertions from total down to best_bk in exact reverse LIFO order.
        while (total > best_bk && !hist.empty()) {
            const HistStep h = hist.back();
            hist.pop_back();
            auto& sw = st[size_t(h.slot)];
            if (!sw.nodes.empty()) sw.nodes.pop_back();
            if (h.chain_j >= 0) {
                sw.chain_node[h.chain_j] = -1;
                sw.chain_added = h.chain_j;
            } else if (h.alt_root) {
                sw.alt_root_added = false;
            } else if (h.fork_j >= 0) {
                sw.fork_added[h.fork_j] = false;
                if (h.fork_j == 0) {
                    sw.root_top2_node = -1;
                    sw.root_top2_gain = 0.0f;
                }
            } else if (h.root_top3) {
                sw.root_top3_added = false;
            } else if (h.fork_cont_k >= 0) {
                sw.fork_chain_node[h.fork_cont_k] = -1;
                sw.fork_chain_added = h.fork_cont_k;
            }
            --total;
        }
    } else {
    while (total < M_budget) {
        if (!pick_best(wf_min_p)) break;
    }
    if (pad_to_bucket && total < M_budget) {
        // Wave 70: drop slow M=28, 32 BM=32 latency hump at B>=7 (89-90 ms vs 81 ms @ M=36).
        static const bool drop_b8_hump = [] {
            const char* e = std::getenv("DSV41_W70_DROP_B8_HUMP");
            return !(e && e[0] == '0' && !e[1]);
        }();
        static const int kBucketsAll[] = {8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64};
        static const int kBucketsNoHump[] = {8, 12, 16, 20, 24, 36, 40, 48, 56, 64};
        const bool skip_hump = drop_b8_hump && B >= 7;
        const int* bks = skip_hump ? kBucketsNoHump : kBucketsAll;
        const int nbks = skip_hump ? int(sizeof(kBucketsNoHump) / sizeof(int))
                                   : int(sizeof(kBucketsAll) / sizeof(int));
        int target = 0, lo_bk = 0;
        for (int bi = 0; bi < nbks; ++bi) {
            const int bk = bks[bi];
            if (bk <= total) lo_bk = bk;
            if (bk >= total) { target = bk; break; }
        }
        target = std::min(target ? target : total, M_budget);
        const float pf = (pad_min_p >= 0.0f) ? pad_min_p : wf_min_p;
        while (total < target) {
            if (!pick_best(pf, false)) break;
        }
        // Wave 73-r24: In drain_active (never b4_stag_active, which snaps cleanly to lo_bk
        // so low-EV rows never bloat MoE experts U), only top up the final 1..2 free bucket
        // slots with uncapped trailers down to a safe floor (never 0.02f dead rows and never
        // overriding slot_lead_cap).
        if (drain_active && total < target && (target - total) <= (B <= 4 ? 1 : 2)) {
            const float tr_pad_p = std::max(0.08f, pf * drain_trailer_scale);
            while (total < target) {
                if (!pick_best(tr_pad_p, false)) break;
            }
        }
        // If rem_gate/pad_min_p stopped short of target, snap down to lo_bk by
        // dropping lowest weighted-EV leaves (zero extra CUDA graph captures,
        // zero dead-token MoE expert bloat).
        while (total < target && lo_bk >= B && total > lo_bk) {
            int drop_s = -1, drop_idx = -1;
            float worst = 1e30f;
            for (int i = 0; i < B; ++i) {
                const auto& sw = st[size_t(i)];
                const float wi = (eff_rem_gamma > 0.0f && max_rem > 0 && in[size_t(i)].remaining > 0)
                    ? std::pow(float(in[size_t(i)].remaining) / float(max_rem), eff_rem_gamma)
                    : 1.0f;
                for (int r = 1; r < int(sw.nodes.size()); ++r) {
                    bool has_child = false;
                    for (const auto& nd : sw.nodes) {
                        if (nd.parent == r) { has_child = true; break; }
                    }
                    if (has_child) continue;
                    const float sc = sw.nodes[size_t(r)].gain * wi;
                    if (sc < worst) { worst = sc; drop_s = i; drop_idx = r; }
                }
            }
            if (drop_s < 0) break;
            auto& sw = st[size_t(drop_s)];
            if (!sw.nodes[size_t(drop_idx)].is_fork) {
                for (int j = 0; j < sw.chain_added; ++j) {
                    if (sw.chain_node[j] == drop_idx) {
                        sw.chain_node[j] = -1;
                        if (j == sw.chain_added - 1) sw.chain_added--;
                        break;
                    }
                }
            } else {
                const int par = sw.nodes[size_t(drop_idx)].parent;
                if (par == 0 && sw.alt_root_added &&
                    sw.nodes[size_t(drop_idx)].tok == in[size_t(drop_s)].alt_root_tok) {
                    sw.alt_root_added = false;
                } else if (par == 0 && sw.root_top3_added &&
                           sw.nodes[size_t(drop_idx)].tok == in[size_t(drop_s)].root_top3_tok) {
                    sw.root_top3_added = false;
                } else if (sw.fork_chain_added > 0 &&
                           sw.fork_chain_node[sw.fork_chain_added - 1] == drop_idx) {
                    sw.fork_chain_node[sw.fork_chain_added - 1] = -1;
                    sw.fork_chain_added--;
                } else {
                    for (int j = 0; j < kMaxDraftPerSlot; ++j) {
                        if (sw.fork_added[j] &&
                            ((j == 0 && par == 0) || (j > 0 && par == sw.chain_node[j - 1])) &&
                            sw.nodes[size_t(drop_idx)].tok == in[size_t(drop_s)].top2_tok[j]) {
                            sw.fork_added[j] = false;
                            if (j == 0) { sw.root_top2_node = -1; sw.root_top2_gain = 0.0f; }
                            break;
                        }
                    }
                }
            }
            sw.nodes.erase(sw.nodes.begin() + drop_idx);
            for (auto& nd : sw.nodes) if (nd.parent > drop_idx) nd.parent--;
            for (int j = 0; j < sw.chain_added; ++j) if (sw.chain_node[j] > drop_idx) sw.chain_node[j]--;
            if (sw.root_top2_node > drop_idx) sw.root_top2_node--;
            for (int fk = 0; fk < sw.fork_chain_added; ++fk) if (sw.fork_chain_node[fk] > drop_idx) sw.fork_chain_node[fk]--;
            --total;
        }
    }
    }

    // Wave 66/69-A: In-row zero-extra-row branching — trade dead tail chain rows
    // (p_surv < swap_tail_thr, no children) for higher-EV rank-2 sibling forks
    // at identical total_rows (respecting LRPT rem_gamma weighting).
    if (enable_forks && swap_tail_thr > 0.0f) {
        const int max_fj_cap = std::max(1, max_fork_depth);
        for (int iter = 0; iter < B; ++iter) {
            int tail_s = -1, tail_idx = -1;
            float worst_p = swap_tail_thr;
            float worst_w = 1e30f;
            for (int i = 0; i < B; ++i) {
                const auto& sw = st[size_t(i)];
                if (sw.chain_added < 2) continue;
                const int cj = sw.chain_added - 1;
                const int nidx = sw.chain_node[cj];
                if (nidx <= 0 || nidx >= int(sw.nodes.size())) continue;
                bool has_child = false;
                for (const auto& nd : sw.nodes) {
                    if (nd.parent == nidx) { has_child = true; break; }
                }
                if (has_child) continue;
                const float ps = sw.chain_psurv[cj];
                const float wi = (eff_rem_gamma > 0.0f && max_rem > 0 && in[size_t(i)].remaining > 0)
                    ? std::pow(float(in[size_t(i)].remaining) / float(max_rem), eff_rem_gamma)
                    : 1.0f;
                if (ps < swap_tail_thr && (ps * wi) < worst_w) {
                    worst_p = ps; worst_w = ps * wi; tail_s = i; tail_idx = nidx;
                }
            }
            if (tail_s < 0) break;
            int fk_s = -1, fk_j = -1;
            float best_gain = worst_w;
            for (int i = 0; i < B; ++i) {
                const auto& si = in[size_t(i)];
                const auto& sw = st[size_t(i)];
                const int added_eff = int(sw.nodes.size()) - 1 - (i == tail_s ? 1 : 0);
                if (added_eff >= si.max_v || added_eff >= kMaxDraftPerSlot) continue;
                if (added_eff >= slot_lead_cap(si.remaining)) continue;
                const float wi = (eff_rem_gamma > 0.0f && max_rem > 0 && si.remaining > 0)
                    ? std::pow(float(si.remaining) / float(max_rem), eff_rem_gamma)
                    : 1.0f;
                const int lim_j = std::min(max_fj_cap, sw.chain_added - (i == tail_s ? 1 : 0));
                for (int fj = 0; fj < lim_j; ++fj) {
                    if (sw.fork_added[fj] || !si.has_top2[fj]) continue;
                    const int32_t t2 = si.top2_tok[fj];
                    if (t2 < 0 || t2 >= vocab_size || t2 == si.chain_tok[fj]) continue;
                    if (si.chain_gap[fj] >= fork_gap_max) continue;
                    if (fj == 0 && sw.alt_root_added && t2 == si.alt_root_tok) continue;
                    const float p_par = (fj == 0) ? 1.0f : sw.chain_psurv[fj - 1];
                    const float p1 = si.chain_pstep[fj];
                    const float g = p_par * std::max(0.0f, 1.0f - p1) * wf_fork_prob_given_miss(p1, si.chain_gap[fj]);
                    if (g > worst_p && (g * wi) > best_gain) { best_gain = g * wi; fk_s = i; fk_j = fj; }
                }
            }
            if (fk_s < 0) break;
            auto& st_tail = st[size_t(tail_s)];
            st_tail.chain_node[st_tail.chain_added - 1] = -1;
            st_tail.chain_added--;
            st_tail.nodes.erase(st_tail.nodes.begin() + tail_idx);
            for (auto& nd : st_tail.nodes) if (nd.parent > tail_idx) nd.parent--;
            for (int j = 0; j < st_tail.chain_added; ++j) if (st_tail.chain_node[j] > tail_idx) st_tail.chain_node[j]--;
            if (st_tail.root_top2_node > tail_idx) st_tail.root_top2_node--;
            for (int fk = 0; fk < st_tail.fork_chain_added; ++fk) if (st_tail.fork_chain_node[fk] > tail_idx) st_tail.fork_chain_node[fk]--;
            auto& st_fk = st[size_t(fk_s)];
            const int8_t par = (fk_j == 0) ? int8_t(0) : int8_t(st_fk.chain_node[fk_j - 1]);
            const int new_fk_idx = int(st_fk.nodes.size());
            st_fk.nodes.push_back(CandNode{in[size_t(fk_s)].top2_tok[fk_j], par, int8_t(fk_j + 1), best_gain, c_fork, true});
            st_fk.fork_added[fk_j] = true;
            if (fk_j == 0) {
                st_fk.root_top2_node = new_fk_idx;
                const float p1 = in[size_t(fk_s)].chain_pstep[0];
                st_fk.root_top2_gain = std::max(0.0f, 1.0f - p1) *
                                       wf_fork_prob_given_miss(p1, in[size_t(fk_s)].chain_gap[0]);
            }
        }
    }

    int off = 0;
    for (int i = 0; i < B; ++i) {
        const auto& sw = st[size_t(i)];
        WfTreeSlotOutput& o = out[size_t(i)];
        const int n = int(sw.nodes.size());
        o.rows = n;
        o.valid_drafts = std::max(0, n - 1);
        o.tree.n_nodes = uint8_t(n);
        o.tree.parent[0] = -1;
        o.tree.depth[0] = 0;
        o.n_forks = 0;
        for (int r = 1; r < n; ++r) {
            o.draft_tokens[r - 1] = sw.nodes[size_t(r)].tok;
            o.tree.parent[r] = sw.nodes[size_t(r)].parent;
            o.tree.depth[r] = sw.nodes[size_t(r)].depth;
            if (sw.nodes[size_t(r)].is_fork) ++o.n_forks;
        }
        o.tree.recompute_anc_mask();
        off += n;
    }
    return off;
}

// Deterministic draft generator (CPU tests / simulation only).
inline int32_t sim_draft_token(uint64_t seed, int bank, int round, int slot) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull ^
                 (uint64_t(bank + 1) * 0xBF58476D1CE4E5B9ull) ^
                 (uint64_t(round + 1) * 0x94D049BB133111EBull) ^
                 (uint64_t(slot + 17) * 0x2545F4914F6CDD1Dull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return int32_t(x % 120000u) + 100;
}

} // namespace batch
} // namespace aldrise_dsv41
