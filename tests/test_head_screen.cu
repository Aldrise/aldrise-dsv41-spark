// Run without arguments for synthetic edge cases. The optional checkpoint
// replay takes the original BF16 weight file, its byte offset and flat,
// row-major BF16 inputs from a private engine run.
#include "head_screen.cuh"
#include "svd.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using namespace aldrise_dsv41;
using bf = __nv_bfloat16;
constexpr int W = 16;
static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        exit(1);
    }
}
template <class T> static T* alloc(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

static void require(bool ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        exit(1);
    }
}

static void compare(const Top1Pair* full, const Top1Pair* selected, int m) {
    for (int j = 0; j < m; ++j) {
        if (full[j].token_id != selected[j].token_id || memcmp(&full[j].logit, &selected[j].logit, 4)) {
            fprintf(stderr, "FAIL row=%d expected=%d/%a got=%d/%a\n", j, full[j].token_id, full[j].logit,
                    selected[j].token_id, selected[j].logit);
            exit(1);
        }
    }
}

static void edge_cases() {
    constexpr int n = 208, valid = 191, off = 512;
    auto w = alloc<bf>(n * HIDDEN_DIM);
    auto x = alloc<bf>(W * HIDDEN_DIM);
    auto scratch = alloc<float>(W * n);
    auto out = alloc<Top1Pair>(2 * W);
    HeadScreen head;
    std::vector<bf> weights(n * HIDDEN_DIM), input(W * HIDDEN_DIM);
    // A tie across two CTAs and a near tie. The unsharded index must win,
    // regardless of the order warps append candidates to the union.
    for (int i = 0; i < n; i++) {
        weights[i * HIDDEN_DIM] = float(i >= valid ? 1000 : (i == 5 || i == 174 || i == 70 ? 3 : -1));
        if (i == 70) weights[i * HIDDEN_DIM + 1] = -0.0001f;
    }
    check(cudaMemcpy(w, weights.data(), weights.size() * 2, cudaMemcpyHostToDevice));
    check(head.init(w, n, valid, off, 0));
    require(head.top1(x, out, 0, 0) == cudaErrorInvalidValue &&
                head.top1(x, out, W + 1, 0) == cudaErrorInvalidValue,
            "width check");
    for (int pass = 0; pass < 5; pass++) {
        for (int r = 0; r < W; ++r) {
            input[r * HIDDEN_DIM] = pass == 0   ? 0.f
                                    : pass == 1 ? 1.f
                                    : pass == 2 ? -1.f
                                    : pass == 3 ? 131072.f
                                                : 1.f;
            input[r * HIDDEN_DIM + 1] = pass == 0 ? 0.f : pass == 4 ? -1.f : 1.f;
        }
        check(cudaMemcpy(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
        for (int m = 1; m <= W; m++) {
            check(head_top1_bf16(x, w, n, scratch, out, m, off, valid, 0));
            check(head.top1(x, out + W, m, 0));
            Top1Pair result[2 * W];
            int count;
            check(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&count, head.count(), 4, cudaMemcpyDeviceToHost));
            compare(result, result + W, m);
            require(count > 0 && count <= valid, "candidate count");
            require(result[0].token_id < off + valid, "vocabulary padding");
            if (pass == 0 || pass == 3) require(count == valid, "wide union fallback");
            if (pass == 1) require(count < valid / 2 && result[0].token_id == off + 5, "index tiebreak");
            if (pass == 4) require(result[0].token_id == off + 70, "near tie");
        }
    }
    head.shutdown();
    check(cudaFree(out));
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(scratch));
    printf("PASS: zero, tied, negative, out-of-range and near-tie cases at widths 1..16\n");
}

// Exercise both branches of rank selection and the 512..1024 tie bin.
// Padding must never be shortlisted, even when every logit is zero.
static void test_mtp_ties() {
    constexpr int n = 2048;
    auto* w = alloc<bf>(n*HIDDEN_DIM);
    auto* x = alloc<bf>(HIDDEN_DIM);
    auto* scores = alloc<float>(n);
    check(cudaMemset(w,0,n*HIDDEN_DIM*sizeof(bf)));
    check(cudaMemset(x,0,HIDDEN_DIM*sizeof(bf)));
    LowRankHead head;
    for (int valid : {769, 1024, 1537}) {
        check(head.init(w,n,valid,HIDDEN_DIM,0));
        for (int j=0; j<3; ++j) {
            check(head.run(x,1,scores,0));
            int ids[LowRankHead::shortlist_size];
            check(cudaMemcpy(ids,head.shortlist_ids(),sizeof(ids),cudaMemcpyDeviceToHost));
            for (int i=0; i<LowRankHead::shortlist_size; ++i) require(ids[i]==i,"MTP tie order");
        }
    }
    head.shutdown();
    check(cudaFree(w)); check(cudaFree(x)); check(cudaFree(scores));
    puts("PASS MTP shortlist ties, padding and deterministic token order");
}

// Replay the supplied suite B sampling pattern on a real BF16 shard.
static void test_mtp_replay(const bf* w, const bf* all, size_t nx, int n, int valid, cudaStream_t s) {
    require(nx>=64,"MTP capture length");
    auto* x = alloc<bf>(64*HIDDEN_DIM);
    auto* scores = alloc<float>(8*n);
    auto* top = alloc<Top1Pair>(8);
    for (int r=0; r<64; ++r)
        check(cudaMemcpyAsync(x+r*HIDDEN_DIM,all+((7*r+3)%nx)*HIDDEN_DIM,
                              HIDDEN_DIM*2,cudaMemcpyDeviceToDevice,s));
    LowRankHead head;
    check(head.init(w,n,valid,HIDDEN_DIM,s));
    cudaEvent_t a,b;
    check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    for (int width : {1,5,7,8}) {
        int hits=0;
        std::vector<float> first(width*n), again(width*n);
        for (int r=0; r<64; r+=width) {
            int m=std::min(width,64-r);
            auto* in=x+r*HIDDEN_DIM;
            Top1Pair ref[8];
            check(head_top1_bf16(in,w,n,scores,top,m,0,valid,s));
            check(cudaMemcpyAsync(ref,top,m*sizeof(*top),cudaMemcpyDeviceToHost,s));
            for (auto* dst : {first.data(),again.data()}) {
                check(head.run(in,m,scores,s));
                check(cudaMemcpyAsync(dst,scores,m*n*sizeof(float),cudaMemcpyDeviceToHost,s));
            }
            check(cudaStreamSynchronize(s));
            require(!memcmp(first.data(),again.data(),m*n*sizeof(float)),"MTP repeat logits");
            for (int i=0; i<m; ++i) {
                auto row=first.begin()+i*n;
                hits += (std::max_element(row,row+n)-row)==ref[i].token_id;
            }
        }
        std::vector<float> times;
        for (int j=-8; j<51; ++j) {
            check(cudaEventRecord(a,s));
            for (int k=0; k<8; ++k) check(head.run(all+k*HIDDEN_DIM,width,scores,s));
            check(cudaEventRecord(b,s)); check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms,a,b));
            if (j>=0) times.push_back(ms/8);
        }
        std::sort(times.begin(),times.end());
        printf("MTP shard=%d M=%d top1=%d/64 0-ULP repeat warm median %.4f ms\n",n,width,hits,times[25]);
        require(hits==64,"MTP real top-1 suite");
    }
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    head.shutdown();
    check(cudaFree(top)); check(cudaFree(scores)); check(cudaFree(x));
}

int main(int argc, char** argv) {
    edge_cases();
    test_mtp_ties();
    if (argc == 1) return 0;
    if (argc < 6) {
        fprintf(stderr,
                "Usage: test_head_screen WEIGHT_FILE BYTE_OFFSET INPUTS TP RANK [trials] [pairs_file|--mtp]\n");
        return 2;
    }
    const int tp = atoi(argv[4]), rank = atoi(argv[5]), trials = argc > 6 ? atoi(argv[6]) : 24;
    if ((tp != 3 && tp != 4) || rank < 0 || rank >= tp || trials < 1) return 2;
    const int n = tp_vocab_shard(tp), offset = n * rank, valid = std::min(n, VOCAB_SIZE - offset);
    std::ifstream f(argv[1], std::ios::binary), fi(argv[3], std::ios::binary | std::ios::ate);
    if (!f || !fi) return 3;
    const size_t nx = size_t(fi.tellg()) / (2 * HIDDEN_DIM);
    if (!nx || nx > 32768 || nx * 2 * HIDDEN_DIM != size_t(fi.tellg())) return 4;
    std::vector<bf> weights(size_t(n) * HIDDEN_DIM);
    f.seekg(strtoull(argv[2], nullptr, 10) + size_t(offset) * HIDDEN_DIM * 2);
    f.read((char*)weights.data(), size_t(valid) * HIDDEN_DIM * 2);
    std::vector<bf> inputs(nx * HIDDEN_DIM);
    fi.seekg(0);
    fi.read((char*)inputs.data(), inputs.size() * 2);
    if (!f || !fi) return 5;
    auto w = alloc<bf>(weights.size()), x = alloc<bf>(W * HIDDEN_DIM);
    auto scratch = alloc<float>(W * n);
    auto out = alloc<Top1Pair>(2 * W);
    auto all = alloc<bf>(inputs.size());
    check(cudaMemcpy(w, weights.data(), weights.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(all, inputs.data(), inputs.size() * 2, cudaMemcpyHostToDevice));
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    if (argc > 7 && !std::strcmp(argv[7],"--mtp")) {
        test_mtp_replay(w,all,nx,n,valid,s);
        --argc;
    }
    HeadScreen head;
    check(head.init(w, n, valid, offset, s));
    check(cudaStreamSynchronize(s));
    printf("rank=%d tp=%d valid=%d rows=%zu extra_bytes=%zu\n", rank, tp, valid, nx, head.bytes());
    cudaEvent_t events[3];
    for (auto& e : events)
        check(cudaEventCreate(&e));
    std::ofstream pairs;
    if (argc > 7) {
        pairs.open(argv[7], std::ios::binary);
        require(pairs.good(), "pairs file");
    }
    for (size_t row = 0; row < nx; row += W) {
        int m = std::min(size_t(W), nx - row);
        check(head_top1_bf16(all + row * HIDDEN_DIM, w, n, scratch, out, m, offset, valid, s));
        check(head.top1(all + row * HIDDEN_DIM, out + W, m, s));
        Top1Pair h[2 * W];
        check(cudaMemcpyAsync(h, out, sizeof(h), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        compare(h, h + W, m);
        if (pairs.is_open()) {
            for (int i = 0; i < m; i++) {
                pairs.write(reinterpret_cast<const char*>(&h[W + i].logit), 4);
                pairs.write(reinterpret_cast<const char*>(&h[W + i].token_id), 4);
            }
        }
    }
    printf("PASS: %zu rows matched exhaustive BF16 IDs and logit bits\n", nx);
    for (int m = 1; m <= W; ++m) {
        if (size_t(m) > nx) continue;
        cudaGraphExec_t execs[2]{};
        for (int i = 0; i < 2; ++i) {
            check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            if (!i)
                check(head_top1_bf16(x, w, n, scratch, out, m, offset, valid, s));
            else
                check(head.top1(x, out + W, m, s));
            cudaGraph_t graph;
            check(cudaStreamEndCapture(s, &graph));
            check(cudaGraphInstantiate(&execs[i], graph, 0));
            check(cudaGraphDestroy(graph));
        }
        std::vector<float> times[2];
        std::vector<int> counts;
        for (int j = -4; j < trials; j++) {
            size_t row = (size_t(j + 4) * 97) % (nx - m + 1);
            check(
                cudaMemcpyAsync(x, all + row * HIDDEN_DIM, m * HIDDEN_DIM * 2, cudaMemcpyDeviceToDevice, s));
            for (int k = 0; k < 2; k++) {
                check(cudaEventRecord(events[k], s));
                check(cudaGraphLaunch(execs[(k + j + 4) % 2], s));
            }
            check(cudaEventRecord(events[2], s));
            check(cudaStreamSynchronize(s));
            if (j < 0) continue;
            for (int k = 0; k < 2; k++) {
                float ms;
                check(cudaEventElapsedTime(&ms, events[k], events[k + 1]));
                times[(k + j) % 2].push_back(ms * 1000);
            }
            Top1Pair h[2 * W];
            check(cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost));
            compare(h, h + W, m);
            int count;
            check(cudaMemcpy(&count, head.count(), 4, cudaMemcpyDeviceToHost));
            counts.push_back(count);
        }
        for (auto& v : times)
            std::sort(v.begin(), v.end());
        std::sort(counts.begin(), counts.end());
        printf("M=%d trials=%d bf_us=%.2f screen_us=%.2f bf_p95=%.2f screen_p95=%.2f candidates=%d max=%d\n",
               m, trials, times[0][trials / 2], times[1][trials / 2], times[0][trials * 95 / 100],
               times[1][trials * 95 / 100], counts[trials / 2], counts.back());
        for (auto e : execs)
            check(cudaGraphExecDestroy(e));
    }
    for (auto e : events)
        check(cudaEventDestroy(e));
    check(cudaStreamDestroy(s));
    check(cudaFree(out));
    check(cudaFree(scratch));
    check(cudaFree(x));
    check(cudaFree(w));
    check(cudaFree(all));
    return 0;
}
