// Standalone GPU unit test for Tp3RdmaComm (sim_loopback + local DGX Spark HCA probe).
// Verifies:
//   1. Local HCA discovery via ibv_get_device_list (rocep1s0f0, roceP2p1s0f0) + gid_index=3 + MR register.
//   2. sim_loopback=true CUDA-Graph capture and 100-step replay of:
//        allreduce_bf16, allreduce_f32_to_bf16, allreduce_f32_inplace, allmax_top1.
//   3. Large [2048, 5120] BF16 copy path + odd tail sizes + exact bitwise checks.

#include "dsv41_aldrise.cuh"

#include <infiniband/verbs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

using namespace aldrise_dsv41;

static int g_failures = 0;

#define CHECK_CUDA(expr) do { \
    cudaError_t _ce = (expr); \
    if (_ce != cudaSuccess) { \
        fprintf(stderr, "[FAIL] %s:%d CUDA %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_ce)); \
        g_failures++; \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

static uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static void probe_local_hcas() {
    int ndev = 0;
    struct ibv_device** list = ibv_get_device_list(&ndev);
    if (!list || ndev <= 0) {
        fprintf(stderr, "[FAIL] ibv_get_device_list returned no devices\n");
        g_failures++;
        return;
    }
    bool found_a = false, found_b = false;
    printf("[HCA] discovered %d IB devices:", ndev);
    for (int i = 0; i < ndev; ++i) {
        const char* name = ibv_get_device_name(list[i]);
        printf(" %s", name);
        if (strcmp(name, "rocep1s0f0") == 0) found_a = true;
        if (strcmp(name, "roceP2p1s0f0") == 0) found_b = true;
    }
    printf("\n");
    if (!found_a || !found_b) {
        fprintf(stderr, "[FAIL] expected rocep1s0f0=%d roceP2p1s0f0=%d on DGX Spark\n", found_a, found_b);
        g_failures++;
        ibv_free_device_list(list);
        return;
    }

    // Open each active DGX Spark HCA, validate GID, MTU, PD, cudaHostAlloc MR, RC QP INIT.
    const char* need[2] = {"rocep1s0f0", "roceP2p1s0f0"};
    void* mapped = nullptr;
    const size_t probe_bytes = 4u * 1024u * 1024u;
    cudaError_t ce = cudaHostAlloc(&mapped, probe_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[FAIL] cudaHostAlloc mapped probe failed: %s\n", cudaGetErrorString(ce));
        g_failures++;
        ibv_free_device_list(list);
        return;
    }
    memset(mapped, 0, probe_bytes);
    for (int k = 0; k < 2; ++k) {
        struct ibv_device* dev = nullptr;
        for (int i = 0; i < ndev; ++i) {
            if (strcmp(ibv_get_device_name(list[i]), need[k]) == 0) { dev = list[i]; break; }
        }
        struct ibv_context* ctx = ibv_open_device(dev);
        if (!ctx) { fprintf(stderr, "[FAIL] open %s\n", need[k]); g_failures++; continue; }
        struct ibv_port_attr pa{};
        int rc = ibv_query_port(ctx, 1, &pa);
        CHECK_TRUE(rc == 0, "ibv_query_port failed");
        struct ibv_pd* pd = ibv_alloc_pd(ctx);
        CHECK_TRUE(pd != nullptr, "ibv_alloc_pd failed");
        struct ibv_mr* mr = pd ? ibv_reg_mr(pd, mapped, probe_bytes,
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ) : nullptr;
        CHECK_TRUE(mr != nullptr, "ibv_reg_mr on cudaHostAlloc mapped memory failed");
        union ibv_gid gid{};
        rc = ibv_query_gid(ctx, 1, 3, &gid);
        CHECK_TRUE(rc == 0, "ibv_query_gid gid_index=3 failed");
        printf("[HCA] %s: state=%d active_mtu=%d gid[3]=%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x mr=%s\n",
               need[k], static_cast<int>(pa.state), static_cast<int>(pa.active_mtu),
               gid.raw[0], gid.raw[1], gid.raw[2], gid.raw[3], gid.raw[4], gid.raw[5], gid.raw[6], gid.raw[7],
               gid.raw[8], gid.raw[9], gid.raw[10], gid.raw[11], gid.raw[12], gid.raw[13], gid.raw[14], gid.raw[15],
               mr ? "ok" : "FAIL");
        if (mr) {
            struct ibv_cq* cq = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
            struct ibv_qp_init_attr qia{};
            qia.send_cq = cq; qia.recv_cq = cq;
            qia.qp_type = IBV_QPT_RC;
            qia.cap.max_send_wr = 64; qia.cap.max_recv_wr = 64;
            qia.cap.max_send_sge = 1; qia.cap.max_recv_sge = 1;
            qia.cap.max_inline_data = 256;
            struct ibv_qp* qp = cq ? ibv_create_qp(pd, &qia) : nullptr;
            CHECK_TRUE(qp != nullptr, "ibv_create_qp RC failed");
            if (qp) {
                struct ibv_qp_attr qa{};
                qa.qp_state = IBV_QPS_INIT;
                qa.pkey_index = 0;
                qa.port_num = 1;
                qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
                rc = ibv_modify_qp(qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
                CHECK_TRUE(rc == 0, "ibv_modify_qp INIT failed");
                ibv_destroy_qp(qp);
            }
            if (cq) ibv_destroy_cq(cq);
            ibv_dereg_mr(mr);
        }
        if (pd) ibv_dealloc_pd(pd);
        ibv_close_device(ctx);
    }
    cudaFreeHost(mapped);
    ibv_free_device_list(list);
}

static void test_large_bf16_copy(Tp3RdmaComm& comm, cudaStream_t stream) {
    const int count = 2048 * 5120;
    const size_t bytes = static_cast<size_t>(count) * sizeof(__nv_bfloat16);
    std::vector<uint16_t> h_src(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        h_src[static_cast<size_t>(i)] = static_cast<uint16_t>((static_cast<uint32_t>(i) * 2654435761u) >> 16);
    }
    __nv_bfloat16 *d_src = nullptr, *d_dst = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, bytes));
    CHECK_CUDA(cudaMalloc(&d_dst, bytes));
    CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_dst, 0, bytes));
    CHECK_CUDA(comm.allreduce_bf16(d_src, d_dst, count, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<uint16_t> h_dst(static_cast<size_t>(count));
    CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    bool same = (memcmp(h_src.data(), h_dst.data(), bytes) == 0);
    CHECK_TRUE(same, "[2048,5120] BF16 loopback copy mismatch");
    printf("[OK] [2048,5120] BF16 allreduce_bf16 sim identity copy (%zu bytes)\n", bytes);
    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_dst));
}

static void test_odd_tails(Tp3RdmaComm& comm, cudaStream_t stream) {
    const int bf_count = 1003;
    const int f32_count = 1003;
    std::vector<uint16_t> h_bf(bf_count);
    std::vector<float> h_f32(f32_count);
    for (int i = 0; i < bf_count; ++i) {
        h_bf[static_cast<size_t>(i)] = static_cast<uint16_t>(0x3c00u + ((i * 733) & 0x03ffu));
    }
    for (int i = 0; i < f32_count; ++i) {
        h_f32[static_cast<size_t>(i)] = static_cast<float>((i * 37) % 2001 - 1000) * 0.015625f;
    }
    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
    float* d_f32 = nullptr;
    __nv_bfloat16* d_f32_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, bf_count * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, bf_count * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_f32, f32_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_f32_out, f32_count * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_in, h_bf.data(), bf_count * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_f32, h_f32.data(), f32_count * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(comm.allreduce_bf16(d_in, d_out, bf_count, stream));
    CHECK_CUDA(comm.allreduce_f32_to_bf16(d_f32, d_f32_out, f32_count, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<uint16_t> h_out(bf_count);
    std::vector<uint16_t> h_f32_out(f32_count);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, bf_count * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_f32_out.data(), d_f32_out, f32_count * 2, cudaMemcpyDeviceToHost));
    bool ok_bf = (memcmp(h_out.data(), h_bf.data(), bf_count * 2) == 0);
    CHECK_TRUE(ok_bf, "odd BF16 tail copy mismatch");
    bool ok_conv = true;
    for (int i = 0; i < f32_count; ++i) {
        uint16_t exp = host_f32_to_bf16_rn(h_f32[static_cast<size_t>(i)]);
        if (h_f32_out[static_cast<size_t>(i)] != exp) { ok_conv = false; break; }
    }
    CHECK_TRUE(ok_conv, "odd f32->bf16 conversion mismatch");
    printf("[OK] odd-tail tests count=%d (BF16 copy + f32->bf16)\n", bf_count);
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_f32));
    CHECK_CUDA(cudaFree(d_f32_out));
}

static void test_cuda_graph_100_steps(Tp3RdmaComm& comm, cudaStream_t stream) {
    const int bf_count = 5120;
    const int f32_count = 5120;
    const int rows = 8;
    const int inner_steps = 100;

    __nv_bfloat16 *bf_in = nullptr, *bf_out = nullptr;
    float *f32a_in = nullptr, *f32b = nullptr;
    __nv_bfloat16* f32a_out = nullptr;
    Top1Pair *top1_local = nullptr, *top1_global = nullptr;

    CHECK_CUDA(cudaMalloc(&bf_in, bf_count * 2));
    CHECK_CUDA(cudaMalloc(&bf_out, bf_count * 2));
    CHECK_CUDA(cudaMalloc(&f32a_in, f32_count * 4));
    CHECK_CUDA(cudaMalloc(&f32a_out, f32_count * 2));
    CHECK_CUDA(cudaMalloc(&f32b, f32_count * 4));
    CHECK_CUDA(cudaMalloc(&top1_local, rows * sizeof(Top1Pair)));
    CHECK_CUDA(cudaMalloc(&top1_global, rows * sizeof(Top1Pair)));

    std::vector<uint16_t> h_bf(static_cast<size_t>(bf_count));
    std::vector<float> h_f32a(static_cast<size_t>(f32_count));
    std::vector<float> h_f32b(static_cast<size_t>(f32_count));

    auto fill_inputs = [&](int iter) {
        for (int i = 0; i < bf_count; ++i) {
            h_bf[static_cast<size_t>(i)] = static_cast<uint16_t>(((i * 131 + iter * 17) * 2654435761u) >> 16);
        }
        for (int i = 0; i < f32_count; ++i) {
            h_f32a[static_cast<size_t>(i)] = static_cast<float>(((i * 53 + iter * 29) % 4001) - 2000) * 0.0078125f;
            h_f32b[static_cast<size_t>(i)] = static_cast<float>(((i * 17 + iter * 11) % 3001) - 1500) * 0.00390625f + 1.0f;
        }
        Top1Pair h_top[8];
        memset(h_top, 0, sizeof(h_top));
        for (int r = 0; r < rows; ++r) {
            h_top[r].logit = static_cast<float>(r) + static_cast<float>(iter) * 0.25f;
            h_top[r].token_id = 1000 + r * 97 + iter;
        }
        CHECK_CUDA(cudaMemcpy(bf_in, h_bf.data(), bf_count * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(f32a_in, h_f32a.data(), f32_count * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(f32b, h_f32b.data(), f32_count * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(top1_local, h_top, rows * sizeof(Top1Pair), cudaMemcpyHostToDevice));
    };

    fill_inputs(0);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    CHECK_TRUE(ce == cudaSuccess, "cudaStreamBeginCapture failed");
    for (int step = 0; step < inner_steps; ++step) {
        CHECK_CUDA(comm.allreduce_bf16(bf_in, bf_out, bf_count, stream));
        CHECK_CUDA(comm.allreduce_f32_to_bf16(f32a_in, f32a_out, f32_count, stream));
        CHECK_CUDA(comm.allreduce_f32_inplace(f32b, f32_count, stream));
        CHECK_CUDA(comm.allmax_top1(top1_local, top1_global, rows, stream));
    }
    ce = cudaStreamEndCapture(stream, &graph);
    CHECK_TRUE(ce == cudaSuccess, "cudaStreamEndCapture failed");
    if (ce == cudaSuccess) {
        ce = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        CHECK_TRUE(ce == cudaSuccess, "cudaGraphInstantiateWithFlags failed");
    }

    bool all_ok = true;
    const int replays = 100;
    for (int rep = 0; rep < replays && exec != nullptr; ++rep) {
        const int iter = rep;
        fill_inputs(iter);
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_bf_out(static_cast<size_t>(bf_count));
        std::vector<uint16_t> h_f32a_out(static_cast<size_t>(f32_count));
        std::vector<float> h_f32b_out(static_cast<size_t>(f32_count));
        Top1Pair h_top_out[8];
        CHECK_CUDA(cudaMemcpy(h_bf_out.data(), bf_out, bf_count * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_f32a_out.data(), f32a_out, f32_count * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_f32b_out.data(), f32b, f32_count * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_top_out, top1_global, rows * sizeof(Top1Pair), cudaMemcpyDeviceToHost));

        if (memcmp(h_bf_out.data(), h_bf.data(), bf_count * 2) != 0) {
            fprintf(stderr, "[FAIL] replay %d BF16 mismatch\n", rep); all_ok = false; g_failures++; break;
        }
        bool conv_ok = true;
        for (int i = 0; i < f32_count; ++i) {
            uint16_t exp = host_f32_to_bf16_rn(h_f32a[static_cast<size_t>(i)]);
            if (h_f32a_out[static_cast<size_t>(i)] != exp) { conv_ok = false; break; }
        }
        if (!conv_ok) {
            fprintf(stderr, "[FAIL] replay %d f32_to_bf16 mismatch\n", rep); all_ok = false; g_failures++; break;
        }
        if (memcmp(h_f32b_out.data(), h_f32b.data(), f32_count * 4) != 0) {
            fprintf(stderr, "[FAIL] replay %d f32_inplace mismatch\n", rep); all_ok = false; g_failures++; break;
        }
        Top1Pair h_top_in[8];
        CHECK_CUDA(cudaMemcpy(h_top_in, top1_local, rows * sizeof(Top1Pair), cudaMemcpyDeviceToHost));
        if (memcmp(h_top_out, h_top_in, rows * sizeof(Top1Pair)) != 0) {
            fprintf(stderr, "[FAIL] replay %d allmax_top1 mismatch\n", rep); all_ok = false; g_failures++; break;
        }
    }
    if (all_ok) {
        printf("[OK] CUDA Graph capture + %d-step replay x %d graph launches: all 4 collectives exact\n",
               inner_steps, replays);
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    CHECK_CUDA(cudaFree(bf_in));
    CHECK_CUDA(cudaFree(bf_out));
    CHECK_CUDA(cudaFree(f32a_in));
    CHECK_CUDA(cudaFree(f32a_out));
    CHECK_CUDA(cudaFree(f32b));
    CHECK_CUDA(cudaFree(top1_local));
    CHECK_CUDA(cudaFree(top1_global));
}

static void test_sim_control_plane(Tp3RdmaComm& comm) {
    StepControlCmd cmd{};
    cmd.op = 3;
    cmd.start_pos = 7;
    cmd.rows = 1;
    cmd.tokens[0] = 42;
    CHECK_TRUE(comm.broadcast_cmd(&cmd), "sim broadcast_cmd should succeed as no-op");
    int32_t toks[4] = {1, 2, 3, 4};
    CHECK_TRUE(comm.broadcast_prefill_tokens(toks, 4), "sim broadcast_prefill_tokens should succeed as no-op");
    printf("[OK] sim control-plane no-op broadcast_cmd / broadcast_prefill_tokens\n");
}

int main() {
    printf("=== test_b1_rdma (Tp3RdmaComm sim_loopback + local HCA probe) ===\n");
    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "[FAIL] no CUDA device: %s\n", cudaGetErrorString(ce));
        return 2;
    }
    CHECK_CUDA(cudaSetDevice(0));
    printf("[GPU] device count=%d\n", dev_count);

    probe_local_hcas();

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    Tp3RdmaComm comm;
    bool ok = comm.init(0, "127.0.0.1", 29541, true);
    CHECK_TRUE(ok, "Tp3RdmaComm::init(sim_loopback=true) failed");
    CHECK_TRUE(comm.is_sim(), "is_sim() should be true");
    CHECK_TRUE(comm.rank() == 0, "rank() should be 0");
    if (ok) {
        test_sim_control_plane(comm);
        test_odd_tails(comm, stream);
        test_large_bf16_copy(comm, stream);
        test_cuda_graph_100_steps(comm, stream);
        comm.shutdown();
    }
    CHECK_CUDA(cudaStreamDestroy(stream));

    if (g_failures == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        return 0;
    } else {
        printf("=== FAILED: %d failures ===\n", g_failures);
        return 1;
    }
}
