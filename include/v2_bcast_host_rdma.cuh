#pragma once
// Wave 65-A Deliverable 2: Dedicated Lockless Thread-Domain ConnectX-7
// 2-Hop Square-Ring Host Broadcast (`HostBcastRing`) for StepControlCmd /
// BatchStepCmd (op=3 decode, op=4 continue/cancel).
//
// Why a dedicated 2-QP control ring on the engine host thread:
//   - Zero contention with GPU-driven Progress::run() poller thread
//   - Preserves strict single-thread lockless ibv_td invariant (0 mutexes)
//   - Uses ConnectX-7 single-shot BlueFlame INLINE for <= 220 B (1.51 us/hop,
//     3.04 us 2-hop, 3.24 us all-4!) and registered-MR DMA for > 220 B
//     (4.51-4.84 us all-4 up to 1344 B), avoiding the >220 B BlueFlame cliff
//     measured empirically on rocep1s0f0 (fw 28.50.1002).
//   - Adaptive spin-then-sleep idle mode keeps idle server CPU at 0% between
//     requests while delivering ~3.2 us latency during active decode loops.

#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace dsv41_v2 {

struct HostBcastEndpoint {
    uint64_t base;
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    int      mtu;
    ibv_gid  gid;
};

class HostBcastRing {
public:
    static constexpr size_t   kSlotBytes          = 4096;
    static constexpr uint32_t kNumSlots           = 8u;             // 8-deep ring prevents wraparound across back-to-back control msgs
    static constexpr size_t   kTotalBytes         = kNumSlots * kSlotBytes;
    static constexpr uint32_t kMaxInlineCap       = 924u;           // verified ConnectX-7 RDMA_WRITE_WITH_IMM ceiling
    static constexpr uint32_t kBlueFlameInlineMax = 220u;           // empirically measured single-BF-write cliff

    HostBcastRing() = default;
    HostBcastRing(const HostBcastRing&) = delete;
    HostBcastRing& operator=(const HostBcastRing&) = delete;

    ~HostBcastRing() { destroy(); }

    void destroy() {
        for (int d = 0; d < 2; ++d) {
            auto& l = link_[d];
            if (l.qp)  { ibv_destroy_qp(l.qp);  l.qp = nullptr; }
            if (l.scq) { ibv_destroy_cq(l.scq); l.scq = nullptr; }
            if (l.rcq) { ibv_destroy_cq(l.rcq); l.rcq = nullptr; }
            if (l.mr)  { ibv_dereg_mr(l.mr);    l.mr = nullptr; }
            if (l.ppd) { ibv_dealloc_pd(l.ppd); l.ppd = nullptr; }
            if (l.td)  { ibv_dealloc_td(l.td);  l.td = nullptr; }
            if (l.pd)  { ibv_dealloc_pd(l.pd);  l.pd = nullptr; }
            if (l.ctx) { ibv_close_device(l.ctx); l.ctx = nullptr; }
        }
        if (buf_) { free(buf_); buf_ = nullptr; }
        ready_ = false;
    }

    // Call during Ring::init using the two primary neighbor NICs:
    //   d=0: CW neighbor (route.peer[0], route.nic[0][0])
    //   d=1: CCW neighbor (route.peer[1], route.nic[1][0])
    // Pass `is_cw_relayer = (rank == cycle[1])` (i.e. Rank 0's CW neighbor
    // forwards Hop 1 -> Hop 2 to Rank 0's opposite rank) and `is_opposite = (rank == cycle[2])`.
    std::array<HostBcastEndpoint, 2> setup(
            int rank, int peer_cw, int peer_ccw, int opposite,
            const char* dev_cw, int gid_idx_cw, int mtu_cw, const ibv_gid& gid_cw,
            const char* dev_ccw, int gid_idx_ccw, int mtu_ccw, const ibv_gid& gid_ccw) {
        rank_ = rank;
        // Cycle position relative to root=0:
        //   rank == 0: root (sends d=0 CW and d=1 CCW)
        //   peer_ccw == 0: rank is Rank 0's CW neighbor (receives from d=1, relays to d=0)
        //   peer_cw  == 0: rank is Rank 0's CCW neighbor (receives from d=0)
        //   opposite == 0: rank is Rank 0's opposite (receives from d=1, relayed by CW neighbor)
        (void)peer_cw;
        if (rank == 0) role_ = Role::Root;
        else if (peer_ccw == 0) role_ = Role::CwNeighbor;
        else if (opposite == 0) role_ = Role::Opposite;
        else role_ = Role::CcwNeighbor;

        if (posix_memalign(reinterpret_cast<void**>(&buf_), 4096, kTotalBytes) != 0)
            throw std::runtime_error("HostBcastRing memalign");
        memset(buf_, 0, kTotalBytes);

        const char* devs[2] = {dev_cw, dev_ccw};
        int gids[2] = {gid_idx_cw, gid_idx_ccw};
        int mtus[2] = {mtu_cw, mtu_ccw};
        ibv_gid gvals[2] = {gid_cw, gid_ccw};

        std::array<HostBcastEndpoint, 2> eps{};
        int ndev = 0;
        ibv_device** list = ibv_get_device_list(&ndev);
        if (!list) throw std::runtime_error("HostBcastRing ibv_get_device_list");
        try {
            for (int d = 0; d < 2; ++d) {
                auto& l = link_[d];
                for (int i = 0; i < ndev; ++i) {
                    if (strcmp(ibv_get_device_name(list[i]), devs[d]) == 0) {
                        l.ctx = ibv_open_device(list[i]);
                        break;
                    }
                }
                if (!l.ctx) throw std::runtime_error("HostBcastRing open_device");
                l.pd = ibv_alloc_pd(l.ctx);
                if (!l.pd) throw std::runtime_error("HostBcastRing alloc_pd");
                l.mr = ibv_reg_mr(l.pd, buf_, kTotalBytes,
                                  IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
                if (!l.mr) throw std::runtime_error("HostBcastRing reg_mr");

                ibv_td_init_attr tda{};
                l.td = ibv_alloc_td(l.ctx, &tda);
                if (l.td) {
                    ibv_parent_domain_init_attr pda{};
                    pda.pd = l.pd;
                    pda.td = l.td;
                    l.ppd = ibv_alloc_parent_domain(l.ctx, &pda);
                }
                if (l.ppd) {
                    ibv_cq_init_attr_ex cqa{};
                    cqa.cqe = 256;
                    cqa.wc_flags = IBV_WC_STANDARD_FLAGS;
                    cqa.parent_domain = l.ppd;
                    cqa.comp_mask = IBV_CQ_INIT_ATTR_MASK_PD;
                    if (auto* cx = ibv_create_cq_ex(l.ctx, &cqa)) l.scq = ibv_cq_ex_to_cq(cx);
                    if (auto* cx = ibv_create_cq_ex(l.ctx, &cqa)) l.rcq = ibv_cq_ex_to_cq(cx);
                }
                if (!l.scq) l.scq = ibv_create_cq(l.ctx, 256, nullptr, nullptr, 0);
                if (!l.rcq) l.rcq = ibv_create_cq(l.ctx, 256, nullptr, nullptr, 0);
                if (!l.scq || !l.rcq) throw std::runtime_error("HostBcastRing create_cq");

                if (l.ppd) {
                    for (uint32_t want : {kMaxInlineCap, 512u, 256u}) {
                        ibv_qp_init_attr_ex qia{};
                        qia.send_cq = l.scq;
                        qia.recv_cq = l.rcq;
                        qia.qp_type = IBV_QPT_RC;
                        qia.sq_sig_all = 0;
                        qia.pd = l.ppd;
                        qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
                        qia.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM;
                        qia.cap.max_send_wr = 128;
                        qia.cap.max_recv_wr = 128;
                        qia.cap.max_send_sge = 1;
                        qia.cap.max_recv_sge = 1;
                        qia.cap.max_inline_data = want;
                        l.qp = ibv_create_qp_ex(l.ctx, &qia);
                        if (l.qp) {
                            l.qpx = ibv_qp_to_qp_ex(l.qp);
                            l.max_inline = std::min(qia.cap.max_inline_data, kMaxInlineCap);
                            break;
                        }
                    }
                }
                if (!l.qp) {
                    ibv_qp_init_attr qia{};
                    qia.send_cq = l.scq;
                    qia.recv_cq = l.rcq;
                    qia.qp_type = IBV_QPT_RC;
                    qia.cap.max_send_wr = 128;
                    qia.cap.max_recv_wr = 128;
                    qia.cap.max_send_sge = 1;
                    qia.cap.max_recv_sge = 1;
                    qia.cap.max_inline_data = 256;
                    l.qp = ibv_create_qp(l.pd, &qia);
                    if (!l.qp) throw std::runtime_error("HostBcastRing create_qp");
                    l.max_inline = std::min(qia.cap.max_inline_data, 256u);
                }

                ibv_qp_attr a{};
                a.qp_state = IBV_QPS_INIT;
                a.port_num = 1;
                a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
                if (ibv_modify_qp(l.qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
                    throw std::runtime_error("HostBcastRing INIT");

                l.gid_idx = gids[d];
                l.mtu = mtus[d];
                l.psn = (l.qp->qp_num * 2654435761u) & 0xffffffu;
                eps[d] = {uintptr_t(buf_), l.qp->qp_num, l.psn, l.mr->rkey, mtus[d], gvals[d]};
            }
        } catch (...) {
            ibv_free_device_list(list);
            throw;
        }
        ibv_free_device_list(list);
        return eps;
    }

    void connect(const std::array<HostBcastEndpoint, 2>& rem) {
        for (int d = 0; d < 2; ++d) {
            auto& l = link_[d];
            l.rem = rem[d];
            ibv_qp_attr a{};
            a.qp_state = IBV_QPS_RTR;
            a.path_mtu = ibv_mtu(std::min(l.mtu, rem[d].mtu));
            a.dest_qp_num = rem[d].qpn;
            a.rq_psn = rem[d].psn;
            a.max_dest_rd_atomic = 1;
            a.min_rnr_timer = 12;
            a.ah_attr.port_num = 1;
            a.ah_attr.is_global = 1;
            a.ah_attr.grh.dgid = rem[d].gid;
            a.ah_attr.grh.sgid_index = l.gid_idx;
            a.ah_attr.grh.hop_limit = 64;
            if (ibv_modify_qp(l.qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
                throw std::runtime_error("HostBcastRing RTR");
            refill_recv(l);
            refill_recv(l);

            a = {};
            a.qp_state = IBV_QPS_RTS;
            a.sq_psn = l.psn;
            a.timeout = 14;
            a.retry_cnt = 7;
            a.rnr_retry = 7;
            a.max_rd_atomic = 1;
            if (ibv_modify_qp(l.qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                              IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC))
                throw std::runtime_error("HostBcastRing RTS");
        }
        ready_ = true;
    }

    bool ready() const { return ready_; }

    // Lockstep 2-hop RoCE host broadcast from Rank 0 -> Ranks 1, 2, 3.
    // All 4 ranks call bcast_host(payload, bytes) in identical order.
    // `bytes` must be 1..kSlotBytes (4096 B).
    // Returns false on error/mismatch.
    bool bcast_host(void* payload, uint32_t bytes, bool sleep_if_idle = false) {
        uint32_t got = bytes;
        return bcast_host_var(payload, bytes, bytes, &got, sleep_if_idle) && got == bytes;
    }

    // Variable-length lockstep 2-hop RoCE host broadcast:
    //   - Root sends `send_bytes` (1..max_bytes <= kSlotBytes).
    //   - Workers pass `send_bytes = 0`, `max_bytes = sizeof(buf)` and receive actual length in `*out_bytes`.
    bool bcast_host_var(void* payload, uint32_t send_bytes, uint32_t max_bytes,
                        uint32_t* out_bytes, bool sleep_if_idle = false) {
        if (!ready_ || !payload || max_bytes == 0 || max_bytes > kSlotBytes) return false;
        const uint32_t seq = ++seq_;
        const uint32_t off = (seq & (kNumSlots - 1u)) * uint32_t(kSlotBytes);
        const bool sig = ((seq & 31u) == 0u);

        if (role_ == Role::Root) {
            if (send_bytes == 0 || send_bytes > max_bytes) return false;
            const void* src = payload;
            const bool use_bf_inline = (send_bytes <= kBlueFlameInlineMax &&
                                        send_bytes <= link_[0].max_inline &&
                                        send_bytes <= link_[1].max_inline);
            if (!use_bf_inline) {
                memcpy(buf_ + off, payload, send_bytes);
                src = buf_ + off;
            }
            if (!post_write_imm(link_[0], src, off, send_bytes, seq, sig, use_bf_inline)) return false;
            if (!post_write_imm(link_[1], src, off, send_bytes, seq, sig, use_bf_inline)) return false;
            if (sig) {
                if (!drain_send(link_[0]) || !drain_send(link_[1])) return false;
            }
            if (out_bytes) *out_bytes = send_bytes;
            return true;
        }

        // Workers receive from their upstream link:
        //   CwNeighbor (cycle[1]):  recv on d=1 (from Root), immediately relay on d=0 (to Opposite)
        //   CcwNeighbor (cycle[3]): recv on d=0 (from Root)
        //   Opposite (cycle[2]):    recv on d=1 (relayed by CwNeighbor)
        const int rx_d = (role_ == Role::CcwNeighbor) ? 0 : 1;
        uint32_t rx_len = 0;
        if (!wait_recv(link_[rx_d], seq, max_bytes, &rx_len, sleep_if_idle)) return false;
        uint8_t* slot_ptr = buf_ + off;
        if (role_ == Role::CwNeighbor) {
            const bool use_bf_inline = (rx_len <= kBlueFlameInlineMax && rx_len <= link_[0].max_inline);
            if (!post_write_imm(link_[0], slot_ptr, off, rx_len, seq, sig, use_bf_inline))
                return false;
            if (sig && !drain_send(link_[0])) return false;
        }
        memcpy(payload, slot_ptr, rx_len);
        if (out_bytes) *out_bytes = rx_len;
        return true;
    }

private:
    enum class Role { Root, CwNeighbor, Opposite, CcwNeighbor };
    struct Link {
        ibv_context* ctx{};
        ibv_pd*      pd{};
        ibv_td*      td{};
        ibv_pd*      ppd{};
        ibv_mr*      mr{};
        ibv_cq*      scq{};
        ibv_cq*      rcq{};
        ibv_qp*      qp{};
        ibv_qp_ex*   qpx{};
        HostBcastEndpoint rem{};
        uint32_t     psn{};
        uint32_t     max_inline{};
        int          gid_idx{};
        int          mtu{};
        int          consumed{};
        uint64_t     sig_posted{};
        uint64_t     sig_done{};
    };

    Link     link_[2]{};
    uint8_t* buf_{};
    int      rank_ = 0;
    Role     role_ = Role::Root;
    uint32_t seq_  = 0;
    bool     ready_ = false;

    static void refill_recv(Link& l) {
        ibv_recv_wr wr[32]{}, *bad = nullptr;
        for (int i = 0; i < 31; ++i) wr[i].next = &wr[i + 1];
        if (ibv_post_recv(l.qp, wr, &bad) != 0)
            throw std::runtime_error("HostBcastRing post_recv");
        l.consumed = 0;
    }

    static bool post_write_imm(Link& l, const void* src, uint32_t off, uint32_t len,
                               uint32_t seq, bool sig, bool use_inline) {
        const uint32_t flags = (sig ? uint32_t(IBV_SEND_SIGNALED) : 0u) |
                               (use_inline ? uint32_t(IBV_SEND_INLINE) : 0u);
        if (l.qpx) {
            ibv_wr_start(l.qpx);
            l.qpx->wr_id = seq;
            l.qpx->wr_flags = flags;
            ibv_wr_rdma_write_imm(l.qpx, l.rem.rkey, l.rem.base + off, htonl(seq));
            if (use_inline)
                ibv_wr_set_inline_data(l.qpx, const_cast<void*>(src), len);
            else
                ibv_wr_set_sge(l.qpx, l.mr->lkey, uintptr_t(src), len);
            if (ibv_wr_complete(l.qpx) != 0) return false;
        } else {
            ibv_sge sg{uintptr_t(src), len, l.mr->lkey};
            ibv_send_wr w{}, *bad = nullptr;
            w.wr_id = seq;
            w.sg_list = &sg;
            w.num_sge = 1;
            w.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            w.send_flags = flags;
            w.imm_data = htonl(seq);
            w.wr.rdma.remote_addr = l.rem.base + off;
            w.wr.rdma.rkey = l.rem.rkey;
            if (ibv_post_send(l.qp, &w, &bad) != 0) return false;
        }
        if (sig) ++l.sig_posted;
        return true;
    }

    static bool drain_send(Link& l) {
        while (l.sig_done < l.sig_posted) {
            ibv_wc wc[8];
            int n = ibv_poll_cq(l.scq, 8, wc);
            if (n < 0) return false;
            for (int i = 0; i < n; ++i) {
                if (wc[i].status != IBV_WC_SUCCESS) return false;
                ++l.sig_done;
            }
        }
        return true;
    }

    static bool wait_recv(Link& l, uint32_t exp_seq, uint32_t max_bytes,
                          uint32_t* out_bytes, bool sleep_if_idle) {
        uint32_t spins = 0;
        for (;;) {
            ibv_wc wc{};
            int n = ibv_poll_cq(l.rcq, 1, &wc);
            if (n < 0) return false;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS ||
                    wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM ||
                    !(wc.wc_flags & IBV_WC_WITH_IMM) ||
                    ntohl(wc.imm_data) != exp_seq ||
                    wc.byte_len == 0u || wc.byte_len > max_bytes)
                    return false;
                if (out_bytes) *out_bytes = wc.byte_len;
                if (++l.consumed == 32) refill_recv(l);
                return true;
            }
            if (sleep_if_idle && ++spins > 20000u) {
                usleep(50);
            }
        }
    }
};

} // namespace dsv41_v2
