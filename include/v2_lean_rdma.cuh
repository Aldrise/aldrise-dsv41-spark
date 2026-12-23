#pragma once
// ALDRISE DSV41 V2. One ordered CUDA stream per rank, identical collective
// order on all ranks. Synchronize and check() before teardown or host reuse.
#ifndef DSV41_LEAN_RDMA_HOST_TOPO_ONLY
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#endif
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#ifndef DSV41_LEAN_RDMA_HOST_TOPO_ONLY
#include "v2_rank_map.cuh"
#include "v2_fused_ar_mhc.cuh"
#include "v2_bcast_host_rdma.cuh"
#include "v2_direct_tx.cuh"
#endif

namespace dsv41_v2 {
#ifndef DSV41_LEAN_RDMA_HOST_TOPO_ONLY
using BF16 = __nv_bfloat16;
#endif
using u32 = uint32_t;
using Byte = unsigned char;
#ifndef DSV41_LEAN_RDMA_HOST_TOPO_ONLY
constexpr int H = 5120, MaxM = 32768, KV = 1024, FP8Route = 5328;
constexpr u32 Bank = MaxM * H * sizeof(BF16);
#endif
enum Topology { TOPO_HUB_3, TOPO_RING_4 };
enum Op : u32 { Scatter, GatherKV, GatherFP8, Decode, Top1, Top2, Gather, DecodeOwner };
struct Candidate { float logit; int token_id; };
static_assert(sizeof(Candidate) == 8);

namespace detail {
inline void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
inline void syscheck(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string(what) + ": " + strerror(errno));
}

// Pure-C++17 RoCE v2 CIDR filtering, port discovery, and topology solver
// (shared by CUDA Ring and pure-host C++17 unit tests via DSV41_LEAN_RDMA_HOST_TOPO_ONLY).
struct RoceCidr {
    uint32_t net;  // host byte order, pre-masked
    uint32_t mask; // host byte order
};
inline std::vector<RoceCidr> parse_roce_cidrs(const char* spec) {
    std::vector<RoceCidr> out;
    if (!spec || !*spec) return out;
    const char* p = spec;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == ';') ++p;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',' && *p != ';' && *p != ' ' && *p != '\t') ++p;
        std::string tok(start, size_t(p - start));
        int prefix_len = 24;
        size_t slash = tok.find('/');
        std::string ip_str = (slash == std::string::npos) ? tok : tok.substr(0, slash);
        if (slash != std::string::npos) {
            char* end = nullptr;
            long v = std::strtol(tok.c_str() + slash + 1, &end, 10);
            if (!end || *end != '\0' || v < 0 || v > 32) continue;
            prefix_len = int(v);
        }
        in_addr ia{};
        if (inet_pton(AF_INET, ip_str.c_str(), &ia) != 1) continue;
        uint32_t ip_h = ntohl(ia.s_addr);
        uint32_t mask = (prefix_len == 0) ? 0u : (~0u << (32 - prefix_len));
        out.push_back(RoceCidr{ip_h & mask, mask});
    }
    return out;
}
inline bool ipv4_matches_cidrs(uint32_t ip_host, const std::vector<RoceCidr>& cidrs,
                               uint32_t* matched_mask = nullptr) {
    for (const auto& c : cidrs) {
        if ((ip_host & c.mask) == c.net) {
            if (matched_mask) *matched_mask = c.mask;
            return true;
        }
    }
    return false;
}
inline bool gid_extract_ipv4(const ibv_gid& g, uint32_t& ip_host) {
    static constexpr Byte v4map[12] = {0,0,0,0,0,0,0,0,0,0,0xff,0xff};
    if (memcmp(g.raw, v4map, 12) != 0) return false;
    ip_host = (uint32_t(g.raw[12]) << 24) | (uint32_t(g.raw[13]) << 16) |
              (uint32_t(g.raw[14]) << 8)  |  uint32_t(g.raw[15]);
    return ip_host != 0;
}
inline uint32_t lookup_ipv4_netmask(uint32_t ip_host, uint32_t fallback_mask) {
    ifaddrs* ifap = nullptr;
    if (getifaddrs(&ifap) != 0 || !ifap) return fallback_mask;
    uint32_t mask = fallback_mask;
    for (ifaddrs* ifa = ifap; ifa; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        const uint32_t addr = ntohl(reinterpret_cast<const sockaddr_in*>(ifa->ifa_addr)->sin_addr.s_addr);
        if (addr == ip_host) {
            if (ifa->ifa_netmask && ifa->ifa_netmask->sa_family == AF_INET)
                mask = ntohl(reinterpret_cast<const sockaddr_in*>(ifa->ifa_netmask)->sin_addr.s_addr);
            break;
        }
    }
    freeifaddrs(ifap);
    return mask;
}
inline int encode_subnet_key(uint32_t ip_host, uint32_t netmask) {
    const uint32_t net = ip_host & netmask;
    return (netmask & 0xffu) == 0u ? int(net >> 8) : int(net);
}

struct Nic {
    char name[64];
    ibv_gid gid;
    int subnet, idx, mtu;
};
using Catalog = std::array<Nic,4>;
using Devices = std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)>;
inline Devices devices() {
    Devices list(ibv_get_device_list(nullptr), ibv_free_device_list);
    syscheck(bool(list), "verbs devices");
    return list;
}
inline Catalog discover() {
    Catalog cat{};
    const char* cidr_env = std::getenv("DSV41_ROCE_CIDR");
    const bool custom_cidr = (cidr_env && *cidr_env);
    std::vector<RoceCidr> cidrs;
    if (custom_cidr) {
        cidrs = parse_roce_cidrs(cidr_env);
        require(!cidrs.empty(), "invalid DSV41_ROCE_CIDR (expected comma-separated IPv4/prefix list)");
    } else {
        cidrs.push_back(RoceCidr{0x0a4d0000u, 0xffff0000u});
    }
    auto list = devices();
    std::vector<Nic> found;
    for (auto p = list.get(); *p; ++p) {
        std::unique_ptr<ibv_context, decltype(&ibv_close_device)> ctx(ibv_open_device(*p), ibv_close_device);
        ibv_port_attr port{};
        if (!ctx || ibv_query_port(ctx.get(), 1, &port) || port.state != IBV_PORT_ACTIVE) continue;
        for (int i = 0; i < port.gid_tbl_len; ++i) {
            ibv_gid_entry e{};
            if (ibv_query_gid_ex(ctx.get(), 1, i, &e, 0) || e.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
            uint32_t ip_h = 0, matched_mask = 0xffffff00u;
            if (!gid_extract_ipv4(e.gid, ip_h) || !ipv4_matches_cidrs(ip_h, cidrs, &matched_mask)) continue;
            Nic a{};
            snprintf(a.name, sizeof(a.name), "%s", ibv_get_device_name(*p));
            a.gid = e.gid;
            const uint32_t fallback_mask = (matched_mask >= 0xffffff00u) ? matched_mask : 0xffffff00u;
            const uint32_t netmask = custom_cidr ? lookup_ipv4_netmask(ip_h, fallback_mask) : 0xffffff00u;
            a.subnet = encode_subnet_key(ip_h, netmask);
            a.idx = i;
            a.mtu = port.active_mtu;
            found.push_back(a);
            break;
        }
    }
    const int n = int(found.size());
    if (n == 4) {
        for (int i = 0; i < 4; ++i) cat[i] = found[i];
    } else if (n == 2) {
        cat = {found[0], found[1], found[0], found[1]};
    } else if (n == 1) {
        cat = {found[0], found[0], found[0], found[0]};
    } else if (custom_cidr && n > 4) {
        for (int i = 0; i < 4; ++i) cat[i] = found[i];
    } else {
        require(false, custom_cidr
            ? "need 1, 2, or >=4 active RoCE v2 ports matching DSV41_ROCE_CIDR"
            : "need four active 10.77.x.y RoCE v2 ports (or 1-2 switched ports, or set DSV41_ROCE_CIDR)");
    }
    return cat;
}
struct Route {
    int peer[2], opposite, nic[2][2];
};
inline Route solve(const std::array<Catalog,4>& cats, int rank) {
    bool all_p2p = true;
    for (int r = 0; r < 4 && all_p2p; ++r) {
        for (int i = 0; i < 4; ++i) {
            int matches = 0;
            for (const auto& cat : cats) for (const auto& port : cat)
                matches += (port.subnet == cats[r][i].subnet);
            if (matches != 2) { all_p2p = false; break; }
        }
    }

    if (all_p2p) {
        int peer[4][2]{}, degree[4]{}, nic[4][2][2]{};
        for (int r = 0; r < 4; ++r) {
            for (int s = 0; s < 4; ++s) if (s != r) {
                int n = 0, lane[2]{};
                for (int i = 0; i < 4; ++i) for (auto& b : cats[s])
                    if (cats[r][i].subnet == b.subnet) {
                        require(n < 2, "ambiguous rail");
                        lane[n++] = i;
                    }
                if (!n) continue;
                require(n == 2 && degree[r] < 2, "expected two dual-rail neighbors");
                if (uint32_t(cats[r][lane[0]].subnet) > uint32_t(cats[r][lane[1]].subnet))
                    std::swap(lane[0], lane[1]);
                int k = degree[r]++;
                peer[r][k] = s;
                std::copy_n(lane, 2, nic[r][k]);
            }
            require(degree[r] == 2, "incomplete square");
        }
        int cycle[4]{0,peer[0][0],0,peer[0][1]};
        cycle[2] = 6 - cycle[1] - cycle[3];
        int pos = std::find(cycle, cycle + 4, rank) - cycle;
        Route q{{cycle[(pos+1)%4], cycle[(pos+3)%4]}, cycle[(pos+2)%4], {}};
        for (int d = 0; d < 2; ++d)
            std::copy_n(nic[rank][peer[rank][0] != q.peer[d]], 2, q.nic[d]);
        std::swap(q.nic[(pos+1)&1][0], q.nic[(pos+1)&1][1]);
        return q;
    }

    auto subnet_count = [&](int sub) {
        int m = 0;
        for (const auto& cat : cats)
            for (const auto& port : cat)
                m += (port.subnet == sub);
        return m;
    };
    int edge_src[4][2]{}, edge_dst[4][2]{};
    int used[4][4]{};
    for (int e = 0; e < 4; ++e) {
        const int a = e, b = (e + 1) % 4;
        int prev_ia = -1, prev_ib = -1, prev_sub = 0;
        bool has_prev = false;
        for (int k = 0; k < 2; ++k) {
            int best_ia = -1, best_ib = -1, best_score = 1 << 30;
            for (int ia = 0; ia < 4; ++ia) {
                const int sub = cats[a][ia].subnet;
                if (subnet_count(sub) < 4) continue;
                for (int ib = 0; ib < 4; ++ib) {
                    if (cats[b][ib].subnet != sub) continue;
                    int sc = (used[a][ia] + used[b][ib]) * 1000;
                    if (k == 1) {
                        if (ia == prev_ia) sc += 500;
                        if (ib == prev_ib) sc += 500;
                        if (has_prev && sub == prev_sub) sc += 100;
                    }
                    sc += ia * 4 + ib;
                    if (sc < best_score) {
                        best_score = sc;
                        best_ia = ia;
                        best_ib = ib;
                    }
                }
            }
            require(best_ia >= 0, "need point-to-point /24 subnets or switched RoCE fabric (matches >= 4)");
            edge_src[e][k] = best_ia;
            edge_dst[e][k] = best_ib;
            used[a][best_ia]++;
            used[b][best_ib]++;
            prev_ia = best_ia;
            prev_ib = best_ib;
            prev_sub = cats[a][best_ia].subnet;
            has_prev = true;
        }
    }
    const int nxt = (rank + 1) % 4;
    const int prv = (rank + 3) % 4;
    const int opp = (rank + 2) % 4;
    Route q{{nxt, prv}, opp, {{edge_src[rank][0], edge_src[rank][1]},
                              {edge_dst[prv][0],  edge_dst[prv][1]}}};
    std::swap(q.nic[(rank + 1) & 1][0], q.nic[(rank + 1) & 1][1]);
    return q;
}

#ifndef DSV41_LEAN_RDMA_HOST_TOPO_ONLY
inline void cu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct alignas(64) Control {
    u32 seq, bytes, bands, token, width;
    Op op;
    alignas(64) u32 band_ready[16];
    alignas(64) u32 done, error;
    // Per-band completion sequence numbers for streaming gather (W6).
    alignas(64) u32 band_done[16];
    // Dedicated handshake, disjoint from prefill's per-band tokens.
    alignas(64) u32 owner_done;
    alignas(64) u32 owner_ready;
    alignas(64) u32 decode_received;
};
// Small-wire (Decode/Top1/Top2) TX is double-buffered in two dedicated slots
// after the three large banks. Separate slots (never aliasing an RX bank) keep
// the staging kernel for seq N safe while seq N-1 still consumes its RX data.
static constexpr size_t SmallTxBytes = 4ull << 20; // 4 MiB per slot (>128x5120x4B)
// Decode stores one full contribution per rank in the selected RX bank.
static constexpr size_t MaxSmallF32 = SmallTxBytes / sizeof(float);
static_assert(MaxSmallF32 >= 256 && 4 * SmallTxBytes <= Bank);
inline bool w51_ar_fast() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W51_AR_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline bool w55_ar_b1() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W55_AR_B1");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline bool w57_pipe_fence() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W57_PIPE_FENCE");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline bool w52_ar_ring() {
    // Read only at enqueue/capture. A graph contains the complete protocol.
    const char* v = std::getenv("DSV41_W52_AR_RING");
    return v && v[0] == '1' && !v[1];
}
// Wave 72: allow 1-lane DecodeOwner (avoids dual-rail CX-7 pause storms on 40-120 KiB shards)
// and pipelined send-CQ fence retirement after release(&c->done, seq) (0-ULP bit-exact).
inline int w72_owner_lanes_mode() {
    static const int m = [] {
        const char* v = std::getenv("DSV41_W72_OWNER_LANES");
        return (v && *v) ? std::atoi(v) : 0; // 0=legacy 2 lanes, 1=force 1 lane, 2=wire_lanes(n)
    }();
    return m;
}
inline bool w72_owner_pipe_fence() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W72_OWNER_PIPE_FENCE");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
// Wave 73-r19/r21 (Cut B): Last-CTA atomic doorbell fusion for DecodeOwner & Decode stage_kick
// (0=off [default], 1=both, 2=Decode M<owner_min_m only, 3=DecodeOwner M>=owner_min_m only; 0-ULP).
inline int w73_owner_fast_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_OWNER_FAST");
        return (v && *v) ? std::max(0, std::min(3, std::atoi(v))) : 0;
    }();
    return mode;
}
inline bool w73_owner_fast() { return w73_owner_fast_mode() != 0; }
inline bool w73_owner_fast_decode() {
    const int m = w73_owner_fast_mode();
    return m == 1 || m == 2;
}
inline bool w73_owner_fast_owner() {
    const int m = w73_owner_fast_mode();
    return m == 1 || m == 3;
}
// Wave 73-r21/r23: extend compact 1-WQE/rail B1DecodeWidth protocol up to M <= B1_AR_MAX_M
// on multi-SM decode ARs (default 11; up to 64 for single-phase direct Decode A/B vs DecodeOwner; 0-ULP).
inline int w73_b1_ar_max_m() {
    static const int lim = [] {
        const char* v = std::getenv("DSV41_W73_B1_AR_MAX_M");
        return (v && *v) ? std::max(11, std::min(64, std::atoi(v))) : 11;
    }();
    return lim;
}
// Wave 73-r23 / Wave 73-r25: 1-thread-per-CTA __threadfence_system() in small_decode_copy & decode_owner
// (256x fewer NVLink-C2C MEMBAR.SYS fences/step via PTX cumulative bar.sync + fence.sc.sys; default 1, 0=off, 0-ULP).
inline bool w73_ar_fence1() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_AR_FENCE1");
        return !(v && v[0] == '0' && !v[1]);
    }();
    return on;
}
// Wave 73-r34 (Cut A): 1-Fence Owner-AG & Decode Kick (opt-in, default 0, 0-ULP exact).
// Removes per-CTA __threadfence_system() from multi-CTA small_decode_copy & decode_owner
// and issues ONE single __threadfence_system() inside the stream-serialized kick CTA
// (decode_owner CTA 0 before seq publish, dsv41_v2_kick_owner_ag before owner_ready,
// and dsv41_v2_kick_decode before seq publish) -> 2,560 -> 160 NVLink-C2C fences/step (16x cut!).
// Modes: 0=off, 1=full blocks/reducers (<=48), 2=cap 16 CTAs, 3=cap 8 CTAs, 4=cap 4 CTAs.
inline int w73_ar_kick_fence_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_AR_KICK_FENCE");
        return (v && *v) ? std::max(0, std::min(4, std::atoi(v))) : 0;
    }();
    return mode;
}
// Wave 73-r25 / r42: extend single-CTA fused small_decode_copy_and_kick (1 CTA x 1024 threads,
// 1 __threadfence_system(), 0 atomics, 0 second dsv41_v2_kick_decode launch) from M==1 to
// M <= AR_1CTA_MAX_M (default 8; r42 raises clamp 15->32 for Struct M=16 & Chain2/C=4 M=9..24;
// set 1 to revert to M==1 only; 0-ULP bit-exact).
inline int w73_ar_1cta_max_m() {
    static const int lim = [] {
        const char* v = std::getenv("DSV41_W73_AR_1CTA_MAX_M");
        return (v && *v) ? std::max(1, std::min(32, std::atoi(v))) : 8;
    }();
    return lim;
}
inline int w73_owner_min_m() {
    static const int lim = [] {
        const char* v = std::getenv("DSV41_W73_OWNER_MIN_M");
        return (v && *v) ? std::max(12, std::min(65, std::atoi(v))) : 16;
    }();
    return lim;
}
// Wave 73-r40: Banded Owner-AG (opt-in, default 0, 0-ULP bit-exact, 1.5x Owner-AG wire).
// Overlaps 75% of Phase-1 Owner-AG scatter + eliminates small_decode_copy inside
// down_fused_w66_zs_bandov (W2) and wo_b_w73_bandov (wo_b) for M >= owner_min_m, M % 4 == 0:
//   0 = off (default)
//   1 = MoE W2 only (G=96, Phase-1 lanes=1)
//   2 = MoE W2 (G=96) + wo_b (WN=8 G=48), Phase-1 lanes=1
//   3 = MoE W2 only (G=96, Phase-1 lanes=2)
//   4 = MoE W2 (G=96) + wo_b (WN=8 G=48), Phase-1 lanes=2
//   5 = wo_b only (WN=8 G=48), Phase-1 lanes=1
//   6 = MoE W2 (G=160) + wo_b (WN=8 G=48), Phase-1 lanes=1
inline int w73_owner_bandov_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_OWNER_BANDOV");
        return (v && *v) ? std::max(0, std::min(6, std::atoi(v))) : 0;
    }();
    return mode;
}
inline int w73_owner_bandov_p1_lanes() {
    const int m = w73_owner_bandov_mode();
    return (m == 3 || m == 4) ? 2 : 1;
}
// Wave 73-r42: optional lower M threshold for Banded Owner-AG (default 0 = inherit OWNER_MIN_M).
// Set 12 or 16 to cover Staggered C=4 (M=12, 16, 20, 24) while keeping non-banded fallback at OWNER_MIN_M.
inline int w73_owner_bandov_min_m() {
    static const int lim = [] {
        const char* v = std::getenv("DSV41_W73_OWNER_BANDOV_MIN_M");
        if (!v || !*v) return 0;
        const int x = std::atoi(v);
        return (x <= 0) ? 0 : std::max(8, std::min(64, x));
    }();
    return lim;
}
inline int w72_fast_decode_max_m() {
    static const int lim = [] {
        const char* v = std::getenv("DSV41_W72_FAST_DECODE_MAX_M");
        return (v && *v) ? std::max(32, std::min(64, std::atoi(v))) : 32;
    }();
    return lim;
}
inline bool w65_fused_ar_mhc_split() {
    // Wave 70-S: SplitC=4/5 rescue for W65_FUSED_AR_MHC on low-M decode (M<=12).
    // Enabled by default whenever W65_FUSED_AR_MHC is active unless explicitly
    // disabled via DSV41_W65_FUSED_AR_MHC_SPLIT=0 (or DSV41_W65_FUSED_AR_MHC=0).
    const char* s = std::getenv("DSV41_W65_FUSED_AR_MHC_SPLIT");
    if (s && *s) return !(s[0] == '0' && !s[1]);
    const char* f = std::getenv("DSV41_W65_FUSED_AR_MHC");
    return !f || !(f[0] == '0' && !f[1]);
}
struct View {
    Control* ctrl;
    Byte* tx;
    int rank;
    u32 bank;
    Byte* tx_s0;
    Byte* tx_s1;
    u32* dflag = nullptr; // Wave 45: device-scope split-allreduce handshake
    __host__ __device__ Byte* rx(u32 seq) const { return tx + bank * (1 + (seq & 1)); }
    __host__ __device__ Byte* tx_for(u32 seq) const { return (seq & 1) ? tx_s1 : tx_s0; }
    __device__ const Byte* src(int r, u32 stride, u32 seq) const {
        return r == rank ? tx : rx(seq) + r * stride;
    }
};

__device__ inline void store_sys(u32* p, u32 v) {
    asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(p), "r"(v) : "memory");
}
__device__ inline u32 load_sys(const u32* p) {
    u32 v;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ inline u32 publish(Control* c, Op op, u32 bytes, u32 bands=1, u32 token=0, u32 width=0) {
    // Wave 44: acquire the sequence counter from system scope (a plain load can
    // hit a stale L1 line in a separate follow-up kernel and republish a seq
    // the host poller already consumed).
    u32 seq = load_sys(&c->seq) + 1;
    c->op = op;
    c->bytes = bytes;
    c->bands = bands;
    c->width = width;
    // Keep RX parity alternating through sequence wrap. Zero means unready.
    if (op == Scatter) c->token = token ? token : (seq ? seq : 1);
    else c->token = token;
    store_sys(&c->seq, seq);
    return seq;
}
__device__ inline bool wait_done(Control* c, u32 seq, const u32* completion = nullptr) {
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (u32 i = 1; load_sys(completion ? completion : &c->done) != seq; ++i) {
        if (!(i & 1023)) {
            if (load_sys(&c->error)) return false;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start > 30000000000ull) { store_sys(&c->error, 2); return false; }
        }
    }
    return true;
}

static __global__ void arm(Control* c, u32 bytes, int bands, u32 token) {
    if (!threadIdx.x) {
        for (int i = 0; i < bands; ++i) c->band_ready[i] = 0;
        publish(c, Scatter, bytes, bands, token, 0);
    }
}
// Wave 72-r12 (Block C2): arm 4-band Direct-TX Decode RedAsync before down_fused_w66_zs_kernel.
// Clears per-band ready/cnt/dflag slots, publishes Decode op+seq to CPU poller, and stores seq
// in dflag[1] for fused_ring_wait_ar_mhc_rmsnorm_split_kernel<..., Banded=true>.
static __global__ void arm_decode_banded(Control* c, u32* dflag, u32* band_cnt,
                                         u32 bytes, u32 bands) {
    if (!threadIdx.x) {
        for (u32 i = 0; i < bands; ++i) {
            c->band_ready[i] = 0u;
            band_cnt[i] = 0u;
            dflag[2 + i] = 0u;
        }
        band_cnt[4] = 0u; // Wave 73-r38: self-resetting persistent tile work cursor
        const u32 seq = load_sys(&c->seq) + 1u;
        const u32 tok = seq ? seq : 1u;
        c->owner_ready = seq - 1u;
        c->owner_done = seq - 1u;
        dflag[0] = 0u;
        dflag[1] = seq;
        c->op = Decode;
        c->bytes = bytes;
        c->bands = bands;
        c->width = 0u;
        c->token = tok;
        __threadfence();
        store_sys(&c->seq, seq);
    }
}
// Wave 73-r40: arm 4-band Owner-AG Phase-1 scatter before W2 / wo_b bandov producer.
// Clears band_ready/band_cnt/dflag[0], stores seq in dflag[1], and publishes DecodeOwner
// with bands=4 & token=tok so CPU poller streams Bands 0..2 inside W2/wo_b (1.5x wire).
static __global__ void arm_owner_banded(Control* c, u32* dflag, u32* band_cnt,
                                        u32 bytes, u32 bands) {
    if (!threadIdx.x) {
        for (u32 i = 0; i < bands; ++i) {
            c->band_ready[i] = 0u;
            band_cnt[i] = 0u;
        }
        band_cnt[4] = 0u;
        const u32 seq = load_sys(&c->seq) + 1u;
        const u32 tok = seq ? seq : 1u;
        c->owner_ready = seq - 1u;
        c->owner_done = seq - 1u;
        dflag[0] = 0u;
        dflag[1] = seq;
        c->op = DecodeOwner;
        c->bytes = bytes;
        c->bands = bands;
        c->width = 2u;
        c->token = tok;
        __threadfence();
        store_sys(&c->seq, seq);
    }
}
// Non-blocking publish: one warp records the command and exits immediately.
// The CPU poller and ConnectX-7 NICs move the data in the background with zero
// SM occupancy. The host tracks the matching monotonically increasing seq.
static __global__ void dsv41_v2_kick(Control* c, Op op, u32 bytes, u32 bands, u32 width, u32 token) {
    if (!threadIdx.x) {
        __threadfence_system();
        publish(c, op, bytes, bands, token, width);
    }
}
// Wave 73: Band-ready streaming AllGather arm + per-band publish kernels.
// Clears band_ready[0..bands-1] and publishes nonzero token so the CPU poller
// enters exchange_gather_ready_pipelined and fires each band on RoCE the
// microsecond the GPU finishes mHC-A + route_sp + patch_route for that band.
static __global__ void arm_gather_banded(Control* c, Op op, u32 bytes, u32 bands, u32 width) {
    if (!threadIdx.x) {
        for (u32 i = 0; i < bands; ++i) c->band_ready[i] = 0u;
        const u32 seq = load_sys(&c->seq) + 1u;
        const u32 tok = seq ? seq : 1u;
        c->op = op;
        c->bytes = bytes;
        c->bands = bands;
        c->width = width;
        c->token = tok;
        __threadfence_system();
        store_sys(&c->seq, seq);
    }
}
static __global__ void dsv41_v2_publish_gather_band(Control* c, u32 band) {
    if (!threadIdx.x) {
        __threadfence_system();
        const u32 tok = load_sys(&c->token);
        store_sys(&c->band_ready[band], tok);
    }
}
static __global__ void dsv41_v2_wait_owner_done(Control* c) {
    if (!threadIdx.x) {
        const u32 seq = load_sys(&c->seq);
        while (load_sys(&c->owner_done) < seq) {
            if (load_sys(&c->error)) break;
        }
    }
}
static __global__ void dsv41_v2_wait(Control* c) {
    if (!threadIdx.x) wait_done(c, load_sys(&c->seq));
}
// Wave 73-r42: Wait once on host-mapped Control and latch (seq, error) into L2-cached
// device DRAM (dev_meta[0..1]), eliminating 4,096x2 uncached ld.acquire.sys host reads.
static __global__ void dsv41_v2_wait_latch(Control* c, u32* dev_meta) {
    if (!threadIdx.x) {
        const u32 seq = load_sys(&c->seq);
        wait_done(c, seq);
        dev_meta[0] = seq;
        dev_meta[1] = load_sys(&c->error);
    }
}
static __global__ void rs_wait_band_latch(Control* c, u32 band, u32* dev_meta) {
    if (!threadIdx.x) {
        const u32 seq = load_sys(&c->seq);
        while (load_sys(&c->band_done[band]) < seq) {
            if (load_sys(&c->error)) break;
        }
        dev_meta[0] = seq;
        dev_meta[1] = load_sys(&c->error);
    }
}

// Explicit PTX keeps subnormals even when the enclosing engine uses
// --use_fast_math (which adds .ftz to the CUDA __fadd_rn intrinsic).
__device__ inline float add(float x, float y) {
    float z;
    asm("add.rn.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}
__device__ inline float mul(float x, float y) {
    float z;
    asm("mul.rn.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}
// Wave 21: UE8M0 decode (matches v2_moe_fp4::ue8m0_to_f) and E4M3x2 -> F16x2.
__device__ inline float e8m0_to_f32(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(u32(e) << 23);
}
__device__ inline uint32_t cvt_e4m3x2_f16x2(uint16_t two) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(two));
    return h;
}
__device__ inline void accum_fp8x16(const uint4& v, float s, float* acc) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t a = cvt_e4m3x2_f16x2(uint16_t(w[j] & 0xffffu));
        const uint32_t b = cvt_e4m3x2_f16x2(uint16_t(w[j] >> 16));
        __half2 ha, hb;
        memcpy(&ha, &a, 4);
        memcpy(&hb, &b, 4);
        const float2 fa = __half22float2(ha), fb = __half22float2(hb);
        acc[4 * j + 0] = add(acc[4 * j + 0], mul(fa.x, s));
        acc[4 * j + 1] = add(acc[4 * j + 1], mul(fa.y, s));
        acc[4 * j + 2] = add(acc[4 * j + 2], mul(fb.x, s));
        acc[4 * j + 3] = add(acc[4 * j + 3], mul(fb.y, s));
    }
}
__device__ inline uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &p, 4);
    return u;
}
__device__ inline void store_bf16x32(BF16* dst, const float* acc) {
    uint4 o[4];
    uint32_t* w = reinterpret_cast<uint32_t*>(o);
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = pack_bf16x2(acc[2 * i], acc[2 * i + 1]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(dst)[i] = o[i];
}
__device__ __forceinline__ uint4 sum8_values(uint4 a, uint4 b, uint4 c, uint4 d) {
    union Pack { uint4 vec; unsigned short bits[8]; };
    Pack x{a}, y{b}, z{c}, w{d}, out;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float p = __uint_as_float(u32(x.bits[i]) << 16);
        float q = __uint_as_float(u32(y.bits[i]) << 16);
        float r = __uint_as_float(u32(z.bits[i]) << 16);
        float s = __uint_as_float(u32(w.bits[i]) << 16);
        float t = add(add(add(p, q), r), s);
        out.bits[i] = __bfloat16_as_ushort(__float2bfloat16_rn(t));
    }
    return out.vec;
}

__device__ inline uint4 sum8(const uint4* a, const uint4* b, const uint4* c, const uint4* d) {
    return sum8_values(__ldcv(a), __ldcv(b), __ldcv(c), __ldcv(d));
}

// Only the local input is CUDA-owned and reusable. Never cache NIC-written RX.
// Read the three peers in ascending order and insert self at its original rank.
__device__ __forceinline__ uint4 sum8_local(const uint4* rx, u32 stride, int rank, uint4 self) {
    const uint4 a = __ldcv(rx + (rank == 0) * stride);
    const uint4 b = __ldcv(rx + (1 + (rank <= 1)) * stride);
    const uint4 c = __ldcv(rx + (2 + (rank <= 2)) * stride);
    return sum8_values(rank == 0 ? self : a, rank == 1 ? self : rank == 0 ? a : b,
                       rank == 2 ? self : rank == 3 ? c : b, rank == 3 ? self : c);
}

// The local W2 contribution stays in TX. RX[self] is free for relay scratch.
static __global__ void reduce_rs(View v, uint4* out, u32 stride, u32 bands) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const uint4* in[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = (const uint4*)((r == v.rank ? v.tx : v.rx(seq)) + r * stride);
    const u32 width = H / (8 * bands), size = stride / (16 * bands);
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < stride / 16; i += blockDim.x * gridDim.x) {
        u32 band = i / size, j = i % size;
        out[(j / width) * (H / 8) + band * width + j % width] =
            sum8(in[0] + i, in[1] + i, in[2] + i, in[3] + i);
    }
}
// Wave 21: single-band BF16 reduce (bit-identical sum8 order to reduce_rs).
// Launched per band after Control::band_done[b] is published by the poller.
static __global__ void reduce_rs_band(View v, uint4* out, u32 stride, u32 bands, u32 band) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const uint4* in[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = (const uint4*)((r == v.rank ? v.tx : v.rx(seq)) + r * stride);
    const u32 width = H / (8 * bands), size = stride / (16 * bands);
    const u32 i0 = band * size;
    for (u32 j = blockIdx.x * blockDim.x + threadIdx.x; j < size; j += blockDim.x * gridDim.x) {
        const u32 i = i0 + j;
        out[(j / width) * (H / 8) + band * width + j % width] =
            sum8(in[0] + i, in[1] + i, in[2] + i, in[3] + i);
    }
}
// Wait until the CPU poller has published band b's completion sequence.
static __global__ void rs_wait_band(Control* c, u32 band) {
    if (!threadIdx.x) {
        const u32 seq = load_sys(&c->seq);
        while (load_sys(&c->band_done[band]) < seq) {
            if (load_sys(&c->error)) break;
        }
    }
}
// Wave 22: 100% coalesced warp-per-row MXFP8 reduce (zero 1-byte or strided
// accesses). One warp owns one full band row (width = 1280 or 640 cols) and
// walks it in 256-column pairs (two 128-column slices):
//   * data: per pair/rank, 32 lanes read 32 consecutive uint2 = 256 B (two
//     full 128-byte cache lines) with one load instruction; all four rank
//     loads are hoisted ahead of any dependent arithmetic to keep ~1 KiB in
//     flight per warp on cudaHostAlloc-mapped TX/RX memory.
//   * scales: lanes 0..sl_row-1 load the row's scale words (4 UE8M0 bytes per
//     uint32) as one contiguous uint32 burst per rank (40 B for bands=4, 20 B
//     for bands=8) instead of sparse 4-byte reads; one shfl per rank selects
//     word s0 or s0+1 for each half-warp.
//   * output: 32 lanes write 512 contiguous BF16 bytes (one uint4 store =
//     four full 128-byte cache lines).
// FP32 non-ftz accumulation order is identical to the Wave-21 block kernel
// (r=0..3, add(acc, mul(f, s))) so the output is bit-exact.
__device__ inline void mxfp8_accum8(const uint2& f, float s, float& a0, float& a1,
                                    float& a2, float& a3, float& a4, float& a5,
                                    float& a6, float& a7) {
    const uint32_t h0 = cvt_e4m3x2_f16x2(uint16_t(f.x & 0xffffu));
    const uint32_t h1 = cvt_e4m3x2_f16x2(uint16_t(f.x >> 16));
    const uint32_t h2 = cvt_e4m3x2_f16x2(uint16_t(f.y & 0xffffu));
    const uint32_t h3 = cvt_e4m3x2_f16x2(uint16_t(f.y >> 16));
    __half2 q0, q1, q2, q3;
    memcpy(&q0, &h0, 4);
    memcpy(&q1, &h1, 4);
    memcpy(&q2, &h2, 4);
    memcpy(&q3, &h3, 4);
    const float2 p0 = __half22float2(q0), p1 = __half22float2(q1);
    const float2 p2 = __half22float2(q2), p3 = __half22float2(q3);
    a0 = add(a0, mul(p0.x, s));
    a1 = add(a1, mul(p0.y, s));
    a2 = add(a2, mul(p1.x, s));
    a3 = add(a3, mul(p1.y, s));
    a4 = add(a4, mul(p2.x, s));
    a5 = add(a5, mul(p2.y, s));
    a6 = add(a6, mul(p3.x, s));
    a7 = add(a7, mul(p3.y, s));
}
// One warp owns one full band row and walks it in 256-column pairs (two
// 128-column slices):
//   * data: per pair/rank, 32 lanes read 32 consecutive uint2 = 256 B (two
//     full 128-byte cache lines) with one load instruction, all four ranks
//     hoisted (1 KiB in flight per warp) on cudaHostAlloc-mapped TX/RX.
//   * scales: lanes 0..sl_row-1 load the row's scale words as one contiguous
//     uint32 burst per rank (40 B bands=4, 20 B bands=8), then one shfl per
//     rank broadcasts word s0 or s0+1 to each half-warp.
//   * output: 32 lanes write 512 contiguous BF16 bytes (one uint4 store =
//     four full 128-byte cache lines).
__device__ inline void mxfp8_rs_row(const Byte* i0, const Byte* i1, const Byte* i2,
                                    const Byte* i3, BF16* out, u32 width, u32 row,
                                    u32 band_col0, u32 sl_row, size_t sc_off,
                                    u32 scale_stride, u32 lane) {
    const size_t data_row = (size_t)row * (size_t)width;
    const size_t sc_row = sc_off + (size_t)row * (size_t)scale_stride;
    uint32_t sw0 = 0u, sw1 = 0u, sw2 = 0u, sw3 = 0u;
    if (lane < sl_row) {
        const size_t off = sc_row + (size_t)lane * 4u;
        sw0 = __ldcv(reinterpret_cast<const uint32_t*>(i0 + off));
        sw1 = __ldcv(reinterpret_cast<const uint32_t*>(i1 + off));
        sw2 = __ldcv(reinterpret_cast<const uint32_t*>(i2 + off));
        sw3 = __ldcv(reinterpret_cast<const uint32_t*>(i3 + off));
    }
    const u32 sh = ((lane >> 2) & 3u) * 8u;
    const u32 lane8 = lane * 8u;
    const u32 n_pairs = (sl_row + 1u) >> 1;
    for (u32 p = 0; p < n_pairs; ++p) {
        const u32 s0 = p * 2u;
        const u32 rem = width - s0 * 128u;
        const bool active = lane8 < rem;
        const size_t doff = data_row + (size_t)s0 * 128u + (size_t)lane8;
        uint2 v0 = make_uint2(0, 0), v1 = make_uint2(0, 0);
        uint2 v2 = make_uint2(0, 0), v3 = make_uint2(0, 0);
        if (active) {
            v0 = __ldcv(reinterpret_cast<const uint2*>(i0 + doff));
            v1 = __ldcv(reinterpret_cast<const uint2*>(i1 + doff));
            v2 = __ldcv(reinterpret_cast<const uint2*>(i2 + doff));
            v3 = __ldcv(reinterpret_cast<const uint2*>(i3 + doff));
        }
        const int src = int(s0) + int(lane >> 4);
        const uint32_t c0 = __shfl_sync(0xffffffffu, sw0, src);
        const uint32_t c1 = __shfl_sync(0xffffffffu, sw1, src);
        const uint32_t c2 = __shfl_sync(0xffffffffu, sw2, src);
        const uint32_t c3 = __shfl_sync(0xffffffffu, sw3, src);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        mxfp8_accum8(v0, e8m0_to_f32(uint8_t((c0 >> sh) & 0xffu)), a0, a1, a2, a3, a4, a5, a6, a7);
        mxfp8_accum8(v1, e8m0_to_f32(uint8_t((c1 >> sh) & 0xffu)), a0, a1, a2, a3, a4, a5, a6, a7);
        mxfp8_accum8(v2, e8m0_to_f32(uint8_t((c2 >> sh) & 0xffu)), a0, a1, a2, a3, a4, a5, a6, a7);
        mxfp8_accum8(v3, e8m0_to_f32(uint8_t((c3 >> sh) & 0xffu)), a0, a1, a2, a3, a4, a5, a6, a7);
        if (active) {
            uint4 pk;
            pk.x = pack_bf16x2(a0, a1);
            pk.y = pack_bf16x2(a2, a3);
            pk.z = pack_bf16x2(a4, a5);
            pk.w = pack_bf16x2(a6, a7);
            BF16* dst = out + (size_t)row * (size_t)H +
                        (size_t)(band_col0 + s0 * 128u) + (size_t)lane8;
            *reinterpret_cast<uint4*>(dst) = pk;
        }
    }
}
// Wave 21/22: MXFP8 block-32 reduce of one owner-band. Each band block holds
// [loc_pad * width] E4M3 data bytes followed by [loc_pad * scale_stride]
// UE8M0 bytes. Sum the four ranks in FP32 (non-ftz), write BF16 out[H*row].
static __global__ void reduce_rs_band_mxfp8(View v, BF16* out, u32 stride, u32 bands,
                                             u32 band, int loc_pad, u32 scale_stride) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const Byte* in[4];
    const u32 band_bytes = stride / bands;
#pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = (const Byte*)((r == v.rank ? v.tx : v.rx(seq))) +
                (size_t)r * stride + (size_t)band * band_bytes;
    const u32 width = u32(H) / bands;
    const u32 sl_row = (width + 127u) / 128u;
    const size_t sc_off = (size_t)loc_pad * (size_t)width;
    const u32 lane = threadIdx.x & 31u;
    const u32 wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const u32 wstride = gridDim.x * (blockDim.x >> 5);
    for (u32 row = wid; row < u32(loc_pad); row += wstride)
        mxfp8_rs_row(in[0], in[1], in[2], in[3], out, width, row,
                     band * width, sl_row, sc_off, scale_stride, lane);
}
// Wave 22: single-launch full-band coalesced MXFP8 reduce (RS_FP8_PIPE=0 path).
static __global__ void reduce_rs_mxfp8(View v, BF16* out, u32 stride, u32 bands,
                                       int loc_pad, u32 scale_stride) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const Byte* in[4];
    const u32 band_bytes = stride / bands;
#pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = (const Byte*)((r == v.rank ? v.tx : v.rx(seq))) + (size_t)r * stride;
    const u32 width = u32(H) / bands;
    const u32 sl_row = (width + 127u) / 128u;
    const size_t sc_off = (size_t)loc_pad * (size_t)width;
    const u32 lane = threadIdx.x & 31u;
    const u32 wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const u32 wstride = gridDim.x * (blockDim.x >> 5);
    for (u32 band = 0; band < bands; ++band) {
        const size_t boff = (size_t)band * band_bytes;
        const Byte* i0 = in[0] + boff;
        const Byte* i1 = in[1] + boff;
        const Byte* i2 = in[2] + boff;
        const Byte* i3 = in[3] + boff;
        for (u32 row = wid; row < u32(loc_pad); row += wstride)
            mxfp8_rs_row(i0, i1, i2, i3, out, width, row,
                         band * width, sl_row, sc_off, scale_stride, lane);
    }
}

// Wave 50-C. Dedicated to FFN post + next collapse, with optional MX4
// emit (modes 0/5). mhc_kernels_impl.cuh defines non-inline global kernels
// in a different TU. Mirror its small arithmetic helpers here to avoid
// linking a second copy of that TU into every ring client.
namespace rs_mhc {
constexpr int kMhc = 4, kDim = H, kStream = H * kMhc;
// Block.hc_pre returns the residual dtype before RMSNorm. Keep both the
// norm numerator and its sum of squares on that same BF16 boundary.
__device__ __forceinline__ float collapsed_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// model.py forms four FP32 products in a separate tensor, then sums dim=2.
// The following reduction is serial (four elements, strided channels). Avoid
// contracting an add into the previous multiply, even under --use_fast_math.
__device__ __forceinline__ float hc_sum4(float p0, float p1, float p2, float p3,
                                        float x0, float x1, float x2, float x3) {
    const float a = __fmul_rn(p0, x0), b = __fmul_rn(p1, x1);
    const float c = __fmul_rn(p2, x2), d = __fmul_rn(p3, x3);
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

__device__ __forceinline__ float hc_post_value(float p, float x,
                                               float c0, float c1, float c2, float c3,
                                               float r0, float r1, float r2, float r3) {
    const float subtotal = hc_sum4(c0, c1, c2, c3, r0, r1, r2, r3);
    return __fadd_rn(__fmul_rn(p, x), subtotal);
}

// PyTorch MeanOps projects the local sum by multiplying by the FP32
// reciprocal. The added epsilon is a separate FP32 operation before rsqrt.
template<int D>
__device__ __forceinline__ float hc_inv_rms(float sq) {
    return rsqrtf(__fadd_rn(__fmul_rn(sq, 1.f / float(D)), 1e-20f));
}

// Bit-exact copies of dsv41_aldrise.cuh UE8M0 helpers for standalone inclusion.
__device__ __forceinline__ uint8_t mhc_ue8m0_ceil(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}
__device__ __forceinline__ float mhc_ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}
__device__ __forceinline__ uint32_t mhc_e2m1x2_u8(float lo, float hi) {
    uint32_t r;
    asm("{\n\t.reg .b8 t;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n\t"
        "cvt.u32.u8 %0, t;\n\t}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void mhc_store_scales4(uint8_t* dst, uint32_t ue, int tid) {
    const int lane = tid & 31;
    const int base = lane & 16;
    const uint32_t u0 = __shfl_sync(0xffffffffu, ue, base + 0);
    const uint32_t u1 = __shfl_sync(0xffffffffu, ue, base + 4);
    const uint32_t u2 = __shfl_sync(0xffffffffu, ue, base + 8);
    const uint32_t u3 = __shfl_sync(0xffffffffu, ue, base + 12);
    if ((lane & 15) == 0) {
        const uint32_t w = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        *reinterpret_cast<uint32_t*>(dst + (tid >> 5) * 8 + (lane >> 4) * 4) = w;
    }
}

// One lane consumes eight adjacent columns. Even the half-warp boundary
// of a 640-column band is aligned to both uint2 and block-32 scales.
__device__ __forceinline__ uint4 branch8(View view, u32 seq, u32 stride, u32 bands,
                                          u32 loc_pad, u32 ss, u32 row, u32 col) {
    const u32 width = H / bands, b = col / width, c = col - b * width;
    const u32 base = b * (stride / bands);
    const u32 data = base + row * width + c;
    const u32 scales = base + loc_pad * width + row * ss + c / 32;
    uint2 values[4];
    Byte ex[4];
#pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
        const Byte* shard = (view.rank == rank ? view.tx : view.rx(seq)) + rank * stride;
        values[rank] = __ldcv(reinterpret_cast<const uint2*>(shard + data));
        ex[rank] = __ldcv(shard + scales);
    }
    float a[8] = {};
#pragma unroll
    for (int rank = 0; rank < 4; ++rank)
        mxfp8_accum8(values[rank], e8m0_to_f32(ex[rank]),
                      a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    // Preserve the original BF16 round *before* adding the shared expert.
    return make_uint4(pack_bf16x2(a[0], a[1]), pack_bf16x2(a[2], a[3]),
                      pack_bf16x2(a[4], a[5]), pack_bf16x2(a[6], a[7]));
}

template<bool EmitMX4>
__global__ __launch_bounds__(640) void fused_rs_mhc_kernel(
        View view, u32 stride, u32 bands, u32 loc_pad, u32 ss,
        const BF16* __restrict__ residual, const float* __restrict__ post,
        const float* __restrict__ comb, BF16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix, const BF16* __restrict__ next_rms_weight,
        BF16* __restrict__ out_next_x, const BF16* __restrict__ addend,
        Byte* __restrict__ out_mx4, Byte* __restrict__ out_mxs) {
    const int m = blockIdx.x, tid = threadIdx.x, d0 = tid << 3;
    __shared__ u32 sequence, failed;
    if (!tid) {
        sequence = load_sys(&view.ctrl->seq);
        failed = load_sys(&view.ctrl->error);
    }
    __syncthreads();
    if (failed) return;
    const uint4 xv = branch8(view, sequence, stride, bands, loc_pad, ss, m, d0);
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    const float np0 = next_pre_mix[m * kMhc + 0], np1 = next_pre_mix[m * kMhc + 1];
    const float np2 = next_pre_mix[m * kMhc + 2], np3 = next_pre_mix[m * kMhc + 3];
    const float4 av  = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    float4 o0v, o1v, o2v, o3v;
    __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);


    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf = __bfloat1622float2(x2[q]);
        if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
        const float2 f0 = __bfloat1622float2(r02[q]);
        const float2 f1 = __bfloat1622float2(r12[q]);
        const float2 f2 = __bfloat1622float2(r22[q]);
        const float2 f3 = __bfloat1622float2(r32[q]);

        const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
            hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
            hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
            hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
            hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

        o02[q] = b_h0;
        o12[q] = b_h1;
        o22[q] = b_h2;
        o32[q] = b_h3;

        const float2 g0 = __bfloat1622float2(b_h0);
        const float2 g1 = __bfloat1622float2(b_h1);
        const float2 g2 = __bfloat1622float2(b_h2);
        const float2 g3 = __bfloat1622float2(b_h3);
        const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
        const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }

    *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
    *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
    *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
    *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;


    float scale = 1.f;
    if (next_rms_weight) {
        __shared__ float sh[20];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid < 32) {
            float t = (tid < 20) ? sh[tid] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if (tid == 0) sh[0] = hc_inv_rms<kDim>(t);
        }
        __syncthreads();
        scale = sh[0];
    }

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
    if constexpr (EmitMX4) {
        float v[8];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(nxb[q]);
            v[2 * q + 0] = f.x;
            v[2 * q + 1] = f.y;
            mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1)
            mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
        const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 6.0f * ldexpf(1.0f, -126)), 1.f / 6.f);
        const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
        mhc_store_scales4(out_mxs + (size_t)m * (kDim / 32), (uint32_t)ue, tid);
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            packed |= mhc_e2m1x2_u8(v[2 * j] * inv_s, v[2 * j + 1] * inv_s) << (8 * j);
        *reinterpret_cast<uint32_t*>(out_mx4 + (size_t)m * (kDim / 2) + (d0 >> 1)) = packed;
    }
}
// Wave 72 (P4): 0-ULP bit-exact BF16 banded fused RS + mHC post-expand + next RMSNorm.
// Each warp spins ONLY on band_done[b_hi] for the highest band it reads, so Bands 0..bands-2
// execute immediately while the final band completes over RoCE. Sums ranks 0->1->2->3 in exact
// canonical non-ftz FP32 order identical to reduce_rs (0-ULP bit-exact).
__device__ __forceinline__ uint4 branch8_bf16(View view, u32 seq, u32 stride, u32 bands,
                                              u32 row, u32 col) {
    const u32 width_b = H / bands;
    const u32 b = col / width_b;
    const u32 width_u4 = width_b >> 3;
    const u32 size_u4 = stride / (16u * bands);
    const u32 i = b * size_u4 + row * width_u4 + ((col - b * width_b) >> 3);
    uint4 v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint4* p = reinterpret_cast<const uint4*>(
            (r == view.rank ? view.tx : view.rx(seq)) + r * stride) + i;
        v[r] = (r == view.rank) ? __ldcs(p) : __ldcv(p);
    }
    return sum8_values(v[0], v[1], v[2], v[3]);
}

// Wave 73-r21: UE8M0 helpers matching quantize_aligned_lt bit-for-bit (0-ULP).
__device__ __forceinline__ uint8_t mhcf_f2ue8_ceil(float amax) {
    const float s = fmaxf(amax, 1e-30f) * (1.f / 448.f);
    const uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}
__device__ __forceinline__ float mhcf_ue8_to_f(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u)   return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}

template<bool BandWait, bool EmitFp8Lt = false, bool WriteOutX = true>
__global__ __launch_bounds__(640) void fused_rs_mhc_bf16_kernel(
        View view, u32 stride, u32 bands,
        const BF16* __restrict__ residual, const float* __restrict__ post,
        const float* __restrict__ comb, BF16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix, const BF16* __restrict__ next_rms_weight,
        BF16* __restrict__ out_next_x, const BF16* __restrict__ addend,
        Byte* __restrict__ act_fp8 = nullptr, Byte* __restrict__ act_scale = nullptr,
        Byte* __restrict__ act_lt_scale = nullptr) {
    const int m = blockIdx.x, tid = threadIdx.x, d0 = tid << 3;
    __shared__ u32 sequence, failed;
    if (!tid) {
        sequence = load_sys(&view.ctrl->seq);
        failed = load_sys(&view.ctrl->error);
    }
    __syncthreads();
    if (failed) return;
    if constexpr (BandWait) {
        const u32 width_b = H / bands;
        const u32 b_hi = (u32(d0) + ((31u - (u32(tid) & 31u)) << 3)) / width_b;
        if ((tid & 31) == 0) {
            while (load_sys(&view.ctrl->band_done[b_hi]) < sequence) {
                if (load_sys(&view.ctrl->error)) break;
            }
        }
        __syncwarp();
        if (load_sys(&view.ctrl->error)) return;
    }
    const uint4 xv = branch8_bf16(view, sequence, stride, bands, u32(m), u32(d0));
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    const float np0 = next_pre_mix[m * kMhc + 0], np1 = next_pre_mix[m * kMhc + 1];
    const float np2 = next_pre_mix[m * kMhc + 2], np3 = next_pre_mix[m * kMhc + 3];
    const float4 av  = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    float4 o0v, o1v, o2v, o3v;
    __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);

    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf = __bfloat1622float2(x2[q]);
        if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
        const float2 f0 = __bfloat1622float2(r02[q]);
        const float2 f1 = __bfloat1622float2(r12[q]);
        const float2 f2 = __bfloat1622float2(r22[q]);
        const float2 f3 = __bfloat1622float2(r32[q]);

        const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
            hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
            hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
            hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
            hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

        o02[q] = b_h0;
        o12[q] = b_h1;
        o22[q] = b_h2;
        o32[q] = b_h3;

        const float2 g0 = __bfloat1622float2(b_h0);
        const float2 g1 = __bfloat1622float2(b_h1);
        const float2 g2 = __bfloat1622float2(b_h2);
        const float2 g3 = __bfloat1622float2(b_h3);
        const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
        const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }

    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 0 * kDim + d0), "f"(o0v.x), "f"(o0v.y), "f"(o0v.z), "f"(o0v.w) : "memory");
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 1 * kDim + d0), "f"(o1v.x), "f"(o1v.y), "f"(o1v.z), "f"(o1v.w) : "memory");
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 2 * kDim + d0), "f"(o2v.x), "f"(o2v.y), "f"(o2v.z), "f"(o2v.w) : "memory");
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 3 * kDim + d0), "f"(o3v.x), "f"(o3v.y), "f"(o3v.z), "f"(o3v.w) : "memory");

    float scale = 1.f;
    float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (next_rms_weight) {
        wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        __shared__ float sh[20];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        const int lane = tid & 31;
        float t = (lane < 20) ? sh[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));
    }

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    if constexpr (WriteOutX) {
        *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
    }
    if constexpr (EmitFp8Lt) {
        constexpr int kNg = kDim / 32;  // 160
        constexpr int kNk4 = kNg / 4;   // 40
        float2 of[4];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            of[q] = __bfloat1622float2(nxb[q]);
            mag = fmaxf(mag, fmaxf(fabsf(of[q].x), fabsf(of[q].y)));
        }
        const unsigned qmask = 0xfu << (tid & 28);
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 2, 4));
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 1, 4));
        const uint8_t ue = mhcf_f2ue8_ceil(fmaxf(mag, 1e-4f));
        const float inv_s = 1.f / mhcf_ue8_to_f(ue);
        uint16_t p[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            p[q] = __nv_cvt_float2_to_fp8x2(
                make_float2(fminf(fmaxf(of[q].x * inv_s, -448.f), 448.f),
                            fminf(fmaxf(of[q].y * inv_s, -448.f), 448.f)),
                __NV_SATFINITE, __NV_E4M3);
        }
        const uint2 out8 = make_uint2(uint32_t(p[0]) | (uint32_t(p[1]) << 16),
                                      uint32_t(p[2]) | (uint32_t(p[3]) << 16));
        *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = out8;
        if ((tid & 3) == 0) {
            const int kb = tid >> 2;
            act_scale[(size_t)m * kNg + kb] = ue;
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u
                                + (size_t)(kb & 3);
            act_lt_scale[lt_off] = ue;
        }
    }
}

// Wave 73-r42 (0-BIT Exact Tree): Single-pass L2-latched fused RS + mHC + RMSNorm + FP8 + LT
// for DSV41_W73_RS_MHC_L2OPT=4 (KeepFp8L2=true) and 5 (KeepFp8L2=false).
// Reads (seq, error) from L2-cached dev_meta[0..1] (zero ld.acquire.sys inside 4,096 blocks!),
// deletes the 83.9 MB/L (1.76 GB/21L, 3.35 GB/40L) out_next_x DRAM roundtrip +
// k_rms_scale_inplace_fp8 + 4..8x band launches when WriteOutX=false, while preserving
// L2::evict_last on act_fp8/act_lt_scale, discard.global.L2 on dead shared_local,
// streaming __ldcs/st.cs on h_b/h_a, 4x coalesced scale stores, and PF_ANY_M=1 tail pad.
template <bool EmitFp8Lt, bool WriteOutX, bool KeepFp8L2>
static __global__ __launch_bounds__(640) void fused_rs_mhc_bf16_opt_kernel(
        View view, u32 stride, u32 bands, int count, const u32* __restrict__ dev_meta,
        const BF16* __restrict__ residual, const float* __restrict__ post,
        const float* __restrict__ comb, BF16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix, const BF16* __restrict__ next_rms_weight,
        BF16* __restrict__ out_next_x, const BF16* __restrict__ addend,
        Byte* __restrict__ act_fp8 = nullptr, Byte* __restrict__ act_scale = nullptr,
        Byte* __restrict__ act_lt_scale = nullptr) {
    constexpr int kNg = kDim / 32;  // 160
    constexpr int kNk4 = kNg / 4;   // 40
    const int m = blockIdx.x, tid = threadIdx.x, d0 = tid << 3;
    if (m >= count) {
        if constexpr (EmitFp8Lt) {
            if (m < ((count + 31) & ~31)) {
                *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = make_uint2(0u, 0u);
                if ((tid & 3) == 0) act_scale[(size_t)m * kNg + (tid >> 2)] = 127u;
            }
            if ((tid & 3) == 0) {
                const int kb = tid >> 2;
                const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                    + (size_t)(m & 31) * 16u
                                    + (size_t)((m >> 5) & 3) * 4u
                                    + (size_t)(kb & 3);
                act_lt_scale[lt_off] = 127u;
            }
        }
        return;
    }
    const u32 sequence = __ldg(dev_meta + 0);
    if (__ldg(dev_meta + 1)) return;
    __shared__ float s_mhc[24];
    __shared__ float sh[20];
    if (tid < 4) {
        s_mhc[tid] = post[(size_t)m * kMhc + tid];
    } else if (tid < 20) {
        s_mhc[tid] = comb[(size_t)m * 16 + (tid - 4)];
    } else if (tid < 24) {
        s_mhc[tid] = next_pre_mix[(size_t)m * kMhc + (tid - 20)];
    }
    __syncthreads();

    const u32 width_u4 = (bands == 4u) ? 160u : ((bands == 8u) ? 80u : 64u);
    const u32 b = (bands == 4u) ? ((u32(tid) * 205u) >> 15)
                                : ((bands == 8u) ? ((u32(tid) * 410u) >> 15) : (u32(tid) >> 6));
    const u32 c_in_b = u32(tid) - b * width_u4;
    const u32 size_u4 = (bands == 4u) ? (stride >> 6)
                                      : ((bands == 8u) ? (stride >> 7) : (stride / 160u));
    const u32 idx_u4 = b * size_u4 + u32(m) * width_u4 + c_in_b;
    uint4 v[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint4* p = reinterpret_cast<const uint4*>(
            (r == view.rank ? view.tx : view.rx(sequence)) + r * stride) + idx_u4;
        v[r] = (r == view.rank) ? __ldcs(p) : __ldcv(p);
    }
    const uint4 xv = sum8_values(v[0], v[1], v[2], v[3]);

    const float4 av = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    if (addend && ((reinterpret_cast<uintptr_t>(addend) & 127u) == 0u)) {
        __syncwarp();
        if ((tid & 7) == 0) {
            const void* ap = addend + (size_t)m * kDim + d0;
            asm volatile("discard.global.L2 [%0],128;" :: "l"(ap) : "memory");
        }
    }
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    const float4 r0v = __ldcs(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
    const float4 r1v = __ldcs(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
    const float4 r2v = __ldcs(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
    const float4 r3v = __ldcs(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));

    const float pm0 = s_mhc[0],  pm1 = s_mhc[1],  pm2 = s_mhc[2],  pm3 = s_mhc[3];
    const float c00 = s_mhc[4],  c01 = s_mhc[8],  c02 = s_mhc[12], c03 = s_mhc[16];
    const float c10 = s_mhc[5],  c11 = s_mhc[9],  c12 = s_mhc[13], c13 = s_mhc[17];
    const float c20 = s_mhc[6],  c21 = s_mhc[10], c22 = s_mhc[14], c23 = s_mhc[18];
    const float c30 = s_mhc[7],  c31 = s_mhc[11], c32 = s_mhc[15], c33 = s_mhc[19];
    const float np0 = s_mhc[20], np1 = s_mhc[21], np2 = s_mhc[22], np3 = s_mhc[23];

    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    float4 o0v, o1v, o2v, o3v;
    __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);

    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf = __bfloat1622float2(x2[q]);
        if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
        const float2 f0 = __bfloat1622float2(r02[q]);
        const float2 f1 = __bfloat1622float2(r12[q]);
        const float2 f2 = __bfloat1622float2(r22[q]);
        const float2 f3 = __bfloat1622float2(r32[q]);

        const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
            hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
            hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
            hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
            hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

        o02[q] = b_h0;
        o12[q] = b_h1;
        o22[q] = b_h2;
        o32[q] = b_h3;

        const float2 g0 = __bfloat1622float2(b_h0);
        const float2 g1 = __bfloat1622float2(b_h1);
        const float2 g2 = __bfloat1622float2(b_h2);
        const float2 g3 = __bfloat1622float2(b_h3);
        const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
        const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }

    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 0 * kDim + d0), "f"(o0v.x), "f"(o0v.y), "f"(o0v.z), "f"(o0v.w) : "memory");
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 1 * kDim + d0), "f"(o1v.x), "f"(o1v.y), "f"(o1v.z), "f"(o1v.w) : "memory");
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 2 * kDim + d0), "f"(o2v.x), "f"(o2v.y), "f"(o2v.z), "f"(o2v.w) : "memory");
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 3 * kDim + d0), "f"(o3v.x), "f"(o3v.y), "f"(o3v.z), "f"(o3v.w) : "memory");

    const int lane = tid & 31;
    float scale = 1.f;
    float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (next_rms_weight) {
        wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        float v_s = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v_s += __shfl_down_sync(0xffffffffu, v_s, off);
        if (lane == 0) sh[tid >> 5] = v_s;
        __syncthreads();
        float t = (lane < 20) ? sh[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));
    }

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    if constexpr (WriteOutX) {
        if constexpr (KeepFp8L2 && EmitFp8Lt) {
            unsigned long long ef_pol;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
            asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(out_next_x + (size_t)m * kDim + d0),
                            "f"(nxv.x), "f"(nxv.y), "f"(nxv.z), "f"(nxv.w), "l"(ef_pol) : "memory");
        } else {
            *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
        }
    }
    if constexpr (EmitFp8Lt) {
        float2 of[4];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            of[q] = __bfloat1622float2(nxb[q]);
            mag = fmaxf(mag, fmaxf(fabsf(of[q].x), fabsf(of[q].y)));
        }
        const unsigned qmask = 0xfu << (tid & 28);
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 2, 4));
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 1, 4));
        const uint8_t ue = mhcf_f2ue8_ceil(fmaxf(mag, 1e-4f));
        const float inv_s = 1.f / mhcf_ue8_to_f(ue);
        uint16_t p[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            p[q] = __nv_cvt_float2_to_fp8x2(
                make_float2(fminf(fmaxf(of[q].x * inv_s, -448.f), 448.f),
                            fminf(fmaxf(of[q].y * inv_s, -448.f), 448.f)),
                __NV_SATFINITE, __NV_E4M3);
        }
        const uint2 out8 = make_uint2(uint32_t(p[0]) | (uint32_t(p[1]) << 16),
                                      uint32_t(p[2]) | (uint32_t(p[3]) << 16));
        const int base_l = lane & 16;
        const uint32_t u0 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 0);
        const uint32_t u1 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 4);
        const uint32_t u2 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 8);
        const uint32_t u3 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 12);
        if constexpr (KeepFp8L2) {
            unsigned long long kh_pol;
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kh_pol));
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(act_fp8 + (size_t)m * kDim + d0), "r"(out8.x), "r"(out8.y), "l"(kh_pol) : "memory");
            if ((lane & 15) == 0) {
                const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                const int kb4 = tid >> 4; // 0..39
                asm volatile("st.global.cs.u32 [%0], %1;"
                             :: "l"(act_scale + (size_t)m * kNg + kb4 * 4), "r"(w4) : "memory");
                const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)kb4) * 512u
                                    + (size_t)(m & 31) * 16u
                                    + (size_t)((m >> 5) & 3) * 4u;
                asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                             :: "l"(act_lt_scale + lt_off), "r"(w4), "l"(kh_pol) : "memory");
            }
        } else {
            *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = out8;
            if ((lane & 15) == 0) {
                const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                const int kb4 = tid >> 4; // 0..39
                asm volatile("st.global.cs.u32 [%0], %1;"
                             :: "l"(act_scale + (size_t)m * kNg + kb4 * 4), "r"(w4) : "memory");
                const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)kb4) * 512u
                                    + (size_t)(m & 31) * 16u
                                    + (size_t)((m >> 5) & 3) * 4u;
                *reinterpret_cast<uint32_t*>(act_lt_scale + lt_off) = w4;
            }
        }
    }
}

// Wave 73-r44 (0-BIT Exact Tree): Last-band fused RS + mHC + RMSNorm + FP8 + LT scale
// for DSV41_W73_RS_MHC_L2OPT=7 (KeepFp8L2=false, 64b) & 8 (KeepFp8L2=true, 64b).
// Bands 0..bands-2 stream concurrently with RoCE via fused_rs_mhc_band_bf16_kernel<2>
// (rs_wait_band_latch -> zero load_sys!). On the final band (b = bands - 1), this single
// kernel computes the final band's RS+mHC directly in registers (zero Band-(N-1) out_next_x
// write/read = -21 MB/L, -441 MB/21L, -840 MB/40L!), concurrently reads Bands 0..N-2 from
// L2-hot out_next_x (+ discard.global.L2 when !WriteOutX), executes exact 0-BIT RMSNorm,
// and emits MXFP8 + 4x coalesced act_scale/act_lt_scale — replacing both final band and
// k_rms_scale_inplace_fp8 while preserving 100% 4-band RoCE overlap!
template <bool EmitFp8Lt, bool WriteOutX, bool KeepFp8L2>
static __global__ __launch_bounds__(640) void fused_rs_mhc_last_band_fp8_kernel(
        View view, u32 stride, u32 bands, int count, const u32* __restrict__ dev_meta,
        const BF16* __restrict__ residual, const float* __restrict__ post,
        const float* __restrict__ comb, BF16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix, const BF16* __restrict__ next_rms_weight,
        BF16* __restrict__ out_next_x, const BF16* __restrict__ addend,
        const float* __restrict__ row_sumsq, const float* __restrict__ row_half,
        Byte* __restrict__ act_fp8 = nullptr, Byte* __restrict__ act_scale = nullptr,
        Byte* __restrict__ act_lt_scale = nullptr) {
    constexpr int kNg = kDim / 32;  // 160
    constexpr int kNk4 = kNg / 4;   // 40
    const int m = blockIdx.x, tid = threadIdx.x, d0 = tid << 3;
    if (m >= count) {
        if constexpr (EmitFp8Lt) {
            if (m < ((count + 31) & ~31)) {
                *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = make_uint2(0u, 0u);
                if ((tid & 3) == 0) act_scale[(size_t)m * kNg + (tid >> 2)] = 127u;
            }
            if ((tid & 3) == 0) {
                const int kb = tid >> 2;
                const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                    + (size_t)(m & 31) * 16u
                                    + (size_t)((m >> 5) & 3) * 4u
                                    + (size_t)(kb & 3);
                act_lt_scale[lt_off] = 127u;
            }
        }
        return;
    }
    const u32 sequence = __ldg(dev_meta + 0);
    if (__ldg(dev_meta + 1)) return;

    const int lane = tid & 31, wid = tid >> 5;
    const u32 width_u4 = (bands == 4u) ? 160u : ((bands == 8u) ? 80u : 64u);
    const u32 last_c0 = (bands - 1u) * width_u4;
    const u32 size_u4 = (bands == 4u) ? (stride >> 6)
                                      : ((bands == 8u) ? (stride >> 7) : (stride / 160u));

    float y[8];
    float sq_e = 0.f;
    if (u32(tid) >= last_c0) {
        const u32 c_in_b = u32(tid) - last_c0;
        const u32 idx_u4 = (bands - 1u) * size_u4 + u32(m) * width_u4 + c_in_b;
        uint4 v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4* p = reinterpret_cast<const uint4*>(
                (r == view.rank ? view.tx : view.rx(sequence)) + r * stride) + idx_u4;
            v[r] = (r == view.rank) ? __ldcs(p) : __ldcv(p);
        }
        const uint4 xv = sum8_values(v[0], v[1], v[2], v[3]);
        const float4 av = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        if (addend && ((reinterpret_cast<uintptr_t>(addend) & 127u) == 0u)) {
            const unsigned bmask = (bands == 8u && wid == 17) ? 0xffff0000u : 0xffffffffu;
            __syncwarp(bmask);
            if ((tid & 7) == 0) {
                const void* ap = addend + (size_t)m * kDim + d0;
                asm volatile("discard.global.L2 [%0],128;" :: "l"(ap) : "memory");
            }
        }
        const __nv_bfloat16* rb = residual + (size_t)m * kStream;
        __nv_bfloat16* ob = out_h + (size_t)m * kStream;
        const float4 r0v = __ldcs(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
        const float4 r1v = __ldcs(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
        const float4 r2v = __ldcs(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
        const float4 r3v = __ldcs(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));

        const float* pm = post + (size_t)m * kMhc;
        const float* cb = comb + (size_t)m * 16;
        const float* np = next_pre_mix + (size_t)m * kMhc;
        const float pm0 = __ldg(pm + 0), pm1 = __ldg(pm + 1), pm2 = __ldg(pm + 2), pm3 = __ldg(pm + 3);
        const float c00 = __ldg(cb + 0), c01 = __ldg(cb + 4), c02 = __ldg(cb + 8),  c03 = __ldg(cb + 12);
        const float c10 = __ldg(cb + 1), c11 = __ldg(cb + 5), c12 = __ldg(cb + 9),  c13 = __ldg(cb + 13);
        const float c20 = __ldg(cb + 2), c21 = __ldg(cb + 6), c22 = __ldg(cb + 10), c23 = __ldg(cb + 14);
        const float c30 = __ldg(cb + 3), c31 = __ldg(cb + 7), c32 = __ldg(cb + 11), c33 = __ldg(cb + 15);
        const float np0 = __ldg(np + 0), np1 = __ldg(np + 1), np2 = __ldg(np + 2), np3 = __ldg(np + 3);

        const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

        float4 o0v, o1v, o2v, o3v;
        __nv_bfloat162* o02 = reinterpret_cast<__nv_bfloat162*>(&o0v);
        __nv_bfloat162* o12 = reinterpret_cast<__nv_bfloat162*>(&o1v);
        __nv_bfloat162* o22 = reinterpret_cast<__nv_bfloat162*>(&o2v);
        __nv_bfloat162* o32 = reinterpret_cast<__nv_bfloat162*>(&o3v);

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 xf = __bfloat1622float2(x2[q]);
            if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
            const float2 f0 = __bfloat1622float2(r02[q]);
            const float2 f1 = __bfloat1622float2(r12[q]);
            const float2 f2 = __bfloat1622float2(r22[q]);
            const float2 f3 = __bfloat1622float2(r32[q]);

            const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
                hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
                hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
                hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
                hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

            o02[q] = b_h0; o12[q] = b_h1; o22[q] = b_h2; o32[q] = b_h3;
            const float2 g0 = __bfloat1622float2(b_h0);
            const float2 g1 = __bfloat1622float2(b_h1);
            const float2 g2 = __bfloat1622float2(b_h2);
            const float2 g3 = __bfloat1622float2(b_h3);
            const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
            const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
            y[2 * q + 0] = vx;
            y[2 * q + 1] = vy;
            sq_e += vx * vx + vy * vy;
        }
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 0 * kDim + d0), "f"(o0v.x), "f"(o0v.y), "f"(o0v.z), "f"(o0v.w) : "memory");
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 1 * kDim + d0), "f"(o1v.x), "f"(o1v.y), "f"(o1v.z), "f"(o1v.w) : "memory");
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 2 * kDim + d0), "f"(o2v.x), "f"(o2v.y), "f"(o2v.z), "f"(o2v.w) : "memory");
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 3 * kDim + d0), "f"(o3v.x), "f"(o3v.y), "f"(o3v.z), "f"(o3v.w) : "memory");
    } else {
        const float4 xprev = *reinterpret_cast<const float4*>(out_next_x + (size_t)m * kDim + d0);
        if constexpr (!WriteOutX) {
            if ((reinterpret_cast<uintptr_t>(out_next_x) & 127u) == 0u) {
                const unsigned pmask = (bands == 8u && wid == 17) ? 0x0000ffffu : 0xffffffffu;
                __syncwarp(pmask);
                if ((tid & 7) == 0) {
                    const void* xp = out_next_x + (size_t)m * kDim + d0;
                    asm volatile("discard.global.L2 [%0],128;" :: "l"(xp) : "memory");
                }
            }
        }
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xprev);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 xf = __bfloat1622float2(xb[q]);
            y[2 * q + 0] = xf.x;
            y[2 * q + 1] = xf.y;
        }
    }

    __shared__ float sh[20];
    const float4 wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
    const int last_w0 = int(last_c0 >> 5); // 15 (b=4), 17 (b=8), 18 (b=10)
    if (wid < last_w0) {
        if (lane == 0) sh[wid] = row_sumsq[(size_t)m * 20u + (size_t)wid];
    } else if (bands == 8u && wid == 17) {
        const float v_hi = __shfl_down_sync(0xffffffffu, sq_e, 16);
        float v_s = (lane < 16) ? (row_half[(size_t)m * 64u + 48u + (size_t)lane] + v_hi) : 0.f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v_s += __shfl_down_sync(0xffffffffu, v_s, off);
        if (lane == 0) sh[17] = v_s;
    } else {
        float v_s = sq_e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v_s += __shfl_down_sync(0xffffffffu, v_s, off);
        if (lane == 0) sh[wid] = v_s;
    }
    __syncthreads();
    float t = (lane < 20) ? sh[lane] : 0.f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
    const float scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 wf = __bfloat1622float2(wb[q]);
        nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
    }
    if constexpr (WriteOutX) {
        if constexpr (KeepFp8L2 && EmitFp8Lt) {
            unsigned long long ef_pol;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
            asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(out_next_x + (size_t)m * kDim + d0),
                            "f"(nxv.x), "f"(nxv.y), "f"(nxv.z), "f"(nxv.w), "l"(ef_pol) : "memory");
        } else {
            *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
        }
    }
    if constexpr (EmitFp8Lt) {
        float2 of[4];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            of[q] = __bfloat1622float2(nxb[q]);
            mag = fmaxf(mag, fmaxf(fabsf(of[q].x), fabsf(of[q].y)));
        }
        const unsigned qmask = 0xfu << (tid & 28);
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 2, 4));
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 1, 4));
        const uint8_t ue = mhcf_f2ue8_ceil(fmaxf(mag, 1e-4f));
        const float inv_s = 1.f / mhcf_ue8_to_f(ue);
        uint16_t p[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            p[q] = __nv_cvt_float2_to_fp8x2(
                make_float2(fminf(fmaxf(of[q].x * inv_s, -448.f), 448.f),
                            fminf(fmaxf(of[q].y * inv_s, -448.f), 448.f)),
                __NV_SATFINITE, __NV_E4M3);
        }
        const uint2 out8 = make_uint2(uint32_t(p[0]) | (uint32_t(p[1]) << 16),
                                      uint32_t(p[2]) | (uint32_t(p[3]) << 16));
        const int base_l = lane & 16;
        const uint32_t u0 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 0);
        const uint32_t u1 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 4);
        const uint32_t u2 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 8);
        const uint32_t u3 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 12);
        if constexpr (KeepFp8L2) {
            unsigned long long kh_pol;
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kh_pol));
            asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                         :: "l"(act_fp8 + (size_t)m * kDim + d0), "r"(out8.x), "r"(out8.y), "l"(kh_pol) : "memory");
            if ((lane & 15) == 0) {
                const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                const int kb4 = tid >> 4;
                asm volatile("st.global.cs.u32 [%0], %1;"
                             :: "l"(act_scale + (size_t)m * kNg + kb4 * 4), "r"(w4) : "memory");
                const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)kb4) * 512u
                                    + (size_t)(m & 31) * 16u + (size_t)((m >> 5) & 3) * 4u;
                asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                             :: "l"(act_lt_scale + lt_off), "r"(w4), "l"(kh_pol) : "memory");
            }
        } else {
            *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = out8;
            if ((lane & 15) == 0) {
                const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                const int kb4 = tid >> 4;
                asm volatile("st.global.cs.u32 [%0], %1;"
                             :: "l"(act_scale + (size_t)m * kNg + kb4 * 4), "r"(w4) : "memory");
                const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)kb4) * 512u
                                    + (size_t)(m & 31) * 16u + (size_t)((m >> 5) & 3) * 4u;
                *reinterpret_cast<uint32_t*>(act_lt_scale + lt_off) = w4;
            }
        }
    }
}

// Wave 72-r13 / Wave 73-r24 (0-ULP Exact Tree): 2-Phase Band-Pipelined Fused RS + mHC
// for W2_BANDS in {4, 8, 10}. Sweeps band b's contiguous columns in aligned 32-lane
// warp chunks and stores the EXACT 20-warp reduction partials row_sumsq[m, 0..19]
// matching mhc_post_and_next_collapse_kernel bit-for-bit (for bands=8, the 4 warps
// straddling even/odd band boundaries pass their 16 low-lane sums through row_half
// so v_lo + v_hi reproduces the exact off=16 shfl_down step -> 0-ULP exact RMSNorm!).
template <int L2Mode = 0>
static __global__ __launch_bounds__(256) void fused_rs_mhc_band_bf16_kernel(
        View view, u32 stride, u32 bands, u32 band, int count,
        const BF16* __restrict__ residual, const float* __restrict__ post,
        const float* __restrict__ comb, BF16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix, BF16* __restrict__ out_next_x,
        const BF16* __restrict__ addend, float* __restrict__ row_sumsq,
        float* __restrict__ row_half, const u32* __restrict__ dev_meta = nullptr) {
    __shared__ u32 seq, failed;
    if (!threadIdx.x) {
        if (dev_meta) {
            seq = __ldg(dev_meta + 0);
            failed = __ldg(dev_meta + 1);
        } else {
            seq = load_sys(&view.ctrl->seq);
            failed = load_sys(&view.ctrl->error);
        }
    }
    __syncthreads();
    if (failed) return;
    const uint4* in[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = reinterpret_cast<const uint4*>((r == view.rank ? view.tx : view.rx(seq)) + r * stride);
    const u32 width_u4 = (H / bands) >> 3;
    const u32 size_u4 = stride / (16u * bands);
    const u32 band_i0 = band * size_u4;
    const u32 band_c0 = band * width_u4;

    const int lane = threadIdx.x & 31;
    const int warp_id = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * (blockDim.x >> 5);

    const bool has_lead16 = ((band_c0 & 31u) == 16u);
    const u32 c_full0 = has_lead16 ? 16u : 0u;
    const u32 full_warps = (width_u4 - c_full0) >> 5;
    const u32 c_tail0 = c_full0 + (full_warps << 5);
    const bool has_tail16 = (c_tail0 < width_u4);

    for (int m = warp_id; m < count; m += n_warps) {
        const __nv_bfloat16* rb = residual + (size_t)m * kStream;
        __nv_bfloat16* ob = out_h + (size_t)m * kStream;
        const float* pm = post + (size_t)m * kMhc;
        const float* cb = comb + (size_t)m * 16;
        const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
        const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
        const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
        const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
        const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
        const float np0 = next_pre_mix[(size_t)m * kMhc + 0];
        const float np1 = next_pre_mix[(size_t)m * kMhc + 1];
        const float np2 = next_pre_mix[(size_t)m * kMhc + 2];
        const float np3 = next_pre_mix[(size_t)m * kMhc + 3];
        const u32 row_i0 = band_i0 + u32(m) * width_u4;

        auto do_col = [&](u32 c) -> float {
            const u32 i = row_i0 + c;
            const u32 d0 = (band_c0 + c) << 3;
            uint4 v0 = (view.rank == 0) ? __ldcs(in[0] + i) : __ldcv(in[0] + i);
            uint4 v1 = (view.rank == 1) ? __ldcs(in[1] + i) : __ldcv(in[1] + i);
            uint4 v2 = (view.rank == 2) ? __ldcs(in[2] + i) : __ldcv(in[2] + i);
            uint4 v3 = (view.rank == 3) ? __ldcs(in[3] + i) : __ldcv(in[3] + i);
            const uint4 xv = sum8_values(v0, v1, v2, v3);

            const float4 av  = addend ? ((L2Mode == 1) ? __ldcs(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                                                       : __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0)))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 r0v = (L2Mode >= 1) ? __ldcs(reinterpret_cast<const float4*>(rb + 0 * kDim + d0))
                                             : __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
            const float4 r1v = (L2Mode >= 1) ? __ldcs(reinterpret_cast<const float4*>(rb + 1 * kDim + d0))
                                             : __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
            const float4 r2v = (L2Mode >= 1) ? __ldcs(reinterpret_cast<const float4*>(rb + 2 * kDim + d0))
                                             : __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
            const float4 r3v = (L2Mode >= 1) ? __ldcs(reinterpret_cast<const float4*>(rb + 3 * kDim + d0))
                                             : __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
            const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
            const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
            const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
            const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

            float4 o0v, o1v, o2v, o3v, nxv;
            __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
            __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
            __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
            __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
            __nv_bfloat162* nxb  = reinterpret_cast<__nv_bfloat162*>(&nxv);

            float sq_e = 0.f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 xf = __bfloat1622float2(x2[q]);
                if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
                const float2 f0 = __bfloat1622float2(r02[q]);
                const float2 f1 = __bfloat1622float2(r12[q]);
                const float2 f2 = __bfloat1622float2(r22[q]);
                const float2 f3 = __bfloat1622float2(r32[q]);

                const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
                    hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
                    hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
                const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
                    hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
                    hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
                const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
                    hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
                    hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
                const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
                    hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
                    hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

                o02[q] = b_h0; o12[q] = b_h1; o22[q] = b_h2; o32[q] = b_h3;
                const float2 g0 = __bfloat1622float2(b_h0);
                const float2 g1 = __bfloat1622float2(b_h1);
                const float2 g2 = __bfloat1622float2(b_h2);
                const float2 g3 = __bfloat1622float2(b_h3);
                const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
                const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
                nxb[q] = __floats2bfloat162_rn(vx, vy);
                sq_e += vx * vx + vy * vy;
            }
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 0 * kDim + d0), "f"(o0v.x), "f"(o0v.y), "f"(o0v.z), "f"(o0v.w) : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 1 * kDim + d0), "f"(o1v.x), "f"(o1v.y), "f"(o1v.z), "f"(o1v.w) : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 2 * kDim + d0), "f"(o2v.x), "f"(o2v.y), "f"(o2v.z), "f"(o2v.w) : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(ob + 3 * kDim + d0), "f"(o3v.x), "f"(o3v.y), "f"(o3v.z), "f"(o3v.w) : "memory");
            if constexpr (L2Mode == 1) {
                unsigned long long kh_pol;
                asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kh_pol));
                asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                             :: "l"(out_next_x + (size_t)m * kDim + d0),
                                "f"(nxv.x), "f"(nxv.y), "f"(nxv.z), "f"(nxv.w), "l"(kh_pol) : "memory");
            } else {
                *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
            }
            return sq_e;
        };

        if (has_lead16) {
            float v = 0.f;
            if (lane < 16) {
                const float v_hi = do_col(u32(lane));
                if (row_sumsq) {
                    const float v_lo = row_half[(size_t)m * 64u + (size_t)(band >> 1) * 16u + (size_t)lane];
                    v = v_lo + v_hi; // exact off=16 step of canonical 32-lane shfl_down
                }
            }
            if (row_sumsq) {
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) row_sumsq[(size_t)m * 20u + (size_t)(band_c0 >> 5)] = v;
            }
        }
        for (u32 fw = 0; fw < full_warps; ++fw) {
            const u32 c_base = c_full0 + (fw << 5);
            float v = do_col(c_base + u32(lane));
            if (row_sumsq) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) row_sumsq[(size_t)m * 20u + (size_t)((band_c0 + c_base) >> 5)] = v;
            }
        }
        if (has_tail16) {
            if (lane < 16) {
                const float v_lo = do_col(c_tail0 + u32(lane));
                if (row_sumsq) {
                    row_half[(size_t)m * 64u + (size_t)(band >> 1) * 16u + (size_t)lane] = v_lo;
                }
            }
        }
        if constexpr (L2Mode >= 2) {
            if (addend && ((reinterpret_cast<uintptr_t>(addend) & 127u) == 0u)) {
                __syncwarp();
                const u32 n_lines = width_u4 >> 3; // 8, 10, or 20 (<= 32)
                if (u32(lane) < n_lines) {
                    const void* ap = addend + (size_t)m * kDim + ((size_t)band_c0 << 3) + (size_t)lane * 64u;
                    asm volatile("discard.global.L2 [%0],128;" :: "l"(ap) : "memory");
                }
            }
        }
    }
}

static __global__ __launch_bounds__(640) void k_rms_scale_inplace(
        BF16* __restrict__ out_next_x, const float* __restrict__ row_sumsq,
        const BF16* __restrict__ next_rms_weight) {
    const int m = blockIdx.x, tid = threadIdx.x, d0 = tid << 3;
    const int lane = tid & 31;
    float t = (lane < 20) ? row_sumsq[(size_t)m * 20u + (size_t)lane] : 0.f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
    const float scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));
    const float4 xv = *reinterpret_cast<const float4*>(out_next_x + (size_t)m * kDim + d0);
    const float4 wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 xf = __bfloat1622float2(xb[q]);
        const float2 wf = __bfloat1622float2(wb[q]);
        ob[q] = __floats2bfloat162_rn(xf.x * scale * wf.x, xf.y * scale * wf.y);
    }
    *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = ov;
}

// Wave 73-r21 / r24 (0-ULP Exact Tree): Fused k_rms_scale_inplace -> 0-ULP MXFP8 + cuBLASLt
// 128x4 swizzled scale emit for Layer L+1 wqkv_a (eliminates quantize_aligned_lt launch +
// 41.9 MB/L x_norm read; WriteOutX=false also eliminates the unused 41.9 MB/L BF16 x_norm write).
template <bool WriteOutX, int L2Mode = 0>
static __global__ __launch_bounds__(640) void k_rms_scale_inplace_fp8(
        BF16* __restrict__ out_next_x, const float* __restrict__ row_sumsq,
        const BF16* __restrict__ next_rms_weight,
        Byte* __restrict__ act_fp8, Byte* __restrict__ act_scale, Byte* __restrict__ act_lt_scale,
        int count) {
    constexpr int kNg = kDim / 32;  // 160
    constexpr int kNk4 = kNg / 4;   // 40
    const int m = blockIdx.x, tid = threadIdx.x, d0 = tid << 3;
    if (m >= count) {
        if (m < ((count + 31) & ~31)) {
            *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = make_uint2(0u, 0u);
            if ((tid & 3) == 0) act_scale[(size_t)m * kNg + (tid >> 2)] = 127u;
        }
        if ((tid & 3) == 0) {
            const int kb = tid >> 2;
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u
                                + (size_t)(kb & 3);
            act_lt_scale[lt_off] = 127u;
        }
        return;
    }
    const int lane = tid & 31;
    float t = (lane < 20) ? row_sumsq[(size_t)m * 20u + (size_t)lane] : 0.f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
    const float scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));
    const float4 xv = (L2Mode == 1)
        ? __ldcs(reinterpret_cast<const float4*>(out_next_x + (size_t)m * kDim + d0))
        : *reinterpret_cast<const float4*>(out_next_x + (size_t)m * kDim + d0);
    if constexpr (!WriteOutX && L2Mode >= 2) {
        if ((reinterpret_cast<uintptr_t>(out_next_x) & 127u) == 0u) {
            __syncwarp();
            if ((tid & 7) == 0) {
                const void* xp = out_next_x + (size_t)m * kDim + d0;
                asm volatile("discard.global.L2 [%0],128;" :: "l"(xp) : "memory");
            }
        }
    }
    const float4 wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    float2 of[4];
    float mag = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 xf = __bfloat1622float2(xb[q]);
        const float2 wf = __bfloat1622float2(wb[q]);
        ob[q] = __floats2bfloat162_rn(xf.x * scale * wf.x, xf.y * scale * wf.y);
        of[q] = __bfloat1622float2(ob[q]);
        mag = fmaxf(mag, fmaxf(fabsf(of[q].x), fabsf(of[q].y)));
    }
    if constexpr (WriteOutX) {
        if constexpr (L2Mode == 1 || L2Mode == 2) {
            unsigned long long ef_pol;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
            asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(out_next_x + (size_t)m * kDim + d0),
                            "f"(ov.x), "f"(ov.y), "f"(ov.z), "f"(ov.w), "l"(ef_pol) : "memory");
        } else {
            *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = ov;
        }
    }
    const unsigned qmask = 0xfu << (tid & 28);
    mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 2, 4));
    mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 1, 4));
    const uint8_t ue = mhcf_f2ue8_ceil(fmaxf(mag, 1e-4f));
    const float inv_s = 1.f / mhcf_ue8_to_f(ue);
    uint16_t p[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        p[q] = __nv_cvt_float2_to_fp8x2(
            make_float2(fminf(fmaxf(of[q].x * inv_s, -448.f), 448.f),
                        fminf(fmaxf(of[q].y * inv_s, -448.f), 448.f)),
            __NV_SATFINITE, __NV_E4M3);
    }
    const uint2 out8 = make_uint2(uint32_t(p[0]) | (uint32_t(p[1]) << 16),
                                  uint32_t(p[2]) | (uint32_t(p[3]) << 16));
    if constexpr (L2Mode == 3) {
        // Pure discard.global.L2 + coalesced 32-bit scale stores WITHOUT L2::evict_last
        // pinning (avoids evicting wqkv_a weights / d_qkv_a_ from GB10's 24 MiB L2).
        *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = out8;
        const int base_l = lane & 16;
        const uint32_t u0 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 0);
        const uint32_t u1 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 4);
        const uint32_t u2 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 8);
        const uint32_t u3 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 12);
        if ((lane & 15) == 0) {
            const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            const int kb4 = tid >> 4; // 0..39
            asm volatile("st.global.cs.u32 [%0], %1;"
                         :: "l"(act_scale + (size_t)m * kNg + kb4 * 4), "r"(w4) : "memory");
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)kb4) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u;
            *reinterpret_cast<uint32_t*>(act_lt_scale + lt_off) = w4;
        }
    } else if constexpr (L2Mode == 2) {
        unsigned long long kh_pol;
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kh_pol));
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(act_fp8 + (size_t)m * kDim + d0), "r"(out8.x), "r"(out8.y), "l"(kh_pol) : "memory");
        const int base_l = lane & 16;
        const uint32_t u0 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 0);
        const uint32_t u1 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 4);
        const uint32_t u2 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 8);
        const uint32_t u3 = __shfl_sync(0xffffffffu, (uint32_t)ue, base_l + 12);
        if ((lane & 15) == 0) {
            const uint32_t w4 = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
            const int kb4 = tid >> 4; // 0..39
            asm volatile("st.global.cs.u32 [%0], %1;"
                         :: "l"(act_scale + (size_t)m * kNg + kb4 * 4), "r"(w4) : "memory");
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)kb4) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u;
            asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                         :: "l"(act_lt_scale + lt_off), "r"(w4), "l"(kh_pol) : "memory");
        }
    } else if constexpr (L2Mode == 1) {
        unsigned long long kh_pol;
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(kh_pol));
        asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                     :: "l"(act_fp8 + (size_t)m * kDim + d0), "r"(out8.x), "r"(out8.y), "l"(kh_pol) : "memory");
        if ((tid & 3) == 0) {
            const int kb = tid >> 2;
            act_scale[(size_t)m * kNg + kb] = ue;
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u
                                + (size_t)(kb & 3);
            asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                         :: "l"(act_lt_scale + lt_off), "h"(uint16_t(ue)), "l"(kh_pol) : "memory");
        }
    } else {
        *reinterpret_cast<uint2*>(act_fp8 + (size_t)m * kDim + d0) = out8;
        if ((tid & 3) == 0) {
            const int kb = tid >> 2;
            act_scale[(size_t)m * kNg + kb] = ue;
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u
                                + (size_t)(kb & 3);
            act_lt_scale[lt_off] = ue;
        }
    }
}
} // namespace rs_mhc

// Engram reduce-scatter over the same cyclic Scatter wire. TX holds a
// partial [4 owner shards][depth rows][row_bytes]; missing tail rows are
// zeroed. All shards stay inside the existing mapped Bank arena.
static __global__ void engram_pack(const BF16* __restrict__ src, Byte* __restrict__ tx,
                                   int first, int rows, u32 stride, u32 row_bytes) {
    const u32 per_shard = stride / 16, per_row = row_bytes / 16;
    const u32 chunks = 4u * per_shard;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += gridDim.x * blockDim.x) {
        const u32 shard = i / per_shard, within = i - shard * per_shard;
        const u32 j = within / per_row, c = within - j * per_row;
        const int g = 4 * int(j) + int(shard);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (g < rows) {
            const size_t off = (size_t(first + g) * (size_t(row_bytes) / sizeof(BF16))) * sizeof(BF16) +
                               size_t(c) * 16;
            v = __ldcv(reinterpret_cast<const uint4*>(reinterpret_cast<const Byte*>(src) + off));
        }
        reinterpret_cast<uint4*>(tx)[i] = v;
    }
    // Publish after every CTA's stores reach the system-scope mapped page.
    __syncthreads();
    if (!threadIdx.x) __threadfence_system();
}
static __global__ void engram_pack_map(const BF16* __restrict__ src, Byte* __restrict__ tx,
                                       int first, int rows, u32 stride, u32 row_bytes,
                                       aldrise_dsv41::V2RankMap map) {
    const u32 per_shard = stride / 16, per_row = row_bytes / 16;
    const u32 chunks = 4u * per_shard;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += gridDim.x * blockDim.x) {
        const u32 shard = i / per_shard, within = i - shard * per_shard;
        const u32 j = within / per_row, c = within - j * per_row;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (int(j) < map.local_rows(int(shard), rows)) {
            const int g = map.local_to_global(int(shard), int(j));
            if (g >= 0 && g < rows) {
                const size_t off = (size_t(first + g) * (size_t(row_bytes) / sizeof(BF16))) * sizeof(BF16) +
                                   size_t(c) * 16;
                v = __ldcv(reinterpret_cast<const uint4*>(reinterpret_cast<const Byte*>(src) + off));
            }
        }
        reinterpret_cast<uint4*>(tx)[i] = v;
    }
    __syncthreads();
    if (!threadIdx.x) __threadfence_system();
}
static __global__ void engram_ready(Control* c) {
    if (!threadIdx.x) {
        const u32 tok = load_sys(&c->token);
        store_sys(&c->band_ready[0], tok);
    }
}
static __global__ void engram_sum(View v, uint4* out, u32 stride, u32 out_chunks) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const uint4* in[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = (const uint4*)((r == v.rank ? v.tx : v.rx(seq)) + r * stride);
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < out_chunks; i += blockDim.x * gridDim.x)
        out[i] = sum8(in[0] + i, in[1] + i, in[2] + i, in[3] + i);
}
static __global__ void gather(View v, uint4* full, u32 width, u32 stride,
                              uint8_t* routes_out = nullptr, int32_t* counts = nullptr,
                              int valid_rows = 0, int row_base = 0) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const u32 vecs = width / 16u;
    const bool fuse_route = (routes_out != nullptr && counts != nullptr && width == 5328u);
    for (u32 i = blockIdx.x; i < stride * 4 / width; i += gridDim.x) {
        auto src = (const uint4*)(v.src(i & 3, stride, seq) + (i / 4) * width);
        const int g_row = row_base + (int)i;
        const bool live = fuse_route && (g_row < valid_rows);
        for (u32 j = threadIdx.x; j < vecs; j += blockDim.x) {
            const uint4 val = __ldcv(src + j);
            full[(size_t)i * vecs + j] = val;
            if (live && j >= 330u) {
                reinterpret_cast<uint4*>(routes_out + (size_t)g_row * 48u)[j - 330u] = val;
                if (j == 330u) {
                    const int e0 = static_cast<int>(val.x);
                    const int e1 = static_cast<int>(val.y);
                    const int e2 = static_cast<int>(val.z);
                    const int e3 = static_cast<int>(val.w);
                    if (e0 >= 0 && e0 < 384) atomicAdd(counts + e0, 1);
                    if (e1 >= 0 && e1 < 384) atomicAdd(counts + e1, 1);
                    if (e2 >= 0 && e2 < 384) atomicAdd(counts + e2, 1);
                    if (e3 >= 0 && e3 < 384) atomicAdd(counts + e3, 1);
                } else if (j == 331u) {
                    const int e4 = static_cast<int>(val.x);
                    const int e5 = static_cast<int>(val.y);
                    if (e4 >= 0 && e4 < 384) atomicAdd(counts + e4, 1);
                    if (e5 >= 0 && e5 < 384) atomicAdd(counts + e5, 1);
                }
            }
        }
    }
}
// Wave 13-A: banded allgather scatter. Waits for Control::band_done[b] (set
// by the CPU poller as each pipelined band completes) and scatters only band
// b's rows; launched per band on the same stream so scatter of band b overlaps
// RDMA of bands b+1..n-1.
// Wave 72-r10: 1-warp wait on band_done[b] so waiting occupies 1/48 SM (zero
// contention with concurrent shared_stream / mhc_stream kernels), followed by
// non-spinning gather_band_nowait with optional fused Route48 compaction +
// expert counting for 5328 B native MXFP8 rows.
static __global__ void dsv41_v2_wait_band(const Control* c, u32 band) {
    if (threadIdx.x == 0) {
        const u32 seq = load_sys(&c->seq);
        while (load_sys(&c->band_done[band]) < seq) {
            if (load_sys(&c->error)) break;
        }
    }
}
static __global__ void gather_band_nowait(View v, uint4* full, u32 width, u32 stride,
                                          u32 band, u32 bands,
                                          uint8_t* routes_out = nullptr,
                                          int32_t* counts = nullptr,
                                          int valid_rows = 0,
                                          int row_base = 0,
                                          bool skip_self = false) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const u32 rpb = stride / width / bands;
    const u32 i0 = 4u * band * rpb, i1 = i0 + 4u * rpb;
    const u32 vecs = width / 16u;
    const bool fuse_route = (routes_out != nullptr && counts != nullptr && width == 5328u);
    for (u32 i = i0 + blockIdx.x; i < i1; i += gridDim.x) {
        const int owner = int(i & 3u);
        if (skip_self && owner == v.rank) continue;
        auto src = (const uint4*)(v.src(owner, stride, seq) + (i / 4) * width);
        const int g_row = row_base + (int)i;
        const bool live = fuse_route && (g_row < valid_rows);
        for (u32 j = threadIdx.x; j < vecs; j += blockDim.x) {
            const uint4 val = (owner == v.rank) ? __ldcs(src + j) : __ldcv(src + j);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(full + (size_t)i * vecs + j),
                            "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            if (live && j >= 330u) {
                reinterpret_cast<uint4*>(routes_out + (size_t)g_row * 48u)[j - 330u] = val;
                if (j == 330u) {
                    const int e0 = static_cast<int>(val.x);
                    const int e1 = static_cast<int>(val.y);
                    const int e2 = static_cast<int>(val.z);
                    const int e3 = static_cast<int>(val.w);
                    if (e0 >= 0 && e0 < 384) atomicAdd(counts + e0, 1);
                    if (e1 >= 0 && e1 < 384) atomicAdd(counts + e1, 1);
                    if (e2 >= 0 && e2 < 384) atomicAdd(counts + e2, 1);
                    if (e3 >= 0 && e3 < 384) atomicAdd(counts + e3, 1);
                } else if (j == 331u) {
                    const int e4 = static_cast<int>(val.x);
                    const int e5 = static_cast<int>(val.y);
                    if (e4 >= 0 && e4 < 384) atomicAdd(counts + e4, 1);
                    if (e5 >= 0 && e5 < 384) atomicAdd(counts + e5, 1);
                }
            }
        }
    }
}
// Wave 73-r29 (0-BIT exact): Fixes 25%-dead-SM bug in gather_band_nowait when skip_self=true
// (96%4==0 caused 24/96 blocks to exit immediately!) + sequential peer-grouped RX reads + 192-thr block.
static __global__ __launch_bounds__(192) void gather_band_nowait_fast(
        View v, uint4* full, u32 width, u32 stride,
        u32 band, u32 bands,
        uint8_t* routes_out = nullptr,
        int32_t* counts = nullptr,
        int valid_rows = 0,
        int row_base = 0) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const u32 rpb = stride / width / bands;
    const u32 row0 = band * rpb;
    const u32 total_peer_rows = 3u * rpb;
    const u32 vecs = width / 16u;
    const bool fuse_route = (routes_out != nullptr && counts != nullptr && width == 5328u);
    for (u32 k = blockIdx.x; k < total_peer_rows; k += gridDim.x) {
        const u32 peer_idx = k / rpb;
        const u32 lrow = row0 + (k - peer_idx * rpb);
        const int owner = (v.rank + 1 + int(peer_idx)) & 3;
        const u32 i = (lrow << 2) | u32(owner);
        auto src = (const uint4*)(v.src(owner, stride, seq) + (size_t)lrow * width);
        const int g_row = row_base + (int)i;
        const bool live = fuse_route && (g_row < valid_rows);
        for (u32 j = threadIdx.x; j < vecs; j += blockDim.x) {
            const uint4 val = __ldcv(src + j);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :: "l"(full + (size_t)i * vecs + j),
                            "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
            if (live && j >= 330u) {
                reinterpret_cast<uint4*>(routes_out + (size_t)g_row * 48u)[j - 330u] = val;
                if (j == 330u) {
                    const int e0 = static_cast<int>(val.x);
                    const int e1 = static_cast<int>(val.y);
                    const int e2 = static_cast<int>(val.z);
                    const int e3 = static_cast<int>(val.w);
                    if (e0 >= 0 && e0 < 384) atomicAdd(counts + e0, 1);
                    if (e1 >= 0 && e1 < 384) atomicAdd(counts + e1, 1);
                    if (e2 >= 0 && e2 < 384) atomicAdd(counts + e2, 1);
                    if (e3 >= 0 && e3 < 384) atomicAdd(counts + e3, 1);
                } else if (j == 331u) {
                    const int e4 = static_cast<int>(val.x);
                    const int e5 = static_cast<int>(val.y);
                    if (e4 >= 0 && e4 < 384) atomicAdd(counts + e4, 1);
                    if (e5 >= 0 && e5 < 384) atomicAdd(counts + e5, 1);
                }
            }
        }
    }
}
inline bool w73_fast_gather_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_FAST_GATHER");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}
inline int w73_rs_mhc_l2opt_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV41_W73_RS_MHC_L2OPT");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    return mode;
}
inline bool w73_rs_mhc_l2opt_on() { return w73_rs_mhc_l2opt_mode() != 0; }
inline bool w73_pf_any_m_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_PF_ANY_M");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
inline bool w73_tail_opt_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_TAIL_OPT");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static __global__ void gather_band(View v, uint4* full, u32 width, u32 stride,
                                   u32 band, u32 bands) {
    const u32 seq = load_sys(&v.ctrl->seq);
    if (threadIdx.x == 0) {
        while (load_sys(&v.ctrl->band_done[band]) < seq) {
            if (load_sys(&v.ctrl->error)) break;
        }
    }
    __syncthreads();
    if (v.ctrl->error) return;
    const u32 rpb = stride / width / bands;
    const u32 i0 = 4u * band * rpb, i1 = i0 + 4u * rpb;
    for (u32 i = i0 + blockIdx.x; i < i1; i += gridDim.x) {
        auto src = (const uint4*)(v.src(i & 3, stride, seq) + (i / 4) * width);
        for (u32 j = threadIdx.x; j < width / 16; j += blockDim.x)
            full[i * (width / 16) + j] = __ldcv(src + j);
    }
}
static __global__ void gather_map(View v, uint4* full, u32 width, u32 stride,
                                  int rows_actual, int rows_pad,
                                  aldrise_dsv41::V2RankMap map) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    for (u32 g = blockIdx.x; g < (u32)rows_pad; g += gridDim.x) {
        uint4* dst = full + (size_t)g * (width / 16);
        if ((int)g < rows_actual) {
            const int p = int(g & 127), owner = int(map.owner[p]);
            const int lr = (int(g >> 7) * int(map.w[owner])) + int(map.lslot[p]);
            auto src = (const uint4*)(v.src(owner, stride, seq) + (size_t)lr * width);
            for (u32 j = threadIdx.x; j < width / 16; j += blockDim.x)
                dst[j] = __ldcv(src + j);
        } else {
            for (u32 j = threadIdx.x; j < width / 16; j += blockDim.x)
                dst[j] = make_uint4(0, 0, 0, 0);
        }
    }
}
static __global__ void reduce_rs_map(View v, uint4* out, u32 stride, u32 bands,
                                     int rows_actual, aldrise_dsv41::V2RankMap map) {
    if (v.ctrl->error) return;
    const u32 seq = v.ctrl->seq;
    const uint4* in[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        in[r] = (const uint4*)((r == v.rank ? v.tx : v.rx(seq)) + r * stride);
    const u32 width = H / (8 * bands), size = stride / (16 * bands);
    const int out_rows = map.local_rows(v.rank, rows_actual);
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < stride / 16; i += blockDim.x * gridDim.x) {
        u32 band = i / size, j = i % size, row = j / width;
        if ((int)row >= out_rows) continue;
        out[(size_t)row * (H / 8) + band * width + j % width] =
            sum8(in[0] + i, in[1] + i, in[2] + i, in[3] + i);
    }
}
__device__ inline u32 order_key(float logit) {
    u32 bits = __float_as_uint(logit), mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0;  // NaNs lose to every number, including -inf.
    return (bits >> 31) ? 0x80000000u - mag : 0x80000000u + mag;
}
__device__ inline bool better(Candidate a, Candidate b) {
    u32 x = order_key(a.logit), y = order_key(b.logit);
    return x == y ? a.token_id < b.token_id : x > y;
}
// K=0 is BF16. K=1,2 merge row-major local candidates, distinct token IDs.
__device__ inline const Byte* small_source(const View& v, u32 seq, const Byte* txb, int r,
                                           u32 stride, const void* local, const void* out) {
    if (r == v.rank) return ((const void*)local != out) ? (const Byte*)local : txb;
    return v.rx(seq) + size_t(r) * stride;
}
// Width 1 is an internal Decode protocol selector. All ranks must use the
// same W55 settings at graph capture. The second wait still fences all sends.
constexpr u32 B1DecodeWidth = 1;
template<bool PipeFence = false>
__device__ inline bool b1_exchange(Control* c, u32 bytes, u32 seq) {
    c->op = Decode;
    c->bytes = bytes;
    c->bands = 1;
    c->width = B1DecodeWidth;
    if constexpr (!PipeFence) c->decode_received = seq - 1;  // also works across sequence wrap
    store_sys(&c->seq, seq);
    return wait_done(c, seq, PipeFence ? &c->done : &c->decode_received);
}
// Wave 65-A: non-blocking Decode kick (wrap-safe decode_received reset for B1).
static __global__ void dsv41_v2_kick_decode(Control* c, u32 bytes, u32 width, bool reset_recvd) {
    if (!threadIdx.x) {
        __threadfence_system();
        const u32 seq = load_sys(&c->seq) + 1;
        c->op = Decode;
        c->bytes = bytes;
        c->bands = 1;
        c->width = width;
        if (reset_recvd) c->decode_received = seq - 1;
        store_sys(&c->seq, seq);
    }
}
// Wave 65-A: single-CTA TX copy + non-blocking Decode kick for small M (<= 11),
// cutting 80 tiny kick launches/step while still exposing full RDMA/mHC overlap.
static __global__ void small_decode_copy_and_kick(View v, const void* local, u32 m,
                                                  u32 width, bool reset_recvd) {
    __shared__ u32 sh_seq;
    const u32 tid = threadIdx.x;
    if (!tid) sh_seq = load_sys(&v.ctrl->seq) + 1;
    __syncthreads();
    const u32 seq = sh_seq;
    const u32 n = m * H * 2;
    Byte* txb = v.tx_for(seq);
    if ((const void*)local != (const void*)txb) {
        const uint4* s = (const uint4*)local;
        uint4* d = (uint4*)txb;
        for (u32 i = tid; i < n / 16; i += blockDim.x) __stcs(d + i, __ldcg(s + i));
        __syncthreads();
    }
    if (!tid) {
        __threadfence_system();
        if (v.dflag) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag), "r"(0u) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag + 1), "r"(seq) : "memory");
        }
        v.ctrl->op = Decode;
        v.ctrl->bytes = n;
        v.ctrl->bands = 1;
        v.ctrl->width = width;
        if (reset_recvd) v.ctrl->decode_received = seq - 1;
        store_sys(&v.ctrl->seq, seq);
    }
}
// Wave 65-A / Wave 73-r34: non-blocking phase-2 Owner-AG kick so AG wire transfer
// overlaps cudaStreamWaitEvent(ev_mhc_join) before fused_ring_wait_ar_mhc_rmsnorm_kernel.
// KickFence=true issues ONE cumulative system-scope fence covering all prior decode_owner CTAs.
template<bool KickFence = false>
static __global__ void dsv41_v2_kick_owner_ag(Control* c, const u32* dflag) {
    if (!threadIdx.x) {
        u32 state, seq;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(state) : "l"(dflag) : "memory");
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seq) : "l"(dflag + 1) : "memory");
        if (state == 1u) {
            if constexpr (KickFence) __threadfence_system();
            store_sys(&c->owner_ready, seq);
        }
    }
}

// Wave 70-S: Multi-CTA-per-row (SplitC=4/5) Ring-integrated fused Wait +
// 4-rank canonical BF16 AR + mHC-Post + Next-Collapse + RMSNorm (+ tap/FP8).
// Rescues W65_FUSED_AR_MHC for low-M decode (M=1..12) by filling GB10's 48 SMs:
//   - M=1..8:  SPLIT_C=5 (NT=128, 4 warps/CTA -> 5..40 CTAs)
//   - M=9..12: SPLIT_C=4 (NT=160, 5 warps/CTA -> 36..48 CTAs)
// Only blockIdx.x==0, tid==0 polls sys-mem ctrl_completion; all other CTAs wait
// on L2-cached gpu.dflag[0]. Exact 20-warp reduction tree -> 0-ULP bit-exact.
template<int SPLIT_C, bool DoCollapse, bool HasTap,
         int QuantMode, bool WaitSendFence, bool OwnerAg, bool Banded = false>
__global__ __launch_bounds__(fused_ar_mhc::kVecCols / SPLIT_C, SPLIT_C == 2 ? 2 : 4)
void fused_ring_wait_ar_mhc_rmsnorm_split_kernel(
        fused_ar_mhc::RingWaitDesc desc,
        const __nv_bfloat16* __restrict__ local_in,
        const __nv_bfloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        __nv_bfloat16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        __nv_bfloat16* __restrict__ out_next_x,
        __nv_bfloat16* __restrict__ opt_tap_15360,
        int opt_tap_slot,
        int M,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        fused_ar_mhc::SplitScratch scratch) {
    static_assert(SPLIT_C == 2 || SPLIT_C == 4 || SPLIT_C == 5, "SPLIT_C must be 2, 4, or 5");
    static_assert(!Banded || (SPLIT_C == 4 && !OwnerAg && !WaitSendFence),
                  "Banded decode RedAsync requires SPLIT_C==4, !OwnerAg, !WaitSendFence");
    constexpr int kH = fused_ar_mhc::kH;
    constexpr int kMhc = fused_ar_mhc::kMhc;
    constexpr int kStream = fused_ar_mhc::kStream;
    constexpr int kVecCols = fused_ar_mhc::kVecCols;
    constexpr int NT = kVecCols / SPLIT_C; // 320 (SC=2), 160 (SC=4), 128 (SC=5)
    constexpr int NW = NT / 32;            // 10 (SC=2), 5 (SC=4), 4 (SC=5)

    const int m = blockIdx.x / SPLIT_C;
    const int c = blockIdx.x - m * SPLIT_C;
    const int tid = threadIdx.x;
    if (m >= M) return;

    __shared__ uint32_t sh_seq;
    __shared__ int sh_ok;
    if (tid == 0) {
        if constexpr (Banded) {
            if (m == 0) {
                const uint32_t seq = fused_ar_mhc::load_gpu_u32(desc.dflag + 1);
                bool ok = true;
                unsigned long long t0, now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                for (uint32_t i = 1; fused_ar_mhc::load_sys_u32(desc.ctrl_band_done + c) < seq; ++i) {
                    if (!(i & 1023u)) {
                        if (fused_ar_mhc::load_sys_u32(desc.ctrl_error)) { ok = false; break; }
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                        if (now - t0 > 30000000000ull) {
                            fused_ar_mhc::store_sys_u32(desc.ctrl_error, 2u);
                            ok = false;
                            break;
                        }
                    }
                }
                fused_ar_mhc::store_gpu_u32(desc.dflag + 2 + c, ok ? 1u : 2u);
                sh_seq = seq;
                sh_ok = ok ? 1 : 0;
            } else {
                const uint32_t want = fused_ar_mhc::load_gpu_u32(desc.dflag + 1);
                uint32_t got = 0u;
                while ((got = fused_ar_mhc::load_gpu_u32(desc.dflag + 2 + c)) == 0u) {}
                sh_seq = want;
                sh_ok = (got == 1u) ? 1 : 0;
            }
        } else if (blockIdx.x == 0) {
            const uint32_t seq = fused_ar_mhc::load_gpu_u32(desc.dflag + 1);
            bool ok = true;
            if constexpr (OwnerAg) {
                if (fused_ar_mhc::load_gpu_u32(desc.dflag) != 1u) ok = false;
            }
            if (ok) {
                unsigned long long t0, now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                for (uint32_t i = 1; fused_ar_mhc::load_sys_u32(desc.ctrl_completion) != seq; ++i) {
                    if (!(i & 1023u)) {
                        if (fused_ar_mhc::load_sys_u32(desc.ctrl_error)) { ok = false; break; }
                        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                        if (now - t0 > 30000000000ull) {
                            fused_ar_mhc::store_sys_u32(desc.ctrl_error, 2u);
                            ok = false;
                            break;
                        }
                    }
                }
            }
            // SPLIT_C >= 4 -> peer CTAs (blockIdx.x > 0) always exist even at M == 1.
            if constexpr (OwnerAg) fused_ar_mhc::store_gpu_u32(desc.dflag, ok ? 2u : 3u);
            else                   fused_ar_mhc::store_gpu_u32(desc.dflag, ok ? 1u : 2u);
            sh_seq = seq;
            sh_ok = ok ? 1 : 0;
        } else {
            const uint32_t want = fused_ar_mhc::load_gpu_u32(desc.dflag + 1);
            uint32_t got = 0u;
            if constexpr (OwnerAg) {
                while ((got = fused_ar_mhc::load_gpu_u32(desc.dflag)) < 2u) {}
                sh_ok = (got == 2u) ? 1 : 0;
            } else {
                while ((got = fused_ar_mhc::load_gpu_u32(desc.dflag)) == 0u) {}
                sh_ok = (got == 1u) ? 1 : 0;
            }
            sh_seq = want;
        }
    }
    __syncthreads();
    if (!sh_ok) return;

    const uint32_t seq = sh_seq;
    const uint4* rx_u4 = reinterpret_cast<const uint4*>(
        desc.tx_base + size_t(desc.bank_bytes) * (1u + (seq & 1u)));
    const uint4* ag_u4 = rx_u4 + size_t(M) * kVecCols;
    const uint4* loc_u4 = (Banded || !local_in)
        ? reinterpret_cast<const uint4*>((seq & 1u) ? desc.tx_s1 : desc.tx_s0)
        : reinterpret_cast<const uint4*>(local_in);
    const uint32_t stride_u4 = uint32_t(M) * kVecCols;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_v = c * NT + tid;
    const int d0 = col_v << 3;
    const uint32_t vec_idx = Banded
        ? (uint32_t(c) * uint32_t(M) * uint32_t(NT) + uint32_t(m) * uint32_t(NT) + uint32_t(tid))
        : (uint32_t(m) * kVecCols + uint32_t(col_v));

    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    float np0 = 0.f, np1 = 0.f, np2 = 0.f, np3 = 0.f;
    if constexpr (DoCollapse) {
        np0 = next_pre_mix[(size_t)m * kMhc + 0];
        np1 = next_pre_mix[(size_t)m * kMhc + 1];
        np2 = next_pre_mix[(size_t)m * kMhc + 2];
        np3 = next_pre_mix[(size_t)m * kMhc + 3];
    }

    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    __nv_bfloat16* tb = HasTap ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kH) : nullptr;

    uint4 xv;
    if constexpr (OwnerAg) {
        xv = __ldcv(ag_u4 + vec_idx);
    } else {
        const uint4 self = __ldcg(loc_u4 + vec_idx);
        xv = fused_ar_mhc::sum8_local_exact(rx_u4, stride_u4, desc.rank, vec_idx, self);
    }

    __nv_bfloat162 y2[4];
    const float sq = fused_ar_mhc::mhc_post_collapse_8<DoCollapse, HasTap, false>(
        xv, rb, ob, tb, nullptr, d0,
        pm0, pm1, pm2, pm3,
        c00, c01, c02, c03, c10, c11, c12, c13,
        c20, c21, c22, c23, c30, c31, c32, c33,
        np0, np1, np2, np3,
        y2);

    if constexpr (DoCollapse) {
        float scale = 1.f;
        uint4 wv_pre = make_uint4(0u, 0u, 0u, 0u);
        if (next_rms_weight) {
            wv_pre = __ldg(reinterpret_cast<const uint4*>(next_rms_weight + d0));
            float v = sq;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) {
                scratch.sq_buf[m * 20 + c * NW + warp] = v;
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&scratch.arr_cnt[m], 1u);
                while (fused_ar_mhc::load_gpu_u32(&scratch.arr_cnt[m]) < uint32_t(SPLIT_C)) {}
            }
            __syncthreads();
            float t = 0.f;
            if (lane < 20) {
                asm volatile("ld.global.cg.f32 %0, [%1];"
                             : "=f"(t) : "l"(scratch.sq_buf + m * 20 + lane));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                t += __shfl_down_sync(0xffffffffu, t, off);
            scale = fused_ar_mhc::hc_inv_rms<kH>(__shfl_sync(0xffffffffu, t, 0));
            __syncthreads();
            if (tid == 0) {
                if (atomicAdd(&scratch.dep_cnt[m], 1u) == uint32_t(SPLIT_C - 1)) {
                    fused_ar_mhc::store_gpu_u32(&scratch.dep_cnt[m], 0u);
                    fused_ar_mhc::store_gpu_u32(&scratch.arr_cnt[m], 0u);
                }
            }
        }
        fused_ar_mhc::mhc_rmsnorm_emit_8<QuantMode>(
            y2, scale, next_rms_weight,
            next_rms_weight ? &wv_pre : nullptr,
            out_next_x, out_fp8, out_scale,
            m, d0, tid, (c * NT) >> 2);
    }

    if constexpr (WaitSendFence) {
        if (blockIdx.x == 0 && tid == 0) {
            const uint32_t wait_seq = sh_seq;
            while (fused_ar_mhc::load_sys_u32(desc.ctrl_done) != wait_seq) {
                if (fused_ar_mhc::load_sys_u32(desc.ctrl_error)) break;
            }
        }
    }
}

template<int K, bool PUBLISH_ONLY = false, bool Fast = false, bool B1 = false, bool PipeFence = false>
static __global__ void small(View v, const void* local, void* out, u32 m) {
    __shared__ int bank;
    __shared__ u32 sh_seq;
    const u32 n = K ? m * K * sizeof(Candidate) : m * H * 2;
    const u32 tid = threadIdx.x;
    if (!tid) sh_seq = load_sys(&v.ctrl->seq) + 1;
    __syncthreads();
    const u32 seq = sh_seq;
    Byte* txb = v.tx_for(seq);
    if ((const void*)local != (const void*)txb) {
        if constexpr (K) {
            for (u32 i = tid; i < u32(K) * m; i += blockDim.x)
                ((Candidate*)txb)[i] = ((const Candidate*)local)[i];
        } else {
            for (u32 i = tid; i < n / 16; i += blockDim.x) {
                if constexpr (Fast) __stcs((uint4*)txb + i, __ldcg((const uint4*)local + i));
                else ((uint4*)txb)[i] = ((const uint4*)local)[i];
            }
        }
        __syncthreads();
    }
    if (!tid) {
        if constexpr (B1) {
            static_assert(K == 0 && Fast && !PUBLISH_ONLY);
            bank = b1_exchange<PipeFence>(v.ctrl, n, seq) ? int(seq & 1) : -1;
        } else {
            if constexpr (Fast) {
                static_assert(K == 0);
                v.ctrl->op = Decode;
                v.ctrl->bytes = n;
                v.ctrl->bands = 1;
                v.ctrl->width = 0;
                store_sys(&v.ctrl->seq, seq);
            } else publish(v.ctrl, K == 0 ? Decode : K == 1 ? Top1 : Top2, n);
            bank = wait_done(v.ctrl, seq) ? int(seq & 1) : -1;
        }
    }
    __syncthreads();
    if (bank < 0) return;
    if constexpr (PUBLISH_ONLY) return;
    if constexpr (Fast) {
        for (u32 i = tid; i < n / 16; i += blockDim.x) {
            const uint4 self = local == out ? __ldcv((const uint4*)txb + i)
                                            : __ldcg((const uint4*)local + i);
            ((uint4*)out)[i] = sum8_local((const uint4*)v.rx(seq) + i, n / 16, v.rank, self);
        }
        // All RX bytes are stable. Let the sum hide the send CQ drain.
        // Keep the kernel on stream until the normal lifetime fence passes
        // unless W57 pipelines wait_fence behind the next GPU layer.
        if constexpr (B1 && !PipeFence) if (!tid) wait_done(v.ctrl, seq);
    } else if constexpr (!K) {
        const uint4* p[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            p[r] = (const uint4*)small_source(v, seq, txb, r, n, local, out);
        for (u32 i = tid; i < n / 16; i += blockDim.x)
            ((uint4*)out)[i] = sum8(p[0] + i, p[1] + i, p[2] + i, p[3] + i);
    } else if (tid < m) {
        Candidate row[4*K];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint2* p = (r == v.rank) ? (const uint2*)txb
                                           : (const uint2*)(v.rx(seq) + size_t(r) * n);
            #pragma unroll
            for (int i = 0; i < K; ++i) {
                uint2 t = __ldcv(p + K * tid + i);
                row[r*K + i] = {__uint_as_float(t.x), int(t.y)};
            }
        }
        int skip = -1;
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            Candidate best{__int_as_float(0xff800000), -1};
            #pragma unroll
            for (int i = 0; i < 4*K; ++i) {
                Candidate a = row[i];
                if (a.token_id >= 0 && a.token_id != skip && (best.token_id < 0 || better(a, best)))
                    best = a;
            }
            ((Candidate*)out)[tid * K + j] = best;
            skip = best.token_id;
        }
    }
}

// Wave 43B: split the decode BF16 allreduce (M >= 16) into two stream-ordered
// multi-SM kernels so the TX copy (local -> mapped TX slot) and the 4-rank sum
// run across multiple SMs instead of a single 1024-thread CTA on one SM
// (single-block copy/sum is bandwidth-limited at ~30-50 GB/s on GB10).
// Sequence/parity and sum8 arithmetic order are identical to small<0>, so the
// output is bit-for-bit identical; no host sync is introduced (graph safe).
// Wave 44 fix: publish+wait+sum live in the SAME (last) kernel on the stream.
// A separate trailing sum kernel behind a spinning wait kernel causes the
// virtual-rank loopback (4 streams on one GPU) to serialize streams at the
// blocked command, deadlocking the 4-way exchange. band_ready[0] is unused by
// the Decode wire op and carries the published seq handshake across blocks.
// Quiet mode uses a stream-reset status (0 pending, 1 done, 2 error).
// dflag[1] still holds the expected sequence, including through wrap.
template<bool Quiet = false, bool Fast = false, bool Owner = false, bool LastCtaKick = false,
         bool Fence1 = false, bool NoFence = false>
static __global__ void small_decode_copy(View v, const void* local, const void* out, u32 m,
                                         u32* cta_cnt = nullptr, u32 kick_width = 2u,
                                         bool reset_recvd = false) {
    __shared__ u32 sh_seq;
    if (!threadIdx.x) sh_seq = load_sys(&v.ctrl->seq) + 1;
    __syncthreads();
    const u32 seq = sh_seq;
    const u32 n = m * H * 2;
    Byte* txb = v.tx_for(seq);
    if ((const void*)local != (const void*)txb) {
        const uint4* s = (const uint4*)local;
        uint4* d = (uint4*)txb;
        // The owner consumes its own quarter directly from the input.
        constexpr int parts = Owner ? 3 : 4;
        const u32 shard = n / 64;
        for (u32 j = blockIdx.x * blockDim.x + threadIdx.x; j < parts * shard;
             j += blockDim.x * gridDim.x) {
            const u32 i = j + (Owner && j >= v.rank * shard ? shard : 0);
            if constexpr (Fast) __stcs(d + i, __ldcg(s + i));
            else d[i] = s[i];
        }
    }
    (void)out;
    if constexpr (LastCtaKick) {
        __syncthreads();
        if (!threadIdx.x) {
            __threadfence_system();
            u32 prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(cta_cnt) : "memory");
            if (prev + 1u == gridDim.x) {
                asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(cta_cnt) : "memory");
                if constexpr (Owner) {
                    v.ctrl->owner_ready = seq - 1;
                    v.ctrl->owner_done = seq - 1;
                }
                if (v.dflag) {
                    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag), "r"(0u) : "memory");
                    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag + 1), "r"(seq) : "memory");
                }
                v.ctrl->op = Owner ? DecodeOwner : Decode;
                v.ctrl->bytes = n;
                v.ctrl->bands = 1;
                v.ctrl->width = kick_width;
                if (!Owner && reset_recvd) v.ctrl->decode_received = seq - 1;
                store_sys(&v.ctrl->seq, seq);
            }
        }
        return;
    }
    if constexpr (Owner) {
        if (!blockIdx.x && !threadIdx.x) {
            // Reset on every call, including seq==0 and after unrelated ops.
            v.ctrl->owner_ready = seq - 1;
            v.ctrl->owner_done = seq - 1;
        }
    }
    if constexpr (!NoFence) {
        if constexpr (Fence1) {
            __syncthreads();
            if (!threadIdx.x) __threadfence_system();
        } else {
            __threadfence_system();
        }
    }
    if (blockIdx.x == 0 && !threadIdx.x) {
        if constexpr (Quiet) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag), "r"(0u) : "memory");
        } else {
            store_sys(&v.ctrl->band_ready[0], 0);
        }
        if (v.dflag) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag + 1), "r"(seq) : "memory");
        }
    }
}
template<bool Quiet = false, bool Fast = false, bool KickFence = false,
         bool B1 = false, bool PipeFence = false>
static __global__ void small_decode_wait_sum(View v, const void* local, void* out, u32 m) {
    __shared__ u32 sh_seq;
    __shared__ int sh_ok;
    const u32 n = m * H * 2;
    const u32 first = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 cached{};
    if constexpr (Fast) {
        static_assert(Quiet);
        // Carry the first local vector through the wait. In-place uses staged TX.
        if (local != out && first < n / 16) cached = __ldcg((const uint4*)local + first);
    }
    if (!threadIdx.x) {
        u32 seq = 0;
        if (blockIdx.x == 0) {
            if constexpr (Fast) {
                // Wave 73-r45: when KickFence=true (paired with NoFence=true copy),
                // issue ONE cumulative system-scope fence covering all prior copy CTAs.
                if constexpr (KickFence) __threadfence_system();
                // Copy fenced every writer. This stream owns seq. Use the same
                // acquired sequence as the followers, then release to the proxy.
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seq) : "l"(v.dflag + 1) : "memory");
                v.ctrl->op = Decode;
                v.ctrl->bytes = n;
                v.ctrl->bands = 1;
                v.ctrl->width = B1 ? B1DecodeWidth : 0u;
                if constexpr (B1 && !PipeFence) v.ctrl->decode_received = seq - 1;
                store_sys(&v.ctrl->seq, seq);
            } else {
                __threadfence_system();
                seq = publish(v.ctrl, Decode, n);
            }
            const bool ok = wait_done(v.ctrl, seq,
                                      (Fast && B1 && !PipeFence) ? &v.ctrl->decode_received : nullptr);
            if (v.dflag) {
                const u32 signal = Quiet ? (ok ? 1u : 2u) : seq;
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag), "r"(signal) : "memory");
            } else {
                store_sys(&v.ctrl->band_ready[0], seq);
            }
            sh_seq = seq;
            sh_ok = ok ? 1 : 0;
        } else if (v.dflag) {
            u32 want;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(want) : "l"(v.dflag + 1) : "memory");
            bool ok = true;
            for (;;) {
                u32 got;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(got) : "l"(v.dflag) : "memory");
                if constexpr (Quiet) {
                    // Only block zero polls the mapped control line. Its
                    // wait_done timeout and poller errors fan out as status 2.
                    if (got) { ok = got == 1u; break; }
                } else {
                    if (got == want) break;
                    if (load_sys(&v.ctrl->error)) { ok = false; break; }
                }
            }
            sh_seq = want;
            sh_ok = ok ? 1 : 0;
        } else {
            while ((seq = load_sys(&v.ctrl->band_ready[0])) == 0) {}
            sh_seq = seq;
            sh_ok = wait_done(v.ctrl, seq) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!sh_ok) return;
    const u32 seq = sh_seq;
    const Byte* txb = v.tx_for(seq);
    if constexpr (Fast) {
        const uint4* rx = (const uint4*)v.rx(seq);
        for (u32 i = first; i < n / 16; i += blockDim.x * gridDim.x) {
            const uint4 self = local == out ? __ldcv((const uint4*)txb + i)
                             : i == first ? cached : __ldcg((const uint4*)local + i);
            ((uint4*)out)[i] = sum8_local(rx + i, n / 16, v.rank, self);
        }
        if constexpr (B1 && !PipeFence) {
            if (blockIdx.x == 0 && !threadIdx.x) wait_done(v.ctrl, seq);
        }
    } else {
        const uint4* p[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            p[r] = (const uint4*)(r == v.rank
                                      ? ((local != out) ? (const Byte*)local : txb)
                                      : v.rx(seq) + size_t(r) * n);
        for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 16;
             i += blockDim.x * gridDim.x)
            ((uint4*)out)[i] = sum8(p[0] + i, p[1] + i, p[2] + i, p[3] + i);
    }
}
// W52. One logical sequence, two disjoint windows in the parity RX bank.
// The copy -> reduce -> gather stream edges fence all writers before each
// proxy request. Only the leader polls mapped memory. Followers wait on GPU.
// The owner reduces original operands, never rounded partial sums.
template<bool Reduce, bool F32Input, bool Loopback = false, bool LastCtaKick = false,
         bool Fence1 = false, bool KickFence = false,
         bool AlreadyArmed = false, bool BandedIn = false>
static __global__ void decode_owner(View v, const uint4* local, uint4* out, u32 bytes,
                                    u32* cta_cnt = nullptr) {
    __shared__ u32 sequence, status;
    const u32 shard = bytes / 64; // uint4 units
    const u32 own = v.rank * shard;
    const u32 i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 step = blockDim.x * gridDim.x;
    constexpr u32 phase = Reduce ? 1 : 2;
    if (!threadIdx.x) {
        u32 seq, state;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seq) : "l"(v.dflag + 1) : "memory");
        if (!blockIdx.x) {
            if constexpr (Reduce) {
                if constexpr (!LastCtaKick && !AlreadyArmed) {
                    if constexpr (KickFence) __threadfence_system();
                    v.ctrl->op = DecodeOwner;
                    v.ctrl->bytes = bytes;
                    v.ctrl->bands = 1;
                    v.ctrl->width = F32Input ? 4 : 2;
                    store_sys(&v.ctrl->seq, seq);
                }
                state = wait_done(v.ctrl, seq, &v.ctrl->owner_done) ? phase : 3u;
            } else {
                bool ok = true;
                if constexpr (LastCtaKick) {
                    u32 prev_st = 0u;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(prev_st) : "l"(v.dflag) : "memory");
                    if (prev_st != 1u) ok = false;
                } else {
                    if constexpr (KickFence) __threadfence_system();
                    store_sys(&v.ctrl->owner_ready, seq);
                }
                state = (ok && wait_done(v.ctrl, seq, &v.ctrl->done)) ? phase : 3u;
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(v.dflag), "r"(state) : "memory");
        } else {
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(state) : "l"(v.dflag) : "memory");
            } while (state < phase);
        }
        sequence = seq;
        status = state;
    }
    __syncthreads();
    if (status != phase) return;
    const uint4* rx = (const uint4*)v.rx(sequence);
    uint4* ag = (uint4*)(v.rx(sequence) + bytes);
    if constexpr (Reduce) {
        for (u32 i = i0; i < shard; i += step) {
            const uint4 self = __ldcg(local + own + i);
            if constexpr (F32Input) {
                float4 x[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 u = r == v.rank ? self : __ldcv(rx + r * shard + i);
                    memcpy(&x[r], &u, 16);
                }
                const float a = add(add(add(x[0].x, x[1].x), x[2].x), x[3].x);
                const float b = add(add(add(x[0].y, x[1].y), x[2].y), x[3].y);
                const float c = add(add(add(x[0].z, x[1].z), x[2].z), x[3].z);
                const float d = add(add(add(x[0].w, x[1].w), x[2].w), x[3].w);
                const uint2 val = make_uint2(pack_bf16x2(a, b), pack_bf16x2(c, d));
                __stcs((uint2*)ag + own + i, val);
                // Narrowing an aliased input can overwrite a different
                // thread's unread float4. Delay that store until gather.
                if (local != out) ((uint2*)out)[own + i] = val;
            } else {
                uint4 val;
                if constexpr (BandedIn) {
                    const u32 rows_per_rank = shard / 640u;
                    const u32 band_u4 = rows_per_rank * 160u;
                    const u32 lr = i / 640u;
                    const u32 cu = i - lr * 640u;
                    const u32 b  = cu / 160u;
                    const u32 cb = cu - b * 160u;
                    const u32 rx_i = b * band_u4 + lr * 160u + cb;
                    val = sum8_local(rx + rx_i, shard, v.rank, self);
                } else {
                    val = sum8_local(rx + i, shard, v.rank, self);
                }
                __stcs(ag + own + i, val);
                if (out) out[own + i] = val;
            }
        }
        if constexpr (LastCtaKick && !Loopback) {
            __syncthreads();
            if (!threadIdx.x) {
                __threadfence_system();
                u32 prev = 0u;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prev) : "l"(cta_cnt) : "memory");
                if (prev + 1u == gridDim.x) {
                    asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(cta_cnt) : "memory");
                    store_sys(&v.ctrl->owner_ready, sequence);
                }
            }
            return;
        }
        if constexpr (!KickFence || Loopback) {
            if constexpr (Fence1 && !Loopback) {
                __syncthreads();
                if (!threadIdx.x) __threadfence_system();
            } else {
                __threadfence_system();
            }
        }
        if constexpr (Loopback) {
            // Four virtual ranks share a launch queue. A second blocked
            // kernel can prevent the other ranks from issuing their first.
            // One CTA can finish both phases with a CTA-local barrier.
            __syncthreads();
            if (!threadIdx.x) {
                store_sys(&v.ctrl->owner_ready, sequence);
                status = wait_done(v.ctrl, sequence) ? 2u : 3u;
            }
            __syncthreads();
            if (status != 2u) return;
        }
    }
    if constexpr (!Reduce || Loopback) {
        const u32 shard_out = F32Input ? shard / 2 : shard;
        const bool all = F32Input && local == out;
        for (u32 j = i0; j < (all ? 4 : 3) * shard_out; j += step) {
            const u32 i = j + (!all && j >= v.rank * shard_out ? shard_out : 0);
            out[i] = __ldcv(ag + i);
        }
    }
}

// Arbitrary-width BF16 all-reduce on the Decode wire verb (Engram [M,6144]).
static __global__ void small_bf16_n(View v, const BF16* local, BF16* out, u32 m, u32 dim) {
    __shared__ int bank;
    __shared__ u32 sh_seq;
    const u32 n = m * dim * 2u;
    const u32 tid = threadIdx.x;
    if (!tid) sh_seq = load_sys(&v.ctrl->seq) + 1;
    __syncthreads();
    const u32 seq = sh_seq;
    Byte* txb = v.tx_for(seq);
    if ((const void*)local != (const void*)txb) {
        for (u32 i = tid; i < n / 16; i += blockDim.x)
            ((uint4*)txb)[i] = ((const uint4*)local)[i];
        __syncthreads();
    }
    if (!tid) {
        publish(v.ctrl, Decode, n);
        bank = wait_done(v.ctrl, seq) ? int(seq & 1) : -1;
    }
    __syncthreads();
    if (bank < 0) return;
    const uint4* p[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        p[r] = (const uint4*)small_source(v, seq, txb, r, n, local, out);
    for (u32 i = tid; i < n / 16; i += blockDim.x)
        ((uint4*)out)[i] = sum8(p[0] + i, p[1] + i, p[2] + i, p[3] + i);
}

template<bool B1 = false, bool PipeFence = false>
static __global__ void small_f32_bf16(View v, const float* local, BF16* out, u32 m) {
    __shared__ int bank;
    __shared__ u32 sh_seq;
    const u32 n = m * H * 4;
    const u32 tid = threadIdx.x;
    if (!tid) sh_seq = load_sys(&v.ctrl->seq) + 1;
    __syncthreads();
    const u32 seq = sh_seq;
    Byte* txb = v.tx_for(seq);
    if ((const void*)local != (const void*)txb) {
        for (u32 i = tid; i < n / 16; i += blockDim.x) {
            if constexpr (B1) __stcs((uint4*)txb + i, __ldcg((const uint4*)local + i));
            else ((uint4*)txb)[i] = ((const uint4*)local)[i];
        }
        __syncthreads();
    }
    if (!tid) {
        if constexpr (B1) bank = b1_exchange<PipeFence>(v.ctrl, n, seq) ? int(seq & 1) : -1;
        else {
            publish(v.ctrl, Decode, n);
            bank = wait_done(v.ctrl, seq) ? int(seq & 1) : -1;
        }
    }
    __syncthreads();
    if (bank < 0) return;
    const float4* p[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        p[r] = (const float4*)small_source(v, seq, txb, r, n, local, out);
    for (u32 i = tid; i < n / 16; i += blockDim.x) {
        float4 a = p[0][i], b = p[1][i], c = p[2][i], d = p[3][i];
        float x0 = add(add(add(a.x, b.x), c.x), d.x);
        float x1 = add(add(add(a.y, b.y), c.y), d.y);
        float x2 = add(add(add(a.z, b.z), c.z), d.z);
        float x3 = add(add(add(a.w, b.w), c.w), d.w);
        uint2 packed;
        packed.x = u32(__bfloat16_as_ushort(__float2bfloat16_rn(x0))) |
                   (u32(__bfloat16_as_ushort(__float2bfloat16_rn(x1))) << 16);
        packed.y = u32(__bfloat16_as_ushort(__float2bfloat16_rn(x2))) |
                   (u32(__bfloat16_as_ushort(__float2bfloat16_rn(x3))) << 16);
        ((uint2*)out)[i] = packed;
    }
    if constexpr (B1 && !PipeFence) if (!tid) wait_done(v.ctrl, seq);
}
// Small FP32 all-gather-by-sum: each rank zeroes unused slots and writes
// its own; adding the four ranks reproduces the all-gather bit-exactly.
static __global__ void small_f32(View v, const float* local, float* out, u32 n_floats) {
    __shared__ int bank;
    __shared__ u32 sh_seq;
    const u32 n = n_floats * 4;
    const u32 tid = threadIdx.x;
    if (!tid) sh_seq = load_sys(&v.ctrl->seq) + 1;
    __syncthreads();
    const u32 seq = sh_seq;
    Byte* txb = v.tx_for(seq);
    if ((const void*)local != (const void*)txb) {
        for (u32 i = tid; i < n / 16; i += blockDim.x)
            ((uint4*)txb)[i] = ((const uint4*)local)[i];
        __syncthreads();
    }
    if (!tid) {
        publish(v.ctrl, Decode, n);
        bank = wait_done(v.ctrl, seq) ? int(seq & 1) : -1;
    }
    __syncthreads();
    if (bank < 0) return;
    const float4* p[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        p[r] = (const float4*)small_source(v, seq, txb, r, n, local, out);
    for (u32 i = tid; i < n / 16; i += blockDim.x) {
        float4 a = p[0][i], b = p[1][i], c = p[2][i], d = p[3][i];
        float4 s;
        s.x = add(add(add(a.x, b.x), c.x), d.x);
        s.y = add(add(add(a.y, b.y), c.y), d.y);
        s.z = add(add(add(a.z, b.z), c.z), d.z);
        s.w = add(add(add(a.w, b.w), c.w), d.w);
        ((float4*)out)[i] = s;
    }
}

// Homogeneous aarch64 hosts. TCP is confined to setup and explicit barriers.
struct Bootstrap {
    int rank = -1, fd[4]{-1,-1,-1,-1};
    ~Bootstrap() { for (int f : fd) if (f >= 0) close(f); }
    static void transfer(int f, void* p, size_t n, bool send_it) {
        while (n) {
            ssize_t k = send_it ? send(f, p, n, MSG_NOSIGNAL) : recv(f, p, n, 0);
            if (k < 0 && errno == EINTR) continue;
            syscheck(k >= 0, "bootstrap I/O");
            require(k, "bootstrap peer closed");
            n -= k;
            p = (Byte*)p + k;
        }
    }
    static int tcp() {
        int f = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        syscheck(f >= 0, "socket");
        int one = 1;
        timeval t{60,0};
        setsockopt(f, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        setsockopt(f, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof(t));
        setsockopt(f, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t));
        setsockopt(f, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return f;
    }
    void open(int r, const char* head, int port) {
        rank = r;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        require(port > 0 && port <= 65535 && inet_pton(AF_INET, head, &addr.sin_addr) == 1, "IP/port");
        constexpr u32 magic = 0xd5410400;
        if (!r) {
            fd[0] = tcp();
            syscheck(!bind(fd[0], (sockaddr*)&addr, sizeof(addr)) && !listen(fd[0], 4), "listen");
            for (int i = 1; i < 4; ++i) {
                int f = accept(fd[0], nullptr, nullptr);
                syscheck(f >= 0, "accept");
                u32 id;
                try {
                    transfer(f, &id, sizeof(id), false);
                    require(id > magic && id < magic + 4 && fd[id - magic] < 0, "rank/version");
                    fd[id - magic] = f;
                } catch (...) { close(f); throw; }
            }
            close(fd[0]);
            fd[0] = -1;
        } else {
            for (int i = 0;; ++i) {
                fd[0] = tcp();
                if (!connect(fd[0], (sockaddr*)&addr, sizeof(addr))) break;
                syscheck(i < 1200 && errno == ECONNREFUSED, "connect");
                close(fd[0]);
                fd[0] = -1;
                usleep(50000);
            }
            u32 id = magic + r;
            transfer(fd[0], &id, sizeof(id), true);
        }
    }
    template<class T> std::array<T,4> exchange(T mine) {
        static_assert(std::is_trivially_copyable_v<T>);
        std::array<T,4> all{};
        if (rank) {
            transfer(fd[0], &mine, sizeof(T), true);
            transfer(fd[0], all.data(), sizeof(all), false);
        } else {
            all[0] = mine;
            for (int i = 1; i < 4; ++i) transfer(fd[i], &all[i], sizeof(T), false);
            for (int i = 1; i < 4; ++i) transfer(fd[i], all.data(), sizeof(all), true);
        }
        return all;
    }
};

// (RoceCidr, Nic, Catalog, discover, Route, solve defined above in pure-C++17 section)

struct Endpoint {
    uint64_t base;
    u32 qpn, psn, rkey;
    int mtu;
    ibv_gid gid;
};
struct Piece {
    const Byte* src;
    u32 dst, bytes; // offset from remote TX base
};
struct Rail {
    ibv_context* ctx{};
    ibv_pd* pd{};
    ibv_td* td{};
    ibv_pd* ppd{};
    ibv_mr* mr{};
    ibv_cq *scq{}, *rcq{};
    ibv_qp* qp{};
    ibv_qp_ex* qpx{};
    uint32_t max_inline{};
    uint64_t sig_posted{}, sig_done{};
    ibv_wc pend[64]{};
    int pend_head{}, pend_tail{};
    Endpoint here{}, there{};
    int gid_idx{}, consumed{};
    ~Rail() {
        if (qp) ibv_destroy_qp(qp);
        if (rcq) ibv_destroy_cq(rcq);
        if (scq) ibv_destroy_cq(scq);
        if (mr) ibv_dereg_mr(mr);
        if (ppd) ibv_dealloc_pd(ppd);
        if (td) ibv_dealloc_td(td);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }
    void modify(ibv_qp_attr& a, int flags) {
        int err = ibv_modify_qp(qp, &a, flags | IBV_QP_STATE);
        if (err) throw std::runtime_error(std::string("QP transition: ") + strerror(err));
    }
    Endpoint setup(const Nic& dev, Byte* tx, size_t mr_bytes) {
        auto list = devices();
        for (auto p = list.get(); *p; ++p)
            if (!strcmp(ibv_get_device_name(*p), dev.name)) ctx = ibv_open_device(*p);
        syscheck(ctx && (pd = ibv_alloc_pd(ctx)), "open verbs PD");
        mr = ibv_reg_mr(pd, tx, mr_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        syscheck(mr, "ibv_reg_mr (check memlock)");
        {
            ibv_td_init_attr tda{};
            td = ibv_alloc_td(ctx, &tda);
            if (td) {
                ibv_parent_domain_init_attr pda{};
                pda.pd = pd;
                pda.td = td;
                ppd = ibv_alloc_parent_domain(ctx, &pda);
                if (!ppd) { ibv_dealloc_td(td); td = nullptr; }
            }
        }
        if (ppd) {
            ibv_cq_init_attr_ex cqa{};
            cqa.cqe = 512;
            cqa.cq_context = nullptr;
            cqa.channel = nullptr;
            cqa.comp_vector = 0;
            cqa.wc_flags = IBV_WC_STANDARD_FLAGS;
            cqa.parent_domain = ppd;
            cqa.comp_mask = IBV_CQ_INIT_ATTR_MASK_PD;
            if (ibv_cq_ex* cqx = ibv_create_cq_ex(ctx, &cqa))
                scq = ibv_cq_ex_to_cq(cqx);
            if (ibv_cq_ex* cqx = ibv_create_cq_ex(ctx, &cqa))
                rcq = ibv_cq_ex_to_cq(cqx);
        }
        if (!scq) scq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!rcq) rcq = ibv_create_cq(ctx, 512, nullptr, nullptr, 0);
        syscheck(scq && rcq, "ibv_create_cq");
        if (ppd) {
            for (uint32_t want_inl : {924u, 768u, 512u, 256u}) {
                ibv_qp_init_attr_ex qia{};
                qia.send_cq = scq;
                qia.recv_cq = rcq;
                qia.qp_type = IBV_QPT_RC;
                qia.sq_sig_all = 0;
                qia.pd = ppd;
                qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
                qia.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM;
                qia.cap.max_send_wr = 512;
                qia.cap.max_recv_wr = 512;
                qia.cap.max_send_sge = 1;
                qia.cap.max_recv_sge = 1;
                qia.cap.max_inline_data = want_inl;
                qp = ibv_create_qp_ex(ctx, &qia);
                if (qp) {
                    qpx = ibv_qp_to_qp_ex(qp);
                    if (!qpx) { ibv_destroy_qp(qp); qp = nullptr; continue; }
                    // Wave 65-A: ConnectX-7 single-shot BlueFlame inline cliff is 220 B
                    // (<= 220 B saves ~0.46 us/hop vs DMA; > 220 B on registered MR is
                    // ~0.10-0.19 us/hop faster via DMA SGE). Cap hardware inline <= 924 B.
                    max_inline = std::min(qia.cap.max_inline_data, 220u);
                    break;
                }
            }
        }
        if (!qp) {
            for (uint32_t want_inl : {924u, 768u, 512u, 256u}) {
                ibv_qp_init_attr init{};
                init.qp_type = IBV_QPT_RC;
                init.send_cq = scq;
                init.recv_cq = rcq;
                init.cap.max_send_wr = 512;
                init.cap.max_recv_wr = 512;
                init.cap.max_send_sge = 1;
                init.cap.max_recv_sge = 1;
                init.cap.max_inline_data = want_inl;
                qp = ibv_create_qp(pd, &init);
                if (qp) { max_inline = std::min(init.cap.max_inline_data, 220u); break; }
            }
        }
        syscheck(qp, "ibv_create_qp");
        if (!max_inline) max_inline = 0;
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        a.port_num = 1;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        modify(a, IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        gid_idx = dev.idx;
        here = {uintptr_t(tx), qp->qp_num, (qp->qp_num * 2654435761u) & 0xffffffu,
                mr->rkey, dev.mtu, dev.gid};
        return here;
    }
    void refill() {
        ibv_recv_wr wr[64]{}, *bad;
        for (int i = 0; i < 63; ++i) wr[i].next = wr + i + 1;
        require(!ibv_post_recv(qp, wr, &bad), "post receive");
        consumed = 0;
    }
    void connect(Endpoint remote) {
        there = remote;
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = ibv_mtu(std::min(here.mtu, there.mtu));
        a.dest_qp_num = there.qpn;
        a.rq_psn = there.psn;
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer = 12;
        a.ah_attr.port_num = 1;
        a.ah_attr.is_global = 1;
        a.ah_attr.grh.dgid = there.gid;
        a.ah_attr.grh.sgid_index = gid_idx;
        a.ah_attr.grh.hop_limit = 64;
        modify(a, IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                  IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
        refill();
        refill();
        a = {};
        a.qp_state = IBV_QPS_RTS;
        a.sq_psn = here.psn;
        a.timeout = 14;
        a.retry_cnt = a.rnr_retry = 7;
        a.max_rd_atomic = 1;
        modify(a, IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                  IBV_QP_MAX_QP_RD_ATOMIC);
    }
    // Batch the first-hop writes. Only the final relay is signaled on each
    // SQ, fencing all earlier reads of TX and relay buffers before reuse.
    // Wave 65-A: direct lockless TD ibv_qp_ex path bypasses legacy ibv_send_wr
    // stack assembly and batches any 2-WR pair into one MMIO doorbell.
    void send(Piece first, Piece next, int lane, int lanes, u32 tag, bool final, uint64_t wr_id = 0) {
        const int count = 1 + bool(next.bytes);
        if (qpx) {
            for (;;) {
                ibv_wr_start(qpx);
                for (int i = 0; i < count; ++i) {
                    const Piece p = i ? next : first;
                    const u32 len = p.bytes / lanes, off = lane * len;
                    const bool is_inl = (len <= max_inline);
                    const uint32_t flags = ((final && i == count - 1) ? uint32_t(IBV_SEND_SIGNALED) : 0u) |
                                           (is_inl ? uint32_t(IBV_SEND_INLINE) : 0u);
                    qpx->wr_id = wr_id;
                    qpx->wr_flags = flags;
                    ibv_wr_rdma_write_imm(qpx, there.rkey, there.base + p.dst + off, htonl(tag + i));
                    if (is_inl)
                        ibv_wr_set_inline_data(qpx, const_cast<Byte*>(p.src + off), len);
                    else
                        ibv_wr_set_sge(qpx, mr->lkey, uintptr_t(p.src + off), len);
                }
                const int e = ibv_wr_complete(qpx);
                if (!e) break;
                if (e != ENOMEM)
                    throw std::runtime_error(std::string("ibv_wr_complete: ") + strerror(e));
                for (;;) {
                    ibv_wc wc[8];
                    int n = ibv_poll_cq(scq, 8, wc);
                    require(n >= 0, "poll CQ during send retry");
                    if (n <= 0) break;
                    for (int j = 0; j < n; ++j) {
                        require(wc[j].status == IBV_WC_SUCCESS, ibv_wc_status_str(wc[j].status));
                        ++sig_done;
                    }
                    if (n < 8) break;
                }
            }
            if (final) ++sig_posted;
            return;
        }
        ibv_send_wr w[2]{}, *bad;
        ibv_sge sg[2];
        for (int i = 0; i < count; ++i) {
            Piece p = i ? next : first;
            u32 len = p.bytes / lanes, off = lane * len;
            sg[i] = {uintptr_t(p.src + off), len, mr->lkey};
            w[i].sg_list = sg + i;
            w[i].num_sge = 1;
            w[i].wr_id = wr_id;
            w[i].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            w[i].send_flags = ((final && i == count - 1) ? IBV_SEND_SIGNALED : 0) |
                              (len <= max_inline ? IBV_SEND_INLINE : 0);
            w[i].imm_data = htonl(tag + i);
            w[i].wr.rdma.remote_addr = there.base + p.dst + off;
            w[i].wr.rdma.rkey = there.rkey;
        }
        if (next.bytes) w[0].next = w + 1;
        require(!ibv_post_send(qp, w, &bad), "post WRITE_WITH_IMM");
        if (final) ++sig_posted;
    }
};
inline int wire_lanes(u32 n) {
    static const u32 th = [] {
        const char* v = std::getenv("DSV41_V2_LANES2_MIN");
        return (v && *v) ? u32(std::strtoul(v, nullptr, 10)) : 30720u;
    }();
    return n > th ? 2 : 1;
}
inline u32 acquire(const u32* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline void release(u32* p, u32 n) { __atomic_store_n(p, n, __ATOMIC_RELEASE); }

struct Progress {
    using Clock = std::chrono::steady_clock;
    Rail rails[2][2]; // d=0 clockwise, d=1 counterclockwise
    Route route{};
    View host{};
    std::atomic<bool> stop{false};
    Clock::time_point deadline;
    u32 spins = 0;
    u32 seq0 = 1; // Wave 27: test-only start seq hook (DSV41_V2_RING_SEQ_START)

    // CPU proxy service intervals only. host_seen_us is CLOCK_MONOTONIC
    // on this rank. Never subtract these timestamps across machines.
    struct SkewTrace {
        bool enabled = false;
        Clock::time_point seen{}, first{};
        u32 count = 0, bins[6]{}, max_seq = 0;
        u32 last_top = 0, max_top = 0, max_bytes = 0;
        u32 prev_decode_bytes = 0;
        bool step_trace = false;
        Op max_op = Decode;
        Clock::time_point previous{};
        double max_gap = 0;
        double max_seen = 0, max_wire = 0, max_total = 0, sum = 0;
        using Us = std::chrono::duration<double, std::micro>;
        void before_send() {
            if (enabled && first == Clock::time_point{}) first = Clock::now();
        }
        void record(int rank, u32 seq, Op op, u32 bytes) {
            const auto done = Clock::now();
            const double total = Us(done - seen).count();
            const double wire = Us(done - first).count();
            ++bins[(total >= 25) + (total >= 50) + (total >= 100) +
                   (total >= 250) + (total >= 1000)];
            sum += total;
            if (total >= max_total) {
                max_seq = seq;
                max_op = op;
                max_bytes = bytes;
                max_top = last_top;
                max_gap = previous == Clock::time_point{} ? 0 : Us(seen - previous).count();
                max_seen = Us(seen.time_since_epoch()).count();
                max_wire = wire;
                max_total = total;
            }
            // Match the transition from the tiny Markov result to the
            // first activation. Report even the last-arriving rank, whose
            // wait is too short to enter the worst-call summary.
            const bool decode = op == Decode || op == DecodeOwner;
            if (step_trace && prev_decode_bytes && prev_decode_bytes < 4096 &&
                decode && bytes >= H * 2)
                fprintf(stderr, "[RDMA_STEP rank=%d seq=%u op=%u bytes=%u prev_bytes=%u "
                        "prev_top1=%u gap_us=%.2f total_us=%.2f]\n",
                        rank, seq, u32(op), bytes, prev_decode_bytes, last_top,
                        Us(seen - previous).count(), total);
            if (op == Top1) last_top = seq;
            prev_decode_bytes = decode ? bytes : 0;
            previous = done;
            if (++count == 800) {
                fprintf(stderr, "[RDMA_SKEW rank=%d n=800 avg_us=%.2f "
                        "bins_us=<25,<50,<100,<250,<1000,rest counts=%u,%u,%u,%u,%u,%u "
                        "worst seq=%u host_seen_us=%.2f wire_us=%.2f total_us=%.2f "
                        "op=%u bytes=%u prev_top1=%u prev_gap_us=%.2f]\n",
                        rank, sum / count, bins[0], bins[1], bins[2], bins[3], bins[4], bins[5],
                        max_seq, max_seen, max_wire, max_total, u32(max_op), max_bytes, max_top, max_gap);
                const u32 anchor = last_top, prev = prev_decode_bytes;
                const bool steps = step_trace;
                *this = SkewTrace{};
                step_trace = steps;
                prev_decode_bytes = prev;
                enabled = true;
                last_top = anchor;
                previous = done;
            }
        }
    } trace;

    void stall_check() {
        if (!(++spins & 2047))
            require(!stop.load(std::memory_order_relaxed) && !acquire(&host.ctrl->error) &&
                    Clock::now() < deadline, "RDMA timeout or stopped");
    }
    bool fetch_rcq(Rail& r, ibv_wc& out) {
        if (r.pend_head == r.pend_tail) {
            r.pend_head = r.pend_tail = 0;
            ibv_wc buf[16];
            int n = ibv_poll_cq(r.rcq, 16, buf);
            require(n >= 0, "poll CQ");
            for (int i = 0; i < n; ++i) {
                require(buf[i].status == IBV_WC_SUCCESS, ibv_wc_status_str(buf[i].status));
                require(r.pend_tail < 64, "recv CQE backlog overflow");
                r.pend[r.pend_tail++] = buf[i];
            }
        }
        if (r.pend_head == r.pend_tail) return false;
        out = r.pend[r.pend_head++];
        if (++r.consumed == 64) r.refill();
        return true;
    }
    bool completed(Rail& r, u32 tag, u32 bytes) {
        ibv_wc wc;
        if (bytes) {
            if (!fetch_rcq(r, wc)) { stall_check(); return false; }
            require(wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM && (wc.wc_flags & IBV_WC_WITH_IMM)
                    && ntohl(wc.imm_data) == tag && wc.byte_len == bytes, "wire mismatch");
            return true;
        }
        int n = ibv_poll_cq(r.scq, 1, &wc);
        if (!n) { stall_check(); return false; }
        require(n > 0, "poll CQ");
        if (wc.status != IBV_WC_SUCCESS)
            throw std::runtime_error(ibv_wc_status_str(wc.status));
        ++r.sig_done;
        return true;
    }
    typedef std::array<std::array<uint64_t,2>,2> FenceSnap;
    FenceSnap fence_snapshot() const {
        FenceSnap x{};
        for (int d = 0; d < 2; ++d) for (int k = 0; k < 2; ++k)
            x[d][k] = rails[d][k].sig_posted;
        return x;
    }
    void wait_fence(const FenceSnap& need) {
        for (;;) {
            bool ok = true;
            for (int d = 0; d < 2; ++d) for (int k = 0; k < 2; ++k)
                if (rails[d][k].sig_done < need[d][k]) ok = false;
            if (ok) return;
            bool did = false;
            for (int d = 0; d < 2; ++d) for (int k = 0; k < 2; ++k) {
                Rail& r = rails[d][k];
                if (r.sig_done >= need[d][k]) continue;
                ibv_wc buf[16];
                int n = ibv_poll_cq(r.scq, 16, buf);
                require(n >= 0, "poll CQ");
                if (n > 0) {
                    did = true;
                    for (int i = 0; i < n; ++i) {
                        require(buf[i].status == IBV_WC_SUCCESS, ibv_wc_status_str(buf[i].status));
                        ++r.sig_done;
                    }
                }
            }
            if (!did) {
                stall_check();
                if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                    require(false, "RDMA timeout or stopped");
                if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
            }
        }
    }
    static u32 width_code(u32 width) {
        switch (width) {
            case 1024: return 0;
            case 2048: return 1;
            case 4096: return 2;
            case 5328: return 3;
            case 544: return 5;
            case 2768: return 6;
            default: return 4;
        }
    }
    static bool small_wire(Op op) { return op == Decode || op == Top1 || op == Top2; }

    void exchange(u32 seq, Op op, u32 stride, u32 bands, u32 width, u32 b,
                  u32 gather_offset = 0, u32 tag_band_override = 0u) {
        const bool gather_owner = gather_offset != 0;
        const bool owner = op == DecodeOwner;
        const bool rs = owner ? !gather_owner : op == Scatter;
        const bool small_op = small_wire(op);
        const u32 n = stride / bands, half = n / 2, pos = b * n;
        const bool b1 = op == Decode && width == B1DecodeWidth;
        const int owner_mode = owner ? w72_owner_lanes_mode() : 0;
        const int lanes = owner ? (owner_mode == 1 ? 1 : (owner_mode == 2 ? wire_lanes(n) : 2))
                                : wire_lanes(n);
        const bool compact = b1 && lanes == 2;
        const bool pair = rs || (lanes == 2 && !compact);
        const u32 tag_b = tag_band_override ? (tag_band_override & 15u)
                                            : (gather_owner ? 1u : (b & 15u));
        const u32 tag = (seq << 12) | (width_code(width) << 9) | (op << 6) | (tag_b << 2);
        Byte* txbase = host.tx;
        Byte* rx = host.rx(seq) + gather_offset;
        Byte* txsrc = gather_owner ? rx + host.rank * stride :
                      (small_op || owner) ? host.tx_for(seq) : txbase;
        const u32 rxoff = u32(rx - txbase), self = host.rank * stride;
        const u32 base = rxoff + pos;
        trace.before_send();
        for (int d = 0; d < 2; ++d) {
            const u32 peer = route.peer[d] * stride, h = d * half;
            Piece a{txsrc + pos, base + self, n}, z{};
            if (rs) {
                a = {txsrc + route.opposite * stride + pos + h, base + peer + h, half};
                z = {txsrc + peer + pos, base + self, n};
            } else if (pair) {
                a = {txsrc + pos + h, base + self + h, half};
                z = {txsrc + pos + half - h, base + self + half - h, half};
            }
            for (int k = 0; k < lanes; ++k) rails[d][k].send(a, z, k, lanes, tag, false, seq);
        }
        // Forward each stripe as soon as its own CQE arrives. RC ordering on
        // each rail guarantees sub0 -> sub1 -> sub2; no cross-rail wait.
        const bool fast_decode = owner || b1 || (op == Decode && w51_ar_fast());
        int pending = (1 << (2 * lanes)) - 1;
        while (pending) {
            for (int k = 0; k < lanes; ++k) for (int d = 0; d < 2; ++d) {
                const int bit = 1 << (2 * k + d);
                if (!(pending & bit)) continue;
                if (!completed(rails[1 - d][k], tag, (pair ? half : n) / u32(lanes))) continue;
                const u32 src = route.peer[1 - d] * stride, h = pos + d * half;
                Piece f{rx + (rs ? self : src) + h, rxoff + src + h, half};
                if (compact) {
                    // One full half per rail. Each direction relays a disjoint
                    // quarter of that same half, only after its own CQE.
                    const u32 off = pos + k * half + d * (half / 2);
                    f = {rx + src + off, rxoff + src + off, half / 2};
                    rails[d][k].send(f, {}, 0, 1, tag + 2, true, seq);
                } else rails[d][k].send(f, {}, k, lanes, tag + 2, true, seq);
                pending ^= bit;
            }
            // completed() already runs stall_check on each empty CQ poll.
            // Keep its deadline/error checks, avoid a clock read per pass.
            if (fast_decode) continue;
            if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                require(false, "RDMA timeout or stopped");
            if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
        }
        for (int d = 0; d < 2; ++d) for (int k = 0; k < lanes; ++k) {
            Rail& r = rails[d][k];
            if (pair) while (!completed(r, tag + 1, (rs ? n : half) / u32(lanes))) {}
            while (!completed(r, tag + 2, half / u32(lanes))) {}
        }
        const bool pipe_small = (small_op && w57_pipe_fence()) ||
                                (owner && gather_owner && w72_owner_pipe_fence());
        if (b1 && !pipe_small) release(&host.ctrl->decode_received, seq);
        // Wait for the current op's signaled forward on every active rail.
        // This proves both the forward and the earlier unsignaled first-hop
        // retired before TX/RX slots can be reused by the next sequence.
        // Owner scatter and AG use disjoint memory. Retire both sets of
        // signaled forwards together before releasing the parity slot.
        // W57/W72 pipe_small defers wait_fence until right after release(c->done)
        // in Progress::run(), overlapping send-CQ RTT with GPU sum + compute
        // while still retiring before seq+1 can complete (tx_for/rx are double-buffered).
        if ((!owner || gather_owner) && !pipe_small) wait_fence(fence_snapshot());
    }
    void exchange_gather_pipelined(u32 seq, Op op, u32 stride, u32 bands, u32 width) {
        const bool rs = op == Scatter;
        const u32 n = stride / bands, half = n / 2;
        const int lanes = wire_lanes(n);
        const bool pair = rs || lanes == 2;
        const u32 per_rail_expected = pair ? 3u : 2u;
        Byte* txbase = host.tx;
        Byte* rx = host.rx(seq);
        const u32 rxoff = u32(rx - txbase), self = host.rank * stride;
        const u32 wcode = width_code(width);
        auto base_tag = [&](u32 b) -> u32 {
            return (seq << 12) | (wcode << 9) | (op << 6) | ((b & 15u) << 2);
        };
        if (!rs && pair) {
            // Wave 73: post all relay-triggering sub==0 halves across all bands BEFORE sub==1
            // halves so peer relays start at t=1/(2*bands) instead of stalling behind all bands' z.
            for (u32 b = 0; b < bands; ++b) {
                const u32 pos = b * n;
                const u32 tag = base_tag(b);
                trace.before_send();
                for (int d = 0; d < 2; ++d) {
                    const u32 h = d * half;
                    Piece a{txbase + pos + h, rxoff + pos + self + h, half};
                    for (int k = 0; k < lanes; ++k) rails[d][k].send(a, {}, k, lanes, tag, false, seq);
                }
            }
            for (u32 b = 0; b < bands; ++b) {
                const u32 pos = b * n;
                const u32 tag = base_tag(b) + 1u;
                for (int d = 0; d < 2; ++d) {
                    const u32 h = d * half;
                    Piece z{txbase + pos + half - h, rxoff + pos + self + half - h, half};
                    for (int k = 0; k < lanes; ++k) rails[d][k].send(z, {}, k, lanes, tag, false, seq);
                }
            }
        } else {
            for (u32 b = 0; b < bands; ++b) {
                const u32 pos = b * n;
                const u32 tag = base_tag(b);
                trace.before_send();
                for (int d = 0; d < 2; ++d) {
                    const u32 peer = route.peer[d] * stride, h = d * half;
                    Piece a{txbase + pos, rxoff + pos + self, n}, z{};
                    if (rs) {
                        a = {txbase + route.opposite * stride + pos + h, rxoff + pos + peer + h, half};
                        z = {txbase + peer + pos, rxoff + pos + self, n};
                    }
                    for (int k = 0; k < lanes; ++k) rails[d][k].send(a, z, k, lanes, tag, false, seq);
                }
            }
        }
        u32 seen[2][2][16][3] = {};
        u32 band_cnt[16] = {};
        u32 band_got[16] = {};
        u32 rail_seen[2][2] = {};
        const u32 rail_need = per_rail_expected * bands;
        const u32 need_recv = 2u * u32(lanes) * rail_need;
        auto recv_len = [&](u32 sub) -> u32 {
            if (sub == 0) return (pair ? half : n) / u32(lanes);
            if (sub == 1) return (rs ? n : half) / u32(lanes);
            return half / u32(lanes);
        };
        static const bool batch_relay = [] {
            const char* v = std::getenv("DSV41_W72_RDMA_BATCH_RELAY");
            return v && v[0] == '1' && !v[1];
        }();
        u32 got = 0;
        u32 relay_sent[2][2] = {};
        while (got < need_recv) {
            bool did = false;
            for (int ri = 0; ri < 2; ++ri) for (int k = 0; k < lanes; ++k) {
                Rail& r = rails[ri][k];
                ibv_wc wc;
                while (rail_seen[ri][k] < rail_need && fetch_rcq(r, wc)) {
                    did = true;
                    ++rail_seen[ri][k];
                    ++got;
                    require(wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM && (wc.wc_flags & IBV_WC_WITH_IMM),
                            "wire mismatch");
                    const u32 tag = ntohl(wc.imm_data);
                    const u32 dseq = tag >> 12, dw = (tag >> 9) & 7u, dop = (tag >> 6) & 7u;
                    const u32 b = (tag >> 2) & 15u, sub = tag & 3u;
                    require(dseq == (seq & 0xFFFFFu) && dw == wcode && dop == op && b < bands && sub < 3,
                            "wire mismatch");
                    require(wc.byte_len == recv_len(sub), "wire mismatch");
                    require(seen[ri][k][b][sub] == 0, "duplicate wire message");
                    seen[ri][k][b][sub] = 1;
                    ++band_cnt[b];
                    if (sub == 0) {
                        const int d_fwd = 1 - ri;
                        const u32 pos = b * n, h = pos + u32(d_fwd) * half;
                        const u32 src = route.peer[ri] * stride;
                        Piece f{rx + (rs ? self : src) + h, rxoff + src + h, half};
                        const bool sig = batch_relay ? (++relay_sent[d_fwd][k] == bands) : true;
                        rails[d_fwd][k].send(f, {}, k, lanes, base_tag(b) + 2, sig, seq);
                    }
                    if (band_cnt[b] == 2u * u32(lanes) * per_rail_expected && band_got[b] == 0) {
                        band_got[b] = 1;
                        release(host.ctrl->band_done + b, seq);
                    }
                    if (!batch_relay) break;
                }
            }
            if (!did) stall_check();
            if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                require(false, "RDMA timeout or stopped");
            if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
        }
        wait_fence(fence_snapshot());
    }
    // Wave 73: Band-ready streaming AllGather (overlaps mHC-A + route_sp + patch_route
    // with dual-rail RoCE transfer band-by-band). Fires band b the microsecond the GPU
    // publishes band_ready[b] == token, posts relays ahead of later bands, releases
    // band_done[b] = seq as soon as all peer chunks land AND band b was fired, and
    // defers send-CQ wait_fence behind c->done when DSV41_W72_SCATTER_PIPE_FENCE=1.
    void exchange_gather_ready_pipelined(u32 seq, Op op, u32 stride, u32 bands, u32 width, u32 token) {
        const u32 n = stride / bands, half = n / 2u;
        const int lanes = wire_lanes(n);
        const bool pair = (lanes == 2);
        const u32 per_rail_expected = pair ? 3u : 2u;
        Byte* txbase = host.tx;
        Byte* rx = host.rx(seq);
        const u32 rxoff = u32(rx - txbase), self = host.rank * stride;
        const u32 wcode = width_code(width);
        auto base_tag = [&](u32 b) -> u32 {
            return (seq << 12) | (wcode << 9) | (op << 6) | ((b & 15u) << 2);
        };
        u32 seen[2][2][16][3] = {};
        u32 band_cnt[16] = {};
        u32 band_got[16] = {};
        u32 rail_seen[2][2] = {};
        u32 relay_sent[2][2] = {};
        const u32 rail_need = per_rail_expected * bands;
        const u32 need_recv = 2u * u32(lanes) * rail_need;
        const u32 band_need = 2u * u32(lanes) * per_rail_expected;
        auto recv_len = [&](u32 sub) -> u32 {
            if (sub == 0u) return (pair ? half : n) / u32(lanes);
            return half / u32(lanes);
        };
        auto fire_band = [&](u32 b, bool last) {
            const u32 pos = b * n;
            const u32 tag = base_tag(b);
            trace.before_send();
            for (int d = 0; d < 2; ++d) {
                const u32 h = u32(d) * half;
                Piece a{txbase + pos, rxoff + pos + self, n}, z{};
                if (pair) {
                    a = {txbase + pos + h, rxoff + pos + self + h, half};
                    z = {txbase + pos + half - h, rxoff + pos + self + half - h, half};
                }
                for (int k = 0; k < lanes; ++k) rails[d][k].send(a, z, k, lanes, tag, last, seq);
            }
            if (band_cnt[b] == band_need && band_got[b] == 0u) {
                band_got[b] = 1u;
                release(host.ctrl->band_done + b, seq);
            }
        };
        u32 got = 0u, fired = 0u;
        auto try_fire = [&]() -> bool {
            bool any = false;
            while (fired < bands && acquire(host.ctrl->band_ready + fired) == token) {
                const bool last = (fired + 1u == bands);
                fire_band(fired, last);
                ++fired;
                any = true;
            }
            return any;
        };
        try_fire();
        while (got < need_recv || fired < bands) {
            bool did = try_fire();
            for (int ri = 0; ri < 2; ++ri) for (int k = 0; k < lanes; ++k) {
                Rail& r = rails[ri][k];
                ibv_wc wc;
                while (rail_seen[ri][k] < rail_need && fetch_rcq(r, wc)) {
                    did = true;
                    ++rail_seen[ri][k];
                    ++got;
                    require(wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM && (wc.wc_flags & IBV_WC_WITH_IMM),
                            "wire mismatch");
                    const u32 tag = ntohl(wc.imm_data);
                    const u32 dseq = tag >> 12, dw = (tag >> 9) & 7u, dop = (tag >> 6) & 7u;
                    const u32 b = (tag >> 2) & 15u, sub = tag & 3u;
                    require(dseq == (seq & 0xFFFFFu) && dw == wcode && dop == op && b < bands && sub < 3u,
                            "wire mismatch");
                    require(wc.byte_len == recv_len(sub), "wire mismatch");
                    require(seen[ri][k][b][sub] == 0u, "duplicate wire message");
                    seen[ri][k][b][sub] = 1u;
                    ++band_cnt[b];
                    if (sub == 0u) {
                        const int d_fwd = 1 - ri;
                        const u32 pos = b * n, h = pos + u32(d_fwd) * half;
                        const u32 src = route.peer[ri] * stride;
                        Piece f{rx + src + h, rxoff + src + h, half};
                        const bool sig = (++relay_sent[d_fwd][k] == bands);
                        rails[d_fwd][k].send(f, {}, k, lanes, base_tag(b) + 2u, sig, seq);
                    }
                    if (band_cnt[b] == band_need && b < fired && band_got[b] == 0u) {
                        band_got[b] = 1u;
                        release(host.ctrl->band_done + b, seq);
                    }
                }
            }
            if (!did) stall_check();
            if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                require(false, "RDMA timeout or stopped");
            if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
        }
        static const bool scatter_pipe_fence = [] {
            const char* v = std::getenv("DSV41_W72_SCATTER_PIPE_FENCE");
            return v && v[0] == '1' && !v[1];
        }();
        if (!scatter_pipe_fence) wait_fence(fence_snapshot());
    }
    // Wave 23: pipelined Scatter. Fires each band's first-hop writes the instant
    // W2 publishes band_ready[b] == token, overlapping band b+1 hop-1 with band
    // b's forward hop instead of draining all NIC queues + wait_fence per band.
    // The ring wire state machine mirrors exchange_gather_pipelined exactly;
    // tags, piece sizes and band_done[b] ordering are unchanged.
    void exchange_scatter_pipelined(u32 seq, Op op, u32 stride, u32 bands, u32 width, u32 token) {
        const bool rs = op == Scatter;
        const u32 n = stride / bands, half = n / 2;
        const int lanes = wire_lanes(n);
        const bool pair = rs || lanes == 2;
        const u32 per_rail_expected = pair ? 3u : 2u;
        Byte* txbase = host.tx;
        Byte* rx = host.rx(seq);
        const u32 rxoff = u32(rx - txbase), self = host.rank * stride;
        const u32 wcode = width_code(width);
        auto base_tag = [&](u32 b) -> u32 {
            return (seq << 12) | (wcode << 9) | (op << 6) | ((b & 15u) << 2);
        };
        auto fire_band = [&](u32 b, bool last) {
            const u32 pos = b * n;
            const u32 tag = base_tag(b);
            trace.before_send();
            for (int d = 0; d < 2; ++d) {
                const u32 peer = route.peer[d] * stride, h = d * half;
                Piece a{txbase + pos, rxoff + pos + self, n}, z{};
                if (rs) {
                    a = {txbase + route.opposite * stride + pos + h, rxoff + pos + peer + h, half};
                    z = {txbase + peer + pos, rxoff + pos + self, n};
                } else if (pair) {
                    a = {txbase + pos + h, rxoff + pos + self + h, half};
                    z = {txbase + pos + half - h, rxoff + pos + self + half - h, half};
                }
                // Wave 27 fix: the final fired band's first-hop chain is
                // signaled so wait_fence() covers every unsignaled WR posted
                // on each rail (relays triggered later are already signaled).
                for (int k = 0; k < lanes; ++k) rails[d][k].send(a, z, k, lanes, tag, last, seq);
            }
        };
        u32 seen[2][2][16][3] = {};
        u32 band_cnt[16] = {};
        u32 band_got[16] = {};
        u32 rail_seen[2][2] = {};
        const u32 rail_need = per_rail_expected * bands;
        const u32 need_recv = 2u * u32(lanes) * rail_need;
        auto recv_len = [&](u32 sub) -> u32 {
            if (sub == 0) return (pair ? half : n) / u32(lanes);
            if (sub == 1) return (rs ? n : half) / u32(lanes);
            return half / u32(lanes);
        };
        u32 got = 0, fired = 0;
        auto try_fire = [&]() {
            while (fired < bands && acquire(host.ctrl->band_ready + fired) == token) {
                const bool last = (fired + 1 == bands);
                fire_band(fired, last);
                ++fired;
            }
        };
        try_fire();
        // Wave 27 fix: remote peers' first-hop + relay traffic does NOT depend
        // on our own first-hop sends, so the receive count can complete before
        // our own W2 has published every band_ready.  The old loop exited as
        // soon as got == need_recv, skipping the remaining fire_band() calls:
        // peers never received our bands (later they saw the next sequence's
        // tag -> "wire mismatch"), and wait_fence() had no snapshot of the
        // unposted sends.  Keep polling band_ready until all bands are fired.
        static const bool batch_relay = [] {
            const char* v = std::getenv("DSV41_W72_RDMA_BATCH_RELAY");
            return v && v[0] == '1' && !v[1];
        }();
        u32 relay_sent[2][2] = {};
        while (got < need_recv || fired < bands) {
            bool did = false;
            if (!batch_relay) {
                const u32 prev_fired = fired;
                try_fire();
                if (fired != prev_fired) did = true;
            }
            for (int ri = 0; ri < 2; ++ri) for (int k = 0; k < lanes; ++k) {
                Rail& r = rails[ri][k];
                ibv_wc wc;
                while (rail_seen[ri][k] < rail_need && fetch_rcq(r, wc)) {
                    did = true;
                    ++rail_seen[ri][k];
                    ++got;
                    require(wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM && (wc.wc_flags & IBV_WC_WITH_IMM),
                            "wire mismatch");
                    const u32 tag = ntohl(wc.imm_data);
                    const u32 dseq = tag >> 12, dw = (tag >> 9) & 7u, dop = (tag >> 6) & 7u;
                    const u32 b = (tag >> 2) & 15u, sub = tag & 3u;
                    require(dseq == (seq & 0xFFFFFu) && dw == wcode && dop == op && b < bands && sub < 3,
                            "wire mismatch");
                    require(wc.byte_len == recv_len(sub), "wire mismatch");
                    require(seen[ri][k][b][sub] == 0, "duplicate wire message");
                    seen[ri][k][b][sub] = 1;
                    ++band_cnt[b];
                    if (sub == 0) {
                        const int d_fwd = 1 - ri;
                        const u32 pos = b * n, h = pos + u32(d_fwd) * half;
                        const u32 src = route.peer[ri] * stride;
                        Piece f{rx + (rs ? self : src) + h, rxoff + src + h, half};
                        const bool sig = batch_relay ? (++relay_sent[d_fwd][k] == bands) : true;
                        rails[d_fwd][k].send(f, {}, k, lanes, base_tag(b) + 2, sig, seq);
                    }
                    if (band_cnt[b] == 2u * u32(lanes) * per_rail_expected && band_got[b] == 0) {
                        band_got[b] = 1;
                        release(host.ctrl->band_done + b, seq);
                    }
                    if (!batch_relay) break;
                }
            }
            if (batch_relay) {
                const u32 prev_fired = fired;
                try_fire();
                if (fired != prev_fired) did = true;
            }
            if (!did) stall_check();
            if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                require(false, "RDMA timeout or stopped");
            if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
        }
        static const bool scatter_pipe_fence = [] {
            const char* v = std::getenv("DSV41_W72_SCATTER_PIPE_FENCE");
            return v && v[0] == '1' && !v[1];
        }();
        if (!scatter_pipe_fence) wait_fence(fence_snapshot());
    }
    // Wave 72-r12 (Block C2): out-of-order 4-band Direct-TX Decode RedAsync poller.
    // Fires each band b=0..3 from host.tx_for(seq) as soon as down_fused_w66_zs_kernel
    // publishes band_ready[b] == token, relays sub==0 to opposite rail, and publishes
    // band_done[b] = seq once all peer chunks arrive AND local band b has been fired.
    void exchange_decode_redasync_pipelined(u32 seq, u32 stride, u32 bands, u32 token) {
        require(bands >= 2u && bands <= 16u && stride <= SmallTxBytes && (stride % bands) == 0u,
                "decode redasync geometry");
        const u32 n = stride / bands, half = n / 2u;
        const int lanes = wire_lanes(n);
        const bool pair = (lanes == 2);
        const u32 per_rail_expected = pair ? 3u : 2u;
        Byte* txbase = host.tx;
        Byte* txsrc = host.tx_for(seq);
        Byte* rx = host.rx(seq);
        const u32 rxoff = u32(rx - txbase), self = host.rank * stride;
        const u32 wcode = width_code(0u);
        auto base_tag = [&](u32 b) -> u32 {
            return (seq << 12) | (wcode << 9) | (Decode << 6) | ((b & 15u) << 2);
        };
        u32 seen[2][2][16][3] = {};
        u32 band_cnt[16] = {};
        u32 band_got[16] = {};
        u32 band_fired[16] = {};
        u32 rail_seen[2][2] = {};
        const u32 rail_need = per_rail_expected * bands;
        const u32 need_recv = 2u * u32(lanes) * rail_need;
        const u32 band_need = 2u * u32(lanes) * per_rail_expected;
        u32 got = 0u, fired = 0u;
        auto recv_len = [&](u32 sub) -> u32 {
            if (sub == 0u) return (pair ? half : n) / u32(lanes);
            if (sub == 1u) return half / u32(lanes);
            return half / u32(lanes);
        };
        auto fire_band = [&](u32 b) {
            const u32 pos = b * n;
            const u32 tag = base_tag(b);
            // Signal the final fired band's first-hop chain so wait_fence() covers
            // every unsignaled WR even if all peer relays were already posted.
            const bool last_fire = (fired + 1u == bands);
            trace.before_send();
            for (int d = 0; d < 2; ++d) {
                const u32 h = u32(d) * half;
                Piece a{txsrc + pos, rxoff + pos + self, n}, z{};
                if (pair) {
                    a = {txsrc + pos + h, rxoff + pos + self + h, half};
                    z = {txsrc + pos + half - h, rxoff + pos + self + half - h, half};
                }
                for (int k = 0; k < lanes; ++k) rails[d][k].send(a, z, k, lanes, tag, last_fire, seq);
            }
            band_fired[b] = 1u;
            ++fired;
            if (band_cnt[b] == band_need && band_got[b] == 0u) {
                band_got[b] = 1u;
                release(host.ctrl->band_done + b, seq);
            }
        };
        auto try_fire = [&]() -> bool {
            bool any = false;
            if (fired >= bands) return false;
            for (u32 b = 0; b < bands; ++b) {
                if (!band_fired[b] && acquire(host.ctrl->band_ready + b) == token) {
                    fire_band(b);
                    any = true;
                }
            }
            return any;
        };
        try_fire();
        while (got < need_recv || fired < bands) {
            bool did = try_fire();
            for (int ri = 0; ri < 2; ++ri) for (int k = 0; k < lanes; ++k) {
                Rail& r = rails[ri][k];
                ibv_wc wc;
                while (rail_seen[ri][k] < rail_need && fetch_rcq(r, wc)) {
                    did = true;
                    ++rail_seen[ri][k];
                    ++got;
                    require(wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM && (wc.wc_flags & IBV_WC_WITH_IMM),
                            "wire mismatch");
                    const u32 tag = ntohl(wc.imm_data);
                    const u32 dseq = tag >> 12, dw = (tag >> 9) & 7u, dop = (tag >> 6) & 7u;
                    const u32 b = (tag >> 2) & 15u, sub = tag & 3u;
                    require(dseq == (seq & 0xFFFFFu) && dw == wcode && dop == Decode && b < bands && sub < 3u,
                            "wire mismatch");
                    require(wc.byte_len == recv_len(sub), "wire mismatch");
                    require(seen[ri][k][b][sub] == 0u, "duplicate wire message");
                    seen[ri][k][b][sub] = 1u;
                    ++band_cnt[b];
                    if (sub == 0u) {
                        const int d_fwd = 1 - ri;
                        const u32 pos = b * n, h = pos + u32(d_fwd) * half;
                        const u32 src = route.peer[ri] * stride;
                        Piece f{rx + src + h, rxoff + src + h, half};
                        rails[d_fwd][k].send(f, {}, k, lanes, base_tag(b) + 2u, true, seq);
                    }
                    if (band_cnt[b] == band_need && band_fired[b] && band_got[b] == 0u) {
                        band_got[b] = 1u;
                        release(host.ctrl->band_done + b, seq);
                    }
                }
            }
            if (!did) stall_check();
            if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                require(false, "RDMA timeout or stopped");
            if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
        }
        if (!w57_pipe_fence()) wait_fence(fence_snapshot());
    }
    // Wave 73-r40: out-of-order 4-band Owner-AG Phase-1 Scatter poller (1.5x wire).
    // Fires each band b=0..3 from host.tx_for(seq) ([owner_r][band][lr][1280]) as soon as
    // W2 / wo_b publishes band_ready[b] == token, overlapping 75% of Phase-1 scatter inside
    // W2/wo_b while keeping Phase-3 AllGather and fused AR+mHC unchanged (0-ULP exact).
    void exchange_owner_scatter_pipelined(u32 seq, u32 stride, u32 bands, u32 width,
                                          u32 token, int lanes) {
        require(bands >= 2u && bands <= 16u && (stride % bands) == 0u &&
                (lanes == 1 || lanes == 2), "owner scatter geometry");
        const u32 n = stride / bands, half = n / 2u;
        require(n >= 2u * u32(lanes) && (half % u32(lanes)) == 0u && (n % u32(lanes)) == 0u,
                "owner scatter align");
        constexpr u32 per_rail_expected = 3u;
        Byte* txbase = host.tx;
        Byte* txsrc = host.tx_for(seq);
        Byte* rx = host.rx(seq);
        const u32 rxoff = u32(rx - txbase), self = host.rank * stride;
        const u32 wcode = width_code(width);
        auto base_tag = [&](u32 b) -> u32 {
            return (seq << 12) | (wcode << 9) | (DecodeOwner << 6) | ((b & 15u) << 2);
        };
        u32 seen[2][2][16][3] = {};
        u32 band_fired[16] = {};
        u32 rail_seen[2][2] = {};
        const u32 rail_need = per_rail_expected * bands;
        const u32 need_recv = 2u * u32(lanes) * rail_need;
        u32 got = 0u, fired = 0u;
        auto recv_len = [&](u32 sub) -> u32 {
            return (sub == 1u ? n : half) / u32(lanes);
        };
        auto fire_band = [&](u32 b) {
            const u32 pos = b * n;
            const u32 tag = base_tag(b);
            const bool last_fire = (fired + 1u == bands);
            trace.before_send();
            for (int d = 0; d < 2; ++d) {
                const u32 peer = route.peer[d] * stride, h = u32(d) * half;
                Piece a{txsrc + route.opposite * stride + pos + h, rxoff + pos + peer + h, half};
                Piece z{txsrc + peer + pos, rxoff + pos + self, n};
                for (int k = 0; k < lanes; ++k) rails[d][k].send(a, z, k, lanes, tag, last_fire, seq);
            }
            band_fired[b] = 1u;
            ++fired;
        };
        auto try_fire = [&]() -> bool {
            bool any = false;
            if (fired >= bands) return false;
            for (u32 b = 0; b < bands; ++b) {
                if (!band_fired[b] && acquire(host.ctrl->band_ready + b) == token) {
                    fire_band(b);
                    any = true;
                }
            }
            return any;
        };
        try_fire();
        while (got < need_recv || fired < bands) {
            bool did = try_fire();
            for (int ri = 0; ri < 2; ++ri) for (int k = 0; k < lanes; ++k) {
                Rail& r = rails[ri][k];
                ibv_wc wc;
                while (rail_seen[ri][k] < rail_need && fetch_rcq(r, wc)) {
                    did = true;
                    ++rail_seen[ri][k];
                    ++got;
                    require(wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM && (wc.wc_flags & IBV_WC_WITH_IMM),
                            "wire mismatch");
                    const u32 tag = ntohl(wc.imm_data);
                    const u32 dseq = tag >> 12, dw = (tag >> 9) & 7u, dop = (tag >> 6) & 7u;
                    const u32 b = (tag >> 2) & 15u, sub = tag & 3u;
                    require(dseq == (seq & 0xFFFFFu) && dw == wcode && dop == DecodeOwner &&
                            b < bands && sub < 3u, "wire mismatch");
                    require(wc.byte_len == recv_len(sub), "wire mismatch");
                    require(seen[ri][k][b][sub] == 0u, "duplicate wire message");
                    seen[ri][k][b][sub] = 1u;
                    if (sub == 0u) {
                        const int d_fwd = 1 - ri;
                        const u32 pos = b * n, h = pos + u32(d_fwd) * half;
                        const u32 src = route.peer[ri] * stride;
                        Piece f{rx + self + h, rxoff + src + h, half};
                        rails[d_fwd][k].send(f, {}, k, lanes, base_tag(b) + 2u, true, seq);
                    }
                }
            }
            if (!did) stall_check();
            if (stop.load(std::memory_order_relaxed) || acquire(&host.ctrl->error))
                require(false, "RDMA timeout or stopped");
            if (Clock::now() > deadline) require(false, "RDMA timeout or stopped");
        }
    }
    static void apply_poller_uclamp_min() noexcept {
#if defined(__linux__) && defined(SYS_sched_setattr)
        const char* e = std::getenv("DSV41_W72_UCLAMP_MIN");
        uint32_t u = (e && *e) ? uint32_t(std::max(0, std::min(1024, std::atoi(e)))) : 1024u;
        if (u == 0u) return;
        struct {
            uint32_t size;
            uint32_t sched_policy;
            uint64_t sched_flags;
            int32_t  sched_nice;
            uint32_t sched_priority;
            uint64_t sched_runtime;
            uint64_t sched_deadline;
            uint64_t sched_period;
            uint32_t sched_util_min;
            uint32_t sched_util_max;
        } attr{};
        attr.size = sizeof(attr);
        attr.sched_flags = 0x20ULL | 0x40ULL; // SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN
        attr.sched_util_min = u;
        (void)::syscall(SYS_sched_setattr, 0, &attr, 0u);
#endif
    }
    void run() noexcept {
        apply_poller_uclamp_min();
        Control* c = host.ctrl;
        u32 seq = seq0;
        const char* skew = std::getenv("DSV41_RDMA_SKEW_TRACE");
        const char* steps = std::getenv("DSV41_W52_STEP_TRACE");
        trace.step_trace = steps && steps[0] == '1' && !steps[1];
        trace.enabled = trace.step_trace || (skew && skew[0] == '1' && !skew[1]);
        static const bool scatter_pipe = [] {
            const char* v = std::getenv("DSV41_V2_SCATTER_PIPE");
            if (!v || !v[0]) return true;
            return std::atoi(v) != 0;
        }();
        try {
            while (!stop.load(std::memory_order_relaxed)) {
                if (acquire(&c->seq) != seq) continue;
                const auto seen = Clock::now();
                deadline = seen + std::chrono::seconds(20);
                if (trace.enabled) {
                    trace.seen = seen;
                    trace.first = {};
                }
                const u32 bands = c->bands, width = c->width;
                const Op op = c->op;
                const u32 bytes = c->bytes;
                const u32 tok = c->token;
                if (op == DecodeOwner) {
                    require(bytes && !(bytes & 127u) && bytes <= SmallTxBytes &&
                            2 * bytes <= host.bank && (width == 2 || width == 4), "decode owner size");
                    if (bands > 1u && tok != 0u) {
                        const int ob_lanes = w73_owner_bandov_p1_lanes();
                        exchange_owner_scatter_pipelined(seq, bytes / 4, bands, width, tok, ob_lanes);
                    } else {
                        // Each direction sends half of opposite's shard, the
                        // adjacent peer's shard, then forwards a half-shard.
                        exchange(seq, op, bytes / 4, 1, width, 0);
                    }
                    release(&c->owner_done, seq);
                    while (acquire(&c->owner_ready) != seq) stall_check();
                    exchange(seq, op, bytes / (2 * width), 1, width, 0, bytes,
                             (bands > 1u) ? 8u : 0u);
                } else if (bands > 1 && (op != Scatter || scatter_pipe)) {
                    if (op == Scatter)
                        exchange_scatter_pipelined(seq, op, bytes, bands, width, tok);
                    else if (op == Decode)
                        exchange_decode_redasync_pipelined(seq, bytes, bands, tok);
                    else if (tok != 0u)
                        exchange_gather_ready_pipelined(seq, op, bytes, bands, width, tok);
                    else
                        exchange_gather_pipelined(seq, op, bytes, bands, width);
                } else for (u32 b = 0; b < bands; ++b) {
                    if (op == Scatter)
                        while (acquire(c->band_ready + b) != tok) stall_check();
                    exchange(seq, op, bytes, bands, width, b);
                    // Wave 21: publish per-band completion so GPU reduce
                    // kernels can run while later bands are still in flight.
                    if (op == Scatter) release(c->band_done + b, seq);
                }
                release(&c->done, seq);
                if (trace.enabled) trace.record(host.rank, seq, op, bytes);
                static const bool scatter_pipe_fence = [] {
                    const char* v = std::getenv("DSV41_W72_SCATTER_PIPE_FENCE");
                    return v && v[0] == '1' && !v[1];
                }();
                const bool gather_ready_pipe = (op != Scatter && op != Decode && op != DecodeOwner &&
                                                bands > 1 && tok != 0u);
                if ((small_wire(op) && w57_pipe_fence()) ||
                    (op == DecodeOwner && w72_owner_pipe_fence()) ||
                    (op == Scatter && bands > 1 && scatter_pipe && scatter_pipe_fence) ||
                    (gather_ready_pipe && scatter_pipe_fence)) {
                    wait_fence(fence_snapshot());
                    if (op == Scatter || gather_ready_pipe) release(&c->owner_done, seq);
                }
                ++seq;
            }
        } catch (const std::exception& ex) {
            fprintf(stderr, "RDMA rank %d seq %u: %s\n", host.rank, seq, ex.what());
            release(&c->error, 1);
        }
    }
};
} // namespace detail

// Wave 21: MXFP8 ReduceScatter owner-band geometry. Each owner-band holds
// [loc_pad * width] E4M3 data bytes followed by [loc_pad * scale_stride]
// UE8M0 bytes; scale_stride is 16-byte aligned for every loc_pad.
inline u32 mxfp8_rs_scale_stride(int bands) {
    return bands == 4 ? 48u : (bands == 8 ? 32u : 16u);
}
inline u32 mxfp8_rs_band_bytes(int bands, int loc_pad) {
    return u32(loc_pad) * (u32(H / bands) + mxfp8_rs_scale_stride(bands));
}
inline u32 mxfp8_rs_stride(int bands, int loc_pad) {
    return u32(bands) * mxfp8_rs_band_bytes(bands, loc_pad);
}

// W2 writes tx_mr[global_row%4][b][global_row/4][col_in_band]. Publish
// *ready_value (or the supplied nonzero token) AFTER all band stores and a
// system fence. The last CTA must first join all contributing CTAs.
struct Direct {
    BF16* tx_mr;
    u32* band_ready;
    const u32* ready_value;
    int rows, bands;
    u32 seq;
    int loc_pad;
    int rows_actual;
    aldrise_dsv41::V2RankMap map;
    int use_map;
    int rs_fp8;

    __device__ void publish_band(int b) const {
        __threadfence_system();
        detail::store_sys(band_ready + b, *ready_value);
    }
};

class Ring {
    struct FreeHost { void operator()(Byte* p) const { cudaFreeHost(p); } };
    std::unique_ptr<Byte,FreeHost> arena;
    detail::Bootstrap tcp;
    detail::Progress poller;
    detail::View gpu{};
    u32* dflag_ = nullptr;
    u32* band_cnt_ = nullptr;
    u32* dtx_cnt_ = nullptr;
    float* rs_sumsq_ = nullptr;
    float* rs_half_ = nullptr;
    u32* rs_meta_ = nullptr;
    int max_split4_ctas_ = 0;
    int max_split2_ctas_ = 0;
    HostBcastRing bcast_ring_;
    fused_ar_mhc::SplitScratch mhc_split_{};
    std::thread worker;
    aldrise_dsv41::V2RankMap rank_map_{};
    size_t bank_bytes_ = 0;
    int max_m_ = MaxM;

    void rows(int m) const {
        detail::require(m > 0 && m <= max_m_ && !(m % 4), "prefill M must be 4..max_m, divisible by 4");
    }
    static void aligned(const void* p) {
        detail::require(p && !(uintptr_t(p) & 15), "need 16-byte aligned tensor");
    }
    template<bool F32Input>
    void owner_allreduce(const void* local, BF16* out, int m, cudaStream_t s) {
        detail::require(gpu.dflag, "W52 needs device flags on every rank");
        const int rows_in = m * (F32Input ? 2 : 1);
        const u32 bytes = rows_in * H * 2;
        const int blocks = std::min(48, (rows_in * (H / 8) * 3 / 4 + 255) / 256);
        const int reducers = std::min(48, (rows_in * (H / 32) + 255) / 256);
        static const bool loopback = [] {
            const char* v = std::getenv("DSV41_V2_RING_LOOPBACK");
            return v && v[0] == '1' && !v[1];
        }();
        if (!loopback && detail::w73_owner_fast_owner() && dtx_cnt_) {
            detail::small_decode_copy<true,true,true,true><<<blocks,256,0,s>>>(
                gpu, local, out, rows_in, dtx_cnt_, F32Input ? 4u : 2u, false);
            detail::cu(cudaGetLastError());
            detail::decode_owner<true,F32Input,false,true><<<reducers,256,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes, dtx_cnt_);
            detail::cu(cudaGetLastError());
            detail::decode_owner<false,F32Input,false,true><<<blocks,256,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes, dtx_cnt_);
            detail::cu(cudaGetLastError());
            return;
        }
        const int kf_mode = detail::w73_ar_kick_fence_mode();
        if (!loopback && kf_mode > 0) {
            const int cap = (kf_mode == 1) ? 48 : ((kf_mode == 2) ? 16 : ((kf_mode == 3) ? 8 : 4));
            const int fb = std::min(cap, blocks);
            const int fr = std::min(cap, reducers);
            detail::small_decode_copy<true,true,true,false,false,true><<<fb,256,0,s>>>(gpu, local, out, rows_in);
            detail::cu(cudaGetLastError());
            detail::decode_owner<true,F32Input,false,false,false,true><<<fr,256,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes);
            detail::cu(cudaGetLastError());
            detail::decode_owner<false,F32Input,false,false,false,true><<<blocks,256,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes);
            detail::cu(cudaGetLastError());
            return;
        }
        if (!loopback && detail::w73_ar_fence1()) {
            const int fb = std::min(16, blocks);
            const int fr = std::min(16, reducers);
            detail::small_decode_copy<true,true,true,false,true><<<fb,256,0,s>>>(gpu, local, out, rows_in);
            detail::cu(cudaGetLastError());
            detail::decode_owner<true,F32Input,false,false,true><<<fr,256,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes);
            detail::cu(cudaGetLastError());
            detail::decode_owner<false,F32Input><<<blocks,256,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes);
            detail::cu(cudaGetLastError());
            return;
        }
        detail::small_decode_copy<true,true,true><<<blocks,256,0,s>>>(gpu, local, out, rows_in);
        detail::cu(cudaGetLastError());
        if (loopback) {
            detail::decode_owner<true,F32Input,true><<<1,1024,0,s>>>(
                gpu, (const uint4*)local, (uint4*)out, bytes);
            detail::cu(cudaGetLastError());
            return;
        }
        detail::decode_owner<true,F32Input><<<reducers,256,0,s>>>(
            gpu, (const uint4*)local, (uint4*)out, bytes);
        detail::cu(cudaGetLastError());
        detail::decode_owner<false,F32Input><<<blocks,256,0,s>>>(
            gpu, (const uint4*)local, (uint4*)out, bytes);
        detail::cu(cudaGetLastError());
    }
public:
    Ring() = default;
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    ~Ring() {
        poller.stop.store(true);
        if (worker.joinable()) worker.join();
        if (dflag_) { cudaFree(dflag_); dflag_ = nullptr; }
        if (band_cnt_) { cudaFree(band_cnt_); band_cnt_ = nullptr; }
        if (dtx_cnt_) { cudaFree(dtx_cnt_); dtx_cnt_ = nullptr; }
        if (rs_sumsq_) { cudaFree(rs_sumsq_); rs_sumsq_ = nullptr; }
        if (rs_half_) { cudaFree(rs_half_); rs_half_ = nullptr; }
        if (rs_meta_) { cudaFree(rs_meta_); rs_meta_ = nullptr; }
        if (mhc_split_.sq_buf) { cudaFree(mhc_split_.sq_buf); mhc_split_.sq_buf = nullptr; }
        if (mhc_split_.arr_cnt) { cudaFree(mhc_split_.arr_cnt); mhc_split_.arr_cnt = nullptr; }
        if (mhc_split_.dep_cnt) { cudaFree(mhc_split_.dep_cnt); mhc_split_.dep_cnt = nullptr; }
    }
    void init(int rank, const char* head, int port, int cpu=19,
              detail::Catalog local=detail::discover(),
              const aldrise_dsv41::V2RankMap* rank_map = nullptr,
              int max_m = MaxM) {
        using namespace detail;
        require(!arena && head && rank >= 0 && rank < 4 && cpu >= 0 && cpu < CPU_SETSIZE, "rank/core/init");
        max_m_ = std::max(4096, (max_m + 3) & ~3);
        require(max_m_ <= MaxM, "Ring max_m exceeds MaxM");
        rank_map_ = rank_map ? *rank_map : aldrise_dsv41::v2_rank_map_from_env();
        if (rank_map_.balanced) {
            bank_bytes_ = size_t(max_m_) * H * sizeof(BF16);
        } else {
            const int lp = aldrise_dsv41::v2_rank_map_loc_pad(rank_map_, max_m_);
            bank_bytes_ = size_t(4) * size_t(lp) * H * sizeof(BF16);
        }
        tcp.open(rank, head, port);
        poller.route = solve(tcp.exchange(local), rank);
        Byte *h, *d;
        constexpr size_t meta = 4096;
        static_assert(sizeof(Control) <= meta);
        const size_t total_arena = meta + 3 * bank_bytes_ + 2 * SmallTxBytes;
        cu(cudaHostAlloc(&h, total_arena, cudaHostAllocMapped | cudaHostAllocPortable));
        arena.reset(h);
        cu(cudaHostGetDevicePointer(&d, h, 0));
        memset(h, 0, meta);
        const size_t small0 = meta + 3 * bank_bytes_;
        const size_t small1 = small0 + SmallTxBytes;
        poller.host = {(Control*)h, h + meta, rank, u32(bank_bytes_), h + small0, h + small1};
        if (const char* sq = std::getenv("DSV41_V2_RING_SEQ_START"); sq && *sq) {
            u32 st = u32(std::strtoul(sq, nullptr, 10));
            if (st) { poller.seq0 = st; ((Control*)h)->seq = st - 1; }
        }
        gpu = {(Control*)d, d + meta, rank, u32(bank_bytes_), d + small0, d + small1};
        if (cudaMalloc(reinterpret_cast<void**>(&dflag_), 32) == cudaSuccess) {
            cudaMemset(dflag_, 0, 32);
            gpu.dflag = dflag_;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&band_cnt_), 32) == cudaSuccess) {
            cudaMemset(band_cnt_, 0, 32);
        }
        if (cudaMalloc(reinterpret_cast<void**>(&rs_sumsq_), (size_t)(max_m_ / 4) * 20u * sizeof(float)) == cudaSuccess) {
            cudaMemset(rs_sumsq_, 0, (size_t)(max_m_ / 4) * 20u * sizeof(float));
        }
        if (cudaMalloc(reinterpret_cast<void**>(&rs_half_), (size_t)(max_m_ / 4) * 64u * sizeof(float)) == cudaSuccess) {
            cudaMemset(rs_half_, 0, (size_t)(max_m_ / 4) * 64u * sizeof(float));
        }
        if (cudaMalloc(reinterpret_cast<void**>(&rs_meta_), 16) == cudaSuccess) {
            cudaMemset(rs_meta_, 0, 16);
        }
        // Wave 65-A: tiny SplitC scratch for M<=64 fused AR+mHC+RMSNorm (~5.6 KiB).
        if (cudaMalloc(&mhc_split_.sq_buf, 64 * 20 * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&mhc_split_.arr_cnt, 64 * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc(&mhc_split_.dep_cnt, 64 * sizeof(uint32_t)) == cudaSuccess) {
            cudaMemset(mhc_split_.arr_cnt, 0, 64 * sizeof(uint32_t));
            cudaMemset(mhc_split_.dep_cnt, 0, 64 * sizeof(uint32_t));
        }
        if (cudaMalloc(reinterpret_cast<void**>(&dtx_cnt_), sizeof(u32)) == cudaSuccess) {
            cudaMemset(dtx_cnt_, 0, sizeof(u32));
        }
        {
            int dev = 0, nsm = 0, bpsm = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                nsm > 0) {
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &bpsm,
                        detail::fused_ring_wait_ar_mhc_rmsnorm_split_kernel<4, true, true, 0, false, false, true>,
                        160, 0) == cudaSuccess && bpsm > 0) {
                    max_split4_ctas_ = nsm * bpsm;
                }
                int bpsm2 = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &bpsm2,
                        detail::fused_ring_wait_ar_mhc_rmsnorm_split_kernel<2, true, true, 1, false, false, false>,
                        320, 0) == cudaSuccess && bpsm2 > 0) {
                    max_split2_ctas_ = nsm * bpsm2;
                }
            }
        }
        using Links = std::array<std::array<Endpoint,2>,2>;
        Links links{};
        for (int side = 0; side < 2; ++side) for (int k = 0; k < 2; ++k) {
            auto& nic = local[poller.route.nic[side][k]];
            links[side][k] = poller.rails[side][k].setup(nic, h + meta, 3 * bank_bytes_ + 2 * SmallTxBytes);
            fprintf(stderr, "[%d -> %d] %s gid %d %u.%u.%u.%u\n", rank, poller.route.peer[side],
                    nic.name, nic.idx, nic.gid.raw[12], nic.gid.raw[13], nic.gid.raw[14], nic.gid.raw[15]);
        }
        auto all = tcp.exchange(links);
        for (int side = 0; side < 2; ++side) for (int k = 0; k < 2; ++k)
            poller.rails[side][k].connect(all[poller.route.peer[side]][1-side][k]);
        // Wave 65-A: dedicated 2-QP host-control ring for lockless 2-hop bcast_host.
        {
            const auto& n_cw  = local[poller.route.nic[0][0]];
            const auto& n_ccw = local[poller.route.nic[1][0]];
            auto my_bc = bcast_ring_.setup(
                rank, poller.route.peer[0], poller.route.peer[1], poller.route.opposite,
                n_cw.name, n_cw.idx, n_cw.mtu, n_cw.gid,
                n_ccw.name, n_ccw.idx, n_ccw.mtu, n_ccw.gid);
            auto all_bc = tcp.exchange(my_bc);
            bcast_ring_.connect({
                all_bc[poller.route.peer[0]][1],
                all_bc[poller.route.peer[1]][0]
            });
        }
        const char* rt = std::getenv("DSV41_RDMA_RT_PIN");
        const bool want_rt = rt && rt[0] == '1' && !rt[1];
        // W51 RT binding overrode the engine's separate ring core with
        // CPU 1/2 (efficiency cores on GB10) or the legacy poller's core.
        // W52 keeps the caller's ring CPU and still requests FIFO below.
        if (want_rt && !w52_ar_ring()) {
            // Wave 72-r9: use GB10 X925 P-cores (5/6) instead of A725 E-cores (1/2).
            cpu = rank == 0 ? 6 : 5;
            const char* arg = std::getenv("DSV41_RDMA_POLLER_CPU");
            if (arg && *arg) {
                char* end = nullptr;
                const long parsed = std::strtol(arg, &end, 10);
                if (!*end && parsed >= 0 && parsed < CPU_SETSIZE) cpu = int(parsed);
                else fprintf(stderr, "[RDMA rank=%d] invalid poller CPU, using %d\n", rank, cpu);
            }
        }
        worker = std::thread(&Progress::run, &poller);
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(cpu, &cpus);
        const int affinity = pthread_setaffinity_np(worker.native_handle(), sizeof(cpus), &cpus);
        if (!want_rt) {
            require(!affinity, "poller CPU affinity");
        } else if (affinity) {
            fprintf(stderr, "[RDMA rank=%d] pin CPU %d failed (%s), skipping FIFO\n",
                    rank, cpu, strerror(affinity));
        } else {
            sched_param sp{};
            sp.sched_priority = 90;
            const int rc = pthread_setschedparam(worker.native_handle(), SCHED_FIFO, &sp);
            if (rc) fprintf(stderr, "[RDMA rank=%d cpu=%d] FIFO 90 unavailable (%s), keeping scheduler\n",
                            rank, cpu, strerror(rc));
            else fprintf(stderr, "[RDMA rank=%d cpu=%d] FIFO 90\n", rank, cpu);
        }
        barrier();
    }
    void check() const {
        detail::require(arena && !detail::acquire(&poller.host.ctrl->error), "RDMA transport error");
    }
    // Wave 65-A: Lockless ConnectX-7 2-hop host broadcast (3.2-4.8 us all-4).
    bool bcast_host(void* payload, uint32_t bytes, bool sleep_if_idle = false) {
        return bcast_ring_.bcast_host(payload, bytes, sleep_if_idle);
    }
    bool bcast_host_var(void* payload, uint32_t send_bytes, uint32_t max_bytes,
                        uint32_t* out_bytes, bool sleep_if_idle = false) {
        return bcast_ring_.bcast_host_var(payload, send_bytes, max_bytes, out_bytes, sleep_if_idle);
    }
    bool bcast_host_ready() const { return bcast_ring_.ready(); }
    bool fused_ar_mhc_ready() const {
        static const bool loopback = [] {
            const char* v = std::getenv("DSV41_V2_RING_LOOPBACK");
            return v && v[0] == '1' && !v[1];
        }();
        return dflag_ != nullptr && !loopback;
    }
    bool can_direct_tx(int m, int max_m = 15) const {
        if (!fused_ar_mhc_ready() || dtx_cnt_ == nullptr || gpu.ctrl == nullptr ||
            gpu.tx_s0 == nullptr || gpu.tx_s1 == nullptr) return false;
        if (m < 1 || m > max_m || m > 32) return false;
        if (max_m <= 15 && m >= detail::w73_owner_min_m() && detail::w52_ar_ring()) return false;
        return size_t(m) * H * sizeof(BF16) <= detail::SmallTxBytes;
    }
    aldrise_dsv41::DecodeDirectTx make_direct_tx(int m, u32 total_ctas) const {
        aldrise_dsv41::DecodeDirectTx h{};
        if (m < 1 || m > 32 || total_ctas == 0u || !gpu.ctrl || !dtx_cnt_) return h;
        const bool b1 = (m <= detail::w73_b1_ar_max_m() && detail::w55_ar_b1());
        const bool pipe = detail::w57_pipe_fence();
        h.tx_s0 = reinterpret_cast<BF16*>(gpu.tx_s0);
        h.tx_s1 = reinterpret_cast<BF16*>(gpu.tx_s1);
        h.ctrl_seq = &gpu.ctrl->seq;
        h.ctrl_bytes = &gpu.ctrl->bytes;
        h.ctrl_bands = &gpu.ctrl->bands;
        h.ctrl_width = &gpu.ctrl->width;
        h.ctrl_op = reinterpret_cast<u32*>(&gpu.ctrl->op);
        h.ctrl_recvd = (b1 && !pipe) ? &gpu.ctrl->decode_received : nullptr;
        h.dflag = gpu.dflag;
        h.cta_cnt = dtx_cnt_;
        h.bytes = u32(m) * H * 2u;
        h.width = b1 ? detail::B1DecodeWidth : 0u;
        h.op_decode = u32(Decode);
        h.total_ctas = total_ctas;
        return h;
    }
    struct DecodeRedAsyncHandles {
        BF16* tx_s0 = nullptr;
        BF16* tx_s1 = nullptr;
        u32* band_ready = nullptr;
        u32* band_cnt = nullptr;
        const u32* seq_ptr = nullptr;
        const u32* token_ptr = nullptr;
        const u32* dflag_seq = nullptr;
        int rank = -1;
    };
    bool can_decode_redasync(int m) const {
        return fused_ar_mhc_ready() && m >= 4 && m <= 64 &&
               band_cnt_ != nullptr && dflag_ != nullptr;
    }
    DecodeRedAsyncHandles begin_decode_redasync(int m, cudaStream_t s) {
        detail::require(can_decode_redasync(m), "decode redasync unsupported");
        const u32 bytes = u32(m) * H * 2u;
        detail::arm_decode_banded<<<1, 32, 0, s>>>(gpu.ctrl, dflag_, band_cnt_, bytes, 4u);
        detail::cu(cudaGetLastError());
        DecodeRedAsyncHandles h{};
        h.tx_s0 = reinterpret_cast<BF16*>(gpu.tx_s0);
        h.tx_s1 = reinterpret_cast<BF16*>(gpu.tx_s1);
        h.band_ready = gpu.ctrl->band_ready;
        h.band_cnt = band_cnt_;
        h.seq_ptr = &gpu.ctrl->seq;
        h.token_ptr = &gpu.ctrl->token;
        h.dflag_seq = dflag_ + 1;
        h.rank = gpu.rank;
        return h;
    }
    bool can_owner_banded(int m) const {
        const int ob_min = detail::w73_owner_bandov_min_m();
        const int min_m = (ob_min > 0) ? ob_min : detail::w73_owner_min_m();
        return fused_ar_mhc_ready() && detail::w52_ar_ring() &&
               m >= min_m && m <= 64 && (m % 4) == 0 &&
               band_cnt_ != nullptr && dflag_ != nullptr;
    }
    DecodeRedAsyncHandles begin_owner_banded(int m, cudaStream_t s) {
        detail::require(can_owner_banded(m), "owner banded unsupported");
        const u32 bytes = u32(m) * H * 2u;
        detail::arm_owner_banded<<<1, 32, 0, s>>>(gpu.ctrl, dflag_, band_cnt_, bytes, 4u);
        detail::cu(cudaGetLastError());
        DecodeRedAsyncHandles h{};
        h.tx_s0 = reinterpret_cast<BF16*>(gpu.tx_s0);
        h.tx_s1 = reinterpret_cast<BF16*>(gpu.tx_s1);
        h.band_ready = gpu.ctrl->band_ready;
        h.band_cnt = band_cnt_;
        h.seq_ptr = &gpu.ctrl->seq;
        h.token_ptr = &gpu.ctrl->token;
        h.dflag_seq = dflag_ + 1;
        h.rank = gpu.rank;
        return h;
    }
    void finish_owner_banded_reduce(const BF16* local, int m, cudaStream_t s) {
        aligned(local);
        detail::require(can_owner_banded(m), "owner banded reduce unsupported");
        const u32 n = u32(m) * H * 2u;
        const int reducers = std::min(48, (m * (H / 32) + 255) / 256);
        if (detail::w73_ar_fence1()) {
            const int fr = std::min(16, reducers);
            detail::decode_owner<true, false, false, false, true, false, true, true>
                <<<fr, 256, 0, s>>>(gpu, (const uint4*)local, nullptr, n);
        } else {
            detail::decode_owner<true, false, false, false, false, false, true, true>
                <<<reducers, 256, 0, s>>>(gpu, (const uint4*)local, nullptr, n);
        }
        detail::cu(cudaGetLastError());
        detail::dsv41_v2_kick_owner_ag<false><<<1, 32, 0, s>>>(gpu.ctrl, gpu.dflag);
        detail::cu(cudaGetLastError());
    }
    const aldrise_dsv41::V2RankMap& rank_map() const { return rank_map_; }
    bool asymmetric() const { return !rank_map_.balanced; }
    int loc_pad(int rows_padded) const { return aldrise_dsv41::v2_rank_map_loc_pad(rank_map_, rows_padded); }
    void barrier() { check(); tcp.exchange(0); }
    std::array<double,4> timings(double us) { check(); return tcp.exchange(us); }
    void* tx_mr() const { return gpu.tx; }
    // Wave 23: zero-copy AllGather support. RX is double-buffered by seq parity;
    // ctrl_dev() points to the mapped Control (seq at offset 0) so device
    // kernels can resolve View::rx(seq) = tx + bank*(1 + (seq & 1)).
    const void* ctrl_dev() const { return gpu.ctrl; }
    size_t bank_bytes() const { return bank_bytes_; }

    // begin_rs -> W2(..., w.tx_mr, w.band_ready, 0, bands, s, w.ready_value)
    // -> finish_rs on the same stream. For a by-value W2 sequence, pass
    // the same nonzero token here and to the producer.
    static void flush_kick(cudaStream_t s) {
        static const int mode = [] {
            const char* v = std::getenv("DSV41_W73_KICK_FLUSH");
            return (!v || !*v) ? 1 : std::atoi(v);
        }();
        if (mode <= 0) return;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            if (mode >= 2) {
                static cudaEvent_t kick_ev = [] {
                    cudaEvent_t e = nullptr;
                    (void)cudaEventCreate(&e);
                    return e;
                }();
                if (kick_ev) (void)cudaEventRecord(kick_ev, s);
            }
            (void)cudaStreamQuery(s);
        }
    }
    Direct begin_rs(int m, int bands, cudaStream_t s, u32 token=0) {
        rows(m);
        detail::require(bands == 4 || bands == 8 || bands == 10 || bands == 16, "expected 4, 8, 10 or 16 bands");
        detail::arm<<<1,32,0,s>>>(gpu.ctrl, m/4 * H * 2, bands, token);
        detail::cu(cudaGetLastError());
        flush_kick(s);
        Direct d{};
        d.tx_mr = (BF16*)gpu.tx;
        d.band_ready = gpu.ctrl->band_ready;
        d.ready_value = &gpu.ctrl->token;
        d.rows = m;
        d.bands = bands;
        d.seq = 0;
        d.loc_pad = m / 4;
        d.rows_actual = m;
        d.use_map = 0;
        d.rs_fp8 = 0;
        return d;
    }
    // Wave 21: MXFP8 block-32 direct-MR reduce-scatter begin. Same producer
    // signature as begin_rs; TX payload is ~48% smaller than BF16.
    Direct begin_rs_mxfp8(int m, int bands, cudaStream_t s, u32 token=0) {
        rows(m);
        detail::require(bands == 4 || bands == 8 || bands == 16, "expected 4, 8 or 16 bands");
        const u32 stride = mxfp8_rs_stride(bands, m / 4);
        detail::require((size_t)4 * stride <= bank_bytes_, "invalid RS mxfp8 view");
        detail::arm<<<1,32,0,s>>>(gpu.ctrl, stride, bands, token);
        detail::cu(cudaGetLastError());
        Direct d{};
        d.tx_mr = (BF16*)gpu.tx;
        d.band_ready = gpu.ctrl->band_ready;
        d.ready_value = &gpu.ctrl->token;
        d.rows = m;
        d.bands = bands;
        d.seq = 0;
        d.loc_pad = m / 4;
        d.rows_actual = m;
        d.use_map = 0;
        d.rs_fp8 = 1;
        return d;
    }
    Direct begin_rs_map(int rows_pad, int loc_pad_rows, int rows_actual, int bands,
                        cudaStream_t s, const aldrise_dsv41::V2RankMap& map, u32 token=0) {
        rows(rows_pad);
        detail::require(bands == 4 || bands == 8 || bands == 10 || bands == 16, "expected 4, 8, 10 or 16 bands");
        detail::require(loc_pad_rows > 0 && rows_actual > 0 && rows_actual <= rows_pad &&
                        (size_t)4 * size_t(loc_pad_rows) * H * sizeof(BF16) <= bank_bytes_,
                        "invalid RS map view");
        const u32 stride = u32(loc_pad_rows) * H * 2;
        detail::arm<<<1,32,0,s>>>(gpu.ctrl, stride, bands, token);
        detail::cu(cudaGetLastError());
        Direct d{};
        d.tx_mr = (BF16*)gpu.tx;
        d.band_ready = gpu.ctrl->band_ready;
        d.ready_value = &gpu.ctrl->token;
        d.rows = rows_pad;
        d.bands = bands;
        d.seq = 0;
        d.loc_pad = loc_pad_rows;
        d.rows_actual = rows_actual;
        d.map = map;
        d.use_map = 1;
        d.rs_fp8 = 0;
        return d;
    }
    // No partial consumption before the last receive + send fence. The
    // caller joins the shared and mHC streams before launching the consumer.
    void wait_rs_mxfp8(const Direct& w, cudaStream_t s) {
        rows(w.rows);
        detail::require(w.rs_fp8 && !w.use_map && w.tx_mr == tx_mr() &&
                        (w.bands == 4 || w.bands == 8), "invalid fused RS");
        detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
        detail::cu(cudaGetLastError());
    }
    cudaError_t post_rs_mhc(const Direct& w, const BF16* residual, const float* post,
                            const float* comb, BF16* out_h, const float* pre,
                            const BF16* norm, BF16* out_x, int count, cudaStream_t s,
                            const BF16* shared, Byte* q4, Byte* qs) {
        if (count < 1 || count > w.loc_pad || bool(q4) != bool(qs))
            return cudaErrorInvalidValue;
        const u32 stride = mxfp8_rs_stride(w.bands, w.loc_pad);
        const u32 ss = mxfp8_rs_scale_stride(w.bands);
        if (q4) detail::rs_mhc::fused_rs_mhc_kernel<true><<<count,640,0,s>>>(
            gpu, stride, w.bands, w.loc_pad, ss, residual, post, comb, out_h,
            pre, norm, out_x, shared, q4, qs);
        else detail::rs_mhc::fused_rs_mhc_kernel<false><<<count,640,0,s>>>(
            gpu, stride, w.bands, w.loc_pad, ss, residual, post, comb, out_h,
            pre, norm, out_x, shared, nullptr, nullptr);
        return cudaGetLastError();
    }
    void finish_rs_mxfp8(Direct w, BF16* local, cudaStream_t s) {
        rows(w.rows);
        detail::require(w.tx_mr == tx_mr() && (w.bands == 4 || w.bands == 8 || w.bands == 16) &&
                        !w.use_map && local != tx_mr(), "invalid RS mxfp8 view or output aliases TX");
        aligned(local);
        const u32 ss = mxfp8_rs_scale_stride(w.bands);
        const u32 stride = mxfp8_rs_stride(w.bands, w.loc_pad);
        // Wave 22: DSV41_V2_RS_FP8_PIPE selects the band pipeline:
        //   0 (default): one dsv41_v2_wait + one coalesced full-band reduce
        //                (no GPU spin-poll on host-mapped band_done).
        //   1: per-band rs_wait_band + coalesced reduce_rs_band_mxfp8 overlap.
        static const bool pipe = [] {
            const char* v = std::getenv("DSV41_V2_RS_FP8_PIPE");
            return v && v[0] == '1' && !v[1];
        }();
        if (pipe) {
            // Wave 27: 64 blocks x 256 (512 warps) beat 384 blocks on GB10
            // (24-48 MiB L2): 0.786 vs 0.933 ms/L at M=16384 bands=4 and
            // 0.495 vs ~0.6 ms/L at M=4096 bands=8 (same math, 0 diffs).
            for (u32 b = 0; b < u32(w.bands); ++b) {
                detail::rs_wait_band<<<1,32,0,s>>>(gpu.ctrl, b);
                detail::cu(cudaGetLastError());
                detail::reduce_rs_band_mxfp8<<<64,256,0,s>>>(gpu, local, stride, u32(w.bands),
                                                             b, w.loc_pad, ss);
                detail::cu(cudaGetLastError());
            }
            detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
            detail::cu(cudaGetLastError());
        } else {
            detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
            detail::cu(cudaGetLastError());
            detail::reduce_rs_mxfp8<<<64,256,0,s>>>(gpu, local, stride, u32(w.bands),
                                                    w.loc_pad, ss);
            detail::cu(cudaGetLastError());
        }
    }
    static bool scatter_pipe_fence_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("DSV41_W72_SCATTER_PIPE_FENCE");
            return v && v[0] == '1' && !v[1];
        }();
        return on;
    }
    void wait_tx_free(cudaStream_t s) {
        if (scatter_pipe_fence_enabled())
            detail::dsv41_v2_wait_owner_done<<<1,32,0,s>>>(gpu.ctrl);
        else
            detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
        detail::cu(cudaGetLastError());
    }
    cudaError_t post_rs_mhc_bf16(const Direct& w, const BF16* residual, const float* post,
                                 const float* comb, BF16* out_h, const float* pre,
                                 const BF16* norm, BF16* out_x, int count, cudaStream_t s,
                                 const BF16* shared, bool band_wait = true,
                                 Byte* act_fp8 = nullptr, Byte* act_scale = nullptr,
                                 Byte* act_lt_scale = nullptr, bool skip_write_x = false,
                                 bool* fp8_emitted = nullptr) {
        if (fp8_emitted) *fp8_emitted = false;
        if (count < 1 || count > w.loc_pad || w.rs_fp8 || w.use_map || w.tx_mr != tx_mr() ||
            (w.bands != 4 && w.bands != 8 && w.bands != 10))
            return cudaErrorInvalidValue;
        const u32 stride = u32(w.loc_pad) * H * 2u;
        const int l2mode = detail::w73_rs_mhc_l2opt_mode();
        const int fp8_min_cnt = (detail::w73_tail_opt_on() && detail::w73_pf_any_m_on()) ? 96 : 256;
        const bool fp8_cnt_ok = (count >= fp8_min_cnt) && ((count & 127) == 0 || detail::w73_pf_any_m_on());
        // Wave 73-r42: Single-pass L2-latched fused RS + mHC + RMSNorm + FP8 + LT (L2OPT=4|5).
        // Latching (seq, err) once into rs_meta_ eliminates 4,096x2 uncached ld.acquire.sys
        // host reads AND deletes the 83.9 MB/L out_next_x DRAM roundtrip + 10..18 band launches.
        if ((l2mode == 4 || l2mode == 5) && rs_meta_ != nullptr) {
            const bool emit_fp8 = norm && act_fp8 && act_scale && act_lt_scale && fp8_cnt_ok;
            const int launch_m = emit_fp8 ? ((count + 127) & ~127) : count;
            detail::dsv41_v2_wait_latch<<<1, 32, 0, s>>>(gpu.ctrl, rs_meta_);
            cudaError_t we = cudaGetLastError();
            if (we != cudaSuccess) return we;
            if (emit_fp8) {
                if (l2mode == 4) {
                    if (skip_write_x)
                        detail::rs_mhc::fused_rs_mhc_bf16_opt_kernel<true, false, true><<<launch_m, 640, 0, s>>>(
                            gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                            out_x, shared, act_fp8, act_scale, act_lt_scale);
                    else
                        detail::rs_mhc::fused_rs_mhc_bf16_opt_kernel<true, true, true><<<launch_m, 640, 0, s>>>(
                            gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                            out_x, shared, act_fp8, act_scale, act_lt_scale);
                } else {
                    if (skip_write_x)
                        detail::rs_mhc::fused_rs_mhc_bf16_opt_kernel<true, false, false><<<launch_m, 640, 0, s>>>(
                            gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                            out_x, shared, act_fp8, act_scale, act_lt_scale);
                    else
                        detail::rs_mhc::fused_rs_mhc_bf16_opt_kernel<true, true, false><<<launch_m, 640, 0, s>>>(
                            gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                            out_x, shared, act_fp8, act_scale, act_lt_scale);
                }
            } else {
                detail::rs_mhc::fused_rs_mhc_bf16_opt_kernel<false, true, false><<<launch_m, 640, 0, s>>>(
                    gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                    out_x, shared);
            }
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaSuccess && emit_fp8 && fp8_emitted) *fp8_emitted = true;
            return ke;
        }
        // Wave 72-r13 (Cut 2): 2-phase band-pipelined fused RS + mHC (default ON when
        // band_wait=true and rs_sumsq_ is ready; preserves full 8-band RoCE overlap with
        // contiguous C2C reads and deletes 84 MB/L ffn_out roundtrip).
        // L2OPT=6: 2-phase + rs_wait_band_latch (96b + evict_last).
        // L2OPT=7: Last-band fused RS+mHC+RMSNorm+FP8+LT (64b, zero evict_last, 100% 4-band RoCE overlap,
        //          zero Band-(N-1) out_next_x write/read, hidden TX wait, zero load_sys!).
        // L2OPT=8: Same as 7 with L2::evict_last on act_fp8/act_lt_scale.
        // L2OPT=9: Pure 2-phase L2OPT=3 + rs_wait_band_latch (64b, zero evict_last).
        if (band_wait && rs_sumsq_ != nullptr && rs_half_ != nullptr && count <= (max_m_ / 4)) {
            static const int rs_mhc_blocks = [] {
                const char* v = std::getenv("DSV41_W73_RS_MHC_BLOCKS");
                const int m = detail::w73_rs_mhc_l2opt_mode();
                int def_b = (m == 1 || m == 2 || m == 6) ? 96 : 64;
                int b = (v && *v) ? std::atoi(v) : def_b;
                return std::max(32, std::min(192, b));
            }();
            const bool latch_band = (l2mode >= 6) && (rs_meta_ != nullptr);
            const bool fuse_last = (l2mode == 7 || l2mode == 8) && latch_band && norm != nullptr;
            const u32 n_band_loops = fuse_last ? u32(w.bands - 1) : u32(w.bands);
            for (u32 b = 0; b < n_band_loops; ++b) {
                if (latch_band)
                    detail::rs_wait_band_latch<<<1, 32, 0, s>>>(gpu.ctrl, b, rs_meta_);
                else
                    detail::rs_wait_band<<<1, 32, 0, s>>>(gpu.ctrl, b);
                cudaError_t we = cudaGetLastError();
                if (we != cudaSuccess) return we;
                if (l2mode >= 2) {
                    detail::rs_mhc::fused_rs_mhc_band_bf16_kernel<2><<<rs_mhc_blocks, 256, 0, s>>>(
                        gpu, stride, u32(w.bands), b, count, residual, post, comb, out_h,
                        pre, out_x, shared, norm ? rs_sumsq_ : nullptr, norm ? rs_half_ : nullptr,
                        latch_band ? rs_meta_ : nullptr);
                } else if (l2mode == 1) {
                    detail::rs_mhc::fused_rs_mhc_band_bf16_kernel<1><<<rs_mhc_blocks, 256, 0, s>>>(
                        gpu, stride, u32(w.bands), b, count, residual, post, comb, out_h,
                        pre, out_x, shared, norm ? rs_sumsq_ : nullptr, norm ? rs_half_ : nullptr);
                } else {
                    detail::rs_mhc::fused_rs_mhc_band_bf16_kernel<0><<<rs_mhc_blocks, 256, 0, s>>>(
                        gpu, stride, u32(w.bands), b, count, residual, post, comb, out_h,
                        pre, out_x, shared, norm ? rs_sumsq_ : nullptr, norm ? rs_half_ : nullptr);
                }
                we = cudaGetLastError();
                if (we != cudaSuccess) return we;
            }
            if (fuse_last) {
                detail::rs_wait_band_latch<<<1, 32, 0, s>>>(gpu.ctrl, u32(w.bands - 1), rs_meta_);
                cudaError_t we = cudaGetLastError();
                if (we != cudaSuccess) return we;
                const bool emit_fp8 = act_fp8 && act_scale && act_lt_scale && fp8_cnt_ok;
                const int launch_m = emit_fp8 ? ((count + 127) & ~127) : count;
                if (emit_fp8) {
                    if (l2mode == 7) {
                        if (skip_write_x)
                            detail::rs_mhc::fused_rs_mhc_last_band_fp8_kernel<true, false, false><<<launch_m, 640, 0, s>>>(
                                gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                                out_x, shared, rs_sumsq_, rs_half_, act_fp8, act_scale, act_lt_scale);
                        else
                            detail::rs_mhc::fused_rs_mhc_last_band_fp8_kernel<true, true, false><<<launch_m, 640, 0, s>>>(
                                gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                                out_x, shared, rs_sumsq_, rs_half_, act_fp8, act_scale, act_lt_scale);
                    } else {
                        if (skip_write_x)
                            detail::rs_mhc::fused_rs_mhc_last_band_fp8_kernel<true, false, true><<<launch_m, 640, 0, s>>>(
                                gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                                out_x, shared, rs_sumsq_, rs_half_, act_fp8, act_scale, act_lt_scale);
                        else
                            detail::rs_mhc::fused_rs_mhc_last_band_fp8_kernel<true, true, true><<<launch_m, 640, 0, s>>>(
                                gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                                out_x, shared, rs_sumsq_, rs_half_, act_fp8, act_scale, act_lt_scale);
                    }
                } else {
                    detail::rs_mhc::fused_rs_mhc_last_band_fp8_kernel<false, true, false><<<launch_m, 640, 0, s>>>(
                        gpu, stride, u32(w.bands), count, rs_meta_, residual, post, comb, out_h, pre, norm,
                        out_x, shared, rs_sumsq_, rs_half_);
                }
                we = cudaGetLastError();
                if (we != cudaSuccess) return we;
                detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
                we = cudaGetLastError();
                if (we == cudaSuccess && emit_fp8 && fp8_emitted) *fp8_emitted = true;
                return we;
            }
            detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
            cudaError_t we = cudaGetLastError();
            if (we != cudaSuccess) return we;
            if (norm) {
                if (act_fp8 && act_scale && act_lt_scale && fp8_cnt_ok) {
                    const int launch_m = (count + 127) & ~127;
                    if (skip_write_x) {
                        if (l2mode == 3 || l2mode == 9)
                            detail::rs_mhc::k_rms_scale_inplace_fp8<false, 3><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                        else if (l2mode == 2 || l2mode == 6)
                            detail::rs_mhc::k_rms_scale_inplace_fp8<false, 2><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                        else if (l2mode == 1)
                            detail::rs_mhc::k_rms_scale_inplace_fp8<false, 1><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                        else
                            detail::rs_mhc::k_rms_scale_inplace_fp8<false, 0><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                    } else {
                        if (l2mode == 3 || l2mode == 9)
                            detail::rs_mhc::k_rms_scale_inplace_fp8<true, 3><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                        else if (l2mode == 2 || l2mode == 6)
                            detail::rs_mhc::k_rms_scale_inplace_fp8<true, 2><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                        else if (l2mode == 1)
                            detail::rs_mhc::k_rms_scale_inplace_fp8<true, 1><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                        else
                            detail::rs_mhc::k_rms_scale_inplace_fp8<true, 0><<<launch_m, 640, 0, s>>>(
                                out_x, rs_sumsq_, norm, act_fp8, act_scale, act_lt_scale, count);
                    }
                    cudaError_t ke = cudaGetLastError();
                    if (ke == cudaSuccess && fp8_emitted) *fp8_emitted = true;
                    return ke;
                } else {
                    detail::rs_mhc::k_rms_scale_inplace<<<count, 640, 0, s>>>(out_x, rs_sumsq_, norm);
                }
                return cudaGetLastError();
            }
            return cudaSuccess;
        }
        if (!band_wait) {
            detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
            cudaError_t we = cudaGetLastError();
            if (we != cudaSuccess) return we;
            if (norm && act_fp8 && act_scale && act_lt_scale && count >= 256 && (count & 127) == 0) {
                if (skip_write_x)
                    detail::rs_mhc::fused_rs_mhc_bf16_kernel<false, true, false><<<count,640,0,s>>>(
                        gpu, stride, u32(w.bands), residual, post, comb, out_h, pre, norm, out_x, shared,
                        act_fp8, act_scale, act_lt_scale);
                else
                    detail::rs_mhc::fused_rs_mhc_bf16_kernel<false, true, true><<<count,640,0,s>>>(
                        gpu, stride, u32(w.bands), residual, post, comb, out_h, pre, norm, out_x, shared,
                        act_fp8, act_scale, act_lt_scale);
                cudaError_t ke = cudaGetLastError();
                if (ke == cudaSuccess && fp8_emitted) *fp8_emitted = true;
                return ke;
            }
            detail::rs_mhc::fused_rs_mhc_bf16_kernel<false, false, true><<<count,640,0,s>>>(
                gpu, stride, u32(w.bands), residual, post, comb, out_h, pre, norm, out_x, shared);
        } else {
            detail::rs_mhc::fused_rs_mhc_bf16_kernel<true, false, true><<<count,640,0,s>>>(
                gpu, stride, u32(w.bands), residual, post, comb, out_h, pre, norm, out_x, shared);
        }
        return cudaGetLastError();
    }
    void finish_rs(Direct w, BF16* local, cudaStream_t s) {
        if (w.rs_fp8) { finish_rs_mxfp8(w, local, s); return; }
        rows(w.rows);
        detail::require(w.tx_mr == tx_mr() && (w.bands == 4 || w.bands == 8 || w.bands == 10 || w.bands == 16) &&
                        local != tx_mr(), "invalid RS view or output aliases TX");
        aligned(local);
        u32 stride = u32(w.loc_pad) * H * 2;
        // Optional Wave 21 BF16 per-band pipeline (off by default; output is
        // bit-identical to reduce_rs when enabled).
        static const bool pipe = [] {
            const char* v = std::getenv("DSV41_V2_RS_PIPE");
            return v && v[0] == '1' && !v[1];
        }();
        static const int rs_blocks = [] {
            const char* v = std::getenv("DSV41_W72_RS_BF16_BLOCKS");
            int b = (v && v[0]) ? std::atoi(v) : 64;
            return std::max(32, std::min(384, b));
        }();
        if (pipe && !w.use_map && w.bands > 1) {
            for (u32 b = 0; b < u32(w.bands); ++b) {
                detail::rs_wait_band<<<1,32,0,s>>>(gpu.ctrl, b);
                detail::cu(cudaGetLastError());
                detail::reduce_rs_band<<<rs_blocks,256,0,s>>>(gpu, (uint4*)local, stride,
                                                        u32(w.bands), b);
                detail::cu(cudaGetLastError());
            }
            detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
            detail::cu(cudaGetLastError());
            return;
        }
        detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
        if (w.use_map)
            detail::reduce_rs_map<<<rs_blocks,256,0,s>>>(gpu, (uint4*)local, stride, w.bands,
                                                   w.rows_actual, w.map);
        else
            detail::reduce_rs<<<rs_blocks,256,0,s>>>(gpu, (uint4*)local, stride, w.bands);
        detail::cu(cudaGetLastError());
    }
    // Engram BF16 reduce-scatter: sum [m, dim] across four ranks and keep
    // rows owned by this rank (global row % 4 == rank). Rows are batched so
    // the four cyclic TX/RX shards stay inside the existing mapped Bank.
    void reduce_scatter_engram(const BF16* local, BF16* out, int m, int dim, cudaStream_t s) {
        aligned(local);
        aligned(out);
        detail::require(m > 0 && m <= max_m_, "engram M");
        detail::require(dim > 0 && dim <= 16384 && ((size_t(dim) * sizeof(BF16)) % 16 == 0),
                        "engram dim");
        const u32 row_bytes = u32(size_t(dim) * sizeof(BF16));
        static const bool loopback_barrier = [] {
            const char* v = std::getenv("DSV41_V2_RING_LOOPBACK");
            return v && v[0] == '1' && !v[1];
        }();
        if (rank_map_.balanced) {
            int cap_rows = int(bank_bytes_ / (size_t(row_bytes)));
            cap_rows &= ~3;
            detail::require(cap_rows >= 4, "engram row exceeds mapped arena");
            if (cap_rows > 8192) cap_rows = 8192;
            for (int first = 0; first < m; ) {
                const int rows = std::min(cap_rows, m - first);
                const int depth = (rows + 3) / 4;
                const u32 stride = u32(size_t(depth) * row_bytes);
                detail::require(size_t(stride) * 4 <= bank_bytes_, "engram scatter stride");
                detail::arm<<<1, 32, 0, s>>>(gpu.ctrl, stride, 1, 0);
                detail::cu(cudaGetLastError());
                const int chunks = int(size_t(stride) * 4 / 16);
                detail::engram_pack<<<std::min(384, (chunks + 255) / 256), 256, 0, s>>>(
                    local, gpu.tx, first, rows, stride, row_bytes);
                detail::cu(cudaGetLastError());
                detail::engram_ready<<<1, 32, 0, s>>>(gpu.ctrl);
                detail::cu(cudaGetLastError());
                if (loopback_barrier) barrier();
                detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
                detail::cu(cudaGetLastError());
                const int valid = (rows + 3 - gpu.rank) / 4;
                if (valid > 0) {
                    const u32 out_chunks = u32(size_t(valid) * row_bytes / 16);
                    auto* dst = reinterpret_cast<uint4*>(
                        reinterpret_cast<Byte*>(out) + size_t(first / 4) * row_bytes);
                    detail::engram_sum<<<std::min(384, int((out_chunks + 255) / 256)), 256, 0, s>>>(
                        gpu, dst, stride, out_chunks);
                    detail::cu(cudaGetLastError());
                }
                first += rows;
            }
            return;
        }
        const int maxw = int(rank_map_.max_w);
        int periods = int(bank_bytes_ / (size_t(4) * size_t(maxw) * row_bytes));
        while (periods > 1) {
            const int lp = (periods * maxw + 3) & ~3;
            if (size_t(4) * size_t(lp) * row_bytes <= bank_bytes_) break;
            --periods;
        }
        detail::require(periods >= 1, "engram asymmetric scatter exceeds mapped arena");
        const int batch_cap = periods * 128;
        for (int first = 0; first < m; ) {
            const int rows = std::min(batch_cap, m - first);
            const int loc_pad = aldrise_dsv41::v2_rank_map_loc_pad(rank_map_, rows);
            const u32 stride = u32(size_t(loc_pad) * row_bytes);
            detail::require(size_t(stride) * 4 <= bank_bytes_, "engram asymmetric scatter stride");
            detail::arm<<<1, 32, 0, s>>>(gpu.ctrl, stride, 1, 0);
            detail::cu(cudaGetLastError());
            const int chunks = int(size_t(stride) * 4 / 16);
            detail::engram_pack_map<<<std::min(384, (chunks + 255) / 256), 256, 0, s>>>(
                local, gpu.tx, first, rows, stride, row_bytes, rank_map_);
            detail::cu(cudaGetLastError());
            detail::engram_ready<<<1, 32, 0, s>>>(gpu.ctrl);
            detail::cu(cudaGetLastError());
            if (loopback_barrier) barrier();
            detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
            detail::cu(cudaGetLastError());
            const int valid = rank_map_.local_rows(gpu.rank, rows);
            if (valid > 0) {
                const u32 out_chunks = u32(size_t(valid) * row_bytes / 16);
                const size_t local_off = size_t(rank_map_.local_rows(gpu.rank, first));
                auto* dst = reinterpret_cast<uint4*>(
                    reinterpret_cast<Byte*>(out) + local_off * row_bytes);
                detail::engram_sum<<<std::min(384, int((out_chunks + 255) / 256)), 256, 0, s>>>(
                    gpu, dst, stride, out_chunks);
                detail::cu(cudaGetLastError());
            }
            first += rows;
        }
    }
    static void gather_width(int width) {
        detail::require(width >= 16 && width <= 65536 && (width % 16) == 0,
                        "gather width must be a multiple of 16");
    }
    static Op gather_op(int width) {
        return width == KV ? GatherKV : (width == FP8Route ? GatherFP8 : Gather);
    }
    // Packed rows: exact-width cyclic AllGather (width = 1024, 2048, 4096 or
    // 5328 bytes/row). Non-blocking split:
    //   kick_allgather copies local into TX and publishes seq in a 1-warp
    //   kernel that exits immediately; the CPU poller transfers in the
    //   background while the GPU runs compute; finish_allgather waits done
    //   and scatters RX into full.
    struct AgHandle {
        u32 seq = 0;
        int m = 0;
        int width = 0;
        Op op = Gather;
        u32 bands = 1;
        int loc_pad = 0;
        int rows_pad = 0;
        int rows_actual = 0;
        aldrise_dsv41::V2RankMap map{};
        int use_map = 0;
    };
    AgHandle kick_allgather(const void* local, int m, int width, cudaStream_t s) {
        rows(m);
        aligned(local);
        gather_width(width);
        u32 stride = u32(m/4) * u32(width);
        if (local != gpu.tx)
            detail::cu(cudaMemcpyAsync(gpu.tx, local, stride, cudaMemcpyDefault, s));
        const Op op = gather_op(width);
        const u32 bands = (stride >= 1048576u && (stride % 64u) == 0u) ? 4u : 1u;
        detail::dsv41_v2_kick<<<1,32,0,s>>>(gpu.ctrl, op, stride, bands, u32(width), 0u);
        detail::cu(cudaGetLastError());
        flush_kick(s);
        AgHandle h{};
        h.m = m; h.width = width; h.op = op; h.bands = bands;
        h.loc_pad = m / 4; h.rows_pad = m; h.rows_actual = m; h.use_map = 0;
        return h;
    }
    // Wave 73: Arm a B-band streaming AllGather into tx_mr() before producing band 0.
    // Call publish_gather_band(h, b, s) as each band finishes writing tx_mr(), then
    // finish_allgather_banded(h, full, s, ...) to overlap gather with final bands.
    AgHandle arm_gather_banded(int m, int width, u32 bands, cudaStream_t s) {
        rows(m);
        gather_width(width);
        detail::require(bands >= 2u && bands <= 16u && (m % (4 * int(bands))) == 0,
                        "invalid banded gather geometry");
        const u32 stride = u32(m / 4) * u32(width);
        detail::require((stride % (bands * 64u)) == 0u && size_t(4) * size_t(stride) <= bank_bytes_,
                        "banded gather stride alignment");
        const Op op = gather_op(width);
        detail::arm_gather_banded<<<1, 32, 0, s>>>(gpu.ctrl, op, stride, bands, u32(width));
        detail::cu(cudaGetLastError());
        flush_kick(s);
        AgHandle h{};
        h.m = m; h.width = width; h.op = op; h.bands = bands;
        h.loc_pad = m / 4; h.rows_pad = m; h.rows_actual = m; h.use_map = 0;
        return h;
    }
    void publish_gather_band(const AgHandle& h, u32 band, cudaStream_t s) {
        detail::require(band < h.bands, "gather band out of range");
        detail::dsv41_v2_publish_gather_band<<<1, 32, 0, s>>>(gpu.ctrl, band);
        detail::cu(cudaGetLastError());
        flush_kick(s);
    }
    AgHandle kick_allgather_map(const void* local, int rows_actual, int rows_pad,
                                int loc_pad_rows, int width, cudaStream_t s,
                                const aldrise_dsv41::V2RankMap& map) {
        rows(rows_pad);
        aligned(local);
        gather_width(width);
        detail::require(rows_actual > 0 && rows_actual <= rows_pad && loc_pad_rows > 0 &&
                        size_t(4) * size_t(loc_pad_rows) * size_t(width) <= bank_bytes_,
                        "invalid mapped allgather view");
        const u32 stride = u32(loc_pad_rows) * u32(width);
        if (local != gpu.tx)
            detail::cu(cudaMemcpyAsync(gpu.tx, local, stride, cudaMemcpyDefault, s));
        const Op op = gather_op(width);
        const u32 bands = (stride >= 1048576u && (stride % 64u) == 0u) ? 4u : 1u;
        detail::dsv41_v2_kick<<<1,32,0,s>>>(gpu.ctrl, op, stride, bands, u32(width), 0u);
        detail::cu(cudaGetLastError());
        AgHandle h{};
        h.m = rows_pad; h.width = width; h.op = op; h.bands = bands;
        h.loc_pad = loc_pad_rows; h.rows_pad = rows_pad; h.rows_actual = rows_actual;
        h.map = map; h.use_map = 1;
        return h;
    }
    // Wave 23: wait for the AllGather to complete, but skip the dense gather
    // copy. Consumers may read the rank-major RX bank directly on UMA.
    void finish_allgather_rx(AgHandle h, cudaStream_t s) {
        rows(h.m);
        gather_width(h.width);
        detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
        detail::cu(cudaGetLastError());
    }
    bool finish_allgather(AgHandle h, void* full, cudaStream_t s,
                          uint8_t* routes_out = nullptr, int32_t* counts = nullptr,
                          int valid_rows = 0, int row_base = 0) {
        rows(h.m);
        aligned(full);
        gather_width(h.width);
        detail::require(full != tx_mr(), "gather output aliases TX");
        u32 stride = u32(h.loc_pad) * u32(h.width);
        const bool fused = (!h.use_map && routes_out != nullptr && counts != nullptr && h.width == 5328);
        detail::dsv41_v2_wait<<<1,32,0,s>>>(gpu.ctrl);
        if (h.use_map)
            detail::gather_map<<<384,128,0,s>>>(gpu, (uint4*)full, u32(h.width), stride,
                                                h.rows_actual, h.rows_pad, h.map);
        else
            detail::gather<<<384,128,0,s>>>(gpu, (uint4*)full, u32(h.width), stride,
                                            fused ? routes_out : nullptr,
                                            fused ? counts : nullptr,
                                            fused ? valid_rows : 0, row_base);
        detail::cu(cudaGetLastError());
        return fused;
    }
    // Wave 73: Band-range scatter for early Half-0 gather overlap behind compute-bound wo_b Half 1.
    // Caller must ensure [b_begin, b_end) is disjoint from concurrent bands on other streams and
    // invoke wait_final=true once on the completing stream before reusing TX or reading counts.
    bool gather_allgather_bands_range(AgHandle h, void* full, cudaStream_t s,
                                      u32 b_begin, u32 b_end,
                                      uint8_t* routes_out = nullptr, int32_t* counts = nullptr,
                                      int valid_rows = 0, int row_base = 0,
                                      bool skip_self = false, bool wait_final = false,
                                      int nblocks = 96) {
        rows(h.m);
        aligned(full);
        gather_width(h.width);
        detail::require(full != tx_mr(), "gather output aliases TX");
        detail::require(!h.use_map && h.bands > 1 && b_begin <= b_end && b_end <= h.bands &&
                        (h.m % (4 * int(h.bands))) == 0,
                        "invalid gather_allgather_bands_range geometry");
        const u32 stride = u32(h.loc_pad) * u32(h.width);
        detail::require((stride / u32(h.width)) % h.bands == 0, "invalid gather band stride");
        const bool fused = (routes_out != nullptr && counts != nullptr && h.width == 5328);
        const int blocks = std::max(16, std::min(192, nblocks));
        const bool use_fast = skip_self && h.width == 5328 && detail::w73_fast_gather_on();
        for (u32 b = b_begin; b < b_end; ++b) {
            detail::dsv41_v2_wait_band<<<1, 32, 0, s>>>(gpu.ctrl, b);
            if (use_fast) {
                detail::gather_band_nowait_fast<<<blocks, 192, 0, s>>>(
                    gpu, (uint4*)full, u32(h.width), stride, b, h.bands,
                    fused ? routes_out : nullptr, fused ? counts : nullptr,
                    fused ? valid_rows : 0, row_base);
            } else {
                detail::gather_band_nowait<<<blocks, 256, 0, s>>>(
                    gpu, (uint4*)full, u32(h.width), stride, b, h.bands,
                    fused ? routes_out : nullptr, fused ? counts : nullptr,
                    fused ? valid_rows : 0, row_base, skip_self);
            }
        }
        if (wait_final) {
            detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
        }
        detail::cu(cudaGetLastError());
        return fused;
    }
    // Wave 13-A + Wave 72-r10: 1-warp wait + non-spinning per-band scatter overlap
    // (0 SM contention with concurrent shared_stream / mhc_stream kernels), with
    // optional fused Route48 compaction + expert counting for 5328 B rows.
    bool finish_allgather_banded(AgHandle h, void* full, cudaStream_t s,
                                 uint8_t* routes_out = nullptr, int32_t* counts = nullptr,
                                 int valid_rows = 0, int row_base = 0,
                                 bool skip_self = false) {
        rows(h.m);
        aligned(full);
        gather_width(h.width);
        detail::require(full != tx_mr(), "gather output aliases TX");
        const u32 stride = u32(h.loc_pad) * u32(h.width);
        const bool fused = (!h.use_map && routes_out != nullptr && counts != nullptr && h.width == 5328);
        if (!h.use_map && h.bands > 1 && (h.m % (4 * int(h.bands))) == 0 &&
            (stride / u32(h.width)) % h.bands == 0) {
            const bool use_fast = skip_self && h.width == 5328 && detail::w73_fast_gather_on();
            for (u32 b = 0; b < h.bands; ++b) {
                detail::dsv41_v2_wait_band<<<1, 32, 0, s>>>(gpu.ctrl, b);
                if (use_fast) {
                    detail::gather_band_nowait_fast<<<96, 192, 0, s>>>(
                        gpu, (uint4*)full, u32(h.width), stride, b, h.bands,
                        fused ? routes_out : nullptr, fused ? counts : nullptr,
                        fused ? valid_rows : 0, row_base);
                } else {
                    detail::gather_band_nowait<<<96, 256, 0, s>>>(
                        gpu, (uint4*)full, u32(h.width), stride, b, h.bands,
                        fused ? routes_out : nullptr, fused ? counts : nullptr,
                        fused ? valid_rows : 0, row_base, skip_self);
                }
            }
            detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
            detail::cu(cudaGetLastError());
            return fused;
        }
        // Fallback: single wait + full scatter (still fuses routes_out + counts if provided).
        detail::dsv41_v2_wait<<<1, 32, 0, s>>>(gpu.ctrl);
        if (h.use_map)
            detail::gather_map<<<384, 128, 0, s>>>(gpu, (uint4*)full, u32(h.width), stride,
                                                   h.rows_actual, h.rows_pad, h.map);
        else
            detail::gather<<<384, 128, 0, s>>>(gpu, (uint4*)full, u32(h.width), stride,
                                               fused ? routes_out : nullptr,
                                               fused ? counts : nullptr,
                                               fused ? valid_rows : 0, row_base);
        detail::cu(cudaGetLastError());
        return fused;
    }
    void allgather_banded(const void* local, void* full, int m, int width, cudaStream_t s) {
        AgHandle h = kick_allgather(local, m, width, s);
        (void)finish_allgather_banded(h, full, s);
    }
    bool allgather_banded_route(const void* local, void* full, int m, int width,
                                uint8_t* routes_out, int32_t* counts, int valid_rows,
                                cudaStream_t s) {
        AgHandle h = kick_allgather(local, m, width, s);
        return finish_allgather_banded(h, full, s, routes_out, counts, valid_rows);
    }
    void allgather(const void* local, void* full, int m, int width, cudaStream_t s) {
        AgHandle h = kick_allgather(local, m, width, s);
        finish_allgather(h, full, s);
    }
    void allgather_map(const void* local, void* full, int rows_actual, int rows_pad,
                       int loc_pad_rows, int width, cudaStream_t s,
                       const aldrise_dsv41::V2RankMap& map) {
        AgHandle h = kick_allgather_map(local, rows_actual, rows_pad, loc_pad_rows, width, s, map);
        finish_allgather(h, full, s);
    }
    void allreduce(const BF16* local, BF16* out, int m, cudaStream_t s) {
        aligned(local);
        aligned(out);
        detail::require(m > 0 && m <= 128, "decode M");
        // Wave 73-r45 (Fix 1A): honor DSV41_W73_AR_1CTA_MAX_M (>11) on non-fused
        // decode allreduce (default 8 -> 11, 100% invariant when off; 0-BIT exact).
        if (m <= std::max(11, detail::w73_ar_1cta_max_m()) && detail::w55_ar_b1()) {
            if (detail::w57_pipe_fence())
                detail::small<0,false,true,true,true><<<1,m == 1 ? 640 : 1024,0,s>>>(gpu, local, out, m);
            else
                detail::small<0,false,true,true,false><<<1,m == 1 ? 640 : 1024,0,s>>>(gpu, local, out, m);
            detail::cu(cudaGetLastError());
            return;
        }
        static const int split_min = [] {
            const char* v = std::getenv("DSV41_V2_ALLRED_SPLIT_MIN");
            return (v && *v) ? std::atoi(v) : 16;
        }();
        static const int nblocks = [] {
            const char* v = std::getenv("DSV41_V2_ALLRED_BLOCKS");
            int b = (v && *v) ? std::atoi(v) : 16;
            return b < 1 ? 16 : (b > 64 ? 64 : b);
        }();
        static const bool quiet = [] {
            const char* v = std::getenv("DSV41_W48_AR_QUIET");
            return v && v[0] == '1' && !v[1];
        }();
        // The extra proxy round trip loses at 12 rows on GB10. Keep
        // the direct, two-rail split kernel below the measured crossover.
        const bool w52 = m >= 12 && m <= 64 && detail::w52_ar_ring();
        if (w52 && m >= detail::w73_owner_min_m()) return owner_allreduce<false>(local, out, m, s);
        if ((w52 || detail::w51_ar_fast()) && m <= detail::w72_fast_decode_max_m() && gpu.dflag) {
            static const bool fixed_grid = [] {
                const char* v = std::getenv("DSV41_V2_ALLRED_BLOCKS");
                return v && *v;
            }();
            static const bool fixed_min = [] {
                const char* v = std::getenv("DSV41_V2_ALLRED_SPLIT_MIN");
                return v && *v;
            }();
            if (w52 || m >= (fixed_min ? split_min : 12)) {
                const int blocks = fixed_grid ? nblocks : std::min(48, (m * (H / 8) + 255) / 256);
                // Wave 73-r45 (Fix 1B): wire DSV41_W73_AR_KICK_FENCE >= 1 into multi-CTA
                // decode allreduce (eliminates 7,680-10,240 per-thread __threadfence_system()
                // barriers per collective -> 1 fence in wait_sum block 0 + B1DecodeWidth/PipeFence).
                const int kf_mode = detail::w73_ar_kick_fence_mode();
                if (kf_mode > 0) {
                    const int cap = (kf_mode == 1) ? 48 : ((kf_mode == 2) ? 16 : ((kf_mode == 3) ? 8 : 4));
                    const int fb = fixed_grid ? blocks : std::min(cap, blocks);
                    detail::small_decode_copy<true,true,false,false,false,true><<<fb,256,0,s>>>(gpu, local, out, u32(m));
                    detail::cu(cudaGetLastError());
                    const bool b1 = (m <= detail::w73_b1_ar_max_m() && detail::w55_ar_b1());
                    const bool pipe = detail::w57_pipe_fence();
                    if (b1 && pipe)
                        detail::small_decode_wait_sum<true,true,true,true,true><<<blocks,256,0,s>>>(gpu, local, out, u32(m));
                    else if (b1)
                        detail::small_decode_wait_sum<true,true,true,true,false><<<blocks,256,0,s>>>(gpu, local, out, u32(m));
                    else
                        detail::small_decode_wait_sum<true,true,true,false,false><<<blocks,256,0,s>>>(gpu, local, out, u32(m));
                    detail::cu(cudaGetLastError());
                    return;
                }
                detail::small_decode_copy<true,true><<<blocks,256,0,s>>>(gpu, local, out, u32(m));
                detail::cu(cudaGetLastError());
                detail::small_decode_wait_sum<true,true><<<blocks,256,0,s>>>(gpu, local, out, u32(m));
                detail::cu(cudaGetLastError());
                return;
            }
        }
        if (detail::w51_ar_fast() && m <= 32 && m < split_min) {
            detail::small<0,false,true><<<1,m == 1 ? 640 : 1024,0,s>>>(gpu, local, out, m);
            detail::cu(cudaGetLastError());
            return;
        }
        if (m >= split_min && quiet && gpu.dflag) {
            detail::small_decode_copy<true><<<nblocks,256,0,s>>>(gpu, local, out, u32(m));
            detail::cu(cudaGetLastError());
            detail::small_decode_wait_sum<true><<<nblocks,256,0,s>>>(gpu, local, out, u32(m));
            detail::cu(cudaGetLastError());
            return;
        }
        if (m >= split_min) {
            // Wave 43B multi-SM split (bit-identical sum8 order).
            detail::small_decode_copy<<<nblocks,256,0,s>>>(gpu, local, out, u32(m));
            detail::cu(cudaGetLastError());
            detail::small_decode_wait_sum<<<nblocks,256,0,s>>>(gpu, local, out, u32(m));
            detail::cu(cudaGetLastError());
            return;
        }
        detail::small<0><<<1,1024,0,s>>>(gpu, local, out, m);
        detail::cu(cudaGetLastError());
    }
    // Wave 65-A: Non-blocking stage + RDMA kick for decode AllReduce so
    // cudaStreamWaitEvent(stream, ev_mhc_join) overlaps mhc_stream with RDMA.
    // Returns true when W52 Owner-AG path was kicked (M=16..64 + W52_AR_RING=1).
    bool allreduce_stage_kick(const BF16* local, int m, cudaStream_t s) {
        aligned(local);
        detail::require(m > 0 && m <= 64 && gpu.dflag, "fused decode AR stage M/dflag");
        const u32 n = u32(m) * H * 2u;
        const bool use_owner = (m >= detail::w73_owner_min_m() && m <= 64 && detail::w52_ar_ring());
        const bool fast_owner  = detail::w73_owner_fast_owner() && dtx_cnt_ != nullptr;
        const bool fast_decode = detail::w73_owner_fast_decode() && dtx_cnt_ != nullptr;
        if (use_owner) {
            const int blocks = std::min(48, (m * (H / 8) * 3 / 4 + 255) / 256);
            const int reducers = std::min(48, (m * (H / 32) + 255) / 256);
            if (fast_owner) {
                detail::small_decode_copy<true, true, true, true><<<blocks, 256, 0, s>>>(
                    gpu, local, nullptr, u32(m), dtx_cnt_, 2u, false);
                detail::cu(cudaGetLastError());
                detail::decode_owner<true, false, false, true><<<reducers, 256, 0, s>>>(
                    gpu, (const uint4*)local, nullptr, n, dtx_cnt_);
                detail::cu(cudaGetLastError());
                return true;
            }
            const int kf_mode = detail::w73_ar_kick_fence_mode();
            if (kf_mode > 0) {
                const int cap = (kf_mode == 1) ? 48 : ((kf_mode == 2) ? 16 : ((kf_mode == 3) ? 8 : 4));
                const int fb = std::min(cap, blocks);
                const int fr = std::min(cap, reducers);
                detail::small_decode_copy<true, true, true, false, false, true><<<fb, 256, 0, s>>>(
                    gpu, local, nullptr, u32(m));
                detail::cu(cudaGetLastError());
                detail::decode_owner<true, false, false, false, false, true><<<fr, 256, 0, s>>>(
                    gpu, (const uint4*)local, nullptr, n);
                detail::cu(cudaGetLastError());
                detail::dsv41_v2_kick_owner_ag<true><<<1, 32, 0, s>>>(gpu.ctrl, gpu.dflag);
                detail::cu(cudaGetLastError());
                return true;
            }
            if (detail::w73_ar_fence1()) {
                const int fb = std::min(16, blocks);
                const int fr = std::min(16, reducers);
                detail::small_decode_copy<true, true, true, false, true><<<fb, 256, 0, s>>>(gpu, local, nullptr, u32(m));
                detail::cu(cudaGetLastError());
                detail::decode_owner<true, false, false, false, true><<<fr, 256, 0, s>>>(gpu, (const uint4*)local, nullptr, n);
                detail::cu(cudaGetLastError());
            } else {
                detail::small_decode_copy<true, true, true><<<blocks, 256, 0, s>>>(gpu, local, nullptr, u32(m));
                detail::cu(cudaGetLastError());
                detail::decode_owner<true, false><<<reducers, 256, 0, s>>>(gpu, (const uint4*)local, nullptr, n);
                detail::cu(cudaGetLastError());
            }
            detail::dsv41_v2_kick_owner_ag<false><<<1, 32, 0, s>>>(gpu.ctrl, gpu.dflag);
            detail::cu(cudaGetLastError());
            return true;
        }
        const bool b1 = (m <= detail::w73_b1_ar_max_m() && detail::w55_ar_b1());
        const bool pipe = detail::w57_pipe_fence();
        if (m <= detail::w73_ar_1cta_max_m()) {
            const int threads = (m == 1) ? 640 : 1024;
            detail::small_decode_copy_and_kick<<<1, threads, 0, s>>>(
                gpu, local, u32(m), b1 ? detail::B1DecodeWidth : 0u, b1 && !pipe);
            detail::cu(cudaGetLastError());
            return false;
        }
        // Wave 70-S / Wave 73-r19/r21: multi-SM TX copy for M>=2; with W73_OWNER_FAST=1|2,
        // last CTA rings Decode doorbell directly (eliminates dsv41_v2_kick_decode launch).
        const int blocks = std::min(48, (m * (H / 8) + 255) / 256);
        if (fast_decode) {
            detail::small_decode_copy<true, true, false, true><<<blocks, 256, 0, s>>>(
                gpu, local, nullptr, u32(m), dtx_cnt_, b1 ? detail::B1DecodeWidth : 0u, b1 && !pipe);
            detail::cu(cudaGetLastError());
            return false;
        }
        const int kf_mode = detail::w73_ar_kick_fence_mode();
        if (kf_mode > 0) {
            const int cap = (kf_mode == 1) ? 48 : ((kf_mode == 2) ? 16 : ((kf_mode == 3) ? 8 : 4));
            const int fb = std::min(cap, blocks);
            detail::small_decode_copy<true, true, false, false, false, true><<<fb, 256, 0, s>>>(
                gpu, local, nullptr, u32(m));
        } else if (detail::w73_ar_fence1()) {
            const int fb = std::min(16, blocks);
            detail::small_decode_copy<true, true, false, false, true><<<fb, 256, 0, s>>>(gpu, local, nullptr, u32(m));
        } else {
            detail::small_decode_copy<true, true><<<blocks, 256, 0, s>>>(gpu, local, nullptr, u32(m));
        }
        detail::cu(cudaGetLastError());
        detail::dsv41_v2_kick_decode<<<1, 32, 0, s>>>(
            gpu.ctrl, n, b1 ? detail::B1DecodeWidth : 0u, b1 && !pipe);
        detail::cu(cudaGetLastError());
        return false;
    }
    // Wave 65-A + Wave 70-S SplitC=4/5: Fused RDMA-wait + 4-rank canonical BF16 sum
    // (or Owner-AG read) + mHC-Post + Next-Collapse + RMSNorm (+ optional DSpark tap
    // L37-39 + optional FP8 quant) in ONE kernel launch without bouncing attn/ffn_allred
    // through DRAM. 0-ULP bit-exact to separate allreduce + mhc_post_and_next_collapse.
    cudaError_t allreduce_wait_mhc_post_collapse(
            const BF16* local, const BF16* residual, const float* post,
            const float* comb, BF16* out_h, const float* next_pre_mix,
            const BF16* next_rms_weight, BF16* out_next_x,
            BF16* opt_tap_15360, int opt_tap_slot, int m, cudaStream_t s,
            uint8_t* out_fp8 = nullptr, uint8_t* out_scale = nullptr,
            bool owner_ag = false, bool redasync_banded = false) {
        if (m <= 0 || m > 64) return cudaErrorInvalidValue;
        const bool b1 = (!owner_ag && !redasync_banded && m <= detail::w73_b1_ar_max_m() && detail::w55_ar_b1());
        const bool pipe = detail::w57_pipe_fence();
        const bool wait_send_fence = (b1 && !pipe);
        fused_ar_mhc::RingWaitDesc desc{};
        desc.ctrl_seq = &gpu.ctrl->seq;
        desc.ctrl_completion = (b1 && !pipe) ? &gpu.ctrl->decode_received : &gpu.ctrl->done;
        desc.ctrl_done = &gpu.ctrl->done;
        desc.ctrl_error = &gpu.ctrl->error;
        desc.ctrl_band_done = gpu.ctrl->band_done;
        desc.tx_base = gpu.tx;
        desc.tx_s0 = gpu.tx_s0;
        desc.tx_s1 = gpu.tx_s1;
        desc.bank_bytes = gpu.bank;
        desc.dflag = gpu.dflag;
        desc.rank = gpu.rank;

        const bool do_collapse = (out_next_x != nullptr && next_pre_mix != nullptr);
        const bool has_tap = (opt_tap_15360 != nullptr && opt_tap_slot >= 0);
        const bool has_fp8 = (out_fp8 != nullptr && out_scale != nullptr);

        if (redasync_banded) {
            // Wave 73-r30: For M>=25 (C=8 M=36,40,48), use zero-spinlock 1-CTA/row
            // 640-thread warp-local 4-band fused kernel (fills 36..48 SMs directly,
            // zero cross-CTA arr_cnt/dep_cnt atomics; Bands 0..2 overlap Band 3 RoCE!).
            const bool use_1cta_banded = (m >= 25) ||
                !(mhc_split_.sq_buf && mhc_split_.arr_cnt && mhc_split_.dep_cnt &&
                  detail::w65_fused_ar_mhc_split() && (m * 4) <= max_split4_ctas_);
            if (use_1cta_banded) {
                #define LAUNCH_RING_BANDED_1CTA(DC, HT, QM) \
                    fused_ar_mhc::fused_ring_wait_ar_mhc_rmsnorm_kernel<640, DC, HT, QM, false, false, true> \
                        <<<m, 640, 0, s>>>( \
                            desc, local, residual, post, comb, out_h, next_pre_mix, next_rms_weight, \
                            out_next_x, opt_tap_15360, opt_tap_slot, m, out_fp8, out_scale)
                if (!do_collapse) LAUNCH_RING_BANDED_1CTA(false, false, 0);
                else if (has_tap) {
                    if (has_fp8)  LAUNCH_RING_BANDED_1CTA(true,  true,  1);
                    else          LAUNCH_RING_BANDED_1CTA(true,  true,  0);
                } else {
                    if (has_fp8)  LAUNCH_RING_BANDED_1CTA(true,  false, 1);
                    else          LAUNCH_RING_BANDED_1CTA(true,  false, 0);
                }
                #undef LAUNCH_RING_BANDED_1CTA
                return cudaGetLastError();
            }
            #define LAUNCH_RING_BANDED(DC, HT, QM) \
                detail::fused_ring_wait_ar_mhc_rmsnorm_split_kernel<4, DC, HT, QM, false, false, true> \
                    <<<m * 4, fused_ar_mhc::kVecCols / 4, 0, s>>>( \
                        desc, local, residual, post, comb, out_h, next_pre_mix, next_rms_weight, \
                        out_next_x, opt_tap_15360, opt_tap_slot, m, out_fp8, out_scale, mhc_split_)
            if (!do_collapse) LAUNCH_RING_BANDED(false, false, 0);
            else if (has_tap) {
                if (has_fp8)  LAUNCH_RING_BANDED(true,  true,  1);
                else          LAUNCH_RING_BANDED(true,  true,  0);
            } else {
                if (has_fp8)  LAUNCH_RING_BANDED(true,  false, 1);
                else          LAUNCH_RING_BANDED(true,  false, 0);
            }
            #undef LAUNCH_RING_BANDED
            return cudaGetLastError();
        }

        // Wave 70-S / Wave 73-r15/r24: SplitC=5/4/2 rescue for low/mid-M decode:
        //   - M=1..8:  SplitC=5 (5..40 CTAs x 128)
        //   - M=9..11: SplitC=4 (36..44 CTAs x 160)
        //   - M=12..16 opt-in SplitC=4 via DSV41_W73_AR_SPLIT16=1 (or DIRECT_TX=1)
        //   - M=12..24 opt-in SplitC=2 via DSV41_W73_AR_SPLIT24=1 (24..48 CTAs x 320,
        //     filling GB10's 48 SMs with half the inter-CTA sync of SplitC=4; 0-ULP exact).
        static const int split_max_m = []() {
            const char* v = std::getenv("DSV41_W73_AR_SPLIT16");
            if (v && *v) return std::atoi(v) != 0 ? 16 : 11;
            const char* d = std::getenv("DSV41_W73_DIRECT_TX");
            return (d && *d && std::atoi(d) != 0) ? 16 : 11;
        }();
        static const int split2_max_m = []() {
            const char* v = std::getenv("DSV41_W73_AR_SPLIT24");
            if (!v || !*v) return 0;
            const int mode = std::atoi(v);
            if (mode <= 0) return 0;
            return (mode == 1) ? 24 : std::min(32, mode);
        }();
        const int eff_split_max = (split_max_m > 11 && max_split4_ctas_ >= 48)
            ? std::min(split_max_m, max_split4_ctas_ / 4) : 11;
        const int eff_split2_max = (split2_max_m >= 12 && max_split2_ctas_ >= 24)
            ? std::min(split2_max_m, max_split2_ctas_ / 2) : 0;
        const bool use_split2 = (m > eff_split_max && m <= eff_split2_max);
        const bool use_split = ((m <= eff_split_max || use_split2) && gpu.dflag &&
                                mhc_split_.sq_buf && mhc_split_.arr_cnt && mhc_split_.dep_cnt &&
                                detail::w65_fused_ar_mhc_split());
        if (use_split) {
            #define LAUNCH_RING_SPLIT(SC, DC, HT, QM, WF, OA) \
                detail::fused_ring_wait_ar_mhc_rmsnorm_split_kernel<SC, DC, HT, QM, WF, OA> \
                    <<<m * (SC), fused_ar_mhc::kVecCols / (SC), 0, s>>>( \
                        desc, local, residual, post, comb, out_h, next_pre_mix, next_rms_weight, \
                        out_next_x, opt_tap_15360, opt_tap_slot, m, out_fp8, out_scale, mhc_split_)
            #define DISPATCH_SPLIT_WF(SC, DC, HT, QM) do { \
                if (owner_ag)             LAUNCH_RING_SPLIT(SC, DC, HT, QM, false, true); \
                else if (wait_send_fence) LAUNCH_RING_SPLIT(SC, DC, HT, QM, true,  false); \
                else                      LAUNCH_RING_SPLIT(SC, DC, HT, QM, false, false); \
            } while (0)
            #define DISPATCH_SPLIT_SC(SC) do { \
                if (!do_collapse)      DISPATCH_SPLIT_WF(SC, false, false, 0); \
                else if (has_tap) { \
                    if (has_fp8)       DISPATCH_SPLIT_WF(SC, true,  true,  1); \
                    else               DISPATCH_SPLIT_WF(SC, true,  true,  0); \
                } else { \
                    if (has_fp8)       DISPATCH_SPLIT_WF(SC, true,  false, 1); \
                    else               DISPATCH_SPLIT_WF(SC, true,  false, 0); \
                } \
            } while (0)

            if (use_split2)  DISPATCH_SPLIT_SC(2);
            else if (m <= 8) DISPATCH_SPLIT_SC(5);
            else             DISPATCH_SPLIT_SC(4);

            #undef DISPATCH_SPLIT_SC
            #undef DISPATCH_SPLIT_WF
            #undef LAUNCH_RING_SPLIT
            return cudaGetLastError();
        }

        #define LAUNCH_RING_FUSED(NT, DC, HT, QM, WF, OA) \
            fused_ar_mhc::fused_ring_wait_ar_mhc_rmsnorm_kernel<NT, DC, HT, QM, WF, OA><<<m, NT, 0, s>>>( \
                desc, local, residual, post, comb, out_h, next_pre_mix, next_rms_weight, \
                out_next_x, opt_tap_15360, opt_tap_slot, m, out_fp8, out_scale)
        #define DISPATCH_RING_WF(NT, DC, HT, QM) do { \
            if (owner_ag)            LAUNCH_RING_FUSED(NT, DC, HT, QM, false, true); \
            else if (wait_send_fence) LAUNCH_RING_FUSED(NT, DC, HT, QM, true,  false); \
            else                     LAUNCH_RING_FUSED(NT, DC, HT, QM, false, false); \
        } while (0)
        #define DISPATCH_RING_NT(NT) do { \
            if (!do_collapse)      DISPATCH_RING_WF(NT, false, false, 0); \
            else if (has_tap) { \
                if (has_fp8)       DISPATCH_RING_WF(NT, true,  true,  1); \
                else               DISPATCH_RING_WF(NT, true,  true,  0); \
            } else { \
                if (has_fp8)       DISPATCH_RING_WF(NT, true,  false, 1); \
                else               DISPATCH_RING_WF(NT, true,  false, 0); \
            } \
        } while (0)

        if (m > 32) DISPATCH_RING_NT(320);
        else        DISPATCH_RING_NT(640);

        #undef DISPATCH_RING_NT
        #undef DISPATCH_RING_WF
        #undef LAUNCH_RING_FUSED
        return cudaGetLastError();
    }
    void allreduce_bf16_n(const BF16* local, BF16* out, int m, int dim, cudaStream_t s) {
        aligned(local);
        aligned(out);
        detail::require(m > 0 && dim > 0 && ((size_t(dim) * sizeof(BF16)) % 16 == 0) &&
                        size_t(m) * dim * sizeof(BF16) <= bank_bytes_ &&
                        size_t(m) * dim * sizeof(BF16) <= detail::SmallTxBytes,
                        "allreduce_bf16_n shape");
        detail::small_bf16_n<<<1,1024,0,s>>>(gpu, local, out, m, dim);
        detail::cu(cudaGetLastError());
    }
    void allreduce_f32_to_bf16(const float* local, BF16* out, int m, cudaStream_t s) {
        aligned(local);
        aligned(out);
        detail::require(m > 0 && m <= 128 &&
                        size_t(m) * H * 4 <= detail::SmallTxBytes, "decode f32->bf16 M");
        // Only the owner rounds. The second exchange is half as wide.
        // Keep single-CTA Decode for the 5/7-row solo draft.
        const char* fast = std::getenv("DSV41_W52_DRAFT_FAST");
        if (fast && fast[0] == '1' && !fast[1] && m >= 12 && m <= 64)
            return owner_allreduce<true>(local, out, m, s);
        if (m >= 1 && m <= detail::w73_b1_ar_max_m() && detail::w55_ar_b1()) {
            if (detail::w57_pipe_fence())
                detail::small_f32_bf16<true,true><<<1,1024,0,s>>>(gpu, local, out, m);
            else
                detail::small_f32_bf16<true,false><<<1,1024,0,s>>>(gpu, local, out, m);
        } else detail::small_f32_bf16<><<<1,1024,0,s>>>(gpu, local, out, m);
        detail::cu(cudaGetLastError());
    }
    void allreduce_f32(const float* local, float* out, int n_floats, cudaStream_t s) {
        aligned(local);
        aligned(out);
        // Callers pad records to float4. Never round up an unpadded pointer.
        detail::require(n_floats > 0 && !(n_floats & 3) &&
                        size_t(n_floats) <= detail::MaxSmallF32 &&
                        size_t(n_floats) * sizeof(float) * 4 <= bank_bytes_, "small f32 count");
        const int threads = detail::w51_ar_fast() && n_floats <= 256 ? 64 : 1024;
        detail::small_f32<<<1,threads,0,s>>>(gpu, local, out, n_floats);
        detail::cu(cudaGetLastError());
    }
    template<int K>
    void allmax(const Candidate* local, Candidate* out, int m, cudaStream_t s) {
        static_assert(K == 1 || K == 2);
        detail::require(local && out && m > 0 && m <= 128 &&
                        size_t(m) * K * sizeof(Candidate) <= detail::SmallTxBytes,
                        "allmax arguments");
        detail::small<K><<<1,128,0,s>>>(gpu, local, out, m);
        detail::cu(cudaGetLastError());
    }
};

// Future TP3 backend owns its own bootstrap and stream API. Never silently
// feed three ranks into a square exchange.
template<class Hub3Init>
void init_transport(Topology topo, Ring& ring, int rank, const char* head, int port, Hub3Init init_hub3) {
    if (topo == TOPO_HUB_3) init_hub3(rank, head, port);
    else ring.init(rank, head, port);
}
#else
} // namespace detail
#endif
} // namespace dsv41_v2
