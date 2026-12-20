#pragma once
// Packed-cache fingerprint flags. Intentionally excludes --specialist-pool /
// DSV41_SPECIALIST_POOL: the base 1214 weights and pack cache are unchanged by
// the separately loaded DSpark16 specialist sidecar.
#include "dsv41_aldrise.cuh"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>

namespace aldrise_dsv41 {

inline std::string packed_cache_flag_string(const AldriseDsv41Engine::Config& cfg,
                                            bool dspark_active, bool v2_enabled) {
    std::string s;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "v=1;tp=%d;rank=%d;layers=%d;spark_fast=%d;head_screen=%d;pack_routed=%d;dspark=%d;v2=%d;dspark_block=%d;",
                  cfg.tp_size, cfg.tp_rank, cfg.num_layers, int(cfg.spark_fast),
                  int(cfg.head_screen), int(cfg.pack_routed), int(dspark_active), int(v2_enabled),
                  cfg.dspark_block_size);
    s += buf;
    {
        std::string ov = cfg.mtp_overlay;
        if (ov.empty()) {
            const char* e = std::getenv("DSV41_MTP_OVERLAY");
            if (e && *e) ov = e;
        }
        unsigned long long ov_size = 0, ov_mtime = 0;
        if (!ov.empty()) {
            struct stat st{};
            if (stat(ov.c_str(), &st) == 0) {
                ov_size = (unsigned long long)st.st_size;
                ov_mtime = (unsigned long long)st.st_mtim.tv_sec * 1000000000ull +
                           (unsigned long long)st.st_mtim.tv_nsec;
            }
        }
        char obuf[256];
        std::snprintf(obuf, sizeof(obuf), "mtp_overlay=%s;ov_size=%llu;ov_mtime=%llu;",
                      ov.c_str(), ov_size, ov_mtime);
        s += obuf;
    }
    static const char* kEnv[] = {
        "DSV41_V2", "DSV41_V2_RANK_WEIGHTS", "DSV41_EP", "DSV41_SP4",
        "DSV41_DEC_FP4", "DSV41_DEC_FP4_SKIP", "DSV41_FP4_MODE",
        "DSV41_PF_DENSE_FP4", "DSV41_PF_MOE_FP4", "DSV41_PF_SHARED_FP4",
        "DSV41_PF_ATTN_KV_FP4", "DSV41_PF_ATTN_KV_FP4_MAX_L", "DSV41_PF_WQB_NVF4_Q",
        "DSV41_DRAFT_FP4", "DSV41_DRAFT_HEAD4", "DSV41_SCALE3", "DSV41_W13_TP4",
        "DSV41_INVARIANT_FP8", "DSV41_MTP_SHARED_ROUTE", "DSV41_SVD",
        "DSV41_CF_MLP", "DSV41_CHAIN2_ENABLE", "DSV41_FORK2_ENABLE",
        "DSV41_COPY_PREFILL_VERIFY", "DSV41_COPY_SAM",
        "DSV41_MTP_OVERLAY", "DSV41_DSPARK_BLOCK_SIZE"
    };
    for (const char* name : kEnv) {
        const char* v = std::getenv(name);
        s += name; s += '='; s += (v ? v : "<unset>"); s += ';';
    }
    return s;
}

} // namespace aldrise_dsv41
