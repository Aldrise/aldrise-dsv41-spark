#if !defined(__CUDACC__)
#include <cstdint>
#include <cstring>
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t sel = (s >> (4 * i)) & 7u;
        uint32_t byte = (sel < 4) ? ((a >> (8 * sel)) & 0xffu) : ((b >> (8 * (sel - 4))) & 0xffu);
        r |= byte << (8 * i);
    }
    return r;
}
#endif

#include "dsv41_aldrise.cuh"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace aldrise_dsv41;

namespace {

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "ALDRISE Engine DSV41 — DeepSeek-V4.1-Flash-1214 (TP=3 / TP=4)\n"
        "Usage: %s [options]\n"
        "  --tp-size 3|4            Tensor parallel world size (default 3)\n"
        "  --rank 0..TP-1           TP rank (default 0)\n"
        "  --head-ip IP             Rank 0 control IP (default 127.0.0.1 or $ALDRISE_HEAD_IP)\n"
        "  --rdma-port PORT         Control/verbs port (default 29540)\n"
        "  --spark-fast             Use bounded rows, packing, head screen and topology-specific Spark settings\n"
        "  --bounded-prefill        Skip unreachable late layers in earlier prompt chunks (experimental)\n"
        "  --bounded-rows           Also skip unreachable rows in late layers, implies --bounded-prefill (experimental)\n"
        "  --pack-routed            Reorder stock TP3 or TP4 experts and pack compatible scales at load\n"
        "  --head-screen            Screen vocabulary with INT8 and rescore in BF16 (opt-in)\n"
        "  --model-dir DIR          Model safetensors directory (default ./models/DeepSeek-V4.1-Flash-1214 or $ALDRISE_MODEL_DIR)\n"
        "  --tokenizer PATH         tokenizer.json path (default <model-dir>/tokenizer.json)\n"
        "  --engram-dir DIR         Packed engram directory (default ./engram or $ALDRISE_ENGRAM_DIR)\n"
        "  --packed-cache-dir DIR   Local pre-packed rank cache (implies DSV41_PACKED_CACHE=1)\n"
        "  --mtp-overlay PATH       Override only mtp.* tensors from a safetensors overlay (implies B=15 default)\n"
        "  --specialist-pool DIR    Opt-in DSpark16 MXFP4 specialist pool + online router ($DSV41_SPECIALIST_POOL)\n"
        "  --dspark-block-size N    Active DSpark draft block size 1..15 (default 7 stock, or 15 with overlay)\n"
        "  --tokmap PATH            Engram token map (default assets/engram_tokmap.bin)\n"
        "  --port PORT              HTTP port (default 21888)\n"
        "  --host ADDR              HTTP bind address (default 0.0.0.0)\n"
        "  --max-seq-len N          Max sequence length (33792; TP4 --spark-fast default 270336, max 1048576)\n"
        "  --prefill-chunk N        Prefill cap (default 4096, TP4 opt-in up to 16384)\n"
        "  --prefill-slice N        Check cancellation every N prefill rows at most (0 = chunk cap, $DSV41_PREFILL_SLICE)\n"
        "  DSV41_PREFIX_CACHE=0|1   Reuse the last conversation (default on with --spark-fast)\n"
        "  DSV41_PREFIX_SLOTS=1..16 Multi-slot LRU prefix cache (default 4 on --spark-fast)\n"
        "  DSV41_PREFIX_POOL_MIB=N  Cap total prefix slot storage (MiB, optional)\n"
        "  DSV41_PACKED_CACHE=1     Enable --packed-cache-dir read/write (cache miss writes)\n"
        "  DSV41_MTP_OVERLAY=PATH   Same as --mtp-overlay (env form)\n"
        "  DSV41_DSPARK_BLOCK_SIZE=N     Same as --dspark-block-size (env form)\n"
        "  DSV41_DSPARK_BLOCK_SIZE_HOT=N Hot override 1..15 without invalidating .pack cache\n"
        "  DSV41_V2=0|1             TP=4 V2 token-owner SP-64 prefill (default 1)\n"
        "  --engram-hot-mib N       Engram GPU hot cache MiB (default 1536)\n"
        "  --layers N               Backbone layers to load (default 40)\n"
        "  --no-dspark              Disable DSpark MTP drafter\n"
        "  --no-sam                 Disable Dual-SAM n-gram drafter\n"
        "  --sim-loopback           Single-process loopback simulation\n"
        "  --prompt TEXT            Run one prompt (non-server mode)\n"
        "  --max-tokens N           Max generated tokens for --prompt (default 128)\n",
        argv0);
}

static void stdout_token_cb(int32_t tok, void* user) {
    const BpeTokenizer* tokenizer = reinterpret_cast<const BpeTokenizer*>(user);
    std::string s = tokenizer ? tokenizer->decode_token(tok) : std::string();
    if (!s.empty()) {
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    AldriseDsv41Engine::Config cfg;
    if (const char* env_m = std::getenv("ALDRISE_MODEL_DIR"))  cfg.model_dir = env_m;
    if (const char* env_e = std::getenv("ALDRISE_ENGRAM_DIR")) cfg.packed_engram_dir = env_e;
    if (const char* env_h = std::getenv("ALDRISE_HEAD_IP"))    cfg.head_ip = env_h;
    std::string tokenizer_path;
    std::string host = "0.0.0.0";
    int port = 21888;
    bool has_prompt = false;
    std::string prompt;
    int max_tokens = 128;
    bool enable_dspark = true;
    bool use_sam = true;
    bool prompt_ignore_eos = false;

    bool spark_fast = false, explicit_chunk = false, explicit_seq = false;
    const char* slice = std::getenv("DSV41_PREFILL_SLICE");
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--tp-size") {
            cfg.tp_size = std::atoi(need_val("--tp-size"));
        } else if (a == "--rank") {
            cfg.tp_rank = std::atoi(need_val("--rank"));
        } else if (a == "--head-ip") {
            cfg.head_ip = need_val("--head-ip");
        } else if (a == "--rdma-port") {
            cfg.rdma_tcp_port = std::atoi(need_val("--rdma-port"));
        } else if (a == "--spark-fast") {
            spark_fast = true;
        } else if (a == "--bounded-prefill") {
            cfg.bounded_prefill = true;
        } else if (a == "--bounded-rows") {
            cfg.bounded_prefill = true;
            cfg.bounded_rows = true;
        } else if (a == "--pack-routed") {
            cfg.pack_routed = true;
        } else if (a == "--head-screen") {
            cfg.head_screen = true;
        } else if (a == "--model-dir") {
            cfg.model_dir = need_val("--model-dir");
        } else if (a == "--tokenizer") {
            tokenizer_path = need_val("--tokenizer");
        } else if (a == "--engram-dir") {
            cfg.packed_engram_dir = need_val("--engram-dir");
        } else if (a == "--packed-cache-dir") {
            const char* dir = need_val("--packed-cache-dir");
            setenv("DSV41_PACKED_CACHE_DIR", dir, 1);
            setenv("DSV41_PACKED_CACHE", "1", 0);
        } else if (a == "--mtp-overlay") {
            const char* ov = need_val("--mtp-overlay");
            cfg.mtp_overlay = ov;
            setenv("DSV41_MTP_OVERLAY", ov, 1);
        } else if (a == "--specialist-pool") {
            cfg.specialist_pool_dir = need_val("--specialist-pool");
        } else if (a == "--dspark-block-size") {
            cfg.dspark_block_size = std::atoi(need_val("--dspark-block-size"));
            if (cfg.dspark_block_size < 1 || cfg.dspark_block_size > DSPARK_MAX_DRAFT) {
                std::fprintf(stderr, "Error: --dspark-block-size must be 1..%d\n", DSPARK_MAX_DRAFT);
                return 2;
            }
        } else if (a == "--tokmap") {
            cfg.tokmap_path = need_val("--tokmap");
        } else if (a == "--port") {
            port = std::atoi(need_val("--port"));
        } else if (a == "--host") {
            host = need_val("--host");
        } else if (a == "--max-seq-len") {
            explicit_seq = true;
            cfg.max_seq_len = std::atoi(need_val("--max-seq-len"));
        } else if (a == "--prefill-chunk") {
            explicit_chunk = true;
            cfg.prefill_chunk = std::atoi(need_val("--prefill-chunk"));
        } else if (a == "--prefill-slice") {
            slice = need_val("--prefill-slice");
        } else if (a == "--engram-hot-mib") {
            cfg.engram_hot_mib = std::atoi(need_val("--engram-hot-mib"));
        } else if (a == "--layers") {
            cfg.num_layers = std::atoi(need_val("--layers"));
        } else if (a == "--no-dspark") {
            enable_dspark = false;
            cfg.enable_dspark = false;
        } else if (a == "--no-sam") {
            use_sam = false;
        } else if (a == "--sim-loopback") {
            cfg.sim_loopback = true;
        } else if (a == "--prompt") {
            prompt = need_val("--prompt");
            has_prompt = true;
        } else if (a == "--max-tokens") {
            max_tokens = std::atoi(need_val("--max-tokens"));
        } else if (a == "--ignore-eos") {
            prompt_ignore_eos = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (cfg.mtp_overlay.empty()) {
        const char* ov = std::getenv("DSV41_MTP_OVERLAY");
        if (ov && *ov) cfg.mtp_overlay = ov;
    }
    if (cfg.specialist_pool_dir.empty()) {
        const char* sp = std::getenv("DSV41_SPECIALIST_POOL");
        if (sp && *sp) cfg.specialist_pool_dir = sp;
    }
    if (cfg.dspark_block_size <= 0) {
        const char* bs = std::getenv("DSV41_DSPARK_BLOCK_SIZE");
        if (bs && *bs) cfg.dspark_block_size = std::atoi(bs);
    }
    if (cfg.dspark_block_size < 0 || cfg.dspark_block_size > DSPARK_MAX_DRAFT) {
        std::fprintf(stderr, "Error: dspark block size must be 1..%d\n", DSPARK_MAX_DRAFT);
        return 2;
    }
    if (const char* bsh = std::getenv("DSV41_DSPARK_BLOCK_SIZE_HOT"); bsh && *bsh) {
        const int h = std::atoi(bsh);
        if (h != 0 && (h < 1 || h > DSPARK_MAX_DRAFT)) {
            std::fprintf(stderr, "Error: DSV41_DSPARK_BLOCK_SIZE_HOT=%d must be 1..%d\n",
                         h, DSPARK_MAX_DRAFT);
            return 2;
        }
    }
    if (slice) {
        const char* end = slice + std::strlen(slice);
        const auto result = std::from_chars(slice, end, cfg.prefill_slice);
        if (result.ec != std::errc{} || result.ptr != end || cfg.prefill_slice < 0) {
            std::fprintf(stderr, "Expected a nonnegative integer for --prefill-slice or DSV41_PREFILL_SLICE\n");
            return 2;
        }
    }
    if (spark_fast) {
        cfg.spark_fast = true;
        cfg.bounded_prefill = cfg.bounded_rows = true;
        setenv("DSV41_MTP_SHARED_ROUTE", "0", 0);
        setenv("DSV41_ENGRAM_DRAFT", "1", 0);
        setenv("DSV41_ENGRAM_KEEPALIVE", "1", 0);
        cfg.head_screen = cfg.pack_routed = true;
        setenv("DSV41_ENGRAM_PAIR", "1", 0);
        setenv("DSV41_INVARIANT_FP8", "1", 0);
        setenv("DSV41_SCALE3", "1", 0);
        if (cfg.tp_size == 4) {
            if (!explicit_chunk) cfg.prefill_chunk = 16384;
            if (!explicit_seq) cfg.max_seq_len = 270336;
            cfg.tune_prefill = true;
            setenv("DSV41_INDEX_PAGE_BOUND", "1", 0);
            // Explicit launch overrides take precedence. The communication
            // handshake intersects supported paths across the four peers.
            setenv("DSV41_RING_W2", "1", 0);
            setenv("DSV41_RING_WO", "1", 0);
            setenv("DSV41_RING_VERIFY", "1", 0);
            setenv("DSV41_RING_OVERLAP", "1", 0);
            setenv("DSV41_W13_TP4", "1", 0);
            // Shard every expert across TP4. Whole-expert EP is diagnostic only.
            setenv("DSV41_SP4", "1", 0);
            setenv("DSV41_EP", "0", 0);
            setenv("DSV41_CHECKPOINT_MATH", "1", 0);
            setenv("DSV41_SP_PROJECT", "1", 0);
            setenv("DSV41_SP_MOE_SPLIT", "1", 0);
            setenv("DSV41_FULL_WO", "1", 0);
            setenv("DSV41_FUSED_ATTN_FP8", "1", 0);
            setenv("DSV41_V2", "1", 0);
        }
    }

    if (cfg.max_seq_len <= 0 || cfg.max_seq_len > 1048576) {
        std::fprintf(stderr, "Error: --max-seq-len must be 1..1048576\n");
        return 2;
    }
    if (cfg.model_dir.empty()) {
        std::fprintf(stderr, "Error: --model-dir is required\n");
        print_usage(argv[0]);
        return 2;
    }
    if (cfg.tp_size != 3 && cfg.tp_size != 4) {
        std::fprintf(stderr, "Error: invalid --tp-size %d (must be 3 or 4)\n", cfg.tp_size);
        return 2;
    }
    if (cfg.tp_rank < 0 || cfg.tp_rank >= cfg.tp_size) {
        std::fprintf(stderr, "Error: invalid --rank %d for --tp-size %d\n", cfg.tp_rank, cfg.tp_size);
        return 2;
    }
    if (tokenizer_path.empty()) tokenizer_path = cfg.model_dir + "/tokenizer.json";
    cfg.tokenizer_path = tokenizer_path;
    if (!cfg.specialist_pool_dir.empty()) {
        std::fprintf(stderr, "[dsv41-engine] specialist-pool=%s (DSpark16 MXFP4 drafter pool + online router)\n",
                     cfg.specialist_pool_dir.c_str());
    }

    BpeTokenizer tokenizer;
    if (!tokenizer.load(tokenizer_path.c_str())) {
        std::fprintf(stderr, "Error: failed to load tokenizer %s\n", tokenizer_path.c_str());
        return 1;
    }

    AldriseDsv41Engine engine;
    engine.init_slot_sam_vocab([&](int id) { return tokenizer.decode_token(id); });
    if (!engine.init(cfg)) {
        std::fprintf(stderr, "Error: AldriseDsv41Engine::init failed\n");
        return 1;
    }

    int rc = 0;
    if (cfg.tp_rank != 0) {
        engine.run_worker_loop();
    } else if (has_prompt) {
        std::vector<int32_t> prompt_ids = tokenizer.encode(prompt, true);
        if (prompt_ids.empty()) {
            std::fprintf(stderr, "Error: tokenized prompt is empty\n");
            engine.shutdown();
            return 1;
        }
        auto gp = engine.request_defaults();
        gp.max_tokens = max_tokens;
        gp.use_dspark = enable_dspark;
        gp.use_dual_sam = use_sam;
        gp.ignore_eos = prompt_ignore_eos;
        std::vector<int32_t> out_ids;
        GenerationMetrics metrics;
        bool ok = engine.generate(prompt_ids, gp, &out_ids, &metrics,
                                  stdout_token_cb, &tokenizer);
        std::fputc('\n', stdout);
        std::fflush(stdout);
        if (!ok) {
            std::fprintf(stderr, "Error: generation failed\n");
            rc = 1;
        } else {
            double prefill_tok_s = metrics.prefill_ms > 1e-6
                ? metrics.prompt_tokens * 1000.0 / metrics.prefill_ms : 0.0;
            double decode_tok_s = metrics.decode_ms > 1e-6
                ? metrics.output_tokens * 1000.0 / metrics.decode_ms : 0.0;
            std::fprintf(stderr,
                "{\"prompt_tokens\":%d,\"output_tokens\":%d,\"decode_rounds\":%d,"
                "\"drafted_tokens\":%d,\"accepted_tokens\":%d,\"sam_hits\":%d,"
                "\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"draft_ms\":%.3f,\"verify_ms\":%.3f,"
                "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f}\n",
                metrics.prompt_tokens, metrics.output_tokens, metrics.decode_rounds,
                metrics.drafted_tokens, metrics.accepted_tokens, metrics.sam_hits,
                metrics.prefill_ms, metrics.decode_ms, metrics.draft_ms, metrics.verify_ms,
                prefill_tok_s, decode_tok_s);
        }
    } else {
        rc = run_http_server(engine, tokenizer, host.c_str(), port);
    }

    engine.shutdown();
    return rc;
}
