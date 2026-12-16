// ALDRISE Engine DSV41 — Standalone Pure C++17 Engram Shard Packer & Verifier
// Packs stock Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1214` L1 & L14 Engram
// tables (`F8_E4M3` [rows, 256] + `F8_E8M0` [rows, 8]) into per-rank 264-byte row
// shards (`engram-l{1,14}-r{rank}of{tp}.bin`) with < 36 MiB RSS and zero page-cache
// pollution (`POSIX_FADV_DONTNEED`), supporting both `--tp-size 3` and `--tp-size 4`.

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kEngramMagic       = 0x31344E4531565344ULL; // "DSV1EN41"
constexpr uint64_t kHeaderBytes       = 4096ULL;
constexpr uint64_t kWeightBytes       = 256ULL;
constexpr uint64_t kScaleBytes        = 8ULL;
constexpr uint64_t kRowBytes          = kWeightBytes + kScaleBytes; // 264
constexpr uint64_t kExpectedRowsL1    = 384006168ULL;
constexpr uint64_t kExpectedRowsL14   = 384016682ULL;
constexpr uint64_t kChunkRows         = 65536ULL; // ~33 MiB total scratch RSS
constexpr uint64_t kMaxMetaBytes      = 32ULL * 1024ULL * 1024ULL;

bool pread_exact(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < len) {
        ssize_t r = ::pread(fd, p + got, len - got, static_cast<off_t>(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool write_exact(int fd, const void* src, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t put = 0;
    while (put < len) {
        ssize_t w = ::write(fd, p + put, len - put);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        put += static_cast<size_t>(w);
    }
    return true;
}

bool read_file_string(const std::string& path, std::string* out) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > kMaxMetaBytes) {
        ::close(fd);
        return false;
    }
    out->resize(static_cast<size_t>(st.st_size));
    bool ok = pread_exact(fd, out->data(), out->size(), 0);
    ::close(fd);
    return ok;
}

size_t skip_ws(const std::string& s, size_t i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i;
}

// Finds `"key"` followed by `:` and returns index right after `:` (or npos).
size_t find_json_key(const std::string& s, const std::string& key, size_t start = 0, size_t end = std::string::npos) {
    if (end == std::string::npos || end > s.size()) end = s.size();
    const std::string needle = "\"" + key + "\"";
    size_t pos = start;
    while (pos < end) {
        size_t hit = s.find(needle, pos);
        if (hit == std::string::npos || hit + needle.size() > end) return std::string::npos;
        size_t after = skip_ws(s, hit + needle.size());
        if (after < end && s[after] == ':') return skip_ws(s, after + 1);
        pos = hit + needle.size();
    }
    return std::string::npos;
}

bool parse_json_string_at(const std::string& s, size_t pos, std::string* out) {
    pos = skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    std::string res;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') {
            *out = std::move(res);
            return true;
        }
        if (c == '\\') {
            if (pos >= s.size()) return false;
            res.push_back(s[pos++]);
        } else {
            res.push_back(c);
        }
    }
    return false;
}

bool parse_u64_pair_at(const std::string& s, size_t pos, uint64_t* a, uint64_t* b) {
    pos = skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    pos = skip_ws(s, pos + 1);
    char* endp = nullptr;
    errno = 0;
    unsigned long long v0 = std::strtoull(s.c_str() + pos, &endp, 10);
    if (errno != 0 || endp == s.c_str() + pos) return false;
    pos = skip_ws(s, static_cast<size_t>(endp - s.c_str()));
    if (pos >= s.size() || s[pos] != ',') return false;
    pos = skip_ws(s, pos + 1);
    errno = 0;
    unsigned long long v1 = std::strtoull(s.c_str() + pos, &endp, 10);
    if (errno != 0 || endp == s.c_str() + pos) return false;
    pos = skip_ws(s, static_cast<size_t>(endp - s.c_str()));
    if (pos >= s.size() || s[pos] != ']') return false;
    *a = static_cast<uint64_t>(v0);
    *b = static_cast<uint64_t>(v1);
    return true;
}

size_t find_matching_brace(const std::string& s, size_t open_pos) {
    if (open_pos >= s.size() || s[open_pos] != '{') return std::string::npos;
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (c == '\\') ++i;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') in_str = true;
        else if (c == '{') ++depth;
        else if (c == '}') {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

struct TensorSpan {
    std::string shard_path;
    uint64_t weight_file_off = 0;
    uint64_t scale_file_off  = 0;
    uint64_t rows            = 0;
};

bool resolve_engram_layer_span(const std::string& model_dir, int layer, uint64_t expected_rows, TensorSpan* out) {
    std::string idx_json;
    const std::string idx_path = model_dir + "/model.safetensors.index.json";
    if (!read_file_string(idx_path, &idx_json)) {
        std::fprintf(stderr, "Error: cannot read %s\n", idx_path.c_str());
        return false;
    }
    const std::string wkey = "layers." + std::to_string(layer) + ".engram.embed.weight";
    const std::string skey = "layers." + std::to_string(layer) + ".engram.embed.scale";
    size_t wpos = find_json_key(idx_json, wkey);
    size_t spos = find_json_key(idx_json, skey);
    std::string wfile, sfile;
    if (wpos == std::string::npos || spos == std::string::npos ||
        !parse_json_string_at(idx_json, wpos, &wfile) ||
        !parse_json_string_at(idx_json, spos, &sfile) ||
        wfile != sfile) {
        std::fprintf(stderr, "Error: failed to resolve %s / %s in index.json\n", wkey.c_str(), skey.c_str());
        return false;
    }

    const std::string shard_path = model_dir + "/" + wfile;
    int fd = ::open(shard_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::fprintf(stderr, "Error: cannot open %s\n", shard_path.c_str());
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
    uint64_t file_size = static_cast<uint64_t>(st.st_size);
    uint64_t hdr_len = 0;
    if (!pread_exact(fd, &hdr_len, 8, 0) || hdr_len == 0 || hdr_len > kMaxMetaBytes || 8ULL + hdr_len > file_size) {
        std::fprintf(stderr, "Error: invalid safetensors header in %s\n", shard_path.c_str());
        ::close(fd);
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    if (!pread_exact(fd, hdr.data(), hdr.size(), 8)) {
        ::close(fd);
        return false;
    }
    ::close(fd);

    auto extract_tensor = [&](const std::string& tname, const char* exp_dtype, uint64_t exp_cols, uint64_t* out_off) -> bool {
        size_t obj_pos = find_json_key(hdr, tname);
        if (obj_pos == std::string::npos || obj_pos >= hdr.size() || hdr[obj_pos] != '{') return false;
        size_t obj_end = find_matching_brace(hdr, obj_pos);
        if (obj_end == std::string::npos) return false;
        size_t dt_pos = find_json_key(hdr, "dtype", obj_pos, obj_end);
        size_t sh_pos = find_json_key(hdr, "shape", obj_pos, obj_end);
        size_t of_pos = find_json_key(hdr, "data_offsets", obj_pos, obj_end);
        std::string dt;
        uint64_t r0 = 0, c0 = 0, b0 = 0, b1 = 0;
        if (dt_pos == std::string::npos || sh_pos == std::string::npos || of_pos == std::string::npos) return false;
        if (!parse_json_string_at(hdr, dt_pos, &dt) || dt != exp_dtype) return false;
        if (!parse_u64_pair_at(hdr, sh_pos, &r0, &c0) || r0 != expected_rows || c0 != exp_cols) return false;
        if (!parse_u64_pair_at(hdr, of_pos, &b0, &b1) || b1 < b0 || (b1 - b0) != expected_rows * exp_cols) return false;
        if (8ULL + hdr_len + b1 > file_size) return false;
        *out_off = 8ULL + hdr_len + b0;
        return true;
    };

    uint64_t w_off = 0, s_off = 0;
    if (!extract_tensor(wkey, "F8_E4M3", kWeightBytes, &w_off) ||
        !extract_tensor(skey, "F8_E8M0", kScaleBytes, &s_off)) {
        std::fprintf(stderr, "Error: unexpected dtype/shape/offsets for %s in %s\n", wkey.c_str(), shard_path.c_str());
        return false;
    }

    out->shard_path      = shard_path;
    out->weight_file_off = w_off;
    out->scale_file_off  = s_off;
    out->rows            = expected_rows;
    return true;
}

bool verify_shard_file(const std::string& out_dir, int layer, uint64_t expected_rows, int rank, int tp_size) {
    char path[2048];
    std::snprintf(path, sizeof(path), "%s/engram-l%d-r%dof%d.bin", out_dir.c_str(), layer, rank, tp_size);
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::fprintf(stderr, "[VERIFY FAIL] Cannot open %s\n", path);
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) { ::close(fd); return false; }
    uint64_t hdr[6] = {};
    bool ok = pread_exact(fd, hdr, sizeof(hdr), 0);
    ::close(fd);
    if (!ok) {
        std::fprintf(stderr, "[VERIFY FAIL] Short header in %s\n", path);
        return false;
    }
    const uint64_t exp_lo = expected_rows * static_cast<uint64_t>(rank) / static_cast<uint64_t>(tp_size);
    const uint64_t exp_hi = expected_rows * static_cast<uint64_t>(rank + 1) / static_cast<uint64_t>(tp_size);
    const uint64_t exp_sz = kHeaderBytes + (exp_hi - exp_lo) * kRowBytes;
    if (hdr[0] != kEngramMagic || hdr[1] != static_cast<uint64_t>(layer) ||
        hdr[2] != exp_lo || hdr[3] != exp_hi || hdr[4] != expected_rows || hdr[5] != kRowBytes ||
        static_cast<uint64_t>(st.st_size) != exp_sz) {
        std::fprintf(stderr, "[VERIFY FAIL] Header/size mismatch in %s (size=%lld expected=%llu)\n",
                     path, static_cast<long long>(st.st_size), static_cast<unsigned long long>(exp_sz));
        return false;
    }
    std::printf("[VERIFY OK] %s | rows=[%llu, %llu) | %.2f GiB\n",
                path,
                static_cast<unsigned long long>(exp_lo),
                static_cast<unsigned long long>(exp_hi),
                static_cast<double>(exp_sz) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool pack_one_shard(const TensorSpan& span, const std::string& out_dir, int layer, int rank, int tp_size) {
    const uint64_t lo = span.rows * static_cast<uint64_t>(rank) / static_cast<uint64_t>(tp_size);
    const uint64_t hi = span.rows * static_cast<uint64_t>(rank + 1) / static_cast<uint64_t>(tp_size);
    const uint64_t total_rows = hi - lo;
    const uint64_t out_bytes = kHeaderBytes + total_rows * kRowBytes;

    char final_path[2048], tmp_path[2048];
    std::snprintf(final_path, sizeof(final_path), "%s/engram-l%d-r%dof%d.bin", out_dir.c_str(), layer, rank, tp_size);
    std::snprintf(tmp_path, sizeof(tmp_path), "%s/engram-l%d-r%dof%d.bin.%d.tmp",
                  out_dir.c_str(), layer, rank, tp_size, static_cast<int>(::getpid()));

    int src_fd = ::open(span.shard_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (src_fd < 0) {
        std::fprintf(stderr, "Error: cannot open source %s\n", span.shard_path.c_str());
        return false;
    }
    int dst_fd = ::open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (dst_fd < 0) {
        std::fprintf(stderr, "Error: cannot create %s (%s)\n", tmp_path, std::strerror(errno));
        ::close(src_fd);
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> hdr_buf(kHeaderBytes, 0);
    const uint64_t f6[6] = {kEngramMagic, static_cast<uint64_t>(layer), lo, hi, span.rows, kRowBytes};
    std::memcpy(hdr_buf.data(), f6, sizeof(f6));
    if (!write_exact(dst_fd, hdr_buf.data(), hdr_buf.size())) {
        std::fprintf(stderr, "Error: failed writing header to %s\n", tmp_path);
        ::close(dst_fd); ::unlink(tmp_path); ::close(src_fd);
        return false;
    }

    std::vector<uint8_t> w_buf(kChunkRows * kWeightBytes);
    std::vector<uint8_t> s_buf(kChunkRows * kScaleBytes);
    std::vector<uint8_t> o_buf(kChunkRows * kRowBytes);

    uint64_t done = 0;
    uint64_t out_off = kHeaderBytes;
    while (done < total_rows) {
        const uint64_t n = std::min(kChunkRows, total_rows - done);
        const uint64_t w_off = span.weight_file_off + (lo + done) * kWeightBytes;
        const uint64_t s_off = span.scale_file_off  + (lo + done) * kScaleBytes;
        const size_t w_len = static_cast<size_t>(n * kWeightBytes);
        const size_t s_len = static_cast<size_t>(n * kScaleBytes);
        const size_t o_len = static_cast<size_t>(n * kRowBytes);

        if (!pread_exact(src_fd, w_buf.data(), w_len, w_off) ||
            !pread_exact(src_fd, s_buf.data(), s_len, s_off)) {
            std::fprintf(stderr, "Error: short read from %s at row %llu\n",
                         span.shard_path.c_str(), static_cast<unsigned long long>(lo + done));
            ::close(dst_fd); ::unlink(tmp_path); ::close(src_fd);
            return false;
        }
        ::posix_fadvise(src_fd, static_cast<off_t>(w_off), static_cast<off_t>(w_len), POSIX_FADV_DONTNEED);
        ::posix_fadvise(src_fd, static_cast<off_t>(s_off), static_cast<off_t>(s_len), POSIX_FADV_DONTNEED);

        for (uint64_t i = 0; i < n; ++i) {
            uint8_t* dst_row = o_buf.data() + i * kRowBytes;
            std::memcpy(dst_row, w_buf.data() + i * kWeightBytes, kWeightBytes);
            std::memcpy(dst_row + kWeightBytes, s_buf.data() + i * kScaleBytes, kScaleBytes);
        }

        if (!write_exact(dst_fd, o_buf.data(), o_len)) {
            std::fprintf(stderr, "Error: short write to %s\n", tmp_path);
            ::close(dst_fd); ::unlink(tmp_path); ::close(src_fd);
            return false;
        }
        ::posix_fadvise(dst_fd, static_cast<off_t>(out_off), static_cast<off_t>(o_len), POSIX_FADV_DONTNEED);
        out_off += o_len;
        done += n;
    }

    ::fdatasync(dst_fd);
    ::posix_fadvise(dst_fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(dst_fd);
    ::close(src_fd);

    if (::rename(tmp_path, final_path) != 0) {
        std::fprintf(stderr, "Error: rename(%s -> %s) failed: %s\n", tmp_path, final_path, std::strerror(errno));
        ::unlink(tmp_path);
        return false;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gib = static_cast<double>(out_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[PACKED] %s | rows=[%llu, %llu) | %.2f GiB in %.1fs (%.2f GiB/s)\n",
                final_path,
                static_cast<unsigned long long>(lo),
                static_cast<unsigned long long>(hi),
                gib, sec, (sec > 1e-6 ? gib / sec : 0.0));
    std::fflush(stdout);
    return true;
}

void usage(const char* argv0) {
    std::fprintf(stderr,
        "ALDRISE DSV41 Engram Shard Packer (Pure C++17, <36 MiB RSS, page-cache safe)\n"
        "Usage:\n"
        "  %s --model-dir DIR --out-dir DIR [--tp-size 3|4] (--rank R | --all-ranks)\n"
        "  %s --verify --out-dir DIR [--tp-size 3|4] (--rank R | --all-ranks)\n",
        argv0, argv0);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string out_dir = "./engram";
    int tp_size = 3;
    int rank = -1;
    bool all_ranks = false;
    bool verify_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else if (a == "--model-dir") {
            model_dir = need("--model-dir");
        } else if (a == "--out-dir") {
            out_dir = need("--out-dir");
        } else if (a == "--tp-size") {
            tp_size = std::atoi(need("--tp-size"));
        } else if (a == "--rank") {
            rank = std::atoi(need("--rank"));
        } else if (a == "--all-ranks") {
            all_ranks = true;
        } else if (a == "--verify") {
            verify_only = true;
        } else {
            std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }

    if ((tp_size != 3 && tp_size != 4) || (!all_ranks && (rank < 0 || rank >= tp_size))) {
        std::fprintf(stderr, "Error: specify --tp-size 3|4 and either --rank 0..%d or --all-ranks\n", tp_size - 1);
        return 2;
    }

    const int r_begin = all_ranks ? 0 : rank;
    const int r_end   = all_ranks ? tp_size : (rank + 1);

    if (verify_only) {
        for (int r = r_begin; r < r_end; ++r) {
            if (!verify_shard_file(out_dir, 1, kExpectedRowsL1, r, tp_size)) return 1;
            if (!verify_shard_file(out_dir, 14, kExpectedRowsL14, r, tp_size)) return 1;
        }
        return 0;
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: --model-dir is required unless --verify is set\n");
        return 2;
    }
    ::mkdir(out_dir.c_str(), 0755);

    TensorSpan span1, span14;
    if (!resolve_engram_layer_span(model_dir, 1, kExpectedRowsL1, &span1)) return 1;
    if (!resolve_engram_layer_span(model_dir, 14, kExpectedRowsL14, &span14)) return 1;

    for (int r = r_begin; r < r_end; ++r) {
        if (!pack_one_shard(span1, out_dir, 1, r, tp_size)) return 1;
        if (!pack_one_shard(span14, out_dir, 14, r, tp_size)) return 1;
        if (!verify_shard_file(out_dir, 1, kExpectedRowsL1, r, tp_size)) return 1;
        if (!verify_shard_file(out_dir, 14, kExpectedRowsL14, r, tp_size)) return 1;
    }
    return 0;
}
