// ============================================================================
// ALDRISE Engine DSV41 — Module 6: Parallel TP=3 Safetensors Loader
// Pure C++17 (compiled with g++), CUDA runtime uploads, 16-thread mmap reader.
// ============================================================================
#if !defined(__CUDACC__)
#include <cstdint>
#include <cstring>
static inline uint32_t __float_as_uint(float f) {
    uint32_t u; std::memcpy(&u, &f, 4); return u;
}
static inline float __uint_as_float(uint32_t u) {
    float f; std::memcpy(&f, &u, 4); return f;
}
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t sel = (s >> (4 * i)) & 7u;
        uint32_t b = (sel < 4u) ? ((x >> (8u * sel)) & 0xffu)
                                : ((y >> (8u * (sel - 4u))) & 0xffu);
        out |= b << (8u * i);
    }
    return out;
}
#endif

#include "dsv41_aldrise.cuh"

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#include <unordered_map>

namespace aldrise_dsv41 {

namespace {

static const double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;

static inline size_t align_up_size(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static long read_mem_available_bytes() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld", &kb) == 1) break;
    }
    fclose(f);
    if (kb < 0) return -1;
    return kb * 1024L;
}

// ----------------------------------------------------------------------------
// Minimal JSON scanner (index.json weight_map + safetensors headers)
// ----------------------------------------------------------------------------
struct JCur {
    const char* p = nullptr;
    const char* e = nullptr;

    void ws() {
        while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }
    bool ch(char c) {
        ws();
        if (p < e && *p == c) { ++p; return true; }
        return false;
    }
    bool parse_str(std::string& s) {
        ws();
        if (p >= e || *p != '"') return false;
        ++p;
        s.clear();
        while (p < e) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= e) return false;
                char x = *p++;
                if (x == '"' || x == '\\' || x == '/') s.push_back(x);
                else if (x == 'b') s.push_back('\b');
                else if (x == 'f') s.push_back('\f');
                else if (x == 'n') s.push_back('\n');
                else if (x == 'r') s.push_back('\r');
                else if (x == 't') s.push_back('\t');
                else if (x == 'u') {
                    if (p + 4 > e) return false;
                    p += 4;
                    s.push_back('?');
                } else return false;
            } else {
                s.push_back(c);
            }
        }
        return false;
    }
    bool parse_u64(uint64_t& v) {
        ws();
        if (p >= e) return false;
        bool any = false;
        if (*p == '-') { ++p; any = true; }
        v = 0;
        while (p < e && *p >= '0' && *p <= '9') {
            v = v * 10 + (uint64_t)(*p - '0');
            ++p;
            any = true;
        }
        return any;
    }
    bool skip_value() {
        ws();
        if (p >= e) return false;
        char c = *p;
        if (c == '"') {
            std::string tmp;
            return parse_str(tmp);
        }
        if (c == '{') {
            ++p;
            ws();
            if (p < e && *p == '}') { ++p; return true; }
            while (true) {
                std::string k;
                if (!parse_str(k)) return false;
                if (!ch(':')) return false;
                if (!skip_value()) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; return true; }
            while (true) {
                if (!skip_value()) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return true; }
                return false;
            }
        }
        while (p < e) {
            char x = *p;
            if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\n' || x == '\r' || x == '\t') break;
            ++p;
        }
        return true;
    }
};

enum DType { DT_UNKNOWN = 0, DT_BF16, DT_F32, DT_F8_E4M3, DT_F8_E8M0, DT_I8 };

static DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DT_BF16;
    if (s == "F32") return DT_F32;
    if (s == "F8_E4M3") return DT_F8_E4M3;
    if (s == "F8_E8M0") return DT_F8_E8M0;
    if (s == "I8") return DT_I8;
    return DT_UNKNOWN;
}

struct TensorInfo {
    DType dtype = DT_UNKNOWN;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
    int shard = -1;
    std::vector<int64_t> shape;
};

struct ShardHeader {
    std::unordered_map<std::string, TensorInfo> tensors;
};

struct IndexData {
    std::unordered_map<std::string, int> name_to_shard;
    std::unordered_map<std::string, int> file_to_id;
    std::vector<std::string> shard_files;
};

static bool read_entire_file(const std::string& path, std::vector<char>& out) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    if (st.st_size < 0) { close(fd); return false; }
    out.resize((size_t)st.st_size);
    size_t got = 0;
    while (got < out.size()) {
        ssize_t r = read(fd, out.data() + got, out.size() - got);
        if (r <= 0) { close(fd); return false; }
        got += (size_t)r;
    }
    close(fd);
    return true;
}

static bool parse_index_file(const std::string& path, IndexData& idx) {
    std::vector<char> buf;
    if (!read_entire_file(path, buf)) return false;
    JCur j{buf.data(), buf.data() + buf.size()};
    if (!j.ch('{')) return false;
    j.ws();
    if (j.p < j.e && *j.p == '}') return false;
    while (true) {
        std::string key;
        if (!j.parse_str(key)) return false;
        if (!j.ch(':')) return false;
        if (key == "weight_map") {
            if (!j.ch('{')) return false;
            j.ws();
            if (j.p < j.e && *j.p == '}') {
                ++j.p;
            } else {
                while (true) {
                    std::string name, shard;
                    if (!j.parse_str(name)) return false;
                    if (!j.ch(':')) return false;
                    if (!j.parse_str(shard)) return false;
                    auto it = idx.file_to_id.find(shard);
                    int sid;
                    if (it == idx.file_to_id.end()) {
                        sid = (int)idx.shard_files.size();
                        idx.file_to_id.emplace(shard, sid);
                        idx.shard_files.push_back(shard);
                    } else {
                        sid = it->second;
                    }
                    idx.name_to_shard.emplace(std::move(name), sid);
                    j.ws();
                    if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
                    if (j.p < j.e && *j.p == '}') { ++j.p; break; }
                    return false;
                }
            }
        } else {
            if (!j.skip_value()) return false;
        }
        j.ws();
        if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
        if (j.p < j.e && *j.p == '}') { ++j.p; break; }
        return false;
    }
    return true;
}

static bool parse_shard_header_file(const std::string& path, int shard_id, ShardHeader& out) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    if (read(fd, &hlen, 8) != 8 || hlen == 0 || hlen > (1ull << 30)) {
        close(fd);
        return false;
    }
    std::string buf((size_t)hlen, '\0');
    size_t got = 0;
    while (got < buf.size()) {
        ssize_t r = read(fd, &buf[got], buf.size() - got);
        if (r <= 0) { close(fd); return false; }
        got += (size_t)r;
    }
    close(fd);

    JCur j{buf.data(), buf.data() + buf.size()};
    if (!j.ch('{')) return false;
    j.ws();
    if (j.p < j.e && *j.p == '}') { ++j.p; return true; }
    while (true) {
        std::string key;
        if (!j.parse_str(key)) return false;
        if (!j.ch(':')) return false;
        if (key == "__metadata__") {
            if (!j.skip_value()) return false;
        } else {
            if (!j.ch('{')) return false;
            TensorInfo ti;
            ti.shard = shard_id;
            bool have_off = false;
            j.ws();
            if (!(j.p < j.e && *j.p == '}')) {
                while (true) {
                    std::string f;
                    if (!j.parse_str(f)) return false;
                    if (!j.ch(':')) return false;
                    if (f == "dtype") {
                        std::string dt;
                        if (!j.parse_str(dt)) return false;
                        ti.dtype = parse_dtype(dt);
                    } else if (f == "shape") {
                        if (!j.ch('[')) return false;
                        j.ws();
                        if (!(j.p < j.e && *j.p == ']')) {
                            while (true) {
                                uint64_t v = 0;
                                if (!j.parse_u64(v)) return false;
                                ti.shape.push_back((int64_t)v);
                                j.ws();
                                if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
                                if (j.p < j.e && *j.p == ']') { ++j.p; break; }
                                return false;
                            }
                        } else {
                            ++j.p;
                        }
                    } else if (f == "data_offsets") {
                        if (!j.ch('[')) return false;
                        uint64_t a = 0, b = 0;
                        if (!j.parse_u64(a)) return false;
                        if (!j.ch(',')) return false;
                        if (!j.parse_u64(b)) return false;
                        if (!j.ch(']')) return false;
                        ti.file_offset = 8ull + hlen + a;
                        ti.nbytes = (b >= a) ? (b - a) : 0;
                        have_off = true;
                    } else {
                        if (!j.skip_value()) return false;
                    }
                    j.ws();
                    if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
                    if (j.p < j.e && *j.p == '}') { ++j.p; break; }
                    return false;
                }
            } else {
                ++j.p;
            }
            if (have_off) out.tensors.emplace(std::move(key), std::move(ti));
        }
        j.ws();
        if (j.p < j.e && *j.p == ',') { ++j.p; continue; }
        if (j.p < j.e && *j.p == '}') { ++j.p; break; }
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Slab bump arena (dry-run computes exact size; real pass allocates pointers)
// ----------------------------------------------------------------------------
struct Arena {
    uint8_t* base = nullptr;
    size_t off = 0;
    size_t cap = 0;
    bool dry = true;

    size_t bump(size_t n, size_t align) {
        if (align < 1) align = 1;
        size_t o = align_up_size(off, align);
        off = o + n;
        return o;
    }
    template <class T>
    T* alloc(size_t count, size_t align = 256) {
        size_t n = count * sizeof(T);
        size_t o = bump(n, align);
        if (dry) return nullptr;
        if (o + n > cap) return nullptr;
        return reinterpret_cast<T*>(base + o);
    }
};

enum class TaskKind : uint8_t { LINEAR = 0, STRIDED = 1, QUANT_HEAD = 2 };

struct Task {
    TaskKind kind = TaskKind::LINEAR;
    int shard = -1;
    uint64_t src_off = 0;
    uint64_t nbytes = 0;      // LINEAR
    uint32_t src_stride = 0;  // STRIDED
    uint32_t row_bytes = 0;   // STRIDED
    uint32_t rows = 0;        // STRIDED / QUANT_HEAD
    uint32_t valid_rows = 0;  // QUANT_HEAD
    int cols = 0;             // QUANT_HEAD
    uint8_t* dst = nullptr;
    uint8_t* dst_scale = nullptr;
    uint64_t read_span = 1;
};

struct ZeroFill {
    uint8_t* dst = nullptr;
    size_t nbytes = 0;
};

struct LtJob {
    const uint8_t* raw = nullptr;
    uint8_t* lt = nullptr;
    int rows = 0;
    int cols = 0;
};

struct LoadCtx {
    bool dry = true;
    bool ok = true;
    std::string err;
    int rank = 0;
    int num_layers = 0;
    bool load_mtp = true;
    const std::string* model_dir = nullptr;
    const IndexData* idx = nullptr;
    ResidentModelWeights* w = nullptr;
    Arena arena;
    std::vector<std::unique_ptr<ShardHeader>> headers;
    std::vector<std::vector<Task>> tasks;
    std::vector<ZeroFill> zero_fills;
    std::vector<LtJob> lt_jobs;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    int tp_size = 3;
    size_t slab_bytes = 0;
    double min_free_gib = 10.0;
};

static void set_ctx_error(LoadCtx& c, const std::string& msg) {
    std::lock_guard<std::mutex> lk(c.err_mu);
    if (c.err.empty()) c.err = msg;
    c.ok = false;
    c.failed.store(true);
}

static void set_worker_error(LoadCtx& c, const std::string& msg) {
    std::lock_guard<std::mutex> lk(c.err_mu);
    if (c.err.empty()) c.err = msg;
    c.ok = false;
    c.failed.store(true);
}

static const TensorInfo* get_tensor(LoadCtx& c, const std::string& name) {
    if (c.dry) return nullptr;
    if (!c.ok) return nullptr;
    auto it = c.idx->name_to_shard.find(name);
    if (it == c.idx->name_to_shard.end()) {
        set_ctx_error(c, "missing tensor in index: " + name);
        return nullptr;
    }
    int sid = it->second;
    if (sid < 0 || sid >= (int)c.headers.size()) {
        set_ctx_error(c, "bad shard id for: " + name);
        return nullptr;
    }
    if (!c.headers[sid]) {
        std::string path = *c.model_dir + "/" + c.idx->shard_files[sid];
        auto hdr = std::unique_ptr<ShardHeader>(new ShardHeader());
        if (!parse_shard_header_file(path, sid, *hdr)) {
            set_ctx_error(c, "failed parsing safetensors header: " + path);
            return nullptr;
        }
        c.headers[sid] = std::move(hdr);
    }
    auto jt = c.headers[sid]->tensors.find(name);
    if (jt == c.headers[sid]->tensors.end()) {
        set_ctx_error(c, "tensor not present in shard header: " + name);
        return nullptr;
    }
    return &jt->second;
}

// ----------------------------------------------------------------------------
// Task emission
// ----------------------------------------------------------------------------
static const uint64_t kMaxTaskBytes = 4ull << 20; // 4 MiB per linear/strided task

static void emit_linear_task(LoadCtx& c, const TensorInfo& ti, uint8_t* dst,
                             uint64_t src_rel, uint64_t nbytes) {
    if (c.dry) return;
    uint64_t done = 0;
    while (done < nbytes) {
        uint64_t chunk = std::min<uint64_t>(kMaxTaskBytes, nbytes - done);
        Task t;
        t.kind = TaskKind::LINEAR;
        t.shard = ti.shard;
        t.src_off = ti.file_offset + src_rel + done;
        t.nbytes = chunk;
        t.dst = dst + done;
        t.read_span = chunk;
        c.tasks[ti.shard].push_back(t);
        done += chunk;
    }
}

static void emit_strided_task(LoadCtx& c, const TensorInfo& ti, uint8_t* dst,
                              uint64_t src_rel, uint32_t src_stride,
                              uint32_t row_bytes, uint32_t rows) {
    if (c.dry) return;
    if (row_bytes == 0 || rows == 0) return;
    uint32_t max_rows = (uint32_t)(kMaxTaskBytes / row_bytes);
    if (max_rows < 1) max_rows = 1;
    uint32_t done = 0;
    while (done < rows) {
        uint32_t chunk = std::min<uint32_t>(max_rows, rows - done);
        Task t;
        t.kind = TaskKind::STRIDED;
        t.shard = ti.shard;
        t.src_off = ti.file_offset + src_rel + (uint64_t)done * src_stride;
        t.src_stride = src_stride;
        t.row_bytes = row_bytes;
        t.rows = chunk;
        t.dst = dst + (size_t)done * row_bytes;
        t.read_span = (uint64_t)chunk * src_stride;
        c.tasks[ti.shard].push_back(t);
        done += chunk;
    }
}

static bool copy_full_tensor(LoadCtx& c, const std::string& name, uint8_t* dst,
                             uint64_t expected_bytes) {
    if (c.dry) return true;
    const TensorInfo* ti = get_tensor(c, name);
    if (!ti) return false;
    if (ti->nbytes != expected_bytes) {
        set_ctx_error(c, "shape/size mismatch for " + name + " expected=" +
                             std::to_string(expected_bytes) + " got=" +
                             std::to_string(ti->nbytes));
        return false;
    }
    emit_linear_task(c, *ti, dst, 0, expected_bytes);
    return true;
}

static bool copy_linear_slice(LoadCtx& c, const std::string& name,
                              uint64_t expected_total, uint64_t src_rel,
                              uint64_t nbytes, uint8_t* dst) {
    if (c.dry) return true;
    const TensorInfo* ti = get_tensor(c, name);
    if (!ti) return false;
    if (ti->nbytes != expected_total || src_rel + nbytes > expected_total) {
        set_ctx_error(c, "linear slice mismatch for " + name);
        return false;
    }
    emit_linear_task(c, *ti, dst, src_rel, nbytes);
    return true;
}

static bool copy_strided_slice(LoadCtx& c, const std::string& name,
                               uint64_t expected_total, uint64_t src_rel,
                               uint32_t src_stride, uint32_t row_bytes,
                               uint32_t rows, uint8_t* dst) {
    if (c.dry) return true;
    const TensorInfo* ti = get_tensor(c, name);
    if (!ti) return false;
    uint64_t max_end = src_rel + (uint64_t)(rows - 1) * src_stride + row_bytes;
    if (rows == 0 || row_bytes == 0 || ti->nbytes != expected_total || max_end > expected_total) {
        set_ctx_error(c, "strided slice mismatch for " + name);
        return false;
    }
    emit_strided_task(c, *ti, dst, src_rel, src_stride, row_bytes, rows);
    return true;
}

// ----------------------------------------------------------------------------
// Host FP8 quantization for lm_head_tp (E4M3FN + UE8M0 pow2_ceil(amax/448))
// ----------------------------------------------------------------------------
static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint8_t host_float_to_e4m3fn(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t ab = u & 0x7fffffffu;
    if (ab >= 0x43e00000u) return (uint8_t)(sign | 0x7eu); // saturate to 448
    uint32_t exp = (ab >> 23) & 0xffu;
    if (exp == 0u) return (uint8_t)sign;
    int unb = (int)exp - 127;
    if (unb >= -6) {
        int ef = unb + 7;
        uint32_t m = (ab >> 20) & 7u;
        uint32_t rem = ab & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
            ++m;
            if (m == 8u) { m = 0u; ++ef; }
        }
        if (ef > 15 || (ef == 15 && m == 7u)) return (uint8_t)(sign | 0x7eu);
        uint32_t code = ((uint32_t)ef << 3) | m;
        if (code > 0x7eu) code = 0x7eu;
        return (uint8_t)(sign | code);
    }
    if (unb < -10) return (uint8_t)sign;
    float ax;
    memcpy(&ax, &ab, 4);
    float t = ax * 512.0f;
    int m = (int)lrintf(t);
    if (m <= 0) return (uint8_t)sign;
    if (m > 7) m = 8;
    return (uint8_t)(sign | (uint32_t)m);
}

static void quantize_head_cpu(const uint8_t* src_u8, int valid_rows, int rows, int cols,
                              uint8_t* dst_w, uint8_t* dst_s) {
    const int ncb = cols >> 5;
    float amax[256];
    float invs[256];
    const float inv_max_val = 1.0f / 448.0f;
    for (int band = 0; band < (rows >> 5); ++band) {
        for (int bi = 0; bi < ncb; ++bi) amax[bi] = 0.0f;
        int vr = valid_rows - band * 32;
        if (vr > 32) vr = 32;
        if (vr < 0) vr = 0;
        for (int r = 0; r < vr; ++r) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(
                src_u8 + (size_t)(band * 32 + r) * (size_t)cols * 2);
            for (int c = 0; c < cols; ++c) {
                float f = bf16_bits_to_f32(row[c]);
                float a = fabsf(f);
                int bi = c >> 5;
                if (a > amax[bi]) amax[bi] = a;
            }
        }
        for (int bi = 0; bi < ncb; ++bi) {
            float s = fmaxf(amax[bi], 1e-30f) * inv_max_val;
            uint32_t bits;
            memcpy(&bits, &s, 4);
            int exp_u = (int)((bits >> 23) & 0xffu) + (((bits & 0x7fffffu) != 0u) ? 1 : 0);
            if (exp_u < 0) exp_u = 0;
            if (exp_u > 254) exp_u = 254;
            dst_s[(size_t)band * ncb + bi] = (uint8_t)exp_u;
            float sf;
            if (exp_u == 0) {
                uint32_t ub = 0x00400000u;
                memcpy(&sf, &ub, 4);
            } else {
                uint32_t ub = ((uint32_t)exp_u) << 23;
                memcpy(&sf, &ub, 4);
            }
            invs[bi] = 1.0f / sf;
        }
        for (int r = 0; r < 32; ++r) {
            uint8_t* drow = dst_w + (size_t)(band * 32 + r) * (size_t)cols;
            if (r < vr) {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(
                    src_u8 + (size_t)(band * 32 + r) * (size_t)cols * 2);
                for (int c = 0; c < cols; ++c) {
                    float q = bf16_bits_to_f32(row[c]) * invs[c >> 5];
                    drow[c] = host_float_to_e4m3fn(q);
                }
            } else {
                memset(drow, 0, (size_t)cols);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Worker contexts and 16-thread shard processing
// ----------------------------------------------------------------------------
struct WorkerCtx {
    cudaStream_t streams[2] = {nullptr, nullptr};
    uint8_t* pins[2] = {nullptr, nullptr};
    size_t pin_size = 0;
};

static bool pread_full_fd(int fd, uint8_t* dst, size_t n, uint64_t off) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, dst + got, n - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
    return true;
}

static void worker_run_segment(LoadCtx* c, WorkerCtx* w,
                               const std::vector<Task>* tasks,
                               size_t begin, size_t end,
                               int shard_fd,
                               const uint8_t* map_base, uint64_t map_size) {
    int slot = 0;
    bool busy[2] = {false, false};
    bool local_err = false;
    std::vector<uint8_t> strided_buf(16ull << 20);
    for (size_t i = begin; i < end; ++i) {
        if (c->failed.load(std::memory_order_relaxed)) break;
        if (busy[slot]) {
            cudaError_t e = cudaStreamSynchronize(w->streams[slot]);
            if (e != cudaSuccess) {
                set_worker_error(*c, std::string("worker stream sync: ") + cudaGetErrorString(e));
                local_err = true;
                break;
            }
            busy[slot] = false;
        }
        const Task& t = (*tasks)[i];
        uint8_t* pin = w->pins[slot];
        cudaError_t ce = cudaSuccess;
        if (t.kind == TaskKind::LINEAR) {
            if (t.nbytes > w->pin_size || t.src_off + t.nbytes > map_size) {
                set_worker_error(*c, "linear task bounds/pin overflow");
                local_err = true;
                break;
            }
            if (!pread_full_fd(shard_fd, pin, (size_t)t.nbytes, t.src_off)) {
                set_worker_error(*c, "linear task pread failed");
                local_err = true;
                break;
            }
            ce = cudaMemcpyAsync(t.dst, pin, (size_t)t.nbytes,
                                 cudaMemcpyHostToDevice, w->streams[slot]);
        } else if (t.kind == TaskKind::STRIDED) {
            size_t total = (size_t)t.rows * t.row_bytes;
            if (total > w->pin_size || t.rows == 0) {
                set_worker_error(*c, "strided task pin overflow");
                local_err = true;
                break;
            }
            uint64_t span = (uint64_t)(t.rows - 1) * t.src_stride + t.row_bytes;
            uint64_t max_end = t.src_off + span;
            if (max_end > map_size) {
                set_worker_error(*c, "strided task out of mmap bounds");
                local_err = true;
                break;
            }
            const uint8_t* sbase = map_base + t.src_off;
            if (span <= strided_buf.size()) {
                if (!pread_full_fd(shard_fd, strided_buf.data(), (size_t)span, t.src_off)) {
                    set_worker_error(*c, "strided task pread failed");
                    local_err = true;
                    break;
                }
                sbase = strided_buf.data();
            }
            uint8_t* outp = pin;
            for (uint32_t r = 0; r < t.rows; ++r) {
                memcpy(outp, sbase + (uint64_t)r * t.src_stride, t.row_bytes);
                outp += t.row_bytes;
            }
            ce = cudaMemcpyAsync(t.dst, pin, total, cudaMemcpyHostToDevice, w->streams[slot]);
        } else {
            size_t wbytes = (size_t)t.rows * (size_t)t.cols;
            size_t sbytes = (size_t)(t.rows / 32) * (size_t)(t.cols / 32);
            if (t.rows == 0 || (t.rows % 32) != 0 || wbytes + sbytes > w->pin_size) {
                set_worker_error(*c, "quant head task size error");
                local_err = true;
                break;
            }
            const uint8_t* src = nullptr;
            if (t.valid_rows > 0) {
                uint64_t need = (uint64_t)t.valid_rows * (uint64_t)t.cols * 2ull;
                if (t.src_off + need > map_size) {
                    set_worker_error(*c, "quant head task out of mmap bounds");
                    local_err = true;
                    break;
                }
                src = map_base + t.src_off;
            }
            quantize_head_cpu(src, (int)t.valid_rows, (int)t.rows, t.cols, pin, pin + wbytes);
            ce = cudaMemcpyAsync(t.dst, pin, wbytes, cudaMemcpyHostToDevice, w->streams[slot]);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(t.dst_scale, pin + wbytes, sbytes,
                                     cudaMemcpyHostToDevice, w->streams[slot]);
            }
        }
        if (ce != cudaSuccess) {
            set_worker_error(*c, std::string("cudaMemcpyAsync: ") + cudaGetErrorString(ce));
            local_err = true;
            break;
        }
        busy[slot] = true;
        slot ^= 1;
    }
    for (int k = 0; k < 2; ++k) {
        if (busy[k]) {
            cudaError_t e = cudaStreamSynchronize(w->streams[k]);
            if (e != cudaSuccess && !local_err) {
                set_worker_error(*c, std::string("worker final sync: ") + cudaGetErrorString(e));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Per-layer planning / loading
// ----------------------------------------------------------------------------
static Fp8Block32Mat alloc_fp8_mat(LoadCtx& c, int rows, int cols) {
    Fp8Block32Mat m;
    m.rows = rows;
    m.cols = cols;
    size_t wbytes = (size_t)rows * (size_t)cols;
    int sr = (rows + 31) / 32;
    int sc = cols / 32;
    size_t sbytes = (size_t)sr * (size_t)sc;
    size_t ltbytes = Fp8GemmWorkspace::lt_packed_scale_bytes(rows, cols);
    uint8_t* w = c.arena.alloc<uint8_t>(wbytes, 256);
    uint8_t* s = c.arena.alloc<uint8_t>(sbytes, 256);
    uint8_t* lt = ltbytes ? c.arena.alloc<uint8_t>(ltbytes, 256) : nullptr;
    if (!c.dry) {
        if (!w || !s || (ltbytes && !lt)) {
            set_ctx_error(c, "arena overflow allocating fp8 mat");
        }
        m.weight = w;
        m.scale = s;
        m.lt_scale = lt;
        if (ltbytes && lt) {
            c.lt_jobs.push_back(LtJob{s, lt, rows, cols});
        }
    }
    return m;
}

static bool load_layer(LoadCtx& c, int layer_idx, const std::string& pfx,
                       int num_experts, int topk) {
    const int rank = c.rank;
    const int tp_size = c.tp_size;
    const int moe_inter_tp = tp_moe_inter(tp_size);
    const int groups_start = tp_o_groups_start(rank, tp_size);
    const int groups_count = tp_o_groups_count(rank, tp_size);
    const int heads_start = tp_heads_start(rank, tp_size);
    const int heads_count = tp_heads_count(rank, tp_size);

    LayerWeights L{};

    // --- Norms ---
    __nv_bfloat16* attn_norm = c.arena.alloc<__nv_bfloat16>(HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, pfx + "attn_norm.weight", (uint8_t*)attn_norm,
                          (uint64_t)HIDDEN_DIM * 2)) return false;
    __nv_bfloat16* ffn_norm = c.arena.alloc<__nv_bfloat16>(HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, pfx + "ffn_norm.weight", (uint8_t*)ffn_norm,
                          (uint64_t)HIDDEN_DIM * 2)) return false;
    L.attn_norm = attn_norm;
    L.ffn_norm = ffn_norm;

    // --- mHC ---
    const size_t hc_fn_elems = (size_t)HC_MIX_DIM * (size_t)HC_FLAT_DIM;
    float* hc_attn_fn = c.arena.alloc<float>(hc_fn_elems, 256);
    if (!copy_full_tensor(c, pfx + "hc_attn_fn", (uint8_t*)hc_attn_fn,
                          (uint64_t)hc_fn_elems * 4)) return false;
    float* hc_attn_base = c.arena.alloc<float>(HC_MIX_DIM, 256);
    if (!copy_full_tensor(c, pfx + "hc_attn_base", (uint8_t*)hc_attn_base,
                          (uint64_t)HC_MIX_DIM * 4)) return false;
    float* hc_attn_scale = c.arena.alloc<float>(3, 256);
    if (!copy_full_tensor(c, pfx + "hc_attn_scale", (uint8_t*)hc_attn_scale, 12)) return false;
    float* hc_ffn_fn = c.arena.alloc<float>(hc_fn_elems, 256);
    if (!copy_full_tensor(c, pfx + "hc_ffn_fn", (uint8_t*)hc_ffn_fn,
                          (uint64_t)hc_fn_elems * 4)) return false;
    float* hc_ffn_base = c.arena.alloc<float>(HC_MIX_DIM, 256);
    if (!copy_full_tensor(c, pfx + "hc_ffn_base", (uint8_t*)hc_ffn_base,
                          (uint64_t)HC_MIX_DIM * 4)) return false;
    float* hc_ffn_scale = c.arena.alloc<float>(3, 256);
    if (!copy_full_tensor(c, pfx + "hc_ffn_scale", (uint8_t*)hc_ffn_scale, 12)) return false;
    L.mhc.hc_attn_fn = hc_attn_fn;
    L.mhc.hc_attn_base = hc_attn_base;
    L.mhc.hc_attn_scale = hc_attn_scale;
    L.mhc.hc_ffn_fn = hc_ffn_fn;
    L.mhc.hc_ffn_base = hc_ffn_base;
    L.mhc.hc_ffn_scale = hc_ffn_scale;

    // --- Attention ---
    float* attn_sink = c.arena.alloc<float>(heads_count, 256);
    if (!copy_linear_slice(c, pfx + "attn.attn_sink", 64ull * 4,
                           (uint64_t)heads_start * 4,
                           (uint64_t)heads_count * 4, (uint8_t*)attn_sink)) return false;
    L.attn.attn_sink = attn_sink;

    // Fused [wq_a (1280); wkv (512)] -> [1792, 5120] FP8 (both 128-row aligned, so lt_scale & sub-views are exact!)
    Fp8Block32Mat wqkv_a = alloc_fp8_mat(c, Q_LORA_RANK + HEAD_DIM, HIDDEN_DIM);
    const size_t wqa_w_bytes = (size_t)Q_LORA_RANK * HIDDEN_DIM;
    const size_t wqa_s_bytes = (size_t)(Q_LORA_RANK / 32) * (HIDDEN_DIM / 32);
    const size_t wqa_lt_bytes = Fp8GemmWorkspace::lt_packed_scale_bytes(Q_LORA_RANK, HIDDEN_DIM);
    if (!copy_full_tensor(c, pfx + "attn.wq_a.weight",
                          wqkv_a.weight ? const_cast<uint8_t*>(wqkv_a.weight) : nullptr,
                          (uint64_t)wqa_w_bytes)) return false;
    if (!copy_full_tensor(c, pfx + "attn.wq_a.scale",
                          wqkv_a.scale ? const_cast<uint8_t*>(wqkv_a.scale) : nullptr,
                          (uint64_t)wqa_s_bytes)) return false;
    if (!copy_full_tensor(c, pfx + "attn.wkv.weight",
                          wqkv_a.weight ? const_cast<uint8_t*>(wqkv_a.weight) + wqa_w_bytes : nullptr,
                          (uint64_t)HEAD_DIM * HIDDEN_DIM)) return false;
    if (!copy_full_tensor(c, pfx + "attn.wkv.scale",
                          wqkv_a.scale ? const_cast<uint8_t*>(wqkv_a.scale) + wqa_s_bytes : nullptr,
                          (uint64_t)(HEAD_DIM / 32) * (HIDDEN_DIM / 32))) return false;
    L.attn.wqkv_a = wqkv_a;
    L.attn.wq_a = Fp8Block32Mat{wqkv_a.weight, wqkv_a.scale, wqkv_a.lt_scale, Q_LORA_RANK, HIDDEN_DIM};
    L.attn.wkv  = Fp8Block32Mat{
        wqkv_a.weight ? wqkv_a.weight + wqa_w_bytes : nullptr,
        wqkv_a.scale  ? wqkv_a.scale  + wqa_s_bytes : nullptr,
        wqkv_a.lt_scale ? wqkv_a.lt_scale + wqa_lt_bytes : nullptr,
        HEAD_DIM, HIDDEN_DIM};

    __nv_bfloat16* q_norm = c.arena.alloc<__nv_bfloat16>(Q_LORA_RANK, 256);
    if (!copy_full_tensor(c, pfx + "attn.q_norm.weight", (uint8_t*)q_norm,
                          (uint64_t)Q_LORA_RANK * 2)) return false;
    L.attn.q_norm = q_norm;

    const int wqb_rows = heads_count * HEAD_DIM;
    Fp8Block32Mat wq_b = alloc_fp8_mat(c, wqb_rows, Q_LORA_RANK);
    {
        uint64_t row_start = (uint64_t)heads_start * HEAD_DIM;
        if (!copy_linear_slice(c, pfx + "attn.wq_b.weight",
                               (uint64_t)NUM_HEADS * HEAD_DIM * Q_LORA_RANK,
                               row_start * Q_LORA_RANK,
                               (uint64_t)wqb_rows * Q_LORA_RANK,
                               (uint8_t*)wq_b.weight)) return false;
        uint64_t scale_row_start = row_start / 32;
        if (!copy_linear_slice(c, pfx + "attn.wq_b.scale",
                               (uint64_t)((NUM_HEADS * HEAD_DIM) / 32) * (Q_LORA_RANK / 32),
                               scale_row_start * (Q_LORA_RANK / 32),
                               (uint64_t)(wqb_rows / 32) * (Q_LORA_RANK / 32),
                               (uint8_t*)wq_b.scale)) return false;
    }
    L.attn.wq_b = wq_b;

    __nv_bfloat16* kv_norm = c.arena.alloc<__nv_bfloat16>(HEAD_DIM, 256);
    if (!copy_full_tensor(c, pfx + "attn.kv_norm.weight", (uint8_t*)kv_norm,
                          (uint64_t)HEAD_DIM * 2)) return false;
    L.attn.kv_norm = kv_norm;

    const int woa_rows = groups_count * O_LORA_RANK;
    Fp8Block32Mat wo_a = alloc_fp8_mat(c, woa_rows, (NUM_HEADS * HEAD_DIM) / O_GROUPS);
    {
        uint64_t row_start = (uint64_t)groups_start * O_LORA_RANK;
        uint64_t cols = (NUM_HEADS * HEAD_DIM) / O_GROUPS; // 4096
        if (!copy_linear_slice(c, pfx + "attn.wo_a.weight",
                               (uint64_t)O_GROUPS * O_LORA_RANK * cols,
                               row_start * cols,
                               (uint64_t)woa_rows * cols,
                               (uint8_t*)wo_a.weight)) return false;
        uint64_t scale_row_start = row_start / 32;
        if (!copy_linear_slice(c, pfx + "attn.wo_a.scale",
                               (uint64_t)((O_GROUPS * O_LORA_RANK) / 32) * (cols / 32),
                               scale_row_start * (cols / 32),
                               (uint64_t)(woa_rows / 32) * (cols / 32),
                               (uint8_t*)wo_a.scale)) return false;
    }
    L.attn.wo_a = wo_a;

    const int wob_cols = groups_count * O_LORA_RANK;
    Fp8Block32Mat wo_b = alloc_fp8_mat(c, HIDDEN_DIM, wob_cols);
    {
        uint64_t col_start = (uint64_t)groups_start * O_LORA_RANK;
        uint64_t src_cols = (uint64_t)O_GROUPS * O_LORA_RANK; // 8192
        if (!copy_strided_slice(c, pfx + "attn.wo_b.weight",
                                (uint64_t)HIDDEN_DIM * src_cols,
                                col_start, (uint32_t)src_cols,
                                (uint32_t)wob_cols, (uint32_t)HIDDEN_DIM,
                                (uint8_t*)wo_b.weight)) return false;
        uint64_t sc_start = col_start / 32;
        uint64_t src_sc_cols = src_cols / 32; // 256
        if (!copy_strided_slice(c, pfx + "attn.wo_b.scale",
                                (uint64_t)(HIDDEN_DIM / 32) * src_sc_cols,
                                sc_start, (uint32_t)src_sc_cols,
                                (uint32_t)(wob_cols / 32), (uint32_t)(HIDDEN_DIM / 32),
                                (uint8_t*)wo_b.scale)) return false;
    }
    L.attn.wo_b = wo_b;

    // --- Compressor & layer compress_ratio (must be set on ALL layers, not just kv_source!) ---
    L.attn.compress_ratio = layer_compress_ratio(layer_idx);
    if (layer_is_kv_source(layer_idx)) {
        int ratio = L.attn.compress_ratio;
        L.attn.has_compressor = true;
        __nv_bfloat16* comp_norm = c.arena.alloc<__nv_bfloat16>(HEAD_DIM, 256);
        if (!copy_full_tensor(c, pfx + "attn.compressor.norm.weight",
                              (uint8_t*)comp_norm, (uint64_t)HEAD_DIM * 2)) return false;
        __nv_bfloat16* comp_wkv = c.arena.alloc<__nv_bfloat16>((size_t)HEAD_DIM * HIDDEN_DIM, 256);
        if (!copy_full_tensor(c, pfx + "attn.compressor.wkv.weight",
                              (uint8_t*)comp_wkv,
                              (uint64_t)HEAD_DIM * HIDDEN_DIM * 2)) return false;
        L.attn.comp_norm = comp_norm;
        L.attn.comp_wkv = comp_wkv;
        if (ratio > 1) {
            __nv_bfloat16* comp_wgate =
                c.arena.alloc<__nv_bfloat16>((size_t)HEAD_DIM * HIDDEN_DIM, 256);
            if (!copy_full_tensor(c, pfx + "attn.compressor.wgate.weight",
                                  (uint8_t*)comp_wgate,
                                  (uint64_t)HEAD_DIM * HIDDEN_DIM * 2)) return false;
            L.attn.comp_wgate = comp_wgate;
        } else {
            L.attn.comp_wgate = nullptr;
        }
    }

    // --- Indexer ---
    if (layer_is_index_source(layer_idx)) {
        L.attn.has_indexer = true;
        bool owns_k = layer_is_kv_source(layer_idx);
        L.attn.owns_index_k = owns_k;
        Fp8Block32Mat idx_wq_b = alloc_fp8_mat(c, INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK);
        if (!copy_full_tensor(c, pfx + "attn.indexer.wq_b.weight",
                              (uint8_t*)idx_wq_b.weight,
                              (uint64_t)INDEX_HEADS * INDEX_HEAD_DIM * Q_LORA_RANK)) return false;
        if (!copy_full_tensor(c, pfx + "attn.indexer.wq_b.scale",
                              (uint8_t*)idx_wq_b.scale,
                              (uint64_t)((INDEX_HEADS * INDEX_HEAD_DIM) / 32) *
                                  (Q_LORA_RANK / 32))) return false;
        L.attn.idx_wq_b = idx_wq_b;
        __nv_bfloat16* idx_wp = c.arena.alloc<__nv_bfloat16>((size_t)INDEX_HEADS * HIDDEN_DIM, 256);
        if (!copy_full_tensor(c, pfx + "attn.indexer.weights_proj.weight",
                              (uint8_t*)idx_wp,
                              (uint64_t)INDEX_HEADS * HIDDEN_DIM * 2)) return false;
        L.attn.idx_weights_proj = idx_wp;
        if (owns_k) {
            __nv_bfloat16* idx_wk = c.arena.alloc<__nv_bfloat16>((size_t)INDEX_HEAD_DIM * HEAD_DIM, 256);
            if (!copy_full_tensor(c, pfx + "attn.indexer.wk.weight",
                                  (uint8_t*)idx_wk,
                                  (uint64_t)INDEX_HEAD_DIM * HEAD_DIM * 2)) return false;
            __nv_bfloat16* idx_kn = c.arena.alloc<__nv_bfloat16>(INDEX_HEAD_DIM, 256);
            if (!copy_full_tensor(c, pfx + "attn.indexer.k_norm.weight",
                                  (uint8_t*)idx_kn,
                                  (uint64_t)INDEX_HEAD_DIM * 2)) return false;
            L.attn.idx_wk = idx_wk;
            L.attn.idx_k_norm = idx_kn;
        }
    }

    // --- MoE ---
    L.moe.num_experts = num_experts;
    L.moe.topk = topk;
    __nv_bfloat16* gate_w = c.arena.alloc<__nv_bfloat16>((size_t)num_experts * HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, pfx + "ffn.gate.weight", (uint8_t*)gate_w,
                          (uint64_t)num_experts * HIDDEN_DIM * 2)) return false;
    float* gate_b = c.arena.alloc<float>(num_experts, 256);
    if (!copy_full_tensor(c, pfx + "ffn.gate.bias", (uint8_t*)gate_b,
                          (uint64_t)num_experts * 4)) return false;
    float* gate_bvl = c.arena.alloc<float>(num_experts, 256);
    if (!copy_full_tensor(c, pfx + "ffn.gate.bias_vl", (uint8_t*)gate_bvl,
                          (uint64_t)num_experts * 4)) return false;
    L.moe.gate_weight = gate_w;
    L.moe.gate_bias = gate_b;
    L.moe.gate_bias_vl = gate_bvl;

    // shared experts: fused [shared_w1; shared_w3] -> [2*moe_inter_tp, 5120] FP8 (both 768 and 576 keep 2*I % 128 == 0!)
    const uint64_t sh_w_full_bytes = (uint64_t)MOE_INTER_DIM * HIDDEN_DIM;
    const uint64_t sh_s_full_bytes = (uint64_t)(MOE_INTER_DIM / 32) * (HIDDEN_DIM / 32);
    const size_t sh_tp_w_bytes = (size_t)moe_inter_tp * HIDDEN_DIM;
    const size_t sh_tp_s_bytes = (size_t)(moe_inter_tp / 32) * (HIDDEN_DIM / 32);
    const size_t sh_tp_lt_bytes = Fp8GemmWorkspace::lt_packed_scale_bytes(moe_inter_tp, HIDDEN_DIM);
    Fp8Block32Mat shared_w13 = alloc_fp8_mat(c, 2 * moe_inter_tp, HIDDEN_DIM);
    if (!copy_linear_slice(c, pfx + "ffn.shared_experts.w1.weight",
                           sh_w_full_bytes,
                           (uint64_t)rank * sh_tp_w_bytes,
                           (uint64_t)sh_tp_w_bytes,
                           shared_w13.weight ? const_cast<uint8_t*>(shared_w13.weight) : nullptr)) return false;
    if (!copy_linear_slice(c, pfx + "ffn.shared_experts.w1.scale",
                           sh_s_full_bytes,
                           (uint64_t)rank * sh_tp_s_bytes,
                           (uint64_t)sh_tp_s_bytes,
                           shared_w13.scale ? const_cast<uint8_t*>(shared_w13.scale) : nullptr)) return false;
    if (!copy_linear_slice(c, pfx + "ffn.shared_experts.w3.weight",
                           sh_w_full_bytes,
                           (uint64_t)rank * sh_tp_w_bytes,
                           (uint64_t)sh_tp_w_bytes,
                           shared_w13.weight ? const_cast<uint8_t*>(shared_w13.weight) + sh_tp_w_bytes : nullptr)) return false;
    if (!copy_linear_slice(c, pfx + "ffn.shared_experts.w3.scale",
                           sh_s_full_bytes,
                           (uint64_t)rank * sh_tp_s_bytes,
                           (uint64_t)sh_tp_s_bytes,
                           shared_w13.scale ? const_cast<uint8_t*>(shared_w13.scale) + sh_tp_s_bytes : nullptr)) return false;
    L.moe.shared_w13 = shared_w13;
    L.moe.shared_w1  = Fp8Block32Mat{shared_w13.weight, shared_w13.scale, shared_w13.lt_scale, moe_inter_tp, HIDDEN_DIM};
    L.moe.shared_w3  = Fp8Block32Mat{
        shared_w13.weight ? shared_w13.weight + sh_tp_w_bytes : nullptr,
        shared_w13.scale  ? shared_w13.scale  + sh_tp_s_bytes : nullptr,
        (shared_w13.lt_scale && (moe_inter_tp % 128 == 0)) ? shared_w13.lt_scale + sh_tp_lt_bytes : nullptr,
        moe_inter_tp, HIDDEN_DIM};

    Fp8Block32Mat shared_w2 = alloc_fp8_mat(c, HIDDEN_DIM, moe_inter_tp);
    if (!copy_strided_slice(c, pfx + "ffn.shared_experts.w2.weight",
                            (uint64_t)HIDDEN_DIM * MOE_INTER_DIM,
                            (uint64_t)rank * moe_inter_tp,
                            (uint32_t)MOE_INTER_DIM,
                            (uint32_t)moe_inter_tp,
                            (uint32_t)HIDDEN_DIM,
                            (uint8_t*)shared_w2.weight)) return false;
    if (!copy_strided_slice(c, pfx + "ffn.shared_experts.w2.scale",
                            (uint64_t)(HIDDEN_DIM / 32) * (MOE_INTER_DIM / 32),
                            (uint64_t)rank * (moe_inter_tp / 32),
                            (uint32_t)(MOE_INTER_DIM / 32),
                            (uint32_t)(moe_inter_tp / 32),
                            (uint32_t)(HIDDEN_DIM / 32),
                            (uint8_t*)shared_w2.scale)) return false;
    L.moe.shared_w2 = shared_w2;

    // routed MXFP4 experts (all E packed contiguously into one layer allocation each)
    const size_t per_w = (size_t)moe_inter_tp * (HIDDEN_DIM / 2);
    const size_t per_ws = (size_t)moe_inter_tp * (HIDDEN_DIM / 32);
    const size_t per_w2 = (size_t)HIDDEN_DIM * (moe_inter_tp / 2);
    const size_t per_w2s = (size_t)HIDDEN_DIM * (moe_inter_tp / 32);
    Mxfp4LayerExperts routed;
    routed.num_experts = num_experts;
    routed.inter_dim = moe_inter_tp;
    routed.hidden_dim = HIDDEN_DIM;
    uint8_t* w1w = c.arena.alloc<uint8_t>((size_t)num_experts * per_w, 256);
    uint8_t* w1s = c.arena.alloc<uint8_t>((size_t)num_experts * per_ws, 256);
    uint8_t* w3w = c.arena.alloc<uint8_t>((size_t)num_experts * per_w, 256);
    uint8_t* w3s = c.arena.alloc<uint8_t>((size_t)num_experts * per_ws, 256);
    uint8_t* w2w = c.arena.alloc<uint8_t>((size_t)num_experts * per_w2, 256);
    uint8_t* w2s = c.arena.alloc<uint8_t>((size_t)num_experts * per_w2s, 256);
    routed.w1_weight = w1w;
    routed.w1_scale = w1s;
    routed.w3_weight = w3w;
    routed.w3_scale = w3s;
    routed.w2_weight = w2w;
    routed.w2_scale = w2s;
    if (!c.dry) {
        if (!w1w || !w1s || !w3w || !w3s || !w2w || !w2s) {
            set_ctx_error(c, "arena overflow allocating routed experts");
            return false;
        }
    }
    const uint64_t full_w1_bytes = (uint64_t)MOE_INTER_DIM * (HIDDEN_DIM / 2);
    const uint64_t full_w1s_bytes = (uint64_t)MOE_INTER_DIM * (HIDDEN_DIM / 32);
    const uint64_t full_w2_bytes = (uint64_t)HIDDEN_DIM * (MOE_INTER_DIM / 2);
    const uint64_t full_w2s_bytes = (uint64_t)HIDDEN_DIM * (MOE_INTER_DIM / 32);
    for (int e = 0; e < num_experts; ++e) {
        char nb[192];
        snprintf(nb, sizeof(nb), "%sffn.experts.%d.w1.weight", pfx.c_str(), e);
        if (!copy_linear_slice(c, nb, full_w1_bytes,
                               (uint64_t)rank * moe_inter_tp * (HIDDEN_DIM / 2),
                               per_w, w1w + (size_t)e * per_w)) return false;
        snprintf(nb, sizeof(nb), "%sffn.experts.%d.w1.scale", pfx.c_str(), e);
        if (!copy_linear_slice(c, nb, full_w1s_bytes,
                               (uint64_t)rank * moe_inter_tp * (HIDDEN_DIM / 32),
                               per_ws, w1s + (size_t)e * per_ws)) return false;
        snprintf(nb, sizeof(nb), "%sffn.experts.%d.w3.weight", pfx.c_str(), e);
        if (!copy_linear_slice(c, nb, full_w1_bytes,
                               (uint64_t)rank * moe_inter_tp * (HIDDEN_DIM / 2),
                               per_w, w3w + (size_t)e * per_w)) return false;
        snprintf(nb, sizeof(nb), "%sffn.experts.%d.w3.scale", pfx.c_str(), e);
        if (!copy_linear_slice(c, nb, full_w1s_bytes,
                               (uint64_t)rank * moe_inter_tp * (HIDDEN_DIM / 32),
                               per_ws, w3s + (size_t)e * per_ws)) return false;
        snprintf(nb, sizeof(nb), "%sffn.experts.%d.w2.weight", pfx.c_str(), e);
        if (!copy_strided_slice(c, nb, full_w2_bytes,
                                (uint64_t)rank * (moe_inter_tp / 2),
                                (uint32_t)(MOE_INTER_DIM / 2),
                                (uint32_t)(moe_inter_tp / 2),
                                (uint32_t)HIDDEN_DIM,
                                w2w + (size_t)e * per_w2)) return false;
        snprintf(nb, sizeof(nb), "%sffn.experts.%d.w2.scale", pfx.c_str(), e);
        if (!copy_strided_slice(c, nb, full_w2s_bytes,
                                (uint64_t)rank * (moe_inter_tp / 32),
                                (uint32_t)(MOE_INTER_DIM / 32),
                                (uint32_t)(moe_inter_tp / 32),
                                (uint32_t)HIDDEN_DIM,
                                w2s + (size_t)e * per_w2s)) return false;
    }
    L.moe.routed = routed;

    // --- Engram lightweight weights only (skip 98 GB embed table) ---
    int eslot = layer_engram_slot(layer_idx);
    if (eslot >= 0) {
        L.engram.active = true;
        L.engram.slot = eslot;
        Fp8Block32Mat ewkv = alloc_fp8_mat(c, ENGRAM_WKV_OUT, ENGRAM_FLAT_DIM);
        if (!copy_full_tensor(c, pfx + "engram.wkv.weight", (uint8_t*)ewkv.weight,
                              (uint64_t)ENGRAM_WKV_OUT * ENGRAM_FLAT_DIM)) return false;
        if (!copy_full_tensor(c, pfx + "engram.wkv.scale", (uint8_t*)ewkv.scale,
                              (uint64_t)(ENGRAM_WKV_OUT / 32) * (ENGRAM_FLAT_DIM / 32))) return false;
        L.engram.wkv = ewkv;
        __nv_bfloat16* qw = c.arena.alloc<__nv_bfloat16>((size_t)HC_MULT * HIDDEN_DIM, 256);
        if (!copy_full_tensor(c, pfx + "engram.q_weight", (uint8_t*)qw,
                              (uint64_t)HC_MULT * HIDDEN_DIM * 2)) return false;
        __nv_bfloat16* kw = c.arena.alloc<__nv_bfloat16>((size_t)HC_MULT * HIDDEN_DIM, 256);
        if (!copy_full_tensor(c, pfx + "engram.k_weight", (uint8_t*)kw,
                              (uint64_t)HC_MULT * HIDDEN_DIM * 2)) return false;
        L.engram.q_weight = qw;
        L.engram.k_weight = kw;
    }

    if (!c.dry) c.w->layers[layer_idx] = L;
    return true;
}

// ----------------------------------------------------------------------------
// Top-level weights, LM head quantization, MTP/DSpark extras
// ----------------------------------------------------------------------------
static bool load_top(LoadCtx& c) {
    __nv_bfloat16* embed =
        c.arena.alloc<__nv_bfloat16>((size_t)VOCAB_SIZE * HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, "embed.weight", (uint8_t*)embed,
                          (uint64_t)VOCAB_SIZE * HIDDEN_DIM * 2)) return false;

    __nv_bfloat16* final_norm = c.arena.alloc<__nv_bfloat16>(HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, "norm.weight", (uint8_t*)final_norm,
                          (uint64_t)HIDDEN_DIM * 2)) return false;

    const int vocab_shard = tp_vocab_shard(c.tp_size);
    Fp8Block32Mat lm = alloc_fp8_mat(c, vocab_shard, HIDDEN_DIM);
    // Exact stock BF16 shard [vocab_shard, HIDDEN_DIM] (slab-owned).
    // Kept alongside FP8 lm_head_tp: BF16 serves target logits, FP8 serves DSpark draft.
    __nv_bfloat16* lm_bf16 =
        c.arena.alloc<__nv_bfloat16>((size_t)vocab_shard * HIDDEN_DIM, 256);
    if (!c.dry) {
        const TensorInfo* ti = get_tensor(c, "head.weight");
        if (!ti) return false;
        uint64_t expected = (uint64_t)VOCAB_SIZE * HIDDEN_DIM * 2;
        if (ti->nbytes != expected) {
            set_ctx_error(c, "head.weight size mismatch");
            return false;
        }
        int64_t row_start = (int64_t)c.rank * vocab_shard;
        int64_t valid_total = (int64_t)VOCAB_SIZE - row_start;
        if (valid_total < 0) valid_total = 0;
        if (valid_total > vocab_shard) valid_total = vocab_shard;
        const int chunk_rows = 512;
        for (int r0 = 0; r0 < vocab_shard; r0 += chunk_rows) {
            int rn = std::min(chunk_rows, vocab_shard - r0);
            int64_t vv = valid_total - r0;
            int valid = (int)(vv < 0 ? 0 : (vv > rn ? rn : vv));
            Task t;
            t.kind = TaskKind::QUANT_HEAD;
            t.shard = ti->shard;
            t.src_off = ti->file_offset +
                        (uint64_t)(row_start + r0) * (uint64_t)HIDDEN_DIM * 2ull;
            t.rows = (uint32_t)rn;
            t.valid_rows = (uint32_t)valid;
            t.cols = HIDDEN_DIM;
            t.dst = const_cast<uint8_t*>(lm.weight) + (size_t)r0 * HIDDEN_DIM;
            t.dst_scale = const_cast<uint8_t*>(lm.scale) +
                          (size_t)(r0 / 32) * (HIDDEN_DIM / 32);
            t.read_span = (uint64_t)valid * HIDDEN_DIM * 2ull;
            if (t.read_span == 0) t.read_span = 1;
            c.tasks[ti->shard].push_back(t);
        }
        const uint64_t head_row_bytes = (uint64_t)HIDDEN_DIM * 2ull;
        if (valid_total > 0) {
            if (!copy_linear_slice(c, "head.weight", expected,
                                   (uint64_t)row_start * head_row_bytes,
                                   (uint64_t)valid_total * head_row_bytes,
                                   (uint8_t*)lm_bf16)) return false;
        }
        uint64_t pad_rows = (uint64_t)vocab_shard - (uint64_t)valid_total;
        if (pad_rows > 0) {
            ZeroFill zf;
            zf.dst = (uint8_t*)lm_bf16 + (size_t)valid_total * head_row_bytes;
            zf.nbytes = (size_t)pad_rows * head_row_bytes;
            c.zero_fills.push_back(zf);
        }
    }

    if (!c.dry) {
        c.w->embed = embed;
        c.w->final_norm = final_norm;
        c.w->lm_head_tp = lm;
        c.w->lm_head_bf16_tp = lm_bf16;
    }
    return true;
}

static bool load_mtp_extras(LoadCtx& c) {
    // mtp.0 extras
    Fp8Block32Mat main_proj = alloc_fp8_mat(c, HIDDEN_DIM, 3 * HIDDEN_DIM);
    if (!copy_full_tensor(c, "mtp.0.main_proj.weight", (uint8_t*)main_proj.weight,
                          (uint64_t)HIDDEN_DIM * 3 * HIDDEN_DIM)) return false;
    if (!copy_full_tensor(c, "mtp.0.main_proj.scale", (uint8_t*)main_proj.scale,
                          (uint64_t)(HIDDEN_DIM / 32) * (3 * HIDDEN_DIM / 32))) return false;
    __nv_bfloat16* main_norm = c.arena.alloc<__nv_bfloat16>(HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, "mtp.0.main_norm.weight", (uint8_t*)main_norm,
                          (uint64_t)HIDDEN_DIM * 2)) return false;

    // mtp.2 extras
    __nv_bfloat16* final_norm = c.arena.alloc<__nv_bfloat16>(HIDDEN_DIM, 256);
    if (!copy_full_tensor(c, "mtp.2.norm.weight", (uint8_t*)final_norm,
                          (uint64_t)HIDDEN_DIM * 2)) return false;

    __nv_bfloat16* markov_embed =
        c.arena.alloc<__nv_bfloat16>((size_t)VOCAB_SIZE * DSPARK_MARKOV_RANK, 256);
    if (!copy_full_tensor(c, "mtp.2.markov_head.embed.weight", (uint8_t*)markov_embed,
                          (uint64_t)VOCAB_SIZE * DSPARK_MARKOV_RANK * 2)) return false;

    const int vocab_shard = tp_vocab_shard(c.tp_size);
    __nv_bfloat16* markov_head =
        c.arena.alloc<__nv_bfloat16>((size_t)vocab_shard * DSPARK_MARKOV_RANK, 256);
    {
        int64_t row_start = (int64_t)c.rank * vocab_shard;
        int64_t valid = (int64_t)VOCAB_SIZE - row_start;
        if (valid < 0) valid = 0;
        if (valid > vocab_shard) valid = vocab_shard;
        uint64_t row_bytes = (uint64_t)DSPARK_MARKOV_RANK * 2ull;
        if (!copy_linear_slice(c, "mtp.2.markov_head.head.weight",
                               (uint64_t)VOCAB_SIZE * row_bytes,
                               (uint64_t)row_start * row_bytes,
                               (uint64_t)valid * row_bytes,
                               (uint8_t*)markov_head)) return false;
        if (!c.dry) {
            uint64_t pad_rows = (uint64_t)vocab_shard - (uint64_t)valid;
            if (pad_rows > 0) {
                ZeroFill zf;
                zf.dst = (uint8_t*)markov_head + (size_t)valid * row_bytes;
                zf.nbytes = (size_t)pad_rows * row_bytes;
                c.zero_fills.push_back(zf);
            }
        }
    }

    __nv_bfloat16* confidence_proj =
        c.arena.alloc<__nv_bfloat16>(HIDDEN_DIM + DSPARK_MARKOV_RANK, 256);
    if (!copy_full_tensor(c, "mtp.2.confidence_head.proj.weight", (uint8_t*)confidence_proj,
                          (uint64_t)(HIDDEN_DIM + DSPARK_MARKOV_RANK) * 2)) return false;

    if (!c.dry) {
        c.w->dspark.main_proj = main_proj;
        c.w->dspark.main_norm = main_norm;
        c.w->dspark.final_norm = final_norm;
        c.w->dspark.markov_embed = markov_embed;
        c.w->dspark.markov_head_tp = markov_head;
        c.w->dspark.confidence_proj = confidence_proj;
    }
    return true;
}

static bool plan_all(LoadCtx& c) {
    if (!load_top(c)) return false;
    for (int l = 0; l < c.num_layers; ++l) {
        std::string pfx = "layers." + std::to_string(l) + ".";
        if (!load_layer(c, l, pfx, NUM_ROUTED_EXPERTS, TOPK_EXPERTS)) return false;
    }
    if (c.load_mtp) {
        for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
            std::string pfx = "mtp." + std::to_string(i) + ".";
            if (!load_layer(c, NUM_LAYERS + i, pfx,
                            DSPARK_ROUTED_EXPERTS, DSPARK_TOPK_EXPERTS)) return false;
        }
        if (!load_mtp_extras(c)) return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Shard processing with 16 persistent-ish workers (pinned staging, 2 slots)
// ----------------------------------------------------------------------------
static bool process_all_shards(LoadCtx& c) {
    const int NW = 16;
    const size_t pin_size = 4ull << 20; // 4 MiB per slot (2 slots/worker)
    std::vector<WorkerCtx> workers(NW);
    bool setup_ok = true;
    uint8_t* pin_pool = nullptr;
    size_t total_pin = (size_t)NW * 2ull * pin_size;
    cudaError_t pe = cudaMallocHost((void**)&pin_pool, total_pin);
    if (pe != cudaSuccess || !pin_pool) {
        set_ctx_error(c, std::string("cudaMallocHost: ") + cudaGetErrorString(pe));
        setup_ok = false;
    }
    int streams_created = 0;
    if (setup_ok) {
        for (int t = 0; t < NW && setup_ok; ++t) {
            workers[t].pin_size = pin_size;
            for (int s = 0; s < 2; ++s) {
                workers[t].pins[s] = pin_pool + ((size_t)t * 2ull + (size_t)s) * pin_size;
                cudaError_t e = cudaStreamCreateWithFlags(&workers[t].streams[s],
                                                          cudaStreamNonBlocking);
                if (e != cudaSuccess) {
                    set_ctx_error(c, std::string("cudaStreamCreate: ") + cudaGetErrorString(e));
                    setup_ok = false;
                    break;
                }
                ++streams_created;
            }
        }
    }

    struct CleanupJob { int fd; void* map; size_t size; };
    std::mutex cq_mu;
    std::condition_variable cq_cv;
    std::deque<CleanupJob> cq;
    bool cq_done = false;
    const bool drop_cache_always = (c.slab_bytes > (32ull << 30));
    const long low_mem_threshold = (long)((c.min_free_gib + 24.0) * kBytesPerGiB);
    std::thread cleanup_thread([&]() {
        while (true) {
            CleanupJob job;
            {
                std::unique_lock<std::mutex> lk(cq_mu);
                cq_cv.wait(lk, [&]() { return cq_done || !cq.empty(); });
                if (cq.empty() && cq_done) break;
                job = cq.front();
                cq.pop_front();
            }
            // Required MADV_DONTNEED after each shard finishes.
            madvise(job.map, job.size, MADV_DONTNEED);
            munmap(job.map, job.size);
            bool drop = drop_cache_always;
            if (!drop) {
                long av = read_mem_available_bytes();
                if (av > 0 && av < low_mem_threshold) drop = true;
            }
            if (drop) posix_fadvise(job.fd, 0, 0, POSIX_FADV_DONTNEED);
            close(job.fd);
        }
    });

    for (int sid = 0; sid < (int)c.tasks.size() && setup_ok && !c.failed.load(); ++sid) {
        std::vector<Task>& tv = c.tasks[sid];
        if (tv.empty()) continue;

        std::sort(tv.begin(), tv.end(), [](const Task& a, const Task& b) {
            return a.src_off < b.src_off;
        });

        std::string path = *c.model_dir + "/" + c.idx->shard_files[sid];
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            set_ctx_error(c, "open shard failed: " + path + " errno=" + std::to_string(errno));
            setup_ok = false;
            break;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            set_ctx_error(c, "fstat shard failed: " + path);
            setup_ok = false;
            break;
        }
        size_t fsize = (size_t)st.st_size;
        void* map = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) {
            close(fd);
            set_ctx_error(c, "mmap shard failed: " + path + " errno=" + std::to_string(errno));
            setup_ok = false;
            break;
        }
        madvise(map, fsize, MADV_SEQUENTIAL);

        size_t n = tv.size();
        std::vector<double> pref(n + 1, 0.0);
        for (size_t i = 0; i < n; ++i) {
            pref[i + 1] = pref[i] + (double)std::max<uint64_t>(1, tv[i].read_span);
        }
        double total_w = pref[n];
        std::vector<size_t> bounds(NW + 1, 0);
        bounds[0] = 0;
        bounds[NW] = n;
        for (int t = 1; t < NW; ++t) {
            double target = total_w * (double)t / (double)NW;
            size_t idxp = (size_t)(std::lower_bound(pref.begin(), pref.end(), target) -
                                   pref.begin());
            if (idxp > n) idxp = n;
            bounds[t] = idxp;
        }

        std::vector<std::thread> ths;
        ths.reserve(NW);
        for (int t = 0; t < NW; ++t) {
            size_t b = bounds[t];
            size_t e2 = bounds[t + 1];
            if (e2 < b) e2 = b;
            if (b >= e2) continue;
            ths.emplace_back(worker_run_segment, &c, &workers[t], &tv, b, e2,
                             fd, (const uint8_t*)map, (uint64_t)fsize);
        }
        for (auto& th : ths) th.join();

        {
            std::lock_guard<std::mutex> lk(cq_mu);
            cq.push_back(CleanupJob{fd, map, fsize});
        }
        cq_cv.notify_one();
    }

    {
        std::lock_guard<std::mutex> lk(cq_mu);
        cq_done = true;
    }
    cq_cv.notify_one();
    cleanup_thread.join();

    for (int t = 0; t < NW; ++t) {
        for (int s = 0; s < 2; ++s) {
            if (workers[t].streams[s]) {
                cudaStreamSynchronize(workers[t].streams[s]);
                cudaStreamDestroy(workers[t].streams[s]);
            }
        }
    }
    if (pin_pool) cudaFreeHost(pin_pool);
    (void)streams_created;
    return setup_ok && c.ok && !c.failed.load();
}

} // namespace

struct Tp3WeightLoader::Impl {
    void* slab = nullptr;
    size_t slab_bytes = 0;
};

Tp3WeightLoader::Tp3WeightLoader() : impl_(new Impl()) {}
Tp3WeightLoader::~Tp3WeightLoader() {
    free_all();
    delete impl_;
    impl_ = nullptr;
}

void Tp3WeightLoader::free_all() {
    if (!impl_) return;
    if (impl_->slab) {
        cudaFree(impl_->slab);
        impl_->slab = nullptr;
        impl_->slab_bytes = 0;
    }
}

bool Tp3WeightLoader::load(const char* model_dir, int tp_rank,
                           ResidentModelWeights* out_weights,
                           cudaStream_t upload_stream, int num_layers_override,
                           bool load_mtp, double min_free_gib, int tp_size) {
    if (!impl_) impl_ = new Impl();
    free_all();
    if (!model_dir || !out_weights) return false;
    if ((tp_size != 3 && tp_size != 4) || tp_rank < 0 || tp_rank >= tp_size) {
        fprintf(stderr, "[Tp3WeightLoader] invalid tp_rank=%d tp_size=%d\n", tp_rank, tp_size);
        return false;
    }
    int nl = num_layers_override;
    if (nl < 0) nl = 0;
    if (nl > NUM_LAYERS) nl = NUM_LAYERS;

    ResidentModelWeights fresh;
    fresh.tp_rank = tp_rank;
    fresh.tp_size = tp_size;
    *out_weights = fresh;

    std::string model_dir_s(model_dir);
    std::string index_path = model_dir_s + "/model.safetensors.index.json";
    IndexData idx;
    LoadCtx c;
    c.dry = true;
    c.ok = true;
    c.rank = tp_rank;
    c.tp_size = tp_size;
    c.num_layers = nl;
    c.load_mtp = load_mtp;
    c.model_dir = &model_dir_s;
    c.idx = nullptr;
    c.w = out_weights;
    c.arena.dry = true;

    // Overlap index JSON parse with dry-run layout + cudaMalloc.
    std::atomic<bool> idx_ok{false};
    std::thread idx_thread([&]() { idx_ok.store(parse_index_file(index_path, idx)); });

    if (!plan_all(c) || !c.ok) {
        idx_thread.join();
        fprintf(stderr, "[Tp3WeightLoader] layout planning failed: %s\n", c.err.c_str());
        *out_weights = ResidentModelWeights();
        return false;
    }
    size_t total_bytes = align_up_size(c.arena.off, 2ull << 20);
    if (total_bytes == 0) {
        idx_thread.join();
        fprintf(stderr, "[Tp3WeightLoader] zero-byte plan\n");
        return false;
    }

    // UMA MemAvailable safety check BEFORE major slab allocation.
    long avail_before = read_mem_available_bytes();
    double min_free_bytes = min_free_gib * kBytesPerGiB;
    if (avail_before > 0 &&
        (double)avail_before < (double)total_bytes + min_free_bytes) {
        idx_thread.join();
        fprintf(stderr,
                "[Tp3WeightLoader] MemAvailable %.2f GiB insufficient for slab %.2f GiB "
                "(min_free=%.1f GiB) — aborting cleanly\n",
                (double)avail_before / kBytesPerGiB,
                (double)total_bytes / kBytesPerGiB, min_free_gib);
        *out_weights = ResidentModelWeights();
        return false;
    }

    void* slab = nullptr;
    cudaError_t ce = cudaMalloc(&slab, total_bytes);
    if (ce != cudaSuccess) {
        idx_thread.join();
        fprintf(stderr, "[Tp3WeightLoader] cudaMalloc(%.2f GiB) failed: %s\n",
                (double)total_bytes / kBytesPerGiB, cudaGetErrorString(ce));
        *out_weights = ResidentModelWeights();
        return false;
    }
    idx_thread.join();
    if (!idx_ok.load()) {
        fprintf(stderr, "[Tp3WeightLoader] failed to parse index: %s\n", index_path.c_str());
        cudaFree(slab);
        *out_weights = ResidentModelWeights();
        return false;
    }
    impl_->slab = slab;
    impl_->slab_bytes = total_bytes;

    // Check MemAvailable AFTER allocation; abort cleanly if below min_free.
    long avail_after = read_mem_available_bytes();
    if (avail_after > 0 && (double)avail_after < min_free_bytes) {
        fprintf(stderr,
                "[Tp3WeightLoader] MemAvailable after slab alloc %.2f GiB < min_free %.1f GiB "
                "— aborting cleanly\n",
                (double)avail_after / kBytesPerGiB, min_free_gib);
        free_all();
        *out_weights = ResidentModelWeights();
        return false;
    }

    // Pass 2: real layout + task emission.
    c.dry = false;
    c.ok = true;
    c.err.clear();
    c.failed.store(false);
    c.idx = &idx;
    c.headers.resize(idx.shard_files.size());
    c.tasks.resize(idx.shard_files.size());
    c.arena.dry = false;
    c.arena.base = (uint8_t*)slab;
    c.arena.off = 0;
    c.arena.cap = total_bytes;
    if (!plan_all(c) || !c.ok || c.failed.load()) {
        fprintf(stderr, "[Tp3WeightLoader] real planning failed: %s\n", c.err.c_str());
        free_all();
        *out_weights = ResidentModelWeights();
        return false;
    }

    // Drop heavy header maps / index name map now that all tasks are planned.
    c.headers.clear();
    c.headers.shrink_to_fit();
    idx.name_to_shard.clear();
    idx.file_to_id.clear();

    // Zero-fill padding regions (e.g. Rank 2 markov head trailing 32 rows).
    if (!c.zero_fills.empty()) {
        for (const auto& zf : c.zero_fills) {
            ce = cudaMemsetAsync(zf.dst, 0, zf.nbytes, upload_stream);
            if (ce != cudaSuccess) {
                fprintf(stderr, "[Tp3WeightLoader] cudaMemsetAsync failed: %s\n",
                        cudaGetErrorString(ce));
                free_all();
                *out_weights = ResidentModelWeights();
                return false;
            }
        }
        if (upload_stream) {
            ce = cudaStreamSynchronize(upload_stream);
        } else {
            ce = cudaDeviceSynchronize();
        }
        if (ce != cudaSuccess) {
            fprintf(stderr, "[Tp3WeightLoader] zero-fill sync failed: %s\n",
                    cudaGetErrorString(ce));
            free_all();
            *out_weights = ResidentModelWeights();
            return false;
        }
    }

    c.slab_bytes = total_bytes;
    c.min_free_gib = min_free_gib;

    // Process all shard tasks (mmap + 16 threads + MADV_DONTNEED after each shard).
    if (!process_all_shards(c)) {
        fprintf(stderr, "[Tp3WeightLoader] shard processing failed: %s\n", c.err.c_str());
        free_all();
        *out_weights = ResidentModelWeights();
        return false;
    }

    // Pre-pack all Fp8Block32Mat scales into cuBLASLt VEC32_UE8M0 layout.
    for (const auto& j : c.lt_jobs) {
        if (!j.lt) continue;
        ce = Fp8GemmWorkspace::pack_weight_scales_for_lt(j.raw, j.lt, j.rows, j.cols,
                                                         upload_stream);
        if (ce != cudaSuccess) {
            fprintf(stderr, "[Tp3WeightLoader] pack_weight_scales_for_lt(%d,%d) failed: %s\n",
                    j.rows, j.cols, cudaGetErrorString(ce));
            free_all();
            *out_weights = ResidentModelWeights();
            return false;
        }
    }
    if (upload_stream) {
        ce = cudaStreamSynchronize(upload_stream);
    } else {
        ce = cudaDeviceSynchronize();
    }
    if (ce != cudaSuccess) {
        fprintf(stderr, "[Tp3WeightLoader] final upload stream sync failed: %s\n",
                cudaGetErrorString(ce));
        free_all();
        *out_weights = ResidentModelWeights();
        return false;
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        fprintf(stderr, "[Tp3WeightLoader] CUDA error after load: %s\n",
                cudaGetErrorString(ce));
        free_all();
        *out_weights = ResidentModelWeights();
        return false;
    }

    out_weights->total_device_bytes = total_bytes;
    return true;
}

} // namespace aldrise_dsv41
