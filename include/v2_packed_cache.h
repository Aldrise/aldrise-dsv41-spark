#pragma once
// ============================================================================
// ALDRISE Engine DSV41 V2 — Pre-Packed Per-Rank Local Fast-Boot Cache
// Wave 28: header-only, CPU-testable manifest + parallel pread writer/reader.
//
// File: <dir>/aldrise_dsv41_tp{W}_r{R}_{sha256[0..8]}.pack
// Header authenticates config/tokenizer/index fingerprint + all pack flags.
// Payload is split into checksummed chunks written via pwrite from 8..16
// worker threads (device transfers through optional D2H/H2D callbacks).
// Writes are refusal-guarded by statvfs(cache_dir) (needs payload + 8 GiB),
// land in .pack.tmp.<pid>, fsync, then rename() atomically.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

namespace aldrise_dsv41 {
namespace v2pc {

// ----------------------------------------------------------------------------
// Tiny SHA-256 (FIPS 180-4) for the cache key / file header fingerprint.
// ----------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        len_ = 0; buf_len_ = 0;
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        len_ += uint64_t(n);
        while (n) {
            const size_t take = std::min(n, size_t(64 - buf_len_));
            if (take) std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take; p += take; n -= take;
            if (buf_len_ == 64) { block(buf_); buf_len_ = 0; }
        }
    }
    void update_str(const std::string& s) {
        const uint64_t n = uint64_t(s.size());
        update(&n, sizeof(n));
        if (n) update(s.data(), s.size());
    }
    void final(uint8_t out[32]) {
        const uint64_t bits = len_ * 8u;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t tail[8];
        for (int i = 0; i < 8; ++i) tail[i] = uint8_t(bits >> (56 - 8 * i));
        update(tail, 8);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = uint8_t(h_[i] >> 24);
            out[4 * i + 1] = uint8_t(h_[i] >> 16);
            out[4 * i + 2] = uint8_t(h_[i] >> 8);
            out[4 * i + 3] = uint8_t(h_[i]);
        }
    }
private:
    static inline uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[4*i]) << 24) | (uint32_t(p[4*i+1]) << 16) |
                   (uint32_t(p[4*i+2]) << 8) | uint32_t(p[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i-15],7) ^ ror(w[i-15],18) ^ (w[i-15] >> 3);
            const uint32_t s1 = ror(w[i-2],17) ^ ror(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],h=h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = ror(e,6) ^ ror(e,11) ^ ror(e,25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = ror(a,2) ^ ror(a,13) ^ ror(a,22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h_[0]+=a; h_[1]+=b; h_[2]+=c; h_[3]+=d; h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=h;
    }
    uint32_t h_[8];
    uint64_t len_;
    uint8_t buf_[64];
    size_t buf_len_;
};

// Fast non-cryptographic 64-bit checksum for chunks (verified on restore).
inline uint64_t fast_hash64(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t(n) * 0xbf58476d1ce4e5b9ULL);
    auto mix = [](uint64_t v) {
        v ^= v >> 33; v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33; v *= 0xc4ceb9fe1a85ec53ULL;
        v ^= v >> 33; return v;
    };
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        p += 8; n -= 8;
        h ^= mix(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    uint64_t tail = 0;
    for (size_t i = 0; i < n; ++i) tail |= uint64_t(p[i]) << (8 * i);
    h ^= mix(tail ^ uint64_t(n));
    return mix(h);
}

// ----------------------------------------------------------------------------
// Fingerprint (config.json + tokenizer.json + safetensors index + flags)
// ----------------------------------------------------------------------------
struct FingerprintSpec {
    std::string model_dir;
    std::string tokenizer_path;   // empty -> <model_dir>/tokenizer.json
    int tp_size = 0;
    int tp_rank = 0;
    int num_layers = 0;
    std::string flags;            // pack/quant/head/rank flag canonical string
    uint32_t format_version = 1;
};

inline bool read_file_all(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = "open failed: " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        if (err) *err = "stat failed: " + path;
        ::close(fd);
        return false;
    }
    out.resize(size_t(st.st_size));
    size_t got = 0;
    while (got < out.size()) {
        ssize_t r = ::read(fd, out.data() + got, out.size() - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (err) *err = "read failed: " + path + ": " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (r == 0) break;
        got += size_t(r);
    }
    ::close(fd);
    if (got != out.size()) {
        if (err) *err = "short read: " + path;
        return false;
    }
    return true;
}

inline void sha256_file_or_missing(Sha256& h, const std::string& role, const std::string& path,
                                   bool required, bool* ok, std::string* err) {
    h.update_str(role);
    std::vector<uint8_t> bytes;
    std::string local;
    if (!read_file_all(path, bytes, &local)) {
        if (required) {
            if (ok) *ok = false;
            if (err && err->empty()) *err = role + ": " + local;
        }
        h.update_str("MISSING");
        return;
    }
    const uint64_t nbytes = uint64_t(bytes.size());
    h.update(&nbytes, sizeof(nbytes));
    h.update(bytes.data(), bytes.size());
}

inline bool build_fingerprint(const FingerprintSpec& spec, uint8_t out[32], std::string* err = nullptr) {
    std::string e;
    bool ok = true;
    Sha256 h;
    h.update_str("aldrise_dsv41_packed_cache");
    sha256_file_or_missing(h, "config.json", spec.model_dir + "/config.json", true, &ok, &e);
    const std::string tok = spec.tokenizer_path.empty()
        ? (spec.model_dir + "/tokenizer.json") : spec.tokenizer_path;
    sha256_file_or_missing(h, "tokenizer.json", tok, false, &ok, &e);
    sha256_file_or_missing(h, "model.safetensors.index.json",
                           spec.model_dir + "/model.safetensors.index.json", true, &ok, &e);
    // Include directory shard presence/size from index stat without reading
    // any multi-GB weights (the index content already binds names/shapes).
    {
        const std::string ip = spec.model_dir + "/model.safetensors.index.json";
        struct stat st{};
        std::string meta = "index_stat:";
        if (::stat(ip.c_str(), &st) == 0) {
            meta += std::to_string(st.st_size) + ":" + std::to_string((long long)st.st_mtime);
        } else {
            meta += "missing";
        }
        h.update_str(meta);
    }
    char opts[256];
    std::snprintf(opts, sizeof(opts), "tp_size=%d;tp_rank=%d;layers=%d;fmt=%u;flags=",
                  spec.tp_size, spec.tp_rank, spec.num_layers, unsigned(spec.format_version));
    h.update_str(opts);
    h.update_str(spec.flags);
    h.final(out);
    if (!ok) {
        if (err) *err = e;
        return false;
    }
    return true;
}

inline std::string fingerprint_hex16(const uint8_t fp[32]) {
    static const char* d = "0123456789abcdef";
    std::string s;
    s.reserve(16);
    for (int i = 0; i < 8; ++i) {
        s.push_back(d[fp[i] >> 4]);
        s.push_back(d[fp[i] & 15]);
    }
    return s;
}

inline std::string pack_filename(int tp_size, int tp_rank, const uint8_t fp[32]) {
    return "aldrise_dsv41_tp" + std::to_string(tp_size) + "_r" + std::to_string(tp_rank) +
           "_" + fingerprint_hex16(fp) + ".pack";
}

inline std::string pack_path(const std::string& dir, int tp_size, int tp_rank, const uint8_t fp[32]) {
    if (dir.empty()) return pack_filename(tp_size, tp_rank, fp);
    if (dir.back() == '/') return dir + pack_filename(tp_size, tp_rank, fp);
    return dir + "/" + pack_filename(tp_size, tp_rank, fp);
}

// ----------------------------------------------------------------------------
// Binary manifest
// ----------------------------------------------------------------------------
static constexpr char kMagic[8] = {'D','S','4','1','P','C','0','1'};
static constexpr uint32_t kFormatVersion = 1;
static constexpr uint64_t kDefaultChunkBytes = 8ULL << 20;

#pragma pack(push, 1)
struct FileHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_flags;
    uint8_t fingerprint[32];
    uint64_t file_size;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    uint64_t chunk_bytes;
    uint32_t region_count;
    uint32_t chunk_count;
    uint64_t manifest_offset;
    uint64_t manifest_bytes;
    uint64_t manifest_checksum;
    uint64_t reserved[4];
};
struct RegionEntry {
    char name[80];
    uint64_t offset;        // relative to payload_start
    uint64_t bytes;
    uint32_t kind;          // 0=device, 1=host
    uint32_t first_chunk;
    uint32_t chunk_count;
    uint32_t pad;
};
struct ChunkEntry {
    uint64_t file_offset;
    uint32_t bytes;
    uint32_t pad;
    uint64_t checksum;
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) % 8 == 0, "FileHeader layout");
static_assert(sizeof(RegionEntry) % 8 == 0, "RegionEntry layout");

enum class RegionKind : uint32_t { Device = 0, Host = 1 };

enum class OpenResult { NotFound, Loaded, Invalid };

struct Callbacks {
    // Save path: copy device bytes -> host staging.
    bool (*copy_from_dev)(void* dst_host, const void* src_dev, size_t n, void* user) = nullptr;
    // Load path: copy host staging -> device destination.
    bool (*copy_to_dev)(void* dst_dev, const void* src_host, size_t n, void* user) = nullptr;
    void* user = nullptr;
    // Optional pinned/uva staging allocator for device chunks.
    void* (*alloc_host_buffer)(size_t bytes, void* user) = nullptr;
    void (*free_host_buffer)(void* p, void* user) = nullptr;
};

struct WriterOptions {
    int threads = 8;
    uint64_t min_free_bytes = 8ULL << 30;
    int64_t free_bytes_override = -1; // tests only; -1 -> statvfs(dir)
    uint64_t chunk_bytes = kDefaultChunkBytes;
    bool verbose = true;
};

namespace detail {

inline size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

inline bool pread_full(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, p + got, n - got, off_t(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += size_t(r);
    }
    return true;
}

inline bool pwrite_full(int fd, const void* src, size_t n, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t put = 0;
    while (put < n) {
        ssize_t r = ::pwrite(fd, p + put, n - put, off_t(off + put));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        put += size_t(r);
    }
    return true;
}

inline int64_t statvfs_free_bytes(const std::string& dir) {
    struct statvfs vfs{};
    if (::statvfs(dir.c_str(), &vfs) != 0) return -1;
    return int64_t(vfs.f_bavail) * int64_t(vfs.f_frsize);
}

struct RegionRecord {
    std::string name;
    const void* ptr = nullptr;
    uint64_t bytes = 0;
    RegionKind kind = RegionKind::Host;
};

struct BuiltChunk {
    uint32_t region = 0;
    uint64_t rel = 0;
    uint64_t file_offset = 0;
    uint32_t bytes = 0;
    uint64_t checksum = 0;
};

} // namespace detail

class PackedCacheSession {
public:
    PackedCacheSession() = default;
    ~PackedCacheSession() { close(); }
    PackedCacheSession(const PackedCacheSession&) = delete;
    PackedCacheSession& operator=(const PackedCacheSession&) = delete;

    enum class Mode { None, Load, Record };

    Mode mode() const { return mode_; }
    bool is_load_mode() const { return mode_ == Mode::Load; }
    bool is_record_mode() const { return mode_ == Mode::Record; }
    int threads() const { return load_threads_; }
    void set_threads(int n) { load_threads_ = std::max(1, std::min(32, n)); }
    const std::string& error() const { return err_; }
    const std::string& path() const { return path_; }
    uint64_t load_total_bytes() const { return load_total_bytes_; }
    uint64_t load_consumed_bytes() const { return load_consumed_bytes_; }
    size_t load_missing_count() const {
        size_t c = 0;
        for (bool v : consumed_) if (!v) ++c;
        return c;
    }
    std::vector<std::string> load_missing_regions() const {
        std::vector<std::string> out;
        for (size_t i = 0; i < regions_.size(); ++i)
            if (!consumed_[i]) out.push_back(regions_[i].name);
        return out;
    }
    uint64_t recorded_bytes() const {
        uint64_t n = 0;
        for (const auto& r : records_) n += r.bytes;
        return n;
    }
    // Query a region's recorded size without restoring it (used for dscale
    // stride reconstruction in fast-boot mode).
    bool region_size(const std::string& name, uint64_t* bytes) const {
        if (!bytes) return false;
        auto it = name_to_index_.find(name);
        if (it == name_to_index_.end()) return false;
        *bytes = regions_[size_t(it->second)].bytes;
        return true;
    }

    OpenResult open_for_load_file(const std::string& file_path, const uint8_t fp[32],
                                  Callbacks cb = Callbacks(), std::string* err = nullptr) {
        close();
        err_.clear();
        cb_ = cb;
        path_ = file_path;
        int fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (errno == ENOENT) return OpenResult::NotFound;
            set_error("open failed: " + std::string(std::strerror(errno)), err);
            return OpenResult::Invalid;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < off_t(sizeof(FileHeader))) {
            ::close(fd);
            set_error("file too small / stat failed", err);
            return OpenResult::Invalid;
        }
        FileHeader h{};
        if (!detail::pread_full(fd, &h, sizeof(h), 0)) {
            ::close(fd);
            set_error("short header read", err);
            return OpenResult::Invalid;
        }
        if (std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kFormatVersion) {
            ::close(fd);
            set_error("bad magic/version", err);
            return OpenResult::Invalid;
        }
        if (std::memcmp(h.fingerprint, fp, 32) != 0) {
            ::close(fd);
            set_error("fingerprint mismatch", err);
            return OpenResult::Invalid;
        }
        if (h.chunk_bytes == 0 || h.region_count == 0 || h.region_count > 65536 ||
            h.chunk_count == 0 || h.chunk_count > 32u * 1024u * 1024u ||
            h.manifest_offset != sizeof(FileHeader) ||
            h.manifest_bytes != uint64_t(h.region_count) * sizeof(RegionEntry) +
                                uint64_t(h.chunk_count) * sizeof(ChunkEntry) ||
            h.file_size < h.payload_offset + h.payload_bytes ||
            uint64_t(st.st_size) < h.file_size ||
            h.payload_offset < h.manifest_offset + h.manifest_bytes ||
            h.payload_offset > (1ULL << 40)) {
            ::close(fd);
            set_error("corrupt header bounds", err);
            return OpenResult::Invalid;
        }
        if (h.payload_offset + h.payload_bytes != h.file_size) {
            ::close(fd);
            set_error("truncated or trailing payload", err);
            return OpenResult::Invalid;
        }
        std::vector<uint8_t> manifest(size_t(h.manifest_bytes));
        if (!detail::pread_full(fd, manifest.data(), manifest.size(), h.manifest_offset) ||
            fast_hash64(manifest.data(), manifest.size()) != h.manifest_checksum) {
            ::close(fd);
            set_error("manifest checksum failed", err);
            return OpenResult::Invalid;
        }
        std::vector<RegionEntry> re(h.region_count);
        std::vector<ChunkEntry> ce(h.chunk_count);
        std::memcpy(re.data(), manifest.data(), re.size() * sizeof(RegionEntry));
        std::memcpy(ce.data(), manifest.data() + re.size() * sizeof(RegionEntry),
                    ce.size() * sizeof(ChunkEntry));
        std::unordered_map<std::string, int> seen;
        uint64_t expect_rel = 0;
        uint32_t expect_chunk = 0;
        for (uint32_t i = 0; i < h.region_count; ++i) {
            const RegionEntry& r = re[i];
            size_t nlen = 0;
            while (nlen < sizeof(r.name) && r.name[nlen]) ++nlen;
            if (nlen == 0 || nlen == sizeof(r.name) || r.bytes == 0 ||
                (r.kind != uint32_t(RegionKind::Device) && r.kind != uint32_t(RegionKind::Host)) ||
                r.offset != expect_rel || r.first_chunk != expect_chunk ||
                r.chunk_count == 0 ||
                r.offset > h.payload_bytes || r.bytes > h.payload_bytes - r.offset) {
                ::close(fd);
                set_error("corrupt region entry", err);
                return OpenResult::Invalid;
            }
            std::string name(r.name, nlen);
            if (seen.count(name)) {
                ::close(fd);
                set_error("duplicate region name: " + name, err);
                return OpenResult::Invalid;
            }
            seen.emplace(std::move(name), int(i));
            expect_rel += r.bytes;
            expect_chunk += r.chunk_count;
            if (expect_rel > h.payload_bytes || expect_chunk > h.chunk_count) {
                ::close(fd);
                set_error("region/chunk overflow", err);
                return OpenResult::Invalid;
            }
        }
        if (expect_rel != h.payload_bytes || expect_chunk != h.chunk_count) {
            ::close(fd);
            set_error("region totals mismatch", err);
            return OpenResult::Invalid;
        }
        uint64_t check_off = h.payload_offset;
        for (uint32_t i = 0; i < h.chunk_count; ++i) {
            const ChunkEntry& c = ce[i];
            if (c.bytes == 0 || c.bytes > h.chunk_bytes || c.file_offset != check_off ||
                c.file_offset + c.bytes > h.file_size) {
                ::close(fd);
                set_error("corrupt chunk entry", err);
                return OpenResult::Invalid;
            }
            check_off += c.bytes;
        }
        if (check_off != h.file_size) {
            ::close(fd);
            set_error("chunk size mismatch", err);
            return OpenResult::Invalid;
        }
        // Verify each region's chunks exactly sum its bytes.
        for (uint32_t i = 0; i < h.region_count; ++i) {
            uint64_t sum = 0;
            for (uint32_t c = 0; c < re[i].chunk_count; ++c) {
                sum += ce[re[i].first_chunk + c].bytes;
                if (c + 1 < re[i].chunk_count && ce[re[i].first_chunk + c].bytes != h.chunk_bytes) {
                    ::close(fd);
                    set_error("non-final chunk size mismatch", err);
                    return OpenResult::Invalid;
                }
            }
            if (sum != re[i].bytes) {
                ::close(fd);
                set_error("region chunk sum mismatch", err);
                return OpenResult::Invalid;
            }
        }
        fd_ = fd;
        if (fd_direct_ >= 0) { ::close(fd_direct_); fd_direct_ = -1; }
        {
            const char* od = std::getenv("DSV41_PACKED_CACHE_ODIRECT");
            const bool want_od = !(od && od[0] == '0' && !od[1]);
            if (want_od) {
                fd_direct_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            }
        }
        header_ = h;
        regions_ = std::move(re);
        chunks_ = std::move(ce);
        name_to_index_ = std::move(seen);
        consumed_.assign(regions_.size(), false);
        load_total_bytes_ = h.payload_bytes;
        load_consumed_bytes_ = 0;
        load_threads_ = std::max(1, std::min(32, load_threads_));
        mode_ = Mode::Load;
        return OpenResult::Loaded;
    }

    bool begin_record_for_rank(const std::string& dir, int tp_size, int tp_rank,
                               const uint8_t fp[32], Callbacks cb, const WriterOptions& opts,
                               std::string* err = nullptr) {
        close();
        err_.clear();
        cb_ = cb;
        opts_ = opts;
        opts_.threads = std::max(1, std::min(32, opts_.threads));
        opts_.chunk_bytes = std::max<uint64_t>(4096, opts_.chunk_bytes);
        dir_ = dir;
        std::memcpy(fp_, fp, 32);
        path_ = pack_path(dir, tp_size, tp_rank, fp);
        records_.clear();
        mode_ = Mode::Record;
        if (err) err->clear();
        return true;
    }

    bool record_device(const std::string& name, const void* ptr, size_t bytes) {
        return record(name, ptr, bytes, RegionKind::Device);
    }
    bool record_host(const std::string& name, const void* ptr, size_t bytes) {
        return record(name, ptr, bytes, RegionKind::Host);
    }
    // Copy small host metadata at record time so callers may use stack buffers.
    bool record_host_copy(const std::string& name, const void* data, size_t bytes) {
        if (mode_ != Mode::Record) { set_error("record_host_copy outside record mode"); return false; }
        if (!data || bytes == 0) { set_error("invalid record_host_copy: " + name); return false; }
        auto buf = std::make_unique<std::vector<uint8_t>>(bytes);
        std::memcpy(buf->data(), data, bytes);
        const void* ptr = buf->data();
        bool ok = record(name, ptr, bytes, RegionKind::Host);
        if (ok) owned_buffers_.push_back(std::move(buf));
        return ok;
    }

    bool restore_device(const std::string& name, void* ptr, size_t bytes) {
        return restore(name, ptr, bytes, RegionKind::Device);
    }
    bool restore_host(const std::string& name, void* ptr, size_t bytes) {
        return restore(name, ptr, bytes, RegionKind::Host);
    }

    bool commit_record() {
        if (mode_ != Mode::Record) { set_error("commit_record not in record mode"); return false; }
        if (err_.empty() && records_.empty()) set_error("no regions recorded");
        if (!err_.empty()) return false;
        const size_t chunk_bytes = size_t(opts_.chunk_bytes);
        std::vector<uint64_t> region_offsets(records_.size(), 0);
        std::vector<uint32_t> region_chunk_counts(records_.size(), 0);
        uint64_t payload_bytes = 0;
        uint64_t chunk_count64 = 0;
        for (size_t i = 0; i < records_.size(); ++i) {
            region_offsets[i] = payload_bytes;
            payload_bytes += records_[i].bytes;
            region_chunk_counts[i] = uint32_t((records_[i].bytes + chunk_bytes - 1) / chunk_bytes);
            chunk_count64 += region_chunk_counts[i];
        }
        if (payload_bytes == 0 || chunk_count64 > 32u * 1024u * 1024u) {
            set_error("payload too large or empty");
            return false;
        }
        const uint32_t chunk_count = uint32_t(chunk_count64);
        const uint64_t manifest_bytes = uint64_t(records_.size()) * sizeof(RegionEntry) +
                                        uint64_t(chunk_count) * sizeof(ChunkEntry);
        const uint64_t payload_offset = detail::align_up(
            sizeof(FileHeader) + size_t(manifest_bytes), 4096);
        const uint64_t file_size = payload_offset + payload_bytes;

        std::error_code ec;
        if (!dir_.empty()) std::filesystem::create_directories(dir_, ec);
        if (ec) {
            set_error("cannot create cache dir: " + ec.message());
            return false;
        }
        const std::string stat_dir = dir_.empty() ? std::string(".") : dir_;
        int64_t free_bytes = opts_.free_bytes_override >= 0
            ? opts_.free_bytes_override : detail::statvfs_free_bytes(stat_dir);
        if (free_bytes < 0) {
            if (opts_.verbose)
                std::fprintf(stderr, "[packed-cache] warning: statvfs(%s) failed; refusing write\n",
                             stat_dir.c_str());
            set_error("statvfs failed");
            return false;
        }
        const uint64_t need = file_size + opts_.min_free_bytes;
        if (uint64_t(free_bytes) < need) {
            if (opts_.verbose)
                std::fprintf(stderr,
                    "[packed-cache] warning: refusing write of %.2f GiB to %s: free %.2f GiB < need %.2f GiB "
                    "(payload %.2f GiB + reserve %.2f GiB)\n",
                    double(file_size) / (1024.0 * 1024.0 * 1024.0), stat_dir.c_str(),
                    double(free_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(need) / (1024.0 * 1024.0 * 1024.0),
                    double(file_size) / (1024.0 * 1024.0 * 1024.0),
                    double(opts_.min_free_bytes) / (1024.0 * 1024.0 * 1024.0));
            set_error("insufficient free space for packed cache");
            return false;
        }

        const std::string tmp = path_ + ".tmp." + std::to_string(long(::getpid()));
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            set_error("open temp failed: " + std::string(std::strerror(errno)));
            return false;
        }
        std::vector<RegionEntry> re(records_.size());
        std::vector<ChunkEntry> ce(chunk_count);
        std::vector<detail::BuiltChunk> plan(chunk_count);
        uint64_t chunk_off = payload_offset;
        uint32_t ci = 0;
        for (size_t i = 0; i < records_.size(); ++i) {
            const auto& rec = records_[i];
            if (rec.name.size() >= sizeof(RegionEntry::name)) {
                ::close(fd); ::unlink(tmp.c_str());
                set_error("region name too long: " + rec.name);
                return false;
            }
            RegionEntry& r = re[i];
            std::memset(&r, 0, sizeof(r));
            std::memcpy(r.name, rec.name.c_str(), rec.name.size());
            r.offset = region_offsets[i];
            r.bytes = rec.bytes;
            r.kind = uint32_t(rec.kind);
            r.first_chunk = ci;
            r.chunk_count = region_chunk_counts[i];
            uint64_t rel = 0;
            for (uint32_t c = 0; c < r.chunk_count; ++c) {
                const uint32_t n = uint32_t(std::min<uint64_t>(chunk_bytes, rec.bytes - rel));
                plan[ci] = {uint32_t(i), rel, chunk_off, n, 0};
                ce[ci].file_offset = chunk_off;
                ce[ci].bytes = n;
                ce[ci].pad = 0;
                ce[ci].checksum = 0;
                chunk_off += n;
                rel += n;
                ++ci;
            }
        }
        if (chunk_off != file_size) {
            ::close(fd); ::unlink(tmp.c_str());
            set_error("internal size error");
            return false;
        }
        std::atomic<size_t> next_chunk{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string worker_err;
        const int nthreads = opts_.threads;
        auto worker = [&]() {
            const size_t cbytes = chunk_bytes;
            uint8_t* staging = nullptr;
            if (cb_.copy_from_dev) {
                staging = cb_.alloc_host_buffer
                    ? static_cast<uint8_t*>(cb_.alloc_host_buffer(cbytes, cb_.user))
                    : new uint8_t[cbytes];
            }
            auto cleanup = [&]() {
                if (staging) {
                    if (cb_.free_host_buffer) cb_.free_host_buffer(staging, cb_.user);
                    else delete[] staging;
                }
            };
            if (cb_.copy_from_dev && !staging) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (worker_err.empty()) worker_err = "staging allocation failed";
                failed.store(true);
                return;
            }
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (idx >= plan.size()) break;
                const auto& p = plan[idx];
                const auto& rec = records_[p.region];
                const uint8_t* src = static_cast<const uint8_t*>(rec.ptr) + p.rel;
                const uint8_t* hsrc = src;
                if (rec.kind == RegionKind::Device && cb_.copy_from_dev) {
                    if (!cb_.copy_from_dev(staging, src, p.bytes, cb_.user)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (worker_err.empty()) worker_err = "device D2H copy failed";
                        failed.store(true);
                        break;
                    }
                    hsrc = staging;
                }
                const uint64_t sum = fast_hash64(hsrc, p.bytes);
                if (!detail::pwrite_full(fd, hsrc, p.bytes, p.file_offset)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (worker_err.empty())
                        worker_err = "pwrite failed: " + std::string(std::strerror(errno));
                    failed.store(true);
                    break;
                }
                ce[idx].checksum = sum;
            }
            cleanup();
        };
        std::vector<std::thread> ts;
        ts.reserve(size_t(nthreads));
        for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
        for (auto& t : ts) t.join();
        if (failed.load()) {
            ::close(fd); ::unlink(tmp.c_str());
            set_error(worker_err.empty() ? "write failed" : worker_err);
            return false;
        }

        FileHeader h{};
        std::memcpy(h.magic, kMagic, 8);
        h.version = kFormatVersion;
        h.header_flags = 0;
        std::memcpy(h.fingerprint, fp_, 32);
        h.file_size = file_size;
        h.payload_offset = payload_offset;
        h.payload_bytes = payload_bytes;
        h.chunk_bytes = chunk_bytes;
        h.region_count = uint32_t(records_.size());
        h.chunk_count = chunk_count;
        h.manifest_offset = sizeof(FileHeader);
        h.manifest_bytes = manifest_bytes;
        std::vector<uint8_t> manifest(size_t(manifest_bytes), 0);
        std::memcpy(manifest.data(), re.data(), re.size() * sizeof(RegionEntry));
        std::memcpy(manifest.data() + re.size() * sizeof(RegionEntry), ce.data(),
                    ce.size() * sizeof(ChunkEntry));
        h.manifest_checksum = fast_hash64(manifest.data(), manifest.size());
        if (!detail::pwrite_full(fd, &h, sizeof(h), 0) ||
            !detail::pwrite_full(fd, manifest.data(), manifest.size(), h.manifest_offset)) {
            ::close(fd); ::unlink(tmp.c_str());
            set_error("header/manifest write failed");
            return false;
        }
        if (::fsync(fd) != 0) {
            ::close(fd); ::unlink(tmp.c_str());
            set_error(std::string("fsync failed: ") + std::strerror(errno));
            return false;
        }
        if (::close(fd) != 0) {
            ::unlink(tmp.c_str());
            set_error(std::string("close failed: ") + std::strerror(errno));
            return false;
        }
        if (::rename(tmp.c_str(), path_.c_str()) != 0) {
            ::unlink(tmp.c_str());
            set_error(std::string("rename failed: ") + std::strerror(errno));
            return false;
        }
        // Best-effort directory fsync for rename durability.
        const std::string pdir = stat_dir;
        int dfd = ::open(pdir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dfd >= 0) { (void)::fsync(dfd); ::close(dfd); }
        if (opts_.verbose)
            std::fprintf(stderr,
                "[packed-cache] wrote %s (%.2f GiB, %u regions, %u chunks, %d threads)\n",
                path_.c_str(), double(file_size) / (1024.0 * 1024.0 * 1024.0),
                h.region_count, h.chunk_count, nthreads);
        last_written_bytes_ = file_size;
        mode_ = Mode::None;
        records_.clear();
        owned_buffers_.clear();
        return true;
    }

    uint64_t last_written_bytes() const { return last_written_bytes_; }

    void free_direct_pool() {
        for (uint8_t* p : direct_pool_) {
            if (!p) continue;
            if (direct_pool_from_cb_ && cb_.free_host_buffer) cb_.free_host_buffer(p, cb_.user);
            else std::free(p);
        }
        direct_pool_.clear();
        direct_pool_bytes_ = 0;
        direct_pool_from_cb_ = false;
    }

    bool ensure_direct_pool(int nthreads, size_t buf_bytes) {
        if (int(direct_pool_.size()) >= nthreads && direct_pool_bytes_ >= buf_bytes) return true;
        free_direct_pool();
        direct_pool_.resize(size_t(nthreads), nullptr);
        direct_pool_bytes_ = buf_bytes;
        direct_pool_from_cb_ = (cb_.alloc_host_buffer != nullptr);
        for (int t = 0; t < nthreads; ++t) {
            uint8_t* p = nullptr;
            if (direct_pool_from_cb_) {
                p = static_cast<uint8_t*>(cb_.alloc_host_buffer(buf_bytes, cb_.user));
            } else {
                void* vp = nullptr;
                if (::posix_memalign(&vp, 4096, buf_bytes) == 0) p = static_cast<uint8_t*>(vp);
            }
            if (!p) { free_direct_pool(); return false; }
            direct_pool_[size_t(t)] = p;
        }
        return true;
    }

    void close() {
        free_direct_pool();
        if (fd_direct_ >= 0) {
            (void)::posix_fadvise(fd_direct_, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd_direct_);
            fd_direct_ = -1;
        }
        if (fd_ >= 0) {
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd_);
            fd_ = -1;
        }
        regions_.clear();
        chunks_.clear();
        name_to_index_.clear();
        consumed_.clear();
        records_.clear();
        owned_buffers_.clear();
        mode_ = Mode::None;
        load_total_bytes_ = 0;
        load_consumed_bytes_ = 0;
    }

private:
    bool record(const std::string& name, const void* ptr, size_t bytes, RegionKind kind) {
        if (mode_ != Mode::Record) { set_error("record outside record mode"); return false; }
        if (name.empty() || name.size() >= sizeof(RegionEntry::name) || !ptr || bytes == 0) {
            set_error("invalid record region: " + name);
            return false;
        }
        for (const auto& r : records_) {
            if (r.name == name) { set_error("duplicate recorded region: " + name); return false; }
        }
        records_.push_back({name, ptr, uint64_t(bytes), kind});
        return true;
    }

    bool restore(const std::string& name, void* ptr, size_t bytes, RegionKind kind) {
        if (mode_ != Mode::Load) { set_error("restore outside load mode"); return false; }
        if (!err_.empty()) return false;
        auto it = name_to_index_.find(name);
        if (it == name_to_index_.end()) {
            set_error("cache missing region: " + name);
            return false;
        }
        const uint32_t idx = uint32_t(it->second);
        const RegionEntry& r = regions_[idx];
        if (consumed_[idx]) {
            set_error("region restored twice: " + name);
            return false;
        }
        if (r.kind != uint32_t(kind) || r.bytes != bytes || !ptr) {
            set_error("region kind/size/pointer mismatch: " + name);
            return false;
        }
        const size_t cbytes = size_t(header_.chunk_bytes);
        const int nthreads = std::min<int>(load_threads_, int(r.chunk_count));
        const bool use_direct = (fd_direct_ >= 0);
        // 4K-aligned O_DIRECT window needs at most cbytes + 8192 bytes;
        // reuse persistent pinned pool across all regions (eliminates 82x alloc/free churn).
        const size_t pool_buf_bytes = detail::align_up(cbytes + 8192u, 4096u);
        if (kind == RegionKind::Device || use_direct) {
            if (!ensure_direct_pool(nthreads, pool_buf_bytes)) {
                set_error("staging pool allocation failed for region " + name);
                return false;
            }
        }
        std::atomic<uint32_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex mu;
        std::string werr;
        auto worker = [&](int tid) {
            uint8_t* staging = (size_t(tid) < direct_pool_.size()) ? direct_pool_[size_t(tid)] : nullptr;
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t c = next.fetch_add(1, std::memory_order_relaxed);
                if (c >= r.chunk_count) break;
                const ChunkEntry& ce = chunks_[r.first_chunk + c];
                // Compute region-relative offset from prefix chunk sizes.
                // Chunks are contiguous and all but the last equal chunk_bytes.
                const uint64_t chunk_rel = uint64_t(c) * uint64_t(cbytes);
                const uint8_t* src_ptr = nullptr;
                if (use_direct && staging) {
                    const uint64_t a_off = ce.file_offset & ~4095ULL;
                    const size_t lead = size_t(ce.file_offset - a_off);
                    const size_t a_len = size_t((lead + ce.bytes + 4095ULL) & ~4095ULL);
                    if (a_off + a_len <= header_.file_size && a_len <= direct_pool_bytes_) {
                        if (!detail::pread_full(fd_direct_, staging, a_len, a_off)) {
                            std::lock_guard<std::mutex> lk(mu);
                            if (werr.empty()) werr = "O_DIRECT pread failed for region " + name;
                            failed.store(true);
                            break;
                        }
                        src_ptr = staging + lead;
                    } else {
                        // Partial-4K final tail of file: fall back to buffered fd_.
                        if (!detail::pread_full(fd_, staging, ce.bytes, ce.file_offset)) {
                            std::lock_guard<std::mutex> lk(mu);
                            if (werr.empty()) werr = "tail pread failed for region " + name;
                            failed.store(true);
                            break;
                        }
                        src_ptr = staging;
                    }
                    if (kind == RegionKind::Host) {
                        std::memcpy(static_cast<uint8_t*>(ptr) + chunk_rel, src_ptr, ce.bytes);
                    }
                } else {
                    uint8_t* dst_host = kind == RegionKind::Host
                        ? static_cast<uint8_t*>(ptr) + chunk_rel : staging;
                    if (!detail::pread_full(fd_, dst_host, ce.bytes, ce.file_offset)) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (werr.empty()) werr = "pread failed for region " + name;
                        failed.store(true);
                        break;
                    }
                    src_ptr = dst_host;
                }
                if (fast_hash64(src_ptr, ce.bytes) != ce.checksum) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (werr.empty()) werr = "checksum mismatch in region " + name;
                    failed.store(true);
                    break;
                }
                if (kind == RegionKind::Device) {
                    uint8_t* dst = static_cast<uint8_t*>(ptr) + chunk_rel;
                    if (cb_.copy_to_dev) {
                        if (!cb_.copy_to_dev(dst, src_ptr, ce.bytes, cb_.user)) {
                            std::lock_guard<std::mutex> lk(mu);
                            if (werr.empty()) werr = "device H2D copy failed for region " + name;
                            failed.store(true);
                            break;
                        }
                    } else {
                        std::memcpy(dst, src_ptr, ce.bytes);
                    }
                }
            }
        };
        if (nthreads <= 1) {
            worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(size_t(nthreads));
            for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker, t);
            for (auto& t : ts) t.join();
        }
        if (failed.load()) {
            set_error(werr.empty() ? "restore failed: " + name : werr);
            return false;
        }
        consumed_[idx] = true;
        load_consumed_bytes_ += r.bytes;
        return true;
    }

    void set_error(const std::string& e, std::string* out = nullptr) {
        err_ = e;
        if (out) *out = e;
    }

    Mode mode_ = Mode::None;
    int fd_ = -1;
    int fd_direct_ = -1;
    std::vector<uint8_t*> direct_pool_;
    size_t direct_pool_bytes_ = 0;
    bool direct_pool_from_cb_ = false;
    Callbacks cb_{};
    WriterOptions opts_{};
    std::string dir_;
    std::string path_;
    std::string err_;
    uint8_t fp_[32]{};
    FileHeader header_{};
    std::vector<RegionEntry> regions_;
    std::vector<ChunkEntry> chunks_;
    std::unordered_map<std::string, int> name_to_index_;
    std::vector<bool> consumed_;
    std::vector<detail::RegionRecord> records_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> owned_buffers_;
    uint64_t load_total_bytes_ = 0;
    uint64_t load_consumed_bytes_ = 0;
    uint64_t last_written_bytes_ = 0;
    int load_threads_ = 8;
};

// Convenience wrapper that knows tp_size/tp_rank for filename derivation.
inline OpenResult open_pack_for_load(PackedCacheSession& s, const std::string& dir,
                                     int tp_size, int tp_rank, const uint8_t fp[32],
                                     Callbacks cb = Callbacks(), std::string* err = nullptr) {
    return s.open_for_load_file(pack_path(dir, tp_size, tp_rank, fp), fp, cb, err);
}

// ----------------------------------------------------------------------------
// Thread-local active session hooks used by optional integration sites.
// ----------------------------------------------------------------------------
namespace v2pc_active {
inline PackedCacheSession*& slot_ref() {
    static thread_local PackedCacheSession* p = nullptr;
    return p;
}
} // namespace v2pc_active

inline void set_active_session(PackedCacheSession* s) { v2pc_active::slot_ref() = s; }
inline PackedCacheSession* active_session() { return v2pc_active::slot_ref(); }
inline bool load_mode() { auto* s = active_session(); return s && s->is_load_mode(); }
inline bool record_mode() { auto* s = active_session(); return s && s->is_record_mode(); }
inline bool restore_device_region(const char* name, void* ptr, size_t bytes) {
    auto* s = active_session();
    return s && s->is_load_mode() && s->restore_device(name, ptr, bytes);
}
inline bool restore_host_region(const char* name, void* ptr, size_t bytes) {
    auto* s = active_session();
    return s && s->is_load_mode() && s->restore_host(name, ptr, bytes);
}
inline void record_device_region(const char* name, const void* ptr, size_t bytes) {
    auto* s = active_session();
    if (s && s->is_record_mode()) (void)s->record_device(name, ptr, bytes);
}
inline void record_host_region(const char* name, const void* ptr, size_t bytes) {
    auto* s = active_session();
    if (s && s->is_record_mode()) (void)s->record_host(name, ptr, bytes);
}
inline void record_host_copy_region(const char* name, const void* ptr, size_t bytes) {
    auto* s = active_session();
    if (s && s->is_record_mode()) (void)s->record_host_copy(name, ptr, bytes);
}
inline bool cached_region_size(const char* name, size_t* bytes) {
    auto* s = active_session();
    if (!s || !s->is_load_mode() || !bytes) return false;
    uint64_t n = 0;
    if (!s->region_size(name, &n)) return false;
    *bytes = size_t(n);
    return true;
}

} // namespace v2pc
} // namespace aldrise_dsv41
