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

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace aldrise_dsv41;

// Minimal engine stubs so this standalone test can link against http_server.o
// without pulling in CUDA/GPU modules.
namespace aldrise_dsv41 {
AldriseDsv41Engine::AldriseDsv41Engine() : impl_(nullptr) {}
AldriseDsv41Engine::~AldriseDsv41Engine() {}
bool AldriseDsv41Engine::init(const Config&) { return false; }
void AldriseDsv41Engine::shutdown() {}
void AldriseDsv41Engine::run_worker_loop() {}
bool AldriseDsv41Engine::generate(const std::vector<int32_t>&, const GenerationParams&,
                                  std::vector<int32_t>*, GenerationMetrics*,
                                  void (*)(int32_t, void*), void*) { return false; }
} // namespace aldrise_dsv41

namespace {

static int g_fail = 0;
static int g_pass = 0;

static void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static std::string ids_str(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(ids[i]);
    }
    s += "]";
    return s;
}

} // namespace

int main(int argc, char** argv) {
    std::string default_tok = "./models/DeepSeek-V4.1-Flash-1214/tokenizer.json";
    if (const char* env_mdir = std::getenv("ALDRISE_MODEL_DIR")) {
        default_tok = std::string(env_mdir) + "/tokenizer.json";
    }
    const char* tok_path = default_tok.c_str();
    if (argc > 1) tok_path = argv[1];

    BpeTokenizer tok;
    if (!tok.load(tok_path)) {
        std::fprintf(stderr, "FATAL: cannot load %s\n", tok_path);
        return 1;
    }
    std::printf("Loaded tokenizer: vocab_size=%d\n", tok.vocab_size());
    check(tok.vocab_size() == 129280, "vocab_size == 129280");

    auto expect_single = [&](const char* text, int32_t id) {
        auto ids = tok.encode(text, false);
        bool ok = ids.size() == 1 && ids[0] == id;
        if (!ok) {
            std::fprintf(stderr, "  text='%s' got ids=%s expected [%d]\n",
                         text, ids_str(ids).c_str(), id);
        }
        check(ok, std::string("encode('") + text + "') == " + std::to_string(id));
        check(tok.decode_token(id) == text, std::string("decode_token(") + std::to_string(id) + ")");
    };

    expect_single("<｜begin▁of▁sentence｜>", 0);
    expect_single("<｜end▁of▁sentence｜>", 1);
    expect_single("<｜▁pad▁｜>", 2);
    expect_single("<｜User｜>", 128803);
    expect_single("<｜Assistant｜>", 128804);
    expect_single("<think>", 128821);
    expect_single("</think>", 128822);

    const std::vector<std::string> roundtrip = {
        "Hello, world!",
        "int main() { return 0; }",
        "{\"key\": [1, 2, 3], \"nested\": {\"ok\": true}}",
        "What is the integral of x^2 from 0 to 3? Answer: 9.",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "The quick brown fox jumps over 13 lazy dogs.\n\n\t  spaces",
        "A<｜User｜>B<think>C</think>D",
        "你好，世界！DeepSeek V4.1",
        "1234567890 and 42 and 3.14159",
        "  leading spaces and trailing spaces   ",
        "mixed_CASE-identifier::foo(bar, baz) != nullptr",
    };
    for (const auto& s : roundtrip) {
        auto ids = tok.encode(s, false);
        std::string back = tok.decode(ids);
        if (back != s) {
            std::fprintf(stderr, "  roundtrip mismatch for '%s' -> ids=%s -> '%s'\n",
                         s.c_str(), ids_str(ids).c_str(), back.c_str());
        }
        check(back == s, std::string("roundtrip: ") + s);
    }

    // encode(add_bos=true) prepends token 0
    {
        auto ids = tok.encode("hello", true);
        check(!ids.empty() && ids[0] == 0, "encode(add_bos=true) prepends BOS");
        auto ids2 = tok.encode("hello", false);
        check(ids.size() == ids2.size() + 1, "add_bos adds exactly one token");
    }

    // Chat template (thinking disabled)
    {
        std::vector<std::pair<std::string, std::string>> msgs = {{"user", "Hello"}};
        std::string expected =
            "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>";
        auto ids = tok.encode_chat(msgs, false);
        auto ref = tok.encode(expected, false);
        check(ids == ref, "encode_chat(user, thinking=false) matches template string");
        std::string decoded = tok.decode(ids);
        check(decoded == expected, "encode_chat(user) decode matches expected text");
        if (ids != ref) {
            std::fprintf(stderr, "  got=%s\n  ref=%s\n", ids_str(ids).c_str(), ids_str(ref).c_str());
        }
    }

    // Chat template (thinking enabled)
    {
        std::vector<std::pair<std::string, std::string>> msgs = {{"user", "Hi"}};
        std::string expected =
            "<｜begin▁of▁sentence｜><｜System｜>"
            "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            "<｜User｜>Hi<｜Assistant｜><think>";
        auto ids = tok.encode_chat(msgs, true);
        auto ref = tok.encode(expected, false);
        check(ids == ref, "encode_chat(user, thinking=true) matches template string");
        std::string decoded = tok.decode(ids);
        check(decoded == expected, "encode_chat(user, thinking=true) decode matches");
        if (ids != ref) {
            std::fprintf(stderr, "  got=%s\n  ref=%s\n", ids_str(ids).c_str(), ids_str(ref).c_str());
        }
    }

    // Multi-turn chat
    {
        std::vector<std::pair<std::string, std::string>> msgs = {
            {"user", "1+1?"}, {"assistant", "2"}, {"user", "3+3?"}};
        std::string expected =
            "<｜begin▁of▁sentence｜>"
            "<｜User｜>1+1?<｜Assistant｜></think>2<｜end▁of▁sentence｜>"
            "<｜User｜>3+3?<｜Assistant｜></think>";
        auto ids = tok.encode_chat(msgs, false);
        auto ref = tok.encode(expected, false);
        check(ids == ref, "encode_chat multi-turn (thinking=false)");
        if (ids != ref) {
            std::fprintf(stderr, "  got=%s\n  ref=%s\n", ids_str(ids).c_str(), ids_str(ref).c_str());
        }
    }

    std::printf("PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
