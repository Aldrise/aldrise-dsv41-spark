// SPDX-License-Identifier: Apache-2.0
// Wave 43C — DSV41 lexical Slot-SAM (bounded suffix matcher over lexical events).
//
// Adapted from Qwen4 V8.2 `slot_sam_v3.h` (Apache-2.0) for ALDRISE DSV41:
//   * vocabulary size / text table are injected at init (VOCAB_SIZE = 129280),
//     so it works with any BPE tokenizer (`BpeTokenizer::decode_token`);
//   * exact token IDs are emitted (leading-space BPE variants resolved through
//     the same vocabulary), so every proposal is a literal target-vocabulary
//     token sequence and is 100% safe to graft into the target verify tree;
//   * bounded memory + deterministic behavior (no timing / no GPU state).
//
// The matcher normalizes identifiers/types/members into scoped slot events,
// indexes a bounded intra-generation tape plus an optional external corpus
// tape, and rebinds identifiers exactly when proposing a continuation.  This
// is what lets a 4..16 token copy predict *new* identifiers that only share
// the lexical shape of an earlier span (e.g. `foo_count` -> `bar_count`).
//
// Proposal policy only: no logits, accept decisions, or target state enter
// this header.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace aldrise_dsv41 {
namespace slot_sam {

using Id = int32_t;

constexpr int kMaxVocab = 262144; // DSV41 = 129280; headroom for overlay vocab
constexpr int kWindow = 20;
constexpr int kKey = 5;
constexpr int kMaxRun = 64;
constexpr int kMaxEvents = 4000000;
constexpr int kMaxScan = 24;

constexpr Id kCut = -1;
constexpr Id kEnter = -2;
constexpr Id kLeave = -3;
constexpr Id kSlot = 1 << 20;
constexpr Id kSpace = 64;
constexpr Id kFresh = 32;

constexpr int kNumRoles = 3;
constexpr int kCaps[kNumRoles] = {16, 8, 8};
constexpr int kStart[kNumRoles] = {0, 16, 24};
enum Role { Identifier = 0, Type = 1, Member = 2 };

// ---------------------------------------------------------------------------
// Vocabulary (exact BPE token text per ID)
// ---------------------------------------------------------------------------
struct Vocab {
    std::vector<std::string> text;
    std::unordered_map<std::string, Id> ids;

    bool init() {
        ids.clear();
        if (text.empty() || (int)text.size() > kMaxVocab) return false;
        ids.reserve(text.size() * 2);
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i].size() > 512) return false;
            if (text[i].empty()) continue;
            if (!ids.emplace(text[i], Id(i)).second) {
                // Duplicate text entry (aliases): keep the lowest ID.
                continue;
            }
        }
        return true;
    }

    bool valid(Id x) const {
        return x >= 0 && (size_t)x < text.size() && !text[(size_t)x].empty();
    }

    int size() const { return (int)text.size(); }

    // Build directly from a decoder callback (e.g. BpeTokenizer::decode_token).
    template <class Fn>
    bool init_from_decoder(int vocab_size, Fn&& decode_token) {
        if (vocab_size <= 0 || vocab_size > kMaxVocab) return false;
        text.assign((size_t)vocab_size, std::string());
        for (int i = 0; i < vocab_size; ++i) {
            std::string s = decode_token(i);
            if (s.size() <= 512) text[(size_t)i] = std::move(s);
        }
        return init();
    }

    bool init_from_strings(const std::vector<std::string>& v) {
        if (v.empty() || (int)v.size() > kMaxVocab) return false;
        text = v;
        return init();
    }
};

// ---------------------------------------------------------------------------
// Lexical bindings / scope
// ---------------------------------------------------------------------------
struct Name {
    std::array<Id, 8> tokens{};
    int n = 0;
    bool space = false;
    uint64_t hash = 0;
};

struct Bindings {
    std::array<Name, 32> names{};
    Name& at(int r, int j) { return names[kStart[r] + j]; }
    const Name& at(int r, int j) const { return names[kStart[r] + j]; }
    void touch(int r, int j, Name name) {
        for (int i = j; i > 0; --i) at(r, i) = at(r, i - 1);
        at(r, 0) = name;
    }
    // An unseen name is a capture in a context and a hard stop in a continuation.
    Id bind(int r, Name name) {
        int j = 0;
        while (j < kCaps[r] && (!at(r, j).n || at(r, j).hash != name.hash)) ++j;
        touch(r, std::min(j, kCaps[r] - 1), name);
        return kSlot + (name.space ? kSpace : 0) +
               (j == kCaps[r] ? kFresh + r : kStart[r] + j);
    }
};

struct Scope {
    Bindings live;
    std::vector<Bindings> parents;
    bool enter() {
        if (parents.size() >= 64) return false;
        parents.push_back(live);
        return true;
    }
    bool leave() {
        if (parents.empty()) return false;
        live = parents.back();
        parents.pop_back();
        return true;
    }
};

inline bool is_letter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}
inline bool word_char(char c) { return is_letter(c) || (c >= '0' && c <= '9'); }

inline bool keyword(const std::string& w) {
    static const std::unordered_set<std::string> words{
        "auto","if","else","for","while","do","break","case","continue","catch","try","throw",
        "switch","default","return","void","int","long","short","unsigned","signed","bool","float",
        "double","char","const","constexpr","consteval","static","inline","new","delete","virtual",
        "noexcept","override","nullptr","true","false","using","public","private","protected",
        "operator","enum","struct","class","typename","template","typedef","namespace","std",
        "this","size_t","string","vector","move","unique_ptr","shared_ptr","lock_guard","mutex",
        "int64_t","uint64_t","int32_t","uint32_t","int16_t","uint16_t","int8_t","uint8_t",
        "def","None","True","False","self","and","or","not","import","from","as","in","is",
        "pass","raise","except","finally","lambda","with","yield","async","await",
        "function","export","let","var","of","null","undefined","typeof","extends","interface",
        "func","package","type","chan","defer","go","select","fallthrough","range","map",
        "make","len","cap","append","nil","error","int64","uint64","int32","uint32","byte","rune",
        "fn","pub","impl","trait","mod","crate","mut","match","where","Some","Ok","Err",
        "usize","isize","Vec","Option","Result"
    };
    return words.count(w) != 0;
}

// The last word stays pending across append boundaries. Only a query snapshot
// flushes it. Partial BPE identifiers therefore never enter committed bindings.
struct Parser {
    Scope scope;
    std::array<Id, kWindow> tail{};
    int used = 0;
    uint64_t emitted = 0;
    Name span;
    std::string word;
    bool after_type = false, after_dot = false, escaped = false, too_long = false;
    char quote = 0, prev = 0; // '#' line comment, '*' block comment
    int overflow = 0;
    bool python = false, line_start = true, colon = false;
    int indent = 0;
    std::vector<std::pair<int, size_t>> py_frames;

    template <class Emit>
    void put(Id x, Emit& emit) {
        emit(x);
        ++emitted;
        if (x == kCut) {
            used = 0;
            after_dot = after_type = false;
            return;
        }
        if (used == kWindow) {
            std::memmove(tail.data(), tail.data() + 1, (kWindow - 1) * sizeof(Id));
            --used;
        }
        tail[used++] = x;
    }

    template <class Emit>
    void start_token(Emit& emit) {
        if (line_start && python) {
            while (!py_frames.empty() && py_frames.back().first > indent &&
                   scope.parents.size() == py_frames.back().second) {
                scope.leave();
                py_frames.pop_back();
                put(kLeave, emit);
            }
            if (colon && indent > (py_frames.empty() ? 0 : py_frames.back().first)) {
                if (scope.enter()) {
                    py_frames.emplace_back(indent, scope.parents.size());
                    put(kEnter, emit);
                } else {
                    put(kCut, emit);
                }
            }
        }
        colon = line_start = false;
    }

    template <class Emit>
    void flush(Emit& emit) {
        if (word.empty()) return;
        bool kw = keyword(word);
        if (kw) {
            for (int i = 0; i < span.n; ++i) put(span.tokens[i], emit);
        } else {
            int role = (after_dot || word.back() == '_')
                           ? Member
                           : (after_type || (word.front() >= 'A' && word.front() <= 'Z'))
                                 ? Type
                                 : Identifier;
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : word) h = (h ^ c) * 1099511628211ULL;
            span.hash = h;
            put(scope.live.bind(role, span), emit);
        }
        after_type = word == "class" || word == "struct" || word == "typename" ||
                     word == "enum" || word == "interface" || word == "type" ||
                     word == "trait" || word == "impl";
        if (word == "def") python = true;
        after_dot = false;
        span = Name{};
        word.clear();
        prev = 'x';
    }

    template <class Emit>
    void feed(const Vocab& v, Id id, Emit& emit) {
        if (!v.valid(id)) {
            flush(emit);
            put(kCut, emit);
            quote = prev = 0;
            escaped = too_long = false;
            line_start = true;
            indent = 0;
            colon = false;
            return;
        }
        const auto& s = v.text[(size_t)id];
        const int start = s[0] == ' ';
        if (!quote && !overflow && (size_t)start < s.size() &&
            (is_letter(s[(size_t)start]) ||
             (!start && (too_long || !word.empty()) && word_char(s[0]))) &&
            std::all_of(s.begin() + start, s.end(), word_char)) {
            if (start) {
                flush(emit);
                too_long = false;
            }
            if (too_long) return;
            if (!span.n) {
                if (line_start) indent += start;
                start_token(emit);
            }
            if (span.n == (int)span.tokens.size()) {
                span = Name{};
                word.clear();
                too_long = true;
                put(kCut, emit);
                return;
            }
            if (!span.n) span.space = start;
            span.tokens[span.n++] = id;
            word.append(s, (size_t)start, std::string::npos);
            return;
        }
        too_long = false;
        flush(emit);
        bool literal = !quote && !overflow;
        if (s.find("```") != std::string::npos && !quote) {
            put(kCut, emit);
            prev = 0;
            return;
        }
        for (char c : s) {
            if (c == '\n') {
                line_start = true;
                indent = 0;
            } else if (!quote && (c == ' ' || c == '\t')) {
                if (line_start) indent += c == '\t' ? 8 - indent % 8 : 1;
            } else if (!quote && c != '\r' && c != '#') {
                start_token(emit);
                colon = c == ':';
            }
            if (quote) {
                literal = false;
                if (quote == '#') {
                    if (c == '\n') quote = 0;
                } else if (quote == '*') {
                    if (prev == '*' && c == '/') quote = 0;
                } else if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == quote) {
                    quote = 0;
                }
            } else if (c == '#' || (c == '/' && prev == '/')) {
                quote = '#';
                literal = false;
            } else if (prev == '/' && c == '*') {
                quote = '*';
                literal = false;
            } else if (c == '"' || c == '\'' || c == '`') {
                quote = c;
                literal = false;
            } else {
                if (c == '{') {
                    if (overflow || !scope.enter()) {
                        ++overflow;
                        literal = false;
                    } else {
                        put(kEnter, emit);
                    }
                } else if (c == '}') {
                    if (overflow) {
                        --overflow;
                        literal = false;
                    } else if (!py_frames.empty() &&
                               py_frames.back().second == scope.parents.size()) {
                        literal = false;
                    } else if (scope.leave()) {
                        put(kLeave, emit);
                    } else {
                        scope.live = Bindings{};
                        literal = false;
                    }
                }
                if (is_letter(c) || static_cast<unsigned char>(c) >= 128) literal = false;
                if (c != ' ' && c != '\t') {
                    after_type = false;
                    after_dot = c == '.' || (prev == '-' && c == '>');
                }
            }
            prev = c;
        }
        put(literal ? id : kCut, emit);
    }
};

inline uint64_t hash5(const Id* a) {
    uint64_t h = 0;
    for (int i = 0; i < kKey; ++i) h = h * 1000003u + uint32_t(a[i]);
    return h;
}

struct Hit {
    int length = 0; // matched context events
    int run = 0;    // emitted continuation tokens
    int pos = 0;
    int count = 0;
    int source = 0; // 0 = corpus/external, 1 = intra-generation
    bool unique = false;
};

inline size_t start_of_leading_space(const std::string& t) {
    return (!t.empty() && t[0] == ' ') ? 1u : 0u;
}

// Rebind slot events against the current scope into literal token IDs.
inline int rebind(const Vocab& v, Scope scope, const Id* seq, int n, Id* out, int limit) {
    int written = 0;
    for (int i = 0; i < n && i < 3 * (limit <= 48 ? 48 : kMaxRun) && written < limit; ++i) {
        Id x = seq[i];
        if (x == kCut) break;
        if (x == kEnter) {
            if (!scope.enter()) break;
            continue;
        }
        if (x == kLeave) {
            if (!scope.leave()) break;
            continue;
        }
        if (x < kSlot) {
            out[written++] = x;
            continue;
        }
        int j = (x - kSlot) & (kSpace - 1);
        if (j >= kFresh) break;
        int r = j < 16 ? Identifier : j < 24 ? Type : Member;
        j -= kStart[r];
        Name name = scope.live.at(r, j);
        if (!name.n || name.n > limit - written) break;
        bool space = (x - kSlot) & kSpace;
        Id first = name.tokens[0];
        if (name.space != space) {
            const auto& t = v.text[(size_t)first];
            auto it = v.ids.find(space ? " " + t : t.substr(start_of_leading_space(t)));
            if (it == v.ids.end()) break;
            first = it->second;
        }
        scope.live.touch(r, j, name);
        out[written++] = first;
        for (int a = 1; a < name.n; ++a) out[written++] = name.tokens[a];
    }
    return written;
}

// One suffix chain per 5-event key. Every candidate is checked exactly, with
// bounded backoff to shorter contexts. A hash collision cannot create a match.
struct Tape {
    std::vector<Id> code, prev;
    std::unordered_map<uint64_t, Id> head;

    void clear() {
        code.clear();
        prev.clear();
        head.clear();
    }

    void append(Id x) {
        if ((int)code.size() >= kMaxEvents) return;
        code.push_back(x);
        prev.push_back(-1);
        if (code.size() < (size_t)kKey || x == kCut) return;
        auto& p = head[hash5(code.data() + code.size() - kKey)];
        prev.back() = p ? p : -1;
        p = Id(code.size()); // offset of first continuation event
    }

    Hit find(const Vocab& v, const Parser& p, int min_ctx, int limit, Id* out,
             int source) const {
        Hit best;
        if (p.used < min_ctx || p.used < kKey || limit <= 0) return best;
        limit = std::min(limit, kMaxRun);
        auto it = head.find(hash5(p.tail.data() + p.used - kKey));
        if (it == head.end()) return best;
        int scanned = 0;
        std::array<Id, kMaxRun> tmp{};
        int contenders = 0;
        for (int at = it->second; at > 0 && scanned++ < kMaxScan; at = prev[(size_t)(at - 1)]) {
            const int available = int(code.size()) - at;
            if (!available || code[(size_t)at] == kCut) continue;
            int ml = 0;
            while (ml < p.used && ml < at && p.tail[(size_t)(p.used - 1 - ml)] ==
                                               code[(size_t)(at - 1 - ml)])
                ++ml;
            if (ml < std::max({kKey, min_ctx, best.length})) continue;
            int run = rebind(v, p.scope, code.data() + at, available, tmp.data(), limit);
            if (!run) continue;
            if (ml > best.length) {
                best = Hit{};
                contenders = 0;
            }
            ++contenders;
            if (run > best.run) {
                best = {ml, run, at, 1, source, false};
                std::copy_n(tmp.data(), run, out);
            } else if (run == best.run && std::equal(tmp.begin(), tmp.begin() + run, out)) {
                ++best.count;
            }
        }
        best.unique = best.run && contenders == best.count && scanned <= kMaxScan;
        return best;
    }
};

// ---------------------------------------------------------------------------
// Corpus (optional external events; can be empty for intra-generation only)
// ---------------------------------------------------------------------------
struct Corpus {
    Vocab vocab;
    Tape tape;

    bool add(const std::vector<Id>& doc) {
        Parser p;
        auto emit = [&](Id x) { tape.append(x); };
        for (Id id : doc) {
            if (!vocab.valid(id) || (int)tape.code.size() >= kMaxEvents) return false;
            p.feed(vocab, id, emit);
        }
        p.flush(emit);
        tape.append(kCut);
        return (int)tape.code.size() <= kMaxEvents;
    }
};

// ---------------------------------------------------------------------------
// Session: commits history monotonically, maintains an intra-generation tape.
// ---------------------------------------------------------------------------
struct Session {
    Parser committed;
    Tape intra;
    std::vector<Id> history;

    void reset() {
        committed = Parser{};
        intra.clear();
        history.clear();
    }

    // Commit only. Do not run a speculative lookup just to seed a prompt.
    // Wave 73-r33: O(1) head+mid+tail prefix verification (matches DualSamDrafter)
    // to eliminate ~500 KB/round L2 scans on 15K+ batch prompts.
    void sync_history(const Corpus& c, const Id* h, int n) {
        const Vocab& v = c.vocab;
        const int cur = (int)history.size();
        bool is_prefix = (cur <= n);
        if (is_prefix && cur > 0) {
            if (cur <= 192) {
                is_prefix = (std::memcmp(history.data(), h, size_t(cur) * sizeof(Id)) == 0);
            } else {
                const int mid = (cur - 64) / 2;
                is_prefix =
                    (std::memcmp(history.data(), h, 64u * sizeof(Id)) == 0) &&
                    (std::memcmp(history.data() + mid, h + mid, 64u * sizeof(Id)) == 0) &&
                    (std::memcmp(history.data() + (cur - 64), h + (cur - 64), 64u * sizeof(Id)) == 0);
            }
        }
        if (!is_prefix) reset();
        auto append = [&](Id x) { intra.append(x); };
        for (int i = (int)history.size(); i < n; ++i) {
            committed.feed(v, h[i], append);
            history.push_back(h[i]);
        }
    }

    // Query a continuation from committed history + optional draft prefix.
    // `keep` draft tokens are fed into a *copy* of the parser (never committed).
    // Returns Hit with `run` literal tokens written to `out[0..run-1]`.
    Hit query(const Corpus& c, const Id* h, int n, const Id* draft, int keep, int min_ctx,
              Id* out, int cap) {
        if (!h || !out || n < 1 || keep < 0 || keep > 16 || (keep && !draft) || cap <= 0)
            return {};
        const Vocab& v = c.vocab;
        sync_history(c, h, n);
        Parser p = committed;
        auto ignore = [](Id) {};
        for (int j = 0; j < keep; ++j) p.feed(v, draft[j], ignore);
        p.flush(ignore);
        if (keep) {
            // Entire draft plus committed back-context must participate.
            min_ctx = std::max(min_ctx, int(p.emitted - committed.emitted) + 1);
        }
        const int limit = std::min(kMaxRun, cap);
        Hit hit = c.tape.find(v, p, min_ctx, limit, out, 0);
        Id other[kMaxRun];
        Hit local = intra.find(v, p, min_ctx, limit, other, 1);
        if (local.run &&
            (!hit.run || (local.run >= hit.run && local.length > hit.length))) {
            std::copy_n(other, local.run, out);
            return local;
        }
        return hit;
    }
};

} // namespace slot_sam
} // namespace aldrise_dsv41
