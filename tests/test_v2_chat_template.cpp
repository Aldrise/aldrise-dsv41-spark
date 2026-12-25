#include "v2_chat_template.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace aldrise_dsv41::serving;

static int g_tests_passed = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#define CHECK_EQ(a, b)                                                           \
    do {                                                                         \
        auto _va = (a);                                                          \
        auto _vb = (b);                                                          \
        if (!(_va == _vb)) {                                                     \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__                  \
                      << ": " #a " != " #b "\n  LHS: [" << _va                   \
                      << "]\n  RHS: [" << _vb << "]\n";                          \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// ============================================================================
// CLI Differential Mode (`--render-stdin`): reads a JSON chat request from
// stdin and prints either:
//   OK\n<starts_in_think 0|1> <has_tools 0|1> <thinking 0|1> <budget>\n<rendered>
// or:
//   ERR\n<error>
// ============================================================================
static int run_render_stdin_mode(bool strict_no_norm) {
    std::ostringstream ss;
    ss << std::cin.rdbuf();
    std::string input = ss.str();

    ChatRenderOptions opts;
    opts.default_add_generation_prompt = true;
    opts.normalize_tool_arguments = !strict_no_norm;
    opts.normalize_developer_role = true;

    ChatRenderResult r = render_deepseek_chat_template(input, opts);
    if (!r.ok) {
        std::cout << "ERR\n" << r.error;
        return 0;
    }
    std::cout << "OK\n"
              << (r.starts_in_think ? 1 : 0) << " "
              << (r.has_tools ? 1 : 0) << " "
              << (r.thinking_enabled ? 1 : 0) << " "
              << r.reasoning_budget << "\n"
              << r.rendered;
    return 0;
}

// ============================================================================
// Unit Tests
// ============================================================================

static void test_json_parser_and_serializer() {
    // 1. Insertion order + exact int vs float + Python spacing + UTF-8 ensure_ascii=False.
    const std::string raw =
        R"({"z": 50, "a": 1.0, "b": -0, "c": -0.0, "d": 1e5, "e": 1e16, "f": 1e-4, "g": 1e-5, "u": "你好🚀\"\\", "arr": [true, false, null, 0.35]})";
    JsonVal v;
    CHECK(parse_json(raw, v));
    CHECK(v.is_object());
    CHECK_EQ(v.obj.size(), size_t(10));
    CHECK_EQ(v.obj[0].first, std::string("z"));
    CHECK(v.find("z")->is_integer());
    CHECK_EQ(v.find("z")->iv, int64_t(50));
    CHECK(!v.find("a")->is_integer());
    CHECK(v.find("b")->is_integer());
    CHECK_EQ(v.find("b")->iv, int64_t(0));

    const std::string py = to_json_py(v);
    const std::string expected_py =
        "{\"z\": 50, \"a\": 1.0, \"b\": 0, \"c\": -0.0, \"d\": 100000.0, \"e\": 1e+16, "
        "\"f\": 0.0001, \"g\": 1e-05, \"u\": \"你好🚀\\\"\\\\\", \"arr\": [true, false, null, 0.35]}";
    CHECK_EQ(py, expected_py);

    const std::string compact = to_json_compact(v);
    CHECK(compact.find(": ") == std::string::npos);
    CHECK(compact.find(", ") == std::string::npos);

    // 2. Duplicate key updates in-place (Python dict semantics).
    JsonVal dup;
    CHECK(parse_json(R"({"first": 1, "second": 2, "first": 99})", dup));
    CHECK_EQ(to_json_py(dup), std::string("{\"first\": 99, \"second\": 2}"));

    // 3. Surrogate pair decoding (`\uD83D\uDE80` -> 🚀).
    JsonVal sp;
    CHECK(parse_json(R"({"rocket": "\uD83D\uDE80", "ctrl": "\u0007\t\n"})", sp));
    CHECK_EQ(sp.str_or("rocket", ""), std::string("\xF0\x9F\x9A\x80"));
    CHECK_EQ(to_json_py(sp), std::string("{\"rocket\": \"\xF0\x9F\x9A\x80\", \"ctrl\": \"\\u0007\\t\\n\"}"));

    // 4. Invalid lone UTF-8 bytes replaced safely with \uFFFD.
    std::string bad_utf8 = "ok";
    bad_utf8.push_back(static_cast<char>(0xFF));
    bad_utf8 += "end";
    CHECK_EQ(json_escape_utf8(bad_utf8), std::string("ok\\uFFFDend"));

    // 5. Reject malformed JSON.
    JsonVal bad;
    CHECK(!parse_json("{", bad));
    CHECK(!parse_json("{\"a\": 01}", bad));
    CHECK(!parse_json("{\"a\": 1} trailing", bad));
    CHECK(!parse_json("[1,]", bad));

    ++g_tests_passed;
}

static void test_chat_template_validation_and_edges() {
    // Invalid thinking_mode
    {
        auto r = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"bogus"})");
        CHECK(!r.ok);
        CHECK(r.error.find("Invalid thinking_mode") != std::string::npos);
    }
    // Invalid reasoning_effort: 0, 101, float 50.0, bool true, string "ultra"
    for (const char* bad_re : {"0", "101", "-5", "50.0", "true", "\"ultra\""}) {
        std::string req = std::string(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":)") +
                          bad_re + "}";
        auto r = render_deepseek_chat_template(req);
        CHECK(!r.ok);
        CHECK(r.error.find("Invalid reasoning effort") != std::string::npos);
    }
    // Valid thinking object {"type":"disabled"} vs {"type":"enabled"}
    {
        auto r_off = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}})");
        CHECK(r_off.ok);
        CHECK(!r_off.thinking_enabled);
        CHECK(!r_off.starts_in_think);
        CHECK(ends_with(r_off.rendered, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C></think>"));

        auto r_on = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled"}})");
        CHECK(r_on.ok);
        CHECK(r_on.thinking_enabled);
        CHECK(r_on.starts_in_think);
        CHECK(ends_with(r_on.rendered, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>"));
    }
    // developer role normalized identically to system role
    {
        auto r_dev = render_deepseek_chat_template(
            R"({"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"Hi"}]})");
        auto r_sys = render_deepseek_chat_template(
            R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]})");
        CHECK(r_dev.ok && r_sys.ok);
        CHECK_EQ(r_dev.rendered, r_sys.rendered);
    }
    // Unknown role rejected
    {
        auto r = render_deepseek_chat_template(
            R"({"messages":[{"role":"narrator","content":"Once upon a time"}]})");
        CHECK(!r.ok);
        CHECK(r.error.find("Unknown role: narrator") != std::string::npos);
    }
    // Image placeholder in raw text rejected
    {
        std::string req = "{\"messages\":[{\"role\":\"user\",\"content\":\"Look <\xEF\xBD\x9C"
                          "deepseek_image\xEF\xBD\x9C>\"}]}";
        auto r = render_deepseek_chat_template(req);
        CHECK(!r.ok);
        CHECK(r.error.find("image special token") != std::string::npos);
    }
    // Conflicting tool namespaces rejected
    {
        auto r = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"namespace":"a","function":{"name":"b::fn","parameters":{}}}]})");
        CHECK(!r.ok);
        CHECK(r.error.find("Conflicting tool namespaces") != std::string::npos);
    }
    // Double '::' in tool name rejected
    {
        auto r = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"function":{"name":"a::b::c","parameters":{}}}]})");
        CHECK(!r.ok);
        CHECK(r.error.find("must not contain '::'") != std::string::npos);
    }
    // Invalid task rejected
    {
        auto r = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi","task":"bad_task"}]})");
        CHECK(!r.ok);
        CHECK(r.error.find("Invalid task") != std::string::npos);
    }
    // Strict mode (normalize_tool_arguments=false) rejects string tool_call arguments
    {
        ChatRenderOptions opts;
        opts.normalize_tool_arguments = false;
        auto r = render_deepseek_chat_template(
            R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]}]})",
            opts);
        CHECK(!r.ok);
        CHECK(r.error.find("must be a dict") != std::string::npos);
    }

    ++g_tests_passed;
}

static void test_is_title_gen_request() {
    auto parse_msgs = [](const std::string& js) {
        JsonVal v;
        CHECK(parse_json(js, v));
        return v;
    };
    CHECK(is_title_gen_request(
        parse_msgs(R"([{"role":"system","content":"You are a title generator."},{"role":"user","content":"hello"}])"),
        false));
    CHECK(is_title_gen_request(
        parse_msgs(R"([{"role":"developer","content":"Generate a short title for this conversation in under 50 characters."},{"role":"user","content":"hello"}])"),
        false));
    // Disabled when tools present
    CHECK(!is_title_gen_request(
        parse_msgs(R"([{"role":"system","content":"You are a title generator."},{"role":"user","content":"hello"}])"),
        true));
    // Normal prompt
    CHECK(!is_title_gen_request(
        parse_msgs(R"([{"role":"system","content":"You are a helpful coding assistant."},{"role":"user","content":"Write quicksort."}])"),
        false));
    // Too many messages (> 3)
    CHECK(!is_title_gen_request(
        parse_msgs(R"([{"role":"system","content":"title generator"},{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}])"),
        false));

    ++g_tests_passed;
}

static void test_think_splitters_parity() {
    const std::vector<std::pair<bool, std::string>> cases = {
        {true,  "step 1\nstep 2</think>\n\nFinal answer is 42."},
        {true,  "</think>\n\nImmediate answer"},
        {true,  "reasoning with UTF-8 你好世界🚀🎉 and <tag></thi fake </think>\n\nVisible 你好!"},
        {true,  "still thinking without close tag (hit max_tokens) 你好"},
        {true,  "abc</think>"},
        {true,  "abc</think>\n\n\n"},
        {true,  ""},
        {false, "Direct answer </think> kept as content"},
        {false, "Plain text"},
    };

    const std::vector<size_t> chunk_sizes = {1, 2, 3, 5, 7, 8, 13, 1024};

    for (const auto& tc : cases) {
        const bool starts_in_think = tc.first;
        const std::string& full = tc.second;
        const SplitThinkResult ref = split_think_text(full, starts_in_think);

        for (size_t csz : chunk_sizes) {
            ThinkStreamSplitter sp(starts_in_think);
            std::string r_acc, c_acc;
            for (size_t i = 0; i < full.size(); i += csz) {
                std::string piece = full.substr(i, std::min(csz, full.size() - i));
                for (const auto& ev : sp.feed(piece)) {
                    if (ev.first) r_acc += ev.second;
                    else c_acc += ev.second;
                }
            }
            for (const auto& ev : sp.flush()) {
                if (ev.first) r_acc += ev.second;
                else c_acc += ev.second;
            }
            CHECK_EQ(r_acc, ref.reasoning);
            CHECK_EQ(c_acc, ref.content);
        }
    }

    // Verify ThinkStreamSplitter never emits invalid partial UTF-8 chunks when
    // fed complete UTF-8 chunks!
    {
        ThinkStreamSplitter sp(true);
        const std::string utf8_reasoning = "思考中：你好世界🚀1234567</think>\n答复：成功🎉";
        // Feed 3-byte Chinese chars intact (or whole string in valid UTF-8 pieces)
        std::vector<std::string> pieces = {
            "思考中：", "你好", "世界", "🚀", "12345", "67</th", "ink>\n", "答复：成功🎉"
        };
        std::string r_acc, c_acc;
        for (const auto& p : pieces) {
            for (const auto& ev : sp.feed(p)) {
                // Escaped output must never contain \uFFFD!
                CHECK(json_escape_utf8(ev.second).find("\\uFFFD") == std::string::npos);
                if (ev.first) r_acc += ev.second;
                else c_acc += ev.second;
            }
        }
        for (const auto& ev : sp.flush()) {
            CHECK(json_escape_utf8(ev.second).find("\\uFFFD") == std::string::npos);
            if (ev.first) r_acc += ev.second;
            else c_acc += ev.second;
        }
        CHECK_EQ(r_acc, std::string("思考中：你好世界🚀1234567"));
        CHECK_EQ(c_acc, std::string("答复：成功🎉"));
    }

    ++g_tests_passed;
}

static void test_dsml_tool_calls_and_streaming() {
    const std::string dsml = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";
    const std::string dsml_close = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C";

    // 1. Single tool call with string="true" multiline code & string="false" nested JSON.
    const std::string sample1 =
        "Let me check.\n" +
        dsml + " calls>\n" +
        dsml + " invoke name=\"edit_file\">\n" +
        dsml + " parameter name=\"path\" string=\"true\">src/app.py" + dsml_close + " parameter>\n" +
        dsml + " parameter name=\"code\" string=\"true\">def f(x):\n    return x < 10\n" + dsml_close + " parameter>\n" +
        dsml + " parameter name=\"meta\" string=\"false\">{\"line\": 42, \"ok\": true, \"tags\": [1, 2]}" + dsml_close + " parameter>\n" +
        dsml_close + " invoke>\n" +
        dsml_close + " calls>";

    {
        auto parsed = parse_dsml_tool_calls(sample1);
        CHECK_EQ(parsed.cleaned_content, std::string("Let me check."));
        CHECK_EQ(parsed.tool_calls.size(), size_t(1));
        CHECK_EQ(parsed.tool_calls[0].name, std::string("edit_file"));
        JsonVal args;
        CHECK(parse_json(parsed.tool_calls[0].arguments_json, args));
        CHECK_EQ(args.str_or("path", ""), std::string("src/app.py"));
        CHECK_EQ(args.str_or("code", ""), std::string("def f(x):\n    return x < 10\n"));
        CHECK(args.find("meta")->is_object());
        CHECK_EQ(args.find("meta")->int_or("line", 0), int64_t(42));
        CHECK(args.find("meta")->bool_or("ok", false));
    }

    // 2. Multi-tool + compact whitespace variant (`<｜DSML｜calls>`) + invalid JSON fallback on string="false" + zero-arg tool.
    const std::string sample2 =
        dsml + "calls>\n" +
        dsml + "invoke name=\"fs::list\">\n" +
        dsml_close + "invoke>\n" +
        dsml + " invoke name=\"calc\">\n" +
        dsml + " parameter name=\"expr\" string=\"false\">not valid json{" + dsml_close + " parameter>\n" +
        dsml + " parameter name=\"n\" string=\"false\">7" + dsml_close + " parameter>\n" +
        dsml_close + " invoke>\n" +
        dsml_close + "calls>";

    {
        auto parsed = parse_dsml_tool_calls(sample2);
        CHECK_EQ(parsed.cleaned_content, std::string(""));
        CHECK_EQ(parsed.tool_calls.size(), size_t(2));
        CHECK_EQ(parsed.tool_calls[0].name, std::string("fs::list"));
        CHECK_EQ(parsed.tool_calls[0].arguments_json, std::string("{}"));
        CHECK_EQ(parsed.tool_calls[1].name, std::string("calc"));
        JsonVal a1;
        CHECK(parse_json(parsed.tool_calls[1].arguments_json, a1));
        CHECK_EQ(a1.str_or("expr", ""), std::string("not valid json{"));
        CHECK_EQ(a1.int_or("n", 0), int64_t(7));
    }

    // 3. DsmlToolStreamFilter across chunk sizes (1 byte, 3 bytes, 7 bytes, full)
    for (size_t csz : {size_t(1), size_t(3), size_t(7), size_t(64), size_t(1024)}) {
        // 3a. Normal text + DSML tool call
        DsmlToolStreamFilter f;
        std::string streamed;
        for (size_t i = 0; i < sample1.size(); i += csz) {
            streamed += f.feed(sample1.substr(i, std::min(csz, sample1.size() - i)));
        }
        auto fl = f.flush();
        CHECK_EQ(streamed, std::string("Let me check.\n"));
        CHECK_EQ(fl.trailing_text, std::string(""));
        CHECK_EQ(fl.tool_calls.size(), size_t(1));
        CHECK_EQ(fl.tool_calls[0].name, std::string("edit_file"));

        // 3b. Plain text containing `<`, `<=`, `<html>` -> streams with no false tool calls
        const std::string plain = "Check if a < b and c <= d in <div>hello</div>! <";
        DsmlToolStreamFilter f2;
        std::string out2;
        for (size_t i = 0; i < plain.size(); i += csz) {
            out2 += f2.feed(plain.substr(i, std::min(csz, plain.size() - i)));
        }
        CHECK(!f2.is_buffering());
        auto fl2 = f2.flush();
        out2 += fl2.trailing_text;
        CHECK(fl2.tool_calls.empty());
        CHECK_EQ(out2, plain);

        // 3c. Mentioning `<｜DSML｜` in prose without a valid block -> flushes plain text cleanly
        const std::string fake = "The token is " + dsml + " in DeepSeek docs.";
        DsmlToolStreamFilter f3;
        std::string out3;
        for (size_t i = 0; i < fake.size(); i += csz) {
            out3 += f3.feed(fake.substr(i, std::min(csz, fake.size() - i)));
        }
        CHECK(f3.is_buffering());
        auto fl3 = f3.flush();
        out3 += fl3.trailing_text;
        CHECK(fl3.tool_calls.empty());
        CHECK_EQ(out3, fake);
    }

    // 4. OpenAI tool_calls JSON formatting
    {
        auto parsed = parse_dsml_tool_calls(sample2);
        JsonVal arr, delta_arr;
        CHECK(parse_json(format_openai_tool_calls_json(parsed.tool_calls), arr));
        CHECK(arr.is_array() && arr.arr.size() == 2);
        CHECK_EQ(arr.arr[0].find("function")->str_or("name", ""), std::string("fs::list"));

        CHECK(parse_json(format_openai_tool_calls_delta_json(parsed.tool_calls), delta_arr));
        CHECK(delta_arr.is_array() && delta_arr.arr.size() == 2);
        CHECK_EQ(delta_arr.arr[1].int_or("index", -1), int64_t(1));
    }

    ++g_tests_passed;
}

static void test_stop_sequence_filter() {
    struct Case {
        std::string text;
        std::vector<std::string> stops;
    };
    const std::vector<Case> cases = {
        {"hello world STOP trailing", {"STOP"}},
        {"hello world", {"STOP"}},
        {"xxabcdeyy", {"ab", "abcde"}},
        {"xxabcdeyy", {"abcde", "bc"}},
        {"xxabcxyy",  {"abcde", "bc"}},
        {"xxabcd",    {"abcde", "bc"}}, // trailing deferred match resolved on flush!
        {"zab123",    {"ab", "zab"}},
        {"xyz123",    {"yz", "xyz"}},
        {"alpha\n\nUser: hi", {"\nUser:", "\n\nUser:"}},
        {"UTF-8 你好停止后面", {"停止"}},
        {"partial prefix ST", {"STOP"}},
        {"no stops here", {}},
    };

    for (const auto& c : cases) {
        std::string ref_match;
        bool ref_stopped = false;
        std::string ref_out = apply_stop_sequences(c.text, c.stops, ref_match, &ref_stopped);

        for (size_t csz : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(64)}) {
            StopSequenceFilter f(c.stops);
            std::string acc;
            for (size_t i = 0; i < c.text.size(); i += csz) {
                acc += f.feed(c.text.substr(i, std::min(csz, c.text.size() - i)));
                if (f.stopped) break;
            }
            acc += f.flush();
            CHECK_EQ(acc, ref_out);
            CHECK_EQ(f.stopped, ref_stopped);
            CHECK_EQ(f.matched_stop, ref_match);
        }
    }

    // extract_stop_sequences: string vs array + 8-item cap
    {
        JsonVal b1, b2;
        CHECK(parse_json(R"({"stop": "\nEND"})", b1));
        auto s1 = extract_stop_sequences(b1, "stop", 8);
        CHECK_EQ(s1.size(), size_t(1));
        CHECK_EQ(s1[0], std::string("\nEND"));

        CHECK(parse_json(R"({"stop": ["1","2","3","4","5","6","7","8","9","10"]})", b2));
        auto s2 = extract_stop_sequences(b2, "stop", 8);
        CHECK_EQ(s2.size(), size_t(8));
        CHECK_EQ(s2[7], std::string("8"));
    }

    ++g_tests_passed;
}

static void test_anthropic_api_conversion_and_streaming() {
    // 1. Conversion with block-array system, multi-turn thinking + tool_use + tool_result(is_error), tools, thinking enabled.
    const std::string anth_req = R"({
        "model": "claude-sonnet-4-5",
        "max_tokens": 4096,
        "temperature": 0.2,
        "top_p": 0.9,
        "stream": true,
        "stop_sequences": ["</done>", "HALT"],
        "cache_salt": "session-42",
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "system": [
            {"type": "text", "text": "You are Claude."},
            {"type": "text", "text": "Use tools carefully."}
        ],
        "tools": [{
            "name": "bash",
            "description": "Run shell command",
            "input_schema": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"]
            }
        }],
        "messages": [
            {"role": "user", "content": "Check uptime."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I should run uptime."},
                {"type": "text", "text": "Running uptime."},
                {"type": "tool_use", "id": "toolu_01", "name": "bash", "input": {"cmd": "uptime"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "is_error": true, "content": [{"type": "text", "text": "command failed"}]},
                {"type": "text", "text": "Try again."}
            ]}
        ]
    })";

    auto conv = convert_anthropic_to_deepseek_chat(anth_req);
    CHECK(conv.ok);
    CHECK(conv.want_thinking);
    CHECK(conv.has_tools);
    CHECK(conv.stream);
    CHECK_EQ(conv.max_tokens, 4096);
    CHECK_EQ(conv.max_think_tokens, 1024);
    CHECK_EQ(conv.rendered.reasoning_budget, 50); // budget_tokens <= 2048 -> "low" (50)
    CHECK(conv.rendered.starts_in_think);
    CHECK_EQ(conv.stop_sequences.size(), size_t(2));
    CHECK_EQ(conv.cache_salt, std::string("session-42"));
    CHECK(conv.rendered.rendered.find("You are Claude.\n\nUse tools carefully.") != std::string::npos);
    CHECK(conv.rendered.rendered.find("I should run uptime.</think>Running uptime.") != std::string::npos);
    CHECK(conv.rendered.rendered.find("<tool_result>Error: command failed</tool_result>") != std::string::npos);
    CHECK(conv.rendered.rendered.find("Try again.") != std::string::npos);
    CHECK(ends_with(conv.rendered.rendered, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>"));

    // 2. Non-thinking default when `thinking` omitted, plus error on missing `messages`.
    {
        auto c2 = convert_anthropic_to_deepseek_chat(
            R"({"model":"m","system":"Sys","messages":[{"role":"user","content":"Hi"}]})");
        CHECK(c2.ok);
        CHECK(!c2.want_thinking);
        CHECK(!c2.rendered.starts_in_think);
        CHECK(ends_with(c2.rendered.rendered, "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C></think>"));

        auto c_err = convert_anthropic_to_deepseek_chat(R"({"model":"m"})");
        CHECK(!c_err.ok);
        CHECK_EQ(c_err.error, std::string("messages array required"));
    }

    // 3. Non-streaming JSON response + count_tokens + error JSON
    {
        AnthropicResponseParams p;
        p.id = "msg_test_123";
        p.model = "deepseek-v4.1-flash-1214";
        p.want_thinking = true;
        p.reasoning = "Thought process";
        p.content = "Here is the tool call.";
        p.tool_calls.push_back({"toolu_abc", "bash", "{\"cmd\": \"ls\"}"});
        p.stop_reason = "tool_use";
        p.has_stop_sequence = false;
        p.usage = {120, 0, 80, 45};

        std::string js = format_anthropic_json_response(p);
        JsonVal parsed;
        CHECK(parse_json(js, parsed));
        CHECK_EQ(parsed.str_or("id", ""), std::string("msg_test_123"));
        CHECK_EQ(parsed.str_or("type", ""), std::string("message"));
        CHECK_EQ(parsed.str_or("role", ""), std::string("assistant"));
        CHECK_EQ(parsed.str_or("stop_reason", ""), std::string("tool_use"));
        CHECK(parsed.find("stop_sequence")->is_null());
        CHECK_EQ(parsed.find("content")->arr.size(), size_t(3));
        CHECK_EQ(parsed.find("content")->arr[0].str_or("type", ""), std::string("thinking"));
        CHECK_EQ(parsed.find("content")->arr[1].str_or("type", ""), std::string("text"));
        CHECK_EQ(parsed.find("content")->arr[2].str_or("type", ""), std::string("tool_use"));
        CHECK_EQ(parsed.find("content")->arr[2].find("input")->str_or("cmd", ""), std::string("ls"));
        CHECK_EQ(parsed.find("usage")->int_or("cache_read_input_tokens", -1), int64_t(80));

        JsonVal ct;
        CHECK(parse_json(format_anthropic_count_tokens_json(321), ct));
        CHECK_EQ(ct.int_or("input_tokens", -1), int64_t(321));

        JsonVal er;
        CHECK(parse_json(format_anthropic_error_json("invalid_request_error", "bad req"), er));
        CHECK_EQ(er.find("error")->str_or("type", ""), std::string("invalid_request_error"));
    }

    // 4. AnthropicSseWriter full lifecycle + valid JSON on EVERY SSE event!
    {
        AnthropicSseWriter w("msg_sse_1", "deepseek-v4.1-flash-1214", 200, true);
        std::string stream_out;
        stream_out += w.emit_message_start(0, 150);
        stream_out += w.emit_thinking_delta("Plan: ");
        stream_out += w.emit_thinking_delta("run tool.");
        stream_out += w.emit_text_delta("Calling bash.");
        stream_out += w.emit_tool_use_complete({"toolu_99", "bash", "{\"cmd\": \"pwd\"}"});
        stream_out += w.emit_finish("tool_use", false, "", 33, 150);

        // Parse every `event: <name>\ndata: <json>\n\n` frame!
        std::vector<std::string> events;
        size_t pos = 0;
        while (pos < stream_out.size()) {
            size_t end = stream_out.find("\n\n", pos);
            CHECK(end != std::string::npos);
            std::string frame = stream_out.substr(pos, end - pos);
            pos = end + 2;
            size_t nl = frame.find('\n');
            CHECK(nl != std::string::npos);
            std::string ev_line = frame.substr(0, nl);
            std::string da_line = frame.substr(nl + 1);
            CHECK(starts_with(ev_line, "event: "));
            CHECK(starts_with(da_line, "data: "));
            std::string ev_name = ev_line.substr(7);
            std::string da_json = da_line.substr(6);
            JsonVal ev_obj;
            CHECK(parse_json(da_json, ev_obj));
            CHECK_EQ(ev_obj.str_or("type", ""), ev_name);
            events.push_back(ev_name);
        }
        const std::vector<std::string> expected_events = {
            "message_start",
            "content_block_start", // 0: thinking
            "content_block_delta", // thinking_delta
            "content_block_delta", // thinking_delta
            "content_block_delta", // signature_delta
            "content_block_stop",  // stop 0
            "content_block_start", // 1: text
            "content_block_delta", // text_delta
            "content_block_stop",  // stop 1
            "content_block_start", // 2: tool_use
            "content_block_delta", // input_json_delta
            "content_block_stop",  // stop 2
            "message_delta",
            "message_stop"
        };
        CHECK(events == expected_events);
        CHECK(w.saw_tool_use());
    }

    // 5. AnthropicSseWriter empty-output emits fallback empty text block.
    {
        AnthropicSseWriter w("msg_empty", "m", 10, false);
        std::string s = w.emit_message_start() + w.emit_finish("end_turn", false, "", 0, 0);
        CHECK(s.find("\"content_block\":{\"type\":\"text\",\"text\":\"\"}") != std::string::npos);
        CHECK(s.find("event: message_stop") != std::string::npos);
    }

    ++g_tests_passed;
}

static void test_logprobs_stream_options_and_metrics() {
    // 1. Validation matching Qwen4 V8.2 PR #26
    auto check_lp = [](const std::string& js, bool expect_ok, int expect_top) {
        JsonVal v;
        CHECK(parse_json(js, v));
        int top = -99;
        std::string err;
        bool ok = validate_chat_logprobs_params(v, top, err);
        CHECK_EQ(ok, expect_ok);
        if (expect_ok) CHECK_EQ(top, expect_top);
    };
    check_lp(R"({})", true, -1);
    check_lp(R"({"logprobs": false})", true, -1);
    check_lp(R"({"logprobs": true})", true, 0);
    check_lp(R"({"logprobs": true, "top_logprobs": 5})", true, 5);
    check_lp(R"({"logprobs": true, "top_logprobs": 20})", true, 20);
    check_lp(R"({"logprobs": "yes"})", false, -1);
    check_lp(R"({"logprobs": true, "top_logprobs": 21})", false, -1);
    check_lp(R"({"logprobs": true, "top_logprobs": 2.5})", false, -1);
    check_lp(R"({"top_logprobs": 3})", false, -1);

    // 2. Formatter exact structure + bytes array
    std::string lp_json = format_chat_first_token_logprobs_json(
        "Hi", -0.125f, {{"Hi", -0.125f}, {"你", -2.5f}, {"nan_tok", std::numeric_limits<float>::quiet_NaN()}});
    JsonVal parsed;
    CHECK(parse_json(lp_json, parsed));
    const JsonVal* content = parsed.find("content");
    CHECK(content && content->is_array() && content->arr.size() == 1);
    const JsonVal& item0 = content->arr[0];
    CHECK_EQ(item0.str_or("token", ""), std::string("Hi"));
    CHECK(std::fabs(item0.num_or("logprob", 0.0) - (-0.125)) < 1e-6);
    CHECK_EQ(item0.find("bytes")->arr.size(), size_t(2));
    CHECK_EQ(item0.find("bytes")->arr[0].iv, int64_t('H'));
    CHECK_EQ(item0.find("bytes")->arr[1].iv, int64_t('i'));
    const JsonVal* tops = item0.find("top_logprobs");
    CHECK(tops && tops->is_array() && tops->arr.size() == 3);
    CHECK_EQ(tops->arr[1].find("bytes")->arr.size(), size_t(3)); // UTF-8 "你" = E4 BD A0
    CHECK_EQ(tops->arr[1].find("bytes")->arr[0].iv, int64_t(0xE4));
    CHECK(tops->arr[2].find("logprob")->is_null());

    // 3. stream_options
    {
        JsonVal v;
        CHECK(parse_json(R"({"stream":true,"stream_options":{"include_usage":true}})", v));
        auto so = parse_stream_options(v);
        CHECK(so.has_stream_options && so.include_usage);
    }

    // 4. Prometheus metrics
    {
        PrometheusMetricsSnapshot snap;
        snap.prompt_tokens = 1234;
        snap.generation_tokens = 567;
        snap.prefix_hits = 890;
        snap.active_requests = 4;
        std::string prom = format_prometheus_metrics(snap);
        CHECK(prom.find("vllm:prompt_tokens_total{model_name=\"deepseek-v4.1-flash-1214\"} 1234.0\n") != std::string::npos);
        CHECK(prom.find("vllm:generation_tokens_total{model_name=\"deepseek-v4.1-flash-1214\"} 567.0\n") != std::string::npos);
        CHECK(prom.find("dsv41_batch:active_requests{model_name=\"deepseek-v4.1-flash-1214\"} 4.0\n") != std::string::npos);
    }

    ++g_tests_passed;
}

static void test_pre_tokenized_prompt_spacing() {
    // Compact writers send "prompt":[1,2]; Python's json.dumps puts a space after ':'.
    const std::vector<int32_t> want{0, 128803, 42};
    for (const char* text : {
             R"({"model":"m","prompt":[0,128803,42],"max_tokens":1})",
             R"({"model": "m", "prompt": [0, 128803, 42], "max_tokens": 1})",
             "{\"model\" :\t\"m\", \"prompt\" :\n [ 0 , 128803 , 42 ], \"max_tokens\" : 1}",
             R"({"prompt_token_ids": [0, 128803, 42]})"}) {
        JsonVal v;
        std::vector<int32_t> ids;
        bool pre = false;
        CHECK(parse_json_with_fast_ids(text, std::strlen(text), v, &ids, &pre, 1048576, 129280));
        CHECK(pre);
        CHECK(ids == want);
    }
    // Text prompts, with or without the space, stay text.
    for (const char* text : {R"({"prompt":"[1, 2]"})", R"({"prompt": "[1, 2]"})"}) {
        JsonVal v;
        std::vector<int32_t> ids;
        bool pre = false;
        CHECK(parse_json_with_fast_ids(text, std::strlen(text), v, &ids, &pre, 1048576, 129280));
        CHECK(!pre && ids.empty());
    }
    ++g_tests_passed;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--render-stdin") == 0) {
        bool strict_no_norm = (argc >= 3 && std::strcmp(argv[2], "--no-norm") == 0);
        return run_render_stdin_mode(strict_no_norm);
    }

    test_json_parser_and_serializer();
    test_pre_tokenized_prompt_spacing();
    test_chat_template_validation_and_edges();
    test_is_title_gen_request();
    test_think_splitters_parity();
    test_dsml_tool_calls_and_streaming();
    test_stop_sequence_filter();
    test_anthropic_api_conversion_and_streaming();
    test_logprobs_stream_options_and_metrics();

    std::printf("ALL %d C++17 UNIT TEST SUITES PASSED!\n", g_tests_passed);
    return 0;
}
