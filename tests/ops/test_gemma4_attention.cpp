// Gemma 4 attention oracles.
#include "core/temporary_switches.h"
#include "infernix/ops/gemma4_attention.h"
#include "ops/launcher/gemma4_attention.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int kPage = 64;
// From this many query tokens on, attention runs on the tensor-core path.
constexpr int kMmaMinTokens = 64;
constexpr PointwiseCriterion kCriterion{2.0e-5, 8.0e-3};

// Configure before the immutable temporary-switch snapshot is first read.
bool configure_split(int argc, char** argv) {
    if (argc == 1) { return true; }
    if (argc != 3) { return false; }
    const std::string_view key(argv[1]), value(argv[2]);
    int segments = -1;
    if (key == "--split" && (value == "0" || value == "1")) {
        segments = value == "0" ? 1 : 0;
    } else if (key == "--segments") {
        for (int n = 1; n <= 13; ++n) {
            if (value == std::to_string(n)) { segments = n; break; }
        }
    }
    if (segments < 0) { return false; }
    const std::string setting = std::to_string(segments);
#ifdef _WIN32
    return _putenv_s("INFERNIX_TMP_GEMMA4_ATTN_SPLIT_K", setting.c_str()) == 0;
#else
    return setenv("INFERNIX_TMP_GEMMA4_ATTN_SPLIT_K", setting.c_str(), 1) == 0;
#endif
}

// Logical page p lives in physical page pages - 1 - p, so the block table is exercised.
std::size_t kv_index(int head_dim, int kv_heads, int pages, int head, int position, int dim) {
    const int slot     = position % kPage;
    const int physical = pages - 1 - position / kPage;
    return (static_cast<std::size_t>(head_dim) * kPage *
            (static_cast<std::size_t>(head) + static_cast<std::size_t>(kv_heads) * physical)) +
           static_cast<std::size_t>(head_dim) * slot + static_cast<std::size_t>(dim);
}

// Queries sit at the last `tokens` of `kv_len` cached positions.
// `spans` are image spans (absolute positions): a query inside one also sees the span's later keys within the window.
int run_case(const char* base_label, int head_dim, int q_heads, int kv_heads, int tokens,
             int kv_len, int window, float scale = 1.0f, const std::vector<std::pair<int, int>>& spans = {}) {
    const std::string name(base_label);
    const char* label = name.c_str();
    const int pages            = (kv_len + kPage - 1) / kPage;
    const int first_query      = kv_len - tokens;
    const std::size_t q_count  = static_cast<std::size_t>(head_dim) * q_heads * tokens;
    const std::size_t kv_count = static_cast<std::size_t>(head_dim) * kPage * kv_heads * pages;
    std::vector<float> q(q_count), k(kv_count, 0.0f), v(kv_count, 0.0f);
    fill_uniform(q, 70u, -1.0f, 1.0f);
    round_to_bf16(q);
    std::vector<float> k_logical(static_cast<std::size_t>(head_dim) * kv_heads * kv_len);
    std::vector<float> v_logical = k_logical;
    fill_uniform(k_logical, 71u, -1.0f, 1.0f);
    fill_uniform(v_logical, 72u, -1.0f, 1.0f);
    round_to_bf16(k_logical);
    round_to_bf16(v_logical);
    for (int position = 0; position < kv_len; ++position) {
        for (int head = 0; head < kv_heads; ++head) {
            for (int dim = 0; dim < head_dim; ++dim) {
                const std::size_t logical =
                    (static_cast<std::size_t>(position) * kv_heads + head) * head_dim + dim;
                k[kv_index(head_dim, kv_heads, pages, head, position, dim)] = k_logical[logical];
                v[kv_index(head_dim, kv_heads, pages, head, position, dim)] = v_logical[logical];
            }
        }
    }

    const int group = q_heads / kv_heads;
    // FP64 reference for the given per-token positions; a negative position sees no key and
    // yields a zero row.
    const auto oracle = [&](const std::vector<std::int32_t>& at) {
        std::vector<double> expected(q_count, 0.0);
        std::vector<double> scores;
        for (int token = 0; token < tokens; ++token) {
            const int position = at[static_cast<std::size_t>(token)];
            if (position < 0) { continue; }
            for (int qh = 0; qh < q_heads; ++qh) {
                const int kvh   = qh / group;
                const int first = window == 0 ? 0 : std::max(0, position - window + 1);
                int last        = position;
                for (const auto& span : spans) {
                    if (position >= span.first && position < span.second) {
                        last = std::max(position, std::min(span.second - 1, position + window - 1));
                    }
                }
                scores.assign(static_cast<std::size_t>(last - first + 1), 0.0);
                double max_score = -1.0e300;
                for (int key = first; key <= last; ++key) {
                    double dot = 0.0;
                    for (int dim = 0; dim < head_dim; ++dim) {
                        dot += static_cast<double>(
                                   q[(static_cast<std::size_t>(token) * q_heads + qh) * head_dim +
                                     dim]) *
                               k_logical[(static_cast<std::size_t>(key) * kv_heads + kvh) *
                                             head_dim +
                                         dim];
                    }
                    scores[static_cast<std::size_t>(key - first)] = dot * scale;
                    max_score = std::max(max_score, dot * scale);
                }
                double sum = 0.0;
                for (double& value : scores) {
                    value = std::exp(value - max_score);
                    sum += value;
                }
                double* row = &expected[(static_cast<std::size_t>(token) * q_heads + qh) * head_dim];
                for (int key = first; key <= last; ++key) {
                    const double weight = scores[static_cast<std::size_t>(key - first)] / sum;
                    for (int dim = 0; dim < head_dim; ++dim) {
                        row[dim] += weight *
                                    v_logical[(static_cast<std::size_t>(key) * kv_heads + kvh) *
                                                  head_dim +
                                              dim];
                    }
                }
            }
        }
        return expected;
    };
    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i) { positions[static_cast<std::size_t>(i)] = first_query + i; }
    const std::vector<double> expected = oracle(positions);

    auto bits = [](const std::vector<float>& values) {
        std::vector<std::uint16_t> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) { out[i] = f32_to_bf16(values[i]); }
        return out;
    };
    const auto q_bits = bits(q);
    const auto k_bits = bits(k);
    const auto v_bits = bits(v);
    GuardedDeviceBuffer dq(q_bits.size() * 2), dk(k_bits.size() * 2), dv(v_bits.size() * 2),
        dout(q_bits.size() * 2);
    std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
    for (int page = 0; page < pages; ++page) {
        table[static_cast<std::size_t>(page)] = pages - 1 - page;
    }
    GuardedDeviceBuffer dtable(table.size() * sizeof(std::int32_t)),
        dpos(positions.size() * sizeof(std::int32_t));
    dq.copy_from_host(q_bits.data(), dq.bytes());
    dk.copy_from_host(k_bits.data(), dk.bytes());
    dv.copy_from_host(v_bits.data(), dv.bytes());
    dtable.copy_from_host(table.data(), dtable.bytes());
    dpos.copy_from_host(positions.data(), dpos.bytes());
    Tensor q_tensor(dq.data(), DType::BF16, {head_dim, q_heads, tokens});
    Tensor k_tensor(dk.data(), DType::BF16, {head_dim, kPage, kv_heads, pages});
    Tensor v_tensor(dv.data(), DType::BF16, {head_dim, kPage, kv_heads, pages});
    Tensor table_tensor(dtable.data(), DType::I32, {pages});
    Tensor pos_tensor(dpos.data(), DType::I32, {tokens});
    Tensor out_tensor(dout.data(), DType::BF16, {head_dim, q_heads, tokens});
    const std::size_t capacity =
        ops::gemma4_attention_workspace_capacity_bytes(head_dim, q_heads, kv_heads, tokens);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    const ops::Gemma4CacheView cache{ops::Gemma4KvFormat::BFloat16, &k_tensor, &v_tensor,
                                    nullptr, nullptr, &table_tensor};
    ops::Gemma4AttentionSpans span_set;
    for (const auto& span : spans) {
        span_set.begin[span_set.count] = span.first;
        span_set.end[span_set.count++] = span.second;
    }
    const ops::Gemma4AttentionSpans* span_ptr = spans.empty() ? nullptr : &span_set;
    ops::gemma4_attention(q_tensor, cache, pos_tensor, window, scale,
                          out_tensor, workspace, nullptr, 0, span_ptr);
    cuda_synchronize();
    std::vector<std::uint16_t> first_bits(q_count), second_bits(q_count);
    dout.copy_to_host(first_bits.data(), dout.bytes());
    int failures =
        verify_pointwise(label, from_device_bf16(dout.data(), q_count), expected, kCriterion);
    ops::gemma4_attention(q_tensor, cache, pos_tensor, window, scale,
                          out_tensor, workspace, nullptr, 0, span_ptr);
    cuda_synchronize();
    dout.copy_to_host(second_bits.data(), dout.bytes());
    if (second_bits != first_bits) {
        std::cerr << label << ": a second run changed the output\n";
        ++failures;
    }
    if (tokens < kMmaMinTokens && spans.empty()) {
        // The decode grid is fixed at capture and every key range comes from the device
        // positions: capture at early positions, replay at the real ones (the context grows
        // under the captured grid), then at the early ones again, then with no visible key.
        std::vector<std::int32_t> early(positions.size());
        for (std::size_t i = 0; i < early.size(); ++i) { early[i] = positions[i] / 3; }
        const std::vector<std::int32_t> none(positions.size(), -1);
        const auto upload = [&](const std::vector<std::int32_t>& at) {
            dpos.copy_from_host(at.data(), dpos.bytes());
        };
        cudaStream_t stream;
        cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
        upload(early);
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                   "cudaStreamBeginCapture");
        ops::gemma4_attention(q_tensor, cache, pos_tensor, window, scale, out_tensor, workspace,
                              stream);
        cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                   "cudaGraphInstantiate");
        upload(positions);
        cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
        cuda_synchronize(stream);
        std::vector<std::uint16_t> replay_bits(q_count);
        dout.copy_to_host(replay_bits.data(), dout.bytes());
        if (replay_bits != first_bits) {
            std::cerr << label << ": graph replay at grown positions differs from eager\n";
            ++failures;
        }
        upload(early);
        cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
        cuda_synchronize(stream);
        failures += verify_pointwise(
            (name + " graph replay at captured positions").c_str(),
            from_device_bf16(dout.data(), q_count), oracle(early), kCriterion);
        upload(none);
        cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
        cuda_synchronize(stream);
        dout.copy_to_host(replay_bits.data(), dout.bytes());
        if (replay_bits != std::vector<std::uint16_t>(q_count, 0)) {
            std::cerr << label << ": graph replay with no visible key is not zero\n";
            ++failures;
        }
        upload(positions);
        cuda_check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
        cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
        cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    }
    failures += dq.verify_guards("q");
    failures += dout.verify_guards("out");
    return failures;
}

int run_cases() {
    int failures = run_case("sliding window", 256, 32, 16, 6, 6, 1024);
    failures += run_case("sliding narrow", 256, 32, 16, 5, 5, 2);
    failures += run_case("global", 512, 32, 4, 4, 4, 0);
    failures += run_case("sliding pages", 256, 32, 16, 150, 150, 40);
    failures += run_case("global pages", 512, 32, 4, 130, 130, 0);
    failures += run_case("sliding decode", 256, 32, 16, 1, 300, 100);
    failures += run_case("global decode", 512, 32, 4, 1, 333, 0);
    failures += run_case("global chunk", 512, 32, 4, 20, 200, 0);
    failures += run_case("sliding decode past window", 256, 32, 16, 1, 1500, 1024);
    failures += run_case("global decode long", 512, 32, 4, 1, 4096, 0);
    failures += run_case("global decode short", 512, 32, 4, 1, 3, 0);
    failures += run_case("global verify tokens", 512, 32, 4, 5, 2000, 0);
    failures += run_case("sliding verify tokens", 256, 32, 16, 6, 1100, 1024);
    // Every decode/verify width 1..16 on the global layer: a context that is all causal
    // prefix (most chunks empty), one that ends mid-tile and mid-page, and a long one whose
    // last chunk is partial.
    for (int width = 1; width <= 16; ++width) {
        const std::string suffix = " width " + std::to_string(width);
        failures += run_case(("global causal" + suffix).c_str(), 512, 32, 4, width, width, 0);
        failures += run_case(("global partial" + suffix).c_str(), 512, 32, 4, width, 333 + width, 0);
        failures += run_case(("global long" + suffix).c_str(), 512, 32, 4, width, 1100 + 13 * width,
                             0);
    }
    failures += run_case("global verify 16 very long", 512, 32, 4, 16, 4100, 0);
    failures += run_case("global decode scaled", 512, 32, 4, 3, 777, 0, 0.125f);
    // 172 and 252 (token x KV head) CTAs exceed half a 170-SM wave (2 CTAs per SM), so the
    // shared kernel does not split the keys and writes BF16 directly.
    failures += run_case("global wide 43 tokens", 512, 32, 4, 43, 450, 0);
    failures += run_case("global wide 63 tokens", 512, 32, 4, 63, 700, 0);
    // Other group sizes: the shared kernel serves groups up to 8 with idle warps below 8 and
    // the original kernel keeps wider groups.
    failures += run_case("global group 1", 512, 4, 4, 2, 300, 0);
    failures += run_case("global group 2", 512, 8, 4, 3, 700, 0);
    failures += run_case("global group 8 two KV heads", 512, 16, 2, 16, 1500, 0);
    failures += run_case("global group 9", 512, 36, 4, 2, 200, 0);
    // From 64 query tokens: the tensor-core path.
    failures += run_case("sliding one tile", 256, 32, 16, 64, 64, 1024);
    failures += run_case("sliding chunk past window", 256, 32, 16, 300, 1400, 1024);
    failures += run_case("sliding chunk narrow window", 256, 32, 16, 129, 400, 70);
    failures += run_case("global one tile", 512, 32, 4, 64, 64, 0);
    failures += run_case("global chunk after prefix", 512, 32, 4, 193, 700, 0);
    failures += run_case("global split context scaled", 512, 4, 2, 65, 769, 0, 0.125f);
    failures += run_case("global split context sharp", 512, 4, 2, 64, 1025, 0);
    // Image spans (Gemma 4 vision): a span inside one 64-row tile, across tiles, wider than the window (the window
    // clause limits reach), two spans, a span running to the end of the call, and a window of one key.
    failures += run_case("sliding span in tile", 256, 32, 16, 100, 100, 1024, 1.0f, {{20, 90}});
    failures += run_case("sliding span across tiles", 256, 32, 16, 300, 300, 1024, 1.0f, {{70, 270}});
    failures += run_case("sliding span past window", 256, 32, 16, 300, 1400, 1024, 1.0f, {{1150, 1380}});
    failures += run_case("sliding span wider than window", 256, 32, 16, 400, 400, 70, 1.0f, {{30, 350}});
    failures += run_case("sliding two spans", 256, 32, 16, 260, 260, 1024, 1.0f, {{10, 80}, {100, 250}});
    failures += run_case("sliding span to the end", 256, 32, 16, 130, 130, 1024, 1.0f, {{60, 130}});
    failures += run_case("sliding span narrow window", 256, 32, 16, 129, 129, 2, 1.0f, {{5, 120}});
    // A call narrower than one tile that holds a (small) span takes the tensor-core kernel too.
    failures += run_case("sliding span small call", 256, 32, 16, 20, 20, 1024, 1.0f, {{4, 12}});
    failures += run_case("sliding span small call after prefix", 256, 32, 16, 30, 300, 100, 1.0f, {{275, 295}});
    return failures;
}

// The global D512 context split must not track the chunk width. Two widths that pick
// different segment counts partition each row's key range differently, and because the
// online softmax rescale is not associative across segments the last bits of every
// attention row move - which is what flipped the generated ids at chunk 2,048. The wave
// model is therefore evaluated at a fixed 512-row reference for every width from 512 up,
// and this cell pins that: 640/768/1,024/1,536/2,048/4,096 all size the split exactly like
// 512 does. (The page count is the 32k allocation, so the context clamp does not bind.)
int check_segment_width_invariance() {
    constexpr std::int32_t q_heads = 16;
    constexpr std::int32_t pages   = 257; // 32,896 tokens of KV at 128-token pages
    const std::int32_t reference =
        ops::detail::gemma4_attention_mma_d512_segments(512, q_heads, pages, 0);
    std::cout << "split segments | 512-row reference " << reference << '\n';
    int failures = 0;
    for (const std::int32_t tokens : {512, 640, 768, 1024, 1536, 2048, 4096}) {
        const std::int32_t got =
            ops::detail::gemma4_attention_mma_d512_segments(tokens, q_heads, pages, 0);
        if (got != reference) {
            std::cerr << "segment width invariance: tokens " << tokens << " picks " << got
                      << " segments, the 512-row reference picks " << reference << '\n';
            ++failures;
        }
    }
    return failures;
}

// Call-offset invariance: query row p's output must not depend on where the call that computes it starts (the kernel's
// 64-row query tiles count from the call's first row, and a tile's key range is the union over its rows). One reference
// call covers positions [0, kv_len); calls starting at other offsets (at or before every span begin) must reproduce its
// rows bit for bit. The sliding D=256 kernel holds this for any offset; the global D=512 kernel splits each tile's key
// range into context segments, so it holds only for offsets on the 64-row tile grid (the scheduler keeps calls there).
int check_call_offset_invariance(const char* label, int head_dim, int q_heads, int kv_heads, int kv_len, int window,
                                 const std::vector<std::pair<int, int>>& spans, const std::vector<int>& starts) {
    const int pages            = (kv_len + kPage - 1) / kPage;
    const std::size_t row_elts = static_cast<std::size_t>(head_dim) * q_heads;
    const std::size_t kv_count = static_cast<std::size_t>(head_dim) * kPage * kv_heads * pages;
    std::vector<float> q(row_elts * kv_len), k(kv_count, 0.0f), v(kv_count, 0.0f);
    fill_uniform(q, 170u, -1.0f, 1.0f);
    round_to_bf16(q);
    std::vector<float> k_logical(static_cast<std::size_t>(head_dim) * kv_heads * kv_len);
    std::vector<float> v_logical = k_logical;
    fill_uniform(k_logical, 171u, -1.0f, 1.0f);
    fill_uniform(v_logical, 172u, -1.0f, 1.0f);
    round_to_bf16(k_logical);
    round_to_bf16(v_logical);
    for (int position = 0; position < kv_len; ++position) {
        for (int head = 0; head < kv_heads; ++head) {
            for (int dim = 0; dim < head_dim; ++dim) {
                const std::size_t logical = (static_cast<std::size_t>(position) * kv_heads + head) * head_dim + dim;
                k[kv_index(head_dim, kv_heads, pages, head, position, dim)] = k_logical[logical];
                v[kv_index(head_dim, kv_heads, pages, head, position, dim)] = v_logical[logical];
            }
        }
    }
    auto bits = [](const std::vector<float>& values) {
        std::vector<std::uint16_t> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) { out[i] = f32_to_bf16(values[i]); }
        return out;
    };
    const auto q_bits = bits(q), k_bits = bits(k), v_bits = bits(v);
    GuardedDeviceBuffer dq(q_bits.size() * 2), dk(k_bits.size() * 2), dv(v_bits.size() * 2), dout(q_bits.size() * 2);
    std::vector<std::int32_t> table(static_cast<std::size_t>(pages)), positions(static_cast<std::size_t>(kv_len));
    for (int page = 0; page < pages; ++page) { table[static_cast<std::size_t>(page)] = pages - 1 - page; }
    for (int i = 0; i < kv_len; ++i) { positions[static_cast<std::size_t>(i)] = i; }
    GuardedDeviceBuffer dtable(table.size() * sizeof(std::int32_t)), dpos(positions.size() * sizeof(std::int32_t));
    dq.copy_from_host(q_bits.data(), dq.bytes());
    dk.copy_from_host(k_bits.data(), dk.bytes());
    dv.copy_from_host(v_bits.data(), dv.bytes());
    dtable.copy_from_host(table.data(), dtable.bytes());
    dpos.copy_from_host(positions.data(), dpos.bytes());
    Tensor k_tensor(dk.data(), DType::BF16, {head_dim, kPage, kv_heads, pages});
    Tensor v_tensor(dv.data(), DType::BF16, {head_dim, kPage, kv_heads, pages});
    Tensor table_tensor(dtable.data(), DType::I32, {pages});
    const ops::Gemma4CacheView cache{ops::Gemma4KvFormat::BFloat16, &k_tensor, &v_tensor, nullptr, nullptr, &table_tensor};
    ops::Gemma4AttentionSpans span_set;
    for (const auto& span : spans) {
        span_set.begin[span_set.count] = span.first;
        span_set.end[span_set.count++] = span.second;
    }
    const ops::Gemma4AttentionSpans* span_ptr = spans.empty() ? nullptr : &span_set;
    WorkspaceArena workspace(std::max<std::size_t>(
        ops::gemma4_attention_workspace_capacity_bytes(head_dim, q_heads, kv_heads, kv_len), 256));
    const auto run = [&](int start, std::vector<std::uint16_t>& host, bool with_spans = true) {
        const int tokens = kv_len - start;
        auto* q_at       = static_cast<std::uint8_t*>(dq.data()) + static_cast<std::size_t>(start) * row_elts * 2;
        auto* out_at     = static_cast<std::uint8_t*>(dout.data()) + static_cast<std::size_t>(start) * row_elts * 2;
        auto* pos_at     = static_cast<std::uint8_t*>(dpos.data()) + static_cast<std::size_t>(start) * 4;
        Tensor q_tensor(q_at, DType::BF16, {head_dim, q_heads, tokens});
        Tensor out_tensor(out_at, DType::BF16, {head_dim, q_heads, tokens});
        Tensor pos_tensor(pos_at, DType::I32, {tokens});
        ops::gemma4_attention(q_tensor, cache, pos_tensor, window, 1.0f, out_tensor, workspace, nullptr, 0,
                              with_spans ? span_ptr : nullptr);
        cuda_synchronize();
        host.assign(row_elts * kv_len, 0);
        dout.copy_to_host(host.data(), dout.bytes());
    };
    std::vector<std::uint16_t> reference, other;
    run(0, reference);
    int failures = 0;
    for (const int start : starts) {
        run(start, other);
        int bad_rows = 0, first_bad = -1;
        for (int row = start; row < kv_len; ++row) {
            const std::size_t at = static_cast<std::size_t>(row) * row_elts;
            if (!std::equal(other.begin() + at, other.begin() + at + row_elts, reference.begin() + at)) {
                if (first_bad < 0) { first_bad = row; }
                ++bad_rows;
            }
        }
        std::cout << label << " | call start " << start << ": " << bad_rows << " rows differ from the start-0 call"
                  << (bad_rows ? " (first " + std::to_string(first_bad) + ")" : std::string()) << '\n';
        if (bad_rows != 0) { ++failures; }
    }
    if (!spans.empty()) {
        // The rows no span touches (before a span, or past its end) are plain causal rows: a call that holds spans
        // must give them the bits a span-free call gives, since the next chunking may split the call differently.
        std::vector<std::uint16_t> plain;
        run(0, plain, false);
        int bad_rows = 0, first_bad = -1;
        for (int row = 0; row < kv_len; ++row) {
            bool in_span = false;
            for (const auto& span : spans) { in_span = in_span || (row >= span.first && row < span.second); }
            if (in_span) { continue; }
            const std::size_t at = static_cast<std::size_t>(row) * row_elts;
            if (!std::equal(plain.begin() + at, plain.begin() + at + row_elts, reference.begin() + at)) {
                if (first_bad < 0) { first_bad = row; }
                ++bad_rows;
            }
        }
        std::cout << label << " | rows outside the spans, span-free call vs span call: " << bad_rows << " differ"
                  << (bad_rows ? " (first " + std::to_string(first_bad) + ")" : std::string()) << '\n';
        if (bad_rows != 0) { ++failures; }
    }
    return failures;
}

int check_call_offset_invariance_cases() {
    int failures = 0;
    failures += check_call_offset_invariance("offset text", 256, 32, 16, 1400, 1024, {}, {37, 350, 512, 881});
    failures += check_call_offset_invariance("offset span", 256, 32, 16, 1400, 1024, {{350, 630}}, {350, 100, 349, 320});
    failures += check_call_offset_invariance("offset span 2", 256, 32, 16, 1400, 1024, {{881, 1161}}, {881, 700, 630, 350, 832});
    failures += check_call_offset_invariance("offset two spans", 256, 32, 16, 1400, 1024, {{200, 480}, {881, 1161}},
                                             {37, 200, 130, 192});
    failures += check_call_offset_invariance("offset narrow window", 256, 32, 16, 700, 70, {{250, 500}}, {250, 130, 63});
    // Global layers: tile-aligned offsets only, and calls of at least 64 rows (a narrower call takes the decode kernel).
    failures += check_call_offset_invariance("offset global", 512, 32, 4, 1400, 0, {}, {64, 512, 960, 1280});
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gemma4_attention) {
    if (!configure_split(argc, argv)) {
        std::cerr << "usage: gemma4_attention [--split 0|1 | --segments 1..13]\n";
        return 2;
    }
    std::cout << "temporary switches | "
              << temporary_switches::describe(temporary_switches::Scope::Gemma4) << '\n';
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = run_cases();
    failures += check_segment_width_invariance();
    failures += check_call_offset_invariance_cases();
    std::cout << (failures ? "FAIL" : "OK") << " gemma4_attention\n";
    return failures ? 1 : 0;
}
