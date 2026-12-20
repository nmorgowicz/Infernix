// Focused oracle for the head-group-packed narrow D512 attention kernel.
//
// Rows are (token, head_in_group) pairs of one KV head, so the kernel is exercised at widths 1..8,
// causal and chunk boundaries, partial 16-key tiles, mapped and unmapped pages, BF16 and FP8 cache
// planes, extreme scores and cancellation, and graph replay. The reference is FP64 over the
// *represented* BF16 operands (FP8 code x FP16 scale rounded once to BF16, exactly what the reader
// consumes); the output is not compared bit-for-bit with the stock kernel, only against the oracle
// inside the tensor-core envelope. An internal launch counter proves the candidate path executed.
#include "infernix/ops/gemma4_attention.h"
#include "ops/launcher/gemma4_attention.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int D      = 512;
constexpr int kPage  = 64;
constexpr PointwiseCriterion kCriterion{2.0e-5, 8.0e-3};

float code_value(std::uint8_t code) {
    const int exp      = (code >> 3) & 15;
    const int mantissa = code & 7;
    const float value  = exp == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                  : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exp - 7);
    return (code & 128) ? -value : value;
}

std::uint16_t half_bits(float x) {
    const __half h = __float2half_rn(x);
    return reinterpret_cast<const __half_raw&>(h).x;
}

float half_value(std::uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

// The value every Gemma FP8 reader consumes: FP32(code) x FP32(scale), rounded once to BF16.
std::uint16_t represented(std::uint8_t code, std::uint16_t scale_bits) {
    return f32_to_bf16(code_value(code) * half_value(scale_bits));
}

struct HostCache {
    int kv_len = 0;
    int pages  = 0;
    int heads  = 1;
    bool fp8   = true;
    std::vector<std::uint8_t> k_codes;
    std::vector<std::uint8_t> v_codes;
    std::vector<std::uint16_t> k_scales;
    std::vector<std::uint16_t> v_scales;
    std::vector<std::uint16_t> k_values;
    std::vector<std::uint16_t> v_values;
    std::vector<std::uint16_t> k_expanded; // logical [position][head][D]
    std::vector<std::uint16_t> v_expanded;
    std::vector<std::uint8_t> valid; // 1 when the position's page is mapped
    std::vector<std::int32_t> table;
};

std::uint32_t next_bits(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

HostCache build_cache(int kv_len, int heads, bool fp8, std::uint32_t seed, bool holes,
                      bool build_expanded = true) {
    HostCache out;
    out.kv_len = kv_len;
    out.pages  = (kv_len + kPage - 1) / kPage;
    out.heads  = heads;
    out.fp8    = fp8;
    const std::size_t rows = static_cast<std::size_t>(out.pages) * kPage * heads;
    out.table.resize(static_cast<std::size_t>(out.pages));
    for (int page = 0; page < out.pages; ++page) {
        const int physical = out.pages - 1 - page;
        out.table[static_cast<std::size_t>(page)] = physical;
    }
    if (holes && out.pages > 4) {
        out.table[1] = -1;              // an early hole: its keys leave the softmax
        out.table[out.pages / 2] = -1;  // a middle hole
        out.table[2] = out.pages + 3;   // an out-of-range physical page
    }
    std::uint32_t state = seed;
    if (fp8) {
        out.k_codes.resize(rows * D);
        out.v_codes.resize(rows * D);
        out.k_scales.resize(rows * 2);
        out.v_scales.resize(rows * 2);
        for (std::size_t row = 0; row < rows; ++row) {
            const float k_scale = 0.001f + static_cast<float>(row % 7) * 0.0007f;
            const float v_scale = 0.002f + static_cast<float>(row % 5) * 0.0013f;
            out.k_scales[row * 2] = out.k_scales[row * 2 + 1] = half_bits(k_scale);
            out.v_scales[row * 2] = out.v_scales[row * 2 + 1] = half_bits(v_scale);
            for (int d = 0; d < D; ++d) {
                const auto kc = static_cast<std::uint8_t>(((d * 17 + row * 13) % 120) |
                                                          ((d + row) & 1 ? 128 : 0));
                const auto vc = static_cast<std::uint8_t>(((d * 29 + row * 7 + 11) % 120) |
                                                          ((d * 3 + row) & 1 ? 128 : 0));
                out.k_codes[row * D + d] = kc;
                out.v_codes[row * D + d] = vc;
            }
        }
    } else {
        out.k_values.resize(rows * D);
        out.v_values.resize(rows * D);
        for (std::size_t row = 0; row < rows; ++row) {
            for (int d = 0; d < D; ++d) {
                const float k = (static_cast<float>(next_bits(state) >> 8) / 16777216.0f) * 2.0f - 1.0f;
                const float v = (static_cast<float>(next_bits(state) >> 8) / 16777216.0f) * 2.0f - 1.0f;
                out.k_values[row * D + d] = f32_to_bf16(k);
                out.v_values[row * D + d] = f32_to_bf16(v);
            }
        }
    }
    if (!build_expanded) { return out; }
    out.k_expanded.assign(static_cast<std::size_t>(kv_len) * heads * D, 0);
    out.v_expanded.assign(static_cast<std::size_t>(kv_len) * heads * D, 0);
    out.valid.assign(static_cast<std::size_t>(kv_len), 0);
    for (int position = 0; position < kv_len; ++position) {
        const int physical = out.table[static_cast<std::size_t>(position / kPage)];
        if (physical < 0 || physical >= out.pages) { continue; }
        out.valid[static_cast<std::size_t>(position)] = 1;
        for (int head = 0; head < heads; ++head) {
            const std::size_t row =
                (static_cast<std::size_t>(physical) * heads + head) * kPage + position % kPage;
            for (int d = 0; d < D; ++d) {
                const std::size_t logical =
                    (static_cast<std::size_t>(position) * heads + head) * D + d;
                if (fp8) {
                    out.k_expanded[logical] =
                        represented(out.k_codes[row * D + d], out.k_scales[row * 2 + d / 256]);
                    out.v_expanded[logical] =
                        represented(out.v_codes[row * D + d], out.v_scales[row * 2 + d / 256]);
                } else {
                    out.k_expanded[logical] = out.k_values[row * D + d];
                    out.v_expanded[logical] = out.v_values[row * D + d];
                }
            }
        }
    }
    return out;
}

struct DeviceCache {
    HostCache host;
    GuardedDeviceBuffer k_pages;
    GuardedDeviceBuffer v_pages;
    GuardedDeviceBuffer k_scales;
    GuardedDeviceBuffer v_scales;
    GuardedDeviceBuffer k_values;
    GuardedDeviceBuffer v_values;
    GuardedDeviceBuffer table;

    DeviceCache(HostCache&& source, bool fp8)
        : host(std::move(source)),
          k_pages(fp8 ? host.k_codes.size() : host.k_values.size() * 2),
          v_pages(fp8 ? host.v_codes.size() : host.v_values.size() * 2),
          k_scales(fp8 ? host.k_scales.size() * 2 : 2),
          v_scales(fp8 ? host.v_scales.size() * 2 : 2),
          k_values(host.k_values.size() * 2),
          v_values(host.v_values.size() * 2),
          table(host.table.size() * sizeof(std::int32_t)) {
        if (fp8) {
            k_pages.copy_from_host(host.k_codes.data(), k_pages.bytes());
            v_pages.copy_from_host(host.v_codes.data(), v_pages.bytes());
            k_scales.copy_from_host(host.k_scales.data(), k_scales.bytes());
            v_scales.copy_from_host(host.v_scales.data(), v_scales.bytes());
        } else {
            k_pages.copy_from_host(host.k_values.data(), k_pages.bytes());
            v_pages.copy_from_host(host.v_values.data(), v_pages.bytes());
        }
        table.copy_from_host(host.table.data(), table.bytes());
    }
};

// A BF16 cache holding exactly the values the FP8 cache represents, so both planes must produce
// bit-identical attention output through the packed kernel.
HostCache matching_bf16(const HostCache& fp8) {
    HostCache out;
    out.kv_len = fp8.kv_len;
    out.pages  = fp8.pages;
    out.heads  = fp8.heads;
    out.fp8    = false;
    out.table  = fp8.table;
    out.k_values.assign(fp8.k_codes.size(), 0);
    out.v_values.assign(fp8.v_codes.size(), 0);
    for (int position = 0; position < fp8.kv_len; ++position) {
        const int physical = fp8.table[static_cast<std::size_t>(position / kPage)];
        if (physical < 0 || physical >= fp8.pages) { continue; }
        for (int head = 0; head < fp8.heads; ++head) {
            const std::size_t row =
                (static_cast<std::size_t>(physical) * fp8.heads + head) * kPage + position % kPage;
            for (int d = 0; d < D; ++d) {
                const std::size_t logical =
                    (static_cast<std::size_t>(position) * fp8.heads + head) * D + d;
                out.k_values[row * D + d] = fp8.k_expanded[logical];
                out.v_values[row * D + d] = fp8.v_expanded[logical];
            }
        }
    }
    out.k_expanded = fp8.k_expanded;
    out.v_expanded = fp8.v_expanded;
    out.valid      = fp8.valid;
    return out;
}

std::map<std::tuple<int, int, int>, std::unique_ptr<DeviceCache>>& caches() {
    static std::map<std::tuple<int, int, int>, std::unique_ptr<DeviceCache>> store;
    return store;
}

DeviceCache& cache_for(int kv_len, int heads, bool fp8, std::uint32_t seed, bool holes = false) {
    const int key = (fp8 ? 1 : 0) | (holes ? 2 : 0);
    auto& store   = caches();
    const auto slot = std::make_tuple(kv_len, heads, key);
    auto it       = store.find(slot);
    if (it != store.end()) { return *it->second; }
    auto entry = std::make_unique<DeviceCache>(build_cache(kv_len, heads, fp8, seed, holes), fp8);
    DeviceCache& reference = *entry;
    store.insert({slot, std::move(entry)});
    return reference;
}

std::vector<double> reference(const HostCache& cache, const std::vector<float>& q,
                              const std::vector<std::int32_t>& positions, int q_heads,
                              int kv_heads, int window, float scale) {
    const int tokens = static_cast<int>(positions.size());
    const int group  = q_heads / kv_heads;
    std::vector<double> out(static_cast<std::size_t>(D) * q_heads * tokens, 0.0);
    std::vector<double> scores;
    for (int token = 0; token < tokens; ++token) {
        const int position = positions[static_cast<std::size_t>(token)];
        if (position < 0) { continue; }
        const int first = window == 0 ? 0 : std::max(0, position + 1 - window);
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / group;
            std::vector<int> keys;
            for (int key = first; key <= position; ++key) {
                if (cache.valid[static_cast<std::size_t>(key)] != 0) { keys.push_back(key); }
            }
            if (keys.empty()) { continue; }
            scores.assign(keys.size(), 0.0);
            double maximum = -1.0e300;
            for (std::size_t i = 0; i < keys.size(); ++i) {
                const int key = keys[i];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double qv =
                        static_cast<double>(
                            q[(static_cast<std::size_t>(token) * q_heads + qh) * D + d]);
                    dot += qv * static_cast<double>(
                                   bf16_to_f32(cache.k_expanded[
                                       (static_cast<std::size_t>(key) * kv_heads + kvh) * D + d]));
                }
                scores[i] = dot * scale;
                maximum = std::max(maximum, dot * scale);
            }
            double sum = 0.0;
            for (double& value : scores) {
                value = std::exp(value - maximum);
                sum += value;
            }
            double* row = &out[(static_cast<std::size_t>(token) * q_heads + qh) * D];
            for (std::size_t i = 0; i < keys.size(); ++i) {
                const int key = keys[i];
                const double weight = scores[i] / sum;
                for (int d = 0; d < D; ++d) {
                    row[d] += weight *
                              static_cast<double>(bf16_to_f32(cache.v_expanded[
                                  (static_cast<std::size_t>(key) * kv_heads + kvh) * D + d]));
                }
            }
        }
    }
    return out;
}

struct Run {
    std::vector<std::uint16_t> bits;
    std::uint64_t launches_before = 0;
    std::uint64_t launches_after  = 0;
};

// Runs one attention call over a prepared cache. `q_scale` shapes the query only.
Run run_attention(DeviceCache& device, const std::vector<std::int32_t>& positions, int q_heads,
                  int kv_heads, int window, float scale, bool fp8, unsigned q_seed = 21001u,
                  float q_scale = 1.0f, bool graph = false) {
    const int tokens = static_cast<int>(positions.size());
    const std::size_t q_count = static_cast<std::size_t>(D) * q_heads * tokens;
    std::vector<float> q(q_count);
    fill_uniform(q, q_seed, -1.0f, 1.0f);
    for (float& value : q) { value *= q_scale; }
    round_to_bf16(q);
    std::vector<std::uint16_t> q_bits(q_count);
    for (std::size_t i = 0; i < q_count; ++i) { q_bits[i] = f32_to_bf16(q[i]); }

    GuardedDeviceBuffer dq(q_bits.size() * 2), dpos(positions.size() * sizeof(std::int32_t)),
        dout(q_bits.size() * 2);
    dq.copy_from_host(q_bits.data(), dq.bytes());
    dpos.copy_from_host(positions.data(), dpos.bytes());
    Tensor q_tensor(dq.data(), DType::BF16, {D, q_heads, tokens});
    Tensor pos_tensor(dpos.data(), DType::I32, {tokens});
    Tensor out_tensor(dout.data(), DType::BF16, {D, q_heads, tokens});
    const std::size_t capacity =
        ops::gemma4_attention_workspace_capacity_bytes(D, q_heads, kv_heads, tokens);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));

    const HostCache& host = device.host;
    Tensor k_tensor(device.k_pages.data(), fp8 ? DType::U8 : DType::BF16,
                    {D, kPage, kv_heads, host.pages});
    Tensor v_tensor(device.v_pages.data(), fp8 ? DType::U8 : DType::BF16,
                    {D, kPage, kv_heads, host.pages});
    Tensor k_scale_tensor(device.k_scales.data(), DType::FP16,
                          {2, kPage, kv_heads, host.pages});
    Tensor v_scale_tensor(device.v_scales.data(), DType::FP16,
                          {2, kPage, kv_heads, host.pages});
    Tensor table_tensor(device.table.data(), DType::I32, {host.pages});
    ops::Gemma4CacheView cache{
        fp8 ? ops::Gemma4KvFormat::Fp8E4m3Row256 : ops::Gemma4KvFormat::BFloat16,
        &k_tensor, &v_tensor, fp8 ? &k_scale_tensor : nullptr,
        fp8 ? &v_scale_tensor : nullptr, &table_tensor};

    Run result;
    result.launches_before = ops::detail::gemma4_attention_packed_launches();
    if (graph) {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
        // Capture at early positions, then replay at the real ones.
        std::vector<std::int32_t> early(positions.size());
        for (std::size_t i = 0; i < early.size(); ++i) { early[i] = std::max(0, positions[i] / 3); }
        dpos.copy_from_host(early.data(), dpos.bytes());
        cudaGraph_t graph_handle = nullptr;
        cudaGraphExec_t executable = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                   "cudaStreamBeginCapture");
        ops::gemma4_attention(q_tensor, cache, pos_tensor, window, scale, out_tensor, workspace,
                              stream);
        cuda_check(cudaStreamEndCapture(stream, &graph_handle), "cudaStreamEndCapture");
        cuda_check(cudaGraphInstantiate(&executable, graph_handle, nullptr, nullptr, 0),
                   "cudaGraphInstantiate");
        dpos.copy_from_host(positions.data(), dpos.bytes());
        cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
        cuda_synchronize(stream);
        result.bits.resize(q_count);
        dout.copy_to_host(result.bits.data(), dout.bytes());
        cuda_check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
        cuda_check(cudaGraphDestroy(graph_handle), "cudaGraphDestroy");
        cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    } else {
        ops::gemma4_attention(q_tensor, cache, pos_tensor, window, scale, out_tensor, workspace,
                              nullptr);
        cuda_synchronize();
        result.bits.resize(q_count);
        dout.copy_to_host(result.bits.data(), dout.bytes());
    }
    result.launches_after = ops::detail::gemma4_attention_packed_launches();
    return result;
}

int verify_case(const char* label, DeviceCache& device, const std::vector<std::int32_t>& positions,
                int q_heads, int kv_heads, int window, float scale, bool fp8,
                unsigned q_seed = 21001u, float q_scale = 1.0f, bool graph = false) {
    const Run run = run_attention(device, positions, q_heads, kv_heads, window, scale, fp8, q_seed,
                                  q_scale, graph);
    const int tokens = static_cast<int>(positions.size());
    std::vector<float> q(static_cast<std::size_t>(D) * q_heads * tokens);
    fill_uniform(q, q_seed, -1.0f, 1.0f);
    for (float& value : q) { value *= q_scale; }
    round_to_bf16(q);
    const std::vector<double> expected =
        reference(device.host, q, positions, q_heads, kv_heads, window, scale);
    std::vector<double> got(run.bits.size());
    for (std::size_t i = 0; i < run.bits.size(); ++i) { got[i] = bf16_to_f32(run.bits[i]); }
    int failures = verify_pointwise(label, got, expected, kCriterion);
    if (failures != 0) {
        const int heads = q_heads;
        std::vector<double> head_error(static_cast<std::size_t>(heads), 0.0);
        std::vector<int> head_bad(static_cast<std::size_t>(heads), 0);
        int total_bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(&got[i], &expected[i], sizeof(double)) == 0) { continue; }
            const std::size_t head = (i % (static_cast<std::size_t>(D) * heads)) / D;
            const double error = std::fabs(got[i] - expected[i]);
            head_error[head] = std::max(head_error[head], error);
            ++head_bad[head];
            ++total_bad;
        }
        std::cerr << label << ": " << total_bad << " of " << got.size()
                  << " differ from the oracle; per-head (bad, max_abs):";
        for (int head = 0; head < heads; ++head) {
            std::cerr << " h" << head << "(" << head_bad[static_cast<std::size_t>(head)] << ","
                      << head_error[static_cast<std::size_t>(head)] << ")";
        }
        std::cerr << "\n";
    }
    if (run.launches_after == run.launches_before) {
        std::cerr << label << ": the packed narrow kernel did not run\n";
        ++failures;
    }
    return failures;
}

std::vector<std::int32_t> end_positions(int kv_len, int width) {
    std::vector<std::int32_t> positions(static_cast<std::size_t>(width));
    for (int i = 0; i < width; ++i) {
        positions[static_cast<std::size_t>(i)] = kv_len - width + i;
    }
    return positions;
}

// Durable coverage for the narrow D512 page cache. A single-chunk call makes the chunk span the
// whole 5,000-key cache, so it needs 79 page translations and takes the >64-page fallback; a
// 37-chunk call has a 136-key unaligned span and takes the cached path across 64-key page
// boundaries (with holes in one case). Both are compared against the same FP64 reference as the
// other oracle cases, and each is run twice to check determinism.
int page_cache_case(const char* label, bool fp8, bool holes, int plan_chunks, unsigned seed) {
    constexpr int kv_len   = 5000;
    constexpr int q_heads  = 8;
    constexpr int kv_heads = 1;
    constexpr int tokens   = 3;
    HostCache host = build_cache(kv_len, kv_heads, fp8, seed, holes, true);
    DeviceCache device(std::move(host), fp8);
    const HostCache& cached = device.host;

    std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i) { positions[static_cast<std::size_t>(i)] = kv_len - tokens + i; }
    const std::size_t q_count = static_cast<std::size_t>(D) * q_heads * tokens;
    std::vector<float> q(q_count);
    fill_uniform(q, 9191u, -1.0f, 1.0f);
    round_to_bf16(q);
    std::vector<std::uint16_t> q_bits(q_count);
    for (std::size_t i = 0; i < q_count; ++i) { q_bits[i] = f32_to_bf16(q[i]); }
    GuardedDeviceBuffer dq(q_bits.size() * 2), dpos(positions.size() * sizeof(std::int32_t)),
        dout(q_bits.size() * 2);
    dq.copy_from_host(q_bits.data(), dq.bytes());
    dpos.copy_from_host(positions.data(), dpos.bytes());
    Tensor q_tensor(dq.data(), DType::BF16, {D, q_heads, tokens});
    Tensor pos_tensor(dpos.data(), DType::I32, {tokens});
    Tensor out_tensor(dout.data(), DType::BF16, {D, q_heads, tokens});
    const std::size_t capacity = ops::gemma4_attention_workspace_capacity_bytes(
        D, q_heads, kv_heads, tokens, plan_chunks);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    Tensor k_tensor(device.k_pages.data(), fp8 ? DType::U8 : DType::BF16,
                    {D, kPage, kv_heads, cached.pages});
    Tensor v_tensor(device.v_pages.data(), fp8 ? DType::U8 : DType::BF16,
                    {D, kPage, kv_heads, cached.pages});
    Tensor k_scale_tensor(device.k_scales.data(), DType::FP16,
                          {2, kPage, kv_heads, cached.pages});
    Tensor v_scale_tensor(device.v_scales.data(), DType::FP16,
                          {2, kPage, kv_heads, cached.pages});
    Tensor table_tensor(device.table.data(), DType::I32, {cached.pages});
    ops::Gemma4CacheView cache{fp8 ? ops::Gemma4KvFormat::Fp8E4m3Row256
                                   : ops::Gemma4KvFormat::BFloat16,
                               &k_tensor, &v_tensor, fp8 ? &k_scale_tensor : nullptr,
                               fp8 ? &v_scale_tensor : nullptr, &table_tensor};
    float* partial = nullptr;
    float* stats   = nullptr;
    auto scope     = workspace.scope();
    if (plan_chunks > 1) {
        partial = static_cast<float*>(
            workspace.alloc(DType::FP32, {D, plan_chunks, q_heads, tokens}).data);
        stats = static_cast<float*>(
            workspace.alloc(DType::FP32, {2, plan_chunks, q_heads, tokens}).data);
    }
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
    const auto run = [&] {
        ops::detail::gemma4_attention_decode_d512_stock_launch(
            q_tensor, cache, pos_tensor, 0, 1.0f, out_tensor, partial, stats, stream, plan_chunks);
        cuda_check(cudaStreamSynchronize(stream), "page-cache case synchronize");
        return from_device<std::uint16_t>(dout.data(), q_count);
    };
    const auto first  = run();
    const auto second = run();
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    int failures = 0;
    if (first != second) {
        std::cerr << label << ": a second run changed the output\n";
        ++failures;
    }
    const std::vector<double> expected = reference(cached, q, positions, q_heads, kv_heads, 0, 1.0f);
    std::vector<double> got(q_count);
    for (std::size_t i = 0; i < q_count; ++i) { got[i] = bf16_to_f32(first[i]); }
    failures += verify_pointwise(label, got, expected, kCriterion);
    std::printf("PAGECACHE %s plan_chunks=%d failures=%d\n", label, plan_chunks, failures);
    std::fflush(stdout);
    return failures;
}

int run_cases() {
    int failures = 0;
    // A single visible key: softmax is exactly 1, so the output must be the expanded V row; this
    // separates the QK/PV fragment layout from the softmax and chunking. Width 8 exercises a full
    // 64-row tile.
    {
        DeviceCache& tiny = cache_for(64, 1, true, 9000u);
        failures += verify_case("fp8 single key width 1", tiny, {0}, 8, 1, 0, 1.0f, true);
        failures += verify_case("fp8 single key width 8", tiny, {0}, 8, 1, 0, 1.0f, true);
        failures += verify_case("fp8 64 keys width 1", tiny, {63}, 8, 1, 0, 1.0f, true);
        if (std::getenv("INFERNIX_TMP_PACKED_QUICK") != nullptr) { return failures; }
    }
    // Widths 1..8 at 2k over the FP8 cache used by the model (K and stored V are separate planes).
    DeviceCache& fp8_2k = cache_for(2048, 1, true, 9001u);
    for (int width = 1; width <= 8; ++width) {
        failures += verify_case(("fp8 2k width " + std::to_string(width)).c_str(), fp8_2k,
                                end_positions(2048, width), 8, 1, 0, 1.0f, true);
    }
    // Causal boundaries: positions just after a 16-key tile and a 64-key page edge.
    for (int position : {15, 16, 63, 64, 333, 1024, 2047}) {
        failures += verify_case(("fp8 boundary " + std::to_string(position)).c_str(), fp8_2k,
                                {position}, 8, 1, 0, 1.0f, true);
    }
    // A group-2 shape: two query heads per KV head, two KV heads.
    DeviceCache& group2 = cache_for(2048, 2, true, 9002u);
    for (int width : {1, 3, 8}) {
        failures += verify_case(("fp8 group2 width " + std::to_string(width)).c_str(), group2,
                                end_positions(2048, width), 4, 2, 0, 1.0f, true);
    }
    // The same represented BF16 values through both cache planes: the packed kernel must agree
    // bit for bit, and the BF16 plane must also match the FP64 oracle.
    {
        auto bf16 = std::make_unique<DeviceCache>(matching_bf16(fp8_2k.host), false);
        const auto positions = end_positions(2048, 3);
        const Run fp8_run = run_attention(fp8_2k, positions, 8, 1, 0, 1.0f, true);
        const Run bf16_run = run_attention(*bf16, positions, 8, 1, 0, 1.0f, false);
        if (bf16_run.launches_after == bf16_run.launches_before ||
            fp8_run.launches_after == fp8_run.launches_before) {
            std::cerr << "BF16/FP8 dispatch split is wrong\n";
            ++failures;
        }
        if (bf16_run.bits != fp8_run.bits) {
            std::cerr << "BF16 and FP8 planes with identical represented values differ\n";
            ++failures;
        }
        failures += verify_case("bf16 2k width 3", *bf16, positions, 8, 1, 0, 1.0f, false);
    }
    // Extreme scores and cancellation at the same geometry.
    failures += verify_case("fp8 extreme scores", fp8_2k, end_positions(2048, 3), 8, 1, 0, 1.0f,
                            true, 333u, 90.0f);
    failures += verify_case("fp8 tiny scores", fp8_2k, end_positions(2048, 3), 8, 1, 0, 1.0f,
                            true, 334u, 1.0e-3f);
    failures += verify_case("fp8 scaled", fp8_2k, end_positions(2048, 3), 8, 1, 0, 0.125f, true,
                            335u, 1.0f);
    // FP8 is only admitted for a global D512 cache; the windowed narrow path is BF16.
    {
        DeviceCache& bf16_window = cache_for(2048, 1, false, 9006u);
        failures += verify_case("bf16 windowed", bf16_window, end_positions(2048, 3), 8, 1, 100,
                                1.0f, false, 336u, 1.0f);
    }
    // 32k: widths 1, 3 and 8; the width-3 graph replay runs at the same prefix.
    DeviceCache& fp8_32k = cache_for(32768, 1, true, 9003u);
    for (int width : {1, 3, 8}) {
        failures += verify_case(("fp8 32k width " + std::to_string(width)).c_str(), fp8_32k,
                                end_positions(32768, width), 8, 1, 0, 1.0f, true);
    }
    failures += verify_case("fp8 32k width 3 graph replay", fp8_32k, end_positions(32768, 3), 8, 1,
                            0, 1.0f, true, 21001u, 1.0f, true);
    // 131k: widths 1 and 3.
    DeviceCache& fp8_131k = cache_for(131072, 1, true, 9004u);
    for (int width : {1, 3}) {
        failures += verify_case(("fp8 131k width " + std::to_string(width)).c_str(), fp8_131k,
                                end_positions(131072, width), 8, 1, 0, 1.0f, true);
    }
    // Unmapped pages: the oracle skips them, the kernel masks them.
    DeviceCache& holes = cache_for(1024, 1, true, 9005u, true);
    failures += verify_case("fp8 holes width 5", holes, end_positions(1024, 5), 8, 1, 0, 1.0f,
                            true);
    // Durable narrow-D512 page-cache edges: the >64-page fallback, an unaligned cached span with
    // holes, and the same cached span through a BF16 plane.
    failures += page_cache_case("D512 page-cache fallback (chunks=1, 79 pages)", true, false, 1,
                                5111u);
    failures += page_cache_case("D512 page-cache unaligned holes (chunks=37, span 136)", true, true,
                                37, 5112u);
    failures += page_cache_case("D512 page-cache BF16 unaligned (chunks=37, span 136)", false, false,
                                37, 5113u);
    return failures;
}

// Real-geometry A/B of the packed and stock D512 narrow kernels on one cache, workspace and chunk
// plan. Both entries are timed on a private stream with CUDA events; the cache is built without
// the host expansion (no oracle here).
double timed_calls(int repetitions, cudaStream_t stream, const std::function<void()>& launch) {
    for (int i = 0; i < 3; ++i) { launch(); }
    cuda_check(cudaStreamSynchronize(stream), "warmup synchronize");
    cudaEvent_t begin = nullptr;
    cudaEvent_t end   = nullptr;
    cuda_check(cudaEventCreate(&begin), "cudaEventCreate");
    cuda_check(cudaEventCreate(&end), "cudaEventCreate");
    cuda_check(cudaEventRecord(begin, stream), "cudaEventRecord");
    for (int i = 0; i < repetitions; ++i) { launch(); }
    cuda_check(cudaEventRecord(end, stream), "cudaEventRecord");
    cuda_check(cudaEventSynchronize(end), "cudaEventSynchronize");
    float milliseconds = 0.0f;
    cuda_check(cudaEventElapsedTime(&milliseconds, begin, end), "cudaEventElapsedTime");
    cuda_check(cudaEventDestroy(begin), "cudaEventDestroy");
    cuda_check(cudaEventDestroy(end), "cudaEventDestroy");
    return milliseconds / static_cast<double>(repetitions);
}

// Manual event benchmark. Defaults are the 31B narrow shape this file was written for; the
// arguments let one bounded run use the registered 26B global geometry (D=512, 16 query heads,
// 2 KV heads, group 8) and add the wide-call D=512 prefill cell the narrow A/B does not cover.
struct BenchOptions {
    int q_heads     = 32;
    int kv_heads    = 4;
    int wide_tokens = 0; // 0: narrow A/B only; >= 64: one 131k wide-call cell at this width
    bool qk_fp8     = false;
    std::string wide_dump_dir; // empty: no A/B dump; else write raw wide outputs + resource report
};

// Diagnostic A/B seam for the wide D=512 prefill tile: writes the raw BF16 output of the public
// attention entry at several call widths and the selected specialization's compiled resources, so
// one pinned baseline binary and one candidate binary can be compared bit for bit on one shape.
// Test-only; production dispatch and the flag set are untouched.
int benchmark_wide_dump(const BenchOptions& opts) {
    namespace fs          = std::filesystem;
    const int q_heads     = opts.q_heads;
    const int kv_heads    = opts.kv_heads;
    const int kv_len      = 131072;
    HostCache host        = build_cache(kv_len, kv_heads, true, 7000u + kv_len, false, false);
    DeviceCache device(std::move(host), true);
    const HostCache& cached = device.host;
    Tensor k_tensor(device.k_pages.data(), DType::U8, {D, kPage, kv_heads, cached.pages});
    Tensor v_tensor(device.v_pages.data(), DType::U8, {D, kPage, kv_heads, cached.pages});
    Tensor k_scale_tensor(device.k_scales.data(), DType::FP16, {2, kPage, kv_heads, cached.pages});
    Tensor v_scale_tensor(device.v_scales.data(), DType::FP16, {2, kPage, kv_heads, cached.pages});
    Tensor table_tensor(device.table.data(), DType::I32, {cached.pages});
    ops::Gemma4CacheView cache{ops::Gemma4KvFormat::Fp8E4m3Row256, &k_tensor, &v_tensor,
                               &k_scale_tensor, &v_scale_tensor, &table_tensor};
    cache.qk_mode = opts.qk_fp8 ? ops::Gemma4QkMode::Fp8 : ops::Gemma4QkMode::BFloat16;
    const auto resources = ops::detail::gemma4_attention_mma_d512_resources(cache);
    int regs_per_sm = 0, smem_per_sm = 0, threads_per_sm = 0;
    cudaDeviceGetAttribute(&regs_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
    std::printf("PACKEDBENCH wide_resources qk=%s threads=%d dyn_smem=%zu static_smem=%zu "
                "regs=%d local=%zu max_threads=%d active_blocks_per_sm=%d "
                "sm_regs=%d sm_smem=%d sm_threads=%d\n",
                opts.qk_fp8 ? "fp8" : "bf16", resources.threads,
                resources.dynamic_shared_bytes, resources.attributes.sharedSizeBytes,
                resources.attributes.numRegs, resources.attributes.localSizeBytes,
                resources.attributes.maxThreadsPerBlock, resources.active_blocks_per_sm,
                regs_per_sm, smem_per_sm, threads_per_sm);
    if (opts.wide_dump_dir.empty()) { return 0; }
    fs::create_directories(opts.wide_dump_dir);
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
    const auto make_wide = [&](int wt, GuardedDeviceBuffer& wdq, GuardedDeviceBuffer& wdpos,
                               GuardedDeviceBuffer& wdout, Tensor& wq_tensor, Tensor& wpos_tensor,
                               Tensor& wout_tensor) {
        const std::size_t wcount = static_cast<std::size_t>(D) * q_heads * wt;
        std::vector<float> wq(wcount);
        fill_uniform(wq, 4321u, -1.0f, 1.0f);
        round_to_bf16(wq);
        std::vector<std::uint16_t> wq_bits(wcount);
        for (std::size_t i = 0; i < wcount; ++i) { wq_bits[i] = f32_to_bf16(wq[i]); }
        std::vector<std::int32_t> wpos(static_cast<std::size_t>(wt));
        for (int i = 0; i < wt; ++i) { wpos[static_cast<std::size_t>(i)] = kv_len - wt + i; }
        wdq.copy_from_host(wq_bits.data(), wcount * 2);
        wdpos.copy_from_host(wpos.data(), static_cast<std::size_t>(wt) * sizeof(std::int32_t));
        wq_tensor   = Tensor(wdq.data(), DType::BF16, {D, q_heads, wt});
        wpos_tensor = Tensor(wdpos.data(), DType::I32, {wt});
        wout_tensor = Tensor(wdout.data(), DType::BF16, {D, q_heads, wt});
    };
    const std::size_t max_count = static_cast<std::size_t>(D) * q_heads * 2048;
    GuardedDeviceBuffer wdq(max_count * 2), wdpos(2048 * sizeof(std::int32_t)),
        wdout(max_count * 2);
    Tensor wq_tensor(nullptr, DType::BF16, {D, q_heads, 1});
    Tensor wpos_tensor(nullptr, DType::I32, {1});
    Tensor wout_tensor(nullptr, DType::BF16, {D, q_heads, 1});
    const std::size_t wcap = ops::gemma4_attention_workspace_capacity_bytes(
        D, q_heads, kv_heads, 2048, 0);
    WorkspaceArena wworkspace(std::max<std::size_t>(wcap, 256));
    const auto wide = [&] {
        ops::gemma4_attention(wq_tensor, cache, wpos_tensor, 0, 1.0f, wout_tensor, wworkspace,
                              stream, 0);
    };
    // Ramp the clocks on the decision width before any dump is timed.
    make_wide(2048, wdq, wdpos, wdout, wq_tensor, wpos_tensor, wout_tensor);
    for (int i = 0; i < 40; ++i) { wide(); }
    cuda_check(cudaStreamSynchronize(stream), "warmup synchronize");
    for (const int wt : {64, 65, 96, 97, 128, 512, 2048}) {
        make_wide(wt, wdq, wdpos, wdout, wq_tensor, wpos_tensor, wout_tensor);
        const int segments = ops::detail::gemma4_attention_mma_d512_segments(
            wt, q_heads, cached.pages, 0);
        const double ms = timed_calls(20, stream, wide);
        std::vector<std::uint16_t> bits(static_cast<std::size_t>(D) * q_heads * wt);
        wdout.copy_to_host(bits.data(), bits.size() * 2);
        const fs::path path = fs::path(opts.wide_dump_dir) / ("wide_w" + std::to_string(wt) + ".bin");
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bits.data()),
                   static_cast<std::streamsize>(bits.size() * 2));
        file.close();
        std::printf("PACKEDBENCH wide_dump w=%d ms=%.4f segments=%d grid64=%dx%dx%d path=%s\n",
                    wt, ms, segments, (wt + 63) / 64, q_heads, segments, path.string().c_str());
    }
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    return 0;
}

int benchmark(const BenchOptions& opts) {
    const int q_heads      = opts.q_heads;
    const int kv_heads     = opts.kv_heads;
    const int plan_chunks  = ops::gemma4_attention_invariant_chunks(D, q_heads, kv_heads);
    std::printf("PACKEDBENCH plan_chunks=%d fp8-stored-v q_heads=%d kv_heads=%d group=%d qk=%s "
                "wide_tokens=%d\n",
                plan_chunks, q_heads, kv_heads, q_heads / kv_heads, opts.qk_fp8 ? "fp8" : "bf16",
                opts.wide_tokens);
    int failures = 0;
    for (int kv_len : {2048, 32768, 131072}) {
        HostCache host = build_cache(kv_len, kv_heads, true, 7000u + kv_len, false, false);
        DeviceCache device(std::move(host), true);
        for (int tokens : {1, 3}) {
            const std::size_t q_count = static_cast<std::size_t>(D) * q_heads * tokens;
            std::vector<float> q(q_count);
            fill_uniform(q, 1234u + tokens, -1.0f, 1.0f);
            round_to_bf16(q);
            std::vector<std::uint16_t> q_bits(q_count);
            for (std::size_t i = 0; i < q_count; ++i) { q_bits[i] = f32_to_bf16(q[i]); }
            std::vector<std::int32_t> positions(static_cast<std::size_t>(tokens));
            for (int i = 0; i < tokens; ++i) {
                positions[static_cast<std::size_t>(i)] = kv_len - tokens + i;
            }
            GuardedDeviceBuffer dq(q_bits.size() * 2), dpos(positions.size() * sizeof(std::int32_t)),
                dout(q_bits.size() * 2);
            dq.copy_from_host(q_bits.data(), dq.bytes());
            dpos.copy_from_host(positions.data(), dpos.bytes());
            Tensor q_tensor(dq.data(), DType::BF16, {D, q_heads, tokens});
            Tensor pos_tensor(dpos.data(), DType::I32, {tokens});
            Tensor out_tensor(dout.data(), DType::BF16, {D, q_heads, tokens});
            const std::size_t capacity = ops::gemma4_attention_workspace_capacity_bytes(
                D, q_heads, kv_heads, tokens, plan_chunks);
            WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
            const HostCache& cached = device.host;
            Tensor k_tensor(device.k_pages.data(), DType::U8, {D, kPage, kv_heads, cached.pages});
            Tensor v_tensor(device.v_pages.data(), DType::U8, {D, kPage, kv_heads, cached.pages});
            Tensor k_scale_tensor(device.k_scales.data(), DType::FP16,
                                  {2, kPage, kv_heads, cached.pages});
            Tensor v_scale_tensor(device.v_scales.data(), DType::FP16,
                                  {2, kPage, kv_heads, cached.pages});
            Tensor table_tensor(device.table.data(), DType::I32, {cached.pages});
            ops::Gemma4CacheView cache{ops::Gemma4KvFormat::Fp8E4m3Row256, &k_tensor, &v_tensor,
                                       &k_scale_tensor, &v_scale_tensor, &table_tensor};
            cache.qk_mode = opts.qk_fp8 ? ops::Gemma4QkMode::Fp8 : ops::Gemma4QkMode::BFloat16;
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
            const int repetitions = kv_len >= 131072 ? 20 : (kv_len >= 32768 ? 40 : 60);
            const auto packed = [&] {
                ops::gemma4_attention(q_tensor, cache, pos_tensor, 0, 1.0f, out_tensor, workspace,
                                      stream, plan_chunks);
            };
            const auto stock = [&] {
                float* partial = nullptr;
                float* stats   = nullptr;
                // The wrapper allocates the split workspace per call; this direct entry takes the
                // same arena slice the wrapper would have allocated.
                auto scope = workspace.scope();
                if (plan_chunks > 1) {
                    partial = static_cast<float*>(
                        workspace.alloc(DType::FP32, {D, plan_chunks, q_heads, tokens}).data);
                    stats = static_cast<float*>(
                        workspace.alloc(DType::FP32, {2, plan_chunks, q_heads, tokens}).data);
                }
                ops::detail::gemma4_attention_decode_d512_stock_launch(
                    q_tensor, cache, pos_tensor, 0, 1.0f, out_tensor, partial, stats, stream,
                    plan_chunks);
            };
            const double packed_ms = timed_calls(repetitions, stream, packed);
            const double stock_ms  = timed_calls(repetitions, stream, stock);
            if (opts.wide_tokens > 0 && kv_len == 131072 && tokens == 1) {
                // The wide call a prefill chunk makes on a global layer: the public entry with a
                // width of at least one 64-row tile, which selects the D=512 tensor-core kernel
                // (and the launcher's own context split). Same cache, stream and page plan; the
                // segment count is printed because it fixes the grid.z dimension.
                const int wt       = opts.wide_tokens;
                const int segments = ops::detail::gemma4_attention_mma_d512_segments(
                    wt, q_heads, cached.pages, 0);
                const std::size_t wcount = static_cast<std::size_t>(D) * q_heads * wt;
                std::vector<float> wq(wcount);
                fill_uniform(wq, 4321u, -1.0f, 1.0f);
                round_to_bf16(wq);
                std::vector<std::uint16_t> wq_bits(wcount);
                for (std::size_t i = 0; i < wcount; ++i) { wq_bits[i] = f32_to_bf16(wq[i]); }
                std::vector<std::int32_t> wpos(static_cast<std::size_t>(wt));
                for (int i = 0; i < wt; ++i) { wpos[static_cast<std::size_t>(i)] = kv_len - wt + i; }
                GuardedDeviceBuffer wdq(wq_bits.size() * 2),
                    wdpos(wpos.size() * sizeof(std::int32_t)), wdout(wq_bits.size() * 2);
                wdq.copy_from_host(wq_bits.data(), wdq.bytes());
                wdpos.copy_from_host(wpos.data(), wdpos.bytes());
                Tensor wq_tensor(wdq.data(), DType::BF16, {D, q_heads, wt});
                Tensor wpos_tensor(wdpos.data(), DType::I32, {wt});
                Tensor wout_tensor(wdout.data(), DType::BF16, {D, q_heads, wt});
                const std::size_t wcap = ops::gemma4_attention_workspace_capacity_bytes(
                    D, q_heads, kv_heads, wt, 0);
                WorkspaceArena wworkspace(std::max<std::size_t>(wcap, 256));
                const auto wide = [&] {
                    ops::gemma4_attention(wq_tensor, cache, wpos_tensor, 0, 1.0f, wout_tensor,
                                          wworkspace, stream, 0);
                };
                const double wide_ms = timed_calls(20, stream, wide);
                std::printf("PACKEDBENCH ctx=%d tokens=%d wide_d512_ms=%.4f segments=%d "
                            "grid=%dx%dx%d qk=%s\n",
                            kv_len, wt, wide_ms, segments, (wt + 63) / 64, q_heads, segments,
                            opts.qk_fp8 ? "fp8" : "bf16");
            }
            cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
            std::printf("PACKEDBENCH ctx=%d tokens=%d plan_chunks=%d packed_ms=%.4f stock_ms=%.4f "
                        "ratio=%.4f reps=%d\n",
                        kv_len, tokens, plan_chunks, packed_ms, stock_ms, packed_ms / stock_ms,
                        repetitions);
        }
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gemma4_attention_packed) {
#ifdef _WIN32
    _putenv_s("INFERNIX_TMP_GEMMA4_ATTN_PACKED", "1");
#else
    setenv("INFERNIX_TMP_GEMMA4_ATTN_PACKED", "1", 1);
#endif
    if (argc > 1 && std::string(argv[1]) == "--benchmark") {
        BenchOptions opts;
        try {
            for (int i = 2; i < argc; ++i) {
                const std::string key = argv[i];
                const auto value      = [&]() -> std::string {
                    if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + key); }
                    return argv[++i];
                };
                if (key == "--q-heads") {
                    opts.q_heads = std::stoi(value());
                } else if (key == "--kv-heads") {
                    opts.kv_heads = std::stoi(value());
                } else if (key == "--qk") {
                    const std::string mode = value();
                    if (mode != "fp8" && mode != "bf16") {
                        throw std::invalid_argument("--qk expects fp8 or bf16");
                    }
                    opts.qk_fp8 = mode == "fp8";
                } else if (key == "--wide-tokens") {
                    opts.wide_tokens = std::stoi(value());
                } else {
                    throw std::invalid_argument("unknown benchmark option " + key);
                }
            }
            if (opts.q_heads <= 0 || opts.kv_heads <= 0 || opts.q_heads % opts.kv_heads != 0) {
                throw std::invalid_argument("--q-heads must be a positive multiple of --kv-heads");
            }
            if (opts.wide_tokens != 0 &&
                (opts.wide_tokens < 64 || opts.wide_tokens > 131072 || opts.wide_tokens % 64 != 0)) {
                throw std::invalid_argument(
                    "--wide-tokens must be 0 or a multiple of 64 within [64, 131072]");
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "gemma4_attention_packed: %s\n", error.what());
            return 2;
        }
        return benchmark(opts);
    }
    if (argc > 2 && std::string(argv[1]) == "--wide-dump") {
        BenchOptions opts;
        try {
            for (int i = 2; i < argc; ++i) {
                const std::string key = argv[i];
                const auto value      = [&]() -> std::string {
                    if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + key); }
                    return argv[++i];
                };
                if (key == "--q-heads") {
                    opts.q_heads = std::stoi(value());
                } else if (key == "--kv-heads") {
                    opts.kv_heads = std::stoi(value());
                } else if (key == "--qk") {
                    const std::string mode = value();
                    if (mode != "fp8" && mode != "bf16") {
                        throw std::invalid_argument("--qk expects fp8 or bf16");
                    }
                    opts.qk_fp8 = mode == "fp8";
                } else if (key == "--dump-dir") {
                    opts.wide_dump_dir = value();
                } else {
                    throw std::invalid_argument("unknown wide-dump option " + key);
                }
            }
            if (opts.q_heads <= 0 || opts.kv_heads <= 0 || opts.q_heads % opts.kv_heads != 0) {
                throw std::invalid_argument("--q-heads must be a positive multiple of --kv-heads");
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "gemma4_attention_packed: %s\n", error.what());
            return 2;
        }
        return benchmark_wide_dump(opts);
    }
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const int failures = run_cases();
    std::cout << (failures ? "FAIL" : "OK") << " gemma4_attention_packed\n";
    return failures ? 1 : 0;
}
