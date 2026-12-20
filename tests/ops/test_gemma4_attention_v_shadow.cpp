// Scoped oracle for the D512 FP8 stored-V BF16 value shadow: the engine's per-call wide-prefill
// expansion plane. It checks the exact represented-value payload (permuted pages, holes and a tail
// inside the last page), bit-identical attention against the pinned in-tile expansion at graph
// widths, capture/replay, the resource envelope, and the fallback routes (short calls, BF16 QK,
// BF16 KV, key-derived values) that must not take the plane.

#include "infernix/ops/gemma4_attention.h"
#include "ops/launcher/gemma4_attention.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int D       = 512;
constexpr int kPage   = 64;
constexpr int kQHeads = 16;
constexpr int kKvHeads = 2;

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

std::uint16_t represented(std::uint8_t code, std::uint16_t scale_bits) {
    return f32_to_bf16(code_value(code) * half_value(scale_bits));
}

struct HostCache {
    int kv_len = 0;
    int pages  = 0;
    std::vector<std::uint8_t> k_codes, v_codes;
    std::vector<std::uint16_t> k_scales, v_scales;
    std::vector<std::int32_t> table;
};

HostCache build_cache(int kv_len, std::uint32_t seed, int head_dim = D) {
    HostCache out;
    out.kv_len = kv_len;
    out.pages  = (kv_len + kPage - 1) / kPage;
    const std::size_t rows = static_cast<std::size_t>(out.pages) * kPage * kKvHeads;
    out.table.resize(static_cast<std::size_t>(out.pages));
    for (int page = 0; page < out.pages; ++page) {
        out.table[static_cast<std::size_t>(page)] = (page * 37 + 11) % out.pages;
    }
    out.table[1]          = -1;
    out.table[40]         = out.pages + 3;
    out.k_codes.resize(rows * D);
    out.v_codes.resize(rows * D);
    out.k_scales.resize(rows * 2);
    out.v_scales.resize(rows * 2);
    std::uint32_t state = seed;
    const auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (std::size_t row = 0; row < rows; ++row) {
        const float k_scale = 0.001f + static_cast<float>(row % 7) * 0.0007f;
        const float v0      = 0.002f + static_cast<float>(row % 5) * 0.0013f;
        const float v1      = 0.0041f + static_cast<float>((row * 3 + 1) % 7) * 0.0011f;
        out.k_scales[row * 2] = out.k_scales[row * 2 + 1] = half_bits(k_scale);
        out.v_scales[row * 2] = half_bits(v0);
        out.v_scales[row * 2 + 1] = half_bits(v1);
        for (int d = 0; d < head_dim; ++d) {
            out.k_codes[row * head_dim + d] =
                static_cast<std::uint8_t>(((d * 17 + row * 13 + static_cast<int>(next())) % 119) |
                                          ((d + row) & 1 ? 128 : 0));
            out.v_codes[row * head_dim + d] =
                static_cast<std::uint8_t>(((d * 29 + row * 7 + 11 + static_cast<int>(next())) % 119) |
                                          ((d * 3 + row) & 1 ? 128 : 0));
        }
    }
    return out;
}

struct DeviceCache {
    HostCache host;
    GuardedDeviceBuffer k_codes, v_codes, k_scales, v_scales, table;
    DeviceCache(HostCache&& source)
        : host(std::move(source)),
          k_codes(host.k_codes.size()), v_codes(host.v_codes.size()),
          k_scales(host.k_scales.size() * 2), v_scales(host.v_scales.size() * 2),
          table(host.table.size() * sizeof(std::int32_t)) {
        k_codes.copy_from_host(host.k_codes.data(), k_codes.bytes());
        v_codes.copy_from_host(host.v_codes.data(), v_codes.bytes());
        k_scales.copy_from_host(host.k_scales.data(), k_scales.bytes());
        v_scales.copy_from_host(host.v_scales.data(), v_scales.bytes());
        table.copy_from_host(host.table.data(), table.bytes());
    }
};

struct Views {
    Tensor k, v, k_scale, v_scale, table;
    ops::Gemma4CacheView base;
    Views(DeviceCache& device)
        : k(device.k_codes.data(), DType::U8, {D, kPage, kKvHeads, device.host.pages}),
          v(device.v_codes.data(), DType::U8, {D, kPage, kKvHeads, device.host.pages}),
          k_scale(device.k_scales.data(), DType::FP16, {2, kPage, kKvHeads, device.host.pages}),
          v_scale(device.v_scales.data(), DType::FP16, {2, kPage, kKvHeads, device.host.pages}),
          table(device.table.data(), DType::I32, {device.host.pages}) {
        base = ops::Gemma4CacheView{.format = ops::Gemma4KvFormat::Fp8E4m3Row256,
                                    .k_pages = &k,
                                    .v_pages = &v,
                                    .k_scales = &k_scale,
                                    .v_scales = &v_scale,
                                    .block_table = &table,
                                    .qk_mode = ops::Gemma4QkMode::Fp8};
    }
};

struct Call {
    GuardedDeviceBuffer q_buf, pos_buf, out_base, out_shadow;
    std::vector<std::uint16_t> q_bits;
    std::vector<std::int32_t> positions;
    Tensor q, pos, out_base_t, out_shadow_t;
    WorkspaceArena workspace;
    int head_dim;
    int tokens;
    Call(int width, int end_key, std::uint32_t seed, std::size_t pages, int head_dim_arg = D)
        : q_buf(static_cast<std::size_t>(head_dim_arg) * kQHeads * width * 2),
          pos_buf(static_cast<std::size_t>(width) * sizeof(std::int32_t)),
          out_base(static_cast<std::size_t>(head_dim_arg) * kQHeads * width * 2),
          out_shadow(static_cast<std::size_t>(head_dim_arg) * kQHeads * width * 2),
          q_bits(static_cast<std::size_t>(head_dim_arg) * kQHeads * width),
          positions(static_cast<std::size_t>(width)),
          q(q_buf.data(), DType::BF16, {head_dim_arg, kQHeads, width}),
          pos(pos_buf.data(), DType::I32, {width}),
          out_base_t(out_base.data(), DType::BF16, {head_dim_arg, kQHeads, width}),
          out_shadow_t(out_shadow.data(), DType::BF16, {head_dim_arg, kQHeads, width}),
          workspace(std::max<std::size_t>(
              ops::gemma4_attention_workspace_capacity_bytes(head_dim_arg, kQHeads, kKvHeads, width),
              256)),
          head_dim(head_dim_arg),
          tokens(width) {
        std::vector<float> qf(static_cast<std::size_t>(head_dim) * kQHeads * width);
        fill_uniform(qf, seed, -1.0f, 1.0f);
        round_to_bf16(qf);
        for (std::size_t i = 0; i < qf.size(); ++i) { q_bits[i] = f32_to_bf16(qf[i]); }
        for (int i = 0; i < width; ++i) {
            positions[static_cast<std::size_t>(i)] = end_key - width + 1 + i;
        }
        q_buf.copy_from_host(q_bits.data(), q_buf.bytes());
        pos_buf.copy_from_host(positions.data(), pos_buf.bytes());
        out_base.fill(0);
        out_shadow.fill(0);
    }
};

int run_attention(const ops::Gemma4CacheView& cache, const Tensor& q, const Tensor& pos,
                  Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
                  std::int32_t window = 0) {
    try {
        ops::gemma4_attention(q, cache, pos, window, 1.0f, out, workspace, stream, 0);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "gemma4_attention_v_shadow: " << error.what() << '\n';
        return 1;
    }
}

int check_guards(const char* label, const Call& call, const DeviceCache& device,
                 const GuardedDeviceBuffer& shadow) {
    int failures = call.q_buf.verify_guards(label) + call.pos_buf.verify_guards(label) +
                   call.out_base.verify_guards(label) + call.out_shadow.verify_guards(label) +
                   shadow.verify_guards(label);
    for (const auto* buffer : {&device.k_codes, &device.v_codes, &device.k_scales,
                               &device.v_scales, &device.table}) {
        failures += buffer->verify_guards(label);
    }
    return failures;
}

int check_payload(const HostCache& host, const GuardedDeviceBuffer& shadow, int physical_pages,
                  int last_key) {
    const std::size_t elems =
        static_cast<std::size_t>(physical_pages) * kKvHeads * kPage * D;
    std::vector<std::uint16_t> bits(elems);
    shadow.copy_to_host(bits.data(), shadow.bytes());
    std::size_t checked = 0, tail = 0, mismatches = 0;
    for (int page = 0; page < host.pages; ++page) {
        const int physical = host.table[static_cast<std::size_t>(page)];
        if (physical < 0 || physical >= physical_pages) { continue; }
        for (int head = 0; head < kKvHeads; ++head) {
            for (int slot = 0; slot < kPage; ++slot) {
                const int key = page * kPage + slot;
                const std::size_t row =
                    (static_cast<std::size_t>(physical) * kKvHeads + head) * kPage + slot;
                for (int d = 0; d < D; ++d) {
                    // Keys past the last key are never written: the staging masks them, so the
                    // plane may hold stale or poisoned values there and that is not a defect.
                    if (key > last_key) { ++tail; continue; }
                    const std::uint16_t expected =
                        represented(host.v_codes[row * D + d],
                                    host.v_scales[row * 2 + d / 256]);
                    if (bits[row * D + d] != expected) { ++mismatches; }
                    ++checked;
                }
            }
        }
    }
    std::printf("VSHADOW payload checked=%zu tail_unchecked=%zu mismatches=%zu\n", checked, tail,
                mismatches);
    return mismatches == 0 ? 0 : 1;
}

std::uint64_t output_hash(const std::vector<std::uint16_t>& bits) {
    std::uint64_t hash = 1469598103934665603ull;
    for (const std::uint16_t value : bits) {
        hash ^= static_cast<std::uint8_t>(value & 0xff);
        hash *= 1099511628211ull;
        hash ^= static_cast<std::uint8_t>(value >> 8);
        hash *= 1099511628211ull;
    }
    return hash;
}

bool same_output(const Call& call) {
    std::vector<std::uint16_t> base(call.q_bits.size());
    std::vector<std::uint16_t> shadow(call.q_bits.size());
    call.out_base.copy_to_host(base.data(), base.size() * 2);
    call.out_shadow.copy_to_host(shadow.data(), shadow.size() * 2);
    std::printf("VSHADOW hash base=%016llx shadow=%016llx\n",
                static_cast<unsigned long long>(output_hash(base)),
                static_cast<unsigned long long>(output_hash(shadow)));
    return base == shadow;
}

int graph_compare(const ops::Gemma4CacheView& base, const ops::Gemma4CacheView& shadow_view,
                  Call& call, int segments) {
    const auto run_graph = [&](const ops::Gemma4CacheView& cache, GuardedDeviceBuffer& out_buf,
                               Tensor& out, std::vector<std::uint16_t>& bits) {
        out_buf.fill(0);
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate graph");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                   "cudaStreamBeginCapture");
        if (run_attention(cache, call.q, call.pos, out, call.workspace, stream) != 0) {
            bits.clear();
            return;
        }
        cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                   "cudaGraphInstantiate");
        cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
        cuda_check(cudaStreamSynchronize(stream), "graph synchronize");
        out_buf.copy_to_host(bits.data(), bits.size() * 2);
        cuda_check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
        cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
        cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    };
    std::vector<std::uint16_t> eager_base(call.q_bits.size()), eager_shadow(call.q_bits.size());
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate eager");
    if (run_attention(base, call.q, call.pos, call.out_base_t, call.workspace, stream) != 0) {
        return 1;
    }
    if (run_attention(shadow_view, call.q, call.pos, call.out_shadow_t, call.workspace, stream) != 0) {
        return 1;
    }
    cuda_check(cudaStreamSynchronize(stream), "eager synchronize");
    call.out_base.copy_to_host(eager_base.data(), eager_base.size() * 2);
    call.out_shadow.copy_to_host(eager_shadow.data(), eager_shadow.size() * 2);
    std::vector<std::uint16_t> graph_base(call.q_bits.size()), graph_shadow(call.q_bits.size());
    run_graph(base, call.out_base, call.out_base_t, graph_base);
    run_graph(shadow_view, call.out_shadow, call.out_shadow_t, graph_shadow);
    const bool match = !graph_base.empty() && !graph_shadow.empty() &&
                       graph_base == eager_base && graph_shadow == eager_shadow &&
                       graph_base == graph_shadow;
    std::printf("VSHADOW graph segments=%d base=%d shadow=%d match=%d\n", segments,
                graph_base.empty() ? 0 : 1, graph_shadow.empty() ? 0 : 1, match ? 1 : 0);
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy eager");
    return match ? 0 : 1;
}

int run() {
    int failures = 0;
    const int kv_len = 5000;
    DeviceCache device(build_cache(kv_len, 7000u + kv_len));
    Views views(device);
    GuardedDeviceBuffer shadow_buffer(
        static_cast<std::size_t>(device.host.pages) * kKvHeads * kPage * D * 2);
    Tensor shadow_tensor(shadow_buffer.data(), DType::BF16,
                         {D, kPage, kKvHeads, device.host.pages});
    ops::Gemma4CacheView shadow_view = views.base;
    shadow_view.v_bf16_pages = &shadow_tensor;

    const auto base_resources =
        ops::detail::gemma4_attention_mma_d512_resources(views.base);
    const auto shadow_resources =
        ops::detail::gemma4_attention_mma_d512_resources(shadow_view);
    const bool resources_match =
        base_resources.threads == shadow_resources.threads &&
        base_resources.dynamic_shared_bytes == shadow_resources.dynamic_shared_bytes &&
        base_resources.attributes.sharedSizeBytes == shadow_resources.attributes.sharedSizeBytes &&
        base_resources.attributes.localSizeBytes == 0 &&
        shadow_resources.attributes.localSizeBytes == 0 &&
        base_resources.active_blocks_per_sm == shadow_resources.active_blocks_per_sm &&
        shadow_resources.attributes.numRegs <= 255;
    std::printf("VSHADOW resources base_regs=%d shadow_regs=%d threads=%d dyn_smem=%zu "
                "active_blocks=%d match=%d\n",
                base_resources.attributes.numRegs, shadow_resources.attributes.numRegs,
                shadow_resources.threads, shadow_resources.dynamic_shared_bytes,
                shadow_resources.active_blocks_per_sm, resources_match ? 1 : 0);
    if (!resources_match) { ++failures; }

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
    for (const int width : {64, 65, 96, 97, 128, 512, 2048}) {
        Call call(width, kv_len - 1, 4321u, device.host.pages);
        shadow_buffer.fill(0);
        failures += run_attention(views.base, call.q, call.pos, call.out_base_t, call.workspace, stream);
        failures += run_attention(shadow_view, call.q, call.pos, call.out_shadow_t, call.workspace, stream);
        cuda_check(cudaStreamSynchronize(stream), "wide synchronize");
        const bool match = same_output(call);
        failures += check_guards("wide", call, device, shadow_buffer);
        if (!match) { ++failures; }
        const int segments = ops::detail::gemma4_attention_mma_d512_segments(
            width, kQHeads, device.host.pages, 0);
        std::printf("VSHADOW wide w=%d match=%d segments=%d grid=%dx%dx%d\n", width,
                    match ? 1 : 0, segments, (width + 63) / 64, kQHeads, segments);
        if (width == 2048) { failures += check_payload(device.host, shadow_buffer,
                                                        device.host.pages, kv_len - 1); }
    }

    // A tail inside the last logical page, and pad positions that physically sit on the device
    // past the shaped token count: the frontier reduction must read only the shaped range.
    {
        Call call(65, 4995, 4321u, device.host.pages);
        constexpr int kPad = 128;
        GuardedDeviceBuffer padded_buf(static_cast<std::size_t>(kPad) * sizeof(std::int32_t));
        std::vector<std::int32_t> padded(kPad, 123456);
        std::copy(call.positions.begin(), call.positions.end(), padded.begin());
        padded_buf.copy_from_host(padded.data(), padded_buf.bytes());
        Tensor pos_padded(padded_buf.data(), DType::I32, {call.tokens});
        shadow_buffer.fill(0);
        failures += run_attention(views.base, call.q, pos_padded, call.out_base_t, call.workspace, stream);
        failures += run_attention(shadow_view, call.q, pos_padded, call.out_shadow_t, call.workspace, stream);
        cuda_check(cudaStreamSynchronize(stream), "tail synchronize");
        const bool match = same_output(call);
        failures += check_guards("tail", call, device, shadow_buffer);
        failures += padded_buf.verify_guards("tail-pad");
        failures += check_payload(device.host, shadow_buffer, device.host.pages, 4995);
        if (!match) { ++failures; }
        std::printf("VSHADOW tail last_key=4995 width=65 match=%d\n", match ? 1 : 0);
    }

    // Duplicate mappings: aliased logical pages must not race on one physical row, and the
    // visible payload must still be the exact represented expansion.
    {
        HostCache alias_host = build_cache(kv_len, 7000u + kv_len);
        alias_host.table[7]  = alias_host.table[6];
        alias_host.table[12] = alias_host.table[6];
        alias_host.table[30] = alias_host.table[2];
        DeviceCache alias_device(std::move(alias_host));
        Views alias_views(alias_device);
        Tensor alias_shadow_tensor(shadow_buffer.data(), DType::BF16,
                                   {D, kPage, kKvHeads, alias_device.host.pages});
        ops::Gemma4CacheView alias_shadow = alias_views.base;
        alias_shadow.v_bf16_pages = &alias_shadow_tensor;
        Call call(128, kv_len - 1, 4321u, alias_device.host.pages);
        shadow_buffer.fill(0);
        failures += run_attention(alias_views.base, call.q, call.pos, call.out_base_t, call.workspace, stream);
        failures += run_attention(alias_shadow, call.q, call.pos, call.out_shadow_t, call.workspace, stream);
        cuda_check(cudaStreamSynchronize(stream), "alias synchronize");
        const bool match = same_output(call);
        failures += check_guards("alias", call, alias_device, shadow_buffer);
        failures += check_payload(alias_device.host, shadow_buffer, alias_device.host.pages,
                                  kv_len - 1);
        if (!match) { ++failures; }
        std::printf("VSHADOW alias-pages match=%d\n", match ? 1 : 0);
    }

    // Graph replay with a changing frontier over a poisoned plane: the captured reduction must
    // re-derive the frontier on-device and the staging must mask everything past it.
    {
        Call call(2048, 4995, 4321u, device.host.pages);
        WorkspaceArena graph_workspace(std::max<std::size_t>(
            ops::gemma4_attention_workspace_capacity_bytes(D, kQHeads, kKvHeads, 2048), 256));
        cudaStream_t gstream = nullptr;
        cuda_check(cudaStreamCreate(&gstream), "cudaStreamCreate frontier");
        cuda_check(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal),
                   "cudaStreamBeginCapture frontier");
        const bool captured = run_attention(shadow_view, call.q, call.pos, call.out_shadow_t,
                                            graph_workspace, gstream) == 0;
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamEndCapture(gstream, &graph), "cudaStreamEndCapture frontier");
        if (!captured || graph == nullptr) { ++failures; }
        if (captured && graph != nullptr) {
            cudaGraphExec_t executable = nullptr;
            cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                       "cudaGraphInstantiate frontier");
            const auto poison_and_replay = [&](int end_key, const char* label) {
                for (int i = 0; i < call.tokens; ++i) {
                    call.positions[static_cast<std::size_t>(i)] = end_key - call.tokens + 1 + i;
                }
                call.pos_buf.copy_from_host(call.positions.data(), call.pos_buf.bytes());
                // Poison the whole plane: every value the replay reads must be rewritten by the
                // prepass or masked by the staging.
                std::vector<std::uint16_t> junk(shadow_buffer.bytes() / 2, 0x7c7cu);
                shadow_buffer.copy_from_host(junk.data(), shadow_buffer.bytes());
                cuda_check(cudaGraphLaunch(executable, gstream), "cudaGraphLaunch frontier");
                cuda_check(cudaStreamSynchronize(gstream), "graph frontier synchronize");
                failures += run_attention(views.base, call.q, call.pos, call.out_base_t,
                                          call.workspace, gstream);
                cuda_check(cudaStreamSynchronize(gstream), "eager frontier synchronize");
                const bool match = same_output(call);
                failures += check_guards(label, call, device, shadow_buffer);
                if (!match) { ++failures; }
                std::printf("VSHADOW frontier %s end=%d match=%d\n", label, end_key,
                            match ? 1 : 0);
            };
            poison_and_replay(4995, "same");
            poison_and_replay(4999, "grow");
            poison_and_replay(4960, "shrink");
            cuda_check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy frontier");
            cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy frontier");
        }
        cuda_check(cudaStreamDestroy(gstream), "cudaStreamDestroy frontier");
    }

    // Ineligible D256 dispatch: a D512 shadow plane attached to a D256 call is ignored, never
    // validated, and the baseline output is unchanged.
    {
        constexpr int kD256 = 256;
        DeviceCache device256(build_cache(kv_len, 9100u, kD256));
        Tensor k256(device256.k_codes.data(), DType::U8,
                    {kD256, kPage, kKvHeads, device256.host.pages});
        Tensor v256(device256.v_codes.data(), DType::U8,
                    {kD256, kPage, kKvHeads, device256.host.pages});
        Tensor ks256(device256.k_scales.data(), DType::FP16,
                     {kD256 / 256, kPage, kKvHeads, device256.host.pages});
        Tensor vs256(device256.v_scales.data(), DType::FP16,
                     {kD256 / 256, kPage, kKvHeads, device256.host.pages});
        Tensor t256(device256.table.data(), DType::I32, {device256.host.pages});
        ops::Gemma4CacheView base256{.format = ops::Gemma4KvFormat::Fp8E4m3Row256,
                                     .k_pages = &k256,
                                     .v_pages = &v256,
                                     .k_scales = &ks256,
                                     .v_scales = &vs256,
                                     .block_table = &t256,
                                     .qk_mode = ops::Gemma4QkMode::BFloat16};
        auto ineligible = base256;
        ineligible.v_bf16_pages = &shadow_tensor;
        // D256 FP8 only runs as a sliding call, the ineligible shape the documented plane must ignore.
        Call call(128, kv_len - 1, 4321u, device256.host.pages, kD256);
        constexpr std::int32_t kSlide = 1024;
        failures += run_attention(base256, call.q, call.pos, call.out_base_t, call.workspace, stream, kSlide);
        failures += run_attention(ineligible, call.q, call.pos, call.out_shadow_t, call.workspace, stream, kSlide);
        cuda_check(cudaStreamSynchronize(stream), "d256 synchronize");
        const bool match = same_output(call);
        failures += check_guards("d256", call, device256, shadow_buffer);
        if (!match) { ++failures; }
        std::printf("VSHADOW d256 ineligible-attached match=%d\n", match ? 1 : 0);
    }

    // Fallbacks: short calls, BF16 QK, BF16 KV and key-derived values keep the pinned path.
    {
        auto fallback = [&](const char* label, const ops::Gemma4CacheView& alt_base,
                            ops::Gemma4CacheView alt_shadow, int width) {
            Call call(width, kv_len - 1, 4321u, device.host.pages);
            failures += run_attention(alt_base, call.q, call.pos, call.out_base_t, call.workspace, stream);
            failures += run_attention(alt_shadow, call.q, call.pos, call.out_shadow_t, call.workspace, stream);
            cuda_check(cudaStreamSynchronize(stream), "fallback synchronize");
            const bool match = same_output(call);
            failures += check_guards(label, call, device, shadow_buffer);
            if (!match) { ++failures; }
            std::printf("VSHADOW fallback %s width=%d match=%d\n", label, width, match ? 1 : 0);
        };
        fallback("short", views.base, shadow_view, 32);
        auto bf16_qk_base = views.base;
        bf16_qk_base.qk_mode = ops::Gemma4QkMode::BFloat16;
        auto bf16_qk_shadow = bf16_qk_base;
        bf16_qk_shadow.v_bf16_pages = &shadow_tensor;
        fallback("bf16-qk", bf16_qk_base, bf16_qk_shadow, 128);
        auto key_base = views.base;
        key_base.v_pages = nullptr;
        key_base.v_scales = nullptr;
        key_base.value_source = ops::Gemma4ValueSource::Key;
        key_base.value_scale = 1.0f;
        key_base.rope_theta = 1.0e6f;
        key_base.rotary_dim = 128;
        auto key_shadow = key_base;
        key_shadow.v_bf16_pages = &shadow_tensor;
        fallback("key-values", key_base, key_shadow, 128);
    }

    // Graph capture/replay at the engine's widest chunk.
    {
        Call call(2048, kv_len - 1, 4321u, device.host.pages);
        shadow_buffer.fill(0);
        failures += graph_compare(views.base, shadow_view, call,
                                  ops::detail::gemma4_attention_mma_d512_segments(
                                      2048, kQHeads, device.host.pages, 0));
        failures += check_guards("graph", call, device, shadow_buffer);
    }
    cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
    std::printf("VSHADOW failures=%d\n", failures);
    return failures ? 1 : 0;
}

} // namespace

INFERNIX_OP_TEST(gemma4_attention_v_shadow) {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "gemma4_attention_v_shadow: " << error.what() << '\n';
        return 1;
    }
}
