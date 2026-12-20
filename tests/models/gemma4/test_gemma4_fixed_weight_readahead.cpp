// Test-only bounded probe (2026-12-14): the real 26B-A4B output projection at the captured MTP d2
// verify width 3, run 30 times per round over the artifact's frozen FP8 row-scaled weights, cold and
// after an L2 read-ahead of the same immutable payload. The read-ahead kernel is the only new code;
// it reads the real weight bytes and changes no value. There is no production path, option or
// arithmetic change, and the harness skips (77) without an explicit artifact.
//
// Purpose: bound the only serial non-expert projection with an independent window (attention) on the
// early-fork route. The measurement is device time of one production `project()` call per layer plus
// the read-ahead kernel's own time; it is not a native MTP step time and sets no TG claim.
//
// INFERNIX_GEMMA4_26B_MTP_ARTIFACT (fallback INFERNIX_GEMMA4_ARTIFACT) selects the artifact.
// INFERNIX_FWRA_OUT optionally writes the per-layer rows as JSON.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/fp8_row_cublas.h"
#include "models/gemma4/execution/parameters.h"
#include "models/gemma4/execution/projection.h"
#include "models/gemma4/load.h"
#include "models/gemma4/model.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace g4 = infernix::models::gemma4;
using infernix::DeviceBuffer;
using infernix::DeviceContext;
using infernix::DType;
using infernix::Tensor;

extern "C" cudaError_t fwra_read_l2(const void* base, unsigned long long bytes, int multiprocessors,
                                    unsigned* sink, cudaStream_t stream);

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

double median(std::vector<double> values) {
    if (values.empty()) { return 0.0; }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) { return values[middle]; }
    return 0.5 * (values[middle - 1] + values[middle]);
}

struct Row {
    int layer = 0;
    bool global = false;
    int n = 0, k = 0;
    std::uint64_t payload = 0;
    double cold_ms = 0.0;     // production project(), L2 flushed first
    double warm_ms = 0.0;     // production project(), after the read-ahead (upper bound on an L2 hit)
    double sham_ms = 0.0;     // production project(), after the same read of unrelated addresses
    double prefetch_ms = 0.0; // the read-ahead kernel itself, serialized after the same flush
};

const char* qtype_name(infernix::QType type) {
    switch (type) {
    case infernix::QType::FP8_E4M3FN_ROW_BF16: return "fp8_row_bf16";
    case infernix::QType::FP8_E4M3FN_ROW_F32: return "fp8_row_f32";
    case infernix::QType::BF16: return "bf16";
    default: return "other";
    }
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_26B_MTP_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT"); }
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_26B_MTP_ARTIFACT is not set\n");
        return 77;
    }
    try {
        DeviceContext device(0);
        cudaStream_t stream = device.stream;
        infernix::models::LoadOptions load;
        load.speculative = infernix::SpeculativeBackend::Mtp;
        auto model = g4::load_model(artifact, load, device);
        g4::execution::Parameters parameters(*model, stream);
        if (parameters.layers.size() != 30) {
            throw std::runtime_error("the probe expects the 30-layer 26B-A4B text route");
        }

        std::size_t workspace_bytes = 0;
        int max_k = 0, max_n = 0;
        for (const auto& layer : parameters.layers) {
            const auto bytes = g4::projection_bytes(layer.o_proj, layer.o_policy, 3);
            workspace_bytes = std::max(workspace_bytes, bytes);
            max_k = std::max(max_k, static_cast<int>(layer.o_proj.k));
            max_n = std::max(max_n, static_cast<int>(layer.o_proj.n));
        }
        workspace_bytes += 64ULL << 20U;
        infernix::WorkspaceArena workspace(workspace_bytes);
        infernix::ops::Fp8RowCublasContext gemm(stream);

        DeviceBuffer input_memory(static_cast<std::size_t>(max_k) * 3 * sizeof(std::uint16_t));
        std::vector<std::uint16_t> input_host(static_cast<std::size_t>(max_k) * 3);
        // A deterministic non-zero pattern: simple arithmetic avoids denormals without a data shortcut.
        for (std::size_t i = 0; i < input_host.size(); ++i) {
            const float v = 0.03125f * static_cast<float>(1 + (i * 37) % 17);
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            input_host[i] = static_cast<std::uint16_t>((bits >> 16) & 0xFFFFu);
        }
        input_memory.copy_from_host(input_host.data(), input_host.size() * sizeof(std::uint16_t));
        DeviceBuffer output_memory(static_cast<std::size_t>(max_n) * 3 * sizeof(std::uint16_t));

        constexpr std::size_t kFlushBytes = 256ULL << 20U;
        DeviceBuffer flush(kFlushBytes);
        // A same-size unrelated source for the sham control: the read-ahead form and bytes are held
        // fixed, only the addresses differ from the projection weights.
        std::size_t max_payload = 0;
        for (const auto& layer : parameters.layers) { max_payload = std::max(max_payload, layer.o_proj.payload_bytes); }
        DeviceBuffer sham_source(max_payload + 128);
        sham_source.fill(1);

        int multiprocessors = 0;
        check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0), "sms");
        DeviceBuffer sink(4);
        sink.fill(0);
        cudaStream_t prefetch_stream = nullptr;
        check(cudaStreamCreateWithFlags(&prefetch_stream, cudaStreamNonBlocking), "prefetch stream");
        std::array<cudaEvent_t, 6> events{};
        for (auto& event : events) { check(cudaEventCreate(&event), "event"); }

        // Warm every layer in both arms: the arena high-water mark and kernel modules settle before
        // any sample. The read-ahead runs on the side stream and the caller waits for it, so the warm
        // project() sees the same L2 state as the measured one.
        for (int warm = 0; warm < 4; ++warm) {
            for (const auto& layer : parameters.layers) {
                auto scope = workspace.scope();
                Tensor x(input_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.k), 3});
                Tensor out(output_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.n), 3});
                check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
                if (layer.o_proj.payload != nullptr && layer.o_proj.payload_bytes >= 128) {
                    check(cudaEventRecord(events[3], stream), "flush event");
                    check(cudaStreamWaitEvent(prefetch_stream, events[3], 0), "prefetch wait");
                    check(fwra_read_l2(layer.o_proj.payload, layer.o_proj.payload_bytes, multiprocessors,
                                       static_cast<unsigned*>(sink.p), prefetch_stream), "prefetch launch");
                    check(cudaEventRecord(events[4], prefetch_stream), "prefetch event");
                    check(cudaStreamWaitEvent(stream, events[4], 0), "caller wait");
                }
                g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
            }
        }
        check(cudaStreamSynchronize(stream), "warm sync");

        std::vector<Row> rows(parameters.layers.size());
        std::vector<std::vector<double>> cold(parameters.layers.size());
        std::vector<std::vector<double>> warm(parameters.layers.size());
        std::vector<std::vector<double>> prefetch(parameters.layers.size());
        std::vector<std::vector<double>> sham(parameters.layers.size());

        // One balanced sample order per repetition: B C C B per layer, ten repetitions. The two arms
        // differ only by the read-ahead of the same frozen payload.
        for (int rep = 0; rep < 10; ++rep) {
            for (std::size_t li = 0; li < parameters.layers.size(); ++li) {
                const auto& layer = parameters.layers[li];
                auto scope = workspace.scope();
                Tensor x(input_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.k), 3});
                Tensor out(output_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.n), 3});
                const bool has_payload = layer.o_proj.payload != nullptr && layer.o_proj.payload_bytes >= 128;

                auto cold_sample = [&] {
                    check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
                    check(cudaEventRecord(events[0], stream), "cold start");
                    g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
                    check(cudaEventRecord(events[1], stream), "cold stop");
                    check(cudaEventSynchronize(events[1]), "cold sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, events[0], events[1]), "cold elapsed");
                    cold[li].push_back(static_cast<double>(ms));
                };

                auto warm_sample = [&] {
                    check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
                    if (has_payload) {
                        check(cudaEventRecord(events[3], stream), "flush event");
                        check(cudaStreamWaitEvent(prefetch_stream, events[3], 0), "prefetch wait");
                        check(cudaEventRecord(events[2], prefetch_stream), "prefetch start");
                        check(fwra_read_l2(layer.o_proj.payload, layer.o_proj.payload_bytes, multiprocessors,
                                           static_cast<unsigned*>(sink.p), prefetch_stream), "prefetch launch");
                        check(cudaEventRecord(events[4], prefetch_stream), "prefetch stop");
                        check(cudaStreamWaitEvent(stream, events[4], 0), "caller wait");
                    }
                    check(cudaEventRecord(events[0], stream), "warm start");
                    g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
                    check(cudaEventRecord(events[1], stream), "warm stop");
                    check(cudaEventSynchronize(events[1]), "warm sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, events[0], events[1]), "warm elapsed");
                    warm[li].push_back(static_cast<double>(ms));
                    if (has_payload) {
                        float pf = 0.0f;
                        check(cudaEventElapsedTime(&pf, events[2], events[4]), "prefetch elapsed");
                        prefetch[li].push_back(static_cast<double>(pf));
                    }
                };

                auto sham_sample = [&] {
                    check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
                    check(cudaEventRecord(events[3], stream), "flush event");
                    check(cudaStreamWaitEvent(prefetch_stream, events[3], 0), "prefetch wait");
                    check(fwra_read_l2(sham_source.p, layer.o_proj.payload_bytes, multiprocessors,
                                       static_cast<unsigned*>(sink.p), prefetch_stream), "sham launch");
                    check(cudaEventRecord(events[4], prefetch_stream), "sham stop");
                    check(cudaStreamWaitEvent(stream, events[4], 0), "caller wait");
                    check(cudaEventRecord(events[0], stream), "sham start");
                    g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
                    check(cudaEventRecord(events[1], stream), "sham stop");
                    check(cudaEventSynchronize(events[1]), "sham sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, events[0], events[1]), "sham elapsed");
                    sham[li].push_back(static_cast<double>(ms));
                };

                if (rep % 2 == 0) {
                    cold_sample();
                    warm_sample();
                    warm_sample();
                    cold_sample();
                } else {
                    warm_sample();
                    cold_sample();
                    cold_sample();
                    warm_sample();
                }
            }
        }

        // Control: the same read form and per-layer bytes, but unrelated addresses. If this arm were
        // as fast as the weight arm, the speedup would be state/clock, not weight residency.
        for (int rep = 0; rep < 6; ++rep) {
            for (std::size_t li = 0; li < parameters.layers.size(); ++li) {
                const auto& layer = parameters.layers[li];
                auto scope = workspace.scope();
                Tensor x(input_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.k), 3});
                Tensor out(output_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.n), 3});
                auto cold_sample = [&] {
                    check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
                    check(cudaEventRecord(events[0], stream), "cold start");
                    g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
                    check(cudaEventRecord(events[1], stream), "cold stop");
                    check(cudaEventSynchronize(events[1]), "cold sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, events[0], events[1]), "cold elapsed");
                    cold[li].push_back(static_cast<double>(ms));
                };
                auto sham_sample = [&] {
                    check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
                    check(cudaEventRecord(events[3], stream), "flush event");
                    check(cudaStreamWaitEvent(prefetch_stream, events[3], 0), "prefetch wait");
                    check(fwra_read_l2(sham_source.p, layer.o_proj.payload_bytes, multiprocessors,
                                       static_cast<unsigned*>(sink.p), prefetch_stream), "sham launch");
                    check(cudaEventRecord(events[4], prefetch_stream), "sham stop");
                    check(cudaStreamWaitEvent(stream, events[4], 0), "caller wait");
                    check(cudaEventRecord(events[0], stream), "sham start");
                    g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
                    check(cudaEventRecord(events[1], stream), "sham stop");
                    check(cudaEventSynchronize(events[1]), "sham sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, events[0], events[1]), "sham elapsed");
                    sham[li].push_back(static_cast<double>(ms));
                };
                if (rep % 2 == 0) {
                    cold_sample();
                    sham_sample();
                    sham_sample();
                    cold_sample();
                } else {
                    sham_sample();
                    cold_sample();
                    cold_sample();
                    sham_sample();
                }
            }
        }

        // Determinism/identity: the read-ahead writes nothing, so a cold and a warmed projection of
        // the same input must produce the same bytes. One comparison per layer, outside the timing.
        int mismatches = 0;
        std::vector<std::uint16_t> cold_out(static_cast<std::size_t>(max_n) * 3);
        std::vector<std::uint16_t> warm_out(static_cast<std::size_t>(max_n) * 3);
        for (const auto& layer : parameters.layers) {
            auto scope = workspace.scope();
            Tensor x(input_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.k), 3});
            Tensor out(output_memory.p, DType::BF16, {static_cast<std::int32_t>(layer.o_proj.n), 3});
            check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
            g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
            check(cudaStreamSynchronize(stream), "identity cold sync");
            output_memory.copy_to_host(cold_out.data(), cold_out.size() * sizeof(std::uint16_t));
            check(cudaMemsetAsync(flush.p, 0, flush.bytes, stream), "flush");
            check(cudaEventRecord(events[3], stream), "flush event");
            check(cudaStreamWaitEvent(prefetch_stream, events[3], 0), "prefetch wait");
            check(fwra_read_l2(layer.o_proj.payload, layer.o_proj.payload_bytes, multiprocessors,
                               static_cast<unsigned*>(sink.p), prefetch_stream), "identity read");
            check(cudaEventRecord(events[4], prefetch_stream), "read stop");
            check(cudaStreamWaitEvent(stream, events[4], 0), "caller wait");
            g4::project(x, layer.o_proj, layer.o_policy, out, gemm, workspace, stream);
            check(cudaStreamSynchronize(stream), "identity warm sync");
            output_memory.copy_to_host(warm_out.data(), warm_out.size() * sizeof(std::uint16_t));
            if (std::memcmp(cold_out.data(), warm_out.data(),
                            static_cast<std::size_t>(layer.o_proj.n) * 3 * sizeof(std::uint16_t)) != 0) {
                ++mismatches;
            }
        }
        std::printf("FWRA exactness mismatches=%d\n", mismatches);

        double cold_sum = 0.0, warm_sum = 0.0, prefetch_sum = 0.0, sham_sum = 0.0;
        std::uint64_t bytes = 0;
        for (std::size_t li = 0; li < parameters.layers.size(); ++li) {
            const auto& layer = parameters.layers[li];
            Row row;
            row.layer = static_cast<int>(li);
            row.global = layer.global_layer;
            row.n = static_cast<int>(layer.o_proj.n);
            row.k = static_cast<int>(layer.o_proj.k);
            row.payload = layer.o_proj.payload_bytes;
            row.cold_ms = median(cold[li]);
            row.warm_ms = median(warm[li]);
            row.sham_ms = median(sham[li]);
            row.prefetch_ms = median(prefetch[li]);
            rows[li] = row;
            cold_sum += row.cold_ms;
            warm_sum += row.warm_ms;
            sham_sum += row.sham_ms;
            prefetch_sum += row.prefetch_ms;
            bytes += row.payload;
        }

        std::printf("FWRA qtype=%s layers=%zu bytes=%llu\n",
                    qtype_name(parameters.layers.front().o_proj.qtype), rows.size(),
                    static_cast<unsigned long long>(bytes));
        std::printf("%4s %6s %6s %6s %12s %10s %10s %10s %10s %9s\n", "layer", "kind", "n", "k", "payload",
                    "cold_ms", "warm_ms", "sham_ms", "pref_ms", "saved_ms");
        for (const auto& row : rows) {
            std::printf("%4d %6s %6d %6d %12llu %10.6f %10.6f %10.6f %10.6f %9.6f\n", row.layer,
                        row.global ? "global" : "slide", row.n, row.k,
                        static_cast<unsigned long long>(row.payload), row.cold_ms, row.warm_ms,
                        row.sham_ms, row.prefetch_ms, row.cold_ms - row.warm_ms);
        }
        std::printf("FWRA round cold_ms=%.6f warm_ms=%.6f sham_ms=%.6f saved_ms=%.6f "
                    "saved_pct_of_7.797=%.4f prefetch_ms=%.6f bytes=%llu\n",
                    cold_sum, warm_sum, sham_sum, cold_sum - warm_sum,
                    100.0 * (cold_sum - warm_sum) / 7.797,
                    prefetch_sum, static_cast<unsigned long long>(bytes));

        if (const char* out = std::getenv("INFERNIX_FWRA_OUT"); out != nullptr && *out != '\0') {
            std::ofstream json(out);
            if (!json) { throw std::runtime_error(std::string("cannot open ") + out); }
            json << "{\n  \"qtype\": \"" << qtype_name(parameters.layers.front().o_proj.qtype) << "\",\n";
            json << "  \"round_cold_ms\": " << cold_sum << ",\n";
            json << "  \"round_warm_ms\": " << warm_sum << ",\n";
            json << "  \"round_sham_ms\": " << sham_sum << ",\n";
            json << "  \"round_saved_ms\": " << (cold_sum - warm_sum) << ",\n";
            json << "  \"round_prefetch_ms\": " << prefetch_sum << ",\n";
            json << "  \"round_bytes\": " << bytes << ",\n  \"layers\": [\n";
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto& row = rows[i];
                json << "    {\"layer\": " << row.layer << ", \"global\": " << (row.global ? "true" : "false")
                     << ", \"n\": " << row.n << ", \"k\": " << row.k << ", \"payload\": " << row.payload
                     << ", \"cold_ms\": " << row.cold_ms << ", \"warm_ms\": " << row.warm_ms
                     << ", \"prefetch_ms\": " << row.prefetch_ms << ", \"saved_ms\": " << (row.cold_ms - row.warm_ms)
                     << "}" << (i + 1 == rows.size() ? "\n" : ",\n");
            }
            json << "  ]\n}\n";
        }

        for (auto& event : events) { cudaEventDestroy(event); }
        cudaStreamDestroy(prefetch_stream);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
