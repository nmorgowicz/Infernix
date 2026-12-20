// Dev-only byte gate and same-stream timing for the Gemma 4 26B MoE-block RMSNorm.
//
// Runs the stock kernel and the shared-staged candidate on identical device inputs and compares
// every output word. The candidate must not change a single bit: its only difference is where
// thread 0 reads x (shared vs global); the ascending `canon::fma_rn` fold and the output
// `mul_rn`/BF16 rounding are unchanged.
//
// Timing is CUDA events around back-to-back launches on one stream, so it measures the same-stream
// device interval, not an end-to-end request. It is not a production benchmark.

#include "ops/gemma4_moe/norm_columns.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace normops = infernix::ops::gemma4_moe::norm;

namespace {

[[noreturn]] void fail(const std::string& detail) {
    std::fprintf(stderr, "norm candidate test: %s\n", detail.c_str());
    std::exit(1);
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) { fail(std::string(what) + ": " + cudaGetErrorString(status)); }
}

std::uint16_t bf16_from_float(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

std::uint64_t fnv64(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct Lcg {
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    std::uint64_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 11;
    }
    float uniform(float low, float high) {
        return low + (high - low) * static_cast<float>(static_cast<double>(next()) /
                                                      static_cast<double>(1ULL << 53));
    }
};

template <class Value>
struct CaseResult {
    std::string label;
    std::size_t mismatches = 0;
    std::uint64_t stock_hash = 0;
    std::uint64_t staged_hash = 0;
};

template <class Value>
void fill_input(std::vector<Value>& x, std::vector<std::uint16_t>& gain, int pattern, Lcg& rng);

template <>
void fill_input<std::uint16_t>(std::vector<std::uint16_t>& x, std::vector<std::uint16_t>& gain,
                               int pattern, Lcg& rng) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        switch (pattern) {
            case 0: x[i] = bf16_from_float(rng.uniform(-2.0F, 2.0F)); break;
            case 1: x[i] = 0x0000U; break;
            case 2: x[i] = static_cast<std::uint16_t>(0x0001U + (i % 8U)); break;
            case 3: x[i] = 0x7F7FU; break;
            case 4:
                if (i % 11U == 0) { x[i] = 0x7FC0U; }
                else if (i % 17U == 0) { x[i] = 0x7F80U; }
                else { x[i] = bf16_from_float(rng.uniform(-2.0F, 2.0F)); }
                break;
            default: fail("unknown BF16 pattern");
        }
    }
    for (auto& value : gain) { value = bf16_from_float(rng.uniform(0.5F, 1.5F)); }
}

template <>
void fill_input<float>(std::vector<float>& x, std::vector<std::uint16_t>& gain, int pattern,
                       Lcg& rng) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        switch (pattern) {
            case 0: x[i] = rng.uniform(-2.0F, 2.0F); break;
            case 1: x[i] = 0.0F; break;
            case 2: x[i] = std::numeric_limits<float>::denorm_min() * static_cast<float>(1 + i % 8U); break;
            case 3: x[i] = std::numeric_limits<float>::max() / 2.0F; break;
            case 4:
                if (i % 11U == 0) { x[i] = std::numeric_limits<float>::quiet_NaN(); }
                else if (i % 17U == 0) { x[i] = std::numeric_limits<float>::infinity(); }
                else { x[i] = rng.uniform(-2.0F, 2.0F); }
                break;
            default: fail("unknown FP32 pattern");
        }
    }
    for (auto& value : gain) { value = bf16_from_float(rng.uniform(0.5F, 1.5F)); }
}

template <class Value>
CaseResult<Value> run_case(const std::string& label, int hidden, int columns, int pattern) {
    const std::size_t count = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(columns);
    Lcg rng;
    std::vector<Value> x(count);
    std::vector<std::uint16_t> gain(static_cast<std::size_t>(hidden));
    fill_input<Value>(x, gain, pattern, rng);
    std::vector<std::uint16_t> stock(count), staged(count);

    Value* d_x = nullptr;
    std::uint16_t* d_gain = nullptr;
    std::uint16_t* d_stock = nullptr;
    std::uint16_t* d_staged = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&d_x), count * sizeof(Value)), "cudaMalloc x");
    check(cudaMalloc(reinterpret_cast<void**>(&d_gain), gain.size() * sizeof(std::uint16_t)), "cudaMalloc gain");
    check(cudaMalloc(reinterpret_cast<void**>(&d_stock), count * sizeof(std::uint16_t)), "cudaMalloc stock");
    check(cudaMalloc(reinterpret_cast<void**>(&d_staged), count * sizeof(std::uint16_t)), "cudaMalloc staged");
    check(cudaMemcpy(d_x, x.data(), count * sizeof(Value), cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(d_gain, gain.data(), gain.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice), "copy gain");

    const std::size_t shared_bytes = static_cast<std::size_t>(hidden) * sizeof(Value);
    normops::rmsnorm_columns_kernel<Value>
        <<<columns, normops::kBlockThreads, 0>>>(d_x, d_gain, 1e-6F, d_stock, hidden);
    normops::rmsnorm_columns_staged_kernel<Value>
        <<<columns, normops::kBlockThreads, shared_bytes>>>(d_x, d_gain, 1e-6F, d_staged, hidden);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel sync");
    check(cudaMemcpy(stock.data(), d_stock, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
          "copy stock");
    check(cudaMemcpy(staged.data(), d_staged, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
          "copy staged");

    CaseResult<Value> result;
    result.label = label;
    for (std::size_t i = 0; i < count; ++i) {
        if (stock[i] != staged[i]) { ++result.mismatches; }
    }
    result.stock_hash = fnv64(stock.data(), stock.size() * sizeof(std::uint16_t));
    result.staged_hash = fnv64(staged.data(), staged.size() * sizeof(std::uint16_t));

    cudaFree(d_x);
    cudaFree(d_gain);
    cudaFree(d_stock);
    cudaFree(d_staged);
    return result;
}

template <class Value>
double time_variant(bool staged, int hidden, int columns, int reps) {
    const std::size_t count = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(columns);
    std::vector<Value> x(count);
    std::vector<std::uint16_t> gain(static_cast<std::size_t>(hidden));
    Lcg rng;
    fill_input<Value>(x, gain, 0, rng);
    Value* d_x = nullptr;
    std::uint16_t* d_gain = nullptr;
    std::uint16_t* d_out = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&d_x), count * sizeof(Value)), "timing cudaMalloc x");
    check(cudaMalloc(reinterpret_cast<void**>(&d_gain), gain.size() * sizeof(std::uint16_t)), "timing cudaMalloc gain");
    check(cudaMalloc(reinterpret_cast<void**>(&d_out), count * sizeof(std::uint16_t)), "timing cudaMalloc out");
    check(cudaMemcpy(d_x, x.data(), count * sizeof(Value), cudaMemcpyHostToDevice), "timing copy x");
    check(cudaMemcpy(d_gain, gain.data(), gain.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice), "timing copy gain");
    const std::size_t shared_bytes = static_cast<std::size_t>(hidden) * sizeof(Value);

    auto launch = [&]() {
        if (staged) {
            normops::rmsnorm_columns_staged_kernel<Value>
                <<<columns, normops::kBlockThreads, shared_bytes>>>(d_x, d_gain, 1e-6F, d_out, hidden);
        } else {
            normops::rmsnorm_columns_kernel<Value>
                <<<columns, normops::kBlockThreads, 0>>>(d_x, d_gain, 1e-6F, d_out, hidden);
        }
    };
    for (int i = 0; i < 10; ++i) { launch(); }
    check(cudaDeviceSynchronize(), "timing warmup");

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event start");
    check(cudaEventCreate(&stop), "event stop");
    check(cudaEventRecord(start), "record start");
    for (int i = 0; i < reps; ++i) { launch(); }
    check(cudaEventRecord(stop), "record stop");
    check(cudaEventSynchronize(stop), "event sync");
    float elapsed_ms = 0.0F;
    check(cudaEventElapsedTime(&elapsed_ms, start, stop), "elapsed");
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_x);
    cudaFree(d_gain);
    cudaFree(d_out);
    return static_cast<double>(elapsed_ms) * 1000.0 / static_cast<double>(reps);
}

std::string json_escape(const std::string& value) {
    std::string out;
    for (char c : value) {
        if (c == '"' || c == '\\') { out.push_back('\\'); }
        out.push_back(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out" && i + 1 < argc) { out_path = argv[++i]; }
    }

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "norm candidate test: no CUDA device\n");
        return 77;
    }
    check(cudaSetDevice(0), "set device");

    const int hidden = 2816;
    struct CaseSpec {
        const char* dtype;
        int pattern;
        const char* name;
    };
    const CaseSpec specs[] = {
        {"bf16", 0, "random"}, {"bf16", 1, "zeros"}, {"bf16", 2, "subnormal"},
        {"bf16", 3, "max-finite"}, {"bf16", 4, "nan-inf"},
        {"fp32", 0, "random"}, {"fp32", 1, "zeros"}, {"fp32", 2, "denormal"},
        {"fp32", 3, "max-finite"}, {"fp32", 4, "nan-inf"},
    };

    std::string json = "{\n  \"hidden\": 2816,\n  \"cases\": [\n";
    bool first = true;
    std::size_t total_mismatches = 0;
    for (const auto& spec : specs) {
        for (int columns : {1, 128}) {
            CaseResult<std::uint16_t> bf;
            CaseResult<float> fp;
            std::string label = std::string(spec.dtype) + "-" + spec.name + "-c" + std::to_string(columns);
            std::size_t mismatches = 0;
            std::uint64_t stock_hash = 0, staged_hash = 0;
            if (std::strcmp(spec.dtype, "bf16") == 0) {
                bf = run_case<std::uint16_t>(label, hidden, columns, spec.pattern);
                mismatches = bf.mismatches;
                stock_hash = bf.stock_hash;
                staged_hash = bf.staged_hash;
            } else {
                fp = run_case<float>(label, hidden, columns, spec.pattern);
                mismatches = fp.mismatches;
                stock_hash = fp.stock_hash;
                staged_hash = fp.staged_hash;
            }
            total_mismatches += mismatches;
            if (!first) { json += ",\n"; }
            first = false;
            json += "    {\"case\": \"" + json_escape(label) + "\", \"mismatches\": " +
                    std::to_string(mismatches) + ", \"stock_fnv64\": \"" + std::to_string(stock_hash) +
                    "\", \"staged_fnv64\": \"" + std::to_string(staged_hash) + "\"}";
            std::printf("%-24s mismatches=%zu stock=%llu staged=%llu\n", label.c_str(), mismatches,
                        static_cast<unsigned long long>(stock_hash),
                        static_cast<unsigned long long>(staged_hash));
        }
    }

    json += "\n  ],\n  \"timing_us\": [\n";
    first = true;
    for (int columns : {1, 128}) {
        const int reps = columns == 1 ? 300 : 150;
        const double bf_stock = time_variant<std::uint16_t>(false, hidden, columns, reps);
        const double bf_staged = time_variant<std::uint16_t>(true, hidden, columns, reps);
        const double fp_stock = time_variant<float>(false, hidden, columns, reps);
        const double fp_staged = time_variant<float>(true, hidden, columns, reps);
        for (const auto& row : {std::tuple<const char*, const char*, double>{"bf16", "stock", bf_stock},
                                {"bf16", "staged", bf_staged}, {"fp32", "stock", fp_stock},
                                {"fp32", "staged", fp_staged}}) {
            if (!first) { json += ",\n"; }
            first = false;
            char buffer[256];
            std::snprintf(buffer, sizeof(buffer),
                          "    {\"dtype\": \"%s\", \"variant\": \"%s\", \"columns\": %d, "
                          "\"us_per_launch\": %.3f}",
                          std::get<0>(row), std::get<1>(row), columns, std::get<2>(row));
            json += buffer;
            std::printf("%s %s c%d %.3f us/launch\n", std::get<0>(row), std::get<1>(row), columns,
                        std::get<2>(row));
        }
    }
    json += "\n  ],\n  \"total_mismatches\": " + std::to_string(total_mismatches) + "\n}\n";

    if (!out_path.empty()) {
        std::ofstream out(out_path);
        if (!out) { fail("cannot write " + out_path); }
        out << json;
    }
    std::printf("total_mismatches=%zu\n", total_mismatches);
    return total_mismatches == 0 ? 0 : 1;
}
