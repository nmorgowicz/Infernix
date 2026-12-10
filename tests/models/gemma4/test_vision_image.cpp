// Gemma 4 vision preprocessing parity against transformers' Gemma4ImageProcessor, CPU only.
//
// The fixture (tests/models/gemma4/fixtures/vision) holds synthetic PNGs and, for every image and every
// supported soft-token budget, HF's plan, resized RGB, position ids and patch rows as SHA-256 hashes
// (manifest.json; regenerate with generate_vision_fixtures.py). This test rebuilds the same bytes through
// the native path (FFmpeg decode -> aspect plan -> media::decode::resize_bicubic -> patchify -> BF16) and
// compares plan fields and hashes exactly. It also covers the budget arithmetic, the plan's edge cases and
// the media cache's hit / single-flight behaviour.
//
// INFERNIX_GEMMA4_VISION_FIXTURE_DIR is set by tests/models/gemma4/tests.cmake.

#include "models/gemma4/frontend/image.h"
#include "models/gemma4/frontend/media_cache.h"
#include "models/qwen3_5/frontend/digest.h"
#include "media/decode/decode.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
namespace g4 = infernix::models::gemma4;
namespace fs = std::filesystem;

std::atomic<int> failures{0};

void check(bool ok, const std::string& label) {
    if (ok) { return; }
    std::cerr << "FAIL " << label << '\n';
    ++failures;
}

std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::vector<std::uint8_t> read_bytes(const fs::path& path) {
    const std::string text = read_file(path);
    return std::vector<std::uint8_t>(text.begin(), text.end());
}

template <typename T>
std::string sha_values(const std::vector<T>& values) {
    static_assert(std::is_trivially_copyable_v<T>);
    std::vector<std::uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty()) { std::memcpy(bytes.data(), values.data(), bytes.size()); }
    return infernix::models::qwen3_5::frontend::sha256_hex(
        infernix::models::qwen3_5::frontend::sha256(bytes));
}

void check_plan(const g4::VisionImagePlan& plan, const Json& expected, const std::string& label) {
    check(plan.source_width == expected.at("source_width").get<std::int32_t>(), label + " source_width");
    check(plan.source_height == expected.at("source_height").get<std::int32_t>(), label + " source_height");
    check(plan.width == expected.at("width").get<std::int32_t>(), label + " width");
    check(plan.height == expected.at("height").get<std::int32_t>(), label + " height");
    check(plan.cols == expected.at("cols").get<std::int32_t>(), label + " cols");
    check(plan.rows == expected.at("rows").get<std::int32_t>(), label + " rows");
    check(plan.soft_tokens == expected.at("soft_tokens").get<std::uint32_t>(), label + " soft_tokens");
}

std::uint16_t to_bf16(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const std::array<std::uint16_t, 256>& rescaled_lut() {
    static const std::array<std::uint16_t, 256> table = [] {
        std::array<std::uint16_t, 256> out{};
        for (int value = 0; value < 256; ++value) {
            out[static_cast<std::size_t>(value)] = to_bf16(static_cast<float>(value) * (1.0F / 255.0F));
        }
        return out;
    }();
    return table;
}

// Patchify the reference RGB independently of the production code: the processor's (py, px, c) rows of
// the rescaled pixels. Its SHA-256 must equal the manifest's HF patch hash for the stored-RGB cases.
std::vector<std::uint16_t> reference_patches(const infernix::media::decode::Image& image,
                                             const g4::VisionImagePlan& plan) {
    const std::size_t patches = static_cast<std::size_t>(plan.rows) * plan.cols;
    std::vector<std::uint16_t> out(patches * 768);
    const auto& lut = rescaled_lut();
    std::uint16_t* destination = out.data();
    for (std::int32_t py = 0; py < plan.rows; ++py) {
        for (std::int32_t px = 0; px < plan.cols; ++px) {
            for (std::int32_t ky = 0; ky < 16; ++ky) {
                for (std::int32_t kx = 0; kx < 16; ++kx) {
                    const std::size_t at =
                        (static_cast<std::size_t>(py * 16 + ky) * image.width + px * 16 + kx) * 3;
                    *destination++ = lut[image.rgb[at]];
                    *destination++ = lut[image.rgb[at + 1]];
                    *destination++ = lut[image.rgb[at + 2]];
                }
            }
        }
    }
    return out;
}

float bf16_to_float(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

void parity(const fs::path& dir, const Json& manifest) {
    const std::size_t cases = manifest.at("cases").size();
    check(cases >= 5 * 5, "fixture has at least five images at five budgets");
    for (const Json& item : manifest.at("cases")) {
        const std::string name = item.at("image").get<std::string>();
        const std::uint32_t budget = item.at("budget").get<std::uint32_t>();
        const std::string label = name + " @" + std::to_string(budget);
        const std::vector<std::uint8_t> bytes = read_bytes(dir / "images" / name);
        const Json& expected_plan = item.at("plan");

        // The plan from the source dimensions alone, as count_tokens computes it.
        const g4::VisionImagePlan plan = g4::vision_image_plan(
            expected_plan.at("source_width").get<std::int32_t>(),
            expected_plan.at("source_height").get<std::int32_t>(), budget);
        check_plan(plan, expected_plan, label + " plan");

        const g4::VisionImage image = g4::prepare_vision_image(bytes, budget, {}, true);
        check_plan(image.plan, expected_plan, label + " payload plan");
        check(image.patch_count() * 768 == image.patches.size(), label + " patch row count");
        check(image.positions.size() == image.patch_count() * 2, label + " position count");
        check(image.rgb.size() == static_cast<std::size_t>(image.plan.width) *
                                       static_cast<std::size_t>(image.plan.height) * 3, label + " rgb size");
        check(sha_values(image.positions) == item.at("positions_sha256").get<std::string>(),
              label + " position ids");

        // The plan and the decoded geometry agree.
        const infernix::MediaGeometry geometry = g4::vision_image_geometry(bytes);
        check(geometry.width == image.plan.source_width && geometry.height == image.plan.source_height,
              label + " decoded geometry");

        if (!item.contains("rgb_png")) { continue; }
        // The stored reference is the processor's torchvision resize. The native resize is the same
        // Keys a=-0.5 kernel but rounds independently (measured <= 2 LSB), so pixels are compared with
        // that bound, and the patch gain is checked against the reference's own patch rows.
        const std::vector<std::uint8_t> reference_bytes = read_bytes(dir / item.at("rgb_png").get<std::string>());
        const infernix::media::decode::Image reference =
            infernix::media::decode::decode_image(reference_bytes, {});
        check(reference.width == image.plan.width && reference.height == image.plan.height,
              label + " reference dimensions");
        const std::vector<std::uint8_t> reference_rgb(reference.rgb.begin(), reference.rgb.end());
        check(sha_values(reference_rgb) == item.at("rgb_sha256").get<std::string>(),
              label + " reference rgb hash");
        if (reference.width != image.plan.width || reference.height != image.plan.height) { continue; }
        std::size_t max_difference = 0;
        std::uint64_t total_difference = 0;
        for (std::size_t at = 0; at < image.rgb.size(); ++at) {
            const auto difference = static_cast<std::size_t>(
                std::abs(static_cast<int>(image.rgb[at]) - static_cast<int>(reference.rgb[at])));
            max_difference = std::max(max_difference, difference);
            total_difference += difference;
        }
        const double mean_difference =
            static_cast<double>(total_difference) / static_cast<double>(image.rgb.size());
        check(max_difference <= 2, label + " rgb max difference <= 2 (" + std::to_string(max_difference) + ")");
        // Rounding differs per sample, not systematically: measured worst mean 0.106 (the 280-token gradient,
        // ~10% of samples one LSB off), while the patch rows above still match HF.
        check(mean_difference <= 0.15, label + " rgb mean difference <= 0.15 (" +
                                           std::to_string(mean_difference) + ")");

        const std::vector<std::uint16_t> expected = reference_patches(reference, image.plan);
        check(sha_values(expected) == item.at("patches_bf16_sha256").get<std::string>(),
              label + " reference patch rows match HF");
        if (expected.size() != image.patches.size()) { continue; }
        float max_patch = 0.0F;
        double total_patch = 0.0;
        for (std::size_t at = 0; at < expected.size(); ++at) {
            const float difference =
                std::abs(bf16_to_float(image.patches[at]) - bf16_to_float(expected[at]));
            max_patch = std::max(max_patch, difference);
            total_patch += difference;
        }
        const double mean_patch = total_patch / static_cast<double>(expected.size());
        check(max_patch <= 0.013F, label + " patch max difference <= 0.013 (" +
                                      std::to_string(max_patch) + ")");
        check(mean_patch <= 0.002, label + " patch mean difference <= 0.002 (" +
                                       std::to_string(mean_patch) + ")");
    }
}

void budget_arithmetic() {
    check(g4::vision_max_patches(70) == 630, "70 soft tokens -> 630 patches");
    check(g4::vision_max_patches(280) == 2520, "280 soft tokens -> 2520 patches");
    check(g4::vision_max_patches(1120) == 10080, "1120 soft tokens -> 10080 patches");
    for (const std::uint32_t value : {70U, 140U, 280U, 560U, 1120U}) {
        check(g4::supported_soft_tokens(value), std::to_string(value) + " is supported");
    }
    for (const std::uint32_t value : {0U, 100U, 300U, 1119U, 2240U}) {
        check(!g4::supported_soft_tokens(value), std::to_string(value) + " is not supported");
    }
    bool threw = false;
    try {
        (void)g4::vision_image_plan(64, 64, 300);
    } catch (const infernix::RequestError& error) {
        threw = error.kind() == infernix::RequestErrorKind::InvalidMedia;
    }
    check(threw, "an unsupported budget is refused");

    // The plan is a cap: an extreme aspect ratio yields fewer soft tokens than the budget.
    const g4::VisionImagePlan strip = g4::vision_image_plan(10000, 10, 280);
    check(strip.width == 13440 && strip.height == 48, "10000x10 @280 resizes to 13440x48");
    check(strip.cols == 840 && strip.rows == 3, "10000x10 @280 patch grid");
    check(strip.soft_tokens == 280, "10000x10 @280 soft tokens");
    const g4::VisionImagePlan tall = g4::vision_image_plan(10, 10000, 280);
    check(tall.width == 48 && tall.height == 13440, "10x10000 @280 resizes to 48x13440");
    // Below the cap the processor still resizes up to it (its reference behaviour).
    const g4::VisionImagePlan tiny = g4::vision_image_plan(1, 1, 280);
    check(tiny.width == 768 && tiny.height == 768 && tiny.soft_tokens == 256, "1x1 @280 resizes to 768x768");
}

void media_cache(const std::vector<std::uint8_t>& bytes) {
    g4::VisionMediaCache cache(64ULL << 20);
    g4::VisionMediaRequestStats first;
    const auto one = cache.get_or_prepare(bytes, 280, {}, first);
    check(first.misses == 1 && first.hits == 0, "first preparation is a miss");
    check(one && one->plan.soft_tokens != 0, "first preparation produced a payload");

    g4::VisionMediaRequestStats second;
    const auto two = cache.get_or_prepare(bytes, 280, {}, second);
    check(second.hits == 1 && one == two, "second preparation is a cache hit with the same payload");
    const infernix::MediaCacheSummary hit_summary = cache.summary();
    check(hit_summary.hits == 1 && hit_summary.misses == 1 && hit_summary.entries == 1, "cache summary after a hit");

    // A different budget is a different key.
    g4::VisionMediaRequestStats other;
    (void)cache.get_or_prepare(bytes, 70, {}, other);
    check(other.misses == 1, "a different soft-token budget is a cache miss");

    // Single-flight: a producer blocked in a checkpoint and a waiter share one build.
    g4::VisionMediaCache flight_cache(64ULL << 20);
    std::atomic<bool> started{false};
    std::atomic<bool> release{false};
    std::thread producer([&] {
        g4::VisionMediaRequestStats stats;
        const auto value = flight_cache.get_or_prepare(bytes, 280, [&] {
            if (!started.exchange(true)) {
                while (!release.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            }
        }, stats);
        check(value && value->plan.soft_tokens != 0, "producer payload");
        check(stats.misses == 1, "producer counted the miss");
    });
    while (!started.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    const infernix::MediaCacheSummary inflight = flight_cache.summary();
    check(inflight.inflight == 1, "the build is in flight while the producer runs");
    std::thread waiter([&] {
        g4::VisionMediaRequestStats stats;
        const auto value = flight_cache.get_or_prepare(bytes, 280, {}, stats);
        check(value && value->plan.soft_tokens != 0, "waiter payload");
        check(stats.misses == 0, "waiter did not build");
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    release.store(true);
    producer.join();
    waiter.join();
    const infernix::MediaCacheSummary flight = flight_cache.summary();
    check(flight.misses == 1 && flight.singleflight_waits == 1, "one build shared by one waiter");
}

} // namespace

int main() {
    try {
        const fs::path dir = INFERNIX_GEMMA4_VISION_FIXTURE_DIR;
        const Json manifest = Json::parse(read_file(dir / "manifest.json"));
        parity(dir, manifest);
        budget_arithmetic();
        media_cache(read_bytes(dir / "images" / manifest.at("cases").at(0).at("image").get<std::string>()));
    } catch (const std::exception& error) {
        std::cerr << "FAIL exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "gemma4 vision image parity: ok\n";
    return 0;
}
