#include "artifact/gemma4_moe_binding.h"

#include "artifact/formats.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::artifact {
namespace {

// ---- SHA-256 (FIPS 180-4) -------------------------------------------------------------------
// The artifact does not carry digests, so the binder compares each object with the Python packer's
// recorded SHA-256. This is a small local implementation; the launcher's download hasher is a
// separate surface and is not linked into the artifact library.
class Sha256 {
public:
    void update(std::span<const std::byte> data) {
        total_ += data.size();
        while (!data.empty()) {
            const std::size_t take = std::min<std::size_t>(data.size(), 64 - fill_);
            std::memcpy(block_.data() + fill_, data.data(), take);
            fill_ += take;
            data = data.subspan(take);
            if (fill_ == 64) {
                compress();
                fill_ = 0;
            }
        }
    }

    [[nodiscard]] std::array<std::uint8_t, 32> finish() {
        const std::uint64_t bits = total_ * 8;
        const std::byte one{0x80};
        update(std::span<const std::byte>(&one, 1));
        const std::byte zero{0};
        while (fill_ != 56) { update(std::span<const std::byte>(&zero, 1)); }
        std::array<std::byte, 8> length{};
        for (int i = 0; i < 8; ++i) {
            length[static_cast<std::size_t>(i)] =
                std::byte{static_cast<std::uint8_t>(bits >> (56 - 8 * i))};
        }
        update(length);
        std::array<std::uint8_t, 32> digest{};
        for (std::size_t i = 0; i < 8; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                digest[4 * i + j] = static_cast<std::uint8_t>(state_[i] >> (24 - 8 * j));
            }
        }
        return digest;
    }

private:
    static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void compress() {
        static constexpr std::array<std::uint32_t, 64> k{
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block_[4 * i]) << 24) |
                   (static_cast<std::uint32_t>(block_[4 * i + 1]) << 16) |
                   (static_cast<std::uint32_t>(block_[4 * i + 2]) << 8) |
                   static_cast<std::uint32_t>(block_[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]                   = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + mj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                           0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::byte, 64> block_{};
    std::size_t fill_    = 0;
    std::uint64_t total_ = 0;
};

[[nodiscard]] std::string sha256_hex(std::span<const std::byte> data) {
    Sha256 hasher;
    hasher.update(data);
    const auto digest = hasher.finish();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (const std::uint8_t byte : digest) {
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0F]);
    }
    return out;
}

[[noreturn]] void refuse(const Gemma4ObjectContract& object, const std::string& detail) {
    throw ArtifactError("gemma4 MoE object '" + object.object + "': " + detail);
}

void require_digest(const Gemma4ObjectContract& object, std::span<const std::byte> bytes) {
    if (object.sha256.empty()) { return; }
    bool hex = object.sha256.size() == 64;
    for (const char c : object.sha256) {
        hex = hex && ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    }
    if (!hex) {
        refuse(object, "expected a lowercase 64-hex SHA-256, got '" + object.sha256 + "'");
    }
    const std::string actual = sha256_hex(bytes);
    if (actual != object.sha256) {
        refuse(object, "SHA-256 is " + actual + ", the contract records " + object.sha256);
    }
}

[[nodiscard]] std::vector<std::uint64_t> as_vector(std::span<const std::uint64_t> shape) {
    return {shape.begin(), shape.end()};
}

// Reader::geometry validates an encoded object lazily and may throw std::invalid_argument from the
// layout arithmetic; the binder's refusal contract is ArtifactError for every failure.
[[nodiscard]] const WeightGeometry& require_geometry(const Reader& reader, ObjectHandle handle,
                                                     const Gemma4ObjectContract& object) {
    try {
        return reader.geometry(handle);
    } catch (const std::invalid_argument& error) {
        refuse(object, error.what());
    }
}

// Exact BF16 words of one direct tensor; refuses a non-BF16/non-contiguous layout, any shape
// disagreement with the contract or the role's geometry, a non-finite word, and a bad digest.
[[nodiscard]] std::vector<std::uint16_t> read_bf16_tensor(
    const Reader& reader, const Gemma4TensorContract& contract,
    std::span<const std::uint64_t> expected_shape, const char* role) {
    if (contract.shape != as_vector(expected_shape)) {
        refuse(contract.object, std::string(role) + " contract shape differs from the role shape");
    }
    const auto handle    = reader.find(contract.object.object);
    const auto& geometry = require_geometry(reader, handle, contract.object);
    if (geometry.layout != QuantLayout::Contiguous) {
        refuse(contract.object, std::string(role) + " is not a contiguous tensor");
    }
    if (geometry.format != QType::BF16) {
        refuse(contract.object, std::string(role) + " is " +
                                    std::string(format_name(geometry.format)) + ", expected bf16");
    }
    if (geometry.shape != as_vector(expected_shape)) {
        refuse(contract.object, std::string(role) + " artifact shape differs from the contract");
    }
    if (geometry.bytes % 2 != 0) {
        refuse(contract.object, std::string(role) + " has an odd byte count");
    }
    std::uint64_t expected_bytes = 2;
    for (const auto dim : expected_shape) {
        if (dim != 0 && expected_bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            refuse(contract.object, std::string(role) + " shape overflows its byte count");
        }
        expected_bytes *= dim;
    }
    if (geometry.bytes != expected_bytes) {
        refuse(contract.object, std::string(role) + " has " + std::to_string(geometry.bytes) +
                                    " bytes, expected " + std::to_string(expected_bytes));
    }
    std::vector<std::uint16_t> words(static_cast<std::size_t>(geometry.bytes / 2));
    const auto& object = reader.directory().tensor(handle);
    reader.read_into(object.offset, std::as_writable_bytes(std::span<std::uint16_t>(words)));
    require_digest(contract.object, std::as_bytes(std::span<const std::uint16_t>(words)));
    for (const std::uint16_t word : words) {
        if ((word & 0x7F80U) == 0x7F80U) {
            refuse(contract.object, std::string(role) + " holds a non-finite BF16 word");
        }
    }
    return words;
}

} // namespace

Gemma4ExpertBankGeometry gemma4_bank_contract_geometry(const Gemma4ExpertBankContract& contract) {
    const std::array<std::uint64_t, 3> shape{contract.experts, contract.hidden,
                                             contract.intermediate};
    Gemma4ExpertBankGeometry geometry;
    try {
        geometry = gemma4_expert_bank_geometry(contract.format, contract.down_format, shape);
    } catch (const std::invalid_argument& error) {
        refuse(contract.object, error.what());
    }
    const auto equal = [&](std::uint64_t actual, std::uint64_t expected, const char* field) {
        if (actual != expected) {
            refuse(contract.object, std::string(field) + " is " + std::to_string(expected) +
                                        ", the registered geometry derives " +
                                        std::to_string(actual));
        }
    };
    equal(geometry.experts, contract.experts, "experts");
    equal(geometry.hidden, contract.hidden, "hidden");
    equal(geometry.intermediate, contract.intermediate, "intermediate");
    equal(geometry.group_size, contract.group_size, "group_size");
    equal(geometry.bits, contract.bits, "bits");
    equal(geometry.down_group_size, contract.down_group_size, "down_group_size");
    equal(geometry.down_bits, contract.down_bits, "down_bits");
    equal(geometry.record_bytes, contract.record_bytes, "record_bytes");
    equal(geometry.record_stride, contract.record_stride, "record_stride");
    equal(geometry.payload_bytes(), contract.layer_bytes, "layer_bytes");
    equal(0, contract.gate_offset, "gate_offset");
    equal(geometry.gate.payload_bytes, contract.up_offset, "up_offset");
    equal(geometry.down_offset(), contract.down_offset, "down_offset");
    equal(geometry.down.k, contract.down_k, "down_k");
    equal(geometry.down.padded_columns, contract.down_k_pad, "down_k_pad");
    const std::uint64_t logical_groups = geometry.down.k / geometry.down_group_size;
    equal(logical_groups, contract.down_logical_groups, "down_logical_groups");
    equal(geometry.down.groups_per_row - logical_groups, contract.down_padding_groups,
          "down_padding_groups");
    return geometry;
}

Gemma4ExpertBankReceipt validate_gemma4_expert_bank_payload(
    const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bytes,
    const Gemma4ExpertBankContract& contract) {
    if (bytes.size() != geometry.payload_bytes()) {
        refuse(contract.object, "has " + std::to_string(bytes.size()) + " bytes, expected " +
                                    std::to_string(geometry.payload_bytes()) +
                                    " (truncated or overlong bank)");
    }
    if (bytes.size() != contract.layer_bytes) {
        refuse(contract.object, "has " + std::to_string(bytes.size()) +
                                    " bytes, the contract declares " +
                                    std::to_string(contract.layer_bytes));
    }
    require_digest(contract.object, bytes);
    Gemma4ExpertBankReceipt receipt;
    try {
        receipt = verify_gemma4_expert_bank(geometry, bytes);
    } catch (const std::invalid_argument& error) {
        throw ArtifactError("gemma4 MoE object '" + contract.object.object + "': " + error.what());
    }
    if (receipt.padding_groups != contract.padding_groups) {
        refuse(contract.object, "padding_groups is " + std::to_string(receipt.padding_groups) +
                                    ", the contract records " +
                                    std::to_string(contract.padding_groups));
    }
    if (receipt.padding_bytes != contract.padding_bytes) {
        refuse(contract.object, "padding_bytes is " + std::to_string(receipt.padding_bytes) +
                                    ", the contract records " +
                                    std::to_string(contract.padding_bytes));
    }
    return receipt;
}

void require_gemma4_expert_plane_path(ExpertPlanePath path,
                                      const Gemma4ExpertBankGeometry& geometry) {
    if (geometry.hidden > std::numeric_limits<std::uint32_t>::max() ||
        geometry.intermediate > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError("gemma4 expert bank dimensions exceed the plane path's 32-bit widths");
    }
    try {
        require_expert_plane_admission(path, static_cast<std::uint32_t>(geometry.hidden),
                                       static_cast<std::uint32_t>(geometry.intermediate));
    } catch (const std::invalid_argument& error) {
        throw ArtifactError("gemma4 expert bank plane path: " + std::string(error.what()));
    }
}

Gemma4MoeLayerBinding::Gemma4MoeLayerBinding(const Reader& reader,
                                             const Gemma4MoeLayerContract& contract,
                                             ExpertPlanePath path)
    : geometry_(gemma4_bank_contract_geometry(contract.bank)) {
    // Admission is decided from the contract geometry before any object is read: an A4 residual
    // request for I=704 is refused even if the artifact is otherwise well formed.
    require_gemma4_expert_plane_path(path, geometry_);

    const auto handle   = reader.find(contract.bank.object.object);
    const auto& stored  = require_geometry(reader, handle, contract.bank.object);
    if (stored.layout != QuantLayout::Gemma4ExpertRsK64) {
        refuse(contract.bank.object, "layout is " + std::string(layout_name(stored.layout)) +
                                        ", expected gemma4_expert_rs_k64_v1");
    }
    if (stored.format != geometry_.format) {
        refuse(contract.bank.object, "format is " +
                                        std::string(format_name(stored.format)) +
                                        ", the contract derives " +
                                        std::string(format_name(geometry_.format)));
    }
    if (stored.down_format != geometry_.down_format) {
        refuse(contract.bank.object, "down_format is " +
                                        std::string(format_name(stored.down_format)) +
                                        ", the contract derives " +
                                        std::string(format_name(geometry_.down_format)));
    }
    if (stored.shape != std::vector<std::uint64_t>{geometry_.experts, geometry_.hidden,
                                                   geometry_.intermediate}) {
        refuse(contract.bank.object, "artifact shape differs from the contract geometry");
    }
    if (stored.bytes != geometry_.payload_bytes()) {
        refuse(contract.bank.object, "artifact object has " + std::to_string(stored.bytes) +
                                        " bytes, the contract geometry needs " +
                                        std::to_string(geometry_.payload_bytes()));
    }
    if (stored.record_bytes != geometry_.record_bytes ||
        stored.record_stride != geometry_.record_stride ||
        stored.group_size != geometry_.group_size) {
        refuse(contract.bank.object,
               "artifact record/group arithmetic differs from the contract geometry");
    }
    bank_    = reader.read_object(handle);
    receipt_ = validate_gemma4_expert_bank_payload(geometry_, bank_, contract.bank);

    router_projection_ = read_bf16_tensor(
        reader, contract.router_projection,
        std::array<std::uint64_t, 2>{geometry_.experts, geometry_.hidden}, "router_projection");
    router_scale_ = read_bf16_tensor(reader, contract.router_scale,
                                     std::array<std::uint64_t, 1>{geometry_.hidden}, "router_scale");
    per_expert_scale_ = read_bf16_tensor(
        reader, contract.per_expert_scale, std::array<std::uint64_t, 1>{geometry_.experts},
        "per_expert_scale");
    pre_feedforward_norm_2_ = read_bf16_tensor(
        reader, contract.pre_feedforward_norm_2, std::array<std::uint64_t, 1>{geometry_.hidden},
        "pre_feedforward_norm_2");
    post_feedforward_norm_1_ = read_bf16_tensor(
        reader, contract.post_feedforward_norm_1, std::array<std::uint64_t, 1>{geometry_.hidden},
        "post_feedforward_norm_1");
    post_feedforward_norm_2_ = read_bf16_tensor(
        reader, contract.post_feedforward_norm_2, std::array<std::uint64_t, 1>{geometry_.hidden},
        "post_feedforward_norm_2");
}

Gemma4ExpertBinding gemma4_expert_planes(const Gemma4ExpertBankGeometry& geometry,
                                         std::span<const std::byte> bank, std::uint64_t expert) {
    if (expert >= geometry.experts) {
        throw ArtifactError("gemma4 expert " + std::to_string(expert) + " is outside [0, " +
                            std::to_string(geometry.experts) + ")");
    }
    if (bank.size() != geometry.payload_bytes()) {
        throw ArtifactError("gemma4 expert bank has " + std::to_string(bank.size()) +
                            " bytes, the geometry needs " +
                            std::to_string(geometry.payload_bytes()));
    }
    const std::byte* record = bank.data() + geometry.record_offset(expert);
    const auto bind = [&](const RowSplitMatrixPlan& plan, std::uint64_t offset,
                          std::uint64_t group_size, std::uint64_t bits) {
        Gemma4MatrixBinding out;
        out.plan        = plan;
        const std::byte* base = record + offset;
        out.payload     = std::span<const std::byte>(base, plan.payload_bytes);
        out.codes       = base;
        out.high        = plan.high_bytes != 0 ? base + plan.high_offset : nullptr;
        out.scales      = base + plan.scale_offset;
        out.group_size  = group_size;
        out.bits        = static_cast<unsigned>(bits);
        return out;
    };
    Gemma4ExpertBinding out;
    out.expert = expert;
    out.gate   = bind(geometry.gate, 0, geometry.group_size, geometry.bits);
    out.up     = bind(geometry.up, geometry.gate.payload_bytes, geometry.group_size, geometry.bits);
    out.down   = bind(geometry.down, geometry.down_offset(), geometry.down_group_size,
                      geometry.down_bits);
    return out;
}

Gemma4ExpertBinding Gemma4MoeLayerBinding::expert(std::uint64_t index) const {
    return gemma4_expert_planes(geometry_, bank_, index);
}

} // namespace infernix::artifact
