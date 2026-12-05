#include "artifact/gemma4_expert_bank.h"

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infernix::artifact {
namespace {

std::uint16_t load_u16(const std::byte* data) {
    std::uint16_t word = 0;
    std::memcpy(&word, data, sizeof(word));
    return word;
}

// IEEE binary16 classification without converting: the FP16 scale plane is stored little-endian.
bool fp16_finite(std::uint16_t word) { return (word & 0x7C00U) != 0x7C00U; }
// +0.0 and -0.0 are both the zero scale (the Python verifier compares values, where -0.0 == 0).
bool fp16_zero(std::uint16_t word) { return (word & 0x7FFFU) == 0; }
bool fp16_negative(std::uint16_t word) { return (word & 0x8000U) != 0 && (word & 0x7FFFU) != 0; }

bool any_nonzero(const std::byte* data, std::uint64_t bytes) {
    for (std::uint64_t i = 0; i < bytes; ++i) {
        if (data[i] != std::byte{0}) { return true; }
    }
    return false;
}

// A group's stored code bytes: the base plane's group plus, for Q5, its high-bit group. Any nonzero
// byte means some code in the group is nonzero.
bool group_has_code(const RowSplitMatrixPlan& plan, const std::byte* matrix, std::uint64_t row,
                    std::uint64_t group) {
    const std::byte* base =
        matrix + row * plan.base_row_bytes + group * plan.base_bytes_per_group;
    if (any_nonzero(base, plan.base_bytes_per_group)) { return true; }
    if (plan.high_bytes_per_group != 0) {
        const std::byte* high = matrix + plan.high_offset + row * plan.high_row_bytes +
                                group * plan.high_bytes_per_group;
        if (any_nonzero(high, plan.high_bytes_per_group)) { return true; }
    }
    return false;
}

[[noreturn]] void fail(std::uint64_t expert, const char* matrix, const std::string& detail) {
    throw std::invalid_argument("gemma4 expert bank expert " + std::to_string(expert) + " " + matrix +
                                ": " + detail);
}

} // namespace

Gemma4ExpertBankReceipt verify_gemma4_expert_bank(const Gemma4ExpertBankGeometry& geometry,
                                                  std::span<const std::byte> bytes) {
    if (geometry.down_offset() + geometry.down.payload_bytes > geometry.record_bytes ||
        geometry.record_bytes > geometry.record_stride) {
        throw std::invalid_argument("gemma4 expert bank geometry has inconsistent record offsets");
    }
    const std::uint64_t layer_bytes = geometry.payload_bytes();
    if (bytes.size() != layer_bytes) {
        throw std::invalid_argument("gemma4 expert bank has " + std::to_string(bytes.size()) +
                                    " bytes, expected " + std::to_string(layer_bytes));
    }
    if (geometry.group_size == 0 || (geometry.bits != 4 && geometry.bits != 5) ||
        geometry.down_group_size == 0 || (geometry.down_bits != 4 && geometry.down_bits != 5)) {
        throw std::invalid_argument("gemma4 expert bank geometry has an unsupported group or word size");
    }

    struct MatrixView {
        const char* name;
        std::uint64_t offset;
        const RowSplitMatrixPlan* plan;
        std::uint64_t group_size;
        std::uint64_t bits;
    };
    const std::array<MatrixView, 3> matrices{{
        {"gate", 0, &geometry.gate, geometry.group_size, geometry.bits},
        {"up", geometry.gate.payload_bytes, &geometry.up, geometry.group_size, geometry.bits},
        {"down", geometry.down_offset(), &geometry.down, geometry.down_group_size, geometry.down_bits},
    }};

    Gemma4ExpertBankReceipt receipt;
    receipt.experts       = geometry.experts;
    receipt.record_bytes  = geometry.record_bytes;
    receipt.record_stride = geometry.record_stride;
    receipt.layer_bytes   = layer_bytes;

    for (std::uint64_t expert = 0; expert < geometry.experts; ++expert) {
        const std::byte* record = bytes.data() + geometry.record_offset(expert);
        for (const MatrixView& view : matrices) {
            const RowSplitMatrixPlan& plan = *view.plan;
            if (plan.payload_bytes > geometry.record_bytes ||
                view.offset + plan.payload_bytes > geometry.record_bytes) {
                fail(expert, view.name, "matrix payload exceeds the record");
            }
            if (plan.k % view.group_size != 0) {
                fail(expert, view.name, "logical K is not a whole number of groups");
            }
            const std::uint64_t logical_groups = plan.k / view.group_size;
            if (logical_groups > plan.groups_per_row) {
                fail(expert, view.name, "logical groups exceed the physical group plane");
            }
            const std::byte* matrix = record + view.offset;
            // Plane alignment padding is zero in a canonical encoding.
            if (any_nonzero(matrix + plan.base_bytes, plan.high_offset - plan.base_bytes) ||
                any_nonzero(matrix + plan.high_offset + plan.high_bytes,
                            plan.scale_offset - (plan.high_offset + plan.high_bytes))) {
                fail(expert, view.name, "plane alignment padding is not zero");
            }
            for (std::uint64_t row = 0; row < plan.n; ++row) {
                for (std::uint64_t group = 0; group < plan.groups_per_row; ++group) {
                    const std::uint16_t word =
                        load_u16(matrix + plan.scale_offset + row * plan.scale_row_bytes + group * 2);
                    if (!fp16_finite(word)) {
                        fail(expert, view.name, "a stored scale is not finite");
                    }
                    if (fp16_negative(word)) {
                        fail(expert, view.name, "a stored scale is negative");
                    }
                    const bool has_code = group_has_code(plan, matrix, row, group);
                    if (group < logical_groups) {
                        if (fp16_zero(word) && has_code) {
                            fail(expert, view.name, "a zero scale group hides a nonzero code");
                        }
                        continue;
                    }
                    if (!fp16_zero(word) || has_code) {
                        fail(expert, view.name, "padding groups must be zero scale and zero code");
                    }
                    ++receipt.padding_groups;
                    receipt.padding_bytes += view.group_size * view.bits / 8 + 2;
                }
            }
            ++receipt.matrices;
        }
        const std::uint64_t tail_begin = geometry.down_offset() + geometry.down.payload_bytes;
        if (any_nonzero(record + tail_begin, geometry.record_stride - tail_begin)) {
            fail(expert, "record", "record tail is not zero");
        }
    }
    return receipt;
}

} // namespace infernix::artifact
