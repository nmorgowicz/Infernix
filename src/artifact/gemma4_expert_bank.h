#pragma once

// Structural reader of one gemma4_expert_rs_k64_v1 bank. The layout's byte arithmetic is
// core/weight_view.h's Gemma4ExpertBankGeometry; this verifier decodes every stored scale word,
// proves the canonical padding contract and counts what it checked. It reads bytes only: no
// activation, router, combine or kernel path exists for this layout yet.

#include "core/weight_view.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::artifact {

struct Gemma4ExpertBankReceipt {
    std::uint64_t experts        = 0;
    std::uint64_t matrices       = 0;
    std::uint64_t padding_groups = 0;
    std::uint64_t padding_bytes  = 0;
    std::uint64_t record_bytes   = 0;
    std::uint64_t record_stride  = 0;
    std::uint64_t layer_bytes    = 0;
};

// Verify a packed bank: exact length, per-record plane offsets, finite nonnegative scales, a zero
// scale hiding no nonzero code, zero scale and code bytes in every padding group, zero
// inter-plane alignment bytes and a zero record tail. Throws std::invalid_argument naming the
// expert, matrix and rule on the first failure.
[[nodiscard]] Gemma4ExpertBankReceipt verify_gemma4_expert_bank(
    const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bytes);

} // namespace infernix::artifact
