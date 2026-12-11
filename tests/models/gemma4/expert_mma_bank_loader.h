#pragma once

// Host-only bank access for the DecodeExpertMMA dev fixture (test_expert_mma_candidate.cu). Kept in a
// separate C++ translation unit so the CUDA fixture does not parse the artifact reader's JSON headers.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace expert_mma_fixture {

struct MatrixPlan {
    std::uint64_t n = 0, k = 0, padded_columns = 0, groups_per_row = 0;
    std::uint64_t base_row_bytes = 0, high_row_bytes = 0, scale_row_bytes = 0;
    std::uint64_t high_offset = 0, scale_offset = 0, payload_bytes = 0;
    std::uint64_t base_bytes_per_group = 0, high_bytes_per_group = 0;
};

struct BankPlan {
    std::uint64_t experts = 0, hidden = 0, intermediate = 0, record_stride = 0;
    std::uint64_t group_size = 0, bits = 0, down_group_size = 0, down_bits = 0, down_offset = 0;
    MatrixPlan gate, up, down;
};

// "q4_g64" or "q5_g64" synthetic geometry at hidden 2816 / intermediate 704 with `experts` records.
[[nodiscard]] BankPlan plan_for(const std::string& format, std::uint64_t experts);

// One layer's real expert bank object (`object_id`, e.g. "weight/000295") read from a .ninfer
// artifact: the plan comes from the artifact's own registered geometry; `bytes` is the packed bank.
[[nodiscard]] BankPlan load_layer_bank(const std::string& artifact_path, const std::string& object_id,
                                       std::vector<std::byte>& bytes);

} // namespace expert_mma_fixture
