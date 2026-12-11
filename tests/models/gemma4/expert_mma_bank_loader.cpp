#include "models/gemma4/expert_mma_bank_loader.h"

#include "artifact/reader.h"
#include "core/weight_view.h"

#include <array>
#include <filesystem>
#include <stdexcept>

namespace expert_mma_fixture {
namespace {

using namespace infernix;

MatrixPlan convert(const RowSplitMatrixPlan& plan, std::uint64_t group_size) {
    MatrixPlan out;
    out.n                    = plan.n;
    out.k                    = plan.k;
    out.padded_columns       = plan.padded_columns;
    out.groups_per_row       = plan.groups_per_row;
    out.base_row_bytes       = plan.base_row_bytes;
    out.high_row_bytes       = plan.high_row_bytes;
    out.scale_row_bytes      = plan.scale_row_bytes;
    out.high_offset          = plan.high_offset;
    out.scale_offset         = plan.scale_offset;
    out.payload_bytes        = plan.payload_bytes;
    out.base_bytes_per_group = plan.base_bytes_per_group;
    out.high_bytes_per_group = plan.high_bytes_per_group;
    (void)group_size;
    return out;
}

BankPlan convert(const Gemma4ExpertBankGeometry& geometry) {
    BankPlan plan;
    plan.experts         = geometry.experts;
    plan.hidden          = geometry.hidden;
    plan.intermediate    = geometry.intermediate;
    plan.record_stride   = geometry.record_stride;
    plan.group_size      = geometry.group_size;
    plan.bits            = geometry.bits;
    plan.down_group_size = geometry.down_group_size;
    plan.down_bits       = geometry.down_bits;
    plan.down_offset     = geometry.down_offset();
    plan.gate            = convert(geometry.gate, geometry.group_size);
    plan.up              = convert(geometry.up, geometry.group_size);
    plan.down            = convert(geometry.down, geometry.down_group_size);
    return plan;
}

} // namespace

BankPlan plan_for(const std::string& format, std::uint64_t experts) {
    QType type;
    if (format == "q4_g64") { type = QType::Q4_G64_FP16; }
    else if (format == "q5_g64") { type = QType::Q5_G64_FP16; }
    else { throw std::invalid_argument("unknown synthetic bank format " + format); }
    const std::array<std::uint64_t, 3> shape{experts, 2816, 704};
    return convert(gemma4_expert_bank_geometry(type, shape));
}

BankPlan load_layer_bank(const std::string& artifact_path, const std::string& object_id,
                         std::vector<std::byte>& bytes) {
    artifact::Reader reader{std::filesystem::path(artifact_path)};
    const auto handle    = reader.find(object_id);
    const auto& geometry = reader.geometry(handle);
    const auto bank =
        gemma4_expert_bank_geometry(geometry.format, geometry.down_format, geometry.shape);
    bytes = reader.read_object(handle);
    if (bytes.size() != bank.payload_bytes()) {
        throw std::runtime_error("bank object size differs from its registered geometry");
    }
    return convert(bank);
}

} // namespace expert_mma_fixture
