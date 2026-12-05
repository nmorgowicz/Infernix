#pragma once

#include "core/arena.h"
#include "models/gemma4/execution/draft_forward.h"
#include "models/gemma4/execution/text_forward.h"
#include "models/gemma4/model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix { class ReadOnlyFile; }
namespace infernix::artifact { struct Gemma4ExpertBinding; }
namespace infernix::models::gemma4::host { class Workspace; }

namespace infernix::models::gemma4::execution {

// The block width of a global output projection's input permutation (GGUF imports keep its columns in
// source order): prope_perm moves 64-wide runs of each 512-wide head.
inline constexpr std::int32_t kGlobalOutputPermBlock = 64;

// That permutation for every query head: source block j of the stored columns reads block result[j] of the
// attention output (written in the converter's prope order). Refused unless prope_perm moves whole blocks.
[[nodiscard]] std::vector<std::int32_t> global_output_input_perm(const TextConfig& config);

// Native operand geometry and policies for allocation-complete planning. Views may refer to a
// geometry-only Model and must not be executed then. Constructing this allocates host metadata only.
struct ParameterGeometry {
    Gemma4Embedding embedding;
    std::vector<Gemma4LayerWeights> layers;
    const void* final_norm = nullptr;
    Weight output_head;
    // The MTP assistant, present when the load selected it (LoadOptions::mtp()).
    std::optional<Gemma4DraftWeights> draft;
    std::size_t derived_device_bytes = 0;
};

class Parameters {
public:
    ~Parameters();

public:
    Parameters(const Model& model, cudaStream_t stream);
    Parameters(const Parameters&) = delete;
    Parameters& operator=(const Parameters&) = delete;

    // No upload, device allocation or device read. Uses the same grouping/policies as execution.
    [[nodiscard]] static ParameterGeometry geometry(const Model& model);
    [[nodiscard]] std::size_t derived_device_bytes() const noexcept { return derived_device_bytes_; }

    // One routed layer's dynamic-offload view: the full verified bank's read-only record base, the
    // per-expert host bindings [experts] and the one reusable CPU workspace. Empty unless
    // --gemma4-offload-frames is active.
    struct MoeOffloadLayer {
        const std::uint8_t* bank = nullptr;
        const artifact::Gemma4ExpertBinding* bindings = nullptr;
        host::Workspace* workspace = nullptr;
        std::uint32_t experts = 0;
    };

    const Model& model;
    Gemma4Embedding embedding;
    std::vector<Gemma4LayerWeights> layers;
    const void* final_norm = nullptr;
    Weight output_head;
    std::optional<Gemma4DraftWeights> draft;
    // Dynamic 26B expert-frame tier: one view per routed text layer, in layer order. Empty on every
    // other route. The Program builds the shared ExpertResidency over these bank bases.
    std::vector<MoeOffloadLayer> moe_offload;
    // One record stride per routed layer, in layer order: a per-layer format mix changes the pitch.
    std::vector<std::uint64_t> moe_offload_record_strides;

private:
    struct MoeHostStorage;
    // Backing precedes its borrowers so prepared scales/host arrays outlive every native descriptor.
    std::vector<std::unique_ptr<MoeHostStorage>> moe_host_;
    std::vector<DeviceBuffer> moe_device_banks_;
    std::vector<std::unique_ptr<ReadOnlyFile>> moe_mapped_files_;
    std::vector<DeviceBuffer> row_scales_;
    DeviceBuffer output_perm_;
    std::size_t derived_device_bytes_ = 0;

    void setup_moe_host_experts(const Model& source, cudaStream_t stream);
    void setup_moe_offload(const Model& source, cudaStream_t stream);
};

} // namespace infernix::models::gemma4::execution
