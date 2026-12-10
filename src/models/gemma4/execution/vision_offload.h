#pragma once

// The Gemma 4 vision tower streamed from pinned system RAM (docs/plans/20261209-gemma4-vision-design.md
// §5; --vision-offload on|auto). Upstream's Qwen4 mechanism (models/qwen3_5/execution/
// vision_weight_stream.h) at the tower's scale: the tower's bytes live ONLY in the Model's pinned host block (the
// load binds them HostPinned, models/gemma4/load.cpp bind_vision: no device copy is ever made), with device staging
// holding a prelude region (patch projection, position table, standardize pair), two encoder-layer slots refilled
// one layer ahead of compute, and a merger region (the embedding projection). All ordering is device-side (events on
// the transfer stream); the host never blocks between layers. Every upload is a byte copy, so an offloaded encode is
// bit-identical to the resident one.
//
// Per encoder layer the encode calls arrive(layer) at the top (compute gates on the slot upload)
// and retire(layer) after the layer's last use (the slot refills with layer + 2, or the merger
// queues after the last layer). The pinned block (the Model) and the VisionParameters (whose pointers address the
// block's mapped device alias) must outlive this object.

#include "core/device.h"
#include "models/gemma4/execution/vision_weights.h"

#include <cstddef>
#include <cuda_runtime.h>
#include <span>
#include <vector>

namespace infernix::models::gemma4::execution {

class VisionOffloadedTower {
public:
    // Resolves every extent of `resident` (parameters over the Model's pinned block) to its host address inside
    // `pinned` and allocates the staging window.
    VisionOffloadedTower(DeviceContext& device, const VisionParameters& resident, std::span<const std::byte> pinned);
    // Synchronizes the transfer stream (failure paths) before releasing events and memory.
    ~VisionOffloadedTower();

    VisionOffloadedTower(const VisionOffloadedTower&)            = delete;
    VisionOffloadedTower& operator=(const VisionOffloadedTower&) = delete;

    // The staged parameters: every tensor and Weight points into the staging window at the slot
    // that will hold it. Valid for the object's lifetime.
    [[nodiscard]] const VisionParameters& window_parameters() const noexcept { return window_; }

    // Starts one encode: fences everything already submitted on `compute`, then uploads the prelude
    // and layers 0 and 1 on the transfer stream.
    void begin(cudaStream_t compute);
    // At the top of the encoder loop for `layer`: gates compute on the slot upload.
    void arrive(std::size_t layer, cudaStream_t compute);
    // After the layer's last use: refills the slot with layer + 2, one layer ahead of compute; the
    // last layer queues the merger upload.
    void retire(std::size_t layer, cudaStream_t compute);
    // After the loop: `compute` waits for the merger upload.
    void finish(cudaStream_t compute);

    // The tower's stored bytes (the pinned bytes the tower stages): reporting only.
    [[nodiscard]] std::size_t tower_bytes() const noexcept { return tower_bytes_; }
    // The staging window's device bytes (allocated in the constructor).
    [[nodiscard]] std::size_t staging_bytes() const noexcept { return staging_bytes_; }

private:
    // One staged extent: its pinned host source (inside the Model's pinned block) and its byte count; the staging
    // offset resolves at upload time: prelude and merger at their regions, layers at slot[phase % 2].
    struct Staged {
        const std::byte* host = nullptr;
        std::size_t bytes     = 0;
        const char* name      = "";
    };

    // Resolves a pointer of `resident` (the pinned block's mapped device alias) to its host address in `pinned`.
    static const std::byte* host_of(const void* aliased, std::size_t bytes, const std::byte* mapped,
                                    std::span<const std::byte> pinned, const char* name);
    void upload(const Staged& staged, std::byte* stage, cudaStream_t transfer);
    void wait(cudaEvent_t event, cudaStream_t stream);
    void record(cudaEvent_t event, cudaStream_t stream);
    void queue_merger(cudaStream_t transfer);

    DeviceContext& device_;
    const VisionParameters& resident_;
    VisionParameters window_;

    std::vector<Staged> prelude_;              // patch projection, position table, std pair
    std::vector<Staged> merger_;               // embedding projection
    std::vector<std::vector<Staged>> layers_;  // per encoder layer, in VisionParameters order
    std::size_t tower_bytes_   = 0;

    std::byte* staging_        = nullptr;  // device window: prelude | merger | slot0 | slot1
    std::size_t staging_bytes_ = 0;
    std::byte* prelude_stage_  = nullptr;
    std::byte* merger_stage_   = nullptr;
    std::byte* slot_[2]        = {nullptr, nullptr};

    cudaEvent_t uploaded_[2]  = {nullptr, nullptr};
    cudaEvent_t consumed_[2]  = {nullptr, nullptr};
    cudaEvent_t fence_        = nullptr;
    cudaEvent_t merger_ready_ = nullptr;
    bool merger_queued_       = false;
};

// The staging window's device bytes for `extents` (prelude | merger | two layer slots of the largest layer): what the
// constructor allocates, priced from geometry alone so the planner charges it before any load.
[[nodiscard]] std::size_t vision_staging_bytes(const VisionStageExtents& extents);

} // namespace infernix::models::gemma4::execution
