#pragma once

// The Gemma 4 vision tower streamed from pinned system RAM (docs/plans/20261209-gemma4-vision-design.md
// §5; --vision-offload on|auto). Upstream's Qwen4 mechanism (models/qwen3_5/execution/
// vision_weight_stream.h) at the tower's scale: one pinned host block holding the whole tower's
// bytes, device staging with a prelude region (patch projection, position table, standardize pair),
// two encoder-layer slots refilled one layer ahead of compute, and a merger region (the embedding
// projection). All ordering is device-side (events on the transfer stream); the host never blocks
// between layers. Every upload is a byte copy, so an offloaded encode is bit-identical to the
// resident one.
//
// Per encoder layer the encode calls arrive(layer) at the top (compute gates on the slot upload)
// and retire(layer) after the layer's last use (the slot refills with layer + 2, or the merger
// queues after the last layer). The resident VisionParameters must outlive this object: it is the
// source of the extents and the device bytes.

#include "core/device.h"
#include "models/gemma4/execution/vision_weights.h"

#include <cstddef>
#include <cuda_runtime.h>
#include <vector>

namespace infernix::models::gemma4::execution {

class VisionOffloadedTower {
public:
    // Copies the resident tower's bytes into pinned host RAM and allocates the staging window.
    VisionOffloadedTower(DeviceContext& device, const VisionParameters& resident);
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

    // The tower's stored bytes (the pinned block's size): the fit check's operand.
    [[nodiscard]] std::size_t tower_bytes() const noexcept { return tower_bytes_; }

private:
    // One staged extent: its device source and its pinned copy (the staging offset resolves at
    // upload time: prelude and merger at their regions, layers at slot[phase % 2]).
    struct Staged {
        const std::byte* source = nullptr;
        std::size_t bytes       = 0;
        std::byte* host         = nullptr;
        const char* name        = "";
    };

    std::byte* pin(Staged& staged) noexcept;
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
    std::byte* host_block_   = nullptr;
    std::size_t staged_offset_ = 0;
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

// The Gemma `--vision-offload auto` resolution (the launcher's 24/16 GB vision tiers emit auto,
// vision/v6-launcher 23cabf10d): offload when the tower's stored bytes do not fit the device's
// free memory after the text load (the encode workspace and KV still claim their share on top, so
// this is the generous bound).
[[nodiscard]] bool vision_tower_needs_offload(const VisionParameters& resident, DeviceContext& device);

} // namespace infernix::models::gemma4::execution
