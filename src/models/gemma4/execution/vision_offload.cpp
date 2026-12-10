#include "models/gemma4/execution/vision_offload.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace infernix::models::gemma4::execution {
namespace {

constexpr std::size_t kAlign = 256;

std::size_t align_up(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("vision offload: ") + what + ": " + cudaGetErrorString(status));
    }
}

cudaStream_t transfer_of(const DeviceContext& device, cudaStream_t fallback) {
    return device.transfer_stream != nullptr ? device.transfer_stream : fallback;
}

// Rebases one Weight's device pointers into the staging window: every non-null pointer must lie in
// the staged extent [storage, storage + bytes), so a single delta moves the whole record.
Weight rebased(const Weight& weight, ptrdiff_t delta, const std::byte* storage, std::size_t bytes) {
    const auto in_extent = [&](const void* p) {
        const auto* q = static_cast<const std::byte*>(p);
        return q == nullptr || (q >= storage && q < storage + bytes);
    };
    if (!(in_extent(weight.payload) && in_extent(weight.qdata) && in_extent(weight.qhigh) &&
          in_extent(weight.scales) && in_extent(weight.escapes) && in_extent(weight.row_scales))) {
        throw std::invalid_argument("vision offload: a weight record spans more than its staged extent");
    }
    Weight out = weight;
    const auto move = [&](const void*& p) {
        if (p != nullptr) { p = static_cast<const std::byte*>(p) + delta; }
    };
    move(out.payload);
    move(out.qdata);
    move(out.qhigh);
    move(out.scales);
    move(out.escapes);
    move(out.row_scales);
    return out;
}

// Rebases one prepared projection onto `stage` (its weight record is staged in whole).
VisionLinear rebased_linear(const VisionLinear& linear, std::byte* stage) {
    VisionLinear out;
    out.weight        = rebased(linear.weight, stage - linear.storage, linear.storage, linear.storage_bytes);
    out.policy        = linear.policy;
    out.storage       = stage;
    out.storage_bytes = linear.storage_bytes;
    return out;
}

// Rebases one direct BF16 tensor onto `stage` (its strides are preserved).
Tensor rebased_tensor(const Tensor& tensor, std::byte* stage) {
    Tensor out = tensor;
    out.data   = stage;
    return out;
}

} // namespace

std::byte* VisionOffloadedTower::pin(Staged& staged) noexcept {
    std::byte* host = host_block_ + staged_offset_;
    staged.host     = host;
    staged_offset_ += align_up(staged.bytes);
    return host;
}

void VisionOffloadedTower::upload(const Staged& staged, std::byte* stage, cudaStream_t transfer) {
    check(cudaMemcpyAsync(stage, staged.host, staged.bytes, cudaMemcpyHostToDevice, transfer),
          "pinned upload failed");
}

void VisionOffloadedTower::wait(cudaEvent_t event, cudaStream_t stream) {
    check(cudaStreamWaitEvent(stream, event, 0), "event wait failed");
}

void VisionOffloadedTower::record(cudaEvent_t event, cudaStream_t stream) {
    check(cudaEventRecord(event, stream), "event record failed");
}

void VisionOffloadedTower::queue_merger(cudaStream_t transfer) {
    std::size_t offset = 0;
    for (const Staged& staged : merger_) {
        upload(staged, merger_stage_ + offset, transfer);
        offset += align_up(staged.bytes);
    }
    record(merger_ready_, transfer);
    merger_queued_ = true;
}

VisionOffloadedTower::VisionOffloadedTower(DeviceContext& device, const VisionParameters& resident)
    : device_(device), resident_(resident) {
    // Enumerate the tower in phase order, capture each extent, and size the pinned block.
    std::size_t host_bytes = 0;
    const auto add = [&](std::vector<Staged>& phase, const void* source, std::size_t bytes,
                         const char* name) {
        if (source == nullptr || bytes == 0) {
            throw std::invalid_argument("vision offload: a staged weight has no device bytes");
        }
        phase.push_back(Staged{static_cast<const std::byte*>(source), bytes, nullptr, name});
        host_bytes += align_up(bytes);
    };
    add(prelude_, resident.patch_projection.storage, resident.patch_projection.storage_bytes, "patch_projection");
    add(prelude_, resident.position_table.data, resident.position_table.bytes(), "position_table");
    add(prelude_, resident.std_bias.data, resident.std_bias.bytes(), "std_bias");
    add(prelude_, resident.std_scale.data, resident.std_scale.bytes(), "std_scale");
    add(merger_, resident.embedding_projection.storage, resident.embedding_projection.storage_bytes, "embedding_projection");
    layers_.resize(resident.layers.size());
    for (std::size_t i = 0; i < resident.layers.size(); ++i) {
        const VisionBlockParameters& block = resident.layers[i];
        std::vector<Staged>& phase         = layers_[i];
        add(phase, block.qkv.storage, block.qkv.storage_bytes, "qkv");
        add(phase, block.output.storage, block.output.storage_bytes, "output");
        add(phase, block.gate_up.storage, block.gate_up.storage_bytes, "gate_up");
        add(phase, block.down.storage, block.down.storage_bytes, "down");
        add(phase, block.query_norm.data, block.query_norm.bytes(), "query_norm");
        add(phase, block.key_norm.data, block.key_norm.bytes(), "key_norm");
        add(phase, block.input_norm.data, block.input_norm.bytes(), "input_norm");
        add(phase, block.post_attention_norm.data, block.post_attention_norm.bytes(), "post_attention_norm");
        add(phase, block.pre_feedforward_norm.data, block.pre_feedforward_norm.bytes(), "pre_feedforward_norm");
        add(phase, block.post_feedforward_norm.data, block.post_feedforward_norm.bytes(), "post_feedforward_norm");
    }
    tower_bytes_ = host_bytes;
    // The pinned block: the tower's whole stored size, page-locked for async copies.
    check(cudaHostAlloc(reinterpret_cast<void**>(&host_block_), host_bytes, cudaHostAllocDefault),
          "pinning the tower failed");
    staged_offset_ = 0;
    for (Staged& staged : prelude_) { pin(staged); }
    for (Staged& staged : merger_) { pin(staged); }
    for (std::vector<Staged>& phase : layers_) {
        for (Staged& staged : phase) { pin(staged); }
    }
    // One pass pulls each extent device -> pinned (the device addresses are scattered across the
    // parents' allocations).
    cudaStream_t copy = transfer_of(device_, device_.stream);
    {
        std::size_t offset = 0;
        const auto pull = [&](const Staged& staged) {
            cudaPointerAttributes attributes{};
            const cudaError_t queried = cudaPointerGetAttributes(&attributes, staged.source);
            const char* kind = queried != cudaSuccess
                                   ? "query-failed"
                                   : (attributes.type == cudaMemoryTypeDevice      ? "device"
                                      : attributes.type == cudaMemoryTypeHost      ? "host"
                                      : attributes.type == cudaMemoryTypeManaged   ? "managed"
                                                                                   : "unregistered");
            const cudaError_t pulled = cudaMemcpyAsync(host_block_ + offset, staged.source, staged.bytes,
                                                       cudaMemcpyDeviceToHost, copy);
            if (pulled != cudaSuccess) {
                // Bisect the failing byte range in 64 KiB chunks for the report.
                (void)cudaGetLastError();
                std::string where;
                constexpr std::size_t kChunk = 65536;
                for (std::size_t at = 0; at < staged.bytes && where.size() < 400; at += kChunk) {
                    const std::size_t n = std::min(kChunk, staged.bytes - at);
                    const cudaError_t chunk = cudaMemcpy(host_block_ + offset + at, staged.source + at, n,
                                                         cudaMemcpyDeviceToHost);
                    if (chunk != cudaSuccess) {
                        where += " chunk@" + std::to_string(at) + "=" + cudaGetErrorString(chunk);
                        (void)cudaGetLastError();
                    }
                }
                throw std::runtime_error(
                    std::string("vision offload: device-to-host copy of ") + staged.name + " at offset " +
                    std::to_string(offset) + " bytes " + std::to_string(staged.bytes) + " src=" + kind +
                    " host=" + std::to_string(reinterpret_cast<std::uintptr_t>(host_block_ + offset)) +
                    " device=" + std::to_string(reinterpret_cast<std::uintptr_t>(staged.source)) +
                    " host_block_bytes=" + std::to_string(host_bytes) + ": " +
                    cudaGetErrorString(pulled) + ";" + (where.empty() ? " all chunks ok" : where));
            }
            check(cudaStreamSynchronize(copy),
                  ("device-to-host sync of " + std::string(staged.name) + " at offset " +
                   std::to_string(offset))
                      .c_str());
            check(cudaGetLastError(), "last error after a device-to-host pull");
            offset += align_up(staged.bytes);
        };
        for (const Staged& staged : prelude_) { pull(staged); }
        for (const Staged& staged : merger_) { pull(staged); }
        for (const std::vector<Staged>& phase : layers_) {
            for (const Staged& staged : phase) { pull(staged); }
        }
        check(cudaStreamSynchronize(copy), "device-to-host copy sync failed");
    }
    // Staging: prelude | merger | two layer slots (the larger of the two slots' layer bytes).
    const auto phase_bytes = [](const std::vector<Staged>& phase) {
        std::size_t bytes = 0;
        for (const Staged& staged : phase) { bytes += align_up(staged.bytes); }
        return bytes;
    };
    const std::size_t prelude_bytes = phase_bytes(prelude_);
    const std::size_t merger_bytes  = phase_bytes(merger_);
    std::size_t layer_bytes = 0;
    for (const std::vector<Staged>& phase : layers_) { layer_bytes = std::max(layer_bytes, phase_bytes(phase)); }
    staging_bytes_ = align_up(prelude_bytes) + align_up(merger_bytes) + 2 * align_up(layer_bytes);
    check(cudaMalloc(&staging_, staging_bytes_), "allocating the staging window failed");
    prelude_stage_ = staging_;
    merger_stage_  = prelude_stage_ + align_up(prelude_bytes);
    slot_[0]       = merger_stage_ + align_up(merger_bytes);
    slot_[1]       = slot_[0] + align_up(layer_bytes);
    for (cudaEvent_t& event : uploaded_) { check(cudaEventCreate(&event), "event create failed"); }
    for (cudaEvent_t& event : consumed_) { check(cudaEventCreate(&event), "event create failed"); }
    check(cudaEventCreate(&fence_), "event create failed");
    check(cudaEventCreate(&merger_ready_), "event create failed");

    // The window parameters: prelude and merger point at their staging regions; each layer points
    // at the slot that will hold it, with its members in phase order.
    window_.patch_projection      = rebased_linear(resident.patch_projection, prelude_stage_);
    std::size_t offset            = align_up(resident.patch_projection.storage_bytes);
    window_.position_table        = rebased_tensor(resident.position_table, prelude_stage_ + offset);
    offset += align_up(resident.position_table.bytes());
    window_.std_bias              = rebased_tensor(resident.std_bias, prelude_stage_ + offset);
    offset += align_up(resident.std_bias.bytes());
    window_.std_scale             = rebased_tensor(resident.std_scale, prelude_stage_ + offset);
    window_.embedding_projection  = rebased_linear(resident.embedding_projection, merger_stage_);
    window_.layers.clear();
    window_.layers.reserve(resident.layers.size());
    for (std::size_t i = 0; i < resident.layers.size(); ++i) {
        const VisionBlockParameters& block = resident.layers[i];
        std::byte* base                    = slot_[i % 2];
        VisionBlockParameters staged_block;
        std::size_t at = 0;
        staged_block.qkv                  = rebased_linear(block.qkv, base + at);
        at += align_up(block.qkv.storage_bytes);
        staged_block.output               = rebased_linear(block.output, base + at);
        at += align_up(block.output.storage_bytes);
        staged_block.gate_up              = rebased_linear(block.gate_up, base + at);
        at += align_up(block.gate_up.storage_bytes);
        staged_block.down                 = rebased_linear(block.down, base + at);
        at += align_up(block.down.storage_bytes);
        staged_block.query_norm           = rebased_tensor(block.query_norm, base + at);
        at += align_up(block.query_norm.bytes());
        staged_block.key_norm             = rebased_tensor(block.key_norm, base + at);
        at += align_up(block.key_norm.bytes());
        staged_block.input_norm           = rebased_tensor(block.input_norm, base + at);
        at += align_up(block.input_norm.bytes());
        staged_block.post_attention_norm  = rebased_tensor(block.post_attention_norm, base + at);
        at += align_up(block.post_attention_norm.bytes());
        staged_block.pre_feedforward_norm = rebased_tensor(block.pre_feedforward_norm, base + at);
        at += align_up(block.pre_feedforward_norm.bytes());
        staged_block.post_feedforward_norm = rebased_tensor(block.post_feedforward_norm, base + at);
        window_.layers.push_back(staged_block);
    }
}

VisionOffloadedTower::~VisionOffloadedTower() {
    cudaStreamSynchronize(transfer_of(device_, device_.stream));
    for (cudaEvent_t& event : uploaded_) { if (event != nullptr) { cudaEventDestroy(event); } }
    for (cudaEvent_t& event : consumed_) { if (event != nullptr) { cudaEventDestroy(event); } }
    if (fence_ != nullptr) { cudaEventDestroy(fence_); }
    if (merger_ready_ != nullptr) { cudaEventDestroy(merger_ready_); }
    if (staging_ != nullptr) { cudaFree(staging_); }
    if (host_block_ != nullptr) { cudaFreeHost(host_block_); }
}

void VisionOffloadedTower::begin(cudaStream_t compute) {
    cudaStream_t transfer = transfer_of(device_, compute);
    merger_queued_ = false;
    record(fence_, compute);
    wait(fence_, transfer);
    std::size_t offset = 0;
    for (const Staged& staged : prelude_) {
        upload(staged, prelude_stage_ + offset, transfer);
        offset += align_up(staged.bytes);
    }
    // The patch projection and position table read the prelude straight away: compute waits for it.
    record(fence_, transfer);
    wait(fence_, compute);
    for (std::size_t first = 0; first < 2 && first < layers_.size(); ++first) {
        std::size_t at = 0;
        for (const Staged& staged : layers_[first]) {
            upload(staged, slot_[first % 2] + at, transfer);
            at += align_up(staged.bytes);
        }
        record(uploaded_[first % 2], transfer);
    }
}

void VisionOffloadedTower::arrive(std::size_t layer, cudaStream_t compute) {
    wait(uploaded_[layer % 2], compute);
}

void VisionOffloadedTower::retire(std::size_t layer, cudaStream_t compute) {
    cudaStream_t transfer = transfer_of(device_, compute);
    // The slot's last reader is everything compute has already accepted, this layer included.
    record(consumed_[layer % 2], compute);
    const std::size_t next = layer + 2;
    if (next < layers_.size()) {
        wait(consumed_[layer % 2], transfer);
        std::size_t at = 0;
        for (const Staged& staged : layers_[next]) {
            upload(staged, slot_[next % 2] + at, transfer);
            at += align_up(staged.bytes);
        }
        record(uploaded_[next % 2], transfer);
    } else if (!merger_queued_) {
        wait(consumed_[layer % 2], transfer);
        queue_merger(transfer);
    }
}

void VisionOffloadedTower::finish(cudaStream_t compute) {
    wait(merger_ready_, compute);
}

bool vision_tower_needs_offload(const VisionParameters& resident, DeviceContext& device) {
    std::size_t bytes = resident.patch_projection.storage_bytes + resident.embedding_projection.storage_bytes +
                        resident.position_table.bytes() + resident.std_bias.bytes() + resident.std_scale.bytes();
    for (const VisionBlockParameters& block : resident.layers) {
        bytes += block.qkv.storage_bytes + block.output.storage_bytes + block.gate_up.storage_bytes +
                 block.down.storage_bytes + block.query_norm.bytes() + block.key_norm.bytes() +
                 block.input_norm.bytes() + block.post_attention_norm.bytes() +
                 block.pre_feedforward_norm.bytes() + block.post_feedforward_norm.bytes();
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    check(cudaMemGetInfo(&free_bytes, &total_bytes), "querying free memory failed");
    return bytes > free_bytes;
}

} // namespace infernix::models::gemma4::execution
