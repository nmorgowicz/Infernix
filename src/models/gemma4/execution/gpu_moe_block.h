#pragma once

// Callable entry point of ONE device-routed Gemma 4 26B-A4B MoE block over a bound
// gemma4_expert_rs_k64_v1 bank: router -> dense GeGLU branch -> routed experts -> combine ->
// norms -> layer scalar. It composes the existing native primitives:
//
//   ops/gemma4_moe/moe_block.h            router, norms, dense BF16 linear, GeGLU, combine
//   ops/gemma4_moe/rowsplit_a16_expert.h  device-ID expert dispatch over the bank planes
//
// The router keeps its selected ids and combine weights in device memory and the dispatch kernels
// consume them directly: this path performs no device->host copy and no stream synchronization, and
// there is no host per-selected-expert launch loop. The block reproduces the pinned HF Gemma 4
// tensor boundaries: BF16 router norm/query/projection outputs, BF16 expert products added into a
// BF16 combine accumulator in ascending expert-id order, a BF16 h1+h2 add, and a BF16
// residual+norm add before the BF16 layer scalar. `columns` is the independent token/verify-column
// axis; each column has its own activation, its own top-8 ids and its own combine weights. The
// caller-owned BlockWorkspace is prepared once and reused; every launch only enqueues kernels.
//
// Reachability. This module is compiled into infernix_model_runtime. The resident 26B-A4B text route
// (config.cpp's MoE admission, execution::Parameters' bank binding, program.cpp's prepared
// BlockWorkspace) calls it on every layer; the optional --gemma4-host-experts prefix is the same
// block with a host tier. The MTP verify round uses the same call at its K+1 column width. The bank
// must already have passed artifact::verify_gemma4_expert_bank; the device kernels read only the
// registered logical groups and never padding groups or the record tail.

#include "artifact/gemma4_expert_bank.h"
#include "core/arena.h"
#include "ops/gemma4_moe/moe_block.h"
#include "ops/gemma4_moe/rowsplit_a16_expert.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace infernix::artifact { struct Gemma4ExpertBinding; }

namespace infernix::models::gemma4::host { class Workspace; }

namespace infernix::models::gemma4::gpu {

// The CPU host tier of a 26B block: experts [0, experts) execute from the artifact's bank bytes on
// the CPU, the device's compact bank holds only [experts, geometry.experts) in that order. The caller
// owns the two arrays; Parameters prepares one binding and one reusable host workspace per placed
// expert, once, before the first call.
struct HostExpertPlan {
    std::uint32_t experts = 0;
    std::uint32_t layer   = 0;
    const artifact::Gemma4ExpertBinding* bindings = nullptr; // [experts]
    host::Workspace* workspace = nullptr;                     // one per layer/geometry, reused
};

// The prefill layer bank of the dynamic frame tier: one layer's non-resident expert records in a
// device slab, supplied by the owner's double-buffered copy schedule. The owner (execution::
// LayerBank) enqueues layer L+2's copies behind layer L's expert kernels and copies them while
// layer L+1 computes, so a block call only waits and releases. `slots()[id]` is the record index in
// the slab (`pitch()` apart, equal to the bank record stride) or negative when the expert is
// resident in a frame. A prefill call with a bank performs no device-to-host handoff and executes
// every routed expert on the device, through the same kernels the resident route uses.
class PrefillBank {
public:
    virtual ~PrefillBank() = default;
    // Before this layer's expert dispatch: `compute` waits for the layer's records. The wait is
    // timed (diagnostic counters live in the owner).
    virtual void acquire(std::uint32_t layer, cudaStream_t compute) = 0;
    // After the layer's expert kernels are enqueued: the slab may be refilled for layer + 2.
    virtual void release(std::uint32_t layer, cudaStream_t compute) = 0;
    [[nodiscard]] virtual const std::uint8_t* slab(std::uint32_t layer) const noexcept = 0;
    [[nodiscard]] virtual const std::int32_t* slots(std::uint32_t layer) const noexcept = 0;
    // The record pitch of `layer`'s records: a per-layer format mix can change the stride.
    [[nodiscard]] virtual std::uint64_t pitch(std::uint32_t layer) const noexcept = 0;
    // The pinned host record of `expert` in `layer`'s cold set (its DMA source for a decode miss), or
    // null when the profile does not hold that expert out. Bounds-checked, never allocates.
    [[nodiscard]] virtual const std::uint8_t* pinned_record(std::uint32_t /*layer*/,
                                                           std::uint32_t /*expert*/) const noexcept {
        return nullptr;
    }
};

// The decode/verification miss service of the dynamic frame tier (no prefill bank): the missing
// experts of one narrow call are split by a measured rule between a pinned CPU worker team (the
// bit-exact host A16 contract) and a small shared device staging area read by the resident kernels
// through a per-layer slot table. The staged records are copied while the CPU team computes, and the
// device dispatch is enqueued before the host work, so the copy engine, the SMs and the CPU overlap.
// Outputs do not depend on the split: an expert runs the same record bytes and the same arithmetic
// on either side. The object owns the staging device buffer, the slot tables, the worker threads and
// their host workspaces, and the diagnostic counters; a call only enqueues copies/kernels and
// dispatches host work. Construct once, before the first call; copy is disabled.
// The assist staging's default record count when its option is 0 (one shared device buffer).
inline constexpr std::uint32_t kDecodeAssistDefaultStage = 16;

class DecodeMissAssist {
public:
    enum class Share : std::uint8_t { kAuto, kCpu, kDevice, kFraction };
    struct Config {
        std::uint32_t layers = 0;
        std::uint32_t experts = 0;
        std::uint32_t stage_slots = 0; // shared staging records (0: the caller's default)
        std::uint32_t threads = 0;     // worker threads (0: physical cores - 1, at most 16)
        std::uint64_t record_stride = 0; // the largest record pitch (the staging buffer's slot step)
        std::vector<std::uint64_t> record_strides; // per layer: its bank's record pitch
        Share share = Share::kAuto;
        double fraction = 0.0;         // Share::kFraction: device share of the miss pairs
        double dma_bytes_per_second = 0.0; // 0: startup probe (pinned pool or mapped bank)
        const PrefillBank* pinned_bank = nullptr; // cold records' pinned host pool, if any
        std::vector<const std::uint8_t*> artifact_banks; // [layers] mapped record bases
        std::vector<const artifact::Gemma4ExpertBinding*> bindings; // [layers][experts], flattened
    };
    struct Stats {
        std::uint64_t calls = 0;
        std::uint64_t pairs = 0;          // host-miss (column, slot) pairs routed
        std::uint64_t resident_pairs = 0; // routed pairs the frame table served
        std::uint64_t cpu_pairs = 0;      // pairs the CPU team executed
        std::uint64_t device_pairs = 0;   // pairs the staged device dispatch executed
        std::uint64_t device_experts = 0; // staged records copied (unique experts)
        std::uint64_t copy_bytes = 0;
        std::uint64_t copy_us = 0;        // copy-engine busy time, measured between stream events
        std::uint64_t cpu_us = 0;         // summed per-pair CPU service time over the team
        std::uint64_t cpu_wall_us = 0;    // wall time of the CPU phase
        std::uint64_t calls_cpu_only = 0;
        std::uint64_t calls_partial = 0;
        std::uint64_t calls_device_all = 0;
        std::uint64_t threads = 0;
        double dma_bytes_per_second = 0.0;
        double cpu_task_us = 0.0;         // EWMA per-pair CPU service time
    };
    // The block's narrow-call expert stage. The host arrays are the downloaded router data; the
    // device pointers are the block workspace's own regions.
    struct Call {
        const Gemma4ExpertBankGeometry* geometry = nullptr;
        std::uint32_t layer = 0;
        std::int32_t columns = 0;
        std::int32_t slots = 0;
        std::uint64_t hidden = 0;
        const std::uint16_t* input_host = nullptr;   // pinned [columns][hidden]
        std::uint16_t* outputs_host = nullptr;       // pinned [columns][slots][hidden]
        const std::uint32_t* ids_host = nullptr;     // pinned [columns][slots]
        const std::int32_t* errors_host = nullptr;   // pinned [columns]
        const std::int32_t* host_frame_table = nullptr; // host image [experts], frame or -1
        const std::uint16_t* input_device = nullptr;
        const std::uint32_t* ids_device = nullptr;
        std::int32_t* errors_device = nullptr;
        const std::int32_t* frame_table_device = nullptr;
        const std::uint8_t* frame_base = nullptr;
        std::uint64_t frame_pitch = 0;
        std::uint16_t* outputs_device = nullptr;
        const ops::gemma4_moe::DispatchScratch* scratch = nullptr;
        ops::gemma4_moe::GateFunction gate{};
        ops::gemma4_moe::Traversal traversal = ops::gemma4_moe::Traversal::k128;
        bool decode_mma = false;
        cudaStream_t stream = nullptr;
    };
    explicit DecodeMissAssist(Config config);
    ~DecodeMissAssist();
    DecodeMissAssist(const DecodeMissAssist&)            = delete;
    DecodeMissAssist& operator=(const DecodeMissAssist&) = delete;

    // Serves one narrow call's host misses. Enqueues the staged copies and the device dispatch, runs
    // the CPU share concurrently, then enqueues the CPU outputs' H2D. The caller combines afterwards.
    void execute(const Call& call);

    // Call with the compute stream idle (the Program's round boundary): folds this round's measured
    // copy-event intervals into the counters and the link-rate estimate.
    void finish_round();

    [[nodiscard]] const Stats& stats() const noexcept;
    [[nodiscard]] std::uint32_t stage_slots() const noexcept;
    [[nodiscard]] std::uint64_t stage_bytes() const noexcept;
    [[nodiscard]] std::uint64_t table_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The dynamic expert-frame tier of a 26B block. The shared runtime::expert_offload::ExpertResidency
// owns the frames and the per-layer frame table; this plan is the read-only view one layer's block
// call needs. Frame table entries are frame indices into the layer's run (frame_base() +
// frame * frame_pitch), or negative: with `bank`, the layer bank's slot table decides (a negative
// slot is a CPU host-tier expert); without it, the CPU host tier executes that expert from
// `bindings[id]` through `workspace`. The frame arena and both tables change only at round
// boundaries, so a block call reads one coherent snapshot. `bindings` covers every expert
// [0, experts); `workspace` is one reusable host workspace per geometry.
struct OffloadPlan {
    std::uint32_t experts = 0;
    std::uint32_t layer   = 0;
    const std::int32_t* frame_table = nullptr;      // device I32 [experts], -1 = CPU host tier
    const std::uint8_t* frame_base  = nullptr;      // device start of this layer's frame run
    std::uint64_t frame_pitch       = 0;            // bytes per frame (record stride)
    std::uint32_t frame_count       = 0;            // frames in the run; entries are in [0, frame_count)
    const std::int32_t* host_frame_table = nullptr; // host copy of frame_table for the CPU decision
    const artifact::Gemma4ExpertBinding* bindings = nullptr; // [experts]
    host::Workspace* workspace = nullptr;
    // The residency's device route log and its element stride per layer: this call's [columns][slots]
    // ids are copied there for the round's after_round policy.
    std::int32_t* route_log = nullptr;
    std::uint64_t route_stride = 0;
    // Non-null for a prefill call that runs every routed expert on the device from the streamed
    // layer bank (see PrefillBank). Null keeps the per-call host handoff, unchanged.
    PrefillBank* bank = nullptr;
    // Non-null for a narrow call (no prefill bank) served by the decode miss assist. Null keeps the
    // parent packet's serial per-call host handoff.
    DecodeMissAssist* assist = nullptr;
};

// The dense-branch execution route. `kRegistered` is the production entry: it runs the registered
// BF16 Linear problems [2112,2816]/[2816,2112] and the registered GeGLU op (canonical evaluation),
// so its reduction order is the production kernels', not the CPU reference's. `kSerialDiagnostic`
// keeps the one-thread ascending-K dense kernel and the block-local GeGLU kernel: it exists only
// for the exact-boundary reference tests and must be selected explicitly; it is not a production
// route and carries no throughput claim.
enum class DenseRoute : std::uint8_t { kRegistered, kSerialDiagnostic };

// Device tensors of one block. The dense branch is BF16 weights with binary32 accumulation; the
// router projection/scale/per-expert scale are the binder's direct BF16 objects.
struct BlockWeights {
    const std::uint16_t* dense_gate = nullptr; // [dense_intermediate, hidden]
    const std::uint16_t* dense_up   = nullptr; // [dense_intermediate, hidden]
    const std::uint16_t* dense_down = nullptr; // [hidden, dense_intermediate]

    const std::uint16_t* pre_ffn_norm    = nullptr; // [hidden]
    const std::uint16_t* post_ffn_norm_1 = nullptr; // [hidden]
    const std::uint16_t* pre_ffn_norm_2  = nullptr; // [hidden]
    const std::uint16_t* post_ffn_norm_2 = nullptr; // [hidden]
    const std::uint16_t* post_ffn_norm   = nullptr; // [hidden]

    ops::gemma4_moe::RouterWeights router{};
    std::uint64_t dense_intermediate = 0;
    // --gemma4-moe-prefill: wide-call routed-expert activation precision. A16 (the opt-out) is the
    // exact grouped integer route; the INT8 modes quantize the activation and use the s8 tensor
    // cores. A bank whose group size does not match the mode keeps the A16 route.
    ops::gemma4_moe::ExpertPrefill expert_prefill = ops::gemma4_moe::ExpertPrefill::A16;
    // --gemma4-moe-prefill-kernel: `grouped` (default at the 32-pair tile) is the grid whose many
    // CTAs stay resident; `wide` is the persistent dynamic-tile schedule of the same arithmetic,
    // bit for bit.
    bool expert_kernel_wide = false;
    // --gemma4-decode-expert: narrow calls (decode / MTP verify) run the gate/up projection on the int8
    // tensor cores where the bank layout supports it (bits identical); false is the stock kernel.
    bool expert_decode_mma = false;
    float eps          = 0.0F;
    std::uint16_t layer_scalar = 0; // the checkpoint's BF16 [1] scalar word
    // Non-null with experts > 0 selects the static host tier: router ids/weights and the expert input
    // are copied D2H on the caller's stream (one explicit synchronize), host experts run on the CPU,
    // and their outputs are copied H2D before the combine. Null is the resident route, bit for bit.
    const HostExpertPlan* host = nullptr;
};

// Host-side staging of one host-tier block call: bounded pinned buffers for the D2H router result and
// expert input, the CPU expert outputs and their H2D return, plus one reusable CUDA event. prepare()
// allocates once for the widest column count the caller will run; move-only.
class HostTransferWorkspace {
public:
    HostTransferWorkspace() = default;
    ~HostTransferWorkspace();
    HostTransferWorkspace(const HostTransferWorkspace&)            = delete;
    HostTransferWorkspace& operator=(const HostTransferWorkspace&) = delete;
    HostTransferWorkspace(HostTransferWorkspace&&) noexcept;
    HostTransferWorkspace& operator=(HostTransferWorkspace&&) noexcept;

    void prepare(std::int32_t columns, std::uint64_t hidden, std::int32_t slots);
    [[nodiscard]] bool prepared() const noexcept { return prepared_; }
    [[nodiscard]] bool matches(std::int32_t columns, std::uint64_t hidden, std::int32_t slots) const noexcept;

    [[nodiscard]] std::uint16_t* input() noexcept;
    [[nodiscard]] std::uint32_t* ids() noexcept;
    [[nodiscard]] float* weights() noexcept;
    [[nodiscard]] std::int32_t* errors() noexcept;
    [[nodiscard]] std::uint16_t* outputs() noexcept;
    [[nodiscard]] cudaEvent_t event() const noexcept { return event_; }

    // Cumulative since prepare(): CPU expert executions, routed slots across all calls, the routed
    // slots the CPU executed, the D2H/H2D bytes actually copied, and the host synchronizations.
    struct LayerStats {
        std::uint64_t calls = 0, host_slots = 0, resident_slots = 0, staged_slots = 0;
    };
    struct Stats {
        // host_slots: CPU-executed slots. resident_slots: slots the device executed (the resident
        // bank, or a frame on the dynamic route). route_upload_bytes: the dynamic route's ids copied
        // back into the residency's route log. prefill_calls: dynamic-tier calls that ran every
        // routed expert on the device from a streamed layer bank (no handoff, no host sync).
        std::uint64_t calls = 0, routed_slots = 0, host_slots = 0, resident_slots = 0, staged_slots = 0;
        std::uint64_t d2h_bytes = 0, h2d_bytes = 0, host_syncs = 0, route_upload_bytes = 0;
        std::uint64_t prefill_calls = 0;
        // Indexed by text-layer number; 26B has 30 layers.
        std::array<LayerStats, 128> layers{};
    };
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }
    Stats& mutable_stats() noexcept { return stats_; }

private:
    bool prepared_ = false;
    std::int32_t columns_ = 0, slots_ = 0;
    std::uint64_t hidden_ = 0;
    std::unique_ptr<PinnedHostBuffer> input_;
    std::unique_ptr<PinnedHostBuffer> ids_;
    std::unique_ptr<PinnedHostBuffer> weights_;
    std::unique_ptr<PinnedHostBuffer> errors_;
    std::unique_ptr<PinnedHostBuffer> outputs_;
    cudaEvent_t event_ = nullptr;
    Stats stats_{};
};

// The plain resident route dispatches wide calls (a prompt prefill chunk) through the route-grouped
// expert GEMM and keeps the stock per-column dispatch for narrow calls, where grouping has no
// partner columns to reuse an expert's planes and decode would only pay extra launches. The
// host/offload tiers always keep the stock dispatch.
inline constexpr std::int32_t kGroupedDispatchMinColumns = 64;

// One workspace-owned non-blocking stream and its three ordering events, created by prepare()
// before any capture or forward and destroyed with the workspace. On captured narrow decode/verify
// graphs the fork event is recorded before the router, so the branch's experts-input norm can start
// beside the router; that norm records norm_ready and the caller waits it only before the expert
// dispatch, while the branch's dense pre-norm and dense path continue beside the experts. Captured
// wide prefill graphs keep the retained order: the fork is recorded after the router and the dense
// pre-norm, and norm_ready is unused. The join event orders the caller's tail mix behind the
// branch's dense post-norm. The events are recorded only while the caller's stream is capturing
// (each becomes a graph node); an uncaptured call never touches the branch stream or its events.
// Scope is decided per call by the caller's actual capture state on the plain resident registered
// route, so captured decode/verify graphs and captured prefill chunk graphs take their branches
// while every eager, host-tier, frame-tier and serial-diagnostic call keeps the one-stream order.
// The stream itself is never captured, only waited on through the events.
class OverlapStreams {
public:
    OverlapStreams() = default;
    ~OverlapStreams();
    OverlapStreams(const OverlapStreams&)            = delete;
    OverlapStreams& operator=(const OverlapStreams&) = delete;
    OverlapStreams(OverlapStreams&&) noexcept;
    OverlapStreams& operator=(OverlapStreams&&) noexcept;

    // Creates the stream and events once (idempotent). Throws std::runtime_error on a CUDA failure.
    // Called by BlockWorkspace::prepare() before any capture or forward, never on the hot path.
    void prepare();
    [[nodiscard]] bool ready() const noexcept { return branch_ != nullptr; }
    [[nodiscard]] cudaStream_t branch() const noexcept { return branch_; }
    [[nodiscard]] cudaEvent_t fork() const noexcept { return fork_; }
    [[nodiscard]] cudaEvent_t norm_ready() const noexcept { return norm_ready_; }
    [[nodiscard]] cudaEvent_t join() const noexcept { return join_; }

private:
    void destroy() noexcept;
    cudaStream_t branch_     = nullptr;
    cudaEvent_t  fork_       = nullptr;
    cudaEvent_t  norm_ready_ = nullptr;
    cudaEvent_t  join_       = nullptr;
};

// Caller-owned device scratch for one bank geometry and one column count. prepare() validates and
// allocates once; every device region carries guard bytes that guards_intact() verifies.
class BlockWorkspace {
private:
    class Region;

public:
    BlockWorkspace() = default;
    BlockWorkspace(const BlockWorkspace&)            = delete;
    BlockWorkspace& operator=(const BlockWorkspace&) = delete;
    BlockWorkspace(BlockWorkspace&&) noexcept            = default;
    BlockWorkspace& operator=(BlockWorkspace&&) noexcept = default;

    void prepare(const Gemma4ExpertBankGeometry& geometry, std::uint64_t dense_intermediate,
                 std::int32_t columns, std::uint32_t host_experts = 0, bool offload = false);

    // Device bytes prepare() allocates for the same geometry and column count, including one guard
    // pair per region. Program::plan_device prices the shared 26B workspace with this; no allocation.
    [[nodiscard]] static std::uint64_t workspace_bytes(const Gemma4ExpertBankGeometry& geometry,
                                                       std::uint64_t dense_intermediate,
                                                       std::int32_t columns);

    [[nodiscard]] bool prepared() const noexcept { return prepared_; }
    [[nodiscard]] bool matches(const Gemma4ExpertBankGeometry& geometry,
                               std::uint64_t dense_intermediate, std::int32_t columns,
                               std::uint32_t host_experts = 0, bool offload = false) const noexcept;
    [[nodiscard]] std::uint64_t hidden() const noexcept { return hidden_; }
    [[nodiscard]] std::uint64_t intermediate() const noexcept { return intermediate_; }
    [[nodiscard]] std::uint64_t dense_intermediate() const noexcept { return dense_intermediate_; }
    [[nodiscard]] std::int32_t columns() const noexcept { return columns_; }

    [[nodiscard]] const ops::gemma4_moe::RouterScratch& router_scratch() const noexcept {
        return router_scratch_;
    }
    [[nodiscard]] const ops::gemma4_moe::DispatchScratch& dispatch_scratch() const noexcept {
        return dispatch_scratch_;
    }
    [[nodiscard]] const ops::gemma4_moe::GroupScratch& group_scratch() const noexcept {
        return group_scratch_;
    }
    [[nodiscard]] HostTransferWorkspace* host_transfer() noexcept { return &host_transfer_; }
    [[nodiscard]] const HostTransferWorkspace* host_transfer() const noexcept { return &host_transfer_; }
    [[nodiscard]] std::uint32_t host_experts() const noexcept { return host_experts_; }
    [[nodiscard]] bool offload() const noexcept { return offload_; }

    // Non-owning device views used by the block and by its tests. All are overwritten in place by
    // the next forward; none may be retained across a call.
    [[nodiscard]] const std::uint16_t* pre_norm() const noexcept { return view<std::uint16_t>(pre_norm_); }
    [[nodiscard]] const std::uint16_t* expert_input() const noexcept { return view<std::uint16_t>(expert_input_); }
    [[nodiscard]] const std::uint16_t* dense_gate_values() const noexcept {
        return view<std::uint16_t>(dense_gate_values_);
    }
    [[nodiscard]] const std::uint16_t* dense_up_values() const noexcept {
        return view<std::uint16_t>(dense_up_values_);
    }
    [[nodiscard]] const std::uint16_t* dense_middle() const noexcept { return view<std::uint16_t>(dense_middle_); }
    [[nodiscard]] const std::uint16_t* dense_out() const noexcept { return view<std::uint16_t>(dense_out_); }
    [[nodiscard]] const std::uint16_t* h1() const noexcept { return view<std::uint16_t>(h1_); }
    [[nodiscard]] const std::uint16_t* moe_out() const noexcept { return view<std::uint16_t>(moe_out_); }
    [[nodiscard]] const std::uint16_t* h2() const noexcept { return view<std::uint16_t>(h2_); }
    [[nodiscard]] const float* mixed() const noexcept { return view<float>(mixed_); }
    [[nodiscard]] const std::uint16_t* final_norm() const noexcept { return view<std::uint16_t>(final_norm_); }
    [[nodiscard]] const float* router_normalized() const noexcept {
        return view<float>(router_normalized_);
    }
    [[nodiscard]] const float* router_logits() const noexcept { return view<float>(router_logits_); }
    [[nodiscard]] const std::uint32_t* router_ids() const noexcept { return view<std::uint32_t>(router_ids_); }
    [[nodiscard]] const float* router_weights() const noexcept { return view<float>(router_weights_); }
    [[nodiscard]] const std::int32_t* router_error() const noexcept { return view<std::int32_t>(router_error_); }
    [[nodiscard]] const std::uint16_t* expert_outputs() const noexcept {
        return dispatch_scratch_.expert_outputs;
    }

    // True when no device guard byte changed. Device-to-host check; intended for tests/diagnostics.
    [[nodiscard]] bool guards_intact() const;

private:
    template <class T>
    [[nodiscard]] static const T* view(const Region& region) noexcept {
        return static_cast<const T*>(region.payload());
    }

    // One guarded device allocation: [guard][payload][guard].
    class Region {
    public:
        Region() = default;
        Region(const Region&)            = delete;
        Region& operator=(const Region&) = delete;
        Region(Region&&) noexcept            = default;
        Region& operator=(Region&&) noexcept = default;

        void allocate(std::size_t payload_bytes);
        [[nodiscard]] void* payload() noexcept;
        [[nodiscard]] const void* payload() const noexcept;
        [[nodiscard]] bool guards_intact() const;

    private:
        static constexpr std::size_t kGuard = 256;
        DeviceBuffer storage_;
        std::size_t payload_bytes_ = 0;
    };

    [[nodiscard]] static std::uint16_t* bf16(Region& region) noexcept {
        return static_cast<std::uint16_t*>(region.payload());
    }
    [[nodiscard]] static float* f32(Region& region) noexcept {
        return static_cast<float*>(region.payload());
    }
    [[nodiscard]] static std::int32_t* i32(Region& region) noexcept {
        return static_cast<std::int32_t*>(region.payload());
    }
    [[nodiscard]] static std::uint32_t* u32(Region& region) noexcept {
        return static_cast<std::uint32_t*>(region.payload());
    }

    bool prepared_                 = false;
    bool offload_                  = false;
    std::uint32_t host_experts_    = 0;
    Gemma4ExpertBankGeometry geometry_{};
    std::uint64_t hidden_          = 0;
    std::uint64_t intermediate_    = 0;
    std::uint64_t dense_intermediate_ = 0;
    std::int32_t columns_          = 0;
    std::int32_t slots_            = 0;

    Region pre_norm_;
    Region expert_input_;
    Region dense_gate_values_;
    Region dense_up_values_;
    Region dense_middle_;
    Region dense_out_;
    Region h1_;
    Region moe_out_;
    Region h2_;
    Region mixed_;
    Region final_norm_;
    Region router_normalized_;
    Region router_logits_;
    Region router_ids_;
    Region router_weights_;
    Region router_error_;
    Region x_encoded_;
    Region x_exponent_;
    Region middle_encoded_;
    Region middle_exponent_;
    Region middle_;
    Region expert_outputs_;
    Region group_offsets_;
    Region group_pairs_;
    Region group_chunks_;
    Region group_work_;

    ops::gemma4_moe::RouterScratch router_scratch_{};
    ops::gemma4_moe::DispatchScratch dispatch_scratch_{};
    ops::gemma4_moe::GroupScratch group_scratch_{};
    HostTransferWorkspace host_transfer_;
    // The captured resident overlap's stream/events: created by prepare() before any capture or
    // forward, owned by this workspace for its whole life (a captured graph's fork/join nodes
    // reference them).
    OverlapStreams overlap_;

    [[nodiscard]] std::uint16_t* pre_norm_view() noexcept { return bf16(pre_norm_); }
    [[nodiscard]] std::uint16_t* expert_input_view() noexcept { return bf16(expert_input_); }
    [[nodiscard]] std::uint16_t* dense_gate_values_view() noexcept {
        return bf16(dense_gate_values_);
    }
    [[nodiscard]] std::uint16_t* dense_up_values_view() noexcept { return bf16(dense_up_values_); }
    [[nodiscard]] std::uint16_t* dense_middle_view() noexcept { return bf16(dense_middle_); }
    [[nodiscard]] std::uint16_t* dense_out_view() noexcept { return bf16(dense_out_); }
    [[nodiscard]] std::uint16_t* h1_view() noexcept { return bf16(h1_); }
    [[nodiscard]] std::uint16_t* moe_out_view() noexcept { return bf16(moe_out_); }
    [[nodiscard]] std::uint16_t* h2_view() noexcept { return bf16(h2_); }
    [[nodiscard]] float* mixed_view() noexcept { return f32(mixed_); }
    [[nodiscard]] std::uint16_t* final_norm_view() noexcept { return bf16(final_norm_); }

    friend void moe_block_forward(const Gemma4ExpertBankGeometry&, const std::byte*,
                                  const BlockWeights&, const std::uint16_t*, std::uint16_t*,
                                  BlockWorkspace&, ops::canon::GateFunction, cudaStream_t,
                                  ops::gemma4_moe::Traversal, DenseRoute, std::int32_t,
                                  const OffloadPlan*);
};

// Evaluate the complete block for `workspace.columns()` independent BF16 columns. `residual` and
// `out` are device BF16 [columns][hidden]; `device_bank` spans geometry.payload_bytes(). No
// readback, no synchronization: the caller reads router ids/logits or outputs only after its own
// stream ordering. Throws std::invalid_argument for a null pointer, an unprepared/mismatched
// workspace, a router/geometry disagreement, or a non-finite eps/layer scalar.
// `columns` selects the active column count (1..workspace.columns()); 0 means the workspace's
// prepared capacity. One workspace prepared for the widest prompt chunk serves narrower prompt calls
// and single-column decode without reallocation, so a captured graph can replay any width <= it.
// On the plain resident registered route, a call whose `stream` is actively capturing a CUDA graph
// forks a second stream for the dense branch. At the narrow decode/verify widths (1..8 columns) the
// fork is before the router: the branch runs the experts' input norm first, records its readiness,
// and then runs the dense GeGLU branch; the caller waits for the norm readiness only before the
// expert dispatch, so the router, experts and dense branch overlap without changing any arithmetic.
// Wider captured calls keep the retained fork after the router and dense pre-norm. An eager call and
// every host/frame/serial-diagnostic call keeps the one-stream serial order.
void moe_block_forward(const Gemma4ExpertBankGeometry& geometry, const std::byte* device_bank,
                       const BlockWeights& weights, const std::uint16_t* residual,
                       std::uint16_t* out, BlockWorkspace& workspace,
                       ops::canon::GateFunction expert_gate, cudaStream_t stream,
                       ops::gemma4_moe::Traversal traversal = ops::gemma4_moe::Traversal::k64,
                       DenseRoute dense_route = DenseRoute::kRegistered,
                       std::int32_t columns = 0, const OffloadPlan* offload = nullptr);

} // namespace infernix::models::gemma4::gpu
