#pragma once

// The prefill layer bank of the 26B-A4B dynamic expert-frame tier (--gemma4-prefill-cold FILE): the
// non-resident experts of each routed layer are copied to the device as one contiguous bank per
// layer, double-buffered, while the previous layer computes. The bank is built over a route-count
// profile's cold experts; the profile's complement is the home set the residency seeds at startup,
// so a prefill turn reads every routed expert on the device through the resident kernels and copies
// only the records the profile holds out. A prompt round admits, evicts and promotes nothing: the
// frame table is the decode working set, unchanged until the next decode round.
//
// Two device slabs (layer L uses slab L % 2) each hold `max_pitch * cold` bytes, copied by the copy
// engine from a pinned host copy of every layer's cold records (each layer at its own record pitch).
// Layer L + 2's copy waits for an
// event recorded after layer L's expert kernels, so a slab is never overwritten while a kernel reads
// it, and layer L + 1's copy runs while layer L computes. Layer 0 and 1 are enqueued before the
// prompt round starts. The bank allocates and copies nothing per expert call: a call waits on one
// event, reads its slot table, and releases its slab.
//
// The slot table is device I32 [layers][experts]: the record index in the layer's slab, or -1 for an
// expert the frame table holds. When a decode round has admitted or evicted experts since the last
// prompt (its own policy, unchanged), begin_chunk rebuilds the cold sets from the frame table and
// refills only the pinned slots whose record changed; when a layer needs more cold experts than the
// profile reserves, the caller keeps the per-call host handoff for that round.
//
// Diagnostic counters: copy-engine busy time (measured between a copy's start and completion events)
// and the compute stall at each layer's wait. They describe this schedule; no rate claim uses them
// in place of the engine's own phase timings.

#include "core/arena.h"
#include "models/gemma4/execution/gpu_moe_block.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace infernix::models::gemma4::execution {

// The route-count profile of cold experts: per routed layer, the experts the device does not keep.
struct ColdProfile {
    std::vector<std::vector<std::uint32_t>> cold; // [layers], ascending, one expert each
    [[nodiscard]] std::uint32_t per_layer() const noexcept {
        return cold.empty() ? 0U : static_cast<std::uint32_t>(cold.front().size());
    }
};

// Reads `path` (one `layer <index> <count> <expert>...` line per routed layer, after an optional
// `gemma4-prefill-cold 1` header; '#' starts a comment). Validates: exactly `layers` lines in
// ascending layer order, `experts`-wide ids, ascending and unique per line, the same count on every
// line, at least one home expert per layer. Throws std::invalid_argument naming the rule.
[[nodiscard]] ColdProfile read_cold_profile(const std::filesystem::path& path, std::uint32_t layers,
                                            std::uint32_t experts);
// One rung of the auto ladder (--gemma4-prefill-cold auto:<dir|file,file,...>): a profile file and the
// cold experts per layer it names; `layers` is its routed-layer line count (the frame tier's `layers`).
struct ColdCandidate {
    std::filesystem::path path;
    std::uint32_t cold   = 0;
    std::uint32_t layers = 0;
};

// The ladder `spec` names, fewest cold experts first. A directory contributes its `*cold-<N>.txt` files
// with N in {64, 72, 80} (the dc26b-16gb rungs; other files there are explicit-only lists), a file
// contributes itself. Peeks each file's shape only; read_cold_profile validates against the artifact.
// Throws std::invalid_argument when nothing is named, a file is unreadable, shapes disagree, or two
// files name the same cold count.
[[nodiscard]] std::vector<ColdCandidate> resolve_cold_candidates(const std::string& spec);


class LayerBank final : public gpu::PrefillBank {
public:
    struct Config {
        std::uint32_t layers = 0;
        std::uint32_t experts = 0;
        // One record pitch per layer (a per-layer format mix changes the stride).
        std::vector<std::uint64_t> record_strides;
    };
    struct Stats {
        std::uint64_t chunks = 0;            // prefill rounds the bank served
        std::uint64_t copies = 0;            // one copy-engine transfer per layer per round
        std::uint64_t bytes = 0;             // record bytes those transfers read
        std::uint64_t copy_us = 0;           // measured copy-engine busy time
        std::uint64_t exposed_wait_us = 0;   // measured compute stalls before a layer's experts
        std::uint64_t waits = 0;             // layer waits measured
        std::uint64_t refresh_bytes = 0;     // host bytes copied into the pinned pool (cold-set change)
        std::uint64_t rounds_unserved = 0;   // rounds that kept the host handoff (a layer over capacity)
    };

    // `banks[l]` is layer l's verified artifact bank (expert 0 at the base); `profile` names the cold
    // set. Allocates the pinned cold pool (layers * cold * stride) and both device slabs, and fills
    // the pool from the banks. Throws std::runtime_error naming the failed allocation.
    LayerBank(Config config, std::vector<const std::uint8_t*> banks, ColdProfile profile);
    ~LayerBank() override;
    LayerBank(const LayerBank&)            = delete;
    LayerBank& operator=(const LayerBank&) = delete;

    // Before a prompt round, with the compute stream idle. `frame_table` is the residency's host
    // image of every layer's frame table (I32 [layers][experts], frame or -1). Returns false, having
    // enqueued nothing and left the previous slot table in place, when a layer holds more cold
    // experts than the profile reserves.
    bool begin_chunk(const std::int32_t* frame_table, cudaStream_t compute);
    // After the round's compute stream completed: folds this round's measured copy and wait times in.
    void finish_chunk();

    void acquire(std::uint32_t layer, cudaStream_t compute) override;
    void release(std::uint32_t layer, cudaStream_t compute) override;
    [[nodiscard]] const std::uint8_t* slab(std::uint32_t layer) const noexcept override;
    [[nodiscard]] const std::int32_t* slots(std::uint32_t layer) const noexcept override;
    [[nodiscard]] std::uint64_t pitch(std::uint32_t layer) const noexcept override;
    // The pinned record of `expert` in `layer`'s cold pool, or null when the profile does not hold
    // that expert out (its record is then a frame or the artifact bank's).
    [[nodiscard]] const std::uint8_t* pinned_record(std::uint32_t layer,
                                                    std::uint32_t expert) const noexcept override;

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::uint32_t cold_per_layer() const noexcept { return cold_; }
    [[nodiscard]] std::uint64_t slab_bytes() const noexcept { return slab_bytes_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return 2 * slab_bytes_ + slot_bytes_; }
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept { return pinned_bytes_; }

private:
    [[nodiscard]] std::uint8_t* slab_base(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint8_t* pinned(std::uint32_t layer) const noexcept;
    // Copies one cold record of `layer` from its artifact bank into pinned slot `slot`.
    void fill_pool_slot(std::uint32_t layer, std::uint32_t slot, std::uint32_t expert);
    // Enqueues `layer`'s slab copy behind everything already on the copy stream.
    void enqueue(std::uint32_t layer);

    Config config_;
    std::vector<const std::uint8_t*> banks_;
    std::uint32_t cold_ = 0;
    std::uint64_t max_stride_ = 0;
    std::uint64_t slab_bytes_ = 0, slot_bytes_ = 0, pinned_bytes_ = 0;
    std::vector<std::uint64_t> pinned_offsets_; // [layers] into the pinned pool

    DeviceBuffer slabs_;   // [2][cold] records, slab L % 2
    DeviceBuffer slots_;   // I32 [layers][experts]
    std::unique_ptr<PinnedHostBuffer> pinned_storage_; // [layers][cold] records, one allocation
    std::vector<std::vector<std::uint32_t>> pool_expert_; // [layers][cold]: expert in each pinned slot, or -1
    std::vector<std::int32_t> slot_host_; // [layers][experts], the uploaded table's host image

    cudaStream_t copy_stream_ = nullptr;
    std::vector<cudaEvent_t> ready_, release_, copy_start_, wait_begin_, wait_end_;
    std::vector<std::uint8_t> copied_; // per layer: this round enqueued a copy and a wait
    std::vector<std::uint8_t> armed_;  // per layer: this round's copy is enqueued (acquire may wait)
    std::vector<std::uint8_t> waited_; // per layer: this round recorded its wait events
    Stats stats_;
};

} // namespace infernix::models::gemma4::execution
