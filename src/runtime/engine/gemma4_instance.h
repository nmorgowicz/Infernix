#pragma once

#include "models/gemma4/execution/parameters.h"
#include "models/gemma4/frontend/frontend.h"
#include "models/gemma4/load.h"
#include "models/gemma4/program/program.h"
#include "infernix/types.h"
#include "runtime/contract/resources.h"

#include <functional>
#include <memory>

namespace infernix { struct DeviceContext; struct VramSnapshot; }

namespace infernix::runtime {

// Native Gemma operands and frontend remain owned until after the Program is destroyed.
struct Gemma4Instance {
    using ModelContract = models::gemma4::RuntimeTypes;

    std::unique_ptr<models::gemma4::Model> model;
    const models::gemma4::execution::Parameters parameters;
    models::gemma4::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::gemma4::Program> program;

    Gemma4Instance(std::unique_ptr<models::gemma4::Model> source,
                   const EngineOptions& options, DeviceContext& device);
    ~Gemma4Instance();
    Gemma4Instance(const Gemma4Instance&) = delete;
    Gemma4Instance& operator=(const Gemma4Instance&) = delete;
};

struct ConstructedGemma4 {
    std::unique_ptr<Gemma4Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// P5 is a real cold-cache, single-lane route with BF16 or FP8 global KV. Other routes must fail before loading.
void validate_gemma4_options(const EngineOptions& options);

// Whether this start's placement can run Gemma's adaptive MTP drafting (--spec-min-p 0.9): a generation start on CUDA
// graphs with every routed expert resident (no host experts, offload frames or prefill-cold list, explicit or auto).
// The family's depth and the diagnostic conditions are the Program's (models/gemma4/program/mtp_adaptive.h, program.h).
[[nodiscard]] bool gemma4_adaptive_mtp_placement(const EngineOptions& options) noexcept;

enum class Gemma4MtpDefault { Explicit, Fixed, Adaptive };
// An MTP start without --draft-tokens takes the artifact's qualified default; the resident 26B MoE on CUDA graphs (with
// every expert on the GPU and no dev diagnostic that needs the fixed round) drafts adaptively, up to 6 drafts cut at
// draft probability <= 0.9 (--draft-tokens 6 --spec-min-p 0.9, the pair that is qualified), the 26B elsewhere two fixed
// drafts and the dense 31B one (the dense adaptive pair is never implied: --spec-min-p names it beside 3). An explicit
// depth, with or without a floor, is never changed. Refuses a floor beside another family's depth or without a depth
// (it is a choice of neither default). Returns Explicit when a depth was given.
[[nodiscard]] Gemma4MtpDefault apply_gemma4_mtp_default(EngineOptions& options, bool moe);

// Page-aligned largest context, rebuilding the native reservation for each candidate (workspace,
// tables and rings included). The callback returns bytes for the complete candidate context.
// allow_shared_memory (--allow-shared-memory): when nothing fits, the 9216-token minimum is returned
// (what does not fit then runs in shared GPU memory) instead of refusing.
[[nodiscard]] std::uint32_t resolve_gemma4_auto_context(
    std::uint32_t upper, std::size_t available, std::size_t headroom,
    const std::function<std::size_t(std::uint32_t)>& reservation, bool allow_shared_memory = false);

// --allow-shared-memory: the room a capacity check may count, `free` or, when that is less, what the
// native reservation of `context` tokens needs plus `headroom`; the shortfall is what spills.
[[nodiscard]] std::size_t gemma4_shared_memory_room(const SequenceCapacityCurve& curve, std::size_t free,
                                                    std::uint32_t context, std::size_t headroom);

// --gemma4-prefill-cold auto: the free-VRAM margin a rung must leave beside everything the start plans (the
// plan's left_bytes at --max-context): 1 GiB when the prefill chunk is 2048 and the context is above 131,072
// tokens (the 715 MiB chunk 2048 costs there, ledger DC22), else the 500 MiB floor (DC9).
[[nodiscard]] std::uint64_t gemma4_auto_cold_margin(std::uint32_t max_context, std::uint32_t prefill_chunk) noexcept;

struct Gemma4AutoColdPick {
    std::size_t index = 0;         // the rung picked (rungs are ordered fewest cold experts first)
    bool margin_met   = false;     // the rung leaves the full margin
    bool floor_met    = false;     // the deepest rung leaves at least the 500 MiB floor (only when !margin_met)
    std::uint64_t left_bytes = 0;  // what the picked rung leaves; 0 when it does not fit at all
};

// The first rung whose left_bytes reaches `margin`; else the deepest rung (the start then proceeds when the
// floor holds, or refuses with its ordinary KV message). `left_bytes(i)` is the room rung i leaves, or
// nullopt when its plan cannot hold --max-context.
[[nodiscard]] Gemma4AutoColdPick pick_gemma4_auto_cold(
    std::size_t rungs, const std::function<std::optional<std::uint64_t>(std::size_t)>& left_bytes,
    std::uint64_t margin);

// The headroom the optional V shadow's admission (and every later fit of the admitted plan) takes
// beside the plan: the ordinary startup headroom plus the reserve the automatic choices made. The
// automatic-context allowance (160 MiB plus 4,096 bytes per resolved token when `auto_context_tokens`
// is nonzero; 0 otherwise) and the auto-cold margin reserve the same free space beyond the headroom
// (unplanned startup growth against the same reading), so the larger one covers the other and they
// never stack. `auto_cold_margin` is 0 without --gemma4-prefill-cold auto.
[[nodiscard]] std::size_t gemma4_shadow_reserve_headroom(std::size_t headroom,
                                                         std::uint32_t auto_context_tokens,
                                                         std::uint64_t auto_cold_margin) noexcept;

struct Gemma4ShadowAdmission {
    std::size_t plain_tokens = 0;   // the pinned plan's resolution
    std::size_t shadow_tokens = 0;  // the shadow plan's resolution
    bool admitted = false;          // the shadow kept at least the pinned resolution
};

// The shadow is optional: take it only when the same automatic/available budget resolves at least
// the context and capacity the pinned path gets. The pinned baseline is resolved under the ordinary
// `headroom`; the automatic reserve (`auto_context_tokens` / `auto_cold_margin`) is applied to the
// shadow candidate alone: as extra automatic headroom for automatic KV capacity, or deducted from
// the candidate's available bytes for explicit KV capacity (which ignores headroom). A tighter
// shadow fit yields 0 tokens and is not admitted; it never refuses the start. A non-admitted shadow
// keeps the pinned in-tile expansion instead of lowering its context, pages or chunk.
[[nodiscard]] Gemma4ShadowAdmission admit_gemma4_value_shadow(
    const KvCapacityPolicy& policy, const SequenceCapacityCurve& plain_curve, std::size_t plain_room,
    const SequenceCapacityCurve& shadow_curve, std::size_t shadow_room, std::size_t headroom,
    std::uint32_t auto_context_tokens, std::uint64_t auto_cold_margin);

// The final real budget lands after admission (parameters and runtime state allocate later): fit
// the admitted shadow one more time beside the reserves the automatic choices made, applying them
// to the candidate exactly as admission does (including explicit KV's available-bytes deduction).
// Returns 0 when the fit fails; a fit below the required tokens hands the start back to the pinned
// curve unconditionally — never an error.
[[nodiscard]] std::size_t fit_gemma4_value_shadow_final(
    const KvCapacityPolicy& policy, const SequenceCapacityCurve& shadow_curve, std::size_t shadow_room,
    std::size_t headroom, std::uint32_t auto_context_tokens, std::uint64_t auto_cold_margin);

// Required facts for resident admission on this platform; zero readings are valid, absent ones are not.
void require_gemma4_resident_readings(const VramSnapshot&);

// Planning uses the same model-aware reservation curve without uploading weights or
// constructing Parameters/Program. A memory refusal populates plan.fits/error.
[[nodiscard]] ConstructedGemma4 construct_gemma4(const EngineOptions& options,
                                               DeviceContext& device, EnginePlan* plan = nullptr);

} // namespace infernix::runtime
