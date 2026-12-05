#pragma once

// EXPERIMENT-GRADE open/binder for one Gemma 4 26B MoE layer: its routed-expert bank plus the
// high-precision router/norm tensors a block consumes. This is the native side a future loader
// calls; NOTHING in the production loader calls it today, and 26B config/load refuses an
// enable_moe_block artifact before any binding is attempted.
//
// The binder reads objects through the registered Reader (so the layout/byte arithmetic is
// weight_view.cpp's), checks every field against a caller-supplied contract mirroring
// tools/convert/gemma4_experts.py's ExpertBankContract, verifies the packed bank with
// verify_gemma4_expert_bank (scales, padding groups, plane alignment, record tail), verifies each
// object's SHA-256, and only then exposes:
//
//   * the bank's per-expert gate/up/down RowSplit planes (codes, high plane, FP16 scales) as
//     pointers into owned bank bytes, and
//   * router.proj.weight [E,H], router.scale [H], router.per_expert_scale [E] and the three
//     pre/post feed-forward norms [H], as exact BF16 words (the router widens them at runtime).
//
// Every refusal is artifact::ArtifactError and names the object and the disagreeing field/rule.
// There is no activation, router, combine or kernel path here, and no admission change.

#include "artifact/gemma4_expert_bank.h"
#include "artifact/reader.h"
#include "core/weight_view.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace infernix::artifact {

struct Gemma4ObjectContract {
    std::string object;
    // Lowercase SHA-256 of the whole object's bytes. Empty skips the digest check; a non-empty
    // value that is not 64 lowercase hex characters is refused.
    std::string sha256;
};

// The Python ExpertBankContract's admissible fields plus the bank object identity. Geometry,
// record/matrix offsets, group size and the padding receipt are re-derived and compared.
struct Gemma4ExpertBankContract {
    Gemma4ObjectContract object;
    QType format            = QType::BF16;
    QType down_format       = QType::BF16;
    std::uint64_t experts   = 0;
    std::uint64_t hidden    = 0;
    std::uint64_t intermediate = 0;
    std::uint64_t group_size   = 0;
    std::uint64_t bits         = 0;
    std::uint64_t down_group_size = 0;
    std::uint64_t down_bits       = 0;
    std::uint64_t record_bytes  = 0;
    std::uint64_t record_stride = 0;
    std::uint64_t layer_bytes   = 0;
    std::uint64_t gate_offset   = 0;
    std::uint64_t up_offset     = 0;
    std::uint64_t down_offset   = 0;
    std::uint64_t down_k        = 0;
    std::uint64_t down_k_pad    = 0;
    std::uint64_t down_logical_groups = 0;
    std::uint64_t down_padding_groups = 0;
    std::uint64_t padding_groups      = 0;
    std::uint64_t padding_bytes       = 0;
};

struct Gemma4TensorContract {
    Gemma4ObjectContract object;
    std::vector<std::uint64_t> shape;
};

struct Gemma4MoeLayerContract {
    Gemma4ExpertBankContract bank;
    Gemma4TensorContract router_projection;   // [experts, hidden]
    Gemma4TensorContract router_scale;        // [hidden]
    Gemma4TensorContract per_expert_scale;    // [experts]
    Gemma4TensorContract pre_feedforward_norm_2;  // [hidden]
    Gemma4TensorContract post_feedforward_norm_1; // [hidden]
    Gemma4TensorContract post_feedforward_norm_2; // [hidden]
};

// One matrix payload of one expert. `payload` spans exactly plan.payload_bytes and `codes`,
// `high` and `scales` point into it at the plan's plane offsets; `high` is null for Q4.
// group_size and bits are the bank's registered format parameters (32/64 and 4/5); they are carried
// here so a bound matrix is self-describing for a host-tier consumer.
struct Gemma4MatrixBinding {
    RowSplitMatrixPlan plan;
    std::span<const std::byte> payload;
    const std::byte* codes  = nullptr;
    const std::byte* high   = nullptr;
    const std::byte* scales = nullptr;
    std::uint64_t group_size = 0;
    unsigned bits            = 0;
};

struct Gemma4ExpertBinding {
    std::uint64_t expert = 0;
    Gemma4MatrixBinding gate;
    Gemma4MatrixBinding up;
    Gemma4MatrixBinding down;
};

// The three matrix plane views of expert `expert` over an already verified bank. This is the one
// plane derivation `Gemma4MoeLayerBinding::expert` and a direct bank consumer both use; it throws
// ArtifactError for an index outside the bank. It does not re-verify the bytes.
[[nodiscard]] Gemma4ExpertBinding gemma4_expert_planes(
    const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bank,
    std::uint64_t expert);

// Derive and validate the registered geometry from a contract alone: format admission (coarse
// q4_g128/q4_g256 refused for down's non-multiple logical K), rank/width rules, and every
// record/offset/group field. Throws ArtifactError on the first disagreement.
[[nodiscard]] Gemma4ExpertBankGeometry gemma4_bank_contract_geometry(
    const Gemma4ExpertBankContract& contract);

// Contract check plus the structural bank verifier on the exact bytes: length/truncation,
// SHA-256, stored scales, padding groups/bytes and the record tail. Throws ArtifactError.
[[nodiscard]] Gemma4ExpertBankReceipt validate_gemma4_expert_bank_payload(
    const Gemma4ExpertBankGeometry& geometry, std::span<const std::byte> bytes,
    const Gemma4ExpertBankContract& contract);

// Refuse a plane path the registered geometry cannot tile. kA4Residual is A4Planes<G>'s whole
// 128-element K tile and therefore refuses I=704; the A16 K64 limb path admits it structurally.
// This is the existing require_expert_plane_admission rule, not a new registry admission.
void require_gemma4_expert_plane_path(ExpertPlanePath path,
                                      const Gemma4ExpertBankGeometry& geometry);

// Owns the bank and direct-tensor bytes read for one layer and exposes plane/word views. Not
// movable-from across methods' returned spans; the class itself is movable.
class Gemma4MoeLayerBinding {
public:
    Gemma4MoeLayerBinding(const Reader& reader, const Gemma4MoeLayerContract& contract,
                          ExpertPlanePath path = ExpertPlanePath::kA16K64);

    Gemma4MoeLayerBinding(Gemma4MoeLayerBinding&&) noexcept            = default;
    Gemma4MoeLayerBinding& operator=(Gemma4MoeLayerBinding&&) noexcept = default;
    Gemma4MoeLayerBinding(const Gemma4MoeLayerBinding&)                = delete;
    Gemma4MoeLayerBinding& operator=(const Gemma4MoeLayerBinding&)     = delete;

    [[nodiscard]] const Gemma4ExpertBankGeometry& geometry() const noexcept { return geometry_; }
    [[nodiscard]] const Gemma4ExpertBankReceipt& receipt() const noexcept { return receipt_; }
    [[nodiscard]] std::span<const std::byte> bank() const noexcept { return bank_; }

    // BF16 words, little-endian, shape verified at binding.
    [[nodiscard]] std::span<const std::uint16_t> router_projection() const noexcept {
        return router_projection_;
    }
    [[nodiscard]] std::span<const std::uint16_t> router_scale() const noexcept {
        return router_scale_;
    }
    [[nodiscard]] std::span<const std::uint16_t> per_expert_scale() const noexcept {
        return per_expert_scale_;
    }
    [[nodiscard]] std::span<const std::uint16_t> pre_feedforward_norm_2() const noexcept {
        return pre_feedforward_norm_2_;
    }
    [[nodiscard]] std::span<const std::uint16_t> post_feedforward_norm_1() const noexcept {
        return post_feedforward_norm_1_;
    }
    [[nodiscard]] std::span<const std::uint16_t> post_feedforward_norm_2() const noexcept {
        return post_feedforward_norm_2_;
    }

    // The selected expert's three matrix payloads and plane pointers. Throws ArtifactError for an
    // expert outside [0, experts).
    [[nodiscard]] Gemma4ExpertBinding expert(std::uint64_t index) const;

private:
    Gemma4ExpertBankGeometry geometry_;
    Gemma4ExpertBankReceipt receipt_;
    std::vector<std::byte> bank_;
    std::vector<std::uint16_t> router_projection_;
    std::vector<std::uint16_t> router_scale_;
    std::vector<std::uint16_t> per_expert_scale_;
    std::vector<std::uint16_t> pre_feedforward_norm_2_;
    std::vector<std::uint16_t> post_feedforward_norm_1_;
    std::vector<std::uint16_t> post_feedforward_norm_2_;
};

} // namespace infernix::artifact
