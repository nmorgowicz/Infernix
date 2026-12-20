#pragma once

// Gemma adaptive MTP drafting (--spec mtp --spec-min-p 0.9). A round stops drafting at the first draft whose raw
// draft-head probability is at or below the floor, keeping that crossing draft, and verifies only the drafts made.
// The probability is P(draft id) under the softmax of the draft head's raw logits over the draft vocabulary (the
// logits the draft argmax reads); it is a function of the drafter alone, never of the target logits or the sampler,
// so the verified output law is the target's for any cut. Only the measured pairs are qualified, floor 0.9 with at
// most six drafts on the resident 26B-A4B and at most three on the dense 31B (explicit only; a bare
// --spec mtp on the 31B stays one fixed draft). Host-only pure functions: the cut and the validity of a confidence
// are unit tested without a device.

#include <cmath>
#include <cstdint>

namespace infernix::models::gemma4 {

// The qualified drafts-per-round ceiling and floor. The floor is accepted as the float --spec-min-p parses its
// text to; no other value, however close, is a different (unmeasured) rule.
inline constexpr std::uint32_t kAdaptiveMtpDraftTokens = 6;       // the 26B-A4B MoE
inline constexpr std::uint32_t kDenseAdaptiveMtpDraftTokens = 3;  // the dense 31B
inline constexpr float kAdaptiveMtpFloor = 0.9F;

[[nodiscard]] inline bool adaptive_mtp_floor_qualified(float floor) noexcept { return floor == kAdaptiveMtpFloor; }

// The qualified drafts-per-round ceiling of a family.
[[nodiscard]] inline constexpr std::uint32_t adaptive_mtp_depth(bool moe) noexcept {
    return moe ? kAdaptiveMtpDraftTokens : kDenseAdaptiveMtpDraftTokens;
}
// Whether a depth is qualified for either family (the Program and the Engine's family-blind validation).
[[nodiscard]] inline constexpr bool adaptive_mtp_depth_qualified(std::uint32_t depth) noexcept {
    return depth == kAdaptiveMtpDraftTokens || depth == kDenseAdaptiveMtpDraftTokens;
}

// The threshold in the log domain; the FP32 log-probability is widened to binary64 and equality crosses.
[[nodiscard]] inline double adaptive_mtp_ln_floor() noexcept { return std::log(0.9); }

[[nodiscard]] inline bool adaptive_mtp_crosses(float log_probability) noexcept {
    return static_cast<double>(log_probability) <= adaptive_mtp_ln_floor();
}

// A usable raw log-probability of an argmax token: finite, not above zero beyond FP32 rounding, and not below the
// uniform floor -ln(vocab) (the argmax is at least as likely as the average token).
[[nodiscard]] inline bool adaptive_mtp_valid(float log_probability, std::uint32_t vocab) noexcept {
    if (!std::isfinite(log_probability) || vocab == 0) { return false; }
    const double value = static_cast<double>(log_probability);
    return value <= 1.0e-4 && value >= -std::log(static_cast<double>(vocab)) - 1.0e-3;
}

} // namespace infernix::models::gemma4
