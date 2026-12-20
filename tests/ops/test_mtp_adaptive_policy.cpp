// Gemma adaptive MTP drafting policy (models/gemma4/program/mtp_adaptive.h): the cut at the 0.9 raw draft
// probability, its equality and ends, the qualified pair's exact float, and the validity check that makes the engine
// reject a nonfinite or out-of-range confidence. Host-only; the engine's per-draft loop is mirrored step for step.
#include "models/gemma4/program/mtp_adaptive.h"
#include "ops/op_family.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace infernix::models::gemma4;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::cerr << "FAIL mtp_adaptive_policy: " << what << '\n'; ++failures; }
}

// The engine's loop (ProgramImpl::adaptive_round): draft i is read after its graph unless it was the last permitted
// one; the first crossing keeps its draft and stops the round.
std::uint32_t drafts_made(const std::vector<float>& lps, std::uint32_t limit) {
    std::uint32_t made = limit;
    for (std::uint32_t i = 0; i < limit; ++i) {
        if (i + 1 == limit) { break; }
        if (adaptive_mtp_crosses(lps[i])) { made = i + 1; break; }
    }
    return made;
}

} // namespace

INFERNIX_OP_TEST(mtp_adaptive_policy) {
    const double ln = std::log(0.9);
    // Equality: the float neighbours of ln(0.9). The first float above the double threshold does not cross; its
    // predecessor does; a float that widens to exactly the threshold would cross (<=).
    float above = static_cast<float>(ln);
    if (static_cast<double>(above) <= ln) { above = std::nextafter(above, 0.0F); }
    const float at_or_below = std::nextafter(above, -std::numeric_limits<float>::infinity());
    expect(!adaptive_mtp_crosses(above) && static_cast<double>(above) > ln, "first float above ln(0.9) must not cross");
    expect(adaptive_mtp_crosses(at_or_below) && static_cast<double>(at_or_below) <= ln,
           "float at or below ln(0.9) must cross");
    expect(!adaptive_mtp_crosses(0.0F), "probability 1 never crosses");
    expect(!adaptive_mtp_crosses(-0.05F), "probability 0.95 does not cross");
    expect(adaptive_mtp_crosses(-0.2F), "probability 0.82 crosses");
    expect(adaptive_mtp_crosses(-12.0F), "a tiny probability crosses");

    // The qualified floor is the one float --spec-min-p parses "0.9" (and "0.90") to; its neighbours and every other
    // value are different, unmeasured rules.
    expect(adaptive_mtp_floor_qualified(static_cast<float>(std::strtod("0.9", nullptr))) &&
               adaptive_mtp_floor_qualified(static_cast<float>(std::strtod("0.90", nullptr))),
           "the parsed 0.9 must be the qualified floor");
    expect(!adaptive_mtp_floor_qualified(std::nextafter(0.9F, 1.0F)) && !adaptive_mtp_floor_qualified(std::nextafter(0.9F, 0.0F)),
           "a float next to 0.9 is not the qualified floor");
    for (const float other : {0.0F, 0.5F, 0.89F, 0.91F, 1.0F}) {
        expect(!adaptive_mtp_floor_qualified(other), "only 0.9 is qualified");
    }
    expect(adaptive_mtp_ln_floor() == ln, "the cut threshold is ln(0.9)");

    // Validity: finite, <= 1e-4, >= -ln(vocab) - 1e-3.
    constexpr std::uint32_t vocab = 262144;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    expect(!adaptive_mtp_valid(nan, vocab) && !adaptive_mtp_valid(inf, vocab) && !adaptive_mtp_valid(-inf, vocab),
           "nonfinite confidences are invalid");
    expect(!adaptive_mtp_valid(0.5F, vocab) && !adaptive_mtp_valid(2.0e-4F, vocab), "positive log-probabilities are invalid");
    expect(adaptive_mtp_valid(0.0F, vocab) && adaptive_mtp_valid(-1.0e-5F, vocab), "zero and rounding noise are valid");
    expect(adaptive_mtp_valid(-12.4766F, vocab), "the uniform floor is valid");
    expect(!adaptive_mtp_valid(-12.48F, vocab) && !adaptive_mtp_valid(-40.0F, vocab), "below the uniform floor is invalid");
    expect(!adaptive_mtp_valid(0.0F, 0), "an empty vocabulary is invalid");
    const std::uint32_t sentinel_bits = 0x7FC0A5A5U;
    expect(!adaptive_mtp_valid(std::bit_cast<float>(sentinel_bits), vocab), "the unwritten sentinel is invalid");

    // The cut. limit 6: first / middle / last / no crossing, keeping the crossing draft.
    const float hi = -0.01F, lo = -0.5F;
    expect(drafts_made({lo, hi, hi, hi, hi, hi}, 6) == 1, "first draft crosses: one draft");
    expect(drafts_made({hi, hi, lo, hi, hi, hi}, 6) == 3, "third draft crosses: three drafts, crossing kept");
    expect(drafts_made({hi, hi, hi, hi, lo, hi}, 6) == 5, "fifth draft crosses: five drafts");
    expect(drafts_made({hi, hi, hi, hi, hi, lo}, 6) == 6, "the last permitted draft is never read: six drafts");
    expect(drafts_made({hi, hi, hi, hi, hi, hi}, 6) == 6, "no crossing: all six");
    expect(drafts_made({lo, lo, lo, lo, lo, lo}, 6) == 1, "every draft crosses: one draft");
    // Shortened tails: the limit caps the round whatever the confidences.
    expect(drafts_made({hi, hi, hi, hi, hi, hi}, 3) == 3, "tail of three, no crossing");
    expect(drafts_made({hi, lo, hi, hi, hi, hi}, 3) == 2, "tail of three, second crosses");
    expect(drafts_made({lo, lo, lo, lo, lo, lo}, 1) == 1, "tail of one is one draft");
    // Equality crosses through the engine's comparison.
    expect(drafts_made({at_or_below, hi, hi, hi, hi, hi}, 6) == 1, "equality crosses at the first draft");
    expect(drafts_made({above, hi, hi, hi, hi, hi}, 6) == 6, "just above the threshold does not cross");
    // The dense 31B's ceiling of three: first / middle / no crossing, and the family depths are exactly 6 and 3.
    expect(drafts_made({lo, hi, hi, hi, hi, hi}, 3) == 1, "dense limit 3: first draft crosses");
    expect(drafts_made({hi, lo, hi, hi, hi, hi}, 3) == 2, "dense limit 3: second draft crosses, kept");
    expect(drafts_made({hi, hi, lo, hi, hi, hi}, 3) == 3, "dense limit 3: the last permitted draft is never read");
    expect(drafts_made({hi, hi, hi, hi, hi, hi}, 3) == 3, "dense limit 3: no crossing");
    expect(adaptive_mtp_depth(true) == 6 && adaptive_mtp_depth(false) == 3, "the qualified depths are 6 and 3");
    for (std::uint32_t depth = 0; depth <= 8; ++depth) {
        expect(adaptive_mtp_depth_qualified(depth) == (depth == 3 || depth == 6), "only depths 3 and 6 are qualified");
    }

    std::cout << (failures ? "FAIL" : "OK") << " mtp_adaptive_policy\n";
    return failures ? 1 : 0;
}
