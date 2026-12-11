#pragma once

#include "infernix/types.h"

namespace infernix::cli {

// The CLI result report's model elapsed: the model's own time, the vision tower window plus prefill
// plus decode, minus the overlap the owning family reports. A family whose tower window is a subset of
// its prefill calls (GenerationTimings::vision_in_prefill) must not have it counted twice; every other
// family's window is a disjoint phase and is added. The flag is the producer's statement, never
// inferred from the numbers.
inline double model_elapsed_seconds(const infernix::GenerationTimings& timings) {
    const double vision = timings.vision_in_prefill ? 0.0 : timings.vision_seconds;
    return vision + timings.prefill_seconds + timings.decode_seconds;
}

// The vision stage's printed label: the window is the next stage's subset exactly when the producer
// says so, and a disjoint phase otherwise (the label never claims a nesting the family did not state).
inline const char* vision_stage_label(const infernix::GenerationTimings& timings) {
    return timings.vision_in_prefill ? "vision (in prefill)" : "vision";
}

} // namespace infernix::cli
