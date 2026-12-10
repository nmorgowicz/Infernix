#pragma once

// Gemma 4 instance configuration as recorded by the converter (tools/convert/gemma4.py
// text_config / assistant_config). The mathematics is fixed by this implementation; the config only
// supplies dimensions, RoPE geometry and the MTP assistant's wiring to the target's KV.

#include "models/load_options.h"

#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::gemma4 {

// Sliding-window attention (head_dim, num_key_value_heads, window) or global attention
// (global_head_dim, num_global_key_value_heads, K == V, no window).
enum class LayerKind : std::uint8_t { Sliding, Global };

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_attention_heads     = 0;
    // 26B-A4B: the dense GeGLU branch above plus 128 routed experts of moe_intermediate_size,
    // selected by the router's top-k. `attention_k_eq_v` is the checkpoint's declaration that a
    // global layer stores no value projection; the native text path requires it for MoE.
    bool enable_moe_block          = false;
    bool attention_k_eq_v         = false;
    std::uint32_t num_experts      = 0;
    std::uint32_t moe_intermediate_size = 0;
    std::uint32_t top_k_experts    = 0;
    // Sliding layers (rotated over the whole head) and global layers (rotated over prope_rotary_dim).
    std::uint32_t head_dim                   = 0;
    std::uint32_t global_head_dim            = 0;
    std::uint32_t num_key_value_heads        = 0;
    std::uint32_t num_global_key_value_heads = 0;
    std::vector<LayerKind> layer_types;
    std::uint32_t sliding_window = 0;
    float rms_norm_eps           = 0;
    float final_logit_softcapping = 0;
    // bf16(sqrt(hidden_size)): the forward multiplies the gathered rows by it when the token table is
    // the unscaled one the output head shares (TextWeights::embedding_shared).
    float embed_normalizer = 0;
    float rope_sliding_theta = 0;
    float rope_global_theta  = 0;
    float partial_rotary_factor = 0;
    // Global layers: the proportional RoPE's pairs, moved by the converter onto a contiguous prefix
    // of prope_rotary_dim = 2 * prope_pairs dimensions, rotating with prope_theta_eff.
    std::uint32_t prope_pairs      = 0;
    std::uint32_t prope_rotary_dim = 0;
    float prope_theta_eff          = 0;
    // Global layers whose key norm weight is one constant (layer index -> value); parsed and kept.
    std::map<std::uint32_t, float> global_k_norm_scalar;
    // A GGUF import (tools/convert/gemma4_gguf.py writes global_output_order "source"): global-layer output
    // projections keep their columns in source order (GGUF blocks span prope_perm's runs) and read the
    // attention output through execution::global_output_input_perm.
    bool global_output_source_order = false;
    // Computed from layer_types; empty when the model has no layer of that kind.
    std::optional<std::uint32_t> last_sliding_layer;
    std::optional<std::uint32_t> last_global_layer;

    [[nodiscard]] std::uint32_t head_dim_of(LayerKind kind) const noexcept {
        return kind == LayerKind::Global ? global_head_dim : head_dim;
    }
    [[nodiscard]] std::uint32_t kv_heads_of(LayerKind kind) const noexcept {
        return kind == LayerKind::Global ? num_global_key_value_heads : num_key_value_heads;
    }
    // The window of a sliding layer; 0 (no window) for a global one.
    [[nodiscard]] std::uint32_t window_of(LayerKind kind) const noexcept {
        return kind == LayerKind::Global ? 0 : sliding_window;
    }
    [[nodiscard]] std::uint32_t query_width(LayerKind kind) const noexcept {
        return num_attention_heads * head_dim_of(kind);
    }
    [[nodiscard]] std::uint32_t key_width(LayerKind kind) const noexcept {
        return kv_heads_of(kind) * head_dim_of(kind);
    }
};

// The MTP assistant (component `mtp`, architecture Gemma4Assistant): every layer is query-only and
// attends to the K/V of one target layer, kv_source_layers[i], of its own kind.
struct AssistantConfig {
    std::uint32_t hidden_size          = 0;
    std::uint32_t backbone_hidden_size = 0; // the target's hidden size
    std::uint32_t intermediate_size    = 0;
    std::uint32_t num_hidden_layers    = 0;
    std::uint32_t num_attention_heads  = 0;
    std::uint32_t head_dim                   = 0;
    std::uint32_t global_head_dim            = 0;
    std::uint32_t num_key_value_heads        = 0;
    std::uint32_t num_global_key_value_heads = 0;
    std::vector<LayerKind> layer_types;
    std::vector<std::uint32_t> kv_source_layers; // target layer index per assistant layer
    std::uint32_t sliding_window = 0;
    float rms_norm_eps           = 0;
    std::uint32_t vocab_size     = 0; // the target's
    float rope_sliding_theta     = 0;
    std::uint32_t prope_rotary_dim = 0;
    float prope_theta_eff          = 0;

    [[nodiscard]] std::uint32_t head_dim_of(LayerKind kind) const noexcept {
        return kind == LayerKind::Global ? global_head_dim : head_dim;
    }
    [[nodiscard]] std::uint32_t kv_heads_of(LayerKind kind) const noexcept {
        return kind == LayerKind::Global ? num_global_key_value_heads : num_key_value_heads;
    }
    [[nodiscard]] std::uint32_t window_of(LayerKind kind) const noexcept {
        return kind == LayerKind::Global ? 0 : sliding_window;
    }
    [[nodiscard]] std::uint32_t query_width(LayerKind kind) const noexcept {
        return num_attention_heads * head_dim_of(kind);
    }
};

// The vision tower (component `vision`, model_type gemma4_vision; tools/convert/gemma4.py
// vision_config). Its mathematics is fixed: bias-free RMSNorm sandwich, unscaled 16-head
// attention over head_dim 72, 2-D axial RoPE over 36/36 channels, 3x3 mean pool, standardize,
// weightless norm and one projection into the text hidden size. Pad patches never reach an
// exact-size payload, so every field here describes the real patch grid.
struct VisionConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t text_hidden_size        = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t num_attention_heads     = 0;
    std::uint32_t num_key_value_heads     = 0;
    std::uint32_t head_dim                = 0;
    std::uint32_t patch_size              = 0;
    std::uint32_t patch_pixels            = 0; // 3 * patch_size^2, the patch-row width
    std::uint32_t pooling_kernel_size     = 0;
    std::uint32_t position_embedding_size = 0; // rows per axis of the [2, N, hidden] table
    std::uint32_t default_output_length   = 0; // the checkpoint's soft-token budget (280)
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return num_attention_heads * head_dim; }
    // Patches per soft token (9 at the checkpoint's 3x3 pool).
    [[nodiscard]] std::uint32_t patches_per_token() const noexcept {
        return pooling_kernel_size * pooling_kernel_size;
    }
};

struct Config {
    TextConfig text;
    // The artifact carries an `mtp` component, whether or not this run selects it. The
    // --gemma4-decode-invariant `mtp` default keys on the artifact (see LoadOptions), so a plain
    // decode and the verify forward of the same file must agree on the route; the run's --spec
    // only decides whether the assistant is loaded.
    bool has_mtp_component = false;
    // The artifact carries a `vision` component. --vision needs it; without it the loader refuses rather than
    // run a start whose images would have no tower.
    bool has_vision_component = false;
    // The vision component's declared image budget (default_output_length, 280 in V5's converter); 0 when the
    // artifact has no vision component.
    std::uint32_t vision_default_soft_tokens = 0;
    // Present when the load selects the MTP assistant (LoadOptions::mtp()).
    std::optional<AssistantConfig> mtp;
    // Present when the load selects vision (LoadOptions::vision).
    std::optional<VisionConfig> vision;
};

// Strict parse of the artifact's `text` component and, with LoadOptions::mtp(), its `mtp` component.
// Options Gemma 4 does not implement (the lossless route, other speculative backends, ...) are refused here.
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

} // namespace infernix::models::gemma4
