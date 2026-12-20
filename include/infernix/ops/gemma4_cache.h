#pragma once

namespace infernix { struct Tensor; }

namespace infernix::ops {

inline constexpr int kGemma4KvPageTokens = 64;
inline constexpr int kGemma4KvFp8Group = 256;

enum class Gemma4KvFormat { BFloat16, Fp8E4m3Row256 };
enum class Gemma4QkMode { BFloat16, Fp8 };

// Where attention reads V. Stored: the v_pages (and v_scales) planes. Key: there are no V planes;
// a global D512 FP8 layer whose V is its normed raw key without RoPE (Gemma 4's K == V layers) and
// whose key-norm weight is one constant c has V = unrope(K) / c, so readers rebuild V from the K
// codes and scales: dimensions [0, rotary_dim) are pairs (i, i + rotary_dim / 2) turned back by the
// FP32 angle gemma4_qkv_prep applied (position x theta^(-2i/rotary_dim)), every dimension is then
// multiplied by value_scale = 1 / c and rounded once to BF16.
inline constexpr int kGemma4KeyValueRotaryDim = 128;
enum class Gemma4ValueSource { Stored, Key };

// Non-owning view; finalize tensor owners before taking their addresses. BF16 pages are
// [D,64,Hkv,pages]. FP8 pages are U8 [D,64,Hkv,pages] with separate FP16 scales
// [D/256,64,Hkv,pages], one per 256-column group of a row: D512 global layers (two groups per row)
// and the opt-in FP8 D256 sliding rings (one group per row). All planes use the same physical page IDs.
struct Gemma4CacheView {
    Gemma4KvFormat format = Gemma4KvFormat::BFloat16;
    Tensor* k_pages = nullptr;
    Tensor* v_pages = nullptr;
    Tensor* k_scales = nullptr;
    Tensor* v_scales = nullptr;
    const Tensor* block_table = nullptr;
    // Optional BF16 value shadow [D=512,64,Hkv,physical_pages] over the same physical pages as v_pages.
    // Only the D512 tensor-core FP8-QK stored-value path uses it: before the call's attention kernel,
    // gemma4_attention rebuilds every mapped key at or below the call's highest active position from
    // the FP8 codes and per-256 scales, then stages V from this plane instead of expanding in-tile.
    // Null keeps the pinned in-tile expansion. Ignored by every other route (BF16/Key V, D256,
    // window > 0, T < 64), so a caller may attach it for a whole layer catalogue.
    Tensor* v_bf16_pages = nullptr;
    Gemma4QkMode qk_mode = Gemma4QkMode::BFloat16;
    // Gemma4ValueSource::Key only (zero otherwise): 1 / c, the RoPE base and kGemma4KeyValueRotaryDim.
    Gemma4ValueSource value_source = Gemma4ValueSource::Stored;
    float value_scale = 0.0f;
    float rope_theta = 0.0f;
    int rotary_dim = 0;
};

} // namespace infernix::ops
