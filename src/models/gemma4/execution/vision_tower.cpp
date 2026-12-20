#include "models/gemma4/execution/vision_tower.h"

#include "models/gemma4/execution/vision_offload.h"

#include "infernix/ops/geglu.h"
#include "infernix/ops/gemma4_vision_attention.h"
#include "infernix/ops/gemma4_vision_prep.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/vision_pos_embed.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::gemma4::execution {
namespace {

constexpr std::size_t kAlignment = 256;
constexpr std::uint64_t kWord     = sizeof(std::uint16_t);
constexpr std::int32_t kHeads     = 16;

std::size_t align_up(std::size_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

int dim(std::uint64_t value) {
    if (value == 0 || value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Vision tower: dimension is empty or exceeds int32");
    }
    return static_cast<int>(value);
}

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("Vision tower: ") + what); }
}

std::byte* at(std::byte* base, std::size_t offset) { return base + offset; }

Tensor view(std::byte* base, std::size_t offset, DType dtype, std::initializer_list<std::int32_t> shape) {
    return Tensor(at(base, offset), dtype, shape);
}

// A [head_dim, 16, T] view of one head plane of a [column_words, *] buffer: HF's per-token
// head-major layout, with the column stride set so the Op's contiguity check holds for any
// T <= the buffer's columns.
Tensor heads_view(const Tensor& matrix, int D, int T, int column_words) {
    Tensor out(matrix.data, DType::BF16, {D, kHeads, T});
    out.nb[2] = static_cast<std::int64_t>(column_words) * static_cast<std::int64_t>(kWord);
    return out;
}

// BF16 round-to-nearest-even of one float: the representation HF's cos/sin take before the rotate.
float bf16_round(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7F800000U) == 0x7F800000U) { return value; }
    const std::uint32_t low = bits & 0xFFFFU;
    bits >>= 16;
    if (low > 0x8000U || (low == 0x8000U && (bits & 1U) != 0U)) { ++bits; }
    return std::bit_cast<float>(bits << 16);
}

void copy_host(cudaStream_t stream, void* device, const void* host, std::size_t bytes,
               const char* label) {
    if (bytes == 0) { return; }
    const cudaError_t status = cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("vision tower: uploading ") + label + " failed: " +
                                 cudaGetErrorString(status));
    }
}

// One projection: the A16 route of ops::linear for BF16 and Q8, the cuBLAS widening route for an
// FP8 row matrix (ops::linear registers no [1152,4304] FP8 shape).
void project(const Tensor& x, const VisionLinear& w, Tensor& out, WorkspaceArena& arena,
             ops::Fp8RowCublasContext& gemm, cudaStream_t stream) {
    if (w.weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        ops::fp8_row_cublas(x, w.weight, out, gemm, arena, stream);
        return;
    }
    ops::linear(x, w.weight, out, w.policy, arena, stream);
}

std::size_t projection_scratch(const VisionLinearGeometry& g, std::int32_t tokens) {
    if (g.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        return ops::fp8_row_cublas_workspace_bytes(g.n, g.k, tokens);
    }
    return ops::linear_workspace_capacity_bytes(g.qtype, g.n, g.k, g.policy, 1, tokens);
}

std::size_t max_projection_scratch(const VisionTowerGeometry& geometry, std::int32_t max_patches,
                                   std::int32_t total_soft_tokens) {
    std::size_t bytes = projection_scratch(geometry.patch_projection, max_patches);
    bytes = std::max(bytes, projection_scratch(geometry.embedding_projection, total_soft_tokens));
    for (const VisionBlockGeometry& layer : geometry.layers) {
        for (const VisionLinearGeometry* g : {&layer.qkv, &layer.output, &layer.gate_up, &layer.down}) {
            bytes = std::max(bytes, projection_scratch(*g, max_patches));
        }
    }
    return bytes;
}

// One image's 2-D axial RoPE table, [head_dim, patches] FP32, exactly HF's cos/sin operands: the x
// angles occupy [0, head_dim/2) (cos) and [head_dim/2, head_dim) (sin), then the y angles.
std::vector<float> rope_table(const VisionConfig& config, const VisionInput& item) {
    const int tokens = dim(item.patch_count()), half = static_cast<int>(config.head_dim) / 2;
    std::vector<float> table(static_cast<std::size_t>(config.head_dim) * tokens);
    std::vector<float> inv(static_cast<std::size_t>(half / 2));
    for (int i = 0; i < half / 2; ++i) {
        inv[static_cast<std::size_t>(i)] =
            std::pow(config.rope_theta, -2.0F * static_cast<float>(i) / static_cast<float>(half));
    }
    for (int t = 0; t < tokens; ++t) {
        const std::int32_t x = item.positions[static_cast<std::size_t>(2 * t)];
        const std::int32_t y = item.positions[static_cast<std::size_t>(2 * t + 1)];
        require(x >= 0 && y >= 0 && x < item.cols && y < item.rows, "a position lies outside the grid");
        require(static_cast<std::uint32_t>(x) < config.position_embedding_size &&
                    static_cast<std::uint32_t>(y) < config.position_embedding_size,
                "a position exceeds the position table");
        for (int axis = 0; axis < 2; ++axis) {
            const float position = static_cast<float>(axis == 0 ? x : y);
            float* row = table.data() + static_cast<std::size_t>(t) * config.head_dim +
                         static_cast<std::size_t>(axis) * half;
            for (int i = 0; i < half / 2; ++i) {
                const float angle = position * inv[static_cast<std::size_t>(i)];
                row[i]            = bf16_round(std::cos(angle));
                row[half / 2 + i] = bf16_round(std::sin(angle));
            }
        }
    }
    return table;
}

// One image's 3x3 pooling bins over its exact patch grid: bin (py/3, px/3), members in token order.
void pool_bins(const VisionInput& item, std::vector<std::int32_t>& offsets,
               std::vector<std::int32_t>& members) {
    const int tokens = dim(item.patch_count()), tokens_per_axis = item.cols / 3, bins = tokens / 9;
    offsets.assign(static_cast<std::size_t>(bins) + 1, 0);
    members.assign(static_cast<std::size_t>(tokens), 0);
    std::vector<std::int32_t> bin(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) {
        const std::int32_t x = item.positions[static_cast<std::size_t>(2 * t)];
        const std::int32_t y = item.positions[static_cast<std::size_t>(2 * t + 1)];
        bin[static_cast<std::size_t>(t)] = (y / 3) * tokens_per_axis + x / 3;
        ++offsets[static_cast<std::size_t>(bin[static_cast<std::size_t>(t)]) + 1];
    }
    for (int b = 0; b < bins; ++b) {
        require(offsets[static_cast<std::size_t>(b) + 1] == 9, "a pooling bin is incomplete");
        offsets[static_cast<std::size_t>(b) + 1] += offsets[static_cast<std::size_t>(b)];
    }
    std::vector<std::int32_t> next(offsets.begin(), offsets.end() - 1);
    for (int t = 0; t < tokens; ++t) {
        members[static_cast<std::size_t>(
            next[static_cast<std::size_t>(bin[static_cast<std::size_t>(t)])]++)] = t;
    }
}

} // namespace

std::int32_t vision_patches_for_soft_tokens(const VisionConfig& config, std::uint32_t soft_tokens) {
    const std::uint64_t patches = static_cast<std::uint64_t>(soft_tokens) * config.patches_per_token();
    if (patches == 0 || patches > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Vision tower: soft-token budget overflows the patch count");
    }
    return static_cast<std::int32_t>(patches);
}

VisionWorkspace plan_vision_workspace(const VisionConfig& config, const VisionTowerGeometry& geometry,
                                      std::span<const VisionInput> items) {
    require(!items.empty(), "an encode needs at least one image");
    const std::uint64_t hidden = config.hidden_size, inter = config.intermediate_size,
                        head_dim = config.head_dim;
    require(geometry.layers.size() == config.num_hidden_layers, "the weight geometry differs from the config");
    require(geometry.patch_projection.k == static_cast<std::int32_t>(config.patch_pixels) &&
                geometry.patch_projection.n == static_cast<std::int32_t>(hidden),
            "the patch projection geometry differs from the config");
    require(geometry.embedding_projection.n == static_cast<std::int32_t>(config.text_hidden_size) &&
                geometry.embedding_projection.k == static_cast<std::int32_t>(hidden),
            "the embedding projection geometry differs from the config");
    for (const VisionBlockGeometry& layer : geometry.layers) {
        require(layer.qkv.n == static_cast<std::int32_t>(3 * hidden) &&
                    layer.qkv.k == static_cast<std::int32_t>(hidden) &&
                    layer.output.n == static_cast<std::int32_t>(hidden) &&
                    layer.output.k == static_cast<std::int32_t>(kHeads * head_dim) &&
                    layer.gate_up.n == static_cast<std::int32_t>(2 * inter) &&
                    layer.gate_up.k == static_cast<std::int32_t>(hidden) &&
                    layer.down.n == static_cast<std::int32_t>(hidden) &&
                    layer.down.k == static_cast<std::int32_t>(inter),
                "an encoder block's geometry differs from the config");
    }
    VisionWorkspace out;
    std::uint64_t total_pooled = 0;
    for (const VisionInput& item : items) {
        const std::size_t patches = item.patch_count();
        require(item.cols > 0 && item.rows > 0 && item.cols % 3 == 0 && item.rows % 3 == 0,
                "an image's patch grid is empty or not a multiple of the pool size");
        require(item.patches.size() == patches * config.patch_pixels,
                "a patch payload's length disagrees with its grid");
        require(item.positions.size() == patches * 2, "a position payload's length disagrees with its grid");
        out.max_patches = std::max(out.max_patches, dim(patches));
        out.max_soft_tokens = std::max(out.max_soft_tokens, dim(patches / 9));
        total_pooled += patches / 9;
    }
    require(total_pooled <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()),
            "the encode's soft-token count overflows int32");
    out.total_soft_tokens = static_cast<std::int32_t>(total_pooled);
    const std::int32_t P = out.max_patches;
    const std::int32_t S = out.total_soft_tokens;
    const auto add = [&out](std::size_t bytes) {
        out.bytes = align_up(out.bytes);
        const std::size_t offset = out.bytes;
        out.bytes += align_up(std::max<std::size_t>(bytes, 1));
        return offset;
    };
    out.patches        = add(static_cast<std::size_t>(config.patch_pixels) * P * kWord);
    out.positions      = add(static_cast<std::size_t>(P) * 2 * sizeof(std::int32_t));
    out.pos_indices    = add(static_cast<std::size_t>(P) * 4 * sizeof(std::int32_t));
    out.pos_weights    = add(static_cast<std::size_t>(P) * 4 * sizeof(float));
    out.rope           = add(static_cast<std::size_t>(config.head_dim) * P * sizeof(float));
    out.x              = add(static_cast<std::size_t>(hidden) * P * kWord);
    out.norm           = add(static_cast<std::size_t>(hidden) * P * kWord);
    out.attention      = add(static_cast<std::size_t>(hidden) * P * kWord);
    out.qkv            = add(static_cast<std::size_t>(3 * hidden) * P * kWord);
    out.heads          = add(static_cast<std::size_t>(3 * hidden) * P * kWord);
    out.gate_up        = add(static_cast<std::size_t>(2 * inter) * P * kWord);
    out.product        = add(static_cast<std::size_t>(inter) * P * kWord);
    out.attended       = add(static_cast<std::size_t>(hidden) * P * kWord);
    out.projected      = add(static_cast<std::size_t>(hidden) * P * kWord);
    out.pool_offsets   = add(static_cast<std::size_t>(out.max_soft_tokens + 1) * sizeof(std::int32_t));
    out.pool_members   = add(static_cast<std::size_t>(P) * sizeof(std::int32_t));
    out.pooled         = add(static_cast<std::size_t>(hidden) * S * kWord);
    out.pooled_norm    = add(static_cast<std::size_t>(hidden) * S * kWord);
    out.linear_scratch = align_up(out.bytes);
    out.bytes += align_up(std::max<std::size_t>(1, max_projection_scratch(geometry, P, S)));
    return out;
}

void vision_encode(DeviceExecutionView execution, const VisionConfig& config,
                   const VisionParameters& parameters_in, std::span<const VisionInput> items,
                   Tensor& output, const VisionWorkspace& plan, DeviceSpan arena,
                   ops::Fp8RowCublasContext& gemm, cudaStream_t stream,
                   std::span<Tensor> layer_taps, VisionOffloadedTower* offload,
                   VisionDebugTaps* debug) {
    // An offloaded encode reads the staging window (§5); the resident parameters stay the extent
    // and byte source. Byte copies only, so the two routes compute the same bits.
    const VisionParameters& parameters =
        offload != nullptr ? offload->window_parameters() : parameters_in;
    (void)execution;
    require(!items.empty(), "an encode needs at least one image");
    require(arena.data != nullptr && arena.bytes >= plan.bytes, "the workspace is smaller than its plan");
    require(output.dtype == DType::BF16 && output.is_contiguous(), "the output must be contiguous BF16");
    const int H = dim(config.hidden_size), I = dim(config.intermediate_size),
              D = dim(config.head_dim), hidden_text = dim(config.text_hidden_size);
    require(output.ne[0] == hidden_text && output.ne[1] == plan.total_soft_tokens,
            "the output is not [text_hidden, total_soft_tokens]");
    require(parameters.layers.size() == config.num_hidden_layers, "the parameters differ from the config");
    require(layer_taps.empty() || items.size() == 1, "layer taps need exactly one image");
    require(layer_taps.empty() || layer_taps.size() == parameters.layers.size(),
            "layer taps need one entry per encoder layer");

    const int P      = plan.max_patches;
    std::byte* base  = static_cast<std::byte*>(arena.data);
    Tensor patches   = view(base, plan.patches, DType::BF16, {dim(config.patch_pixels), P});
    Tensor positions = view(base, plan.positions, DType::I32, {P, 2});
    Tensor pos_indices = view(base, plan.pos_indices, DType::I32, {4, P});
    Tensor pos_weights = view(base, plan.pos_weights, DType::FP32, {4, P});
    Tensor rope      = view(base, plan.rope, DType::FP32, {D, P});
    Tensor x         = view(base, plan.x, DType::BF16, {H, P});
    Tensor norm      = view(base, plan.norm, DType::BF16, {H, P});
    Tensor attention = view(base, plan.attention, DType::BF16, {H, P});
    Tensor qkv       = view(base, plan.qkv, DType::BF16, {3 * H, P});
    Tensor heads     = view(base, plan.heads, DType::BF16, {3 * H, P});
    Tensor attended_buffer = view(base, plan.attended, DType::BF16, {H, P});
    Tensor projected   = view(base, plan.projected, DType::BF16, {H, P});
    Tensor gate_up   = view(base, plan.gate_up, DType::BF16, {2 * I, P});
    Tensor product   = view(base, plan.product, DType::BF16, {I, P});
    Tensor pool_offsets = view(base, plan.pool_offsets, DType::I32, {plan.max_soft_tokens + 1});
    Tensor pool_members = view(base, plan.pool_members, DType::I32, {P});
    Tensor pooled       = view(base, plan.pooled, DType::BF16, {H, plan.total_soft_tokens});
    Tensor pooled_norm  = view(base, plan.pooled_norm, DType::BF16, {H, plan.total_soft_tokens});
    WorkspaceArena arena_workspace(DeviceSpan{at(base, plan.linear_scratch),
                                              arena.bytes - plan.linear_scratch});

    require(parameters.position_table.ne[0] == H &&
                parameters.position_table.ne[1] ==
                    static_cast<std::int32_t>(2 * config.position_embedding_size),
            "the position table view differs from the config");
    const double gain = std::sqrt(static_cast<double>(H)) /
                        static_cast<double>(config.patches_per_token());

    // One debug-tap copy: contiguous tensors by bytes, the pitched [D,16,T] head views as a
    // 2-D copy into the caller's contiguous [D,16,T] buffer.
    const auto snap = [&](Tensor* tap, const Tensor& source) {
        if (tap == nullptr || tap->data == nullptr) { return; }
        require(tap->dtype == DType::BF16 && tap->numel() == source.numel() &&
                    tap->is_contiguous(),
                "a debug tap has the wrong shape or dtype");
        if (source.is_contiguous()) {
            const cudaError_t status = cudaMemcpyAsync(tap->data, source.data, source.bytes(),
                                                       cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("vision tower: debug tap copy failed: ") +
                                         cudaGetErrorString(status));
            }
            return;
        }
        // One strided trailing dim: the [D,16,T] head views (nb[2]) or a rank-2 column slice
        // (nb[1]). Everything inner is contiguous.
        int strided = -1;
        std::int64_t expected = static_cast<std::int64_t>(kWord);
        for (int i = 0; i < 4; ++i) {
            if (source.ne[i] == 1) { continue; }
            if (source.nb[i] != expected) { strided = i; break; }
            expected *= source.ne[i];
        }
        require(strided == 1 || strided == 2, "a debug tap source has an unexpected layout");
        const std::int64_t inner = strided == 2 ? static_cast<std::int64_t>(source.ne[0]) * source.ne[1]
                                                : source.ne[0];
        const std::int64_t height = strided == 2 ? source.ne[2] : source.ne[1];
        const cudaError_t status = cudaMemcpy2DAsync(
            tap->data, static_cast<std::size_t>(inner) * kWord,
            static_cast<const std::byte*>(source.data),
            static_cast<std::size_t>(source.nb[strided]), static_cast<std::size_t>(inner) * kWord,
            static_cast<std::size_t>(height), cudaMemcpyDeviceToDevice, stream);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("vision tower: debug tap copy failed: ") +
                                     cudaGetErrorString(status));
        }
    };

    std::int32_t pooled_base = 0;
    for (const VisionInput& item : items) {
        const int T = dim(item.patch_count()), tokens = T / 9;
        require(T <= P, "an image exceeds the plan");
        copy_host(stream, positions.data, item.positions.data(),
                  static_cast<std::size_t>(T) * 2 * sizeof(std::int32_t), "positions");
        copy_host(stream, patches.data, item.patches.data(),
                  static_cast<std::size_t>(T) * config.patch_pixels * kWord, "patches");
        {
            const std::vector<float> table = rope_table(config, item);
            copy_host(stream, rope.data, table.data(), table.size() * sizeof(float), "rope table");
        }
        {
            // The op reads controls patch-major: control = patch * 4 + corner. Corners are
            // (x-table, y-table) at weight 1 and two zero-weight padding corners.
            std::vector<std::int32_t> indices(static_cast<std::size_t>(4) * T, 0);
            std::vector<float> weights(static_cast<std::size_t>(4) * T, 0.0F);
            for (int t = 0; t < T; ++t) {
                indices[static_cast<std::size_t>(4 * t)] =
                    item.positions[static_cast<std::size_t>(2 * t)];
                indices[static_cast<std::size_t>(4 * t + 1)] =
                    static_cast<std::int32_t>(config.position_embedding_size) +
                    item.positions[static_cast<std::size_t>(2 * t + 1)];
                weights[static_cast<std::size_t>(4 * t)]     = 1.0F;
                weights[static_cast<std::size_t>(4 * t + 1)] = 1.0F;
            }
            copy_host(stream, pos_indices.data, indices.data(), indices.size() * sizeof(std::int32_t),
                      "position indices");
            copy_host(stream, pos_weights.data, weights.data(), weights.size() * sizeof(float),
                      "position weights");
        }
        {
            std::vector<std::int32_t> offsets, members;
            pool_bins(item, offsets, members);
            copy_host(stream, pool_offsets.data, offsets.data(), offsets.size() * sizeof(std::int32_t),
                      "pool offsets");
            copy_host(stream, pool_members.data, members.data(), members.size() * sizeof(std::int32_t),
                      "pool members");
        }

        // Each image is one pass over the slots: begin() re-queues the prelude (patch projection,
        // position table, std pair) and the first layers; compute waits for the prelude only.
        if (offload != nullptr) { offload->begin(stream); }
        // The patch projection's input scale is its own first Op, in place.
        Tensor item_patches = patches.slice(1, 0, T);
        ops::gemma4_vision_scale_patches(item_patches, item_patches, stream);
        snap(debug != nullptr ? debug->patch_scaled : nullptr, item_patches);
        Tensor x_item = x.slice(1, 0, T);
        project(item_patches, parameters.patch_projection, x_item, arena_workspace, gemm, stream);
        snap(debug != nullptr ? debug->patch_proj : nullptr, x_item);
        ops::vision_pos_embed_add(parameters.position_table, pos_indices.slice(1, 0, T),
                                  pos_weights.slice(1, 0, T), x_item, stream);
        snap(debug != nullptr ? debug->pos_added : nullptr, x_item);

        const auto head_plane = [&](int index) {
            return view(base, plan.heads + static_cast<std::size_t>(index) * H * P * kWord,
                        DType::BF16, {H, P})
                .slice(1, 0, T);
        };
        Tensor q = heads_view(head_plane(0), D, T, H);
        Tensor k = heads_view(head_plane(1), D, T, H);
        Tensor v = heads_view(head_plane(2), D, T, H);

        for (std::size_t layer = 0; layer < parameters.layers.size(); ++layer) {
            if (offload != nullptr) { offload->arrive(layer, stream); }
            const VisionBlockParameters& block = parameters.layers[layer];
            Tensor norm_t      = norm.slice(1, 0, T);
            Tensor attention_t = attention.slice(1, 0, T);
            Tensor gate_up_t   = gate_up.slice(1, 0, T);
            Tensor product_t   = product.slice(1, 0, T);
            // Attention: input norm, fused q/k/v, per-head norms, axial RoPE, unscaled attention.
            const bool tap0 = debug != nullptr && layer == 0;
            ops::rmsnorm(x_item, block.input_norm, config.rms_norm_eps, false, norm_t, stream);
            if (tap0) { snap(debug->input_norm, norm_t); }
            Tensor qkv_t = qkv.slice(1, 0, T);
            project(norm_t, block.qkv, qkv_t, arena_workspace, gemm, stream);
            // The V1 ops read contiguous [D, 16, T] planes; the fused projection writes [3H, T], so
            // each plane moves into its own row-major region (three pitched device copies).
            for (int plane = 0; plane < 3; ++plane) {
                const cudaError_t status = cudaMemcpy2DAsync(
                    at(base, plan.heads) + static_cast<std::size_t>(plane) * H * P * kWord,
                    static_cast<std::size_t>(H) * kWord,
                    at(base, plan.qkv) + static_cast<std::size_t>(plane) * H * kWord,
                    static_cast<std::size_t>(3 * H) * kWord,
                    static_cast<std::size_t>(H) * kWord, static_cast<std::size_t>(T),
                    cudaMemcpyDeviceToDevice, stream);
                if (status != cudaSuccess) {
                    throw std::runtime_error(std::string("vision tower: qkv copy failed: ") +
                                             cudaGetErrorString(status));
                }
            }
            Tensor qn = heads_view(attention_t, D, T, H);      // query norm, rotated in place
            Tensor kn = heads_view(projected.slice(1, 0, T), D, T, H);  // key norm, rotated in place
            Tensor vn = heads_view(norm_t, D, T, H);        // v norm (the input norm is dead)
            if (tap0) { snap(debug->q, q); snap(debug->k, k); snap(debug->v, v); }
            ops::rmsnorm(q, block.query_norm, config.rms_norm_eps, false, qn, stream);
            ops::rmsnorm(k, block.key_norm, config.rms_norm_eps, false, kn, stream);
            ops::gemma4_vision_rmsnorm(v, config.rms_norm_eps, vn, stream);
            if (tap0) { snap(debug->q_normed, qn); snap(debug->k_normed, kn);
                         snap(debug->v_normed, vn); }
            ops::gemma4_vision_axial_rope(rope.slice(1, 0, T), qn, kn, stream);
            if (tap0) { snap(debug->q_rotated, qn); snap(debug->k_rotated, kn); }
            // The attention output aliases the first H rows of the not-yet-written gate/up buffer.
            // Tensor's convention is ne[0]-fastest, so the kernel's token-major bytes ARE the
            // [H, T] tensor x(h,t) = x_bytes[t * H + h] the projection reads; the [D, 16, T] view
            // of the same bytes is exactly the contiguous layout the attention kernel requires.
            Tensor attended_heads = attended_buffer.slice(1, 0, T);
            Tensor attended_3d    = attended_heads.view({D, kHeads, T});
            ops::gemma4_vision_attention(qn, kn, vn, nullptr, attended_3d, stream);
            if (tap0) { snap(debug->attended, attended_3d); }
            Tensor projected_t = projected.slice(1, 0, T);
            project(attended_heads, block.output, projected_t, arena_workspace, gemm, stream);
            if (tap0) { snap(debug->o_projected, projected_t); }
            ops::rmsnorm(projected_t, block.post_attention_norm, config.rms_norm_eps, false, norm_t, stream);
            if (tap0) { snap(debug->post_attn_normed, norm_t); }
            ops::residual_add(norm_t, x_item, stream);
            if (tap0) { snap(debug->attn_residual, x_item); }
            // MLP: pre-FF norm, fused gate/up, the HF gelu boundary, down, post-FF norm.
            ops::rmsnorm(x_item, block.pre_feedforward_norm, config.rms_norm_eps, false, norm_t, stream);
            project(norm_t, block.gate_up, gate_up_t, arena_workspace, gemm, stream);
            ops::geglu(gate_up_t.slice(0, 0, I), gate_up_t.slice(0, I, I), product_t, stream, nullptr,
                       nullptr, ops::GegluVariant::kHfTwoRound);
            project(product_t, block.down, attention_t, arena_workspace, gemm, stream);
            if (tap0) { snap(debug->mlp_out, attention_t); }
            ops::rmsnorm(attention_t, block.post_feedforward_norm, config.rms_norm_eps, false, norm_t,
                         stream);
            ops::residual_add(norm_t, x_item, stream);
            if (tap0) { snap(debug->layer_out, x_item); }
            if (!layer_taps.empty() && layer_taps[layer].data != nullptr) {
                const Tensor& tap = layer_taps[layer];
                require(tap.dtype == DType::BF16 && tap.ne[0] == H && tap.ne[1] == T &&
                            tap.is_contiguous(),
                        "a layer tap is not BF16 [hidden, patches]");
                const cudaError_t status = cudaMemcpyAsync(tap.data, x_item.data, x_item.bytes(),
                                                           cudaMemcpyDeviceToDevice, stream);
                if (status != cudaSuccess) {
                    throw std::runtime_error(std::string("vision tower: tap copy failed: ") +
                                             cudaGetErrorString(status));
                }
            }
            if (offload != nullptr) { offload->retire(layer, stream); }
        }
        // Pool (mean of each 3x3 bin, sqrt(hidden) upscale) and the standardize pair in one Op.
        Tensor pooled_t = pooled.slice(1, pooled_base, tokens);
        ops::gemma4_vision_pool(x_item, pool_offsets.slice(0, 0, tokens + 1),
                                pool_members.slice(0, 0, T), parameters.std_bias,
                                parameters.std_scale, gain, pooled_t, stream);
        pooled_base += tokens;
    }
    // The projector: weightless RMSNorm then Linear(1152 -> text_hidden), every image's rows at once.
    if (offload != nullptr) { offload->finish(stream); }
    ops::gemma4_vision_rmsnorm(pooled, config.rms_norm_eps, pooled_norm, stream);
    project(pooled_norm, parameters.embedding_projection, output, arena_workspace, gemm, stream);
}

} // namespace infernix::models::gemma4::execution
