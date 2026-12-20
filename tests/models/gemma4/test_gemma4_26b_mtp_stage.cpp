// Bounded real 26B-A4B MTP assistant stage oracle harness (GPU, explicit artifact).
//
// Loads the artifact with its assistant, runs the real target text layers on a fixed token prompt with
// the native BF16 K+V / BF16-QK cache, and dumps everything the assistant stage consumes:
//   prompt.i32            the exact token ids fed to the target
//   embed.bin             the native target gather for the last token (post normalizer, BF16)
//   carry.bin             the target final-normed hidden of the last token (BF16)
//   kv-sliding.bin        target layer 28's K/V cache (post-RoPE K, stored V; BF16 planes)
//   kv-global.bin         target layer 29's K/V cache
//   draft_token.i32       native gemma4_draft_step's argmax, absolute query position = last fed index
//   draft_logits.bin      the same step's BF16 [vocab] selecting row (full vocabulary)
//   draft_carry.bin       native draft step's post_projection carry
//   stage.txt             dimensions and the native embedding/assistant policy
//
// INFERNIX_GEMMA4_26B_MTP_ARTIFACT selects the artifact (fallback INFERNIX_GEMMA4_ARTIFACT); absent
// means skip (77). INFERNIX_GEMMA4_26B_MTP_STAGE_OUT names the evidence directory (default:
// gemma4-26b-mtp-stage). The companion gemma4_26b_assistant_stage_oracle.py feeds these exact inputs
// to the pinned Hugging Face assistant and compares the argmax and projected carry.
#include "core/device.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/fp8_row_cublas.h"
#include "infernix/ops/rmsnorm.h"
#include "models/gemma4/execution/draft_forward.h"
#include "models/gemma4/execution/gpu_moe_block.h"
#include "models/gemma4/execution/parameters.h"
#include "models/gemma4/execution/text_forward.h"
#include "models/gemma4/frontend/frontend.h"
#include "models/gemma4/load.h"
#include "models/gemma4/model.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace g4 = infernix::models::gemma4;
using infernix::DeviceBuffer;
using infernix::DeviceContext;
using infernix::DType;
using infernix::Tensor;
using infernix::TokenId;

constexpr std::uint32_t kPage = 64;

void write_file(const fs::path& path, const void* data, std::size_t bytes) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path.string()); }
    stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!stream) { throw std::runtime_error("cannot write " + path.string()); }
}

template <typename T>
void write_vector(const fs::path& path, const std::vector<T>& values) {
    write_file(path, values.data(), values.size() * sizeof(T));
}

std::vector<std::uint16_t> host_bf16(const DeviceBuffer& buffer, std::size_t elements) {
    std::vector<std::uint16_t> out(elements);
    buffer.copy_to_host(out.data(), elements * sizeof(std::uint16_t));
    return out;
}

struct CacheBundle {
    std::vector<std::unique_ptr<DeviceBuffer>> k, v, tables;
    std::vector<Tensor> k_views, v_views, table_views;
    std::vector<g4::Gemma4CacheLayer> layers;
};

std::uint64_t plane_bytes(const g4::Gemma4LayerWeights& layer, std::uint32_t pages) {
    return static_cast<std::uint64_t>(layer.head_dim) * kPage * layer.kv_heads * pages * sizeof(std::uint16_t);
}

CacheBundle make_caches(const g4::execution::Parameters& parameters, std::uint32_t tokens) {
    const std::uint32_t pages = (tokens + kPage - 1U) / kPage;
    CacheBundle bundle;
    const std::size_t count = parameters.layers.size();
    bundle.k.reserve(count);
    bundle.v.reserve(count);
    bundle.tables.reserve(count);
    bundle.k_views.reserve(count);
    bundle.v_views.reserve(count);
    bundle.table_views.reserve(count);
    bundle.layers.reserve(count);
    for (const auto& layer : parameters.layers) {
        const auto bytes = plane_bytes(layer, pages);
        bundle.k.push_back(std::make_unique<DeviceBuffer>(bytes));
        bundle.v.push_back(std::make_unique<DeviceBuffer>(bytes));
        bundle.tables.push_back(std::make_unique<DeviceBuffer>(pages * sizeof(std::int32_t)));
        std::vector<std::int32_t> table(pages);
        for (std::uint32_t page = 0; page < pages; ++page) { table[page] = static_cast<std::int32_t>(page); }
        bundle.tables.back()->copy_from_host(table.data(), table.size() * sizeof(std::int32_t));
        bundle.k_views.emplace_back(bundle.k.back()->p, DType::BF16,
                                    std::initializer_list<std::int32_t>{layer.head_dim, static_cast<std::int32_t>(kPage),
                                                                        layer.kv_heads, static_cast<std::int32_t>(pages)});
        bundle.v_views.emplace_back(bundle.v.back()->p, DType::BF16,
                                    std::initializer_list<std::int32_t>{layer.head_dim, static_cast<std::int32_t>(kPage),
                                                                        layer.kv_heads, static_cast<std::int32_t>(pages)});
        bundle.table_views.emplace_back(bundle.tables.back()->p, DType::I32,
                                        std::initializer_list<std::int32_t>{static_cast<std::int32_t>(pages)});
        g4::Gemma4CacheLayer view;
        view.format = infernix::ops::Gemma4KvFormat::BFloat16;
        view.k_pages = &bundle.k_views.back();
        view.v_pages = &bundle.v_views.back();
        view.block_table = &bundle.table_views.back();
        view.qk_mode = infernix::ops::Gemma4QkMode::BFloat16;
        bundle.layers.push_back(view);
    }
    return bundle;
}

} // namespace

int main() {
    const char* artifact = std::getenv("INFERNIX_GEMMA4_26B_MTP_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { artifact = std::getenv("INFERNIX_GEMMA4_ARTIFACT"); }
    if (artifact == nullptr || *artifact == '\0') {
        std::fprintf(stderr, "SKIP: INFERNIX_GEMMA4_26B_MTP_ARTIFACT is not set\n");
        return 77;
    }
    try {
        const fs::path out = std::getenv("INFERNIX_GEMMA4_26B_MTP_STAGE_OUT") != nullptr
                                 ? fs::path(std::getenv("INFERNIX_GEMMA4_26B_MTP_STAGE_OUT"))
                                 : fs::path("gemma4-26b-mtp-stage");
        fs::create_directories(out);

        DeviceContext device(0);
        infernix::models::LoadOptions load;
        load.speculative = infernix::SpeculativeBackend::Mtp;
        auto model = g4::load_model(artifact, load, device);
        const auto& text = model->config().text;
        if (!text.enable_moe_block || !model->config().mtp.has_value()) {
            throw std::runtime_error("the artifact is not a 26B-A4B text+mtp artifact");
        }
        const auto& assistant = *model->config().mtp;
        if (assistant.kv_source_layers.empty() || assistant.kv_source_layers.size() != 4) {
            throw std::runtime_error("the assistant does not have the four-layer 26B wiring");
        }

        g4::execution::Parameters parameters(*model, device.stream);
        if (!parameters.draft.has_value()) { throw std::runtime_error("the assistant parameters did not bind"); }

        g4::Frontend frontend(model->resources(), {.max_context = 2048});
        std::vector<TokenId> prompt =
            frontend.tokenize_text("The quick brown fox jumps over the lazy dog. MTP stage oracle.");
        if (prompt.size() < 2) { throw std::runtime_error("the stage prompt tokenized shorter than two tokens"); }
        if (prompt.size() > 64) { prompt.resize(64); }
        const std::uint32_t tokens = static_cast<std::uint32_t>(prompt.size());
        const std::uint32_t position = tokens - 1U;

        DeviceBuffer ids_buffer(prompt.size() * sizeof(std::int32_t));
        ids_buffer.copy_from_host(prompt.data(), prompt.size() * sizeof(std::int32_t));
        Tensor ids(ids_buffer.p, DType::I32, {static_cast<std::int32_t>(tokens)});

        std::vector<std::int32_t> positions(tokens);
        for (std::uint32_t i = 0; i < tokens; ++i) { positions[i] = static_cast<std::int32_t>(i); }
        DeviceBuffer position_buffer(positions.size() * sizeof(std::int32_t));
        position_buffer.copy_from_host(positions.data(), positions.size() * sizeof(std::int32_t));
        Tensor position_tensor(position_buffer.p, DType::I32, {static_cast<std::int32_t>(tokens)});

        CacheBundle caches = make_caches(parameters, tokens);

        std::size_t workspace_bytes = text.hidden_size * tokens * sizeof(std::uint16_t) + (64ULL << 20U);
        for (const auto& layer : parameters.layers) {
            workspace_bytes = std::max(workspace_bytes,
                                       g4::gemma4_layer_workspace_bytes(layer, static_cast<int>(tokens)) +
                                           text.hidden_size * tokens * sizeof(std::uint16_t));
        }
        if (parameters.draft) {
            workspace_bytes = std::max(workspace_bytes, g4::gemma4_draft_workspace_bytes(*parameters.draft));
        }
        infernix::WorkspaceArena workspace(workspace_bytes);
        infernix::ops::Fp8RowCublasContext gemm(device.stream);

        std::unique_ptr<g4::gpu::BlockWorkspace> moe;
        if (!parameters.layers.empty() && parameters.layers.front().moe) {
            moe = std::make_unique<g4::gpu::BlockWorkspace>();
            moe->prepare(parameters.layers.front().moe->geometry, parameters.layers.front().intermediate,
                         static_cast<std::int32_t>(tokens), 0);
        }

        DeviceBuffer hidden_buffer(static_cast<std::size_t>(text.hidden_size) * tokens * sizeof(std::uint16_t));
        Tensor hidden(hidden_buffer.p, DType::BF16,
                      {static_cast<std::int32_t>(text.hidden_size), static_cast<std::int32_t>(tokens)});
        g4::gemma4_layers(ids, hidden, parameters.embedding, parameters.layers, caches.layers, position_tensor,
                          gemm, workspace, device.stream, true, nullptr, moe.get());
        CUDA_CHECK(cudaStreamSynchronize(device.stream));

        // The native assistant stem's first half: the target gather of the last fed token.
        DeviceBuffer embed_buffer(static_cast<std::size_t>(text.hidden_size) * sizeof(std::uint16_t));
        Tensor embed(embed_buffer.p, DType::BF16, {static_cast<std::int32_t>(text.hidden_size), 1});
        {
            DeviceBuffer token_buffer(sizeof(std::int32_t));
            const auto last = static_cast<std::int32_t>(prompt.back());
            token_buffer.copy_from_host(&last, sizeof(last));
            Tensor token(token_buffer.p, DType::I32, {1});
            infernix::WorkspaceArena embed_workspace(1ULL << 20U);
            infernix::ops::embedding(token, parameters.embedding.table, parameters.embedding.scale, embed,
                                     device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }

        // carry = final norm of the last fed token's hidden (the assistant's backbone input).
        DeviceBuffer carry_buffer(static_cast<std::size_t>(text.hidden_size) * sizeof(std::uint16_t));
        Tensor carry(carry_buffer.p, DType::BF16, {static_cast<std::int32_t>(text.hidden_size), 1});
        {
            const Tensor last_hidden = hidden.slice(1, static_cast<int>(position), 1);
            const Tensor weight = g4::norm_weight(parameters.final_norm, static_cast<int>(text.hidden_size));
            infernix::ops::rmsnorm(last_hidden, weight, text.rms_norm_eps, false, carry, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }

        // One native assistant step at the absolute last-fed position, reading the target caches.
        DeviceBuffer draft_token_buffer(sizeof(std::int32_t));
        Tensor draft_token(draft_token_buffer.p, DType::I32, {1});
        DeviceBuffer draft_carry_buffer(static_cast<std::size_t>(assistant.backbone_hidden_size) * sizeof(std::uint16_t));
        Tensor draft_carry(draft_carry_buffer.p, DType::BF16,
                           {static_cast<std::int32_t>(assistant.backbone_hidden_size), 1});
        DeviceBuffer draft_logits_buffer(static_cast<std::size_t>(text.vocab_size) * sizeof(std::uint16_t));
        Tensor draft_logits(draft_logits_buffer.p, DType::BF16,
                            {static_cast<std::int32_t>(text.vocab_size), 1});
        {
            DeviceBuffer token_buffer(sizeof(std::int32_t));
            const auto last = static_cast<std::int32_t>(prompt.back());
            token_buffer.copy_from_host(&last, sizeof(last));
            DeviceBuffer pos_buffer(sizeof(std::int32_t));
            const auto at = static_cast<std::int32_t>(position);
            pos_buffer.copy_from_host(&at, sizeof(at));
            Tensor token(token_buffer.p, DType::I32, {1});
            Tensor pos(pos_buffer.p, DType::I32, {1});
            // gemma4_draft_step updates its carry argument in place; keep the target carry as the
            // oracle input and let draft_carry hold the step's output.
            CUDA_CHECK(cudaMemcpyAsync(draft_carry.data, carry.data,
                                       static_cast<std::size_t>(assistant.backbone_hidden_size) * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice, device.stream));
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            workspace.reset();
            g4::gemma4_draft_step(token, pos, draft_carry, draft_token, parameters.embedding, *parameters.draft,
                                  caches.layers, gemm, workspace, device.execution_view(), &draft_logits);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }

        const auto sliding_layer = *text.last_sliding_layer;
        const auto global_layer = *text.last_global_layer;
        const fs::path sliding = out / "kv-sliding.bin";
        const fs::path global = out / "kv-global.bin";
        {
            const auto& layer = parameters.layers[sliding_layer];
            const auto pages = (tokens + kPage - 1U) / kPage;
            const auto bytes = plane_bytes(layer, pages);
            std::vector<std::uint16_t> k(bytes / sizeof(std::uint16_t)), v(k.size());
            caches.k[sliding_layer]->copy_to_host(k.data(), k.size() * sizeof(std::uint16_t));
            caches.v[sliding_layer]->copy_to_host(v.data(), v.size() * sizeof(std::uint16_t));
            std::ofstream stream(sliding, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(k.data()), k.size() * sizeof(std::uint16_t));
            stream.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(std::uint16_t));
        }
        {
            const auto& layer = parameters.layers[global_layer];
            const auto pages = (tokens + kPage - 1U) / kPage;
            const auto bytes = plane_bytes(layer, pages);
            std::vector<std::uint16_t> k(bytes / sizeof(std::uint16_t)), v(k.size());
            caches.k[global_layer]->copy_to_host(k.data(), k.size() * sizeof(std::uint16_t));
            caches.v[global_layer]->copy_to_host(v.data(), v.size() * sizeof(std::uint16_t));
            std::ofstream stream(global, std::ios::binary);
            stream.write(reinterpret_cast<const char*>(k.data()), k.size() * sizeof(std::uint16_t));
            stream.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(std::uint16_t));
        }

        write_vector(out / "prompt.i32", prompt);
        write_vector(out / "embed.bin", host_bf16(embed_buffer, text.hidden_size));
        write_vector(out / "carry.bin", host_bf16(carry_buffer, text.hidden_size));
        {
            const auto all = host_bf16(hidden_buffer, static_cast<std::size_t>(text.hidden_size) * tokens);
            std::vector<std::uint16_t> last(text.hidden_size);
            for (std::size_t d = 0; d < text.hidden_size; ++d) {
                last[d] = all[d * tokens + position];
            }
            write_vector(out / "hidden_last.bin", last);
        }
        write_vector(out / "draft_carry.bin", host_bf16(draft_carry_buffer, assistant.backbone_hidden_size));
        write_vector(out / "draft_logits.bin", host_bf16(draft_logits_buffer, text.vocab_size));
        {
            std::int32_t token = 0;
            draft_token_buffer.copy_to_host(&token, sizeof(token));
            write_file(out / "draft_token.i32", &token, sizeof(token));
        }

        {
            std::ofstream meta(out / "stage.txt", std::ios::trunc);
            if (!meta) { throw std::runtime_error("cannot open stage.txt"); }
            meta << "tokens " << tokens << "\n"
                 << "position " << position << "\n"
                 << "hidden " << text.hidden_size << "\n"
                 << "vocab " << text.vocab_size << "\n"
                 << "embedding_shared " << (model->weights().text.embedding_shared ? 1 : 0) << "\n"
                 << "embed_normalizer " << text.embed_normalizer << "\n"
                 << "assistant_hidden " << assistant.hidden_size << "\n"
                 << "assistant_backbone " << assistant.backbone_hidden_size << "\n"
                 << "sliding_layer " << sliding_layer << "\n"
                 << "sliding_dim " << text.head_dim << "\n"
                 << "sliding_kv " << text.num_key_value_heads << "\n"
                 << "global_layer " << global_layer << "\n"
                 << "global_dim " << text.global_head_dim << "\n"
                 << "global_kv " << text.num_global_key_value_heads << "\n"
                 << "partial_rotary_factor " << text.partial_rotary_factor << "\n"
                 << "prope_rotary_dim " << text.prope_rotary_dim << "\n";
        }

        std::printf("26B MTP stage: artifact %s\n", artifact);
        std::printf("tokens %u position %u; assistant kv sources", tokens, position);
        for (const auto source : assistant.kv_source_layers) { std::printf(" %u", source); }
        std::printf("\ncarry/sliding/global/draft evidence written to %s\n", out.string().c_str());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "26B MTP stage failed: " << error.what() << '\n';
        return 1;
    }
}
