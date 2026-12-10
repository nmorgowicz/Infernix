#include "models/gemma4/execution/layer_bank.h"

#include "core/device.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace infernix::models::gemma4::execution {
namespace {

[[noreturn]] void reject(const std::string& detail) {
    throw std::invalid_argument("gemma4 prefill layer bank: " + detail);
}

std::vector<std::uint32_t> parse_ids(const std::vector<std::string>& words, std::size_t first,
                                     const std::filesystem::path& path, std::uint32_t line,
                                     std::uint32_t experts) {
    std::vector<std::uint32_t> ids;
    ids.reserve(words.size() - first);
    for (std::size_t i = first; i < words.size(); ++i) {
        std::size_t used = 0;
        long long value = 0;
        try {
            value = std::stoll(words[i], &used, 10);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used != words[i].size() || value < 0 || value >= static_cast<long long>(experts)) {
            throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                        std::to_string(line) + ": '" + words[i] +
                                        "' is not an expert id in [0," + std::to_string(experts) + ")");
        }
        ids.push_back(static_cast<std::uint32_t>(value));
    }
    return ids;
}

} // namespace

ColdProfile read_cold_profile(const std::filesystem::path& path, std::uint32_t layers,
                              std::uint32_t experts) {
    std::ifstream input(path);
    if (!input) { reject(path.string() + ": cannot open the cold-expert profile"); }
    ColdProfile profile;
    profile.cold.resize(layers);
    std::vector<std::uint8_t> seen(experts, 0);
    std::string text;
    std::uint32_t line = 0;
    std::uint32_t next_layer = 0;
    bool header = false;
    while (std::getline(input, text)) {
        ++line;
        const auto hash = text.find('#');
        if (hash != std::string::npos) { text.resize(hash); }
        std::istringstream stream(text);
        std::vector<std::string> words;
        for (std::string word; stream >> word;) { words.push_back(std::move(word)); }
        if (words.empty()) { continue; }
        if (!header) {
            if (words.size() != 2 || words[0] != "gemma4-prefill-cold" || words[1] != "1") {
                throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                            std::to_string(line) +
                                            ": expected the 'gemma4-prefill-cold 1' header");
            }
            header = true;
            continue;
        }
        if (words[0] != "layer" || words.size() < 3) {
            throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                        std::to_string(line) +
                                        ": expected 'layer <index> <count> <expert>...'");
        }
        std::size_t used = 0;
        long long index = 0, count = 0;
        try {
            index = std::stoll(words[1], &used, 10);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used != words[1].size() || index < 0 || index >= static_cast<long long>(layers)) {
            throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                        std::to_string(line) + ": bad layer index '" + words[1] + "'");
        }
        if (static_cast<std::uint32_t>(index) != next_layer) {
            throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                        std::to_string(line) + ": layer " + std::to_string(index) +
                                        " is out of order (expected " + std::to_string(next_layer) + ")");
        }
        try {
            count = std::stoll(words[2], &used, 10);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used != words[2].size() || count < 0 || count >= static_cast<long long>(experts) ||
            static_cast<std::size_t>(count) != words.size() - 3) {
            throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                        std::to_string(line) +
                                        ": the count must match the listed ids and leave a home expert");
        }
        auto ids = parse_ids(words, 3, path, line, experts);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (seen[ids[i]] != 0) {
                throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                            std::to_string(line) + ": expert " +
                                            std::to_string(ids[i]) + " is listed twice");
            }
            seen[ids[i]] = 1;
            if (i != 0 && ids[i] <= ids[i - 1]) {
                throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                            std::to_string(line) +
                                            ": expert ids must ascend within a layer");
            }
        }
        for (const auto id : ids) { seen[id] = 0; }
        if (next_layer != 0 && ids.size() != profile.cold.front().size()) {
            throw std::invalid_argument("gemma4 prefill layer bank: " + path.string() + ":" +
                                        std::to_string(line) +
                                        ": every layer must hold the same number of cold experts");
        }
        profile.cold[next_layer] = std::move(ids);
        ++next_layer;
    }
    if (!header || next_layer != layers) {
        reject(path.string() + ": the profile names " + std::to_string(next_layer) + " of " +
               std::to_string(layers) + " routed layers");
    }
    return profile;
}

namespace {

// The routed-layer line count and the first line's cold count of a profile file, without a geometry.
ColdCandidate peek_cold_profile(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) { reject(path.string() + ": cannot open the cold-expert profile"); }
    ColdCandidate out;
    out.path = path;
    bool first = true;
    for (std::string text; std::getline(input, text);) {
        const auto hash = text.find('#');
        if (hash != std::string::npos) { text.resize(hash); }
        std::istringstream stream(text);
        std::string word, index, count;
        if (!(stream >> word) || word != "layer") { continue; }
        if (!(stream >> index >> count)) { reject(path.string() + ": a 'layer' line without a count"); }
        if (first) {
            try {
                out.cold = static_cast<std::uint32_t>(std::stoul(count));
            } catch (const std::exception&) { reject(path.string() + ": bad cold count '" + count + "'"); }
            first = false;
        }
        ++out.layers;
    }
    if (out.layers == 0 || out.cold == 0) { reject(path.string() + ": the profile names no cold experts"); }
    return out;
}

// The rung a directory file name carries: `<anything>cold-<N>.txt` with N one of the 16 GB ladder's levels.
bool ladder_file_level(const std::filesystem::path& path) {
    const std::string name = path.filename().string();
    for (const char* level : {"64", "72", "80"}) {
        const std::string tail = std::string("cold-") + level + ".txt";
        if (name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

std::vector<ColdCandidate> resolve_cold_candidates(const std::string& spec) {
    std::vector<std::filesystem::path> files;
    std::size_t begin = 0;
    while (begin <= spec.size()) {
        const std::size_t end = std::min(spec.find(',', begin), spec.size());
        const std::filesystem::path item = spec.substr(begin, end - begin);
        begin = end + 1;
        if (item.empty()) { continue; }
        std::error_code error;
        if (std::filesystem::is_directory(item, error)) {
            std::vector<std::filesystem::path> found;
            for (const auto& entry : std::filesystem::directory_iterator(item)) {
                if (entry.is_regular_file() && ladder_file_level(entry.path())) { found.push_back(entry.path()); }
            }
            std::sort(found.begin(), found.end());
            files.insert(files.end(), found.begin(), found.end());
        } else {
            files.push_back(item);
        }
    }
    if (files.empty()) { reject("--gemma4-prefill-cold auto names no cold-expert profile (expected a directory of cold-64/72/80 lists or a file list)"); }
    std::vector<ColdCandidate> out;
    for (const auto& file : files) { out.push_back(peek_cold_profile(file)); }
    std::sort(out.begin(), out.end(), [](const ColdCandidate& a, const ColdCandidate& b) { return a.cold < b.cold; });
    for (std::size_t i = 1; i < out.size(); ++i) {
        if (out[i].cold == out[i - 1].cold) {
            reject(out[i].path.string() + " and " + out[i - 1].path.string() + " both name " +
                   std::to_string(out[i].cold) + " cold experts per layer");
        }
        if (out[i].layers != out[0].layers) {
            reject(out[i].path.string() + " names " + std::to_string(out[i].layers) + " routed layers, " +
                   out[0].path.string() + " names " + std::to_string(out[0].layers));
        }
    }
    return out;
}

LayerBank::LayerBank(Config config, std::vector<const std::uint8_t*> banks, ColdProfile profile) {
    if (config.layers == 0 || config.experts == 0) {
        reject("a zero layer or expert axis");
    }
    if (config.record_strides.size() != config.layers ||
        std::any_of(config.record_strides.begin(), config.record_strides.end(),
                    [](std::uint64_t stride) { return stride == 0; })) {
        reject("the record-stride table does not name one positive pitch per layer");
    }
    if (banks.size() != config.layers) { reject("the bank views do not cover every layer"); }
    if (profile.cold.size() != config.layers) { reject("the profile does not cover every layer"); }
    config_ = std::move(config);
    banks_ = std::move(banks);
    cold_ = profile.per_layer();
    if (cold_ == 0) { reject("the profile holds every expert out; at least one home is required"); }
    for (const auto& layer : profile.cold) {
        if (layer.size() != cold_) { reject("the profile's cold counts differ between layers"); }
    }
    for (const auto& bank : banks_) {
        if (bank == nullptr) { reject("a layer has no artifact bank"); }
    }
    max_stride_ = *std::max_element(config_.record_strides.begin(), config_.record_strides.end());
    slab_bytes_ = static_cast<std::uint64_t>(cold_) * max_stride_;
    slot_bytes_ = static_cast<std::uint64_t>(config_.layers) * config_.experts * sizeof(std::int32_t);
    pinned_offsets_.resize(config_.layers, 0);
    pinned_bytes_ = 0;
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
        pinned_offsets_[layer] = pinned_bytes_;
        pinned_bytes_ += static_cast<std::uint64_t>(cold_) * config_.record_strides[layer];
    }
    slabs_ = DeviceBuffer(static_cast<std::size_t>(2 * slab_bytes_));
    slots_ = DeviceBuffer(static_cast<std::size_t>(slot_bytes_));
    pool_expert_.assign(config_.layers, std::vector<std::uint32_t>(cold_, 0xFFFFFFFFU));
    slot_host_.assign(static_cast<std::size_t>(config_.layers) * config_.experts, -1);
    // One pinned allocation holds every layer's slab, so a layer's copy is one contiguous DMA.
    pinned_storage_ = std::make_unique<PinnedHostBuffer>(static_cast<std::size_t>(pinned_bytes_));
    if (pinned_storage_->data() == nullptr || pinned_storage_->size() < pinned_bytes_) {
        throw std::runtime_error("gemma4 prefill layer bank: the pinned cold pool (" +
                                 std::to_string(pinned_bytes_ >> 20) + " MiB) was not allocated");
    }
    stats_.refresh_bytes = 0;
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
        for (std::uint32_t slot = 0; slot < cold_; ++slot) {
            fill_pool_slot(layer, slot, profile.cold[layer][slot]);
        }
    }
    CUDA_CHECK(cudaMemcpy(slots_.p, slot_host_.data(), static_cast<std::size_t>(slot_bytes_),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    const auto make_events = [&](std::vector<cudaEvent_t>& events, const char* what) {
        events.assign(config_.layers, nullptr);
        for (auto& event : events) {
            const cudaError_t status = cudaEventCreate(&event);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("gemma4 prefill layer bank: cannot create the ") +
                                         what + " events");
            }
        }
    };
    make_events(ready_, "ready");
    make_events(release_, "release");
    make_events(copy_start_, "copy-start");
    make_events(wait_begin_, "wait-begin");
    make_events(wait_end_, "wait-end");
    copied_.assign(config_.layers, 0);
    armed_.assign(config_.layers, 0);
    waited_.assign(config_.layers, 0);
}

LayerBank::~LayerBank() {
    if (copy_stream_ != nullptr) { (void)cudaStreamSynchronize(copy_stream_); }
    for (auto* events : {&ready_, &release_, &copy_start_, &wait_begin_, &wait_end_}) {
        for (auto& event : *events) {
            if (event != nullptr) { (void)cudaEventDestroy(event); }
        }
    }
    if (copy_stream_ != nullptr) { (void)cudaStreamDestroy(copy_stream_); }
}

std::uint8_t* LayerBank::slab_base(std::uint32_t layer) const noexcept {
    return static_cast<std::uint8_t*>(slabs_.p) + static_cast<std::size_t>(layer % 2) * slab_bytes_;
}

std::uint8_t* LayerBank::pinned(std::uint32_t layer) const noexcept {
    return static_cast<std::uint8_t*>(pinned_storage_->data()) +
           static_cast<std::size_t>(pinned_offsets_[layer]);
}

void LayerBank::fill_pool_slot(std::uint32_t layer, std::uint32_t slot, std::uint32_t expert) {
    const std::uint64_t stride = config_.record_strides[layer];
    std::memcpy(pinned(layer) + static_cast<std::size_t>(slot) * stride,
                banks_[layer] + static_cast<std::size_t>(expert) * stride,
                static_cast<std::size_t>(stride));
    pool_expert_[layer][slot] = expert;
    stats_.refresh_bytes += stride;
}

bool LayerBank::begin_chunk(const std::int32_t* frame_table, cudaStream_t compute) {
    // A CUDA error left behind by another caller would resurface at the next unchecked call; name
    // it here, before this round's own work, so a latent handle problem cannot hide.
    if (const cudaError_t prior = cudaGetLastError(); prior != cudaSuccess) {
        throw std::runtime_error(std::string("gemma4 prefill layer bank: a prior CUDA error (") +
                                 cudaGetErrorString(prior) + ") reached begin_chunk");
    }
    if (frame_table == nullptr) { ++stats_.rounds_unserved; return false; }
    // Rebuild every layer's cold set from the frame table's snapshot. Slots keep the records they
    // already hold while those experts stay cold, so a decode round's admissions and evictions move
    // only the records that changed.
    std::vector<std::uint32_t> required;
    required.reserve(config_.experts);
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
        required.clear();
        const std::int32_t* frames = frame_table + static_cast<std::size_t>(layer) * config_.experts;
        for (std::uint32_t expert = 0; expert < config_.experts; ++expert) {
            if (frames[expert] < 0) { required.push_back(expert); }
        }
        if (required.size() > cold_) { ++stats_.rounds_unserved; return false; }
        // Keep the slots of experts that are still cold; fill the rest, lowest slot first.
        std::vector<std::uint8_t> taken(required.size(), 0);
        std::vector<std::uint32_t> next_order(cold_, 0xFFFFFFFFU);
        for (std::uint32_t slot = 0; slot < cold_; ++slot) {
            const std::uint32_t held = pool_expert_[layer][slot];
            const auto found = std::find(required.begin(), required.end(), held);
            if (held != 0xFFFFFFFFU && found != required.end()) {
                next_order[slot] = held;
                taken[static_cast<std::size_t>(found - required.begin())] = 1;
            }
        }
        std::size_t next = 0;
        for (std::uint32_t slot = 0; slot < cold_; ++slot) {
            if (next_order[slot] != 0xFFFFFFFFU) { continue; }
            while (next < required.size() && taken[next] != 0) { ++next; }
            if (next == required.size()) { break; }
            taken[next] = 1;
            next_order[slot] = required[next];
            if (pool_expert_[layer][slot] != required[next]) {
                fill_pool_slot(layer, slot, required[next]);
            }
        }
        std::int32_t* table = slot_host_.data() + static_cast<std::size_t>(layer) * config_.experts;
        std::fill(table, table + config_.experts, static_cast<std::int32_t>(-1));
        for (std::uint32_t slot = 0; slot < cold_; ++slot) {
            if (next_order[slot] != 0xFFFFFFFFU) {
                table[next_order[slot]] = static_cast<std::int32_t>(slot);
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(slots_.p, slot_host_.data(), static_cast<std::size_t>(slot_bytes_),
                               cudaMemcpyHostToDevice, compute));
    // Layers 0 and 1 start the pipeline; every later layer's copy is armed by its predecessor. A
    // round that a failure cut short re-arms none of its remaining layers, and acquire() refuses
    // them rather than letting a kernel read a stale slab.
    std::fill(armed_.begin(), armed_.end(), static_cast<std::uint8_t>(0));
    std::fill(waited_.begin(), waited_.end(), static_cast<std::uint8_t>(0));
    for (std::uint32_t layer = 0; layer < config_.layers && layer < 2; ++layer) { enqueue(layer); }
    return true;
}

void LayerBank::finish_chunk() {
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer) {
        // Only events this round recorded are queried: an unrecorded event would set a sticky
        // error that a later unchecked CUDA call in the engine would report as its own.
        if (copied_[layer] != 0) {
            float copy_ms = 0.0F;
            if (cudaEventElapsedTime(&copy_ms, copy_start_[layer], ready_[layer]) == cudaSuccess) {
                stats_.copy_us += static_cast<std::uint64_t>(copy_ms * 1000.0F);
            }
            copied_[layer] = 0;
        }
        if (waited_[layer] != 0) {
            float wait_ms = 0.0F;
            if (cudaEventElapsedTime(&wait_ms, wait_begin_[layer], wait_end_[layer]) ==
                cudaSuccess) {
                stats_.exposed_wait_us += static_cast<std::uint64_t>(wait_ms * 1000.0F);
            }
            ++stats_.waits;
            waited_[layer] = 0;
        }
    }
    (void)cudaGetLastError(); // the queries above are diagnostic; never leave an error behind
    ++stats_.chunks;
}

void LayerBank::acquire(std::uint32_t layer, cudaStream_t compute) {
    if (layer >= config_.layers) { reject("acquire names a layer outside the bank"); }
    if (armed_[layer] == 0) { reject("acquire names a layer whose copy this round never enqueued"); }
    CUDA_CHECK(cudaEventRecord(wait_begin_[layer], compute));
    CUDA_CHECK(cudaStreamWaitEvent(compute, ready_[layer]));
    CUDA_CHECK(cudaEventRecord(wait_end_[layer], compute));
    waited_[layer] = 1;
}

void LayerBank::release(std::uint32_t layer, cudaStream_t compute) {
    if (layer >= config_.layers) { reject("release names a layer outside the bank"); }
    CUDA_CHECK(cudaEventRecord(release_[layer], compute));
    if (layer + 2 < config_.layers) {
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, release_[layer]));
        enqueue(layer + 2);
    }
}

const std::uint8_t* LayerBank::slab(std::uint32_t layer) const noexcept {
    return layer < config_.layers ? slab_base(layer) : nullptr;
}

const std::uint8_t* LayerBank::pinned_record(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (layer >= config_.layers || expert >= config_.experts) { return nullptr; }
    const auto& pool = pool_expert_[layer];
    for (std::uint32_t slot = 0; slot < cold_; ++slot) {
        if (pool[slot] == expert) {
            return pinned(layer) +
                   static_cast<std::size_t>(slot) * config_.record_strides[layer];
        }
    }
    return nullptr;
}

const std::int32_t* LayerBank::slots(std::uint32_t layer) const noexcept {
    return layer < config_.layers
               ? static_cast<const std::int32_t*>(slots_.p) +
                     static_cast<std::size_t>(layer) * config_.experts
               : nullptr;
}

std::uint64_t LayerBank::pitch(std::uint32_t layer) const noexcept {
    return layer < config_.layers ? config_.record_strides[layer] : 0;
}

void LayerBank::enqueue(std::uint32_t layer) {
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(cold_) * config_.record_strides[layer];
    CUDA_CHECK(cudaEventRecord(copy_start_[layer], copy_stream_));
    CUDA_CHECK(cudaMemcpyAsync(slab_base(layer), pinned(layer),
                               static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice,
                               copy_stream_));
    CUDA_CHECK(cudaEventRecord(ready_[layer], copy_stream_));
    copied_[layer] = 1;
    armed_[layer] = 1;
    ++stats_.copies;
    stats_.bytes += bytes;
}

} // namespace infernix::models::gemma4::execution
