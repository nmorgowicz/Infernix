#pragma once

#include <string_view>

namespace infernix::models::gemma4 {

// The text component's raw resources. The byte views borrow the model's Host backing; the
// tokenizer, chat template and output parsing are interpreted by the frontend.
struct TextResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view chat_template_jinja;
    std::string_view generation_config_json;
    // Optional: the checkpoint's sampling presets (text resource sampling.json); empty when absent.
    std::string_view sampling_json;
};

} // namespace infernix::models::gemma4
