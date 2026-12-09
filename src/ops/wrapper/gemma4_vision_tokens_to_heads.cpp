#include "infernix/ops/gemma4_vision_tokens_to_heads.h"
#include "ops/launcher/gemma4_vision_tokens_to_heads.h"

#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

void require_plane(const Tensor& tensor, const char* what) {
    if (tensor.dtype != DType::BF16 || !tensor.is_contiguous() || tensor.data == nullptr ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("gemma4_vision_tokens_to_heads: ") + what +
                                    " must be contiguous BF16 [rows, columns]");
    }
}

} // namespace

void gemma4_vision_tokens_to_heads(const Tensor& token_major, Tensor& head_major,
                                   cudaStream_t stream) {
    require_plane(token_major, "the token-major plane");
    require_plane(head_major, "the head-major plane");
    if (token_major.ne[0] != head_major.ne[1] || token_major.ne[1] != head_major.ne[0]) {
        throw std::invalid_argument("gemma4_vision_tokens_to_heads: the planes disagree");
    }
    detail::gemma4_vision_tokens_to_heads_launch(token_major.data, head_major.data,
                                                 static_cast<int>(token_major.ne[0]),
                                                 static_cast<int>(token_major.ne[1]), stream);
}

} // namespace infernix::ops
