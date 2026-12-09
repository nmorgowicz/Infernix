# Gemma-4 vision encoder ops (non-RDC archive infernix_gemma4_ops; see CMakeLists.txt).
# The attention kernel is self-contained in its .cuh; every translation unit here has a host
# launcher and calls no device code defined in another translation unit.
target_sources(infernix_gemma4_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_vision_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_vision_prep.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_vision_tokens_to_heads.cu"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gemma4_vision_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gemma4_vision_prep.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gemma4_vision_tokens_to_heads.cpp"
)
