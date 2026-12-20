# Gemma-4 attention and paged append.
# Local RDC exception (upstream infernix_ops_relocatable pattern): the non-RDC D512 FP8
# specializations spill on CUDA 13.5. Kept in its own device-linked archive so it does not
# join infernix_ops' large device link; no unit here asserts !__CUDACC_RDC__ or uses setmaxnreg.
add_library(infernix_gemma4_attention_ops STATIC)
infernix_internal_includes(infernix_gemma4_attention_ops)
infernix_cuda_relocatable_archive(infernix_gemma4_attention_ops)
target_link_libraries(infernix_gemma4_attention_ops PRIVATE
  infernix_core infernix_cuda_runtime CUDA::cuda_driver)
target_link_libraries(infernix_ops PRIVATE infernix_gemma4_attention_ops)
target_sources(infernix_gemma4_attention_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_attention_mma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_attention_mma_d512.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_attention_v_shadow.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_attention_decode_d512.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_attention_decode_d512_packed.cu"
  "${CMAKE_CURRENT_LIST_DIR}/launcher/gemma4_kv_append.cu"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gemma4_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/gemma4_kv_append.cpp"
)
