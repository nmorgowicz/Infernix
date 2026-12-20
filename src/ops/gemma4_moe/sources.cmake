# GPU execution of one routed Gemma 4 26B expert over the registered gemma4_expert_rs_k64_v1
# RowSplit bank planes (non-RDC archive infernix_gemma4_ops; docs/maintainer/gemma4-model.md).
# The kernels are self-contained: only canonical_math.h and the IMAD.WIDE instruction are shared.
target_sources(infernix_gemma4_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/rowsplit_a16_expert.cu"
  "${CMAKE_CURRENT_LIST_DIR}/grouped_dispatch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/moe_block.cu"
)
