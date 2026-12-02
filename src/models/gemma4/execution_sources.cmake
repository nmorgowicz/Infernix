target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/draft_forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/text_forward.cpp"
)

# Host-tier CPU execution of one routed expert from a bound gemma4_expert_rs_k64_v1 bank
# (docs/maintainer/gemma4-model.md, addendum §9.12). Compiled into the runtime that a future
# host-expert tier links; the loader library (infernix_model_loading) does not link this target.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/host_expert.cpp"
)

# GPU RowSplit A16 GeGLU expert operator over a bound gemma4_expert_rs_k64_v1 bank
# (docs/maintainer/gemma4-model.md, addendum §9.10-§9.12). The kernels are in the non-RDC
# infernix_gemma4_ops archive; this adapter owns the per-geometry device workspace. No production
# caller: the 26B config refusal, the absent ExpertShape{2816,704} and the SwiGLU-only
# gate_admitted stay in force.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/gpu_expert.cpp"
)
