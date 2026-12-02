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
