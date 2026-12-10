# The vision tower (design §7 V2): its prepared weight views, workspace plan and 27-layer forward,
# plus the pinned-RAM streamed window (--vision-offload, §5).
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_weights.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_tower.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_offload.cpp"
)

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

# One device-routed 26B MoE block: GPU router ids consumed by the device-ID expert dispatch, the
# dense GeGLU branch, the block's norms/combine/final scalar and the caller-owned block workspace
# (docs/maintainer/gemma4-model.md, addendum §9.14). Compiled into the runtime, still uncalled by
# production; the 26B refusal and every admission gate are unchanged.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/gpu_moe_block.cpp"
)

# The prefill layer bank of the 26B dynamic expert-frame tier (--gemma4-prefill-cold): each layer's
# non-resident expert records copied to the device as one contiguous bank, double-buffered on a copy
# stream, with the pinned host copy and the slot table the block's kernels read. Record-neutral bytes;
# it owns no numeric kernel.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/layer_bank.cpp"
)

# The dynamic frame tier's decode/verification miss assist (--gemma4-decode-assist): a narrow call's
# missing experts split by a measured rule between a pinned CPU team (the host A16 contract) and a
# shared device staging area read by the resident dispatch, with the copies overlapping the host work.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/decode_assist.cpp"
)
