# Gemma 4 attention oracles. Include from tests/ops/tests.cmake
# before infernix_finish_op_families(). Each split arm is a fresh process: temporary switches
# are immutable after their first snapshot. --split 0 selects one segment; --split 1 selects
# the automatic rule. --segments 1..13 forces that many segments through the same switch.
# gemma4_key_only_kv covers the experimental key-only global cache (Gemma4ValueSource::Key);
# gemma4_fp8_ring the opt-in FP8 sliding ring (D256 FP8 K/V, one FP16 scale per row).
foreach(op IN ITEMS gemma4_attention gemma4_fp8_kv gemma4_key_only_kv gemma4_fp8_ring)
  if(op STREQUAL "gemma4_attention")
    set(extension cpp)
  else()
    set(extension cu)
  endif()
  infernix_add_family_op_test(infernix_${op}_test FAMILY gemma4_attention
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.${extension}"
    LIBRARIES infernix_ops)
  list(APPEND infernix_gemma4_attention_oracle_tests infernix_${op}_test)
  foreach(split IN ITEMS 0 1)
    add_test(NAME infernix_${op}_split${split}_test
      COMMAND ${infernix_${op}_test_COMMAND} --split ${split})
    list(APPEND infernix_gemma4_attention_oracle_tests infernix_${op}_split${split}_test)
  endforeach()
endforeach()
set_tests_properties(${infernix_gemma4_attention_oracle_tests} PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK infernix_attention_oracle LABELS gpu
  ENVIRONMENT "INFERNIX_TMP_GEMMA4_ATTN_SPLIT_K=0")

# Manual event benchmark (not a CTest): infernix_ops_gemma4_attention_test gemma4_fp8_kv
# --benchmark --chunks 128,512,640,1024 --histories 8192,32768,131072
# This is 36 cells: four chunks x three histories x bf16/fp8_phase1/fp8_phase2.
# Resource usage and rotating-order samples/medians use stable record names;
# the 128-wide cells also run an independent sampled long-context FP64 oracle.
# A segment sweep runs each family member in a fresh process with --segments N, N=1..13.

# Head-group-packed narrow D512 candidate: one long-context oracle cell. It shares the
# gemma4_attention family executable, so the family's other cases also run through the same build.
# The cell is bounded (131k positions at widths 1 and 3 only; the other widths run at 2k/32k).
infernix_add_family_op_test(infernix_gemma4_attention_packed_test FAMILY gemma4_attention
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_attention_packed.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_gemma4_attention_packed_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK infernix_attention_oracle)

# D512 FP8 stored-V BF16 value shadow: exact payload, permutation/holes/tail, graph replay,
# resource envelope and the short/BF16-QK/Key fallbacks.
infernix_add_family_op_test(infernix_gemma4_attention_v_shadow_test FAMILY gemma4_attention
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gemma4_attention_v_shadow.cpp"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_gemma4_attention_v_shadow_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK infernix_attention_oracle
  ENVIRONMENT "INFERNIX_TMP_GEMMA4_ATTN_SPLIT_K=0")
