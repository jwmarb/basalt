# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/moe_ring.cu src/models/mistral5/kernels/peer.cu
  src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/streams.cu src/models/mistral5/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the indexer's block-scaled mma
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/pack.cpp src/models/mistral5/model.cpp
  src/models/mistral5/dflash2_load.cpp
  src/models/mistral5/session_dflash2_taps.cpp src/models/mistral5/session_dflash2.cpp
  src/models/mistral5/prompt.cpp src/models/mistral5/experts.cpp src/models/mistral5/peer_direct.cpp src/models/mistral5/session.cpp src/models/mistral5/session_decode.cpp
  src/models/mistral5/session_forward.cpp src/models/mistral5/session_mtp.cpp src/models/mistral5/session_batch.cpp src/models/mistral5/session_state.cpp
  src/models/mistral5/session_prompt.cpp src/models/mistral5/memory_plan.cpp
  src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer spec engine_session mistral5_kernels expert_tier tiers session_core kernels
  kernels_cpu prefill_mxfp8 core vision_core dflash2 cublas_library ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity src/models/mistral5/kernels/kernels_parity.cpp
    src/models/mistral5/kernels/bench_mma_peak.cu)
  set_target_properties(mistral5_kernels_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  add_executable(mistral5_sdsa_parity src/models/mistral5/kernels/sdsa_parity.cpp)
  target_include_directories(mistral5_sdsa_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_sdsa_parity PRIVATE mistral5_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_sdsa_parity COMMAND mistral5_sdsa_parity)
  add_executable(mistral5_peer_exchange_parity src/models/mistral5/kernels/peer_exchange_parity.cpp)
  target_include_directories(mistral5_peer_exchange_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_peer_exchange_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_peer_exchange_parity COMMAND mistral5_peer_exchange_parity)
  set_tests_properties(mistral5_peer_exchange_parity PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(mistral5_vision_test src/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  add_executable(mistral5_pass_plan_test src/models/mistral5/pass_plan_test.cpp)
  target_include_directories(mistral5_pass_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_pass_plan_test COMMAND mistral5_pass_plan_test)
  add_executable(mistral5_kv_ensure_test src/models/mistral5/kv_ensure_test.cpp)
  target_include_directories(mistral5_kv_ensure_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_kv_ensure_test COMMAND mistral5_kv_ensure_test)
  add_executable(mistral5_residency_test src/models/mistral5/residency_test.cpp)
  target_include_directories(mistral5_residency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_residency_test COMMAND mistral5_residency_test)
  # what the pack's dflash2 section loads on a mistral5 model: the shared core's parse against this model's geometry (host only)
  add_executable(mistral5_dflash2_load_test tests/models/mistral5/dflash2_load_test.cpp)
  target_link_libraries(mistral5_dflash2_load_test PRIVATE model_file dflash2 warnings)
  basalt_cpu_test(NAME mistral5_dflash2_load_test COMMAND mistral5_dflash2_load_test)
  # the --drafter flag's checks (mtp or dflash2, and the refusals): free of the runtime (host only)
  add_executable(mistral5_dflash2_flags_test tests/models/mistral5/dflash2_flags_test.cpp)
  target_include_directories(mistral5_dflash2_flags_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(mistral5_dflash2_flags_test PRIVATE warnings)
  basalt_cpu_test(NAME mistral5_dflash2_flags_test COMMAND mistral5_dflash2_flags_test)
  add_executable(mistral5_vision_parity src/models/mistral5/vision_parity.cpp)
  target_link_libraries(mistral5_vision_parity PRIVATE model_mistral5)
  # the DFlash 2 tap mapping helper: real pattern -> mixer blocks and the lane layout (host only)
  add_executable(mistral5_dflash2_taps_test tests/models/mistral5/dflash2_taps_test.cpp)
  target_include_directories(mistral5_dflash2_taps_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_dflash2_taps_test PRIVATE model_mistral5 warnings)
  basalt_cpu_test(NAME mistral5_dflash2_taps_test COMMAND mistral5_dflash2_taps_test)
  # a batch draft's peer routing: slots that ask for none take no row, live rows ordered by session id (host only)
  add_executable(mistral5_dflash2_batch_test tests/models/mistral5/dflash2_batch_test.cpp)
  target_include_directories(mistral5_dflash2_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_dflash2_batch_test PRIVATE warnings)
  basalt_cpu_test(NAME mistral5_dflash2_batch_test COMMAND mistral5_dflash2_batch_test)
  # the tap capture through stream_step: decode, prompt GDP, MXFP8 and row paths (GPU)
  add_executable(mistral5_dflash2_tap_parity tests/models/mistral5/dflash2_tap_parity.cpp)
  set_target_properties(mistral5_dflash2_tap_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(mistral5_dflash2_tap_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_dflash2_tap_parity PRIVATE mistral5_kernels model_mistral5 kernels prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_dflash2_tap_parity COMMAND mistral5_dflash2_tap_parity)
endif()
