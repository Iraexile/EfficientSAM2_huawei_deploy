# the minimum version of CMake.
cmake_minimum_required(VERSION 3.5.0)
project(EfficientSAM2)

set(NATIVERENDER_ROOT_PATH ${CMAKE_CURRENT_SOURCE_DIR})

if(DEFINED PACKAGE_FIND_FILE)
    include(${PACKAGE_FIND_FILE})
endif()

include_directories(${NATIVERENDER_ROOT_PATH}
                    ${NATIVERENDER_ROOT_PATH}/include)

add_library(entry SHARED napi_init.cpp mslite_runner.cpp)
target_link_libraries(entry PUBLIC libace_napi.z.so libmindspore_lite_ndk.so libhilog_ndk.z.so)

# Isolated GPU probe; existing CPU target is unchanged.
get_filename_component(SAM2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(ncnn_DIR "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/cmake/ncnn")
find_package(ncnn CONFIG REQUIRED)
add_library(gpu_probe SHARED gpu_bridge.cpp)
target_link_libraries(gpu_probe PRIVATE ncnn libace_napi.z.so libhilog_ndk.z.so)

# Independent timestamp-enabled diagnostic ncnn. The released gpu_probe stays unchanged.
set(FINE_NCNN_ROOT "${SAM2_ROOT}/pc/structured_memory/gpu_fine_profile/ncnn_source_20261020")
set(FINE_NCNN_BUILD "${FINE_NCNN_ROOT}/build-ohos-arm64")
if(OHOS_ARCH STREQUAL "arm64-v8a")
    add_library(gpu_fine_probe SHARED gpu_fine_bridge.cpp)
    target_include_directories(gpu_fine_probe PRIVATE
        "${FINE_NCNN_ROOT}/src/src"
        "${FINE_NCNN_ROOT}/src/src/layer"
        "${FINE_NCNN_ROOT}/src/src/layer/vulkan"
        "${FINE_NCNN_BUILD}/src"
        "${SAM2_ROOT}/experiments/native")
    target_link_libraries(gpu_fine_probe PRIVATE
        "${FINE_NCNN_BUILD}/src/libncnn.a"
        "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so"
        "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a"
        "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a"
        vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
    set_target_properties(gpu_fine_probe PROPERTIES CXX_VISIBILITY_PRESET hidden)
    target_link_options(gpu_fine_probe PRIVATE "-Wl,--exclude-libs,ALL")
endif()

# Isolated CANN Kit probe; the original MindSpore and Vulkan targets are unchanged.
include_directories("$ENV{DEVECO_SDK_HOME}/default/hms/native/sysroot/usr/include")
add_library(npu_cann_probe SHARED npu_cann_bridge.cpp)
if(OHOS_ARCH STREQUAL "arm64-v8a")
    set(HMS_LIB_ARCH "aarch64-linux-ohos")
elseif(OHOS_ARCH STREQUAL "x86_64")
    set(HMS_LIB_ARCH "x86_64-linux-ohos")
else()
    message(FATAL_ERROR "Unsupported CANN probe architecture: ${OHOS_ARCH}")
endif()
set(HIAI_FOUNDATION "$ENV{DEVECO_SDK_HOME}/default/hms/native/sysroot/usr/lib/${HMS_LIB_ARCH}/libhiai_foundation.so")
target_link_libraries(npu_cann_probe PRIVATE libace_napi.z.so libneural_network_core.so "${HIAI_FOUNDATION}")

# Isolated P2-A raw-Vulkan microbenchmark bridge; existing targets unchanged.
add_library(p2a_probe SHARED p2a_bridge.cpp)
target_link_libraries(p2a_probe PRIVATE vulkan libace_napi.z.so libhilog_ndk.z.so)

# Isolated Phase 3 FP32 online-softmax prototype; historical probes stay unchanged.
set(FA_PHASE3_ROOT "${SAM2_ROOT}/pc/structured_memory/flash_attention/phase3")
set(FA_NCNN_ROOT "${FA_PHASE3_ROOT}/ncnn_src")
set(FA_NCNN_BUILD "${FA_PHASE3_ROOT}/ncnn_build")
if(OHOS_ARCH STREQUAL "arm64-v8a")
    add_library(gpu_fa_probe SHARED "${FA_PHASE3_ROOT}/gpu_fa_bridge.cpp")
    target_include_directories(gpu_fa_probe PRIVATE
        "${FA_PHASE3_ROOT}"
        "${FA_NCNN_ROOT}/src"
        "${FA_NCNN_ROOT}/src/layer"
        "${FA_NCNN_ROOT}/src/layer/vulkan"
        "${FA_NCNN_BUILD}/src"
        "${SAM2_ROOT}/experiments/native")
    target_link_libraries(gpu_fa_probe PRIVATE
        "${FA_NCNN_BUILD}/src/libncnn.a"
        "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so"
        "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a"
        "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a"
        vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
    set_target_properties(gpu_fa_probe PROPERTIES CXX_VISIBILITY_PRESET hidden)
    target_link_options(gpu_fa_probe PRIVATE "-Wl,--exclude-libs,ALL")
    # P3.1 reuses the frozen C0 library; only the independent timing runner changes.
    set(FA_P31_ROOT "${SAM2_ROOT}/pc/structured_memory/flash_attention/phase3_1")
    add_library(gpu_fa_perf_probe SHARED "${FA_P31_ROOT}/gpu_fa_perf_bridge.cpp")
    target_include_directories(gpu_fa_perf_probe PRIVATE
        "${FA_P31_ROOT}"
        "${FA_NCNN_ROOT}/src"
        "${FA_NCNN_ROOT}/src/layer"
        "${FA_NCNN_ROOT}/src/layer/vulkan"
        "${FA_NCNN_BUILD}/src"
        "${SAM2_ROOT}/experiments/native")
    target_link_libraries(gpu_fa_perf_probe PRIVATE
        "${FA_NCNN_BUILD}/src/libncnn.a"
        "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so"
        "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a"
        "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a"
        vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
    set_target_properties(gpu_fa_perf_probe PROPERTIES CXX_VISIBILITY_PRESET hidden)
    target_link_options(gpu_fa_perf_probe PRIVATE "-Wl,--exclude-libs,ALL")
endif()
# Isolated CASM Memory correctness probe.
add_library(casm_memory_probe SHARED "${SAM2_ROOT}/pc/structured_memory_v2/vulkan/app_bridge.cpp")
set_target_properties(casm_memory_probe PROPERTIES CXX_STANDARD 17)
target_compile_options(casm_memory_probe PRIVATE -O2)
target_link_libraries(casm_memory_probe PRIVATE vulkan libace_napi.z.so)

# P4 isolated command instrumentation; original ncnn source/library remain read-only.
if(OHOS_ARCH STREQUAL "arm64-v8a")
add_library(p4_probe SHARED "${SAM2_ROOT}/pc/p4/native/p4_bridge.cpp" "${SAM2_ROOT}/pc/p4/native/command_p4.cpp")
target_include_directories(p4_probe PRIVATE "${SAM2_ROOT}/pc/p4/native" "${FINE_NCNN_ROOT}/src/src" "${FINE_NCNN_ROOT}/src/src/layer" "${FINE_NCNN_ROOT}/src/src/layer/vulkan" "${FINE_NCNN_BUILD}/src" "${SAM2_ROOT}/experiments/native")
target_compile_options(p4_probe PRIVATE -O2)
target_link_libraries(p4_probe PRIVATE "${FINE_NCNN_BUILD}/src/libncnn.a" "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a" vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
set_target_properties(p4_probe PROPERTIES CXX_STANDARD 17 CXX_VISIBILITY_PRESET hidden)
target_link_options(p4_probe PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic")

endif()

if(OHOS_ARCH STREQUAL "arm64-v8a")
add_library(p4_c2_probe SHARED "${SAM2_ROOT}/pc/p4/checkpoint2/native/c2_bridge.cpp" "${SAM2_ROOT}/pc/p4/native/command_p4.cpp")
target_include_directories(p4_c2_probe PRIVATE "${SAM2_ROOT}/pc/p4/native" "${FINE_NCNN_ROOT}/src/src" "${FINE_NCNN_ROOT}/src/src/layer" "${FINE_NCNN_ROOT}/src/src/layer/vulkan" "${FINE_NCNN_BUILD}/src" "${SAM2_ROOT}/experiments/native")
target_compile_options(p4_c2_probe PRIVATE -O2)
target_link_libraries(p4_c2_probe PRIVATE "${FINE_NCNN_BUILD}/src/libncnn.a" "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a" vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
set_target_properties(p4_c2_probe PROPERTIES CXX_STANDARD 17 CXX_VISIBILITY_PRESET hidden)
target_link_options(p4_c2_probe PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic")
endif()
if(OHOS_ARCH STREQUAL "arm64-v8a")
 target_sources(p4_c2_probe PRIVATE "${SAM2_ROOT}/pc/p4/checkpoint2/native/raw_micro.cpp")
endif()

# QK-CF-01 correctness-only Preflight. No legacy calibration, SLM1, GEMM, warmup or measured loops.
if(OHOS_ARCH STREQUAL "arm64-v8a")
set(QK_CF01_ROOT "${SAM2_ROOT}/pc/edgescope_alignment/qk_cf01_preflight")
add_library(qk_cf01_preflight_probe SHARED "${QK_CF01_ROOT}/native/qk_preflight_bridge.cpp" "${SAM2_ROOT}/pc/p4/native/command_p4.cpp")
target_include_directories(qk_cf01_preflight_probe PRIVATE
    "${QK_CF01_ROOT}/native"
    "${SAM2_ROOT}/pc/p4/native"
    "${FINE_NCNN_ROOT}/src/src"
    "${FINE_NCNN_ROOT}/src/src/layer"
    "${FINE_NCNN_ROOT}/src/src/layer/vulkan"
    "${FINE_NCNN_BUILD}/src")
target_compile_options(qk_cf01_preflight_probe PRIVATE -O2)
target_link_libraries(qk_cf01_preflight_probe PRIVATE
    "${FINE_NCNN_BUILD}/src/libncnn.a"
    "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so"
    "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a"
    "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a"
    vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
set_target_properties(qk_cf01_preflight_probe PROPERTIES CXX_STANDARD 17 CXX_VISIBILITY_PRESET hidden)
target_link_options(qk_cf01_preflight_probe PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic")
endif()
