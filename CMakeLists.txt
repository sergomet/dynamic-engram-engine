cmake_minimum_required(VERSION 3.20)

# Apple Clang ships without OpenMP: point CMake at Homebrew's libomp before
# project() probes the toolchain (see docs/PORTING_APPLE_M4.md, Phase 1).
if(APPLE AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    foreach(_omp_prefix /opt/homebrew/opt/libomp /usr/local/opt/libomp)
        if(EXISTS "${_omp_prefix}/include/omp.h")
            set(OpenMP_ROOT "${_omp_prefix}" CACHE PATH "libomp prefix")
            break()
        endif()
    endforeach()
endif()

project(dynamic_engram_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

# ---------------------------------------------------------------------------
# Target architecture
#   x86_64 : Intel N100 reference build (AVX2 + FMA + F16C + AVX-VNNI + GFNI)
#   arm64  : Apple M4 (NEON + DotProd + I8MM + FP16 + BF16); AVX2 intrinsics are
#            translated by the vendored SIMDe headers, hot kernels use native NEON.
# ---------------------------------------------------------------------------
if(CMAKE_OSX_ARCHITECTURES)
    set(DEE_TARGET_ARCH "${CMAKE_OSX_ARCHITECTURES}")
else()
    set(DEE_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
endif()

set(DEE_WARN_FLAGS -Wall -Wextra -Wpedantic)
# GCC in ISO mode (CMAKE_CXX_EXTENSIONS OFF) never contracts a*b+c into an FMA;
# Clang does by default. Pin it off so arm64 results match the N100 reference.
set(DEE_FP_FLAGS -ffp-contract=off)
set(DEE_EXTRA_INCLUDES "")

if(DEE_TARGET_ARCH MATCHES "^(x86_64|AMD64|amd64)$")
    set(DEE_ARCH_FLAGS -O3 -march=gracemont)
elseif(DEE_TARGET_ARCH MATCHES "^(arm64|aarch64|ARM64)$")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mcpu=apple-m4" DEE_HAS_MCPU_APPLE_M4)
    if(DEE_HAS_MCPU_APPLE_M4)
        set(DEE_ARCH_FLAGS -O3 -mcpu=apple-m4)
    else()
        set(DEE_ARCH_FLAGS -O3 -march=armv8.6-a+fp16+dotprod+i8mm+bf16)
    endif()
    list(APPEND DEE_EXTRA_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/third_party/simde)
    # SIMDe marks its scalar fallbacks with `#pragma clang loop vectorize`; when
    # the optimizer already lowered them to NEON this only produces noise.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list(APPEND DEE_WARN_FLAGS -Wno-pass-failed)
    endif()
else()
    message(FATAL_ERROR "dynamic-engram-engine: unsupported architecture '${DEE_TARGET_ARCH}' (need x86_64 or arm64)")
endif()
message(STATUS "dynamic-engram-engine: arch=${DEE_TARGET_ARCH} flags=${DEE_ARCH_FLAGS}")

set(GRACEMONT_FLAGS ${DEE_ARCH_FLAGS} ${DEE_FP_FLAGS} ${DEE_WARN_FLAGS})

function(dee_add_executable name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE src)
    target_include_directories(${name} SYSTEM PRIVATE ${DEE_EXTRA_INCLUDES})
    target_compile_options(${name} PRIVATE ${GRACEMONT_FLAGS})
    target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)
endfunction()

dee_add_executable(dynamic_engram_cli         tools/dynamic_engram_cli.cpp)
dee_add_executable(dynamic_engram_smoke_test  tests/dynamic_engram_smoke.test.cpp)
dee_add_executable(exp5_deltanet_state_arith  tools/exp5_deltanet_state_arith.cpp)
dee_add_executable(exp5b_qsa_kv_splice        tools/exp5b_qsa_kv_splice.cpp)
dee_add_executable(kernel_parity_test         tests/kernel_parity.test.cpp)

enable_testing()
add_test(NAME dynamic_engram_smoke COMMAND dynamic_engram_smoke_test)
add_test(NAME kernel_parity COMMAND kernel_parity_test)
