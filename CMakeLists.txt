# Copyright (c) 2026, A64Core Contributors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.22)
project(AcAdrenoMetal LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Require LLVM 23 (Core, BitReader, Support, Transforms)
find_package(LLVM REQUIRED CONFIG
  HINTS
    /usr/lib/llvm-23/lib/cmake/llvm
    /opt/homebrew/opt/llvm/lib/cmake/llvm
)
if(NOT LLVM_VERSION_MAJOR EQUAL 23)
  message(FATAL_ERROR "Expected LLVM 23, found LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_DIR}")
endif()
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_DIR}")

llvm_map_components_to_libnames(AC_LLVM_LIBS
  core
  bitreader
  bitwriter
  support
  irreader
  passes
  transformutils
  scalaropts
  instcombine
  ipo
  analysis
)

# Build minimal Mesa NIR + freedreno/ir3 static libraries from third_party/mesa
include(cmake/MesaIr3.cmake)

add_library(ac_adreno_compiler STATIC
  src/compiler/mtlb/AcMetallib.cpp
  src/compiler/air/AcAirModule.cpp
  src/compiler/air/AcAirToNir.cpp
  src/compiler/ir3/AcIr3Compiler.cpp
)
target_include_directories(ac_adreno_compiler PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/src"
  ${LLVM_INCLUDE_DIRS}
)
target_compile_definitions(ac_adreno_compiler PUBLIC ${LLVM_DEFINITIONS_LIST})
target_link_libraries(ac_adreno_compiler PUBLIC
  freedreno_ir3
  ${AC_LLVM_LIBS}
)
if(APPLE)
  if(TARGET zstd::libzstd_shared AND EXISTS "/opt/homebrew/opt/zstd/lib/libzstd.a")
    set_target_properties(zstd::libzstd_shared PROPERTIES
      IMPORTED_LOCATION "/opt/homebrew/opt/zstd/lib/libzstd.a"
    )
  endif()
  target_link_options(ac_adreno_compiler PUBLIC -Wl,-dead_strip -Wl,-dead_strip_dylibs)
endif()

add_library(ac_adreno_hw STATIC
  src/kmd/AcAdrenoKmd.cpp
  src/hw/AcAdrenoPm4.cpp
)
target_link_libraries(ac_adreno_hw PUBLIC ac_adreno_compiler)
if(APPLE)
  target_link_libraries(ac_adreno_hw PUBLIC
    "-framework IOKit"
    "-framework CoreFoundation"
  )
endif()

enable_testing()

# Smoke test: verify Mesa ir3 + LLVM 23 build & link cleanly
add_executable(test_mesa_ir3_smoke tests/test_mesa_ir3_smoke.cpp)
target_link_libraries(test_mesa_ir3_smoke PRIVATE ac_adreno_compiler)
add_test(NAME mesa_ir3_smoke COMMAND test_mesa_ir3_smoke)

# Unit test: metallib archive parser & AIR LLVM 23 preprocessor
add_executable(test_air_loader tests/test_air_loader.cpp)
target_link_libraries(test_air_loader PRIVATE ac_adreno_compiler)
add_test(NAME air_loader COMMAND test_air_loader)

# End-to-end compiler test: AIR -> NIR -> Mesa ir3 -> Adreno A6xx ISA
add_executable(test_air_to_ir3 tests/test_air_to_ir3.cpp)
target_link_libraries(test_air_to_ir3 PRIVATE ac_adreno_compiler)
add_test(NAME air_to_ir3 COMMAND test_air_to_ir3)

# Unit test: A6xx PM4 emitter & descriptor encoding
add_executable(test_pm4_emitter tests/test_pm4_emitter.cpp)
target_link_libraries(test_pm4_emitter PRIVATE ac_adreno_hw)
add_test(NAME pm4_emitter COMMAND test_pm4_emitter)

# Hardware smoke test CLI (also supports --mock on non-macOS hosts)
add_executable(adreno_hw_smoke tests/adreno_hw_smoke.cpp)
target_link_libraries(adreno_hw_smoke PRIVATE ac_adreno_hw)
add_test(NAME hw_smoke_mock COMMAND adreno_hw_smoke --mock)
