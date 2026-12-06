# Copyright (c) 2026, A64Core Contributors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.22)
project(AcAdrenoMetal LANGUAGES C CXX)
if(APPLE)
  enable_language(OBJCXX)
endif()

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
  linker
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

if(APPLE)
  option(AC_BUILD_METAL_BUNDLE "Build macOS AcAdrenoMetal.bundle plugin and Metal API smoke CLI" ON)

  if(AC_BUILD_METAL_BUNDLE)
    add_library(AcAdrenoMetal MODULE
      src/metal/AcAdrenoMetalDevice.mm
      src/metal/AcAdrenoMetalResource.mm
      src/metal/AcAdrenoMetalPipeline.mm
      src/metal/AcAdrenoMetalCommand.mm
      src/metal/AcAdrenoMetalEncoders.mm
    )
    set_target_properties(AcAdrenoMetal PROPERTIES
      BUNDLE TRUE
      BUNDLE_EXTENSION "bundle"
      PREFIX ""
      MACOSX_BUNDLE_INFO_PLIST "${CMAKE_SOURCE_DIR}/src/metal/Info.plist"
    )
    target_compile_options(AcAdrenoMetal PRIVATE
      -fobjc-arc
      -Wno-deprecated-declarations
      -Wno-protocol
      -Wno-objc-protocol-property-synthesis
    )
    target_link_libraries(AcAdrenoMetal PRIVATE
      ac_adreno_hw
      "-framework Foundation"
      "-framework Metal"
      "-framework IOSurface"
      "-framework IOKit"
      "-framework CoreFoundation"
    )
    target_link_options(AcAdrenoMetal PRIVATE
      -Wl,-dead_strip
      -Wl,-dead_strip_dylibs
      -Wl,-exported_symbol,_OBJC_CLASS_$_AcAdrenoMetal*
      -Wl,-exported_symbol,_OBJC_METACLASS_$_AcAdrenoMetal*
      -Wl,-U,_OBJC_CLASS_$__MTLDevice
      -Wl,-U,_OBJC_METACLASS_$__MTLDevice
      -Wl,-U,_OBJC_CLASS_$__MTLCommandQueue
      -Wl,-U,_OBJC_METACLASS_$__MTLCommandQueue
      -Wl,-U,_OBJC_CLASS_$__MTLCommandBuffer
      -Wl,-U,_OBJC_METACLASS_$__MTLCommandBuffer
      -Wl,-U,_OBJC_CLASS_$__MTLCommandEncoder
      -Wl,-U,_OBJC_METACLASS_$__MTLCommandEncoder
      -Wl,-U,_OBJC_CLASS_$__MTLResource
      -Wl,-U,_OBJC_METACLASS_$__MTLResource
      -Wl,-U,_OBJC_CLASS_$__MTLRenderPipelineState
      -Wl,-U,_OBJC_METACLASS_$__MTLRenderPipelineState
      -Wl,-U,_OBJC_CLASS_$__MTLComputePipelineState
      -Wl,-U,_OBJC_METACLASS_$__MTLComputePipelineState
      -Wl,-U,_OBJC_CLASS_$__MTLSamplerState
      -Wl,-U,_OBJC_METACLASS_$__MTLSamplerState
      -Wl,-U,_OBJC_CLASS_$__MTLDepthStencilState
      -Wl,-U,_OBJC_METACLASS_$__MTLDepthStencilState
      -Wl,-U,_OBJC_CLASS_$__MTLFence
      -Wl,-U,_OBJC_METACLASS_$__MTLFence
      -Wl,-U,_OBJC_CLASS_$__MTLObjectWithLabel
      -Wl,-U,_OBJC_METACLASS_$__MTLObjectWithLabel
      -Wl,-U,_OBJC_CLASS_$__MTLFunction
      -Wl,-U,_OBJC_METACLASS_$__MTLFunction
      -Wl,-U,_OBJC_CLASS_$_MTLTargetDeviceArchitecture
      -Wl,-U,_OBJC_METACLASS_$_MTLTargetDeviceArchitecture
    )

    set(SMOKE_METAL_SRC "${CMAKE_SOURCE_DIR}/tests/smoke_shaders.metal")
    set(SMOKE_AIR_OUT "${CMAKE_BINARY_DIR}/smoke_shaders.air")
    set(SMOKE_METALLIB_OUT "${CMAKE_BINARY_DIR}/smoke_shaders.metallib")
    set(SMOKE_METALLIB_HDR "${CMAKE_BINARY_DIR}/smoke_metallib_data.h")

    add_custom_command(
      OUTPUT "${SMOKE_METALLIB_HDR}"
      COMMAND xcrun -sdk macosx metal -c "${SMOKE_METAL_SRC}" -o "${SMOKE_AIR_OUT}"
      COMMAND xcrun -sdk macosx metallib "${SMOKE_AIR_OUT}" -o "${SMOKE_METALLIB_OUT}"
      COMMAND python3 -c "import sys; d=open(sys.argv[1],'rb').read(); open(sys.argv[2],'w').write('static const unsigned char kSmokeMetallibData[] = {' + ','.join(str(b) for b in d) + '};\n')" "${SMOKE_METALLIB_OUT}" "${SMOKE_METALLIB_HDR}"
      DEPENDS "${SMOKE_METAL_SRC}"
      COMMENT "Compiling smoke_shaders.metal to embedded AIR metallib"
      VERBATIM
    )

    add_executable(metal_api_smoke
      tests/metal_api_smoke.mm
      "${SMOKE_METALLIB_HDR}"
    )
    target_include_directories(metal_api_smoke PRIVATE "${CMAKE_BINARY_DIR}")
    target_compile_options(metal_api_smoke PRIVATE
      -fobjc-arc
      -Wno-deprecated-declarations
      -Wno-protocol
      -Wno-objc-protocol-property-synthesis
    )
    target_link_libraries(metal_api_smoke PRIVATE
      "-framework Foundation"
      "-framework Metal"
      "-framework IOSurface"
    )

    set(CTS_METAL_SRC "${CMAKE_SOURCE_DIR}/tests/cts_shaders.metal")
    set(CTS_AIR_OUT "${CMAKE_BINARY_DIR}/cts_shaders.air")
    set(CTS_METALLIB_OUT "${CMAKE_BINARY_DIR}/cts_shaders.metallib")
    set(CTS_METALLIB_HDR "${CMAKE_BINARY_DIR}/cts_metallib_data.h")

    add_custom_command(
      OUTPUT "${CTS_METALLIB_HDR}"
      COMMAND xcrun -sdk macosx metal -c "${CTS_METAL_SRC}" -o "${CTS_AIR_OUT}"
      COMMAND xcrun -sdk macosx metallib "${CTS_AIR_OUT}" -o "${CTS_METALLIB_OUT}"
      COMMAND python3 -c "import sys; d=open(sys.argv[1],'rb').read(); open(sys.argv[2],'w').write('static const unsigned char kCtsMetallibData[] = {' + ','.join(str(b) for b in d) + '};\n')" "${CTS_METALLIB_OUT}" "${CTS_METALLIB_HDR}"
      DEPENDS "${CTS_METAL_SRC}"
      COMMENT "Compiling cts_shaders.metal to embedded AIR metallib"
      VERBATIM
    )

    add_executable(ac_metal_cts
      tests/ac_metal_cts.mm
      "${CTS_METALLIB_HDR}"
    )
    target_include_directories(ac_metal_cts PRIVATE "${CMAKE_BINARY_DIR}")
    target_compile_options(ac_metal_cts PRIVATE
      -fobjc-arc
      -Wno-deprecated-declarations
      -Wno-protocol
      -Wno-objc-protocol-property-synthesis
    )
    target_link_libraries(ac_metal_cts PRIVATE
      "-framework Foundation"
      "-framework Metal"
      "-framework IOSurface"
      "-framework CoreImage"
      "-framework CoreGraphics"
      "-framework CoreText"
      "-framework QuartzCore"
    )
  endif()
endif()
