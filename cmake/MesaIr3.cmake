# Copyright (c) 2026, A64Core Contributors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Builds the minimal Mesa compiler static libraries (util, compiler, isaspec,
# nir, freedreno_common, ir3encode, ir3decode, freedreno_ir3) directly from
# the unmodified third_party/mesa Git submodule.

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(MESA_DIR "${CMAKE_SOURCE_DIR}/third_party/mesa")
set(MESA_GEN "${CMAKE_BINARY_DIR}/mesa_gen")

if(NOT EXISTS "${MESA_DIR}/src/freedreno/ir3/ir3_compiler.c")
  message(FATAL_ERROR "third_party/mesa submodule is missing. Run: git submodule update --init --recursive")
endif()

# Create generated directory tree
file(MAKE_DIRECTORY
  "${MESA_GEN}/src"
  "${MESA_GEN}/src/util"
  "${MESA_GEN}/src/util/format"
  "${MESA_GEN}/src/compiler"
  "${MESA_GEN}/src/compiler/nir"
  "${MESA_GEN}/src/freedreno/registers"
  "${MESA_GEN}/src/freedreno/registers/adreno"
  "${MESA_GEN}/src/freedreno/common"
  "${MESA_GEN}/src/freedreno/isa"
  "${MESA_GEN}/src/freedreno/ir3"
)

# Minimal git_sha1.h and ir3_parser stub (avoids bison/flex dependency; we compile NIR, never text ir3 asm)
file(WRITE "${MESA_GEN}/src/git_sha1.h" "#define MESA_GIT_SHA1 \"\"\n")
file(WRITE "${MESA_GEN}/src/freedreno/ir3/ir3_parser.h"
  "#ifndef IR3_PARSER_H_\n#define IR3_PARSER_H_\n#include <stdio.h>\nstruct ir3;\nstruct ir3_shader_variant;\nstruct ir3_kernel_info;\nstruct ir3 *ir3_parse(struct ir3_shader_variant *v, struct ir3_kernel_info *k, FILE *f);\n#endif\n"
)
file(WRITE "${MESA_GEN}/src/freedreno/ir3/ir3_parser_stub.c"
  "#include \"ir3_parser.h\"\n"
  "#include <stdbool.h>\n"
  "struct ir3_compiler;\n"
  "struct ir3_shader;\n"
  "struct nir_shader;\n"
  "struct ir3 *ir3_parse(struct ir3_shader_variant *v, struct ir3_kernel_info *k, FILE *f) { (void)v; (void)k; (void)f; return NULL; }\n"
  "void ir3_disk_cache_init(struct ir3_compiler *c) { (void)c; }\n"
  "void ir3_disk_cache_init_shader_key(struct ir3_compiler *c, struct ir3_shader *s) { (void)c; (void)s; }\n"
  "bool ir3_disk_cache_retrieve(struct ir3_shader *s, struct ir3_shader_variant *v) { (void)s; (void)v; return false; }\n"
  "void ir3_disk_cache_store(struct ir3_shader *s, struct ir3_shader_variant *v) { (void)s; (void)v; }\n"
)

# Helper to run a Python generator and capture stdout into an output file
function(mesa_gen_capture OUT_FILE)
  cmake_parse_arguments(ARG "" "" "COMMAND;DEPENDS" ${ARGN})
  add_custom_command(
    OUTPUT "${OUT_FILE}"
    COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${MESA_DIR}/src/compiler/nir:${MESA_DIR}/src/compiler/isaspec
      ${Python3_EXECUTABLE} ${ARG_COMMAND} > "${OUT_FILE}"
    DEPENDS ${ARG_DEPENDS}
    VERBATIM
  )
endfunction()

# Helper to run a Python generator that writes directly to an output file
function(mesa_gen_direct)
  cmake_parse_arguments(ARG "" "" "OUTPUTS;COMMAND;DEPENDS" ${ARGN})
  add_custom_command(
    OUTPUT ${ARG_OUTPUTS}
    COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${MESA_DIR}/src/compiler/nir:${MESA_DIR}/src/compiler/isaspec
      ${Python3_EXECUTABLE} ${ARG_COMMAND}
    DEPENDS ${ARG_DEPENDS}
    VERBATIM
  )
endfunction()

# ============================================================================
# 1. src/util generated files
# ============================================================================
set(U_FORMAT_GEN_H   "${MESA_GEN}/src/util/format/u_format_gen.h")
set(U_FORMAT_PACK_H  "${MESA_GEN}/src/util/format/u_format_pack.h")
set(U_FORMAT_TABLE_C "${MESA_GEN}/src/util/format/u_format_table.c")
set(U_FORMAT_DEPS
  "${MESA_DIR}/src/util/format/u_format_table.py"
  "${MESA_DIR}/src/util/format/u_format.yaml"
  "${MESA_DIR}/src/util/format/u_format_pack.py"
  "${MESA_DIR}/src/util/format/u_format_parse.py"
)

mesa_gen_capture("${U_FORMAT_GEN_H}"
  COMMAND "${MESA_DIR}/src/util/format/u_format_table.py" "${MESA_DIR}/src/util/format/u_format.yaml" --enums
  DEPENDS ${U_FORMAT_DEPS}
)
mesa_gen_capture("${U_FORMAT_PACK_H}"
  COMMAND "${MESA_DIR}/src/util/format/u_format_table.py" "${MESA_DIR}/src/util/format/u_format.yaml" --header
  DEPENDS ${U_FORMAT_DEPS}
)
mesa_gen_capture("${U_FORMAT_TABLE_C}"
  COMMAND "${MESA_DIR}/src/util/format/u_format_table.py" "${MESA_DIR}/src/util/format/u_format.yaml"
  DEPENDS ${U_FORMAT_DEPS}
)

set(FORMAT_SRGB_C "${MESA_GEN}/src/util/format_srgb.c")
mesa_gen_capture("${FORMAT_SRGB_C}"
  COMMAND "${MESA_DIR}/src/util/format_srgb.py"
  DEPENDS "${MESA_DIR}/src/util/format_srgb.py"
)

set(SHADER_STATS_H "${MESA_GEN}/src/util/shader_stats.h")
mesa_gen_capture("${SHADER_STATS_H}"
  COMMAND "${MESA_DIR}/src/util/process_shader_stats.py"
          "${MESA_DIR}/src/util/shader_stats.rnc"
          "${MESA_DIR}/src/util/shader_stats.xml"
  DEPENDS "${MESA_DIR}/src/util/process_shader_stats.py"
          "${MESA_DIR}/src/util/shader_stats.rnc"
          "${MESA_DIR}/src/util/shader_stats.xml"
)

# ============================================================================
# 2. src/compiler & src/compiler/nir generated files
# ============================================================================
set(BUILTIN_TYPES_H "${MESA_GEN}/src/compiler/builtin_types.h")
set(BUILTIN_TYPES_C "${MESA_GEN}/src/compiler/builtin_types.c")
mesa_gen_direct(
  OUTPUTS "${BUILTIN_TYPES_H}"
  COMMAND "${MESA_DIR}/src/compiler/builtin_types_h.py" "${BUILTIN_TYPES_H}"
  DEPENDS "${MESA_DIR}/src/compiler/builtin_types_h.py"
          "${MESA_DIR}/src/compiler/builtin_types.py"
          "${U_FORMAT_GEN_H}"
)
mesa_gen_direct(
  OUTPUTS "${BUILTIN_TYPES_C}"
  COMMAND "${MESA_DIR}/src/compiler/builtin_types_c.py" "${BUILTIN_TYPES_C}"
  DEPENDS "${MESA_DIR}/src/compiler/builtin_types_c.py"
          "${MESA_DIR}/src/compiler/builtin_types.py"
)

set(IR_EXPR_OP_H "${MESA_GEN}/src/compiler/ir_expression_operation.h")
mesa_gen_capture("${IR_EXPR_OP_H}"
  COMMAND "${MESA_DIR}/src/compiler/glsl/ir_expression_operation.py" enum
  DEPENDS "${MESA_DIR}/src/compiler/glsl/ir_expression_operation.py"
)

set(NIR_DEPS
  "${MESA_DIR}/src/compiler/nir/nir_opcodes.py"
  "${MESA_DIR}/src/compiler/nir/nir_intrinsics.py"
)
set(NIR_ALG_DEPS
  "${MESA_DIR}/src/compiler/nir/nir_opcodes.py"
  "${MESA_DIR}/src/compiler/nir/nir_algebraic.py"
)

set(NIR_BUILDER_OPCODES_H "${MESA_GEN}/src/compiler/nir/nir_builder_opcodes.h")
set(NIR_CONST_EXPR_C      "${MESA_GEN}/src/compiler/nir/nir_constant_expressions.c")
set(NIR_OPCODES_H         "${MESA_GEN}/src/compiler/nir/nir_opcodes.h")
set(NIR_OPCODES_C         "${MESA_GEN}/src/compiler/nir/nir_opcodes.c")
set(NIR_OPT_ALGEBRAIC_C   "${MESA_GEN}/src/compiler/nir/nir_opt_algebraic.c")
set(NIR_INTRINSICS_H      "${MESA_GEN}/src/compiler/nir/nir_intrinsics.h")
set(NIR_INTRINSICS_IDX_H  "${MESA_GEN}/src/compiler/nir/nir_intrinsics_indices.h")
set(NIR_INTRINSICS_C      "${MESA_GEN}/src/compiler/nir/nir_intrinsics.c")

mesa_gen_capture("${NIR_BUILDER_OPCODES_H}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_builder_opcodes_h.py"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_builder_opcodes_h.py" ${NIR_DEPS}
)
mesa_gen_capture("${NIR_CONST_EXPR_C}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_constant_expressions.py"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_constant_expressions.py" ${NIR_DEPS}
)
mesa_gen_capture("${NIR_OPCODES_H}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_opcodes_h.py"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_opcodes_h.py" ${NIR_DEPS}
)
mesa_gen_capture("${NIR_OPCODES_C}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_opcodes_c.py"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_opcodes_c.py" ${NIR_DEPS}
)
mesa_gen_direct(
  OUTPUTS "${NIR_OPT_ALGEBRAIC_C}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_opt_algebraic.py" --out "${NIR_OPT_ALGEBRAIC_C}"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_opt_algebraic.py" ${NIR_ALG_DEPS}
)
mesa_gen_direct(
  OUTPUTS "${NIR_INTRINSICS_H}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_intrinsics_h.py" --out "${NIR_INTRINSICS_H}"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_intrinsics_h.py" "${MESA_DIR}/src/compiler/nir/nir_intrinsics.py"
)
mesa_gen_direct(
  OUTPUTS "${NIR_INTRINSICS_IDX_H}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_intrinsics_indices_h.py" --out "${NIR_INTRINSICS_IDX_H}"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_intrinsics_indices_h.py" "${MESA_DIR}/src/compiler/nir/nir_intrinsics.py"
)
mesa_gen_direct(
  OUTPUTS "${NIR_INTRINSICS_C}"
  COMMAND "${MESA_DIR}/src/compiler/nir/nir_intrinsics_c.py" --out "${NIR_INTRINSICS_C}"
  DEPENDS "${MESA_DIR}/src/compiler/nir/nir_intrinsics_c.py" "${MESA_DIR}/src/compiler/nir/nir_intrinsics.py"
)

# ============================================================================
# 3. src/freedreno/registers, common, isa, ir3 generated files
# ============================================================================
set(FD_GEN_HEADER "${MESA_DIR}/src/freedreno/registers/gen_header.py")
set(FD_RNN_PATH   "${MESA_DIR}/src/freedreno/registers")

set(FD_XML_REG_NAMES
  a2xx.xml a3xx.xml a4xx.xml a5xx.xml a6xx.xml
  a6xx_enums.xml a6xx_descriptors.xml a6xx_perfcntrs.xml
  a7xx_enums.xml a7xx_perfcntrs.xml
  a8xx_enums.xml a8xx_descriptors.xml a8xx_perfcntrs.xml
)
set(FD_XML_EXTRA_NAMES
  a6xx_gmu.xml ocmem.xml adreno_control_regs.xml adreno_pipe_regs.xml adreno_common.xml
)

set(FD_XML_ALL_PATHS "${MESA_DIR}/src/freedreno/registers/adreno/adreno_pm4.xml")
foreach(_x ${FD_XML_REG_NAMES} ${FD_XML_EXTRA_NAMES})
  list(APPEND FD_XML_ALL_PATHS "${MESA_DIR}/src/freedreno/registers/adreno/${_x}")
endforeach()

set(FD_XML_HEADERS)
set(ADRENO_PM4_XML_H  "${MESA_GEN}/src/freedreno/registers/adreno/adreno_pm4.xml.h")
set(ADRENO_PM4_PACK_H "${MESA_GEN}/src/freedreno/registers/adreno/adreno-pm4-pack.xml.h")
set(A6XX_PACK_H       "${MESA_GEN}/src/freedreno/registers/adreno/a6xx-pack.xml.h")
set(ADRENO_XML_H      "${MESA_GEN}/src/freedreno/registers/adreno.xml.h")

mesa_gen_capture("${ADRENO_PM4_XML_H}"
  COMMAND "${FD_GEN_HEADER}" --rnn "${FD_RNN_PATH}" --xml "${MESA_DIR}/src/freedreno/registers/adreno/adreno_pm4.xml" c-defines
  DEPENDS "${FD_GEN_HEADER}" ${FD_XML_ALL_PATHS}
)
mesa_gen_capture("${ADRENO_PM4_PACK_H}"
  COMMAND "${FD_GEN_HEADER}" --rnn "${FD_RNN_PATH}" --xml "${MESA_DIR}/src/freedreno/registers/adreno/adreno_pm4.xml" c-pack-structs
  DEPENDS "${FD_GEN_HEADER}" ${FD_XML_ALL_PATHS}
)
mesa_gen_capture("${A6XX_PACK_H}"
  COMMAND "${FD_GEN_HEADER}" --rnn "${FD_RNN_PATH}" --xml "${MESA_DIR}/src/freedreno/registers/adreno/a6xx.xml" c-pack-structs
  DEPENDS "${FD_GEN_HEADER}" ${FD_XML_ALL_PATHS}
)
mesa_gen_capture("${ADRENO_XML_H}"
  COMMAND "${FD_GEN_HEADER}" --rnn "${FD_RNN_PATH}" --xml "${MESA_DIR}/src/freedreno/registers/adreno.xml" c-defines
  DEPENDS "${FD_GEN_HEADER}" "${MESA_DIR}/src/freedreno/registers/adreno.xml" ${FD_XML_ALL_PATHS}
)
list(APPEND FD_XML_HEADERS "${ADRENO_PM4_XML_H}" "${ADRENO_PM4_PACK_H}" "${A6XX_PACK_H}" "${ADRENO_XML_H}")

foreach(_x ${FD_XML_REG_NAMES} ${FD_XML_EXTRA_NAMES})
  set(_out "${MESA_GEN}/src/freedreno/registers/adreno/${_x}.h")
  mesa_gen_capture("${_out}"
    COMMAND "${FD_GEN_HEADER}" --rnn "${FD_RNN_PATH}" --xml "${MESA_DIR}/src/freedreno/registers/adreno/${_x}" c-defines
    DEPENDS "${FD_GEN_HEADER}" ${FD_XML_ALL_PATHS}
  )
  list(APPEND FD_XML_HEADERS "${_out}")
endforeach()

set(FD_PY_HEADERS)
foreach(_x ${FD_XML_REG_NAMES})
  string(REPLACE ".xml" ".py" _pyname "${_x}")
  set(_out "${MESA_GEN}/src/freedreno/registers/adreno/${_pyname}")
  mesa_gen_capture("${_out}"
    COMMAND "${FD_GEN_HEADER}" --rnn "${FD_RNN_PATH}" --xml "${MESA_DIR}/src/freedreno/registers/adreno/${_x}" py-defines
    DEPENDS "${FD_GEN_HEADER}" ${FD_XML_ALL_PATHS}
  )
  list(APPEND FD_PY_HEADERS "${_out}")
endforeach()

set(FREEDRENO_DEVICES_H "${MESA_GEN}/src/freedreno/common/freedreno_devices.h")
mesa_gen_capture("${FREEDRENO_DEVICES_H}"
  COMMAND "${MESA_DIR}/src/freedreno/common/freedreno_devices.py"
          -p "${MESA_GEN}/src/freedreno/registers/adreno/"
  DEPENDS "${MESA_DIR}/src/freedreno/common/freedreno_devices.py"
          "${MESA_DIR}/src/freedreno/common/freedreno_dev_info.py"
          ${FD_PY_HEADERS}
)

set(IR3_ISA_DEPS
  "${MESA_DIR}/src/freedreno/isa/ir3.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-common.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat0.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat1.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat2.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat3.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat4.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat5.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat6.xml"
  "${MESA_DIR}/src/freedreno/isa/ir3-cat7.xml"
  "${MESA_DIR}/src/compiler/isaspec/isa.py"
)

set(IR3_ISA_C    "${MESA_GEN}/src/freedreno/isa/ir3-isa.c")
set(IR3_ISA_H    "${MESA_GEN}/src/freedreno/isa/ir3-isa.h")
set(IR3_ENCODE_H "${MESA_GEN}/src/freedreno/isa/encode.h")

mesa_gen_direct(
  OUTPUTS "${IR3_ISA_C}" "${IR3_ISA_H}"
  COMMAND "${MESA_DIR}/src/compiler/isaspec/decode.py"
          --xml "${MESA_DIR}/src/freedreno/isa/ir3.xml"
          --out-c "${IR3_ISA_C}"
          --out-h "${IR3_ISA_H}"
  DEPENDS "${MESA_DIR}/src/compiler/isaspec/decode.py" ${IR3_ISA_DEPS}
)
mesa_gen_direct(
  OUTPUTS "${IR3_ENCODE_H}"
  COMMAND "${MESA_DIR}/src/compiler/isaspec/encode.py"
          --xml "${MESA_DIR}/src/freedreno/isa/ir3.xml"
          --out-h "${IR3_ENCODE_H}"
  DEPENDS "${MESA_DIR}/src/compiler/isaspec/encode.py" ${IR3_ISA_DEPS}
)

set(IR3_NIR_TRIG_C     "${MESA_GEN}/src/freedreno/ir3/ir3_nir_trig.c")
set(IR3_NIR_IMUL_C     "${MESA_GEN}/src/freedreno/ir3/ir3_nir_imul.c")
set(IR3_NIR_BRANCH_C   "${MESA_GEN}/src/freedreno/ir3/ir3_nir_branch_and_or_not.c")
set(IR3_NIR_TRIOP_C    "${MESA_GEN}/src/freedreno/ir3/ir3_nir_triop_bitwise.c")

foreach(_pair
  "ir3_nir_trig.py|${IR3_NIR_TRIG_C}"
  "ir3_nir_imul.py|${IR3_NIR_IMUL_C}"
  "ir3_nir_branch_and_or_not.py|${IR3_NIR_BRANCH_C}"
  "ir3_nir_triop_bitwise.py|${IR3_NIR_TRIOP_C}"
)
  string(REPLACE "|" ";" _parts "${_pair}")
  list(GET _parts 0 _py)
  list(GET _parts 1 _out)
  mesa_gen_capture("${_out}"
    COMMAND "${MESA_DIR}/src/freedreno/ir3/${_py}" -p "${MESA_DIR}/src/compiler/nir"
    DEPENDS "${MESA_DIR}/src/freedreno/ir3/${_py}" ${NIR_ALG_DEPS}
  )
endforeach()

# ============================================================================
# 4. Common Mesa compile definitions & include paths
# ============================================================================
set(MESA_COMMON_INCLUDES
  "${MESA_GEN}/src"
  "${MESA_GEN}/src/util"
  "${MESA_GEN}/src/util/format"
  "${MESA_GEN}/src/compiler"
  "${MESA_GEN}/src/compiler/nir"
  "${MESA_GEN}/src/freedreno"
  "${MESA_GEN}/src/freedreno/registers"
  "${MESA_GEN}/src/freedreno/registers/adreno"
  "${MESA_GEN}/src/freedreno/common"
  "${MESA_GEN}/src/freedreno/isa"
  "${MESA_GEN}/src/freedreno/ir3"
  "${MESA_DIR}/include"
  "${MESA_DIR}/src"
  "${MESA_DIR}/src/util"
  "${MESA_DIR}/src/util/format"
  "${MESA_DIR}/src/compiler"
  "${MESA_DIR}/src/compiler/nir"
  "${MESA_DIR}/src/compiler/isaspec"
  "${MESA_DIR}/src/freedreno"
  "${MESA_DIR}/src/freedreno/common"
  "${MESA_DIR}/src/freedreno/isa"
  "${MESA_DIR}/src/freedreno/ir3"
)

set(MESA_COMMON_DEFS
  PACKAGE_VERSION="26.3.1"
  PACKAGE_BUGREPORT="https://github.com/A64Core/AcAdrenoMetal"
  HAVE_PTHREAD=1
  HAVE_DLFCN_H=1
  HAVE_DLADDR=1
  HAVE_TIMESPEC_GET=1
  HAVE_STRTOD_L=1
  HAVE_STRTOK_R=1
  HAVE_POSIX_MEMALIGN=1
  HAVE_FLOCK=1
  HAVE_DIRENT_D_TYPE=1
  HAVE_MKOSTEMP=1
  HAVE_SYSCONF=1
  HAVE_SC_PAGESIZE=1
  HAVE_STRUCT_TIMESPEC=1
  HAVE___BUILTIN_BSWAP32=1
  HAVE___BUILTIN_BSWAP64=1
  HAVE___BUILTIN_CLZ=1
  HAVE___BUILTIN_CLZLL=1
  HAVE___BUILTIN_CTZ=1
  HAVE___BUILTIN_EXPECT=1
  HAVE___BUILTIN_FFS=1
  HAVE___BUILTIN_FFSLL=1
  HAVE___BUILTIN_POPCOUNT=1
  HAVE___BUILTIN_POPCOUNTLL=1
  HAVE___BUILTIN_UNREACHABLE=1
  HAVE___BUILTIN_TYPES_COMPATIBLE_P=1
  HAVE_FUNC_ATTRIBUTE_CONST=1
  HAVE_FUNC_ATTRIBUTE_FLATTEN=1
  HAVE_FUNC_ATTRIBUTE_MALLOC=1
  HAVE_FUNC_ATTRIBUTE_PURE=1
  HAVE_FUNC_ATTRIBUTE_UNUSED=1
  HAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT=1
  HAVE_FUNC_ATTRIBUTE_WEAK=1
  HAVE_FUNC_ATTRIBUTE_FORMAT=1
  HAVE_FUNC_ATTRIBUTE_PACKED=1
  HAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL=1
  HAVE_FUNC_ATTRIBUTE_VISIBILITY=1
  HAVE_FUNC_ATTRIBUTE_NORETURN=1
  HAVE_FUNC_ATTRIBUTE_COLD=1
  HAVE_GNU_EMPTY_INITIALIZER=1
  HAVE_UINT128=1
  __STDC_CONSTANT_MACROS
  __STDC_FORMAT_MACROS
  __STDC_LIMIT_MACROS
  _GNU_SOURCE
  BLAKE3_NO_SSE2=1
  BLAKE3_NO_SSE41=1
  BLAKE3_NO_AVX2=1
  BLAKE3_NO_AVX512=1
  BLAKE3_USE_NEON=0
)

if(APPLE)
  list(APPEND MESA_COMMON_DEFS
    HAVE_XLOCALE_H=1
    HAVE_SYS_SYSCTL_H=1
    HAVE_BSD_QSORT_R=1
  )
else()
  list(APPEND MESA_COMMON_DEFS
    HAVE_ENDIAN_H=1
    HAVE_LINUX_FUTEX_H=1
    HAVE_MEMFD_CREATE=1
    HAVE_PROGRAM_INVOCATION_NAME=1
    HAVE_FUNC_ATTRIBUTE_ALIAS=1
    HAVE_SC_PHYS_PAGES=1
    HAVE_GNU_QSORT_R=1
  )
endif()

set(MESA_C_FLAGS
  -fvisibility=hidden
  -Wno-unused-parameter
  -Wno-unused-function
  -Wno-unused-variable
  -Wno-sign-compare
  -Wno-missing-field-initializers
  -Wno-override-init
  -Wno-initializer-overrides
  -Wno-deprecated-declarations
  -Wno-gnu-zero-variadic-macro-arguments
  -Wno-missing-braces
  -Wno-enum-conversion
)

function(mesa_configure_target TGT)
  target_include_directories(${TGT} PUBLIC ${MESA_COMMON_INCLUDES})
  target_compile_definitions(${TGT} PUBLIC ${MESA_COMMON_DEFS})
  target_compile_options(${TGT} PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-std=gnu11 ${MESA_C_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:-std=gnu++17 -fvisibility=hidden -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers -Wno-deprecated-declarations>
  )
endfunction()

# ============================================================================
# 5. libmesa_util (including c11 + blake3 + format)
# ============================================================================
set(MESA_UTIL_SRCS
  "${MESA_DIR}/src/c11/impl/threads_posix.c"
  "${MESA_DIR}/src/c11/impl/time.c"
  "${MESA_DIR}/src/util/blake3/blake3.c"
  "${MESA_DIR}/src/util/blake3/blake3_dispatch.c"
  "${MESA_DIR}/src/util/blake3/blake3_portable.c"
  "${MESA_DIR}/src/util/anon_file.c"
  "${MESA_DIR}/src/util/bitscan.c"
  "${MESA_DIR}/src/util/blob.c"
  "${MESA_DIR}/src/util/build_id.c"
  "${MESA_DIR}/src/util/cache_ops_null.c"
  "${MESA_DIR}/src/util/cnd_monotonic.c"
  "${MESA_DIR}/src/util/crc32.c"
  "${MESA_DIR}/src/util/dag.c"
  "${MESA_DIR}/src/util/double.c"
  "${MESA_DIR}/src/util/fast_idiv_by_const.c"
  "${MESA_DIR}/src/util/float8.c"
  "${MESA_DIR}/src/util/futex.c"
  "${MESA_DIR}/src/util/half_float.c"
  "${MESA_DIR}/src/util/hash_table.c"
  "${MESA_DIR}/src/util/helpers.c"
  "${MESA_DIR}/src/util/log.c"
  "${MESA_DIR}/src/util/lut.c"
  "${MESA_DIR}/src/util/memstream.c"
  "${MESA_DIR}/src/util/mesa-blake3.c"
  "${MESA_DIR}/src/util/os_file.c"
  "${MESA_DIR}/src/util/os_misc.c"
  "${MESA_DIR}/src/util/os_time.c"
  "${MESA_DIR}/src/util/ralloc.c"
  "${MESA_DIR}/src/util/rand_xor.c"
  "${MESA_DIR}/src/util/range_minimum_query.c"
  "${MESA_DIR}/src/util/rb_tree.c"
  "${MESA_DIR}/src/util/register_allocate.c"
  "${MESA_DIR}/src/util/rgtc.c"
  "${MESA_DIR}/src/util/rwlock.c"
  "${MESA_DIR}/src/util/set.c"
  "${MESA_DIR}/src/util/simple_mtx.c"
  "${MESA_DIR}/src/util/slab.c"
  "${MESA_DIR}/src/util/softfloat.c"
  "${MESA_DIR}/src/util/sparse_array.c"
  "${MESA_DIR}/src/util/string_buffer.c"
  "${MESA_DIR}/src/util/strndup.c"
  "${MESA_DIR}/src/util/strtod.c"
  "${MESA_DIR}/src/util/u_atomic.c"
  "${MESA_DIR}/src/util/u_call_once.c"
  "${MESA_DIR}/src/util/u_cpu_detect.c"
  "${MESA_DIR}/src/util/u_debug.c"
  "${MESA_DIR}/src/util/u_debug_memory.c"
  "${MESA_DIR}/src/util/u_debug_stack.c"
  "${MESA_DIR}/src/util/u_debug_symbol.c"
  "${MESA_DIR}/src/util/u_dl.c"
  "${MESA_DIR}/src/util/u_dynarray.c"
  "${MESA_DIR}/src/util/u_hash_table.c"
  "${MESA_DIR}/src/util/u_idalloc.c"
  "${MESA_DIR}/src/util/u_math.c"
  "${MESA_DIR}/src/util/u_mm.c"
  "${MESA_DIR}/src/util/u_printf.c"
  "${MESA_DIR}/src/util/u_process.c"
  "${MESA_DIR}/src/util/u_qsort.cpp"
  "${MESA_DIR}/src/util/u_queue.c"
  "${MESA_DIR}/src/util/u_range_remap.c"
  "${MESA_DIR}/src/util/u_string.c"
  "${MESA_DIR}/src/util/u_thread.c"
  "${MESA_DIR}/src/util/u_vector.c"
  "${MESA_DIR}/src/util/u_worklist.c"
  "${MESA_DIR}/src/util/vma.c"
  "${MESA_DIR}/src/util/format/u_format.c"
  "${MESA_DIR}/src/util/format/u_format_bptc.c"
  "${MESA_DIR}/src/util/format/u_format_etc.c"
  "${MESA_DIR}/src/util/format/u_format_fxt1.c"
  "${MESA_DIR}/src/util/format/u_format_latc.c"
  "${MESA_DIR}/src/util/format/u_format_other.c"
  "${MESA_DIR}/src/util/format/u_format_rgtc.c"
  "${MESA_DIR}/src/util/format/u_format_s3tc.c"
  "${MESA_DIR}/src/util/format/u_format_tests.c"
  "${MESA_DIR}/src/util/format/u_format_yuv.c"
  "${MESA_DIR}/src/util/format/u_format_zs.c"
  "${U_FORMAT_GEN_H}"
  "${U_FORMAT_PACK_H}"
  "${U_FORMAT_TABLE_C}"
  "${FORMAT_SRGB_C}"
  "${SHADER_STATS_H}"
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64" OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  list(APPEND MESA_UTIL_SRCS "${MESA_DIR}/src/util/format/u_format_unpack_neon.c")
endif()

add_library(mesa_util STATIC ${MESA_UTIL_SRCS})
mesa_configure_target(mesa_util)
if(UNIX AND NOT APPLE)
  target_link_libraries(mesa_util PUBLIC pthread dl m)
elseif(APPLE)
  target_link_libraries(mesa_util PUBLIC pthread)
endif()

# ============================================================================
# 6. libmesa_compiler & libmesa_isaspec
# ============================================================================
add_library(mesa_compiler STATIC
  "${MESA_DIR}/src/compiler/glsl_types.c"
  "${MESA_DIR}/src/compiler/shader_enums.c"
  "${IR_EXPR_OP_H}"
  "${BUILTIN_TYPES_H}"
  "${BUILTIN_TYPES_C}"
)
mesa_configure_target(mesa_compiler)
target_link_libraries(mesa_compiler PUBLIC mesa_util)

add_library(mesa_isaspec STATIC
  "${MESA_DIR}/src/compiler/isaspec/isaspec.c"
)
mesa_configure_target(mesa_isaspec)
target_link_libraries(mesa_isaspec PUBLIC mesa_util)

# ============================================================================
# 7. libmesa_nir
# ============================================================================
file(GLOB MESA_NIR_GLOB CONFIGURE_DEPENDS "${MESA_DIR}/src/compiler/nir/nir*.c")
list(FILTER MESA_NIR_GLOB EXCLUDE REGEX "nir_stub\\.c$")
list(FILTER MESA_NIR_GLOB EXCLUDE REGEX "nir_opt_algebraic_pattern_test")

add_library(mesa_nir STATIC
  ${MESA_NIR_GLOB}
  "${NIR_BUILDER_OPCODES_H}"
  "${NIR_CONST_EXPR_C}"
  "${NIR_OPCODES_H}"
  "${NIR_OPCODES_C}"
  "${NIR_OPT_ALGEBRAIC_C}"
  "${NIR_INTRINSICS_H}"
  "${NIR_INTRINSICS_IDX_H}"
  "${NIR_INTRINSICS_C}"
  "${IR_EXPR_OP_H}"
  "${BUILTIN_TYPES_H}"
)
mesa_configure_target(mesa_nir)
target_link_libraries(mesa_nir PUBLIC mesa_compiler mesa_util)

# ============================================================================
# 8. libfreedreno_common, libir3decode, libir3encode, libfreedreno_ir3
# ============================================================================
add_library(freedreno_common STATIC
  "${MESA_DIR}/src/freedreno/common/freedreno_dev_info.c"
  "${MESA_DIR}/src/freedreno/common/freedreno_rd_output.c"
  "${MESA_DIR}/src/freedreno/common/freedreno_uuid.c"
  "${FREEDRENO_DEVICES_H}"
  ${FD_XML_HEADERS}
)
mesa_configure_target(freedreno_common)
target_link_libraries(freedreno_common PUBLIC mesa_util)

add_library(ir3decode STATIC
  "${IR3_ISA_C}"
  "${IR3_ISA_H}"
)
mesa_configure_target(ir3decode)
target_link_libraries(ir3decode PUBLIC mesa_isaspec mesa_util)

add_library(ir3encode STATIC
  "${MESA_DIR}/src/freedreno/isa/encode.c"
  "${IR3_ENCODE_H}"
)
mesa_configure_target(ir3encode)
target_link_libraries(ir3encode PUBLIC mesa_nir mesa_util)

set(FREEDRENO_IR3_SRCS
  "${MESA_DIR}/src/freedreno/ir3/disasm-a3xx.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_a4xx.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_a6xx.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_alias.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_array_to_ssa.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_compiler_nir.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_compiler.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_context.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_cf.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_cp.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_cse.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_dce.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_delay.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_dominance.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_image.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_legalize.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_legalize_relative.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_liveness.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_lower_copies_validate.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_lower_parallelcopy.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_lower_shared_phi.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_lower_spill.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_lower_subgroups.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_merge_regs.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_analyze_ubo_ranges.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_64b.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_driver_params_to_ubo.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_load_barycentric_at_offset.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_load_sample_pos.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_push_consts_to_preamble.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_shading_rate.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_io_offsets.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_tess.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_tex_prefetch.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_lower_layer_id.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_nir_opt_preamble.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_opt_predicates.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_postsched.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_preamble.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_print.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_ra.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_ra_predicates.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_ra_validate.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_reconvergence.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_remove_unreachable.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_rpt.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_sched.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_shader.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_shader_bisect.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_shared_folding.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_shared_ra.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_spill.c"
  "${MESA_DIR}/src/freedreno/ir3/ir3_validate.c"
  "${MESA_GEN}/src/freedreno/ir3/ir3_parser_stub.c"
  "${IR3_NIR_TRIG_C}"
  "${IR3_NIR_IMUL_C}"
  "${IR3_NIR_BRANCH_C}"
  "${IR3_NIR_TRIOP_C}"
  "${IR3_ISA_H}"
  "${IR3_ENCODE_H}"
  "${FREEDRENO_DEVICES_H}"
  ${FD_XML_HEADERS}
)

add_library(freedreno_ir3 STATIC ${FREEDRENO_IR3_SRCS})
mesa_configure_target(freedreno_ir3)
target_link_libraries(freedreno_ir3 PUBLIC ir3encode ir3decode freedreno_common mesa_nir mesa_util)
