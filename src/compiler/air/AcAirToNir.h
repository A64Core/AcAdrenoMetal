/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <string>

#include "compiler/air/AcAirModule.h"

struct nir_shader;
struct nir_shader_compiler_options;

namespace AcAdreno {

struct AcAirToNirOptions {
  // Optional external varying semantic -> slot map (e.g. from linked VS when compiling FS).
  const std::unordered_map<std::string, uint32_t> *ExternalVaryingSlots = nullptr;
  // Workgroup size for compute shaders (defaults to 64x1x1 when not specified by caller).
  uint32_t WorkgroupSize[3] = {64u, 1u, 1u};
  // When true, compile compute shaders for runtime-variable threadgroup dimensions via driver params.
  bool VariableWorkgroupSize = false;
  // Run nir_validate_shader after translation and CFG structurization.
  bool ValidateNir = true;
};

// Translates a preprocessed AcAirModule (single entry function, specialized FCs, inlined helpers)
// into a structured, validated Mesa NIR shader ready for the freedreno/ir3 backend.
// Caller owns the returned nir_shader* and must free it via ralloc_free() (or transfer ownership to ir3).
nir_shader *TranslateAirToNir (AcAirModule &AirMod, const nir_shader_compiler_options *NirOptions,
                               const AcAirToNirOptions &Options, std::string *OutError = nullptr);

} // namespace AcAdreno
