/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cstdio>
#include <cstring>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "freedreno/common/freedreno_dev_info.h"
#include "freedreno/ir3/ir3_compiler.h"
#include "freedreno/ir3/ir3_nir.h"
#include "freedreno/ir3/ir3_shader.h"
#include "util/ralloc.h"

int
main ()
{
  // 1. Verify LLVM 23 Core initializes cleanly.
  llvm::LLVMContext llvmCtx;
  llvm::Module      mod ("smoke", llvmCtx);
  printf ("LLVM 23 module '%s' initialized\n", mod.getName ().str ().c_str ());

  // 2. Initialize Mesa GLSL type singletons and resolve an A6xx GPU device info.
  glsl_type_singleton_init_or_ref ();

  struct fd_dev_id devId     = {};
  devId.chip_id              = 0x06090000ULL;
  struct fd_dev_info devInfo = fd_dev_info (&devId);
  if (devInfo.chip != 6u) {
    fprintf (stderr, "FAIL: unexpected chip gen %u for 0x06090000\n", devInfo.chip);
    return 1;
  }
  printf ("Mesa fd_dev_info: %s (gen=%u, sp_cores=%u, fibers_per_sp=%u, cs_shared=%u)\n", fd_dev_name (&devId),
          devInfo.chip, devInfo.num_sp_cores, devInfo.fibers_per_sp, devInfo.cs_shared_mem_size);

  // 3. Create an ir3_compiler and compile a trivial NIR fragment shader (outputs constant color).
  struct ir3_compiler_options compOpts = {};
  struct ir3_compiler        *compiler = ir3_compiler_create (nullptr, &devId, &devInfo, &compOpts);
  if (compiler == nullptr) {
    fprintf (stderr, "FAIL: ir3_compiler_create returned null\n");
    return 1;
  }

  nir_builder b =
    nir_builder_init_simple_shader (MESA_SHADER_FRAGMENT, ir3_get_compiler_options (compiler), "smoke_fs");
  nir_def      *color = nir_imm_vec4 (&b, 1.0f, 0.5f, 0.25f, 1.0f);
  nir_variable *out   = nir_variable_create (b.shader, nir_var_shader_out, glsl_vec4_type (), "color0");
  out->data.location  = FRAG_RESULT_DATA0;
  nir_store_var (&b, out, color, 0xFu);

  struct ir3_shader_options shaderOpts = {};
  nir_validate_shader (b.shader, "smoke_fs initial");
  NIR_PASS (_, b.shader, nir_lower_global_vars_to_local);
  NIR_PASS (_, b.shader, nir_lower_vars_to_ssa);
  nir_assign_io_var_locations (b.shader, nir_var_shader_out);
  NIR_PASS (_, b.shader, nir_lower_io, nir_var_shader_in | nir_var_shader_out, ir3_glsl_type_size,
            (nir_lower_io_options)0);
  NIR_PASS (_, b.shader, nir_opt_dce);
  nir_shader_gather_info (b.shader, nir_shader_get_entrypoint (b.shader));
  ir3_finalize_nir (compiler, &shaderOpts.nir_options, b.shader);

  struct ir3_shader *shader = ir3_shader_from_nir (compiler, b.shader, &shaderOpts);
  if (shader == nullptr) {
    fprintf (stderr, "FAIL: ir3_shader_from_nir returned null\n");
    ir3_compiler_destroy (compiler);
    return 1;
  }

  struct ir3_shader_key      key = {};
  struct ir3_shader_variant *v   = ir3_shader_create_variant (shader, &key, true);
  if ((v == nullptr) || (v->bin == nullptr) || (v->info.sizedwords == 0u)) {
    fprintf (stderr, "FAIL: ir3_shader_create_variant failed\n");
    ir3_shader_destroy (shader);
    ir3_compiler_destroy (compiler);
    return 1;
  }

  printf ("ir3 FS compile SUCCESS: sizedwords=%u fullreg=%u halfreg=%u constlen=%u\n", v->info.sizedwords,
          v->info.max_reg + 1, v->info.max_half_reg + 1, v->constlen);
  if (v->disasm_info.disasm != nullptr) {
    fputs (v->disasm_info.disasm, stdout);
  }

  ralloc_free (v);
  ir3_shader_destroy (shader);

  // 4. Also compile a trivial Compute Shader using 64-bit global load/store (ldg/stg) via UBO0.
  nir_builder cb =
    nir_builder_init_simple_shader (MESA_SHADER_COMPUTE, ir3_get_compiler_options (compiler), "smoke_cs");
  cb.shader->info.workgroup_size[0] = 64u;
  cb.shader->info.workgroup_size[1] = 1u;
  cb.shader->info.workgroup_size[2] = 1u;
  cb.shader->info.num_ubos          = 1u;

  nir_def              *gid     = nir_channel (&cb, nir_load_global_invocation_id (&cb, 32u), 0u);
  nir_def              *byteOff = nir_u2u64 (&cb, nir_imul_imm (&cb, gid, 4u));
  _nir_load_ubo_indices uboIdx  = {};
  uboIdx.align_mul              = 8u;
  uboIdx.range_base             = 0u;
  uboIdx.range                  = 32u;
  nir_def *srcBase = _nir_build_load_ubo (&cb, 1u, 64u, nir_imm_int (&cb, 0), nir_imm_int (&cb, 0), uboIdx);
  nir_def *dstBase = _nir_build_load_ubo (&cb, 1u, 64u, nir_imm_int (&cb, 0), nir_imm_int (&cb, 8), uboIdx);
  _nir_load_global_indices ldIdx   = {};
  ldIdx.align_mul                  = 4u;
  nir_def                  *val    = _nir_build_load_global (&cb, 1u, 32u, nir_iadd (&cb, srcBase, byteOff), ldIdx);
  nir_def                  *scaled = nir_fadd_imm (&cb, nir_fmul_imm (&cb, val, 2.0f), 1.0f);
  _nir_store_global_indices stIdx  = {};
  stIdx.write_mask                 = 0x1u;
  stIdx.align_mul                  = 4u;
  _nir_build_store_global (&cb, scaled, nir_iadd (&cb, dstBase, byteOff), stIdx);

  struct ir3_shader_options csOpts = {};
  nir_validate_shader (cb.shader, "smoke_cs initial");
  NIR_PASS (_, cb.shader, nir_lower_system_values);
  NIR_PASS (_, cb.shader, nir_lower_compute_system_values, nullptr);
  nir_shader_gather_info (cb.shader, nir_shader_get_entrypoint (cb.shader));
  ir3_finalize_nir (compiler, &csOpts.nir_options, cb.shader);

  struct ir3_shader *csShader = ir3_shader_from_nir (compiler, cb.shader, &csOpts);
  if (csShader == nullptr) {
    fprintf (stderr, "FAIL: ir3_shader_from_nir (CS) returned null\n");
    ir3_compiler_destroy (compiler);
    return 1;
  }

  struct ir3_shader_key      csKey = {};
  struct ir3_shader_variant *csVar = ir3_shader_create_variant (csShader, &csKey, true);
  if ((csVar == nullptr) || (csVar->bin == nullptr) || (csVar->info.sizedwords == 0u)) {
    fprintf (stderr, "FAIL: ir3_shader_create_variant (CS) failed\n");
    ir3_shader_destroy (csShader);
    ir3_compiler_destroy (compiler);
    return 1;
  }

  printf ("ir3 CS compile SUCCESS: sizedwords=%u fullreg=%u halfreg=%u constlen=%u\n", csVar->info.sizedwords,
          csVar->info.max_reg + 1, csVar->info.max_half_reg + 1, csVar->constlen);
  if (csVar->disasm_info.disasm != nullptr) {
    fputs (csVar->disasm_info.disasm, stdout);
  }

  ralloc_free (csVar);
  ir3_shader_destroy (csShader);
  ir3_compiler_destroy (compiler);
  glsl_type_singleton_decref ();
  return 0;
}
