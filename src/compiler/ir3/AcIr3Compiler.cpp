/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "compiler/ir3/AcIr3Compiler.h"

#include <algorithm>
#include <cstring>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "freedreno/common/freedreno_dev_info.h"
#include "freedreno/ir3/ir3_compiler.h"
#include "freedreno/ir3/ir3_nir.h"
#include "freedreno/ir3/ir3_shader.h"
#include "util/ralloc.h"

namespace AcAdreno {

namespace {

void
SetErr (std::string *OutError, const std::string &Msg)
{
  if (OutError != nullptr) {
    *OutError = Msg;
  }
}

void
ExtractVariantMetadata (struct ir3_shader_variant *V, const AcShaderBindingMap &Bindings, AcCompiledShader *Out)
{
  Out->Stage     = Bindings.Stage;
  Out->EntryName = Bindings.EntryName;
  Out->Bindings  = Bindings;

  size_t TotalDwords = std::max<size_t> (V->info.sizedwords, static_cast<size_t> (V->info.size) / sizeof (uint32_t));
  Out->IsaDwords.assign (V->bin, V->bin + TotalDwords);
  Out->InstrLenUnits      = V->instrlen;
  Out->ConstantDataOffset = V->info.constant_data_offset;
  Out->ConstantDataSize   = V->constant_data_size;
  Out->ConstsUboIdx       = -1;
  Out->FullRegCount       = static_cast<uint32_t> (V->info.max_reg + 1);
  Out->HalfRegCount       = static_cast<uint32_t> (V->info.max_half_reg + 1);
  Out->ConstLenVec4       = V->constlen;
  Out->BranchStack        = ir3_shader_branchstack_hw (V);
  Out->NumSamp            = (V->num_samp > 0) ? static_cast<uint32_t> (V->num_samp) : 0u;
  Out->DoubleThreadsize   = V->info.double_threadsize;
  Out->MergedRegs         = V->mergedregs;
  Out->EarlyPreamble      = V->early_preamble;
  Out->NeedFullQuad       = V->need_full_quad;
  Out->HasSamp            = V->num_samp > 0;
  Out->HasKill            = V->has_kill;
  Out->NeedPixLod         = V->need_pixlod;
  Out->UsesFbRead         = V->fb_read;
  Out->FbReadTexSlot      = (V->fb_read && (V->num_samp > 0)) ? static_cast<uint32_t> (V->num_samp - 1) : UINT32_MAX;
  Out->TotalIn            = V->total_in;
  Out->PvtMemSize         = V->pvtmem_size;
  Out->PvtMemPerWave      = V->pvtmem_per_wave;

  const struct ir3_const_state *Cs = ir3_const_state (V);
  if (Cs != nullptr) {
    Out->DriverParamsOffsetVec4 = Cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
    Out->DriverParamsSizeVec4   = Cs->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4;
    Out->ImmediatesOffsetVec4   = Cs->allocs.max_const_offset_vec4;
    Out->ConstsUboIdx           = Cs->consts_ubo.idx;

    const struct ir3_ubo_analysis_state *Us = &Cs->ubo_state;
    Out->UboRanges.clear ();
    for (unsigned i = 0; i < Us->num_enabled; ++i) {
      AcIr3UboRange R;
      R.Block      = Us->range[i].ubo.block;
      R.StartBytes = Us->range[i].start;
      R.EndBytes   = Us->range[i].end;
      R.OffsetVec4 = Us->range[i].offset / 16u;
      Out->UboRanges.push_back (R);
    }
  }

  Out->ImmediateDwords.clear ();
  if ((V->imm_state.count > 0u) && (V->imm_state.values != nullptr)) {
    unsigned Padded = (V->imm_state.count + 3u) & ~3u;
    Out->ImmediateDwords.assign (V->imm_state.values, V->imm_state.values + Padded);
  }

  Out->Inputs.clear ();
  for (unsigned i = 0; i < V->inputs_count; ++i) {
    AcIr3IoReg Io;
    Io.Slot     = V->inputs[i].slot;
    Io.RegId    = V->inputs[i].regid;
    Io.CompMask = V->inputs[i].compmask;
    Io.InLoc    = V->inputs[i].inloc;
    Io.Half     = V->inputs[i].half;
    Io.SysVal   = V->inputs[i].sysval;
    Io.Bary     = V->inputs[i].bary;
    Io.Flat     = V->inputs[i].flat;
    Out->Inputs.push_back (Io);

    if (V->type == MESA_SHADER_COMPUTE) {
      if (Io.Slot == SYSTEM_VALUE_WORKGROUP_ID) {
        Out->CsWorkgroupIdRegId = Io.RegId;
      } else if (Io.Slot == SYSTEM_VALUE_LOCAL_INVOCATION_ID) {
        Out->CsLocalIdRegId = Io.RegId;
      }
    } else if (V->type == MESA_SHADER_FRAGMENT) {
      if (Io.Slot == SYSTEM_VALUE_FRAG_COORD) {
        Out->UsesFragCoord     = true;
        Out->FragCoordRegId    = Io.RegId;
        Out->FragCoordCompMask = (V->fragcoord_compmask != 0u) ? V->fragcoord_compmask : Io.CompMask;
      }
    }
  }

  Out->Outputs.clear ();
  for (unsigned i = 0; i < V->outputs_count; ++i) {
    AcIr3IoReg Io;
    Io.Slot   = V->outputs[i].slot;
    Io.RegId  = V->outputs[i].regid;
    Io.Half   = V->outputs[i].half;
    Io.SysVal = false;
    Out->Outputs.push_back (Io);

    if (V->type == MESA_SHADER_VERTEX) {
      if (Io.Slot == VARYING_SLOT_POS) {
        Out->PosRegId = Io.RegId;
      } else if (Io.Slot == VARYING_SLOT_PSIZ) {
        Out->PsizeRegId = Io.RegId;
      }
    }
  }

  if (V->type == MESA_SHADER_FRAGMENT) {
    static const gl_system_value kIjSysVals[6] = {
      SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL,     SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID,
      SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE,    SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL,
      SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE,
    };
    for (unsigned i = 0; i < 6u; ++i) {
      Out->IjRegId[i] = static_cast<uint8_t> (ir3_find_sysval_regid (V, kIjSysVals[i]));
    }
    Out->FaceRegId       = static_cast<uint8_t> (ir3_find_sysval_regid (V, SYSTEM_VALUE_FRONT_FACE));
    Out->SampleIdRegId   = static_cast<uint8_t> (ir3_find_sysval_regid (V, SYSTEM_VALUE_SAMPLE_ID));
    Out->SampleMaskRegId = static_cast<uint8_t> (ir3_find_sysval_regid (V, SYSTEM_VALUE_SAMPLE_MASK_IN));
  } else if (V->type == MESA_SHADER_COMPUTE) {
    Out->WorkgroupSize[0]   = V->local_size[0];
    Out->WorkgroupSize[1]   = V->local_size[1];
    Out->WorkgroupSize[2]   = V->local_size[2];
    Out->SharedMemBytes     = V->cs.req_local_mem;
    Out->CsWorkgroupIdRegId = static_cast<uint8_t> (V->cs.work_group_id);
    Out->CsLocalIdRegId     = static_cast<uint8_t> (V->cs.local_invocation_id);
  }

  if (V->disasm_info.disasm != nullptr) {
    Out->Disassembly = V->disasm_info.disasm;
  } else {
    Out->Disassembly.clear ();
  }
}

} // namespace

AcIr3Compiler::AcIr3Compiler (uint64_t ChipId) : mChipId (ChipId)
{
  glsl_type_singleton_init_or_ref ();

  mDevId          = new struct fd_dev_id {};
  mDevId->chip_id = ChipId;
  mDevInfo        = new struct fd_dev_info (fd_dev_info (mDevId));
  if (mDevInfo->chip == 0u) {
    return;
  }

  // Disable FS texture prefetch until initial-tex-load command registers are emitted.
  mDevInfo->props.has_fs_tex_prefetch = false;

  const char *Name = fd_dev_name (mDevId);
  mGpuName         = (Name != nullptr) ? Name : "FD6XX";

  struct ir3_compiler_options CompOpts = {};
  CompOpts.bindless_fb_read_descriptor = -1;
  CompOpts.bindless_fb_read_slot       = -1;
  CompOpts.storage_16bit               = mDevInfo->props.storage_16bit;
  CompOpts.storage_8bit                = mDevInfo->props.storage_8bit;
  mCompiler                            = ir3_compiler_create (nullptr, mDevId, mDevInfo, &CompOpts);
  if (mCompiler != nullptr) {
    // Disable shader preamble pass (shps/getone/shpe) so texture/cat5 queries stay in main waves.
    ir3_shader_debug = static_cast<enum ir3_shader_debug> (ir3_shader_debug | IR3_DBG_NOPREAMBLE);
    // Cap variable-workgroup-size compute shader worst-case occupancy to 256 threads
    // (4 waves at 64-wide, 2 waves at 128-wide) so shaders with workgroup barriers
    // and deep branchstacks always fit concurrently on A6xx SPs.
    mCompiler->max_variable_workgroup_size = 256u;
  }
}

AcIr3Compiler::~AcIr3Compiler ()
{
  if (mCompiler != nullptr) {
    ir3_compiler_destroy (mCompiler);
    mCompiler = nullptr;
  }
  delete mDevInfo;
  mDevInfo = nullptr;
  delete mDevId;
  mDevId = nullptr;
  glsl_type_singleton_decref ();
}

bool
AcIr3Compiler::CompileAirBitcode (const uint8_t *BitcodeData, size_t BitcodeSize, const std::string &EntryName,
                                  const AcFunctionConstantMap *FuncConstants, const AcCompileOptions &Options,
                                  AcCompiledShader *OutShader, std::string *OutError)
{
  AcAirModule AirMod;
  const auto *LinkedPtr = Options.LinkedFunctions.empty () ? nullptr : &Options.LinkedFunctions;
  if (!AirMod.LoadAndPreprocess (BitcodeData, BitcodeSize, EntryName, FuncConstants, OutError, LinkedPtr)) {
    return false;
  }
  return CompileAirModule (AirMod, Options, OutShader, OutError);
}

bool
AcIr3Compiler::CompileAirModule (AcAirModule &AirMod, const AcCompileOptions &Options, AcCompiledShader *OutShader,
                                 std::string *OutError)
{
  if (mCompiler == nullptr) {
    SetErr (OutError, "AcIr3Compiler is not initialized");
    return false;
  }
  if (OutShader == nullptr) {
    SetErr (OutError, "Null OutShader");
    return false;
  }

  const nir_shader_compiler_options *NirOpts = ir3_get_compiler_options (mCompiler);
  nir_shader                        *Nir     = TranslateAirToNir (AirMod, NirOpts, Options.AirOptions, OutError);
  if (Nir == nullptr) {
    return false;
  }

  // Run canonical Mesa NIR lowering before handing ownership to freedreno/ir3.
  NIR_PASS (_, Nir, nir_lower_global_vars_to_local);
  NIR_PASS (_, Nir, nir_lower_vars_to_ssa);

  if (Nir->info.stage == MESA_SHADER_VERTEX || Nir->info.stage == MESA_SHADER_FRAGMENT) {
    nir_assign_io_var_locations (Nir, nir_var_shader_in);
    nir_assign_io_var_locations (Nir, nir_var_shader_out);
    nir_lower_io_options IoOpts = (Nir->info.stage == MESA_SHADER_FRAGMENT)
                                    ? nir_lower_io_use_interpolated_input_intrinsics
                                    : static_cast<nir_lower_io_options> (0);
    NIR_PASS (_, Nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, ir3_glsl_type_size, IoOpts);
  }

  NIR_PASS (_, Nir, nir_lower_system_values);
  if (Nir->info.stage == MESA_SHADER_COMPUTE) {
    nir_lower_compute_system_values_options CsvOpts = {};
    CsvOpts.has_base_workgroup_id                   = false;
    NIR_PASS (_, Nir, nir_lower_compute_system_values, &CsvOpts);
  }
  NIR_PASS (_, Nir, nir_opt_dce);
  nir_shader_gather_info (Nir, nir_shader_get_entrypoint (Nir));

  struct ir3_shader_options ShaderOpts = {};
  ir3_finalize_nir (mCompiler, &ShaderOpts.nir_options, Nir);

  // ir3_shader_from_nir takes ownership of Nir (freed by ir3_shader_destroy).
  struct ir3_shader *Shader = ir3_shader_from_nir (mCompiler, Nir, &ShaderOpts);
  if (Shader == nullptr) {
    SetErr (OutError, "ir3_shader_from_nir returned null");
    ralloc_free (Nir);
    return false;
  }

  struct ir3_shader_key      Key     = {};
  struct ir3_shader_variant *Variant = ir3_shader_create_variant (Shader, &Key, Options.CaptureDisassembly);
  if ((Variant == nullptr) || (Variant->bin == nullptr) || (Variant->info.sizedwords == 0u)) {
    SetErr (OutError, "ir3_shader_create_variant failed for " + AirMod.GetBindings ().EntryName);
    if (Variant != nullptr) {
      ralloc_free (Variant);
    }
    ir3_shader_destroy (Shader);
    return false;
  }

  ExtractVariantMetadata (Variant, AirMod.GetBindings (), OutShader);

  ralloc_free (Variant);
  ir3_shader_destroy (Shader);
  return true;
}

bool
AcIr3Compiler::CompileEmptyFragmentShader (AcCompiledShader *OutShader, std::string *OutError)
{
  if (mCompiler == nullptr) {
    SetErr (OutError, "AcIr3Compiler is not initialized");
    return false;
  }
  if (OutShader == nullptr) {
    SetErr (OutError, "Null OutShader");
    return false;
  }

  const nir_shader_compiler_options *NirOpts = ir3_get_compiler_options (mCompiler);
  nir_builder                        FsB = nir_builder_init_simple_shader (MESA_SHADER_FRAGMENT, NirOpts, "empty_fs");
  nir_shader                        *Nir = FsB.shader;
  nir_shader_gather_info (Nir, nir_shader_get_entrypoint (Nir));

  struct ir3_shader_options ShaderOpts = {};
  ir3_finalize_nir (mCompiler, &ShaderOpts.nir_options, Nir);

  struct ir3_shader *Shader = ir3_shader_from_nir (mCompiler, Nir, &ShaderOpts);
  if (Shader == nullptr) {
    SetErr (OutError, "ir3_shader_from_nir failed for empty_fs");
    ralloc_free (Nir);
    return false;
  }

  struct ir3_shader_key      Key     = {};
  struct ir3_shader_variant *Variant = ir3_shader_create_variant (Shader, &Key, false);
  if ((Variant == nullptr) || (Variant->bin == nullptr) || (Variant->info.sizedwords == 0u)) {
    SetErr (OutError, "ir3_shader_create_variant failed for empty_fs");
    if (Variant != nullptr) {
      ralloc_free (Variant);
    }
    ir3_shader_destroy (Shader);
    return false;
  }

  AcShaderBindingMap EmptyBindings;
  EmptyBindings.Stage     = AcShaderStage::Fragment;
  EmptyBindings.EntryName = "empty_fs";
  ExtractVariantMetadata (Variant, EmptyBindings, OutShader);

  ralloc_free (Variant);
  ir3_shader_destroy (Shader);
  return true;
}

} // namespace AcAdreno
