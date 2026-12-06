/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "compiler/air/AcAirModule.h"
#include "compiler/air/AcAirToNir.h"

struct ir3_compiler;
struct fd_dev_id;
struct fd_dev_info;

namespace AcAdreno {

struct AcIr3UboRange {
  uint32_t Block      = 0;
  uint32_t StartBytes = 0;
  uint32_t EndBytes   = 0;
  uint32_t OffsetVec4 = 0;
};

struct AcIr3IoReg {
  uint32_t Slot     = 0; // gl_varying_slot / gl_vert_attrib / gl_frag_result
  uint8_t  RegId    = 0xFCu;
  uint8_t  CompMask = 0;
  uint8_t  InLoc    = 0;
  bool     Half     = false;
  bool     SysVal   = false;
  bool     Bary     = false;
  bool     Flat     = false;
};

struct AcCompiledShader {
  AcShaderStage      Stage = AcShaderStage::Unknown;
  std::string        EntryName;
  AcShaderBindingMap Bindings;

  // Raw Adreno A6xx machine code (size is a multiple of 32 dwords / 128 bytes).
  std::vector<uint32_t> IsaDwords;
  uint64_t              ResidentIsaIova = 0ULL; // Persistent GPU IOVA when uploaded once per device
  uint32_t              InstrLenUnits   = 0;    // In 128-byte units (SP_*_CTRL_REG0 / INSHWLEN)

  // Register file & constant file footprint.
  uint32_t FullRegCount     = 0;
  uint32_t HalfRegCount     = 0;
  uint32_t ConstLenVec4     = 0;
  uint32_t BranchStack      = 0;
  uint32_t NumSamp          = 0;
  bool     DoubleThreadsize = false;
  bool     MergedRegs       = true;
  bool     EarlyPreamble    = false;
  bool     NeedFullQuad     = false;
  bool     HasSamp          = false;
  bool     HasKill          = false;
  bool     NeedPixLod       = false;
  bool     UsesFragCoord    = false;
  bool     UsesFbRead       = false;
  uint32_t FbReadTexSlot    = UINT32_MAX;

  // Constant buffer layout exported by ir3.
  uint32_t                   DriverParamsOffsetVec4 = 0;
  uint32_t                   DriverParamsSizeVec4   = 0;
  uint32_t                   ImmediatesOffsetVec4   = 0;
  uint32_t                   ConstantDataOffset     = 0;
  uint32_t                   ConstantDataSize       = 0;
  int32_t                    ConstsUboIdx           = -1;
  std::vector<uint32_t>      ImmediateDwords;
  std::vector<AcIr3UboRange> UboRanges;

  // Compute stage specifics.
  uint32_t WorkgroupSize[3]   = {1u, 1u, 1u};
  uint32_t SharedMemBytes     = 0;
  uint8_t  CsWorkgroupIdRegId = 0xFCu;
  uint8_t  CsLocalIdRegId     = 0xFCu;

  // Vertex / Fragment IO linkage metadata.
  std::vector<AcIr3IoReg> Inputs;
  std::vector<AcIr3IoReg> Outputs;
  uint32_t                TotalIn           = 0;
  uint32_t                PvtMemSize        = 0;
  bool                    PvtMemPerWave     = false;
  uint64_t                PvtMemGpuIova     = 0ULL;
  uint32_t                PvtMemPerFiber    = 0u;
  uint32_t                PvtMemPerSp       = 0u;
  uint8_t                 PosRegId          = 0xFCu;
  uint8_t                 PsizeRegId        = 0xFCu;
  uint8_t                 FragCoordRegId    = 0xFCu;
  uint8_t                 FragCoordCompMask = 0u;
  uint8_t                 FaceRegId         = 0xFCu;
  uint8_t                 SampleIdRegId     = 0xFCu;
  uint8_t                 SampleMaskRegId   = 0xFCu;
  uint8_t                 IjRegId[6]        = {0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu, 0xFCu};

  std::string Disassembly;
};

struct AcCompileOptions {
  AcAirToNirOptions                  AirOptions;
  std::vector<AcLinkedFunctionInput> LinkedFunctions;
  bool                               CaptureDisassembly = false;
};

class AcIr3Compiler {
public:
  explicit AcIr3Compiler (uint64_t ChipId = 0x06090000ULL);
  ~AcIr3Compiler ();

  AcIr3Compiler (const AcIr3Compiler &)            = delete;
  AcIr3Compiler &operator= (const AcIr3Compiler &) = delete;

  bool IsValid () const
  {
    return mCompiler != nullptr;
  }
  uint64_t GetChipId () const
  {
    return mChipId;
  }
  const std::string &GetGpuName () const
  {
    return mGpuName;
  }

  // End-to-end compilation: raw AIR bitcode -> LLVM 23 preprocess -> NIR -> Mesa ir3 -> A6xx ISA.
  bool CompileAirBitcode (const uint8_t *BitcodeData, size_t BitcodeSize, const std::string &EntryName,
                          const AcFunctionConstantMap *FuncConstants, const AcCompileOptions &Options,
                          AcCompiledShader *OutShader, std::string *OutError = nullptr);

  // Compiles an already-preprocessed AcAirModule into A6xx ISA.
  bool CompileAirModule (AcAirModule &AirMod, const AcCompileOptions &Options, AcCompiledShader *OutShader,
                         std::string *OutError = nullptr);

  // Compiles a minimal no-op fragment shader (matching Turnip empty_fs) for depth/stencil-only pipelines.
  bool CompileEmptyFragmentShader (AcCompiledShader *OutShader, std::string *OutError = nullptr);

private:
  uint64_t             mChipId = 0;
  std::string          mGpuName;
  struct fd_dev_id    *mDevId    = nullptr;
  struct fd_dev_info  *mDevInfo  = nullptr;
  struct ir3_compiler *mCompiler = nullptr;
};

} // namespace AcAdreno
