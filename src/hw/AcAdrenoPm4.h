/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "compiler/ir3/AcIr3Compiler.h"
#include "kmd/AcAdrenoKmd.h"

namespace AcAdreno {

enum class AcPixelFormat : uint8_t {
  BGRA8Unorm  = 0,
  RGBA8Unorm  = 1,
  RGBA16Float = 2,
  R8Unorm     = 3,
};

struct AcTextureBinding {
  uint32_t      Slot        = 0;
  uint64_t      GpuIova     = 0;
  uint32_t      Width       = 1;
  uint32_t      Height      = 1;
  uint32_t      BytesPerRow = 0;
  AcPixelFormat Format      = AcPixelFormat::BGRA8Unorm;
};

struct AcBufferBinding {
  uint32_t Slot    = 0;
  uint64_t GpuIova = 0;
};

struct AcComputeDispatchDesc {
  uint32_t                      GridGroups[3] = {1u, 1u, 1u};
  std::vector<AcBufferBinding>  Buffers;
  std::vector<AcTextureBinding> Textures;
  std::vector<AcAirSamplerDesc> Samplers;
  uint64_t                      ScratchTsIova = 0; // 64-byte aligned GPU scratch for CACHE_FLUSH_TS
};

struct AcDrawDesc {
  const AcCompiledShader       *VertexShader   = nullptr;
  const AcCompiledShader       *FragmentShader = nullptr;
  uint32_t                      VertexCount    = 3u;
  uint32_t                      InstanceCount  = 1u;
  uint32_t                      FirstVertex    = 0u;
  bool                          BlendEnable    = false;
  std::vector<AcBufferBinding>  VsBuffers;
  std::vector<AcBufferBinding>  FsBuffers;
  std::vector<AcTextureBinding> FsTextures;
  std::vector<AcAirSamplerDesc> FsSamplers;
};

struct AcRenderPassDesc {
  uint64_t                ColorGpuIova  = 0;
  uint32_t                Width         = 0;
  uint32_t                Height        = 0;
  uint32_t                BytesPerRow   = 0;
  AcPixelFormat           ColorFormat   = AcPixelFormat::BGRA8Unorm;
  bool                    ClearColor    = false;
  float                   ClearRgba[4]  = {0.0f, 0.0f, 0.0f, 1.0f};
  uint64_t                ScratchTsIova = 0; // 64-byte aligned GPU scratch for CCU_FLUSH_COLOR_TS / CACHE_FLUSH_TS
  std::vector<AcDrawDesc> Draws;
};

// Lightweight Adreno A6xx PM4 command stream builder (Type-4 and Type-7 odd-parity packets).
class AcPm4Stream {
public:
  AcPm4Stream () = default;
  void Clear ()
  {
    mDwords.clear ();
  }

  void Emit (uint32_t Dw)
  {
    mDwords.push_back (Dw);
  }
  void Emit64 (uint64_t Val)
  {
    mDwords.push_back (static_cast<uint32_t> (Val & 0xFFFFFFFFULL));
    mDwords.push_back (static_cast<uint32_t> (Val >> 32));
  }

  void Pkt4 (uint32_t Reg, uint32_t Count);
  void Pkt7 (uint32_t Opcode, uint32_t Count);

  void EmitReg (uint32_t Reg, uint32_t Val)
  {
    Pkt4 (Reg, 1u);
    Emit (Val);
  }
  void EmitReg64 (uint32_t Reg, uint64_t Val)
  {
    Pkt4 (Reg, 2u);
    Emit64 (Val);
  }

  void EmitWaitForIdle ();
  void EmitWaitMemWrites ();
  void EmitEventWrite (uint32_t EventType);
  void EmitEventWriteTs (uint32_t EventType, uint64_t TsIova, uint32_t SeqVal = 0u);
  void EmitSetMarker (uint32_t RenderMode);

  const uint32_t *Data () const
  {
    return mDwords.data ();
  }
  uint32_t Count () const
  {
    return static_cast<uint32_t> (mDwords.size ());
  }
  size_t SizeBytes () const
  {
    return mDwords.size () * sizeof (uint32_t);
  }

  // Uploads this PM4 command stream into a linear GPU pool (64-byte aligned) for SubmitIB.
  bool UploadToPool (AcLinearPool &Pool, AcPoolSlice *OutSlice) const;

private:
  std::vector<uint32_t> mDwords;
};

// Encodes an Adreno A6xx 16-dword linear 2D texture descriptor (A6XX_TEX_CONST_0..15).
void EncodeA6xxTexConst2D (uint32_t Out[16], const AcTextureBinding &Tex);

// Encodes an Adreno A6xx 4-dword texture sampler descriptor (A6XX_TEX_SAMP_0..3).
void EncodeA6xxTexSampler (uint32_t Out[4], const AcAirSamplerDesc &Samp);

// Emits an Adreno A6xx Compute Dispatch IB into Cs.
bool EmitComputeDispatch (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader,
                          const AcComputeDispatchDesc &Desc, std::string *OutError = nullptr);

// Emits an Adreno A6xx SYSMEM Direct Render Pass IB into Cs.
bool EmitSysmemRenderPass (AcPm4Stream &Cs, AcLinearPool &Pool, const AcRenderPassDesc &Pass,
                           std::string *OutError = nullptr);

} // namespace AcAdreno
