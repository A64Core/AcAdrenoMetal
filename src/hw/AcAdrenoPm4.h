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
  BGRA8Unorm          = 0,
  RGBA8Unorm          = 1,
  RGBA16Float         = 2,
  R8Unorm             = 3,
  BGRA8UnormSrgb      = 4,
  RGBA8UnormSrgb      = 5,
  RG8Unorm            = 6,
  R32Float            = 7,
  RGBA32Float         = 8,
  BGR10A2Unorm        = 9,
  RGB10A2Unorm        = 10,
  R16Float            = 11,
  RG16Float           = 12,
  RG32Float           = 13,
  R16Unorm            = 14,
  RG16Unorm           = 15,
  RGBA16Unorm         = 16,
  A8Unorm             = 17,
  Depth32Float        = 18,
  Depth24UnormStencil = 19,
  Stencil8            = 20,
};

enum class AcTextureType : uint8_t {
  Tex2D      = 0,
  Tex1D      = 1,
  Tex2DArray = 2,
  Tex3D      = 3,
  TexCube    = 4,
};

enum class AcVertexFormat : uint8_t {
  Invalid = 0,
  Float,
  Float2,
  Float3,
  Float4,
  Half,
  Half2,
  Half3,
  Half4,
  UChar,
  UChar2,
  UChar3,
  UChar4,
  UCharNormalized,
  UChar2Normalized,
  UChar3Normalized,
  UChar4Normalized,
  Char,
  Char2,
  Char3,
  Char4,
  CharNormalized,
  Char2Normalized,
  Char3Normalized,
  Char4Normalized,
  UShort,
  UShort2,
  UShort3,
  UShort4,
  UShortNormalized,
  UShort2Normalized,
  UShort3Normalized,
  UShort4Normalized,
  Short,
  Short2,
  Short3,
  Short4,
  ShortNormalized,
  Short2Normalized,
  Short3Normalized,
  Short4Normalized,
  Int,
  Int2,
  Int3,
  Int4,
  UInt,
  UInt2,
  UInt3,
  UInt4,
};

enum class AcBlendFactor : uint8_t {
  Zero = 0,
  One,
  SrcColor,
  OneMinusSrcColor,
  SrcAlpha,
  OneMinusSrcAlpha,
  DstColor,
  OneMinusDstColor,
  DstAlpha,
  OneMinusDstAlpha,
  SrcAlphaSaturated,
  BlendColor,
  OneMinusBlendColor,
  BlendAlpha,
  OneMinusBlendAlpha,
  Src1Color,
  OneMinusSrc1Color,
  Src1Alpha,
  OneMinusSrc1Alpha,
};

enum class AcBlendOp : uint8_t {
  Add = 0,
  Subtract,
  ReverseSubtract,
  Min,
  Max,
};

enum class AcCompareFunc : uint8_t {
  Never        = 0,
  Less         = 1,
  Equal        = 2,
  LessEqual    = 3,
  Greater      = 4,
  NotEqual     = 5,
  GreaterEqual = 6,
  Always       = 7,
};

enum class AcStencilOp : uint8_t {
  Keep      = 0,
  Zero      = 1,
  Replace   = 2,
  IncrClamp = 3,
  DecrClamp = 4,
  Invert    = 5,
  IncrWrap  = 6,
  DecrWrap  = 7,
};

struct AcVertexAttrDesc {
  uint32_t       AttrIndex   = 0u;
  uint32_t       BufferIndex = 0u;
  uint32_t       Offset      = 0u;
  AcVertexFormat Format      = AcVertexFormat::Invalid;
};

struct AcVertexLayoutDesc {
  uint32_t BufferIndex = 0u;
  uint32_t Stride      = 0u;
  bool     Instanced   = false;
  uint32_t StepRate    = 1u;
};

struct AcBlendAttachmentDesc {
  bool          Enable    = false;
  AcBlendFactor RgbSrc    = AcBlendFactor::One;
  AcBlendFactor RgbDst    = AcBlendFactor::Zero;
  AcBlendOp     RgbOp     = AcBlendOp::Add;
  AcBlendFactor AlphaSrc  = AcBlendFactor::One;
  AcBlendFactor AlphaDst  = AcBlendFactor::Zero;
  AcBlendOp     AlphaOp   = AcBlendOp::Add;
  uint8_t       WriteMask = 0xFu;
};

struct AcStencilFaceDesc {
  AcCompareFunc Func      = AcCompareFunc::Always;
  AcStencilOp   Fail      = AcStencilOp::Keep;
  AcStencilOp   DepthFail = AcStencilOp::Keep;
  AcStencilOp   Pass      = AcStencilOp::Keep;
  uint8_t       ReadMask  = 0xFFu;
  uint8_t       WriteMask = 0xFFu;
};

struct AcDepthStencilDesc {
  bool              DepthTestEnable  = false;
  bool              DepthWriteEnable = false;
  AcCompareFunc     DepthCompare     = AcCompareFunc::Always;
  bool              StencilEnable    = false;
  AcStencilFaceDesc Front;
  AcStencilFaceDesc Back;
  uint8_t           StencilRefFront = 0u;
  uint8_t           StencilRefBack  = 0u;
};

uint32_t AcPixelFormatBytesPerPixel (AcPixelFormat Fmt);

struct AcTextureBinding {
  uint32_t      Slot          = 0;
  uint64_t      GpuIova       = 0;
  uint32_t      Width         = 1;
  uint32_t      Height        = 1;
  uint32_t      BytesPerRow   = 0;
  AcPixelFormat Format        = AcPixelFormat::BGRA8Unorm;
  uint32_t      Depth         = 1;
  uint32_t      ArrayLength   = 1;
  uint32_t      BytesPerImage = 0;
  AcTextureType Type          = AcTextureType::Tex2D;
};

struct AcBufferBinding {
  uint32_t Slot      = 0;
  uint64_t GpuIova   = 0;
  uint32_t SizeBytes = 0;
};

struct AcComputeDispatchDesc {
  uint32_t                      GridGroups[3]          = {1u, 1u, 1u};
  uint32_t                      LocalSize[3]           = {0u, 0u, 0u}; // 0 => use compiled Shader.WorkgroupSize
  uint32_t                      ThreadgroupMemoryBytes = 0u;
  std::vector<AcBufferBinding>  Buffers;
  std::vector<AcTextureBinding> Textures;
  std::vector<AcAirSamplerDesc> Samplers;
  uint64_t                      ScratchTsIova = 0; // 64-byte aligned GPU scratch for CACHE_FLUSH_TS
};

struct AcDrawDesc {
  const AcCompiledShader         *VertexShader      = nullptr;
  const AcCompiledShader         *FragmentShader    = nullptr;
  uint32_t                        PrimitiveType     = 0u; // 0=TriList, 1=TriStrip, 2=LineList, 3=LineStrip, 4=PointList
  uint32_t                        VertexCount       = 3u;
  uint32_t                        InstanceCount     = 1u;
  uint32_t                        FirstVertex       = 0u;
  uint32_t                        BaseInstance      = 0u;
  bool                            Indexed           = false;
  bool                            IndexTypeU32      = false;
  uint64_t                        IndexGpuIova      = 0ULL;
  uint32_t                        IndexCount        = 0u;
  bool                            HasViewport       = false;
  float                           ViewportX         = 0.0f;
  float                           ViewportY         = 0.0f;
  float                           ViewportW         = 0.0f;
  float                           ViewportH         = 0.0f;
  float                           ViewportZNear     = 0.0f;
  float                           ViewportZFar      = 1.0f;
  bool                            HasScissor        = false;
  uint32_t                        ScissorX          = 0u;
  uint32_t                        ScissorY          = 0u;
  uint32_t                        ScissorW          = 0u;
  uint32_t                        ScissorH          = 0u;
  uint8_t                         CullMode          = 0u; // 0=None, 1=Front, 2=Back
  bool                            FrontFaceCCW      = false;
  bool                            BlendEnable       = false;
  uint8_t                         WriteMask         = 0xFu;
  bool                            HasFullBlendState = false;
  AcBlendAttachmentDesc           BlendAttachments[4];
  float                           BlendColor[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  AcDepthStencilDesc              DepthStencil;
  std::vector<AcVertexAttrDesc>   VertexAttrs;
  std::vector<AcVertexLayoutDesc> VertexLayouts;
  std::vector<AcBufferBinding>    VsBuffers;
  std::vector<AcTextureBinding>   VsTextures;
  std::vector<AcAirSamplerDesc>   VsSamplers;
  std::vector<AcBufferBinding>    FsBuffers;
  std::vector<AcTextureBinding>   FsTextures;
  std::vector<AcAirSamplerDesc>   FsSamplers;
};

struct AcBlit2DCopyDesc {
  uint64_t      SrcGpuIova     = 0ULL;
  uint32_t      SrcWidth       = 0u;
  uint32_t      SrcHeight      = 0u;
  uint32_t      SrcBytesPerRow = 0u;
  AcPixelFormat SrcFormat      = AcPixelFormat::BGRA8Unorm;
  uint32_t      SrcX           = 0u;
  uint32_t      SrcY           = 0u;
  uint64_t      DstGpuIova     = 0ULL;
  uint32_t      DstWidth       = 0u;
  uint32_t      DstHeight      = 0u;
  uint32_t      DstBytesPerRow = 0u;
  AcPixelFormat DstFormat      = AcPixelFormat::BGRA8Unorm;
  uint32_t      DstX           = 0u;
  uint32_t      DstY           = 0u;
  uint32_t      CopyWidth      = 0u;
  uint32_t      CopyHeight     = 0u;
  uint64_t      ScratchTsIova  = 0ULL;
};

struct AcColorAttachmentDesc {
  uint64_t      GpuIova      = 0ULL;
  uint32_t      Width        = 0u;
  uint32_t      Height       = 0u;
  uint32_t      BytesPerRow  = 0u;
  AcPixelFormat Format       = AcPixelFormat::BGRA8Unorm;
  bool          Clear        = false;
  float         ClearRgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct AcRenderPassDesc {
  uint64_t                           ColorGpuIova = 0;
  uint32_t                           Width        = 0;
  uint32_t                           Height       = 0;
  uint32_t                           BytesPerRow  = 0;
  AcPixelFormat                      ColorFormat  = AcPixelFormat::BGRA8Unorm;
  bool                               ClearColor   = false;
  float                              ClearRgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
  std::vector<AcColorAttachmentDesc> ExtraColorAttachments; // RT1..RT3
  uint64_t                           DepthGpuIova       = 0ULL;
  uint32_t                           DepthBytesPerRow   = 0u;
  AcPixelFormat                      DepthFormat        = AcPixelFormat::Depth32Float;
  bool                               ClearDepth         = false;
  float                              ClearDepthVal      = 1.0f;
  uint64_t                           StencilGpuIova     = 0ULL;
  uint32_t                           StencilBytesPerRow = 0u;
  bool                               ClearStencil       = false;
  uint8_t                            ClearStencilVal    = 0u;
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

// Emits an Adreno A6xx A2D 2D texture-to-texture copy IB into Cs.
bool EmitA2dTextureCopy (AcPm4Stream &Cs, const AcBlit2DCopyDesc &Desc, std::string *OutError = nullptr);

} // namespace AcAdreno
