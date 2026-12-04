/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "hw/AcAdrenoPm4.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "compiler/shader_enums.h"
#include "freedreno/registers/adreno/adreno_common.xml.h"
#include "freedreno/registers/adreno/adreno_pm4.xml.h"
#include "freedreno/registers/adreno/a6xx_enums.xml.h"
#include "freedreno/registers/adreno/a7xx_enums.xml.h"
#include "freedreno/registers/adreno/a8xx_enums.xml.h"
#include "freedreno/registers/adreno/a6xx_descriptors.xml.h"
#include "freedreno/registers/adreno/a6xx.xml.h"
#ifdef __FD_DEPRECATED
#undef __FD_DEPRECATED
#define __FD_DEPRECATED
#endif

namespace AcAdreno {

namespace {

constexpr uint8_t  kInvalidReg          = 0xFCu;
constexpr uint32_t kA6xxInstrCacheUnits = 64u;         // 64 * 128B = 8 KiB SP instruction cache
constexpr uint32_t kA6xxSysmemColorOff  = 0x00080000u; // 512 KiB SYSMEM CCU color cache offset

void
SetErr (std::string *OutError, const std::string &Msg)
{
  if (OutError != nullptr) {
    *OutError = Msg;
  }
}

uint32_t
OddParityBit (uint32_t Val)
{
  return (1u - (static_cast<uint32_t> (__builtin_popcount (Val)) & 1u));
}

uint32_t
FloatToU32 (float F)
{
  uint32_t U = 0;
  std::memcpy (&U, &F, sizeof (U));
  return U;
}

float
HalfToFloat (uint16_t H)
{
  uint32_t Sign = (static_cast<uint32_t> (H >> 15) & 1u) << 31;
  uint32_t Exp  = (H >> 10) & 0x1Fu;
  uint32_t Mant = H & 0x3FFu;
  uint32_t Bits = 0;
  if (Exp == 0u) {
    Bits = Sign;
  } else if (Exp == 31u) {
    Bits = Sign | 0x7F800000u | (Mant << 13);
  } else {
    Bits = Sign | ((Exp + 112u) << 23) | (Mant << 13);
  }
  float F = 0.0f;
  std::memcpy (&F, &Bits, sizeof (F));
  return F;
}

enum a6xx_format
ToA6xxFormat (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::BGRA8Unorm:
    case AcPixelFormat::RGBA8Unorm:
    case AcPixelFormat::BGRA8UnormSrgb:
    case AcPixelFormat::RGBA8UnormSrgb:
      return FMT6_8_8_8_8_UNORM;
    case AcPixelFormat::RGBA16Float:
      return FMT6_16_16_16_16_FLOAT;
    case AcPixelFormat::R8Unorm:
      return FMT6_8_UNORM;
    case AcPixelFormat::RG8Unorm:
      return FMT6_8_8_UNORM;
    case AcPixelFormat::R32Float:
      return FMT6_32_FLOAT;
    case AcPixelFormat::RGBA32Float:
      return FMT6_32_32_32_32_FLOAT;
    default:
      return FMT6_8_8_8_8_UNORM;
  }
}

bool
IsSrgbFormat (AcPixelFormat Fmt)
{
  return (Fmt == AcPixelFormat::BGRA8UnormSrgb) || (Fmt == AcPixelFormat::RGBA8UnormSrgb);
}

enum a3xx_color_swap
ToA6xxSwap (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::BGRA8Unorm:
    case AcPixelFormat::BGRA8UnormSrgb:
      return WXYZ; // [B, G, R, A] in memory
    default:
      return WZYX; // [R, G, B, A] in memory
  }
}

uint32_t
BytesPerPixel (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::RGBA32Float:
      return 16u;
    case AcPixelFormat::RGBA16Float:
      return 8u;
    case AcPixelFormat::RG8Unorm:
      return 2u;
    case AcPixelFormat::R8Unorm:
      return 1u;
    default:
      return 4u;
  }
}

enum pc_di_primtype
ToA6xxPrimType (uint32_t PrimType)
{
  switch (PrimType) {
    case 1u:
      return DI_PT_TRISTRIP;
    case 2u:
      return DI_PT_LINELIST;
    case 3u:
      return DI_PT_LINESTRIP;
    case 4u:
      return DI_PT_POINTLIST;
    default:
      return DI_PT_TRILIST;
  }
}

enum a6xx_tex_clamp
ToA6xxWrap (AcSamplerAddressMode Mode)
{
  switch (Mode) {
    case AcSamplerAddressMode::Repeat:
      return A6XX_TEX_REPEAT;
    case AcSamplerAddressMode::MirroredRepeat:
      return A6XX_TEX_MIRROR_REPEAT;
    case AcSamplerAddressMode::ClampToBorder:
    case AcSamplerAddressMode::ClampToZero:
      return A6XX_TEX_CLAMP_TO_BORDER;
    case AcSamplerAddressMode::ClampToEdge:
    default:
      return A6XX_TEX_CLAMP_TO_EDGE;
  }
}

enum a6xx_tex_filter
ToA6xxFilter (AcSamplerFilter F)
{
  return (F == AcSamplerFilter::Linear) ? A6XX_TEX_LINEAR : A6XX_TEX_NEAREST;
}

void
EmitLoadState6Indirect (AcPm4Stream &Cs, uint32_t Opcode, enum a6xx_state_type StateType,
                        enum a6xx_state_block StateBlock, uint32_t DstOff, uint32_t NumUnits, uint64_t SrcIova)
{
  if (NumUnits == 0u) {
    return;
  }
  Cs.Pkt7 (Opcode, 3u);
  Cs.Emit (CP_LOAD_STATE6_0_DST_OFF (DstOff) | CP_LOAD_STATE6_0_STATE_TYPE (StateType) |
           CP_LOAD_STATE6_0_STATE_SRC (SS6_INDIRECT) | CP_LOAD_STATE6_0_STATE_BLOCK (StateBlock) |
           CP_LOAD_STATE6_0_NUM_UNIT (NumUnits));
  Cs.Emit64 (SrcIova);
}

void
EmitLoadState6Direct (AcPm4Stream &Cs, uint32_t Opcode, enum a6xx_state_type StateType,
                      enum a6xx_state_block StateBlock, uint32_t DstOff, uint32_t NumUnits, const uint32_t *Data,
                      uint32_t DwordCount)
{
  if ((NumUnits == 0u) || (DwordCount == 0u)) {
    return;
  }
  Cs.Pkt7 (Opcode, 3u + DwordCount);
  Cs.Emit (CP_LOAD_STATE6_0_DST_OFF (DstOff) | CP_LOAD_STATE6_0_STATE_TYPE (StateType) |
           CP_LOAD_STATE6_0_STATE_SRC (SS6_DIRECT) | CP_LOAD_STATE6_0_STATE_BLOCK (StateBlock) |
           CP_LOAD_STATE6_0_NUM_UNIT (NumUnits));
  Cs.Emit (0u);
  Cs.Emit (0u);
  for (uint32_t i = 0; i < DwordCount; ++i) {
    Cs.Emit (Data[i]);
  }
}

// Builds UBO0 byte payload containing 64-bit GPU IOVAs at offsets matching Bindings.BufferUboOffsets.
bool
UploadStageUbo0AndConsts (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader,
                          const std::vector<AcBufferBinding> &Buffers, uint32_t LoadOpcode,
                          enum a6xx_state_block StateBlock, std::string *OutError)
{
  // 1. Upload pushed UBO0 ranges (A6xx const unit = 4 vec4s / 16 dwords per unit for ST6_CONSTANTS).
  if ((Shader.Bindings.Ubo0SizeBytes > 0u) && !Shader.UboRanges.empty ()) {
    std::vector<uint8_t> Ubo0 (std::max<uint32_t> (Shader.Bindings.Ubo0SizeBytes, 64u), 0u);
    for (const auto &Buf : Buffers) {
      auto It = Shader.Bindings.BufferUboOffsets.find (Buf.Slot);
      if ((It != Shader.Bindings.BufferUboOffsets.end ()) && (It->second + 8u <= Ubo0.size ())) {
        std::memcpy (Ubo0.data () + It->second, &Buf.GpuIova, sizeof (Buf.GpuIova));
      }
    }

    for (const auto &Range : Shader.UboRanges) {
      if (Range.Block != 0u) {
        continue;
      }
      uint32_t RangeBytes = (Range.EndBytes > Range.StartBytes) ? (Range.EndBytes - Range.StartBytes) : 0u;
      if (RangeBytes == 0u) {
        continue;
      }
      // Align copy up to 16-byte vec4 boundary and inline directly via SS6_DIRECT.
      uint32_t CopyBytes = (RangeBytes + 15u) & ~15u;
      if (Range.StartBytes + CopyBytes > Ubo0.size ()) {
        Ubo0.resize (Range.StartBytes + CopyBytes, 0u);
      }
      uint32_t              NumDwords = CopyBytes / 4u;
      std::vector<uint32_t> UboDwords (NumDwords, 0u);
      std::memcpy (UboDwords.data (), Ubo0.data () + Range.StartBytes, CopyBytes);
      (void)Pool;
      EmitLoadState6Direct (Cs, LoadOpcode, ST6_CONSTANTS, StateBlock, Range.OffsetVec4, CopyBytes / 16u,
                            UboDwords.data (), NumDwords);
    }
  }

  // 2. Upload compiler immediate constants at ImmediatesOffsetVec4.
  if (!Shader.ImmediateDwords.empty ()) {
    uint32_t              NumVec4 = static_cast<uint32_t> ((Shader.ImmediateDwords.size () + 3u) / 4u);
    std::vector<uint32_t> Padded (NumVec4 * 4u, 0u);
    std::memcpy (Padded.data (), Shader.ImmediateDwords.data (), Shader.ImmediateDwords.size () * sizeof (uint32_t));
    EmitLoadState6Direct (Cs, LoadOpcode, ST6_CONSTANTS, StateBlock, Shader.ImmediatesOffsetVec4, NumVec4,
                          Padded.data (), NumVec4 * 4u);
  }

  return true;
}

// Uploads texture and sampler descriptor tables (merging external samplers + embedded constexpr samplers).
bool
UploadStageTexturesAndSamplers (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader,
                                const std::vector<AcTextureBinding> &Textures,
                                const std::vector<AcAirSamplerDesc> &ExternalSamplers, uint32_t LoadOpcode,
                                enum a6xx_state_block TexBlock, uint32_t RegTexBase, uint32_t RegSampBase,
                                std::string *OutError)
{
  uint32_t MaxTexSlot = 0u;
  for (const auto &T : Textures) {
    MaxTexSlot = std::max (MaxTexSlot, T.Slot + 1u);
  }

  uint32_t MaxSampSlot = 0u;
  for (const auto &S : ExternalSamplers) {
    MaxSampSlot = std::max (MaxSampSlot, S.Slot + 1u);
  }
  for (const auto &S : Shader.Bindings.EmbeddedSamplers) {
    MaxSampSlot = std::max (MaxSampSlot, S.Slot + 1u);
  }

  if (MaxTexSlot > 0u) {
    std::vector<uint32_t> TexTable (MaxTexSlot * 16u, 0u);
    for (const auto &T : Textures) {
      EncodeA6xxTexConst2D (&TexTable[T.Slot * 16u], T);
    }
    AcPoolSlice Slice;
    if (!Pool.Upload (TexTable.data (), TexTable.size () * sizeof (uint32_t), 64u, &Slice)) {
      SetErr (OutError, "Pool OOM uploading A6xx texture descriptors");
      return false;
    }
    Cs.EmitReg64 (RegTexBase, Slice.GpuIova);
    EmitLoadState6Indirect (Cs, LoadOpcode, ST6_CONSTANTS, TexBlock, 0u, MaxTexSlot, Slice.GpuIova);
  }

  if (MaxSampSlot > 0u) {
    std::vector<uint32_t> SampTable (MaxSampSlot * 4u, 0u);
    for (const auto &S : ExternalSamplers) {
      EncodeA6xxTexSampler (&SampTable[S.Slot * 4u], S);
    }
    for (const auto &S : Shader.Bindings.EmbeddedSamplers) {
      EncodeA6xxTexSampler (&SampTable[S.Slot * 4u], S);
    }
    AcPoolSlice Slice;
    if (!Pool.Upload (SampTable.data (), SampTable.size () * sizeof (uint32_t), 64u, &Slice)) {
      SetErr (OutError, "Pool OOM uploading A6xx sampler descriptors");
      return false;
    }
    Cs.EmitReg64 (RegSampBase, Slice.GpuIova);
    EmitLoadState6Indirect (Cs, LoadOpcode, ST6_SHADER, TexBlock, 0u, MaxSampSlot, Slice.GpuIova);
  }

  return true;
}

uint32_t
CountStageTextures (const std::vector<AcTextureBinding> &Textures)
{
  uint32_t Max = 0u;
  for (const auto &T : Textures) {
    Max = std::max (Max, T.Slot + 1u);
  }
  return Max;
}

uint32_t
CountStageSamplers (const AcCompiledShader &Shader, const std::vector<AcAirSamplerDesc> &ExternalSamplers)
{
  uint32_t Max = 0u;
  for (const auto &S : ExternalSamplers) {
    Max = std::max (Max, S.Slot + 1u);
  }
  for (const auto &S : Shader.Bindings.EmbeddedSamplers) {
    Max = std::max (Max, S.Slot + 1u);
  }
  return Max;
}

// Emits baseline A6xx gen4 non-context and mode registers matching Mesa fd6_emit_restore.
void
EmitA6xxStaticBaseline (AcPm4Stream &Cs)
{
  Cs.Pkt7 (CP_SET_MODE, 1u);
  Cs.Emit (0u);
  Cs.EmitEventWrite (CACHE_INVALIDATE);
  Cs.EmitWaitForIdle ();

  Cs.EmitReg (REG_A6XX_SP_UPDATE_CNTL,
              A6XX_SP_UPDATE_CNTL_VS_STATE | A6XX_SP_UPDATE_CNTL_HS_STATE | A6XX_SP_UPDATE_CNTL_DS_STATE |
                A6XX_SP_UPDATE_CNTL_GS_STATE | A6XX_SP_UPDATE_CNTL_FS_STATE | A6XX_SP_UPDATE_CNTL_CS_STATE |
                A6XX_SP_UPDATE_CNTL_CS_UAV | A6XX_SP_UPDATE_CNTL_GFX_UAV | A6XX_SP_UPDATE_CNTL_CS_SHARED_CONST |
                A6XX_SP_UPDATE_CNTL_GFX_SHARED_CONST | A6XX_SP_UPDATE_CNTL_CS_BINDLESS (0x1Fu) |
                A6XX_SP_UPDATE_CNTL_GFX_BINDLESS (0x1Fu));
  Cs.EmitWaitForIdle ();

  Cs.EmitReg (REG_A6XX_SP_MODE_CNTL,
              A6XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE | A6XX_SP_MODE_CNTL_ISAMMODE (ISAMMODE_GL));
  Cs.EmitReg (REG_A6XX_TPL1_MODE_CNTL,
              A6XX_TPL1_MODE_CNTL_ISAMMODE (ISAMMODE_GL) | A6XX_TPL1_MODE_CNTL_TEXCOORDROUNDMODE (COORD_TRUNCATE) |
                A6XX_TPL1_MODE_CNTL_ARRAYCOORDROUNDMODE (COORD_TRUNCATE) |
                A6XX_TPL1_MODE_CNTL_NEARESTMIPSNAP (CLAMP_ROUND_TRUNCATE) | A6XX_TPL1_MODE_CNTL_DESTDATATYPEOVERRIDE);

  Cs.EmitReg (REG_A6XX_SP_NC_MODE_CNTL_2, 0u);
  Cs.EmitReg (REG_A6XX_VPC_LB_MODE_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE, 0u);
  Cs.EmitReg (REG_A6XX_SP_PERFCTR_SHADER_MASK, 0x3Fu);
  Cs.EmitReg (REG_A6XX_TPL1_UNKNOWN_B605, 0x44u);
  Cs.EmitReg (REG_A6XX_HLSQ_UNKNOWN_BE00, 0x80u);
  Cs.EmitReg (REG_A6XX_HLSQ_UNKNOWN_BE01, 0u);
  Cs.EmitReg (REG_A6XX_HLSQ_SHARED_CONSTS, 0u);
  Cs.EmitReg (REG_A6XX_VPC_UNKNOWN_9211, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0u);

  // Gen4 hardware tuning registers (unprotected in CP_PROTECT).
  Cs.EmitReg (REG_A6XX_SP_UNKNOWN_AAF2, 0x00C00000u);
  Cs.EmitReg (REG_A6XX_PC_MODE_CNTL, 0x1Fu);
  Cs.EmitReg (REG_A6XX_PC_POWER_CNTL, 7u);
  Cs.EmitReg (REG_A6XX_VFD_POWER_CNTL, 7u);
  Cs.EmitReg (REG_A6XX_TPL1_DBG_ECO_CNTL, 0x04C00000u);
  Cs.EmitReg (REG_A6XX_GRAS_DBG_ECO_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_SP_CHICKEN_BITS, 0x00001400u);
  Cs.EmitReg (REG_A6XX_SP_DBG_ECO_CNTL, 0x01200000u);
  Cs.EmitReg (REG_A6XX_HLSQ_DBG_ECO_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_DBG_ECO_CNTL, 0x02000400u);
  Cs.EmitReg (REG_A6XX_UCHE_UNKNOWN_0E12, 1u);
  Cs.EmitReg (REG_A6XX_RB_RBP_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_DBG_ECO_CNTL, 0x00100000u);
}

} // namespace

void
AcPm4Stream::Pkt4 (uint32_t Reg, uint32_t Count)
{
  uint32_t Hdr = (4u << 28) | ((Count & 0x7Fu) << 0) | (OddParityBit (Count & 0x7Fu) << 7) | ((Reg & 0x3FFFFu) << 8) |
                 (OddParityBit (Reg & 0x3FFFFu) << 27);
  Emit (Hdr);
}

void
AcPm4Stream::Pkt7 (uint32_t Opcode, uint32_t Count)
{
  uint32_t Hdr = (7u << 28) | ((Count & 0x7FFFu) << 0) | (OddParityBit (Count & 0x7FFFu) << 15) |
                 ((Opcode & 0x7Fu) << 16) | (OddParityBit (Opcode & 0x7Fu) << 23);
  Emit (Hdr);
}

void
AcPm4Stream::EmitWaitForIdle ()
{
  Pkt7 (CP_WAIT_FOR_IDLE, 0u);
}

void
AcPm4Stream::EmitWaitMemWrites ()
{
  Pkt7 (CP_WAIT_MEM_WRITES, 0u);
}

void
AcPm4Stream::EmitEventWrite (uint32_t EventType)
{
  Pkt7 (CP_EVENT_WRITE, 1u);
  Emit (EventType);
}

void
AcPm4Stream::EmitEventWriteTs (uint32_t EventType, uint64_t TsIova, uint32_t SeqVal)
{
  Pkt7 (CP_EVENT_WRITE, 4u);
  Emit (EventType);
  Emit64 (TsIova);
  Emit (SeqVal);
}

void
AcPm4Stream::EmitSetMarker (uint32_t RenderMode)
{
  Pkt7 (CP_SET_MARKER, 1u);
  Emit (A6XX_CP_SET_MARKER_0_MODE (static_cast<enum a6xx_marker> (RenderMode)));
}

bool
AcPm4Stream::UploadToPool (AcLinearPool &Pool, AcPoolSlice *OutSlice) const
{
  if (mDwords.empty ()) {
    return false;
  }
  return Pool.Upload (mDwords.data (), SizeBytes (), 64u, OutSlice);
}

uint32_t
AcPixelFormatBytesPerPixel (AcPixelFormat Fmt)
{
  return BytesPerPixel (Fmt);
}

void
EncodeA6xxTexConst2D (uint32_t Out[16], const AcTextureBinding &Tex)
{
  std::memset (Out, 0, 16u * sizeof (uint32_t));
  uint32_t Pitch = (Tex.BytesPerRow != 0u) ? Tex.BytesPerRow : ((Tex.Width * BytesPerPixel (Tex.Format) + 63u) & ~63u);

  // A6XX_TEX_MEMOBJ_0: tile mode, format, swap, swizzle (RGBA identity), 1 mip level.
  Out[0] = A6XX_TEX_MEMOBJ_0_FMT (ToA6xxFormat (Tex.Format)) | A6XX_TEX_MEMOBJ_0_TILE_MODE (TILE6_LINEAR) |
           A6XX_TEX_MEMOBJ_0_SWAP (ToA6xxSwap (Tex.Format)) | A6XX_TEX_MEMOBJ_0_SWIZ_X (A6XX_TEX_X) |
           A6XX_TEX_MEMOBJ_0_SWIZ_Y (A6XX_TEX_Y) | A6XX_TEX_MEMOBJ_0_SWIZ_Z (A6XX_TEX_Z) |
           A6XX_TEX_MEMOBJ_0_SWIZ_W (A6XX_TEX_W) | A6XX_TEX_MEMOBJ_0_MIPLVLS (0u) |
           (IsSrgbFormat (Tex.Format) ? A6XX_TEX_MEMOBJ_0_SRGB : 0u);

  // A6XX_TEX_MEMOBJ_1: width, height.
  Out[1] = A6XX_TEX_MEMOBJ_1_WIDTH (Tex.Width) | A6XX_TEX_MEMOBJ_1_HEIGHT (Tex.Height);

  // A6XX_TEX_MEMOBJ_2: pitch (in bytes via helper macro), type = 2D.
  Out[2] = A6XX_TEX_MEMOBJ_2_PITCH (Pitch) | A6XX_TEX_MEMOBJ_2_TYPE (A6XX_TEX_2D);

  // A6XX_TEX_MEMOBJ_3: array pitch / tile_all.
  Out[3] = 0u;

  // A6XX_TEX_MEMOBJ_4 / 5: 64-bit GPU base address + depth = 1.
  Out[4] = static_cast<uint32_t> (Tex.GpuIova & 0xFFFFFFFFULL);
  Out[5] = static_cast<uint32_t> ((Tex.GpuIova >> 32) & 0x1FFFFu) | A6XX_TEX_MEMOBJ_5_DEPTH (1u);
}

void
EncodeA6xxTexSampler (uint32_t Out[4], const AcAirSamplerDesc &Samp)
{
  std::memset (Out, 0, 4u * sizeof (uint32_t));

  bool  MipLinear = (Samp.MipFilter == AcSamplerMipFilter::Linear);
  bool  MipNone   = (Samp.MipFilter == AcSamplerMipFilter::None);
  float MinLod    = MipNone ? 0.0f : std::min (std::max (HalfToFloat (Samp.LodMinHalf), 0.0f), 15.9f);
  float MaxLod    = MipNone ? 0.0f : std::min (std::max (HalfToFloat (Samp.LodMaxHalf), 0.0f), 15.9f);

  Out[0] =
    (MipLinear ? A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR : 0u) | A6XX_TEX_SAMP_0_XY_MAG (ToA6xxFilter (Samp.MagFilter)) |
    A6XX_TEX_SAMP_0_XY_MIN (ToA6xxFilter (Samp.MinFilter)) | A6XX_TEX_SAMP_0_WRAP_S (ToA6xxWrap (Samp.SAddress)) |
    A6XX_TEX_SAMP_0_WRAP_T (ToA6xxWrap (Samp.TAddress)) | A6XX_TEX_SAMP_0_WRAP_R (ToA6xxWrap (Samp.RAddress));

  Out[1] = (MipNone ? A6XX_TEX_SAMP_1_MIPFILTER_LINEAR_FAR : 0u) |
           (!Samp.NormalizedCoords ? A6XX_TEX_SAMP_1_UNNORM_COORDS : 0u) | A6XX_TEX_SAMP_1_MIN_LOD (MinLod) |
           A6XX_TEX_SAMP_1_MAX_LOD (MaxLod);

  bool NeedsBorder =
    (Samp.SAddress == AcSamplerAddressMode::ClampToBorder) || (Samp.SAddress == AcSamplerAddressMode::ClampToZero) ||
    (Samp.TAddress == AcSamplerAddressMode::ClampToBorder) || (Samp.TAddress == AcSamplerAddressMode::ClampToZero);
  if (NeedsBorder) {
    enum a6xx_fast_border_color FastBorder = A6XX_BORDER_COLOR_0_0_0_0;
    if (Samp.BorderColor == 1u) {
      FastBorder = A6XX_BORDER_COLOR_0_0_0_1;
    } else if (Samp.BorderColor == 2u) {
      FastBorder = A6XX_BORDER_COLOR_1_1_1_1;
    }
    Out[2] = A6XX_TEX_SAMP_2_FASTBORDERCOLOREN | A6XX_TEX_SAMP_2_FASTBORDERCOLOR (FastBorder);
  }
}

bool
EmitComputeDispatch (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader,
                     const AcComputeDispatchDesc &Desc, std::string *OutError)
{
  if ((Shader.Stage != AcShaderStage::Compute) || Shader.IsaDwords.empty ()) {
    SetErr (OutError, "Invalid compute shader for EmitComputeDispatch");
    return false;
  }

  // 1. Upload compiled ISA (128-byte aligned).
  AcPoolSlice IsaSlice;
  if (!Pool.Upload (Shader.IsaDwords.data (), Shader.IsaDwords.size () * sizeof (uint32_t), 128u, &IsaSlice)) {
    SetErr (OutError, "Pool OOM uploading compute ISA");
    return false;
  }

  // 2. Preamble: static baseline state, then enter RM6_COMPUTE.
  EmitA6xxStaticBaseline (Cs);
  Cs.EmitSetMarker (RM6_COMPUTE);

  // 3. SP_CS_CONST_CONFIG + SP_CS_CONFIG.
  uint32_t ConstLen = std::max<uint32_t> (Shader.ConstLenVec4, 4u);
  Cs.EmitReg (REG_A6XX_SP_CS_CONST_CONFIG,
              A6XX_SP_CS_CONST_CONFIG_CONSTLEN (ConstLen) | A6XX_SP_CS_CONST_CONFIG_ENABLED);

  uint32_t NumTex  = CountStageTextures (Desc.Textures);
  uint32_t NumSamp = CountStageSamplers (Shader, Desc.Samplers);
  Cs.EmitReg (REG_A6XX_SP_CS_CONFIG,
              A6XX_SP_CS_CONFIG_ENABLED | A6XX_SP_CS_CONFIG_NTEX (NumTex) | A6XX_SP_CS_CONFIG_NSAMP (NumSamp));

  // 4. SP_CS_CNTL_0 / INSTR_SIZE / PC_OFFSET / BASE / PVT_MEM.
  enum a6xx_threadsize ThrSz = Shader.DoubleThreadsize ? THREAD128 : THREAD64;
  Cs.EmitReg (REG_A6XX_SP_CS_CNTL_0, A6XX_SP_CS_CNTL_0_HALFREGFOOTPRINT (Shader.HalfRegCount) |
                                       A6XX_SP_CS_CNTL_0_FULLREGFOOTPRINT (Shader.FullRegCount) |
                                       A6XX_SP_CS_CNTL_0_BRANCHSTACK (Shader.BranchStack) |
                                       A6XX_SP_CS_CNTL_0_THREADSIZE (ThrSz) |
                                       (Shader.EarlyPreamble ? A6XX_SP_CS_CNTL_0_EARLYPREAMBLE : 0u) |
                                       (Shader.MergedRegs ? A6XX_SP_CS_CNTL_0_MERGEDREGS : 0u));

  uint32_t                 SharedKb = std::max<uint32_t> ((Shader.SharedMemBytes + 1023u) / 1024u, 1u);
  enum a6xx_const_ram_mode ConstMode =
    (ConstLen > 256u) ? CONSTLEN_512
                      : ((ConstLen > 192u) ? CONSTLEN_256 : ((ConstLen > 128u) ? CONSTLEN_192 : CONSTLEN_128));
  uint32_t CsCntl1 = A6XX_SP_CS_CNTL_1_SHARED_SIZE (SharedKb) | A6XX_SP_CS_CNTL_1_CONSTANTRAMMODE (ConstMode);
  Cs.EmitReg (REG_A6XX_SP_CS_CNTL_1, CsCntl1);
  // a6xx_gen4 (has_lpac=true) requires mirrored HLSQ_CS_CTRL_REG1.
  Cs.EmitReg (REG_A6XX_HLSQ_CS_CTRL_REG1, CsCntl1);

  Cs.EmitReg (REG_A6XX_SP_CS_INSTR_SIZE, Shader.InstrLenUnits);
  Cs.EmitReg (REG_A6XX_SP_CS_PROGRAM_COUNTER_OFFSET, 0u);
  Cs.EmitReg64 (REG_A6XX_SP_CS_BASE, IsaSlice.GpuIova);
  Cs.EmitReg (REG_A6XX_SP_CS_PVT_MEM_PARAM, 0u);
  Cs.EmitReg64 (REG_A6XX_SP_CS_PVT_MEM_BASE, 0ULL);
  Cs.EmitReg (REG_A6XX_SP_CS_PVT_MEM_SIZE, 0u);
  Cs.EmitReg (REG_A6XX_SP_CS_PVT_MEM_STACK_OFFSET, 0u);

  // 5. Workgroup ID / Local ID register routing (including LPAC WIE registers on a6xx_gen4).
  uint32_t WgReg    = Shader.CsWorkgroupIdRegId;
  uint32_t LocalReg = Shader.CsLocalIdRegId;
  uint32_t WgCfg =
    A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID (WgReg) | A6XX_SP_CS_CONST_CONFIG_0_WGSIZECONSTID (kInvalidReg) |
    A6XX_SP_CS_CONST_CONFIG_0_WGOFFSETCONSTID (kInvalidReg) | A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID (LocalReg);
  Cs.EmitReg (REG_A6XX_SP_CS_CONST_CONFIG_0, WgCfg);
  Cs.EmitReg (REG_A6XX_SP_CS_WGE_CNTL,
              A6XX_SP_CS_WGE_CNTL_LINEARLOCALIDREGID (kInvalidReg) | A6XX_SP_CS_WGE_CNTL_THREADSIZE (ThrSz));
  Cs.EmitReg (REG_A6XX_SP_CS_WIE_CNTL_0, WgCfg);
  Cs.EmitReg (REG_A6XX_SP_CS_WIE_CNTL_1,
              A6XX_SP_CS_WIE_CNTL_1_LINEARLOCALIDREGID (kInvalidReg) | A6XX_SP_CS_WIE_CNTL_1_THREADSIZE (ThrSz));

  // 6. Preload compute shader instructions into SP cache.
  uint32_t PreloadUnits = std::min (Shader.InstrLenUnits, kA6xxInstrCacheUnits);
  EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_FRAG, ST6_SHADER, SB6_CS_SHADER, 0u, PreloadUnits, IsaSlice.GpuIova);

  uint32_t Lx = (Desc.LocalSize[0] != 0u) ? Desc.LocalSize[0] : std::max<uint32_t> (Shader.WorkgroupSize[0], 1u);
  uint32_t Ly = (Desc.LocalSize[1] != 0u) ? Desc.LocalSize[1] : std::max<uint32_t> (Shader.WorkgroupSize[1], 1u);
  uint32_t Lz = (Desc.LocalSize[2] != 0u) ? Desc.LocalSize[2] : std::max<uint32_t> (Shader.WorkgroupSize[2], 1u);
  uint32_t Gx = std::max<uint32_t> (Desc.GridGroups[0], 1u);
  uint32_t Gy = std::max<uint32_t> (Desc.GridGroups[1], 1u);
  uint32_t Gz = std::max<uint32_t> (Desc.GridGroups[2], 1u);

  // 7. Upload driver params (workgroup size, num workgroups, workgroup offset = 0).
  if (Shader.DriverParamsSizeVec4 > 0u) {
    uint32_t Params[16] = {};
    // ir3 CS driver param layout (fd6_const.cc):
    // vec4[0]: { num_workgroups.x, y, z, work_dim }
    // vec4[1]: { base_group.x, y, z, subgroup_size }
    // vec4[2]: { local_size.x, y, z, 0 }
    Params[0]        = Gx;
    Params[1]        = Gy;
    Params[2]        = Gz;
    Params[3]        = 3u;
    Params[4]        = 0u;
    Params[5]        = 0u;
    Params[6]        = 0u;
    Params[7]        = (ThrSz == THREAD128) ? 128u : 64u;
    Params[8]        = Lx;
    Params[9]        = Ly;
    Params[10]       = Lz;
    Params[11]       = 0u;
    uint32_t NumVec4 = std::min<uint32_t> (Shader.DriverParamsSizeVec4, 4u);
    EmitLoadState6Direct (Cs, CP_LOAD_STATE6_FRAG, ST6_CONSTANTS, SB6_CS_SHADER, Shader.DriverParamsOffsetVec4, NumVec4,
                          Params, NumVec4 * 4u);
  }

  // 8. Upload UBO0 buffer pointers, immediates, textures, and samplers.
  if (!UploadStageUbo0AndConsts (Cs, Pool, Shader, Desc.Buffers, CP_LOAD_STATE6_FRAG, SB6_CS_SHADER, OutError)) {
    return false;
  }
  if (!UploadStageTexturesAndSamplers (Cs, Pool, Shader, Desc.Textures, Desc.Samplers, CP_LOAD_STATE6_FRAG, SB6_CS_TEX,
                                       REG_A6XX_SP_CS_TEXMEMOBJ_BASE, REG_A6XX_SP_CS_SAMPLER_BASE, OutError)) {
    return false;
  }

  // 9. Program NDRANGE & KERNEL_GROUP and launch CP_EXEC_CS.

  Cs.Pkt4 (REG_A6XX_SP_CS_NDRANGE_0, 7u);
  Cs.Emit (A6XX_SP_CS_NDRANGE_0_KERNELDIM (3u) | A6XX_SP_CS_NDRANGE_0_LOCALSIZEX (Lx - 1u) |
           A6XX_SP_CS_NDRANGE_0_LOCALSIZEY (Ly - 1u) | A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ (Lz - 1u));
  Cs.Emit (Lx * Gx);
  Cs.Emit (0u);
  Cs.Emit (Ly * Gy);
  Cs.Emit (0u);
  Cs.Emit (Lz * Gz);
  Cs.Emit (0u);

  Cs.Pkt4 (REG_A6XX_SP_CS_KERNEL_GROUP_X, 3u);
  Cs.Emit (Gx);
  Cs.Emit (Gy);
  Cs.Emit (Gz);

  Cs.Pkt7 (CP_EXEC_CS, 4u);
  Cs.Emit (0u);
  Cs.Emit (Gx);
  Cs.Emit (Gy);
  Cs.Emit (Gz);

  // 10. Flush GPU caches to DRAM so CPU readback sees computed results cleanly.
  Cs.EmitWaitForIdle ();
  if (Desc.ScratchTsIova != 0ULL) {
    Cs.EmitEventWriteTs (CACHE_FLUSH_TS, Desc.ScratchTsIova, 1u);
  } else {
    Cs.EmitEventWrite (CACHE_FLUSH);
  }
  Cs.EmitWaitMemWrites ();
  Cs.EmitWaitForIdle ();
  return true;
}

bool
EmitSysmemRenderPass (AcPm4Stream &Cs, AcLinearPool &Pool, const AcRenderPassDesc &Pass, std::string *OutError)
{
  if ((Pass.ColorGpuIova == 0ULL) || (Pass.Width == 0u) || (Pass.Height == 0u)) {
    SetErr (OutError, "Invalid render pass target geometry or IOVA");
    return false;
  }

  uint32_t Pitch =
    (Pass.BytesPerRow != 0u) ? Pass.BytesPerRow : ((Pass.Width * BytesPerPixel (Pass.ColorFormat) + 63u) & ~63u);

  // 1. Baseline 3D restore state (matches Mesa fd6_emit_restore + fd6_emit_sysmem_prep).
  EmitA6xxStaticBaseline (Cs);

  // Disable all inherited draw state groups & VFD buffers.
  Cs.Pkt7 (CP_SET_DRAW_STATE, 3u);
  Cs.Emit (CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS);
  Cs.Emit64 (0ULL);

  Cs.EmitReg (REG_A6XX_RB_CCU_CNTL, A6XX_RB_CCU_CNTL_COLOR_CACHE_SIZE (CCU_CACHE_SIZE_FULL) |
                                      A6XX_RB_CCU_CNTL_DEPTH_CACHE_SIZE (CCU_CACHE_SIZE_FULL) |
                                      A6XX_RB_CCU_CNTL_DEPTH_OFFSET (0u) |
                                      A6XX_RB_CCU_CNTL_COLOR_OFFSET (kA6xxSysmemColorOff));
  Cs.EmitReg (REG_A6XX_VFD_MODE_CNTL, A6XX_VFD_MODE_CNTL_VERTEX | A6XX_VFD_MODE_CNTL_INSTANCE);
  Cs.EmitReg (REG_A6XX_RB_MODE_CNTL, 0x10u);
  Cs.EmitReg (REG_A6XX_GRAS_MODE_CNTL, 0x2u);
  Cs.EmitReg (REG_A6XX_GRAS_SC_CNTL, A6XX_GRAS_SC_CNTL_CCUSINGLECACHELINESIZE (2u));
  Cs.EmitReg (REG_A6XX_VFD_RENDER_MODE, RENDERING_PASS);
  Cs.EmitReg (REG_A6XX_VPC_SO_OVERRIDE, A6XX_VPC_SO_OVERRIDE_DISABLE);
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_LRZ_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_DEPTH_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_STENCIL_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_DEPTH_BUFFER_INFO, 0u);
  Cs.EmitReg (REG_A6XX_RB_DEPTH_PLANE_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_DEPTH_PLANE_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_PC_STEREO_RENDERING_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VFD_STEREO_RENDERING_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_SO_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_CNTL, 0u); // No face culling by default
  Cs.EmitReg (REG_A6XX_GRAS_CL_CNTL, A6XX_GRAS_CL_CNTL_ZERO_GB_SCALE_Z | A6XX_GRAS_CL_CNTL_VP_CLIP_CODE_IGNORE);
  Cs.EmitReg (REG_A6XX_GRAS_CL_ARRAY_SIZE, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_CL_GUARDBAND_CLIP_ADJ, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_POINT_MINMAX,
              A6XX_GRAS_SU_POINT_MINMAX_MIN (1.0f) | A6XX_GRAS_SU_POINT_MINMAX_MAX (1.0f));
  Cs.EmitReg (REG_A6XX_GRAS_SU_POINT_SIZE, A6XX_GRAS_SU_POINT_SIZE (1.0f));
  Cs.EmitReg (REG_A6XX_GRAS_SU_POLY_OFFSET_SCALE, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_POLY_OFFSET_OFFSET, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_POLY_OFFSET_OFFSET_CLAMP, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_DEPTH_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_STENCIL_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_DEPTH_BUFFER_INFO, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_PS_INPUT_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SU_VS_SIV_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_RAST_CNTL, A6XX_VPC_RAST_CNTL_MODE (POLYMODE6_TRIANGLES));
  Cs.EmitReg (REG_A6XX_PC_DGEN_RAST_CNTL, A6XX_PC_DGEN_RAST_CNTL_MODE (POLYMODE6_TRIANGLES));
  Cs.EmitReg (REG_A6XX_PC_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_PC_PS_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_PC_RAST_STREAM_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_RAST_STREAM_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_REPLACE_MODE_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_ROTATION_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_VPC_UNKNOWN_9210, 0u);
  Cs.EmitReg (REG_A6XX_PC_DGEN_SU_CONSERVATIVE_RAS_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_TPL1_PS_ROTATION_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_TPL1_PS_SWIZZLE_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_SP_UNKNOWN_A9A8, 0u);
  Cs.EmitReg (REG_A6XX_SP_GFX_USIZE, 0u);
  Cs.EmitReg (REG_A6XX_RB_ALPHA_TEST_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_DITHER_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_DEPTH_BOUND_MIN, A6XX_RB_DEPTH_BOUND_MIN (0.0f));
  Cs.EmitReg (REG_A6XX_RB_DEPTH_BOUND_MAX, A6XX_RB_DEPTH_BOUND_MAX (1.0f));
  Cs.EmitReg (REG_A6XX_RB_PS_SAMPLEFREQ_CNTL, 0u);
  Cs.Pkt4 (REG_A6XX_RB_UNKNOWN_8818, 7u);
  for (uint32_t i = 0; i < 7u; ++i) {
    Cs.Emit (0u);
  }
  Cs.EmitReg (REG_A6XX_RB_UNKNOWN_88F0, 0u);
  Cs.EmitReg (REG_A6XX_RB_UNKNOWN_8A00, 0u);
  Cs.EmitReg (REG_A6XX_RB_UNKNOWN_8A10, 0u);
  Cs.EmitReg (REG_A6XX_RB_UNKNOWN_8A20, 0u);
  Cs.EmitReg (REG_A6XX_RB_UNKNOWN_8A30, 0u);
  for (uint32_t i = 0; i < 32u; ++i) {
    Cs.EmitReg (REG_A6XX_VFD_VERTEX_BUFFER_SIZE (i), 0u);
  }
  Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_3, A6XX_SP_REG_PROG_ID_3_LINELENGTHREGID (kInvalidReg) |
                                           A6XX_SP_REG_PROG_ID_3_FOVEATIONQUALITYREGID (kInvalidReg));

  // Disable inactive HS/DS/GS stages.
  Cs.EmitReg (REG_A6XX_SP_HS_CONFIG, 0u);
  Cs.EmitReg (REG_A6XX_SP_DS_CONFIG, 0u);
  Cs.EmitReg (REG_A6XX_SP_GS_CONFIG, 0u);
  Cs.EmitReg (REG_A6XX_SP_HS_CONST_CONFIG, 0u);
  Cs.EmitReg (REG_A6XX_SP_DS_CONST_CONFIG, 0u);
  Cs.EmitReg (REG_A6XX_SP_GS_CONST_CONFIG, 0u);

  // 2. Optional A2D SYSMEM color clear (RM6_BLIT2DSCALE).
  if (Pass.ClearColor) {
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    Cs.EmitWaitForIdle ();
    Cs.EmitSetMarker (RM6_BLIT2DSCALE);

    uint32_t A2dBltCntl = A6XX_RB_A2D_BLT_CNTL_SOLID_COLOR |
                          A6XX_RB_A2D_BLT_CNTL_COLOR_FORMAT (ToA6xxFormat (Pass.ColorFormat)) |
                          A6XX_RB_A2D_BLT_CNTL_MASK (0xFu);
    Cs.EmitReg (REG_A6XX_RB_A2D_BLT_CNTL, A2dBltCntl);
    Cs.EmitReg (REG_A6XX_GRAS_A2D_BLT_CNTL, A2dBltCntl);
    Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_INFO,
                A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT (ToA6xxFormat (Pass.ColorFormat)) |
                  A6XX_RB_A2D_DEST_BUFFER_INFO_TILE_MODE (TILE6_LINEAR) |
                  A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP (ToA6xxSwap (Pass.ColorFormat)));
    Cs.EmitReg64 (REG_A6XX_RB_A2D_DEST_BUFFER_BASE, Pass.ColorGpuIova);
    Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_PITCH, A6XX_RB_A2D_DEST_BUFFER_PITCH (Pitch));

    auto ToByte = [] (float F) -> uint32_t {
      float Clamped = std::min (std::max (F, 0.0f), 1.0f);
      return static_cast<uint32_t> (std::lround (Clamped * 255.0f)) & 0xFFu;
    };
    Cs.Pkt4 (REG_A6XX_RB_A2D_CLEAR_COLOR_DW0, 4u);
    Cs.Emit (ToByte (Pass.ClearRgba[0]));
    Cs.Emit (ToByte (Pass.ClearRgba[1]));
    Cs.Emit (ToByte (Pass.ClearRgba[2]));
    Cs.Emit (ToByte (Pass.ClearRgba[3]));

    Cs.Pkt4 (REG_A6XX_GRAS_A2D_DEST_TL, 2u);
    Cs.Emit (A6XX_GRAS_A2D_DEST_TL_X (0u) | A6XX_GRAS_A2D_DEST_TL_Y (0u));
    Cs.Emit (A6XX_GRAS_A2D_DEST_BR_X (Pass.Width - 1u) | A6XX_GRAS_A2D_DEST_BR_Y (Pass.Height - 1u));

    Cs.Pkt7 (CP_BLIT, 1u);
    Cs.Emit (CP_BLIT_0_OP (BLIT_OP_SCALE));

    Cs.EmitWaitForIdle ();
    if (Pass.ScratchTsIova != 0ULL) {
      Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Pass.ScratchTsIova, 1u);
    }
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    Cs.EmitWaitForIdle ();
  }

  // 3. Enter SYSMEM Direct Render mode (RM6_DIRECT_RENDER).
  Cs.EmitSetMarker (RM6_DIRECT_RENDER);
  Cs.Pkt7 (CP_SKIP_IB2_ENABLE_GLOBAL, 1u);
  Cs.Emit (0u);
  Cs.Pkt7 (CP_SKIP_IB2_ENABLE_LOCAL, 1u);
  Cs.Emit (1u);
  Cs.Pkt7 (CP_SET_VISIBILITY_OVERRIDE, 1u);
  Cs.Emit (1u);

  // Bin / render mode: SYSMEM direct rendering.
  Cs.EmitReg (REG_A6XX_RB_WINDOW_OFFSET, A6XX_RB_WINDOW_OFFSET_X (0u) | A6XX_RB_WINDOW_OFFSET_Y (0u));
  Cs.EmitReg (REG_A6XX_GRAS_SC_WINDOW_SCISSOR_TL,
              A6XX_GRAS_SC_WINDOW_SCISSOR_TL_X (0u) | A6XX_GRAS_SC_WINDOW_SCISSOR_TL_Y (0u));
  Cs.EmitReg (REG_A6XX_GRAS_SC_WINDOW_SCISSOR_BR,
              A6XX_GRAS_SC_WINDOW_SCISSOR_BR_X (Pass.Width - 1u) | A6XX_GRAS_SC_WINDOW_SCISSOR_BR_Y (Pass.Height - 1u));
  Cs.EmitReg (REG_A6XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0u);
  Cs.Pkt4 (REG_A6XX_GRAS_SC_SCREEN_SCISSOR (0u), 2u);
  Cs.Emit (A6XX_GRAS_SC_SCREEN_SCISSOR_TL_X (0u) | A6XX_GRAS_SC_SCREEN_SCISSOR_TL_Y (0u));
  Cs.Emit (A6XX_GRAS_SC_SCREEN_SCISSOR_BR_X (Pass.Width - 1u) | A6XX_GRAS_SC_SCREEN_SCISSOR_BR_Y (Pass.Height - 1u));

  Cs.EmitReg (REG_A6XX_GRAS_SC_BIN_CNTL, A6XX_GRAS_SC_BIN_CNTL_RENDER_MODE (RENDERING_PASS) |
                                           A6XX_GRAS_SC_BIN_CNTL_BUFFERS_LOCATION (BUFFERS_IN_SYSMEM));
  Cs.EmitReg (REG_A6XX_RB_CNTL,
              A6XX_RB_CNTL_RENDER_MODE (RENDERING_PASS) | A6XX_RB_CNTL_BUFFERS_LOCATION (BUFFERS_IN_SYSMEM));
  Cs.EmitReg (REG_A6XX_RB_RENDER_CNTL, 0u);

  // Viewport: Metal NDC x in [-1, 1], y in [-1, 1] (top-down -> yscale = -h/2, yoff = h/2), z in [0, 1].
  float HalfW = 0.5f * static_cast<float> (Pass.Width);
  float HalfH = 0.5f * static_cast<float> (Pass.Height);
  Cs.Pkt4 (REG_A6XX_GRAS_CL_VIEWPORT (0u), 6u);
  Cs.Emit (FloatToU32 (HalfW));  // XOFFSET
  Cs.Emit (FloatToU32 (HalfW));  // XSCALE
  Cs.Emit (FloatToU32 (HalfH));  // YOFFSET
  Cs.Emit (FloatToU32 (-HalfH)); // YSCALE (Metal top-down Y)
  Cs.Emit (FloatToU32 (0.0f));   // ZOFFSET
  Cs.Emit (FloatToU32 (1.0f));   // ZSCALE

  Cs.Pkt4 (REG_A6XX_GRAS_CL_VIEWPORT_ZCLAMP (0u), 2u);
  Cs.Emit (FloatToU32 (0.0f));
  Cs.Emit (FloatToU32 (1.0f));

  Cs.Pkt4 (REG_A6XX_GRAS_SC_VIEWPORT_SCISSOR (0u), 2u);
  Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_X (0u) | A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_Y (0u));
  Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_X (Pass.Width - 1u) |
           A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_Y (Pass.Height - 1u));
  Cs.EmitReg (REG_A6XX_RB_VIEWPORT_ZCLAMP_MIN, A6XX_RB_VIEWPORT_ZCLAMP_MIN (0.0f));
  Cs.EmitReg (REG_A6XX_RB_VIEWPORT_ZCLAMP_MAX, A6XX_RB_VIEWPORT_ZCLAMP_MAX (1.0f));

  // MSAA = 1x.
  Cs.EmitReg (REG_A6XX_GRAS_SC_RAS_MSAA_CNTL, A6XX_GRAS_SC_RAS_MSAA_CNTL_SAMPLES (MSAA_ONE));
  Cs.EmitReg (REG_A6XX_GRAS_SC_DEST_MSAA_CNTL,
              A6XX_GRAS_SC_DEST_MSAA_CNTL_SAMPLES (MSAA_ONE) | A6XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE);
  Cs.EmitReg (REG_A6XX_RB_RAS_MSAA_CNTL, A6XX_RB_RAS_MSAA_CNTL_SAMPLES (MSAA_ONE));
  Cs.EmitReg (REG_A6XX_RB_DEST_MSAA_CNTL,
              A6XX_RB_DEST_MSAA_CNTL_SAMPLES (MSAA_ONE) | A6XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE);
  Cs.EmitReg (REG_A6XX_TPL1_RAS_MSAA_CNTL, A6XX_TPL1_RAS_MSAA_CNTL_SAMPLES (MSAA_ONE));
  Cs.EmitReg (REG_A6XX_TPL1_DEST_MSAA_CNTL,
              A6XX_TPL1_DEST_MSAA_CNTL_SAMPLES (MSAA_ONE) | A6XX_TPL1_DEST_MSAA_CNTL_MSAA_DISABLE);

  // Program RB_MRT[0] for SYSMEM linear render target.
  Cs.EmitReg (REG_A6XX_RB_PS_MRT_CNTL, A6XX_RB_PS_MRT_CNTL_MRT (1u));
  Cs.EmitReg (REG_A6XX_SP_PS_MRT_CNTL, A6XX_SP_PS_MRT_CNTL_MRT (1u));
  Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_MASK, A6XX_RB_PS_OUTPUT_MASK_RT0 (0xFu));
  Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_MASK, A6XX_SP_PS_OUTPUT_MASK_RT0 (0xFu));
  Cs.EmitReg (REG_A6XX_RB_SRGB_CNTL, IsSrgbFormat (Pass.ColorFormat) ? A6XX_RB_SRGB_CNTL_SRGB_MRT0 : 0u);
  Cs.EmitReg (REG_A6XX_RB_MRT (0u) + 2u, A6XX_RB_MRT_BUF_INFO_COLOR_FORMAT (ToA6xxFormat (Pass.ColorFormat)) |
                                           A6XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE (TILE6_LINEAR) |
                                           A6XX_RB_MRT_BUF_INFO_COLOR_SWAP (ToA6xxSwap (Pass.ColorFormat)));
  Cs.EmitReg (REG_A6XX_SP_PS_MRT (0u), A6XX_SP_PS_MRT_REG_COLOR_FORMAT (ToA6xxFormat (Pass.ColorFormat)));
  Cs.EmitReg (REG_A6XX_RB_MRT_PITCH (0u), A6XX_RB_MRT_PITCH (Pitch));
  Cs.EmitReg (REG_A6XX_RB_MRT_ARRAY_PITCH (0u), A6XX_RB_MRT_ARRAY_PITCH (Pitch * Pass.Height));
  Cs.EmitReg64 (REG_A6XX_RB_MRT_BASE (0u), Pass.ColorGpuIova);
  Cs.EmitReg (REG_A6XX_RB_MRT_BASE_GMEM (0u), 0u);

  // 4. Emit each draw in the render pass.
  for (const auto &Draw : Pass.Draws) {
    if ((Draw.VertexShader == nullptr) || (Draw.FragmentShader == nullptr) || Draw.VertexShader->IsaDwords.empty () ||
        Draw.FragmentShader->IsaDwords.empty ()) {
      SetErr (OutError, "Draw requires valid compiled VS and FS");
      return false;
    }

    const AcCompiledShader &Vs = *Draw.VertexShader;
    const AcCompiledShader &Fs = *Draw.FragmentShader;

    // Upload VS & FS ISA (128-byte aligned).
    AcPoolSlice VsSlice;
    AcPoolSlice FsSlice;
    if (!Pool.Upload (Vs.IsaDwords.data (), Vs.IsaDwords.size () * sizeof (uint32_t), 128u, &VsSlice) ||
        !Pool.Upload (Fs.IsaDwords.data (), Fs.IsaDwords.size () * sizeof (uint32_t), 128u, &FsSlice)) {
      SetErr (OutError, "Pool OOM uploading VS/FS ISA");
      return false;
    }

    // Per-draw dynamic viewport, scissor, and rasterizer cull/winding state.
    if (Draw.HasViewport && (Draw.ViewportW > 0.0f) && (Draw.ViewportH > 0.0f)) {
      float VpHalfW = 0.5f * Draw.ViewportW;
      float VpHalfH = 0.5f * Draw.ViewportH;
      float ZMin    = std::min (Draw.ViewportZNear, Draw.ViewportZFar);
      float ZMax    = std::max (Draw.ViewportZNear, Draw.ViewportZFar);
      Cs.Pkt4 (REG_A6XX_GRAS_CL_VIEWPORT (0u), 6u);
      Cs.Emit (FloatToU32 (Draw.ViewportX + VpHalfW));
      Cs.Emit (FloatToU32 (VpHalfW));
      Cs.Emit (FloatToU32 (Draw.ViewportY + VpHalfH));
      Cs.Emit (FloatToU32 (-VpHalfH));
      Cs.Emit (FloatToU32 (Draw.ViewportZNear));
      Cs.Emit (FloatToU32 (Draw.ViewportZFar - Draw.ViewportZNear));
      Cs.Pkt4 (REG_A6XX_GRAS_CL_VIEWPORT_ZCLAMP (0u), 2u);
      Cs.Emit (FloatToU32 (ZMin));
      Cs.Emit (FloatToU32 (ZMax));
      Cs.EmitReg (REG_A6XX_RB_VIEWPORT_ZCLAMP_MIN, A6XX_RB_VIEWPORT_ZCLAMP_MIN (ZMin));
      Cs.EmitReg (REG_A6XX_RB_VIEWPORT_ZCLAMP_MAX, A6XX_RB_VIEWPORT_ZCLAMP_MAX (ZMax));
    }

    if (Draw.HasScissor && (Draw.ScissorW > 0u) && (Draw.ScissorH > 0u)) {
      uint32_t Sx0 = std::min (Draw.ScissorX, Pass.Width - 1u);
      uint32_t Sy0 = std::min (Draw.ScissorY, Pass.Height - 1u);
      uint32_t Sx1 = std::min (Draw.ScissorX + Draw.ScissorW - 1u, Pass.Width - 1u);
      uint32_t Sy1 = std::min (Draw.ScissorY + Draw.ScissorH - 1u, Pass.Height - 1u);
      Cs.Pkt4 (REG_A6XX_GRAS_SC_VIEWPORT_SCISSOR (0u), 2u);
      Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_X (Sx0) | A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_Y (Sy0));
      Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_X (Sx1) | A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_Y (Sy1));
    }

    uint32_t SuCntl = 0u;
    if (Draw.CullMode == 1u) {
      SuCntl |= A6XX_GRAS_SU_CNTL_CULL_FRONT;
    } else if (Draw.CullMode == 2u) {
      SuCntl |= A6XX_GRAS_SU_CNTL_CULL_BACK;
    }
    if (!Draw.FrontFaceCCW) {
      SuCntl |= A6XX_GRAS_SU_CNTL_FRONT_CW;
    }
    Cs.EmitReg (REG_A6XX_GRAS_SU_CNTL, SuCntl);

    // Blend control for RT0.
    uint32_t Mask = static_cast<uint32_t> (Draw.WriteMask & 0xFu);
    if (Draw.BlendEnable) {
      Cs.EmitReg (REG_A6XX_RB_MRT_CONTROL (0u),
                  A6XX_RB_MRT_CONTROL_COLOR_BLEND_EN | A6XX_RB_MRT_CONTROL_ALPHA_BLEND_EN |
                    A6XX_RB_MRT_CONTROL_ROP_CODE (ROP_COPY) | A6XX_RB_MRT_CONTROL_COMPONENT_ENABLE (Mask));
      Cs.EmitReg (REG_A6XX_RB_MRT_BLEND_CONTROL (0u),
                  A6XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR (FACTOR_ONE) |
                    A6XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE (BLEND_DST_PLUS_SRC) |
                    A6XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR (FACTOR_ONE_MINUS_SRC_ALPHA) |
                    A6XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR (FACTOR_ONE) |
                    A6XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE (BLEND_DST_PLUS_SRC) |
                    A6XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR (FACTOR_ONE_MINUS_SRC_ALPHA));
    } else {
      Cs.EmitReg (REG_A6XX_RB_MRT_CONTROL (0u),
                  A6XX_RB_MRT_CONTROL_ROP_CODE (ROP_COPY) | A6XX_RB_MRT_CONTROL_COMPONENT_ENABLE (Mask));
      Cs.EmitReg (REG_A6XX_RB_MRT_BLEND_CONTROL (0u), 0u);
    }
    Cs.EmitReg (REG_A6XX_RB_BLEND_CNTL, A6XX_RB_BLEND_CNTL_BLEND_READS_DEST (Draw.BlendEnable ? 1u : 0u) |
                                          A6XX_RB_BLEND_CNTL_INDEPENDENT_BLEND |
                                          A6XX_RB_BLEND_CNTL_SAMPLE_MASK (0xFFFFu));
    Cs.EmitReg (REG_A6XX_SP_BLEND_CNTL, A6XX_SP_BLEND_CNTL_ENABLE_BLEND (Draw.BlendEnable ? 1u : 0u));

    // ---- Vertex Shader Program State ----
    uint32_t VsConstLen = std::max<uint32_t> (Vs.ConstLenVec4, 4u);
    Cs.EmitReg (REG_A6XX_SP_VS_CONST_CONFIG,
                A6XX_SP_VS_CONST_CONFIG_CONSTLEN (VsConstLen) | A6XX_SP_VS_CONST_CONFIG_ENABLED);
    Cs.EmitReg (REG_A6XX_SP_VS_CONFIG, A6XX_SP_VS_CONFIG_ENABLED);
    Cs.EmitReg (REG_A6XX_SP_VS_CNTL_0, A6XX_SP_VS_CNTL_0_HALFREGFOOTPRINT (Vs.HalfRegCount) |
                                         A6XX_SP_VS_CNTL_0_FULLREGFOOTPRINT (Vs.FullRegCount) |
                                         A6XX_SP_VS_CNTL_0_BRANCHSTACK (Vs.BranchStack) |
                                         (Vs.EarlyPreamble ? A6XX_SP_VS_CNTL_0_EARLYPREAMBLE : 0u) |
                                         (Vs.MergedRegs ? A6XX_SP_VS_CNTL_0_MERGEDREGS : 0u));
    Cs.EmitReg (REG_A6XX_SP_VS_INSTR_SIZE, Vs.InstrLenUnits);
    Cs.EmitReg (REG_A6XX_SP_VS_PROGRAM_COUNTER_OFFSET, 0u);
    Cs.EmitReg64 (REG_A6XX_SP_VS_BASE, VsSlice.GpuIova);
    Cs.EmitReg (REG_A6XX_SP_VS_PVT_MEM_PARAM, 0u);
    Cs.EmitReg64 (REG_A6XX_SP_VS_PVT_MEM_BASE, 0ULL);
    Cs.EmitReg (REG_A6XX_SP_VS_PVT_MEM_SIZE, 0u);
    Cs.EmitReg (REG_A6XX_SP_VS_PVT_MEM_STACK_OFFSET, 0u);

    // Link VS outputs -> VPC -> FS inputs.
    struct VsOutLink {
      uint8_t RegId;
      uint8_t CompMask;
      uint8_t OutLoc;
    };
    std::vector<VsOutLink> Links;
    uint32_t               NextVpcLoc = 0u;
    uint8_t                PosVpcLoc  = 0xFFu;

    // Map FS varying slots -> their exact ir3 inloc & component mask!
    struct FsVaryingInfo {
      uint8_t InLoc;
      uint8_t CompMask;
    };
    std::unordered_map<uint32_t, FsVaryingInfo> FsSlotInfo;
    uint32_t                                    VarMask[4] = {};
    for (const auto &In : Fs.Inputs) {
      if (!In.SysVal && In.Bary) {
        FsSlotInfo[In.Slot] = {In.InLoc, In.CompMask};
        uint32_t Comps      = static_cast<uint32_t> (__builtin_popcount (In.CompMask));
        for (uint32_t c = 0; c < Comps; ++c) {
          uint32_t Loc = static_cast<uint32_t> (In.InLoc) + c;
          if (Loc < 128u) {
            VarMask[Loc / 32u] |= (1u << (Loc % 32u));
          }
        }
        uint32_t End = static_cast<uint32_t> (In.InLoc) + Comps;
        NextVpcLoc   = std::max (NextVpcLoc, End);
      }
    }

    for (const auto &Out : Vs.Outputs) {
      if (Out.Slot == VARYING_SLOT_POS) {
        PosVpcLoc = static_cast<uint8_t> (NextVpcLoc);
        Links.push_back ({Out.RegId, 0xFu, PosVpcLoc});
        NextVpcLoc += 4u;
      } else {
        auto It = FsSlotInfo.find (Out.Slot);
        if (It != FsSlotInfo.end ()) {
          Links.push_back ({Out.RegId, It->second.CompMask, It->second.InLoc});
        }
      }
    }
    if (PosVpcLoc == 0xFFu) {
      PosVpcLoc = 0u;
    }

    uint32_t TotalVsOut = static_cast<uint32_t> (Links.size ());
    Cs.EmitReg (REG_A6XX_SP_VS_OUTPUT_CNTL, A6XX_SP_VS_OUTPUT_CNTL_OUT (TotalVsOut));
    for (uint32_t i = 0; i < (TotalVsOut + 1u) / 2u; ++i) {
      const auto &A = Links[i * 2u];
      uint32_t    V = A6XX_SP_VS_OUTPUT_REG_A_REGID (A.RegId) | A6XX_SP_VS_OUTPUT_REG_A_COMPMASK (A.CompMask);
      if (i * 2u + 1u < TotalVsOut) {
        const auto &B = Links[i * 2u + 1u];
        V |= A6XX_SP_VS_OUTPUT_REG_B_REGID (B.RegId) | A6XX_SP_VS_OUTPUT_REG_B_COMPMASK (B.CompMask);
      }
      Cs.EmitReg (REG_A6XX_SP_VS_OUTPUT (i), V);
    }
    for (uint32_t i = 0; i < (TotalVsOut + 3u) / 4u; ++i) {
      uint32_t V = 0u;
      for (uint32_t j = 0; j < 4u && (i * 4u + j) < TotalVsOut; ++j) {
        V |= (static_cast<uint32_t> (Links[i * 4u + j].OutLoc) & 0xFFu) << (j * 8u);
      }
      Cs.EmitReg (REG_A6XX_SP_VS_VPC_DEST (i), V);
    }

    // VFD system values (vertex_id / instance_id).
    uint8_t VertexIdReg   = kInvalidReg;
    uint8_t InstanceIdReg = kInvalidReg;
    for (const auto &In : Vs.Inputs) {
      if (In.SysVal && (In.Slot == SYSTEM_VALUE_VERTEX_ID)) {
        VertexIdReg = In.RegId;
      } else if (In.SysVal && (In.Slot == SYSTEM_VALUE_INSTANCE_ID)) {
        InstanceIdReg = In.RegId;
      }
    }
    Cs.Pkt4 (REG_A6XX_VFD_CNTL_0, 7u);
    Cs.Emit (A6XX_VFD_CNTL_0_FETCH_CNT (0u) | A6XX_VFD_CNTL_0_DECODE_CNT (0u));
    Cs.Emit (A6XX_VFD_CNTL_1_REGID4VTX (VertexIdReg) | A6XX_VFD_CNTL_1_REGID4INST (InstanceIdReg) |
             A6XX_VFD_CNTL_1_REGID4PRIMID (kInvalidReg) | A6XX_VFD_CNTL_1_REGID4VIEWID (kInvalidReg));
    Cs.Emit (A6XX_VFD_CNTL_2_REGID_HSRELPATCHID (kInvalidReg) | A6XX_VFD_CNTL_2_REGID_INVOCATIONID (kInvalidReg));
    Cs.Emit (A6XX_VFD_CNTL_3_REGID_DSPRIMID (kInvalidReg) | A6XX_VFD_CNTL_3_REGID_DSRELPATCHID (kInvalidReg) |
             A6XX_VFD_CNTL_3_REGID_TESSX (kInvalidReg) | A6XX_VFD_CNTL_3_REGID_TESSY (kInvalidReg));
    Cs.Emit (A6XX_VFD_CNTL_4_REGID_DSVIEWID (kInvalidReg));
    Cs.Emit (A6XX_VFD_CNTL_5_REGID_GSHEADER (kInvalidReg) | A6XX_VFD_CNTL_5_REGID_GSVIEWID (kInvalidReg));
    Cs.Emit (0u);

    // VPC & PC linkage.
    uint32_t StrideInVpc = std::max<uint32_t> (NextVpcLoc, 4u);
    Cs.EmitReg (REG_A6XX_VPC_VS_CNTL, A6XX_VPC_VS_CNTL_STRIDE_IN_VPC (StrideInVpc) |
                                        A6XX_VPC_VS_CNTL_POSITIONLOC (PosVpcLoc) | A6XX_VPC_VS_CNTL_PSIZELOC (0xFFu));
    Cs.EmitReg (REG_A6XX_PC_VS_CNTL, A6XX_PC_VS_CNTL_STRIDE_IN_VPC (StrideInVpc));
    Cs.EmitReg (REG_A6XX_GRAS_CL_VS_CLIP_CULL_DISTANCE, 0u);
    Cs.EmitReg (REG_A6XX_VPC_VS_CLIP_CULL_CNTL, A6XX_VPC_VS_CLIP_CULL_CNTL_CLIP_DIST_03_LOC (0xFFu) |
                                                  A6XX_VPC_VS_CLIP_CULL_CNTL_CLIP_DIST_47_LOC (0xFFu));
    Cs.EmitReg (REG_A6XX_VPC_VS_CLIP_CULL_CNTL_V2, A6XX_VPC_VS_CLIP_CULL_CNTL_V2_CLIP_DIST_03_LOC (0xFFu) |
                                                     A6XX_VPC_VS_CLIP_CULL_CNTL_V2_CLIP_DIST_47_LOC (0xFFu));
    Cs.EmitReg (REG_A6XX_VPC_VS_SIV_CNTL, A6XX_VPC_VS_SIV_CNTL_LAYERLOC (0xFFu) | A6XX_VPC_VS_SIV_CNTL_VIEWLOC (0xFFu) |
                                            A6XX_VPC_VS_SIV_CNTL_SHADINGRATELOC (0xFFu));
    Cs.EmitReg (REG_A6XX_VPC_VS_SIV_CNTL_V2, A6XX_VPC_VS_SIV_CNTL_V2_LAYERLOC (0xFFu) |
                                               A6XX_VPC_VS_SIV_CNTL_V2_VIEWLOC (0xFFu) |
                                               A6XX_VPC_VS_SIV_CNTL_V2_SHADINGRATELOC (0xFFu));
    Cs.Pkt4 (REG_A6XX_VPC_VARYING_LM_TRANSFER_CNTL (0u), 4u);
    for (uint32_t i = 0; i < 4u; ++i) {
      Cs.Emit (~VarMask[i]);
    }

    // ---- Fragment Shader Program State ----
    uint32_t FsConstLen = std::max<uint32_t> (Fs.ConstLenVec4, 4u);
    uint32_t FsNumTex   = CountStageTextures (Draw.FsTextures);
    uint32_t FsNumSamp  = CountStageSamplers (Fs, Draw.FsSamplers);
    Cs.EmitReg (REG_A6XX_SP_PS_CONST_CONFIG,
                A6XX_SP_PS_CONST_CONFIG_CONSTLEN (FsConstLen) | A6XX_SP_PS_CONST_CONFIG_ENABLED);
    Cs.EmitReg (REG_A6XX_SP_PS_CONFIG,
                A6XX_SP_PS_CONFIG_ENABLED | A6XX_SP_PS_CONFIG_NTEX (FsNumTex) | A6XX_SP_PS_CONFIG_NSAMP (FsNumSamp));

    enum a6xx_threadsize FsThrSz = Fs.DoubleThreadsize ? THREAD128 : THREAD64;
    Cs.EmitReg (
      REG_A6XX_SP_PS_CNTL_0,
      A6XX_SP_PS_CNTL_0_HALFREGFOOTPRINT (Fs.HalfRegCount) | A6XX_SP_PS_CNTL_0_FULLREGFOOTPRINT (Fs.FullRegCount) |
        A6XX_SP_PS_CNTL_0_BRANCHSTACK (Fs.BranchStack) | A6XX_SP_PS_CNTL_0_THREADSIZE (FsThrSz) |
        ((Fs.TotalIn != 0u) ? A6XX_SP_PS_CNTL_0_VARYING : 0u) | (Fs.NeedFullQuad ? A6XX_SP_PS_CNTL_0_LODPIXMASK : 0u) |
        A6XX_SP_PS_CNTL_0_INOUTREGOVERLAP | (Fs.NeedPixLod ? A6XX_SP_PS_CNTL_0_PIXLODENABLE : 0u) |
        (Fs.EarlyPreamble ? A6XX_SP_PS_CNTL_0_EARLYPREAMBLE : 0u) |
        (Fs.MergedRegs ? A6XX_SP_PS_CNTL_0_MERGEDREGS : 0u));
    Cs.EmitReg (REG_A6XX_SP_PS_INSTR_SIZE, Fs.InstrLenUnits);
    Cs.EmitReg (REG_A6XX_SP_PS_PROGRAM_COUNTER_OFFSET, 0u);
    Cs.EmitReg64 (REG_A6XX_SP_PS_BASE, FsSlice.GpuIova);
    Cs.EmitReg (REG_A6XX_SP_PS_PVT_MEM_PARAM, 0u);
    Cs.EmitReg64 (REG_A6XX_SP_PS_PVT_MEM_BASE, 0ULL);
    Cs.EmitReg (REG_A6XX_SP_PS_PVT_MEM_SIZE, 0u);
    Cs.EmitReg (REG_A6XX_SP_PS_PVT_MEM_STACK_OFFSET, 0u);
    Cs.EmitReg (REG_A6XX_SP_PS_WAVE_CNTL,
                A6XX_SP_PS_WAVE_CNTL_THREADSIZE (FsThrSz) | ((Fs.TotalIn != 0u) ? A6XX_SP_PS_WAVE_CNTL_VARYINGS : 0u));

    // FS color0 output register routing.
    uint8_t Color0Reg  = 0u;
    bool    Color0Half = false;
    for (const auto &Out : Fs.Outputs) {
      if (Out.Slot == FRAG_RESULT_DATA0) {
        Color0Reg  = Out.RegId;
        Color0Half = Out.Half;
        break;
      }
    }
    Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_CNTL, A6XX_SP_PS_OUTPUT_CNTL_DEPTH_REGID (kInvalidReg) |
                                              A6XX_SP_PS_OUTPUT_CNTL_SAMPMASK_REGID (kInvalidReg) |
                                              A6XX_SP_PS_OUTPUT_CNTL_STENCILREF_REGID (kInvalidReg));
    Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_REG (0u),
                A6XX_SP_PS_OUTPUT_REG_REGID (Color0Reg) | (Color0Half ? A6XX_SP_PS_OUTPUT_REG_HALF_PRECISION : 0u));

    // FS input barycentric & sysval registers (SP_REG_PROG_ID_0..2, RB_INTERP_CNTL, GRAS_CL_INTERP_CNTL, VPC_PS_CNTL).
    uint8_t IjPerspPixel = Fs.IjRegId[0];
    uint8_t IjLinearPix  = Fs.IjRegId[3];
    bool    UsesIjPersp  = (IjPerspPixel != kInvalidReg);
    bool    UsesIjLinear = (IjLinearPix != kInvalidReg);
    uint8_t FragCoordReg = Fs.UsesFragCoord ? Fs.FragCoordRegId : kInvalidReg;

    Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_0,
                A6XX_SP_REG_PROG_ID_0_FACEREGID (kInvalidReg) | A6XX_SP_REG_PROG_ID_0_SAMPLEID (kInvalidReg) |
                  A6XX_SP_REG_PROG_ID_0_SAMPLEMASK (kInvalidReg) | A6XX_SP_REG_PROG_ID_0_CENTERRHW (kInvalidReg));
    Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_1, A6XX_SP_REG_PROG_ID_1_IJ_PERSP_PIXEL (IjPerspPixel) |
                                             A6XX_SP_REG_PROG_ID_1_IJ_LINEAR_PIXEL (IjLinearPix) |
                                             A6XX_SP_REG_PROG_ID_1_IJ_PERSP_CENTROID (Fs.IjRegId[1]) |
                                             A6XX_SP_REG_PROG_ID_1_IJ_LINEAR_CENTROID (Fs.IjRegId[4]));
    Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_2, A6XX_SP_REG_PROG_ID_2_IJ_PERSP_SAMPLE (Fs.IjRegId[2]) |
                                             A6XX_SP_REG_PROG_ID_2_IJ_LINEAR_SAMPLE (Fs.IjRegId[5]) |
                                             A6XX_SP_REG_PROG_ID_2_XYCOORDREGID (FragCoordReg) |
                                             A6XX_SP_REG_PROG_ID_2_ZWCOORDREGID (kInvalidReg));

    uint32_t InterpCntl = (UsesIjPersp ? A6XX_RB_INTERP_CNTL_IJ_PERSP_PIXEL : 0u) |
                          (UsesIjLinear ? A6XX_RB_INTERP_CNTL_IJ_LINEAR_PIXEL : 0u) |
                          (Fs.UsesFragCoord ? A6XX_RB_INTERP_CNTL_COORD_MASK (0xFu) : 0u);
    Cs.EmitReg (REG_A6XX_RB_INTERP_CNTL, InterpCntl | ((Fs.TotalIn != 0u) ? A6XX_RB_INTERP_CNTL_INTERP_EN : 0u));
    Cs.EmitReg (REG_A6XX_GRAS_CL_INTERP_CNTL, InterpCntl);
    Cs.EmitReg (REG_A6XX_RB_PS_INPUT_CNTL,
                Fs.UsesFragCoord ? A6XX_RB_PS_INPUT_CNTL_FRAGCOORDSAMPLEMODE (FRAGCOORD_CENTER) : 0u);
    Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_CNTL, (Fs.HasKill ? A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_Z : 0u));
    Cs.EmitReg (REG_A6XX_VPC_PS_CNTL, A6XX_VPC_PS_CNTL_NUMNONPOSVAR (Fs.TotalIn) | A6XX_VPC_PS_CNTL_PRIMIDLOC (0xFFu) |
                                        ((Fs.TotalIn != 0u) ? A6XX_VPC_PS_CNTL_VARYING : 0u) |
                                        A6XX_VPC_PS_CNTL_VIEWIDLOC (0xFFu));
    Cs.EmitReg (REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL,
                A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT (0u) |
                  (UsesIjPersp ? 0u : A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE));

    // Varying interpolation modes (default smooth=0, flat=2 per 2-bit slot).
    uint32_t InterpModes[8] = {};
    for (const auto &In : Fs.Inputs) {
      if (!In.SysVal && In.Bary && In.Flat) {
        uint32_t Comps = static_cast<uint32_t> (__builtin_popcount (In.CompMask));
        for (uint32_t c = 0; c < Comps; ++c) {
          uint32_t Loc = static_cast<uint32_t> (In.InLoc) + c;
          if (Loc < 128u) {
            InterpModes[Loc / 16u] |= (2u << ((Loc % 16u) * 2u));
          }
        }
      }
    }
    Cs.Pkt4 (REG_A6XX_VPC_VARYING_INTERP_MODE (0u), 8u);
    for (uint32_t i = 0; i < 8u; ++i) {
      Cs.Emit (InterpModes[i]);
    }
    Cs.Pkt4 (REG_A6XX_VPC_VARYING_REPLACE_MODE (0u), 8u);
    for (uint32_t i = 0; i < 8u; ++i) {
      Cs.Emit (0u);
    }

    // ---- Preload VS/FS shaders, UBO0 constants, immediates, and FS textures/samplers ----
    EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_GEOM, ST6_SHADER, SB6_VS_SHADER, 0u,
                            std::min (Vs.InstrLenUnits, kA6xxInstrCacheUnits), VsSlice.GpuIova);
    EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_FRAG, ST6_SHADER, SB6_FS_SHADER, 0u,
                            std::min (Fs.InstrLenUnits, kA6xxInstrCacheUnits), FsSlice.GpuIova);

    if (!UploadStageUbo0AndConsts (Cs, Pool, Vs, Draw.VsBuffers, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER, OutError)) {
      return false;
    }
    if (!UploadStageUbo0AndConsts (Cs, Pool, Fs, Draw.FsBuffers, CP_LOAD_STATE6_FRAG, SB6_FS_SHADER, OutError)) {
      return false;
    }
    if (!UploadStageTexturesAndSamplers (Cs, Pool, Fs, Draw.FsTextures, Draw.FsSamplers, CP_LOAD_STATE6_FRAG,
                                         SB6_FS_TEX, REG_A6XX_SP_PS_TEXMEMOBJ_BASE, REG_A6XX_SP_PS_SAMPLER_BASE,
                                         OutError)) {
      return false;
    }

    // ---- Emit CP_DRAW_INDX_OFFSET (non-indexed or DMA indexed) ----
    Cs.EmitReg (REG_A6XX_VFD_INDEX_OFFSET, Draw.FirstVertex);
    Cs.EmitReg (REG_A6XX_VFD_INSTANCE_START_OFFSET, Draw.BaseInstance);
    enum pc_di_primtype Prim = ToA6xxPrimType (Draw.PrimitiveType);
    if (Draw.Indexed && (Draw.IndexGpuIova != 0ULL) && (Draw.IndexCount > 0u)) {
      enum a4xx_index_size IdxSz = Draw.IndexTypeU32 ? INDEX4_SIZE_32_BIT : INDEX4_SIZE_16_BIT;
      Cs.Pkt7 (CP_DRAW_INDX_OFFSET, 7u);
      Cs.Emit (CP_DRAW_INDX_OFFSET_0_PRIM_TYPE (Prim) | CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT (DI_SRC_SEL_DMA) |
               CP_DRAW_INDX_OFFSET_0_VIS_CULL (IGNORE_VISIBILITY) | CP_DRAW_INDX_OFFSET_0_INDEX_SIZE (IdxSz));
      Cs.Emit (Draw.InstanceCount);
      Cs.Emit (Draw.IndexCount);
      Cs.Emit (0u); // first index offset
      Cs.Emit64 (Draw.IndexGpuIova);
      Cs.Emit (Draw.IndexCount); // max indices
    } else {
      Cs.Pkt7 (CP_DRAW_INDX_OFFSET, 3u);
      Cs.Emit (CP_DRAW_INDX_OFFSET_0_PRIM_TYPE (Prim) | CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT (DI_SRC_SEL_AUTO_INDEX) |
               CP_DRAW_INDX_OFFSET_0_VIS_CULL (IGNORE_VISIBILITY));
      Cs.Emit (Draw.InstanceCount);
      Cs.Emit (Draw.VertexCount);
    }
  }

  // 5. End-of-pass CCU color flush & UCHE flush to DRAM so CPU readback sees rendered pixels immediately.
  Cs.EmitWaitForIdle ();
  if (Pass.ScratchTsIova != 0ULL) {
    Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Pass.ScratchTsIova, 2u);
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    Cs.EmitEventWriteTs (CACHE_FLUSH_TS, Pass.ScratchTsIova + 16ULL, 3u);
  } else {
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    Cs.EmitEventWrite (CACHE_FLUSH);
  }
  Cs.EmitWaitMemWrites ();
  Cs.EmitWaitForIdle ();
  return true;
}

bool
EmitA2dTextureCopy (AcPm4Stream &Cs, const AcBlit2DCopyDesc &Desc, std::string *OutError)
{
  if ((Desc.SrcGpuIova == 0ULL) || (Desc.DstGpuIova == 0ULL) || (Desc.CopyWidth == 0u) || (Desc.CopyHeight == 0u) ||
      (Desc.SrcWidth == 0u) || (Desc.SrcHeight == 0u) || (Desc.DstWidth == 0u) || (Desc.DstHeight == 0u)) {
    SetErr (OutError, "Invalid A2D texture copy parameters");
    return false;
  }

  uint32_t SrcPitch =
    (Desc.SrcBytesPerRow != 0u) ? Desc.SrcBytesPerRow : ((Desc.SrcWidth * BytesPerPixel (Desc.SrcFormat) + 63u) & ~63u);
  uint32_t DstPitch =
    (Desc.DstBytesPerRow != 0u) ? Desc.DstBytesPerRow : ((Desc.DstWidth * BytesPerPixel (Desc.DstFormat) + 63u) & ~63u);
  if (((SrcPitch & 63u) != 0u) || ((DstPitch & 63u) != 0u)) {
    SetErr (OutError, "A2D texture copy requires 64-byte aligned pitches");
    return false;
  }

  Cs.Pkt7 (CP_SET_MODE, 1u);
  Cs.Emit (0u);
  Cs.EmitEventWrite (CACHE_INVALIDATE);
  Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
  Cs.EmitWaitForIdle ();
  Cs.EmitSetMarker (RM6_BLIT2DSCALE);

  // Configure full CCU color cache at GMEM +1 MiB and quarter depth cache at 0 (matches KMD A2D path).
  Cs.EmitReg (REG_A6XX_RB_CCU_CNTL,
              A6XX_RB_CCU_CNTL_GMEM_FAST_CLEAR_DISABLE | A6XX_RB_CCU_CNTL_CONCURRENT_RESOLVE |
                A6XX_RB_CCU_CNTL_DEPTH_CACHE_SIZE (CCU_CACHE_SIZE_QUARTER) | A6XX_RB_CCU_CNTL_DEPTH_OFFSET (0u) |
                A6XX_RB_CCU_CNTL_COLOR_CACHE_SIZE (CCU_CACHE_SIZE_FULL) | A6XX_RB_CCU_CNTL_COLOR_OFFSET (0x00100000u));

  enum a6xx_format DstFmt  = ToA6xxFormat (Desc.DstFormat);
  enum a6xx_format SrcFmt  = ToA6xxFormat (Desc.SrcFormat);
  uint32_t         BltCntl = A6XX_RB_A2D_BLT_CNTL_COLOR_FORMAT (DstFmt) | A6XX_RB_A2D_BLT_CNTL_MASK (0xFu);
  Cs.Pkt4 (REG_A6XX_RB_A2D_BLT_CNTL, 2u);
  Cs.Emit (BltCntl);
  Cs.Emit (0u); // REG_A6XX_RB_A2D_PIXEL_CNTL (no blending)
  Cs.EmitReg (REG_A6XX_GRAS_A2D_BLT_CNTL, BltCntl);
  Cs.EmitReg (REG_A6XX_SP_A2D_OUTPUT_INFO,
              A6XX_SP_A2D_OUTPUT_INFO_COLOR_FORMAT (DstFmt) | A6XX_SP_A2D_OUTPUT_INFO_MASK (0xFu));

  Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_INFO,
              A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT (DstFmt) |
                A6XX_RB_A2D_DEST_BUFFER_INFO_TILE_MODE (TILE6_LINEAR) |
                A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP (ToA6xxSwap (Desc.DstFormat)));
  Cs.EmitReg64 (REG_A6XX_RB_A2D_DEST_BUFFER_BASE, Desc.DstGpuIova);
  Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_PITCH, A6XX_RB_A2D_DEST_BUFFER_PITCH (DstPitch));

  Cs.EmitReg (REG_A6XX_TPL1_A2D_SRC_TEXTURE_INFO,
              A6XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_FORMAT (SrcFmt) |
                A6XX_TPL1_A2D_SRC_TEXTURE_INFO_TILE_MODE (TILE6_LINEAR) |
                A6XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_SWAP (ToA6xxSwap (Desc.SrcFormat)));
  Cs.EmitReg (REG_A6XX_TPL1_A2D_SRC_TEXTURE_SIZE, A6XX_TPL1_A2D_SRC_TEXTURE_SIZE_WIDTH (Desc.SrcWidth - 1u) |
                                                    A6XX_TPL1_A2D_SRC_TEXTURE_SIZE_HEIGHT (Desc.SrcHeight - 1u));
  Cs.EmitReg64 (REG_A6XX_TPL1_A2D_SRC_TEXTURE_BASE, Desc.SrcGpuIova);
  Cs.EmitReg (REG_A6XX_TPL1_A2D_SRC_TEXTURE_PITCH, A6XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH (SrcPitch));

  Cs.Pkt4 (REG_A6XX_GRAS_A2D_DEST_TL, 2u);
  Cs.Emit (A6XX_GRAS_A2D_DEST_TL_X (Desc.DstX) | A6XX_GRAS_A2D_DEST_TL_Y (Desc.DstY));
  Cs.Emit (A6XX_GRAS_A2D_DEST_BR_X (Desc.DstX + Desc.CopyWidth - 1u) |
           A6XX_GRAS_A2D_DEST_BR_Y (Desc.DstY + Desc.CopyHeight - 1u));

  Cs.Pkt4 (REG_A6XX_GRAS_A2D_SRC_XMIN, 4u);
  Cs.Emit (A6XX_GRAS_A2D_SRC_XMIN (static_cast<int32_t> (Desc.SrcX)));
  Cs.Emit (A6XX_GRAS_A2D_SRC_XMAX (static_cast<int32_t> (Desc.SrcX + Desc.CopyWidth)));
  Cs.Emit (A6XX_GRAS_A2D_SRC_YMIN (static_cast<int32_t> (Desc.SrcY)));
  Cs.Emit (A6XX_GRAS_A2D_SRC_YMAX (static_cast<int32_t> (Desc.SrcY + Desc.CopyHeight)));

  Cs.Pkt7 (CP_BLIT, 1u);
  Cs.Emit (CP_BLIT_0_OP (BLIT_OP_SCALE));

  Cs.EmitWaitForIdle ();
  if (Desc.ScratchTsIova != 0ULL) {
    Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Desc.ScratchTsIova, 1u);
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    Cs.EmitEventWriteTs (CACHE_FLUSH_TS, Desc.ScratchTsIova + 16ULL, 2u);
  } else {
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    Cs.EmitEventWrite (CACHE_FLUSH);
  }
  Cs.EmitWaitMemWrites ();
  Cs.EmitWaitForIdle ();
  return true;
}

} // namespace AcAdreno
