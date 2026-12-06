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
LastBit (uint32_t Val)
{
  return (Val != 0u) ? (32u - static_cast<uint32_t> (__builtin_clz (Val))) : 0u;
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

uint16_t
FloatToHalf (float F)
{
  uint32_t Bits = FloatToU32 (F);
  uint32_t Sign = (Bits >> 16) & 0x8000u;
  int32_t  Exp  = static_cast<int32_t> ((Bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t Mant = Bits & 0x7FFFFFu;
  if (Exp <= 0) {
    return static_cast<uint16_t> (Sign);
  }
  if (Exp >= 31) {
    return static_cast<uint16_t> (Sign | 0x7C00u);
  }
  return static_cast<uint16_t> (Sign | (static_cast<uint32_t> (Exp) << 10) | (Mant >> 13));
}

enum a6xx_format
ToA6xxTexFormat (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::BGRA8Unorm:
    case AcPixelFormat::RGBA8Unorm:
    case AcPixelFormat::BGRA8UnormSrgb:
    case AcPixelFormat::RGBA8UnormSrgb:
      return FMT6_8_8_8_8_UNORM;
    case AcPixelFormat::RGBA8Snorm:
      return FMT6_8_8_8_8_SNORM;
    case AcPixelFormat::RGBA8Uint:
      return FMT6_8_8_8_8_UINT;
    case AcPixelFormat::RGBA8Sint:
      return FMT6_8_8_8_8_SINT;
    case AcPixelFormat::RGBA16Float:
      return FMT6_16_16_16_16_FLOAT;
    case AcPixelFormat::RGBA16Unorm:
      return FMT6_16_16_16_16_UNORM;
    case AcPixelFormat::RGBA16Snorm:
      return FMT6_16_16_16_16_SNORM;
    case AcPixelFormat::RGBA16Uint:
      return FMT6_16_16_16_16_UINT;
    case AcPixelFormat::RGBA16Sint:
      return FMT6_16_16_16_16_SINT;
    case AcPixelFormat::R8Unorm:
    case AcPixelFormat::R8UnormSrgb:
    case AcPixelFormat::A8Unorm:
      return FMT6_8_UNORM;
    case AcPixelFormat::R8Snorm:
      return FMT6_8_SNORM;
    case AcPixelFormat::R8Uint:
    case AcPixelFormat::Stencil8:
      return FMT6_8_UINT;
    case AcPixelFormat::R8Sint:
      return FMT6_8_SINT;
    case AcPixelFormat::RG8Unorm:
    case AcPixelFormat::RG8UnormSrgb:
      return FMT6_8_8_UNORM;
    case AcPixelFormat::RG8Snorm:
      return FMT6_8_8_SNORM;
    case AcPixelFormat::RG8Uint:
      return FMT6_8_8_UINT;
    case AcPixelFormat::RG8Sint:
      return FMT6_8_8_SINT;
    case AcPixelFormat::R32Float:
    case AcPixelFormat::Depth32Float:
      return FMT6_32_FLOAT;
    case AcPixelFormat::R32Uint:
      return FMT6_32_UINT;
    case AcPixelFormat::R32Sint:
      return FMT6_32_SINT;
    case AcPixelFormat::RG32Float:
      return FMT6_32_32_FLOAT;
    case AcPixelFormat::RG32Uint:
      return FMT6_32_32_UINT;
    case AcPixelFormat::RG32Sint:
      return FMT6_32_32_SINT;
    case AcPixelFormat::RGBA32Float:
      return FMT6_32_32_32_32_FLOAT;
    case AcPixelFormat::RGBA32Uint:
      return FMT6_32_32_32_32_UINT;
    case AcPixelFormat::RGBA32Sint:
      return FMT6_32_32_32_32_SINT;
    case AcPixelFormat::BGR10A2Unorm:
    case AcPixelFormat::RGB10A2Unorm:
      return FMT6_10_10_10_2_UNORM;
    case AcPixelFormat::RGB10A2Uint:
      return FMT6_10_10_10_2_UINT;
    case AcPixelFormat::RG11B10Float:
      return FMT6_11_11_10_FLOAT;
    case AcPixelFormat::RGB9E5Float:
      return FMT6_9_9_9_E5_FLOAT;
    case AcPixelFormat::B5G6R5Unorm:
      return FMT6_5_6_5_UNORM;
    case AcPixelFormat::BGR5A1Unorm:
      return FMT6_1_5_5_5_UNORM;
    case AcPixelFormat::ABGR4Unorm:
      return FMT6_4_4_4_4_UNORM;
    case AcPixelFormat::A1BGR5Unorm:
      return FMT6_5_5_5_1_UNORM;
    case AcPixelFormat::R16Float:
      return FMT6_16_FLOAT;
    case AcPixelFormat::RG16Float:
      return FMT6_16_16_FLOAT;
    case AcPixelFormat::R16Unorm:
      return FMT6_16_UNORM;
    case AcPixelFormat::R16Snorm:
      return FMT6_16_SNORM;
    case AcPixelFormat::R16Uint:
      return FMT6_16_UINT;
    case AcPixelFormat::R16Sint:
      return FMT6_16_SINT;
    case AcPixelFormat::RG16Unorm:
      return FMT6_16_16_UNORM;
    case AcPixelFormat::RG16Snorm:
      return FMT6_16_16_SNORM;
    case AcPixelFormat::RG16Uint:
      return FMT6_16_16_UINT;
    case AcPixelFormat::RG16Sint:
      return FMT6_16_16_SINT;
    case AcPixelFormat::Depth24UnormStencil:
      return FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8;
    default:
      return FMT6_8_8_8_8_UNORM;
  }
}

enum a6xx_format
ToA6xxFormat (AcPixelFormat Fmt)
{
  if (Fmt == AcPixelFormat::A8Unorm) {
    return FMT6_A8_UNORM;
  }
  if ((Fmt == AcPixelFormat::BGR10A2Unorm) || (Fmt == AcPixelFormat::RGB10A2Unorm)) {
    return FMT6_10_10_10_2_UNORM_DEST;
  }
  return ToA6xxTexFormat (Fmt);
}

bool
IsSintFormat (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::R8Sint:
    case AcPixelFormat::RG8Sint:
    case AcPixelFormat::RGBA8Sint:
    case AcPixelFormat::R16Sint:
    case AcPixelFormat::RG16Sint:
    case AcPixelFormat::RGBA16Sint:
    case AcPixelFormat::R32Sint:
    case AcPixelFormat::RG32Sint:
    case AcPixelFormat::RGBA32Sint:
      return true;
    default:
      return false;
  }
}

bool
IsUintFormat (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::R8Uint:
    case AcPixelFormat::RG8Uint:
    case AcPixelFormat::RGBA8Uint:
    case AcPixelFormat::R16Uint:
    case AcPixelFormat::RG16Uint:
    case AcPixelFormat::RGBA16Uint:
    case AcPixelFormat::R32Uint:
    case AcPixelFormat::RG32Uint:
    case AcPixelFormat::RGBA32Uint:
    case AcPixelFormat::RGB10A2Uint:
      return true;
    default:
      return false;
  }
}

enum a6xx_depth_format
ToA6xxDepthFormat (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::Depth32Float:
      return DEPTH6_32;
    case AcPixelFormat::Depth24UnormStencil:
      return DEPTH6_24_8;
    default:
      return DEPTH6_NONE;
  }
}

bool
IsSrgbFormat (AcPixelFormat Fmt)
{
  return (Fmt == AcPixelFormat::BGRA8UnormSrgb) || (Fmt == AcPixelFormat::RGBA8UnormSrgb) ||
         (Fmt == AcPixelFormat::R8UnormSrgb) || (Fmt == AcPixelFormat::RG8UnormSrgb);
}

enum a6xx_2d_ifmt
ToA6xx2dIfmt (enum a6xx_format Fmt, bool IsSrgb)
{
  if (IsSrgb) {
    return R2D_UNORM8_SRGB;
  }
  switch (Fmt) {
    case FMT6_32_UINT:
    case FMT6_32_SINT:
    case FMT6_32_32_UINT:
    case FMT6_32_32_SINT:
    case FMT6_32_32_32_32_UINT:
    case FMT6_32_32_32_32_SINT:
      return R2D_INT32;
    case FMT6_16_UINT:
    case FMT6_16_SINT:
    case FMT6_16_16_UINT:
    case FMT6_16_16_SINT:
    case FMT6_16_16_16_16_UINT:
    case FMT6_16_16_16_16_SINT:
    case FMT6_10_10_10_2_UINT:
      return R2D_INT16;
    case FMT6_8_UINT:
    case FMT6_8_SINT:
    case FMT6_8_8_UINT:
    case FMT6_8_8_SINT:
    case FMT6_8_8_8_8_UINT:
    case FMT6_8_8_8_8_SINT:
    case FMT6_Z24_UNORM_S8_UINT:
    case FMT6_Z24_UNORM_S8_UINT_AS_R8G8B8A8:
      return R2D_INT8;
    case FMT6_16_UNORM:
    case FMT6_16_SNORM:
    case FMT6_16_16_UNORM:
    case FMT6_16_16_SNORM:
    case FMT6_16_16_16_16_UNORM:
    case FMT6_16_16_16_16_SNORM:
    case FMT6_32_FLOAT:
    case FMT6_32_32_FLOAT:
    case FMT6_32_32_32_32_FLOAT:
      return R2D_FLOAT32;
    case FMT6_16_FLOAT:
    case FMT6_16_16_FLOAT:
    case FMT6_16_16_16_16_FLOAT:
    case FMT6_11_11_10_FLOAT:
    case FMT6_10_10_10_2_UNORM_DEST:
      return R2D_FLOAT16;
    default:
      return R2D_UNORM8;
  }
}

enum a6xx_sp_a2d_output_ifmt_type
ToA6xxOutputIfmtType (AcPixelFormat Fmt)
{
  if (IsUintFormat (Fmt) || (Fmt == AcPixelFormat::Stencil8)) {
    return OUTPUT_IFMT_2D_UINT;
  }
  if (IsSintFormat (Fmt)) {
    return OUTPUT_IFMT_2D_SINT;
  }
  return OUTPUT_IFMT_2D_FLOAT;
}

bool
IsA2dHalfFloatSrc (AcPixelFormat Fmt)
{
  return (Fmt == AcPixelFormat::R16Float) || (Fmt == AcPixelFormat::RG16Float) || (Fmt == AcPixelFormat::RGBA16Float) ||
         (Fmt == AcPixelFormat::RG11B10Float);
}

enum a3xx_color_swap
ToA6xxSwap (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::BGRA8Unorm:
    case AcPixelFormat::BGRA8UnormSrgb:
    case AcPixelFormat::BGR10A2Unorm:
      return WXYZ; // [B, G, R, A] in memory
    case AcPixelFormat::ABGR4Unorm:
      return XYZW;
    default:
      return WZYX; // [R, G, B, A] in memory
  }
}

uint32_t
BytesPerPixel (AcPixelFormat Fmt)
{
  switch (Fmt) {
    case AcPixelFormat::RGBA32Float:
    case AcPixelFormat::RGBA32Uint:
    case AcPixelFormat::RGBA32Sint:
      return 16u;
    case AcPixelFormat::RGBA16Float:
    case AcPixelFormat::RGBA16Unorm:
    case AcPixelFormat::RGBA16Snorm:
    case AcPixelFormat::RGBA16Uint:
    case AcPixelFormat::RGBA16Sint:
    case AcPixelFormat::RG32Float:
    case AcPixelFormat::RG32Uint:
    case AcPixelFormat::RG32Sint:
      return 8u;
    case AcPixelFormat::RG8Unorm:
    case AcPixelFormat::RG8UnormSrgb:
    case AcPixelFormat::RG8Snorm:
    case AcPixelFormat::RG8Uint:
    case AcPixelFormat::RG8Sint:
    case AcPixelFormat::R16Float:
    case AcPixelFormat::R16Unorm:
    case AcPixelFormat::R16Snorm:
    case AcPixelFormat::R16Uint:
    case AcPixelFormat::R16Sint:
    case AcPixelFormat::B5G6R5Unorm:
    case AcPixelFormat::BGR5A1Unorm:
    case AcPixelFormat::ABGR4Unorm:
    case AcPixelFormat::A1BGR5Unorm:
      return 2u;
    case AcPixelFormat::R8Unorm:
    case AcPixelFormat::R8UnormSrgb:
    case AcPixelFormat::R8Snorm:
    case AcPixelFormat::R8Uint:
    case AcPixelFormat::R8Sint:
    case AcPixelFormat::A8Unorm:
    case AcPixelFormat::Stencil8:
      return 1u;
    case AcPixelFormat::RG16Float:
    case AcPixelFormat::RG16Unorm:
    case AcPixelFormat::RG16Snorm:
    case AcPixelFormat::RG16Uint:
    case AcPixelFormat::RG16Sint:
    case AcPixelFormat::BGR10A2Unorm:
    case AcPixelFormat::RGB10A2Unorm:
    case AcPixelFormat::RGB10A2Uint:
    case AcPixelFormat::RG11B10Float:
    case AcPixelFormat::RGB9E5Float:
    case AcPixelFormat::R32Float:
    case AcPixelFormat::R32Uint:
    case AcPixelFormat::R32Sint:
    case AcPixelFormat::Depth32Float:
    case AcPixelFormat::Depth24UnormStencil:
    default:
      return 4u;
  }
}

bool
ToA6xxVertexFormat (AcVertexFormat Fmt, enum a6xx_format *OutFmt, bool *OutFloat)
{
  *OutFloat = true;
  switch (Fmt) {
    case AcVertexFormat::Float:
      *OutFmt = FMT6_32_FLOAT;
      return true;
    case AcVertexFormat::Float2:
      *OutFmt = FMT6_32_32_FLOAT;
      return true;
    case AcVertexFormat::Float3:
      *OutFmt = FMT6_32_32_32_FLOAT;
      return true;
    case AcVertexFormat::Float4:
      *OutFmt = FMT6_32_32_32_32_FLOAT;
      return true;
    case AcVertexFormat::Half:
      *OutFmt = FMT6_16_FLOAT;
      return true;
    case AcVertexFormat::Half2:
      *OutFmt = FMT6_16_16_FLOAT;
      return true;
    case AcVertexFormat::Half3:
      *OutFmt = FMT6_16_16_16_FLOAT;
      return true;
    case AcVertexFormat::Half4:
      *OutFmt = FMT6_16_16_16_16_FLOAT;
      return true;
    case AcVertexFormat::UCharNormalized:
      *OutFmt = FMT6_8_UNORM;
      return true;
    case AcVertexFormat::UChar2Normalized:
      *OutFmt = FMT6_8_8_UNORM;
      return true;
    case AcVertexFormat::UChar3Normalized:
      *OutFmt = FMT6_8_8_8_UNORM;
      return true;
    case AcVertexFormat::UChar4Normalized:
      *OutFmt = FMT6_8_8_8_8_UNORM;
      return true;
    case AcVertexFormat::CharNormalized:
      *OutFmt = FMT6_8_SNORM;
      return true;
    case AcVertexFormat::Char2Normalized:
      *OutFmt = FMT6_8_8_SNORM;
      return true;
    case AcVertexFormat::Char3Normalized:
      *OutFmt = FMT6_8_8_8_SNORM;
      return true;
    case AcVertexFormat::Char4Normalized:
      *OutFmt = FMT6_8_8_8_8_SNORM;
      return true;
    case AcVertexFormat::UShortNormalized:
      *OutFmt = FMT6_16_UNORM;
      return true;
    case AcVertexFormat::UShort2Normalized:
      *OutFmt = FMT6_16_16_UNORM;
      return true;
    case AcVertexFormat::UShort3Normalized:
      *OutFmt = FMT6_16_16_16_UNORM;
      return true;
    case AcVertexFormat::UShort4Normalized:
      *OutFmt = FMT6_16_16_16_16_UNORM;
      return true;
    case AcVertexFormat::ShortNormalized:
      *OutFmt = FMT6_16_SNORM;
      return true;
    case AcVertexFormat::Short2Normalized:
      *OutFmt = FMT6_16_16_SNORM;
      return true;
    case AcVertexFormat::Short3Normalized:
      *OutFmt = FMT6_16_16_16_SNORM;
      return true;
    case AcVertexFormat::Short4Normalized:
      *OutFmt = FMT6_16_16_16_16_SNORM;
      return true;
    case AcVertexFormat::UChar:
      *OutFmt   = FMT6_8_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UChar2:
      *OutFmt   = FMT6_8_8_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UChar3:
      *OutFmt   = FMT6_8_8_8_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UChar4:
      *OutFmt   = FMT6_8_8_8_8_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Char:
      *OutFmt   = FMT6_8_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Char2:
      *OutFmt   = FMT6_8_8_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Char3:
      *OutFmt   = FMT6_8_8_8_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Char4:
      *OutFmt   = FMT6_8_8_8_8_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UShort:
      *OutFmt   = FMT6_16_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UShort2:
      *OutFmt   = FMT6_16_16_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UShort3:
      *OutFmt   = FMT6_16_16_16_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UShort4:
      *OutFmt   = FMT6_16_16_16_16_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Short:
      *OutFmt   = FMT6_16_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Short2:
      *OutFmt   = FMT6_16_16_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Short3:
      *OutFmt   = FMT6_16_16_16_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Short4:
      *OutFmt   = FMT6_16_16_16_16_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Int:
      *OutFmt   = FMT6_32_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Int2:
      *OutFmt   = FMT6_32_32_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Int3:
      *OutFmt   = FMT6_32_32_32_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::Int4:
      *OutFmt   = FMT6_32_32_32_32_SINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UInt:
      *OutFmt   = FMT6_32_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UInt2:
      *OutFmt   = FMT6_32_32_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UInt3:
      *OutFmt   = FMT6_32_32_32_UINT;
      *OutFloat = false;
      return true;
    case AcVertexFormat::UInt4:
      *OutFmt   = FMT6_32_32_32_32_UINT;
      *OutFloat = false;
      return true;
    default:
      return false;
  }
}

enum adreno_rb_blend_factor
ToA6xxBlendFactor (AcBlendFactor F)
{
  switch (F) {
    case AcBlendFactor::Zero:
      return FACTOR_ZERO;
    case AcBlendFactor::One:
      return FACTOR_ONE;
    case AcBlendFactor::SrcColor:
      return FACTOR_SRC_COLOR;
    case AcBlendFactor::OneMinusSrcColor:
      return FACTOR_ONE_MINUS_SRC_COLOR;
    case AcBlendFactor::SrcAlpha:
      return FACTOR_SRC_ALPHA;
    case AcBlendFactor::OneMinusSrcAlpha:
      return FACTOR_ONE_MINUS_SRC_ALPHA;
    case AcBlendFactor::DstColor:
      return FACTOR_DST_COLOR;
    case AcBlendFactor::OneMinusDstColor:
      return FACTOR_ONE_MINUS_DST_COLOR;
    case AcBlendFactor::DstAlpha:
      return FACTOR_DST_ALPHA;
    case AcBlendFactor::OneMinusDstAlpha:
      return FACTOR_ONE_MINUS_DST_ALPHA;
    case AcBlendFactor::SrcAlphaSaturated:
      return FACTOR_SRC_ALPHA_SATURATE;
    case AcBlendFactor::BlendColor:
      return FACTOR_CONSTANT_COLOR;
    case AcBlendFactor::OneMinusBlendColor:
      return FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case AcBlendFactor::BlendAlpha:
      return FACTOR_CONSTANT_ALPHA;
    case AcBlendFactor::OneMinusBlendAlpha:
      return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case AcBlendFactor::Src1Color:
      return FACTOR_SRC1_COLOR;
    case AcBlendFactor::OneMinusSrc1Color:
      return FACTOR_ONE_MINUS_SRC1_COLOR;
    case AcBlendFactor::Src1Alpha:
      return FACTOR_SRC1_ALPHA;
    case AcBlendFactor::OneMinusSrc1Alpha:
      return FACTOR_ONE_MINUS_SRC1_ALPHA;
    default:
      return FACTOR_ONE;
  }
}

enum a3xx_rb_blend_opcode
ToA6xxBlendOp (AcBlendOp Op)
{
  switch (Op) {
    case AcBlendOp::Subtract:
      return BLEND_SRC_MINUS_DST;
    case AcBlendOp::ReverseSubtract:
      return BLEND_DST_MINUS_SRC;
    case AcBlendOp::Min:
      return BLEND_MIN_DST_SRC;
    case AcBlendOp::Max:
      return BLEND_MAX_DST_SRC;
    case AcBlendOp::Add:
    default:
      return BLEND_DST_PLUS_SRC;
  }
}

enum adreno_compare_func
ToA6xxCompareFunc (AcCompareFunc F)
{
  return static_cast<enum adreno_compare_func> (static_cast<uint8_t> (F) & 7u);
}

enum adreno_stencil_op
ToA6xxStencilOp (AcStencilOp Op)
{
  return static_cast<enum adreno_stencil_op> (static_cast<uint8_t> (Op) & 7u);
}

void
EncodeA2dClearColor (AcPixelFormat Fmt, const float Rgba[4], uint32_t Out[4])
{
  auto ToUnorm8 = [] (float F) -> uint32_t {
    float Clamped = std::min (std::max (F, 0.0f), 1.0f);
    return static_cast<uint32_t> (std::lround (Clamped * 255.0f)) & 0xFFu;
  };
  auto ToSnorm8 = [] (float F) -> uint32_t {
    float Clamped = std::min (std::max (F, -1.0f), 1.0f);
    return static_cast<uint32_t> (static_cast<int32_t> (std::lround (Clamped * 127.0f))) & 0xFFu;
  };
  switch (Fmt) {
    case AcPixelFormat::RGBA16Float:
    case AcPixelFormat::RG16Float:
    case AcPixelFormat::R16Float:
    case AcPixelFormat::RG11B10Float:
    case AcPixelFormat::BGR10A2Unorm:
    case AcPixelFormat::RGB10A2Unorm:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (FloatToHalf (Rgba[i]));
      }
      break;
    case AcPixelFormat::RGBA32Float:
    case AcPixelFormat::RG32Float:
    case AcPixelFormat::R32Float:
    case AcPixelFormat::Depth32Float:
    case AcPixelFormat::R16Unorm:
    case AcPixelFormat::RG16Unorm:
    case AcPixelFormat::RGBA16Unorm:
    case AcPixelFormat::R16Snorm:
    case AcPixelFormat::RG16Snorm:
    case AcPixelFormat::RGBA16Snorm:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = FloatToU32 (Rgba[i]);
      }
      break;
    case AcPixelFormat::R8Snorm:
    case AcPixelFormat::RG8Snorm:
    case AcPixelFormat::RGBA8Snorm:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = ToSnorm8 (Rgba[i]);
      }
      break;
    case AcPixelFormat::R8Uint:
    case AcPixelFormat::RG8Uint:
    case AcPixelFormat::RGBA8Uint:
    case AcPixelFormat::Stencil8:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (std::lround (std::max (Rgba[i], 0.0f))) & 0xFFu;
      }
      break;
    case AcPixelFormat::R8Sint:
    case AcPixelFormat::RG8Sint:
    case AcPixelFormat::RGBA8Sint:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (static_cast<int32_t> (std::lround (Rgba[i]))) & 0xFFu;
      }
      break;
    case AcPixelFormat::R16Uint:
    case AcPixelFormat::RG16Uint:
    case AcPixelFormat::RGBA16Uint:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (std::lround (std::max (Rgba[i], 0.0f))) & 0xFFFFu;
      }
      break;
    case AcPixelFormat::R16Sint:
    case AcPixelFormat::RG16Sint:
    case AcPixelFormat::RGBA16Sint:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (static_cast<int32_t> (std::lround (Rgba[i]))) & 0xFFFFu;
      }
      break;
    case AcPixelFormat::R32Uint:
    case AcPixelFormat::RG32Uint:
    case AcPixelFormat::RGBA32Uint:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (std::max (Rgba[i], 0.0f));
      }
      break;
    case AcPixelFormat::R32Sint:
    case AcPixelFormat::RG32Sint:
    case AcPixelFormat::RGBA32Sint:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = static_cast<uint32_t> (static_cast<int32_t> (Rgba[i]));
      }
      break;
    case AcPixelFormat::RGB10A2Uint:
      Out[0] = static_cast<uint32_t> (std::lround (std::max (Rgba[0], 0.0f))) & 0x3FFu;
      Out[1] = static_cast<uint32_t> (std::lround (std::max (Rgba[1], 0.0f))) & 0x3FFu;
      Out[2] = static_cast<uint32_t> (std::lround (std::max (Rgba[2], 0.0f))) & 0x3FFu;
      Out[3] = static_cast<uint32_t> (std::lround (std::max (Rgba[3], 0.0f))) & 0x3u;
      break;
    case AcPixelFormat::A8Unorm: {
      uint32_t A = ToUnorm8 (Rgba[3]);
      Out[0]     = A;
      Out[1]     = 0u;
      Out[2]     = 0u;
      Out[3]     = A;
      break;
    }
    default:
      for (uint32_t i = 0; i < 4u; ++i) {
        Out[i] = ToUnorm8 (Rgba[i]);
      }
      break;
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

// Builds UBO0 byte payload containing 64-bit GPU IOVAs (and optional compute threads_per_grid),
// then uploads UBO descriptors, pushed ranges, and immediates.
bool
UploadStageUbo0AndConsts (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader, uint64_t ShaderIova,
                          const std::vector<AcBufferBinding> &Buffers, uint32_t LoadOpcode,
                          enum a6xx_state_block StateBlock, std::string *OutError,
                          const uint32_t *GridThreads = nullptr)
{
  auto EmitUboDesc = [&] (uint32_t Slot, uint64_t Iova, uint32_t SizeBytes) {
    uint32_t SizeVec4 = std::min<uint32_t> (std::max<uint32_t> ((SizeBytes + 15u) / 16u, 1u), 0x7FFFu);
    uint32_t Desc[2]  = {
      static_cast<uint32_t> (Iova & 0xFFFFFFFFULL),
      static_cast<uint32_t> ((Iova >> 32) & 0x1FFFFu) | A6XX_UBO_1_SIZE (SizeVec4),
    };
    EmitLoadState6Direct (Cs, LoadOpcode, ST6_UBO, StateBlock, Slot, 1u, Desc, 2u);
  };

  // 1. Build UBO0 buffer pointer payload and emit both UBO0 descriptor and pushed ranges.
  std::vector<uint8_t> Ubo0;
  if (Shader.Bindings.Ubo0SizeBytes > 0u) {
    Ubo0.assign (std::max<uint32_t> (Shader.Bindings.Ubo0SizeBytes, 64u), 0u);
    for (const auto &Buf : Buffers) {
      auto It = Shader.Bindings.BufferUboOffsets.find (Buf.Slot);
      if ((It != Shader.Bindings.BufferUboOffsets.end ()) && (It->second + 8u <= Ubo0.size ())) {
        std::memcpy (Ubo0.data () + It->second, &Buf.GpuIova, sizeof (Buf.GpuIova));
      }
    }
    if ((GridThreads != nullptr) && (Shader.Bindings.ThreadsPerGridUboOffset != UINT32_MAX) &&
        (Shader.Bindings.ThreadsPerGridUboOffset + 12u <= Ubo0.size ())) {
      std::memcpy (Ubo0.data () + Shader.Bindings.ThreadsPerGridUboOffset, GridThreads, 3u * sizeof (uint32_t));
    }
    AcPoolSlice Ubo0Slice;
    if (!Pool.Upload (Ubo0.data (), Ubo0.size (), 64u, &Ubo0Slice)) {
      SetErr (OutError, "Pool OOM uploading A6xx UBO0 backing");
      return false;
    }
    EmitUboDesc (0u, Ubo0Slice.GpuIova, static_cast<uint32_t> (Ubo0.size ()));
  }

  // 2. Emit hardware UBO descriptor for shader constant_data appended inside IsaDwords.
  if ((Shader.ConstsUboIdx >= 0) && (Shader.ConstantDataSize > 0u) && (ShaderIova != 0ULL)) {
    EmitUboDesc (static_cast<uint32_t> (Shader.ConstsUboIdx), ShaderIova + Shader.ConstantDataOffset,
                 Shader.ConstantDataSize);
  }

  // 3. Upload pushed UBO ranges (block 0 buffer pointers and/or constant_data block).
  const auto  *IsaBytes = reinterpret_cast<const uint8_t *> (Shader.IsaDwords.data ());
  const size_t IsaTotal = Shader.IsaDwords.size () * sizeof (uint32_t);
  for (const auto &Range : Shader.UboRanges) {
    uint32_t RangeBytes = (Range.EndBytes > Range.StartBytes) ? (Range.EndBytes - Range.StartBytes) : 0u;
    if (RangeBytes == 0u) {
      continue;
    }
    uint32_t              CopyBytes = (RangeBytes + 15u) & ~15u;
    uint32_t              NumDwords = CopyBytes / 4u;
    std::vector<uint32_t> UboDwords (NumDwords, 0u);

    if (Range.Block == 0u) {
      if (Ubo0.empty ()) {
        continue;
      }
      if (Range.StartBytes < Ubo0.size ()) {
        size_t Avail = std::min<size_t> (CopyBytes, Ubo0.size () - Range.StartBytes);
        std::memcpy (UboDwords.data (), Ubo0.data () + Range.StartBytes, Avail);
      }
      EmitLoadState6Direct (Cs, LoadOpcode, ST6_CONSTANTS, StateBlock, Range.OffsetVec4, CopyBytes / 16u,
                            UboDwords.data (), NumDwords);
    } else if ((Shader.ConstsUboIdx >= 0) && (Range.Block == static_cast<uint32_t> (Shader.ConstsUboIdx)) &&
               (Shader.ConstantDataSize > 0u)) {
      size_t BaseOff = static_cast<size_t> (Shader.ConstantDataOffset) + Range.StartBytes;
      if (BaseOff < IsaTotal) {
        size_t Avail = std::min<size_t> (CopyBytes, IsaTotal - BaseOff);
        std::memcpy (UboDwords.data (), IsaBytes + BaseOff, Avail);
      }
      EmitLoadState6Direct (Cs, LoadOpcode, ST6_CONSTANTS, StateBlock, Range.OffsetVec4, CopyBytes / 16u,
                            UboDwords.data (), NumDwords);
    }
  }

  // 4. Upload compiler immediate constants at ImmediatesOffsetVec4.
  if (!Shader.ImmediateDwords.empty ()) {
    uint32_t              NumVec4 = static_cast<uint32_t> ((Shader.ImmediateDwords.size () + 3u) / 4u);
    std::vector<uint32_t> Padded (NumVec4 * 4u, 0u);
    std::memcpy (Padded.data (), Shader.ImmediateDwords.data (), Shader.ImmediateDwords.size () * sizeof (uint32_t));
    EmitLoadState6Direct (Cs, LoadOpcode, ST6_CONSTANTS, StateBlock, Shader.ImmediatesOffsetVec4, NumVec4,
                          Padded.data (), NumVec4 * 4u);
  }

  return true;
}

uint32_t
CountStageTextures (const AcCompiledShader &Shader, const std::vector<AcTextureBinding> &Textures)
{
  uint32_t Max = 0u;
  for (const auto &T : Textures) {
    if (T.Slot < 128u) {
      Max = std::max (Max, T.Slot + 1u);
    }
  }
  for (const auto &In : Shader.Bindings.Inputs) {
    if ((In.Kind == AcBindingKind::Texture) && !In.Unused && (In.LocationIndex < 128u)) {
      Max = std::max (Max, In.LocationIndex + 1u);
    }
  }
  return Max;
}

uint32_t
CountStageSamplers (const AcCompiledShader &Shader, const std::vector<AcAirSamplerDesc> &ExternalSamplers,
                    uint32_t NumTex)
{
  uint32_t Max = 0u;
  for (const auto &S : ExternalSamplers) {
    if (S.Slot < 16u) {
      Max = std::max (Max, S.Slot + 1u);
    }
  }
  for (const auto &S : Shader.Bindings.EmbeddedSamplers) {
    if (S.Slot < 16u) {
      Max = std::max (Max, S.Slot + 1u);
    }
  }
  for (const auto &In : Shader.Bindings.Inputs) {
    if ((In.Kind == AcBindingKind::Sampler) && !In.Unused && (In.LocationIndex < 16u)) {
      Max = std::max (Max, In.LocationIndex + 1u);
    }
  }
  if (Shader.UsesFbRead && (Shader.FbReadTexSlot < 16u)) {
    Max = std::max (Max, Shader.FbReadTexSlot + 1u);
  }
  // Ensure at least SAMP[0] exists whenever textures are bound so isam/getsize never read OOB.
  if ((NumTex > 0u) && (Max == 0u)) {
    Max = 1u;
  }
  return Max;
}

// Uploads texture and sampler descriptor tables (merging external samplers + embedded constexpr samplers).
bool
UploadStageTexturesAndSamplers (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader,
                                const std::vector<AcTextureBinding> &Textures,
                                const std::vector<AcAirSamplerDesc> &ExternalSamplers, uint32_t LoadOpcode,
                                enum a6xx_state_block TexBlock, uint32_t RegTexBase, uint32_t RegSampBase,
                                std::string *OutError)
{
  uint32_t MaxTexSlot  = CountStageTextures (Shader, Textures);
  uint32_t MaxSampSlot = CountStageSamplers (Shader, ExternalSamplers, MaxTexSlot);

  if (MaxTexSlot > 0u) {
    std::vector<uint32_t> TexTable (MaxTexSlot * 16u, 0u);
    for (const auto &T : Textures) {
      if (T.Slot < MaxTexSlot) {
        EncodeA6xxTexConst2D (&TexTable[T.Slot * 16u], T);
      }
    }
    AcPoolSlice Slice;
    if (!Pool.Upload (TexTable.data (), TexTable.size () * sizeof (uint32_t), 64u, &Slice)) {
      SetErr (OutError, "Pool OOM uploading A6xx texture descriptors");
      return false;
    }
    Cs.EmitReg64 (RegTexBase, Slice.GpuIova);
    EmitLoadState6Indirect (Cs, LoadOpcode, ST6_CONSTANTS, TexBlock, 0u, MaxTexSlot, Slice.GpuIova);
  } else {
    Cs.EmitReg64 (RegTexBase, 0ULL);
  }

  if (MaxSampSlot > 0u) {
    std::vector<uint32_t> SampTable (MaxSampSlot * 4u, 0u);
    AcAirSamplerDesc      DefaultSamp;
    for (uint32_t s = 0; s < MaxSampSlot; ++s) {
      DefaultSamp.Slot = s;
      EncodeA6xxTexSampler (&SampTable[s * 4u], DefaultSamp);
    }
    for (const auto &S : ExternalSamplers) {
      if (S.Slot < MaxSampSlot) {
        EncodeA6xxTexSampler (&SampTable[S.Slot * 4u], S);
      }
    }
    for (const auto &S : Shader.Bindings.EmbeddedSamplers) {
      if (S.Slot < MaxSampSlot) {
        EncodeA6xxTexSampler (&SampTable[S.Slot * 4u], S);
      }
    }
    AcPoolSlice Slice;
    if (!Pool.Upload (SampTable.data (), SampTable.size () * sizeof (uint32_t), 64u, &Slice)) {
      SetErr (OutError, "Pool OOM uploading A6xx sampler descriptors");
      return false;
    }
    Cs.EmitReg64 (RegSampBase, Slice.GpuIova);
    EmitLoadState6Indirect (Cs, LoadOpcode, ST6_SHADER, TexBlock, 0u, MaxSampSlot, Slice.GpuIova);
  } else {
    Cs.EmitReg64 (RegSampBase, 0ULL);
  }

  return true;
}

// Rounds shader constant-file length up to the 4-vec4 hardware granule required by SP_*_CONST_CONFIG.
uint32_t
ComputeA6xxConstLen (const AcCompiledShader &Shader)
{
  uint32_t Len = Shader.ConstLenVec4;
  for (const auto &R : Shader.UboRanges) {
    if (R.EndBytes > R.StartBytes) {
      uint32_t Vec4s = ((R.EndBytes - R.StartBytes) + 15u) / 16u;
      Len            = std::max (Len, R.OffsetVec4 + Vec4s);
    }
  }
  if (!Shader.ImmediateDwords.empty ()) {
    uint32_t ImmVec4 = static_cast<uint32_t> ((Shader.ImmediateDwords.size () + 3u) / 4u);
    Len              = std::max (Len, Shader.ImmediatesOffsetVec4 + ImmVec4);
  }
  Len = (Len + 3u) & ~3u;
  return std::max<uint32_t> (Len, 4u);
}

// Emits SP_*_PVT_MEM_* registers; uses device-backed PvtMemGpuIova when available, else allocates from Pool.
void
EmitStagePvtMem (AcPm4Stream &Cs, AcLinearPool &Pool, const AcCompiledShader &Shader, uint32_t RegParam,
                 uint32_t RegBase, uint32_t RegSize, uint32_t RegStackOff)
{
  if (Shader.PvtMemSize == 0u) {
    Cs.EmitReg (RegParam, 0u);
    Cs.EmitReg64 (RegBase, 0ULL);
    Cs.EmitReg (RegSize, 0u);
    Cs.EmitReg (RegStackOff, 0u);
    return;
  }

  uint32_t PerFiber = (Shader.PvtMemPerFiber != 0u) ? Shader.PvtMemPerFiber : ((Shader.PvtMemSize + 511u) & ~511u);
  uint32_t PerSp    = (Shader.PvtMemPerSp != 0u) ? Shader.PvtMemPerSp : ((PerFiber * 2048u + 4095u) & ~4095u);
  uint64_t BaseIova = Shader.PvtMemGpuIova;
  if (BaseIova == 0ULL) {
    AcPoolSlice Slice;
    if (!Pool.Alloc (PerSp * 8u, 4096u, &Slice)) {
      Cs.EmitReg (RegParam, 0u);
      Cs.EmitReg64 (RegBase, 0ULL);
      Cs.EmitReg (RegSize, 0u);
      Cs.EmitReg (RegStackOff, 0u);
      return;
    }
    BaseIova = Slice.GpuIova;
  }

  uint32_t ParamVal = A6XX_SP_PS_PVT_MEM_PARAM_MEMSIZEPERITEM (PerFiber);
  uint32_t SizeVal  = A6XX_SP_PS_PVT_MEM_SIZE_TOTALPVTMEMSIZE (PerSp) |
                      (Shader.PvtMemPerWave ? A6XX_SP_PS_PVT_MEM_SIZE_PERWAVEMEMLAYOUT : 0u);
  Cs.EmitReg (RegParam, ParamVal);
  Cs.EmitReg64 (RegBase, BaseIova);
  Cs.EmitReg (RegSize, SizeVal);
  Cs.EmitReg (RegStackOff, A6XX_SP_PS_PVT_MEM_STACK_OFFSET_OFFSET (PerSp));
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

// Uploads a 128-byte zeroed border color table and binds both GFX and CS border color bases.
void
EmitBorderColorBase (AcPm4Stream &Cs, AcLinearPool &Pool)
{
  uint8_t     ZeroBorder[128] = {};
  AcPoolSlice BorderSlice;
  uint64_t    BorderIova = 0ULL;
  if (Pool.Upload (ZeroBorder, sizeof (ZeroBorder), 128u, &BorderSlice)) {
    BorderIova = BorderSlice.GpuIova;
  }
  Cs.EmitReg64 (REG_A6XX_TPL1_GFX_BORDER_COLOR_BASE, BorderIova);
  Cs.EmitReg64 (REG_A6XX_TPL1_CS_BORDER_COLOR_BASE, BorderIova);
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

enum a3xx_msaa_samples
ToA6xxMsaaSamples (uint32_t Samples)
{
  if (Samples >= 8u) {
    return MSAA_EIGHT;
  }
  if (Samples >= 4u) {
    return MSAA_FOUR;
  }
  if (Samples >= 2u) {
    return MSAA_TWO;
  }
  return MSAA_ONE;
}

void
EncodeA6xxTexConst2D (uint32_t Out[16], const AcTextureBinding &Tex)
{
  std::memset (Out, 0, 16u * sizeof (uint32_t));
  uint32_t Samples = std::max<uint32_t> (Tex.SampleCount, 1u);
  uint32_t Pitch =
    (Tex.BytesPerRow != 0u) ? Tex.BytesPerRow : ((Tex.Width * BytesPerPixel (Tex.Format) * Samples + 63u) & ~63u);

  enum a6xx_tex_swiz BaseSwiz[4] = {A6XX_TEX_X, A6XX_TEX_Y, A6XX_TEX_Z, A6XX_TEX_W};
  if (Tex.Format == AcPixelFormat::A8Unorm) {
    BaseSwiz[0] = A6XX_TEX_ZERO;
    BaseSwiz[1] = A6XX_TEX_ZERO;
    BaseSwiz[2] = A6XX_TEX_ZERO;
    BaseSwiz[3] = A6XX_TEX_X;
  }
  auto ResolveSwiz = [&](uint8_t S)->enum a6xx_tex_swiz
  {
    if (S < 4u) {
      return BaseSwiz[S];
    }
    if (S == 4u) {
      return A6XX_TEX_ZERO;
    }
    return A6XX_TEX_ONE;
  };
  enum a6xx_tex_swiz SwizX = ResolveSwiz (Tex.Swizzle[0]);
  enum a6xx_tex_swiz SwizY = ResolveSwiz (Tex.Swizzle[1]);
  enum a6xx_tex_swiz SwizZ = ResolveSwiz (Tex.Swizzle[2]);
  enum a6xx_tex_swiz SwizW = ResolveSwiz (Tex.Swizzle[3]);

  enum a6xx_tex_type TexType = A6XX_TEX_2D;
  uint32_t           Depth   = 1u;
  if (Tex.Type == AcTextureType::Tex1D) {
    TexType = A6XX_TEX_1D;
  } else if (Tex.Type == AcTextureType::Tex3D) {
    TexType = A6XX_TEX_3D;
    Depth   = std::max<uint32_t> (Tex.Depth, 1u);
  } else if (Tex.Type == AcTextureType::Tex2DArray) {
    TexType = A6XX_TEX_2D;
    Depth   = std::max<uint32_t> (Tex.ArrayLength, 1u);
  } else if (Tex.Type == AcTextureType::TexCube) {
    TexType = A6XX_TEX_CUBE;
    Depth   = std::max<uint32_t> (Tex.ArrayLength, 6u);
  }

  // A6XX_TEX_MEMOBJ_0: tile mode, format, swap, swizzle, mip levels, MSAA sample count.
  uint32_t MipLvls = std::min<uint32_t> (std::max<uint32_t> (Tex.MipLevels, 1u) - 1u, 15u);
  Out[0] = A6XX_TEX_MEMOBJ_0_FMT (ToA6xxTexFormat (Tex.Format)) | A6XX_TEX_MEMOBJ_0_TILE_MODE (TILE6_LINEAR) |
           A6XX_TEX_MEMOBJ_0_SWAP (ToA6xxSwap (Tex.Format)) | A6XX_TEX_MEMOBJ_0_SWIZ_X (SwizX) |
           A6XX_TEX_MEMOBJ_0_SWIZ_Y (SwizY) | A6XX_TEX_MEMOBJ_0_SWIZ_Z (SwizZ) | A6XX_TEX_MEMOBJ_0_SWIZ_W (SwizW) |
           A6XX_TEX_MEMOBJ_0_MIPLVLS (MipLvls) | A6XX_TEX_MEMOBJ_0_SAMPLES (ToA6xxMsaaSamples (Samples)) |
           (IsSrgbFormat (Tex.Format) ? A6XX_TEX_MEMOBJ_0_SRGB : 0u);

  // A6XX_TEX_MEMOBJ_1: width, height.
  Out[1] = A6XX_TEX_MEMOBJ_1_WIDTH (std::max<uint32_t> (Tex.Width, 1u)) |
           A6XX_TEX_MEMOBJ_1_HEIGHT (std::max<uint32_t> (Tex.Height, 1u));

  // A6XX_TEX_MEMOBJ_2: pitch alignment shift (>= 6 -> 64B), pitch (in bytes), texture type.
  uint32_t PitchAlignVal = (Tex.PitchAlignShift > 6u) ? std::min<uint32_t> (Tex.PitchAlignShift - 6u, 15u) : 0u;
  Out[2] =
    A6XX_TEX_MEMOBJ_2_PITCHALIGN (PitchAlignVal) | A6XX_TEX_MEMOBJ_2_PITCH (Pitch) | A6XX_TEX_MEMOBJ_2_TYPE (TexType);

  // A6XX_TEX_MEMOBJ_3: 4096-byte aligned array/slice pitch for 3D / 2DArray / Cube + 3D min layer size.
  uint32_t SlicePitch = 0u;
  if ((Depth > 1u) || (Tex.Type == AcTextureType::Tex3D)) {
    uint32_t RawSlice = (Tex.BytesPerImage != 0u) ? Tex.BytesPerImage : (Pitch * std::max<uint32_t> (Tex.Height, 1u));
    SlicePitch        = (RawSlice + 4095u) & ~4095u;
  }
  Out[3] = A6XX_TEX_MEMOBJ_3_ARRAY_PITCH (SlicePitch);
  if (Tex.Type == AcTextureType::Tex3D) {
    uint32_t MinLayerSz = (Tex.Min3dLayerSize != 0u) ? Tex.Min3dLayerSize : SlicePitch;
    Out[3] |= A6XX_TEX_MEMOBJ_3_MIN_LAYERSZ (MinLayerSz);
  }

  // A6XX_TEX_MEMOBJ_4 / 5: 64-bit GPU base address + depth/array length.
  Out[4] = static_cast<uint32_t> (Tex.GpuIova & 0xFFFFFFFFULL);
  Out[5] = static_cast<uint32_t> ((Tex.GpuIova >> 32) & 0x1FFFFu) | A6XX_TEX_MEMOBJ_5_DEPTH (Depth);
}

void
EncodeA6xxTexSampler (uint32_t Out[4], const AcAirSamplerDesc &Samp)
{
  std::memset (Out, 0, 4u * sizeof (uint32_t));

  bool  MipLinear = (Samp.MipFilter == AcSamplerMipFilter::Linear);
  bool  MipNone   = (Samp.MipFilter == AcSamplerMipFilter::None);
  float MinLod    = MipNone ? 0.0f : std::min (std::max (HalfToFloat (Samp.LodMinHalf), 0.0f), 15.9f);
  float MaxLod    = MipNone ? 0.0f : std::min (std::max (HalfToFloat (Samp.LodMaxHalf), 0.0f), 15.9f);

  enum a6xx_tex_aniso Aniso = A6XX_TEX_ANISO_1;
  if (Samp.MaxAnisotropy >= 16u) {
    Aniso = A6XX_TEX_ANISO_16;
  } else if (Samp.MaxAnisotropy >= 8u) {
    Aniso = A6XX_TEX_ANISO_8;
  } else if (Samp.MaxAnisotropy >= 4u) {
    Aniso = A6XX_TEX_ANISO_4;
  } else if (Samp.MaxAnisotropy >= 2u) {
    Aniso = A6XX_TEX_ANISO_2;
  }
  auto ResolveFilter = [&](AcSamplerFilter F)->enum a6xx_tex_filter
  {
    if (F != AcSamplerFilter::Linear) {
      return A6XX_TEX_NEAREST;
    }
    return (Aniso != A6XX_TEX_ANISO_1) ? A6XX_TEX_ANISO : A6XX_TEX_LINEAR;
  };

  Out[0] = (MipLinear ? A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR : 0u) |
           A6XX_TEX_SAMP_0_XY_MAG (ResolveFilter (Samp.MagFilter)) |
           A6XX_TEX_SAMP_0_XY_MIN (ResolveFilter (Samp.MinFilter)) | A6XX_TEX_SAMP_0_ANISO (Aniso) |
           A6XX_TEX_SAMP_0_WRAP_S (ToA6xxWrap (Samp.SAddress)) | A6XX_TEX_SAMP_0_WRAP_T (ToA6xxWrap (Samp.TAddress)) |
           A6XX_TEX_SAMP_0_WRAP_R (ToA6xxWrap (Samp.RAddress));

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

  // 1. Use persistent resident shader ISA IOVA when available, else upload into command pool.
  uint64_t IsaIova = Shader.ResidentIsaIova;
  if (IsaIova == 0ULL) {
    AcPoolSlice IsaSlice;
    if (!Pool.Upload (Shader.IsaDwords.data (), Shader.IsaDwords.size () * sizeof (uint32_t), 128u, &IsaSlice)) {
      SetErr (OutError, "Pool OOM uploading compute ISA");
      return false;
    }
    IsaIova = IsaSlice.GpuIova;
  }

  // 2. Preamble: static baseline state, then enter RM6_COMPUTE.
  EmitA6xxStaticBaseline (Cs);
  EmitBorderColorBase (Cs, Pool);
  Cs.EmitSetMarker (RM6_COMPUTE);

  // A6xx HW bug workaround (Mesa MR !19023): mirror SP_PS_INSTR_SIZE when CS exceeds instruction cache.
  if (Shader.InstrLenUnits > kA6xxInstrCacheUnits) {
    Cs.EmitReg (REG_A6XX_SP_PS_INSTR_SIZE, Shader.InstrLenUnits);
    Cs.EmitEventWrite (DEBUG_LABEL);
  }

  // 3. SP_CS_CONST_CONFIG + SP_CS_CONFIG.
  uint32_t ConstLen = ComputeA6xxConstLen (Shader);
  Cs.EmitReg (REG_A6XX_SP_CS_CONST_CONFIG,
              A6XX_SP_CS_CONST_CONFIG_CONSTLEN (ConstLen) | A6XX_SP_CS_CONST_CONFIG_ENABLED);

  uint32_t NumTex  = CountStageTextures (Shader, Desc.Textures);
  uint32_t NumSamp = CountStageSamplers (Shader, Desc.Samplers, NumTex);
  uint32_t NumUav  = NumTex;
  Cs.EmitReg (REG_A6XX_SP_CS_CONFIG, A6XX_SP_CS_CONFIG_ENABLED | A6XX_SP_CS_CONFIG_NTEX (NumTex) |
                                       A6XX_SP_CS_CONFIG_NSAMP (NumSamp) | A6XX_SP_CS_CONFIG_NUAV (NumUav));

  // 4. SP_CS_CNTL_0 / INSTR_SIZE / PC_OFFSET / BASE / PVT_MEM.
  enum a6xx_threadsize ThrSz = Shader.DoubleThreadsize ? THREAD128 : THREAD64;
  Cs.EmitReg (REG_A6XX_SP_CS_CNTL_0, A6XX_SP_CS_CNTL_0_HALFREGFOOTPRINT (Shader.HalfRegCount) |
                                       A6XX_SP_CS_CNTL_0_FULLREGFOOTPRINT (Shader.FullRegCount) |
                                       A6XX_SP_CS_CNTL_0_BRANCHSTACK (Shader.BranchStack) |
                                       A6XX_SP_CS_CNTL_0_THREADSIZE (ThrSz) |
                                       (Shader.EarlyPreamble ? A6XX_SP_CS_CNTL_0_EARLYPREAMBLE : 0u) |
                                       (Shader.MergedRegs ? A6XX_SP_CS_CNTL_0_MERGEDREGS : 0u));

  // A6XX_SP_CS_CNTL_1.SHARED_SIZE is a 5-bit field encoding (SHARED_SIZE + 1) * 1 KiB (valid 1..31 -> 2..32 KiB).
  uint32_t TotalShared = Shader.SharedMemBytes + Desc.ThreadgroupMemoryBytes;
  uint32_t SharedKb =
    (TotalShared > 0u) ? std::min<uint32_t> (std::max<uint32_t> ((TotalShared - 1u) / 1024u, 1u), 31u) : 1u;
  enum a6xx_const_ram_mode ConstMode =
    (ConstLen > 256u) ? CONSTLEN_512
                      : ((ConstLen > 192u) ? CONSTLEN_256 : ((ConstLen > 128u) ? CONSTLEN_192 : CONSTLEN_128));
  uint32_t CsCntl1 = A6XX_SP_CS_CNTL_1_SHARED_SIZE (SharedKb) | A6XX_SP_CS_CNTL_1_CONSTANTRAMMODE (ConstMode);
  Cs.EmitReg (REG_A6XX_SP_CS_CNTL_1, CsCntl1);
  // a6xx_gen4 (has_lpac=true) requires mirrored HLSQ_CS_CTRL_REG1.
  Cs.EmitReg (REG_A6XX_HLSQ_CS_CTRL_REG1, CsCntl1);

  Cs.EmitReg (REG_A6XX_SP_CS_INSTR_SIZE, Shader.InstrLenUnits);
  Cs.EmitReg (REG_A6XX_SP_CS_PROGRAM_COUNTER_OFFSET, 0u);
  Cs.EmitReg64 (REG_A6XX_SP_CS_BASE, IsaIova);
  EmitStagePvtMem (Cs, Pool, Shader, REG_A6XX_SP_CS_PVT_MEM_PARAM, REG_A6XX_SP_CS_PVT_MEM_BASE,
                   REG_A6XX_SP_CS_PVT_MEM_SIZE, REG_A6XX_SP_CS_PVT_MEM_STACK_OFFSET);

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
  EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_FRAG, ST6_SHADER, SB6_CS_SHADER, 0u, PreloadUnits, IsaIova);

  uint32_t Lx = (Desc.LocalSize[0] != 0u) ? Desc.LocalSize[0] : std::max<uint32_t> (Shader.WorkgroupSize[0], 1u);
  uint32_t Ly = (Desc.LocalSize[1] != 0u) ? Desc.LocalSize[1] : std::max<uint32_t> (Shader.WorkgroupSize[1], 1u);
  uint32_t Lz = (Desc.LocalSize[2] != 0u) ? Desc.LocalSize[2] : std::max<uint32_t> (Shader.WorkgroupSize[2], 1u);
  uint32_t Gx = std::max<uint32_t> (Desc.GridGroups[0], 1u);
  uint32_t Gy = std::max<uint32_t> (Desc.GridGroups[1], 1u);
  uint32_t Gz = std::max<uint32_t> (Desc.GridGroups[2], 1u);

  uint32_t GridThreads[3] = {
    (Desc.GridThreads[0] != 0u) ? Desc.GridThreads[0] : (Lx * Gx),
    (Desc.GridThreads[1] != 0u) ? Desc.GridThreads[1] : (Ly * Gy),
    (Desc.GridThreads[2] != 0u) ? Desc.GridThreads[2] : (Lz * Gz),
  };

  // 7. Upload driver params (num_workgroups, zero base_group, local_size).
  if (Shader.DriverParamsSizeVec4 > 0u) {
    uint32_t Params[16] = {};
    // ir3 CS driver param layout (fd6_const.cc):
    // vec4[0]: { num_workgroups.x, y, z, work_dim }
    // vec4[1]: { base_group.x (0), y (0), z (0), subgroup_size }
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

  // 8. Upload UBO0 buffer pointers (and threads_per_grid), constant data UBO, immediates, textures, samplers, UAVs.
  if (!UploadStageUbo0AndConsts (Cs, Pool, Shader, IsaIova, Desc.Buffers, CP_LOAD_STATE6_FRAG, SB6_CS_SHADER, OutError,
                                 GridThreads)) {
    return false;
  }
  if (!UploadStageTexturesAndSamplers (Cs, Pool, Shader, Desc.Textures, Desc.Samplers, CP_LOAD_STATE6_FRAG, SB6_CS_TEX,
                                       REG_A6XX_SP_CS_TEXMEMOBJ_BASE, REG_A6XX_SP_CS_SAMPLER_BASE, OutError)) {
    return false;
  }
  Cs.EmitReg (REG_A6XX_SP_CS_USIZE, NumUav);
  if (NumUav > 0u) {
    std::vector<uint32_t> UavTable (NumUav * 16u, 0u);
    for (const auto &T : Desc.Textures) {
      EncodeA6xxTexConst2D (&UavTable[T.Slot * 16u], T);
    }
    AcPoolSlice UavSlice;
    if (!Pool.Upload (UavTable.data (), UavTable.size () * sizeof (uint32_t), 64u, &UavSlice)) {
      SetErr (OutError, "Pool OOM uploading A6xx CS UAV descriptors");
      return false;
    }
    Cs.EmitReg64 (REG_A6XX_SP_CS_UAV_BASE, UavSlice.GpuIova);
    EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_FRAG, ST6_UAV, SB6_CS_UAV, 0u, NumUav, UavSlice.GpuIova);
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
  // Build active render target list (RT0..RT3). Also support depth-only passes cleanly.
  std::vector<AcColorAttachmentDesc> Rts;
  if (Pass.ColorGpuIova != 0ULL) {
    AcColorAttachmentDesc Rt0;
    Rt0.GpuIova = Pass.ColorGpuIova;
    Rt0.Width   = Pass.Width;
    Rt0.Height  = Pass.Height;
    Rt0.BytesPerRow =
      (Pass.BytesPerRow != 0u) ? Pass.BytesPerRow : ((Pass.Width * BytesPerPixel (Pass.ColorFormat) + 63u) & ~63u);
    Rt0.Format      = Pass.ColorFormat;
    Rt0.SampleCount = std::max<uint32_t> (Pass.SampleCount, 1u);
    Rt0.Clear       = Pass.ClearColor;
    std::memcpy (Rt0.ClearRgba, Pass.ClearRgba, sizeof (Rt0.ClearRgba));
    Rts.push_back (Rt0);
  }
  uint32_t PassSamples = std::max<uint32_t> (Pass.SampleCount, 1u);
  for (const auto &Extra : Pass.ExtraColorAttachments) {
    if ((Extra.GpuIova != 0ULL) && (Rts.size () < 4u)) {
      AcColorAttachmentDesc Rt = Extra;
      if (Rt.Width == 0u) {
        Rt.Width = Pass.Width;
      }
      if (Rt.Height == 0u) {
        Rt.Height = Pass.Height;
      }
      Rt.SampleCount = std::max<uint32_t> (Rt.SampleCount, 1u);
      PassSamples    = std::max (PassSamples, Rt.SampleCount);
      if (Rt.BytesPerRow == 0u) {
        Rt.BytesPerRow = (Rt.Width * BytesPerPixel (Rt.Format) * Rt.SampleCount + 63u) & ~63u;
      }
      Rts.push_back (Rt);
    }
  }
  enum a3xx_msaa_samples PassMsaa = ToA6xxMsaaSamples (PassSamples);

  bool HasDepth   = (Pass.DepthGpuIova != 0ULL) && (ToA6xxDepthFormat (Pass.DepthFormat) != DEPTH6_NONE);
  bool HasStencil = (Pass.StencilGpuIova != 0ULL);

  if ((Rts.empty () && !HasDepth && !HasStencil) || (Pass.Width == 0u) || (Pass.Height == 0u)) {
    SetErr (OutError, "Invalid render pass target geometry or IOVA");
    return false;
  }

  uint32_t DepthPitch = (Pass.DepthBytesPerRow != 0u) ? Pass.DepthBytesPerRow
                                                      : ((Pass.Width * BytesPerPixel (Pass.DepthFormat) + 63u) & ~63u);
  uint32_t StencilPitch = (Pass.StencilBytesPerRow != 0u) ? Pass.StencilBytesPerRow : ((Pass.Width + 63u) & ~63u);

  // 1. Baseline 3D restore state (matches Mesa fd6_emit_restore + fd6_emit_sysmem_prep).
  EmitA6xxStaticBaseline (Cs);
  EmitBorderColorBase (Cs, Pool);

  // Disable all inherited draw state groups & VFD buffers.
  Cs.Pkt7 (CP_SET_DRAW_STATE, 3u);
  Cs.Emit (CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS);
  Cs.Emit64 (0ULL);

  Cs.EmitWaitForIdle ();
  Cs.EmitReg (REG_A6XX_RB_CCU_CNTL, A6XX_RB_CCU_CNTL_COLOR_CACHE_SIZE (CCU_CACHE_SIZE_FULL) |
                                      A6XX_RB_CCU_CNTL_DEPTH_CACHE_SIZE (CCU_CACHE_SIZE_FULL) |
                                      A6XX_RB_CCU_CNTL_DEPTH_OFFSET (0u) |
                                      A6XX_RB_CCU_CNTL_COLOR_OFFSET (kA6xxSysmemColorOff));
  Cs.EmitEventWrite (LRZ_FLUSH_INVALIDATE);
  Cs.EmitReg (REG_A6XX_VFD_MODE_CNTL, A6XX_VFD_MODE_CNTL_VERTEX | A6XX_VFD_MODE_CNTL_INSTANCE);
  Cs.EmitReg (REG_A6XX_RB_MODE_CNTL, 0x10u);
  Cs.EmitReg (REG_A6XX_GRAS_MODE_CNTL, 0x2u);
  Cs.EmitReg (REG_A6XX_GRAS_SC_CNTL, A6XX_GRAS_SC_CNTL_CCUSINGLECACHELINESIZE (2u));
  Cs.EmitReg (REG_A6XX_VFD_RENDER_MODE, RENDERING_PASS);
  Cs.EmitReg (REG_A6XX_VPC_SO_OVERRIDE, 0u);
  Cs.EmitReg (REG_A6XX_PC_DGEN_SO_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_LRZ_CNTL, 0u);
  Cs.EmitReg64 (REG_A6XX_GRAS_LRZ_BUFFER_BASE, 0ULL);
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_BUFFER_PITCH, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_VIEW_INFO, 0u);
  Cs.EmitReg64 (REG_A6XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE, 0ULL);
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
              A6XX_GRAS_SU_POINT_MINMAX_MIN (1.0f / 16.0f) | A6XX_GRAS_SU_POINT_MINMAX_MAX (4092.0f));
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

  // 2. Optional A2D SYSMEM clears (color RTs, depth, and stencil).
  bool AnyClear = false;
  for (const auto &Rt : Rts) {
    if (Rt.Clear) {
      AnyClear = true;
      break;
    }
  }
  bool ClearPackedStencil = HasDepth && (Pass.DepthFormat == AcPixelFormat::Depth24UnormStencil) && Pass.ClearStencil;
  if (AnyClear || (HasDepth && Pass.ClearDepth) || ClearPackedStencil || (HasStencil && Pass.ClearStencil)) {
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    if (HasDepth || HasStencil) {
      Cs.EmitEventWrite (PC_CCU_INVALIDATE_DEPTH);
    }
    Cs.EmitWaitForIdle ();
    Cs.EmitSetMarker (RM6_BLIT2DSCALE);

    auto EmitA2dSolidFill = [&] (uint64_t DstIova, uint32_t DstPitch, uint32_t W, uint32_t H, enum a6xx_format Fmt,
                                 enum a3xx_color_swap Swap, enum a6xx_sp_a2d_output_ifmt_type OutIfmtType, bool IsSrgb,
                                 enum a3xx_msaa_samples DestSamples, uint32_t WriteMask, const uint32_t ClearDw[4]) {
      enum a6xx_2d_ifmt Ifmt       = ToA6xx2dIfmt (Fmt, IsSrgb);
      uint32_t          A2dBltCntl = A6XX_RB_A2D_BLT_CNTL_SOLID_COLOR | A6XX_RB_A2D_BLT_CNTL_COLOR_FORMAT (Fmt) |
                                     A6XX_RB_A2D_BLT_CNTL_MASK (WriteMask) | A6XX_RB_A2D_BLT_CNTL_IFMT (Ifmt);
      enum a6xx_format  SpFmt      = (Fmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : Fmt;
      Cs.Pkt4 (REG_A6XX_RB_A2D_BLT_CNTL, 2u);
      Cs.Emit (A2dBltCntl);
      Cs.Emit (0u); // REG_A6XX_RB_A2D_PIXEL_CNTL
      Cs.EmitReg (REG_A6XX_GRAS_A2D_BLT_CNTL, A2dBltCntl);
      Cs.EmitReg (REG_A6XX_SP_A2D_OUTPUT_INFO,
                  A6XX_SP_A2D_OUTPUT_INFO_IFMT_TYPE (OutIfmtType) | A6XX_SP_A2D_OUTPUT_INFO_COLOR_FORMAT (SpFmt) |
                    (IsSrgb ? A6XX_SP_A2D_OUTPUT_INFO_SRGB : 0u) | A6XX_SP_A2D_OUTPUT_INFO_MASK (WriteMask));
      Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_INFO, A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT (Fmt) |
                                                      A6XX_RB_A2D_DEST_BUFFER_INFO_TILE_MODE (TILE6_LINEAR) |
                                                      A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP (Swap) |
                                                      A6XX_RB_A2D_DEST_BUFFER_INFO_SAMPLES (DestSamples) |
                                                      (IsSrgb ? A6XX_RB_A2D_DEST_BUFFER_INFO_SRGB : 0u));
      uint32_t SafePitch = std::max<uint32_t> (DstPitch, 64u);
      Cs.EmitReg64 (REG_A6XX_RB_A2D_DEST_BUFFER_BASE, DstIova);
      Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_PITCH, A6XX_RB_A2D_DEST_BUFFER_PITCH (SafePitch));

      Cs.Pkt4 (REG_A6XX_RB_A2D_CLEAR_COLOR_DW0, 4u);
      Cs.Emit (ClearDw[0]);
      Cs.Emit (ClearDw[1]);
      Cs.Emit (ClearDw[2]);
      Cs.Emit (ClearDw[3]);

      Cs.Pkt4 (REG_A6XX_GRAS_A2D_DEST_TL, 2u);
      Cs.Emit (A6XX_GRAS_A2D_DEST_TL_X (0u) | A6XX_GRAS_A2D_DEST_TL_Y (0u));
      Cs.Emit (A6XX_GRAS_A2D_DEST_BR_X (W - 1u) | A6XX_GRAS_A2D_DEST_BR_Y (H - 1u));

      Cs.Pkt7 (CP_BLIT, 1u);
      Cs.Emit (CP_BLIT_0_OP (BLIT_OP_SCALE));
    };

    for (const auto &Rt : Rts) {
      if (!Rt.Clear) {
        continue;
      }
      uint32_t ClearDw[4] = {};
      EncodeA2dClearColor (Rt.Format, Rt.ClearRgba, ClearDw);
      EmitA2dSolidFill (Rt.GpuIova, Rt.BytesPerRow, Rt.Width, Rt.Height, ToA6xxFormat (Rt.Format),
                        ToA6xxSwap (Rt.Format), ToA6xxOutputIfmtType (Rt.Format), IsSrgbFormat (Rt.Format),
                        ToA6xxMsaaSamples (Rt.SampleCount), 0xFu, ClearDw);
    }

    if (HasDepth && (Pass.ClearDepth || ClearPackedStencil)) {
      uint32_t ClearDw[4] = {};
      if (Pass.DepthFormat == AcPixelFormat::Depth32Float) {
        ClearDw[0] = FloatToU32 (Pass.ClearDepthVal);
        EmitA2dSolidFill (Pass.DepthGpuIova, DepthPitch, Pass.Width, Pass.Height, FMT6_32_FLOAT, WZYX,
                          OUTPUT_IFMT_2D_FLOAT, false, PassMsaa, 0xFu, ClearDw);
      } else {
        float    Clamped = std::min (std::max (Pass.ClearDepthVal, 0.0f), 1.0f);
        uint32_t Z24     = static_cast<uint32_t> (std::lround (Clamped * 16777215.0f)) & 0xFFFFFFu;
        uint32_t Stencil = Pass.ClearStencil ? (static_cast<uint32_t> (Pass.ClearStencilVal) & 0xFFu) : 0u;
        ClearDw[0]       = Z24 & 0xFFu;
        ClearDw[1]       = (Z24 >> 8) & 0xFFu;
        ClearDw[2]       = (Z24 >> 16) & 0xFFu;
        ClearDw[3]       = Stencil;
        uint32_t D24Mask = (Pass.ClearDepth ? 0x7u : 0u) | (Pass.ClearStencil ? 0x8u : 0u);
        EmitA2dSolidFill (Pass.DepthGpuIova, DepthPitch, Pass.Width, Pass.Height, FMT6_8_8_8_8_UNORM, WZYX,
                          OUTPUT_IFMT_2D_FLOAT, false, PassMsaa, D24Mask, ClearDw);
      }
    }

    if (HasStencil && Pass.ClearStencil) {
      uint32_t ClearDw[4] = {Pass.ClearStencilVal, 0u, 0u, 0u};
      EmitA2dSolidFill (Pass.StencilGpuIova, StencilPitch, Pass.Width, Pass.Height, FMT6_8_UINT, WZYX,
                        OUTPUT_IFMT_2D_UINT, false, PassMsaa, 0xFu, ClearDw);
    }

    Cs.EmitWaitForIdle ();
    if (Pass.ScratchTsIova != 0ULL) {
      Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Pass.ScratchTsIova, 1u);
    }
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    if (HasDepth || HasStencil) {
      Cs.EmitEventWrite (PC_CCU_INVALIDATE_DEPTH);
    }
    Cs.EmitWaitForIdle ();
  } else {
    // Always invalidate CCU before entering SYSMEM direct render even when no A2D clear runs.
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    if (HasDepth || HasStencil) {
      Cs.EmitEventWrite (PC_CCU_INVALIDATE_DEPTH);
    }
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
  Cs.EmitReg (REG_A6XX_RB_RESOLVE_WINDOW_OFFSET, 0u);
  Cs.EmitReg (REG_A6XX_SP_WINDOW_OFFSET, 0u);
  Cs.EmitReg (REG_A6XX_TPL1_WINDOW_OFFSET, 0u);
  Cs.EmitReg (REG_A6XX_GRAS_SC_WINDOW_SCISSOR_TL,
              A6XX_GRAS_SC_WINDOW_SCISSOR_TL_X (0u) | A6XX_GRAS_SC_WINDOW_SCISSOR_TL_Y (0u));
  Cs.EmitReg (REG_A6XX_GRAS_SC_WINDOW_SCISSOR_BR,
              A6XX_GRAS_SC_WINDOW_SCISSOR_BR_X (Pass.Width - 1u) | A6XX_GRAS_SC_WINDOW_SCISSOR_BR_Y (Pass.Height - 1u));
  Cs.EmitReg (REG_A6XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0u);
  Cs.Pkt4 (REG_A6XX_GRAS_SC_SCREEN_SCISSOR (0u), 2u);
  Cs.Emit (A6XX_GRAS_SC_SCREEN_SCISSOR_TL_X (0u) | A6XX_GRAS_SC_SCREEN_SCISSOR_TL_Y (0u));
  Cs.Emit (A6XX_GRAS_SC_SCREEN_SCISSOR_BR_X (Pass.Width - 1u) | A6XX_GRAS_SC_SCREEN_SCISSOR_BR_Y (Pass.Height - 1u));

  Cs.EmitReg (REG_A6XX_GRAS_SC_BIN_CNTL, A6XX_GRAS_SC_BIN_CNTL_RENDER_MODE (RENDERING_PASS) |
                                           A6XX_GRAS_SC_BIN_CNTL_BUFFERS_LOCATION (BUFFERS_IN_SYSMEM) |
                                           A6XX_GRAS_SC_BIN_CNTL_LRZ_FEEDBACK_ZMODE_MASK (LRZ_FEEDBACK_EARLY_Z_LATE_Z));
  Cs.EmitReg (REG_A6XX_RB_CNTL, A6XX_RB_CNTL_RENDER_MODE (RENDERING_PASS) |
                                  A6XX_RB_CNTL_BUFFERS_LOCATION (BUFFERS_IN_SYSMEM) |
                                  A6XX_RB_CNTL_LRZ_FEEDBACK_ZMODE_MASK (LRZ_FEEDBACK_EARLY_Z_LATE_Z));
  Cs.EmitReg (REG_A6XX_RB_RENDER_CNTL, A6XX_RB_RENDER_CNTL_CCUSINGLECACHELINESIZE (2u));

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

  // MSAA rasterization and render-target sample configuration (1x, 2x, 4x).
  bool IsMsaa = (PassMsaa != MSAA_ONE);
  Cs.EmitReg (REG_A6XX_GRAS_SC_RAS_MSAA_CNTL, A6XX_GRAS_SC_RAS_MSAA_CNTL_SAMPLES (PassMsaa));
  Cs.EmitReg (REG_A6XX_GRAS_SC_DEST_MSAA_CNTL, A6XX_GRAS_SC_DEST_MSAA_CNTL_SAMPLES (PassMsaa) |
                                                 (IsMsaa ? 0u : A6XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE));
  Cs.EmitReg (REG_A6XX_GRAS_SC_MSAA_SAMPLE_POS_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_RB_RAS_MSAA_CNTL, A6XX_RB_RAS_MSAA_CNTL_SAMPLES (PassMsaa));
  Cs.EmitReg (REG_A6XX_RB_DEST_MSAA_CNTL,
              A6XX_RB_DEST_MSAA_CNTL_SAMPLES (PassMsaa) | (IsMsaa ? 0u : A6XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE));
  Cs.EmitReg (REG_A6XX_RB_MSAA_SAMPLE_POS_CNTL, 0u);
  Cs.EmitReg (REG_A6XX_TPL1_RAS_MSAA_CNTL, A6XX_TPL1_RAS_MSAA_CNTL_SAMPLES (PassMsaa));
  Cs.EmitReg (REG_A6XX_TPL1_DEST_MSAA_CNTL,
              A6XX_TPL1_DEST_MSAA_CNTL_SAMPLES (PassMsaa) | (IsMsaa ? 0u : A6XX_TPL1_DEST_MSAA_CNTL_MSAA_DISABLE));
  Cs.EmitReg (REG_A6XX_TPL1_MSAA_SAMPLE_POS_CNTL, 0u);

  // Program RB_MRT[0..N-1] for SYSMEM linear render targets.
  uint32_t NumRts   = static_cast<uint32_t> (Rts.size ());
  uint32_t OutMask  = 0u;
  uint32_t SrgbMask = 0u;
  for (uint32_t rt = 0; rt < NumRts; ++rt) {
    OutMask |= (0xFu << (rt * 4u));
    if (IsSrgbFormat (Rts[rt].Format)) {
      SrgbMask |= (1u << rt);
    }
  }
  enum a6xx_format Mrt0Fmt = (NumRts > 0u) ? ToA6xxFormat (Rts[0].Format) : FMT6_NONE;
  Cs.EmitReg (REG_A6XX_GRAS_LRZ_MRT_BUFFER_INFO_0, A6XX_GRAS_LRZ_MRT_BUFFER_INFO_0_COLOR_FORMAT (Mrt0Fmt));
  Cs.EmitReg (REG_A6XX_RB_PS_MRT_CNTL, A6XX_RB_PS_MRT_CNTL_MRT (NumRts));
  Cs.EmitReg (REG_A6XX_SP_PS_MRT_CNTL, A6XX_SP_PS_MRT_CNTL_MRT (NumRts));
  Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_MASK, OutMask);
  Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_MASK, OutMask);
  Cs.EmitReg (REG_A6XX_RB_SRGB_CNTL, SrgbMask);
  Cs.EmitReg (REG_A6XX_SP_SRGB_CNTL, SrgbMask);
  for (uint32_t rt = 0; rt < NumRts; ++rt) {
    const auto      &Rt      = Rts[rt];
    enum a6xx_format Fmt     = ToA6xxFormat (Rt.Format);
    uint32_t         RtPitch = std::max<uint32_t> (Rt.BytesPerRow, 64u);
    uint32_t         RtSize  = RtPitch * Rt.Height;
    uint32_t         SpMrt   = A6XX_SP_PS_MRT_REG_COLOR_FORMAT (Fmt) |
                               (IsSintFormat (Rt.Format) ? A6XX_SP_PS_MRT_REG_COLOR_SINT : 0u) |
                               (IsUintFormat (Rt.Format) ? A6XX_SP_PS_MRT_REG_COLOR_UINT : 0u);
    Cs.EmitReg (REG_A6XX_RB_MRT (rt) + 2u, A6XX_RB_MRT_BUF_INFO_COLOR_FORMAT (Fmt) |
                                             A6XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE (TILE6_LINEAR) |
                                             A6XX_RB_MRT_BUF_INFO_COLOR_SWAP (ToA6xxSwap (Rt.Format)));
    Cs.EmitReg (REG_A6XX_SP_PS_MRT (rt), SpMrt);
    Cs.EmitReg (REG_A6XX_RB_MRT_PITCH (rt), A6XX_RB_MRT_PITCH (RtPitch));
    Cs.EmitReg (REG_A6XX_RB_MRT_ARRAY_PITCH (rt), A6XX_RB_MRT_ARRAY_PITCH (RtSize));
    Cs.EmitReg64 (REG_A6XX_RB_MRT_BASE (rt), Rt.GpuIova);
    Cs.EmitReg (REG_A6XX_RB_MRT_BASE_GMEM (rt), 0u);
    Cs.EmitReg64 (REG_A6XX_RB_COLOR_FLAG_BUFFER_ADDR (rt), 0ULL);
    Cs.EmitReg (REG_A6XX_RB_COLOR_FLAG_BUFFER_PITCH (rt), 0u);
  }

  // Program Depth & Separate Stencil SYSMEM buffers when attached.
  if (HasDepth) {
    enum a6xx_depth_format DFmt = ToA6xxDepthFormat (Pass.DepthFormat);
    Cs.EmitReg (REG_A6XX_RB_DEPTH_BUFFER_INFO, A6XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT (DFmt));
    Cs.EmitReg (REG_A6XX_GRAS_SU_DEPTH_BUFFER_INFO, A6XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT (DFmt));
    Cs.EmitReg (REG_A6XX_RB_DEPTH_BUFFER_PITCH, A6XX_RB_DEPTH_BUFFER_PITCH (DepthPitch));
    Cs.EmitReg (REG_A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH, A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH (DepthPitch * Pass.Height));
    Cs.EmitReg64 (REG_A6XX_RB_DEPTH_BUFFER_BASE, Pass.DepthGpuIova);
    Cs.EmitReg (REG_A6XX_RB_DEPTH_GMEM_BASE, 0u);
  }
  if (HasStencil) {
    Cs.EmitReg (REG_A6XX_RB_STENCIL_BUFFER_INFO, A6XX_RB_STENCIL_BUFFER_INFO_SEPARATE_STENCIL);
    Cs.EmitReg (REG_A6XX_RB_STENCIL_BUFFER_PITCH, A6XX_RB_STENCIL_BUFFER_PITCH (StencilPitch));
    Cs.EmitReg (REG_A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH,
                A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH (StencilPitch * Pass.Height));
    Cs.EmitReg64 (REG_A6XX_RB_STENCIL_BUFFER_BASE, Pass.StencilGpuIova);
    Cs.EmitReg (REG_A6XX_RB_STENCIL_GMEM_BASE, 0u);
  }

  // 4. Emit each draw in the render pass.
  for (const auto &Draw : Pass.Draws) {
    if ((Draw.VertexShader == nullptr) || Draw.VertexShader->IsaDwords.empty ()) {
      SetErr (OutError, "Draw requires valid compiled VS");
      return false;
    }

    if (Draw.HasScissor && ((Draw.ScissorW == 0u) || (Draw.ScissorH == 0u) || (Draw.ScissorX >= Pass.Width) ||
                            (Draw.ScissorY >= Pass.Height))) {
      continue;
    }

    if (Draw.BarrierBefore) {
      Cs.EmitWaitForIdle ();
      if (!Rts.empty ()) {
        if (Pass.ScratchTsIova != 0ULL) {
          Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Pass.ScratchTsIova, 1u);
        }
        Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
      }
      if (HasDepth || HasStencil) {
        if (Pass.ScratchTsIova != 0ULL) {
          Cs.EmitEventWriteTs (PC_CCU_FLUSH_DEPTH_TS, Pass.ScratchTsIova + 8ULL, 1u);
        }
        Cs.EmitEventWrite (PC_CCU_INVALIDATE_DEPTH);
      }
      Cs.EmitEventWrite (CACHE_INVALIDATE);
      Cs.EmitWaitForIdle ();
    }

    const AcCompiledShader &Vs    = *Draw.VertexShader;
    const bool              HasFs = (Draw.FragmentShader != nullptr) && !Draw.FragmentShader->IsaDwords.empty ();

    // Use persistent resident ISA IOVA when available; fall back to command pool upload otherwise.
    uint64_t VsIova = Vs.ResidentIsaIova;
    if (VsIova == 0ULL) {
      AcPoolSlice VsSlice;
      if (!Pool.Upload (Vs.IsaDwords.data (), Vs.IsaDwords.size () * sizeof (uint32_t), 128u, &VsSlice)) {
        SetErr (OutError, "Pool OOM uploading VS ISA");
        return false;
      }
      VsIova = VsSlice.GpuIova;
    }
    uint64_t FsIova = HasFs ? Draw.FragmentShader->ResidentIsaIova : 0ULL;
    if (HasFs && (FsIova == 0ULL)) {
      AcPoolSlice FsSlice;
      if (!Pool.Upload (Draw.FragmentShader->IsaDwords.data (),
                        Draw.FragmentShader->IsaDwords.size () * sizeof (uint32_t), 128u, &FsSlice)) {
        SetErr (OutError, "Pool OOM uploading FS ISA");
        return false;
      }
      FsIova = FsSlice.GpuIova;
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

    if (Draw.HasScissor) {
      uint32_t Sx0 = std::min (Draw.ScissorX, Pass.Width - 1u);
      uint32_t Sy0 = std::min (Draw.ScissorY, Pass.Height - 1u);
      uint32_t Sx1 = std::min (Draw.ScissorX + Draw.ScissorW - 1u, Pass.Width - 1u);
      uint32_t Sy1 = std::min (Draw.ScissorY + Draw.ScissorH - 1u, Pass.Height - 1u);
      Cs.Pkt4 (REG_A6XX_GRAS_SC_VIEWPORT_SCISSOR (0u), 2u);
      Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_X (Sx0) | A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_Y (Sy0));
      Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_X (Sx1) | A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_Y (Sy1));
    } else {
      Cs.Pkt4 (REG_A6XX_GRAS_SC_VIEWPORT_SCISSOR (0u), 2u);
      Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_X (0u) | A6XX_GRAS_SC_VIEWPORT_SCISSOR_TL_Y (0u));
      Cs.Emit (A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_X (Pass.Width - 1u) |
               A6XX_GRAS_SC_VIEWPORT_SCISSOR_BR_Y (Pass.Height - 1u));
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

    // Blend control for RT0..RT(NumRts-1) + constant blend color.
    uint32_t BlendMask = 0u;
    Cs.Pkt4 (REG_A6XX_RB_BLEND_CONSTANT_RED_FP32, 4u);
    Cs.Emit (FloatToU32 (Draw.BlendColor[0]));
    Cs.Emit (FloatToU32 (Draw.BlendColor[1]));
    Cs.Emit (FloatToU32 (Draw.BlendColor[2]));
    Cs.Emit (FloatToU32 (Draw.BlendColor[3]));

    for (uint32_t rt = 0; rt < std::max<uint32_t> (NumRts, 1u); ++rt) {
      AcBlendAttachmentDesc B;
      if (Draw.HasFullBlendState && (rt < 4u)) {
        B = Draw.BlendAttachments[rt];
      } else if (rt == 0u) {
        B.Enable    = Draw.BlendEnable;
        B.RgbSrc    = AcBlendFactor::One;
        B.RgbDst    = AcBlendFactor::OneMinusSrcAlpha;
        B.RgbOp     = AcBlendOp::Add;
        B.AlphaSrc  = AcBlendFactor::One;
        B.AlphaDst  = AcBlendFactor::OneMinusSrcAlpha;
        B.AlphaOp   = AcBlendOp::Add;
        B.WriteMask = Draw.WriteMask;
      }
      uint32_t Mask = static_cast<uint32_t> (B.WriteMask & 0xFu);
      if (B.Enable) {
        BlendMask |= (1u << rt);
        Cs.EmitReg (REG_A6XX_RB_MRT_CONTROL (rt),
                    A6XX_RB_MRT_CONTROL_COLOR_BLEND_EN | A6XX_RB_MRT_CONTROL_ALPHA_BLEND_EN |
                      A6XX_RB_MRT_CONTROL_ROP_CODE (ROP_COPY) | A6XX_RB_MRT_CONTROL_COMPONENT_ENABLE (Mask));
        Cs.EmitReg (REG_A6XX_RB_MRT_BLEND_CONTROL (rt),
                    A6XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR (ToA6xxBlendFactor (B.RgbSrc)) |
                      A6XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE (ToA6xxBlendOp (B.RgbOp)) |
                      A6XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR (ToA6xxBlendFactor (B.RgbDst)) |
                      A6XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR (ToA6xxBlendFactor (B.AlphaSrc)) |
                      A6XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE (ToA6xxBlendOp (B.AlphaOp)) |
                      A6XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR (ToA6xxBlendFactor (B.AlphaDst)));
      } else {
        Cs.EmitReg (REG_A6XX_RB_MRT_CONTROL (rt),
                    A6XX_RB_MRT_CONTROL_ROP_CODE (ROP_COPY) | A6XX_RB_MRT_CONTROL_COMPONENT_ENABLE (Mask));
        Cs.EmitReg (REG_A6XX_RB_MRT_BLEND_CONTROL (rt), 0u);
      }
    }
    Cs.EmitReg (REG_A6XX_RB_BLEND_CNTL, A6XX_RB_BLEND_CNTL_BLEND_READS_DEST (BlendMask) |
                                          A6XX_RB_BLEND_CNTL_INDEPENDENT_BLEND |
                                          A6XX_RB_BLEND_CNTL_SAMPLE_MASK (0xFFFFu));
    Cs.EmitReg (REG_A6XX_SP_BLEND_CNTL,
                A6XX_SP_BLEND_CNTL_ENABLE_BLEND (BlendMask) | A6XX_SP_BLEND_CNTL_INDEPENDENT_BLEND_EN);

    // Per-draw Depth & Stencil state.
    const auto &Ds          = Draw.DepthStencil;
    bool        FsWritesZ   = false;
    uint8_t     DepthOutReg = kInvalidReg;
    if (HasFs) {
      for (const auto &Out : Draw.FragmentShader->Outputs) {
        if (Out.Slot == FRAG_RESULT_DEPTH) {
          FsWritesZ   = true;
          DepthOutReg = Out.RegId;
          break;
        }
      }
    }
    bool     DoDepthTest  = HasDepth && (Ds.DepthTestEnable || Ds.DepthWriteEnable);
    uint32_t RbDepthCntl  = 0u;
    uint32_t GrasDepthCtl = 0u;
    if (DoDepthTest) {
      RbDepthCntl  = A6XX_RB_DEPTH_CNTL_Z_TEST_ENABLE | A6XX_RB_DEPTH_CNTL_Z_READ_ENABLE |
                     A6XX_RB_DEPTH_CNTL_ZFUNC (ToA6xxCompareFunc (Ds.DepthCompare)) |
                     (Ds.DepthWriteEnable ? A6XX_RB_DEPTH_CNTL_Z_WRITE_ENABLE : 0u);
      GrasDepthCtl = A6XX_GRAS_SU_DEPTH_CNTL_Z_TEST_ENABLE;
    }
    bool                 FsHasKill = HasFs && Draw.FragmentShader->HasKill;
    enum a6xx_ztest_mode ZMode     = (!DoDepthTest || FsHasKill || FsWritesZ) ? A6XX_LATE_Z : A6XX_EARLY_Z;
    Cs.EmitReg (REG_A6XX_RB_DEPTH_PLANE_CNTL, A6XX_RB_DEPTH_PLANE_CNTL_Z_MODE (ZMode));
    Cs.EmitReg (REG_A6XX_GRAS_SU_DEPTH_PLANE_CNTL, A6XX_GRAS_SU_DEPTH_PLANE_CNTL_Z_MODE (ZMode));
    Cs.EmitReg (REG_A6XX_RB_DEPTH_CNTL, RbDepthCntl);
    Cs.EmitReg (REG_A6XX_GRAS_SU_DEPTH_CNTL, GrasDepthCtl);

    bool     HasStencilBuf = HasStencil || (HasDepth && (Pass.DepthFormat == AcPixelFormat::Depth24UnormStencil));
    uint32_t RbStencilCtl  = 0u;
    uint32_t GrasStCtl     = 0u;
    if (HasStencilBuf && Ds.StencilEnable) {
      RbStencilCtl = A6XX_RB_STENCIL_CNTL_STENCIL_ENABLE | A6XX_RB_STENCIL_CNTL_STENCIL_ENABLE_BF |
                     A6XX_RB_STENCIL_CNTL_STENCIL_READ | A6XX_RB_STENCIL_CNTL_FUNC (ToA6xxCompareFunc (Ds.Front.Func)) |
                     A6XX_RB_STENCIL_CNTL_FAIL (ToA6xxStencilOp (Ds.Front.Fail)) |
                     A6XX_RB_STENCIL_CNTL_ZPASS (ToA6xxStencilOp (Ds.Front.Pass)) |
                     A6XX_RB_STENCIL_CNTL_ZFAIL (ToA6xxStencilOp (Ds.Front.DepthFail)) |
                     A6XX_RB_STENCIL_CNTL_FUNC_BF (ToA6xxCompareFunc (Ds.Back.Func)) |
                     A6XX_RB_STENCIL_CNTL_FAIL_BF (ToA6xxStencilOp (Ds.Back.Fail)) |
                     A6XX_RB_STENCIL_CNTL_ZPASS_BF (ToA6xxStencilOp (Ds.Back.Pass)) |
                     A6XX_RB_STENCIL_CNTL_ZFAIL_BF (ToA6xxStencilOp (Ds.Back.DepthFail));
      GrasStCtl    = A6XX_GRAS_SU_STENCIL_CNTL_STENCIL_ENABLE;
    }
    Cs.EmitReg (REG_A6XX_RB_STENCIL_CNTL, RbStencilCtl);
    Cs.EmitReg (REG_A6XX_GRAS_SU_STENCIL_CNTL, GrasStCtl);
    Cs.EmitReg (REG_A6XX_RB_STENCIL_REF_CNTL,
                A6XX_RB_STENCIL_REF_CNTL_REF (Ds.StencilRefFront) | A6XX_RB_STENCIL_REF_CNTL_BFREF (Ds.StencilRefBack));
    Cs.EmitReg (REG_A6XX_RB_STENCIL_MASK,
                A6XX_RB_STENCIL_MASK_MASK (Ds.Front.ReadMask) | A6XX_RB_STENCIL_MASK_BFMASK (Ds.Back.ReadMask));
    Cs.EmitReg (REG_A6XX_RB_STENCIL_WRITE_MASK, A6XX_RB_STENCIL_WRITE_MASK_WRMASK (Ds.Front.WriteMask) |
                                                  A6XX_RB_STENCIL_WRITE_MASK_BFWRMASK (Ds.Back.WriteMask));

    // ---- Vertex Shader Program State ----
    uint32_t VsConstLen = ComputeA6xxConstLen (Vs);
    uint32_t VsNumTex   = CountStageTextures (Vs, Draw.VsTextures);
    uint32_t VsNumSamp  = CountStageSamplers (Vs, Draw.VsSamplers, VsNumTex);
    Cs.EmitReg (REG_A6XX_SP_VS_CONST_CONFIG,
                A6XX_SP_VS_CONST_CONFIG_CONSTLEN (VsConstLen) | A6XX_SP_VS_CONST_CONFIG_ENABLED);
    Cs.EmitReg (REG_A6XX_SP_VS_CONFIG,
                A6XX_SP_VS_CONFIG_ENABLED | A6XX_SP_VS_CONFIG_NTEX (VsNumTex) | A6XX_SP_VS_CONFIG_NSAMP (VsNumSamp));
    Cs.EmitReg (REG_A6XX_SP_VS_CNTL_0, A6XX_SP_VS_CNTL_0_HALFREGFOOTPRINT (Vs.HalfRegCount) |
                                         A6XX_SP_VS_CNTL_0_FULLREGFOOTPRINT (Vs.FullRegCount) |
                                         A6XX_SP_VS_CNTL_0_BRANCHSTACK (Vs.BranchStack) |
                                         (Vs.EarlyPreamble ? A6XX_SP_VS_CNTL_0_EARLYPREAMBLE : 0u) |
                                         (Vs.MergedRegs ? A6XX_SP_VS_CNTL_0_MERGEDREGS : 0u));
    Cs.EmitReg (REG_A6XX_SP_VS_INSTR_SIZE, Vs.InstrLenUnits);
    Cs.EmitReg (REG_A6XX_SP_VS_PROGRAM_COUNTER_OFFSET, 0u);
    Cs.EmitReg64 (REG_A6XX_SP_VS_BASE, VsIova);
    EmitStagePvtMem (Cs, Pool, Vs, REG_A6XX_SP_VS_PVT_MEM_PARAM, REG_A6XX_SP_VS_PVT_MEM_BASE,
                     REG_A6XX_SP_VS_PVT_MEM_SIZE, REG_A6XX_SP_VS_PVT_MEM_STACK_OFFSET);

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
      bool    Exported = false;
    };
    std::unordered_map<uint32_t, FsVaryingInfo> FsSlotInfo;
    uint32_t                                    VarMask[4] = {};
    uint32_t                                    FsTotalIn  = 0u;
    if (HasFs) {
      FsTotalIn = Draw.FragmentShader->TotalIn;
      for (const auto &In : Draw.FragmentShader->Inputs) {
        if (!In.SysVal && In.Bary) {
          FsSlotInfo[In.Slot] = {In.InLoc, In.CompMask};
          uint32_t Comps      = LastBit (In.CompMask);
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
    }

    // Emit non-position varyings first (in ascending VPC outloc order), then VARYING_SLOT_POS, then VARYING_SLOT_PSIZ.
    uint8_t PosRegId    = kInvalidReg;
    uint8_t PsizeRegId  = kInvalidReg;
    uint8_t PsizeVpcLoc = 0xFFu;
    for (const auto &Out : Vs.Outputs) {
      if (Out.Slot == VARYING_SLOT_POS) {
        PosRegId = Out.RegId;
      } else if (Out.Slot == VARYING_SLOT_PSIZ) {
        PsizeRegId = Out.RegId;
      } else {
        auto It = FsSlotInfo.find (Out.Slot);
        if (It != FsSlotInfo.end ()) {
          It->second.Exported = true;
          Links.push_back ({Out.RegId, It->second.CompMask, It->second.InLoc});
        }
      }
    }
    std::sort (Links.begin (), Links.end (),
               [] (const VsOutLink &A, const VsOutLink &B) { return A.OutLoc < B.OutLoc; });
    if (PosRegId != kInvalidReg) {
      PosVpcLoc = static_cast<uint8_t> (std::max<uint32_t> (NextVpcLoc, FsTotalIn));
      Links.push_back ({PosRegId, 0xFu, PosVpcLoc});
      NextVpcLoc = static_cast<uint32_t> (PosVpcLoc) + 4u;
    }
    if (PsizeRegId != kInvalidReg) {
      PsizeVpcLoc = static_cast<uint8_t> (NextVpcLoc);
      Links.push_back ({PsizeRegId, 0x1u, PsizeVpcLoc});
      NextVpcLoc += 1u;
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

    // VFD vertex fetch (stage_in) + system values (vertex_id / instance_id).
    uint8_t VertexIdReg   = kInvalidReg;
    uint8_t InstanceIdReg = kInvalidReg;
    struct VfdAttrEmit {
      uint32_t         VfdBufIdx;
      uint32_t         Offset;
      enum a6xx_format Fmt;
      bool             IsFloat;
      bool             Instanced;
      uint32_t         StepRate;
      uint8_t          RegId;
      uint8_t          CompMask;
    };
    struct VfdBufEmit {
      uint64_t GpuIova;
      uint32_t SizeBytes;
      uint32_t Stride;
    };
    std::vector<VfdBufEmit>                VfdBufs;
    std::unordered_map<uint32_t, uint32_t> MetalBufToVfdBuf;
    std::vector<VfdAttrEmit>               VfdAttrs;

    for (const auto &In : Vs.Inputs) {
      if (In.SysVal) {
        if (In.Slot == SYSTEM_VALUE_VERTEX_ID) {
          VertexIdReg = In.RegId;
        } else if (In.Slot == SYSTEM_VALUE_INSTANCE_ID) {
          InstanceIdReg = In.RegId;
        }
        continue;
      }
      if (In.Slot < VERT_ATTRIB_GENERIC0) {
        continue;
      }
      uint32_t                AttrIdx  = In.Slot - VERT_ATTRIB_GENERIC0;
      const AcVertexAttrDesc *AttrDesc = nullptr;
      for (const auto &A : Draw.VertexAttrs) {
        if (A.AttrIndex == AttrIdx) {
          AttrDesc = &A;
          break;
        }
      }
      if (AttrDesc == nullptr) {
        continue;
      }
      enum a6xx_format HwFmt   = FMT6_32_32_32_32_FLOAT;
      bool             IsFloat = true;
      if (!ToA6xxVertexFormat (AttrDesc->Format, &HwFmt, &IsFloat)) {
        continue;
      }
      const AcBufferBinding *BufBind = nullptr;
      for (const auto &B : Draw.VsBuffers) {
        if (B.Slot == AttrDesc->BufferIndex) {
          BufBind = &B;
          break;
        }
      }
      if ((BufBind == nullptr) || (BufBind->GpuIova == 0ULL)) {
        continue;
      }
      const AcVertexLayoutDesc *Layout = nullptr;
      for (const auto &L : Draw.VertexLayouts) {
        if (L.BufferIndex == AttrDesc->BufferIndex) {
          Layout = &L;
          break;
        }
      }
      uint32_t Stride    = (Layout != nullptr) ? Layout->Stride : 0u;
      bool     Instanced = (Layout != nullptr) ? Layout->Instanced : false;
      uint32_t StepRate  = (Layout != nullptr && Layout->StepRate > 0u) ? Layout->StepRate : 1u;

      uint32_t VfdBufIdx = 0u;
      auto     Bit       = MetalBufToVfdBuf.find (AttrDesc->BufferIndex);
      if (Bit != MetalBufToVfdBuf.end ()) {
        VfdBufIdx = Bit->second;
      } else {
        if (VfdBufs.size () >= 32u) {
          continue;
        }
        VfdBufIdx                               = static_cast<uint32_t> (VfdBufs.size ());
        MetalBufToVfdBuf[AttrDesc->BufferIndex] = VfdBufIdx;
        uint32_t BufSz                          = (BufBind->SizeBytes > 0u) ? BufBind->SizeBytes : 0x10000000u;
        VfdBufs.push_back ({BufBind->GpuIova, BufSz, Stride});
      }
      if (VfdAttrs.size () < 32u) {
        uint8_t Mask = (In.CompMask != 0u) ? In.CompMask : 0xFu;
        VfdAttrs.push_back ({VfdBufIdx, AttrDesc->Offset, HwFmt, IsFloat, Instanced, StepRate, In.RegId, Mask});
      }
    }

    for (uint32_t i = 0; i < static_cast<uint32_t> (VfdBufs.size ()); ++i) {
      Cs.Pkt4 (REG_A6XX_VFD_VERTEX_BUFFER_BASE (i), 4u);
      Cs.Emit64 (VfdBufs[i].GpuIova);
      Cs.Emit (VfdBufs[i].SizeBytes);
      Cs.Emit (VfdBufs[i].Stride);
    }
    uint32_t NumFetch = static_cast<uint32_t> (VfdAttrs.size ());
    for (uint32_t i = 0; i < NumFetch; ++i) {
      const auto &F = VfdAttrs[i];
      Cs.Pkt4 (REG_A6XX_VFD_FETCH_INSTR_INSTR (i), 2u);
      Cs.Emit (A6XX_VFD_FETCH_INSTR_INSTR_IDX (F.VfdBufIdx) | A6XX_VFD_FETCH_INSTR_INSTR_OFFSET (F.Offset) |
               (F.Instanced ? A6XX_VFD_FETCH_INSTR_INSTR_INSTANCED : 0u) | A6XX_VFD_FETCH_INSTR_INSTR_FORMAT (F.Fmt) |
               A6XX_VFD_FETCH_INSTR_INSTR_SWAP (WZYX) | (F.IsFloat ? A6XX_VFD_FETCH_INSTR_INSTR_FLOAT : 0u));
      Cs.Emit (F.Instanced ? F.StepRate : 1u);
      Cs.EmitReg (REG_A6XX_VFD_DEST_CNTL_INSTR (i),
                  A6XX_VFD_DEST_CNTL_INSTR_WRITEMASK (F.CompMask) | A6XX_VFD_DEST_CNTL_INSTR_REGID (F.RegId));
    }

    Cs.Pkt4 (REG_A6XX_VFD_CNTL_0, 7u);
    Cs.Emit (A6XX_VFD_CNTL_0_FETCH_CNT (NumFetch) | A6XX_VFD_CNTL_0_DECODE_CNT (NumFetch));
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
                                        A6XX_VPC_VS_CNTL_POSITIONLOC (PosVpcLoc) |
                                        A6XX_VPC_VS_CNTL_PSIZELOC (PsizeVpcLoc));
    Cs.EmitReg (REG_A6XX_PC_VS_CNTL, A6XX_PC_VS_CNTL_STRIDE_IN_VPC (StrideInVpc) |
                                       ((PsizeRegId != kInvalidReg) ? A6XX_PC_VS_CNTL_PSIZE : 0u));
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
    EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_GEOM, ST6_SHADER, SB6_VS_SHADER, 0u,
                            std::min (Vs.InstrLenUnits, kA6xxInstrCacheUnits), VsIova);
    if (!UploadStageUbo0AndConsts (Cs, Pool, Vs, VsIova, Draw.VsBuffers, CP_LOAD_STATE6_GEOM, SB6_VS_SHADER,
                                   OutError)) {
      return false;
    }
    if (!UploadStageTexturesAndSamplers (Cs, Pool, Vs, Draw.VsTextures, Draw.VsSamplers, CP_LOAD_STATE6_GEOM,
                                         SB6_VS_TEX, REG_A6XX_SP_VS_TEXMEMOBJ_BASE, REG_A6XX_SP_VS_SAMPLER_BASE,
                                         OutError)) {
      return false;
    }

    if (HasFs) {
      const AcCompiledShader              &Fs = *Draw.FragmentShader;
      std::vector<AcTextureBinding>        FsTexStorage;
      const std::vector<AcTextureBinding> *FsTexPtr = &Draw.FsTextures;
      if (Fs.UsesFbRead && (Fs.FbReadTexSlot != UINT32_MAX) && !Rts.empty ()) {
        // Flush prior RB color writes from CCU to SYSMEM and invalidate UCHE so TPL1 reads up-to-date RT0 pixels.
        Cs.EmitWaitForIdle ();
        if (Pass.ScratchTsIova != 0ULL) {
          Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Pass.ScratchTsIova, 2u);
          Cs.EmitWaitMemWrites ();
        }
        Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
        Cs.EmitEventWrite (CACHE_INVALIDATE);
        Cs.EmitWaitForIdle ();

        FsTexStorage = Draw.FsTextures;
        AcTextureBinding FbTex;
        FbTex.Slot        = Fs.FbReadTexSlot;
        FbTex.GpuIova     = Rts[0].GpuIova;
        FbTex.Width       = Rts[0].Width;
        FbTex.Height      = Rts[0].Height;
        FbTex.BytesPerRow = Rts[0].BytesPerRow;
        FbTex.Format      = Rts[0].Format;
        FbTex.SampleCount = Rts[0].SampleCount;
        FsTexStorage.push_back (FbTex);
        FsTexPtr = &FsTexStorage;
      }

      uint32_t FsConstLen = ComputeA6xxConstLen (Fs);
      uint32_t FsNumTex   = CountStageTextures (Fs, *FsTexPtr);
      uint32_t FsNumSamp  = CountStageSamplers (Fs, Draw.FsSamplers, FsNumTex);
      Cs.EmitReg (REG_A6XX_RB_PS_MRT_CNTL, A6XX_RB_PS_MRT_CNTL_MRT (NumRts));
      Cs.EmitReg (REG_A6XX_SP_PS_MRT_CNTL, A6XX_SP_PS_MRT_CNTL_MRT (NumRts));
      Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_MASK, OutMask);
      Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_MASK, OutMask);
      Cs.EmitReg (REG_A6XX_SP_PS_CONST_CONFIG,
                  A6XX_SP_PS_CONST_CONFIG_CONSTLEN (FsConstLen) | A6XX_SP_PS_CONST_CONFIG_ENABLED);
      Cs.EmitReg (REG_A6XX_SP_PS_CONFIG,
                  A6XX_SP_PS_CONFIG_ENABLED | A6XX_SP_PS_CONFIG_NTEX (FsNumTex) | A6XX_SP_PS_CONFIG_NSAMP (FsNumSamp));

      enum a6xx_threadsize FsThrSz = Fs.DoubleThreadsize ? THREAD128 : THREAD64;
      uint32_t FsBranchStack = (Fs.BranchStack > 0u)
                                 ? std::min<uint32_t> ((std::max<uint32_t> (Fs.BranchStack + 2u, 4u) + 1u) & ~1u, 64u)
                                 : 0u;
      Cs.EmitReg (REG_A6XX_SP_PS_CNTL_0,
                  A6XX_SP_PS_CNTL_0_HALFREGFOOTPRINT (Fs.HalfRegCount) |
                    A6XX_SP_PS_CNTL_0_FULLREGFOOTPRINT (Fs.FullRegCount) |
                    A6XX_SP_PS_CNTL_0_BRANCHSTACK (FsBranchStack) | A6XX_SP_PS_CNTL_0_THREADSIZE (FsThrSz) |
                    ((Fs.TotalIn != 0u) ? A6XX_SP_PS_CNTL_0_VARYING : 0u) |
                    (Fs.NeedFullQuad ? A6XX_SP_PS_CNTL_0_LODPIXMASK : 0u) | A6XX_SP_PS_CNTL_0_INOUTREGOVERLAP |
                    (Fs.NeedPixLod ? A6XX_SP_PS_CNTL_0_PIXLODENABLE : 0u) |
                    (Fs.EarlyPreamble ? A6XX_SP_PS_CNTL_0_EARLYPREAMBLE : 0u) |
                    (Fs.MergedRegs ? A6XX_SP_PS_CNTL_0_MERGEDREGS : 0u));
      Cs.EmitReg (REG_A6XX_SP_PS_INSTR_SIZE, Fs.InstrLenUnits);
      Cs.EmitReg (REG_A6XX_SP_PS_PROGRAM_COUNTER_OFFSET, 0u);
      Cs.EmitReg64 (REG_A6XX_SP_PS_BASE, FsIova);
      EmitStagePvtMem (Cs, Pool, Fs, REG_A6XX_SP_PS_PVT_MEM_PARAM, REG_A6XX_SP_PS_PVT_MEM_BASE,
                       REG_A6XX_SP_PS_PVT_MEM_SIZE, REG_A6XX_SP_PS_PVT_MEM_STACK_OFFSET);
      Cs.EmitReg (REG_A6XX_SP_PS_WAVE_CNTL, A6XX_SP_PS_WAVE_CNTL_THREADSIZE (FsThrSz) |
                                              ((Fs.TotalIn != 0u) ? A6XX_SP_PS_WAVE_CNTL_VARYINGS : 0u));

      // FS color0..3 & depth output register routing.
      Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_CNTL, A6XX_SP_PS_OUTPUT_CNTL_DEPTH_REGID (DepthOutReg) |
                                                A6XX_SP_PS_OUTPUT_CNTL_SAMPMASK_REGID (kInvalidReg) |
                                                A6XX_SP_PS_OUTPUT_CNTL_STENCILREF_REGID (kInvalidReg));
      for (uint32_t rt = 0; rt < std::max<uint32_t> (NumRts, 1u); ++rt) {
        uint8_t RtReg  = 0u;
        bool    RtHalf = false;
        for (const auto &Out : Fs.Outputs) {
          if (Out.Slot == static_cast<uint32_t> (FRAG_RESULT_DATA0 + rt)) {
            RtReg  = Out.RegId;
            RtHalf = Out.Half;
            break;
          }
        }
        Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_REG (rt),
                    A6XX_SP_PS_OUTPUT_REG_REGID (RtReg) | (RtHalf ? A6XX_SP_PS_OUTPUT_REG_HALF_PRECISION : 0u));
      }

      // FS input barycentric & sysval registers (SP_REG_PROG_ID_0..2, RB_INTERP_CNTL, GRAS_CL_INTERP_CNTL, VPC_PS_CNTL).
      uint8_t IjPerspPixel    = Fs.IjRegId[0];
      uint8_t IjPerspCentroid = Fs.IjRegId[1];
      uint8_t IjPerspSample   = Fs.IjRegId[2];
      uint8_t IjLinearPix     = Fs.IjRegId[3];
      uint8_t IjLinearCent    = Fs.IjRegId[4];
      uint8_t IjLinearSample  = Fs.IjRegId[5];

      bool UsesIjPersp         = (IjPerspPixel != kInvalidReg);
      bool UsesIjPerspCentroid = (IjPerspCentroid != kInvalidReg);
      bool UsesIjPerspSample   = (IjPerspSample != kInvalidReg);
      bool UsesIjLinear        = (IjLinearPix != kInvalidReg);
      bool UsesIjLinearCent    = (IjLinearCent != kInvalidReg);
      bool UsesIjLinearSample  = (IjLinearSample != kInvalidReg);

      bool    HasFragCoord = Fs.UsesFragCoord && (Fs.FragCoordRegId != kInvalidReg);
      uint8_t CoordMask    = HasFragCoord ? ((Fs.FragCoordCompMask != 0u) ? Fs.FragCoordCompMask : 0xFu) : 0u;
      bool    HasZwCoord   = HasFragCoord && ((CoordMask & 0xCu) != 0u);
      uint8_t XyCoordReg   = HasFragCoord ? Fs.FragCoordRegId : kInvalidReg;
      uint8_t ZwCoordReg   = HasZwCoord ? static_cast<uint8_t> (Fs.FragCoordRegId + 2u) : kInvalidReg;
      bool    UsesFace     = (Fs.FaceRegId != kInvalidReg);
      bool    UsesSampleId = (Fs.SampleIdRegId != kInvalidReg);
      bool    UsesSampMask = (Fs.SampleMaskRegId != kInvalidReg);
      bool    NeedSize     = UsesFace || (CoordMask != 0u);

      Cs.EmitReg (REG_A6XX_SP_LB_PARAM_LIMIT, A6XX_SP_LB_PARAM_LIMIT_PRIMALLOCTHRESHOLD (7u));

      Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_0, A6XX_SP_REG_PROG_ID_0_FACEREGID (Fs.FaceRegId) |
                                               A6XX_SP_REG_PROG_ID_0_SAMPLEID (Fs.SampleIdRegId) |
                                               A6XX_SP_REG_PROG_ID_0_SAMPLEMASK (Fs.SampleMaskRegId) |
                                               A6XX_SP_REG_PROG_ID_0_CENTERRHW (kInvalidReg));
      Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_1, A6XX_SP_REG_PROG_ID_1_IJ_PERSP_PIXEL (IjPerspPixel) |
                                               A6XX_SP_REG_PROG_ID_1_IJ_LINEAR_PIXEL (IjLinearPix) |
                                               A6XX_SP_REG_PROG_ID_1_IJ_PERSP_CENTROID (IjPerspCentroid) |
                                               A6XX_SP_REG_PROG_ID_1_IJ_LINEAR_CENTROID (IjLinearCent));
      Cs.EmitReg (REG_A6XX_SP_REG_PROG_ID_2, A6XX_SP_REG_PROG_ID_2_IJ_PERSP_SAMPLE (IjPerspSample) |
                                               A6XX_SP_REG_PROG_ID_2_IJ_LINEAR_SAMPLE (IjLinearSample) |
                                               A6XX_SP_REG_PROG_ID_2_XYCOORDREGID (XyCoordReg) |
                                               A6XX_SP_REG_PROG_ID_2_ZWCOORDREGID (ZwCoordReg));

      uint32_t InterpCntl = (UsesIjPersp ? A6XX_RB_INTERP_CNTL_IJ_PERSP_PIXEL : 0u) |
                            (UsesIjPerspCentroid ? A6XX_RB_INTERP_CNTL_IJ_PERSP_CENTROID : 0u) |
                            (UsesIjPerspSample ? A6XX_RB_INTERP_CNTL_IJ_PERSP_SAMPLE : 0u) |
                            ((UsesIjLinear || NeedSize) ? A6XX_RB_INTERP_CNTL_IJ_LINEAR_PIXEL : 0u) |
                            (UsesIjLinearCent ? A6XX_RB_INTERP_CNTL_IJ_LINEAR_CENTROID : 0u) |
                            (UsesIjLinearSample ? A6XX_RB_INTERP_CNTL_IJ_LINEAR_SAMPLE : 0u) |
                            (HasFragCoord ? A6XX_RB_INTERP_CNTL_COORD_MASK (CoordMask) : 0u);
      Cs.EmitReg (REG_A6XX_RB_INTERP_CNTL, InterpCntl | ((Fs.TotalIn != 0u) ? A6XX_RB_INTERP_CNTL_INTERP_EN : 0u));
      Cs.EmitReg (REG_A6XX_GRAS_CL_INTERP_CNTL, InterpCntl);
      Cs.EmitReg (REG_A6XX_RB_PS_INPUT_CNTL,
                  (HasFragCoord ? A6XX_RB_PS_INPUT_CNTL_FRAGCOORDSAMPLEMODE (FRAGCOORD_CENTER) : 0u) |
                    (UsesFace ? A6XX_RB_PS_INPUT_CNTL_FACENESS : 0u) |
                    (UsesSampleId ? A6XX_RB_PS_INPUT_CNTL_SAMPLEID : 0u) |
                    (UsesSampMask ? A6XX_RB_PS_INPUT_CNTL_SAMPLEMASK : 0u));
      Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_CNTL, (FsWritesZ ? A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_Z : 0u));
      Cs.EmitReg (REG_A6XX_VPC_PS_CNTL,
                  A6XX_VPC_PS_CNTL_NUMNONPOSVAR (Fs.TotalIn) | A6XX_VPC_PS_CNTL_PRIMIDLOC (0xFFu) |
                    ((Fs.TotalIn != 0u) ? A6XX_VPC_PS_CNTL_VARYING : 0u) | A6XX_VPC_PS_CNTL_VIEWIDLOC (0xFFu));
      Cs.EmitReg (REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL,
                  A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT (0u) |
                    (UsesIjPersp ? 0u : A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE));

      // Varying interpolation modes (A6xx a6xx.xml: INTERP_SMOOTH=0, INTERP_FLAT=1, INTERP_ZERO=2, INTERP_ONE=3).
      uint32_t InterpModes[8] = {};
      for (const auto &In : Fs.Inputs) {
        if (!In.SysVal && In.Bary) {
          auto     It       = FsSlotInfo.find (In.Slot);
          bool     Exported = (It != FsSlotInfo.end ()) && It->second.Exported;
          uint32_t Mode     = static_cast<uint32_t> (INTERP_SMOOTH);
          if (!Exported) {
            Mode = static_cast<uint32_t> (INTERP_ZERO);
          } else if (In.Flat) {
            Mode = static_cast<uint32_t> (INTERP_FLAT);
          }
          if (Mode != static_cast<uint32_t> (INTERP_SMOOTH)) {
            uint32_t Loc = static_cast<uint32_t> (In.InLoc);
            for (uint32_t c = 0; c < 4u; ++c) {
              if ((In.CompMask & (1u << c)) != 0u) {
                if (Loc < 128u) {
                  InterpModes[Loc / 16u] |= (Mode << ((Loc % 16u) * 2u));
                }
                ++Loc;
              }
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

      // Preload FS shader, UBO0 constants, constant data UBO, immediates, and FS textures/samplers.
      EmitLoadState6Indirect (Cs, CP_LOAD_STATE6_FRAG, ST6_SHADER, SB6_FS_SHADER, 0u,
                              std::min (Fs.InstrLenUnits, kA6xxInstrCacheUnits), FsIova);
      if (!UploadStageUbo0AndConsts (Cs, Pool, Fs, FsIova, Draw.FsBuffers, CP_LOAD_STATE6_FRAG, SB6_FS_SHADER,
                                     OutError)) {
        return false;
      }
      if (!UploadStageTexturesAndSamplers (Cs, Pool, Fs, *FsTexPtr, Draw.FsSamplers, CP_LOAD_STATE6_FRAG, SB6_FS_TEX,
                                           REG_A6XX_SP_PS_TEXMEMOBJ_BASE, REG_A6XX_SP_PS_SAMPLER_BASE, OutError)) {
        return false;
      }
    } else {
      // Depth/stencil-only draw without a fragment shader.
      Cs.EmitReg (REG_A6XX_RB_PS_MRT_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_MRT_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_MASK, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_MASK, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_CONST_CONFIG, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_CONFIG, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_CNTL_0, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_INSTR_SIZE, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_WAVE_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_SP_PS_OUTPUT_CNTL, A6XX_SP_PS_OUTPUT_CNTL_DEPTH_REGID (kInvalidReg) |
                                                A6XX_SP_PS_OUTPUT_CNTL_SAMPMASK_REGID (kInvalidReg) |
                                                A6XX_SP_PS_OUTPUT_CNTL_STENCILREF_REGID (kInvalidReg));
      Cs.EmitReg (REG_A6XX_RB_INTERP_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_GRAS_CL_INTERP_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_RB_PS_INPUT_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_RB_PS_OUTPUT_CNTL, 0u);
      Cs.EmitReg (REG_A6XX_VPC_PS_CNTL, A6XX_VPC_PS_CNTL_NUMNONPOSVAR (0u) | A6XX_VPC_PS_CNTL_PRIMIDLOC (0xFFu) |
                                          A6XX_VPC_PS_CNTL_VIEWIDLOC (0xFFu));
      Cs.EmitReg (REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL,
                  A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT (0u) | A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE);
      Cs.Pkt4 (REG_A6XX_VPC_VARYING_INTERP_MODE (0u), 8u);
      for (uint32_t i = 0; i < 8u; ++i) {
        Cs.Emit (0u);
      }
      Cs.Pkt4 (REG_A6XX_VPC_VARYING_REPLACE_MODE (0u), 8u);
      for (uint32_t i = 0; i < 8u; ++i) {
        Cs.Emit (0u);
      }
    }

    // ---- Emit CP_DRAW_INDX_OFFSET (non-indexed or DMA indexed) ----
    Cs.EmitReg (REG_A6XX_VFD_INDEX_OFFSET, Draw.FirstVertex);
    Cs.EmitReg (REG_A6XX_VFD_INSTANCE_START_OFFSET, Draw.BaseInstance);
    enum pc_di_primtype Prim = ToA6xxPrimType (Draw.PrimitiveType);
    if (Draw.Indexed && (Draw.IndexGpuIova != 0ULL) && (Draw.IndexCount > 0u)) {
      // Metal always enables primitive restart (0xFFFF for UInt16, 0xFFFFFFFF for UInt32) on indexed draws.
      Cs.EmitReg (REG_A6XX_PC_CNTL, A6XX_PC_CNTL_PRIMITIVE_RESTART);
      Cs.EmitReg (REG_A6XX_PC_RESTART_INDEX, Draw.IndexTypeU32 ? 0xFFFFFFFFu : 0xFFFFu);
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
      Cs.EmitReg (REG_A6XX_PC_CNTL, 0u);
      Cs.Pkt7 (CP_DRAW_INDX_OFFSET, 3u);
      Cs.Emit (CP_DRAW_INDX_OFFSET_0_PRIM_TYPE (Prim) | CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT (DI_SRC_SEL_AUTO_INDEX) |
               CP_DRAW_INDX_OFFSET_0_VIS_CULL (IGNORE_VISIBILITY));
      Cs.Emit (Draw.InstanceCount);
      Cs.Emit (Draw.VertexCount);
    }
  }

  // 5. End-of-pass CCU color/depth flush & UCHE flush to DRAM so CPU readback sees rendered pixels immediately.
  Cs.EmitWaitForIdle ();
  if (Pass.ScratchTsIova != 0ULL) {
    if (!Rts.empty ()) {
      Cs.EmitEventWriteTs (PC_CCU_FLUSH_COLOR_TS, Pass.ScratchTsIova, 2u);
      Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    }
    if (HasDepth || HasStencil) {
      Cs.EmitEventWriteTs (PC_CCU_FLUSH_DEPTH_TS, Pass.ScratchTsIova + 8ULL, 2u);
      Cs.EmitEventWrite (PC_CCU_INVALIDATE_DEPTH);
    }
    Cs.EmitEventWriteTs (CACHE_FLUSH_TS, Pass.ScratchTsIova + 16ULL, 3u);
  } else {
    Cs.EmitEventWrite (PC_CCU_INVALIDATE_COLOR);
    if (HasDepth || HasStencil) {
      Cs.EmitEventWrite (PC_CCU_INVALIDATE_DEPTH);
    }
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

  uint32_t SrcSamples = std::max<uint32_t> (Desc.SrcSampleCount, 1u);
  uint32_t DstSamples = std::max<uint32_t> (Desc.DstSampleCount, 1u);
  uint32_t SrcPitch   = (Desc.SrcBytesPerRow != 0u)
                          ? Desc.SrcBytesPerRow
                          : ((Desc.SrcWidth * BytesPerPixel (Desc.SrcFormat) * SrcSamples + 63u) & ~63u);
  uint32_t DstPitch   = (Desc.DstBytesPerRow != 0u)
                          ? Desc.DstBytesPerRow
                          : ((Desc.DstWidth * BytesPerPixel (Desc.DstFormat) * DstSamples + 63u) & ~63u);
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

  // Match SYSMEM CCU configuration across 2D copies and 3D render passes.
  Cs.EmitWaitForIdle ();
  Cs.EmitReg (REG_A6XX_RB_CCU_CNTL, A6XX_RB_CCU_CNTL_COLOR_CACHE_SIZE (CCU_CACHE_SIZE_FULL) |
                                      A6XX_RB_CCU_CNTL_DEPTH_CACHE_SIZE (CCU_CACHE_SIZE_FULL) |
                                      A6XX_RB_CCU_CNTL_DEPTH_OFFSET (0u) |
                                      A6XX_RB_CCU_CNTL_COLOR_OFFSET (kA6xxSysmemColorOff));

  enum a6xx_format  DstFmt    = ToA6xxFormat (Desc.DstFormat);
  enum a6xx_format  SrcFmt    = ToA6xxFormat (Desc.SrcFormat);
  bool              DstIsSrgb = IsSrgbFormat (Desc.DstFormat);
  enum a6xx_2d_ifmt DstIfmt   = ToA6xx2dIfmt (DstFmt, DstIsSrgb);
  enum a6xx_format  SpDstFmt  = (DstFmt == FMT6_10_10_10_2_UNORM_DEST) ? FMT6_16_16_16_16_FLOAT : DstFmt;
  uint32_t          BltCntl =
    A6XX_RB_A2D_BLT_CNTL_COLOR_FORMAT (DstFmt) | A6XX_RB_A2D_BLT_CNTL_MASK (0xFu) | A6XX_RB_A2D_BLT_CNTL_IFMT (DstIfmt);
  Cs.Pkt4 (REG_A6XX_RB_A2D_BLT_CNTL, 2u);
  Cs.Emit (BltCntl);
  Cs.Emit (0u); // REG_A6XX_RB_A2D_PIXEL_CNTL (no blending)
  Cs.EmitReg (REG_A6XX_GRAS_A2D_BLT_CNTL, BltCntl);
  Cs.EmitReg (REG_A6XX_SP_A2D_OUTPUT_INFO,
              (IsA2dHalfFloatSrc (Desc.SrcFormat) ? A6XX_SP_A2D_OUTPUT_INFO_HALF_PRECISION : 0u) |
                A6XX_SP_A2D_OUTPUT_INFO_IFMT_TYPE (ToA6xxOutputIfmtType (Desc.DstFormat)) |
                A6XX_SP_A2D_OUTPUT_INFO_COLOR_FORMAT (SpDstFmt) | (DstIsSrgb ? A6XX_SP_A2D_OUTPUT_INFO_SRGB : 0u) |
                A6XX_SP_A2D_OUTPUT_INFO_MASK (0xFu));

  enum a3xx_msaa_samples SrcMsaa   = ToA6xxMsaaSamples (SrcSamples);
  enum a3xx_msaa_samples DstMsaa   = ToA6xxMsaaSamples (DstSamples);
  bool                   DoResolve = (SrcMsaa != MSAA_ONE) && (DstMsaa == MSAA_ONE);
  bool                   SrcIsSrgb = IsSrgbFormat (Desc.SrcFormat);
  Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_INFO,
              A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT (DstFmt) |
                A6XX_RB_A2D_DEST_BUFFER_INFO_TILE_MODE (TILE6_LINEAR) |
                A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP (ToA6xxSwap (Desc.DstFormat)) |
                A6XX_RB_A2D_DEST_BUFFER_INFO_SAMPLES (DstMsaa) | (DstIsSrgb ? A6XX_RB_A2D_DEST_BUFFER_INFO_SRGB : 0u));
  Cs.EmitReg64 (REG_A6XX_RB_A2D_DEST_BUFFER_BASE, Desc.DstGpuIova);
  Cs.EmitReg (REG_A6XX_RB_A2D_DEST_BUFFER_PITCH, A6XX_RB_A2D_DEST_BUFFER_PITCH (DstPitch));

  Cs.EmitReg (REG_A6XX_TPL1_A2D_SRC_TEXTURE_INFO,
              A6XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_FORMAT (SrcFmt) |
                A6XX_TPL1_A2D_SRC_TEXTURE_INFO_TILE_MODE (TILE6_LINEAR) |
                A6XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_SWAP (ToA6xxSwap (Desc.SrcFormat)) |
                A6XX_TPL1_A2D_SRC_TEXTURE_INFO_SAMPLES (SrcMsaa) |
                (DoResolve ? A6XX_TPL1_A2D_SRC_TEXTURE_INFO_SAMPLES_AVERAGE : 0u) |
                (SrcIsSrgb ? A6XX_TPL1_A2D_SRC_TEXTURE_INFO_SRGB : 0u));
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
  Cs.Emit (A6XX_GRAS_A2D_SRC_XMAX (static_cast<int32_t> (Desc.SrcX + Desc.CopyWidth - 1u)));
  Cs.Emit (A6XX_GRAS_A2D_SRC_YMIN (static_cast<int32_t> (Desc.SrcY)));
  Cs.Emit (A6XX_GRAS_A2D_SRC_YMAX (static_cast<int32_t> (Desc.SrcY + Desc.CopyHeight - 1u)));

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
