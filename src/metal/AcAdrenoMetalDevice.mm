/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

#include <mach/mach_time.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace AcAdreno {

namespace {

uint16_t
FloatToHalfBits (float F)
{
  uint32_t Bits = 0;
  std::memcpy (&Bits, &F, sizeof (Bits));
  uint32_t Sign = (Bits >> 16) & 0x8000u;
  int32_t  Exp  = static_cast<int32_t> ((Bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t Mant = Bits & 0x007FFFFFu;
  if (Exp <= 0) {
    return static_cast<uint16_t> (Sign);
  }
  if (Exp >= 31) {
    return static_cast<uint16_t> (Sign | 0x7C00u);
  }
  return static_cast<uint16_t> (Sign | (static_cast<uint32_t> (Exp) << 10) | (Mant >> 13));
}

AcSamplerAddressMode
ToAcAddressMode (MTLSamplerAddressMode Mode)
{
  switch (Mode) {
    case MTLSamplerAddressModeRepeat:
      return AcSamplerAddressMode::Repeat;
    case MTLSamplerAddressModeMirrorRepeat:
      return AcSamplerAddressMode::MirroredRepeat;
    case MTLSamplerAddressModeClampToZero:
      return AcSamplerAddressMode::ClampToZero;
    case MTLSamplerAddressModeClampToBorderColor:
      return AcSamplerAddressMode::ClampToBorder;
    case MTLSamplerAddressModeClampToEdge:
    default:
      return AcSamplerAddressMode::ClampToEdge;
  }
}

uint64_t
Fnv1aHash (const void *Data, size_t Len, uint64_t Seed = 14695981039346656037ULL)
{
  const auto *P = static_cast<const uint8_t *> (Data);
  uint64_t    H = Seed;
  for (size_t i = 0; i < Len; ++i) {
    H ^= static_cast<uint64_t> (P[i]);
    H *= 1099511628211ULL;
  }
  return H;
}

constexpr size_t kCommandPoolBytes = 4u * 1024u * 1024u; // 4 MiB per active command pool chunk
constexpr size_t kIsaSlabBytes     = 256u * 1024u;       // 256 KiB persistent GPU shader ISA slab

} // namespace

AcPixelFormat
AcPixelFormatFromMtl (MTLPixelFormat Fmt)
{
  switch (Fmt) {
    case MTLPixelFormatBGRA8Unorm:
      return AcPixelFormat::BGRA8Unorm;
    case MTLPixelFormatBGRA8Unorm_sRGB:
      return AcPixelFormat::BGRA8UnormSrgb;
    case MTLPixelFormatRGBA8Unorm:
      return AcPixelFormat::RGBA8Unorm;
    case MTLPixelFormatRGBA8Unorm_sRGB:
      return AcPixelFormat::RGBA8UnormSrgb;
    case MTLPixelFormatRGBA8Snorm:
      return AcPixelFormat::RGBA8Snorm;
    case MTLPixelFormatRGBA8Uint:
      return AcPixelFormat::RGBA8Uint;
    case MTLPixelFormatRGBA8Sint:
      return AcPixelFormat::RGBA8Sint;
    case MTLPixelFormatRGBA16Float:
      return AcPixelFormat::RGBA16Float;
    case MTLPixelFormatRGBA16Unorm:
      return AcPixelFormat::RGBA16Unorm;
    case MTLPixelFormatRGBA16Snorm:
      return AcPixelFormat::RGBA16Snorm;
    case MTLPixelFormatRGBA16Uint:
      return AcPixelFormat::RGBA16Uint;
    case MTLPixelFormatRGBA16Sint:
      return AcPixelFormat::RGBA16Sint;
    case MTLPixelFormatR8Unorm:
      return AcPixelFormat::R8Unorm;
    case MTLPixelFormatR8Unorm_sRGB:
      return AcPixelFormat::R8UnormSrgb;
    case MTLPixelFormatR8Snorm:
      return AcPixelFormat::R8Snorm;
    case MTLPixelFormatR8Uint:
      return AcPixelFormat::R8Uint;
    case MTLPixelFormatR8Sint:
      return AcPixelFormat::R8Sint;
    case MTLPixelFormatA8Unorm:
      return AcPixelFormat::A8Unorm;
    case MTLPixelFormatRG8Unorm:
      return AcPixelFormat::RG8Unorm;
    case MTLPixelFormatRG8Unorm_sRGB:
      return AcPixelFormat::RG8UnormSrgb;
    case MTLPixelFormatRG8Snorm:
      return AcPixelFormat::RG8Snorm;
    case MTLPixelFormatRG8Uint:
      return AcPixelFormat::RG8Uint;
    case MTLPixelFormatRG8Sint:
      return AcPixelFormat::RG8Sint;
    case MTLPixelFormatR16Float:
      return AcPixelFormat::R16Float;
    case MTLPixelFormatR16Unorm:
      return AcPixelFormat::R16Unorm;
    case MTLPixelFormatR16Snorm:
      return AcPixelFormat::R16Snorm;
    case MTLPixelFormatR16Uint:
      return AcPixelFormat::R16Uint;
    case MTLPixelFormatR16Sint:
      return AcPixelFormat::R16Sint;
    case MTLPixelFormatRG16Float:
      return AcPixelFormat::RG16Float;
    case MTLPixelFormatRG16Unorm:
      return AcPixelFormat::RG16Unorm;
    case MTLPixelFormatRG16Snorm:
      return AcPixelFormat::RG16Snorm;
    case MTLPixelFormatRG16Uint:
      return AcPixelFormat::RG16Uint;
    case MTLPixelFormatRG16Sint:
      return AcPixelFormat::RG16Sint;
    case MTLPixelFormatR32Float:
      return AcPixelFormat::R32Float;
    case MTLPixelFormatR32Uint:
      return AcPixelFormat::R32Uint;
    case MTLPixelFormatR32Sint:
      return AcPixelFormat::R32Sint;
    case MTLPixelFormatRG32Float:
      return AcPixelFormat::RG32Float;
    case MTLPixelFormatRG32Uint:
      return AcPixelFormat::RG32Uint;
    case MTLPixelFormatRG32Sint:
      return AcPixelFormat::RG32Sint;
    case MTLPixelFormatRGBA32Float:
      return AcPixelFormat::RGBA32Float;
    case MTLPixelFormatRGBA32Uint:
      return AcPixelFormat::RGBA32Uint;
    case MTLPixelFormatRGBA32Sint:
      return AcPixelFormat::RGBA32Sint;
    case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatBGR10_XR:
    case MTLPixelFormatBGR10_XR_sRGB:
      return AcPixelFormat::BGR10A2Unorm;
    case MTLPixelFormatRGB10A2Unorm:
      return AcPixelFormat::RGB10A2Unorm;
    case MTLPixelFormatRGB10A2Uint:
      return AcPixelFormat::RGB10A2Uint;
    case MTLPixelFormatRG11B10Float:
      return AcPixelFormat::RG11B10Float;
    case MTLPixelFormatRGB9E5Float:
      return AcPixelFormat::RGB9E5Float;
    case MTLPixelFormatB5G6R5Unorm:
      return AcPixelFormat::B5G6R5Unorm;
    case MTLPixelFormatBGR5A1Unorm:
      return AcPixelFormat::BGR5A1Unorm;
    case MTLPixelFormatABGR4Unorm:
      return AcPixelFormat::ABGR4Unorm;
    case MTLPixelFormatA1BGR5Unorm:
      return AcPixelFormat::A1BGR5Unorm;
    case MTLPixelFormatDepth32Float:
    case MTLPixelFormatDepth32Float_Stencil8:
      return AcPixelFormat::Depth32Float;
    case MTLPixelFormatDepth24Unorm_Stencil8:
      return AcPixelFormat::Depth24UnormStencil;
    case MTLPixelFormatStencil8:
      return AcPixelFormat::Stencil8;
    default:
      return AcPixelFormat::BGRA8Unorm;
  }
}

bool
AcPixelFormatIsSupported (MTLPixelFormat Fmt)
{
  switch (Fmt) {
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatRGBA8Snorm:
    case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatRGBA16Unorm:
    case MTLPixelFormatRGBA16Snorm:
    case MTLPixelFormatRGBA16Uint:
    case MTLPixelFormatRGBA16Sint:
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatR8Unorm_sRGB:
    case MTLPixelFormatR8Snorm:
    case MTLPixelFormatR8Uint:
    case MTLPixelFormatR8Sint:
    case MTLPixelFormatA8Unorm:
    case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatRG8Unorm_sRGB:
    case MTLPixelFormatRG8Snorm:
    case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRG8Sint:
    case MTLPixelFormatR16Float:
    case MTLPixelFormatR16Unorm:
    case MTLPixelFormatR16Snorm:
    case MTLPixelFormatR16Uint:
    case MTLPixelFormatR16Sint:
    case MTLPixelFormatRG16Float:
    case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRG16Snorm:
    case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRG16Sint:
    case MTLPixelFormatR32Float:
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatR32Sint:
    case MTLPixelFormatRG32Float:
    case MTLPixelFormatRG32Uint:
    case MTLPixelFormatRG32Sint:
    case MTLPixelFormatRGBA32Float:
    case MTLPixelFormatRGBA32Uint:
    case MTLPixelFormatRGBA32Sint:
    case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatRGB10A2Uint:
    case MTLPixelFormatRG11B10Float:
    case MTLPixelFormatRGB9E5Float:
    case MTLPixelFormatB5G6R5Unorm:
    case MTLPixelFormatBGR5A1Unorm:
    case MTLPixelFormatABGR4Unorm:
    case MTLPixelFormatA1BGR5Unorm:
    case MTLPixelFormatBGR10_XR:
    case MTLPixelFormatBGR10_XR_sRGB:
    case MTLPixelFormatDepth32Float:
    case MTLPixelFormatDepth24Unorm_Stencil8:
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatStencil8:
      return true;
    default:
      return false;
  }
}

AcTextureType
AcTextureTypeFromMtl (MTLTextureType Type)
{
  switch (Type) {
    case MTLTextureType1D:
    case MTLTextureType1DArray:
      return AcTextureType::Tex1D;
    case MTLTextureType2DArray:
    case MTLTextureType2DMultisampleArray:
      return AcTextureType::Tex2DArray;
    case MTLTextureType3D:
      return AcTextureType::Tex3D;
    case MTLTextureTypeCube:
    case MTLTextureTypeCubeArray:
      return AcTextureType::TexCube;
    case MTLTextureType2D:
    default:
      return AcTextureType::Tex2D;
  }
}

AcCompareFunc
AcCompareFuncFromMtl (MTLCompareFunction Fn)
{
  switch (Fn) {
    case MTLCompareFunctionNever:
      return AcCompareFunc::Never;
    case MTLCompareFunctionLess:
      return AcCompareFunc::Less;
    case MTLCompareFunctionEqual:
      return AcCompareFunc::Equal;
    case MTLCompareFunctionLessEqual:
      return AcCompareFunc::LessEqual;
    case MTLCompareFunctionGreater:
      return AcCompareFunc::Greater;
    case MTLCompareFunctionNotEqual:
      return AcCompareFunc::NotEqual;
    case MTLCompareFunctionGreaterEqual:
      return AcCompareFunc::GreaterEqual;
    case MTLCompareFunctionAlways:
    default:
      return AcCompareFunc::Always;
  }
}

AcStencilOp
AcStencilOpFromMtl (MTLStencilOperation Op)
{
  switch (Op) {
    case MTLStencilOperationZero:
      return AcStencilOp::Zero;
    case MTLStencilOperationReplace:
      return AcStencilOp::Replace;
    case MTLStencilOperationIncrementClamp:
      return AcStencilOp::IncrClamp;
    case MTLStencilOperationDecrementClamp:
      return AcStencilOp::DecrClamp;
    case MTLStencilOperationInvert:
      return AcStencilOp::Invert;
    case MTLStencilOperationIncrementWrap:
      return AcStencilOp::IncrWrap;
    case MTLStencilOperationDecrementWrap:
      return AcStencilOp::DecrWrap;
    case MTLStencilOperationKeep:
    default:
      return AcStencilOp::Keep;
  }
}

AcBlendFactor
AcBlendFactorFromMtl (MTLBlendFactor Factor)
{
  switch (Factor) {
    case MTLBlendFactorZero:
      return AcBlendFactor::Zero;
    case MTLBlendFactorOne:
      return AcBlendFactor::One;
    case MTLBlendFactorSourceColor:
      return AcBlendFactor::SrcColor;
    case MTLBlendFactorOneMinusSourceColor:
      return AcBlendFactor::OneMinusSrcColor;
    case MTLBlendFactorSourceAlpha:
      return AcBlendFactor::SrcAlpha;
    case MTLBlendFactorOneMinusSourceAlpha:
      return AcBlendFactor::OneMinusSrcAlpha;
    case MTLBlendFactorDestinationColor:
      return AcBlendFactor::DstColor;
    case MTLBlendFactorOneMinusDestinationColor:
      return AcBlendFactor::OneMinusDstColor;
    case MTLBlendFactorDestinationAlpha:
      return AcBlendFactor::DstAlpha;
    case MTLBlendFactorOneMinusDestinationAlpha:
      return AcBlendFactor::OneMinusDstAlpha;
    case MTLBlendFactorSourceAlphaSaturated:
      return AcBlendFactor::SrcAlphaSaturated;
    case MTLBlendFactorBlendColor:
      return AcBlendFactor::BlendColor;
    case MTLBlendFactorOneMinusBlendColor:
      return AcBlendFactor::OneMinusBlendColor;
    case MTLBlendFactorBlendAlpha:
      return AcBlendFactor::BlendAlpha;
    case MTLBlendFactorOneMinusBlendAlpha:
      return AcBlendFactor::OneMinusBlendAlpha;
    case MTLBlendFactorSource1Color:
      return AcBlendFactor::Src1Color;
    case MTLBlendFactorOneMinusSource1Color:
      return AcBlendFactor::OneMinusSrc1Color;
    case MTLBlendFactorSource1Alpha:
      return AcBlendFactor::Src1Alpha;
    case MTLBlendFactorOneMinusSource1Alpha:
      return AcBlendFactor::OneMinusSrc1Alpha;
    default:
      return AcBlendFactor::One;
  }
}

AcBlendOp
AcBlendOpFromMtl (MTLBlendOperation Op)
{
  switch (Op) {
    case MTLBlendOperationSubtract:
      return AcBlendOp::Subtract;
    case MTLBlendOperationReverseSubtract:
      return AcBlendOp::ReverseSubtract;
    case MTLBlendOperationMin:
      return AcBlendOp::Min;
    case MTLBlendOperationMax:
      return AcBlendOp::Max;
    case MTLBlendOperationAdd:
    default:
      return AcBlendOp::Add;
  }
}

AcVertexFormat
AcVertexFormatFromMtl (MTLVertexFormat Fmt)
{
  switch (Fmt) {
    case MTLVertexFormatFloat:
      return AcVertexFormat::Float;
    case MTLVertexFormatFloat2:
      return AcVertexFormat::Float2;
    case MTLVertexFormatFloat3:
      return AcVertexFormat::Float3;
    case MTLVertexFormatFloat4:
      return AcVertexFormat::Float4;
    case MTLVertexFormatHalf:
      return AcVertexFormat::Half;
    case MTLVertexFormatHalf2:
      return AcVertexFormat::Half2;
    case MTLVertexFormatHalf3:
      return AcVertexFormat::Half3;
    case MTLVertexFormatHalf4:
      return AcVertexFormat::Half4;
    case MTLVertexFormatUChar:
      return AcVertexFormat::UChar;
    case MTLVertexFormatUChar2:
      return AcVertexFormat::UChar2;
    case MTLVertexFormatUChar3:
      return AcVertexFormat::UChar3;
    case MTLVertexFormatUChar4:
      return AcVertexFormat::UChar4;
    case MTLVertexFormatUCharNormalized:
      return AcVertexFormat::UCharNormalized;
    case MTLVertexFormatUChar2Normalized:
      return AcVertexFormat::UChar2Normalized;
    case MTLVertexFormatUChar3Normalized:
      return AcVertexFormat::UChar3Normalized;
    case MTLVertexFormatUChar4Normalized:
      return AcVertexFormat::UChar4Normalized;
    case MTLVertexFormatChar:
      return AcVertexFormat::Char;
    case MTLVertexFormatChar2:
      return AcVertexFormat::Char2;
    case MTLVertexFormatChar3:
      return AcVertexFormat::Char3;
    case MTLVertexFormatChar4:
      return AcVertexFormat::Char4;
    case MTLVertexFormatCharNormalized:
      return AcVertexFormat::CharNormalized;
    case MTLVertexFormatChar2Normalized:
      return AcVertexFormat::Char2Normalized;
    case MTLVertexFormatChar3Normalized:
      return AcVertexFormat::Char3Normalized;
    case MTLVertexFormatChar4Normalized:
      return AcVertexFormat::Char4Normalized;
    case MTLVertexFormatUShort:
      return AcVertexFormat::UShort;
    case MTLVertexFormatUShort2:
      return AcVertexFormat::UShort2;
    case MTLVertexFormatUShort3:
      return AcVertexFormat::UShort3;
    case MTLVertexFormatUShort4:
      return AcVertexFormat::UShort4;
    case MTLVertexFormatUShortNormalized:
      return AcVertexFormat::UShortNormalized;
    case MTLVertexFormatUShort2Normalized:
      return AcVertexFormat::UShort2Normalized;
    case MTLVertexFormatUShort3Normalized:
      return AcVertexFormat::UShort3Normalized;
    case MTLVertexFormatUShort4Normalized:
      return AcVertexFormat::UShort4Normalized;
    case MTLVertexFormatShort:
      return AcVertexFormat::Short;
    case MTLVertexFormatShort2:
      return AcVertexFormat::Short2;
    case MTLVertexFormatShort3:
      return AcVertexFormat::Short3;
    case MTLVertexFormatShort4:
      return AcVertexFormat::Short4;
    case MTLVertexFormatShortNormalized:
      return AcVertexFormat::ShortNormalized;
    case MTLVertexFormatShort2Normalized:
      return AcVertexFormat::Short2Normalized;
    case MTLVertexFormatShort3Normalized:
      return AcVertexFormat::Short3Normalized;
    case MTLVertexFormatShort4Normalized:
      return AcVertexFormat::Short4Normalized;
    case MTLVertexFormatInt:
      return AcVertexFormat::Int;
    case MTLVertexFormatInt2:
      return AcVertexFormat::Int2;
    case MTLVertexFormatInt3:
      return AcVertexFormat::Int3;
    case MTLVertexFormatInt4:
      return AcVertexFormat::Int4;
    case MTLVertexFormatUInt:
      return AcVertexFormat::UInt;
    case MTLVertexFormatUInt2:
      return AcVertexFormat::UInt2;
    case MTLVertexFormatUInt3:
      return AcVertexFormat::UInt3;
    case MTLVertexFormatUInt4:
      return AcVertexFormat::UInt4;
    default:
      return AcVertexFormat::Invalid;
  }
}

AcAirSamplerDesc
AcSamplerDescFromMtl (MTLSamplerDescriptor *Desc)
{
  AcAirSamplerDesc Out;
  if (Desc == nil) {
    return Out;
  }
  Out.SAddress  = ToAcAddressMode (Desc.sAddressMode);
  Out.TAddress  = ToAcAddressMode (Desc.tAddressMode);
  Out.RAddress  = ToAcAddressMode (Desc.rAddressMode);
  Out.MagFilter = (Desc.magFilter == MTLSamplerMinMagFilterLinear) ? AcSamplerFilter::Linear : AcSamplerFilter::Nearest;
  Out.MinFilter = (Desc.minFilter == MTLSamplerMinMagFilterLinear) ? AcSamplerFilter::Linear : AcSamplerFilter::Nearest;
  Out.MipFilter =
    (Desc.mipFilter == MTLSamplerMipFilterLinear)
      ? AcSamplerMipFilter::Linear
      : ((Desc.mipFilter == MTLSamplerMipFilterNearest) ? AcSamplerMipFilter::Nearest : AcSamplerMipFilter::None);
  Out.MaxAnisotropy    = static_cast<uint8_t> (std::min<NSUInteger> (Desc.maxAnisotropy, 16u));
  Out.NormalizedCoords = Desc.normalizedCoordinates ? true : false;
  Out.CompareFunc      = static_cast<uint8_t> (Desc.compareFunction);
  Out.BorderColor      = static_cast<uint8_t> (Desc.borderColor);
  Out.LodMinHalf       = FloatToHalfBits (Desc.lodMinClamp);
  Out.LodMaxHalf       = FloatToHalfBits (Desc.lodMaxClamp);
  return Out;
}

NSError *
AcMakeMetalError (NSInteger Code, const std::string &Message)
{
  NSString *Desc = [NSString stringWithUTF8String:Message.c_str ()];
  if (Desc == nil) {
    Desc = @"AcAdrenoMetal error";
  }
  return [NSError errorWithDomain:@"AcAdrenoMetalErrorDomain" code:Code userInfo:@{NSLocalizedDescriptionKey : Desc}];
}

namespace {

const char *
LookupProtocolMethodTypes (Protocol *Proto, SEL Sel, std::unordered_set<const void *> &Visited)
{
  if ((Proto == nil) || !Visited.insert ((__bridge const void *)Proto).second) {
    return nullptr;
  }
  for (int Req = 1; Req >= 0; --Req) {
    struct objc_method_description Desc = protocol_getMethodDescription (Proto, Sel, Req != 0, YES);
    if ((Desc.name != nullptr) && (Desc.types != nullptr)) {
      return Desc.types;
    }
  }
  unsigned int                   Count  = 0;
  Protocol *__unsafe_unretained *Nested = protocol_copyProtocolList (Proto, &Count);
  const char                    *Found  = nullptr;
  for (unsigned int i = 0; (i < Count) && (Found == nullptr); ++i) {
    Found = LookupProtocolMethodTypes (Nested[i], Sel, Visited);
  }
  free (Nested);
  return Found;
}

std::mutex                      gUnhandledLogMutex;
std::unordered_set<std::string> gUnhandledSelectors;

} // namespace

NSMethodSignature *
AcFallbackMethodSignature (Class Cls, SEL Sel)
{
  if (Sel == nullptr) {
    return nil;
  }

  std::unordered_set<const void *> Visited;
  for (Class Cur = Cls; Cur != Nil; Cur = class_getSuperclass (Cur)) {
    unsigned int                   Count  = 0;
    Protocol *__unsafe_unretained *Protos = class_copyProtocolList (Cur, &Count);
    const char                    *Types  = nullptr;
    for (unsigned int i = 0; (i < Count) && (Types == nullptr); ++i) {
      Types = LookupProtocolMethodTypes (Protos[i], Sel, Visited);
    }
    free (Protos);
    if (Types != nullptr) {
      NSMethodSignature *Sig = [NSMethodSignature signatureWithObjCTypes:Types];
      if (Sig != nil) {
        return Sig;
      }
    }
  }

  const char *SelName = sel_getName (Sel);
  std::string SigStr  = "q@:";
  if (SelName != nullptr) {
    for (const char *P = SelName; *P != '\0'; ++P) {
      if (*P == ':') {
        SigStr.push_back ('q');
      }
    }
  }
  return [NSMethodSignature signatureWithObjCTypes:SigStr.c_str ()];
}

void
AcHandleUnhandledInvocation (id DeviceObj, id Target, NSInvocation *Inv)
{
  if (Inv == nil) {
    return;
  }

  const char *ClsName = (Target != nil) ? object_getClassName (Target) : "nil";
  const char *SelName = (Inv.selector != nullptr) ? sel_getName (Inv.selector) : "null";
  std::string Key     = std::string (ClsName) + " " + SelName;

  bool ShouldLog = false;
  {
    std::lock_guard<std::mutex> Lock (gUnhandledLogMutex);
    ShouldLog = gUnhandledSelectors.insert (Key).second;
  }
  if (ShouldLog) {
    std::string Msg = "UNHANDLED -[" + Key + "]";
    if (Msg.size () > 200u) {
      Msg.resize (200u);
    }
    if ([DeviceObj isKindOfClass:[AcAdrenoMetalDevice class]]) {
      [static_cast<AcAdrenoMetalDevice *> (DeviceObj) logMessage:Msg.c_str ()];
    }
    NSLog (@"AcAdrenoMetal: %s", Msg.c_str ());
  }

  NSUInteger RetLen = Inv.methodSignature.methodReturnLength;
  if (RetLen > 0u) {
    std::vector<uint8_t> Zero (RetLen, 0u);
    [Inv setReturnValue:Zero.data ()];
  }
}

} // namespace AcAdreno

@implementation AcAdrenoMetalDevice {
  io_service_t                                                              _acceleratorPort;
  uint64_t                                                                  _registryID;
  id                                                                        _acceleratorService;
  __unsafe_unretained id                                                    _deviceWrapper;
  MTLTargetDeviceArchitecture                                              *_targetArch;
  AcAdreno::AcAdrenoKmd                                                     _kmd;
  AcAdrenoDeviceInfo                                                        _deviceInfo;
  std::unique_ptr<AcAdreno::AcIr3Compiler>                                  _ir3Compiler;
  std::mutex                                                                _kmdMutex;
  std::mutex                                                                _compilerMutex;
  std::mutex                                                                _poolMutex;
  std::mutex                                                                _gapMutex;
  std::unordered_set<std::string>                                           _loggedGaps;
  std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>                _freePools;
  std::unordered_map<uint64_t, std::shared_ptr<AcAdreno::AcCompiledShader>> _shaderCache;
  std::shared_ptr<AcAdreno::AcCompiledShader>                               _emptyFragmentShader;
  AcAdreno::AcGpuBuffer                                                     _pvtMemBuf[2]; // 0=per-fiber, 1=per-wave
  uint32_t                                                                  _pvtMemPerFiber[2];
  uint32_t                                                                  _pvtMemPerSp[2];
  std::vector<AcAdreno::AcGpuBuffer>                                        _retiredPvtMemBufs;
  std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>                _isaSlabs;
  std::atomic<uint64_t>                                                     _encoderIdCounter;
  std::atomic<int64_t>                                                      _allocatedBytes;
  std::atomic<bool>                                                         _loggedFirstQueue;
  std::atomic<bool>                                                         _loggedFirstRenderPso;
  std::atomic<bool>                                                         _loggedFirstComputePso;
  std::atomic<bool>                                                         _loggedFirstSubmit;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLDeviceSPI");
}

- (instancetype)initWithAcceleratorPort:(io_service_t)port
{
  self = [super init];
  if (self == nil) {
    return nil;
  }

  _acceleratorPort = port;
  if (_acceleratorPort != IO_OBJECT_NULL) {
    IOObjectRetain (_acceleratorPort);
    IORegistryEntryGetRegistryEntryID (_acceleratorPort, &_registryID);
  }
  if (_registryID == 0ULL) {
    _registryID = 0x4136303000000001ULL;
  }

  std::string Err;
  if (!_kmd.Open (static_cast<uint32_t> (_acceleratorPort), &Err)) {
    NSLog (@"AcAdrenoMetalDevice: KMD open failed: %s", Err.c_str ());
    return nil;
  }

  std::memset (&_deviceInfo, 0, sizeof (_deviceInfo));
  if (!_kmd.GetInfo (&_deviceInfo)) {
    NSLog (@"AcAdrenoMetalDevice: KMD GetInfo failed");
    return nil;
  }

  _ir3Compiler = (_deviceInfo.chipId != 0u)
                   ? std::make_unique<AcAdreno::AcIr3Compiler> (static_cast<uint64_t> (_deviceInfo.chipId))
                   : std::make_unique<AcAdreno::AcIr3Compiler> ();
  if (!_ir3Compiler->IsValid ()) {
    NSLog (@"AcAdrenoMetalDevice: AcIr3Compiler init failed for chipId=0x%llx",
           static_cast<unsigned long long> (_ir3Compiler->GetChipId ()));
    return nil;
  }

  Class ArchCls = objc_getClass ("MTLTargetDeviceArchitecture");
  if (ArchCls != Nil) {
    _targetArch = [[ArchCls alloc] init];
    if (_targetArch != nil) {
      _targetArch.cpuType       = 0x01000017u;
      _targetArch.subType       = 1u;
      _targetArch.driverVersion = 1u;
    }
  }

  _encoderIdCounter.store (1ULL);
  _allocatedBytes.store (0LL);
  _pvtMemPerFiber[0] = 0u;
  _pvtMemPerFiber[1] = 0u;
  _pvtMemPerSp[0]    = 0u;
  _pvtMemPerSp[1]    = 0u;
  _loggedFirstQueue.store (false);
  _loggedFirstRenderPso.store (false);
  _loggedFirstComputePso.store (false);
  _loggedFirstSubmit.store (false);
  [self logMessage:"UMD init OK"];
  return self;
}

- (void)dealloc
{
  {
    std::lock_guard<std::mutex> PoolLock (_poolMutex);
    std::lock_guard<std::mutex> KmdLock (_kmdMutex);
    for (auto &Entry : _freePools) {
      if (Entry && (Entry->Backing.Handle != 0u)) {
        _kmd.FreeBuffer (Entry->Backing);
      }
    }
    _freePools.clear ();
    for (int i = 0; i < 2; ++i) {
      if (_pvtMemBuf[i].Handle != 0u) {
        _kmd.FreeBuffer (_pvtMemBuf[i]);
        _pvtMemBuf[i] = {};
      }
    }
    for (auto &OldBuf : _retiredPvtMemBufs) {
      if (OldBuf.Handle != 0u) {
        _kmd.FreeBuffer (OldBuf);
      }
    }
    _retiredPvtMemBufs.clear ();
    for (auto &Slab : _isaSlabs) {
      if (Slab && (Slab->Backing.Handle != 0u)) {
        _kmd.FreeBuffer (Slab->Backing);
      }
    }
    _isaSlabs.clear ();
  }

  {
    std::lock_guard<std::mutex> KmdLock (_kmdMutex);
    _kmd.Close ();
  }

  if (_acceleratorPort != IO_OBJECT_NULL) {
    IOObjectRelease (_acceleratorPort);
    _acceleratorPort = IO_OBJECT_NULL;
  }
}

- (AcAdreno::AcAdrenoKmd *)kmd
{
  return &_kmd;
}

- (AcAdreno::AcIr3Compiler *)ir3Compiler
{
  return _ir3Compiler.get ();
}

- (AcAdrenoDeviceInfo)deviceInfo
{
  return _deviceInfo;
}

- (std::mutex &)kmdMutex
{
  return _kmdMutex;
}

- (std::mutex &)compilerMutex
{
  return _compilerMutex;
}

- (uint64_t)nextEncoderUniqueID
{
  return _encoderIdCounter.fetch_add (1ULL, std::memory_order_relaxed);
}

- (void)accountAllocatedBytes:(int64_t)delta
{
  _allocatedBytes.fetch_add (delta, std::memory_order_relaxed);
}

- (void)logMessage:(const char *)message
{
  if ((message == nullptr) || (message[0] == '\0')) {
    return;
  }
  std::lock_guard<std::mutex> KmdLock (_kmdMutex);
  _kmd.Log (message);
}

- (void)logGapOnce:(const char *)key detail:(const char *)detail
{
  if ((key == nullptr) || (key[0] == '\0')) {
    return;
  }
  {
    std::lock_guard<std::mutex> Lock (_gapMutex);
    if ((_loggedGaps.size () >= 256u) || !_loggedGaps.insert (key).second) {
      return;
    }
  }
  std::string Msg = "GAP: ";
  Msg += key;
  if ((detail != nullptr) && (detail[0] != '\0')) {
    Msg += " ";
    Msg += detail;
  }
  if (Msg.size () > 200u) {
    Msg.resize (200u);
  }
  [self logMessage:Msg.c_str ()];
}

- (void)logFirstSubmitOnce
{
  if (!_loggedFirstSubmit.exchange (true, std::memory_order_relaxed)) {
    [self logMessage:"UMD first GPU submit OK"];
  }
}

- (std::unique_ptr<AcAdreno::AcCommandPoolEntry>)acquireCommandPool
{
  {
    std::lock_guard<std::mutex> Lock (_poolMutex);
    if (!_freePools.empty ()) {
      auto Entry = std::move (_freePools.back ());
      _freePools.pop_back ();
      Entry->Pool.Rewind ();
      Entry->Pool.Alloc (64u, 64u, &Entry->ScratchTs);
      std::memset (Entry->ScratchTs.CpuPtr, 0, Entry->ScratchTs.Size);
      return Entry;
    }
  }

  auto Entry = std::make_unique<AcAdreno::AcCommandPoolEntry> ();
  {
    std::lock_guard<std::mutex> KmdLock (_kmdMutex);
    if (!_kmd.AllocBuffer (AcAdreno::kCommandPoolBytes, true, &Entry->Backing)) {
      return nullptr;
    }
  }
  Entry->Pool.Reset (Entry->Backing);
  if (!Entry->Pool.Alloc (64u, 64u, &Entry->ScratchTs)) {
    std::lock_guard<std::mutex> KmdLock (_kmdMutex);
    _kmd.FreeBuffer (Entry->Backing);
    return nullptr;
  }
  std::memset (Entry->ScratchTs.CpuPtr, 0, Entry->ScratchTs.Size);
  return Entry;
}

- (void)releaseCommandPool:(std::unique_ptr<AcAdreno::AcCommandPoolEntry>)pool
{
  if (!pool) {
    return;
  }
  std::lock_guard<std::mutex> Lock (_poolMutex);
  if (_freePools.size () < 8u) {
    _freePools.push_back (std::move (pool));
    return;
  }
  std::lock_guard<std::mutex> KmdLock (_kmdMutex);
  if (pool->Backing.Handle != 0u) {
    _kmd.FreeBuffer (pool->Backing);
  }
}

- (bool)compileFunction:(id<MTLFunction>)fn
                options:(const AcAdreno::AcCompileOptions &)options
              outShader:(std::shared_ptr<AcAdreno::AcCompiledShader> *)outShader
               outError:(std::string *)outError
{
  return [self compileFunction:fn linkedFunctions:nil options:options outShader:outShader outError:outError];
}

- (bool)compileFunction:(id<MTLFunction>)fn
        linkedFunctions:(MTLLinkedFunctions *)linkedFunctions
                options:(const AcAdreno::AcCompileOptions &)options
              outShader:(std::shared_ptr<AcAdreno::AcCompiledShader> *)outShader
               outError:(std::string *)outError
{
  if ((fn == nil) || (outShader == nullptr)) {
    if (outError != nullptr) {
      *outError = "Null MTLFunction or output shader pointer";
    }
    return false;
  }

  _MTLFunction   *PrivFn = reinterpret_cast<_MTLFunction *> (fn);
  dispatch_data_t BcData = [PrivFn bitcodeData];
  if (BcData == nullptr) {
    if (outError != nullptr) {
      *outError = "MTLFunction returned null AIR bitcodeData";
    }
    return false;
  }

  const void     *RawPtr  = nullptr;
  size_t          RawSize = 0;
  dispatch_data_t Mapped  = dispatch_data_create_map (BcData, &RawPtr, &RawSize);
  if ((Mapped == nullptr) || (RawPtr == nullptr) || (RawSize == 0u)) {
    if (outError != nullptr) {
      *outError = "Failed to map AIR bitcode dispatch_data";
    }
    return false;
  }

  AcAdreno::AcCompileOptions   EffectiveOpts = options;
  std::vector<dispatch_data_t> LinkedMapped;
  auto                         AppendLinkedFn = [&] (id<MTLFunction> Lfn, const std::string &GroupName) {
    if (Lfn == nil) {
      return;
    }
    _MTLFunction   *LPriv = reinterpret_cast<_MTLFunction *> (Lfn);
    dispatch_data_t LBc   = [LPriv bitcodeData];
    if (LBc == nullptr) {
      return;
    }
    const void     *LPtr  = nullptr;
    size_t          LSize = 0;
    dispatch_data_t LMap  = dispatch_data_create_map (LBc, &LPtr, &LSize);
    if ((LMap == nullptr) || (LPtr == nullptr) || (LSize == 0u)) {
      return;
    }
    LinkedMapped.push_back (LMap);
    AcAdreno::AcLinkedFunctionInput Item;
    Item.BitcodeData = static_cast<const uint8_t *> (LPtr);
    Item.BitcodeSize = LSize;
    Item.EntryName   = (Lfn.name != nil) ? std::string ([Lfn.name UTF8String]) : std::string ();
    Item.GroupName   = GroupName;
    EffectiveOpts.LinkedFunctions.push_back (std::move (Item));
  };

  if (linkedFunctions != nil) {
    if ([linkedFunctions respondsToSelector:@selector (functions)]) {
      for (id<MTLFunction> Lfn in linkedFunctions.functions) {
        AppendLinkedFn (Lfn, std::string ());
      }
    }
    if ([linkedFunctions respondsToSelector:@selector (privateFunctions)]) {
      for (id<MTLFunction> Lfn in linkedFunctions.privateFunctions) {
        AppendLinkedFn (Lfn, std::string ());
      }
    }
    if ([linkedFunctions respondsToSelector:@selector (binaryFunctions)]) {
      for (id<MTLFunction> Lfn in linkedFunctions.binaryFunctions) {
        AppendLinkedFn (Lfn, std::string ());
      }
    }
    if ([linkedFunctions respondsToSelector:@selector (groups)]) {
      NSDictionary<NSString *, NSArray<id<MTLFunction>> *> *Groups = linkedFunctions.groups;
      for (NSString *GroupKey in Groups) {
        std::string GroupStr = (GroupKey != nil) ? std::string ([GroupKey UTF8String]) : std::string ();
        for (id<MTLFunction> Lfn in Groups[GroupKey]) {
          AppendLinkedFn (Lfn, GroupStr);
        }
      }
    }
  }

  std::string EntryName = (fn.name != nil) ? std::string ([fn.name UTF8String]) : std::string ();
  uint64_t    Key       = AcAdreno::Fnv1aHash (RawPtr, RawSize);
  Key                   = AcAdreno::Fnv1aHash (EntryName.data (), EntryName.size (), Key);
  uint32_t VarWgFlag    = EffectiveOpts.AirOptions.VariableWorkgroupSize ? 1u : 0u;
  Key                   = AcAdreno::Fnv1aHash (&VarWgFlag, sizeof (VarWgFlag), Key);
  if (EffectiveOpts.AirOptions.ExternalVaryingSlots != nullptr) {
    for (const auto &Kv : *EffectiveOpts.AirOptions.ExternalVaryingSlots) {
      Key = AcAdreno::Fnv1aHash (Kv.first.data (), Kv.first.size (), Key);
      Key = AcAdreno::Fnv1aHash (&Kv.second, sizeof (Kv.second), Key);
    }
  }
  uint32_t LinkedCount = static_cast<uint32_t> (EffectiveOpts.LinkedFunctions.size ());
  Key                  = AcAdreno::Fnv1aHash (&LinkedCount, sizeof (LinkedCount), Key);
  for (const auto &Lf : EffectiveOpts.LinkedFunctions) {
    uint64_t GLen = Lf.GroupName.size ();
    uint64_t ELen = Lf.EntryName.size ();
    uint64_t BLen = Lf.BitcodeSize;
    Key           = AcAdreno::Fnv1aHash (&GLen, sizeof (GLen), Key);
    Key           = AcAdreno::Fnv1aHash (Lf.GroupName.data (), Lf.GroupName.size (), Key);
    Key           = AcAdreno::Fnv1aHash (&ELen, sizeof (ELen), Key);
    Key           = AcAdreno::Fnv1aHash (Lf.EntryName.data (), Lf.EntryName.size (), Key);
    Key           = AcAdreno::Fnv1aHash (&BLen, sizeof (BLen), Key);
    Key           = AcAdreno::Fnv1aHash (Lf.BitcodeData, Lf.BitcodeSize, Key);
  }

  std::lock_guard<std::mutex> Lock (_compilerMutex);
  auto                        It = _shaderCache.find (Key);
  if (It != _shaderCache.end ()) {
    *outShader = It->second;
    return true;
  }

  auto Compiled = std::make_shared<AcAdreno::AcCompiledShader> ();
  bool Ok       = _ir3Compiler->CompileAirBitcode (static_cast<const uint8_t *> (RawPtr), RawSize, EntryName, nullptr,
                                                   EffectiveOpts, Compiled.get (), outError);
  if (!Ok) {
    std::string ErrMsg = (outError != nullptr) ? *outError : "unknown";
    NSLog (@"AcAdrenoMetalDevice: shader compile FAIL '%s': %s", EntryName.c_str (), ErrMsg.c_str ());
    {
      std::lock_guard<std::mutex> KmdLock (_kmdMutex);
      std::string                 LogLine = "UMD compile FAIL [" + EntryName + "]: " + ErrMsg;
      if (LogLine.size () > 200u) {
        LogLine.resize (200u);
      }
      _kmd.Log (LogLine.c_str ());
    }
    return false;
  }

  // Upload ISA (+ appended constant_data) once into persistent GPU memory and bind pvtmem if needed.
  [self uploadResidentIsaLocked:*Compiled];
  if (Compiled->PvtMemSize > 0u) {
    [self bindPvtMemLocked:*Compiled];
  }

  _shaderCache[Key] = Compiled;
  *outShader        = std::move (Compiled);
  return true;
}

- (void)uploadResidentIsaLocked:(AcAdreno::AcCompiledShader &)shader
{
  if (shader.IsaDwords.empty ()) {
    return;
  }
  size_t                Bytes = shader.IsaDwords.size () * sizeof (uint32_t);
  AcAdreno::AcPoolSlice Slice;
  for (auto &Slab : _isaSlabs) {
    if (Slab && Slab->Pool.Upload (shader.IsaDwords.data (), Bytes, 128u, &Slice)) {
      std::lock_guard<std::mutex> KmdLock (_kmdMutex);
      _kmd.FlushCache (Slab->Backing.Handle, Slice.Offset, Slice.Size, false);
      shader.ResidentIsaIova = Slice.GpuIova;
      return;
    }
  }
  size_t SlabSize = std::max<size_t> (AcAdreno::kIsaSlabBytes, (Bytes + 4095u) & ~size_t (4095u));
  auto   Slab     = std::make_unique<AcAdreno::AcCommandPoolEntry> ();
  {
    std::lock_guard<std::mutex> KmdLock (_kmdMutex);
    if (!_kmd.AllocBuffer (SlabSize, true, &Slab->Backing)) {
      return;
    }
  }
  Slab->Pool.Reset (Slab->Backing);
  if (Slab->Pool.Upload (shader.IsaDwords.data (), Bytes, 128u, &Slice)) {
    std::lock_guard<std::mutex> KmdLock (_kmdMutex);
    _kmd.FlushCache (Slab->Backing.Handle, Slice.Offset, Slice.Size, false);
    shader.ResidentIsaIova = Slice.GpuIova;
  }
  _isaSlabs.push_back (std::move (Slab));
}

- (void)bindPvtMemLocked:(AcAdreno::AcCompiledShader &)shader
{
  if (shader.PvtMemSize == 0u) {
    return;
  }
  int      Slot   = shader.PvtMemPerWave ? 1 : 0;
  uint32_t Needed = (shader.PvtMemSize + 511u) & ~511u;
  if (_pvtMemPerFiber[Slot] < Needed) {
    uint32_t Pow2 = 512u;
    while (Pow2 < Needed) {
      Pow2 <<= 1u;
    }
    // A6xx gen4: up to 8 SP cores x 2048 fibers/SP (16 waves x 128 fibers), per-SP size 4 KiB aligned.
    uint32_t              PerSp   = (Pow2 * 2048u + 4095u) & ~4095u;
    size_t                TotalSz = static_cast<size_t> (PerSp) * 8u;
    AcAdreno::AcGpuBuffer NewBuf;
    bool                  Ok = false;
    {
      std::lock_guard<std::mutex> KmdLock (_kmdMutex);
      Ok = _kmd.AllocBuffer (TotalSz, true, &NewBuf);
    }
    if (!Ok) {
      char Detail[64];
      std::snprintf (Detail, sizeof (Detail), "bytes=%u total=%zu", shader.PvtMemSize, TotalSz);
      [self logGapOnce:"shader.pvtMemOom" detail:Detail];
      return;
    }
    if (_pvtMemBuf[Slot].Handle != 0u) {
      _retiredPvtMemBufs.push_back (_pvtMemBuf[Slot]);
    }
    _pvtMemBuf[Slot]      = NewBuf;
    _pvtMemPerFiber[Slot] = Pow2;
    _pvtMemPerSp[Slot]    = PerSp;
  }
  shader.PvtMemGpuIova  = _pvtMemBuf[Slot].GpuIova;
  shader.PvtMemPerFiber = _pvtMemPerFiber[Slot];
  shader.PvtMemPerSp    = _pvtMemPerSp[Slot];
}

- (std::shared_ptr<AcAdreno::AcCompiledShader>)emptyFragmentShader
{
  std::lock_guard<std::mutex> Lock (_compilerMutex);
  if (!_emptyFragmentShader) {
    auto        Empty = std::make_shared<AcAdreno::AcCompiledShader> ();
    std::string Err;
    if (_ir3Compiler->CompileEmptyFragmentShader (Empty.get (), &Err)) {
      [self uploadResidentIsaLocked:*Empty];
      _emptyFragmentShader = std::move (Empty);
    } else {
      NSLog (@"AcAdrenoMetalDevice: CompileEmptyFragmentShader failed: %s", Err.c_str ());
    }
  }
  return _emptyFragmentShader;
}

// ============================================================================
// Private SPI & Registration Hooks
// ============================================================================

- (void)_setAcceleratorService:(id)service
{
  _acceleratorService = service;
}

- (io_service_t)acceleratorPort
{
  return _acceleratorPort;
}

- (id)_deviceWrapper
{
  return (_deviceWrapper != nil) ? _deviceWrapper : self;
}

- (void)_setDeviceWrapper:(id)wrapper
{
  _deviceWrapper = wrapper;
}

- (id)deviceWrapper
{
  return [self _deviceWrapper];
}

- (void)setRawDevice:(id)rawDevice
{
  (void)rawDevice;
}

- (BOOL)supportPriorityBand
{
  return YES;
}

- (NSUInteger)sharedMemorySize
{
  return 1024u * 1024u * 1024u;
}

- (NSUInteger)dedicatedMemorySize
{
  return 1024u * 1024u * 1024u;
}

- (uint64_t)sharedTimestamp
{
  return mach_continuous_time ();
}

- (NSUInteger)maxTextureWidth2D
{
  return 16384u;
}

- (NSUInteger)maxTextureHeight2D
{
  return 16384u;
}

- (NSUInteger)maxTextureWidth3D
{
  return 2048u;
}

- (NSUInteger)maxTextureHeight3D
{
  return 2048u;
}

- (NSUInteger)maxTextureDepth3D
{
  return 2048u;
}

- (NSUInteger)maxTextureDimensionCube
{
  return 16384u;
}

- (NSUInteger)featureProfile
{
  // 10001 -> Mac1/2 + Common1/2/3, AIR 2.8 (LLVM 32023), no Apple tile/imageblock families.
  return 10001u;
}

- (MTLTargetDeviceArchitecture *)targetDeviceArchitecture
{
  return _targetArch;
}

// ============================================================================
// MTLDevice Properties & Capability Queries
// ============================================================================

- (NSString *)name
{
  return @"Qualcomm Adreno A6xx";
}

- (NSString *)vendorName
{
  return @"Qualcomm";
}

- (NSString *)familyName
{
  return @"Adreno";
}

- (NSString *)productName
{
  return @"A6xx";
}

- (uint64_t)registryID
{
  return _registryID;
}

- (BOOL)isLowPower
{
  return NO;
}

- (BOOL)isHeadless
{
  return NO;
}

- (BOOL)isRemovable
{
  return NO;
}

- (BOOL)hasUnifiedMemory
{
  return YES;
}

- (uint64_t)recommendedMaxWorkingSetSize
{
  return 1024ULL * 1024ULL * 1024ULL;
}

- (NSUInteger)currentAllocatedSize
{
  int64_t Val = _allocatedBytes.load (std::memory_order_relaxed);
  return (Val > 0) ? static_cast<NSUInteger> (Val) : 0u;
}

- (NSUInteger)maxBufferLength
{
  return 256u * 1024u * 1024u;
}

- (MTLSize)maxThreadsPerThreadgroup
{
  return MTLSizeMake (1024u, 1024u, 64u);
}

- (NSUInteger)maxThreadgroupMemoryLength
{
  return 32768u;
}

- (BOOL)isDepth24Stencil8PixelFormatSupported
{
  return YES;
}

- (MTLReadWriteTextureTier)readWriteTextureSupport
{
  return MTLReadWriteTextureTier2;
}

- (MTLArgumentBuffersTier)argumentBuffersSupport
{
  return MTLArgumentBuffersTier1;
}

- (BOOL)areRasterOrderGroupsSupported
{
  return NO;
}

- (BOOL)areProgrammableSamplePositionsSupported
{
  return NO;
}

- (BOOL)supports32BitFloatFiltering
{
  return YES;
}

- (BOOL)supports32BitMSAA
{
  return NO;
}

- (BOOL)supportsQueryTextureLOD
{
  return YES;
}

- (BOOL)supportsBCTextureCompression
{
  return NO;
}

- (BOOL)supportsPullModelInterpolation
{
  return NO;
}

- (BOOL)supportsShaderBarycentricCoordinates
{
  return NO;
}

- (BOOL)supportsDynamicLibraries
{
  return NO;
}

- (BOOL)supportsRenderDynamicLibraries
{
  return NO;
}

- (BOOL)supportsFunctionPointers
{
  return NO;
}

- (BOOL)supportsFunctionPointersFromRender
{
  return NO;
}

- (BOOL)supportsRaytracing
{
  return NO;
}

- (BOOL)supportsRaytracingFromRender
{
  return NO;
}

- (BOOL)supportsPrimitiveMotionBlur
{
  return NO;
}

- (BOOL)supportsPlacementSparse
{
  return NO;
}

- (void)endCollectingPipelineDescriptors
{
}

- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
{
  (void)function;
  return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function resourceIndex:(NSUInteger)resourceIndex
{
  (void)function;
  (void)resourceIndex;
  return nil;
}

- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor *)descriptor
{
  (void)descriptor;
  return nil;
}

- (BOOL)supportsSampleCount:(NSUInteger)sampleCount
{
  return (sampleCount == 1u) || (sampleCount == 2u) || (sampleCount == 4u);
}

- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount
{
  return (sampleCount == 1u) || (sampleCount == 2u) || (sampleCount == 4u);
}

- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count
{
  return (count == 1u);
}

- (NSUInteger)deviceLinearTextureAlignmentBytes
{
  return 64u;
}

- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes
{
  return 64u;
}

- (NSUInteger)linearTextureAlignmentBytes
{
  return 64u;
}

- (NSUInteger)iosurfaceTextureAlignmentBytes
{
  return 64u;
}

- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes
{
  return 64u;
}

- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
  (void)format;
  return 64u;
}

- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format
{
  (void)format;
  return 64u;
}

- (MTLDeviceLocation)location
{
  return MTLDeviceLocationBuiltIn;
}

- (NSUInteger)locationNumber
{
  return 0u;
}

- (uint64_t)maxTransferRate
{
  return 0ULL;
}

- (uint64_t)peerGroupID
{
  return 0ULL;
}

- (uint32_t)peerIndex
{
  return 0u;
}

- (uint32_t)peerCount
{
  return 0u;
}

- (void)sampleTimestamps:(MTLTimestamp *)cpuTimestamp gpuTimestamp:(MTLTimestamp *)gpuTimestamp
{
  uint64_t Now = mach_absolute_time ();
  if (cpuTimestamp != nullptr) {
    *cpuTimestamp = Now;
  }
  if (gpuTimestamp != nullptr) {
    *gpuTimestamp = Now;
  }
}

// ============================================================================
// Object Creation Factories
// ============================================================================

- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor
{
  if (!_loggedFirstQueue.exchange (true, std::memory_order_relaxed)) {
    [self logMessage:"UMD newCommandQueue"];
  }
  MTLCommandQueueDescriptor *Desc = (descriptor != nil) ? descriptor : [[MTLCommandQueueDescriptor alloc] init];
  return [[AcAdrenoMetalCommandQueue alloc] initWithDevice:self descriptor:Desc];
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
  return [[AcAdrenoMetalBuffer alloc] initWithDevice:self length:length options:options initialBytes:nullptr];
}

- (id<MTLBuffer>)newBufferWithBytes:(const void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options
{
  return [[AcAdrenoMetalBuffer alloc] initWithDevice:self length:length options:options initialBytes:pointer];
}

- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                   length:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                              deallocator:(void (^) (void *pointer, NSUInteger length))deallocator
{
  return [[AcAdrenoMetalBuffer alloc] initWithDevice:self
                                              length:length
                                             options:options
                                        initialBytes:pointer
                                       noCopyPointer:pointer
                                         deallocator:deallocator];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
{
  return [[AcAdrenoMetalTexture alloc] initWithDevice:self descriptor:descriptor];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane
{
  return [[AcAdrenoMetalTexture alloc] initWithDevice:self descriptor:descriptor iosurface:iosurface plane:plane];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane
                                     slice:(NSUInteger)slice
{
  if (slice > 0u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "slice=%lu", static_cast<unsigned long> (slice));
    [self logGapOnce:"device.iosurfaceSlice" detail:Detail];
  }
  return [[AcAdrenoMetalTexture alloc] initWithDevice:self descriptor:descriptor iosurface:iosurface plane:plane];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                 iosurface:(IOSurfaceRef)iosurface
                                     plane:(NSUInteger)plane
                                     field:(NSUInteger)field
{
  if (field > 0u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "field=%lu", static_cast<unsigned long> (field));
    [self logGapOnce:"device.iosurfaceField" detail:Detail];
  }
  return [[AcAdrenoMetalTexture alloc] initWithDevice:self descriptor:descriptor iosurface:iosurface plane:plane];
}

- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void *)pointer
                                          length:(NSUInteger)length
                                     deallocator:(void (^) (void *pointer, NSUInteger length))deallocator
                                      descriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
{
  AcAdrenoMetalTexture *Tex = [[AcAdrenoMetalTexture alloc] initWithDevice:self descriptor:descriptor];
  if ((Tex != nil) && (pointer != nullptr) && (offset < length)) {
    const auto *SrcBytes = static_cast<const uint8_t *> (pointer) + offset;
    NSUInteger  Stride   = (bytesPerRow > 0u) ? bytesPerRow : Tex.bytesPerRow;
    MTLRegion   Region   = MTLRegionMake2D (0u, 0u, Tex.width, Tex.height);
    [Tex replaceRegion:Region mipmapLevel:0u withBytes:SrcBytes bytesPerRow:Stride];
  }
  if ((Tex != nil) && (deallocator != nil)) {
    deallocator (pointer, length);
  }
  return Tex;
}

- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void *)pointer
                                          length:(NSUInteger)length
                                      descriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
{
  return [self newTiledTextureWithBytesNoCopy:pointer
                                       length:length
                                  deallocator:nil
                                   descriptor:descriptor
                                       offset:offset
                                  bytesPerRow:bytesPerRow];
}

- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)descriptor
{
  return [[AcAdrenoMetalSamplerState alloc] initWithDevice:self descriptor:descriptor];
}

- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)descriptor
{
  return [[AcAdrenoMetalDepthStencilState alloc] initWithDevice:self descriptor:descriptor];
}

- (id<MTLFence>)newFence
{
  return [[AcAdrenoMetalFence alloc] initWithDevice:self];
}

// ============================================================================
// Pipeline Creation (Bypass _MTLDevice -> Apple private MTLCompiler)
// ============================================================================

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                             error:(NSError **)error
{
  id<MTLRenderPipelineState> Pso = [[AcAdrenoMetalRenderPipelineState alloc] initWithDevice:self
                                                                                 descriptor:descriptor
                                                                                      error:error];
  if ((Pso != nil) && !_loggedFirstRenderPso.exchange (true, std::memory_order_relaxed)) {
    [self logMessage:"UMD first renderPSO OK"];
  }
  return Pso;
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                                             error:(NSError **)error
{
  if (reflection != nullptr) {
    *reflection = nil;
  }
  id<MTLRenderPipelineState> Pso = [self newRenderPipelineStateWithDescriptor:descriptor error:error];
  if ((Pso != nil) && (reflection != nullptr) && (options != MTLPipelineOptionNone)) {
    dispatch_data_t VsRefl = nil;
    dispatch_data_t FsRefl = nil;
    id              VsFn   = descriptor.vertexFunction;
    id              FsFn   = descriptor.fragmentFunction;
    if ((VsFn != nil) && [VsFn respondsToSelector:@selector (reflectionData)]) {
      VsRefl = [static_cast<_MTLFunction *> (VsFn) reflectionData];
    }
    if ((FsFn != nil) && [FsFn respondsToSelector:@selector (reflectionData)]) {
      FsRefl = [static_cast<_MTLFunction *> (FsFn) reflectionData];
    }
    if ((VsRefl != nil) || (FsRefl != nil)) {
      Class ReflCls = objc_getClass ("MTLRenderPipelineReflectionInternal");
      SEL   InitSel = @selector (initWithVertexData:fragmentData:serializedVertexDescriptor:device:options:flags:);
      if ((ReflCls != Nil) && [ReflCls instancesRespondToSelector:InitSel]) {
        MTLRenderPipelineReflection *Obj = [[ReflCls alloc] initWithVertexData:VsRefl
                                                                  fragmentData:FsRefl
                                                    serializedVertexDescriptor:nil
                                                                        device:self
                                                                       options:options
                                                                         flags:0ULL];
        *reflection                      = Obj;
      }
    }
  }
  return Pso;
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler
{
  NSError                   *Err = nil;
  id<MTLRenderPipelineState> Pso = [self newRenderPipelineStateWithDescriptor:descriptor error:&Err];
  if (completionHandler != nil) {
    completionHandler (Pso, Err);
  }
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler
{
  NSError                                *Err  = nil;
  MTLAutoreleasedRenderPipelineReflection Refl = nil;
  id<MTLRenderPipelineState>              Pso  = [self newRenderPipelineStateWithDescriptor:descriptor
                                                                                    options:options
                                                                                 reflection:&Refl
                                                                                      error:&Err];
  if (completionHandler != nil) {
    completionHandler (Pso, Refl, Err);
  }
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                               error:(NSError **)error
{
  id<MTLComputePipelineState> Pso = [[AcAdrenoMetalComputePipelineState alloc] initWithDevice:self
                                                                                   descriptor:descriptor
                                                                                        error:error];
  if ((Pso != nil) && !_loggedFirstComputePso.exchange (true, std::memory_order_relaxed)) {
    [self logMessage:"UMD first computePSO OK"];
  }
  return Pso;
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                             options:(MTLPipelineOption)options
                                                          reflection:
                                                            (MTLAutoreleasedComputePipelineReflection *)reflection
                                                               error:(NSError **)error
{
  if (reflection != nullptr) {
    *reflection = nil;
  }
  id<MTLComputePipelineState> Pso = [self newComputePipelineStateWithDescriptor:descriptor error:error];
  if ((Pso != nil) && (reflection != nullptr) && (options != MTLPipelineOptionNone)) {
    dispatch_data_t CsRefl = nil;
    id              CsFn   = descriptor.computeFunction;
    if ((CsFn != nil) && [CsFn respondsToSelector:@selector (reflectionData)]) {
      CsRefl = [static_cast<_MTLFunction *> (CsFn) reflectionData];
    }
    if (CsRefl != nil) {
      Class ReflCls = objc_getClass ("MTLComputePipelineReflectionInternal");
      SEL   InitSel = @selector (initWithSerializedData:device:options:flags:);
      if ((ReflCls != Nil) && [ReflCls instancesRespondToSelector:InitSel]) {
        MTLComputePipelineReflection *Obj = [[ReflCls alloc] initWithSerializedData:CsRefl
                                                                             device:self
                                                                            options:options
                                                                              flags:0ULL];
        *reflection                       = Obj;
      }
    }
  }
  return Pso;
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler
{
  NSError                    *Err = nil;
  id<MTLComputePipelineState> Pso = [self newComputePipelineStateWithDescriptor:descriptor error:&Err];
  if (completionHandler != nil) {
    completionHandler (Pso, Err);
  }
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:
                              (MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler
{
  NSError                                 *Err  = nil;
  MTLAutoreleasedComputePipelineReflection Refl = nil;
  id<MTLComputePipelineState>              Pso  = [self newComputePipelineStateWithDescriptor:descriptor
                                                                                      options:options
                                                                                   reflection:&Refl
                                                                                        error:&Err];
  if (completionHandler != nil) {
    completionHandler (Pso, Refl, Err);
  }
}

- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)descriptor
{
  return [[AcAdrenoMetalHeap alloc] initWithDevice:self descriptor:descriptor];
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
  (void)options;
  MTLSizeAndAlign Res = {(length + 63u) & ~NSUInteger (63u), 64u};
  return Res;
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc
{
  uint32_t        Bpp     = AcAdreno::AcPixelFormatBytesPerPixel (AcAdreno::AcPixelFormatFromMtl (desc.pixelFormat));
  size_t          Samples = std::max<NSUInteger> (desc.sampleCount, 1u);
  size_t          Row     = (static_cast<size_t> (desc.width) * Bpp * Samples + 63u) & ~size_t (63u);
  size_t          HAlloc  = (std::max<NSUInteger> (desc.height, 1u) + 3u) & ~size_t (3u);
  size_t          Size    = std::max<size_t> (Row * HAlloc, 64u);
  MTLSizeAndAlign Res     = {Size, 64u};
  return Res;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (self, self, anInvocation);
}

@end
