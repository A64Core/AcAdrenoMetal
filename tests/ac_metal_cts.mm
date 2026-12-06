/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

// On-device Metal Conformance Test Suite (CTS) & CoreImage GPU-vs-CPU golden verifier.
// Links ONLY against system macOS frameworks (Foundation, Metal, IOSurface, CoreImage, CoreGraphics).

#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "cts_metallib_data.h"

namespace {

constexpr uint32_t kSz = 64u;

static const float kFullQuad[6 * 4] = {
  -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f, 0.0f,
  -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f,  1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f,
};

struct CtsCtx {
  id<MTLDevice>       Dev   = nil;
  id<MTLCommandQueue> Queue = nil;
  id<MTLLibrary>      Lib   = nil;
  bool                Verb  = false;
};

struct TestResult {
  bool        Pass = false;
  std::string Detail;
};

static TestResult
Ok (const std::string &Msg = "")
{
  return {true, Msg};
}

static TestResult
Fail (const std::string &Msg)
{
  return {false, Msg};
}

static uint16_t
FloatToFp16 (float Val)
{
  uint32_t Bits = 0u;
  std::memcpy (&Bits, &Val, sizeof (Bits));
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

static float
Fp16ToFloat (uint16_t H)
{
  uint32_t Sign = (static_cast<uint32_t> (H) & 0x8000u) << 16;
  uint32_t Exp  = (H >> 10) & 0x1Fu;
  uint32_t Mant = H & 0x3FFu;
  uint32_t Out  = 0u;
  if (Exp == 0u) {
    if (Mant == 0u) {
      Out = Sign;
    } else {
      float F = std::ldexp (static_cast<float> (Mant), -24);
      return (Sign != 0u) ? -F : F;
    }
  } else if (Exp == 31u) {
    Out = Sign | 0x7F800000u | (Mant << 13);
  } else {
    Out = Sign | ((Exp + 112u) << 23) | (Mant << 13);
  }
  float Res = 0.0f;
  std::memcpy (&Res, &Out, sizeof (Res));
  return Res;
}

static id<MTLTexture>
MakeTex2D (id<MTLDevice> Dev, MTLPixelFormat Fmt, uint32_t W, uint32_t H,
           MTLTextureUsage Usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
           uint32_t Mips = 1u, uint32_t ArrayLen = 1u)
{
  MTLTextureDescriptor *D = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:Fmt
                                                                               width:W
                                                                              height:H
                                                                           mipmapped:(Mips > 1u)];
  D.mipmapLevelCount      = Mips;
  if (ArrayLen > 1u) {
    D.textureType = MTLTextureType2DArray;
    D.arrayLength = ArrayLen;
  }
  D.usage       = Usage;
  D.storageMode = MTLStorageModeShared;
  return [Dev newTextureWithDescriptor:D];
}

static id<MTLRenderPipelineState>
MakeRenderPso (const CtsCtx &C, NSString *VsName, NSString *FsName, MTLPixelFormat ColorFmt,
               MTLPixelFormat DepthFmt = MTLPixelFormatInvalid, MTLPixelFormat StencilFmt = MTLPixelFormatInvalid,
               MTLVertexDescriptor                                               *Vd       = nil,
               std::function<void (MTLRenderPipelineColorAttachmentDescriptor *)> BlendCfg = nullptr,
               std::string                                                       *OutErr   = nullptr)
{
  MTLRenderPipelineDescriptor *Desc = [[MTLRenderPipelineDescriptor alloc] init];
  Desc.vertexFunction               = [C.Lib newFunctionWithName:VsName];
  Desc.fragmentFunction             = (FsName != nil) ? [C.Lib newFunctionWithName:FsName] : nil;
  if (ColorFmt != MTLPixelFormatInvalid) {
    Desc.colorAttachments[0].pixelFormat = ColorFmt;
    if (BlendCfg) {
      BlendCfg (Desc.colorAttachments[0]);
    }
  }
  Desc.depthAttachmentPixelFormat   = DepthFmt;
  Desc.stencilAttachmentPixelFormat = StencilFmt;
  Desc.vertexDescriptor             = Vd;
  NSError                   *Err    = nil;
  id<MTLRenderPipelineState> Pso    = [C.Dev newRenderPipelineStateWithDescriptor:Desc error:&Err];
  if ((Pso == nil) && (OutErr != nullptr)) {
    *OutErr = Err ? std::string ([[Err localizedDescription] UTF8String]) : "PSO creation returned nil";
  }
  return Pso;
}

static void
ReadBytes2D (id<MTLTexture> Tex, void *Dst, uint32_t W, uint32_t H, uint32_t Bpp, uint32_t Slice = 0u)
{
  [Tex getBytes:Dst
      bytesPerRow:(W * Bpp)
    bytesPerImage:(W * H * Bpp)
       fromRegion:MTLRegionMake2D (0u, 0u, W, H)
      mipmapLevel:0u
            slice:Slice];
}

static bool
CheckU8Near (uint8_t Got, uint8_t Exp, int Tol)
{
  return std::abs (static_cast<int> (Got) - static_cast<int> (Exp)) <= Tol;
}

static std::string
FmtPixel4 (const uint8_t *P)
{
  char Buf[64];
  std::snprintf (Buf, sizeof (Buf), "(%u,%u,%u,%u)", P[0], P[1], P[2], P[3]);
  return Buf;
}

static bool
SubmitAndWait (id<MTLCommandBuffer> Cb, std::string *OutErr)
{
  [Cb commit];
  [Cb waitUntilCompleted];
  if (Cb.status != MTLCommandBufferStatusCompleted) {
    if (OutErr != nullptr) {
      char Buf[128];
      std::snprintf (Buf, sizeof (Buf), "commandBuffer status=%ld", static_cast<long> (Cb.status));
      *OutErr = Buf;
    }
    return false;
  }
  return true;
}

static void
DrawQuadSolid (id<MTLRenderCommandEncoder> Enc, id<MTLRenderPipelineState> Pso, const float Color[4], float Z = 0.0f)
{
  const float Params[4] = {Z, 0.0f, 0.0f, 0.0f};
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Params length:sizeof (Params) atIndex:1u];
  [Enc setFragmentBytes:Color length:(4u * sizeof (float)) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
}

// ============================================================================
// Suite A: Formats & sRGB
// ============================================================================

static TestResult
TestA1_Bgra8ClearAndRender (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.25, 0.50, 0.75, 1.0);

  id<MTLRenderCommandEncoder> Enc = [Cb renderCommandEncoderWithDescriptor:Rp];
  MTLScissorRect              Sc  = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:Sc];
  const float DrawCol[4] = {0.8f, 0.2f, 0.4f, 1.0f};
  DrawQuadSolid (Enc, Pso, DrawCol);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);

  const uint8_t *Left  = &Pix[(32u * kSz + 8u) * 4u];
  const uint8_t *Right = &Pix[(32u * kSz + 48u) * 4u];
  // BGRA8 memory order: [B, G, R, A]
  if (!CheckU8Near (Left[0], 191u, 2) || !CheckU8Near (Left[1], 128u, 2) || !CheckU8Near (Left[2], 64u, 2) ||
      !CheckU8Near (Left[3], 255u, 2)) {
    return Fail ("clear BGRA mismatch got=" + FmtPixel4 (Left) + " exp=(191,128,64,255)");
  }
  if (!CheckU8Near (Right[0], 102u, 2) || !CheckU8Near (Right[1], 51u, 2) || !CheckU8Near (Right[2], 204u, 2) ||
      !CheckU8Near (Right[3], 255u, 2)) {
    return Fail ("draw BGRA mismatch got=" + FmtPixel4 (Right) + " exp=(102,51,204,255)");
  }
  return Ok ();
}

static TestResult
TestA2_Rgba8ChannelOrder (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatRGBA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatRGBA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 0.0, 1.0);

  id<MTLRenderCommandEncoder> Enc        = [Cb renderCommandEncoderWithDescriptor:Rp];
  const float                 DrawCol[4] = {1.0f, 0.5f, 0.25f, 0.75f};
  DrawQuadSolid (Enc, Pso, DrawCol);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (P[0], 255u, 2) || !CheckU8Near (P[1], 128u, 2) || !CheckU8Near (P[2], 64u, 2) ||
      !CheckU8Near (P[3], 191u, 2)) {
    return Fail ("RGBA8 mismatch got=" + FmtPixel4 (P) + " exp=(255,128,64,191)");
  }
  return Ok ();
}

static TestResult
TestA3_Rgba16Float (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatRGBA16Float, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatRGBA16Float,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.5, 0.25, 0.125, 1.0);

  id<MTLRenderCommandEncoder> Enc = [Cb renderCommandEncoderWithDescriptor:Rp];
  MTLScissorRect              Sc  = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:Sc];
  const float DrawCol[4] = {1.5f, -0.5f, 0.25f, 1.0f};
  DrawQuadSolid (Enc, Pso, DrawCol);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint16_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 8u);
  const uint16_t *L     = &Pix[(32u * kSz + 8u) * 4u];
  const uint16_t *R     = &Pix[(32u * kSz + 48u) * 4u];
  float           Lf[4] = {Fp16ToFloat (L[0]), Fp16ToFloat (L[1]), Fp16ToFloat (L[2]), Fp16ToFloat (L[3])};
  float           Rf[4] = {Fp16ToFloat (R[0]), Fp16ToFloat (R[1]), Fp16ToFloat (R[2]), Fp16ToFloat (R[3])};
  if ((std::fabs (Lf[0] - 0.5f) > 0.02f) || (std::fabs (Lf[1] - 0.25f) > 0.02f) ||
      (std::fabs (Lf[2] - 0.125f) > 0.02f) || (std::fabs (Lf[3] - 1.0f) > 0.02f)) {
    char Buf[128];
    std::snprintf (Buf, sizeof (Buf), "clear FP16 got=(%.3f,%.3f,%.3f,%.3f)", Lf[0], Lf[1], Lf[2], Lf[3]);
    return Fail (Buf);
  }
  if ((std::fabs (Rf[0] - 1.5f) > 0.02f) || (std::fabs (Rf[1] + 0.5f) > 0.02f) || (std::fabs (Rf[2] - 0.25f) > 0.02f) ||
      (std::fabs (Rf[3] - 1.0f) > 0.02f)) {
    char Buf[128];
    std::snprintf (Buf, sizeof (Buf), "draw FP16 got=(%.3f,%.3f,%.3f,%.3f) exp=(1.5,-0.5,0.25,1.0)", Rf[0], Rf[1],
                   Rf[2], Rf[3]);
    return Fail (Buf);
  }
  return Ok ();
}

static TestResult
TestA4_R8AndRg8RenderSample (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             R8Tex  = MakeTex2D (C.Dev, MTLPixelFormatR8Unorm, kSz, kSz);
  id<MTLTexture>             Rg8Tex = MakeTex2D (C.Dev, MTLPixelFormatRG8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> PsoR8  = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatR8Unorm,
                                                     MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoRg8 = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatRG8Unorm,
                                                     MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((R8Tex == nil) || (Rg8Tex == nil) || (PsoR8 == nil) || (PsoRg8 == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer> Cb = [C.Queue commandBuffer];
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = R8Tex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    const float                 Col[4] = {0.6f, 0.0f, 0.0f, 1.0f};
    DrawQuadSolid (Enc, PsoR8, Col);
    [Enc endEncoding];
  }
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = Rg8Tex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    const float                 Col[4] = {0.25f, 0.75f, 0.0f, 1.0f};
    DrawQuadSolid (Enc, PsoRg8, Col);
    [Enc endEncoding];
  }
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> R8Pix (kSz * kSz, 0u);
  std::vector<uint8_t> Rg8Pix (kSz * kSz * 2u, 0u);
  ReadBytes2D (R8Tex, R8Pix.data (), kSz, kSz, 1u);
  ReadBytes2D (Rg8Tex, Rg8Pix.data (), kSz, kSz, 2u);
  uint8_t R8V = R8Pix[32u * kSz + 32u];
  uint8_t RgR = Rg8Pix[(32u * kSz + 32u) * 2u + 0u];
  uint8_t RgG = Rg8Pix[(32u * kSz + 32u) * 2u + 1u];
  if (!CheckU8Near (R8V, 153u, 2) || !CheckU8Near (RgR, 64u, 2) || !CheckU8Near (RgG, 191u, 2)) {
    char Buf[128];
    std::snprintf (Buf, sizeof (Buf), "R8=%u (exp 153) RG8=(%u,%u) (exp 64,191)", R8V, RgR, RgG);
    return Fail (Buf);
  }
  return Ok ();
}

static TestResult
TestA5_Rgb10A2 (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatRGB10A2Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatRGB10A2Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (1.0, 0.5, 0.25, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  MTLScissorRect              Sc     = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:Sc];
  const float Col[4] = {0.25f, 0.75f, 1.0f, 1.0f};
  DrawQuadSolid (Enc, Pso, Col);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint32_t> Pix (kSz * kSz, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  uint32_t L    = Pix[32u * kSz + 8u];
  uint32_t R    = Pix[32u * kSz + 48u];
  auto     Ok10 = [] (uint32_t V, uint32_t E) { return std::abs (static_cast<int> (V) - static_cast<int> (E)) <= 8; };
  uint32_t Lr = L & 0x3FFu, Lg = (L >> 10) & 0x3FFu, Lb = (L >> 20) & 0x3FFu, La = (L >> 30) & 3u;
  uint32_t Rr = R & 0x3FFu, Rg = (R >> 10) & 0x3FFu, Rb = (R >> 20) & 0x3FFu, Ra = (R >> 30) & 3u;
  if (!Ok10 (Lr, 1023u) || !Ok10 (Lg, 512u) || !Ok10 (Lb, 256u) || (La != 3u)) {
    char Buf[128];
    std::snprintf (Buf, sizeof (Buf), "clear RGB10A2 got=(%u,%u,%u,%u) raw=0x%08x", Lr, Lg, Lb, La, L);
    return Fail (Buf);
  }
  if (!Ok10 (Rr, 256u) || !Ok10 (Rg, 767u) || !Ok10 (Rb, 1023u) || (Ra != 3u)) {
    char Buf[128];
    std::snprintf (Buf, sizeof (Buf), "draw RGB10A2 got=(%u,%u,%u,%u) raw=0x%08x", Rr, Rg, Rb, Ra, R);
    return Fail (Buf);
  }
  return Ok ();
}

static TestResult
TestA6_SrgbEncodeDecode (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             SrgbTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm_sRGB, kSz, kSz);
  id<MTLTexture>             LinTex  = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> PsoW    = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm_sRGB,
                                                      MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoR    = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                      MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd      = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        Samp    = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((SrgbTex == nil) || (LinTex == nil) || (PsoW == nil) || (PsoR == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  // Linear 0.21404 encodes to sRGB ~0.500 (byte 128). Sampling sRGB decodes back to linear ~0.214 (byte 55).
  id<MTLCommandBuffer> Cb = [C.Queue commandBuffer];
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = SrgbTex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    const float                 Col[4] = {0.21404f, 0.21404f, 0.21404f, 1.0f};
    DrawQuadSolid (Enc, PsoW, Col);
    [Enc endEncoding];
  }
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = LinTex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    const float                 Z[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    [Enc setRenderPipelineState:PsoR];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc setFragmentTexture:SrgbTex atIndex:0u];
    [Enc setFragmentSamplerState:Samp atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
  }
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> SrgbPix (kSz * kSz * 4u, 0u);
  std::vector<uint8_t> LinPix (kSz * kSz * 4u, 0u);
  ReadBytes2D (SrgbTex, SrgbPix.data (), kSz, kSz, 4u);
  ReadBytes2D (LinTex, LinPix.data (), kSz, kSz, 4u);
  const uint8_t *Sp = &SrgbPix[(32u * kSz + 32u) * 4u];
  const uint8_t *Lp = &LinPix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (Sp[2], 128u, 4)) {
    return Fail ("sRGB RT write did not gamma-encode: got=" + FmtPixel4 (Sp) + " exp R~128");
  }
  if (!CheckU8Near (Lp[2], 55u, 4)) {
    return Fail ("sRGB sample did not linearize: got=" + FmtPixel4 (Lp) + " exp R~55");
  }
  return Ok ();
}

// ============================================================================
// Suite B: Blending & Color Write Mask
// ============================================================================

static TestResult
TestB1_PremulAlphaOver (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (
    C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil,
    [] (MTLRenderPipelineColorAttachmentDescriptor *A) {
      A.blendingEnabled             = YES;
      A.sourceRGBBlendFactor        = MTLBlendFactorOne;
      A.destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
      A.rgbBlendOperation           = MTLBlendOperationAdd;
      A.sourceAlphaBlendFactor      = MTLBlendFactorOne;
      A.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      A.alphaBlendOperation         = MTLBlendOperationAdd;
    },
    &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.2, 0.4, 0.8, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  const float                 Src[4] = {0.5f, 0.0f, 0.0f, 0.5f};
  DrawQuadSolid (Enc, Pso, Src);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  // Expected RGBA = (0.6, 0.2, 0.4, 1.0) -> BGRA = (102, 51, 153, 255)
  if (!CheckU8Near (P[0], 102u, 3) || !CheckU8Near (P[1], 51u, 3) || !CheckU8Near (P[2], 153u, 3) ||
      !CheckU8Near (P[3], 255u, 3)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(102,51,153,255)");
  }
  return Ok ();
}

static TestResult
TestB2_SeparateRgbAlpha (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (
    C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil,
    [] (MTLRenderPipelineColorAttachmentDescriptor *A) {
      A.blendingEnabled             = YES;
      A.sourceRGBBlendFactor        = MTLBlendFactorSourceAlpha;
      A.destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
      A.sourceAlphaBlendFactor      = MTLBlendFactorOne;
      A.destinationAlphaBlendFactor = MTLBlendFactorZero;
    },
    &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 1.0, 0.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  const float                 Src[4] = {1.0f, 0.0f, 0.0f, 0.25f};
  DrawQuadSolid (Enc, Pso, Src);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  // Expected RGBA = (0.25, 0.75, 0.0, 0.25) -> BGRA = (0, 191, 64, 64)
  if (!CheckU8Near (P[0], 0u, 3) || !CheckU8Near (P[1], 191u, 3) || !CheckU8Near (P[2], 64u, 3) ||
      !CheckU8Near (P[3], 64u, 3)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(0,191,64,64)");
  }
  return Ok ();
}

static TestResult
TestB3_ConstantBlendColor (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (
    C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil,
    [] (MTLRenderPipelineColorAttachmentDescriptor *A) {
      A.blendingEnabled             = YES;
      A.sourceRGBBlendFactor        = MTLBlendFactorBlendColor;
      A.destinationRGBBlendFactor   = MTLBlendFactorOneMinusBlendColor;
      A.sourceAlphaBlendFactor      = MTLBlendFactorOne;
      A.destinationAlphaBlendFactor = MTLBlendFactorZero;
    },
    &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setBlendColorRed:0.5f green:0.25f blue:0.75f alpha:1.0f];
  const float Src[4] = {1.0f, 1.0f, 0.0f, 1.0f};
  DrawQuadSolid (Enc, Pso, Src);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  // R=0.5, G=0.25, B=0.25, A=1.0 -> BGRA=(64, 64, 128, 255)
  if (!CheckU8Near (P[0], 64u, 3) || !CheckU8Near (P[1], 64u, 3) || !CheckU8Near (P[2], 128u, 3) ||
      !CheckU8Near (P[3], 255u, 3)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(64,64,128,255)");
  }
  return Ok ();
}

static TestResult
TestB4_ColorWriteMask (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (
    C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil,
    [] (MTLRenderPipelineColorAttachmentDescriptor *A) {
      A.writeMask = MTLColorWriteMaskGreen | MTLColorWriteMaskBlue;
    },
    &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (1.0, 1.0, 1.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  const float                 Src[4] = {0.0f, 0.25f, 0.5f, 0.0f};
  DrawQuadSolid (Enc, Pso, Src);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  // R & A preserved (255), G=64, B=128 -> BGRA=(128, 64, 255, 255)
  if (!CheckU8Near (P[0], 128u, 3) || !CheckU8Near (P[1], 64u, 3) || !CheckU8Near (P[2], 255u, 3) ||
      !CheckU8Near (P[3], 255u, 3)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(128,64,255,255)");
  }
  return Ok ();
}

static TestResult
TestB5_BlendSubtractMinMax (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex    = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> PsoSub = MakeRenderPso (
    C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil,
    [] (MTLRenderPipelineColorAttachmentDescriptor *A) {
      A.blendingEnabled           = YES;
      A.sourceRGBBlendFactor      = MTLBlendFactorOne;
      A.destinationRGBBlendFactor = MTLBlendFactorOne;
      A.rgbBlendOperation         = MTLBlendOperationReverseSubtract; // dst - src
    },
    &Err);
  id<MTLRenderPipelineState> PsoMax = MakeRenderPso (
    C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil,
    [] (MTLRenderPipelineColorAttachmentDescriptor *A) {
      A.blendingEnabled           = YES;
      A.sourceRGBBlendFactor      = MTLBlendFactorOne;
      A.destinationRGBBlendFactor = MTLBlendFactorOne;
      A.rgbBlendOperation         = MTLBlendOperationMax;
    },
    &Err);
  if ((Tex == nil) || (PsoSub == nil) || (PsoMax == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.8, 0.6, 0.2, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  MTLScissorRect              ScL    = {0u, 0u, 32u, 64u};
  [Enc setScissorRect:ScL];
  const float SubCol[4] = {0.3f, 0.2f, 0.5f, 1.0f};
  DrawQuadSolid (Enc, PsoSub, SubCol);
  MTLScissorRect ScR = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:ScR];
  const float MaxCol[4] = {0.4f, 0.9f, 0.5f, 1.0f};
  DrawQuadSolid (Enc, PsoMax, MaxCol);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(32u * kSz + 16u) * 4u]; // dst-src=(0.5, 0.4, 0.0) -> BGRA=(0, 102, 128)
  const uint8_t *R = &Pix[(32u * kSz + 48u) * 4u]; // max=(0.8, 0.9, 0.5) -> BGRA=(128, 230, 204)
  if (!CheckU8Near (L[0], 0u, 3) || !CheckU8Near (L[1], 102u, 3) || !CheckU8Near (L[2], 128u, 3)) {
    return Fail ("revSub got=" + FmtPixel4 (L) + " exp=(0,102,128,*)");
  }
  if (!CheckU8Near (R[0], 128u, 3) || !CheckU8Near (R[1], 230u, 3) || !CheckU8Near (R[2], 204u, 3)) {
    return Fail ("max got=" + FmtPixel4 (R) + " exp=(128,230,204,*)");
  }
  return Ok ();
}

// ============================================================================
// Suite C: Rasterizer, Depth, Stencil, Scissor, Viewport
// ============================================================================

static TestResult
TestC1_ScissorRect (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  MTLScissorRect              Sc     = {16u, 16u, 32u, 32u};
  [Enc setScissorRect:Sc];
  const float Red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
  DrawQuadSolid (Enc, Pso, Red);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  for (uint32_t y = 0; y < kSz; ++y) {
    for (uint32_t x = 0; x < kSz; ++x) {
      bool           Inside = (x >= 16u) && (x < 48u) && (y >= 16u) && (y < 48u);
      const uint8_t *P      = &Pix[(y * kSz + x) * 4u];
      uint8_t        ExpB   = Inside ? 0u : 255u;
      uint8_t        ExpR   = Inside ? 255u : 0u;
      if (!CheckU8Near (P[0], ExpB, 2) || !CheckU8Near (P[2], ExpR, 2)) {
        char Buf[128];
        std::snprintf (Buf, sizeof (Buf), "mismatch at (%u,%u) inside=%d got=%s", x, y, Inside ? 1 : 0,
                       FmtPixel4 (P).c_str ());
        return Fail (Buf);
      }
    }
  }
  return Ok ();
}

static TestResult
TestC2_SubViewport (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  MTLViewport                 Vp     = {16.0, 8.0, 32.0, 24.0, 0.0, 1.0};
  [Enc setViewport:Vp];
  const float Green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
  DrawQuadSolid (Enc, Pso, Green);
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *In  = &Pix[(20u * kSz + 32u) * 4u]; // inside [16..48) x [8..32)
  const uint8_t *Out = &Pix[(48u * kSz + 32u) * 4u]; // outside (y=48)
  if (!CheckU8Near (In[1], 255u, 2) || !CheckU8Near (In[0], 0u, 2)) {
    return Fail ("inside viewport got=" + FmtPixel4 (In) + " exp green");
  }
  if (!CheckU8Near (Out[0], 255u, 2) || !CheckU8Near (Out[1], 0u, 2)) {
    return Fail ("outside viewport (Y-flip check) got=" + FmtPixel4 (Out) + " exp blue");
  }
  return Ok ();
}

static TestResult
TestC3_CullModeAndWinding (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  // Left half triangle: CCW in Metal NDC (+Y up): (-0.9,-0.8), (-0.1,-0.8), (-0.5, 0.8)
  // Right half triangle: CW in Metal NDC (+Y up): ( 0.1,-0.8), ( 0.5, 0.8), ( 0.9,-0.8)
  static const float kTris[6 * 4] = {
    -0.9f, -0.8f, 0.0f, 0.0f, -0.1f, -0.8f, 0.0f, 0.0f, -0.5f, 0.8f,  0.0f, 0.0f,
    0.1f,  -0.8f, 0.0f, 0.0f, 0.5f,  0.8f,  0.0f, 0.0f, 0.9f,  -0.8f, 0.0f, 0.0f,
  };
  const float Z[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
  const float Red[4] = {1.0f, 0.0f, 0.0f, 1.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 0.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setFrontFacingWinding:MTLWindingCounterClockwise];
  [Enc setCullMode:MTLCullModeBack];
  [Enc setVertexBytes:kTris length:sizeof (kTris) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:Red length:sizeof (Red) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(32u * kSz + 16u) * 4u]; // CCW -> kept (red)
  const uint8_t *R = &Pix[(32u * kSz + 48u) * 4u]; // CW  -> culled (black)
  if (!CheckU8Near (L[2], 255u, 2) || !CheckU8Near (R[2], 0u, 2)) {
    return Fail ("CCW=" + FmtPixel4 (L) + " (exp red) CW=" + FmtPixel4 (R) + " (exp black)");
  }
  return Ok ();
}

static TestResult
TestC4_Depth32FLess (const CtsCtx &C)
{
  std::string    Err;
  id<MTLTexture> Color = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLTexture> Depth = MakeTex2D (C.Dev, MTLPixelFormatDepth32Float, kSz, kSz, MTLTextureUsageRenderTarget);
  id<MTLRenderPipelineState> Pso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatDepth32Float,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLDepthStencilDescriptor *Dsd = [[MTLDepthStencilDescriptor alloc] init];
  Dsd.depthCompareFunction       = MTLCompareFunctionLess;
  Dsd.depthWriteEnabled          = YES;
  id<MTLDepthStencilState> Dss   = [C.Dev newDepthStencilStateWithDescriptor:Dsd];
  if ((Color == nil) || (Depth == nil) || (Pso == nil) || (Dss == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Color;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 0.0, 1.0);
  Rp.depthAttachment.texture         = Depth;
  Rp.depthAttachment.loadAction      = MTLLoadActionClear;
  Rp.depthAttachment.storeAction     = MTLStoreActionStore;
  Rp.depthAttachment.clearDepth      = 1.0;

  id<MTLRenderCommandEncoder> Enc      = [Cb renderCommandEncoderWithDescriptor:Rp];
  const float                 Green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
  const float                 Red[4]   = {1.0f, 0.0f, 0.0f, 1.0f};
  const float                 Blue[4]  = {0.0f, 0.0f, 1.0f, 1.0f};
  [Enc setDepthStencilState:Dss];
  DrawQuadSolid (Enc, Pso, Green, 0.5f);
  DrawQuadSolid (Enc, Pso, Red, 0.7f); // farther -> rejected
  MTLScissorRect ScR = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:ScR];
  DrawQuadSolid (Enc, Pso, Blue, 0.2f); // nearer on right -> accepted
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Color, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(32u * kSz + 16u) * 4u]; // green
  const uint8_t *R = &Pix[(32u * kSz + 48u) * 4u]; // blue
  if (!CheckU8Near (L[1], 255u, 2) || !CheckU8Near (L[2], 0u, 2)) {
    return Fail ("left got=" + FmtPixel4 (L) + " exp green (z=0.7 should fail)");
  }
  if (!CheckU8Near (R[0], 255u, 2) || !CheckU8Near (R[1], 0u, 2)) {
    return Fail ("right got=" + FmtPixel4 (R) + " exp blue (z=0.2 should pass)");
  }
  return Ok ();
}

static TestResult
TestC5_Depth24Stencil8Mask (const CtsCtx &C)
{
  std::string    Err;
  id<MTLTexture> Color = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLTexture> DsTex = MakeTex2D (C.Dev, MTLPixelFormatDepth24Unorm_Stencil8, kSz, kSz, MTLTextureUsageRenderTarget);
  // Pass 1: depth/stencil-only pipeline (fragmentFunction == nil), writes stencil 0x5A into center 32x32!
  id<MTLRenderPipelineState> PsoMask =
    MakeRenderPso (C, @"cts_quad_vs", nil, MTLPixelFormatInvalid, MTLPixelFormatDepth24Unorm_Stencil8,
                   MTLPixelFormatDepth24Unorm_Stencil8, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoCol =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatDepth24Unorm_Stencil8,
                   MTLPixelFormatDepth24Unorm_Stencil8, nil, nullptr, &Err);

  MTLStencilDescriptor *StWrite       = [[MTLStencilDescriptor alloc] init];
  StWrite.stencilCompareFunction      = MTLCompareFunctionAlways;
  StWrite.depthStencilPassOperation   = MTLStencilOperationReplace;
  StWrite.writeMask                   = 0xFFu;
  MTLDepthStencilDescriptor *DsdWrite = [[MTLDepthStencilDescriptor alloc] init];
  DsdWrite.frontFaceStencil           = StWrite;
  DsdWrite.backFaceStencil            = StWrite;
  id<MTLDepthStencilState> DssWrite   = [C.Dev newDepthStencilStateWithDescriptor:DsdWrite];

  MTLStencilDescriptor *StTest       = [[MTLStencilDescriptor alloc] init];
  StTest.stencilCompareFunction      = MTLCompareFunctionEqual;
  StTest.readMask                    = 0xFFu;
  MTLDepthStencilDescriptor *DsdTest = [[MTLDepthStencilDescriptor alloc] init];
  DsdTest.frontFaceStencil           = StTest;
  DsdTest.backFaceStencil            = StTest;
  id<MTLDepthStencilState> DssTest   = [C.Dev newDepthStencilStateWithDescriptor:DsdTest];
  if ((Color == nil) || (DsTex == nil) || (PsoMask == nil) || (PsoCol == nil) || (DssWrite == nil) ||
      (DssTest == nil)) {
    return Fail ("setup: " + Err);
  }

  id<MTLCommandBuffer> Cb = [C.Queue commandBuffer];
  {
    MTLRenderPassDescriptor *Rp       = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.depthAttachment.texture        = DsTex;
    Rp.depthAttachment.loadAction     = MTLLoadActionClear;
    Rp.depthAttachment.storeAction    = MTLStoreActionStore;
    Rp.depthAttachment.clearDepth     = 1.0;
    Rp.stencilAttachment.texture      = DsTex;
    Rp.stencilAttachment.loadAction   = MTLLoadActionClear;
    Rp.stencilAttachment.storeAction  = MTLStoreActionStore;
    Rp.stencilAttachment.clearStencil = 0u;
    id<MTLRenderCommandEncoder> Enc   = [Cb renderCommandEncoderWithDescriptor:Rp];
    const float                 Z[4]  = {0.5f, 0.0f, 0.0f, 0.0f};
    [Enc setRenderPipelineState:PsoMask];
    [Enc setDepthStencilState:DssWrite];
    [Enc setStencilReferenceValue:0x5Au];
    MTLScissorRect Sc = {16u, 16u, 32u, 32u};
    [Enc setScissorRect:Sc];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
  }
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = Color;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);
    Rp.depthAttachment.texture         = DsTex;
    Rp.depthAttachment.loadAction      = MTLLoadActionLoad;
    Rp.depthAttachment.storeAction     = MTLStoreActionStore;
    Rp.stencilAttachment.texture       = DsTex;
    Rp.stencilAttachment.loadAction    = MTLLoadActionLoad;
    Rp.stencilAttachment.storeAction   = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    const float                 Red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    [Enc setDepthStencilState:DssTest];
    [Enc setStencilReferenceValue:0x5Au];
    DrawQuadSolid (Enc, PsoCol, Red, 0.5f);
    [Enc endEncoding];
  }
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Color, Pix.data (), kSz, kSz, 4u);
  const uint8_t *Center = &Pix[(32u * kSz + 32u) * 4u]; // masked -> red
  const uint8_t *Corner = &Pix[(4u * kSz + 4u) * 4u];   // unmasked -> blue
  if (!CheckU8Near (Center[2], 255u, 2) || !CheckU8Near (Corner[0], 255u, 2) || !CheckU8Near (Corner[2], 0u, 2)) {
    return Fail ("center=" + FmtPixel4 (Center) + " (exp red) corner=" + FmtPixel4 (Corner) + " (exp blue)");
  }
  return Ok ();
}

static TestResult
TestC6_FrontFacingBuiltin (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_front_face_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  static const float kTris[6 * 4] = {
    -0.9f, -0.8f, 0.0f, 0.0f, -0.1f, -0.8f, 0.0f, 0.0f, -0.5f, 0.8f,  0.0f, 0.0f, // CCW
    0.1f,  -0.8f, 0.0f, 0.0f, 0.5f,  0.8f,  0.0f, 0.0f, 0.9f,  -0.8f, 0.0f, 0.0f, // CW
  };
  const float Z[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setFrontFacingWinding:MTLWindingCounterClockwise];
  [Enc setCullMode:MTLCullModeNone];
  [Enc setVertexBytes:kTris length:sizeof (kTris) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(32u * kSz + 16u) * 4u]; // front -> green
  const uint8_t *R = &Pix[(32u * kSz + 48u) * 4u]; // back  -> red
  if (!CheckU8Near (L[1], 255u, 2) || !CheckU8Near (R[2], 255u, 2)) {
    return Fail ("front(L)=" + FmtPixel4 (L) + " (exp green) back(R)=" + FmtPixel4 (R) + " (exp red)");
  }
  return Ok ();
}

// ============================================================================
// Suite D: Vertex Formats, Instancing, Primitives, Interpolation
// ============================================================================

static TestResult
TestD1_PackedVertexFormats (const CtsCtx &C)
{
  struct PackedVert {
    float    Pos[2];
    uint8_t  Col[4];
    int16_t  Uv[2];
    uint16_t Extra[2];
  };
  static_assert (sizeof (PackedVert) == 20u, "PackedVert size");

  MTLVertexDescriptor *Vd      = [MTLVertexDescriptor vertexDescriptor];
  Vd.attributes[0].format      = MTLVertexFormatFloat2;
  Vd.attributes[0].offset      = 0u;
  Vd.attributes[0].bufferIndex = 0u;
  Vd.attributes[1].format      = MTLVertexFormatUChar4Normalized;
  Vd.attributes[1].offset      = 8u;
  Vd.attributes[1].bufferIndex = 0u;
  Vd.attributes[2].format      = MTLVertexFormatShort2Normalized;
  Vd.attributes[2].offset      = 12u;
  Vd.attributes[2].bufferIndex = 0u;
  Vd.attributes[3].format      = MTLVertexFormatHalf2;
  Vd.attributes[3].offset      = 16u;
  Vd.attributes[3].bufferIndex = 0u;
  Vd.layouts[0].stride         = sizeof (PackedVert);
  Vd.layouts[0].stepFunction   = MTLVertexStepFunctionPerVertex;

  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_packed_attr_vs", @"cts_vcolor_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, Vd, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  uint16_t   H075     = FloatToFp16 (0.75f);
  PackedVert Verts[6] = {
    {{-1.0f, -1.0f}, {204u, 102u, 0u, 255u}, {16384, 0}, {H075, 0u}},
    {{1.0f, -1.0f}, {204u, 102u, 0u, 255u}, {16384, 0}, {H075, 0u}},
    {{1.0f, 1.0f}, {204u, 102u, 0u, 255u}, {16384, 0}, {H075, 0u}},
    {{-1.0f, -1.0f}, {204u, 102u, 0u, 255u}, {16384, 0}, {H075, 0u}},
    {{1.0f, 1.0f}, {204u, 102u, 0u, 255u}, {16384, 0}, {H075, 0u}},
    {{-1.0f, 1.0f}, {204u, 102u, 0u, 255u}, {16384, 0}, {H075, 0u}},
  };

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:Verts length:sizeof (Verts) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  // Expected RGBA = (204/255, 102/255, 0.5*0.5+0.5=0.75, 0.75) -> BGRA=(191, 102, 204, 191)
  if (!CheckU8Near (P[0], 191u, 3) || !CheckU8Near (P[1], 102u, 3) || !CheckU8Near (P[2], 204u, 3) ||
      !CheckU8Near (P[3], 191u, 3)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(191,102,204,191)");
  }
  return Ok ();
}

static TestResult
TestD2_InstancedPerInstance (const CtsCtx &C)
{
  struct InstData {
    float Rect[4];
    float Color[4];
  };
  MTLVertexDescriptor *Vd      = [MTLVertexDescriptor vertexDescriptor];
  Vd.attributes[0].format      = MTLVertexFormatFloat2;
  Vd.attributes[0].offset      = 0u;
  Vd.attributes[0].bufferIndex = 0u;
  Vd.layouts[0].stride         = sizeof (float) * 2u;
  Vd.layouts[0].stepFunction   = MTLVertexStepFunctionPerVertex;
  Vd.attributes[1].format      = MTLVertexFormatFloat4;
  Vd.attributes[1].offset      = 0u;
  Vd.attributes[1].bufferIndex = 1u;
  Vd.attributes[2].format      = MTLVertexFormatFloat4;
  Vd.attributes[2].offset      = 16u;
  Vd.attributes[2].bufferIndex = 1u;
  Vd.layouts[1].stride         = sizeof (InstData);
  Vd.layouts[1].stepFunction   = MTLVertexStepFunctionPerInstance;
  Vd.layouts[1].stepRate       = 1u;

  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_instanced_vs", @"cts_vcolor_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, Vd, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  static const float kUnitQuad[6 * 2] = {-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f};
  static const InstData kInsts[4]     = {
    {{-0.5f, 0.5f, 0.5f, 0.5f}, {1.0f, 0.0f, 0.0f, 1.0f}},  // TL red
    {{0.5f, 0.5f, 0.5f, 0.5f}, {0.0f, 1.0f, 0.0f, 1.0f}},   // TR green
    {{-0.5f, -0.5f, 0.5f, 0.5f}, {0.0f, 0.0f, 1.0f, 1.0f}}, // BL blue
    {{0.5f, -0.5f, 0.5f, 0.5f}, {1.0f, 1.0f, 0.0f, 1.0f}},  // BR yellow
  };

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kUnitQuad length:sizeof (kUnitQuad) atIndex:0u];
  [Enc setVertexBytes:kInsts length:sizeof (kInsts) atIndex:1u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u instanceCount:4u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *Tl = &Pix[(16u * kSz + 16u) * 4u];
  const uint8_t *Tr = &Pix[(16u * kSz + 48u) * 4u];
  const uint8_t *Bl = &Pix[(48u * kSz + 16u) * 4u];
  const uint8_t *Br = &Pix[(48u * kSz + 48u) * 4u];
  if (!CheckU8Near (Tl[2], 255u, 2) || !CheckU8Near (Tr[1], 255u, 2) || !CheckU8Near (Bl[0], 255u, 2) ||
      !CheckU8Near (Br[1], 255u, 2) || !CheckU8Near (Br[2], 255u, 2)) {
    return Fail ("TL=" + FmtPixel4 (Tl) + " TR=" + FmtPixel4 (Tr) + " BL=" + FmtPixel4 (Bl) + " BR=" + FmtPixel4 (Br));
  }
  return Ok ();
}

static TestResult
TestD3_PrimRestartU16 (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  // Two disjoint strips: left strip [-0.9..-0.5], right strip [0.5..0.9], separated by 0xFFFF restart!
  static const float kVerts[8 * 4] = {
    -0.9f, -0.8f, 0.0f, 0.0f, -0.5f, -0.8f, 0.0f, 0.0f, -0.9f, 0.8f, 0.0f, 0.0f, -0.5f, 0.8f, 0.0f, 0.0f,
    0.5f,  -0.8f, 0.0f, 0.0f, 0.9f,  -0.8f, 0.0f, 0.0f, 0.5f,  0.8f, 0.0f, 0.0f, 0.9f,  0.8f, 0.0f, 0.0f,
  };
  static const uint16_t kIdx[9] = {0u, 1u, 2u, 3u, 0xFFFFu, 4u, 5u, 6u, 7u};
  id<MTLBuffer> IdxBuf = [C.Dev newBufferWithBytes:kIdx length:sizeof (kIdx) options:MTLResourceStorageModeShared];
  const float   Z[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
  const float   Red[4] = {1.0f, 0.0f, 0.0f, 1.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kVerts length:sizeof (kVerts) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:Red length:sizeof (Red) atIndex:0u];
  [Enc drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                  indexCount:9u
                   indexType:MTLIndexTypeUInt16
                 indexBuffer:IdxBuf
           indexBufferOffset:0u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(32u * kSz + 10u) * 4u]; // red
  const uint8_t *M = &Pix[(32u * kSz + 32u) * 4u]; // MUST stay blue (no restart bridge!)
  const uint8_t *R = &Pix[(32u * kSz + 54u) * 4u]; // red
  if (!CheckU8Near (L[2], 255u, 2) || !CheckU8Near (M[0], 255u, 2) || !CheckU8Near (M[2], 0u, 2) ||
      !CheckU8Near (R[2], 255u, 2)) {
    return Fail ("L=" + FmtPixel4 (L) + " Mid=" + FmtPixel4 (M) + " (exp blue) R=" + FmtPixel4 (R));
  }
  return Ok ();
}

static TestResult
TestD4_IndexedU32BaseVertex (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  // First 2 dummy verts skipped via baseVertex=2; first 2 dummy indices skipped via offset=8.
  static const float kVerts[6 * 4] = {
    0.0f, 0.0f,  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, -1.0f, 0.0f, 0.0f,
    1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f,  0.0f, 0.0f,
  };
  static const uint32_t kIdx[8] = {0u, 0u, 0u, 1u, 2u, 0u, 2u, 3u};
  id<MTLBuffer> IdxBuf   = [C.Dev newBufferWithBytes:kIdx length:sizeof (kIdx) options:MTLResourceStorageModeShared];
  const float   Z[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
  const float   Green[4] = {0.0f, 1.0f, 0.0f, 1.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kVerts length:sizeof (kVerts) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:Green length:sizeof (Green) atIndex:0u];
  [Enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                  indexCount:6u
                   indexType:MTLIndexTypeUInt32
                 indexBuffer:IdxBuf
           indexBufferOffset:(2u * sizeof (uint32_t))
               instanceCount:1u
                  baseVertex:2
                baseInstance:0u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (P[1], 255u, 2)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp green");
  }
  return Ok ();
}

static TestResult
TestD5_FlatInterpolation (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Tex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_flat_vs", @"cts_flat_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Tex == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  static const float kPos[3 * 4] = {-1.0f, -1.0f, 0.0f, 0.0f, 3.0f, -1.0f, 0.0f, 0.0f, -1.0f, 3.0f, 0.0f, 0.0f};
  // Metal provoking vertex is the FIRST vertex (red); v1=green, v2=blue.
  static const float kCol[3 * 4] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Tex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kPos length:sizeof (kPos) atIndex:0u];
  [Enc setVertexBytes:kCol length:sizeof (kCol) atIndex:1u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:3u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Tex, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (P[2], 255u, 2) || !CheckU8Near (P[1], 0u, 2) || !CheckU8Near (P[0], 0u, 2)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp flat provoking red (0,0,255,255)");
  }
  return Ok ();
}

// ============================================================================
// Suite E: Texture Sampling, Samplers, Views, Blits, Mipmaps
// ============================================================================

static TestResult
TestE1_SamplerNearestVsLinear (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Src = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 2u, 2u, MTLTextureUsageShaderRead);
  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *SdN = [[MTLSamplerDescriptor alloc] init];
  SdN.minFilter                  = MTLSamplerMinMagFilterNearest;
  SdN.magFilter                  = MTLSamplerMinMagFilterNearest;
  MTLSamplerDescriptor *SdL      = [[MTLSamplerDescriptor alloc] init];
  SdL.minFilter                  = MTLSamplerMinMagFilterLinear;
  SdL.magFilter                  = MTLSamplerMinMagFilterLinear;
  id<MTLSamplerState> SampN      = [C.Dev newSamplerStateWithDescriptor:SdN];
  id<MTLSamplerState> SampL      = [C.Dev newSamplerStateWithDescriptor:SdL];
  if ((Src == nil) || (Dst == nil) || (Pso == nil) || (SampN == nil) || (SampL == nil)) {
    return Fail ("setup: " + Err);
  }

  // 2x2 BGRA: (0,0)=black, (1,0)=white, (0,1)=white, (1,1)=black -> center linear avg = 128!
  const uint8_t Grid[16] = {
    0u, 0u, 0u, 255u, 255u, 255u, 255u, 255u, 255u, 255u, 255u, 255u, 0u, 0u, 0u, 255u,
  };
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, 2u, 2u) mipmapLevel:0u withBytes:Grid bytesPerRow:8u];

  // Sample exact UV (0.5, 0.5) across the whole quad.
  static const float kMidQuad[6 * 4] = {
    -1.0f, -1.0f, 0.5f, 0.5f, 1.0f, -1.0f, 0.5f, 0.5f, 1.0f,  1.0f, 0.5f, 0.5f,
    -1.0f, -1.0f, 0.5f, 0.5f, 1.0f, 1.0f,  0.5f, 0.5f, -1.0f, 1.0f, 0.5f, 0.5f,
  };
  const float Z[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kMidQuad length:sizeof (kMidQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:Src atIndex:0u];
  MTLScissorRect ScL = {0u, 0u, 32u, 64u};
  [Enc setScissorRect:ScL];
  [Enc setFragmentSamplerState:SampN atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  MTLScissorRect ScR = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:ScR];
  [Enc setFragmentSamplerState:SampL atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *N = &Pix[(32u * kSz + 16u) * 4u];
  const uint8_t *L = &Pix[(32u * kSz + 48u) * 4u];
  if (!((N[0] == 0u) || (N[0] == 255u))) {
    return Fail ("nearest got=" + FmtPixel4 (N) + " exp 0 or 255");
  }
  if (!CheckU8Near (L[0], 128u, 4)) {
    return Fail ("linear got=" + FmtPixel4 (L) + " exp ~128");
  }
  return Ok ();
}

static TestResult
TestE2_SamplerAddressModes (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Src = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 2u, 1u, MTLTextureUsageShaderRead);
  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Src == nil) || (Dst == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  // 2x1: left=red (0,0,255,255), right=green (0,255,0,255)
  const uint8_t Strip[8] = {0u, 0u, 255u, 255u, 0u, 255u, 0u, 255u};
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, 2u, 1u) mipmapLevel:0u withBytes:Strip bytesPerRow:8u];

  auto MakeSamp = [&] (MTLSamplerAddressMode Mode) {
    MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
    Sd.minFilter             = MTLSamplerMinMagFilterNearest;
    Sd.magFilter             = MTLSamplerMinMagFilterNearest;
    Sd.sAddressMode          = Mode;
    Sd.tAddressMode          = Mode;
    return [C.Dev newSamplerStateWithDescriptor:Sd];
  };
  id<MTLSamplerState> SClampEdge = MakeSamp (MTLSamplerAddressModeClampToEdge);
  id<MTLSamplerState> SClampZero = MakeSamp (MTLSamplerAddressModeClampToZero);
  id<MTLSamplerState> SRepeat    = MakeSamp (MTLSamplerAddressModeRepeat);
  id<MTLSamplerState> SMirror    = MakeSamp (MTLSamplerAddressModeMirrorRepeat);

  // Sample at u = -0.25, v = 0.5:
  // ClampToEdge -> u=0 -> red; ClampToZero -> (0,0,0,0); Repeat -> u=0.75 -> green; Mirror -> u=0.25 -> red.
  static const float kQuad[6 * 4] = {
    -1.0f, -1.0f, -0.25f, 0.5f, 1.0f, -1.0f, -0.25f, 0.5f, 1.0f,  1.0f, -0.25f, 0.5f,
    -1.0f, -1.0f, -0.25f, 0.5f, 1.0f, 1.0f,  -0.25f, 0.5f, -1.0f, 1.0f, -0.25f, 0.5f,
  };
  const float Z[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kQuad length:sizeof (kQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:Src atIndex:0u];

  id<MTLSamplerState> Samps[4] = {SClampEdge, SClampZero, SRepeat, SMirror};
  for (uint32_t i = 0; i < 4u; ++i) {
    MTLScissorRect Sc = {i * 16u, 0u, 16u, 64u};
    [Enc setScissorRect:Sc];
    [Enc setFragmentSamplerState:Samps[i] atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  }
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P0 = &Pix[(32u * kSz + 8u) * 4u];  // ClampEdge -> red
  const uint8_t *P1 = &Pix[(32u * kSz + 24u) * 4u]; // ClampZero -> 0,0,0,0
  const uint8_t *P2 = &Pix[(32u * kSz + 40u) * 4u]; // Repeat -> green
  const uint8_t *P3 = &Pix[(32u * kSz + 56u) * 4u]; // Mirror -> red
  if (!CheckU8Near (P0[2], 255u, 2) || !CheckU8Near (P1[0], 0u, 2) || !CheckU8Near (P1[1], 0u, 2) ||
      !CheckU8Near (P1[2], 0u, 2) || !CheckU8Near (P1[3], 0u, 2) || !CheckU8Near (P2[1], 255u, 2) ||
      !CheckU8Near (P3[2], 255u, 2)) {
    return Fail ("edge=" + FmtPixel4 (P0) + " zero=" + FmtPixel4 (P1) + " rep=" + FmtPixel4 (P2) +
                 " mir=" + FmtPixel4 (P3));
  }
  return Ok ();
}

static TestResult
TestE3_TextureViewSwizzle (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Src  = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 4u, 4u, MTLTextureUsageShaderRead);
  id<MTLTexture>             Dst  = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso  = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                   MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd   = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        Samp = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((Src == nil) || (Dst == nil) || (Pso == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  // Fill Src with RGBA = (200, 100, 50, 25) -> BGRA bytes = (50, 100, 200, 25).
  std::vector<uint8_t> Data (4u * 4u * 4u, 0u);
  for (size_t i = 0; i < 16u; ++i) {
    Data[i * 4u + 0u] = 50u;
    Data[i * 4u + 1u] = 100u;
    Data[i * 4u + 2u] = 200u;
    Data[i * 4u + 3u] = 25u;
  }
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, 4u, 4u) mipmapLevel:0u withBytes:Data.data () bytesPerRow:16u];

  MTLTextureSwizzleChannels Swiz = MTLTextureSwizzleChannelsMake (MTLTextureSwizzleBlue, MTLTextureSwizzleGreen,
                                                                  MTLTextureSwizzleRed, MTLTextureSwizzleOne);
  id<MTLTexture>            View = [Src newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                          textureType:MTLTextureType2D
                                                               levels:NSMakeRange (0u, 1u)
                                                               slices:NSMakeRange (0u, 1u)
                                                              swizzle:Swiz];
  if (View == nil) {
    return Fail ("newTextureView returned nil");
  }

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:View atIndex:0u];
  [Enc setFragmentSamplerState:Samp atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  // Swizzled RGBA = (50, 100, 200, 255) -> BGRA = (200, 100, 50, 255)
  if (!CheckU8Near (P[0], 200u, 3) || !CheckU8Near (P[1], 100u, 3) || !CheckU8Near (P[2], 50u, 3) ||
      !CheckU8Near (P[3], 255u, 3)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(200,100,50,255)");
  }
  return Ok ();
}

static TestResult
TestE4_TextureReadOffset (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Src = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz, MTLTextureUsageShaderRead);
  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_read_off_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Src == nil) || (Dst == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  std::vector<uint8_t> SrcData (kSz * kSz * 4u, 0u);
  for (uint32_t y = 0; y < kSz; ++y) {
    for (uint32_t x = 0; x < kSz; ++x) {
      size_t O       = (y * kSz + x) * 4u;
      SrcData[O + 0] = static_cast<uint8_t> (x * 4u);
      SrcData[O + 1] = static_cast<uint8_t> (y * 4u);
      SrcData[O + 2] = 128u;
      SrcData[O + 3] = 255u;
    }
  }
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, kSz, kSz)
         mipmapLevel:0u
           withBytes:SrcData.data ()
         bytesPerRow:(kSz * 4u)];

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t           Off[4]    = {3u, 5u, 0u, 0u};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:Src atIndex:0u];
  [Enc setFragmentBytes:Off length:sizeof (Off) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  // Pixel (10, 12) should read Src(13, 17) = BGRA(52, 68, 128, 255)
  const uint8_t *P = &Pix[(12u * kSz + 10u) * 4u];
  if (!CheckU8Near (P[0], 52u, 2) || !CheckU8Near (P[1], 68u, 2) || !CheckU8Near (P[2], 128u, 2)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp=(52,68,128,255)");
  }
  return Ok ();
}

static TestResult
TestE5_BlitSubRectSliceFill4 (const CtsCtx &C)
{
  std::string    Err;
  id<MTLTexture> Src = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz,
                                  MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, 1u, 2u);
  id<MTLTexture> Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLBuffer>  Buf = [C.Dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
  if ((Src == nil) || (Dst == nil) || (Buf == nil)) {
    return Fail ("setup failed");
  }

  std::vector<uint8_t> S0 (kSz * kSz * 4u, 0x11u);
  std::vector<uint8_t> S1 (kSz * kSz * 4u, 0xAAu);
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, kSz, kSz)
         mipmapLevel:0u
               slice:0u
           withBytes:S0.data ()
         bytesPerRow:(kSz * 4u)
       bytesPerImage:(kSz * kSz * 4u)];
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, kSz, kSz)
         mipmapLevel:0u
               slice:1u
           withBytes:S1.data ()
         bytesPerRow:(kSz * 4u)
       bytesPerImage:(kSz * kSz * 4u)];

  std::vector<uint8_t> Zero (kSz * kSz * 4u, 0u);
  [Dst replaceRegion:MTLRegionMake2D (0u, 0u, kSz, kSz) mipmapLevel:0u withBytes:Zero.data () bytesPerRow:(kSz * 4u)];

  id<MTLCommandBuffer>      Cb  = [C.Queue commandBuffer];
  id<MTLBlitCommandEncoder> Blt = [Cb blitCommandEncoder];
  [Blt copyFromTexture:Src
           sourceSlice:1u
           sourceLevel:0u
          sourceOrigin:MTLOriginMake (8u, 8u, 0u)
            sourceSize:MTLSizeMake (16u, 16u, 1u)
             toTexture:Dst
      destinationSlice:0u
      destinationLevel:0u
     destinationOrigin:MTLOriginMake (20u, 20u, 0u)];
  [Blt fillBuffer:Buf range:NSMakeRange (0u, 64u) value:0x5Cu];
  [Blt endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *In  = &Pix[(24u * kSz + 24u) * 4u]; // 0xAA
  const uint8_t *Out = &Pix[(4u * kSz + 4u) * 4u];   // 0x00
  const auto    *Bp  = static_cast<const uint8_t *> (Buf.contents);
  if ((In[0] != 0xAAu) || (Out[0] != 0u) || (Bp[0] != 0x5Cu) || (Bp[63] != 0x5Cu)) {
    char Msg[128];
    std::snprintf (Msg, sizeof (Msg), "in=0x%02x (exp 0xAA) out=0x%02x (exp 0) buf=0x%02x", In[0], Out[0], Bp[0]);
    return Fail (Msg);
  }
  return Ok ();
}

static TestResult
TestE6_MipmapExplicitLod (const CtsCtx &C)
{
  std::string    Err;
  id<MTLTexture> MipTex          = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 32u, 32u, MTLTextureUsageShaderRead, 2u);
  id<MTLTexture> Dst             = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_lod_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd  = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter                   = MTLSamplerMinMagFilterNearest;
  Sd.magFilter                   = MTLSamplerMinMagFilterNearest;
  Sd.mipFilter                   = MTLSamplerMipFilterNearest;
  id<MTLSamplerState> Samp       = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((MipTex == nil) || (Dst == nil) || (Pso == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  std::vector<uint8_t> L0 (32u * 32u * 4u, 0u);
  std::vector<uint8_t> L1 (16u * 16u * 4u, 0u);
  for (size_t i = 0; i < 32u * 32u; ++i) {
    L0[i * 4u + 2u] = 255u;
    L0[i * 4u + 3u] = 255u; // red
  }
  for (size_t i = 0; i < 16u * 16u; ++i) {
    L1[i * 4u + 1u] = 255u;
    L1[i * 4u + 3u] = 255u; // green
  }
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 32u, 32u) mipmapLevel:0u withBytes:L0.data () bytesPerRow:(32u * 4u)];
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u) mipmapLevel:1u withBytes:L1.data () bytesPerRow:(16u * 4u)];

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Lod0[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Lod1[4]   = {1.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:MipTex atIndex:0u];
  [Enc setFragmentSamplerState:Samp atIndex:0u];
  MTLScissorRect ScL = {0u, 0u, 32u, 64u};
  [Enc setScissorRect:ScL];
  [Enc setFragmentBytes:Lod0 length:sizeof (Lod0) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  MTLScissorRect ScR = {32u, 0u, 32u, 64u};
  [Enc setScissorRect:ScR];
  [Enc setFragmentBytes:Lod1 length:sizeof (Lod1) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P0 = &Pix[(32u * kSz + 16u) * 4u]; // lod 0 -> red
  const uint8_t *P1 = &Pix[(32u * kSz + 48u) * 4u]; // lod 1 -> green
  if (!CheckU8Near (P0[2], 255u, 2) || !CheckU8Near (P1[1], 255u, 2)) {
    return Fail ("lod0=" + FmtPixel4 (P0) + " (exp red) lod1=" + FmtPixel4 (P1) + " (exp green)");
  }
  return Ok ();
}

// ============================================================================
// Suite F: Compute, Threadgroup Memory, Cross-Pass Sync
// ============================================================================

static TestResult
TestF1_ComputeNonMultipleGrid (const CtsCtx &C)
{
  NSError                    *Err = nil;
  id<MTLFunction>             Fn  = [C.Lib newFunctionWithName:@"cts_non_mult_cs"];
  id<MTLComputePipelineState> Pso = [C.Dev newComputePipelineStateWithFunction:Fn error:&Err];
  if (Pso == nil) {
    return Fail ("PSO failed");
  }

  constexpr uint32_t kW  = 37u;
  constexpr uint32_t kH  = 19u;
  id<MTLBuffer>      Buf = [C.Dev newBufferWithLength:((kW * kH + 4u) * sizeof (uint32_t))
                                              options:MTLResourceStorageModeShared];
  auto              *Ptr = static_cast<uint32_t *> (Buf.contents);
  std::memset (Ptr, 0xEE, (kW * kH + 4u) * sizeof (uint32_t));

  const uint32_t               Dims[4] = {kW, kH, 0u, 0u};
  id<MTLCommandBuffer>         Cb      = [C.Queue commandBuffer];
  id<MTLComputeCommandEncoder> Enc     = [Cb computeCommandEncoder];
  [Enc setComputePipelineState:Pso];
  [Enc setBuffer:Buf offset:0u atIndex:0u];
  [Enc setBytes:Dims length:sizeof (Dims) atIndex:1u];
  [Enc dispatchThreads:MTLSizeMake (kW, kH, 1u) threadsPerThreadgroup:MTLSizeMake (8u, 8u, 1u)];
  [Enc endEncoding];
  std::string SubErr;
  if (!SubmitAndWait (Cb, &SubErr)) {
    return Fail (SubErr);
  }

  for (uint32_t y = 0; y < kH; ++y) {
    for (uint32_t x = 0; x < kW; ++x) {
      uint32_t Exp = (y << 16u) | x;
      if (Ptr[y * kW + x] != Exp) {
        char Msg[128];
        std::snprintf (Msg, sizeof (Msg), "cell(%u,%u) got=0x%x exp=0x%x", x, y, Ptr[y * kW + x], Exp);
        return Fail (Msg);
      }
    }
  }
  if ((Ptr[kW * kH] != kW) || (Ptr[kW * kH + 1u] != kH)) {
    char Msg[128];
    std::snprintf (Msg, sizeof (Msg), "threads_per_grid got=(%u,%u) exp=(%u,%u)", Ptr[kW * kH], Ptr[kW * kH + 1u], kW,
                   kH);
    return Fail (Msg);
  }
  return Ok ();
}

static TestResult
TestF2_ComputeThreadgroupBarrier (const CtsCtx &C)
{
  NSError                    *Err = nil;
  id<MTLFunction>             Fn  = [C.Lib newFunctionWithName:@"cts_tg_blur_cs"];
  id<MTLComputePipelineState> Pso = [C.Dev newComputePipelineStateWithFunction:Fn error:&Err];
  if (Pso == nil) {
    return Fail ("PSO failed");
  }

  constexpr uint32_t kN  = 256u;
  id<MTLBuffer>      In  = [C.Dev newBufferWithLength:(kN * sizeof (float)) options:MTLResourceStorageModeShared];
  id<MTLBuffer>      Out = [C.Dev newBufferWithLength:(kN * sizeof (float)) options:MTLResourceStorageModeShared];
  auto              *Ip  = static_cast<float *> (In.contents);
  auto              *Op  = static_cast<float *> (Out.contents);
  for (uint32_t i = 0; i < kN; ++i) {
    Ip[i] = static_cast<float> ((i * 7u) % 23u);
    Op[i] = -999.0f;
  }

  id<MTLCommandBuffer>         Cb  = [C.Queue commandBuffer];
  id<MTLComputeCommandEncoder> Enc = [Cb computeCommandEncoder];
  [Enc setComputePipelineState:Pso];
  [Enc setBuffer:In offset:0u atIndex:0u];
  [Enc setBuffer:Out offset:0u atIndex:1u];
  [Enc dispatchThreadgroups:MTLSizeMake (kN / 64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake (64u, 1u, 1u)];
  [Enc endEncoding];
  std::string SubErr;
  if (!SubmitAndWait (Cb, &SubErr)) {
    return Fail (SubErr);
  }

  for (uint32_t i = 0; i < kN; ++i) {
    uint32_t Base = (i / 64u) * 64u;
    uint32_t Lid  = i % 64u;
    uint32_t Prev = Base + ((Lid > 0u) ? (Lid - 1u) : 0u);
    uint32_t Next = Base + ((Lid < 63u) ? (Lid + 1u) : 63u);
    float    Exp  = (Ip[Prev] + Ip[i] * 2.0f + Ip[Next]) * 0.25f;
    if (std::fabs (Op[i] - Exp) > 1e-3f) {
      char Msg[128];
      std::snprintf (Msg, sizeof (Msg), "idx=%u got=%.3f exp=%.3f", i, Op[i], Exp);
      return Fail (Msg);
    }
  }
  return Ok ();
}

static TestResult
TestF3_SyncRenderToSampleChain (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             TexA = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLTexture>             TexB = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLTexture>             TexC = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> PsoS = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                   MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoA = MakeRenderPso (C, @"cts_quad_vs", @"cts_add_channel_fs", MTLPixelFormatBGRA8Unorm,
                                                   MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd   = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        Samp = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((TexA == nil) || (TexB == nil) || (TexC == nil) || (PsoS == nil) || (PsoA == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  // All 3 passes in ONE command buffer: A=red -> B=A+green -> C=B+blue => C must be white (255,255,255,255)!
  const float          Z[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
  const float          Red[4]  = {1.0f, 0.0f, 0.0f, 1.0f};
  const float          AddG[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  const float          AddB[4] = {0.0f, 0.0f, 1.0f, 0.0f};
  id<MTLCommandBuffer> Cb      = [C.Queue commandBuffer];
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = TexA;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    DrawQuadSolid (Enc, PsoS, Red);
    [Enc endEncoding];
  }
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = TexB;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    [Enc setRenderPipelineState:PsoA];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc setFragmentTexture:TexA atIndex:0u];
    [Enc setFragmentSamplerState:Samp atIndex:0u];
    [Enc setFragmentBytes:AddG length:sizeof (AddG) atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
  }
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = TexC;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    [Enc setRenderPipelineState:PsoA];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc setFragmentTexture:TexB atIndex:0u];
    [Enc setFragmentSamplerState:Samp atIndex:0u];
    [Enc setFragmentBytes:AddB length:sizeof (AddB) atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
  }
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (TexC, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (P[0], 255u, 2) || !CheckU8Near (P[1], 255u, 2) || !CheckU8Near (P[2], 255u, 2)) {
    return Fail ("got=" + FmtPixel4 (P) + " exp white (255,255,255,255)");
  }
  return Ok ();
}

static TestResult
TestF4_SyncComputeRenderCompute (const CtsCtx &C)
{
  NSError                    *NsErr = nil;
  std::string                 Err;
  id<MTLTexture>              TexA = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLTexture>              TexB = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLBuffer>               OutB = [C.Dev newBufferWithLength:(kSz * kSz * 4u * sizeof (float))
                                                        options:MTLResourceStorageModeShared];
  id<MTLComputePipelineState> PsoW =
    [C.Dev newComputePipelineStateWithFunction:[C.Lib newFunctionWithName:@"cts_write_tex_cs"] error:&NsErr];
  id<MTLRenderPipelineState>  PsoR = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                    MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLComputePipelineState> PsoRd =
    [C.Dev newComputePipelineStateWithFunction:[C.Lib newFunctionWithName:@"cts_read_tex_cs"] error:&NsErr];
  MTLSamplerDescriptor *Sd   = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>   Samp = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((TexA == nil) || (TexB == nil) || (OutB == nil) || (PsoW == nil) || (PsoR == nil) || (PsoRd == nil) ||
      (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  const float          Z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer> Cb   = [C.Queue commandBuffer];
  {
    id<MTLComputeCommandEncoder> Enc = [Cb computeCommandEncoder];
    [Enc setComputePipelineState:PsoW];
    [Enc setTexture:TexA atIndex:0u];
    [Enc dispatchThreadgroups:MTLSizeMake (kSz / 8u, kSz / 8u, 1u) threadsPerThreadgroup:MTLSizeMake (8u, 8u, 1u)];
    [Enc endEncoding];
  }
  {
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = TexB;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    [Enc setRenderPipelineState:PsoR];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc setFragmentTexture:TexA atIndex:0u];
    [Enc setFragmentSamplerState:Samp atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
  }
  {
    id<MTLComputeCommandEncoder> Enc = [Cb computeCommandEncoder];
    [Enc setComputePipelineState:PsoRd];
    [Enc setTexture:TexB atIndex:0u];
    [Enc setBuffer:OutB offset:0u atIndex:0u];
    [Enc dispatchThreadgroups:MTLSizeMake (kSz / 8u, kSz / 8u, 1u) threadsPerThreadgroup:MTLSizeMake (8u, 8u, 1u)];
    [Enc endEncoding];
  }
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  const auto  *F    = static_cast<const float *> (OutB.contents);
  const float *P    = &F[(32u * kSz + 32u) * 4u];
  float        ExpR = 32.0f / 63.0f;
  float        ExpG = 32.0f / 63.0f;
  if ((std::fabs (P[0] - ExpR) > 0.05f) || (std::fabs (P[1] - ExpG) > 0.05f) || (std::fabs (P[2] - 0.5f) > 0.05f)) {
    char Msg[128];
    std::snprintf (Msg, sizeof (Msg), "got=(%.3f,%.3f,%.3f,%.3f) exp=(%.3f,%.3f,0.500,1.000)", P[0], P[1], P[2], P[3],
                   ExpR, ExpG);
    return Fail (Msg);
  }
  return Ok ();
}

// ============================================================================
// Suite G: CoreImage GPU-vs-CPU Golden Reference Verification
// ============================================================================

static TestResult
CompareCoreImageGpuVsCpu (const CtsCtx &C, CIImage *Img, uint32_t W, uint32_t H, int MaxTol, double MeanTol)
{
  CGColorSpaceRef Cs     = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
  CIContext      *GpuCtx = [CIContext contextWithMTLDevice:C.Dev
                                                   options:@{
                                                     kCIContextWorkingColorSpace : (__bridge id)Cs,
                                                     kCIContextOutputColorSpace : (__bridge id)Cs,
                                                   }];
  CIContext      *CpuCtx = [CIContext contextWithOptions:@{
    kCIContextUseSoftwareRenderer : @YES,
    kCIContextWorkingColorSpace : (__bridge id)Cs,
    kCIContextOutputColorSpace : (__bridge id)Cs,
  }];
  if ((GpuCtx == nil) || (CpuCtx == nil) || (Img == nil)) {
    CGColorSpaceRelease (Cs);
    return Fail ("CIContext or CIImage creation failed");
  }

  std::vector<uint8_t> GpuPix (W * H * 4u, 0u);
  std::vector<uint8_t> CpuPix (W * H * 4u, 0u);
  CGRect               Bounds = CGRectMake (0.0, 0.0, W, H);
  [GpuCtx render:Img toBitmap:GpuPix.data () rowBytes:(W * 4u) bounds:Bounds format:kCIFormatRGBA8 colorSpace:Cs];
  [CpuCtx render:Img toBitmap:CpuPix.data () rowBytes:(W * 4u) bounds:Bounds format:kCIFormatRGBA8 colorSpace:Cs];
  CGColorSpaceRelease (Cs);

  int      MaxDiff     = 0;
  uint64_t SumDiff     = 0ULL;
  uint64_t GpuNonZeroA = 0ULL;
  uint64_t CpuNonZeroA = 0ULL;
  uint32_t WorstX      = 0u;
  uint32_t WorstY      = 0u;
  uint32_t WorstOff    = 0u;
  size_t   TotalChan   = static_cast<size_t> (W) * H * 4u;
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      size_t O = (y * W + x) * 4u;
      if (GpuPix[O + 3u] != 0u) {
        ++GpuNonZeroA;
      }
      if (CpuPix[O + 3u] != 0u) {
        ++CpuNonZeroA;
      }
      for (size_t c = 0; c < 4u; ++c) {
        int D = std::abs (static_cast<int> (GpuPix[O + c]) - static_cast<int> (CpuPix[O + c]));
        SumDiff += static_cast<uint64_t> (D);
        if (D > MaxDiff) {
          MaxDiff  = D;
          WorstX   = x;
          WorstY   = y;
          WorstOff = static_cast<uint32_t> (O);
        }
      }
    }
  }
  double MeanDiff  = static_cast<double> (SumDiff) / static_cast<double> (TotalChan);
  size_t CenterOff = ((H / 2u) * W + (W / 2u)) * 4u;
  char   Summary[192];
  std::snprintf (Summary, sizeof (Summary), "maxDiff=%d meanDiff=%.2f worst@(%u,%u) gpu=%s cpu=%s center=%s", MaxDiff,
                 MeanDiff, WorstX, WorstY, FmtPixel4 (&GpuPix[WorstOff]).c_str (),
                 FmtPixel4 (&CpuPix[WorstOff]).c_str (), FmtPixel4 (&GpuPix[CenterOff]).c_str ());
  if ((GpuNonZeroA == 0ULL) || (CpuNonZeroA == 0ULL)) {
    return Fail (std::string ("blank output ") + Summary);
  }
  if ((MaxDiff > MaxTol) || (MeanDiff > MeanTol)) {
    return Fail (Summary);
  }
  return Ok (Summary);
}

static TestResult
TestG1_CoreImageGaussianBlur (const CtsCtx &C)
{
  CIImage *Bg = [CIImage imageWithColor:[CIColor colorWithRed:0.15 green:0.25 blue:0.45 alpha:1.0]];
  CIImage *Box =
    [[CIImage imageWithColor:[CIColor colorWithRed:1.0 green:0.8 blue:0.2
                                             alpha:1.0]] imageByCroppingToRect:CGRectMake (24.0, 24.0, 80.0, 80.0)];
  CIImage  *Comp = [[Box imageByCompositingOverImage:Bg] imageByCroppingToRect:CGRectMake (0.0, 0.0, 128.0, 128.0)];
  CIFilter *Blur = [CIFilter filterWithName:@"CIGaussianBlur"];
  [Blur setValue:[Comp imageByClampingToExtent] forKey:kCIInputImageKey];
  [Blur setValue:@6.0 forKey:kCIInputRadiusKey];
  CIImage *Out = [Blur.outputImage imageByCroppingToRect:CGRectMake (0.0, 0.0, 128.0, 128.0)];
  return CompareCoreImageGpuVsCpu (C, Out, 128u, 128u, 12, 2.0);
}

static TestResult
TestG2_CoreImageRoundedRectComposite (const CtsCtx &C)
{
  CIImage *Bg =
    [[CIImage imageWithColor:[CIColor colorWithRed:0.1 green:0.2 blue:0.35
                                             alpha:1.0]] imageByCroppingToRect:CGRectMake (0.0, 0.0, 128.0, 128.0)];
  CIFilter *Rr = [CIFilter filterWithName:@"CIRoundedRectangleGenerator"];
  if (Rr == nil) {
    return Fail ("CIRoundedRectangleGenerator unavailable");
  }
  [Rr setValue:[CIVector vectorWithCGRect:CGRectMake (16.0, 16.0, 96.0, 96.0)] forKey:@"inputExtent"];
  [Rr setValue:@20.0 forKey:@"inputRadius"];
  [Rr setValue:[CIColor colorWithRed:0.95 green:0.95 blue:0.98 alpha:0.85] forKey:@"inputColor"];
  CIImage *Comp =
    [[Rr.outputImage imageByCompositingOverImage:Bg] imageByCroppingToRect:CGRectMake (0.0, 0.0, 128.0, 128.0)];
  return CompareCoreImageGpuVsCpu (C, Comp, 128u, 128u, 12, 2.0);
}

static TestResult
TestG3_CoreImageAffineColorMatrix (const CtsCtx &C)
{
  CIFilter *Chk = [CIFilter filterWithName:@"CICheckerboardGenerator"];
  [Chk setValue:[CIVector vectorWithX:0.0 Y:0.0] forKey:@"inputCenter"];
  [Chk setValue:[CIColor colorWithRed:0.9 green:0.3 blue:0.2 alpha:1.0] forKey:@"inputColor0"];
  [Chk setValue:[CIColor colorWithRed:0.2 green:0.7 blue:0.9 alpha:1.0] forKey:@"inputColor1"];
  [Chk setValue:@16.0 forKey:@"inputWidth"];
  CIImage          *Base = [Chk.outputImage imageByCroppingToRect:CGRectMake (0.0, 0.0, 128.0, 128.0)];
  CGAffineTransform Xf   = CGAffineTransformRotate (CGAffineTransformMakeScale (0.85, 0.85), 0.35);
  CIImage          *Rot  = [Base imageByApplyingTransform:Xf];
  CIFilter         *Mat  = [CIFilter filterWithName:@"CIColorMatrix"];
  [Mat setValue:Rot forKey:kCIInputImageKey];
  [Mat setValue:[CIVector vectorWithX:0.8 Y:0.2 Z:0.0 W:0.0] forKey:@"inputRVector"];
  [Mat setValue:[CIVector vectorWithX:0.0 Y:0.9 Z:0.1 W:0.0] forKey:@"inputGVector"];
  [Mat setValue:[CIVector vectorWithX:0.1 Y:0.0 Z:0.8 W:0.0] forKey:@"inputBVector"];
  CIImage *Out = [Mat.outputImage imageByCroppingToRect:CGRectMake (0.0, 0.0, 128.0, 128.0)];
  return CompareCoreImageGpuVsCpu (C, Out, 128u, 128u, 14, 2.5);
}

} // namespace

int
main (int argc, const char *argv[])
{
  @autoreleasepool {
    std::string FilterSuite;
    bool        Verbose = false;
    for (int i = 1; i < argc; ++i) {
      if ((std::strcmp (argv[i], "--suite") == 0) && (i + 1 < argc)) {
        FilterSuite = argv[++i];
      } else if (std::strcmp (argv[i], "--verbose") == 0) {
        Verbose = true;
      }
    }

    CtsCtx C;
    C.Verb = Verbose;
    C.Dev  = MTLCreateSystemDefaultDevice ();
    if (C.Dev == nil) {
      fprintf (stderr, "FATAL: MTLCreateSystemDefaultDevice() returned nil\n");
      return 2;
    }
    C.Queue = [C.Dev newCommandQueue];
    if (C.Queue == nil) {
      fprintf (stderr, "FATAL: newCommandQueue returned nil\n");
      return 2;
    }

    dispatch_data_t LibData =
      dispatch_data_create (kCtsMetallibData, sizeof (kCtsMetallibData), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *LibErr = nil;
    C.Lib           = [C.Dev newLibraryWithData:LibData error:&LibErr];
    if (C.Lib == nil) {
      fprintf (stderr, "FATAL: newLibraryWithData failed: %s\n",
               LibErr ? [[LibErr localizedDescription] UTF8String] : "unknown");
      return 2;
    }

    printf ("=== AcAdrenoMetal CTS (device=\"%s\" reg=0x%llx) ===\n", [C.Dev.name UTF8String],
            static_cast<unsigned long long> (C.Dev.registryID));

    struct Case {
      const char                                *Suite;
      const char                                *Name;
      std::function<TestResult (const CtsCtx &)> Fn;
    };

    const std::vector<Case> Cases = {
      {"formats", "A1_BGRA8_ClearAndRender", TestA1_Bgra8ClearAndRender},
      {"formats", "A2_RGBA8_ChannelOrder", TestA2_Rgba8ChannelOrder},
      {"formats", "A3_RGBA16Float", TestA3_Rgba16Float},
      {"formats", "A4_R8_RG8_RenderSample", TestA4_R8AndRg8RenderSample},
      {"formats", "A5_RGB10A2", TestA5_Rgb10A2},
      {"formats", "A6_sRGB_EncodeDecode", TestA6_SrgbEncodeDecode},

      {"blend", "B1_PremulAlphaOver", TestB1_PremulAlphaOver},
      {"blend", "B2_SeparateRgbAlpha", TestB2_SeparateRgbAlpha},
      {"blend", "B3_ConstantBlendColor", TestB3_ConstantBlendColor},
      {"blend", "B4_ColorWriteMask", TestB4_ColorWriteMask},
      {"blend", "B5_BlendSubtractMinMax", TestB5_BlendSubtractMinMax},

      {"raster", "C1_ScissorRect", TestC1_ScissorRect},
      {"raster", "C2_SubViewport", TestC2_SubViewport},
      {"raster", "C3_CullModeAndWinding", TestC3_CullModeAndWinding},
      {"raster", "C4_Depth32F_Less", TestC4_Depth32FLess},
      {"raster", "C5_Depth24Stencil8_Mask", TestC5_Depth24Stencil8Mask},
      {"raster", "C6_FrontFacingBuiltin", TestC6_FrontFacingBuiltin},

      {"vertex", "D1_PackedVertexFormats", TestD1_PackedVertexFormats},
      {"vertex", "D2_InstancedPerInstance", TestD2_InstancedPerInstance},
      {"vertex", "D3_PrimRestart_U16", TestD3_PrimRestartU16},
      {"vertex", "D4_Indexed_U32_BaseVertex", TestD4_IndexedU32BaseVertex},
      {"vertex", "D5_FlatInterpolation", TestD5_FlatInterpolation},

      {"texture", "E1_Sampler_NearestVsLinear", TestE1_SamplerNearestVsLinear},
      {"texture", "E2_Sampler_AddressModes", TestE2_SamplerAddressModes},
      {"texture", "E3_TextureView_Swizzle", TestE3_TextureViewSwizzle},
      {"texture", "E4_TextureRead_Offset", TestE4_TextureReadOffset},
      {"texture", "E5_Blit_SubRect_Slice_Fill4", TestE5_BlitSubRectSliceFill4},
      {"texture", "E6_Mipmap_ExplicitLod", TestE6_MipmapExplicitLod},

      {"compute", "F1_Compute_NonMultipleGrid", TestF1_ComputeNonMultipleGrid},
      {"compute", "F2_Compute_ThreadgroupBarrier", TestF2_ComputeThreadgroupBarrier},
      {"compute", "F3_Sync_RenderToSample_Chain", TestF3_SyncRenderToSampleChain},
      {"compute", "F4_Sync_ComputeRenderCompute", TestF4_SyncComputeRenderCompute},

      {"coreimage", "G1_CoreImage_GaussianBlur", TestG1_CoreImageGaussianBlur},
      {"coreimage", "G2_CoreImage_RoundedRectComposite", TestG2_CoreImageRoundedRectComposite},
      {"coreimage", "G3_CoreImage_AffineColorMatrix", TestG3_CoreImageAffineColorMatrix},
    };

    uint32_t                 Passed = 0u;
    uint32_t                 Failed = 0u;
    std::vector<std::string> FailedNames;

    for (const auto &Tc : Cases) {
      if (!FilterSuite.empty () && (FilterSuite != Tc.Suite)) {
        continue;
      }
      @autoreleasepool {
        TestResult Res = Tc.Fn (C);
        if (Res.Pass) {
          ++Passed;
          if (!Res.Detail.empty ()) {
            printf ("[PASS] %-10s %-34s (%s)\n", Tc.Suite, Tc.Name, Res.Detail.c_str ());
          } else {
            printf ("[PASS] %-10s %-34s\n", Tc.Suite, Tc.Name);
          }
        } else {
          ++Failed;
          FailedNames.push_back (Tc.Name);
          printf ("[FAIL] %-10s %-34s -> %s\n", Tc.Suite, Tc.Name, Res.Detail.c_str ());
        }
        fflush (stdout);
      }
    }

    printf ("\n=== SUMMARY: %u PASS / %u FAIL (total %u) ===\n", Passed, Failed, Passed + Failed);
    if (!FailedNames.empty ()) {
      printf ("FAILED:");
      for (const auto &N : FailedNames) {
        printf (" %s", N.c_str ());
      }
      printf ("\n");
    }
    return (Failed == 0u) ? 0 : 1;
  }
}
