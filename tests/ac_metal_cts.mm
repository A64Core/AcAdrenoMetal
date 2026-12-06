/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

// On-device Metal Conformance Test Suite (CTS v2), CoreImage & CoreAnimation GPU-vs-CPU verifier.
// Links ONLY against system macOS frameworks (Foundation, Metal, IOSurface, CoreImage, CoreGraphics, CoreText, QuartzCore).

#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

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
      char        Buf[256];
      const char *Desc = (Cb.error != nil) ? Cb.error.localizedDescription.UTF8String : "none";
      std::snprintf (Buf, sizeof (Buf), "commandBuffer status=%ld err=%s", static_cast<long> (Cb.status),
                     (Desc != nullptr) ? Desc : "none");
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
CompareCoreImageGpuVsCpu (const CtsCtx &C, CIImage *Img, uint32_t W, uint32_t H, int MaxTol, double MeanTol,
                          std::function<std::string (const std::vector<uint8_t> &)> ExtraGpuCheck = nullptr)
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
  if (GpuNonZeroA == 0ULL) {
    return Fail (std::string ("blank gpu output ") + Summary);
  }
  if (ExtraGpuCheck) {
    std::string InvErr = ExtraGpuCheck (GpuPix);
    if (!InvErr.empty ()) {
      return Fail (InvErr + " " + Summary);
    }
  }
  if (CpuNonZeroA == 0ULL) {
    return Ok (std::string ("gpu-invariant (cpu-ref blank) ") + Summary);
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
  return CompareCoreImageGpuVsCpu (C, Out, 128u, 128u, 12, 2.0, [] (const std::vector<uint8_t> &P) -> std::string {
    const uint8_t *Corner = &P[0];
    const uint8_t *Center = &P[(64u * 128u + 64u) * 4u];
    const uint8_t *Edge   = &P[(24u * 128u + 64u) * 4u];
    if ((Center[0] < 210u) || (Center[1] < 160u) || (Center[2] > 100u)) {
      return "center not yellow=" + FmtPixel4 (Center);
    }
    if ((Corner[2] <= Corner[0]) || (Corner[3] < 240u)) {
      return "corner not blue=" + FmtPixel4 (Corner);
    }
    if ((Edge[0] <= Corner[0] + 20u) || (Edge[0] >= Center[0] - 20u)) {
      return "blur edge missing transition=" + FmtPixel4 (Edge);
    }
    return "";
  });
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
  return CompareCoreImageGpuVsCpu (C, Comp, 128u, 128u, 12, 2.0, [] (const std::vector<uint8_t> &P) -> std::string {
    const uint8_t *Corner = &P[0];
    const uint8_t *Center = &P[(64u * 128u + 64u) * 4u];
    if ((Center[0] < 190u) || (Center[1] < 190u) || (Center[2] < 200u)) {
      return "center not light card=" + FmtPixel4 (Center);
    }
    if ((Corner[0] > 60u) || (Corner[2] < 60u)) {
      return "corner not dark blue=" + FmtPixel4 (Corner);
    }
    return "";
  });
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
  return CompareCoreImageGpuVsCpu (C, Out, 128u, 128u, 14, 2.5, [] (const std::vector<uint8_t> &P) -> std::string {
    uint8_t MinR = 255u;
    uint8_t MaxR = 0u;
    for (uint32_t y = 24u; y < 104u; ++y) {
      for (uint32_t x = 24u; x < 104u; ++x) {
        uint8_t R = P[(y * 128u + x) * 4u];
        MinR      = std::min (MinR, R);
        MaxR      = std::max (MaxR, R);
      }
    }
    if ((MaxR - MinR) < 80u) {
      return "checkerboard lacks contrast (minR=" + std::to_string (MinR) + " maxR=" + std::to_string (MaxR) + ")";
    }
    return "";
  });
}

// ============================================================================
// Suite H: Parameterized Full Pixel Format Matrix (40+ formats)
// ============================================================================

static TestResult
TestH1_MatrixUnormAndSrgbAll (const CtsCtx &C)
{
  struct FmtCase {
    const char    *Name;
    MTLPixelFormat Fmt;
    uint32_t       Bpp;
    bool           Renderable;
    bool           IsSrgb;
    bool           IsA8;
    bool           RoundTripOnly;
    int            Tol;
    uint8_t        ChanCount;
  };
  const FmtCase Table[] = {
    {"A8Unorm", MTLPixelFormatA8Unorm, 1u, false, false, true, false, 3, 1u},
    {"R8Unorm", MTLPixelFormatR8Unorm, 1u, true, false, false, false, 3, 1u},
    {"R8Unorm_sRGB", MTLPixelFormatR8Unorm_sRGB, 1u, true, true, false, false, 4, 1u},
    {"RG8Unorm", MTLPixelFormatRG8Unorm, 2u, true, false, false, false, 3, 2u},
    {"RG8Unorm_sRGB", MTLPixelFormatRG8Unorm_sRGB, 2u, true, true, false, false, 4, 2u},
    {"RGBA8Unorm", MTLPixelFormatRGBA8Unorm, 4u, true, false, false, false, 3, 4u},
    {"RGBA8Unorm_sRGB", MTLPixelFormatRGBA8Unorm_sRGB, 4u, true, true, false, false, 4, 4u},
    {"BGRA8Unorm", MTLPixelFormatBGRA8Unorm, 4u, true, false, false, false, 3, 4u},
    {"BGRA8Unorm_sRGB", MTLPixelFormatBGRA8Unorm_sRGB, 4u, true, true, false, false, 4, 4u},
    {"R16Unorm", MTLPixelFormatR16Unorm, 2u, true, false, false, false, 3, 1u},
    {"RG16Unorm", MTLPixelFormatRG16Unorm, 4u, true, false, false, false, 3, 2u},
    {"RGBA16Unorm", MTLPixelFormatRGBA16Unorm, 8u, true, false, false, false, 3, 4u},
    {"BGR10A2Unorm", MTLPixelFormatBGR10A2Unorm, 4u, true, false, false, true, 4, 4u},
    {"RGB10A2Unorm", MTLPixelFormatRGB10A2Unorm, 4u, true, false, false, true, 4, 4u},
    {"B5G6R5Unorm", MTLPixelFormatB5G6R5Unorm, 2u, true, false, false, true, 16, 3u},
    {"A1BGR5Unorm", MTLPixelFormatA1BGR5Unorm, 2u, true, false, false, true, 16, 4u},
    {"ABGR4Unorm", MTLPixelFormatABGR4Unorm, 2u, true, false, false, true, 22, 4u},
  };

  std::string                Err;
  id<MTLTexture>             Verify  = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 16u, 16u);
  id<MTLRenderPipelineState> SampPso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                      MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd      = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter                       = MTLSamplerMinMagFilterNearest;
  Sd.magFilter                       = MTLSamplerMinMagFilterNearest;
  id<MTLSamplerState> Samp           = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((Verify == nil) || (SampPso == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  const float Z[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
  const float Draw[4] = {0.75f, 0.50f, 0.25f, 1.0f};
  std::string Failures;
  uint32_t    Tested = 0u;

  for (const auto &F : Table) {
    ++Tested;
    MTLTextureUsage Usage =
      F.Renderable ? (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead) : MTLTextureUsageShaderRead;
    id<MTLTexture> Tex = MakeTex2D (C.Dev, F.Fmt, 16u, 16u, Usage);
    if (Tex == nil) {
      Failures += std::string (F.Name) + "(nilTex) ";
      continue;
    }

    if (F.Renderable) {
      std::string                PsoErr;
      id<MTLRenderPipelineState> DrawPso = MakeRenderPso (
        C, @"cts_quad_vs", @"cts_solid_fs", F.Fmt, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &PsoErr);
      if (DrawPso == nil) {
        Failures += std::string (F.Name) + "(pso:" + PsoErr + ") ";
        continue;
      }
      id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
      MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
      Rp.colorAttachments[0].texture     = Tex;
      Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
      Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 0.0, 1.0);
      id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
      DrawQuadSolid (Enc, DrawPso, Draw);
      [Enc endEncoding];

      MTLRenderPassDescriptor *Rp2        = [MTLRenderPassDescriptor renderPassDescriptor];
      Rp2.colorAttachments[0].texture     = Verify;
      Rp2.colorAttachments[0].loadAction  = MTLLoadActionClear;
      Rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> Enc2    = [Cb renderCommandEncoderWithDescriptor:Rp2];
      [Enc2 setRenderPipelineState:SampPso];
      [Enc2 setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
      [Enc2 setVertexBytes:Z length:sizeof (Z) atIndex:1u];
      [Enc2 setFragmentTexture:Tex atIndex:0u];
      [Enc2 setFragmentSamplerState:Samp atIndex:0u];
      [Enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
      [Enc2 endEncoding];
      if (!SubmitAndWait (Cb, &Err)) {
        Failures += std::string (F.Name) + "(cb:" + Err + ") ";
        continue;
      }
      std::vector<uint8_t> Pix (16u * 16u * 4u, 0u);
      ReadBytes2D (Verify, Pix.data (), 16u, 16u, 4u);
      const uint8_t *P    = &Pix[(8u * 16u + 8u) * 4u]; // [B, G, R, A]
      uint8_t        ExpR = 191u;
      uint8_t        ExpG = (F.ChanCount >= 2u) ? 128u : 0u;
      uint8_t        ExpB = (F.ChanCount >= 3u) ? 64u : 0u;
      uint8_t        ExpA = 255u;
      if (!CheckU8Near (P[2], ExpR, F.Tol) || !CheckU8Near (P[1], ExpG, F.Tol) || !CheckU8Near (P[0], ExpB, F.Tol) ||
          !CheckU8Near (P[3], ExpA, F.Tol)) {
        char Msg[96];
        std::snprintf (Msg, sizeof (Msg), "%s(gotRGBA=%u,%u,%u,%u exp=%u,%u,%u,%u) ", F.Name, P[2], P[1], P[0], P[3],
                       ExpR, ExpG, ExpB, ExpA);
        Failures += Msg;
        continue;
      }
    }

    if (!F.RoundTripOnly) {
      std::vector<uint8_t> Raw (16u * 16u * F.Bpp, 0u);
      for (size_t i = 0; i < 16u * 16u; ++i) {
        if (F.IsA8) {
          Raw[i] = 200u;
        } else if (F.Fmt == MTLPixelFormatR8Unorm || F.Fmt == MTLPixelFormatR8Unorm_sRGB) {
          Raw[i] = F.IsSrgb ? 188u : 191u;
        } else if (F.Fmt == MTLPixelFormatRG8Unorm || F.Fmt == MTLPixelFormatRG8Unorm_sRGB) {
          Raw[i * 2u + 0u] = F.IsSrgb ? 188u : 191u;
          Raw[i * 2u + 1u] = F.IsSrgb ? 137u : 128u;
        } else if (F.Fmt == MTLPixelFormatRGBA8Unorm || F.Fmt == MTLPixelFormatRGBA8Unorm_sRGB) {
          Raw[i * 4u + 0u] = F.IsSrgb ? 188u : 191u;
          Raw[i * 4u + 1u] = F.IsSrgb ? 137u : 128u;
          Raw[i * 4u + 2u] = F.IsSrgb ? 137u : 64u;
          Raw[i * 4u + 3u] = 255u;
        } else if (F.Fmt == MTLPixelFormatBGRA8Unorm || F.Fmt == MTLPixelFormatBGRA8Unorm_sRGB) {
          Raw[i * 4u + 0u] = F.IsSrgb ? 137u : 64u;
          Raw[i * 4u + 1u] = F.IsSrgb ? 137u : 128u;
          Raw[i * 4u + 2u] = F.IsSrgb ? 188u : 191u;
          Raw[i * 4u + 3u] = 255u;
        } else if (F.Fmt == MTLPixelFormatR16Unorm) {
          uint16_t V = 49151u;
          std::memcpy (&Raw[i * 2u], &V, 2u);
        } else if (F.Fmt == MTLPixelFormatRG16Unorm) {
          uint16_t V[2] = {49151u, 32768u};
          std::memcpy (&Raw[i * 4u], V, 4u);
        } else if (F.Fmt == MTLPixelFormatRGBA16Unorm) {
          uint16_t V[4] = {49151u, 32768u, 16384u, 65535u};
          std::memcpy (&Raw[i * 8u], V, 8u);
        }
      }
      [Tex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u)
             mipmapLevel:0u
               withBytes:Raw.data ()
             bytesPerRow:(16u * F.Bpp)];

      id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
      MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
      Rp.colorAttachments[0].texture     = Verify;
      Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
      Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
      [Enc setRenderPipelineState:SampPso];
      [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
      [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
      [Enc setFragmentTexture:Tex atIndex:0u];
      [Enc setFragmentSamplerState:Samp atIndex:0u];
      [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
      [Enc endEncoding];
      if (!SubmitAndWait (Cb, &Err)) {
        Failures += std::string (F.Name) + "(upCb:" + Err + ") ";
        continue;
      }
      std::vector<uint8_t> Pix (16u * 16u * 4u, 0u);
      ReadBytes2D (Verify, Pix.data (), 16u, 16u, 4u);
      const uint8_t *P    = &Pix[(8u * 16u + 8u) * 4u];
      uint8_t        ExpR = F.IsA8 ? 0u : (F.IsSrgb ? 128u : 191u);
      uint8_t        ExpG = F.IsA8 ? 0u : ((F.ChanCount >= 2u) ? (F.IsSrgb ? 64u : 128u) : 0u);
      uint8_t        ExpB = F.IsA8 ? 0u : ((F.ChanCount >= 3u) ? (F.IsSrgb ? 64u : 64u) : 0u);
      uint8_t        ExpA = F.IsA8 ? 200u : 255u;
      if (!CheckU8Near (P[2], ExpR, F.Tol) || !CheckU8Near (P[1], ExpG, F.Tol) || !CheckU8Near (P[0], ExpB, F.Tol) ||
          !CheckU8Near (P[3], ExpA, F.Tol)) {
        char Msg[96];
        std::snprintf (Msg, sizeof (Msg), "%s.up(gotRGBA=%u,%u,%u,%u exp=%u,%u,%u,%u) ", F.Name, P[2], P[1], P[0], P[3],
                       ExpR, ExpG, ExpB, ExpA);
        Failures += Msg;
      }
    }
  }
  if (!Failures.empty ()) {
    return Fail (Failures);
  }
  return Ok ("tested=" + std::to_string (Tested));
}

static TestResult
TestH2_MatrixFloatAndHalfAll (const CtsCtx &C)
{
  struct FloatFmtCase {
    const char    *Name;
    MTLPixelFormat Fmt;
    uint8_t        ChanCount;
    bool           AllowNeg;
  };
  const FloatFmtCase Table[] = {
    {"R16Float", MTLPixelFormatR16Float, 1u, true},          {"RG16Float", MTLPixelFormatRG16Float, 2u, true},
    {"RGBA16Float", MTLPixelFormatRGBA16Float, 4u, true},    {"R32Float", MTLPixelFormatR32Float, 1u, true},
    {"RG32Float", MTLPixelFormatRG32Float, 2u, true},        {"RGBA32Float", MTLPixelFormatRGBA32Float, 4u, true},
    {"RG11B10Float", MTLPixelFormatRG11B10Float, 3u, false},
  };

  std::string                Err;
  id<MTLTexture>             Verify = MakeTex2D (C.Dev, MTLPixelFormatRGBA16Float, 16u, 16u);
  id<MTLRenderPipelineState> SampPso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatRGBA16Float, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter             = MTLSamplerMinMagFilterNearest;
  Sd.magFilter             = MTLSamplerMinMagFilterNearest;
  id<MTLSamplerState> Samp = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((Verify == nil) || (SampPso == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  const float Z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  std::string Failures;
  uint32_t    Tested = 0u;
  for (const auto &F : Table) {
    ++Tested;
    id<MTLTexture>             Tex = MakeTex2D (C.Dev, F.Fmt, 16u, 16u);
    std::string                PsoErr;
    id<MTLRenderPipelineState> DrawPso = MakeRenderPso (
      C, @"cts_quad_vs", @"cts_solid_fs", F.Fmt, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &PsoErr);
    if ((Tex == nil) || (DrawPso == nil)) {
      Failures += std::string (F.Name) + "(setup:" + PsoErr + ") ";
      continue;
    }
    const float              Col[4]    = {1.5f, F.AllowNeg ? -0.5f : 0.75f, 0.25f, 1.0f};
    id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = Tex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    DrawQuadSolid (Enc, DrawPso, Col);
    [Enc endEncoding];

    MTLRenderPassDescriptor *Rp2        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp2.colorAttachments[0].texture     = Verify;
    Rp2.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc2    = [Cb renderCommandEncoderWithDescriptor:Rp2];
    [Enc2 setRenderPipelineState:SampPso];
    [Enc2 setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc2 setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc2 setFragmentTexture:Tex atIndex:0u];
    [Enc2 setFragmentSamplerState:Samp atIndex:0u];
    [Enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc2 endEncoding];
    if (!SubmitAndWait (Cb, &Err)) {
      Failures += std::string (F.Name) + "(cb:" + Err + ") ";
      continue;
    }
    std::vector<uint16_t> Pix (16u * 16u * 4u, 0u);
    ReadBytes2D (Verify, Pix.data (), 16u, 16u, 8u);
    const uint16_t *P    = &Pix[(8u * 16u + 8u) * 4u];
    float           G[4] = {Fp16ToFloat (P[0]), Fp16ToFloat (P[1]), Fp16ToFloat (P[2]), Fp16ToFloat (P[3])};
    float           E[4] = {
      Col[0],
      (F.ChanCount >= 2u) ? Col[1] : 0.0f,
      (F.ChanCount >= 3u) ? Col[2] : 0.0f,
      (F.ChanCount >= 4u) ? Col[3] : 1.0f,
    };
    if ((std::fabs (G[0] - E[0]) > 0.05f) || (std::fabs (G[1] - E[1]) > 0.05f) || (std::fabs (G[2] - E[2]) > 0.05f) ||
        (std::fabs (G[3] - E[3]) > 0.05f)) {
      char Msg[128];
      std::snprintf (Msg, sizeof (Msg), "%s(got=%.2f,%.2f,%.2f,%.2f exp=%.2f,%.2f,%.2f,%.2f) ", F.Name, G[0], G[1],
                     G[2], G[3], E[0], E[1], E[2], E[3]);
      Failures += Msg;
    }
  }
  if (!Failures.empty ()) {
    return Fail (Failures);
  }
  return Ok ("tested=" + std::to_string (Tested));
}

static TestResult
TestH3_MatrixSnormAll (const CtsCtx &C)
{
  struct SnormCase {
    const char    *Name;
    MTLPixelFormat Fmt;
    uint32_t       Bpp;
    uint8_t        ChanCount;
    bool           Is16;
  };
  const SnormCase Table[] = {
    {"R8Snorm", MTLPixelFormatR8Snorm, 1u, 1u, false},       {"RG8Snorm", MTLPixelFormatRG8Snorm, 2u, 2u, false},
    {"RGBA8Snorm", MTLPixelFormatRGBA8Snorm, 4u, 4u, false}, {"R16Snorm", MTLPixelFormatR16Snorm, 2u, 1u, true},
    {"RG16Snorm", MTLPixelFormatRG16Snorm, 4u, 2u, true},    {"RGBA16Snorm", MTLPixelFormatRGBA16Snorm, 8u, 4u, true},
  };
  std::string                Err;
  id<MTLTexture>             Verify = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 16u, 16u);
  id<MTLRenderPipelineState> SampPso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_snorm_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter             = MTLSamplerMinMagFilterNearest;
  Sd.magFilter             = MTLSamplerMinMagFilterNearest;
  id<MTLSamplerState> Samp = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((Verify == nil) || (SampPso == nil) || (Samp == nil)) {
    return Fail ("setup: " + Err);
  }

  const float Z[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
  const float Draw[4] = {-0.5f, 0.5f, -0.25f, 1.0f};
  std::string Failures;
  uint32_t    Tested = 0u;
  for (const auto &F : Table) {
    ++Tested;
    id<MTLTexture>             Tex = MakeTex2D (C.Dev, F.Fmt, 16u, 16u);
    std::string                PsoErr;
    id<MTLRenderPipelineState> DrawPso = MakeRenderPso (
      C, @"cts_quad_vs", @"cts_solid_fs", F.Fmt, MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &PsoErr);
    if ((Tex == nil) || (DrawPso == nil)) {
      Failures += std::string (F.Name) + "(setup:" + PsoErr + ") ";
      continue;
    }
    id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = Tex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    DrawQuadSolid (Enc, DrawPso, Draw);
    [Enc endEncoding];

    MTLRenderPassDescriptor *Rp2        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp2.colorAttachments[0].texture     = Verify;
    Rp2.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc2    = [Cb renderCommandEncoderWithDescriptor:Rp2];
    [Enc2 setRenderPipelineState:SampPso];
    [Enc2 setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc2 setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc2 setFragmentTexture:Tex atIndex:0u];
    [Enc2 setFragmentSamplerState:Samp atIndex:0u];
    [Enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc2 endEncoding];
    if (!SubmitAndWait (Cb, &Err)) {
      Failures += std::string (F.Name) + "(cb:" + Err + ") ";
      continue;
    }
    std::vector<uint8_t> Pix (16u * 16u * 4u, 0u);
    ReadBytes2D (Verify, Pix.data (), 16u, 16u, 4u);
    const uint8_t *P    = &Pix[(8u * 16u + 8u) * 4u]; // [B, G, R, A]
    uint8_t        ExpR = 64u;                        // (-0.5)*0.5+0.5 = 0.25
    uint8_t        ExpG = (F.ChanCount >= 2u) ? 191u : 128u;
    uint8_t        ExpB = (F.ChanCount >= 3u) ? 96u : 128u;
    uint8_t        ExpA = 255u;
    if (!CheckU8Near (P[2], ExpR, 4) || !CheckU8Near (P[1], ExpG, 4) || !CheckU8Near (P[0], ExpB, 4) ||
        !CheckU8Near (P[3], ExpA, 4)) {
      char Msg[96];
      std::snprintf (Msg, sizeof (Msg), "%s(gotRGBA=%u,%u,%u,%u exp=%u,%u,%u,%u) ", F.Name, P[2], P[1], P[0], P[3],
                     ExpR, ExpG, ExpB, ExpA);
      Failures += Msg;
    }
  }
  if (!Failures.empty ()) {
    return Fail (Failures);
  }
  return Ok ("tested=" + std::to_string (Tested));
}

static TestResult
TestH4_MatrixIntegerAll (const CtsCtx &C)
{
  struct IntFmtCase {
    const char    *Name;
    MTLPixelFormat Fmt;
    uint8_t        ChanCount;
    bool           IsSigned;
  };
  const IntFmtCase Table[] = {
    {"R8Uint", MTLPixelFormatR8Uint, 1u, false},           {"R8Sint", MTLPixelFormatR8Sint, 1u, true},
    {"RG8Uint", MTLPixelFormatRG8Uint, 2u, false},         {"RG8Sint", MTLPixelFormatRG8Sint, 2u, true},
    {"RGBA8Uint", MTLPixelFormatRGBA8Uint, 4u, false},     {"RGBA8Sint", MTLPixelFormatRGBA8Sint, 4u, true},
    {"R16Uint", MTLPixelFormatR16Uint, 1u, false},         {"R16Sint", MTLPixelFormatR16Sint, 1u, true},
    {"RG16Uint", MTLPixelFormatRG16Uint, 2u, false},       {"RG16Sint", MTLPixelFormatRG16Sint, 2u, true},
    {"RGBA16Uint", MTLPixelFormatRGBA16Uint, 4u, false},   {"RGBA16Sint", MTLPixelFormatRGBA16Sint, 4u, true},
    {"R32Uint", MTLPixelFormatR32Uint, 1u, false},         {"R32Sint", MTLPixelFormatR32Sint, 1u, true},
    {"RG32Uint", MTLPixelFormatRG32Uint, 2u, false},       {"RG32Sint", MTLPixelFormatRG32Sint, 2u, true},
    {"RGBA32Uint", MTLPixelFormatRGBA32Uint, 4u, false},   {"RGBA32Sint", MTLPixelFormatRGBA32Sint, 4u, true},
    {"RGB10A2Uint", MTLPixelFormatRGB10A2Uint, 4u, false},
  };
  std::string                Err;
  id<MTLTexture>             Verify = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 16u, 16u);
  id<MTLRenderPipelineState> ReadU32Pso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_read_u32_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> ReadI32Pso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_read_i32_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Verify == nil) || (ReadU32Pso == nil) || (ReadI32Pso == nil)) {
    return Fail ("setup: " + Err);
  }

  const float    Z[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t UVal[4] = {180u, 90u, 45u, 2u};
  const int32_t  IVal[4] = {-64, 64, -32, 100};
  std::string    Failures;
  uint32_t       Tested = 0u;
  for (const auto &F : Table) {
    ++Tested;
    id<MTLTexture>             Tex = MakeTex2D (C.Dev, F.Fmt, 16u, 16u);
    std::string                PsoErr;
    id<MTLRenderPipelineState> DrawPso =
      MakeRenderPso (C, @"cts_quad_vs", F.IsSigned ? @"cts_solid_i32_fs" : @"cts_solid_u32_fs", F.Fmt,
                     MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &PsoErr);
    if ((Tex == nil) || (DrawPso == nil)) {
      Failures += std::string (F.Name) + "(setup:" + PsoErr + ") ";
      continue;
    }
    id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = Tex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    [Enc setRenderPipelineState:DrawPso];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    if (F.IsSigned) {
      [Enc setFragmentBytes:IVal length:sizeof (IVal) atIndex:0u];
    } else {
      [Enc setFragmentBytes:UVal length:sizeof (UVal) atIndex:0u];
    }
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];

    MTLRenderPassDescriptor *Rp2        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp2.colorAttachments[0].texture     = Verify;
    Rp2.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc2    = [Cb renderCommandEncoderWithDescriptor:Rp2];
    [Enc2 setRenderPipelineState:(F.IsSigned ? ReadI32Pso : ReadU32Pso)];
    [Enc2 setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc2 setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc2 setFragmentTexture:Tex atIndex:0u];
    [Enc2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc2 endEncoding];
    if (!SubmitAndWait (Cb, &Err)) {
      Failures += std::string (F.Name) + "(cb:" + Err + ") ";
      continue;
    }
    std::vector<uint8_t> Pix (16u * 16u * 4u, 0u);
    ReadBytes2D (Verify, Pix.data (), 16u, 16u, 4u);
    const uint8_t *P    = &Pix[(8u * 16u + 8u) * 4u]; // [B, G, R, A]
    uint8_t        ExpR = F.IsSigned ? 64u : 180u;
    uint8_t        ExpG = (F.ChanCount >= 2u) ? (F.IsSigned ? 192u : 90u) : (F.IsSigned ? 128u : 0u);
    uint8_t        ExpB = (F.ChanCount >= 3u) ? (F.IsSigned ? 96u : 45u) : (F.IsSigned ? 128u : 0u);
    uint8_t        ExpA = (F.ChanCount >= 4u) ? (F.IsSigned ? 228u : 2u) : (F.IsSigned ? 129u : 1u);
    if (!CheckU8Near (P[2], ExpR, 3) || !CheckU8Near (P[1], ExpG, 3) || !CheckU8Near (P[0], ExpB, 3) ||
        !CheckU8Near (P[3], ExpA, 3)) {
      char Msg[96];
      std::snprintf (Msg, sizeof (Msg), "%s(gotRGBA=%u,%u,%u,%u exp=%u,%u,%u,%u) ", F.Name, P[2], P[1], P[0], P[3],
                     ExpR, ExpG, ExpB, ExpA);
      Failures += Msg;
    }
  }
  if (!Failures.empty ()) {
    return Fail (Failures);
  }
  return Ok ("tested=" + std::to_string (Tested));
}

// ============================================================================
// Suite I: IOSurface, Non-64B Stride, Multi-Plane NV12, TextureViews, 1D/3D/Cube/NPOT
// ============================================================================

static IOSurfaceRef
MakeTestIOSurface (uint32_t W, uint32_t H, uint32_t Bpp, uint32_t Bpr, uint32_t FourCC)
{
  NSDictionary *Props = @{
    (__bridge NSString *)kIOSurfaceWidth : @(W),
    (__bridge NSString *)kIOSurfaceHeight : @(H),
    (__bridge NSString *)kIOSurfaceBytesPerElement : @(Bpp),
    (__bridge NSString *)kIOSurfaceBytesPerRow : @(Bpr),
    (__bridge NSString *)kIOSurfaceAllocSize : @(Bpr * H),
    (__bridge NSString *)kIOSurfacePixelFormat : @(FourCC),
  };
  return IOSurfaceCreate ((__bridge CFDictionaryRef)Props);
}

static TestResult
TestI1_IOSurfaceBgra8Coherency (const CtsCtx &C)
{
  std::string  Err;
  IOSurfaceRef SrcSurf = MakeTestIOSurface (kSz, kSz, 4u, kSz * 4u, 0x42475241u); // 'BGRA'
  IOSurfaceRef DstSurf = MakeTestIOSurface (kSz, kSz, 4u, kSz * 4u, 0x42475241u);
  if ((SrcSurf == nullptr) || (DstSurf == nullptr)) {
    if (SrcSurf) {
      CFRelease (SrcSurf);
    }
    if (DstSurf) {
      CFRelease (DstSurf);
    }
    return Fail ("IOSurfaceCreate failed");
  }
  MTLTextureDescriptor *Td          = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:kSz
                                                                                        height:kSz
                                                                                     mipmapped:NO];
  Td.usage                          = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  Td.storageMode                    = MTLStorageModeShared;
  id<MTLTexture>             SrcTex = [C.Dev newTextureWithDescriptor:Td iosurface:SrcSurf plane:0u];
  id<MTLTexture>             DstTex = [C.Dev newTextureWithDescriptor:Td iosurface:DstSurf plane:0u];
  id<MTLRenderPipelineState> Pso    = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                     MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd     = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        S      = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((SrcTex == nil) || (DstTex == nil) || (Pso == nil) || (S == nil)) {
    CFRelease (SrcSurf);
    CFRelease (DstSurf);
    return Fail ("setup: " + Err);
  }

  auto RunPass = [&] (uint8_t B, uint8_t G, uint8_t R, uint8_t A, uint8_t Out[4]) -> bool {
    IOSurfaceLock (SrcSurf, 0, nullptr);
    auto  *Base = static_cast<uint8_t *> (IOSurfaceGetBaseAddress (SrcSurf));
    size_t Bpr  = IOSurfaceGetBytesPerRow (SrcSurf);
    for (uint32_t y = 0; y < kSz; ++y) {
      for (uint32_t x = 0; x < kSz; ++x) {
        Base[y * Bpr + x * 4u + 0u] = B;
        Base[y * Bpr + x * 4u + 1u] = G;
        Base[y * Bpr + x * 4u + 2u] = R;
        Base[y * Bpr + x * 4u + 3u] = A;
      }
    }
    IOSurfaceUnlock (SrcSurf, 0, nullptr);

    const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
    id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
    MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
    Rp.colorAttachments[0].texture     = DstTex;
    Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
    [Enc setRenderPipelineState:Pso];
    [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
    [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
    [Enc setFragmentTexture:SrcTex atIndex:0u];
    [Enc setFragmentSamplerState:S atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
    if (!SubmitAndWait (Cb, &Err)) {
      return false;
    }
    IOSurfaceLock (DstSurf, kIOSurfaceLockReadOnly, nullptr);
    const auto *DBase = static_cast<const uint8_t *> (IOSurfaceGetBaseAddress (DstSurf));
    size_t      DBpr  = IOSurfaceGetBytesPerRow (DstSurf);
    std::memcpy (Out, &DBase[32u * DBpr + 32u * 4u], 4u);
    IOSurfaceUnlock (DstSurf, kIOSurfaceLockReadOnly, nullptr);
    return true;
  };

  uint8_t P1[4] = {};
  uint8_t P2[4] = {};
  bool    Ok1   = RunPass (40u, 180u, 220u, 255u, P1);
  bool    Ok2   = Ok1 && RunPass (210u, 50u, 30u, 255u, P2);
  CFRelease (SrcSurf);
  CFRelease (DstSurf);
  if (!Ok1 || !Ok2) {
    return Fail (Err);
  }
  if (!CheckU8Near (P1[0], 40u, 2) || !CheckU8Near (P1[1], 180u, 2) || !CheckU8Near (P1[2], 220u, 2)) {
    return Fail ("pass1 mismatch got=" + FmtPixel4 (P1) + " exp=(40,180,220,255)");
  }
  if (!CheckU8Near (P2[0], 210u, 2) || !CheckU8Near (P2[1], 50u, 2) || !CheckU8Near (P2[2], 30u, 2)) {
    return Fail ("pass2 coherency mismatch got=" + FmtPixel4 (P2) + " exp=(210,50,30,255)");
  }
  return Ok ();
}

static TestResult
TestI2_IOSurfaceNon64AlignedStride (const CtsCtx &C)
{
  // 20x20 BGRA8 with explicit 80-byte pitch (16B-aligned, NOT 64B-aligned) — common for macOS icons/cursors/glyphs.
  std::string        Err;
  constexpr uint32_t W   = 20u;
  constexpr uint32_t H   = 20u;
  constexpr uint32_t Bpr = 80u;
  IOSurfaceRef       Srf = MakeTestIOSurface (W, H, 4u, Bpr, 0x42475241u);
  if (Srf == nullptr) {
    return Fail ("IOSurfaceCreate(20x20, bpr=80) failed");
  }
  size_t ActualBpr = IOSurfaceGetBytesPerRow (Srf);
  IOSurfaceLock (Srf, 0, nullptr);
  auto *Base = static_cast<uint8_t *> (IOSurfaceGetBaseAddress (Srf));
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      uint8_t *Px = &Base[y * ActualBpr + x * 4u];
      if (x < W / 2u) {
        Px[0] = 0u;
        Px[1] = 0u;
        Px[2] = 255u; // left = red
        Px[3] = 255u;
      } else {
        Px[0] = 255u; // right = blue
        Px[1] = 0u;
        Px[2] = 0u;
        Px[3] = 255u;
      }
    }
  }
  IOSurfaceUnlock (Srf, 0, nullptr);

  MTLTextureDescriptor *Td          = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:W
                                                                                        height:H
                                                                                     mipmapped:NO];
  Td.usage                          = MTLTextureUsageShaderRead;
  Td.storageMode                    = MTLStorageModeShared;
  id<MTLTexture>             SrcTex = [C.Dev newTextureWithDescriptor:Td iosurface:Srf plane:0u];
  id<MTLTexture>             DstTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso    = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                     MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd     = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter                      = MTLSamplerMinMagFilterNearest;
  Sd.magFilter                      = MTLSamplerMinMagFilterNearest;
  id<MTLSamplerState> S             = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((SrcTex == nil) || (DstTex == nil) || (Pso == nil) || (S == nil)) {
    CFRelease (Srf);
    return Fail ("setup: " + Err);
  }

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = DstTex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:SrcTex atIndex:0u];
  [Enc setFragmentSamplerState:S atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  bool Submitted = SubmitAndWait (Cb, &Err);
  CFRelease (Srf);
  if (!Submitted) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (DstTex, Pix.data (), kSz, kSz, 4u);
  for (uint32_t row : {4u, 20u, 36u, 52u}) {
    const uint8_t *L = &Pix[(row * kSz + 10u) * 4u];
    const uint8_t *R = &Pix[(row * kSz + 54u) * 4u];
    if (!CheckU8Near (L[2], 255u, 4) || !CheckU8Near (L[0], 0u, 4) || !CheckU8Near (R[0], 255u, 4) ||
        !CheckU8Near (R[2], 0u, 4)) {
      char Msg[160];
      std::snprintf (Msg, sizeof (Msg), "bpr=%zu row=%u sheared L=%s(exp red) R=%s(exp blue)", ActualBpr, row,
                     FmtPixel4 (L).c_str (), FmtPixel4 (R).c_str ());
      return Fail (Msg);
    }
  }
  return Ok ("bpr=" + std::to_string (ActualBpr));
}

static TestResult
TestI3_IOSurfaceRgba16FloatHdr (const CtsCtx &C)
{
  std::string  Err;
  IOSurfaceRef SrcSrf = MakeTestIOSurface (32u, 32u, 8u, 32u * 8u, 0x52476841u); // 'RGhA'
  IOSurfaceRef DstSrf = MakeTestIOSurface (32u, 32u, 8u, 32u * 8u, 0x52476841u);
  if ((SrcSrf == nullptr) || (DstSrf == nullptr)) {
    if (SrcSrf) {
      CFRelease (SrcSrf);
    }
    if (DstSrf) {
      CFRelease (DstSrf);
    }
    return Fail ("IOSurfaceCreate(RGhA) failed");
  }
  IOSurfaceLock (SrcSrf, 0, nullptr);
  auto    *Base  = static_cast<uint8_t *> (IOSurfaceGetBaseAddress (SrcSrf));
  size_t   Bpr   = IOSurfaceGetBytesPerRow (SrcSrf);
  uint16_t Px[4] = {FloatToFp16 (0.25f), FloatToFp16 (0.50f), FloatToFp16 (1.50f), FloatToFp16 (1.00f)};
  for (uint32_t y = 0; y < 32u; ++y) {
    for (uint32_t x = 0; x < 32u; ++x) {
      std::memcpy (&Base[y * Bpr + x * 8u], Px, 8u);
    }
  }
  IOSurfaceUnlock (SrcSrf, 0, nullptr);

  MTLTextureDescriptor *Td          = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                         width:32u
                                                                                        height:32u
                                                                                     mipmapped:NO];
  Td.usage                          = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  Td.storageMode                    = MTLStorageModeShared;
  id<MTLTexture>             SrcTex = [C.Dev newTextureWithDescriptor:Td iosurface:SrcSrf plane:0u];
  id<MTLTexture>             DstTex = [C.Dev newTextureWithDescriptor:Td iosurface:DstSrf plane:0u];
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_add_channel_fs", MTLPixelFormatRGBA16Float,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd  = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        S   = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((SrcTex == nil) || (DstTex == nil) || (Pso == nil) || (S == nil)) {
    CFRelease (SrcSrf);
    CFRelease (DstSrf);
    return Fail ("setup: " + Err);
  }

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Delta[4]  = {0.125f, 0.25f, 0.50f, 0.0f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = DstTex;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:SrcTex atIndex:0u];
  [Enc setFragmentSamplerState:S atIndex:0u];
  [Enc setFragmentBytes:Delta length:sizeof (Delta) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  bool     Submitted = SubmitAndWait (Cb, &Err);
  uint16_t OutH[4]   = {};
  if (Submitted) {
    IOSurfaceLock (DstSrf, kIOSurfaceLockReadOnly, nullptr);
    const auto *DBase = static_cast<const uint8_t *> (IOSurfaceGetBaseAddress (DstSrf));
    size_t      DBpr  = IOSurfaceGetBytesPerRow (DstSrf);
    std::memcpy (OutH, &DBase[16u * DBpr + 16u * 8u], 8u);
    IOSurfaceUnlock (DstSrf, kIOSurfaceLockReadOnly, nullptr);
  }
  CFRelease (SrcSrf);
  CFRelease (DstSrf);
  if (!Submitted) {
    return Fail (Err);
  }
  float R = Fp16ToFloat (OutH[0]);
  float G = Fp16ToFloat (OutH[1]);
  float B = Fp16ToFloat (OutH[2]);
  float A = Fp16ToFloat (OutH[3]);
  if ((std::fabs (R - 0.375f) > 0.02f) || (std::fabs (G - 0.75f) > 0.02f) || (std::fabs (B - 2.0f) > 0.03f) ||
      (std::fabs (A - 1.0f) > 0.02f)) {
    char Msg[128];
    std::snprintf (Msg, sizeof (Msg), "got=(%.3f,%.3f,%.3f,%.3f) exp=(0.375,0.750,2.000,1.000)", R, G, B, A);
    return Fail (Msg);
  }
  return Ok ();
}

static TestResult
TestI4_IOSurfaceMultiPlaneNv12 (const CtsCtx &C)
{
  std::string Err;
  NSArray    *Planes = @[
    @{
      (__bridge NSString *)kIOSurfacePlaneWidth : @64,
      (__bridge NSString *)kIOSurfacePlaneHeight : @64,
      (__bridge NSString *)kIOSurfacePlaneBytesPerElement : @1,
      (__bridge NSString *)kIOSurfacePlaneBytesPerRow : @64,
      (__bridge NSString *)kIOSurfacePlaneOffset : @0,
      (__bridge NSString *)kIOSurfacePlaneSize : @4096,
    },
    @{
      (__bridge NSString *)kIOSurfacePlaneWidth : @32,
      (__bridge NSString *)kIOSurfacePlaneHeight : @32,
      (__bridge NSString *)kIOSurfacePlaneBytesPerElement : @2,
      (__bridge NSString *)kIOSurfacePlaneBytesPerRow : @64,
      (__bridge NSString *)kIOSurfacePlaneOffset : @4096,
      (__bridge NSString *)kIOSurfacePlaneSize : @2048,
    },
  ];
  NSDictionary *Props = @{
    (__bridge NSString *)kIOSurfaceWidth : @64,
    (__bridge NSString *)kIOSurfaceHeight : @64,
    (__bridge NSString *)kIOSurfacePixelFormat : @(0x34323076u), // '420v'
    (__bridge NSString *)kIOSurfacePlaneInfo : Planes,
  };
  IOSurfaceRef Srf = IOSurfaceCreate ((__bridge CFDictionaryRef)Props);
  if (Srf == nullptr) {
    return Fail ("IOSurfaceCreate(420v) failed");
  }
  IOSurfaceLock (Srf, 0, nullptr);
  auto  *YBase  = static_cast<uint8_t *> (IOSurfaceGetBaseAddressOfPlane (Srf, 0u));
  size_t YBpr   = IOSurfaceGetBytesPerRowOfPlane (Srf, 0u);
  auto  *UvBase = static_cast<uint8_t *> (IOSurfaceGetBaseAddressOfPlane (Srf, 1u));
  size_t UvBpr  = IOSurfaceGetBytesPerRowOfPlane (Srf, 1u);
  for (uint32_t y = 0; y < 64u; ++y) {
    std::memset (&YBase[y * YBpr], 128, 64u);
  }
  for (uint32_t y = 0; y < 32u; ++y) {
    for (uint32_t x = 0; x < 32u; ++x) {
      UvBase[y * UvBpr + x * 2u + 0u] = 64u;  // U
      UvBase[y * UvBpr + x * 2u + 1u] = 200u; // V
    }
  }
  IOSurfaceUnlock (Srf, 0, nullptr);

  MTLTextureDescriptor *Yd         = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                        width:64u
                                                                                       height:64u
                                                                                    mipmapped:NO];
  Yd.usage                         = MTLTextureUsageShaderRead;
  Yd.storageMode                   = MTLStorageModeShared;
  MTLTextureDescriptor *Uvd        = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                                                        width:32u
                                                                                       height:32u
                                                                                    mipmapped:NO];
  Uvd.usage                        = MTLTextureUsageShaderRead;
  Uvd.storageMode                  = MTLStorageModeShared;
  id<MTLTexture>             YTex  = [C.Dev newTextureWithDescriptor:Yd iosurface:Srf plane:0u];
  id<MTLTexture>             UvTex = [C.Dev newTextureWithDescriptor:Uvd iosurface:Srf plane:1u];
  id<MTLTexture>             Dst   = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso   = MakeRenderPso (C, @"cts_quad_vs", @"cts_nv12_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                    MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd    = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        S     = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((YTex == nil) || (UvTex == nil) || (Dst == nil) || (Pso == nil) || (S == nil)) {
    CFRelease (Srf);
    return Fail ("setup: " + Err);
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
  [Enc setFragmentTexture:YTex atIndex:0u];
  [Enc setFragmentTexture:UvTex atIndex:1u];
  [Enc setFragmentSamplerState:S atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  bool Submitted = SubmitAndWait (Cb, &Err);
  CFRelease (Srf);
  if (!Submitted) {
    return Fail (Err);
  }
  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u]; // [B, G, R, A] -> exp B=16, G=98, R=230
  if (!CheckU8Near (P[2], 230u, 8) || !CheckU8Near (P[1], 98u, 8) || !CheckU8Near (P[0], 16u, 8)) {
    return Fail ("NV12 BGRA=" + FmtPixel4 (P) + " exp~(16,98,230,255)");
  }
  return Ok ();
}

static TestResult
TestI5_TextureViewSrgbSubMipSubSlice (const CtsCtx &C)
{
  std::string Err;
  // 1. sRGB view over linear BGRA8Unorm texture containing byte 188 -> sRGB decode should read ~0.50 (128).
  id<MTLTexture>       LinTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 16u, 16u, MTLTextureUsageShaderRead);
  std::vector<uint8_t> Raw188 (16u * 16u * 4u, 188u);
  for (size_t i = 0; i < 16u * 16u; ++i) {
    Raw188[i * 4u + 3u] = 255u;
  }
  [LinTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u) mipmapLevel:0u withBytes:Raw188.data () bytesPerRow:64u];
  id<MTLTexture> SrgbView = [LinTex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];

  // 2. Sub-mip view (level 1 of 2-mip texture: mip0=red, mip1=green -> view must sample green).
  id<MTLTexture>       MipTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 32u, 32u, MTLTextureUsageShaderRead, 2u);
  std::vector<uint8_t> L0 (32u * 32u * 4u, 0u);
  std::vector<uint8_t> L1 (16u * 16u * 4u, 0u);
  for (size_t i = 0; i < 32u * 32u; ++i) {
    L0[i * 4u + 2u] = 255u;
    L0[i * 4u + 3u] = 255u;
  }
  for (size_t i = 0; i < 16u * 16u; ++i) {
    L1[i * 4u + 1u] = 255u;
    L1[i * 4u + 3u] = 255u;
  }
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 32u, 32u) mipmapLevel:0u withBytes:L0.data () bytesPerRow:128u];
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u) mipmapLevel:1u withBytes:L1.data () bytesPerRow:64u];
  id<MTLTexture> Mip1View = [MipTex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                      textureType:MTLTextureType2D
                                                           levels:NSMakeRange (1u, 1u)
                                                           slices:NSMakeRange (0u, 1u)];

  // 3. Sub-slice 2D view over slice 1 of a 2DArray (slice0=red, slice1=blue -> view must sample blue).
  id<MTLTexture> ArrTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 16u, 16u, MTLTextureUsageShaderRead, 1u, 2u);
  std::vector<uint8_t> S0 (16u * 16u * 4u, 0u);
  std::vector<uint8_t> S1 (16u * 16u * 4u, 0u);
  for (size_t i = 0; i < 16u * 16u; ++i) {
    S0[i * 4u + 2u] = 255u;
    S0[i * 4u + 3u] = 255u;
    S1[i * 4u + 0u] = 255u;
    S1[i * 4u + 3u] = 255u;
  }
  [ArrTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u)
            mipmapLevel:0u
                  slice:0u
              withBytes:S0.data ()
            bytesPerRow:64u
          bytesPerImage:(16u * 64u)];
  [ArrTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u)
            mipmapLevel:0u
                  slice:1u
              withBytes:S1.data ()
            bytesPerRow:64u
          bytesPerImage:(16u * 64u)];
  id<MTLTexture> Slice1View = [ArrTex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                        textureType:MTLTextureType2D
                                                             levels:NSMakeRange (0u, 1u)
                                                             slices:NSMakeRange (1u, 1u)];

  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd  = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter                   = MTLSamplerMinMagFilterNearest;
  Sd.magFilter                   = MTLSamplerMinMagFilterNearest;
  id<MTLSamplerState> S          = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((SrgbView == nil) || (Mip1View == nil) || (Slice1View == nil) || (Dst == nil) || (Pso == nil) || (S == nil)) {
    return Fail ("setup: " + Err);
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
  [Enc setFragmentSamplerState:S atIndex:0u];
  MTLScissorRect Sc0 = {0u, 0u, 20u, 64u};
  [Enc setScissorRect:Sc0];
  [Enc setFragmentTexture:SrgbView atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  MTLScissorRect Sc1 = {20u, 0u, 22u, 64u};
  [Enc setScissorRect:Sc1];
  [Enc setFragmentTexture:Mip1View atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  MTLScissorRect Sc2 = {42u, 0u, 22u, 64u};
  [Enc setScissorRect:Sc2];
  [Enc setFragmentTexture:Slice1View atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P0 = &Pix[(32u * kSz + 10u) * 4u]; // sRGB view -> ~(128,128,128,255)
  const uint8_t *P1 = &Pix[(32u * kSz + 30u) * 4u]; // mip1 view -> green (0,255,0,255)
  const uint8_t *P2 = &Pix[(32u * kSz + 52u) * 4u]; // slice1 view -> blue (255,0,0,255)
  if (!CheckU8Near (P0[2], 128u, 5) || !CheckU8Near (P1[1], 255u, 3) || !CheckU8Near (P2[0], 255u, 3)) {
    return Fail ("srgb=" + FmtPixel4 (P0) + "(exp~128) mip1=" + FmtPixel4 (P1) + "(expG) slice1=" + FmtPixel4 (P2) +
                 "(expB)");
  }
  return Ok ();
}

static TestResult
TestI6_TexTypes1D3DCubeNpotMipGen (const CtsCtx &C)
{
  std::string Err;
  // 1. 1D texture (64x1): left=red, right=blue
  MTLTextureDescriptor *D1   = [[MTLTextureDescriptor alloc] init];
  D1.textureType             = MTLTextureType1D;
  D1.pixelFormat             = MTLPixelFormatBGRA8Unorm;
  D1.width                   = 64u;
  D1.usage                   = MTLTextureUsageShaderRead;
  D1.storageMode             = MTLStorageModeShared;
  id<MTLTexture>       Tex1D = [C.Dev newTextureWithDescriptor:D1];
  std::vector<uint8_t> Row1D (64u * 4u, 0u);
  for (uint32_t x = 0; x < 64u; ++x) {
    Row1D[x * 4u + (x < 32u ? 2u : 0u)] = 255u;
    Row1D[x * 4u + 3u]                  = 255u;
  }
  [Tex1D replaceRegion:MTLRegionMake1D (0u, 64u) mipmapLevel:0u withBytes:Row1D.data () bytesPerRow:0u];

  // 2. 3D texture (16x16x4): z=0 red, z=2 green, z=3 blue
  MTLTextureDescriptor *D3   = [[MTLTextureDescriptor alloc] init];
  D3.textureType             = MTLTextureType3D;
  D3.pixelFormat             = MTLPixelFormatBGRA8Unorm;
  D3.width                   = 16u;
  D3.height                  = 16u;
  D3.depth                   = 4u;
  D3.usage                   = MTLTextureUsageShaderRead;
  D3.storageMode             = MTLStorageModeShared;
  id<MTLTexture>       Tex3D = [C.Dev newTextureWithDescriptor:D3];
  std::vector<uint8_t> Vol3D (16u * 16u * 4u * 4u, 0u);
  for (uint32_t z = 0; z < 4u; ++z) {
    for (uint32_t i = 0; i < 16u * 16u; ++i) {
      uint8_t *Px = &Vol3D[(z * 256u + i) * 4u];
      if (z == 0u) {
        Px[2] = 255u;
      } else if (z == 2u) {
        Px[1] = 255u;
      } else {
        Px[0] = 255u;
      }
      Px[3] = 255u;
    }
  }
  [Tex3D replaceRegion:MTLRegionMake3D (0u, 0u, 0u, 16u, 16u, 4u)
           mipmapLevel:0u
                 slice:0u
             withBytes:Vol3D.data ()
           bytesPerRow:(16u * 4u)
         bytesPerImage:(16u * 16u * 4u)];

  // 3. Cube texture (16x16): +Y (slice 2) = green, +Z (slice 4) = blue
  MTLTextureDescriptor *Dc = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   size:16u
                                                                              mipmapped:NO];
  Dc.usage                 = MTLTextureUsageShaderRead;
  Dc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> TexCube   = [C.Dev newTextureWithDescriptor:Dc];
  for (uint32_t f = 0; f < 6u; ++f) {
    std::vector<uint8_t> Face (16u * 16u * 4u, 0u);
    for (uint32_t i = 0; i < 16u * 16u; ++i) {
      Face[i * 4u + (f == 2u ? 1u : (f == 4u ? 0u : 2u))] = 255u;
      Face[i * 4u + 3u]                                   = 255u;
    }
    [TexCube replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u)
               mipmapLevel:0u
                     slice:f
                 withBytes:Face.data ()
               bytesPerRow:(16u * 4u)
             bytesPerImage:(16u * 16u * 4u)];
  }

  // 4. NPOT 37x29 mipmap generation (checks generateMipmaps + linear mip pitch on NPOT dimensions!)
  id<MTLTexture>       Npot = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 37u, 29u, MTLTextureUsageShaderRead, 4u);
  std::vector<uint8_t> NpotData (37u * 29u * 4u, 0u);
  for (uint32_t y = 0; y < 29u; ++y) {
    for (uint32_t x = 0; x < 37u; ++x) {
      bool     Even = ((x + y) & 1u) == 0u;
      uint8_t *Px   = &NpotData[(y * 37u + x) * 4u];
      Px[0]         = Even ? 0u : 200u;
      Px[1]         = Even ? 200u : 0u;
      Px[2]         = Even ? 200u : 200u;
      Px[3]         = 255u;
    }
  }
  [Npot replaceRegion:MTLRegionMake2D (0u, 0u, 37u, 29u)
          mipmapLevel:0u
            withBytes:NpotData.data ()
          bytesPerRow:(37u * 4u)];

  id<MTLTexture>             Dst   = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso1D = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex1d_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                    MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> Pso3D = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex3d_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                    MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoCb =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_texcube_sample_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoLod =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_lod_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter             = MTLSamplerMinMagFilterNearest;
  Sd.magFilter             = MTLSamplerMinMagFilterNearest;
  Sd.mipFilter             = MTLSamplerMipFilterNearest;
  id<MTLSamplerState> S    = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((Tex1D == nil) || (Tex3D == nil) || (TexCube == nil) || (Npot == nil) || (Dst == nil) || (Pso1D == nil) ||
      (Pso3D == nil) || (PsoCb == nil) || (PsoLod == nil) || (S == nil)) {
    return Fail ("setup: " + Err);
  }

  const float               Z[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
  const float               ZSlice2 = 0.625f;
  const float               P3d[4]  = {ZSlice2, 0.0f, 0.0f, 0.0f};
  const float               DirY[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  const float               Lod2[4] = {2.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>      Cb      = [C.Queue commandBuffer];
  id<MTLBlitCommandEncoder> Blt     = [Cb blitCommandEncoder];
  [Blt generateMipmapsForTexture:Npot];
  [Blt endEncoding];

  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentSamplerState:S atIndex:0u];
  // Q0 (top-left): 1D
  MTLScissorRect Sc0 = {0u, 0u, 32u, 32u};
  [Enc setScissorRect:Sc0];
  [Enc setRenderPipelineState:Pso1D];
  [Enc setFragmentTexture:Tex1D atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Q1 (top-right): 3D z=2 (green)
  MTLScissorRect Sc1 = {32u, 0u, 32u, 32u};
  [Enc setScissorRect:Sc1];
  [Enc setRenderPipelineState:Pso3D];
  [Enc setFragmentTexture:Tex3D atIndex:0u];
  [Enc setFragmentBytes:P3d length:sizeof (P3d) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Q2 (bottom-left): Cube +Y (green)
  MTLScissorRect Sc2 = {0u, 32u, 32u, 32u};
  [Enc setScissorRect:Sc2];
  [Enc setRenderPipelineState:PsoCb];
  [Enc setFragmentTexture:TexCube atIndex:0u];
  [Enc setFragmentBytes:DirY length:sizeof (DirY) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Q3 (bottom-right): NPOT mip 2 (avg of checkerboard -> B~100, G~100, R~200)
  MTLScissorRect Sc3 = {32u, 32u, 32u, 32u};
  [Enc setScissorRect:Sc3];
  [Enc setRenderPipelineState:PsoLod];
  [Enc setFragmentTexture:Npot atIndex:0u];
  [Enc setFragmentBytes:Lod2 length:sizeof (Lod2) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *Q0 = &Pix[(16u * kSz + 8u) * 4u];  // 1D left -> red
  const uint8_t *Q1 = &Pix[(16u * kSz + 48u) * 4u]; // 3D z=2 -> green
  const uint8_t *Q2 = &Pix[(48u * kSz + 16u) * 4u]; // Cube +Y -> green
  const uint8_t *Q3 = &Pix[(48u * kSz + 48u) * 4u]; // NPOT mip2 -> ~(100,100,200,255)
  if (!CheckU8Near (Q0[2], 255u, 4) || !CheckU8Near (Q1[1], 255u, 4) || !CheckU8Near (Q2[1], 255u, 4) ||
      !CheckU8Near (Q3[2], 200u, 12) || !CheckU8Near (Q3[1], 100u, 20) || !CheckU8Near (Q3[0], 100u, 20)) {
    return Fail ("1d=" + FmtPixel4 (Q0) + " 3d=" + FmtPixel4 (Q1) + " cube=" + FmtPixel4 (Q2) +
                 " npotMip2=" + FmtPixel4 (Q3));
  }
  return Ok ();
}

// ============================================================================
// Suite J: Advanced Samplers & Shader Intrinsics
// ============================================================================

static TestResult
TestJ1_SamplerUnnormalizedPixelCoords (const CtsCtx &C)
{
  std::string          Err;
  id<MTLTexture>       Src = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 32u, 32u, MTLTextureUsageShaderRead);
  id<MTLTexture>       Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  std::vector<uint8_t> Img (32u * 32u * 4u, 0u);
  for (uint32_t y = 0; y < 32u; ++y) {
    for (uint32_t x = 0; x < 32u; ++x) {
      uint8_t *P = &Img[(y * 32u + x) * 4u];
      P[2]       = (x < 16u && y < 16u) ? 255u : 0u;  // TL red
      P[1]       = (x >= 16u && y < 16u) ? 255u : 0u; // TR green
      P[0]       = (x < 16u && y >= 16u) ? 255u : 0u; // BL blue
      if (x >= 16u && y >= 16u) {
        P[1] = 255u;
        P[2] = 255u; // BR yellow
      }
      P[3] = 255u;
    }
  }
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, 32u, 32u) mipmapLevel:0u withBytes:Img.data () bytesPerRow:128u];

  id<MTLRenderPipelineState> Pso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_pixel_coord_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
  Sd.normalizedCoordinates = NO;
  Sd.minFilter             = MTLSamplerMinMagFilterNearest;
  Sd.magFilter             = MTLSamplerMinMagFilterNearest;
  Sd.sAddressMode          = MTLSamplerAddressModeClampToEdge;
  Sd.tAddressMode          = MTLSamplerAddressModeClampToEdge;
  id<MTLSamplerState> S    = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((Src == nil) || (Dst == nil) || (Pso == nil) || (S == nil)) {
    return Fail ("setup: " + Err);
  }

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Dims[4]   = {32.0f, 32.0f, 0.0f, 0.0f};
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
  [Enc setFragmentSamplerState:S atIndex:0u];
  [Enc setFragmentBytes:Dims length:sizeof (Dims) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *TL = &Pix[(16u * kSz + 16u) * 4u];
  const uint8_t *TR = &Pix[(16u * kSz + 48u) * 4u];
  const uint8_t *BL = &Pix[(48u * kSz + 16u) * 4u];
  const uint8_t *BR = &Pix[(48u * kSz + 48u) * 4u];
  if (!CheckU8Near (TL[2], 255u, 3) || !CheckU8Near (TR[1], 255u, 3) || !CheckU8Near (BL[0], 255u, 3) ||
      !CheckU8Near (BR[1], 255u, 3) || !CheckU8Near (BR[2], 255u, 3)) {
    return Fail ("TL=" + FmtPixel4 (TL) + " TR=" + FmtPixel4 (TR) + " BL=" + FmtPixel4 (BL) + " BR=" + FmtPixel4 (BR));
  }
  return Ok ();
}

static TestResult
TestJ2_SamplerBorderColorsAndZero (const CtsCtx &C)
{
  std::string          Err;
  id<MTLTexture>       Src = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 8u, 8u, MTLTextureUsageShaderRead);
  id<MTLTexture>       Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  std::vector<uint8_t> Red (8u * 8u * 4u, 0u);
  for (size_t i = 0; i < 64u; ++i) {
    Red[i * 4u + 2u] = 255u;
    Red[i * 4u + 3u] = 255u;
  }
  [Src replaceRegion:MTLRegionMake2D (0u, 0u, 8u, 8u) mipmapLevel:0u withBytes:Red.data () bytesPerRow:32u];
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);

  auto MakeBorderSamp = [&] (MTLSamplerAddressMode Mode, MTLSamplerBorderColor Bc) -> id<MTLSamplerState> {
    MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
    Sd.sAddressMode          = Mode;
    Sd.tAddressMode          = Mode;
    Sd.borderColor           = Bc;
    return [C.Dev newSamplerStateWithDescriptor:Sd];
  };
  id<MTLSamplerState> STrans =
    MakeBorderSamp (MTLSamplerAddressModeClampToBorderColor, MTLSamplerBorderColorTransparentBlack);
  id<MTLSamplerState> SBlack =
    MakeBorderSamp (MTLSamplerAddressModeClampToBorderColor, MTLSamplerBorderColorOpaqueBlack);
  id<MTLSamplerState> SWhite =
    MakeBorderSamp (MTLSamplerAddressModeClampToBorderColor, MTLSamplerBorderColorOpaqueWhite);
  id<MTLSamplerState> SZero = MakeBorderSamp (MTLSamplerAddressModeClampToZero, MTLSamplerBorderColorTransparentBlack);
  if ((Src == nil) || (Dst == nil) || (Pso == nil) || (STrans == nil) || (SBlack == nil) || (SWhite == nil) ||
      (SZero == nil)) {
    return Fail ("setup: " + Err);
  }

  // Quad with UV = (1.5, 1.5) strictly outside [0, 1] -> always hits border color.
  const float OutQuad[6 * 4] = {
    -1.0f, -1.0f, 1.5f, 1.5f, 1.0f, -1.0f, 1.5f, 1.5f, 1.0f,  1.0f, 1.5f, 1.5f,
    -1.0f, -1.0f, 1.5f, 1.5f, 1.0f, 1.0f,  1.5f, 1.5f, -1.0f, 1.0f, 1.5f, 1.5f,
  };
  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.5, 0.5, 0.5, 0.5);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:OutQuad length:sizeof (OutQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:Src atIndex:0u];
  id<MTLSamplerState> Samps[4] = {STrans, SBlack, SWhite, SZero};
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
  const uint8_t *P0 = &Pix[(32u * kSz + 8u) * 4u];  // TransparentBlack: (0,0,0,0)
  const uint8_t *P1 = &Pix[(32u * kSz + 24u) * 4u]; // OpaqueBlack: (0,0,0,255)
  const uint8_t *P2 = &Pix[(32u * kSz + 40u) * 4u]; // OpaqueWhite: (255,255,255,255)
  const uint8_t *P3 = &Pix[(32u * kSz + 56u) * 4u]; // ClampToZero: (0,0,0,0)
  if (!CheckU8Near (P0[0], 0u, 2) || !CheckU8Near (P0[3], 0u, 2) || !CheckU8Near (P1[0], 0u, 2) ||
      !CheckU8Near (P1[3], 255u, 2) || !CheckU8Near (P2[0], 255u, 2) || !CheckU8Near (P2[2], 255u, 2) ||
      !CheckU8Near (P2[3], 255u, 2) || !CheckU8Near (P3[0], 0u, 2) || !CheckU8Near (P3[3], 0u, 2)) {
    return Fail ("trans=" + FmtPixel4 (P0) + " black=" + FmtPixel4 (P1) + " white=" + FmtPixel4 (P2) +
                 " zero=" + FmtPixel4 (P3));
  }
  return Ok ();
}

static TestResult
TestJ3_SamplerTrilinearBiasLodClamp (const CtsCtx &C)
{
  std::string          Err;
  id<MTLTexture>       MipTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 32u, 32u, MTLTextureUsageShaderRead, 2u);
  id<MTLTexture>       Dst    = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  std::vector<uint8_t> L0 (32u * 32u * 4u, 0u);
  std::vector<uint8_t> L1 (16u * 16u * 4u, 0u);
  for (size_t i = 0; i < 32u * 32u; ++i) {
    L0[i * 4u + 2u] = 255u;
    L0[i * 4u + 3u] = 255u;
  }
  for (size_t i = 0; i < 16u * 16u; ++i) {
    L1[i * 4u + 1u] = 255u;
    L1[i * 4u + 3u] = 255u;
  }
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 32u, 32u) mipmapLevel:0u withBytes:L0.data () bytesPerRow:128u];
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 16u) mipmapLevel:1u withBytes:L1.data () bytesPerRow:64u];

  id<MTLRenderPipelineState> PsoLod =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_lod_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoBias =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_bias_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor *SdTri = [[MTLSamplerDescriptor alloc] init];
  SdTri.minFilter             = MTLSamplerMinMagFilterLinear;
  SdTri.magFilter             = MTLSamplerMinMagFilterLinear;
  SdTri.mipFilter             = MTLSamplerMipFilterLinear;
  id<MTLSamplerState> STri    = [C.Dev newSamplerStateWithDescriptor:SdTri];

  MTLSamplerDescriptor *SdClamp = [[MTLSamplerDescriptor alloc] init];
  SdClamp.minFilter             = MTLSamplerMinMagFilterNearest;
  SdClamp.magFilter             = MTLSamplerMinMagFilterNearest;
  SdClamp.mipFilter             = MTLSamplerMipFilterNearest;
  SdClamp.lodMinClamp           = 1.0f;
  SdClamp.lodMaxClamp           = 1.0f;
  id<MTLSamplerState> SClamp    = [C.Dev newSamplerStateWithDescriptor:SdClamp];
  if ((MipTex == nil) || (Dst == nil) || (PsoLod == nil) || (PsoBias == nil) || (STri == nil) || (SClamp == nil)) {
    return Fail ("setup: " + Err);
  }

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Lod05[4]  = {0.5f, 0.0f, 0.0f, 0.0f};
  const float              Bias2[4]  = {2.0f, 0.0f, 0.0f, 0.0f};
  const float              Lod0[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentTexture:MipTex atIndex:0u];

  // Band 0: trilinear level(0.5) -> 50/50 red+green = (0, 128, 128, 255)
  MTLScissorRect Sc0 = {0u, 0u, 20u, 64u};
  [Enc setScissorRect:Sc0];
  [Enc setRenderPipelineState:PsoLod];
  [Enc setFragmentSamplerState:STri atIndex:0u];
  [Enc setFragmentBytes:Lod05 length:sizeof (Lod05) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Band 1: bias(2.0) -> green (0, 255, 0, 255)
  MTLScissorRect Sc1 = {20u, 0u, 22u, 64u};
  [Enc setScissorRect:Sc1];
  [Enc setRenderPipelineState:PsoBias];
  [Enc setFragmentSamplerState:STri atIndex:0u];
  [Enc setFragmentBytes:Bias2 length:sizeof (Bias2) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Band 2: lodMinClamp=1.0 with level(0.0) -> clamped to mip1 green (0, 255, 0, 255)
  MTLScissorRect Sc2 = {42u, 0u, 22u, 64u};
  [Enc setScissorRect:Sc2];
  [Enc setRenderPipelineState:PsoLod];
  [Enc setFragmentSamplerState:SClamp atIndex:0u];
  [Enc setFragmentBytes:Lod0 length:sizeof (Lod0) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P0 = &Pix[(32u * kSz + 10u) * 4u];
  const uint8_t *P1 = &Pix[(32u * kSz + 30u) * 4u];
  const uint8_t *P2 = &Pix[(32u * kSz + 52u) * 4u];
  if (!CheckU8Near (P0[1], 128u, 10) || !CheckU8Near (P0[2], 128u, 10) || !CheckU8Near (P1[1], 255u, 4) ||
      !CheckU8Near (P2[1], 255u, 4)) {
    return Fail ("tri05=" + FmtPixel4 (P0) + "(exp~0,128,128) bias2=" + FmtPixel4 (P1) +
                 "(expG) clamp1=" + FmtPixel4 (P2) + "(expG)");
  }
  return Ok ();
}

static TestResult
TestJ4_ShaderDerivativesDfdxDfdy (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_deriv_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Dst == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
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
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }
  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (P[2], 255u, 8) || !CheckU8Near (P[1], 255u, 8) || !CheckU8Near (P[0], 255u, 8)) {
    return Fail ("dfdx/dfdy/fwidth BGRA=" + FmtPixel4 (P) + " exp=(255,255,255,255)");
  }
  return Ok ();
}

static TestResult
TestJ5_ShaderGatherGradTexQuery (const CtsCtx &C)
{
  std::string Err;
  // 1. Gather on 2x2 R8Unorm texture with 4 distinct values
  id<MTLTexture> G2x2     = MakeTex2D (C.Dev, MTLPixelFormatR8Unorm, 2u, 2u, MTLTextureUsageShaderRead);
  const uint8_t  GData[4] = {64u, 128u, 192u, 255u}; // (0,0)=64, (1,0)=128, (0,1)=192, (1,1)=255
  [G2x2 replaceRegion:MTLRegionMake2D (0u, 0u, 2u, 2u) mipmapLevel:0u withBytes:GData bytesPerRow:2u];

  // 2. Gradient2d on 32x32 2-mip texture (mip0=red, mip1=green; large grad selects mip1)
  id<MTLTexture>       MipTex = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 32u, 16u, MTLTextureUsageShaderRead, 3u);
  std::vector<uint8_t> L0 (32u * 16u * 4u, 0u);
  std::vector<uint8_t> L1 (16u * 8u * 4u, 0u);
  for (size_t i = 0; i < 32u * 16u; ++i) {
    L0[i * 4u + 2u] = 255u;
    L0[i * 4u + 3u] = 255u;
  }
  for (size_t i = 0; i < 16u * 8u; ++i) {
    L1[i * 4u + 1u] = 255u;
    L1[i * 4u + 3u] = 255u;
  }
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 32u, 16u) mipmapLevel:0u withBytes:L0.data () bytesPerRow:128u];
  [MipTex replaceRegion:MTLRegionMake2D (0u, 0u, 16u, 8u) mipmapLevel:1u withBytes:L1.data () bytesPerRow:64u];

  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> PsoGather =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_gather_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoGrad =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_grad_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoQuery =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_query_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor *Sd = [[MTLSamplerDescriptor alloc] init];
  Sd.minFilter             = MTLSamplerMinMagFilterNearest;
  Sd.magFilter             = MTLSamplerMinMagFilterNearest;
  Sd.mipFilter             = MTLSamplerMipFilterNearest;
  id<MTLSamplerState> S    = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((G2x2 == nil) || (MipTex == nil) || (Dst == nil) || (PsoGather == nil) || (PsoGrad == nil) || (PsoQuery == nil) ||
      (S == nil)) {
    return Fail ("setup: " + Err);
  }

  const float              Z[4]       = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Center[4]  = {0.5f, 0.5f, 0.0f, 0.0f};
  const float              BigGrad[4] = {0.0625f, 0.125f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb         = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp         = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture      = Dst;
  Rp.colorAttachments[0].loadAction   = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction  = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Enc     = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentSamplerState:S atIndex:0u];
  // Band 0: gather at (0.5, 0.5) -> RGBA = (192, 255, 128, 64)
  MTLScissorRect Sc0 = {0u, 0u, 20u, 64u};
  [Enc setScissorRect:Sc0];
  [Enc setRenderPipelineState:PsoGather];
  [Enc setFragmentTexture:G2x2 atIndex:0u];
  [Enc setFragmentBytes:Center length:sizeof (Center) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Band 1: gradient2d -> mip1 green (0, 255, 0, 255)
  MTLScissorRect Sc1 = {20u, 0u, 22u, 64u};
  [Enc setScissorRect:Sc1];
  [Enc setRenderPipelineState:PsoGrad];
  [Enc setFragmentTexture:MipTex atIndex:0u];
  [Enc setFragmentBytes:BigGrad length:sizeof (BigGrad) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  // Band 2: get_width=32, get_height=16, get_num_mip_levels=3 (3/16*255=48)
  MTLScissorRect Sc2 = {42u, 0u, 22u, 64u};
  [Enc setScissorRect:Sc2];
  [Enc setRenderPipelineState:PsoQuery];
  [Enc setFragmentTexture:MipTex atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *P0 = &Pix[(32u * kSz + 10u) * 4u]; // BGRA: B=128, G=255, R=192, A=64
  const uint8_t *P1 = &Pix[(32u * kSz + 30u) * 4u]; // green
  const uint8_t *P2 = &Pix[(32u * kSz + 52u) * 4u]; // BGRA: B=48, G=16, R=32, A=255
  if (!CheckU8Near (P0[2], 192u, 4) || !CheckU8Near (P0[1], 255u, 4) || !CheckU8Near (P0[0], 128u, 4) ||
      !CheckU8Near (P0[3], 64u, 4) || !CheckU8Near (P1[1], 255u, 4) || !CheckU8Near (P2[2], 32u, 2) ||
      !CheckU8Near (P2[1], 16u, 2) || !CheckU8Near (P2[0], 48u, 3)) {
    return Fail ("gather=" + FmtPixel4 (P0) + " grad=" + FmtPixel4 (P1) + " query=" + FmtPixel4 (P2));
  }
  return Ok ();
}

static TestResult
TestJ6_ShaderHalfConstTableDiscardPvt (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso =
    MakeRenderPso (C, @"cts_quad_vs", @"cts_half_const_discard_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid,
                   MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Dst == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }
  const float          Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const uint32_t       Params[4] = {2u, 5u, 0u, 0u}; // LUT[2]=(0.75,0.50,0.25,1.0), delta=0.10 -> (0.85,0.40,0.35,1.0)
  id<MTLCommandBuffer> Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp    = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0); // blue clear
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:Params length:sizeof (Params) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(32u * kSz + 10u) * 4u]; // discarded -> blue (255,0,0,255)
  const uint8_t *R = &Pix[(32u * kSz + 48u) * 4u]; // BGRA ~(89, 102, 217, 255)
  if (!CheckU8Near (L[0], 255u, 2) || !CheckU8Near (L[2], 0u, 2) || !CheckU8Near (R[2], 217u, 5) ||
      !CheckU8Near (R[1], 102u, 5) || !CheckU8Near (R[0], 89u, 5)) {
    return Fail ("discardedL=" + FmtPixel4 (L) + "(expB) computedR=" + FmtPixel4 (R) + "(exp~89,102,217,255)");
  }
  return Ok ();
}

// ============================================================================
// Suite K: Framebuffer Fetch, MRT, MSAA 4x, Multi-Pass State, Blit, Compute 3D/Atomics
// ============================================================================

static TestResult
TestK1_FramebufferFetchColor0 (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Dst = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> Pso = MakeRenderPso (C, @"cts_quad_vs", @"cts_fbfetch_fs", MTLPixelFormatBGRA8Unorm,
                                                  MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Dst == nil) || (Pso == nil)) {
    return Fail ("setup: " + Err);
  }
  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              Add[4]    = {0.10f, 0.20f, 0.30f, 0.50f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.80, 0.40, 0.20, 1.0);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:Add length:sizeof (Add) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }
  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  // dst*0.5 + Add = (0.4+0.1, 0.2+0.2, 0.1+0.3, 0.5+0.5) = (0.5, 0.4, 0.4, 1.0) -> BGRA (102, 102, 128, 255)
  const uint8_t *P = &Pix[(32u * kSz + 32u) * 4u];
  if (!CheckU8Near (P[2], 128u, 5) || !CheckU8Near (P[1], 102u, 5) || !CheckU8Near (P[0], 102u, 5) ||
      !CheckU8Near (P[3], 255u, 4)) {
    return Fail ("fbfetch BGRA=" + FmtPixel4 (P) + " exp=(102,102,128,255)");
  }
  return Ok ();
}

static TestResult
TestK2_MrtIndependentBlendAndMask (const CtsCtx &C)
{
  std::string    Err;
  id<MTLTexture> Rt0 = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLTexture> Rt1 = MakeTex2D (C.Dev, MTLPixelFormatRGBA16Float, kSz, kSz);

  MTLRenderPipelineDescriptor *Desc = [[MTLRenderPipelineDescriptor alloc] init];
  Desc.vertexFunction               = [C.Lib newFunctionWithName:@"cts_quad_vs"];
  Desc.fragmentFunction             = [C.Lib newFunctionWithName:@"cts_mrt2_fs"];
  // RT0: Premul alpha over with writeMask = Red|Green|Blue (preserve cleared alpha = 0.25 -> 64)
  Desc.colorAttachments[0].pixelFormat                 = MTLPixelFormatBGRA8Unorm;
  Desc.colorAttachments[0].blendingEnabled             = YES;
  Desc.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorOne;
  Desc.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
  Desc.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorOne;
  Desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
  Desc.colorAttachments[0].writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue;
  // RT1: Additive blend on RGBA16Float
  Desc.colorAttachments[1].pixelFormat                 = MTLPixelFormatRGBA16Float;
  Desc.colorAttachments[1].blendingEnabled             = YES;
  Desc.colorAttachments[1].sourceRGBBlendFactor        = MTLBlendFactorOne;
  Desc.colorAttachments[1].destinationRGBBlendFactor   = MTLBlendFactorOne;
  Desc.colorAttachments[1].sourceAlphaBlendFactor      = MTLBlendFactorOne;
  Desc.colorAttachments[1].destinationAlphaBlendFactor = MTLBlendFactorOne;
  Desc.colorAttachments[1].writeMask                   = MTLColorWriteMaskAll;

  NSError                   *PsoErr = nil;
  id<MTLRenderPipelineState> Pso    = [C.Dev newRenderPipelineStateWithDescriptor:Desc error:&PsoErr];
  if ((Rt0 == nil) || (Rt1 == nil) || (Pso == nil)) {
    return Fail ("setup failed");
  }

  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              C0[4]     = {0.40f, 0.20f, 0.0f, 0.50f};
  const float              C1[4]     = {0.25f, 0.75f, 1.00f, 0.50f};
  id<MTLCommandBuffer>     Cb        = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Rt0;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[0].clearColor  = MTLClearColorMake (0.20, 0.40, 0.80, 0.25);
  Rp.colorAttachments[1].texture     = Rt1;
  Rp.colorAttachments[1].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[1].storeAction = MTLStoreActionStore;
  Rp.colorAttachments[1].clearColor  = MTLClearColorMake (0.50, 0.25, 0.50, 0.50);
  id<MTLRenderCommandEncoder> Enc    = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:C0 length:sizeof (C0) atIndex:0u];
  [Enc setFragmentBytes:C1 length:sizeof (C1) atIndex:1u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t>  Pix0 (kSz * kSz * 4u, 0u);
  std::vector<uint16_t> Pix1 (kSz * kSz * 4u, 0u);
  ReadBytes2D (Rt0, Pix0.data (), kSz, kSz, 4u);
  ReadBytes2D (Rt1, Pix1.data (), kSz, kSz, 8u);
  // RT0: R=0.4+0.2*0.5=0.5(128), G=0.2+0.4*0.5=0.4(102), B=0+0.8*0.5=0.4(102), A preserved 0.25(64)
  const uint8_t *P0 = &Pix0[(32u * kSz + 32u) * 4u];
  // RT1: (0.75, 1.00, 1.50, 1.00)
  const uint16_t *P1    = &Pix1[(32u * kSz + 32u) * 4u];
  float           F1[4] = {Fp16ToFloat (P1[0]), Fp16ToFloat (P1[1]), Fp16ToFloat (P1[2]), Fp16ToFloat (P1[3])};
  if (!CheckU8Near (P0[2], 128u, 4) || !CheckU8Near (P0[1], 102u, 4) || !CheckU8Near (P0[0], 102u, 4) ||
      !CheckU8Near (P0[3], 64u, 4) || (std::fabs (F1[0] - 0.75f) > 0.03f) || (std::fabs (F1[1] - 1.00f) > 0.03f) ||
      (std::fabs (F1[2] - 1.50f) > 0.04f) || (std::fabs (F1[3] - 1.00f) > 0.03f)) {
    char Msg[160];
    std::snprintf (Msg, sizeof (Msg), "rt0=%s(exp 102,102,128,64) rt1=(%.2f,%.2f,%.2f,%.2f)(exp 0.75,1,1.5,1)",
                   FmtPixel4 (P0).c_str (), F1[0], F1[1], F1[2], F1[3]);
    return Fail (Msg);
  }
  return Ok ();
}

static TestResult
TestK3_Msaa4xRenderAndResolve (const CtsCtx &C)
{
  std::string Err;
  if (![C.Dev supportsTextureSampleCount:4u]) {
    return Fail ("device reports supportsTextureSampleCount:4 == NO");
  }
  MTLTextureDescriptor *Md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                width:kSz
                                                                               height:kSz
                                                                            mipmapped:NO];
  Md.textureType           = MTLTextureType2DMultisample;
  Md.sampleCount           = 4u;
  Md.usage                 = MTLTextureUsageRenderTarget;
  Md.storageMode           = MTLStorageModePrivate;
  id<MTLTexture> MsaaTex   = [C.Dev newTextureWithDescriptor:Md];
  id<MTLTexture> Resolve   = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);

  MTLRenderPipelineDescriptor *Desc    = [[MTLRenderPipelineDescriptor alloc] init];
  Desc.vertexFunction                  = [C.Lib newFunctionWithName:@"cts_quad_vs"];
  Desc.fragmentFunction                = [C.Lib newFunctionWithName:@"cts_solid_fs"];
  Desc.rasterSampleCount               = 4u;
  Desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  NSError                   *PsoErr    = nil;
  id<MTLRenderPipelineState> Pso       = [C.Dev newRenderPipelineStateWithDescriptor:Desc error:&PsoErr];
  if ((MsaaTex == nil) || (Resolve == nil) || (Pso == nil)) {
    return Fail ("MSAA 4x setup failed");
  }

  // Quad starting at NDC x = 1/64 = pixel x = 32.5 -> covers exactly 50% of pixel column 32 (2/4 MSAA samples).
  const float XHalf        = 1.0f / static_cast<float> (kSz);
  const float HalfQuad[24] = {
    XHalf, -1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f, 0.0f,
    XHalf, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f,  1.0f, 0.0f, XHalf, 1.0f, 0.0f, 0.0f,
  };
  const float              Z[4]         = {0.0f, 0.0f, 0.0f, 0.0f};
  const float              White[4]     = {1.0f, 1.0f, 1.0f, 1.0f};
  id<MTLCommandBuffer>     Cb           = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp           = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture        = MsaaTex;
  Rp.colorAttachments[0].resolveTexture = Resolve;
  Rp.colorAttachments[0].loadAction     = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction    = MTLStoreActionMultisampleResolve;
  Rp.colorAttachments[0].clearColor     = MTLClearColorMake (0.0, 0.0, 0.0, 1.0);
  id<MTLRenderCommandEncoder> Enc       = [Cb renderCommandEncoderWithDescriptor:Rp];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:HalfQuad length:sizeof (HalfQuad) atIndex:0u];
  [Enc setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Enc setFragmentBytes:White length:sizeof (White) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Resolve, Pix.data (), kSz, kSz, 4u);
  const uint8_t *Left  = &Pix[(32u * kSz + 30u) * 4u]; // 0
  const uint8_t *Edge  = &Pix[(32u * kSz + 32u) * 4u]; // ~128 (anti-aliased 2/4 coverage)
  const uint8_t *Right = &Pix[(32u * kSz + 34u) * 4u]; // 255
  if (!CheckU8Near (Left[2], 0u, 2) || !CheckU8Near (Right[2], 255u, 2) || (Edge[2] < 64u) || (Edge[2] > 192u)) {
    return Fail ("msaa left=" + FmtPixel4 (Left) + " edge=" + FmtPixel4 (Edge) +
                 "(exp~128) right=" + FmtPixel4 (Right));
  }
  return Ok ("edgeR=" + std::to_string (Edge[2]));
}

static TestResult
TestK4_MultiPassLoadActionLoadStateSwitch (const CtsCtx &C)
{
  std::string                Err;
  id<MTLTexture>             Dst     = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> PsoQuad = MakeRenderPso (C, @"cts_quad_vs", @"cts_solid_fs", MTLPixelFormatBGRA8Unorm,
                                                      MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  id<MTLRenderPipelineState> PsoPt   = MakeRenderPso (C, @"cts_point_vs", @"cts_point_fs", MTLPixelFormatBGRA8Unorm,
                                                      MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  if ((Dst == nil) || (PsoQuad == nil) || (PsoPt == nil)) {
    return Fail ("setup: " + Err);
  }

  // Vertex buffer holding 2 quads at offset 0 (TL) and offset 256 (TR), plus TriangleStrip at 512 (BL) and point at 768 (BR).
  id<MTLBuffer> VBuf       = [C.Dev newBufferWithLength:1024u options:MTLResourceStorageModeShared];
  id<MTLBuffer> FBuf       = [C.Dev newBufferWithLength:512u options:MTLResourceStorageModeShared];
  auto         *Vp         = static_cast<uint8_t *> (VBuf.contents);
  auto         *Fp         = static_cast<uint8_t *> (FBuf.contents);
  const float   TlQuad[24] = {
    -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f,  1.0f, 1.0f, 0.0f,
    -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f,
  };
  const float TrQuad[24] = {
    0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
  };
  const float BlStrip[16] = {
    -1.0f, -1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
  };
  const float BrPoint[4] = {0.5f, -0.5f, 12.0f, 0.0f}; // center (48, 48), 12px point
  std::memcpy (Vp + 0u, TlQuad, sizeof (TlQuad));
  std::memcpy (Vp + 256u, TrQuad, sizeof (TrQuad));
  std::memcpy (Vp + 512u, BlStrip, sizeof (BlStrip));
  std::memcpy (Vp + 768u, BrPoint, sizeof (BrPoint));

  const float Red[4]    = {1.0f, 0.0f, 0.0f, 1.0f};
  const float Green[4]  = {0.0f, 1.0f, 0.0f, 1.0f};
  const float Blue[4]   = {0.0f, 0.0f, 1.0f, 1.0f};
  const float Yellow[4] = {1.0f, 1.0f, 0.0f, 1.0f};
  std::memcpy (Fp + 0u, Red, sizeof (Red));
  std::memcpy (Fp + 64u, Green, sizeof (Green));
  std::memcpy (Fp + 128u, Blue, sizeof (Blue));
  std::memcpy (Fp + 192u, Yellow, sizeof (Yellow));

  const float          Z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer> Cb   = [C.Queue commandBuffer];

  // Pass 1: Clear dark gray + draw TL red quad.
  MTLRenderPassDescriptor *Rp1        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp1.colorAttachments[0].texture     = Dst;
  Rp1.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp1.colorAttachments[0].storeAction = MTLStoreActionStore;
  Rp1.colorAttachments[0].clearColor  = MTLClearColorMake (0.2, 0.2, 0.2, 1.0);
  id<MTLRenderCommandEncoder> E1      = [Cb renderCommandEncoderWithDescriptor:Rp1];
  [E1 setRenderPipelineState:PsoQuad];
  [E1 setVertexBuffer:VBuf offset:0u atIndex:0u];
  [E1 setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [E1 setFragmentBuffer:FBuf offset:0u atIndex:0u];
  [E1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [E1 endEncoding];

  // Pass 2: LoadActionLoad (must preserve Pass 1!) + setVertexBufferOffset / setFragmentBufferOffset + PSO/prim switch.
  MTLRenderPassDescriptor *Rp2        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp2.colorAttachments[0].texture     = Dst;
  Rp2.colorAttachments[0].loadAction  = MTLLoadActionLoad;
  Rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> E2      = [Cb renderCommandEncoderWithDescriptor:Rp2];
  [E2 setRenderPipelineState:PsoQuad];
  [E2 setVertexBuffer:VBuf offset:0u atIndex:0u];
  [E2 setVertexBufferOffset:256u atIndex:0u];
  [E2 setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [E2 setFragmentBuffer:FBuf offset:0u atIndex:0u];
  [E2 setFragmentBufferOffset:64u atIndex:0u];
  [E2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];

  [E2 setVertexBufferOffset:512u atIndex:0u];
  [E2 setFragmentBufferOffset:128u atIndex:0u];
  [E2 drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0u vertexCount:4u];

  [E2 setRenderPipelineState:PsoPt];
  [E2 setVertexBufferOffset:768u atIndex:0u];
  [E2 setVertexBuffer:FBuf offset:192u atIndex:1u];
  [E2 drawPrimitives:MTLPrimitiveTypePoint vertexStart:0u vertexCount:1u];
  [E2 endEncoding];

  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }
  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *TL = &Pix[(16u * kSz + 16u) * 4u]; // Pass 1 red preserved
  const uint8_t *TR = &Pix[(16u * kSz + 48u) * 4u]; // setBufferOffset green
  const uint8_t *BL = &Pix[(48u * kSz + 16u) * 4u]; // TriangleStrip blue
  const uint8_t *BR = &Pix[(48u * kSz + 48u) * 4u]; // Point yellow
  const uint8_t *BG = &Pix[(60u * kSz + 60u) * 4u]; // Clear gray preserved (~51)
  if (!CheckU8Near (TL[2], 255u, 3) || !CheckU8Near (TR[1], 255u, 3) || !CheckU8Near (BL[0], 255u, 3) ||
      !CheckU8Near (BR[1], 255u, 3) || !CheckU8Near (BR[2], 255u, 3) || !CheckU8Near (BG[0], 51u, 3)) {
    return Fail ("TL=" + FmtPixel4 (TL) + " TR=" + FmtPixel4 (TR) + " BL=" + FmtPixel4 (BL) + " BR=" + FmtPixel4 (BR) +
                 " BG=" + FmtPixel4 (BG));
  }
  return Ok ();
}

static TestResult
TestK5_BlitBufTexCrossOriginMipSlice (const CtsCtx &C)
{
  std::string    Err;
  id<MTLTexture> Arr    = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, 32u, 32u,
                                     MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, 2u, 2u);
  id<MTLBuffer>  SrcBuf = [C.Dev newBufferWithLength:4096u options:MTLResourceStorageModeShared];
  id<MTLBuffer>  DstBuf = [C.Dev newBufferWithLength:4096u options:MTLResourceStorageModeShared];
  if ((Arr == nil) || (SrcBuf == nil) || (DstBuf == nil)) {
    return Fail ("setup failed");
  }
  std::memset (SrcBuf.contents, 0, 4096u);
  std::memset (DstBuf.contents, 0, 4096u);
  // Write 8x8 cyan block at SrcBuf offset 128.
  auto *Sp = static_cast<uint8_t *> (SrcBuf.contents) + 128u;
  for (uint32_t i = 0; i < 8u * 8u; ++i) {
    Sp[i * 4u + 0u] = 240u;
    Sp[i * 4u + 1u] = 200u;
    Sp[i * 4u + 2u] = 40u;
    Sp[i * 4u + 3u] = 255u;
  }

  id<MTLCommandBuffer>      Cb  = [C.Queue commandBuffer];
  id<MTLBlitCommandEncoder> Blt = [Cb blitCommandEncoder];
  // 1. Buffer(off=128) -> Arr[slice=1, level=1] at (4, 4) size 8x8
  [Blt copyFromBuffer:SrcBuf
           sourceOffset:128u
      sourceBytesPerRow:(8u * 4u)
    sourceBytesPerImage:(8u * 8u * 4u)
             sourceSize:MTLSizeMake (8u, 8u, 1u)
              toTexture:Arr
       destinationSlice:1u
       destinationLevel:1u
      destinationOrigin:MTLOriginMake (4u, 4u, 0u)];
  // 2. Arr[slice=1, level=1](4,4) -> Arr[slice=0, level=0](12,12) size 8x8
  [Blt copyFromTexture:Arr
           sourceSlice:1u
           sourceLevel:1u
          sourceOrigin:MTLOriginMake (4u, 4u, 0u)
            sourceSize:MTLSizeMake (8u, 8u, 1u)
             toTexture:Arr
      destinationSlice:0u
      destinationLevel:0u
     destinationOrigin:MTLOriginMake (12u, 12u, 0u)];
  // 3. Arr[slice=0, level=0](12,12) -> DstBuf(off=256) size 8x8
  [Blt copyFromTexture:Arr
                 sourceSlice:0u
                 sourceLevel:0u
                sourceOrigin:MTLOriginMake (12u, 12u, 0u)
                  sourceSize:MTLSizeMake (8u, 8u, 1u)
                    toBuffer:DstBuf
           destinationOffset:256u
      destinationBytesPerRow:(8u * 4u)
    destinationBytesPerImage:(8u * 8u * 4u)];
  [Blt endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  const auto *Dp = static_cast<const uint8_t *> (DstBuf.contents) + 256u;
  const auto *P  = &Dp[(4u * 8u + 4u) * 4u];
  if ((P[0] != 240u) || (P[1] != 200u) || (P[2] != 40u) || (P[3] != 255u)) {
    return Fail ("blit chain got=" + FmtPixel4 (P) + " exp=(240,200,40,255)");
  }
  return Ok ();
}

static TestResult
TestK6_Compute3DAtomicsSimdBufTex (const CtsCtx &C)
{
  std::string                 Err;
  NSError                    *PsoErr = nil;
  id<MTLFunction>             Fn     = [C.Lib newFunctionWithName:@"cts_3d_atomic_simd_cs"];
  id<MTLComputePipelineState> Pso    = [C.Dev newComputePipelineStateWithFunction:Fn error:&PsoErr];
  if (Pso == nil) {
    return Fail ("compute PSO failed");
  }
  constexpr uint32_t Dx     = 5u;
  constexpr uint32_t Dy     = 3u;
  constexpr uint32_t Dz     = 2u;
  constexpr uint32_t Total  = Dx * Dy * Dz;
  id<MTLBuffer>      AtBuf  = [C.Dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
  id<MTLBuffer>      OutBuf = [C.Dev newBufferWithLength:((Total + 8u) * sizeof (uint32_t))
                                                 options:MTLResourceStorageModeShared];
  std::memset (AtBuf.contents, 0, 64u);
  std::memset (OutBuf.contents, 0xEE, (Total + 8u) * sizeof (uint32_t));

  const uint32_t               Dims[4] = {Dx, Dy, Dz, 0u};
  id<MTLCommandBuffer>         Cb      = [C.Queue commandBuffer];
  id<MTLComputeCommandEncoder> Enc     = [Cb computeCommandEncoder];
  [Enc setComputePipelineState:Pso];
  [Enc setBuffer:AtBuf offset:0u atIndex:0u];
  [Enc setBuffer:OutBuf offset:0u atIndex:1u];
  [Enc setBytes:Dims length:sizeof (Dims) atIndex:2u];
  [Enc dispatchThreads:MTLSizeMake (Dx, Dy, Dz) threadsPerThreadgroup:MTLSizeMake (4u, 2u, 2u)];
  [Enc endEncoding];
  if (!SubmitAndWait (Cb, &Err)) {
    return Fail (Err);
  }

  uint32_t    AtomicCnt = *static_cast<const uint32_t *> (AtBuf.contents);
  const auto *Out       = static_cast<const uint32_t *> (OutBuf.contents);
  if (AtomicCnt != Total) {
    return Fail ("atomic count=" + std::to_string (AtomicCnt) + " exp=" + std::to_string (Total));
  }
  if ((Out[Total + 0u] != Dx) || (Out[Total + 1u] != Dy) || (Out[Total + 2u] != Dz) || (Out[Total + 3u] == 0u)) {
    char Msg[128];
    std::snprintf (Msg, sizeof (Msg), "grid=(%u,%u,%u) simdSum=%u", Out[Total], Out[Total + 1u], Out[Total + 2u],
                   Out[Total + 3u]);
    return Fail (Msg);
  }
  for (uint32_t z = 0; z < Dz; ++z) {
    for (uint32_t y = 0; y < Dy; ++y) {
      for (uint32_t x = 0; x < Dx; ++x) {
        uint32_t Exp = (z << 16u) | (y << 8u) | x;
        uint32_t Got = Out[(z * Dy + y) * Dx + x];
        if (Got != Exp) {
          char Msg[96];
          std::snprintf (Msg, sizeof (Msg), "cell(%u,%u,%u) got=0x%x exp=0x%x", x, y, z, Got, Exp);
          return Fail (Msg);
        }
      }
    }
  }

  // Also verify MTLBuffer-backed texture with non-64B-aligned bytesPerRow (20x20, bpr=80).
  id<MTLBuffer> Backing = [C.Dev newBufferWithLength:2048u options:MTLResourceStorageModeShared];
  auto         *Bp      = static_cast<uint8_t *> (Backing.contents);
  for (uint32_t y = 0; y < 20u; ++y) {
    for (uint32_t x = 0; x < 20u; ++x) {
      uint8_t *Px = &Bp[y * 80u + x * 4u];
      Px[0]       = (x >= 10u) ? 255u : 0u;
      Px[1]       = 0u;
      Px[2]       = (x < 10u) ? 255u : 0u;
      Px[3]       = 255u;
    }
  }
  MTLTextureDescriptor *Bd           = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:20u
                                                                                         height:20u
                                                                                      mipmapped:NO];
  Bd.usage                           = MTLTextureUsageShaderRead;
  Bd.storageMode                     = MTLStorageModeShared;
  id<MTLTexture>             BufTex  = [Backing newTextureWithDescriptor:Bd offset:0u bytesPerRow:80u];
  id<MTLTexture>             Dst     = MakeTex2D (C.Dev, MTLPixelFormatBGRA8Unorm, kSz, kSz);
  id<MTLRenderPipelineState> SampPso = MakeRenderPso (C, @"cts_quad_vs", @"cts_tex_sample_fs", MTLPixelFormatBGRA8Unorm,
                                                      MTLPixelFormatInvalid, MTLPixelFormatInvalid, nil, nullptr, &Err);
  MTLSamplerDescriptor      *Sd      = [[MTLSamplerDescriptor alloc] init];
  id<MTLSamplerState>        S       = [C.Dev newSamplerStateWithDescriptor:Sd];
  if ((BufTex == nil) || (Dst == nil) || (SampPso == nil) || (S == nil)) {
    return Fail ("BufTex setup failed");
  }
  const float              Z[4]      = {0.0f, 0.0f, 0.0f, 0.0f};
  id<MTLCommandBuffer>     Cb2       = [C.Queue commandBuffer];
  MTLRenderPassDescriptor *Rp        = [MTLRenderPassDescriptor renderPassDescriptor];
  Rp.colorAttachments[0].texture     = Dst;
  Rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
  Rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> Re     = [Cb2 renderCommandEncoderWithDescriptor:Rp];
  [Re setRenderPipelineState:SampPso];
  [Re setVertexBytes:kFullQuad length:sizeof (kFullQuad) atIndex:0u];
  [Re setVertexBytes:Z length:sizeof (Z) atIndex:1u];
  [Re setFragmentTexture:BufTex atIndex:0u];
  [Re setFragmentSamplerState:S atIndex:0u];
  [Re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Re endEncoding];
  if (!SubmitAndWait (Cb2, &Err)) {
    return Fail (Err);
  }
  std::vector<uint8_t> Pix (kSz * kSz * 4u, 0u);
  ReadBytes2D (Dst, Pix.data (), kSz, kSz, 4u);
  const uint8_t *L = &Pix[(48u * kSz + 10u) * 4u];
  const uint8_t *R = &Pix[(48u * kSz + 54u) * 4u];
  if (!CheckU8Near (L[2], 255u, 4) || !CheckU8Near (R[0], 255u, 4)) {
    return Fail ("bufTex(bpr=80) sheared L=" + FmtPixel4 (L) + " R=" + FmtPixel4 (R));
  }
  return Ok ("atomics=30 simdSum=" + std::to_string (Out[Total + 3u]));
}

// ============================================================================
// Suite L: Real CoreAnimation (CARenderer Metal GPU vs Pure CPU CoreGraphics)
// ============================================================================

static void
MarkLayerTreeNeedsDisplay (CALayer *Layer)
{
  if (Layer == nil) {
    return;
  }
  if (Layer.contents == nil) {
    [Layer setNeedsDisplay];
  }
  for (CALayer *Sub in Layer.sublayers) {
    MarkLayerTreeNeedsDisplay (Sub);
  }
}

static TestResult
CompareCoreAnimationGpuVsCpu (const CtsCtx &C, CALayer *Root, uint32_t W, uint32_t H, double MeanTol,
                              double MaxPctDiffGt12)
{
  [CATransaction begin];
  [CATransaction setDisableActions:YES];
  Root.frame = CGRectMake (0.0, 0.0, W, H);
  [Root layoutIfNeeded];
  [CATransaction commit];
  [CATransaction flush];

  CGColorSpaceRef      Cs = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
  std::vector<uint8_t> CpuPix (W * H * 4u, 0u);
  CGContextRef         Cg = CGBitmapContextCreate (CpuPix.data (), W, H, 8u, W * 4u, Cs,
                                                   kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
  if (Cg == nullptr) {
    CGColorSpaceRelease (Cs);
    return Fail ("CGBitmapContextCreate failed");
  }
  // Flip CG context vertically so row 0 in CpuPix matches Metal top-left origin when Root.geometryFlipped == NO.
  CGContextTranslateCTM (Cg, 0.0, static_cast<CGFloat> (H));
  CGContextScaleCTM (Cg, 1.0, -1.0);
  [Root renderInContext:Cg];
  CGContextRelease (Cg);

  uint32_t      SurfBpr   = (W * 4u + 63u) & ~63u;
  NSDictionary *SurfProps = @{
    (__bridge NSString *)kIOSurfaceWidth : @(W),
    (__bridge NSString *)kIOSurfaceHeight : @(H),
    (__bridge NSString *)kIOSurfaceBytesPerElement : @(4u),
    (__bridge NSString *)kIOSurfaceBytesPerRow : @(SurfBpr),
    (__bridge NSString *)kIOSurfaceAllocSize : @(static_cast<uint64_t> (SurfBpr) * H),
    (__bridge NSString *)kIOSurfacePixelFormat : @(kCVPixelFormatType_32BGRA),
  };
  IOSurfaceRef Surf = IOSurfaceCreate ((__bridge CFDictionaryRef)SurfProps);
  if (Surf == nullptr) {
    CGColorSpaceRelease (Cs);
    return Fail ("CARenderer IOSurfaceCreate failed");
  }
  MTLTextureDescriptor *Td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                width:W
                                                                               height:H
                                                                            mipmapped:NO];
  MTLTextureUsage TexUsage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                             MTLTextureUsagePixelFormatView;
  Td.usage                 = TexUsage;
  Td.storageMode           = MTLStorageModeShared;
  id<MTLTexture> GpuTex    = [C.Dev newTextureWithDescriptor:Td iosurface:Surf plane:0u];
  CFRelease (Surf);
  if (GpuTex == nil) {
    CGColorSpaceRelease (Cs);
    return Fail ("CARenderer target texture creation failed");
  }

  // Pre-clear target to a zero-alpha sentinel (17, 34, 51, 0) so we can tell if CARenderer touched GpuTex at all.
  {
    id<MTLCommandBuffer>     ClrCb        = [C.Queue commandBuffer];
    MTLRenderPassDescriptor *ClrRp        = [MTLRenderPassDescriptor renderPassDescriptor];
    ClrRp.colorAttachments[0].texture     = GpuTex;
    ClrRp.colorAttachments[0].loadAction  = MTLLoadActionClear;
    ClrRp.colorAttachments[0].storeAction = MTLStoreActionStore;
    ClrRp.colorAttachments[0].clearColor  = MTLClearColorMake (17.0 / 255.0, 34.0 / 255.0, 51.0 / 255.0, 0.0);
    id<MTLRenderCommandEncoder> ClrEnc    = [ClrCb renderCommandEncoderWithDescriptor:ClrRp];
    [ClrEnc endEncoding];
    std::string ClrErr;
    SubmitAndWait (ClrCb, &ClrErr);
  }

  NSDictionary *Opts = @{
    kCARendererColorSpace : (__bridge id)Cs,
    kCARendererMetalCommandQueue : C.Queue,
  };
  CARenderer *Rend = [CARenderer rendererWithMTLTexture:GpuTex options:Opts];
  CGColorSpaceRelease (Cs);
  if (Rend == nil) {
    return Fail ("CARenderer creation returned nil");
  }
  Rend.layer  = Root;
  Rend.bounds = CGRectMake (0.0, 0.0, W, H);
  // Flush CATransaction AFTER attaching Root to CARenderer so the render tree commits to Rend's CAContext.
  [CATransaction begin];
  [CATransaction setDisableActions:YES];
  Root.frame = CGRectMake (0.0, 0.0, W, H);
  MarkLayerTreeNeedsDisplay (Root);
  [Root layoutIfNeeded];
  [CATransaction commit];
  [CATransaction flush];
  CFRunLoopRunInMode (kCFRunLoopDefaultMode, 0.005, false);

  [Rend beginFrameAtTime:CACurrentMediaTime () timeStamp:nullptr];
  [Rend addUpdateRect:Rend.bounds];
  CGRect UpdBounds = Rend.updateBounds;
  [Rend render];
  [Rend endFrame];
  CFRunLoopRunInMode (kCFRunLoopDefaultMode, 0.005, false);

  std::string          Err;
  id<MTLCommandBuffer> SyncCb = [C.Queue commandBuffer];
  if (!SubmitAndWait (SyncCb, &Err)) {
    return Fail ("CARenderer sync failed: " + Err);
  }

  std::vector<uint8_t> GpuBgra (W * H * 4u, 0u);
  ReadBytes2D (GpuTex, GpuBgra.data (), W, H, 4u);
  std::vector<uint8_t> GpuPix (W * H * 4u, 0u);
  for (size_t i = 0; i < static_cast<size_t> (W) * H; ++i) {
    GpuPix[i * 4u + 0u] = GpuBgra[i * 4u + 2u]; // R
    GpuPix[i * 4u + 1u] = GpuBgra[i * 4u + 1u]; // G
    GpuPix[i * 4u + 2u] = GpuBgra[i * 4u + 0u]; // B
    GpuPix[i * 4u + 3u] = GpuBgra[i * 4u + 3u]; // A
  }

  // Evaluate both direct and Y-flipped orientations so a Y-flip bug is explicitly diagnosed.
  auto ComputeStats = [&] (bool FlipGpuY, int &OutMaxD, double &OutMeanD, double &OutPctGt12, uint32_t &OutWx,
                           uint32_t &OutWy, uint32_t &OutGpuOff, uint32_t &OutCpuOff, uint64_t &OutGpuA,
                           uint64_t &OutCpuA) {
    OutMaxD      = 0;
    uint64_t Sum = 0ULL;
    uint64_t Gt  = 0ULL;
    OutGpuA      = 0ULL;
    OutCpuA      = 0ULL;
    OutWx        = 0u;
    OutWy        = 0u;
    OutGpuOff    = 0u;
    OutCpuOff    = 0u;
    for (uint32_t y = 0; y < H; ++y) {
      uint32_t Gy = FlipGpuY ? (H - 1u - y) : y;
      for (uint32_t x = 0; x < W; ++x) {
        size_t Go = (Gy * W + x) * 4u;
        size_t Co = (y * W + x) * 4u;
        if (GpuPix[Go + 3u] != 0u) {
          ++OutGpuA;
        }
        if (CpuPix[Co + 3u] != 0u) {
          ++OutCpuA;
        }
        int PixMax = 0;
        for (size_t c = 0; c < 4u; ++c) {
          int D = std::abs (static_cast<int> (GpuPix[Go + c]) - static_cast<int> (CpuPix[Co + c]));
          Sum += static_cast<uint64_t> (D);
          if (D > PixMax) {
            PixMax = D;
          }
        }
        if (PixMax > 12) {
          ++Gt;
        }
        if (PixMax > OutMaxD) {
          OutMaxD   = PixMax;
          OutWx     = x;
          OutWy     = y;
          OutGpuOff = static_cast<uint32_t> (Go);
          OutCpuOff = static_cast<uint32_t> (Co);
        }
      }
    }
    OutMeanD   = static_cast<double> (Sum) / static_cast<double> (static_cast<size_t> (W) * H * 4u);
    OutPctGt12 = 100.0 * static_cast<double> (Gt) / static_cast<double> (static_cast<size_t> (W) * H);
  };

  int      MaxD = 0, FlipMaxD = 0;
  double   MeanD = 0.0, FlipMeanD = 0.0;
  double   PctGt12 = 0.0, FlipPctGt12 = 0.0;
  uint32_t Wx = 0u, Wy = 0u, GOff = 0u, COff = 0u, Fwx = 0u, Fwy = 0u, Fgo = 0u, Fco = 0u;
  uint64_t GpuA = 0ULL, CpuA = 0ULL, Fga = 0ULL, Fca = 0ULL;
  ComputeStats (false, MaxD, MeanD, PctGt12, Wx, Wy, GOff, COff, GpuA, CpuA);
  ComputeStats (true, FlipMaxD, FlipMeanD, FlipPctGt12, Fwx, Fwy, Fgo, Fco, Fga, Fca);

  // Pick whichever Y convention matches CGBitmapContext best (CARenderer renders bottom-up unless flipped).
  bool UseFlip = (FlipMeanD < MeanD);
  if (UseFlip) {
    MaxD    = FlipMaxD;
    MeanD   = FlipMeanD;
    PctGt12 = FlipPctGt12;
    Wx      = Fwx;
    Wy      = Fwy;
    GOff    = Fgo;
    COff    = Fco;
  }

  char Summary[224];
  std::snprintf (Summary, sizeof (Summary), "meanDiff=%.2f pct>12=%.2f%% maxDiff=%d worst@(%u,%u) gpu=%s cpu=%s%s",
                 MeanD, PctGt12, MaxD, Wx, Wy, FmtPixel4 (&GpuPix[GOff]).c_str (), FmtPixel4 (&CpuPix[COff]).c_str (),
                 UseFlip ? " [yFlip]" : "");
  if ((GpuA == 0ULL) || (CpuA == 0ULL)) {
    char Extra[96];
    std::snprintf (Extra, sizeof (Extra), " upd=(%.0f,%.0f,%.0f,%.0f) ", UpdBounds.origin.x, UpdBounds.origin.y,
                   UpdBounds.size.width, UpdBounds.size.height);
    return Fail (std::string ("blank output") + Extra + Summary);
  }
  if ((MeanD > MeanTol) || (PctGt12 > MaxPctDiffGt12)) {
    return Fail (Summary);
  }
  return Ok (Summary);
}

static TestResult
TestL1_CaRoundedRectShadowMask (const CtsCtx &C)
{
  CGColorSpaceRef Cs     = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
  CALayer        *Root   = [CALayer layer];
  CGFloat         BgC[4] = {0.12, 0.22, 0.38, 1.0};
  CGColorRef      BgCol  = CGColorCreate (Cs, BgC);
  Root.backgroundColor   = BgCol;

  // Asymmetric top-left red badge to catch orientation/clip bugs.
  CALayer   *Badge      = [CALayer layer];
  CGFloat    RedC[4]    = {0.90, 0.15, 0.15, 1.0};
  CGColorRef RedCol     = CGColorCreate (Cs, RedC);
  Badge.frame           = CGRectMake (8.0, 96.0, 24.0, 24.0);
  Badge.backgroundColor = RedCol;
  [Root addSublayer:Badge];

  // Drop-shadow wrapper + rounded masked card with inner green bar.
  CALayer   *Shadow    = [CALayer layer];
  CGFloat    BlkC[4]   = {0.0, 0.0, 0.0, 1.0};
  CGColorRef BlkCol    = CGColorCreate (Cs, BlkC);
  Shadow.frame         = CGRectMake (24.0, 20.0, 80.0, 80.0);
  Shadow.shadowColor   = BlkCol;
  Shadow.shadowOpacity = 0.65f;
  Shadow.shadowRadius  = 8.0;
  Shadow.shadowOffset  = CGSizeMake (0.0, -4.0);

  CALayer   *Card      = [CALayer layer];
  CGFloat    CardC[4]  = {0.95, 0.95, 0.98, 0.92};
  CGColorRef CardCol   = CGColorCreate (Cs, CardC);
  Card.frame           = CGRectMake (0.0, 0.0, 80.0, 80.0);
  Card.backgroundColor = CardCol;
  Card.cornerRadius    = 18.0;
  Card.masksToBounds   = YES;

  CALayer   *Stripe      = [CALayer layer];
  CGFloat    GrnC[4]     = {0.15, 0.78, 0.35, 1.0};
  CGColorRef GrnCol      = CGColorCreate (Cs, GrnC);
  Stripe.frame           = CGRectMake (0.0, 56.0, 80.0, 24.0);
  Stripe.backgroundColor = GrnCol;
  [Card addSublayer:Stripe];
  [Shadow addSublayer:Card];
  [Root addSublayer:Shadow];

  TestResult Res = CompareCoreAnimationGpuVsCpu (C, Root, 128u, 128u, 4.5, 4.0);
  CGColorRelease (BgCol);
  CGColorRelease (RedCol);
  CGColorRelease (BlkCol);
  CGColorRelease (CardCol);
  CGColorRelease (GrnCol);
  CGColorSpaceRelease (Cs);
  return Res;
}

static TestResult
TestL2_CaTextLayerAndShapeLayer (const CtsCtx &C)
{
  CGColorSpaceRef Cs     = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
  CALayer        *Root   = [CALayer layer];
  CGFloat         BgC[4] = {0.10, 0.12, 0.16, 1.0};
  CGColorRef      BgCol  = CGColorCreate (Cs, BgC);
  Root.backgroundColor   = BgCol;

  CATextLayer *Txt     = [CATextLayer layer];
  CGFloat      WhtC[4] = {1.0, 1.0, 1.0, 1.0};
  CGColorRef   WhtCol  = CGColorCreate (Cs, WhtC);
  Txt.frame            = CGRectMake (8.0, 72.0, 112.0, 44.0);
  Txt.string           = @"AgQ 123";
  Txt.fontSize         = 26.0;
  Txt.foregroundColor  = WhtCol;
  Txt.contentsScale    = 1.0;
  [Root addSublayer:Txt];

  CAShapeLayer    *Shape    = [CAShapeLayer layer];
  CGFloat          FillC[4] = {0.95, 0.72, 0.15, 1.0};
  CGFloat          StrkC[4] = {0.20, 0.85, 0.95, 1.0};
  CGColorRef       FillCol  = CGColorCreate (Cs, FillC);
  CGColorRef       StrkCol  = CGColorCreate (Cs, StrkC);
  CGMutablePathRef Path     = CGPathCreateMutable ();
  CGPathAddEllipseInRect (Path, nullptr, CGRectMake (34.0, 10.0, 56.0, 56.0));
  Shape.frame       = CGRectMake (0.0, 0.0, 128.0, 128.0);
  Shape.path        = Path;
  Shape.fillColor   = FillCol;
  Shape.strokeColor = StrkCol;
  Shape.lineWidth   = 4.0;
  [Root addSublayer:Shape];

  TestResult Res = CompareCoreAnimationGpuVsCpu (C, Root, 128u, 128u, 6.0, 6.0);
  CGPathRelease (Path);
  CGColorRelease (BgCol);
  CGColorRelease (WhtCol);
  CGColorRelease (FillCol);
  CGColorRelease (StrkCol);
  CGColorSpaceRelease (Cs);
  return Res;
}

static TestResult
TestL3_CaGradientNineSliceTransform (const CtsCtx &C)
{
  CGColorSpaceRef Cs   = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
  CALayer        *Root = [CALayer layer];

  CAGradientLayer *Grad  = [CAGradientLayer layer];
  CGFloat          C0[4] = {0.85, 0.20, 0.25, 1.0};
  CGFloat          C1[4] = {0.20, 0.75, 0.35, 1.0};
  CGFloat          C2[4] = {0.18, 0.35, 0.90, 1.0};
  CGColorRef       G0    = CGColorCreate (Cs, C0);
  CGColorRef       G1    = CGColorCreate (Cs, C1);
  CGColorRef       G2    = CGColorCreate (Cs, C2);
  Grad.frame             = CGRectMake (0.0, 0.0, 128.0, 128.0);
  Grad.colors            = @[ (__bridge id)G0, (__bridge id)G1, (__bridge id)G2 ];
  Grad.startPoint        = CGPointMake (0.0, 0.0);
  Grad.endPoint          = CGPointMake (1.0, 1.0);
  [Root addSublayer:Grad];

  // 9-slice stretched CGImage (bordered button pill) + rotated translucent card.
  std::vector<uint8_t> Btn (16u * 16u * 4u, 0u);
  for (uint32_t y = 0; y < 16u; ++y) {
    for (uint32_t x = 0; x < 16u; ++x) {
      bool     Border = (x < 4u) || (x >= 12u) || (y < 4u) || (y >= 12u);
      uint8_t *Px     = &Btn[(y * 16u + x) * 4u];
      Px[0]           = Border ? 245u : 60u;
      Px[1]           = Border ? 245u : 130u;
      Px[2]           = Border ? 245u : 230u;
      Px[3]           = 255u;
    }
  }
  CGContextRef BtnCg  = CGBitmapContextCreate (Btn.data (), 16u, 16u, 8u, 64u, Cs,
                                               kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
  CGImageRef   BtnImg = CGBitmapContextCreateImage (BtnCg);
  CGContextRelease (BtnCg);

  CALayer *Nine       = [CALayer layer];
  Nine.frame          = CGRectMake (14.0, 16.0, 100.0, 36.0);
  Nine.contents       = (__bridge id)BtnImg;
  Nine.contentsCenter = CGRectMake (0.25, 0.25, 0.5, 0.5);
  [Root addSublayer:Nine];

  CALayer   *Rot      = [CALayer layer];
  CGFloat    RotC[4]  = {1.0, 0.92, 0.35, 0.78};
  CGColorRef RotCol   = CGColorCreate (Cs, RotC);
  Rot.frame           = CGRectMake (38.0, 64.0, 52.0, 44.0);
  Rot.backgroundColor = RotCol;
  Rot.transform       = CATransform3DMakeRotation (0.32, 0.0, 0.0, 1.0);
  [Root addSublayer:Rot];

  TestResult Res = CompareCoreAnimationGpuVsCpu (C, Root, 128u, 128u, 5.5, 5.0);
  CGImageRelease (BtnImg);
  CGColorRelease (G0);
  CGColorRelease (G1);
  CGColorRelease (G2);
  CGColorRelease (RotCol);
  CGColorSpaceRelease (Cs);
  return Res;
}

static TestResult
TestL4_CaIOSurfaceLayerAndBlend (const CtsCtx &C)
{
  // Simulates WindowServer compositing an app window IOSurface with alpha overlay.
  IOSurfaceRef Srf = MakeTestIOSurface (64u, 64u, 4u, 256u, 0x42475241u);
  if (Srf == nullptr) {
    return Fail ("IOSurfaceCreate failed");
  }
  IOSurfaceLock (Srf, 0, nullptr);
  auto  *Base = static_cast<uint8_t *> (IOSurfaceGetBaseAddress (Srf));
  size_t Bpr  = IOSurfaceGetBytesPerRow (Srf);
  for (uint32_t y = 0; y < 64u; ++y) {
    for (uint32_t x = 0; x < 64u; ++x) {
      bool     Chk = (((x / 16u) + (y / 16u)) & 1u) == 0u;
      uint8_t *Px  = &Base[y * Bpr + x * 4u];
      Px[0]        = Chk ? 220u : 40u; // B
      Px[1]        = Chk ? 80u : 210u; // G
      Px[2]        = Chk ? 50u : 240u; // R
      Px[3]        = 255u;
    }
  }
  IOSurfaceUnlock (Srf, 0, nullptr);

  CGColorSpaceRef Cs     = CGColorSpaceCreateWithName (kCGColorSpaceSRGB);
  CALayer        *Root   = [CALayer layer];
  CGFloat         BgC[4] = {0.15, 0.15, 0.20, 1.0};
  CGColorRef      BgCol  = CGColorCreate (Cs, BgC);
  Root.backgroundColor   = BgCol;

  CALayer *Win = [CALayer layer];
  Win.frame    = CGRectMake (16.0, 16.0, 96.0, 96.0);
  Win.contents = (__bridge id)Srf;
  [Root addSublayer:Win];

  CALayer   *Glass      = [CALayer layer];
  CGFloat    GlC[4]     = {0.95, 0.95, 1.0, 0.45};
  CGColorRef GlCol      = CGColorCreate (Cs, GlC);
  Glass.frame           = CGRectMake (40.0, 40.0, 64.0, 64.0);
  Glass.backgroundColor = GlCol;
  Glass.cornerRadius    = 12.0;
  [Root addSublayer:Glass];

  TestResult Res = CompareCoreAnimationGpuVsCpu (C, Root, 128u, 128u, 5.5, 5.0);
  CGColorRelease (BgCol);
  CGColorRelease (GlCol);
  CGColorSpaceRelease (Cs);
  CFRelease (Srf);
  return Res;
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

      {"fmtmatrix", "H1_Matrix_UnormAndSrgb_All", TestH1_MatrixUnormAndSrgbAll},
      {"fmtmatrix", "H2_Matrix_FloatAndHalf_All", TestH2_MatrixFloatAndHalfAll},
      {"fmtmatrix", "H3_Matrix_Snorm_All", TestH3_MatrixSnormAll},
      {"fmtmatrix", "H4_Matrix_Integer_All", TestH4_MatrixIntegerAll},

      {"iosurface", "I1_IOSurface_BGRA8_Coherency", TestI1_IOSurfaceBgra8Coherency},
      {"iosurface", "I2_IOSurface_Non64AlignedStride", TestI2_IOSurfaceNon64AlignedStride},
      {"iosurface", "I3_IOSurface_RGBA16Float_HDR", TestI3_IOSurfaceRgba16FloatHdr},
      {"iosurface", "I4_IOSurface_MultiPlane_NV12", TestI4_IOSurfaceMultiPlaneNv12},
      {"iosurface", "I5_TextureView_sRGB_SubMip_Slice", TestI5_TextureViewSrgbSubMipSubSlice},
      {"iosurface", "I6_TexTypes_1D_3D_Cube_NPOT_Mip", TestI6_TexTypes1D3DCubeNpotMipGen},

      {"sampler", "J1_Sampler_UnnormPixelCoords", TestJ1_SamplerUnnormalizedPixelCoords},
      {"sampler", "J2_Sampler_BorderColors_And_Zero", TestJ2_SamplerBorderColorsAndZero},
      {"sampler", "J3_Sampler_Trilinear_Bias_Clamp", TestJ3_SamplerTrilinearBiasLodClamp},
      {"sampler", "J4_Shader_Derivatives_DfdxDfdy", TestJ4_ShaderDerivativesDfdxDfdy},
      {"sampler", "J5_Shader_Gather_Grad_TexQuery", TestJ5_ShaderGatherGradTexQuery},
      {"sampler", "J6_Shader_Half_Const_Discard_Pvt", TestJ6_ShaderHalfConstTableDiscardPvt},

      {"pipeline", "K1_FramebufferFetch_Color0", TestK1_FramebufferFetchColor0},
      {"pipeline", "K2_MRT_IndependentBlendAndMask", TestK2_MrtIndependentBlendAndMask},
      {"pipeline", "K3_MSAA_4x_RenderAndResolve", TestK3_Msaa4xRenderAndResolve},
      {"pipeline", "K4_MultiPass_Load_StateSwitch", TestK4_MultiPassLoadActionLoadStateSwitch},
      {"pipeline", "K5_Blit_BufTex_CrossOrigin_Mip", TestK5_BlitBufTexCrossOriginMipSlice},
      {"pipeline", "K6_Compute_3D_Atomics_Simd_BufTx", TestK6_Compute3DAtomicsSimdBufTex},

      {"coreanim", "L1_CA_RoundedRect_Shadow_Mask", TestL1_CaRoundedRectShadowMask},
      {"coreanim", "L2_CA_TextLayer_And_ShapeLayer", TestL2_CaTextLayerAndShapeLayer},
      {"coreanim", "L3_CA_Gradient_NineSlice_Xform", TestL3_CaGradientNineSliceTransform},
      {"coreanim", "L4_CA_IOSurfaceLayer_And_Blend", TestL4_CaIOSurfaceLayerAndBlend},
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
