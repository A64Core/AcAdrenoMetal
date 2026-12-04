/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

// Standard macOS Metal API end-to-end hardware acceptance smoke test.
// Links ONLY against system Metal.framework, Foundation.framework, and IOSurface.framework.
// Runs standalone without launchd/XPC by loading embedded precompiled AIR metallib via newLibraryWithData:.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <objc/runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "smoke_metallib_data.h"

namespace {

constexpr uint32_t kWidth  = 64u;
constexpr uint32_t kHeight = 64u;

static const float kQuadVerts[6 * 4] = {
  -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f, 0.0f,
  -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f,  1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f,
};

bool
Test1DeviceDiscovery (id<MTLDevice> *OutDevice)
{
  NSArray<id<MTLDevice>> *All = MTLCopyAllDevices ();
  if ((All == nil) || (All.count == 0u)) {
    fprintf (stderr, "[1/6 Device Discovery] FAIL: MTLCopyAllDevices() returned 0 devices\n");
    return false;
  }

  id<MTLDevice> Dev = MTLCreateSystemDefaultDevice ();
  if (Dev == nil) {
    fprintf (stderr, "[1/6 Device Discovery] FAIL: MTLCreateSystemDefaultDevice() returned nil\n");
    return false;
  }

  Protocol *SpiProto  = objc_getProtocol ("MTLDeviceSPI");
  BOOL      HasMtl    = [Dev conformsToProtocol:@protocol (MTLDevice)];
  BOOL      HasSpi    = (SpiProto != nil) ? [Dev conformsToProtocol:SpiProto] : YES;
  BOOL      HasCommon = [Dev supportsFamily:MTLGPUFamilyCommon3];
  BOOL      HasMac2   = [Dev supportsFamily:MTLGPUFamilyMac2];
  BOOL      HasApple1 = [Dev supportsFamily:MTLGPUFamilyApple1];
  BOOL      Unified   = Dev.hasUnifiedMemory;
  uint64_t  RegId     = Dev.registryID;

  if (!HasMtl || !HasSpi || (RegId == 0ULL) || !Unified || !HasCommon || !HasMac2 || HasApple1) {
    fprintf (stderr,
             "[1/6 Device Discovery] FAIL: class=%s name=%s reg=0x%llx mtl=%d spi=%d unified=%d common3=%d mac2=%d "
             "apple1=%d\n",
             class_getName ([Dev class]), [Dev.name UTF8String], static_cast<unsigned long long> (RegId), HasMtl,
             HasSpi, Unified, HasCommon, HasMac2, HasApple1);
    return false;
  }

  printf ("[1/6 Device Discovery] PASS (class=%s name=\"%s\" count=%lu reg=0x%llx)\n", class_getName ([Dev class]),
          [Dev.name UTF8String], static_cast<unsigned long> (All.count), static_cast<unsigned long long> (RegId));
  *OutDevice = Dev;
  return true;
}

bool
Test2ComputeAndLibrary (id<MTLDevice> Dev, id<MTLCommandQueue> Queue, id<MTLLibrary> Lib)
{
  id<MTLFunction> Fn = [Lib newFunctionWithName:@"smoke_cs"];
  if (Fn == nil) {
    fprintf (stderr, "[2/6 Compute + MTLLibrary] FAIL: smoke_cs function not found in metallib\n");
    return false;
  }

  NSError                    *Err = nil;
  id<MTLComputePipelineState> Pso = [Dev newComputePipelineStateWithFunction:Fn error:&Err];
  if (Pso == nil) {
    fprintf (stderr, "[2/6 Compute + MTLLibrary] FAIL: newComputePipelineStateWithFunction: %s\n",
             Err ? [[Err localizedDescription] UTF8String] : "unknown");
    return false;
  }

  constexpr uint32_t kCount = 1024u;
  id<MTLBuffer>      InBuf  = [Dev newBufferWithLength:(kCount * sizeof (float)) options:MTLResourceStorageModeShared];
  id<MTLBuffer>      OutBuf = [Dev newBufferWithLength:(kCount * sizeof (float)) options:MTLResourceStorageModeShared];
  if ((InBuf == nil) || (OutBuf == nil)) {
    fprintf (stderr, "[2/6 Compute + MTLLibrary] FAIL: buffer allocation failed\n");
    return false;
  }

  auto *InPtr  = static_cast<float *> (InBuf.contents);
  auto *OutPtr = static_cast<float *> (OutBuf.contents);
  for (uint32_t i = 0; i < kCount; ++i) {
    InPtr[i]  = static_cast<float> (i) * 0.5f;
    OutPtr[i] = -1.0f;
  }

  const float Params[2] = {2.0f, 5.0f};

  auto                 CompletedFired = std::make_shared<std::atomic<int>> (0);
  id<MTLCommandBuffer> Cb             = [Queue commandBuffer];
  [Cb addCompletedHandler:^(id<MTLCommandBuffer> Buf) {
    (void)Buf;
    CompletedFired->fetch_add (1);
  }];

  id<MTLComputeCommandEncoder> Enc = [Cb computeCommandEncoder];
  [Enc setComputePipelineState:Pso];
  [Enc setBuffer:InBuf offset:0u atIndex:0u];
  [Enc setBuffer:OutBuf offset:0u atIndex:1u];
  [Enc setBytes:Params length:sizeof (Params) atIndex:2u];
  [Enc dispatchThreadgroups:MTLSizeMake (kCount / 64u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake (64u, 1u, 1u)];
  [Enc endEncoding];

  [Cb commit];
  [Cb waitUntilCompleted];

  if ((Cb.status != MTLCommandBufferStatusCompleted) || (CompletedFired->load () != 1)) {
    fprintf (stderr, "[2/6 Compute + MTLLibrary] FAIL: status=%ld handler=%d\n", static_cast<long> (Cb.status),
             CompletedFired->load ());
    return false;
  }

  for (uint32_t i = 0; i < kCount; ++i) {
    float Expected = InPtr[i] * Params[0] + Params[1];
    if (std::fabs (OutPtr[i] - Expected) > 1e-3f) {
      fprintf (stderr, "[2/6 Compute + MTLLibrary] FAIL: mismatch at [%u] got=%f expected=%f\n", i, OutPtr[i],
               Expected);
      return false;
    }
  }

  printf ("[2/6 Compute + MTLLibrary] PASS (1024 floats, setBytes + completedHandler ok)\n");
  return true;
}

bool
Test3RenderSolid (id<MTLDevice> Dev, id<MTLCommandQueue> Queue, id<MTLLibrary> Lib)
{
  id<MTLFunction> VsFn = [Lib newFunctionWithName:@"quad_vs"];
  id<MTLFunction> FsFn = [Lib newFunctionWithName:@"solid_fs"];
  if ((VsFn == nil) || (FsFn == nil)) {
    fprintf (stderr, "[3/6 3D Render Solid] FAIL: missing quad_vs or solid_fs\n");
    return false;
  }

  MTLRenderPipelineDescriptor *PipeDesc    = [[MTLRenderPipelineDescriptor alloc] init];
  PipeDesc.vertexFunction                  = VsFn;
  PipeDesc.fragmentFunction                = FsFn;
  PipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  NSError                   *Err           = nil;
  id<MTLRenderPipelineState> Pso           = [Dev newRenderPipelineStateWithDescriptor:PipeDesc error:&Err];
  if (Pso == nil) {
    fprintf (stderr, "[3/6 3D Render Solid] FAIL: pipeline creation failed: %s\n",
             Err ? [[Err localizedDescription] UTF8String] : "unknown");
    return false;
  }

  MTLTextureDescriptor *TexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:kWidth
                                                                                    height:kHeight
                                                                                 mipmapped:NO];
  TexDesc.usage                 = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  TexDesc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> Rt             = [Dev newTextureWithDescriptor:TexDesc];
  if (Rt == nil) {
    fprintf (stderr, "[3/6 3D Render Solid] FAIL: render target allocation failed\n");
    return false;
  }

  MTLRenderPassDescriptor *RpDesc        = [MTLRenderPassDescriptor renderPassDescriptor];
  RpDesc.colorAttachments[0].texture     = Rt;
  RpDesc.colorAttachments[0].loadAction  = MTLLoadActionClear;
  RpDesc.colorAttachments[0].storeAction = MTLStoreActionStore;
  RpDesc.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);

  id<MTLCommandBuffer>        Cb  = [Queue commandBuffer];
  id<MTLRenderCommandEncoder> Enc = [Cb renderCommandEncoderWithDescriptor:RpDesc];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kQuadVerts length:sizeof (kQuadVerts) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  [Cb commit];
  [Cb waitUntilCompleted];

  std::vector<uint32_t> Pixels (kWidth * kHeight, 0u);
  [Rt getBytes:Pixels.data ()
    bytesPerRow:(kWidth * sizeof (uint32_t))
     fromRegion:MTLRegionMake2D (0u, 0u, kWidth, kHeight)
    mipmapLevel:0u];

  uint32_t Center = Pixels[(kHeight / 2u) * kWidth + (kWidth / 2u)];
  if (Center != 0xFFFF0000u) {
    fprintf (stderr, "[3/6 3D Render Solid] FAIL: center=0x%08x expected=0xFFFF0000\n", Center);
    return false;
  }

  printf ("[3/6 3D Render Solid] PASS (center=0x%08x)\n", Center);
  return true;
}

bool
Test4RenderTextured (id<MTLDevice> Dev, id<MTLCommandQueue> Queue, id<MTLLibrary> Lib)
{
  id<MTLFunction> VsFn   = [Lib newFunctionWithName:@"quad_vs"];
  id<MTLFunction> ExtFs  = [Lib newFunctionWithName:@"tex_ext_fs"];
  id<MTLFunction> CexpFs = [Lib newFunctionWithName:@"tex_constexpr_fs"];
  if ((VsFn == nil) || (ExtFs == nil) || (CexpFs == nil)) {
    fprintf (stderr, "[4/6 3D Render Textured] FAIL: missing shader functions\n");
    return false;
  }

  MTLTextureDescriptor *SrcDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:4u
                                                                                    height:4u
                                                                                 mipmapped:NO];
  SrcDesc.usage                 = MTLTextureUsageShaderRead;
  SrcDesc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> SrcTex         = [Dev newTextureWithDescriptor:SrcDesc];
  uint32_t       Green[16];
  for (uint32_t i = 0; i < 16u; ++i) {
    Green[i] = 0xFF00FF00u;
  }
  [SrcTex replaceRegion:MTLRegionMake2D (0u, 0u, 4u, 4u)
            mipmapLevel:0u
              withBytes:Green
            bytesPerRow:(4u * sizeof (uint32_t))];

  MTLSamplerDescriptor *SampDesc = [[MTLSamplerDescriptor alloc] init];
  SampDesc.minFilter             = MTLSamplerMinMagFilterNearest;
  SampDesc.magFilter             = MTLSamplerMinMagFilterNearest;
  SampDesc.sAddressMode          = MTLSamplerAddressModeClampToEdge;
  SampDesc.tAddressMode          = MTLSamplerAddressModeClampToEdge;
  id<MTLSamplerState> ExtSamp    = [Dev newSamplerStateWithDescriptor:SampDesc];

  MTLTextureDescriptor *RtDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:kWidth
                                                                                   height:kHeight
                                                                                mipmapped:NO];
  RtDesc.usage                 = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  RtDesc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> Rt            = [Dev newTextureWithDescriptor:RtDesc];

  auto RunCase = [&] (id<MTLFunction> Fs, id<MTLSamplerState> Samp, const char *Tag) -> bool {
    MTLRenderPipelineDescriptor *PipeDesc    = [[MTLRenderPipelineDescriptor alloc] init];
    PipeDesc.vertexFunction                  = VsFn;
    PipeDesc.fragmentFunction                = Fs;
    PipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError                   *Err           = nil;
    id<MTLRenderPipelineState> Pso           = [Dev newRenderPipelineStateWithDescriptor:PipeDesc error:&Err];
    if (Pso == nil) {
      fprintf (stderr, "[4/6 3D Render Textured] FAIL (%s): PSO error: %s\n", Tag,
               Err ? [[Err localizedDescription] UTF8String] : "unknown");
      return false;
    }

    MTLRenderPassDescriptor *RpDesc        = [MTLRenderPassDescriptor renderPassDescriptor];
    RpDesc.colorAttachments[0].texture     = Rt;
    RpDesc.colorAttachments[0].loadAction  = MTLLoadActionClear;
    RpDesc.colorAttachments[0].storeAction = MTLStoreActionStore;
    RpDesc.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 0.0, 1.0);

    id<MTLCommandBuffer>        Cb  = [Queue commandBuffer];
    id<MTLRenderCommandEncoder> Enc = [Cb renderCommandEncoderWithDescriptor:RpDesc];
    [Enc setRenderPipelineState:Pso];
    [Enc setVertexBytes:kQuadVerts length:sizeof (kQuadVerts) atIndex:0u];
    [Enc setFragmentTexture:SrcTex atIndex:0u];
    if (Samp != nil) {
      [Enc setFragmentSamplerState:Samp atIndex:0u];
    }
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
    [Cb commit];
    [Cb waitUntilCompleted];

    std::vector<uint32_t> Pixels (kWidth * kHeight, 0u);
    [Rt getBytes:Pixels.data ()
      bytesPerRow:(kWidth * sizeof (uint32_t))
       fromRegion:MTLRegionMake2D (0u, 0u, kWidth, kHeight)
      mipmapLevel:0u];
    uint32_t Center = Pixels[(kHeight / 2u) * kWidth + (kWidth / 2u)];
    if (Center != 0xFF00FF00u) {
      fprintf (stderr, "[4/6 3D Render Textured] FAIL (%s): center=0x%08x expected=0xFF00FF00\n", Tag, Center);
      return false;
    }
    return true;
  };

  if (!RunCase (ExtFs, ExtSamp, "external-sampler") || !RunCase (CexpFs, nil, "constexpr-sampler")) {
    return false;
  }

  printf ("[4/6 3D Render Textured] PASS (external sampler + constexpr sampler both 0xFF00FF00)\n");
  return true;
}

bool
Test5IOSurfaceZeroCopy (id<MTLDevice> Dev, id<MTLCommandQueue> Queue, id<MTLLibrary> Lib)
{
  NSDictionary *Props = @{
    (id)kIOSurfaceWidth : @(kWidth),
    (id)kIOSurfaceHeight : @(kHeight),
    (id)kIOSurfaceBytesPerElement : @4,
    (id)kIOSurfaceBytesPerRow : @(kWidth * 4u),
    (id)kIOSurfacePixelFormat : @(static_cast<uint32_t> ('BGRA')),
  };
  IOSurfaceRef Surf = IOSurfaceCreate ((__bridge CFDictionaryRef)Props);
  if (Surf == nullptr) {
    fprintf (stderr, "[5/6 IOSurface Zero-Copy] FAIL: IOSurfaceCreate returned null\n");
    return false;
  }

  MTLTextureDescriptor *TexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:kWidth
                                                                                    height:kHeight
                                                                                 mipmapped:NO];
  TexDesc.usage                 = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
  TexDesc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> SurfTex        = [Dev newTextureWithDescriptor:TexDesc iosurface:Surf plane:0u];
  if (SurfTex == nil) {
    CFRelease (Surf);
    fprintf (stderr, "[5/6 IOSurface Zero-Copy] FAIL: newTextureWithDescriptor:iosurface:plane: returned nil\n");
    return false;
  }

  MTLRenderPipelineDescriptor *PipeDesc    = [[MTLRenderPipelineDescriptor alloc] init];
  PipeDesc.vertexFunction                  = [Lib newFunctionWithName:@"quad_vs"];
  PipeDesc.fragmentFunction                = [Lib newFunctionWithName:@"solid_fs"];
  PipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  NSError                   *Err           = nil;
  id<MTLRenderPipelineState> Pso           = [Dev newRenderPipelineStateWithDescriptor:PipeDesc error:&Err];
  if (Pso == nil) {
    CFRelease (Surf);
    fprintf (stderr, "[5/6 IOSurface Zero-Copy] FAIL: PSO error\n");
    return false;
  }

  MTLRenderPassDescriptor *RpDesc        = [MTLRenderPassDescriptor renderPassDescriptor];
  RpDesc.colorAttachments[0].texture     = SurfTex;
  RpDesc.colorAttachments[0].loadAction  = MTLLoadActionClear;
  RpDesc.colorAttachments[0].storeAction = MTLStoreActionStore;
  RpDesc.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);

  id<MTLCommandBuffer>        Cb  = [Queue commandBuffer];
  id<MTLRenderCommandEncoder> Enc = [Cb renderCommandEncoderWithDescriptor:RpDesc];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBytes:kQuadVerts length:sizeof (kQuadVerts) atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  [Cb commit];
  [Cb waitUntilCompleted];

  IOSurfaceLock (Surf, kIOSurfaceLockReadOnly, nullptr);
  const auto *Base    = static_cast<const uint8_t *> (IOSurfaceGetBaseAddress (Surf));
  size_t      Stride  = IOSurfaceGetBytesPerRow (Surf);
  size_t      AllocSz = IOSurfaceGetAllocSize (Surf);
  uint32_t    Pixel0  = *reinterpret_cast<const uint32_t *> (Base);
  uint32_t    Center  = *reinterpret_cast<const uint32_t *> (Base + (kHeight / 2u) * Stride + (kWidth / 2u) * 4u);
  IOSurfaceUnlock (Surf, kIOSurfaceLockReadOnly, nullptr);
  CFRelease (Surf);

  if (Center != 0xFFFF0000u) {
    fprintf (
      stderr,
      "[5/6 IOSurface Zero-Copy] FAIL: IOSurface center=0x%08x p0=0x%08x stride=%zu alloc=%zu expected=0xFFFF0000\n",
      Center, Pixel0, Stride, AllocSz);
    return false;
  }

  printf ("[5/6 IOSurface Zero-Copy] PASS (IOSurface direct readback center=0x%08x)\n", Center);
  return true;
}

bool
Test6BlitAndStress (id<MTLDevice> Dev, id<MTLCommandQueue> Queue, id<MTLLibrary> Lib)
{
  // 1. Buffer fill + buffer copy verification.
  constexpr size_t kBufSz = 4096u;
  id<MTLBuffer>    BufA   = [Dev newBufferWithLength:kBufSz options:MTLResourceStorageModeShared];
  id<MTLBuffer>    BufB   = [Dev newBufferWithLength:kBufSz options:MTLResourceStorageModeShared];
  std::memset (BufA.contents, 0x00, kBufSz);
  std::memset (BufB.contents, 0x00, kBufSz);

  // 2. Hardware A2D texture copy verification.
  MTLTextureDescriptor *TexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:kWidth
                                                                                    height:kHeight
                                                                                 mipmapped:NO];
  TexDesc.usage                 = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
  TexDesc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> TexSrc         = [Dev newTextureWithDescriptor:TexDesc];
  id<MTLTexture> TexDst         = [Dev newTextureWithDescriptor:TexDesc];

  std::vector<uint32_t> SrcPixels (kWidth * kHeight, 0xFF112233u);
  [TexSrc replaceRegion:MTLRegionMake2D (0u, 0u, kWidth, kHeight)
            mipmapLevel:0u
              withBytes:SrcPixels.data ()
            bytesPerRow:(kWidth * sizeof (uint32_t))];

  id<MTLCommandBuffer>      BlitCb  = [Queue commandBuffer];
  id<MTLBlitCommandEncoder> BlitEnc = [BlitCb blitCommandEncoder];
  [BlitEnc fillBuffer:BufA range:NSMakeRange (0u, kBufSz) value:0x5Au];
  [BlitEnc copyFromBuffer:BufA sourceOffset:0u toBuffer:BufB destinationOffset:0u size:kBufSz];
  [BlitEnc copyFromTexture:TexSrc
               sourceSlice:0u
               sourceLevel:0u
              sourceOrigin:MTLOriginMake (0u, 0u, 0u)
                sourceSize:MTLSizeMake (kWidth, kHeight, 1u)
                 toTexture:TexDst
          destinationSlice:0u
          destinationLevel:0u
         destinationOrigin:MTLOriginMake (0u, 0u, 0u)];
  [BlitEnc endEncoding];
  [BlitCb commit];
  [BlitCb waitUntilCompleted];

  const auto *BytesB = static_cast<const uint8_t *> (BufB.contents);
  for (size_t i = 0; i < kBufSz; ++i) {
    if (BytesB[i] != 0x5Au) {
      fprintf (stderr, "[6/6 Blit + Stress] FAIL: BufB[%zu]=0x%02x expected=0x5a\n", i, BytesB[i]);
      return false;
    }
  }

  std::vector<uint32_t> DstPixels (kWidth * kHeight, 0u);
  [TexDst getBytes:DstPixels.data ()
       bytesPerRow:(kWidth * sizeof (uint32_t))
        fromRegion:MTLRegionMake2D (0u, 0u, kWidth, kHeight)
       mipmapLevel:0u];
  if (DstPixels[(kHeight / 2u) * kWidth + (kWidth / 2u)] != 0xFF112233u) {
    fprintf (stderr, "[6/6 Blit + Stress] FAIL: TexDst center=0x%08x expected=0xFF112233\n",
             DstPixels[(kHeight / 2u) * kWidth + (kWidth / 2u)]);
    return false;
  }

  // 3. 60-frame multi-command-buffer stress loop.
  MTLRenderPipelineDescriptor *PipeDesc    = [[MTLRenderPipelineDescriptor alloc] init];
  PipeDesc.vertexFunction                  = [Lib newFunctionWithName:@"quad_vs"];
  PipeDesc.fragmentFunction                = [Lib newFunctionWithName:@"solid_fs"];
  PipeDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  id<MTLRenderPipelineState> Pso           = [Dev newRenderPipelineStateWithDescriptor:PipeDesc error:nil];

  constexpr int        kFrames        = 60;
  auto                 ScheduledCount = std::make_shared<std::atomic<int>> (0);
  auto                 CompletedCount = std::make_shared<std::atomic<int>> (0);
  id<MTLCommandBuffer> LastCb         = nil;

  for (int f = 0; f < kFrames; ++f) {
    MTLRenderPassDescriptor *RpDesc        = [MTLRenderPassDescriptor renderPassDescriptor];
    RpDesc.colorAttachments[0].texture     = TexDst;
    RpDesc.colorAttachments[0].loadAction  = MTLLoadActionClear;
    RpDesc.colorAttachments[0].storeAction = MTLStoreActionStore;
    RpDesc.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 0.25, 1.0);

    id<MTLCommandBuffer> Cb = [Queue commandBuffer];
    [Cb addScheduledHandler:^(id<MTLCommandBuffer> B) {
      (void)B;
      ScheduledCount->fetch_add (1);
    }];
    [Cb addCompletedHandler:^(id<MTLCommandBuffer> B) {
      (void)B;
      CompletedCount->fetch_add (1);
    }];
    id<MTLRenderCommandEncoder> Enc = [Cb renderCommandEncoderWithDescriptor:RpDesc];
    [Enc setRenderPipelineState:Pso];
    [Enc setVertexBytes:kQuadVerts length:sizeof (kQuadVerts) atIndex:0u];
    [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
    [Enc endEncoding];
    [Cb commit];
    LastCb = Cb;
  }

  if (LastCb != nil) {
    [LastCb waitUntilCompleted];
  }
  if ((ScheduledCount->load () != kFrames) || (CompletedCount->load () != kFrames)) {
    fprintf (stderr, "[6/6 Blit + Stress] FAIL: scheduled=%d completed=%d expected=%d\n", ScheduledCount->load (),
             CompletedCount->load (), kFrames);
    return false;
  }

  printf ("[6/7 Blit + Stress] PASS (fill/copy/A2D-tex ok, %d/%d frames scheduled & completed)\n",
          CompletedCount->load (), kFrames);
  return true;
}

bool
Test7DesktopFeatures (id<MTLDevice> Dev, id<MTLCommandQueue> Queue, id<MTLLibrary> Lib)
{
  // 1. [[stage_in]] MTLVertexDescriptor + Alpha Blending (red 50% over blue clear -> purple).
  id<MTLFunction> VsFn = [Lib newFunctionWithName:@"stage_in_vs"];
  id<MTLFunction> FsFn = [Lib newFunctionWithName:@"stage_in_fs"];
  if ((VsFn == nil) || (FsFn == nil)) {
    fprintf (stderr, "[7/7 Desktop Features] FAIL: missing stage_in_vs or stage_in_fs\n");
    return false;
  }

  MTLVertexDescriptor *Vd      = [MTLVertexDescriptor vertexDescriptor];
  Vd.attributes[0].format      = MTLVertexFormatFloat2;
  Vd.attributes[0].offset      = 0u;
  Vd.attributes[0].bufferIndex = 0u;
  Vd.attributes[1].format      = MTLVertexFormatFloat4;
  Vd.attributes[1].offset      = 8u;
  Vd.attributes[1].bufferIndex = 0u;
  Vd.layouts[0].stride         = 24u;
  Vd.layouts[0].stepFunction   = MTLVertexStepFunctionPerVertex;

  MTLRenderPipelineDescriptor *PipeDesc                    = [[MTLRenderPipelineDescriptor alloc] init];
  PipeDesc.vertexFunction                                  = VsFn;
  PipeDesc.fragmentFunction                                = FsFn;
  PipeDesc.vertexDescriptor                                = Vd;
  PipeDesc.colorAttachments[0].pixelFormat                 = MTLPixelFormatBGRA8Unorm;
  PipeDesc.colorAttachments[0].blendingEnabled             = YES;
  PipeDesc.colorAttachments[0].sourceRGBBlendFactor        = MTLBlendFactorSourceAlpha;
  PipeDesc.colorAttachments[0].destinationRGBBlendFactor   = MTLBlendFactorOneMinusSourceAlpha;
  PipeDesc.colorAttachments[0].rgbBlendOperation           = MTLBlendOperationAdd;
  PipeDesc.colorAttachments[0].sourceAlphaBlendFactor      = MTLBlendFactorOne;
  PipeDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
  PipeDesc.colorAttachments[0].alphaBlendOperation         = MTLBlendOperationAdd;
  NSError                   *Err                           = nil;
  id<MTLRenderPipelineState> Pso = [Dev newRenderPipelineStateWithDescriptor:PipeDesc error:&Err];
  if (Pso == nil) {
    fprintf (stderr, "[7/7 Desktop Features] FAIL: stage_in PSO error: %s\n",
             Err ? [[Err localizedDescription] UTF8String] : "unknown");
    return false;
  }

  struct Vert {
    float x, y;
    float r, g, b, a;
  };
  static const Vert kVerts[6] = {
    {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 0.5f}, {1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 0.5f},
    {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.5f},   {-1.0f, -1.0f, 1.0f, 0.0f, 0.0f, 0.5f},
    {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.5f},   {-1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.5f},
  };
  id<MTLBuffer> VBuf = [Dev newBufferWithBytes:kVerts length:sizeof (kVerts) options:MTLResourceStorageModeShared];

  MTLTextureDescriptor *TexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:kWidth
                                                                                    height:kHeight
                                                                                 mipmapped:NO];
  TexDesc.usage                 = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  TexDesc.storageMode           = MTLStorageModeShared;
  id<MTLTexture> Rt             = [Dev newTextureWithDescriptor:TexDesc];
  id<MTLTexture> OutTex         = [Dev newTextureWithDescriptor:TexDesc];

  MTLRenderPassDescriptor *RpDesc        = [MTLRenderPassDescriptor renderPassDescriptor];
  RpDesc.colorAttachments[0].texture     = Rt;
  RpDesc.colorAttachments[0].loadAction  = MTLLoadActionClear;
  RpDesc.colorAttachments[0].storeAction = MTLStoreActionStore;
  RpDesc.colorAttachments[0].clearColor  = MTLClearColorMake (0.0, 0.0, 1.0, 1.0);

  // 2. Chain render -> compute texture read/write via async MTLSharedEvent.
  id<MTLSharedEvent>          Ev    = [Dev newSharedEvent];
  id<MTLFunction>             Rw    = [Lib newFunctionWithName:@"tex_rw_cs"];
  id<MTLComputePipelineState> RwPso = (Rw != nil) ? [Dev newComputePipelineStateWithFunction:Rw error:&Err] : nil;
  if (RwPso == nil) {
    fprintf (stderr, "[7/7 Desktop Features] FAIL: tex_rw_cs PSO error: %s\n",
             Err ? [[Err localizedDescription] UTF8String] : "unknown");
    return false;
  }

  id<MTLCommandBuffer>        Cb1 = [Queue commandBuffer];
  id<MTLRenderCommandEncoder> Enc = [Cb1 renderCommandEncoderWithDescriptor:RpDesc];
  [Enc setRenderPipelineState:Pso];
  [Enc setVertexBuffer:VBuf offset:0u atIndex:0u];
  [Enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0u vertexCount:6u];
  [Enc endEncoding];
  if (Ev != nil) {
    [Cb1 encodeSignalEvent:Ev value:1u];
  }
  [Cb1 commit];

  id<MTLCommandBuffer> Cb2 = [Queue commandBuffer];
  if (Ev != nil) {
    [Cb2 encodeWaitForEvent:Ev value:1u];
  }
  id<MTLComputeCommandEncoder> CEnc = [Cb2 computeCommandEncoder];
  [CEnc setComputePipelineState:RwPso];
  [CEnc setTexture:Rt atIndex:0u];
  [CEnc setTexture:OutTex atIndex:1u];
  [CEnc dispatchThreadgroups:MTLSizeMake (kWidth / 8u, kHeight / 8u, 1u)
       threadsPerThreadgroup:MTLSizeMake (8u, 8u, 1u)];
  [CEnc endEncoding];
  [Cb2 commit];
  [Cb2 waitUntilCompleted];

  std::vector<uint32_t> RtPix (kWidth * kHeight, 0u);
  [Rt getBytes:RtPix.data ()
    bytesPerRow:(kWidth * sizeof (uint32_t))
     fromRegion:MTLRegionMake2D (0u, 0u, kWidth, kHeight)
    mipmapLevel:0u];
  uint32_t Blended = RtPix[(kHeight / 2u) * kWidth + (kWidth / 2u)];
  uint8_t  B       = static_cast<uint8_t> (Blended & 0xFFu);
  uint8_t  G       = static_cast<uint8_t> ((Blended >> 8) & 0xFFu);
  uint8_t  R       = static_cast<uint8_t> ((Blended >> 16) & 0xFFu);
  if ((R < 110u) || (R > 145u) || (G > 10u) || (B < 110u) || (B > 145u)) {
    fprintf (stderr, "[7/7 Desktop Features] FAIL: stage_in+blend pixel=0x%08x (R=%u G=%u B=%u expected ~128,0,128)\n",
             Blended, R, G, B);
    return false;
  }

  std::vector<uint32_t> OutPix (kWidth * kHeight, 0u);
  [OutTex getBytes:OutPix.data ()
       bytesPerRow:(kWidth * sizeof (uint32_t))
        fromRegion:MTLRegionMake2D (0u, 0u, kWidth, kHeight)
       mipmapLevel:0u];
  uint32_t Swapped = OutPix[(kHeight / 2u) * kWidth + (kWidth / 2u)];
  uint8_t  SB      = static_cast<uint8_t> (Swapped & 0xFFu);
  uint8_t  SR      = static_cast<uint8_t> ((Swapped >> 16) & 0xFFu);
  if ((SR < 110u) || (SR > 145u) || (SB < 110u) || (SB > 145u)) {
    fprintf (stderr, "[7/7 Desktop Features] FAIL: compute tex_rw pixel=0x%08x expected ~0x80800080\n", Swapped);
    return false;
  }

  printf ("[7/7 Desktop Features] PASS (stage_in+blend=0x%08x, cs_uav=0x%08x, sharedEvent=%llu)\n", Blended, Swapped,
          Ev ? static_cast<unsigned long long> (Ev.signaledValue) : 0ULL);
  return true;
}

} // namespace

int
main ()
{
  @autoreleasepool {
    id<MTLDevice> Dev = nil;
    if (!Test1DeviceDiscovery (&Dev)) {
      return 1;
    }

    id<MTLCommandQueue> Queue = [Dev newCommandQueue];
    if (Queue == nil) {
      fprintf (stderr, "FAIL: newCommandQueue returned nil\n");
      return 1;
    }

    dispatch_data_t LibData =
      dispatch_data_create (kSmokeMetallibData, sizeof (kSmokeMetallibData), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError       *Err = nil;
    id<MTLLibrary> Lib = [Dev newLibraryWithData:LibData error:&Err];
    if (Lib == nil) {
      fprintf (stderr, "FAIL: newLibraryWithData: %s\n", Err ? [[Err localizedDescription] UTF8String] : "unknown");
      return 1;
    }

    bool Ok = true;
    Ok      = Test2ComputeAndLibrary (Dev, Queue, Lib) && Ok;
    Ok      = Test3RenderSolid (Dev, Queue, Lib) && Ok;
    Ok      = Test4RenderTextured (Dev, Queue, Lib) && Ok;
    Ok      = Test5IOSurfaceZeroCopy (Dev, Queue, Lib) && Ok;
    Ok      = Test6BlitAndStress (Dev, Queue, Lib) && Ok;
    Ok      = Test7DesktopFeatures (Dev, Queue, Lib) && Ok;
    return Ok ? 0 : 1;
  }
}
