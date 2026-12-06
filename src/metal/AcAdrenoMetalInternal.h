/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "compiler/ir3/AcIr3Compiler.h"
#include "hw/AcAdrenoPm4.h"
#include "kmd/AcAdrenoKmd.h"
#import "metal/AcMetalPrivateSpi.h"

namespace AcAdreno {

struct AcCommandPoolEntry {
  AcGpuBuffer  Backing;
  AcLinearPool Pool;
  AcPoolSlice  ScratchTs;
};

struct AcTrackedBuffer {
  uint32_t Handle   = 0;
  uint64_t Size     = 0;
  bool     Modified = false;
};

constexpr uint32_t kAcMaxMipLevels = 16u;

struct AcMipLevelInfo {
  uint64_t Offset = 0ULL;
  uint32_t Width  = 1u;
  uint32_t Height = 1u;
  uint32_t Depth  = 1u;
  uint32_t Pitch  = 64u;
  uint32_t Size0  = 0u; // Single slice byte size at this level (used by 3D textures)
};

enum class AcCommandOpKind : uint8_t {
  GpuIb = 0,
  HostFillBuffer,
  HostFillBuffer4,
  HostCopyBuffer,
  HostCopyTexture,
  HostCopyBufferToTexture,
  HostCopyTextureToBuffer,
  HostGenerateMipmaps,
  SignalEvent,
  WaitEvent,
};

struct AcMipGenDesc {
  AcPixelFormat  Format      = AcPixelFormat::BGRA8Unorm;
  uint32_t       MipCount    = 1u;
  uint32_t       ArraySlices = 1u;
  uint32_t       LayerSize   = 0u;
  bool           Is3D        = false;
  uint64_t       BaseOffset  = 0ULL;
  AcMipLevelInfo Levels[kAcMaxMipLevels];
};

struct AcCommandOp {
  AcCommandOpKind               Kind         = AcCommandOpKind::GpuIb;
  uint64_t                      IbIova       = 0ULL;
  uint32_t                      IbDwords     = 0u;
  uint32_t                      SrcHandle    = 0u;
  uint8_t                      *SrcCpuPtr    = nullptr;
  uint64_t                      SrcSize      = 0ULL;
  uint64_t                      SrcOffset    = 0ULL;
  uint32_t                      SrcRowBytes  = 0u;
  uint32_t                      DstHandle    = 0u;
  uint8_t                      *DstCpuPtr    = nullptr;
  uint64_t                      DstSize      = 0ULL;
  uint64_t                      DstOffset    = 0ULL;
  uint32_t                      DstRowBytes  = 0u;
  uint64_t                      CopyBytes    = 0ULL;
  uint32_t                      CopyWidth    = 0u;
  uint32_t                      CopyHeight   = 0u;
  uint32_t                      Bpp          = 4u;
  uint8_t                       FillValue    = 0u;
  uint32_t                      FillPattern4 = 0u;
  uint64_t                      EventValue   = 0ULL;
  IOSurfaceRef                  SrcSurface   = nullptr;
  IOSurfaceRef                  DstSurface   = nullptr;
  uint32_t                      SrcPlane     = 0u;
  uint32_t                      DstPlane     = 0u;
  id                            EventObj     = nil;
  std::shared_ptr<AcMipGenDesc> MipGen;
};

AcPixelFormat      AcPixelFormatFromMtl (MTLPixelFormat Fmt);
bool               AcPixelFormatIsSupported (MTLPixelFormat Fmt);
AcTextureType      AcTextureTypeFromMtl (MTLTextureType Type);
AcCompareFunc      AcCompareFuncFromMtl (MTLCompareFunction Fn);
AcStencilOp        AcStencilOpFromMtl (MTLStencilOperation Op);
AcBlendFactor      AcBlendFactorFromMtl (MTLBlendFactor Factor);
AcBlendOp          AcBlendOpFromMtl (MTLBlendOperation Op);
AcVertexFormat     AcVertexFormatFromMtl (MTLVertexFormat Fmt);
AcAirSamplerDesc   AcSamplerDescFromMtl (MTLSamplerDescriptor *Desc);
NSError           *AcMakeMetalError (NSInteger Code, const std::string &Message);
NSMethodSignature *AcFallbackMethodSignature (Class Cls, SEL Sel);
void               AcHandleUnhandledInvocation (id DeviceObj, id Target, NSInvocation *Inv);

} // namespace AcAdreno

@class AcAdrenoMetalBuffer;
@class AcAdrenoMetalTexture;
@class AcAdrenoMetalHeap;
@class AcAdrenoMetalSamplerState;
@class AcAdrenoMetalDepthStencilState;
@class AcAdrenoMetalRenderPipelineState;
@class AcAdrenoMetalComputePipelineState;
@class AcAdrenoMetalCommandQueue;
@class AcAdrenoMetalCommandBuffer;

@interface AcAdrenoMetalDevice : _MTLDevice <MTLDevice>

@property (readonly, nonatomic) AcAdreno::AcAdrenoKmd   *kmd;
@property (readonly, nonatomic) AcAdreno::AcIr3Compiler *ir3Compiler;
@property (readonly, nonatomic) AcAdrenoDeviceInfo       deviceInfo;

- (std::mutex &)kmdMutex;
- (std::mutex &)compilerMutex;

- (std::unique_ptr<AcAdreno::AcCommandPoolEntry>)acquireCommandPool;
- (void)releaseCommandPool:(std::unique_ptr<AcAdreno::AcCommandPoolEntry>)pool;

- (uint64_t)nextEncoderUniqueID;
- (void)accountAllocatedBytes:(int64_t)delta;
- (void)logMessage:(const char *)message;
- (void)logGapOnce:(const char *)key detail:(const char *)detail;
- (void)logFirstSubmitOnce;

- (bool)compileFunction:(id<MTLFunction>)fn
                options:(const AcAdreno::AcCompileOptions &)options
              outShader:(std::shared_ptr<AcAdreno::AcCompiledShader> *)outShader
               outError:(std::string *)outError;

- (bool)compileFunction:(id<MTLFunction>)fn
        linkedFunctions:(MTLLinkedFunctions *)linkedFunctions
                options:(const AcAdreno::AcCompileOptions &)options
              outShader:(std::shared_ptr<AcAdreno::AcCompiledShader> *)outShader
               outError:(std::string *)outError;

- (std::shared_ptr<AcAdreno::AcCompiledShader>)emptyFragmentShader;

@end

@interface AcAdrenoMetalBuffer : _MTLResource <MTLBuffer>

@property (readonly, nonatomic) const AcAdreno::AcGpuBuffer &gpuBuffer;
@property (readonly, nonatomic) uint32_t                     kmdHandle;
@property (readonly, nonatomic) uint64_t                     gpuIova;
@property (readonly, nonatomic) BOOL                         isSharedCoherent;

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                  initialBytes:(const void *)bytes;
- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                  initialBytes:(const void *)bytes
                 noCopyPointer:(void *)noCopyPointer
                   deallocator:(void (^) (void *pointer, NSUInteger length))deallocator;
- (void)setHeap:(id<MTLHeap>)heap offset:(NSUInteger)offset;

@end

@interface AcAdrenoMetalTexture : _MTLResource <MTLTexture>

@property (readonly, nonatomic) uint32_t                kmdHandle;
@property (readonly, nonatomic) uint64_t                gpuIova;
@property (readonly, nonatomic) uint8_t                *cpuPtr;
@property (readonly, nonatomic) uint64_t                backingSize;
@property (readonly, nonatomic) uint32_t                bytesPerRow;
@property (readonly, nonatomic) uint32_t                bytesPerImage;
@property (readonly, nonatomic) uint32_t                pitchAlignShift;
@property (readonly, nonatomic) uint32_t                min3dLayerSize;
@property (readonly, nonatomic) AcAdreno::AcPixelFormat adrenoFormat;
@property (readonly, nonatomic) AcAdreno::AcTextureType adrenoTextureType;
@property (readonly, nonatomic) BOOL                    isSharedCoherent;
@property (readonly, nonatomic) BOOL                    usesAlignedShadow;
@property (readonly, nonatomic) uint32_t                hostKmdHandle;
@property (readonly, nonatomic) uint8_t                *hostCpuPtr;
@property (readonly, nonatomic) uint64_t                hostBackingSize;
@property (readonly, nonatomic) uint32_t                hostBytesPerRow;

- (void)getAdrenoSwizzle:(uint8_t[4])outSwizzle;
- (AcAdreno::AcMipLevelInfo)mipLevelInfo:(NSUInteger)level;
- (uint32_t)hostPitchForLevel:(NSUInteger)level;
- (uint64_t)byteOffsetForLevel:(NSUInteger)level slice:(NSUInteger)slice;
- (void)appendSyncShadowToGpu:(AcAdrenoMetalCommandBuffer *)cmdBuf;
- (void)appendSyncShadowFromGpu:(AcAdrenoMetalCommandBuffer *)cmdBuf;

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLTextureDescriptor *)descriptor;
- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                    descriptor:(MTLTextureDescriptor *)descriptor
                     iosurface:(IOSurfaceRef)surface
                         plane:(NSUInteger)plane;
- (instancetype)initWithBuffer:(AcAdrenoMetalBuffer *)buffer
                    descriptor:(MTLTextureDescriptor *)descriptor
                        offset:(NSUInteger)offset
                   bytesPerRow:(NSUInteger)bytesPerRow;
- (instancetype)initViewWithParent:(AcAdrenoMetalTexture *)parent
                       pixelFormat:(MTLPixelFormat)pixelFormat
                       textureType:(MTLTextureType)textureType
                            levels:(NSRange)levelRange
                            slices:(NSRange)sliceRange
                           swizzle:(MTLTextureSwizzleChannels)swizzle;
- (void)setHeap:(id<MTLHeap>)heap offset:(NSUInteger)offset;

@end

@interface AcAdrenoMetalHeap : _MTLObjectWithLabel <MTLHeap>

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLHeapDescriptor *)descriptor;

@end

@interface AcAdrenoMetalSamplerState : _MTLSamplerState

@property (readonly, nonatomic) const AcAdreno::AcAirSamplerDesc &samplerDesc;

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLSamplerDescriptor *)descriptor;

@end

@interface AcAdrenoMetalDepthStencilState : _MTLDepthStencilState

@property (readonly, nonatomic) MTLCompareFunction                  depthCompareFunction;
@property (readonly, nonatomic) BOOL                                depthWriteEnabled;
@property (readonly, nonatomic) const AcAdreno::AcDepthStencilDesc &depthStencilDesc;

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLDepthStencilDescriptor *)descriptor;

@end

@interface AcAdrenoMetalFence : _MTLFence <MTLFence>

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device;

@end

@interface AcAdrenoMetalComputePipelineState : _MTLComputePipelineState

@property (readonly, nonatomic) std::shared_ptr<AcAdreno::AcCompiledShader> compiledShader;

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                    descriptor:(MTLComputePipelineDescriptor *)descriptor
                         error:(NSError **)error;

@end

@interface AcAdrenoMetalRenderPipelineState : _MTLRenderPipelineState

@property (readonly, nonatomic) std::shared_ptr<AcAdreno::AcCompiledShader>      vertexShader;
@property (readonly, nonatomic) std::shared_ptr<AcAdreno::AcCompiledShader>      fragmentShader;
@property (readonly, nonatomic) BOOL                                             blendEnable;
@property (readonly, nonatomic) uint8_t                                          writeMask;
@property (readonly, nonatomic) MTLPixelFormat                                   color0PixelFormat;
@property (readonly, nonatomic) const std::vector<AcAdreno::AcVertexAttrDesc>   &vertexAttrs;
@property (readonly, nonatomic) const std::vector<AcAdreno::AcVertexLayoutDesc> &vertexLayouts;

- (const AcAdreno::AcBlendAttachmentDesc &)blendAttachmentAtIndex:(uint32_t)index;

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                    descriptor:(MTLRenderPipelineDescriptor *)descriptor
                         error:(NSError **)error;

@end

@interface AcAdrenoMetalCommandQueue : _MTLCommandQueue <MTLCommandQueue>

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLCommandQueueDescriptor *)descriptor;

@end

@interface AcAdrenoMetalCommandBuffer : _MTLCommandBuffer <MTLCommandBuffer>

@property (readonly, nonatomic) AcAdrenoMetalDevice *adrenoDevice;

- (instancetype)initWithQueue:(AcAdrenoMetalCommandQueue *)queue retainedReferences:(BOOL)retainedReferences;

- (AcAdreno::AcCommandPoolEntry *)ensureCommandPool;
- (bool)uploadTransientBytes:(const void *)bytes length:(NSUInteger)length outGpuIova:(uint64_t *)outGpuIova;
- (void)retainResource:(id)resource;
- (void)trackBufferHandle:(uint32_t)handle size:(uint64_t)size modified:(BOOL)modified;
- (void)appendCommandOp:(const AcAdreno::AcCommandOp &)op;

- (const std::vector<AcAdreno::AcCommandOp> &)commandOps;
- (const std::vector<AcAdreno::AcTrackedBuffer> &)trackedBuffers;
- (std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>)detachCommandPools;

@end

@interface AcAdrenoMetalComputeCommandEncoder : _MTLCommandEncoder <MTLComputeCommandEncoder>

- (instancetype)initWithCommandBuffer:(AcAdrenoMetalCommandBuffer *)commandBuffer;

@end

@interface AcAdrenoMetalRenderCommandEncoder : _MTLCommandEncoder <MTLRenderCommandEncoder>

- (instancetype)initWithCommandBuffer:(AcAdrenoMetalCommandBuffer *)commandBuffer
                           descriptor:(MTLRenderPassDescriptor *)descriptor;

@end

@interface AcAdrenoMetalBlitCommandEncoder : _MTLCommandEncoder <MTLBlitCommandEncoder>

- (instancetype)initWithCommandBuffer:(AcAdrenoMetalCommandBuffer *)commandBuffer;

@end
