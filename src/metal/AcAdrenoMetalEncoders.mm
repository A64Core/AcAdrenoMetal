/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace {

constexpr size_t kMaxBindSlots = 31u;

struct BoundBufferSlot {
  bool     Valid         = false;
  uint64_t BaseIova      = 0ULL;
  uint64_t GpuIova       = 0ULL;
  uint32_t BaseSize      = 0u;
  uint32_t SizeBytes     = 0u;
  bool     HasDynStride  = false;
  uint32_t DynamicStride = 0u;
};

struct BoundTextureSlot {
  bool                    Valid           = false;
  uint64_t                GpuIova         = 0ULL;
  uint32_t                Width           = 1u;
  uint32_t                Height          = 1u;
  uint32_t                BytesPerRow     = 0u;
  AcAdreno::AcPixelFormat Format          = AcAdreno::AcPixelFormat::BGRA8Unorm;
  uint32_t                Depth           = 1u;
  uint32_t                ArrayLength     = 1u;
  uint32_t                BytesPerImage   = 0u;
  uint32_t                MipLevels       = 1u;
  uint32_t                SampleCount     = 1u;
  uint32_t                PitchAlignShift = 6u;
  uint32_t                Min3dLayerSize  = 0u;
  AcAdreno::AcTextureType Type            = AcAdreno::AcTextureType::Tex2D;
  uint8_t                 Swizzle[4]      = {0u, 1u, 2u, 3u};
};

BoundTextureSlot
MakeBoundTextureSlot (AcAdrenoMetalTexture *Tex)
{
  BoundTextureSlot Slot;
  Slot.Valid           = true;
  Slot.GpuIova         = Tex.gpuIova;
  Slot.Width           = static_cast<uint32_t> (Tex.width);
  Slot.Height          = static_cast<uint32_t> (Tex.height);
  Slot.BytesPerRow     = Tex.bytesPerRow;
  Slot.Format          = Tex.adrenoFormat;
  Slot.Depth           = static_cast<uint32_t> (Tex.depth);
  Slot.ArrayLength     = static_cast<uint32_t> (Tex.arrayLength);
  Slot.BytesPerImage   = Tex.bytesPerImage;
  Slot.MipLevels       = static_cast<uint32_t> (std::max<NSUInteger> (Tex.mipmapLevelCount, 1u));
  Slot.SampleCount     = static_cast<uint32_t> (std::max<NSUInteger> (Tex.sampleCount, 1u));
  Slot.PitchAlignShift = Tex.pitchAlignShift;
  Slot.Min3dLayerSize  = Tex.min3dLayerSize;
  Slot.Type            = Tex.adrenoTextureType;
  [Tex getAdrenoSwizzle:Slot.Swizzle];
  return Slot;
}

AcAdreno::AcTextureBinding
ToTextureBinding (uint32_t SlotIdx, const BoundTextureSlot &S)
{
  AcAdreno::AcTextureBinding B;
  B.Slot            = SlotIdx;
  B.GpuIova         = S.GpuIova;
  B.Width           = S.Width;
  B.Height          = S.Height;
  B.BytesPerRow     = S.BytesPerRow;
  B.Format          = S.Format;
  B.Depth           = S.Depth;
  B.ArrayLength     = S.ArrayLength;
  B.BytesPerImage   = S.BytesPerImage;
  B.MipLevels       = S.MipLevels;
  B.SampleCount     = S.SampleCount;
  B.PitchAlignShift = S.PitchAlignShift;
  B.Min3dLayerSize  = S.Min3dLayerSize;
  B.Type            = S.Type;
  std::memcpy (B.Swizzle, S.Swizzle, sizeof (B.Swizzle));
  return B;
}

struct PendingResolveCopy {
  AcAdrenoMetalTexture *Src      = nil;
  uint32_t              SrcSlice = 0u;
  uint32_t              SrcLevel = 0u;
  AcAdrenoMetalTexture *Dst      = nil;
  uint32_t              DstSlice = 0u;
  uint32_t              DstLevel = 0u;
};

struct BoundSamplerSlot {
  bool                       Valid = false;
  AcAdreno::AcAirSamplerDesc Desc;
};

uint32_t
MtlPrimToAc (MTLPrimitiveType Type)
{
  switch (Type) {
    case MTLPrimitiveTypeTriangleStrip:
      return 1u;
    case MTLPrimitiveTypeLine:
      return 2u;
    case MTLPrimitiveTypeLineStrip:
      return 3u;
    case MTLPrimitiveTypePoint:
      return 4u;
    case MTLPrimitiveTypeTriangle:
    default:
      return 0u;
  }
}

uint8_t
MtlCullToAc (MTLCullMode Mode)
{
  switch (Mode) {
    case MTLCullModeFront:
      return 1u;
    case MTLCullModeBack:
      return 2u;
    case MTLCullModeNone:
    default:
      return 0u;
  }
}

} // namespace

// ============================================================================
// AcAdrenoMetalComputeCommandEncoder
// ============================================================================

@implementation AcAdrenoMetalComputeCommandEncoder {
  AcAdrenoMetalCommandBuffer                       *_cmdBuf;
  uint64_t                                          _uniqueID;
  AcAdrenoMetalComputePipelineState                *_pipeline;
  std::array<BoundBufferSlot, kMaxBindSlots>        _buffers;
  std::array<BoundTextureSlot, kMaxBindSlots>       _textures;
  std::array<AcAdrenoMetalTexture *, kMaxBindSlots> _texObjs;
  std::array<BoundSamplerSlot, kMaxBindSlots>       _samplers;
  std::array<uint32_t, kMaxBindSlots>               _threadgroupMemBytes;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLComputeCommandEncoderSPI");
}

- (instancetype)initWithCommandBuffer:(AcAdrenoMetalCommandBuffer *)commandBuffer
{
  self = [super initWithCommandBuffer:commandBuffer];
  if (self == nil) {
    return nil;
  }
  _cmdBuf   = commandBuffer;
  _uniqueID = [commandBuffer.adrenoDevice nextEncoderUniqueID];
  return self;
}

- (NSUInteger)getType
{
  return 1u; // Compute encoder
}

- (uint64_t)getDriverUniqueID
{
  return _uniqueID;
}

- (MTLDispatchType)dispatchType
{
  return MTLDispatchTypeSerial;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state
{
  _pipeline = static_cast<AcAdrenoMetalComputePipelineState *> (state);
  [_cmdBuf retainResource:_pipeline];
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (buffer == nil) {
    _buffers[index] = {};
    return;
  }
  AcAdrenoMetalBuffer *Buf = static_cast<AcAdrenoMetalBuffer *> (buffer);
  [_cmdBuf retainResource:Buf];
  if (Buf.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Buf.kmdHandle size:Buf.gpuBuffer.Size modified:YES];
  }
  uint32_t BaseSz = static_cast<uint32_t> (std::min<uint64_t> (Buf.gpuBuffer.Size, 0xFFFFFFFFULL));
  uint32_t RemSz  = (offset < BaseSz) ? (BaseSz - static_cast<uint32_t> (offset)) : 0u;
  _buffers[index] = {true, Buf.gpuIova, Buf.gpuIova + static_cast<uint64_t> (offset), BaseSz, RemSz};
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
  if ((index < kMaxBindSlots) && _buffers[index].Valid) {
    _buffers[index].GpuIova = _buffers[index].BaseIova + static_cast<uint64_t> (offset);
    _buffers[index].SizeBytes =
      (offset < _buffers[index].BaseSize) ? (_buffers[index].BaseSize - static_cast<uint32_t> (offset)) : 0u;
  }
}

- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained *)buffers
           offsets:(const NSUInteger *)offsets
         withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setBuffer:buffers[i] offset:offsets[i] atIndex:(range.location + i)];
  }
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
  if ((index >= kMaxBindSlots) || (bytes == nullptr) || (length == 0u)) {
    return;
  }
  uint64_t Iova = 0ULL;
  if ([_cmdBuf uploadTransientBytes:bytes length:length outGpuIova:&Iova]) {
    uint32_t Len32  = static_cast<uint32_t> (length);
    _buffers[index] = {true, Iova, Iova, Len32, Len32, false, 0u};
  }
}

- (void)setBuffer:(id<MTLBuffer>)buffer
           offset:(NSUInteger)offset
  attributeStride:(NSUInteger)stride
          atIndex:(NSUInteger)index
{
  (void)stride;
  [self setBuffer:buffer offset:offset atIndex:index];
}

- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained *)buffers
           offsets:(const NSUInteger *)offsets
  attributeStrides:(const NSUInteger *)strides
         withRange:(NSRange)range
{
  (void)strides;
  [self setBuffers:buffers offsets:offsets withRange:range];
}

- (void)setBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
  (void)stride;
  [self setBufferOffset:offset atIndex:index];
}

- (void)setBytes:(const void *)bytes
           length:(NSUInteger)length
  attributeStride:(NSUInteger)stride
          atIndex:(NSUInteger)index
{
  (void)stride;
  [self setBytes:bytes length:length atIndex:index];
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (texture == nil) {
    _textures[index] = {};
    _texObjs[index]  = nil;
    return;
  }
  AcAdrenoMetalTexture *Tex = static_cast<AcAdrenoMetalTexture *> (texture);
  [_cmdBuf retainResource:Tex];
  if (Tex.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Tex.kmdHandle size:Tex.backingSize modified:YES];
  }
  _textures[index] = MakeBoundTextureSlot (Tex);
  _texObjs[index]  = Tex;
}

- (void)setTextures:(const id<MTLTexture> __unsafe_unretained *)textures withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setTexture:textures[i] atIndex:(range.location + i)];
  }
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (sampler == nil) {
    _samplers[index] = {};
    return;
  }
  AcAdrenoMetalSamplerState *Samp = static_cast<AcAdrenoMetalSamplerState *> (sampler);
  [_cmdBuf retainResource:Samp];
  AcAdreno::AcAirSamplerDesc Desc = Samp.samplerDesc;
  Desc.Slot                       = static_cast<uint32_t> (index);
  _samplers[index]                = {true, Desc};
}

- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained *)samplers withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setSamplerState:samplers[i] atIndex:(range.location + i)];
  }
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler
            lodMinClamp:(float)lodMinClamp
            lodMaxClamp:(float)lodMaxClamp
                atIndex:(NSUInteger)index
{
  (void)lodMinClamp;
  (void)lodMaxClamp;
  [self setSamplerState:sampler atIndex:index];
}

- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained *)samplers
            lodMinClamps:(const float *)lodMinClamps
            lodMaxClamps:(const float *)lodMaxClamps
               withRange:(NSRange)range
{
  (void)lodMinClamps;
  (void)lodMaxClamps;
  [self setSamplerStates:samplers withRange:range];
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
  if (index < kMaxBindSlots) {
    _threadgroupMemBytes[index] = static_cast<uint32_t> (length);
  }
}

- (void)setStageInRegion:(MTLRegion)region
{
  (void)region;
  [_cmdBuf.adrenoDevice logGapOnce:"compute.stageInRegion" detail:""];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
                 gridThreads:(MTLSize)gridThreads
{
  if ((_pipeline == nil) || !_pipeline.compiledShader) {
    return;
  }
  AcAdreno::AcCommandPoolEntry *PoolEntry = [_cmdBuf ensureCommandPool];
  if (PoolEntry == nullptr) {
    return;
  }

  AcAdreno::AcComputeDispatchDesc Desc;
  Desc.GridGroups[0]  = static_cast<uint32_t> (std::max<NSUInteger> (threadgroupsPerGrid.width, 1u));
  Desc.GridGroups[1]  = static_cast<uint32_t> (std::max<NSUInteger> (threadgroupsPerGrid.height, 1u));
  Desc.GridGroups[2]  = static_cast<uint32_t> (std::max<NSUInteger> (threadgroupsPerGrid.depth, 1u));
  Desc.LocalSize[0]   = static_cast<uint32_t> (std::max<NSUInteger> (threadsPerThreadgroup.width, 1u));
  Desc.LocalSize[1]   = static_cast<uint32_t> (std::max<NSUInteger> (threadsPerThreadgroup.height, 1u));
  Desc.LocalSize[2]   = static_cast<uint32_t> (std::max<NSUInteger> (threadsPerThreadgroup.depth, 1u));
  Desc.GridThreads[0] = static_cast<uint32_t> (gridThreads.width);
  Desc.GridThreads[1] = static_cast<uint32_t> (gridThreads.height);
  Desc.GridThreads[2] = static_cast<uint32_t> (gridThreads.depth);
  Desc.ScratchTsIova  = PoolEntry->ScratchTs.GpuIova;

  uint32_t TotalTgMem = 0u;
  for (uint32_t Bytes : _threadgroupMemBytes) {
    TotalTgMem += (Bytes + 15u) & ~15u;
  }
  Desc.ThreadgroupMemoryBytes = TotalTgMem;

  for (uint32_t i = 0; i < kMaxBindSlots; ++i) {
    if (_buffers[i].Valid) {
      Desc.Buffers.push_back ({i, _buffers[i].GpuIova, _buffers[i].SizeBytes});
    }
    if (_textures[i].Valid) {
      Desc.Textures.push_back (ToTextureBinding (i, _textures[i]));
    }
    if (_samplers[i].Valid) {
      Desc.Samplers.push_back (_samplers[i].Desc);
    }
  }

  AcAdreno::AcPm4Stream Pm4;
  std::string           Err;
  if (!AcAdreno::EmitComputeDispatch (Pm4, PoolEntry->Pool, *_pipeline.compiledShader, Desc, &Err)) {
    NSLog (@"AcAdrenoMetalComputeCommandEncoder: EmitComputeDispatch failed: %s", Err.c_str ());
    [_cmdBuf.adrenoDevice logGapOnce:"compute.emitFail" detail:Err.c_str ()];
    return;
  }

  AcAdreno::AcPoolSlice Ib;
  if (!Pm4.UploadToPool (PoolEntry->Pool, &Ib)) {
    NSLog (@"AcAdrenoMetalComputeCommandEncoder: UploadToPool OOM");
    [_cmdBuf.adrenoDevice logGapOnce:"compute.poolOom" detail:""];
    return;
  }

  for (uint32_t i = 0; i < kMaxBindSlots; ++i) {
    if (_textures[i].Valid && (_texObjs[i] != nil) && _texObjs[i].usesAlignedShadow) {
      [_texObjs[i] appendSyncShadowToGpu:_cmdBuf];
    }
  }

  AcAdreno::AcCommandOp Op;
  Op.Kind     = AcAdreno::AcCommandOpKind::GpuIb;
  Op.IbIova   = Ib.GpuIova;
  Op.IbDwords = Pm4.Count ();
  [_cmdBuf appendCommandOp:Op];

  for (uint32_t i = 0; i < kMaxBindSlots; ++i) {
    if (_textures[i].Valid && (_texObjs[i] != nil) && _texObjs[i].usesAlignedShadow) {
      MTLTextureUsage U = _texObjs[i].usage;
      if ((U == MTLTextureUsageUnknown) || ((U & MTLTextureUsageShaderWrite) != 0u)) {
        [_texObjs[i] appendSyncShadowFromGpu:_cmdBuf];
      }
    }
  }
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
  MTLSize GridThreads = MTLSizeMake (threadgroupsPerGrid.width * threadsPerThreadgroup.width,
                                     threadgroupsPerGrid.height * threadsPerThreadgroup.height,
                                     threadgroupsPerGrid.depth * threadsPerThreadgroup.depth);
  [self dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup gridThreads:GridThreads];
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
  NSUInteger Lx     = std::max<NSUInteger> (threadsPerThreadgroup.width, 1u);
  NSUInteger Ly     = std::max<NSUInteger> (threadsPerThreadgroup.height, 1u);
  NSUInteger Lz     = std::max<NSUInteger> (threadsPerThreadgroup.depth, 1u);
  MTLSize    Groups = MTLSizeMake ((threadsPerGrid.width + Lx - 1u) / Lx, (threadsPerGrid.height + Ly - 1u) / Ly,
                                   (threadsPerGrid.depth + Lz - 1u) / Lz);
  [self dispatchThreadgroups:Groups threadsPerThreadgroup:MTLSizeMake (Lx, Ly, Lz) gridThreads:threadsPerGrid];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
  (void)indirectBuffer;
  (void)indirectBufferOffset;
  (void)threadsPerThreadgroup;
  [_cmdBuf.adrenoDevice logGapOnce:"compute.indirectDispatch" detail:""];
}

- (void)updateFence:(id<MTLFence>)fence
{
  (void)fence;
}

- (void)waitForFence:(id<MTLFence>)fence
{
  (void)fence;
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
  (void)usage;
  [_cmdBuf retainResource:resource];
}

- (void)useResources:(const id<MTLResource> __unsafe_unretained *)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
{
  (void)usage;
  for (NSUInteger i = 0; i < count; ++i) {
    [_cmdBuf retainResource:resources[i]];
  }
}

- (void)useHeap:(id<MTLHeap>)heap
{
  (void)heap;
}

- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained *)heaps count:(NSUInteger)count
{
  (void)heaps;
  (void)count;
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
{
  (void)scope;
}

- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained *)resources count:(NSUInteger)count
{
  (void)resources;
  (void)count;
}

- (void)useResidencySet:(id)residencySet
{
  (void)residencySet;
}

- (void)useResidencySets:(const id __unsafe_unretained *)residencySets count:(NSUInteger)count
{
  (void)residencySets;
  (void)count;
}

- (void)barrierAfterQueueStages:(NSUInteger)afterStages beforeStages:(NSUInteger)beforeStages
{
  (void)afterStages;
  (void)beforeStages;
}

- (void)endEncoding
{
  [super endEncoding];
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_cmdBuf.adrenoDevice, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalRenderCommandEncoder
// ============================================================================

@implementation AcAdrenoMetalRenderCommandEncoder {
  AcAdrenoMetalCommandBuffer                 *_cmdBuf;
  uint64_t                                    _uniqueID;
  BOOL                                        _hasAttachment;
  AcAdreno::AcRenderPassDesc                  _passDesc;
  AcAdrenoMetalRenderPipelineState           *_pipeline;
  AcAdrenoMetalDepthStencilState             *_depthStencil;
  std::array<BoundBufferSlot, kMaxBindSlots>  _vsBuffers;
  std::array<BoundTextureSlot, kMaxBindSlots> _vsTextures;
  std::array<BoundSamplerSlot, kMaxBindSlots> _vsSamplers;
  std::array<BoundBufferSlot, kMaxBindSlots>  _fsBuffers;
  std::array<BoundTextureSlot, kMaxBindSlots> _fsTextures;
  std::array<BoundSamplerSlot, kMaxBindSlots> _fsSamplers;
  BOOL                                        _hasViewport;
  MTLViewport                                 _viewport;
  BOOL                                        _hasScissor;
  MTLScissorRect                              _scissor;
  MTLCullMode                                 _cullMode;
  MTLWinding                                  _frontWinding;
  float                                       _blendColor[4];
  uint8_t                                     _stencilRefFront;
  uint8_t                                     _stencilRefBack;
  BOOL                                        _pendingBarrier;
  std::vector<PendingResolveCopy>             _resolves;
  std::vector<AcAdrenoMetalTexture *>         _shadowSyncIn;
  std::vector<AcAdrenoMetalTexture *>         _shadowSyncOut;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLRenderCommandEncoderSPI");
}

- (instancetype)initWithCommandBuffer:(AcAdrenoMetalCommandBuffer *)commandBuffer
                           descriptor:(MTLRenderPassDescriptor *)descriptor
{
  self = [super initWithCommandBuffer:commandBuffer];
  if (self == nil) {
    return nil;
  }

  _cmdBuf       = commandBuffer;
  _uniqueID     = [commandBuffer.adrenoDevice nextEncoderUniqueID];
  _cullMode     = MTLCullModeNone;
  _frontWinding = MTLWindingClockwise;

  for (uint32_t rt = 0; rt < 4u; ++rt) {
    MTLRenderPassColorAttachmentDescriptor *Att = descriptor.colorAttachments[rt];
    if ((Att == nil) || (Att.texture == nil)) {
      continue;
    }
    AcAdrenoMetalTexture *Tex = static_cast<AcAdrenoMetalTexture *> (Att.texture);
    [_cmdBuf retainResource:Tex];
    if (Tex.isSharedCoherent) {
      [_cmdBuf trackBufferHandle:Tex.kmdHandle size:Tex.backingSize modified:YES];
    }
    if (Tex.usesAlignedShadow) {
      if (Att.loadAction == MTLLoadActionLoad) {
        if (std::find (_shadowSyncIn.begin (), _shadowSyncIn.end (), Tex) == _shadowSyncIn.end ()) {
          _shadowSyncIn.push_back (Tex);
        }
      }
      if (Att.storeAction != MTLStoreActionDontCare) {
        if (std::find (_shadowSyncOut.begin (), _shadowSyncOut.end (), Tex) == _shadowSyncOut.end ()) {
          _shadowSyncOut.push_back (Tex);
        }
      }
    }
    _hasAttachment = YES;
    if ((Att.resolveTexture != nil) && ((Att.storeAction == MTLStoreActionMultisampleResolve) ||
                                        (Att.storeAction == MTLStoreActionStoreAndMultisampleResolve))) {
      AcAdrenoMetalTexture *RTex = static_cast<AcAdrenoMetalTexture *> (Att.resolveTexture);
      [_cmdBuf retainResource:RTex];
      if (RTex.isSharedCoherent) {
        [_cmdBuf trackBufferHandle:RTex.kmdHandle size:RTex.backingSize modified:YES];
      }
      PendingResolveCopy Rc;
      Rc.Src      = Tex;
      Rc.SrcSlice = static_cast<uint32_t> (Att.slice + Att.depthPlane);
      Rc.SrcLevel = static_cast<uint32_t> (Att.level);
      Rc.Dst      = RTex;
      Rc.DstSlice = static_cast<uint32_t> (Att.resolveSlice + Att.resolveDepthPlane);
      Rc.DstLevel = static_cast<uint32_t> (Att.resolveLevel);
      _resolves.push_back (Rc);
    }

    AcAdreno::AcMipLevelInfo Mi = [Tex mipLevelInfo:Att.level];
    if ((Mi.Pitch & 63u) != 0u) {
      char Detail[64];
      std::snprintf (Detail, sizeof (Detail), "rt=%u bpr=%u %ux%u", rt, Mi.Pitch, Mi.Width, Mi.Height);
      [_cmdBuf.adrenoDevice logGapOnce:"rp.unalignedPitch" detail:Detail];
    }
    uint64_t SliceOff = [Tex byteOffsetForLevel:Att.level slice:(Att.slice + Att.depthPlane)];
    if (rt == 0u) {
      _passDesc.ColorGpuIova = Tex.gpuIova + SliceOff;
      _passDesc.Width        = Mi.Width;
      _passDesc.Height       = Mi.Height;
      _passDesc.BytesPerRow  = Mi.Pitch;
      _passDesc.ColorFormat  = Tex.adrenoFormat;
      _passDesc.SampleCount  = static_cast<uint32_t> (std::max<NSUInteger> (Tex.sampleCount, 1u));
      _passDesc.ClearColor   = (Att.loadAction == MTLLoadActionClear);
      _passDesc.ClearRgba[0] = static_cast<float> (Att.clearColor.red);
      _passDesc.ClearRgba[1] = static_cast<float> (Att.clearColor.green);
      _passDesc.ClearRgba[2] = static_cast<float> (Att.clearColor.blue);
      _passDesc.ClearRgba[3] = static_cast<float> (Att.clearColor.alpha);
    } else {
      AcAdreno::AcColorAttachmentDesc Extra;
      Extra.GpuIova      = Tex.gpuIova + SliceOff;
      Extra.Width        = Mi.Width;
      Extra.Height       = Mi.Height;
      Extra.BytesPerRow  = Mi.Pitch;
      Extra.Format       = Tex.adrenoFormat;
      Extra.SampleCount  = static_cast<uint32_t> (std::max<NSUInteger> (Tex.sampleCount, 1u));
      Extra.Clear        = (Att.loadAction == MTLLoadActionClear);
      Extra.ClearRgba[0] = static_cast<float> (Att.clearColor.red);
      Extra.ClearRgba[1] = static_cast<float> (Att.clearColor.green);
      Extra.ClearRgba[2] = static_cast<float> (Att.clearColor.blue);
      Extra.ClearRgba[3] = static_cast<float> (Att.clearColor.alpha);
      _passDesc.ExtraColorAttachments.push_back (Extra);
      if (_passDesc.Width == 0u) {
        _passDesc.Width  = Extra.Width;
        _passDesc.Height = Extra.Height;
      }
    }
  }

  MTLRenderPassDepthAttachmentDescriptor *DepthAtt = descriptor.depthAttachment;
  if ((DepthAtt != nil) && (DepthAtt.texture != nil)) {
    AcAdrenoMetalTexture *DTex = static_cast<AcAdrenoMetalTexture *> (DepthAtt.texture);
    [_cmdBuf retainResource:DTex];
    if (DTex.isSharedCoherent) {
      [_cmdBuf trackBufferHandle:DTex.kmdHandle size:DTex.backingSize modified:YES];
    }
    if (DTex.usesAlignedShadow) {
      if (DepthAtt.loadAction == MTLLoadActionLoad) {
        if (std::find (_shadowSyncIn.begin (), _shadowSyncIn.end (), DTex) == _shadowSyncIn.end ()) {
          _shadowSyncIn.push_back (DTex);
        }
      }
      if (DepthAtt.storeAction != MTLStoreActionDontCare) {
        if (std::find (_shadowSyncOut.begin (), _shadowSyncOut.end (), DTex) == _shadowSyncOut.end ()) {
          _shadowSyncOut.push_back (DTex);
        }
      }
    }
    _hasAttachment               = YES;
    AcAdreno::AcMipLevelInfo DMi = [DTex mipLevelInfo:DepthAtt.level];
    uint64_t DepthOff          = [DTex byteOffsetForLevel:DepthAtt.level slice:(DepthAtt.slice + DepthAtt.depthPlane)];
    _passDesc.DepthGpuIova     = DTex.gpuIova + DepthOff;
    _passDesc.DepthBytesPerRow = DMi.Pitch;
    _passDesc.DepthFormat      = DTex.adrenoFormat;
    _passDesc.ClearDepth       = (DepthAtt.loadAction == MTLLoadActionClear);
    _passDesc.ClearDepthVal    = static_cast<float> (DepthAtt.clearDepth);
    if (_passDesc.Width == 0u) {
      _passDesc.Width       = DMi.Width;
      _passDesc.Height      = DMi.Height;
      _passDesc.SampleCount = static_cast<uint32_t> (std::max<NSUInteger> (DTex.sampleCount, 1u));
    }
  }

  MTLRenderPassStencilAttachmentDescriptor *StencilAtt = descriptor.stencilAttachment;
  if ((StencilAtt != nil) && (StencilAtt.texture != nil)) {
    AcAdrenoMetalTexture *STex = static_cast<AcAdrenoMetalTexture *> (StencilAtt.texture);
    [_cmdBuf retainResource:STex];
    if (STex.isSharedCoherent) {
      [_cmdBuf trackBufferHandle:STex.kmdHandle size:STex.backingSize modified:YES];
    }
    if (STex.usesAlignedShadow) {
      if (StencilAtt.loadAction == MTLLoadActionLoad) {
        if (std::find (_shadowSyncIn.begin (), _shadowSyncIn.end (), STex) == _shadowSyncIn.end ()) {
          _shadowSyncIn.push_back (STex);
        }
      }
      if (StencilAtt.storeAction != MTLStoreActionDontCare) {
        if (std::find (_shadowSyncOut.begin (), _shadowSyncOut.end (), STex) == _shadowSyncOut.end ()) {
          _shadowSyncOut.push_back (STex);
        }
      }
    }
    _hasAttachment               = YES;
    _passDesc.ClearStencil       = (StencilAtt.loadAction == MTLLoadActionClear);
    _passDesc.ClearStencilVal    = static_cast<uint8_t> (StencilAtt.clearStencil & 0xFFu);
    AcAdreno::AcMipLevelInfo SMi = [STex mipLevelInfo:StencilAtt.level];
    uint64_t StencilOff  = [STex byteOffsetForLevel:StencilAtt.level slice:(StencilAtt.slice + StencilAtt.depthPlane)];
    uint64_t StencilIova = STex.gpuIova + StencilOff;
    if (StencilIova != _passDesc.DepthGpuIova) {
      _passDesc.StencilGpuIova     = StencilIova;
      _passDesc.StencilBytesPerRow = SMi.Pitch;
    }
    if (_passDesc.Width == 0u) {
      _passDesc.Width       = SMi.Width;
      _passDesc.Height      = SMi.Height;
      _passDesc.SampleCount = static_cast<uint32_t> (std::max<NSUInteger> (STex.sampleCount, 1u));
    }
  }
  if ((DepthAtt != nil) && (DepthAtt.resolveTexture != nil)) {
    [_cmdBuf.adrenoDevice logGapOnce:"rp.depthResolve" detail:""];
  }
  if ((StencilAtt != nil) && (StencilAtt.resolveTexture != nil)) {
    [_cmdBuf.adrenoDevice logGapOnce:"rp.stencilResolve" detail:""];
  }
  if (descriptor.renderTargetArrayLength > 1u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "layers=%lu",
                   static_cast<unsigned long> (descriptor.renderTargetArrayLength));
    [_cmdBuf.adrenoDevice logGapOnce:"rp.layered" detail:Detail];
  }
  return self;
}

- (NSUInteger)getType
{
  return 0u; // Render encoder
}

- (uint64_t)getDriverUniqueID
{
  return _uniqueID;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState
{
  _pipeline = static_cast<AcAdrenoMetalRenderPipelineState *> (pipelineState);
  [_cmdBuf retainResource:_pipeline];
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState
{
  _depthStencil = static_cast<AcAdrenoMetalDepthStencilState *> (depthStencilState);
  [_cmdBuf retainResource:_depthStencil];
}

- (void)setViewport:(MTLViewport)viewport
{
  _viewport    = viewport;
  _hasViewport = YES;
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count
{
  if (count > 1u) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.multiViewport" detail:""];
  }
  if ((viewports != nullptr) && (count > 0u)) {
    [self setViewport:viewports[0]];
  }
}

- (void)setScissorRect:(MTLScissorRect)rect
{
  _scissor    = rect;
  _hasScissor = YES;
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count
{
  if (count > 1u) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.multiScissor" detail:""];
  }
  if ((scissorRects != nullptr) && (count > 0u)) {
    [self setScissorRect:scissorRects[0]];
  }
}

- (void)setCullMode:(MTLCullMode)cullMode
{
  _cullMode = cullMode;
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding
{
  _frontWinding = frontFacingWinding;
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode
{
  if (fillMode != MTLTriangleFillModeFill) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.wireframe" detail:""];
  }
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp
{
  if ((depthBias != 0.0f) || (slopeScale != 0.0f) || (clamp != 0.0f)) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.depthBias" detail:""];
  }
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode
{
  if (depthClipMode != MTLDepthClipModeClip) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.depthClamp" detail:""];
  }
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha
{
  _blendColor[0] = red;
  _blendColor[1] = green;
  _blendColor[2] = blue;
  _blendColor[3] = alpha;
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue
{
  _stencilRefFront = static_cast<uint8_t> (referenceValue & 0xFFu);
  _stencilRefBack  = static_cast<uint8_t> (referenceValue & 0xFFu);
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue
{
  _stencilRefFront = static_cast<uint8_t> (frontReferenceValue & 0xFFu);
  _stencilRefBack  = static_cast<uint8_t> (backReferenceValue & 0xFFu);
}

- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset
{
  (void)offset;
  if (mode != MTLVisibilityResultModeDisabled) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.visResult" detail:""];
  }
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (buffer == nil) {
    _vsBuffers[index] = {};
    return;
  }
  AcAdrenoMetalBuffer *Buf = static_cast<AcAdrenoMetalBuffer *> (buffer);
  [_cmdBuf retainResource:Buf];
  if (Buf.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Buf.kmdHandle size:Buf.gpuBuffer.Size modified:NO];
  }
  uint32_t BaseSz   = static_cast<uint32_t> (std::min<uint64_t> (Buf.gpuBuffer.Size, 0xFFFFFFFFULL));
  uint32_t RemSz    = (offset < BaseSz) ? (BaseSz - static_cast<uint32_t> (offset)) : 0u;
  _vsBuffers[index] = {true, Buf.gpuIova, Buf.gpuIova + static_cast<uint64_t> (offset), BaseSz, RemSz};
}

- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
  if ((index < kMaxBindSlots) && _vsBuffers[index].Valid) {
    _vsBuffers[index].GpuIova = _vsBuffers[index].BaseIova + static_cast<uint64_t> (offset);
    _vsBuffers[index].SizeBytes =
      (offset < _vsBuffers[index].BaseSize) ? (_vsBuffers[index].BaseSize - static_cast<uint32_t> (offset)) : 0u;
  }
}

- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained *)buffers
                 offsets:(const NSUInteger *)offsets
               withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setVertexBuffer:buffers[i] offset:offsets[i] atIndex:(range.location + i)];
  }
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
  if ((index >= kMaxBindSlots) || (bytes == nullptr) || (length == 0u)) {
    return;
  }
  uint64_t Iova = 0ULL;
  if ([_cmdBuf uploadTransientBytes:bytes length:length outGpuIova:&Iova]) {
    uint32_t Len32    = static_cast<uint32_t> (length);
    _vsBuffers[index] = {true, Iova, Iova, Len32, Len32, false, 0u};
  }
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
  [self setVertexBuffer:buffer offset:offset atIndex:index];
  if ((index < kMaxBindSlots) && _vsBuffers[index].Valid && (stride != NSUIntegerMax)) {
    _vsBuffers[index].HasDynStride  = true;
    _vsBuffers[index].DynamicStride = static_cast<uint32_t> (stride);
  }
}

- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained *)buffers
                 offsets:(const NSUInteger *)offsets
        attributeStrides:(const NSUInteger *)strides
               withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    NSUInteger Stride = (strides != nullptr) ? strides[i] : NSUIntegerMax;
    [self setVertexBuffer:buffers[i] offset:offsets[i] attributeStride:Stride atIndex:(range.location + i)];
  }
}

- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
  [self setVertexBufferOffset:offset atIndex:index];
  if ((index < kMaxBindSlots) && _vsBuffers[index].Valid && (stride != NSUIntegerMax)) {
    _vsBuffers[index].HasDynStride  = true;
    _vsBuffers[index].DynamicStride = static_cast<uint32_t> (stride);
  }
}

- (void)setVertexBytes:(const void *)bytes
                length:(NSUInteger)length
       attributeStride:(NSUInteger)stride
               atIndex:(NSUInteger)index
{
  [self setVertexBytes:bytes length:length atIndex:index];
  if ((index < kMaxBindSlots) && _vsBuffers[index].Valid && (stride != NSUIntegerMax)) {
    _vsBuffers[index].HasDynStride  = true;
    _vsBuffers[index].DynamicStride = static_cast<uint32_t> (stride);
  }
}

- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (texture == nil) {
    _vsTextures[index] = {};
    return;
  }
  AcAdrenoMetalTexture *Tex = static_cast<AcAdrenoMetalTexture *> (texture);
  [_cmdBuf retainResource:Tex];
  if (Tex.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Tex.kmdHandle size:Tex.backingSize modified:NO];
  }
  if (Tex.usesAlignedShadow) {
    if (std::find (_shadowSyncIn.begin (), _shadowSyncIn.end (), Tex) == _shadowSyncIn.end ()) {
      _shadowSyncIn.push_back (Tex);
    }
  }
  _vsTextures[index] = MakeBoundTextureSlot (Tex);
}

- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained *)textures withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setVertexTexture:textures[i] atIndex:(range.location + i)];
  }
}

- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (sampler == nil) {
    _vsSamplers[index] = {};
    return;
  }
  AcAdrenoMetalSamplerState *Samp = static_cast<AcAdrenoMetalSamplerState *> (sampler);
  [_cmdBuf retainResource:Samp];
  AcAdreno::AcAirSamplerDesc Desc = Samp.samplerDesc;
  Desc.Slot                       = static_cast<uint32_t> (index);
  _vsSamplers[index]              = {true, Desc};
}

- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained *)samplers withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setVertexSamplerState:samplers[i] atIndex:(range.location + i)];
  }
}

- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index
{
  (void)lodMinClamp;
  (void)lodMaxClamp;
  [self setVertexSamplerState:sampler atIndex:index];
}

- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained *)samplers
                  lodMinClamps:(const float *)lodMinClamps
                  lodMaxClamps:(const float *)lodMaxClamps
                     withRange:(NSRange)range
{
  (void)lodMinClamps;
  (void)lodMaxClamps;
  [self setVertexSamplerStates:samplers withRange:range];
}

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (buffer == nil) {
    _fsBuffers[index] = {};
    return;
  }
  AcAdrenoMetalBuffer *Buf = static_cast<AcAdrenoMetalBuffer *> (buffer);
  [_cmdBuf retainResource:Buf];
  if (Buf.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Buf.kmdHandle size:Buf.gpuBuffer.Size modified:NO];
  }
  uint32_t BaseSz   = static_cast<uint32_t> (std::min<uint64_t> (Buf.gpuBuffer.Size, 0xFFFFFFFFULL));
  uint32_t RemSz    = (offset < BaseSz) ? (BaseSz - static_cast<uint32_t> (offset)) : 0u;
  _fsBuffers[index] = {true, Buf.gpuIova, Buf.gpuIova + static_cast<uint64_t> (offset), BaseSz, RemSz};
}

- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
  if ((index < kMaxBindSlots) && _fsBuffers[index].Valid) {
    _fsBuffers[index].GpuIova = _fsBuffers[index].BaseIova + static_cast<uint64_t> (offset);
    _fsBuffers[index].SizeBytes =
      (offset < _fsBuffers[index].BaseSize) ? (_fsBuffers[index].BaseSize - static_cast<uint32_t> (offset)) : 0u;
  }
}

- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained *)buffers
                   offsets:(const NSUInteger *)offsets
                 withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setFragmentBuffer:buffers[i] offset:offsets[i] atIndex:(range.location + i)];
  }
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
  if ((index >= kMaxBindSlots) || (bytes == nullptr) || (length == 0u)) {
    return;
  }
  uint64_t Iova = 0ULL;
  if ([_cmdBuf uploadTransientBytes:bytes length:length outGpuIova:&Iova]) {
    uint32_t Len32    = static_cast<uint32_t> (length);
    _fsBuffers[index] = {true, Iova, Iova, Len32, Len32};
  }
}

- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (texture == nil) {
    _fsTextures[index] = {};
    return;
  }
  AcAdrenoMetalTexture *Tex = static_cast<AcAdrenoMetalTexture *> (texture);
  [_cmdBuf retainResource:Tex];
  if (Tex.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Tex.kmdHandle size:Tex.backingSize modified:NO];
  }
  if (Tex.usesAlignedShadow) {
    if (std::find (_shadowSyncIn.begin (), _shadowSyncIn.end (), Tex) == _shadowSyncIn.end ()) {
      _shadowSyncIn.push_back (Tex);
    }
  }
  _fsTextures[index] = MakeBoundTextureSlot (Tex);
}

- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained *)textures withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setFragmentTexture:textures[i] atIndex:(range.location + i)];
  }
}

- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
  if (index >= kMaxBindSlots) {
    return;
  }
  if (sampler == nil) {
    _fsSamplers[index] = {};
    return;
  }
  AcAdrenoMetalSamplerState *Samp = static_cast<AcAdrenoMetalSamplerState *> (sampler);
  [_cmdBuf retainResource:Samp];
  AcAdreno::AcAirSamplerDesc Desc = Samp.samplerDesc;
  Desc.Slot                       = static_cast<uint32_t> (index);
  _fsSamplers[index]              = {true, Desc};
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained *)samplers withRange:(NSRange)range
{
  for (NSUInteger i = 0; i < range.length; ++i) {
    [self setFragmentSamplerState:samplers[i] atIndex:(range.location + i)];
  }
}

- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler
                    lodMinClamp:(float)lodMinClamp
                    lodMaxClamp:(float)lodMaxClamp
                        atIndex:(NSUInteger)index
{
  (void)lodMinClamp;
  (void)lodMaxClamp;
  [self setFragmentSamplerState:sampler atIndex:index];
}

- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained *)samplers
                    lodMinClamps:(const float *)lodMinClamps
                    lodMaxClamps:(const float *)lodMaxClamps
                       withRange:(NSRange)range
{
  (void)lodMinClamps;
  (void)lodMaxClamps;
  [self setFragmentSamplerStates:samplers withRange:range];
}

- (AcAdreno::AcDrawDesc)buildCurrentDrawBase:(MTLPrimitiveType)primitiveType
{
  AcAdreno::AcDrawDesc Draw;
  Draw.VertexShader      = _pipeline.vertexShader.get ();
  Draw.FragmentShader    = _pipeline.fragmentShader.get ();
  Draw.PrimitiveType     = MtlPrimToAc (primitiveType);
  Draw.BlendEnable       = _pipeline.blendEnable ? true : false;
  Draw.WriteMask         = _pipeline.writeMask;
  Draw.HasFullBlendState = true;
  for (uint32_t rt = 0; rt < 4u; ++rt) {
    Draw.BlendAttachments[rt] = [_pipeline blendAttachmentAtIndex:rt];
  }
  std::memcpy (Draw.BlendColor, _blendColor, sizeof (Draw.BlendColor));
  Draw.VertexAttrs   = _pipeline.vertexAttrs;
  Draw.VertexLayouts = _pipeline.vertexLayouts;
  for (uint32_t i = 0; i < kMaxBindSlots; ++i) {
    if (_vsBuffers[i].Valid && _vsBuffers[i].HasDynStride) {
      bool Found = false;
      for (auto &L : Draw.VertexLayouts) {
        if (L.BufferIndex == i) {
          L.Stride = _vsBuffers[i].DynamicStride;
          Found    = true;
          break;
        }
      }
      if (!Found) {
        AcAdreno::AcVertexLayoutDesc L;
        L.BufferIndex = i;
        L.Stride      = _vsBuffers[i].DynamicStride;
        L.Instanced   = false;
        L.StepRate    = 1u;
        Draw.VertexLayouts.push_back (L);
      }
    }
  }
  if (_depthStencil != nil) {
    Draw.DepthStencil = _depthStencil.depthStencilDesc;
  }
  Draw.DepthStencil.StencilRefFront = _stencilRefFront;
  Draw.DepthStencil.StencilRefBack  = _stencilRefBack;
  Draw.BarrierBefore                = _pendingBarrier ? true : false;
  _pendingBarrier                   = NO;
  Draw.CullMode                     = MtlCullToAc (_cullMode);
  Draw.FrontFaceCCW                 = (_frontWinding == MTLWindingCounterClockwise);

  if (_hasViewport) {
    Draw.HasViewport   = true;
    Draw.ViewportX     = static_cast<float> (_viewport.originX);
    Draw.ViewportY     = static_cast<float> (_viewport.originY);
    Draw.ViewportW     = static_cast<float> (_viewport.width);
    Draw.ViewportH     = static_cast<float> (_viewport.height);
    Draw.ViewportZNear = static_cast<float> (_viewport.znear);
    Draw.ViewportZFar  = static_cast<float> (_viewport.zfar);
  }
  if (_hasScissor) {
    Draw.HasScissor = true;
    Draw.ScissorX   = static_cast<uint32_t> (_scissor.x);
    Draw.ScissorY   = static_cast<uint32_t> (_scissor.y);
    Draw.ScissorW   = static_cast<uint32_t> (_scissor.width);
    Draw.ScissorH   = static_cast<uint32_t> (_scissor.height);
  }

  for (uint32_t i = 0; i < kMaxBindSlots; ++i) {
    if (_vsBuffers[i].Valid) {
      Draw.VsBuffers.push_back ({i, _vsBuffers[i].GpuIova, _vsBuffers[i].SizeBytes});
    }
    if (_vsTextures[i].Valid) {
      Draw.VsTextures.push_back (ToTextureBinding (i, _vsTextures[i]));
    }
    if (_vsSamplers[i].Valid) {
      Draw.VsSamplers.push_back (_vsSamplers[i].Desc);
    }
    if (_fsBuffers[i].Valid) {
      Draw.FsBuffers.push_back ({i, _fsBuffers[i].GpuIova, _fsBuffers[i].SizeBytes});
    }
    if (_fsTextures[i].Valid) {
      Draw.FsTextures.push_back (ToTextureBinding (i, _fsTextures[i]));
    }
    if (_fsSamplers[i].Valid) {
      Draw.FsSamplers.push_back (_fsSamplers[i].Desc);
    }
  }
  return Draw;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance
{
  if ((_pipeline == nil) || !_pipeline.vertexShader || (vertexCount == 0u) || (instanceCount == 0u)) {
    return;
  }
  AcAdreno::AcDrawDesc Draw = [self buildCurrentDrawBase:primitiveType];
  Draw.FirstVertex          = static_cast<uint32_t> (vertexStart);
  Draw.VertexCount          = static_cast<uint32_t> (vertexCount);
  Draw.InstanceCount        = static_cast<uint32_t> (instanceCount);
  Draw.BaseInstance         = static_cast<uint32_t> (baseInstance);
  _passDesc.Draws.push_back (std::move (Draw));
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
{
  [self drawPrimitives:primitiveType
           vertexStart:vertexStart
           vertexCount:vertexCount
         instanceCount:instanceCount
          baseInstance:0u];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
{
  [self drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:1u baseInstance:0u];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance
{
  if ((_pipeline == nil) || !_pipeline.vertexShader || (indexBuffer == nil) || (indexCount == 0u) ||
      (instanceCount == 0u)) {
    return;
  }
  AcAdrenoMetalBuffer *IdxBuf = static_cast<AcAdrenoMetalBuffer *> (indexBuffer);
  [_cmdBuf retainResource:IdxBuf];
  if (IdxBuf.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:IdxBuf.kmdHandle size:IdxBuf.gpuBuffer.Size modified:NO];
  }

  AcAdreno::AcDrawDesc Draw = [self buildCurrentDrawBase:primitiveType];
  Draw.Indexed              = true;
  Draw.IndexTypeU32         = (indexType == MTLIndexTypeUInt32);
  Draw.IndexGpuIova         = IdxBuf.gpuIova + static_cast<uint64_t> (indexBufferOffset);
  Draw.IndexCount           = static_cast<uint32_t> (indexCount);
  Draw.FirstVertex          = static_cast<uint32_t> (baseVertex);
  Draw.InstanceCount        = static_cast<uint32_t> (instanceCount);
  Draw.BaseInstance         = static_cast<uint32_t> (baseInstance);
  _passDesc.Draws.push_back (std::move (Draw));
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
{
  [self drawIndexedPrimitives:primitiveType
                   indexCount:indexCount
                    indexType:indexType
                  indexBuffer:indexBuffer
            indexBufferOffset:indexBufferOffset
                instanceCount:instanceCount
                   baseVertex:0
                 baseInstance:0u];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
{
  [self drawIndexedPrimitives:primitiveType
                   indexCount:indexCount
                    indexType:indexType
                  indexBuffer:indexBuffer
            indexBufferOffset:indexBufferOffset
                instanceCount:1u
                   baseVertex:0
                 baseInstance:0u];
}

- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages
{
  (void)fence;
  (void)stages;
}

- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages
{
  (void)fence;
  (void)stages;
  _pendingBarrier = YES;
}

- (void)textureBarrier
{
  _pendingBarrier = YES;
}

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before
{
  (void)scope;
  (void)after;
  (void)before;
  _pendingBarrier = YES;
}

- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained *)resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before
{
  (void)resources;
  (void)count;
  (void)after;
  (void)before;
  _pendingBarrier = YES;
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
  (void)usage;
  [_cmdBuf retainResource:resource];
}

- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages
{
  (void)usage;
  (void)stages;
  [_cmdBuf retainResource:resource];
}

- (void)useResources:(const id<MTLResource> __unsafe_unretained *)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
{
  (void)usage;
  for (NSUInteger i = 0; i < count; ++i) {
    [_cmdBuf retainResource:resources[i]];
  }
}

- (void)useResources:(const id<MTLResource> __unsafe_unretained *)resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
              stages:(MTLRenderStages)stages
{
  (void)usage;
  (void)stages;
  for (NSUInteger i = 0; i < count; ++i) {
    [_cmdBuf retainResource:resources[i]];
  }
}

- (void)useResidencySet:(id)residencySet
{
  (void)residencySet;
}

- (void)useResidencySets:(const id __unsafe_unretained *)residencySets count:(NSUInteger)count
{
  (void)residencySets;
  (void)count;
}

- (void)barrierAfterQueueStages:(NSUInteger)afterStages beforeStages:(NSUInteger)beforeStages
{
  (void)afterStages;
  (void)beforeStages;
  _pendingBarrier = YES;
}

- (void)setColorAttachmentMap:(id)mapping
{
  if (mapping != nil) {
    [_cmdBuf.adrenoDevice logGapOnce:"render.colorAttMap" detail:""];
  }
}

- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
{
  (void)texture;
}

- (void)invalidateCompressedTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
  (void)texture;
  (void)slice;
  (void)level;
}

- (void)endEncoding
{
  bool AnyClear = _passDesc.ClearColor || _passDesc.ClearDepth || _passDesc.ClearStencil;
  for (const auto &Extra : _passDesc.ExtraColorAttachments) {
    if (Extra.Clear) {
      AnyClear = true;
      break;
    }
  }
  if (_hasAttachment && (AnyClear || !_passDesc.Draws.empty ())) {
    for (AcAdrenoMetalTexture *Tex : _shadowSyncIn) {
      [Tex appendSyncShadowToGpu:_cmdBuf];
    }
    AcAdreno::AcCommandPoolEntry *PoolEntry = [_cmdBuf ensureCommandPool];
    if (PoolEntry != nullptr) {
      _passDesc.ScratchTsIova = PoolEntry->ScratchTs.GpuIova;
      AcAdreno::AcPm4Stream Pm4;
      std::string           Err;
      if (AcAdreno::EmitSysmemRenderPass (Pm4, PoolEntry->Pool, _passDesc, &Err)) {
        AcAdreno::AcPoolSlice Ib;
        if (Pm4.UploadToPool (PoolEntry->Pool, &Ib)) {
          AcAdreno::AcCommandOp Op;
          Op.Kind     = AcAdreno::AcCommandOpKind::GpuIb;
          Op.IbIova   = Ib.GpuIova;
          Op.IbDwords = Pm4.Count ();
          [_cmdBuf appendCommandOp:Op];
        }
      } else {
        NSLog (@"AcAdrenoMetalRenderCommandEncoder: EmitSysmemRenderPass failed: %s", Err.c_str ());
        [_cmdBuf.adrenoDevice logGapOnce:"render.emitFail" detail:Err.c_str ()];
      }
    }
    for (AcAdrenoMetalTexture *Tex : _shadowSyncOut) {
      [Tex appendSyncShadowFromGpu:_cmdBuf];
    }
  }
  for (const auto &Rc : _resolves) {
    if ((Rc.Src == nil) || (Rc.Dst == nil)) {
      continue;
    }
    AcAdreno::AcMipLevelInfo SMi    = [Rc.Src mipLevelInfo:Rc.SrcLevel];
    AcAdreno::AcMipLevelInfo DMi    = [Rc.Dst mipLevelInfo:Rc.DstLevel];
    uint64_t                 SrcOff = [Rc.Src byteOffsetForLevel:Rc.SrcLevel slice:Rc.SrcSlice];
    uint64_t                 DstOff = [Rc.Dst byteOffsetForLevel:Rc.DstLevel slice:Rc.DstSlice];
    uint32_t                 CopyW  = std::min (SMi.Width, DMi.Width);
    uint32_t                 CopyH  = std::min (SMi.Height, DMi.Height);
    if ((CopyW == 0u) || (CopyH == 0u)) {
      continue;
    }
    uint32_t SrcBpp        = AcAdreno::AcPixelFormatBytesPerPixel (Rc.Src.adrenoFormat);
    uint32_t DstBpp        = AcAdreno::AcPixelFormatBytesPerPixel (Rc.Dst.adrenoFormat);
    bool     IsMsaaResolve = (Rc.Src.sampleCount > 1u) && (Rc.Dst.sampleCount == 1u);
    bool     FmtOk         = IsMsaaResolve ? ((SrcBpp >= 1u) && (SrcBpp <= 8u) && (DstBpp >= 1u) && (DstBpp <= 8u))
                                           : ((SrcBpp == 4u) && (DstBpp == 4u));
    bool     PitchOk       = ((SMi.Pitch & 63u) == 0u) && ((DMi.Pitch & 63u) == 0u);
    bool     CanUseA2d     = PitchOk && (Rc.Src.gpuIova != 0ULL) && (Rc.Dst.gpuIova != 0ULL) && FmtOk;
    if (CanUseA2d) {
      AcAdreno::AcCommandPoolEntry *PoolEntry = [_cmdBuf ensureCommandPool];
      if (PoolEntry != nullptr) {
        AcAdreno::AcBlit2DCopyDesc Desc;
        Desc.SrcGpuIova     = Rc.Src.gpuIova + SrcOff;
        Desc.SrcWidth       = SMi.Width;
        Desc.SrcHeight      = SMi.Height;
        Desc.SrcBytesPerRow = SMi.Pitch;
        Desc.SrcFormat      = Rc.Src.adrenoFormat;
        Desc.SrcSampleCount = static_cast<uint32_t> (std::max<NSUInteger> (Rc.Src.sampleCount, 1u));
        Desc.DstGpuIova     = Rc.Dst.gpuIova + DstOff;
        Desc.DstWidth       = DMi.Width;
        Desc.DstHeight      = DMi.Height;
        Desc.DstBytesPerRow = DMi.Pitch;
        Desc.DstFormat      = Rc.Dst.adrenoFormat;
        Desc.DstSampleCount = static_cast<uint32_t> (std::max<NSUInteger> (Rc.Dst.sampleCount, 1u));
        Desc.CopyWidth      = CopyW;
        Desc.CopyHeight     = CopyH;
        Desc.ScratchTsIova  = PoolEntry->ScratchTs.GpuIova;
        AcAdreno::AcPm4Stream Pm4;
        std::string           Err;
        if (AcAdreno::EmitA2dTextureCopy (Pm4, Desc, &Err)) {
          AcAdreno::AcPoolSlice Ib;
          if (Pm4.UploadToPool (PoolEntry->Pool, &Ib)) {
            AcAdreno::AcCommandOp Op;
            Op.Kind     = AcAdreno::AcCommandOpKind::GpuIb;
            Op.IbIova   = Ib.GpuIova;
            Op.IbDwords = Pm4.Count ();
            [_cmdBuf appendCommandOp:Op];
            if (Rc.Dst.usesAlignedShadow) {
              [Rc.Dst appendSyncShadowFromGpu:_cmdBuf];
            }
            continue;
          }
        }
      }
    }
    AcAdreno::AcCommandOp Op;
    Op.Kind        = AcAdreno::AcCommandOpKind::HostCopyTexture;
    Op.SrcHandle   = Rc.Src.usesAlignedShadow ? 0u : Rc.Src.hostKmdHandle;
    Op.SrcCpuPtr   = Rc.Src.hostCpuPtr;
    Op.SrcSize     = Rc.Src.hostBackingSize;
    Op.SrcOffset   = Rc.Src.usesAlignedShadow ? 0ULL : SrcOff;
    Op.SrcRowBytes = [Rc.Src hostPitchForLevel:Rc.SrcLevel];
    Op.SrcSurface  = Rc.Src.iosurface;
    Op.SrcPlane    = static_cast<uint32_t> (Rc.Src.iosurfacePlane);
    Op.DstHandle   = Rc.Dst.usesAlignedShadow ? 0u : Rc.Dst.hostKmdHandle;
    Op.DstCpuPtr   = Rc.Dst.hostCpuPtr;
    Op.DstSize     = Rc.Dst.hostBackingSize;
    Op.DstOffset   = Rc.Dst.usesAlignedShadow ? 0ULL : DstOff;
    Op.DstRowBytes = [Rc.Dst hostPitchForLevel:Rc.DstLevel];
    Op.DstSurface  = Rc.Dst.iosurface;
    Op.DstPlane    = static_cast<uint32_t> (Rc.Dst.iosurfacePlane);
    Op.CopyWidth   = CopyW;
    Op.CopyHeight  = CopyH;
    Op.Bpp         = AcAdreno::AcPixelFormatBytesPerPixel (Rc.Src.adrenoFormat);
    [_cmdBuf appendCommandOp:Op];
  }
  [super endEncoding];
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_cmdBuf.adrenoDevice, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalBlitCommandEncoder
// ============================================================================

@implementation AcAdrenoMetalBlitCommandEncoder {
  AcAdrenoMetalCommandBuffer *_cmdBuf;
  uint64_t                    _uniqueID;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLBlitCommandEncoderSPI");
}

- (instancetype)initWithCommandBuffer:(AcAdrenoMetalCommandBuffer *)commandBuffer
{
  self = [super initWithCommandBuffer:commandBuffer];
  if (self == nil) {
    return nil;
  }
  _cmdBuf   = commandBuffer;
  _uniqueID = [commandBuffer.adrenoDevice nextEncoderUniqueID];
  return self;
}

- (NSUInteger)getType
{
  return 2u; // Blit encoder
}

- (uint64_t)getDriverUniqueID
{
  return _uniqueID;
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value
{
  if ((buffer == nil) || (range.length == 0u)) {
    return;
  }
  AcAdrenoMetalBuffer *Buf = static_cast<AcAdrenoMetalBuffer *> (buffer);
  [_cmdBuf retainResource:Buf];
  if (Buf.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Buf.kmdHandle size:Buf.gpuBuffer.Size modified:YES];
  }

  AcAdreno::AcCommandOp Op;
  Op.Kind      = AcAdreno::AcCommandOpKind::HostFillBuffer;
  Op.DstHandle = Buf.kmdHandle;
  Op.DstCpuPtr = Buf.gpuBuffer.CpuPtr;
  Op.DstSize   = Buf.gpuBuffer.Size;
  Op.DstOffset = static_cast<uint64_t> (range.location);
  Op.CopyBytes = static_cast<uint64_t> (range.length);
  Op.FillValue = value;
  [_cmdBuf appendCommandOp:Op];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern4
{
  if ((buffer == nil) || (range.length == 0u)) {
    return;
  }
  AcAdrenoMetalBuffer *Buf = static_cast<AcAdrenoMetalBuffer *> (buffer);
  [_cmdBuf retainResource:Buf];
  if (Buf.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Buf.kmdHandle size:Buf.gpuBuffer.Size modified:YES];
  }

  AcAdreno::AcCommandOp Op;
  Op.Kind         = AcAdreno::AcCommandOpKind::HostFillBuffer4;
  Op.DstHandle    = Buf.kmdHandle;
  Op.DstCpuPtr    = Buf.gpuBuffer.CpuPtr;
  Op.DstSize      = Buf.gpuBuffer.Size;
  Op.DstOffset    = static_cast<uint64_t> (range.location);
  Op.CopyBytes    = static_cast<uint64_t> (range.length);
  Op.FillPattern4 = pattern4;
  [_cmdBuf appendCommandOp:Op];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size
{
  if ((sourceBuffer == nil) || (destinationBuffer == nil) || (size == 0u)) {
    return;
  }
  AcAdrenoMetalBuffer *Src = static_cast<AcAdrenoMetalBuffer *> (sourceBuffer);
  AcAdrenoMetalBuffer *Dst = static_cast<AcAdrenoMetalBuffer *> (destinationBuffer);
  [_cmdBuf retainResource:Src];
  [_cmdBuf retainResource:Dst];
  if (Src.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Src.kmdHandle size:Src.gpuBuffer.Size modified:NO];
  }
  if (Dst.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Dst.kmdHandle size:Dst.gpuBuffer.Size modified:YES];
  }

  AcAdreno::AcCommandOp Op;
  Op.Kind      = AcAdreno::AcCommandOpKind::HostCopyBuffer;
  Op.SrcHandle = Src.kmdHandle;
  Op.SrcCpuPtr = Src.gpuBuffer.CpuPtr;
  Op.SrcSize   = Src.gpuBuffer.Size;
  Op.SrcOffset = static_cast<uint64_t> (sourceOffset);
  Op.DstHandle = Dst.kmdHandle;
  Op.DstCpuPtr = Dst.gpuBuffer.CpuPtr;
  Op.DstSize   = Dst.gpuBuffer.Size;
  Op.DstOffset = static_cast<uint64_t> (destinationOffset);
  Op.CopyBytes = static_cast<uint64_t> (size);
  [_cmdBuf appendCommandOp:Op];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
{
  if ((sourceTexture == nil) || (destinationTexture == nil) || (sourceSize.width == 0u) || (sourceSize.height == 0u)) {
    return;
  }

  AcAdrenoMetalTexture *Src = static_cast<AcAdrenoMetalTexture *> (sourceTexture);
  AcAdrenoMetalTexture *Dst = static_cast<AcAdrenoMetalTexture *> (destinationTexture);
  [_cmdBuf retainResource:Src];
  [_cmdBuf retainResource:Dst];
  if (Src.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Src.kmdHandle size:Src.backingSize modified:NO];
  }
  if (Dst.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Dst.kmdHandle size:Dst.backingSize modified:YES];
  }

  AcAdreno::AcMipLevelInfo SMi         = [Src mipLevelInfo:sourceLevel];
  AcAdreno::AcMipLevelInfo DMi         = [Dst mipLevelInfo:destinationLevel];
  NSUInteger               DepthCount  = std::max<NSUInteger> (sourceSize.depth, 1u);
  uint64_t                 SrcSliceOff = [Src byteOffsetForLevel:sourceLevel slice:(sourceSlice + sourceOrigin.z)];
  uint64_t DstSliceOff = [Dst byteOffsetForLevel:destinationLevel slice:(destinationSlice + destinationOrigin.z)];
  uint64_t SrcZStride  = (Src.textureType == MTLTextureType3D) ? SMi.Size0 : Src.bytesPerImage;
  uint64_t DstZStride  = (Dst.textureType == MTLTextureType3D) ? DMi.Size0 : Dst.bytesPerImage;

  // Prefer hardware A2D 2D copy for single-plane 64B-aligned 32-bit surfaces.
  bool CanUseA2d = (DepthCount == 1u) && ((SMi.Pitch & 63u) == 0u) && ((DMi.Pitch & 63u) == 0u) &&
                   (Src.gpuIova != 0ULL) && (Dst.gpuIova != 0ULL) &&
                   (AcAdreno::AcPixelFormatBytesPerPixel (Src.adrenoFormat) == 4u) &&
                   (AcAdreno::AcPixelFormatBytesPerPixel (Dst.adrenoFormat) == 4u);
  if (CanUseA2d) {
    AcAdreno::AcCommandPoolEntry *PoolEntry = [_cmdBuf ensureCommandPool];
    if (PoolEntry != nullptr) {
      AcAdreno::AcBlit2DCopyDesc Desc;
      Desc.SrcGpuIova     = Src.gpuIova + SrcSliceOff;
      Desc.SrcWidth       = SMi.Width;
      Desc.SrcHeight      = SMi.Height;
      Desc.SrcBytesPerRow = SMi.Pitch;
      Desc.SrcFormat      = Src.adrenoFormat;
      Desc.SrcSampleCount = static_cast<uint32_t> (std::max<NSUInteger> (Src.sampleCount, 1u));
      Desc.SrcX           = static_cast<uint32_t> (sourceOrigin.x);
      Desc.SrcY           = static_cast<uint32_t> (sourceOrigin.y);
      Desc.DstGpuIova     = Dst.gpuIova + DstSliceOff;
      Desc.DstWidth       = DMi.Width;
      Desc.DstHeight      = DMi.Height;
      Desc.DstBytesPerRow = DMi.Pitch;
      Desc.DstFormat      = Dst.adrenoFormat;
      Desc.DstSampleCount = static_cast<uint32_t> (std::max<NSUInteger> (Dst.sampleCount, 1u));
      Desc.DstX           = static_cast<uint32_t> (destinationOrigin.x);
      Desc.DstY           = static_cast<uint32_t> (destinationOrigin.y);
      Desc.CopyWidth      = static_cast<uint32_t> (sourceSize.width);
      Desc.CopyHeight     = static_cast<uint32_t> (sourceSize.height);
      Desc.ScratchTsIova  = PoolEntry->ScratchTs.GpuIova;

      AcAdreno::AcPm4Stream Pm4;
      std::string           Err;
      if (AcAdreno::EmitA2dTextureCopy (Pm4, Desc, &Err)) {
        AcAdreno::AcPoolSlice Ib;
        if (Pm4.UploadToPool (PoolEntry->Pool, &Ib)) {
          if (Src.usesAlignedShadow) {
            [Src appendSyncShadowToGpu:_cmdBuf];
          }
          AcAdreno::AcCommandOp Op;
          Op.Kind     = AcAdreno::AcCommandOpKind::GpuIb;
          Op.IbIova   = Ib.GpuIova;
          Op.IbDwords = Pm4.Count ();
          [_cmdBuf appendCommandOp:Op];
          if (Dst.usesAlignedShadow) {
            [Dst appendSyncShadowFromGpu:_cmdBuf];
          }
          return;
        }
      }
    }
  }

  if (Src.adrenoFormat != Dst.adrenoFormat) {
    char Detail[64];
    std::snprintf (Detail, sizeof (Detail), "src=%lu dst=%lu", static_cast<unsigned long> (Src.pixelFormat),
                   static_cast<unsigned long> (Dst.pixelFormat));
    [_cmdBuf.adrenoDevice logGapOnce:"blit.hostFormatMismatch" detail:Detail];
  }
  uint32_t Bpp         = AcAdreno::AcPixelFormatBytesPerPixel (Src.adrenoFormat);
  uint32_t SrcHostRow  = [Src hostPitchForLevel:sourceLevel];
  uint32_t DstHostRow  = [Dst hostPitchForLevel:destinationLevel];
  uint64_t SrcHostBase = Src.usesAlignedShadow ? 0ULL : SrcSliceOff;
  uint64_t DstHostBase = Dst.usesAlignedShadow ? 0ULL : DstSliceOff;
  for (NSUInteger z = 0; z < DepthCount; ++z) {
    AcAdreno::AcCommandOp Op;
    Op.Kind        = AcAdreno::AcCommandOpKind::HostCopyTexture;
    Op.SrcHandle   = Src.usesAlignedShadow ? ((Src.iosurface != nullptr) ? 0u : Src.hostKmdHandle) : Src.hostKmdHandle;
    Op.SrcCpuPtr   = Src.hostCpuPtr;
    Op.SrcSize     = Src.hostBackingSize;
    Op.SrcOffset   = SrcHostBase + static_cast<uint64_t> (z) * SrcZStride +
                     static_cast<uint64_t> (sourceOrigin.y) * SrcHostRow + static_cast<uint64_t> (sourceOrigin.x) * Bpp;
    Op.SrcRowBytes = SrcHostRow;
    Op.SrcSurface  = Src.iosurface;
    Op.SrcPlane    = static_cast<uint32_t> (Src.iosurfacePlane);
    Op.DstHandle   = Dst.usesAlignedShadow ? ((Dst.iosurface != nullptr) ? 0u : Dst.hostKmdHandle) : Dst.hostKmdHandle;
    Op.DstCpuPtr   = Dst.hostCpuPtr;
    Op.DstSize     = Dst.hostBackingSize;
    Op.DstOffset   = DstHostBase + static_cast<uint64_t> (z) * DstZStride +
                     static_cast<uint64_t> (destinationOrigin.y) * DstHostRow +
                     static_cast<uint64_t> (destinationOrigin.x) * Bpp;
    Op.DstRowBytes = DstHostRow;
    Op.DstSurface  = Dst.iosurface;
    Op.DstPlane    = static_cast<uint32_t> (Dst.iosurfacePlane);
    Op.CopyWidth   = static_cast<uint32_t> (sourceSize.width);
    Op.CopyHeight  = static_cast<uint32_t> (sourceSize.height);
    Op.Bpp         = Bpp;
    [_cmdBuf appendCommandOp:Op];
  }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount
{
  if ((sourceTexture == nil) || (destinationTexture == nil) || (sliceCount == 0u) || (levelCount == 0u)) {
    return;
  }
  AcAdrenoMetalTexture *Src = static_cast<AcAdrenoMetalTexture *> (sourceTexture);
  AcAdrenoMetalTexture *Dst = static_cast<AcAdrenoMetalTexture *> (destinationTexture);
  for (NSUInteger l = 0; l < levelCount; ++l) {
    AcAdreno::AcMipLevelInfo SMi = [Src mipLevelInfo:(sourceLevel + l)];
    AcAdreno::AcMipLevelInfo DMi = [Dst mipLevelInfo:(destinationLevel + l)];
    MTLSize                  Sz =
      MTLSizeMake (std::min (SMi.Width, DMi.Width), std::min (SMi.Height, DMi.Height), std::min (SMi.Depth, DMi.Depth));
    for (NSUInteger s = 0; s < sliceCount; ++s) {
      [self copyFromTexture:sourceTexture
                sourceSlice:(sourceSlice + s)
                sourceLevel:(sourceLevel + l)
               sourceOrigin:MTLOriginMake (0u, 0u, 0u)
                 sourceSize:Sz
                  toTexture:destinationTexture
           destinationSlice:(destinationSlice + s)
           destinationLevel:(destinationLevel + l)
          destinationOrigin:MTLOriginMake (0u, 0u, 0u)];
    }
  }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture
{
  if ((sourceTexture == nil) || (destinationTexture == nil)) {
    return;
  }
  MTLSize Sz = MTLSizeMake (std::min (sourceTexture.width, destinationTexture.width),
                            std::min (sourceTexture.height, destinationTexture.height), 1u);
  [self copyFromTexture:sourceTexture
            sourceSlice:0u
            sourceLevel:0u
           sourceOrigin:MTLOriginMake (0u, 0u, 0u)
             sourceSize:Sz
              toTexture:destinationTexture
       destinationSlice:0u
       destinationLevel:0u
      destinationOrigin:MTLOriginMake (0u, 0u, 0u)];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
{
  if ((sourceBuffer == nil) || (destinationTexture == nil) || (sourceSize.width == 0u) || (sourceSize.height == 0u)) {
    return;
  }

  AcAdrenoMetalBuffer  *Src = static_cast<AcAdrenoMetalBuffer *> (sourceBuffer);
  AcAdrenoMetalTexture *Dst = static_cast<AcAdrenoMetalTexture *> (destinationTexture);
  [_cmdBuf retainResource:Src];
  [_cmdBuf retainResource:Dst];
  if (Src.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Src.kmdHandle size:Src.gpuBuffer.Size modified:NO];
  }
  if (Dst.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Dst.kmdHandle size:Dst.backingSize modified:YES];
  }

  AcAdreno::AcMipLevelInfo DMi    = [Dst mipLevelInfo:destinationLevel];
  uint32_t                 Bpp    = AcAdreno::AcPixelFormatBytesPerPixel (Dst.adrenoFormat);
  uint32_t                 SrcRow = (sourceBytesPerRow > 0u) ? static_cast<uint32_t> (sourceBytesPerRow)
                                                             : static_cast<uint32_t> (sourceSize.width * Bpp);
  uint64_t                 SrcImg = (sourceBytesPerImage > 0u) ? static_cast<uint64_t> (sourceBytesPerImage)
                                                               : (static_cast<uint64_t> (SrcRow) * sourceSize.height);
  NSUInteger               DepthCount = std::max<NSUInteger> (sourceSize.depth, 1u);
  uint64_t DstBaseOff = [Dst byteOffsetForLevel:destinationLevel slice:(destinationSlice + destinationOrigin.z)];
  uint64_t DstZStride = (Dst.textureType == MTLTextureType3D) ? DMi.Size0 : Dst.bytesPerImage;

  uint32_t DstHostRow  = [Dst hostPitchForLevel:destinationLevel];
  uint64_t DstHostBase = Dst.usesAlignedShadow ? 0ULL : DstBaseOff;
  for (NSUInteger z = 0; z < DepthCount; ++z) {
    AcAdreno::AcCommandOp Op;
    Op.Kind        = AcAdreno::AcCommandOpKind::HostCopyBufferToTexture;
    Op.SrcHandle   = Src.kmdHandle;
    Op.SrcCpuPtr   = Src.gpuBuffer.CpuPtr;
    Op.SrcSize     = Src.gpuBuffer.Size;
    Op.SrcOffset   = static_cast<uint64_t> (sourceOffset) + static_cast<uint64_t> (z) * SrcImg;
    Op.SrcRowBytes = SrcRow;
    Op.DstHandle   = Dst.usesAlignedShadow ? ((Dst.iosurface != nullptr) ? 0u : Dst.hostKmdHandle) : Dst.hostKmdHandle;
    Op.DstCpuPtr   = Dst.hostCpuPtr;
    Op.DstSize     = Dst.hostBackingSize;
    Op.DstOffset   = DstHostBase + static_cast<uint64_t> (z) * DstZStride +
                     static_cast<uint64_t> (destinationOrigin.y) * DstHostRow +
                     static_cast<uint64_t> (destinationOrigin.x) * Bpp;
    Op.DstRowBytes = DstHostRow;
    Op.DstSurface  = Dst.iosurface;
    Op.DstPlane    = static_cast<uint32_t> (Dst.iosurfacePlane);
    Op.CopyWidth   = static_cast<uint32_t> (sourceSize.width);
    Op.CopyHeight  = static_cast<uint32_t> (sourceSize.height);
    Op.Bpp         = Bpp;
    [_cmdBuf appendCommandOp:Op];
  }
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options
{
  if (options != MTLBlitOptionNone) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "opts=0x%lx", static_cast<unsigned long> (options));
    [_cmdBuf.adrenoDevice logGapOnce:"blit.bufToTexOpts" detail:Detail];
  }
  [self copyFromBuffer:sourceBuffer
           sourceOffset:sourceOffset
      sourceBytesPerRow:sourceBytesPerRow
    sourceBytesPerImage:sourceBytesPerImage
             sourceSize:sourceSize
              toTexture:destinationTexture
       destinationSlice:destinationSlice
       destinationLevel:destinationLevel
      destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
               sourceSlice:(NSUInteger)sourceSlice
               sourceLevel:(NSUInteger)sourceLevel
              sourceOrigin:(MTLOrigin)sourceOrigin
                sourceSize:(MTLSize)sourceSize
                  toBuffer:(id<MTLBuffer>)destinationBuffer
         destinationOffset:(NSUInteger)destinationOffset
    destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
  destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
{
  if ((sourceTexture == nil) || (destinationBuffer == nil) || (sourceSize.width == 0u) || (sourceSize.height == 0u)) {
    return;
  }

  AcAdrenoMetalTexture *Src = static_cast<AcAdrenoMetalTexture *> (sourceTexture);
  AcAdrenoMetalBuffer  *Dst = static_cast<AcAdrenoMetalBuffer *> (destinationBuffer);
  [_cmdBuf retainResource:Src];
  [_cmdBuf retainResource:Dst];
  if (Src.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Src.kmdHandle size:Src.backingSize modified:NO];
  }
  if (Dst.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Dst.kmdHandle size:Dst.gpuBuffer.Size modified:YES];
  }

  AcAdreno::AcMipLevelInfo SMi    = [Src mipLevelInfo:sourceLevel];
  uint32_t                 Bpp    = AcAdreno::AcPixelFormatBytesPerPixel (Src.adrenoFormat);
  uint32_t                 DstRow = (destinationBytesPerRow > 0u) ? static_cast<uint32_t> (destinationBytesPerRow)
                                                                  : static_cast<uint32_t> (sourceSize.width * Bpp);
  uint64_t   DstImg     = (destinationBytesPerImage > 0u) ? static_cast<uint64_t> (destinationBytesPerImage)
                                                          : (static_cast<uint64_t> (DstRow) * sourceSize.height);
  NSUInteger DepthCount = std::max<NSUInteger> (sourceSize.depth, 1u);
  uint64_t   SrcBaseOff = [Src byteOffsetForLevel:sourceLevel slice:(sourceSlice + sourceOrigin.z)];
  uint64_t   SrcZStride = (Src.textureType == MTLTextureType3D) ? SMi.Size0 : Src.bytesPerImage;

  uint32_t SrcHostRow  = [Src hostPitchForLevel:sourceLevel];
  uint64_t SrcHostBase = Src.usesAlignedShadow ? 0ULL : SrcBaseOff;
  for (NSUInteger z = 0; z < DepthCount; ++z) {
    AcAdreno::AcCommandOp Op;
    Op.Kind        = AcAdreno::AcCommandOpKind::HostCopyTextureToBuffer;
    Op.SrcHandle   = Src.usesAlignedShadow ? ((Src.iosurface != nullptr) ? 0u : Src.hostKmdHandle) : Src.hostKmdHandle;
    Op.SrcCpuPtr   = Src.hostCpuPtr;
    Op.SrcSize     = Src.hostBackingSize;
    Op.SrcOffset   = SrcHostBase + static_cast<uint64_t> (z) * SrcZStride +
                     static_cast<uint64_t> (sourceOrigin.y) * SrcHostRow + static_cast<uint64_t> (sourceOrigin.x) * Bpp;
    Op.SrcRowBytes = SrcHostRow;
    Op.SrcSurface  = Src.iosurface;
    Op.SrcPlane    = static_cast<uint32_t> (Src.iosurfacePlane);
    Op.DstHandle   = Dst.kmdHandle;
    Op.DstCpuPtr   = Dst.gpuBuffer.CpuPtr;
    Op.DstSize     = Dst.gpuBuffer.Size;
    Op.DstOffset   = static_cast<uint64_t> (destinationOffset) + static_cast<uint64_t> (z) * DstImg;
    Op.DstRowBytes = DstRow;
    Op.CopyWidth   = static_cast<uint32_t> (sourceSize.width);
    Op.CopyHeight  = static_cast<uint32_t> (sourceSize.height);
    Op.Bpp         = Bpp;
    [_cmdBuf appendCommandOp:Op];
  }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
               sourceSlice:(NSUInteger)sourceSlice
               sourceLevel:(NSUInteger)sourceLevel
              sourceOrigin:(MTLOrigin)sourceOrigin
                sourceSize:(MTLSize)sourceSize
                  toBuffer:(id<MTLBuffer>)destinationBuffer
         destinationOffset:(NSUInteger)destinationOffset
    destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
  destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                   options:(MTLBlitOption)options
{
  if (options != MTLBlitOptionNone) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "opts=0x%lx", static_cast<unsigned long> (options));
    [_cmdBuf.adrenoDevice logGapOnce:"blit.texToBufOpts" detail:Detail];
  }
  [self copyFromTexture:sourceTexture
                 sourceSlice:sourceSlice
                 sourceLevel:sourceLevel
                sourceOrigin:sourceOrigin
                  sourceSize:sourceSize
                    toBuffer:destinationBuffer
           destinationOffset:destinationOffset
      destinationBytesPerRow:destinationBytesPerRow
    destinationBytesPerImage:destinationBytesPerImage];
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
{
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
  (void)slice;
  (void)level;
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
{
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
  (void)slice;
  (void)level;
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern
{
  (void)pattern;
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)pattern
                      readAccessor:(NSInteger)accessor
{
  (void)pattern;
  (void)accessor;
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)pattern
                      readAccessor:(NSInteger)accessor
                             slice:(NSUInteger)slice
                             level:(NSUInteger)level
{
  (void)pattern;
  (void)accessor;
  (void)slice;
  (void)level;
  [_cmdBuf retainResource:texture];
}

- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)pattern
                             slice:(NSUInteger)slice
                             level:(NSUInteger)level
{
  (void)pattern;
  (void)slice;
  (void)level;
  [_cmdBuf retainResource:texture];
}

- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
{
  (void)texture;
}

- (void)invalidateCompressedTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
  (void)texture;
  (void)slice;
  (void)level;
}

- (void)useResidencySet:(id)residencySet
{
  (void)residencySet;
}

- (void)useResidencySets:(const id __unsafe_unretained *)residencySets count:(NSUInteger)count
{
  (void)residencySets;
  (void)count;
}

- (void)barrierAfterQueueStages:(NSUInteger)afterStages beforeStages:(NSUInteger)beforeStages
{
  (void)afterStages;
  (void)beforeStages;
}

- (void)synchronizeResource:(id<MTLResource>)resource
{
  [_cmdBuf retainResource:resource];
}

- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
  (void)slice;
  (void)level;
  [_cmdBuf retainResource:texture];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture
{
  if ((texture == nil) || (texture.mipmapLevelCount <= 1u)) {
    return;
  }
  AcAdrenoMetalTexture *Tex = static_cast<AcAdrenoMetalTexture *> (texture);
  [_cmdBuf retainResource:Tex];
  if (Tex.isSharedCoherent) {
    [_cmdBuf trackBufferHandle:Tex.kmdHandle size:Tex.backingSize modified:YES];
  }

  auto MipGen         = std::make_shared<AcAdreno::AcMipGenDesc> ();
  MipGen->Format      = Tex.adrenoFormat;
  MipGen->MipCount    = std::min<uint32_t> (static_cast<uint32_t> (Tex.mipmapLevelCount), AcAdreno::kAcMaxMipLevels);
  MipGen->Is3D        = (Tex.textureType == MTLTextureType3D);
  MipGen->ArraySlices = static_cast<uint32_t> (std::max<NSUInteger> (Tex.arrayLength, 1u));
  if ((Tex.textureType == MTLTextureTypeCube) || (Tex.textureType == MTLTextureTypeCubeArray)) {
    MipGen->ArraySlices = std::max<uint32_t> (MipGen->ArraySlices * 6u, 6u);
  }
  MipGen->LayerSize = Tex.bytesPerImage;
  for (uint32_t Lvl = 0u; Lvl < MipGen->MipCount; ++Lvl) {
    MipGen->Levels[Lvl] = [Tex mipLevelInfo:Lvl];
  }

  AcAdreno::AcCommandOp Op;
  Op.Kind       = AcAdreno::AcCommandOpKind::HostGenerateMipmaps;
  Op.DstHandle  = Tex.kmdHandle;
  Op.DstCpuPtr  = Tex.cpuPtr;
  Op.DstSize    = Tex.backingSize;
  Op.DstSurface = Tex.iosurface;
  Op.DstPlane   = static_cast<uint32_t> (Tex.iosurfacePlane);
  Op.Bpp        = AcAdreno::AcPixelFormatBytesPerPixel (Tex.adrenoFormat);
  Op.MipGen     = std::move (MipGen);
  [_cmdBuf appendCommandOp:Op];
}

- (void)updateFence:(id<MTLFence>)fence
{
  (void)fence;
}

- (void)waitForFence:(id<MTLFence>)fence
{
  (void)fence;
}

- (void)endEncoding
{
  [super endEncoding];
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_cmdBuf.adrenoDevice, self, anInvocation);
}

@end
