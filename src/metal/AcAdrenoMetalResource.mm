/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_set>

// ============================================================================
// AcAdrenoMetalBuffer
// ============================================================================

@implementation AcAdrenoMetalBuffer {
  AcAdrenoMetalDevice  *_device;
  AcAdreno::AcGpuBuffer _gpuBuf;
  NSUInteger            _length;
  MTLResourceOptions    _resourceOptions;
  MTLStorageMode        _storageMode;
  MTLCPUCacheMode       _cpuCacheMode;
  MTLHazardTrackingMode _hazardTrackingMode;
  MTLPurgeableState     _purgeableState;
  NSUInteger            _protectionOptions;
  int                   _responsibleProcess;
  void                 *_noCopyPointer;
  void (^_deallocator) (void *pointer, NSUInteger length);
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLBufferSPI");
  AcAttachRuntimeProtocol (self, "MTLResourceSPI");
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                  initialBytes:(const void *)bytes
{
  return [self initWithDevice:device
                       length:length
                      options:options
                 initialBytes:bytes
                noCopyPointer:nullptr
                  deallocator:nil];
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                        length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                  initialBytes:(const void *)bytes
                 noCopyPointer:(void *)noCopyPointer
                   deallocator:(void (^) (void *pointer, NSUInteger length))deallocator
{
  if ((device == nil) || (length == 0u)) {
    return nil;
  }
  self = [super init];
  if (self == nil) {
    return nil;
  }

  _device             = device;
  _length             = length;
  _resourceOptions    = options;
  _cpuCacheMode       = static_cast<MTLCPUCacheMode> (options & 0xFu);
  _storageMode        = static_cast<MTLStorageMode> ((options >> 4) & 0xFu);
  _hazardTrackingMode = static_cast<MTLHazardTrackingMode> ((options >> 8) & 0x3u);
  _purgeableState     = MTLPurgeableStateNonVolatile;
  _protectionOptions  = 0u;
  _responsibleProcess = 0;
  _noCopyPointer      = nullptr;
  _deallocator        = nil;

  // Allocate write-combined/uncached backing for Private and WC Shared; flush coherently around GPU IBs.
  bool   Uncached  = (_storageMode == MTLStorageModePrivate) || (_cpuCacheMode == MTLCPUCacheModeWriteCombined);
  size_t AllocSize = std::max<size_t> ((static_cast<size_t> (length) + 63u) & ~size_t (63u), 64u);
  {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    if (![_device kmd]->AllocBuffer (AllocSize, Uncached, &_gpuBuf)) {
      return nil;
    }
  }
  [_device accountAllocatedBytes:static_cast<int64_t> (_gpuBuf.Size)];

  if ((bytes != nullptr) && (_gpuBuf.CpuPtr != nullptr)) {
    std::memcpy (_gpuBuf.CpuPtr, bytes, length);
    if (!Uncached) {
      std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
      [_device kmd]->FlushCache (_gpuBuf.Handle, 0u, _gpuBuf.Size, false);
    }
  }
  _noCopyPointer = noCopyPointer;
  _deallocator   = [deallocator copy];
  return self;
}

- (void)dealloc
{
  if ((_device != nil) && (_gpuBuf.Handle != 0u)) {
    [_device accountAllocatedBytes:-static_cast<int64_t> (_gpuBuf.Size)];
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FreeBuffer (_gpuBuf);
  }
  if (_deallocator != nil) {
    _deallocator (_noCopyPointer, _length);
    _deallocator = nil;
  }
}

- (const AcAdreno::AcGpuBuffer &)gpuBuffer
{
  return _gpuBuf;
}

- (uint32_t)kmdHandle
{
  return _gpuBuf.Handle;
}

- (uint64_t)gpuIova
{
  return _gpuBuf.GpuIova;
}

- (BOOL)isSharedCoherent
{
  return !_gpuBuf.Uncached;
}

- (id<MTLDevice>)device
{
  return _device;
}

- (MTLCPUCacheMode)cpuCacheMode
{
  return _cpuCacheMode;
}

- (MTLStorageMode)storageMode
{
  return _storageMode;
}

- (MTLHazardTrackingMode)hazardTrackingMode
{
  return _hazardTrackingMode;
}

- (MTLResourceOptions)resourceOptions
{
  return _resourceOptions;
}

- (NSUInteger)allocatedSize
{
  return static_cast<NSUInteger> (_gpuBuf.Size);
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state
{
  MTLPurgeableState Prev = _purgeableState;
  if (state != MTLPurgeableStateKeepCurrent) {
    _purgeableState = state;
  }
  return Prev;
}

- (id<MTLHeap>)heap
{
  return nil;
}

- (NSUInteger)heapOffset
{
  return 0u;
}

- (void)makeAliasable
{
}

- (BOOL)isAliasable
{
  return NO;
}

- (NSUInteger)length
{
  return _length;
}

- (void *)contents
{
  if (_storageMode == MTLStorageModePrivate) {
    return nullptr;
  }
  return _gpuBuf.CpuPtr;
}

- (uint64_t)gpuAddress
{
  return _gpuBuf.GpuIova;
}

- (void)didModifyRange:(NSRange)range
{
  if ((_gpuBuf.Handle == 0u) || _gpuBuf.Uncached) {
    return;
  }
  uint64_t Off = std::min<uint64_t> (range.location, _gpuBuf.Size);
  uint64_t Len = std::min<uint64_t> (range.length, _gpuBuf.Size - Off);
  if (Len > 0u) {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FlushCache (_gpuBuf.Handle, Off, Len, false);
  }
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow
{
  return [[AcAdrenoMetalTexture alloc] initWithBuffer:self descriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}

- (void)addDebugMarker:(NSString *)marker range:(NSRange)range
{
  (void)marker;
  (void)range;
}

- (void)removeAllDebugMarkers
{
}

- (NSUInteger)protectionOptions
{
  return _protectionOptions;
}

- (MTLResourceOptions)unfilteredResourceOptions
{
  return _resourceOptions;
}

- (BOOL)isPurgeable
{
  return (_purgeableState != MTLPurgeableStateNonVolatile);
}

- (BOOL)isComplete
{
  return YES;
}

- (BOOL)isWriteComplete
{
  return YES;
}

- (void)waitUntilComplete
{
  if ((_device != nil) && !_gpuBuf.Uncached && (_gpuBuf.Handle != 0u) && (_gpuBuf.Size > 0u)) {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FlushCache (_gpuBuf.Handle, 0u, _gpuBuf.Size, true);
  }
}

- (int)responsibleProcess
{
  return _responsibleProcess;
}

- (void)setResponsibleProcess:(int)pid
{
  _responsibleProcess = pid;
}

- (int)setOwnerWithIdentity:(uint32_t)identity
{
  (void)identity;
  return 0;
}

- (uint64_t)allocationID
{
  return _gpuBuf.GpuIova;
}

- (uint64_t)resourceID
{
  return _gpuBuf.GpuIova;
}

- (uint64_t)virtualAddress
{
  return _gpuBuf.GpuIova;
}

- (NSUInteger)resourceSize
{
  return static_cast<NSUInteger> (_gpuBuf.Size);
}

- (IOSurfaceRef)iosurface
{
  return nullptr;
}

- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage
{
  (void)bytesPerImage;
  return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}

- (NSUInteger)bufferOffset
{
  return 0u;
}

- (NSUInteger)sparseBufferTier
{
  return 0u;
}

- (NSUInteger)sparseTextureTier
{
  return 0u;
}

- (id<MTLTexture>)newTextureViewWithDescriptor:(id)descriptor
{
  (void)descriptor;
  return nil;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalTexture
// ============================================================================

@implementation AcAdrenoMetalTexture {
  AcAdrenoMetalDevice      *_device;
  AcAdreno::AcGpuBuffer     _ownedBuf;
  BOOL                      _ownsBuf;
  AcAdrenoMetalBuffer      *_backingBuffer;
  NSUInteger                _bufferOffset;
  AcAdrenoMetalTexture     *_parentTexture;
  NSUInteger                _parentRelativeLevel;
  NSUInteger                _parentRelativeSlice;
  IOSurfaceRef              _iosurface;
  NSUInteger                _iosurfacePlane;
  uint64_t                  _iosurfacePlaneOffset;
  MTLPixelFormat            _pixelFormat;
  AcAdreno::AcPixelFormat   _adrenoFormat;
  MTLTextureType            _textureType;
  NSUInteger                _width;
  NSUInteger                _height;
  NSUInteger                _depth;
  NSUInteger                _mipmapLevelCount;
  NSUInteger                _sampleCount;
  NSUInteger                _arrayLength;
  MTLTextureUsage           _usage;
  MTLResourceOptions        _resourceOptions;
  MTLStorageMode            _storageMode;
  MTLCPUCacheMode           _cpuCacheMode;
  MTLHazardTrackingMode     _hazardTrackingMode;
  MTLPurgeableState         _purgeableState;
  MTLTextureSwizzleChannels _swizzle;
  uint32_t                  _bytesPerRow;
  uint32_t                  _bytesPerImage;
  AcAdreno::AcTextureType   _adrenoTextureType;
  NSUInteger                _protectionOptions;
  int                       _responsibleProcess;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLTextureSPI");
  AcAttachRuntimeProtocol (self, "MTLResourceSPI");
}

- (void)initCommonFromDescriptor:(MTLTextureDescriptor *)descriptor
{
  _pixelFormat  = descriptor.pixelFormat;
  _adrenoFormat = AcAdreno::AcPixelFormatFromMtl (_pixelFormat);
  if (!AcAdreno::AcPixelFormatIsSupported (_pixelFormat)) {
    static std::mutex                     LogMtx;
    static std::unordered_set<NSUInteger> LoggedFmts;
    std::lock_guard<std::mutex>           Lock (LogMtx);
    if (LoggedFmts.insert (static_cast<NSUInteger> (_pixelFormat)).second) {
      char Msg[128];
      std::snprintf (Msg, sizeof (Msg), "UNSUPPORTED MTLPixelFormat=%lu (%lux%lu)",
                     static_cast<unsigned long> (_pixelFormat), static_cast<unsigned long> (descriptor.width),
                     static_cast<unsigned long> (descriptor.height));
      [_device logMessage:Msg];
    }
  }
  _textureType        = descriptor.textureType;
  _adrenoTextureType  = AcAdreno::AcTextureTypeFromMtl (_textureType);
  _width              = std::max<NSUInteger> (descriptor.width, 1u);
  _height             = std::max<NSUInteger> (descriptor.height, 1u);
  _depth              = std::max<NSUInteger> (descriptor.depth, 1u);
  _mipmapLevelCount   = std::max<NSUInteger> (descriptor.mipmapLevelCount, 1u);
  _sampleCount        = std::max<NSUInteger> (descriptor.sampleCount, 1u);
  _arrayLength        = std::max<NSUInteger> (descriptor.arrayLength, 1u);
  _usage              = descriptor.usage;
  _resourceOptions    = descriptor.resourceOptions;
  _storageMode        = descriptor.storageMode;
  _cpuCacheMode       = descriptor.cpuCacheMode;
  _hazardTrackingMode = descriptor.hazardTrackingMode;
  _purgeableState     = MTLPurgeableStateNonVolatile;
  _swizzle            = descriptor.swizzle;
  _protectionOptions  = 0u;
  _responsibleProcess = 0;
  if (_mipmapLevelCount > 1u) {
    char Detail[64];
    std::snprintf (Detail, sizeof (Detail), "mips=%lu %lux%lu fmt=%lu", static_cast<unsigned long> (_mipmapLevelCount),
                   static_cast<unsigned long> (_width), static_cast<unsigned long> (_height),
                   static_cast<unsigned long> (_pixelFormat));
    [_device logGapOnce:"tex.mipmap" detail:Detail];
  }
  if (_sampleCount > 1u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "samples=%lu", static_cast<unsigned long> (_sampleCount));
    [_device logGapOnce:"tex.msaa" detail:Detail];
  }
  if (_textureType != MTLTextureType2D) {
    char Key[32];
    char Detail[64];
    std::snprintf (Key, sizeof (Key), "tex.type.%lu", static_cast<unsigned long> (_textureType));
    std::snprintf (Detail, sizeof (Detail), "%lux%lux%lu arr=%lu", static_cast<unsigned long> (_width),
                   static_cast<unsigned long> (_height), static_cast<unsigned long> (_depth),
                   static_cast<unsigned long> (_arrayLength));
    [_device logGapOnce:Key detail:Detail];
  }
  if ((_swizzle.red != MTLTextureSwizzleRed) || (_swizzle.green != MTLTextureSwizzleGreen) ||
      (_swizzle.blue != MTLTextureSwizzleBlue) || (_swizzle.alpha != MTLTextureSwizzleAlpha)) {
    char Detail[64];
    std::snprintf (Detail, sizeof (Detail), "rgba=%u,%u,%u,%u", static_cast<unsigned> (_swizzle.red),
                   static_cast<unsigned> (_swizzle.green), static_cast<unsigned> (_swizzle.blue),
                   static_cast<unsigned> (_swizzle.alpha));
    [_device logGapOnce:"tex.swizzle" detail:Detail];
  }
  if ([descriptor respondsToSelector:@selector (protectionOptions)]) {
    _protectionOptions =
      reinterpret_cast<NSUInteger (*) (id, SEL)> (objc_msgSend) (descriptor, @selector (protectionOptions));
  }
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLTextureDescriptor *)descriptor
{
  if ((device == nil) || (descriptor == nil)) {
    return nil;
  }
  self = [super init];
  if (self == nil) {
    return nil;
  }

  _device = device;
  [self initCommonFromDescriptor:descriptor];

  uint32_t Bpp      = AcAdreno::AcPixelFormatBytesPerPixel (_adrenoFormat);
  _bytesPerRow      = static_cast<uint32_t> ((_width * Bpp + 63u) & ~NSUInteger (63u));
  NSUInteger Slices = std::max<NSUInteger> (_depth * _arrayLength, 1u);
  if (_textureType == MTLTextureTypeCube || _textureType == MTLTextureTypeCubeArray) {
    Slices = std::max<NSUInteger> (Slices, 6u);
  }
  size_t RawSlice  = static_cast<size_t> (_bytesPerRow) * _height;
  _bytesPerImage   = static_cast<uint32_t> ((Slices > 1u) ? ((RawSlice + 4095u) & ~size_t (4095u)) : RawSlice);
  size_t AllocSize = std::max<size_t> (static_cast<size_t> (_bytesPerImage) * Slices, 64u);
  bool   Uncached  = (_storageMode == MTLStorageModePrivate) || (_cpuCacheMode == MTLCPUCacheModeWriteCombined);
  {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    if (![_device kmd]->AllocBuffer (AllocSize, Uncached, &_ownedBuf)) {
      return nil;
    }
  }
  _ownsBuf = YES;
  [_device accountAllocatedBytes:static_cast<int64_t> (_ownedBuf.Size)];
  return self;
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
                    descriptor:(MTLTextureDescriptor *)descriptor
                     iosurface:(IOSurfaceRef)surface
                         plane:(NSUInteger)plane
{
  if ((device == nil) || (descriptor == nil) || (surface == nullptr)) {
    return nil;
  }
  self = [super init];
  if (self == nil) {
    return nil;
  }

  _device         = device;
  _iosurface      = surface;
  _iosurfacePlane = plane;
  CFRetain (_iosurface);
  [self initCommonFromDescriptor:descriptor];

  uint32_t SurfId = IOSurfaceGetID (_iosurface);
  {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    if (![_device kmd]->MapIOSurface (SurfId, &_ownedBuf)) {
      CFRelease (_iosurface);
      _iosurface = nullptr;
      return nil;
    }
  }
  _ownsBuf           = YES;
  _ownedBuf.Uncached = false; // IOSurface DRAM is CPU-cached; always flush coherently around GPU IBs.

  size_t SurfBpr = (plane < IOSurfaceGetPlaneCount (_iosurface)) ? IOSurfaceGetBytesPerRowOfPlane (_iosurface, plane)
                                                                 : IOSurfaceGetBytesPerRow (_iosurface);
  if ((plane > 0u) && (plane < IOSurfaceGetPlaneCount (_iosurface))) {
    IOSurfaceLock (_iosurface, kIOSurfaceLockReadOnly, nullptr);
    const auto *Base0 = static_cast<const uint8_t *> (IOSurfaceGetBaseAddress (_iosurface));
    const auto *BaseP = static_cast<const uint8_t *> (IOSurfaceGetBaseAddressOfPlane (_iosurface, plane));
    if ((Base0 != nullptr) && (BaseP != nullptr) && (BaseP >= Base0)) {
      _iosurfacePlaneOffset = static_cast<uint64_t> (BaseP - Base0);
    }
    IOSurfaceUnlock (_iosurface, kIOSurfaceLockReadOnly, nullptr);
  }
  if (SurfBpr > 0u) {
    _bytesPerRow = static_cast<uint32_t> (SurfBpr);
  } else if (_ownedBuf.BytesPerRow > 0u) {
    _bytesPerRow = _ownedBuf.BytesPerRow;
  } else {
    uint32_t Bpp = AcAdreno::AcPixelFormatBytesPerPixel (_adrenoFormat);
    _bytesPerRow = static_cast<uint32_t> ((_width * Bpp + 63u) & ~NSUInteger (63u));
  }
  _bytesPerImage = static_cast<uint32_t> (static_cast<size_t> (_bytesPerRow) * _height);
  return self;
}

- (instancetype)initWithBuffer:(AcAdrenoMetalBuffer *)buffer
                    descriptor:(MTLTextureDescriptor *)descriptor
                        offset:(NSUInteger)offset
                   bytesPerRow:(NSUInteger)bytesPerRow
{
  if ((buffer == nil) || (descriptor == nil)) {
    return nil;
  }
  self = [super init];
  if (self == nil) {
    return nil;
  }

  _device        = static_cast<AcAdrenoMetalDevice *> (buffer.device);
  _backingBuffer = buffer;
  _bufferOffset  = offset;
  [self initCommonFromDescriptor:descriptor];
  _bytesPerRow   = static_cast<uint32_t> (bytesPerRow);
  _bytesPerImage = static_cast<uint32_t> (static_cast<size_t> (_bytesPerRow) * _height);
  return self;
}

- (instancetype)initViewWithParent:(AcAdrenoMetalTexture *)parent
                       pixelFormat:(MTLPixelFormat)pixelFormat
                       textureType:(MTLTextureType)textureType
                            levels:(NSRange)levelRange
                            slices:(NSRange)sliceRange
                           swizzle:(MTLTextureSwizzleChannels)swizzle
{
  if (parent == nil) {
    return nil;
  }
  self = [super init];
  if (self == nil) {
    return nil;
  }

  _device              = static_cast<AcAdrenoMetalDevice *> (parent.device);
  _parentTexture       = parent;
  _parentRelativeLevel = levelRange.location;
  _parentRelativeSlice = sliceRange.location;
  _pixelFormat         = pixelFormat;
  _adrenoFormat        = AcAdreno::AcPixelFormatFromMtl (pixelFormat);
  if (!AcAdreno::AcPixelFormatIsSupported (pixelFormat)) {
    static std::mutex                     LogMtx;
    static std::unordered_set<NSUInteger> LoggedFmts;
    std::lock_guard<std::mutex>           Lock (LogMtx);
    if (LoggedFmts.insert (static_cast<NSUInteger> (pixelFormat)).second) {
      char Msg[128];
      std::snprintf (Msg, sizeof (Msg), "UNSUPPORTED view MTLPixelFormat=%lu",
                     static_cast<unsigned long> (pixelFormat));
      [_device logMessage:Msg];
    }
  }
  _textureType        = textureType;
  _adrenoTextureType  = AcAdreno::AcTextureTypeFromMtl (textureType);
  _width              = parent.width;
  _height             = parent.height;
  _depth              = parent.depth;
  _mipmapLevelCount   = std::max<NSUInteger> (levelRange.length, 1u);
  _sampleCount        = parent.sampleCount;
  _arrayLength        = std::max<NSUInteger> (sliceRange.length, 1u);
  _usage              = parent.usage;
  _resourceOptions    = parent.resourceOptions;
  _storageMode        = parent.storageMode;
  _cpuCacheMode       = parent.cpuCacheMode;
  _hazardTrackingMode = parent.hazardTrackingMode;
  _purgeableState     = MTLPurgeableStateNonVolatile;
  _swizzle            = swizzle;
  _bytesPerRow        = parent.bytesPerRow;
  _bytesPerImage      = parent.bytesPerImage;
  if (_parentRelativeLevel > 0u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "baseMip=%lu", static_cast<unsigned long> (_parentRelativeLevel));
    [_device logGapOnce:"texView.mipOffset" detail:Detail];
  }
  if (_parentRelativeSlice > 0u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "baseSlice=%lu", static_cast<unsigned long> (_parentRelativeSlice));
    [_device logGapOnce:"texView.sliceOffset" detail:Detail];
  }
  if ((_swizzle.red != MTLTextureSwizzleRed) || (_swizzle.green != MTLTextureSwizzleGreen) ||
      (_swizzle.blue != MTLTextureSwizzleBlue) || (_swizzle.alpha != MTLTextureSwizzleAlpha)) {
    char Detail[64];
    std::snprintf (Detail, sizeof (Detail), "rgba=%u,%u,%u,%u", static_cast<unsigned> (_swizzle.red),
                   static_cast<unsigned> (_swizzle.green), static_cast<unsigned> (_swizzle.blue),
                   static_cast<unsigned> (_swizzle.alpha));
    [_device logGapOnce:"texView.swizzle" detail:Detail];
  }
  return self;
}

- (void)dealloc
{
  if (_ownsBuf && (_device != nil) && (_ownedBuf.Handle != 0u)) {
    if (_iosurface == nullptr) {
      [_device accountAllocatedBytes:-static_cast<int64_t> (_ownedBuf.Size)];
    }
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FreeBuffer (_ownedBuf);
  }
  if (_iosurface != nullptr) {
    CFRelease (_iosurface);
    _iosurface = nullptr;
  }
}

- (uint32_t)kmdHandle
{
  if (_parentTexture != nil) {
    return _parentTexture.kmdHandle;
  }
  if (_backingBuffer != nil) {
    return _backingBuffer.kmdHandle;
  }
  return _ownedBuf.Handle;
}

- (uint64_t)gpuIova
{
  if (_parentTexture != nil) {
    return _parentTexture.gpuIova + static_cast<uint64_t> (_parentRelativeSlice) * _parentTexture.bytesPerImage;
  }
  if (_backingBuffer != nil) {
    return _backingBuffer.gpuIova + static_cast<uint64_t> (_bufferOffset);
  }
  return _ownedBuf.GpuIova + _iosurfacePlaneOffset;
}

- (uint8_t *)cpuPtr
{
  if (_parentTexture != nil) {
    uint8_t *Base = _parentTexture.cpuPtr;
    return (Base != nullptr) ? (Base + _parentRelativeSlice * _parentTexture.bytesPerImage) : nullptr;
  }
  if (_backingBuffer != nil) {
    uint8_t *Base = _backingBuffer.gpuBuffer.CpuPtr;
    return (Base != nullptr) ? (Base + _bufferOffset) : nullptr;
  }
  return (_ownedBuf.CpuPtr != nullptr) ? (_ownedBuf.CpuPtr + _iosurfacePlaneOffset) : nullptr;
}

- (uint64_t)backingSize
{
  if (_parentTexture != nil) {
    return _parentTexture.backingSize;
  }
  if (_backingBuffer != nil) {
    return _backingBuffer.gpuBuffer.Size;
  }
  return _ownedBuf.Size;
}

- (uint32_t)bytesPerRow
{
  return _bytesPerRow;
}

- (uint32_t)bytesPerImage
{
  return _bytesPerImage;
}

- (AcAdreno::AcPixelFormat)adrenoFormat
{
  return _adrenoFormat;
}

- (AcAdreno::AcTextureType)adrenoTextureType
{
  return _adrenoTextureType;
}

- (void)getAdrenoSwizzle:(uint8_t[4])outSwizzle
{
  auto MapSwiz = [] (MTLTextureSwizzle S, uint8_t DefaultChan) -> uint8_t {
    switch (S) {
      case MTLTextureSwizzleZero:
        return 4u;
      case MTLTextureSwizzleOne:
        return 5u;
      case MTLTextureSwizzleRed:
        return 0u;
      case MTLTextureSwizzleGreen:
        return 1u;
      case MTLTextureSwizzleBlue:
        return 2u;
      case MTLTextureSwizzleAlpha:
        return 3u;
      default:
        return DefaultChan;
    }
  };
  outSwizzle[0] = MapSwiz (_swizzle.red, 0u);
  outSwizzle[1] = MapSwiz (_swizzle.green, 1u);
  outSwizzle[2] = MapSwiz (_swizzle.blue, 2u);
  outSwizzle[3] = MapSwiz (_swizzle.alpha, 3u);
}

- (BOOL)isSharedCoherent
{
  if (_parentTexture != nil) {
    return _parentTexture.isSharedCoherent;
  }
  if (_backingBuffer != nil) {
    return _backingBuffer.isSharedCoherent;
  }
  return !_ownedBuf.Uncached;
}

// ---- MTLResource ----

- (id<MTLDevice>)device
{
  return _device;
}

- (MTLCPUCacheMode)cpuCacheMode
{
  return _cpuCacheMode;
}

- (MTLStorageMode)storageMode
{
  return _storageMode;
}

- (MTLHazardTrackingMode)hazardTrackingMode
{
  return _hazardTrackingMode;
}

- (MTLResourceOptions)resourceOptions
{
  return _resourceOptions;
}

- (NSUInteger)allocatedSize
{
  return static_cast<NSUInteger> (self.backingSize);
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state
{
  MTLPurgeableState Prev = _purgeableState;
  if (state != MTLPurgeableStateKeepCurrent) {
    _purgeableState = state;
  }
  return Prev;
}

- (id<MTLHeap>)heap
{
  return nil;
}

- (NSUInteger)heapOffset
{
  return 0u;
}

- (void)makeAliasable
{
}

- (BOOL)isAliasable
{
  return NO;
}

// ---- MTLTexture ----

- (id<MTLResource>)rootResource
{
  if (_parentTexture != nil) {
    return _parentTexture.rootResource;
  }
  return _backingBuffer;
}

- (id<MTLTexture>)parentTexture
{
  return _parentTexture;
}

- (NSUInteger)parentRelativeLevel
{
  return _parentRelativeLevel;
}

- (NSUInteger)parentRelativeSlice
{
  return _parentRelativeSlice;
}

- (id<MTLBuffer>)buffer
{
  return _backingBuffer;
}

- (NSUInteger)bufferOffset
{
  return _bufferOffset;
}

- (NSUInteger)bufferBytesPerRow
{
  return _bytesPerRow;
}

- (IOSurfaceRef)iosurface
{
  return (_parentTexture != nil) ? _parentTexture.iosurface : _iosurface;
}

- (NSUInteger)iosurfacePlane
{
  return (_parentTexture != nil) ? _parentTexture.iosurfacePlane : _iosurfacePlane;
}

- (MTLTextureType)textureType
{
  return _textureType;
}

- (MTLPixelFormat)pixelFormat
{
  return _pixelFormat;
}

- (NSUInteger)width
{
  return _width;
}

- (NSUInteger)height
{
  return _height;
}

- (NSUInteger)depth
{
  return _depth;
}

- (NSUInteger)mipmapLevelCount
{
  return _mipmapLevelCount;
}

- (NSUInteger)sampleCount
{
  return _sampleCount;
}

- (NSUInteger)arrayLength
{
  return _arrayLength;
}

- (MTLTextureUsage)usage
{
  return _usage;
}

- (BOOL)isShareable
{
  return (self.iosurface != nullptr);
}

- (BOOL)isFramebufferOnly
{
  return NO;
}

- (MTLTextureSwizzleChannels)swizzle
{
  return _swizzle;
}

- (MTLResourceID)gpuResourceID
{
  MTLResourceID Id = {self.gpuIova};
  return Id;
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage
{
  if (level > 0u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "level=%lu", static_cast<unsigned long> (level));
    [_device logGapOnce:"tex.replaceMip" detail:Detail];
  }
  if (pixelBytes == nullptr) {
    return;
  }

  uint32_t Bpp       = AcAdreno::AcPixelFormatBytesPerPixel (_adrenoFormat);
  size_t   RowBytes  = static_cast<size_t> (region.size.width) * Bpp;
  size_t   SrcStride = (bytesPerRow > 0u) ? static_cast<size_t> (bytesPerRow) : RowBytes;
  uint8_t *DstBase   = nullptr;
  bool     Locked    = false;

  IOSurfaceRef Surf = self.iosurface;
  if (Surf != nullptr) {
    IOSurfaceLock (Surf, 0, nullptr);
    Locked  = true;
    DstBase = static_cast<uint8_t *> ((self.iosurfacePlane < IOSurfaceGetPlaneCount (Surf))
                                        ? IOSurfaceGetBaseAddressOfPlane (Surf, self.iosurfacePlane)
                                        : IOSurfaceGetBaseAddress (Surf));
  } else {
    DstBase = self.cpuPtr;
  }

  if (DstBase != nullptr) {
    const auto *Src    = static_cast<const uint8_t *> (pixelBytes);
    size_t SrcImgBytes = (bytesPerImage > 0u) ? static_cast<size_t> (bytesPerImage) : (SrcStride * region.size.height);
    NSUInteger DepthCount  = std::max<NSUInteger> (region.size.depth, 1u);
    size_t     DstSliceOff = static_cast<size_t> (slice) * _bytesPerImage;
    for (NSUInteger z = 0; z < DepthCount; ++z) {
      size_t DstZOff = DstSliceOff + static_cast<size_t> (region.origin.z + z) * _bytesPerImage;
      for (NSUInteger y = 0; y < region.size.height; ++y) {
        size_t DstOff = DstZOff + static_cast<size_t> (region.origin.y + y) * _bytesPerRow +
                        static_cast<size_t> (region.origin.x) * Bpp;
        std::memcpy (DstBase + DstOff, Src + z * SrcImgBytes + y * SrcStride, RowBytes);
      }
    }
  }

  if (Locked) {
    IOSurfaceUnlock (Surf, 0, nullptr);
  }
  if (self.isSharedCoherent && (self.kmdHandle != 0u)) {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FlushCache (self.kmdHandle, 0u, self.backingSize, false);
  }
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
{
  [self replaceRegion:region mipmapLevel:level slice:0u withBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0u];
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice
{
  if (level > 0u) {
    char Detail[48];
    std::snprintf (Detail, sizeof (Detail), "level=%lu", static_cast<unsigned long> (level));
    [_device logGapOnce:"tex.getBytesMip" detail:Detail];
  }
  if (pixelBytes == nullptr) {
    return;
  }

  if (self.isSharedCoherent && (self.kmdHandle != 0u)) {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FlushCache (self.kmdHandle, 0u, self.backingSize, true);
  }

  uint32_t       Bpp       = AcAdreno::AcPixelFormatBytesPerPixel (_adrenoFormat);
  size_t         RowBytes  = static_cast<size_t> (region.size.width) * Bpp;
  size_t         DstStride = (bytesPerRow > 0u) ? static_cast<size_t> (bytesPerRow) : RowBytes;
  const uint8_t *SrcBase   = nullptr;
  bool           Locked    = false;

  IOSurfaceRef Surf = self.iosurface;
  if (Surf != nullptr) {
    IOSurfaceLock (Surf, kIOSurfaceLockReadOnly, nullptr);
    Locked  = true;
    SrcBase = static_cast<const uint8_t *> ((self.iosurfacePlane < IOSurfaceGetPlaneCount (Surf))
                                              ? IOSurfaceGetBaseAddressOfPlane (Surf, self.iosurfacePlane)
                                              : IOSurfaceGetBaseAddress (Surf));
  } else {
    SrcBase = self.cpuPtr;
  }

  if (SrcBase != nullptr) {
    auto  *Dst         = static_cast<uint8_t *> (pixelBytes);
    size_t DstImgBytes = (bytesPerImage > 0u) ? static_cast<size_t> (bytesPerImage) : (DstStride * region.size.height);
    NSUInteger DepthCount  = std::max<NSUInteger> (region.size.depth, 1u);
    size_t     SrcSliceOff = static_cast<size_t> (slice) * _bytesPerImage;
    for (NSUInteger z = 0; z < DepthCount; ++z) {
      size_t SrcZOff = SrcSliceOff + static_cast<size_t> (region.origin.z + z) * _bytesPerImage;
      for (NSUInteger y = 0; y < region.size.height; ++y) {
        size_t SrcOff = SrcZOff + static_cast<size_t> (region.origin.y + y) * _bytesPerRow +
                        static_cast<size_t> (region.origin.x) * Bpp;
        std::memcpy (Dst + z * DstImgBytes + y * DstStride, SrcBase + SrcOff, RowBytes);
      }
    }
  }

  if (Locked) {
    IOSurfaceUnlock (Surf, kIOSurfaceLockReadOnly, nullptr);
  }
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
{
  [self getBytes:pixelBytes bytesPerRow:bytesPerRow bytesPerImage:0u fromRegion:region mipmapLevel:level slice:0u];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
{
  return [[AcAdrenoMetalTexture alloc] initViewWithParent:self
                                              pixelFormat:pixelFormat
                                              textureType:_textureType
                                                   levels:NSMakeRange (0u, _mipmapLevelCount)
                                                   slices:NSMakeRange (0u, _arrayLength)
                                                  swizzle:_swizzle];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
{
  return [[AcAdrenoMetalTexture alloc] initViewWithParent:self
                                              pixelFormat:pixelFormat
                                              textureType:textureType
                                                   levels:levelRange
                                                   slices:sliceRange
                                                  swizzle:_swizzle];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle
{
  return [[AcAdrenoMetalTexture alloc] initViewWithParent:self
                                              pixelFormat:pixelFormat
                                              textureType:textureType
                                                   levels:levelRange
                                                   slices:sliceRange
                                                  swizzle:swizzle];
}

- (id<MTLTexture>)newTextureViewWithDescriptor:(id)descriptor
{
  if (descriptor == nil) {
    return nil;
  }
  MTLPixelFormat            Fmt    = _pixelFormat;
  MTLTextureType            Type   = _textureType;
  NSRange                   Levels = NSMakeRange (0u, _mipmapLevelCount);
  NSRange                   Slices = NSMakeRange (0u, _arrayLength);
  MTLTextureSwizzleChannels Swiz   = _swizzle;
  if ([descriptor respondsToSelector:@selector (pixelFormat)]) {
    Fmt = reinterpret_cast<MTLPixelFormat (*) (id, SEL)> (objc_msgSend) (descriptor, @selector (pixelFormat));
  }
  if ([descriptor respondsToSelector:@selector (textureType)]) {
    Type = reinterpret_cast<MTLTextureType (*) (id, SEL)> (objc_msgSend) (descriptor, @selector (textureType));
  }
  if ([descriptor respondsToSelector:@selector (levelRange)]) {
    Levels = reinterpret_cast<NSRange (*) (id, SEL)> (objc_msgSend) (descriptor, @selector (levelRange));
  }
  if ([descriptor respondsToSelector:@selector (sliceRange)]) {
    Slices = reinterpret_cast<NSRange (*) (id, SEL)> (objc_msgSend) (descriptor, @selector (sliceRange));
  }
  if ([descriptor respondsToSelector:@selector (swizzle)]) {
    Swiz = reinterpret_cast<MTLTextureSwizzleChannels (*) (id, SEL)> (objc_msgSend) (descriptor, @selector (swizzle));
  }
  return [[AcAdrenoMetalTexture alloc] initViewWithParent:self
                                              pixelFormat:Fmt
                                              textureType:Type
                                                   levels:Levels
                                                   slices:Slices
                                                  swizzle:Swiz];
}

- (NSUInteger)sparseBufferTier
{
  return 0u;
}

- (NSUInteger)sparseTextureTier
{
  return 0u;
}

- (MTLSharedTextureHandle *)newSharedTextureHandle
{
  return nil;
}

- (NSUInteger)protectionOptions
{
  return (_parentTexture != nil) ? [_parentTexture protectionOptions] : _protectionOptions;
}

- (MTLResourceOptions)unfilteredResourceOptions
{
  return _resourceOptions;
}

- (BOOL)isPurgeable
{
  return (_purgeableState != MTLPurgeableStateNonVolatile);
}

- (BOOL)isComplete
{
  return YES;
}

- (BOOL)isWriteComplete
{
  return YES;
}

- (void)waitUntilComplete
{
  uint32_t Handle = self.kmdHandle;
  uint64_t Size   = self.backingSize;
  if ((_device != nil) && self.isSharedCoherent && (Handle != 0u) && (Size > 0u)) {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FlushCache (Handle, 0u, Size, true);
  }
}

- (int)responsibleProcess
{
  return _responsibleProcess;
}

- (void)setResponsibleProcess:(int)pid
{
  _responsibleProcess = pid;
}

- (int)setOwnerWithIdentity:(uint32_t)identity
{
  (void)identity;
  return 0;
}

- (uint64_t)gpuAddress
{
  return self.gpuIova;
}

- (uint64_t)virtualAddress
{
  return self.gpuIova;
}

- (uint64_t)allocationID
{
  return self.gpuIova;
}

- (uint64_t)resourceID
{
  return self.gpuIova;
}

- (NSUInteger)resourceSize
{
  return static_cast<NSUInteger> (self.backingSize);
}

- (BOOL)isSparse
{
  return NO;
}

- (BOOL)isCompressed
{
  return NO;
}

- (BOOL)isDrawable
{
  return (self.iosurface != nullptr);
}

- (NSUInteger)rotation
{
  return 0u;
}

- (NSUInteger)numFaces
{
  return (_textureType == MTLTextureTypeCube || _textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
}

- (void)didModifyData
{
  if (self.isSharedCoherent && (self.kmdHandle != 0u)) {
    std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
    [_device kmd]->FlushCache (self.kmdHandle, 0u, self.backingSize, false);
  }
}

- (uint64_t)uniqueIdentifier
{
  return self.gpuIova;
}

- (uint32_t)swizzleKey
{
  return 0u;
}

- (BOOL)rootResourceIsSuballocatedBuffer
{
  return NO;
}

- (BOOL)allowGPUOptimizedContents
{
  return NO;
}

- (NSUInteger)compressionFeedback
{
  return 0u;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalSamplerState
// ============================================================================

@implementation AcAdrenoMetalSamplerState {
  AcAdrenoMetalDevice       *_device;
  AcAdreno::AcAirSamplerDesc _samplerDesc;
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLSamplerDescriptor *)descriptor
{
  self = [super initWithDevice:device samplerDescriptor:descriptor];
  if (self == nil) {
    return nil;
  }
  _device      = device;
  _samplerDesc = AcAdreno::AcSamplerDescFromMtl (descriptor);
  return self;
}

- (const AcAdreno::AcAirSamplerDesc &)samplerDesc
{
  return _samplerDesc;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalDepthStencilState
// ============================================================================

@implementation AcAdrenoMetalDepthStencilState {
  AcAdrenoMetalDevice         *_device;
  MTLCompareFunction           _depthCompareFunction;
  BOOL                         _depthWriteEnabled;
  AcAdreno::AcDepthStencilDesc _depthStencilDesc;
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLDepthStencilDescriptor *)descriptor
{
  self = [super initWithDevice:device depthStencilDescriptor:descriptor];
  if (self == nil) {
    return nil;
  }
  _device                            = device;
  _depthCompareFunction              = descriptor.depthCompareFunction;
  _depthWriteEnabled                 = descriptor.depthWriteEnabled;
  _depthStencilDesc.DepthCompare     = AcAdreno::AcCompareFuncFromMtl (_depthCompareFunction);
  _depthStencilDesc.DepthWriteEnable = _depthWriteEnabled ? true : false;
  _depthStencilDesc.DepthTestEnable =
    (_depthCompareFunction != MTLCompareFunctionAlways) || _depthStencilDesc.DepthWriteEnable;

  auto FillStencil = [] (MTLStencilDescriptor *Src, AcAdreno::AcStencilFaceDesc *Dst) -> bool {
    if (Src == nil) {
      return false;
    }
    Dst->Func      = AcAdreno::AcCompareFuncFromMtl (Src.stencilCompareFunction);
    Dst->Fail      = AcAdreno::AcStencilOpFromMtl (Src.stencilFailureOperation);
    Dst->DepthFail = AcAdreno::AcStencilOpFromMtl (Src.depthFailureOperation);
    Dst->Pass      = AcAdreno::AcStencilOpFromMtl (Src.depthStencilPassOperation);
    Dst->ReadMask  = static_cast<uint8_t> (Src.readMask & 0xFFu);
    Dst->WriteMask = static_cast<uint8_t> (Src.writeMask & 0xFFu);
    return (Dst->Func != AcAdreno::AcCompareFunc::Always) || (Dst->Fail != AcAdreno::AcStencilOp::Keep) ||
           (Dst->DepthFail != AcAdreno::AcStencilOp::Keep) || (Dst->Pass != AcAdreno::AcStencilOp::Keep);
  };
  bool FrontEn                    = FillStencil (descriptor.frontFaceStencil, &_depthStencilDesc.Front);
  bool BackEn                     = FillStencil (descriptor.backFaceStencil, &_depthStencilDesc.Back);
  _depthStencilDesc.StencilEnable = FrontEn || BackEn;
  return self;
}

- (MTLCompareFunction)depthCompareFunction
{
  return _depthCompareFunction;
}

- (BOOL)depthWriteEnabled
{
  return _depthWriteEnabled;
}

- (const AcAdreno::AcDepthStencilDesc &)depthStencilDesc
{
  return _depthStencilDesc;
}

- (uint64_t)uniqueIdentifier
{
  return reinterpret_cast<uint64_t> ((__bridge void *)self);
}

- (MTLResourceID)gpuResourceID
{
  MTLResourceID Id = {reinterpret_cast<uint64_t> ((__bridge void *)self)};
  return Id;
}

- (uint64_t)resourceIndex
{
  return 0ULL;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end

// ============================================================================
// AcAdrenoMetalFence
// ============================================================================

@implementation AcAdrenoMetalFence {
  AcAdrenoMetalDevice *_device;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLFenceSPI");
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device
{
  self = [super init];
  if (self == nil) {
    return nil;
  }
  _device = device;
  return self;
}

- (id<MTLDevice>)device
{
  return _device;
}

- (NSMethodSignature *)methodSignatureForSelector:(SEL)aSelector
{
  NSMethodSignature *Sig = [super methodSignatureForSelector:aSelector];
  return (Sig != nil) ? Sig : AcAdreno::AcFallbackMethodSignature (self.class, aSelector);
}

- (void)forwardInvocation:(NSInvocation *)anInvocation
{
  AcAdreno::AcHandleUnhandledInvocation (_device, self, anInvocation);
}

@end
