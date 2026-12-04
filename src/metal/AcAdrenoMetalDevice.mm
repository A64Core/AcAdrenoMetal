/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

#include <mach/mach_time.h>

#include <cmath>
#include <cstring>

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

constexpr size_t kCommandPoolBytes = 2u * 1024u * 1024u; // 2 MiB per active command buffer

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
    case MTLPixelFormatRGBA16Float:
      return AcPixelFormat::RGBA16Float;
    case MTLPixelFormatR8Unorm:
      return AcPixelFormat::R8Unorm;
    case MTLPixelFormatRG8Unorm:
      return AcPixelFormat::RG8Unorm;
    case MTLPixelFormatR32Float:
      return AcPixelFormat::R32Float;
    case MTLPixelFormatRGBA32Float:
      return AcPixelFormat::RGBA32Float;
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
    case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatR32Float:
    case MTLPixelFormatRGBA32Float:
      return true;
    default:
      return false;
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
  std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>                _freePools;
  std::unordered_map<uint64_t, std::shared_ptr<AcAdreno::AcCompiledShader>> _shaderCache;
  std::atomic<uint64_t>                                                     _encoderIdCounter;
  std::atomic<int64_t>                                                      _allocatedBytes;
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

  std::string EntryName = (fn.name != nil) ? std::string ([fn.name UTF8String]) : std::string ();
  uint64_t    Key       = AcAdreno::Fnv1aHash (RawPtr, RawSize);
  Key                   = AcAdreno::Fnv1aHash (EntryName.data (), EntryName.size (), Key);
  uint32_t VarWgFlag    = options.AirOptions.VariableWorkgroupSize ? 1u : 0u;
  Key                   = AcAdreno::Fnv1aHash (&VarWgFlag, sizeof (VarWgFlag), Key);
  if (options.AirOptions.ExternalVaryingSlots != nullptr) {
    for (const auto &Kv : *options.AirOptions.ExternalVaryingSlots) {
      Key = AcAdreno::Fnv1aHash (Kv.first.data (), Kv.first.size (), Key);
      Key = AcAdreno::Fnv1aHash (&Kv.second, sizeof (Kv.second), Key);
    }
  }

  std::lock_guard<std::mutex> Lock (_compilerMutex);
  auto                        It = _shaderCache.find (Key);
  if (It != _shaderCache.end ()) {
    *outShader = It->second;
    return true;
  }

  auto Compiled = std::make_shared<AcAdreno::AcCompiledShader> ();
  bool Ok       = _ir3Compiler->CompileAirBitcode (static_cast<const uint8_t *> (RawPtr), RawSize, EntryName, nullptr,
                                                   options, Compiled.get (), outError);
  if (!Ok) {
    return false;
  }

  _shaderCache[Key] = Compiled;
  *outShader        = std::move (Compiled);
  return true;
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
  return NO;
}

- (MTLReadWriteTextureTier)readWriteTextureSupport
{
  return MTLReadWriteTextureTierNone;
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

- (BOOL)supportsSampleCount:(NSUInteger)sampleCount
{
  return (sampleCount == 1u);
}

- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount
{
  return (sampleCount == 1u);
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
  AcAdrenoMetalBuffer *Buf = [[AcAdrenoMetalBuffer alloc] initWithDevice:self
                                                                  length:length
                                                                 options:options
                                                            initialBytes:pointer];
  if ((Buf != nil) && (deallocator != nil)) {
    deallocator (pointer, length);
  }
  return Buf;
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
  (void)slice;
  return [[AcAdrenoMetalTexture alloc] initWithDevice:self descriptor:descriptor iosurface:iosurface plane:plane];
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
  return [[AcAdrenoMetalRenderPipelineState alloc] initWithDevice:self descriptor:descriptor error:error];
}

- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection
                                                             error:(NSError **)error
{
  (void)options;
  if (reflection != nullptr) {
    *reflection = nil;
  }
  return [[AcAdrenoMetalRenderPipelineState alloc] initWithDevice:self descriptor:descriptor error:error];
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
  return [[AcAdrenoMetalComputePipelineState alloc] initWithDevice:self descriptor:descriptor error:error];
}

- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                                             options:(MTLPipelineOption)options
                                                          reflection:
                                                            (MTLAutoreleasedComputePipelineReflection *)reflection
                                                               error:(NSError **)error
{
  (void)options;
  if (reflection != nullptr) {
    *reflection = nil;
  }
  return [[AcAdrenoMetalComputePipelineState alloc] initWithDevice:self descriptor:descriptor error:error];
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
  (void)descriptor;
  return nil;
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
  (void)options;
  MTLSizeAndAlign Res = {(length + 63u) & ~NSUInteger (63u), 64u};
  return Res;
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)desc
{
  uint32_t        Bpp  = AcAdreno::AcPixelFormatBytesPerPixel (AcAdreno::AcPixelFormatFromMtl (desc.pixelFormat));
  size_t          Row  = (static_cast<size_t> (desc.width) * Bpp + 63u) & ~size_t (63u);
  size_t          Size = std::max<size_t> (Row * std::max<NSUInteger> (desc.height, 1u), 64u);
  MTLSizeAndAlign Res  = {Size, 64u};
  return Res;
}

@end
