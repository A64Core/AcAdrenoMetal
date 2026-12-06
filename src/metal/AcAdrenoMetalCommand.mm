/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#import "metal/AcAdrenoMetalInternal.h"

#include <mach/mach_time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

float
HalfBitsToFloat (uint16_t H)
{
  uint32_t Sign = static_cast<uint32_t> (H & 0x8000u) << 16;
  uint32_t Exp  = (H >> 10) & 0x1Fu;
  uint32_t Mant = H & 0x03FFu;
  uint32_t Bits = 0u;
  if (Exp == 0u) {
    if (Mant == 0u) {
      Bits = Sign;
    } else {
      float F = std::ldexp (static_cast<float> (Mant), -24);
      return ((H & 0x8000u) != 0u) ? -F : F;
    }
  } else if (Exp == 31u) {
    Bits = Sign | 0x7F800000u | (Mant << 13);
  } else {
    Bits = Sign | ((Exp + 112u) << 23) | (Mant << 13);
  }
  float Out = 0.0f;
  std::memcpy (&Out, &Bits, sizeof (Out));
  return Out;
}

uint16_t
FloatToHalfBitsLocal (float F)
{
  uint32_t Bits = 0u;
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

float
SrgbByteToLinear (uint8_t V)
{
  float S = static_cast<float> (V) / 255.0f;
  return (S <= 0.04045f) ? (S / 12.92f) : std::pow ((S + 0.055f) / 1.055f, 2.4f);
}

uint8_t
LinearToSrgbByte (float L)
{
  float C = std::min (std::max (L, 0.0f), 1.0f);
  float S = (C <= 0.0031308f) ? (C * 12.92f) : (1.055f * std::pow (C, 1.0f / 2.4f) - 0.055f);
  return static_cast<uint8_t> (std::min (std::max (static_cast<int> (std::lround (S * 255.0f)), 0), 255));
}

void
DownsampleMipSlice2x2 (const uint8_t *Src, uint32_t SrcW, uint32_t SrcH, uint32_t SrcPitch, uint8_t *Dst, uint32_t DstW,
                       uint32_t DstH, uint32_t DstPitch, AcAdreno::AcPixelFormat Fmt, uint32_t Bpp)
{
  using F      = AcAdreno::AcPixelFormat;
  bool IsSrgb4 = (Fmt == F::BGRA8UnormSrgb) || (Fmt == F::RGBA8UnormSrgb);
  bool IsU8Ch  = (Fmt == F::BGRA8Unorm) || (Fmt == F::RGBA8Unorm) || (Fmt == F::R8Unorm) || (Fmt == F::A8Unorm) ||
                 (Fmt == F::RG8Unorm);

  for (uint32_t y = 0u; y < DstH; ++y) {
    uint32_t       Sy0  = std::min (y * 2u, SrcH - 1u);
    uint32_t       Sy1  = std::min (y * 2u + 1u, SrcH - 1u);
    const uint8_t *Row0 = Src + static_cast<size_t> (Sy0) * SrcPitch;
    const uint8_t *Row1 = Src + static_cast<size_t> (Sy1) * SrcPitch;
    uint8_t       *Out  = Dst + static_cast<size_t> (y) * DstPitch;

    for (uint32_t x = 0u; x < DstW; ++x) {
      uint32_t       Sx0 = std::min (x * 2u, SrcW - 1u);
      uint32_t       Sx1 = std::min (x * 2u + 1u, SrcW - 1u);
      const uint8_t *P00 = Row0 + static_cast<size_t> (Sx0) * Bpp;
      const uint8_t *P10 = Row0 + static_cast<size_t> (Sx1) * Bpp;
      const uint8_t *P01 = Row1 + static_cast<size_t> (Sx0) * Bpp;
      const uint8_t *P11 = Row1 + static_cast<size_t> (Sx1) * Bpp;
      uint8_t       *Dp  = Out + static_cast<size_t> (x) * Bpp;

      if (IsU8Ch) {
        for (uint32_t c = 0u; c < Bpp; ++c) {
          Dp[c] = static_cast<uint8_t> ((static_cast<uint32_t> (P00[c]) + P10[c] + P01[c] + P11[c] + 2u) >> 2);
        }
      } else if (IsSrgb4) {
        for (uint32_t c = 0u; c < 3u; ++c) {
          float Avg = 0.25f * (SrgbByteToLinear (P00[c]) + SrgbByteToLinear (P10[c]) + SrgbByteToLinear (P01[c]) +
                               SrgbByteToLinear (P11[c]));
          Dp[c]     = LinearToSrgbByte (Avg);
        }
        Dp[3] = static_cast<uint8_t> ((static_cast<uint32_t> (P00[3]) + P10[3] + P01[3] + P11[3] + 2u) >> 2);
      } else if (Fmt == F::RGBA16Float) {
        uint16_t H00[4], H10[4], H01[4], H11[4], HOut[4];
        std::memcpy (H00, P00, 8u);
        std::memcpy (H10, P10, 8u);
        std::memcpy (H01, P01, 8u);
        std::memcpy (H11, P11, 8u);
        for (uint32_t c = 0u; c < 4u; ++c) {
          float Avg = 0.25f * (HalfBitsToFloat (H00[c]) + HalfBitsToFloat (H10[c]) + HalfBitsToFloat (H01[c]) +
                               HalfBitsToFloat (H11[c]));
          HOut[c]   = FloatToHalfBitsLocal (Avg);
        }
        std::memcpy (Dp, HOut, 8u);
      } else if ((Fmt == F::R32Float) || (Fmt == F::RGBA32Float)) {
        uint32_t Ch = Bpp / 4u;
        float    F00[4], F10[4], F01[4], F11[4], FOut[4];
        std::memcpy (F00, P00, Bpp);
        std::memcpy (F10, P10, Bpp);
        std::memcpy (F01, P01, Bpp);
        std::memcpy (F11, P11, Bpp);
        for (uint32_t c = 0u; c < Ch; ++c) {
          FOut[c] = 0.25f * (F00[c] + F10[c] + F01[c] + F11[c]);
        }
        std::memcpy (Dp, FOut, Bpp);
      } else {
        std::memcpy (Dp, P00, Bpp);
      }
    }
  }
}

uint8_t *
LockSurfaceOrCpu (IOSurfaceRef Surf, uint32_t Plane, bool ReadOnly, uint8_t *FallbackCpu, bool *OutLocked)
{
  *OutLocked = false;
  if (Surf != nullptr) {
    IOSurfaceLock (Surf, ReadOnly ? kIOSurfaceLockReadOnly : 0, nullptr);
    *OutLocked = true;
    return static_cast<uint8_t *> ((Plane < IOSurfaceGetPlaneCount (Surf))
                                     ? IOSurfaceGetBaseAddressOfPlane (Surf, Plane)
                                     : IOSurfaceGetBaseAddress (Surf));
  }
  return FallbackCpu;
}

void
ExecuteHostBlitOp (AcAdrenoMetalDevice *Device, const AcAdreno::AcCommandOp &Op)
{
  auto FlushIn = [&] (uint32_t Handle, uint64_t Size) {
    if ((Handle != 0u) && (Size > 0u)) {
      std::lock_guard<std::mutex> Lock ([Device kmdMutex]);
      [Device kmd]->FlushCache (Handle, 0u, Size, true);
    }
  };
  auto FlushOut = [&] (uint32_t Handle, uint64_t Size) {
    if ((Handle != 0u) && (Size > 0u)) {
      std::lock_guard<std::mutex> Lock ([Device kmdMutex]);
      [Device kmd]->FlushCache (Handle, 0u, Size, false);
    }
  };

  switch (Op.Kind) {
    case AcAdreno::AcCommandOpKind::HostFillBuffer:
      if ((Op.DstCpuPtr != nullptr) && (Op.CopyBytes > 0u)) {
        std::memset (Op.DstCpuPtr + Op.DstOffset, Op.FillValue, static_cast<size_t> (Op.CopyBytes));
        FlushOut (Op.DstHandle, Op.DstSize);
      }
      break;

    case AcAdreno::AcCommandOpKind::HostFillBuffer4:
      if ((Op.DstCpuPtr != nullptr) && (Op.CopyBytes > 0u)) {
        uint8_t *Dst   = Op.DstCpuPtr + Op.DstOffset;
        size_t   Count = static_cast<size_t> (Op.CopyBytes) / sizeof (uint32_t);
        for (size_t i = 0; i < Count; ++i) {
          std::memcpy (Dst + i * sizeof (uint32_t), &Op.FillPattern4, sizeof (uint32_t));
        }
        FlushOut (Op.DstHandle, Op.DstSize);
      }
      break;

    case AcAdreno::AcCommandOpKind::HostCopyBuffer:
      if ((Op.SrcCpuPtr != nullptr) && (Op.DstCpuPtr != nullptr) && (Op.CopyBytes > 0u)) {
        FlushIn (Op.SrcHandle, Op.SrcSize);
        std::memmove (Op.DstCpuPtr + Op.DstOffset, Op.SrcCpuPtr + Op.SrcOffset, static_cast<size_t> (Op.CopyBytes));
        FlushOut (Op.DstHandle, Op.DstSize);
      }
      break;

    case AcAdreno::AcCommandOpKind::HostCopyTexture:
    case AcAdreno::AcCommandOpKind::HostCopyBufferToTexture:
    case AcAdreno::AcCommandOpKind::HostCopyTextureToBuffer: {
      FlushIn (Op.SrcHandle, Op.SrcSize);
      bool     SrcLocked = false;
      bool     DstLocked = false;
      uint8_t *SrcBase   = LockSurfaceOrCpu (Op.SrcSurface, Op.SrcPlane, true, Op.SrcCpuPtr, &SrcLocked);
      uint8_t *DstBase   = LockSurfaceOrCpu (Op.DstSurface, Op.DstPlane, false, Op.DstCpuPtr, &DstLocked);
      if ((SrcBase != nullptr) && (DstBase != nullptr) && (Op.CopyWidth > 0u) && (Op.CopyHeight > 0u)) {
        size_t RowCopy = static_cast<size_t> (Op.CopyWidth) * Op.Bpp;
        for (uint32_t y = 0; y < Op.CopyHeight; ++y) {
          std::memcpy (DstBase + Op.DstOffset + static_cast<size_t> (y) * Op.DstRowBytes,
                       SrcBase + Op.SrcOffset + static_cast<size_t> (y) * Op.SrcRowBytes, RowCopy);
        }
      }
      if (DstLocked) {
        IOSurfaceUnlock (Op.DstSurface, 0, nullptr);
      }
      if (SrcLocked) {
        IOSurfaceUnlock (Op.SrcSurface, kIOSurfaceLockReadOnly, nullptr);
      }
      FlushOut (Op.DstHandle, Op.DstSize);
      break;
    }

    case AcAdreno::AcCommandOpKind::HostGenerateMipmaps: {
      if (!Op.MipGen || (Op.MipGen->MipCount <= 1u)) {
        break;
      }
      FlushIn (Op.DstHandle, Op.DstSize);
      bool     Locked = false;
      uint8_t *Base   = LockSurfaceOrCpu (Op.DstSurface, Op.DstPlane, false, Op.DstCpuPtr, &Locked);
      if (Base != nullptr) {
        const auto &Mg = *Op.MipGen;
        if (!Mg.Is3D) {
          for (uint32_t Slice = 0u; Slice < Mg.ArraySlices; ++Slice) {
            uint64_t SliceBase = static_cast<uint64_t> (Slice) * Mg.LayerSize;
            for (uint32_t Lvl = 1u; Lvl < Mg.MipCount; ++Lvl) {
              const auto &Sm = Mg.Levels[Lvl - 1u];
              const auto &Dm = Mg.Levels[Lvl];
              DownsampleMipSlice2x2 (Base + SliceBase + Sm.Offset, Sm.Width, Sm.Height, Sm.Pitch,
                                     Base + SliceBase + Dm.Offset, Dm.Width, Dm.Height, Dm.Pitch, Mg.Format, Op.Bpp);
            }
          }
        } else {
          for (uint32_t Lvl = 1u; Lvl < Mg.MipCount; ++Lvl) {
            const auto &Sm = Mg.Levels[Lvl - 1u];
            const auto &Dm = Mg.Levels[Lvl];
            for (uint32_t z = 0u; z < Dm.Depth; ++z) {
              uint32_t Sz0 = std::min (z * 2u, Sm.Depth - 1u);
              DownsampleMipSlice2x2 (Base + Sm.Offset + static_cast<uint64_t> (Sz0) * Sm.Size0, Sm.Width, Sm.Height,
                                     Sm.Pitch, Base + Dm.Offset + static_cast<uint64_t> (z) * Dm.Size0, Dm.Width,
                                     Dm.Height, Dm.Pitch, Mg.Format, Op.Bpp);
            }
          }
        }
      }
      if (Locked) {
        IOSurfaceUnlock (Op.DstSurface, 0, nullptr);
      }
      FlushOut (Op.DstHandle, Op.DstSize);
      break;
    }

    case AcAdreno::AcCommandOpKind::WaitEvent: {
      if ((Op.EventObj != nil) && [Op.EventObj respondsToSelector:@selector (signaledValue)]) {
        id<MTLSharedEvent> Ev = static_cast<id<MTLSharedEvent>> (Op.EventObj);
        for (uint32_t Spin = 0; (Ev.signaledValue < Op.EventValue) && (Spin < 20000u); ++Spin) {
          usleep (100u);
        }
      }
      break;
    }

    case AcAdreno::AcCommandOpKind::SignalEvent: {
      if ((Op.EventObj != nil) && [Op.EventObj respondsToSelector:@selector (signaledValue)] &&
          [Op.EventObj respondsToSelector:@selector (setSignaledValue:)]) {
        id<MTLSharedEvent> Ev = static_cast<id<MTLSharedEvent>> (Op.EventObj);
        if (Ev.signaledValue < Op.EventValue) {
          Ev.signaledValue = Op.EventValue;
        }
      }
      break;
    }

    default:
      break;
  }
}

} // namespace

// ============================================================================
// AcAdrenoMetalCommandQueue
// ============================================================================

@implementation AcAdrenoMetalCommandQueue {
  AcAdrenoMetalDevice *_device;
  dispatch_queue_t     _completionWorker;
  dispatch_queue_t     _customCompletionQueue;
  NSUInteger           _gpuPriority;
  NSUInteger           _bgGpuPriority;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLCommandQueueSPI");
}

- (instancetype)initWithDevice:(AcAdrenoMetalDevice *)device descriptor:(MTLCommandQueueDescriptor *)descriptor
{
  self = [super initWithDevice:device descriptor:descriptor];
  if (self == nil) {
    return nil;
  }
  _device                = device;
  _completionWorker      = dispatch_queue_create ("org.a64core.adreno.completion", DISPATCH_QUEUE_SERIAL);
  _customCompletionQueue = nil;
  _gpuPriority           = 2u;
  _bgGpuPriority         = 2u;
  return self;
}

- (void)setCompletionQueue:(dispatch_queue_t)queue
{
  _customCompletionQueue = queue;
}

- (dispatch_queue_t)completionQueue
{
  return (_customCompletionQueue != nil) ? _customCompletionQueue : _completionWorker;
}

- (BOOL)_setGPUPriority:(NSUInteger)priority backgroundPriority:(NSUInteger)bgPriority
{
  _gpuPriority   = priority;
  _bgGpuPriority = bgPriority;
  return YES;
}

- (BOOL)setGPUPriority:(NSUInteger)priority
{
  return [self _setGPUPriority:priority backgroundPriority:_bgGpuPriority];
}

- (BOOL)setGPUPriority:(NSUInteger)priority offset:(uint16_t)offset
{
  (void)offset;
  return [self _setGPUPriority:priority backgroundPriority:_bgGpuPriority];
}

- (NSUInteger)getGPUPriority
{
  return _gpuPriority;
}

- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority
{
  return [self _setGPUPriority:_gpuPriority backgroundPriority:priority];
}

- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(uint16_t)offset
{
  (void)offset;
  return [self _setGPUPriority:_gpuPriority backgroundPriority:priority];
}

- (NSUInteger)getBackgroundGPUPriority
{
  return _bgGpuPriority;
}

- (id<MTLDevice>)device
{
  return _device;
}

- (id<MTLCommandBuffer>)commandBuffer
{
  return [[AcAdrenoMetalCommandBuffer alloc] initWithQueue:self retainedReferences:YES];
}

- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences
{
  return [[AcAdrenoMetalCommandBuffer alloc] initWithQueue:self retainedReferences:NO];
}

- (void)submitCommandBuffers:(const id __unsafe_unretained *)buffers count:(NSUInteger)count
{
  for (NSUInteger i = 0; i < count; ++i) {
    AcAdrenoMetalCommandBuffer *Cb = static_cast<AcAdrenoMetalCommandBuffer *> (buffers[i]);
    if (Cb == nil) {
      continue;
    }

    uint64_t                                                   StartTime = mach_absolute_time ();
    std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>> Pools     = [Cb detachCommandPools];
    std::vector<AcAdreno::AcCommandOp>                         Ops       = [Cb commandOps];
    std::vector<AcAdreno::AcTrackedBuffer>                     Tracked   = [Cb trackedBuffers];

    bool HasAsyncEvent = false;
    for (const auto &Op : Ops) {
      if ((Op.Kind == AcAdreno::AcCommandOpKind::WaitEvent) || (Op.Kind == AcAdreno::AcCommandOpKind::SignalEvent)) {
        HasAsyncEvent = true;
        break;
      }
    }

    if (HasAsyncEvent) {
      // Run event-synchronized command buffers asynchronously on the serial worker queue so
      // submitCommandBuffers:count: never blocks or deadlocks cross-queue MTLSharedEvent waits.
      auto SharedPools =
        std::make_shared<std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>> (std::move (Pools));
      auto SharedOps     = std::make_shared<std::vector<AcAdreno::AcCommandOp>> (std::move (Ops));
      auto SharedTracked = std::make_shared<std::vector<AcAdreno::AcTrackedBuffer>> (std::move (Tracked));

      dispatch_async (_completionWorker, ^{
        NSError *ExecErr   = nil;
        uint64_t LastFence = 0ULL;

        {
          std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
          for (const auto &Tb : *SharedTracked) {
            if ((Tb.Handle != 0u) && (Tb.Size > 0u)) {
              [_device kmd]->FlushCache (Tb.Handle, 0u, Tb.Size, false);
            }
          }
          for (const auto &Entry : *SharedPools) {
            if (Entry && (Entry->Backing.Handle != 0u) && (Entry->Pool.GetUsedBytes () > 0u)) {
              [_device kmd]->FlushCache (Entry->Backing.Handle, 0u, Entry->Pool.GetUsedBytes (), false);
            }
          }
        }

        std::vector<AcAdrenoIbEntry> Batch;
        auto                         FlushBatch = [&] (bool WaitAfter) -> bool {
          if (Batch.empty ()) {
            return true;
          }
          uint64_t Fence = 0ULL;
          bool     Ok    = false;
          uint32_t Kr    = 0u;
          {
            std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
            Ok = [_device kmd]->SubmitIBs (Batch.data (), static_cast<uint32_t> (Batch.size ()), WaitAfter, &Fence);
            if (!Ok) {
              Kr = [_device kmd]->LastError ();
            }
          }
          Batch.clear ();
          if (!Ok) {
            char Msg[80];
            std::snprintf (Msg, sizeof (Msg), "AcQcomAdreno SubmitIBs failed (kr=0x%08x)", Kr);
            ExecErr = AcAdreno::AcMakeMetalError (10, Msg);
            return false;
          }
          LastFence = Fence;
          [_device logFirstSubmitOnce];
          return true;
        };

        for (const auto &Op : *SharedOps) {
          if (ExecErr != nil) {
            break;
          }
          if (Op.Kind == AcAdreno::AcCommandOpKind::GpuIb) {
            AcAdrenoIbEntry Entry = {Op.IbIova, Op.IbDwords, 0u};
            Batch.push_back (Entry);
            if (Batch.size () >= kAcAdrenoMaxBatchIBs) {
              if (!FlushBatch (false)) {
                break;
              }
            }
          } else {
            if (!FlushBatch (true)) {
              break;
            }
            if (LastFence != 0ULL) {
              std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
              [_device kmd]->WaitFence (LastFence, 10000u);
              LastFence = 0ULL;
            }
            ExecuteHostBlitOp (_device, Op);
          }
        }
        if (ExecErr == nil) {
          FlushBatch (false);
        }

        if ((ExecErr == nil) && (LastFence != 0ULL)) {
          bool WaitOk = false;
          {
            std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
            WaitOk = [_device kmd]->WaitFence (LastFence, 10000u);
          }
          if (!WaitOk) {
            ExecErr = AcAdreno::AcMakeMetalError (11, "AcQcomAdreno WaitFence timed out");
          }
        }

        {
          std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
          for (const auto &Tb : *SharedTracked) {
            if (Tb.Modified && (Tb.Handle != 0u) && (Tb.Size > 0u)) {
              [_device kmd]->FlushCache (Tb.Handle, 0u, Tb.Size, true);
            }
          }
        }

        uint64_t SchedEnd = mach_absolute_time ();
        [Cb didScheduleWithStartTime:StartTime endTime:SchedEnd error:ExecErr];

        for (auto &Entry : *SharedPools) {
          if (Entry) {
            [_device releaseCommandPool:std::move (Entry)];
          }
        }
        SharedPools->clear ();

        uint64_t         EndTime = mach_absolute_time ();
        dispatch_queue_t TargetQ = _customCompletionQueue;
        if (TargetQ != nil) {
          dispatch_async (TargetQ, ^{
            [self commandBufferDidComplete:Cb startTime:StartTime completionTime:EndTime error:ExecErr];
          });
        } else {
          [self commandBufferDidComplete:Cb startTime:StartTime completionTime:EndTime error:ExecErr];
        }
      });
      continue;
    }

    NSError *SubmitErr = nil;
    uint64_t LastFence = 0ULL;

    // Clean CPU caches for all shared/IOSurface inputs and the command buffer's IB pool.
    {
      std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
      for (const auto &Tb : Tracked) {
        if ((Tb.Handle != 0u) && (Tb.Size > 0u)) {
          [_device kmd]->FlushCache (Tb.Handle, 0u, Tb.Size, false);
        }
      }
      for (const auto &Entry : Pools) {
        if (Entry && (Entry->Backing.Handle != 0u) && (Entry->Pool.GetUsedBytes () > 0u)) {
          [_device kmd]->FlushCache (Entry->Backing.Handle, 0u, Entry->Pool.GetUsedBytes (), false);
        }
      }
    }

    std::vector<AcAdrenoIbEntry> Batch;
    auto                         FlushBatch = [&] (bool WaitAfter) -> bool {
      if (Batch.empty ()) {
        return true;
      }
      uint64_t Fence = 0ULL;
      bool     Ok    = false;
      uint32_t Kr    = 0u;
      {
        std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
        Ok = [_device kmd]->SubmitIBs (Batch.data (), static_cast<uint32_t> (Batch.size ()), WaitAfter, &Fence);
        if (!Ok) {
          Kr = [_device kmd]->LastError ();
        }
      }
      Batch.clear ();
      if (!Ok) {
        char Msg[80];
        std::snprintf (Msg, sizeof (Msg), "AcQcomAdreno SubmitIBs failed (kr=0x%08x)", Kr);
        SubmitErr = AcAdreno::AcMakeMetalError (10, Msg);
        return false;
      }
      LastFence = Fence;
      [_device logFirstSubmitOnce];
      return true;
    };

    for (const auto &Op : Ops) {
      if (SubmitErr != nil) {
        break;
      }
      if (Op.Kind == AcAdreno::AcCommandOpKind::GpuIb) {
        AcAdrenoIbEntry Entry = {Op.IbIova, Op.IbDwords, 0u};
        Batch.push_back (Entry);
        if (Batch.size () >= kAcAdrenoMaxBatchIBs) {
          if (!FlushBatch (false)) {
            break;
          }
        }
      } else {
        // Maintain strict command order around host-synchronized blits and events.
        if (!FlushBatch (true)) {
          break;
        }
        if (LastFence != 0ULL) {
          std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
          [_device kmd]->WaitFence (LastFence, 10000u);
          LastFence = 0ULL;
        }
        ExecuteHostBlitOp (_device, Op);
      }
    }
    if (SubmitErr == nil) {
      FlushBatch (false);
    }

    // When this command buffer writes to shared/IOSurface backing stores, wait for GPU completion
    // and invalidate CPU caches before signaling didSchedule so display consumers never scan out
    // partially rendered frames or stale cache lines.
    bool HasModified = false;
    for (const auto &Tb : Tracked) {
      if (Tb.Modified && (Tb.Handle != 0u) && (Tb.Size > 0u)) {
        HasModified = true;
        break;
      }
    }

    bool AlreadyInvalidated = false;
    if ((SubmitErr == nil) && (LastFence != 0ULL) && HasModified) {
      bool WaitOk = false;
      {
        std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
        WaitOk = [_device kmd]->WaitFence (LastFence, 10000u);
        for (const auto &Tb : Tracked) {
          if (Tb.Modified && (Tb.Handle != 0u) && (Tb.Size > 0u)) {
            [_device kmd]->FlushCache (Tb.Handle, 0u, Tb.Size, true);
          }
        }
      }
      LastFence          = 0ULL;
      AlreadyInvalidated = true;
      if (!WaitOk) {
        SubmitErr = AcAdreno::AcMakeMetalError (11, "AcQcomAdreno WaitFence timed out");
      }
    }

    uint64_t SchedEnd = mach_absolute_time ();
    [Cb didScheduleWithStartTime:StartTime endTime:SchedEnd error:SubmitErr];

    // Capture pools for asynchronous release after GPU fence completion.
    using PoolVec      = std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>;
    auto SharedPools   = std::make_shared<PoolVec> (std::move (Pools));
    auto SharedTracked = std::make_shared<std::vector<AcAdreno::AcTrackedBuffer>> (std::move (Tracked));

    dispatch_async (_completionWorker, ^{
      NSError *CompErr = SubmitErr;
      if ((CompErr == nil) && (LastFence != 0ULL)) {
        bool WaitOk = false;
        {
          std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
          WaitOk = [_device kmd]->WaitFence (LastFence, 10000u);
        }
        if (!WaitOk) {
          CompErr = AcAdreno::AcMakeMetalError (11, "AcQcomAdreno WaitFence timed out");
        }
      }

      // Invalidate CPU caches on all GPU-written shared/IOSurface buffers so CPU readback sees fresh DRAM.
      if (!AlreadyInvalidated) {
        std::lock_guard<std::mutex> Lock ([_device kmdMutex]);
        for (const auto &Tb : *SharedTracked) {
          if (Tb.Modified && (Tb.Handle != 0u) && (Tb.Size > 0u)) {
            [_device kmd]->FlushCache (Tb.Handle, 0u, Tb.Size, true);
          }
        }
      }

      for (auto &Entry : *SharedPools) {
        if (Entry) {
          [_device releaseCommandPool:std::move (Entry)];
        }
      }
      SharedPools->clear ();

      uint64_t         EndTime = mach_absolute_time ();
      dispatch_queue_t TargetQ = _customCompletionQueue;
      if (TargetQ != nil) {
        dispatch_async (TargetQ, ^{
          [self commandBufferDidComplete:Cb startTime:StartTime completionTime:EndTime error:CompErr];
        });
      } else {
        [self commandBufferDidComplete:Cb startTime:StartTime completionTime:EndTime error:CompErr];
      }
    });
  }
}

- (void)addResidencySet:(id)residencySet
{
  (void)residencySet;
}

- (void)addResidencySets:(const id __unsafe_unretained *)residencySets count:(NSUInteger)count
{
  (void)residencySets;
  (void)count;
}

- (void)removeResidencySet:(id)residencySet
{
  (void)residencySet;
}

- (void)removeResidencySets:(const id __unsafe_unretained *)residencySets count:(NSUInteger)count
{
  (void)residencySets;
  (void)count;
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
// AcAdrenoMetalCommandBuffer
// ============================================================================

@implementation AcAdrenoMetalCommandBuffer {
  AcAdrenoMetalDevice                                       *_device;
  std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>> _pools;
  std::vector<AcAdreno::AcCommandOp>                         _ops;
  std::vector<AcAdreno::AcTrackedBuffer>                     _trackedBuffers;
  NSMutableArray                                            *_retainedResources;
  NSUInteger                                                 _protectionOptions;
}

+ (void)load
{
  AcAttachRuntimeProtocol (self, "MTLCommandBufferSPI");
}

- (instancetype)initWithQueue:(AcAdrenoMetalCommandQueue *)queue retainedReferences:(BOOL)retainedReferences
{
  self = [super initWithQueue:queue retainedReferences:retainedReferences synchronousDebugMode:NO];
  if (self == nil) {
    return nil;
  }
  _device            = static_cast<AcAdrenoMetalDevice *> (queue.device);
  _retainedResources = [[NSMutableArray alloc] init];
  _protectionOptions = 0u;
  return self;
}

- (void)dealloc
{
  if (_device != nil) {
    for (auto &Entry : _pools) {
      if (Entry) {
        [_device releaseCommandPool:std::move (Entry)];
      }
    }
  }
  _pools.clear ();
}

- (id<MTLDevice>)device
{
  return _device;
}

- (AcAdrenoMetalDevice *)adrenoDevice
{
  return _device;
}

- (AcAdreno::AcCommandPoolEntry *)ensureCommandPool
{
  constexpr uint64_t kMinHeadroom = 256u * 1024u;
  if (!_pools.empty () && _pools.back ()) {
    const auto &Cur = *_pools.back ();
    uint64_t    Cap = Cur.Pool.GetBacking ().Size;
    uint64_t    Use = Cur.Pool.GetUsedBytes ();
    if ((Cap > Use) && ((Cap - Use) >= kMinHeadroom)) {
      return _pools.back ().get ();
    }
  }
  auto Fresh = [_device acquireCommandPool];
  if (!Fresh) {
    return !_pools.empty () ? _pools.back ().get () : nullptr;
  }
  _pools.push_back (std::move (Fresh));
  return _pools.back ().get ();
}

- (bool)uploadTransientBytes:(const void *)bytes length:(NSUInteger)length outGpuIova:(uint64_t *)outGpuIova
{
  if ((bytes == nullptr) || (length == 0u) || (outGpuIova == nullptr)) {
    return false;
  }
  AcAdreno::AcCommandPoolEntry *Entry = [self ensureCommandPool];
  if (Entry == nullptr) {
    return false;
  }
  AcAdreno::AcPoolSlice Slice;
  if (!Entry->Pool.Upload (bytes, static_cast<size_t> (length), 64u, &Slice)) {
    auto Fresh = [_device acquireCommandPool];
    if (!Fresh || !Fresh->Pool.Upload (bytes, static_cast<size_t> (length), 64u, &Slice)) {
      if (Fresh) {
        [_device releaseCommandPool:std::move (Fresh)];
      }
      return false;
    }
    _pools.push_back (std::move (Fresh));
  }
  *outGpuIova = Slice.GpuIova;
  return true;
}

- (void)retainResource:(id)resource
{
  if (resource != nil) {
    [_retainedResources addObject:resource];
  }
}

- (void)trackBufferHandle:(uint32_t)handle size:(uint64_t)size modified:(BOOL)modified
{
  if ((handle == 0u) || (size == 0u)) {
    return;
  }
  for (auto &Tb : _trackedBuffers) {
    if (Tb.Handle == handle) {
      Tb.Size     = std::max (Tb.Size, size);
      Tb.Modified = Tb.Modified || (modified ? true : false);
      return;
    }
  }
  _trackedBuffers.push_back ({handle, size, modified ? true : false});
}

- (void)appendCommandOp:(const AcAdreno::AcCommandOp &)op
{
  _ops.push_back (op);
}

- (const std::vector<AcAdreno::AcCommandOp> &)commandOps
{
  return _ops;
}

- (const std::vector<AcAdreno::AcTrackedBuffer> &)trackedBuffers
{
  return _trackedBuffers;
}

- (std::vector<std::unique_ptr<AcAdreno::AcCommandPoolEntry>>)detachCommandPools
{
  return std::move (_pools);
}

- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor
{
  return [[AcAdrenoMetalRenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:renderPassDescriptor];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoder
{
  return [[AcAdrenoMetalComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType
{
  (void)dispatchType;
  return [[AcAdrenoMetalComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)computePassDescriptor
{
  (void)computePassDescriptor;
  return [[AcAdrenoMetalComputeCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoder
{
  return [[AcAdrenoMetalBlitCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor
{
  (void)blitPassDescriptor;
  return [[AcAdrenoMetalBlitCommandEncoder alloc] initWithCommandBuffer:self];
}

- (id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
  (MTLRenderPassDescriptor *)renderPassDescriptor
{
  (void)renderPassDescriptor;
  return nil;
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value
{
  if (event == nil) {
    return;
  }
  [self retainResource:event];
  AcAdreno::AcCommandOp Op;
  Op.Kind       = AcAdreno::AcCommandOpKind::SignalEvent;
  Op.EventObj   = event;
  Op.EventValue = value;
  [self appendCommandOp:Op];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value
{
  if (event == nil) {
    return;
  }
  [self retainResource:event];
  AcAdreno::AcCommandOp Op;
  Op.Kind       = AcAdreno::AcCommandOpKind::WaitEvent;
  Op.EventObj   = event;
  Op.EventValue = value;
  [self appendCommandOp:Op];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(unsigned int)timeout
{
  (void)timeout;
  [self encodeWaitForEvent:event value:value];
}

- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event
{
  (void)event;
}

- (NSUInteger)protectionOptions
{
  return _protectionOptions;
}

- (void)setProtectionOptions:(NSUInteger)options
{
  _protectionOptions = options;
}

- (void)addPurgedHeap:(id<MTLHeap>)heap
{
  (void)heap;
}

- (void)commitWithDeadline:(uint64_t)deadline
{
  (void)deadline;
  [self commit];
}

- (void)setResponsibleTaskIDs:(const uint32_t *)taskIDs count:(unsigned int)count
{
  (void)taskIDs;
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
