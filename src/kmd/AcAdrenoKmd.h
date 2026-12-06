/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "AcAdrenoAbi.h"

namespace AcAdreno {

struct AcGpuBuffer {
  uint32_t Handle      = 0;
  uint64_t GpuIova     = 0;
  uint8_t *CpuPtr      = nullptr;
  uint64_t Size        = 0;
  bool     Uncached    = true;
  uint32_t Width       = 0;
  uint32_t Height      = 0;
  uint32_t BytesPerRow = 0;
  uint32_t PixelFormat = 0;
};

struct AcPoolSlice {
  uint8_t *CpuPtr  = nullptr;
  uint64_t GpuIova = 0;
  uint64_t Offset  = 0;
  size_t   Size    = 0;
};

// Sub-allocator over a single write-combined GPU buffer for IBs, shaders, UBOs, and descriptors.
class AcLinearPool {
public:
  AcLinearPool () = default;
  explicit AcLinearPool (const AcGpuBuffer &Backing)
  {
    Reset (Backing);
  }

  void Reset (const AcGpuBuffer &Backing)
  {
    mBacking = Backing;
    mCursor  = 0;
  }

  void Rewind ()
  {
    mCursor = 0;
  }

  bool Alloc (size_t Size, size_t Align, AcPoolSlice *OutSlice);
  bool Upload (const void *Data, size_t Size, size_t Align, AcPoolSlice *OutSlice);

  const AcGpuBuffer &GetBacking () const
  {
    return mBacking;
  }
  uint64_t GetUsedBytes () const
  {
    return mCursor;
  }

private:
  AcGpuBuffer mBacking;
  uint64_t    mCursor = 0;
};

class AcAdrenoKmd {
public:
  AcAdrenoKmd () = default;
  ~AcAdrenoKmd ();

  AcAdrenoKmd (const AcAdrenoKmd &)            = delete;
  AcAdrenoKmd &operator= (const AcAdrenoKmd &) = delete;

  // Opens a live IOKit connection to AcQcomAdreno (macOS only; pass Service=0 to auto-match).
  bool Open (uint32_t ServicePort = 0u, std::string *OutError = nullptr);
  // Initializes an offline loopback mock allocator for host unit tests (Linux/macOS).
  bool OpenOfflineMock (uint32_t ChipId = 0x06090000u);
  void Close ();

  bool IsOpen () const
  {
    return mOpen;
  }
  bool IsOfflineMock () const
  {
    return mOfflineMock;
  }
  uint32_t LastError () const
  {
    return mLastError;
  }

  bool GetInfo (AcAdrenoDeviceInfo *OutInfo) const;
  bool AllocBuffer (size_t Size, bool Uncached, AcGpuBuffer *OutBuf);
  bool FreeBuffer (AcGpuBuffer &Buf);
  bool MapIOSurface (uint32_t SurfaceId, AcGpuBuffer *OutBuf);
  bool SubmitIB (uint64_t IbIova, uint32_t IbDwords, bool Wait, uint64_t *OutFence = nullptr);
  bool SubmitIBs (const AcAdrenoIbEntry *Entries, uint32_t Count, bool Wait, uint64_t *OutFence = nullptr);
  bool WaitFence (uint64_t Fence, uint32_t TimeoutMs = 5000u);
  bool FlushCache (uint32_t Handle, uint64_t Offset, uint64_t Size, bool Invalidate = false);
  bool Blit2D (const AcAdrenoBlit2DReq &Req, uint64_t *OutFence = nullptr);
  bool Log (const char *Message);

private:
  bool               mOpen        = false;
  bool               mOfflineMock = false;
  uint32_t           mConnect     = 0u; // io_connect_t on macOS
  AcAdrenoDeviceInfo mMockInfo    = {};
  uint32_t           mMockHandle  = 1u;
  uint64_t           mMockIova    = 0x0000000100000000ULL;
  uint64_t           mMockFence   = 0u;
  uint32_t           mLastError   = 0u;

  struct MockAlloc {
    uint32_t Handle = 0;
    void    *Ptr    = nullptr;
  };
  std::vector<MockAlloc> mMockAllocs;
};

} // namespace AcAdreno
