/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "kmd/AcAdrenoKmd.h"

#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#endif

namespace AcAdreno {

namespace {

void
SetErr (std::string *OutError, const std::string &Msg)
{
  if (OutError != nullptr) {
    *OutError = Msg;
  }
}

} // namespace

bool
AcLinearPool::Alloc (size_t Size, size_t Align, AcPoolSlice *OutSlice)
{
  if ((OutSlice == nullptr) || (mBacking.CpuPtr == nullptr) || (Size == 0u)) {
    return false;
  }
  size_t   EffAlign = (Align < 4u) ? 4u : Align;
  uint64_t Aligned  = (mCursor + EffAlign - 1u) & ~(static_cast<uint64_t> (EffAlign) - 1u);
  if (Aligned + Size > mBacking.Size) {
    return false;
  }
  OutSlice->CpuPtr  = mBacking.CpuPtr + Aligned;
  OutSlice->GpuIova = mBacking.GpuIova + Aligned;
  OutSlice->Offset  = Aligned;
  OutSlice->Size    = Size;
  mCursor           = Aligned + Size;
  return true;
}

bool
AcLinearPool::Upload (const void *Data, size_t Size, size_t Align, AcPoolSlice *OutSlice)
{
  if ((Data == nullptr) || !Alloc (Size, Align, OutSlice)) {
    return false;
  }
  std::memcpy (OutSlice->CpuPtr, Data, Size);
  return true;
}

AcAdrenoKmd::~AcAdrenoKmd ()
{
  Close ();
}

bool
AcAdrenoKmd::OpenOfflineMock (uint32_t ChipId)
{
  Close ();
  mOfflineMock            = true;
  mOpen                   = true;
  mMockInfo               = {};
  mMockInfo.abiVersion    = kAcAdrenoAbiVersion;
  mMockInfo.chipId        = ChipId;
  mMockInfo.gmemSizeBytes = 0x00100000u;
  mMockInfo.maxFreqMhz    = 680u;
  mMockInfo.flags         = kAcAdrenoInfoHwReady | kAcAdrenoInfoZapLoaded;
  return true;
}

bool
AcAdrenoKmd::Open (uint32_t ServicePort, std::string *OutError)
{
  Close ();

#if defined(__APPLE__)
  io_service_t Svc    = static_cast<io_service_t> (ServicePort);
  bool         OwnSvc = false;
  if (Svc == IO_OBJECT_NULL) {
    CFMutableDictionaryRef Match = IOServiceMatching ("AcQcomAdreno");
    if (Match == nullptr) {
      SetErr (OutError, "IOServiceMatching(AcQcomAdreno) failed");
      return false;
    }
    Svc    = IOServiceGetMatchingService (kIOMainPortDefault, Match);
    OwnSvc = true;
    if (Svc == IO_OBJECT_NULL) {
      SetErr (OutError, "AcQcomAdreno IORegistry service not found");
      return false;
    }
  }

  io_connect_t  Conn = IO_OBJECT_NULL;
  kern_return_t Kr   = IOServiceOpen (Svc, mach_task_self (), kAcAdrenoClientType, &Conn);
  if (OwnSvc) {
    IOObjectRelease (Svc);
  }
  if ((Kr != KERN_SUCCESS) || (Conn == IO_OBJECT_NULL)) {
    SetErr (OutError, "IOServiceOpen(AcQcomAdreno) failed");
    return false;
  }

  mConnect     = static_cast<uint32_t> (Conn);
  mOpen        = true;
  mOfflineMock = false;
  return true;
#else
  (void)ServicePort;
  SetErr (OutError, "Live AcQcomAdreno KMD requires macOS; use OpenOfflineMock() on Linux");
  return false;
#endif
}

void
AcAdrenoKmd::Close ()
{
  if (mOfflineMock) {
    for (auto &A : mMockAllocs) {
      std::free (A.Ptr);
    }
    mMockAllocs.clear ();
  }
#if defined(__APPLE__)
  if (!mOfflineMock && (mConnect != 0u)) {
    IOServiceClose (static_cast<io_connect_t> (mConnect));
    mConnect = 0u;
  }
#endif
  mOpen        = false;
  mOfflineMock = false;
}

bool
AcAdrenoKmd::GetInfo (AcAdrenoDeviceInfo *OutInfo) const
{
  if (!mOpen || (OutInfo == nullptr)) {
    return false;
  }
  if (mOfflineMock) {
    *OutInfo = mMockInfo;
    return true;
  }
#if defined(__APPLE__)
  size_t        OutSz = sizeof (*OutInfo);
  kern_return_t Kr = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodGetInfo, nullptr,
                                                0u, OutInfo, &OutSz);
  return (Kr == KERN_SUCCESS) && (OutSz >= sizeof (*OutInfo));
#else
  return false;
#endif
}

bool
AcAdrenoKmd::AllocBuffer (size_t Size, bool Uncached, AcGpuBuffer *OutBuf)
{
  if (!mOpen || (OutBuf == nullptr) || (Size == 0u)) {
    return false;
  }
  *OutBuf = AcGpuBuffer{};

  if (mOfflineMock) {
    size_t Aligned = (Size + 0x3FFFu) & ~size_t (0x3FFFu);
    void  *Mem     = nullptr;
    if (posix_memalign (&Mem, 4096u, Aligned) != 0) {
      return false;
    }
    std::memset (Mem, 0, Aligned);
    uint32_t Handle = mMockHandle++;
    uint64_t Iova   = mMockIova;
    mMockIova += (Aligned + 0xFFFFULL) & ~0xFFFFULL;
    mMockAllocs.push_back ({Handle, Mem});

    OutBuf->Handle   = Handle;
    OutBuf->GpuIova  = Iova;
    OutBuf->CpuPtr   = static_cast<uint8_t *> (Mem);
    OutBuf->Size     = Aligned;
    OutBuf->Uncached = Uncached;
    return true;
  }

#if defined(__APPLE__)
  AcAdrenoAllocReq Req    = {};
  Req.size                = static_cast<uint64_t> (Size);
  Req.flags               = Uncached ? kAcAdrenoAllocUncached : 0u;
  AcAdrenoAllocResp Resp  = {};
  size_t            OutSz = sizeof (Resp);
  kern_return_t Kr = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodAllocBuffer, &Req,
                                                sizeof (Req), &Resp, &OutSz);
  if ((Kr != KERN_SUCCESS) || (OutSz < sizeof (Resp))) {
    return false;
  }
  OutBuf->Handle   = Resp.handle;
  OutBuf->GpuIova  = Resp.gpuIova;
  OutBuf->CpuPtr   = reinterpret_cast<uint8_t *> (static_cast<uintptr_t> (Resp.cpuAddress));
  OutBuf->Size     = Resp.size;
  OutBuf->Uncached = Uncached;
  return true;
#else
  return false;
#endif
}

bool
AcAdrenoKmd::FreeBuffer (AcGpuBuffer &Buf)
{
  if (!mOpen || (Buf.Handle == 0u)) {
    return false;
  }
  if (mOfflineMock) {
    for (auto It = mMockAllocs.begin (); It != mMockAllocs.end (); ++It) {
      if (It->Handle == Buf.Handle) {
        std::free (It->Ptr);
        mMockAllocs.erase (It);
        Buf = AcGpuBuffer{};
        return true;
      }
    }
    return false;
  }
#if defined(__APPLE__)
  uint64_t      In = Buf.Handle;
  kern_return_t Kr = IOConnectCallScalarMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodFreeBuffer, &In,
                                                1u, nullptr, nullptr);
  Buf              = AcGpuBuffer{};
  return Kr == KERN_SUCCESS;
#else
  return false;
#endif
}

bool
AcAdrenoKmd::MapIOSurface (uint32_t SurfaceId, AcGpuBuffer *OutBuf)
{
  if (!mOpen || (OutBuf == nullptr) || mOfflineMock) {
    return false;
  }
#if defined(__APPLE__)
  AcAdrenoMapSurfaceReq Req   = {SurfaceId, 0u};
  AcAdrenoAllocResp     Resp  = {};
  size_t                OutSz = sizeof (Resp);
  kern_return_t Kr = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodMapIOSurface, &Req,
                                                sizeof (Req), &Resp, &OutSz);
  if ((Kr != KERN_SUCCESS) || (OutSz < sizeof (Resp))) {
    return false;
  }
  *OutBuf             = AcGpuBuffer{};
  OutBuf->Handle      = Resp.handle;
  OutBuf->GpuIova     = Resp.gpuIova;
  OutBuf->CpuPtr      = reinterpret_cast<uint8_t *> (static_cast<uintptr_t> (Resp.cpuAddress));
  OutBuf->Size        = Resp.size;
  OutBuf->Width       = Resp.width;
  OutBuf->Height      = Resp.height;
  OutBuf->BytesPerRow = Resp.bytesPerRow;
  OutBuf->PixelFormat = Resp.pixelFormat;
  return true;
#else
  (void)SurfaceId;
  return false;
#endif
}

bool
AcAdrenoKmd::SubmitIB (uint64_t IbIova, uint32_t IbDwords, bool Wait, uint64_t *OutFence)
{
  if (!mOpen || (IbIova == 0u) || (IbDwords == 0u)) {
    return false;
  }
  if (mOfflineMock) {
    ++mMockFence;
    mMockInfo.submittedFence = mMockFence;
    mMockInfo.completedFence = mMockFence;
    if (OutFence != nullptr) {
      *OutFence = mMockFence;
    }
    return true;
  }
#if defined(__APPLE__)
  AcAdrenoSubmitReq  Req   = {IbIova, IbDwords, Wait ? kAcAdrenoSubmitWait : 0u};
  AcAdrenoSubmitResp Resp  = {};
  size_t             OutSz = sizeof (Resp);
  kern_return_t Kr = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodSubmitIB, &Req,
                                                sizeof (Req), &Resp, &OutSz);
  if ((Kr != KERN_SUCCESS) || (OutSz < sizeof (Resp))) {
    return false;
  }
  if (OutFence != nullptr) {
    *OutFence = Resp.fence;
  }
  return true;
#else
  return false;
#endif
}

bool
AcAdrenoKmd::SubmitIBs (const AcAdrenoIbEntry *Entries, uint32_t Count, bool Wait, uint64_t *OutFence)
{
  if (!mOpen || (Entries == nullptr) || (Count == 0u) || (Count > kAcAdrenoMaxBatchIBs)) {
    return false;
  }
  if (mOfflineMock) {
    ++mMockFence;
    mMockInfo.submittedFence = mMockFence;
    mMockInfo.completedFence = mMockFence;
    if (OutFence != nullptr) {
      *OutFence = mMockFence;
    }
    return true;
  }
#if defined(__APPLE__)
  AcAdrenoSubmitBatchReq Req = {};
  Req.count                  = Count;
  Req.flags                  = Wait ? kAcAdrenoSubmitWait : 0u;
  std::memcpy (Req.entries, Entries, Count * sizeof (AcAdrenoIbEntry));
  AcAdrenoSubmitResp Resp  = {};
  size_t             OutSz = sizeof (Resp);
  kern_return_t Kr = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodSubmitIBs, &Req,
                                                sizeof (Req), &Resp, &OutSz);
  mLastError       = static_cast<uint32_t> (Kr);
  if ((Kr != KERN_SUCCESS) || (OutSz < sizeof (Resp))) {
    return false;
  }
  if (OutFence != nullptr) {
    *OutFence = Resp.fence;
  }
  return true;
#else
  return false;
#endif
}

bool
AcAdrenoKmd::WaitFence (uint64_t Fence, uint32_t TimeoutMs)
{
  if (!mOpen) {
    return false;
  }
  if (mOfflineMock) {
    return true;
  }
#if defined(__APPLE__)
  uint64_t      In[2] = {Fence, TimeoutMs};
  kern_return_t Kr = IOConnectCallScalarMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodWaitFence, In, 2u,
                                                nullptr, nullptr);
  return Kr == KERN_SUCCESS;
#else
  (void)Fence;
  (void)TimeoutMs;
  return false;
#endif
}

bool
AcAdrenoKmd::FlushCache (uint32_t Handle, uint64_t Offset, uint64_t Size, bool Invalidate)
{
  if (!mOpen) {
    return false;
  }
  if (mOfflineMock) {
    return true;
  }
#if defined(__APPLE__)
  uint64_t      In[4] = {Handle, Offset, Size, Invalidate ? 1ULL : 0ULL};
  kern_return_t Kr = IOConnectCallScalarMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodFlushCache, In, 4u,
                                                nullptr, nullptr);
  return Kr == KERN_SUCCESS;
#else
  (void)Handle;
  (void)Offset;
  (void)Size;
  (void)Invalidate;
  return false;
#endif
}

bool
AcAdrenoKmd::Blit2D (const AcAdrenoBlit2DReq &Req, uint64_t *OutFence)
{
  if (!mOpen) {
    return false;
  }
  if (mOfflineMock) {
    ++mMockFence;
    if (OutFence != nullptr) {
      *OutFence = mMockFence;
    }
    return true;
  }
#if defined(__APPLE__)
  AcAdrenoSubmitResp Resp  = {};
  size_t             OutSz = sizeof (Resp);
  kern_return_t      Kr = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodBlit2D, &Req,
                                                     sizeof (Req), &Resp, &OutSz);
  if ((Kr != KERN_SUCCESS) || (OutSz < sizeof (Resp))) {
    return false;
  }
  if (OutFence != nullptr) {
    *OutFence = Resp.fence;
  }
  return true;
#else
  (void)Req;
  return false;
#endif
}

bool
AcAdrenoKmd::Log (const char *Message)
{
  if (!mOpen || (Message == nullptr)) {
    return false;
  }
  size_t Len = std::strlen (Message);
  if (Len == 0u) {
    return true;
  }
  if (mOfflineMock) {
    return true;
  }
#if defined(__APPLE__)
  size_t        SendLen = (Len < 191u) ? Len : 191u;
  kern_return_t Kr      = IOConnectCallStructMethod (static_cast<io_connect_t> (mConnect), kAcAdrenoMethodLog, Message,
                                                     SendLen, nullptr, nullptr);
  return Kr == KERN_SUCCESS;
#else
  return false;
#endif
}

} // namespace AcAdreno
