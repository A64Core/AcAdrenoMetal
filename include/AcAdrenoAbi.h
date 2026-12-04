/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: (GPL-2.0-only OR BSD-3-Clause)
 */

#ifndef AC_ADRENO_ABI_H_
#define AC_ADRENO_ABI_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static const uint32_t kAcAdrenoAbiVersion = 1u;
static const uint32_t kAcAdrenoClientType = 0u;

enum AcAdrenoMethod {
  kAcAdrenoMethodGetInfo      = 0u,
  kAcAdrenoMethodAllocBuffer  = 1u,
  kAcAdrenoMethodFreeBuffer   = 2u,
  kAcAdrenoMethodMapIOSurface = 3u,
  kAcAdrenoMethodSubmitIB     = 4u,
  kAcAdrenoMethodWaitFence    = 5u,
  kAcAdrenoMethodBlit2D       = 6u,
  kAcAdrenoMethodFlushCache   = 7u,
  kAcAdrenoMethodLog          = 8u,
  kAcAdrenoMethodSubmitIBs    = 9u,
  kAcAdrenoMethodCount        = 10u,
};

enum AcAdrenoInfoFlags {
  kAcAdrenoInfoHwReady    = (1u << 0),
  kAcAdrenoInfoZapLoaded  = (1u << 1),
  kAcAdrenoInfoTest2DPass = (1u << 2),
  kAcAdrenoInfoCopy2DPass = (1u << 3),
};

enum AcAdrenoAllocFlags {
  kAcAdrenoAllocUncached = (1u << 0),
};

enum AcAdrenoSubmitFlags {
  kAcAdrenoSubmitWait      = (1u << 0),
  kAcAdrenoBlitRotateShift = 4u, // bits [6:4]: 0=0, 1=90CW, 2=180, 3=270CW
  kAcAdrenoBlitRotateMask  = (7u << 4),
  kAcAdrenoBlitBlendOver   = (1u << 7), // premultiplied SRC_OVER alpha blend
};

enum AcAdrenoBlitOp {
  kAcAdrenoBlitOpFill = 0u,
  kAcAdrenoBlitOpCopy = 1u,
};

enum AcAdrenoColorSwap {
  kAcAdrenoSwapRgba = 0u, // WZYX -> [R, G, B, A]
  kAcAdrenoSwapBgra = 1u, // WXYZ -> [B, G, R, A]
};

struct AcAdrenoDeviceInfo {
  uint32_t abiVersion;
  uint32_t chipId;
  uint32_t gmemSizeBytes;
  uint32_t maxFreqMhz;
  uint32_t flags;
  uint32_t reserved;
  uint64_t completedFence;
  uint64_t submittedFence;
  uint64_t irqCount;
  uint64_t registryId;
};

struct AcAdrenoAllocReq {
  uint64_t size;
  uint32_t flags;
  uint32_t reserved;
};

struct AcAdrenoMapSurfaceReq {
  uint32_t surfaceId;
  uint32_t flags;
};

struct AcAdrenoAllocResp {
  uint32_t handle;
  uint32_t width;
  uint32_t height;
  uint32_t bytesPerRow;
  uint32_t pixelFormat;
  uint32_t reserved;
  uint64_t gpuIova;
  uint64_t cpuAddress;
  uint64_t size;
};

struct AcAdrenoSubmitReq {
  uint64_t ibGpuIova;
  uint32_t ibDwords;
  uint32_t flags;
};

static const uint32_t kAcAdrenoMaxBatchIBs = 128u;

struct AcAdrenoIbEntry {
  uint64_t ibGpuIova;
  uint32_t ibDwords;
  uint32_t reserved;
};

struct AcAdrenoSubmitBatchReq {
  uint32_t        count;
  uint32_t        flags;
  AcAdrenoIbEntry entries[kAcAdrenoMaxBatchIBs];
};

struct AcAdrenoSubmitResp {
  uint64_t fence;
};

struct AcAdrenoBlit2DReq {
  uint32_t op;       // AcAdrenoBlitOp
  uint32_t flags;    // AcAdrenoSubmitFlags
  uint64_t dstIova;  // 64-byte aligned GPU IOVA
  uint32_t dstPitch; // 64-byte aligned bytes per row
  uint32_t dstSwap;  // AcAdrenoColorSwap
  uint32_t dstX;
  uint32_t dstY;
  uint32_t width;
  uint32_t height;
  uint64_t srcIova;   // 16-byte aligned GPU IOVA (copy only)
  uint32_t srcPitch;  // 64-byte aligned bytes per row (copy only)
  uint32_t srcWidth;  // source texture width (copy only)
  uint32_t srcHeight; // source texture height (copy only)
  uint32_t srcSwap;   // AcAdrenoColorSwap (copy only)
  uint32_t srcX;
  uint32_t srcY;
  uint32_t colorRgba[4]; // 0..255 per channel for fill (R, G, B, A)
};

#ifdef __cplusplus
}
#endif

#endif // AC_ADRENO_ABI_H_
