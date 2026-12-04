/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace AcAdreno {

enum class AcMetallibFunctionType : uint8_t {
  Vertex      = 0,
  Fragment    = 1,
  Kernel      = 2,
  Visible     = 3,
  Stitchable  = 4,
  Unqualified = 5,
  Unknown     = 0xFF,
};

struct AcMetallibFunctionEntry {
  std::string            Name;
  AcMetallibFunctionType Type            = AcMetallibFunctionType::Unknown;
  uint64_t               PublicMdOffset  = 0;
  uint64_t               PrivateMdOffset = 0;
  uint64_t               BitcodeOffset   = 0;
  uint64_t               BitcodeSize     = 0;
  uint16_t               AirVersionMajor = 0;
  uint16_t               AirVersionMinor = 0;
  uint16_t               MslVersionMajor = 0;
  uint16_t               MslVersionMinor = 0;
};

class AcMetallibArchive {
public:
  AcMetallibArchive () = default;

  // Loads a single MTLB buffer or a Fat Mach-O (0xCAFEBABE) container and selects the AIR64 slice.
  bool Load (const uint8_t *Data, size_t Size, std::string *OutError = nullptr);
  bool LoadFile (const std::string &Path, std::string *OutError = nullptr);

  uint16_t GetFormatVersionMajor () const
  {
    return mFormatMajor;
  }
  uint16_t GetFormatVersionMinor () const
  {
    return mFormatMinor;
  }

  const std::vector<AcMetallibFunctionEntry> &GetFunctions () const
  {
    return mFunctions;
  }
  const AcMetallibFunctionEntry *FindFunction (const std::string &Name) const;

  // Returns pointer/size of raw LLVM bitcode (0x0B17C0DE wrapper or raw BC) for an entry.
  bool GetBitcode (const AcMetallibFunctionEntry &Entry, const uint8_t **OutData, size_t *OutSize) const;

private:
  bool ParseMtlb (const uint8_t *Data, size_t Size, std::string *OutError);

  std::vector<uint8_t>                 mStorage;
  size_t                               mMtlbOffset    = 0;
  size_t                               mMtlbSize      = 0;
  uint64_t                             mBitcodeBase   = 0;
  uint64_t                             mBitcodeLength = 0;
  uint16_t                             mFormatMajor   = 0;
  uint16_t                             mFormatMinor   = 0;
  std::vector<AcMetallibFunctionEntry> mFunctions;
};

} // namespace AcAdreno
