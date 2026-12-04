/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "compiler/mtlb/AcMetallib.h"

#include <cstring>
#include <fstream>

namespace AcAdreno {

namespace {

constexpr uint32_t kFatMagicBe   = 0xCAFEBABEu;
constexpr uint32_t kCpuTypeAir64 = 0x01000017u;
constexpr size_t   kMtlbHdrSize  = 88u;

uint16_t
ReadU16Le (const uint8_t *P)
{
  uint16_t Val = 0;
  std::memcpy (&Val, P, sizeof (Val));
  return Val;
}

uint32_t
ReadU32Le (const uint8_t *P)
{
  uint32_t Val = 0;
  std::memcpy (&Val, P, sizeof (Val));
  return Val;
}

uint64_t
ReadU64Le (const uint8_t *P)
{
  uint64_t Val = 0;
  std::memcpy (&Val, P, sizeof (Val));
  return Val;
}

uint32_t
ReadU32Be (const uint8_t *P)
{
  return (static_cast<uint32_t> (P[0]) << 24) | (static_cast<uint32_t> (P[1]) << 16) |
         (static_cast<uint32_t> (P[2]) << 8) | static_cast<uint32_t> (P[3]);
}

void
SetErr (std::string *OutError, const std::string &Msg)
{
  if (OutError != nullptr) {
    *OutError = Msg;
  }
}

} // namespace

bool
AcMetallibArchive::LoadFile (const std::string &Path, std::string *OutError)
{
  std::ifstream File (Path, std::ios::binary | std::ios::ate);
  if (!File.is_open ()) {
    SetErr (OutError, "Failed to open metallib file: " + Path);
    return false;
  }

  std::streamsize FileSize = File.tellg ();
  if (FileSize <= 0) {
    SetErr (OutError, "Empty or unreadable metallib file: " + Path);
    return false;
  }

  File.seekg (0, std::ios::beg);
  std::vector<uint8_t> Buf (static_cast<size_t> (FileSize));
  if (!File.read (reinterpret_cast<char *> (Buf.data ()), FileSize)) {
    SetErr (OutError, "Failed to read metallib file: " + Path);
    return false;
  }

  return Load (Buf.data (), Buf.size (), OutError);
}

bool
AcMetallibArchive::Load (const uint8_t *Data, size_t Size, std::string *OutError)
{
  mFunctions.clear ();
  mMtlbOffset    = 0;
  mMtlbSize      = 0;
  mBitcodeBase   = 0;
  mBitcodeLength = 0;
  mFormatMajor   = 0;
  mFormatMinor   = 0;

  if ((Data == nullptr) || (Size < 8u)) {
    SetErr (OutError, "Metallib buffer too small");
    return false;
  }

  mStorage.assign (Data, Data + Size);

  size_t SliceOff  = 0;
  size_t SliceSize = Size;

  if (ReadU32Be (mStorage.data ()) == kFatMagicBe) {
    uint32_t NumFat = ReadU32Be (mStorage.data () + 4u);
    if ((NumFat == 0u) || (8u + static_cast<size_t> (NumFat) * 20u > Size)) {
      SetErr (OutError, "Corrupt Fat Mach-O metallib header");
      return false;
    }

    bool FoundAir = false;
    for (uint32_t i = 0; i < NumFat; ++i) {
      const uint8_t *Arch     = mStorage.data () + 8u + static_cast<size_t> (i) * 20u;
      uint32_t       CpuType  = ReadU32Be (Arch + 0u);
      uint32_t       Off      = ReadU32Be (Arch + 8u);
      uint32_t       ArchSize = ReadU32Be (Arch + 12u);
      if ((CpuType == kCpuTypeAir64) && (static_cast<uint64_t> (Off) + ArchSize <= Size)) {
        SliceOff  = Off;
        SliceSize = ArchSize;
        FoundAir  = true;
        break;
      }
    }

    if (!FoundAir) {
      SetErr (OutError, "Fat metallib contains no CPU_TYPE_AIR64 slice");
      return false;
    }
  }

  mMtlbOffset = SliceOff;
  mMtlbSize   = SliceSize;
  return ParseMtlb (mStorage.data () + SliceOff, SliceSize, OutError);
}

bool
AcMetallibArchive::ParseMtlb (const uint8_t *Data, size_t Size, std::string *OutError)
{
  if ((Size < kMtlbHdrSize) || (std::memcmp (Data, "MTLB", 4u) != 0)) {
    SetErr (OutError, "Invalid MTLB magic or truncated header");
    return false;
  }

  // MTLB 88-byte header layout:
  // 0x00: magic[4], 0x04: platform(u16), 0x06: verMajor(u16), 0x08: verMinor(u16),
  // 0x0A: libType(u8), 0x0B: os(u8), 0x0C: osMajor(u16), 0x0E: osMinor(u16),
  // 0x10: fileSize(u64), 0x18: funcListOff(u64), 0x20: funcListSize(u64),
  // 0x28: pubMdOff(u64), 0x30: pubMdSize(u64), 0x38: privMdOff(u64), 0x40: privMdSize(u64),
  // 0x48: bitcodeOff(u64), 0x50: bitcodeSize(u64)
  mFormatMajor          = ReadU16Le (Data + 0x06u);
  mFormatMinor          = ReadU16Le (Data + 0x08u);
  uint64_t FuncListOff  = ReadU64Le (Data + 0x18u);
  uint64_t FuncListSize = ReadU64Le (Data + 0x20u);
  uint64_t BitcodeOff   = ReadU64Le (Data + 0x48u);
  uint64_t BitcodeSize  = ReadU64Le (Data + 0x50u);

  // In MTLB, FuncListSize measures the entries following the 4-byte function count.
  uint64_t FuncListSpan = 4u + FuncListSize;
  if (FuncListOff + FuncListSpan > Size) {
    SetErr (OutError, "MTLB function list out of bounds");
    return false;
  }
  if (BitcodeOff + BitcodeSize > Size) {
    SetErr (OutError, "MTLB bitcode section out of bounds");
    return false;
  }

  mBitcodeBase   = BitcodeOff;
  mBitcodeLength = BitcodeSize;

  const uint8_t *FlBase  = Data + FuncListOff;
  uint32_t       NumFunc = ReadU32Le (FlBase);
  size_t         Pos     = 4u;

  mFunctions.reserve (NumFunc);
  for (uint32_t i = 0; i < NumFunc; ++i) {
    if (Pos + 4u > FuncListSpan) {
      SetErr (OutError, "Truncated MTLB function entry");
      return false;
    }
    uint32_t RecSize = ReadU32Le (FlBase + Pos);
    if ((RecSize < 4u) || (Pos + RecSize > FuncListSpan)) {
      SetErr (OutError, "Invalid MTLB function record size");
      return false;
    }

    AcMetallibFunctionEntry Entry;
    size_t                  P   = Pos + 4u;
    size_t                  End = Pos + RecSize;
    while (P + 4u <= End) {
      const char *Tag = reinterpret_cast<const char *> (FlBase + P);
      P += 4u;
      if (std::memcmp (Tag, "ENDT", 4u) == 0) {
        break;
      }
      if (P + 2u > End) {
        SetErr (OutError, "Truncated MTLB tag size");
        return false;
      }
      uint16_t TagSize = ReadU16Le (FlBase + P);
      P += 2u;
      if (P + TagSize > End) {
        SetErr (OutError, "MTLB tag payload exceeds record");
        return false;
      }
      const uint8_t *Val = FlBase + P;
      P += TagSize;

      if (std::memcmp (Tag, "NAME", 4u) == 0) {
        size_t Len = TagSize;
        while ((Len > 0u) && (Val[Len - 1u] == 0u)) {
          --Len;
        }
        Entry.Name.assign (reinterpret_cast<const char *> (Val), Len);
      } else if ((std::memcmp (Tag, "TYPE", 4u) == 0) && (TagSize >= 1u)) {
        uint8_t RawType = Val[0];
        if (RawType <= 5u) {
          Entry.Type = static_cast<AcMetallibFunctionType> (RawType);
        }
      } else if ((std::memcmp (Tag, "OFFT", 4u) == 0) && (TagSize >= 24u)) {
        Entry.PublicMdOffset  = ReadU64Le (Val + 0u);
        Entry.PrivateMdOffset = ReadU64Le (Val + 8u);
        Entry.BitcodeOffset   = ReadU64Le (Val + 16u);
      } else if ((std::memcmp (Tag, "MDSZ", 4u) == 0) && (TagSize >= 8u)) {
        Entry.BitcodeSize = ReadU64Le (Val);
      } else if ((std::memcmp (Tag, "VERS", 4u) == 0) && (TagSize >= 8u)) {
        Entry.AirVersionMajor = ReadU16Le (Val + 0u);
        Entry.AirVersionMinor = ReadU16Le (Val + 2u);
        Entry.MslVersionMajor = ReadU16Le (Val + 4u);
        Entry.MslVersionMinor = ReadU16Le (Val + 6u);
      }
    }

    mFunctions.push_back (std::move (Entry));
    Pos += RecSize;
  }

  return true;
}

const AcMetallibFunctionEntry *
AcMetallibArchive::FindFunction (const std::string &Name) const
{
  for (const auto &Entry : mFunctions) {
    if (Entry.Name == Name) {
      return &Entry;
    }
  }
  return nullptr;
}

bool
AcMetallibArchive::GetBitcode (const AcMetallibFunctionEntry &Entry, const uint8_t **OutData, size_t *OutSize) const
{
  if ((OutData == nullptr) || (OutSize == nullptr)) {
    return false;
  }
  if (Entry.BitcodeOffset + Entry.BitcodeSize > mBitcodeLength) {
    return false;
  }
  size_t AbsOff = mMtlbOffset + static_cast<size_t> (mBitcodeBase + Entry.BitcodeOffset);
  if (AbsOff + Entry.BitcodeSize > mStorage.size ()) {
    return false;
  }
  *OutData = mStorage.data () + AbsOff;
  *OutSize = static_cast<size_t> (Entry.BitcodeSize);
  return true;
}

} // namespace AcAdreno
