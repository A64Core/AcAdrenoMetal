/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

namespace AcAdreno {

enum class AcShaderStage : uint8_t {
  Unknown  = 0,
  Vertex   = 1,
  Fragment = 2,
  Compute  = 3,
};

enum class AcBindingKind : uint8_t {
  None              = 0,
  Buffer            = 1,
  Texture           = 2,
  Sampler           = 3,
  ThreadgroupMemory = 4,
  VertexInput       = 5,
  FragmentInput     = 6,
  RenderTargetInput = 7,
  SystemValue       = 8,
};

enum class AcSystemValue : uint8_t {
  None = 0,
  Position,
  VertexId,
  InstanceId,
  BaseVertex,
  BaseInstance,
  FrontFacing,
  SampleId,
  ThreadPositionInGrid,
  ThreadPositionInThreadgroup,
  ThreadgroupPositionInGrid,
  ThreadsPerThreadgroup,
  ThreadgroupsPerGrid,
  ThreadsPerGrid,
  ThreadIndexInThreadgroup,
  ThreadIndexInSimdgroup,
  SimdgroupIndexInThreadgroup,
  ThreadsPerSimdgroup,
};

enum class AcInterpMode : uint8_t {
  Perspective = 0,
  NoPerspective,
  Flat,
};

enum class AcInterpLocation : uint8_t {
  Center = 0,
  Centroid,
  Sample,
};

enum class AcTextureDim : uint8_t {
  Tex1D = 0,
  Tex1DArray,
  Tex2D,
  Tex2DArray,
  Tex2DMS,
  Tex3D,
  TexCube,
  TexCubeArray,
  TexBuffer,
};

enum class AcResourceAccess : uint8_t {
  Read = 0,
  Write,
  ReadWrite,
  Sample,
};

enum class AcSamplerAddressMode : uint8_t {
  ClampToZero    = 0,
  ClampToEdge    = 1,
  Repeat         = 2,
  MirroredRepeat = 3,
  ClampToBorder  = 4,
};

enum class AcSamplerFilter : uint8_t {
  Nearest = 0,
  Linear  = 1,
};

enum class AcSamplerMipFilter : uint8_t {
  None    = 0,
  Nearest = 1,
  Linear  = 2,
};

struct AcAirSamplerDesc {
  uint32_t             Slot             = 0;
  uint64_t             RawBits          = 0;
  AcSamplerAddressMode SAddress         = AcSamplerAddressMode::ClampToEdge;
  AcSamplerAddressMode TAddress         = AcSamplerAddressMode::ClampToEdge;
  AcSamplerAddressMode RAddress         = AcSamplerAddressMode::ClampToEdge;
  AcSamplerFilter      MagFilter        = AcSamplerFilter::Nearest;
  AcSamplerFilter      MinFilter        = AcSamplerFilter::Nearest;
  AcSamplerMipFilter   MipFilter        = AcSamplerMipFilter::None;
  uint8_t              MaxAnisotropy    = 1;
  bool                 NormalizedCoords = true;
  uint8_t              CompareFunc      = 0;
  uint8_t              BorderColor      = 0;
  uint16_t             LodMinHalf       = 0;
  uint16_t             LodMaxHalf       = 0x7BFFu;
  std::string          GlobalName;
};

struct AcAirArgInfo {
  uint32_t         ArgIndex      = 0;
  AcBindingKind    Kind          = AcBindingKind::None;
  AcSystemValue    SysVal        = AcSystemValue::None;
  uint32_t         LocationIndex = 0; // buffer(N), texture(N), sampler(N), attribute(N), color(N)
  uint32_t         AddressSpace  = 0;
  uint32_t         BufferSize    = 0;
  AcTextureDim     TexDim        = AcTextureDim::Tex2D;
  AcResourceAccess Access        = AcResourceAccess::Read;
  AcInterpMode     InterpMode    = AcInterpMode::Perspective;
  AcInterpLocation InterpLoc     = AcInterpLocation::Center;
  bool             Unused        = false;
  std::string      Semantic; // e.g., "user(texturecoord)" or "generated(...)"
  std::string      ArgName;
  std::string      ArgTypeName;
};

struct AcAirOutputInfo {
  uint32_t    StructIndex       = 0;
  bool        IsPosition        = false;
  bool        IsPointSize       = false;
  bool        IsDepth           = false;
  bool        IsRenderTarget    = false;
  uint32_t    RenderTargetIndex = 0;
  std::string Semantic;
  std::string ArgName;
  std::string ArgTypeName;
};

struct AcShaderBindingMap {
  AcShaderStage                                              Stage = AcShaderStage::Unknown;
  std::string                                                EntryName;
  std::vector<AcAirArgInfo>                                  Inputs;
  std::vector<AcAirOutputInfo>                               Outputs;
  std::vector<AcAirSamplerDesc>                              EmbeddedSamplers;
  std::unordered_map<const llvm::GlobalVariable *, uint32_t> EmbeddedSamplerSlots;

  // UBO0 layout: maps Metal buffer slot (0..30) -> byte offset in UBO0 holding its 64-bit GPU IOVA,
  // plus an optional 16-byte aligned uint32[3] slot for compute [[threads_per_grid]].
  std::unordered_map<uint32_t, uint32_t> BufferUboOffsets;
  uint32_t                               ThreadsPerGridUboOffset = UINT32_MAX;
  uint32_t                               Ubo0SizeBytes           = 0;

  // Varying semantic -> VARYING_SLOT_VAR0 + idx mapping (deterministic order if no linker map given).
  std::unordered_map<std::string, uint32_t> VaryingSlots;
};

struct AcFunctionConstantValue {
  uint32_t             Index = 0;
  std::vector<uint8_t> Data;
};

using AcFunctionConstantMap = std::unordered_map<uint32_t, AcFunctionConstantValue>;

struct AcLinkedFunctionInput {
  const uint8_t *BitcodeData = nullptr;
  size_t         BitcodeSize = 0;
  std::string    EntryName;
  std::string    GroupName;
};

class AcAirModule {
public:
  AcAirModule () = default;

  // Parses raw AIR LLVM bitcode (0x0B17C0DE wrapper or raw BC), links visible/private functions,
  // specializes function constants, evaluates static initializers, force-inlines internal helpers,
  // and extracts bindings.
  bool LoadAndPreprocess (const uint8_t *BitcodeData, size_t BitcodeSize, const std::string &ExpectedEntryName = "",
                          const AcFunctionConstantMap *FuncConstants = nullptr, std::string *OutError = nullptr,
                          const std::vector<AcLinkedFunctionInput> *LinkedFunctions = nullptr);

  llvm::Module *GetModule () const
  {
    return mModule.get ();
  }
  llvm::Function *GetEntryFunction () const
  {
    return mEntryFunc;
  }
  const AcShaderBindingMap &GetBindings () const
  {
    return mBindings;
  }
  AcShaderBindingMap &GetBindingsMut ()
  {
    return mBindings;
  }

  // Diagnostic: count remaining calls to defined (non-declaration) functions inside the entrypoint.
  size_t CountRemainingInternalCalls () const;

  // Decodes Apple's 64-bit packed AIR constexpr sampler state word.
  static AcAirSamplerDesc DecodeSamplerStateBits (uint64_t RawBits, uint32_t Slot, const std::string &Name);

private:
  bool LinkVisibleFunctions (const std::vector<AcLinkedFunctionInput> *LinkedFunctions, std::string *OutError);
  bool ParseAirMetadata (const std::string &ExpectedEntryName, std::string *OutError);
  bool SpecializeFunctionConstants (const AcFunctionConstantMap *FuncConstants);
  void EvaluateStaticInitializers ();
  bool ForceInlineHelpers (std::string *OutError);
  void RunCleanupPasses ();
  void FinalizeUboLayout ();

  std::unique_ptr<llvm::LLVMContext> mContext;
  std::unique_ptr<llvm::Module>      mModule;
  llvm::Function                    *mEntryFunc = nullptr;
  AcShaderBindingMap                 mBindings;
};

} // namespace AcAdreno
