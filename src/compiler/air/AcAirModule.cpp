/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "compiler/air/AcAirModule.h"

#include <algorithm>
#include <cstring>
#include <set>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar/ADCE.h>
#include <llvm/Transforms/Scalar/SCCP.h>
#include <llvm/Transforms/Scalar/SROA.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/PromoteMemToReg.h>

namespace AcAdreno {

namespace {

void
SetErr (std::string *OutError, const std::string &Msg)
{
  if (OutError != nullptr) {
    *OutError = Msg;
  }
}

bool
GetMdString (const llvm::Metadata *Md, std::string &Out)
{
  if (const auto *S = llvm::dyn_cast_or_null<llvm::MDString> (Md)) {
    Out = S->getString ().str ();
    return true;
  }
  return false;
}

bool
GetMdU32 (const llvm::Metadata *Md, uint32_t &Out)
{
  if (const auto *Cm = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata> (Md)) {
    if (const auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (Cm->getValue ())) {
      Out = static_cast<uint32_t> (Ci->getZExtValue ());
      return true;
    }
  }
  return false;
}

AcTextureDim
ParseTextureDimFromTypeName (const std::string &TypeName)
{
  if (TypeName.find ("texture2d_ms") != std::string::npos) {
    return AcTextureDim::Tex2DMS;
  }
  if (TypeName.find ("texture2d_array") != std::string::npos) {
    return AcTextureDim::Tex2DArray;
  }
  if (TypeName.find ("texture2d") != std::string::npos) {
    return AcTextureDim::Tex2D;
  }
  if (TypeName.find ("texture1d_array") != std::string::npos) {
    return AcTextureDim::Tex1DArray;
  }
  if (TypeName.find ("texture1d") != std::string::npos) {
    return AcTextureDim::Tex1D;
  }
  if (TypeName.find ("texture3d") != std::string::npos) {
    return AcTextureDim::Tex3D;
  }
  if (TypeName.find ("texturecube_array") != std::string::npos) {
    return AcTextureDim::TexCubeArray;
  }
  if (TypeName.find ("texturecube") != std::string::npos) {
    return AcTextureDim::TexCube;
  }
  if (TypeName.find ("texture_buffer") != std::string::npos) {
    return AcTextureDim::TexBuffer;
  }
  return AcTextureDim::Tex2D;
}

AcSystemValue
ParseSystemValueTag (const std::string &Tag)
{
  if (Tag == "air.position") {
    return AcSystemValue::Position;
  }
  if (Tag == "air.vertex_id") {
    return AcSystemValue::VertexId;
  }
  if (Tag == "air.instance_id") {
    return AcSystemValue::InstanceId;
  }
  if (Tag == "air.base_vertex") {
    return AcSystemValue::BaseVertex;
  }
  if (Tag == "air.base_instance") {
    return AcSystemValue::BaseInstance;
  }
  if (Tag == "air.front_facing") {
    return AcSystemValue::FrontFacing;
  }
  if (Tag == "air.sample_id") {
    return AcSystemValue::SampleId;
  }
  if (Tag == "air.thread_position_in_grid") {
    return AcSystemValue::ThreadPositionInGrid;
  }
  if (Tag == "air.thread_position_in_threadgroup") {
    return AcSystemValue::ThreadPositionInThreadgroup;
  }
  if (Tag == "air.threadgroup_position_in_grid") {
    return AcSystemValue::ThreadgroupPositionInGrid;
  }
  if (Tag == "air.threads_per_threadgroup") {
    return AcSystemValue::ThreadsPerThreadgroup;
  }
  if (Tag == "air.threadgroups_per_grid") {
    return AcSystemValue::ThreadgroupsPerGrid;
  }
  if (Tag == "air.threads_per_grid") {
    return AcSystemValue::ThreadsPerGrid;
  }
  if (Tag == "air.thread_index_in_threadgroup") {
    return AcSystemValue::ThreadIndexInThreadgroup;
  }
  if (Tag == "air.thread_index_in_simdgroup") {
    return AcSystemValue::ThreadIndexInSimdgroup;
  }
  if (Tag == "air.simdgroup_index_in_threadgroup") {
    return AcSystemValue::SimdgroupIndexInThreadgroup;
  }
  if (Tag == "air.threads_per_simdgroup") {
    return AcSystemValue::ThreadsPerSimdgroup;
  }
  return AcSystemValue::None;
}

// Builds a typed LLVM Constant from raw little-endian bytes (zero-filled if shorter).
llvm::Constant *
BuildConstantFromBytes (llvm::Type *Ty, const uint8_t *Data, size_t Size)
{
  auto ReadBytes = [&] (void *Dst, size_t Bytes) {
    std::memset (Dst, 0, Bytes);
    if ((Data != nullptr) && (Size > 0u)) {
      std::memcpy (Dst, Data, std::min (Bytes, Size));
    }
  };

  if (auto *IntTy = llvm::dyn_cast<llvm::IntegerType> (Ty)) {
    uint64_t Val = 0;
    size_t   N   = (IntTy->getBitWidth () + 7u) / 8u;
    ReadBytes (&Val, std::min (N, sizeof (Val)));
    return llvm::ConstantInt::get (IntTy, Val);
  }
  if (Ty->isFloatTy ()) {
    float Val = 0.0f;
    ReadBytes (&Val, sizeof (Val));
    return llvm::ConstantFP::get (Ty, Val);
  }
  if (Ty->isHalfTy ()) {
    uint16_t Bits = 0;
    ReadBytes (&Bits, sizeof (Bits));
    llvm::APInt Api (16, Bits);
    return llvm::ConstantFP::get (Ty->getContext (), llvm::APFloat (llvm::APFloat::IEEEhalf (), Api));
  }
  if (auto *VecTy = llvm::dyn_cast<llvm::FixedVectorType> (Ty)) {
    llvm::Type                            *ElemTy   = VecTy->getElementType ();
    size_t                                 ElemSize = (ElemTy->getPrimitiveSizeInBits () + 7u) / 8u;
    unsigned                               Count    = VecTy->getNumElements ();
    llvm::SmallVector<llvm::Constant *, 4> Elems;
    for (unsigned i = 0; i < Count; ++i) {
      size_t         Off = i * ElemSize;
      const uint8_t *Ptr = (Data != nullptr && Off < Size) ? (Data + Off) : nullptr;
      size_t         Rem = (Data != nullptr && Off < Size) ? (Size - Off) : 0u;
      Elems.push_back (BuildConstantFromBytes (ElemTy, Ptr, Rem));
    }
    return llvm::ConstantVector::get (Elems);
  }
  return llvm::Constant::getNullValue (Ty);
}

// Extracts function constant index from global name pattern ".MTL_FC_INIT_<INDEX>_...".
bool
ParseFcIndexFromName (llvm::StringRef Name, uint32_t &OutIndex)
{
  size_t Pos = Name.find (".MTL_FC_INIT_");
  if (Pos == llvm::StringRef::npos) {
    return false;
  }
  llvm::StringRef Tail = Name.substr (Pos + 13u);
  size_t          End  = Tail.find ('_');
  llvm::StringRef Num  = (End == llvm::StringRef::npos) ? Tail : Tail.substr (0, End);
  return !Num.getAsInteger (10, OutIndex);
}

// Evaluates simple constant expressions inside AIR static_init (global_ctors) functions.
llvm::Constant *
EvalStaticValue (llvm::Value *V, const std::unordered_map<const llvm::Value *, llvm::Constant *> &Vals,
                 const std::unordered_map<const llvm::GlobalVariable *, llvm::Constant *> &GlobalVals)
{
  if (auto *C = llvm::dyn_cast<llvm::Constant> (V)) {
    return C;
  }
  auto It = Vals.find (V);
  if (It != Vals.end ()) {
    return It->second;
  }
  if (auto *Load = llvm::dyn_cast<llvm::LoadInst> (V)) {
    if (auto *Gv = llvm::dyn_cast<llvm::GlobalVariable> (Load->getPointerOperand ())) {
      auto Git = GlobalVals.find (Gv);
      if (Git != GlobalVals.end ()) {
        return Git->second;
      }
      if (Gv->hasInitializer () && !llvm::isa<llvm::UndefValue> (Gv->getInitializer ())) {
        return Gv->getInitializer ();
      }
      return llvm::Constant::getNullValue (Load->getType ());
    }
  }
  return nullptr;
}

} // namespace

AcAirSamplerDesc
AcAirModule::DecodeSamplerStateBits (uint64_t RawBits, uint32_t Slot, const std::string &Name)
{
  AcAirSamplerDesc Desc;
  Desc.Slot             = Slot;
  Desc.RawBits          = RawBits;
  Desc.GlobalName       = Name;
  Desc.SAddress         = static_cast<AcSamplerAddressMode> ((RawBits >> 0u) & 0x7u);
  Desc.TAddress         = static_cast<AcSamplerAddressMode> ((RawBits >> 3u) & 0x7u);
  Desc.RAddress         = static_cast<AcSamplerAddressMode> ((RawBits >> 6u) & 0x7u);
  Desc.MagFilter        = static_cast<AcSamplerFilter> ((RawBits >> 9u) & 0x3u);
  Desc.MinFilter        = static_cast<AcSamplerFilter> ((RawBits >> 11u) & 0x3u);
  Desc.MipFilter        = static_cast<AcSamplerMipFilter> ((RawBits >> 13u) & 0x3u);
  Desc.MaxAnisotropy    = static_cast<uint8_t> (((RawBits >> 15u) & 0xFu) + 1u);
  Desc.NormalizedCoords = ((RawBits >> 19u) & 0x1u) != 0u;
  Desc.CompareFunc      = static_cast<uint8_t> ((RawBits >> 20u) & 0x7u);
  Desc.BorderColor      = static_cast<uint8_t> ((RawBits >> 23u) & 0x3u);
  Desc.LodMinHalf       = static_cast<uint16_t> ((RawBits >> 24u) & 0xFFFFu);
  Desc.LodMaxHalf       = static_cast<uint16_t> ((RawBits >> 40u) & 0xFFFFu);
  return Desc;
}

bool
AcAirModule::LoadAndPreprocess (const uint8_t *BitcodeData, size_t BitcodeSize, const std::string &ExpectedEntryName,
                                const AcFunctionConstantMap *FuncConstants, std::string *OutError,
                                const std::vector<AcLinkedFunctionInput> *LinkedFunctions)
{
  mEntryFunc = nullptr;
  mBindings  = AcShaderBindingMap{};
  mContext   = std::make_unique<llvm::LLVMContext> ();

  if ((BitcodeData == nullptr) || (BitcodeSize < 4u)) {
    SetErr (OutError, "Empty AIR bitcode buffer");
    return false;
  }

  llvm::StringRef BufRef (reinterpret_cast<const char *> (BitcodeData), BitcodeSize);
  auto            MemBuf = llvm::MemoryBuffer::getMemBufferCopy (BufRef, "air_module");

  llvm::Expected<std::unique_ptr<llvm::Module>> Parsed = llvm::parseBitcodeFile (MemBuf->getMemBufferRef (), *mContext);
  if (!Parsed) {
    std::string ErrStr;
    llvm::handleAllErrors (Parsed.takeError (), [&] (const llvm::ErrorInfoBase &E) { ErrStr += E.message (); });
    SetErr (OutError, "LLVM bitcode parse failed: " + ErrStr);
    return false;
  }

  mModule = std::move (*Parsed);

  if (!LinkVisibleFunctions (LinkedFunctions, OutError)) {
    return false;
  }

  if (!ParseAirMetadata (ExpectedEntryName, OutError)) {
    return false;
  }

  if (!SpecializeFunctionConstants (FuncConstants)) {
    SetErr (OutError, "Function constant specialization failed");
    return false;
  }

  EvaluateStaticInitializers ();

  // First cleanup pass prunes branches made dead by function constants BEFORE force-inlining.
  RunCleanupPasses ();

  if (!ForceInlineHelpers (OutError)) {
    return false;
  }

  // Final cleanup after inlining (mem2reg/SROA, SimplifyCFG, InstCombine, ADCE).
  RunCleanupPasses ();

  FinalizeUboLayout ();
  return true;
}

namespace {

constexpr llvm::StringLiteral kVisibleFnRefSuffix (".MTL_VISIBLE_FN_REF");

bool
MatchesVisibleBaseName (llvm::StringRef Candidate, llvm::StringRef RefBase)
{
  if (Candidate == RefBase) {
    return true;
  }
  std::string MangledPrefix = "_Z" + std::to_string (RefBase.size ()) + RefBase.str ();
  if (Candidate.starts_with (MangledPrefix)) {
    return true;
  }
  if (Candidate.starts_with ("_ZN")) {
    std::string LenPrefixed = std::to_string (RefBase.size ()) + RefBase.str ();
    if (Candidate.find (LenPrefixed) != llvm::StringRef::npos) {
      return true;
    }
  }
  return false;
}

bool
AreTypesLinkCompatible (llvm::Type *CallTy, llvm::Type *DefTy)
{
  if (CallTy == DefTy) {
    return true;
  }
  if (CallTy->isPointerTy () && DefTy->isPointerTy ()) {
    return true;
  }
  return false;
}

bool
AreSignaturesLinkCompatible (const llvm::FunctionType *CallTy, const llvm::FunctionType *DefTy)
{
  if ((CallTy == nullptr) || (DefTy == nullptr)) {
    return false;
  }
  if (CallTy->getNumParams () != DefTy->getNumParams ()) {
    return false;
  }
  if (!AreTypesLinkCompatible (CallTy->getReturnType (), DefTy->getReturnType ())) {
    return false;
  }
  for (unsigned i = 0; i < CallTy->getNumParams (); ++i) {
    if (!AreTypesLinkCompatible (CallTy->getParamType (i), DefTy->getParamType (i))) {
      return false;
    }
  }
  return true;
}

llvm::Function *
FindTargetFunctionInModule (llvm::Module &Mod, llvm::StringRef PreferName, llvm::StringRef RefBase,
                            const llvm::FunctionType *CallTy)
{
  if (!PreferName.empty ()) {
    if (llvm::Function *Exact = Mod.getFunction (PreferName)) {
      if (!Exact->isDeclaration () && AreSignaturesLinkCompatible (CallTy, Exact->getFunctionType ())) {
        return Exact;
      }
    }
  }

  for (llvm::Function &Fn : Mod) {
    if (!Fn.isDeclaration () && (Fn.getName () == RefBase) &&
        AreSignaturesLinkCompatible (CallTy, Fn.getFunctionType ())) {
      return &Fn;
    }
  }

  for (llvm::Function &Fn : Mod) {
    if (!Fn.isDeclaration () &&
        ((!PreferName.empty () && MatchesVisibleBaseName (Fn.getName (), PreferName)) ||
         MatchesVisibleBaseName (Fn.getName (), RefBase)) &&
        AreSignaturesLinkCompatible (CallTy, Fn.getFunctionType ())) {
      return &Fn;
    }
  }

  llvm::Function *SingleCompat = nullptr;
  unsigned        CompatCount  = 0u;
  for (llvm::Function &Fn : Mod) {
    if (!Fn.isDeclaration () && !Fn.getName ().starts_with ("llvm.") && !Fn.getName ().starts_with ("air.") &&
        AreSignaturesLinkCompatible (CallTy, Fn.getFunctionType ())) {
      SingleCompat = &Fn;
      ++CompatCount;
    }
  }
  return (CompatCount == 1u) ? SingleCompat : nullptr;
}

bool
RewriteDeclCallsToTarget (llvm::Function *Decl, llvm::Function *Target)
{
  if (Decl->getFunctionType () == Target->getFunctionType ()) {
    Decl->replaceAllUsesWith (Target);
    if (Decl->use_empty ()) {
      Decl->eraseFromParent ();
    }
    return true;
  }

  llvm::SmallVector<llvm::CallBase *, 8> CallSites;
  for (llvm::User *U : Decl->users ()) {
    if (auto *Cb = llvm::dyn_cast<llvm::CallBase> (U)) {
      if (Cb->getCalledFunction () == Decl) {
        CallSites.push_back (Cb);
      }
    }
  }

  llvm::FunctionType *TargetTy = Target->getFunctionType ();
  for (llvm::CallBase *Cb : CallSites) {
    llvm::IRBuilder<>                   Builder (Cb);
    llvm::SmallVector<llvm::Value *, 8> Args;
    Args.reserve (Cb->arg_size ());
    for (unsigned i = 0; i < Cb->arg_size (); ++i) {
      llvm::Value *Arg = Cb->getArgOperand (i);
      llvm::Type  *Dst = TargetTy->getParamType (i);
      if (Arg->getType () != Dst) {
        if (Arg->getType ()->isPointerTy () && Dst->isPointerTy ()) {
          Arg = Builder.CreateAddrSpaceCast (Arg, Dst);
        } else {
          return false;
        }
      }
      Args.push_back (Arg);
    }

    llvm::CallInst *NewCall = Builder.CreateCall (Target, Args);
    NewCall->setCallingConv (Target->getCallingConv ());
    llvm::Value *Result = NewCall;
    if (!Cb->getType ()->isVoidTy () && (Result->getType () != Cb->getType ())) {
      if (Result->getType ()->isPointerTy () && Cb->getType ()->isPointerTy ()) {
        Result = Builder.CreateAddrSpaceCast (Result, Cb->getType ());
      } else {
        NewCall->eraseFromParent ();
        return false;
      }
    }
    Cb->replaceAllUsesWith (Result);
    Cb->eraseFromParent ();
  }

  if (Decl->use_empty ()) {
    Decl->eraseFromParent ();
  }
  return true;
}

std::string
FormatLinkedSummary (const std::vector<AcLinkedFunctionInput> *LinkedFunctions)
{
  if ((LinkedFunctions == nullptr) || LinkedFunctions->empty ()) {
    return "linked=0: []";
  }
  std::string Out = "linked=" + std::to_string (LinkedFunctions->size ()) + ": [";
  for (size_t i = 0; i < LinkedFunctions->size (); ++i) {
    if (i > 0u) {
      Out += ", ";
    }
    const auto &Lf = (*LinkedFunctions)[i];
    if (!Lf.GroupName.empty ()) {
      Out += Lf.GroupName + "->";
    }
    Out += Lf.EntryName.empty () ? "<unnamed>" : Lf.EntryName;
  }
  Out += "]";
  return Out;
}

} // namespace

bool
AcAirModule::LinkVisibleFunctions (const std::vector<AcLinkedFunctionInput> *LinkedFunctions, std::string *OutError)
{
  constexpr unsigned kMaxLinkRounds = 16u;
  uint32_t           LinkedCounter  = 0u;

  for (unsigned Round = 0; Round < kMaxLinkRounds; ++Round) {
    llvm::SmallVector<llvm::Function *, 8> RefDecls;
    for (llvm::Function &Fn : *mModule) {
      if (Fn.isDeclaration () && !Fn.use_empty () && Fn.getName ().ends_with (kVisibleFnRefSuffix)) {
        RefDecls.push_back (&Fn);
      }
    }

    if (RefDecls.empty ()) {
      return true;
    }

    bool Progress = false;
    for (llvm::Function *Decl : RefDecls) {
      llvm::StringRef     FullName = Decl->getName ();
      llvm::StringRef     RefBase  = FullName.drop_back (kVisibleFnRefSuffix.size ());
      llvm::FunctionType *CallTy   = Decl->getFunctionType ();

      // Priority 1: definition already present in the main module.
      llvm::Function *LocalTarget = nullptr;
      for (llvm::Function &Fn : *mModule) {
        if (!Fn.isDeclaration () && MatchesVisibleBaseName (Fn.getName (), RefBase) &&
            AreSignaturesLinkCompatible (CallTy, Fn.getFunctionType ())) {
          LocalTarget = &Fn;
          break;
        }
      }
      if (LocalTarget != nullptr) {
        if (!RewriteDeclCallsToTarget (Decl, LocalTarget)) {
          SetErr (OutError, "Failed to rewrite visible function call '" + FullName.str () + "'");
          return false;
        }
        Progress = true;
        continue;
      }

      if ((LinkedFunctions == nullptr) || LinkedFunctions->empty ()) {
        SetErr (OutError, "Unresolved visible function '" + FullName.str () + "' (" +
                            FormatLinkedSummary (LinkedFunctions) + ")");
        return false;
      }

      // Build candidate order across LinkedFunctions: group match -> exact/mangled entry match -> remaining.
      std::vector<size_t> Order;
      std::vector<bool>   Added (LinkedFunctions->size (), false);
      auto                PushIndex = [&] (size_t Idx) {
        if (!Added[Idx]) {
          Added[Idx] = true;
          Order.push_back (Idx);
        }
      };

      for (size_t i = 0; i < LinkedFunctions->size (); ++i) {
        if ((*LinkedFunctions)[i].GroupName == RefBase) {
          PushIndex (i);
        }
      }
      for (size_t i = 0; i < LinkedFunctions->size (); ++i) {
        if (MatchesVisibleBaseName ((*LinkedFunctions)[i].EntryName, RefBase)) {
          PushIndex (i);
        }
      }
      for (size_t i = 0; i < LinkedFunctions->size (); ++i) {
        PushIndex (i);
      }

      std::unique_ptr<llvm::Module> ChosenSubMod;
      llvm::Function               *ChosenFn = nullptr;

      for (size_t Idx : Order) {
        const auto &Lf = (*LinkedFunctions)[Idx];
        if ((Lf.BitcodeData == nullptr) || (Lf.BitcodeSize < 4u)) {
          continue;
        }
        llvm::StringRef SubRef (reinterpret_cast<const char *> (Lf.BitcodeData), Lf.BitcodeSize);
        auto            SubBuf = llvm::MemoryBuffer::getMemBufferCopy (SubRef, "air_linked_module");
        llvm::Expected<std::unique_ptr<llvm::Module>> SubParsed =
          llvm::parseBitcodeFile (SubBuf->getMemBufferRef (), *mContext);
        if (!SubParsed) {
          llvm::consumeError (SubParsed.takeError ());
          continue;
        }
        std::unique_ptr<llvm::Module> SubMod    = std::move (*SubParsed);
        llvm::Function               *Candidate = FindTargetFunctionInModule (*SubMod, Lf.EntryName, RefBase, CallTy);
        if (Candidate != nullptr) {
          // Require either name/group match or a single unambiguous linked function.
          bool ExplicitMatch = (Lf.GroupName == RefBase) || MatchesVisibleBaseName (Lf.EntryName, RefBase) ||
                               MatchesVisibleBaseName (Candidate->getName (), RefBase) ||
                               (LinkedFunctions->size () == 1u);
          if (ExplicitMatch) {
            ChosenSubMod = std::move (SubMod);
            ChosenFn     = Candidate;
            break;
          }
          if (ChosenFn == nullptr) {
            ChosenSubMod = std::move (SubMod);
            ChosenFn     = Candidate;
          }
        }
      }

      if (!ChosenSubMod || (ChosenFn == nullptr)) {
        SetErr (OutError, "Unresolved visible function '" + FullName.str () + "' (" +
                            FormatLinkedSummary (LinkedFunctions) + ")");
        return false;
      }

      // Isolate sub-module symbols so llvm::Linker never collides with the main shader module.
      std::string UniqueName = "__ac_linked_" + std::to_string (LinkedCounter++) + "_" + RefBase.str ();
      ChosenFn->setName (UniqueName);
      ChosenFn->setLinkage (llvm::GlobalValue::ExternalLinkage);
      ChosenFn->setDSOLocal (false);

      for (llvm::Function &Fn : *ChosenSubMod) {
        if ((&Fn != ChosenFn) && !Fn.isDeclaration () && !Fn.getName ().starts_with ("llvm.") &&
            !Fn.getName ().starts_with ("air.")) {
          Fn.setLinkage (llvm::GlobalValue::InternalLinkage);
        }
      }
      for (llvm::GlobalVariable &Gv : ChosenSubMod->globals ()) {
        if (!Gv.isDeclaration () && !Gv.getName ().starts_with ("llvm.") &&
            (Gv.getSection () != "air.fc_initializer")) {
          Gv.setLinkage (llvm::GlobalValue::InternalLinkage);
        }
      }

      static const char *kStageMdNames[] = {"air.vertex", "air.fragment", "air.kernel"};
      for (const char *MdName : kStageMdNames) {
        if (llvm::NamedMDNode *Nmd = ChosenSubMod->getNamedMetadata (MdName)) {
          ChosenSubMod->eraseNamedMetadata (Nmd);
        }
      }

      if (llvm::Linker::linkModules (*mModule, std::move (ChosenSubMod))) {
        SetErr (OutError, "LLVM linkModules failed while resolving '" + FullName.str () + "'");
        return false;
      }

      llvm::Function *LinkedTarget = mModule->getFunction (UniqueName);
      if ((LinkedTarget == nullptr) || LinkedTarget->isDeclaration ()) {
        SetErr (OutError, "Linked visible function missing after linkModules: '" + UniqueName + "'");
        return false;
      }
      LinkedTarget->setLinkage (llvm::GlobalValue::InternalLinkage);

      if (!RewriteDeclCallsToTarget (Decl, LinkedTarget)) {
        SetErr (OutError, "Failed to rewrite visible function call '" + FullName.str () + "'");
        return false;
      }
      Progress = true;
    }

    if (!Progress) {
      break;
    }
  }

  for (const llvm::Function &Fn : *mModule) {
    if (Fn.isDeclaration () && !Fn.use_empty () && Fn.getName ().ends_with (kVisibleFnRefSuffix)) {
      SetErr (OutError, "Visible function linking exceeded max rounds for '" + Fn.getName ().str () + "'");
      return false;
    }
  }
  return true;
}

bool
AcAirModule::ParseAirMetadata (const std::string &ExpectedEntryName, std::string *OutError)
{
  struct StageEntry {
    const char   *MdName;
    AcShaderStage Stage;
  };
  const StageEntry StageTable[] = {
    {"air.vertex", AcShaderStage::Vertex},
    {"air.fragment", AcShaderStage::Fragment},
    {"air.kernel", AcShaderStage::Compute},
  };

  llvm::MDNode *MatchedEntryNode = nullptr;
  for (const auto &Se : StageTable) {
    llvm::NamedMDNode *Nmd = mModule->getNamedMetadata (Se.MdName);
    if (Nmd == nullptr) {
      continue;
    }
    for (unsigned i = 0; i < Nmd->getNumOperands (); ++i) {
      llvm::MDNode *Node = Nmd->getOperand (i);
      if ((Node == nullptr) || (Node->getNumOperands () < 3u)) {
        continue;
      }
      auto *FnMd = llvm::dyn_cast_or_null<llvm::ValueAsMetadata> (Node->getOperand (0));
      auto *Fn   = (FnMd != nullptr) ? llvm::dyn_cast<llvm::Function> (FnMd->getValue ()) : nullptr;
      if (Fn == nullptr) {
        continue;
      }
      if (!ExpectedEntryName.empty () && (Fn->getName () != ExpectedEntryName)) {
        continue;
      }
      mEntryFunc          = Fn;
      mBindings.Stage     = Se.Stage;
      mBindings.EntryName = Fn->getName ().str ();
      MatchedEntryNode    = Node;
      break;
    }
    if (mEntryFunc != nullptr) {
      break;
    }
  }

  if ((mEntryFunc == nullptr) || (MatchedEntryNode == nullptr)) {
    SetErr (OutError, "No matching !air.vertex / !air.fragment / !air.kernel entry metadata found");
    return false;
  }

  // Parse Outputs metadata (operand 1).
  if (auto *OutputsNode = llvm::dyn_cast_or_null<llvm::MDNode> (MatchedEntryNode->getOperand (1))) {
    for (unsigned i = 0; i < OutputsNode->getNumOperands (); ++i) {
      auto *OutMd = llvm::dyn_cast_or_null<llvm::MDNode> (OutputsNode->getOperand (i));
      if (OutMd == nullptr) {
        continue;
      }
      AcAirOutputInfo Out;
      Out.StructIndex = i;
      for (unsigned j = 0; j < OutMd->getNumOperands (); ++j) {
        std::string Tag;
        if (!GetMdString (OutMd->getOperand (j), Tag)) {
          continue;
        }
        if (Tag == "air.position") {
          Out.IsPosition = true;
        } else if (Tag == "air.point_size") {
          Out.IsPointSize = true;
        } else if (Tag == "air.depth") {
          Out.IsDepth = true;
        } else if (Tag == "air.render_target") {
          Out.IsRenderTarget = true;
          if (j + 1u < OutMd->getNumOperands ()) {
            GetMdU32 (OutMd->getOperand (j + 1u), Out.RenderTargetIndex);
          }
        } else if (Tag == "air.vertex_output") {
          if (j + 1u < OutMd->getNumOperands ()) {
            GetMdString (OutMd->getOperand (j + 1u), Out.Semantic);
          }
        } else if (Tag == "air.arg_name") {
          if (j + 1u < OutMd->getNumOperands ()) {
            GetMdString (OutMd->getOperand (j + 1u), Out.ArgName);
          }
        } else if (Tag == "air.arg_type_name") {
          if (j + 1u < OutMd->getNumOperands ()) {
            GetMdString (OutMd->getOperand (j + 1u), Out.ArgTypeName);
          }
        }
      }
      mBindings.Outputs.push_back (std::move (Out));
    }
  }

  // Track external sampler slots so embedded constexpr samplers never collide.
  uint32_t UsedSamplerMask = 0u;

  // Parse Inputs metadata (operand 2).
  if (auto *InputsNode = llvm::dyn_cast_or_null<llvm::MDNode> (MatchedEntryNode->getOperand (2))) {
    for (unsigned i = 0; i < InputsNode->getNumOperands (); ++i) {
      auto *InMd = llvm::dyn_cast_or_null<llvm::MDNode> (InputsNode->getOperand (i));
      if ((InMd == nullptr) || (InMd->getNumOperands () < 2u)) {
        continue;
      }

      AcAirArgInfo Arg;
      if (!GetMdU32 (InMd->getOperand (0), Arg.ArgIndex)) {
        continue;
      }

      for (unsigned j = 1u; j < InMd->getNumOperands (); ++j) {
        std::string Tag;
        if (!GetMdString (InMd->getOperand (j), Tag)) {
          continue;
        }
        if (Tag == "air.buffer") {
          Arg.Kind = AcBindingKind::Buffer;
        } else if (Tag == "air.texture") {
          Arg.Kind = AcBindingKind::Texture;
        } else if (Tag == "air.sampler") {
          Arg.Kind = AcBindingKind::Sampler;
        } else if (Tag == "air.vertex_input") {
          Arg.Kind = AcBindingKind::VertexInput;
        } else if (Tag == "air.fragment_input") {
          Arg.Kind = AcBindingKind::FragmentInput;
          if (j + 1u < InMd->getNumOperands ()) {
            GetMdString (InMd->getOperand (j + 1u), Arg.Semantic);
          }
        } else if (Tag == "air.render_target") {
          Arg.Kind = AcBindingKind::RenderTargetInput;
          if (j + 1u < InMd->getNumOperands ()) {
            GetMdU32 (InMd->getOperand (j + 1u), Arg.LocationIndex);
          }
        } else if (Tag == "air.location_index") {
          if (j + 1u < InMd->getNumOperands ()) {
            GetMdU32 (InMd->getOperand (j + 1u), Arg.LocationIndex);
          }
        } else if (Tag == "air.address_space") {
          if (j + 1u < InMd->getNumOperands ()) {
            GetMdU32 (InMd->getOperand (j + 1u), Arg.AddressSpace);
          }
        } else if ((Tag == "air.buffer_size") || (Tag == "air.arg_type_size")) {
          if (j + 1u < InMd->getNumOperands ()) {
            uint32_t Sz = 0;
            if (GetMdU32 (InMd->getOperand (j + 1u), Sz) && (Sz > Arg.BufferSize)) {
              Arg.BufferSize = Sz;
            }
          }
        } else if (Tag == "air.read") {
          Arg.Access = AcResourceAccess::Read;
        } else if (Tag == "air.write") {
          Arg.Access = AcResourceAccess::Write;
        } else if (Tag == "air.read_write") {
          Arg.Access = AcResourceAccess::ReadWrite;
        } else if (Tag == "air.sample") {
          if (Arg.Kind == AcBindingKind::FragmentInput) {
            Arg.InterpLoc = AcInterpLocation::Sample;
          } else {
            Arg.Access = AcResourceAccess::Sample;
          }
        } else if (Tag == "air.flat") {
          Arg.InterpMode = AcInterpMode::Flat;
        } else if (Tag == "air.no_perspective") {
          Arg.InterpMode = AcInterpMode::NoPerspective;
        } else if (Tag == "air.perspective") {
          Arg.InterpMode = AcInterpMode::Perspective;
        } else if (Tag == "air.center") {
          Arg.InterpLoc = AcInterpLocation::Center;
        } else if (Tag == "air.centroid") {
          Arg.InterpLoc = AcInterpLocation::Centroid;
        } else if (Tag == "air.arg_unused") {
          Arg.Unused = true;
        } else if (Tag == "air.arg_name") {
          if (j + 1u < InMd->getNumOperands ()) {
            GetMdString (InMd->getOperand (j + 1u), Arg.ArgName);
          }
        } else if (Tag == "air.arg_type_name") {
          if (j + 1u < InMd->getNumOperands ()) {
            GetMdString (InMd->getOperand (j + 1u), Arg.ArgTypeName);
          }
        } else {
          AcSystemValue Sv = ParseSystemValueTag (Tag);
          if (Sv != AcSystemValue::None) {
            Arg.Kind   = AcBindingKind::SystemValue;
            Arg.SysVal = Sv;
          }
        }
      }

      if ((Arg.Kind == AcBindingKind::Buffer) && (Arg.AddressSpace == 3u)) {
        Arg.Kind = AcBindingKind::ThreadgroupMemory;
      }
      if (Arg.Kind == AcBindingKind::Texture) {
        Arg.TexDim = ParseTextureDimFromTypeName (Arg.ArgTypeName);
      }
      if ((Arg.Kind == AcBindingKind::Sampler) && (Arg.LocationIndex < 16u)) {
        UsedSamplerMask |= (1u << Arg.LocationIndex);
      }

      mBindings.Inputs.push_back (std::move (Arg));
    }
  }

  // Parse embedded constexpr samplers (!air.sampler_states).
  if (llvm::NamedMDNode *SampNmd = mModule->getNamedMetadata ("air.sampler_states")) {
    for (unsigned i = 0; i < SampNmd->getNumOperands (); ++i) {
      llvm::MDNode *Node = SampNmd->getOperand (i);
      if ((Node == nullptr) || (Node->getNumOperands () < 2u)) {
        continue;
      }
      std::string Tag;
      if (!GetMdString (Node->getOperand (0), Tag) || (Tag != "air.sampler_state")) {
        continue;
      }
      auto *ValMd = llvm::dyn_cast_or_null<llvm::ValueAsMetadata> (Node->getOperand (1));
      auto *Gv    = (ValMd != nullptr) ? llvm::dyn_cast<llvm::GlobalVariable> (ValMd->getValue ()) : nullptr;
      if (Gv == nullptr) {
        continue;
      }

      uint64_t RawBits = 0;
      if (Gv->hasInitializer ()) {
        if (auto *Arr = llvm::dyn_cast<llvm::ConstantDataArray> (Gv->getInitializer ())) {
          if (Arr->getNumElements () >= 1u) {
            RawBits = Arr->getElementAsInteger (0);
          }
        } else if (auto *Ca = llvm::dyn_cast<llvm::ConstantArray> (Gv->getInitializer ())) {
          if (Ca->getNumOperands () >= 1u) {
            if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (Ca->getOperand (0))) {
              RawBits = Ci->getZExtValue ();
            }
          }
        } else if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (Gv->getInitializer ())) {
          RawBits = Ci->getZExtValue ();
        }
      }

      // Pick lowest unused sampler slot in 0..15 (A6xx hardware sampler limit).
      uint32_t Slot = 0;
      while ((Slot < 16u) && ((UsedSamplerMask & (1u << Slot)) != 0u)) {
        ++Slot;
      }
      if (Slot < 16u) {
        UsedSamplerMask |= (1u << Slot);
      }

      AcAirSamplerDesc Desc              = DecodeSamplerStateBits (RawBits, Slot, Gv->getName ().str ());
      mBindings.EmbeddedSamplerSlots[Gv] = Slot;
      mBindings.EmbeddedSamplers.push_back (std::move (Desc));
    }
  }

  return true;
}

bool
AcAirModule::SpecializeFunctionConstants (const AcFunctionConstantMap *FuncConstants)
{
  std::unordered_map<const llvm::GlobalVariable *, uint32_t> FcIndexMap;

  // 1. Collect explicit indices from !air.function_constants if present.
  if (llvm::NamedMDNode *FcNmd = mModule->getNamedMetadata ("air.function_constants")) {
    for (unsigned i = 0; i < FcNmd->getNumOperands (); ++i) {
      llvm::MDNode *Node = FcNmd->getOperand (i);
      if ((Node == nullptr) || (Node->getNumOperands () < 3u)) {
        continue;
      }
      auto    *ValMd = llvm::dyn_cast_or_null<llvm::ValueAsMetadata> (Node->getOperand (0));
      auto    *Gv    = (ValMd != nullptr) ? llvm::dyn_cast<llvm::GlobalVariable> (ValMd->getValue ()) : nullptr;
      uint32_t Idx   = 0;
      if ((Gv != nullptr) && GetMdU32 (Node->getOperand (2), Idx)) {
        FcIndexMap[Gv] = Idx;
      }
    }
  }

  // 2. Also collect globals in section "air.fc_initializer" (AIR 2.8 pattern: .MTL_FC_INIT_<idx>_<ty>).
  for (llvm::GlobalVariable &Gv : mModule->globals ()) {
    if (Gv.getSection () == "air.fc_initializer") {
      uint32_t Idx = 0;
      if (FcIndexMap.find (&Gv) == FcIndexMap.end ()) {
        ParseFcIndexFromName (Gv.getName (), Idx);
        FcIndexMap[&Gv] = Idx;
      }
    }
  }

  // 3. Replace initializer globals with concrete constant values (default 0 if not provided).
  for (auto &[GvPtr, Idx] : FcIndexMap) {
    auto          *Gv = const_cast<llvm::GlobalVariable *> (GvPtr);
    llvm::Type    *Ty = Gv->getValueType ();
    const uint8_t *D  = nullptr;
    size_t         S  = 0;
    if (FuncConstants != nullptr) {
      auto It = FuncConstants->find (Idx);
      if (It != FuncConstants->end ()) {
        D = It->second.Data.data ();
        S = It->second.Data.size ();
      }
    }
    Gv->setInitializer (BuildConstantFromBytes (Ty, D, S));
    Gv->setConstant (true);
    Gv->setExternallyInitialized (false);
  }

  // 4. Lower air.normalize_function_constant_predicate.* and air.is_function_constant_defined.*.
  for (llvm::Function &Fn : *mModule) {
    if (Fn.isDeclaration ()) {
      continue;
    }
    llvm::SmallVector<llvm::CallInst *, 16> ToErase;
    for (llvm::BasicBlock &Bb : Fn) {
      for (llvm::Instruction &Inst : Bb) {
        auto *Call = llvm::dyn_cast<llvm::CallInst> (&Inst);
        if ((Call == nullptr) || (Call->getCalledFunction () == nullptr)) {
          continue;
        }
        llvm::StringRef CalleeName = Call->getCalledFunction ()->getName ();
        if (CalleeName.starts_with ("air.normalize_function_constant_predicate")) {
          llvm::IRBuilder<> Builder (Call);
          llvm::Value      *Arg = Call->getArgOperand (0);
          llvm::Value      *Cmp = Builder.CreateICmpNE (Arg, llvm::Constant::getNullValue (Arg->getType ()));
          llvm::Value      *Res = Builder.CreateZExt (Cmp, Call->getType ());
          Call->replaceAllUsesWith (Res);
          ToErase.push_back (Call);
        } else if (CalleeName.starts_with ("air.is_function_constant_defined")) {
          bool Defined = false;
          if (Call->arg_size () >= 1u) {
            if (auto *Gv = llvm::dyn_cast<llvm::GlobalVariable> (Call->getArgOperand (0))) {
              auto It = FcIndexMap.find (Gv);
              if ((It != FcIndexMap.end ()) && (FuncConstants != nullptr) &&
                  (FuncConstants->find (It->second) != FuncConstants->end ())) {
                Defined = true;
              }
            }
          }
          llvm::Constant *Val = llvm::ConstantInt::get (Call->getType (), Defined ? 1u : 0u);
          Call->replaceAllUsesWith (Val);
          ToErase.push_back (Call);
        }
      }
    }
    for (llvm::CallInst *Call : ToErase) {
      Call->eraseFromParent ();
    }
  }

  return true;
}

void
AcAirModule::EvaluateStaticInitializers ()
{
  llvm::GlobalVariable *Ctors = mModule->getGlobalVariable ("llvm.global_ctors");
  if ((Ctors == nullptr) || !Ctors->hasInitializer ()) {
    return;
  }

  auto *CtorArr = llvm::dyn_cast<llvm::ConstantArray> (Ctors->getInitializer ());
  if (CtorArr == nullptr) {
    return;
  }

  std::unordered_map<const llvm::GlobalVariable *, llvm::Constant *> GlobalVals;
  std::set<llvm::GlobalVariable *>                                   TouchedGlobals;

  for (unsigned i = 0; i < CtorArr->getNumOperands (); ++i) {
    auto *Entry = llvm::dyn_cast<llvm::ConstantStruct> (CtorArr->getOperand (i));
    if ((Entry == nullptr) || (Entry->getNumOperands () < 2u)) {
      continue;
    }
    auto *CtorFn = llvm::dyn_cast<llvm::Function> (Entry->getOperand (1)->stripPointerCasts ());
    if ((CtorFn == nullptr) || CtorFn->isDeclaration ()) {
      continue;
    }

    // Interpret straight-line / simple constant expressions in the static initializer.
    std::unordered_map<const llvm::Value *, llvm::Constant *> Vals;
    for (llvm::BasicBlock &Bb : *CtorFn) {
      for (llvm::Instruction &Inst : Bb) {
        if (auto *Load = llvm::dyn_cast<llvm::LoadInst> (&Inst)) {
          if (auto *C = EvalStaticValue (Load, Vals, GlobalVals)) {
            Vals[Load] = C;
          }
        } else if (auto *Store = llvm::dyn_cast<llvm::StoreInst> (&Inst)) {
          if (auto *Gv = llvm::dyn_cast<llvm::GlobalVariable> (Store->getPointerOperand ())) {
            llvm::Constant *Val = EvalStaticValue (Store->getValueOperand (), Vals, GlobalVals);
            if (Val == nullptr) {
              Val = llvm::Constant::getNullValue (Store->getValueOperand ()->getType ());
            }
            GlobalVals[Gv] = Val;
            TouchedGlobals.insert (Gv);
          }
        } else if (auto *Cmp = llvm::dyn_cast<llvm::ICmpInst> (&Inst)) {
          llvm::Constant *L = EvalStaticValue (Cmp->getOperand (0), Vals, GlobalVals);
          llvm::Constant *R = EvalStaticValue (Cmp->getOperand (1), Vals, GlobalVals);
          if ((L != nullptr) && (R != nullptr)) {
            if (auto *CiL = llvm::dyn_cast<llvm::ConstantInt> (L)) {
              if (auto *CiR = llvm::dyn_cast<llvm::ConstantInt> (R)) {
                bool Res  = llvm::ICmpInst::compare (CiL->getValue (), CiR->getValue (), Cmp->getPredicate ());
                Vals[Cmp] = llvm::ConstantInt::get (Cmp->getType (), Res ? 1u : 0u);
              }
            }
          }
        } else if (auto *FCmp = llvm::dyn_cast<llvm::FCmpInst> (&Inst)) {
          llvm::Constant *L = EvalStaticValue (FCmp->getOperand (0), Vals, GlobalVals);
          llvm::Constant *R = EvalStaticValue (FCmp->getOperand (1), Vals, GlobalVals);
          if ((L != nullptr) && (R != nullptr)) {
            if (auto *CfL = llvm::dyn_cast<llvm::ConstantFP> (L)) {
              if (auto *CfR = llvm::dyn_cast<llvm::ConstantFP> (R)) {
                bool Res   = llvm::FCmpInst::compare (CfL->getValueAPF (), CfR->getValueAPF (), FCmp->getPredicate ());
                Vals[FCmp] = llvm::ConstantInt::get (FCmp->getType (), Res ? 1u : 0u);
              }
            }
          }
        } else if (auto *Cast = llvm::dyn_cast<llvm::CastInst> (&Inst)) {
          llvm::Constant *Src = EvalStaticValue (Cast->getOperand (0), Vals, GlobalVals);
          if (Src != nullptr) {
            Vals[Cast] =
              llvm::ConstantFoldCastOperand (Cast->getOpcode (), Src, Cast->getType (), mModule->getDataLayout ());
          }
        } else if (auto *Bin = llvm::dyn_cast<llvm::BinaryOperator> (&Inst)) {
          llvm::Constant *L = EvalStaticValue (Bin->getOperand (0), Vals, GlobalVals);
          llvm::Constant *R = EvalStaticValue (Bin->getOperand (1), Vals, GlobalVals);
          if ((L != nullptr) && (R != nullptr)) {
            Vals[Bin] = llvm::ConstantFoldBinaryOpOperands (Bin->getOpcode (), L, R, mModule->getDataLayout ());
          }
        } else if (auto *Sel = llvm::dyn_cast<llvm::SelectInst> (&Inst)) {
          llvm::Constant *Cond = EvalStaticValue (Sel->getCondition (), Vals, GlobalVals);
          if (auto *Ci = llvm::dyn_cast_or_null<llvm::ConstantInt> (Cond)) {
            Vals[Sel] =
              EvalStaticValue (Ci->isZero () ? Sel->getFalseValue () : Sel->getTrueValue (), Vals, GlobalVals);
          }
        }
      }
    }
  }

  for (llvm::GlobalVariable *Gv : TouchedGlobals) {
    auto It = GlobalVals.find (Gv);
    if (It != GlobalVals.end () && (It->second != nullptr)) {
      Gv->setInitializer (It->second);
      Gv->setConstant (true);
      Gv->setExternallyInitialized (false);
    }
  }

  // Replace any remaining undef-initialized internal addrspace(2) globals with zero constants so
  // constant propagation can fold them cleanly.
  for (llvm::GlobalVariable &Gv : mModule->globals ()) {
    if ((Gv.getAddressSpace () == 2u) && Gv.hasInternalLinkage () && Gv.hasInitializer () &&
        llvm::isa<llvm::UndefValue> (Gv.getInitializer ())) {
      Gv.setInitializer (llvm::Constant::getNullValue (Gv.getValueType ()));
      Gv.setConstant (true);
    }
  }
}

bool
AcAirModule::ForceInlineHelpers (std::string *OutError)
{
  constexpr unsigned kMaxInlineRounds = 128u;
  for (unsigned Round = 0; Round < kMaxInlineRounds; ++Round) {
    llvm::SmallVector<llvm::CallBase *, 16> CallSites;
    for (llvm::BasicBlock &Bb : *mEntryFunc) {
      for (llvm::Instruction &Inst : Bb) {
        if (auto *Cb = llvm::dyn_cast<llvm::CallBase> (&Inst)) {
          llvm::Function *Callee = Cb->getCalledFunction ();
          if ((Callee != nullptr) && !Callee->isDeclaration () && (Callee != mEntryFunc)) {
            CallSites.push_back (Cb);
          }
        }
      }
    }

    if (CallSites.empty ()) {
      return true;
    }

    bool Progress = false;
    for (llvm::CallBase *Cb : CallSites) {
      llvm::InlineFunctionInfo IFI;
      llvm::InlineResult       Res = llvm::InlineFunction (*Cb, IFI);
      if (Res.isSuccess ()) {
        Progress = true;
      } else {
        SetErr (OutError, "Failed to inline helper '" + Cb->getCalledFunction ()->getName ().str () +
                            "': " + Res.getFailureReason ());
        return false;
      }
    }

    if (!Progress) {
      break;
    }
  }

  if (CountRemainingInternalCalls () > 0u) {
    SetErr (OutError, "Force-inlining exceeded max depth with remaining internal calls");
    return false;
  }
  return true;
}

void
AcAirModule::RunCleanupPasses ()
{
  // First forward loads from constant addrspace(2) scalar/vector globals directly to their initializers
  // (excluding embedded sampler state globals which are passed as opaque pointers to sample intrinsics).
  llvm::SmallVector<llvm::LoadInst *, 32> ConstGlobalLoads;
  for (llvm::BasicBlock &Bb : *mEntryFunc) {
    for (llvm::Instruction &Inst : Bb) {
      if (auto *Load = llvm::dyn_cast<llvm::LoadInst> (&Inst)) {
        if (auto *Gv = llvm::dyn_cast<llvm::GlobalVariable> (Load->getPointerOperand ())) {
          if (Gv->isConstant () && Gv->hasInitializer () &&
              (mBindings.EmbeddedSamplerSlots.find (Gv) == mBindings.EmbeddedSamplerSlots.end ()) &&
              (Gv->getValueType () == Load->getType ())) {
            ConstGlobalLoads.push_back (Load);
          }
        }
      }
    }
  }
  for (llvm::LoadInst *Load : ConstGlobalLoads) {
    auto *Gv = llvm::cast<llvm::GlobalVariable> (Load->getPointerOperand ());
    Load->replaceAllUsesWith (Gv->getInitializer ());
    Load->eraseFromParent ();
  }

  llvm::LoopAnalysisManager     Lam;
  llvm::FunctionAnalysisManager Fam;
  llvm::CGSCCAnalysisManager    Cgam;
  llvm::ModuleAnalysisManager   Mam;

  llvm::PassBuilder Pb;
  Pb.registerModuleAnalyses (Mam);
  Pb.registerCGSCCAnalyses (Cgam);
  Pb.registerFunctionAnalyses (Fam);
  Pb.registerLoopAnalyses (Lam);
  Pb.crossRegisterProxies (Lam, Fam, Cgam, Mam);

  llvm::FunctionPassManager Fpm;
  Fpm.addPass (llvm::SROAPass (llvm::SROAOptions::ModifyCFG));
  Fpm.addPass (llvm::SCCPPass ());
  Fpm.addPass (llvm::SimplifyCFGPass ());
  Fpm.addPass (llvm::InstCombinePass ());
  Fpm.addPass (llvm::ADCEPass ());
  Fpm.addPass (llvm::SimplifyCFGPass ());

  Fpm.run (*mEntryFunc, Fam);
}

void
AcAirModule::FinalizeUboLayout ()
{
  // Assign a deterministic 8-byte slot in UBO0 for every Metal buffer(N) argument (sorted by N),
  // followed by a 16-byte aligned uint32[3] slot when the shader reads [[threads_per_grid]].
  std::vector<uint32_t> BufferSlots;
  bool                  NeedsThreadsPerGrid = false;
  for (const auto &In : mBindings.Inputs) {
    if (In.Kind == AcBindingKind::Buffer) {
      BufferSlots.push_back (In.LocationIndex);
    } else if ((In.Kind == AcBindingKind::SystemValue) && !In.Unused && (In.SysVal == AcSystemValue::ThreadsPerGrid)) {
      NeedsThreadsPerGrid = true;
    }
  }
  std::sort (BufferSlots.begin (), BufferSlots.end ());
  BufferSlots.erase (std::unique (BufferSlots.begin (), BufferSlots.end ()), BufferSlots.end ());

  uint32_t Offset = 0u;
  for (uint32_t Slot : BufferSlots) {
    mBindings.BufferUboOffsets[Slot] = Offset;
    Offset += 8u;
  }
  mBindings.ThreadsPerGridUboOffset = UINT32_MAX;
  if (NeedsThreadsPerGrid) {
    Offset                            = (Offset + 15u) & ~15u;
    mBindings.ThreadsPerGridUboOffset = Offset;
    Offset += 16u;
  }
  // Round UBO0 size up to 16-byte alignment (A6xx UBO const upload unit).
  mBindings.Ubo0SizeBytes = (Offset + 15u) & ~15u;

  // Assign deterministic varying slots to user/generated semantics.
  uint32_t NextVarying = 0u;
  auto     AssignSem   = [&] (const std::string &Sem) {
    if (!Sem.empty () && (mBindings.VaryingSlots.find (Sem) == mBindings.VaryingSlots.end ())) {
      mBindings.VaryingSlots[Sem] = NextVarying++;
    }
  };
  for (const auto &Out : mBindings.Outputs) {
    AssignSem (Out.Semantic);
  }
  for (const auto &In : mBindings.Inputs) {
    if (In.Kind == AcBindingKind::FragmentInput) {
      AssignSem (In.Semantic);
    }
  }
}

size_t
AcAirModule::CountRemainingInternalCalls () const
{
  if (mEntryFunc == nullptr) {
    return 0u;
  }
  size_t Count = 0u;
  for (const llvm::BasicBlock &Bb : *mEntryFunc) {
    for (const llvm::Instruction &Inst : Bb) {
      if (const auto *Cb = llvm::dyn_cast<llvm::CallBase> (&Inst)) {
        const llvm::Function *Callee = Cb->getCalledFunction ();
        if ((Callee != nullptr) && !Callee->isDeclaration ()) {
          ++Count;
        }
      }
    }
  }
  return Count;
}

} // namespace AcAdreno
