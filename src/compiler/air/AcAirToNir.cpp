/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "compiler/air/AcAirToNir.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/raw_ostream.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

namespace AcAdreno {

namespace {

constexpr double kPi    = 3.14159265358979323846;
constexpr double kLog2E = 1.44269504088896340736;
constexpr double kLn2   = 0.69314718055994530942;

void
SetErr (std::string *OutError, const std::string &Msg)
{
  if (OutError != nullptr) {
    *OutError = Msg;
  }
}

mesa_shader_stage
ToMesaStage (AcShaderStage Stage)
{
  switch (Stage) {
    case AcShaderStage::Vertex:
      return MESA_SHADER_VERTEX;
    case AcShaderStage::Fragment:
      return MESA_SHADER_FRAGMENT;
    case AcShaderStage::Compute:
      return MESA_SHADER_COMPUTE;
    default:
      return MESA_SHADER_FRAGMENT;
  }
}

const glsl_type *
LlvmTypeToGlslType (llvm::Type *Ty)
{
  if (Ty->isFloatTy ()) {
    return glsl_float_type ();
  }
  if (Ty->isHalfTy ()) {
    return glsl_float16_t_type ();
  }
  if (Ty->isDoubleTy ()) {
    return glsl_double_type ();
  }
  if (auto *IntTy = llvm::dyn_cast<llvm::IntegerType> (Ty)) {
    unsigned Bits = IntTy->getBitWidth ();
    if (Bits == 1u) {
      return glsl_bool_type ();
    }
    if (Bits <= 8u) {
      return glsl_uint8_t_type ();
    }
    if (Bits <= 16u) {
      return glsl_uint16_t_type ();
    }
    if (Bits <= 32u) {
      return glsl_uint_type ();
    }
    return glsl_uint64_t_type ();
  }
  if (auto *VecTy = llvm::dyn_cast<llvm::FixedVectorType> (Ty)) {
    unsigned         Count = VecTy->getNumElements ();
    const glsl_type *Elem  = LlvmTypeToGlslType (VecTy->getElementType ());
    if ((Count >= 1u) && (Count <= 4u)) {
      return glsl_vector_type (glsl_get_base_type (Elem), Count);
    }
  }
  return glsl_vec4_type ();
}

const glsl_type *
LlvmTypeToIoGlslType (llvm::Type *Ty)
{
  unsigned    Count  = 1u;
  llvm::Type *Scalar = Ty;
  if (auto *VecTy = llvm::dyn_cast<llvm::FixedVectorType> (Ty)) {
    Count  = std::min<unsigned> (std::max<unsigned> (VecTy->getNumElements (), 1u), 4u);
    Scalar = VecTy->getElementType ();
  }
  enum glsl_base_type Base = Scalar->isIntegerTy () ? GLSL_TYPE_UINT : GLSL_TYPE_FLOAT;
  return (Count == 1u) ? glsl_scalar_type (Base) : glsl_vector_type (Base, Count);
}

unsigned
LlvmScalarBitSize (llvm::Type *Ty)
{
  if (auto *VecTy = llvm::dyn_cast<llvm::FixedVectorType> (Ty)) {
    Ty = VecTy->getElementType ();
  }
  if (Ty->isFloatTy ()) {
    return 32u;
  }
  if (Ty->isHalfTy ()) {
    return 16u;
  }
  if (Ty->isDoubleTy ()) {
    return 64u;
  }
  if (Ty->isPointerTy ()) {
    return 64u;
  }
  if (auto *IntTy = llvm::dyn_cast<llvm::IntegerType> (Ty)) {
    unsigned Bits = IntTy->getBitWidth ();
    if (Bits == 1u) {
      return 1u;
    }
    if (Bits <= 8u) {
      return 8u;
    }
    if (Bits <= 16u) {
      return 16u;
    }
    if (Bits <= 32u) {
      return 32u;
    }
    return 64u;
  }
  return 32u;
}

unsigned
LlvmNumComponents (llvm::Type *Ty)
{
  if (auto *VecTy = llvm::dyn_cast<llvm::FixedVectorType> (Ty)) {
    return VecTy->getNumElements ();
  }
  return 1u;
}

// Represents either a single NIR SSA value or an aggregate (LLVM struct / array) of sub-values.
struct AcNirVal {
  nir_def              *Def = nullptr;
  std::vector<AcNirVal> Fields;

  bool IsAggregate () const
  {
    return (Def == nullptr) && !Fields.empty ();
  }

  static AcNirVal FromDef (nir_def *D)
  {
    AcNirVal V;
    V.Def = D;
    return V;
  }
};

enum class AcPtrSpace : uint8_t {
  Global64    = 0, // 64-bit GPU IOVA (addrspace 1 or 2 buffer) -> ldg/stg
  ConstData32 = 1, // Byte offset into shader->constant_data (internal constant addrspace 2 global)
  Shared32    = 2, // Byte offset into nir_var_mem_shared (addrspace 3)
  LocalAlloca = 3, // Byte-addressed nir_variable (nir_var_function_temp) for addrspace 0 alloca
  Texture     = 4, // Opaque texture binding slot
  Sampler     = 5, // Opaque sampler binding slot
};

struct AcPtrInfo {
  AcPtrSpace    Space      = AcPtrSpace::Global64;
  uint32_t      Slot       = 0;       // Texture/sampler slot, or base offset in constant_data/shared
  nir_variable *AllocaVar  = nullptr; // For LocalAlloca
  uint32_t      AllocaSize = 0;
  nir_def *OffsetDef = nullptr; // Dynamic byte offset (32-bit for ConstData/Shared/Local, 64-bit addr for Global64)
};

// Recursively serializes an LLVM Constant into raw little-endian bytes for shader->constant_data.
void
SerializeConstantBytes (const llvm::Constant *C, const llvm::DataLayout &Dl, std::vector<uint8_t> &Out)
{
  llvm::Type *Ty   = C->getType ();
  size_t      Size = static_cast<size_t> (Dl.getTypeStoreSize (Ty));
  size_t      Base = Out.size ();
  Out.resize (Base + Size, 0u);

  if (llvm::isa<llvm::ConstantAggregateZero> (C) || llvm::isa<llvm::UndefValue> (C)) {
    return;
  }
  if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (C)) {
    uint64_t Val = Ci->getZExtValue ();
    std::memcpy (Out.data () + Base, &Val, std::min (Size, sizeof (Val)));
    return;
  }
  if (auto *Cf = llvm::dyn_cast<llvm::ConstantFP> (C)) {
    if (Ty->isFloatTy ()) {
      float V = Cf->getValueAPF ().convertToFloat ();
      std::memcpy (Out.data () + Base, &V, sizeof (V));
    } else if (Ty->isHalfTy ()) {
      uint16_t Bits = static_cast<uint16_t> (Cf->getValueAPF ().bitcastToAPInt ().getZExtValue ());
      std::memcpy (Out.data () + Base, &Bits, sizeof (Bits));
    } else if (Ty->isDoubleTy ()) {
      double V = Cf->getValueAPF ().convertToDouble ();
      std::memcpy (Out.data () + Base, &V, sizeof (V));
    }
    return;
  }
  if (auto *Cds = llvm::dyn_cast<llvm::ConstantDataSequential> (C)) {
    llvm::StringRef Raw = Cds->getRawDataValues ();
    std::memcpy (Out.data () + Base, Raw.data (), std::min (Size, Raw.size ()));
    return;
  }
  if (auto *Ca = llvm::dyn_cast<llvm::ConstantArray> (C)) {
    uint64_t ElemStride = Dl.getTypeAllocSize (Ca->getType ()->getElementType ());
    for (unsigned i = 0; i < Ca->getNumOperands (); ++i) {
      std::vector<uint8_t> ElemBytes;
      SerializeConstantBytes (Ca->getOperand (i), Dl, ElemBytes);
      size_t Off = Base + static_cast<size_t> (i * ElemStride);
      if (Off + ElemBytes.size () <= Out.size ()) {
        std::memcpy (Out.data () + Off, ElemBytes.data (), ElemBytes.size ());
      }
    }
    return;
  }
  if (auto *Cv = llvm::dyn_cast<llvm::ConstantVector> (C)) {
    uint64_t ElemStride = Dl.getTypeStoreSize (Cv->getType ()->getElementType ());
    for (unsigned i = 0; i < Cv->getNumOperands (); ++i) {
      std::vector<uint8_t> ElemBytes;
      SerializeConstantBytes (Cv->getOperand (i), Dl, ElemBytes);
      size_t Off = Base + static_cast<size_t> (i * ElemStride);
      if (Off + ElemBytes.size () <= Out.size ()) {
        std::memcpy (Out.data () + Off, ElemBytes.data (), ElemBytes.size ());
      }
    }
    return;
  }
  if (auto *Cs = llvm::dyn_cast<llvm::ConstantStruct> (C)) {
    const llvm::StructLayout *Sl = Dl.getStructLayout (Cs->getType ());
    for (unsigned i = 0; i < Cs->getNumOperands (); ++i) {
      std::vector<uint8_t> ElemBytes;
      SerializeConstantBytes (Cs->getOperand (i), Dl, ElemBytes);
      size_t Off = Base + static_cast<size_t> (Sl->getElementOffset (i));
      if (Off + ElemBytes.size () <= Out.size ()) {
        std::memcpy (Out.data () + Off, ElemBytes.data (), ElemBytes.size ());
      }
    }
    return;
  }
}

class AirToNirTranslator {
public:
  AirToNirTranslator (AcAirModule &AirMod, const nir_shader_compiler_options *NirOptions, const AcAirToNirOptions &Opts)
      : mAirMod (AirMod), mMod (*AirMod.GetModule ()), mFn (*AirMod.GetEntryFunction ()), mDl (mMod.getDataLayout ()),
        mOpts (Opts), mNirOptions (NirOptions)
  {
  }

  nir_shader *Run (std::string *OutError);

private:
  nir_block *NewUnstructuredBlock ();
  void       InitShaderConstants ();
  bool       InitInputsAndOutputs (std::string *OutError);
  bool       TranslateFunction (std::string *OutError);
  bool       TranslateBlock (llvm::BasicBlock *Bb, nir_block *NirBb, std::string *OutError);
  bool       TranslateInstruction (llvm::Instruction &Inst, std::string *OutError);
  bool TranslateTerminator (llvm::Instruction *Term, llvm::BasicBlock *Bb, nir_block *NirBb, std::string *OutError);
  bool TranslateCall (llvm::CallBase &Call, std::string *OutError);
  bool TranslateTextureSample (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateTextureGather (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateTextureRead (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateTextureWrite (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateTextureSize (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateAirConvert (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateAirPackUnpack (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateAirAtomic (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError);
  bool TranslateLoad (llvm::LoadInst &Load, std::string *OutError);
  bool TranslateStore (llvm::StoreInst &Store, std::string *OutError);
  bool TranslateGep (llvm::GetElementPtrInst &Gep, std::string *OutError);
  bool EmitReturnStores (llvm::Value *RetVal, std::string *OutError);
  bool PopulatePhis (std::string *OutError);

  AcNirVal  GetVal (llvm::Value *V);
  nir_def  *GetDef (llvm::Value *V);
  AcNirVal  EmitConstant (llvm::Constant *C);
  AcPtrInfo ResolvePtr (llvm::Value *PtrVal);
  AcNirVal  LoadFromPtr (const AcPtrInfo &Ptr, llvm::Type *Ty, uint32_t ExtraByteOff, uint32_t Align);
  void StoreToPtr (const AcPtrInfo &Ptr, llvm::Type *Ty, const AcNirVal &Val, uint32_t ExtraByteOff, uint32_t Align);
  nir_def *LoadScalarOrVecFromPtr (const AcPtrInfo &Ptr, unsigned NumComps, unsigned BitSize, uint32_t ExtraByteOff,
                                   uint32_t Align);
  void     StoreScalarOrVecToPtr (const AcPtrInfo &Ptr, nir_def *Val, uint32_t ExtraByteOff, uint32_t Align);
  nir_def *ResizeVec (nir_def *V, unsigned TargetComps);
  nir_def *EmitAtanApprox (nir_def *X);
  nir_def *EmitAtan2Approx (nir_def *Y, nir_def *X);
  nir_def *EmitAsinApprox (nir_def *X);
  nir_def *EmitAcosApprox (nir_def *X);

  AcAirModule                       &mAirMod;
  llvm::Module                      &mMod;
  llvm::Function                    &mFn;
  const llvm::DataLayout            &mDl;
  const AcAirToNirOptions           &mOpts;
  const nir_shader_compiler_options *mNirOptions = nullptr;

  nir_builder        mB    = {};
  nir_shader        *mSh   = nullptr;
  nir_function_impl *mImpl = nullptr;

  std::vector<uint8_t>                                       mConstData;
  std::unordered_map<const llvm::GlobalVariable *, uint32_t> mConstGlobalOffsets;
  std::unordered_map<const llvm::GlobalVariable *, uint32_t> mSharedGlobalOffsets;

  std::unordered_map<const llvm::Value *, AcNirVal>         mValues;
  std::unordered_map<const llvm::Value *, AcPtrInfo>        mPtrs;
  std::unordered_map<const llvm::BasicBlock *, nir_block *> mBlockMap;

  // For phi resolution when switch creates intermediate check blocks:
  // maps (llvmPred, llvmSucc) -> actual nir_block* that jumped into llvmSucc.
  std::map<std::pair<const llvm::BasicBlock *, const llvm::BasicBlock *>, nir_block *> mEdgePredMap;

  struct PendingPhi {
    llvm::PHINode    *LlvmPhi = nullptr;
    nir_phi_instr    *NirPhi  = nullptr;
    llvm::BasicBlock *OwnerBb = nullptr;
  };
  std::vector<PendingPhi> mPendingPhis;

  // Output variables mapped by AcAirOutputInfo index.
  std::vector<nir_variable *> mOutputVars;
  uint32_t                    mTempAllocaCount = 0;
  std::string                 mLastError;
};

nir_block *
AirToNirTranslator::NewUnstructuredBlock ()
{
  nir_block *Blk = nir_block_create (mImpl);
  exec_list_push_tail (&mImpl->body, &Blk->cf_node.node);
  Blk->cf_node.parent = &mImpl->cf_node;
  return Blk;
}

void
AirToNirTranslator::InitShaderConstants ()
{
  const auto &Bindings = mAirMod.GetBindings ();

  for (llvm::GlobalVariable &Gv : mMod.globals ()) {
    if (Bindings.EmbeddedSamplerSlots.find (&Gv) != Bindings.EmbeddedSamplerSlots.end ()) {
      continue;
    }
    if (Gv.getName ().starts_with ("llvm.")) {
      continue;
    }
    if (Gv.getAddressSpace () == 3u) {
      // Threadgroup (shared) global variable.
      uint32_t Align = std::max<uint32_t> (4u, static_cast<uint32_t> (Gv.getAlign ().valueOrOne ().value ()));
      uint32_t Off   = (mSh->info.shared_size + Align - 1u) & ~(Align - 1u);
      uint32_t Size  = static_cast<uint32_t> (mDl.getTypeAllocSize (Gv.getValueType ()));
      mSharedGlobalOffsets[&Gv] = Off;
      mSh->info.shared_size     = Off + Size;
      continue;
    }
    if (Gv.hasInitializer () && (Gv.getAddressSpace () == 2u || Gv.isConstant ())) {
      // Align each constant global to 16 bytes inside shader->constant_data.
      size_t AlignedOff = (mConstData.size () + 15u) & ~size_t (15u);
      mConstData.resize (AlignedOff, 0u);
      mConstGlobalOffsets[&Gv] = static_cast<uint32_t> (AlignedOff);
      SerializeConstantBytes (Gv.getInitializer (), mDl, mConstData);
    }
  }

  if (!mConstData.empty ()) {
    size_t Padded = (mConstData.size () + 15u) & ~size_t (15u);
    mConstData.resize (Padded, 0u);
    mSh->constant_data_size = static_cast<unsigned> (mConstData.size ());
    mSh->constant_data      = ralloc_size (mSh, mSh->constant_data_size);
    std::memcpy (mSh->constant_data, mConstData.data (), mConstData.size ());
  }
}

nir_def *
AirToNirTranslator::ResizeVec (nir_def *V, unsigned TargetComps)
{
  if (V->num_components == TargetComps) {
    return V;
  }
  if (V->num_components > TargetComps) {
    return nir_trim_vector (&mB, V, TargetComps);
  }
  nir_def *Comps[4] = {};
  for (unsigned i = 0; i < TargetComps; ++i) {
    if (i < V->num_components) {
      Comps[i] = nir_channel (&mB, V, i);
    } else {
      Comps[i] = nir_imm_zero (&mB, 1u, V->bit_size);
    }
  }
  return nir_vec (&mB, Comps, TargetComps);
}

bool
AirToNirTranslator::InitInputsAndOutputs (std::string *OutError)
{
  auto &Bindings = mAirMod.GetBindingsMut ();

  // Merge external varying slot map (e.g., from VS when compiling FS).
  if (mOpts.ExternalVaryingSlots != nullptr) {
    for (const auto &[Sem, Slot] : *mOpts.ExternalVaryingSlots) {
      Bindings.VaryingSlots[Sem] = Slot;
    }
  }

  if (Bindings.Ubo0SizeBytes > 0u) {
    mSh->info.num_ubos = 1u;
  }
  if (Bindings.Stage == AcShaderStage::Compute) {
    mSh->info.workgroup_size_variable = mOpts.VariableWorkgroupSize;
    mSh->info.workgroup_size[0]       = mOpts.VariableWorkgroupSize ? 0u : mOpts.WorkgroupSize[0];
    mSh->info.workgroup_size[1]       = mOpts.VariableWorkgroupSize ? 0u : mOpts.WorkgroupSize[1];
    mSh->info.workgroup_size[2]       = mOpts.VariableWorkgroupSize ? 0u : mOpts.WorkgroupSize[2];
  }

  // Create NIR output variables.
  mOutputVars.resize (Bindings.Outputs.size (), nullptr);
  for (size_t i = 0; i < Bindings.Outputs.size (); ++i) {
    const auto &Out     = Bindings.Outputs[i];
    llvm::Type *RetTy   = mFn.getReturnType ();
    llvm::Type *FieldTy = RetTy;
    if (auto *St = llvm::dyn_cast<llvm::StructType> (RetTy)) {
      if (Out.StructIndex < St->getNumElements ()) {
        FieldTy = St->getElementType (Out.StructIndex);
      }
    }

    const glsl_type *VarTy = LlvmTypeToIoGlslType (FieldTy);
    std::string      Name  = Out.ArgName.empty () ? ("out_" + std::to_string (i)) : Out.ArgName;

    if (Bindings.Stage == AcShaderStage::Vertex) {
      if (Out.IsPosition) {
        nir_variable *Var  = nir_variable_create (mSh, nir_var_shader_out, glsl_vec4_type (), Name.c_str ());
        Var->data.location = VARYING_SLOT_POS;
        mOutputVars[i]     = Var;
      } else if (Out.IsPointSize) {
        nir_variable *Var  = nir_variable_create (mSh, nir_var_shader_out, glsl_float_type (), Name.c_str ());
        Var->data.location = VARYING_SLOT_PSIZ;
        mOutputVars[i]     = Var;
      } else if (!Out.Semantic.empty ()) {
        uint32_t      Slot = Bindings.VaryingSlots[Out.Semantic];
        nir_variable *Var  = nir_variable_create (mSh, nir_var_shader_out, VarTy, Name.c_str ());
        Var->data.location = VARYING_SLOT_VAR0 + Slot;
        mOutputVars[i]     = Var;
      }
    } else if (Bindings.Stage == AcShaderStage::Fragment) {
      if (Out.IsRenderTarget) {
        // Promote half4/float4/int render target outputs to 32-bit vec4/uvec4 for uniform RB export.
        const glsl_type *RtTy = FieldTy->getScalarType ()->isIntegerTy () ? glsl_uvec4_type () : glsl_vec4_type ();
        nir_variable    *Var  = nir_variable_create (mSh, nir_var_shader_out, RtTy, Name.c_str ());
        Var->data.location    = FRAG_RESULT_DATA0 + Out.RenderTargetIndex;
        mOutputVars[i]        = Var;
      } else if (Out.IsDepth) {
        nir_variable *Var  = nir_variable_create (mSh, nir_var_shader_out, glsl_float_type (), Name.c_str ());
        Var->data.location = FRAG_RESULT_DEPTH;
        mOutputVars[i]     = Var;
      }
    }
  }

  // Fallback for Fragment shaders whose output metadata was omitted.
  if ((Bindings.Stage == AcShaderStage::Fragment) && mOutputVars.empty () && !mFn.getReturnType ()->isVoidTy ()) {
    nir_variable *Var  = nir_variable_create (mSh, nir_var_shader_out, glsl_vec4_type (), "color0");
    Var->data.location = FRAG_RESULT_DATA0;
    mOutputVars.push_back (Var);
  }

  // Track max texture / sampler counts.
  uint32_t MaxTex  = 0u;
  uint32_t MaxSamp = 0u;
  for (const auto &Samp : Bindings.EmbeddedSamplers) {
    MaxSamp = std::max (MaxSamp, Samp.Slot + 1u);
  }

  // Bind every LLVM function argument in the prologue block.
  for (const auto &ArgInfo : Bindings.Inputs) {
    if (ArgInfo.ArgIndex >= mFn.arg_size ()) {
      continue;
    }
    llvm::Argument *LlvmArg = mFn.getArg (ArgInfo.ArgIndex);
    llvm::Type     *ArgTy   = LlvmArg->getType ();

    switch (ArgInfo.Kind) {
      case AcBindingKind::Buffer: {
        uint32_t              UboOff = Bindings.BufferUboOffsets[ArgInfo.LocationIndex];
        _nir_load_ubo_indices Idx    = {};
        Idx.align_mul                = 8u;
        Idx.range_base               = 0u;
        Idx.range                    = Bindings.Ubo0SizeBytes;
        nir_def  *BaseAddr = _nir_build_load_ubo (&mB, 1u, 64u, nir_imm_int (&mB, 0), nir_imm_int (&mB, UboOff), Idx);
        AcPtrInfo Pi;
        Pi.Space         = AcPtrSpace::Global64;
        Pi.Slot          = ArgInfo.LocationIndex;
        Pi.OffsetDef     = BaseAddr;
        mPtrs[LlvmArg]   = Pi;
        mValues[LlvmArg] = AcNirVal::FromDef (BaseAddr);
        break;
      }

      case AcBindingKind::ThreadgroupMemory: {
        uint32_t Size         = std::max<uint32_t> (ArgInfo.BufferSize, 256u);
        uint32_t Off          = (mSh->info.shared_size + 15u) & ~15u;
        mSh->info.shared_size = Off + Size;
        AcPtrInfo Pi;
        Pi.Space         = AcPtrSpace::Shared32;
        Pi.Slot          = Off;
        Pi.OffsetDef     = nir_imm_int (&mB, Off);
        mPtrs[LlvmArg]   = Pi;
        mValues[LlvmArg] = AcNirVal::FromDef (Pi.OffsetDef);
        break;
      }

      case AcBindingKind::Texture: {
        AcPtrInfo Pi;
        Pi.Space       = AcPtrSpace::Texture;
        Pi.Slot        = ArgInfo.LocationIndex;
        mPtrs[LlvmArg] = Pi;
        MaxTex         = std::max (MaxTex, ArgInfo.LocationIndex + 1u);
        if ((ArgInfo.Access == AcResourceAccess::Write) || (ArgInfo.Access == AcResourceAccess::ReadWrite)) {
          mSh->info.num_images =
            std::max<uint8_t> (mSh->info.num_images, static_cast<uint8_t> (ArgInfo.LocationIndex + 1u));
        }
        break;
      }

      case AcBindingKind::Sampler: {
        AcPtrInfo Pi;
        Pi.Space       = AcPtrSpace::Sampler;
        Pi.Slot        = ArgInfo.LocationIndex;
        mPtrs[LlvmArg] = Pi;
        MaxSamp        = std::max (MaxSamp, ArgInfo.LocationIndex + 1u);
        break;
      }

      case AcBindingKind::VertexInput: {
        if (ArgInfo.Unused) {
          mValues[LlvmArg] = EmitConstant (llvm::Constant::getNullValue (ArgTy));
          break;
        }
        // A6xx VFD always fetches into 32-bit full registers; narrow to half/i16/i8 after loading.
        const glsl_type *VarTy = LlvmTypeToIoGlslType (ArgTy);
        std::string      Name =
          ArgInfo.ArgName.empty () ? ("attr_" + std::to_string (ArgInfo.LocationIndex)) : ArgInfo.ArgName;
        nir_variable *Var  = nir_variable_create (mSh, nir_var_shader_in, VarTy, Name.c_str ());
        Var->data.location = VERT_ATTRIB_GENERIC0 + ArgInfo.LocationIndex;
        nir_def *Val       = nir_load_var (&mB, Var);
        unsigned WantBits  = LlvmScalarBitSize (ArgTy);
        if (WantBits != Val->bit_size) {
          if (ArgTy->getScalarType ()->isFloatingPointTy ()) {
            Val = nir_f2fN (&mB, Val, WantBits);
          } else if (WantBits == 1u) {
            Val = nir_i2b (&mB, Val);
          } else {
            Val = nir_u2uN (&mB, Val, WantBits);
          }
        }
        mValues[LlvmArg] = AcNirVal::FromDef (Val);
        break;
      }

      case AcBindingKind::FragmentInput: {
        if (ArgInfo.Unused) {
          mValues[LlvmArg] = EmitConstant (llvm::Constant::getNullValue (ArgTy));
          break;
        }
        // VPC varyings and ir3 bary.f / flat.b produce 32-bit values; narrow to half/i16/i8 after loading.
        uint32_t         Slot  = Bindings.VaryingSlots[ArgInfo.Semantic];
        const glsl_type *VarTy = LlvmTypeToIoGlslType (ArgTy);
        std::string      Name  = ArgInfo.ArgName.empty () ? ("in_" + std::to_string (Slot)) : ArgInfo.ArgName;
        nir_variable    *Var   = nir_variable_create (mSh, nir_var_shader_in, VarTy, Name.c_str ());
        Var->data.location     = VARYING_SLOT_VAR0 + Slot;
        if (glsl_type_is_integer (VarTy)) {
          Var->data.interpolation = INTERP_MODE_FLAT;
        } else {
          switch (ArgInfo.InterpMode) {
            case AcInterpMode::Flat:
              Var->data.interpolation = INTERP_MODE_FLAT;
              break;
            case AcInterpMode::NoPerspective:
              Var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
              break;
            default:
              Var->data.interpolation = INTERP_MODE_SMOOTH;
              break;
          }
        }
        if (ArgInfo.InterpLoc == AcInterpLocation::Centroid) {
          Var->data.centroid = 1;
        } else if (ArgInfo.InterpLoc == AcInterpLocation::Sample) {
          Var->data.sample = 1;
        }
        nir_def *Val      = nir_load_var (&mB, Var);
        unsigned WantBits = LlvmScalarBitSize (ArgTy);
        if (WantBits != Val->bit_size) {
          if (ArgTy->getScalarType ()->isFloatingPointTy ()) {
            Val = nir_f2fN (&mB, Val, WantBits);
          } else if (WantBits == 1u) {
            Val = nir_i2b (&mB, Val);
          } else {
            Val = nir_u2uN (&mB, Val, WantBits);
          }
        }
        mValues[LlvmArg] = AcNirVal::FromDef (Val);
        break;
      }

      case AcBindingKind::RenderTargetInput: {
        // Framebuffer fetch input ([[color(0)]], e.g. compositor in-place blending).
        // Emit non-array nir_texop_txf_ms_fb directly so ir3 does not pull an unexported VARYING_SLOT_LAYER input.
        mSh->info.fs.uses_fbfetch_output = true;
        nir_def *FragCoord               = nir_load_frag_coord (&mB);
        nir_def *PixelXY                 = nir_f2i32 (&mB, nir_trim_vector (&mB, FragCoord, 2u));
        nir_def *SampleId                = nir_load_sample_id (&mB);

        nir_tex_instr *Tex    = nir_tex_instr_create (mSh, 3u);
        Tex->op               = nir_texop_txf_ms_fb;
        Tex->sampler_dim      = GLSL_SAMPLER_DIM_2D;
        Tex->coord_components = 2;
        Tex->is_array         = false;
        Tex->can_speculate    = true;
        Tex->dest_type        = ArgTy->getScalarType ()->isIntegerTy () ? nir_type_uint32 : nir_type_float32;
        Tex->src[0]           = nir_tex_src_for_ssa (nir_tex_src_coord, PixelXY);
        Tex->src[1]           = nir_tex_src_for_ssa (nir_tex_src_ms_index, SampleId);
        nir_def *FbIdxDef     = nir_imm_int (&mB, static_cast<int> (ArgInfo.LocationIndex));
        Tex->src[2]           = nir_tex_src_for_ssa (nir_tex_src_texture_handle, FbIdxDef);
        nir_def_init (&Tex->instr, &Tex->def, 4u, 32u);
        nir_builder_instr_insert (&mB, &Tex->instr);

        nir_def *Val        = &Tex->def;
        unsigned TargetBits = LlvmScalarBitSize (ArgTy);
        if (Val->bit_size != TargetBits) {
          if (ArgTy->getScalarType ()->isFloatingPointTy ()) {
            Val = nir_f2fN (&mB, Val, TargetBits);
          } else {
            Val = nir_u2uN (&mB, Val, TargetBits);
          }
        }
        Val              = ResizeVec (Val, LlvmNumComponents (ArgTy));
        mValues[LlvmArg] = AcNirVal::FromDef (Val);
        break;
      }

      case AcBindingKind::SystemValue: {
        if (ArgInfo.Unused) {
          mValues[LlvmArg] = EmitConstant (llvm::Constant::getNullValue (ArgTy));
          break;
        }
        unsigned Comps = LlvmNumComponents (ArgTy);
        unsigned Bits  = LlvmScalarBitSize (ArgTy);
        nir_def *SvDef = nullptr;

        switch (ArgInfo.SysVal) {
          case AcSystemValue::Position:
            SvDef = nir_load_frag_coord (&mB);
            if (Bits != 32u) {
              SvDef = nir_f2fN (&mB, SvDef, Bits);
            }
            SvDef = ResizeVec (SvDef, Comps);
            break;
          case AcSystemValue::VertexId:
            SvDef = nir_load_vertex_id (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::InstanceId:
            SvDef = nir_load_instance_id (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::BaseVertex:
            SvDef = nir_load_base_vertex (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::BaseInstance:
            SvDef = nir_load_base_instance (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::FrontFacing:
            SvDef = nir_load_front_face (&mB, 1u);
            if (Bits != 1u) {
              SvDef = nir_b2iN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::SampleId:
            SvDef = nir_load_sample_id (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadPositionInGrid:
            SvDef = ResizeVec (nir_load_global_invocation_id (&mB, 32u), Comps);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadPositionInThreadgroup:
            SvDef = ResizeVec (nir_load_local_invocation_id (&mB), Comps);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadgroupPositionInGrid:
            SvDef = ResizeVec (nir_load_workgroup_id (&mB), Comps);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadsPerThreadgroup:
            SvDef = ResizeVec (nir_load_workgroup_size (&mB), Comps);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadgroupsPerGrid:
            SvDef = ResizeVec (nir_load_num_workgroups (&mB), Comps);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadsPerGrid: {
            // Read exact dispatch grid dimensions (uint32[3]) from dedicated UBO0 slot without aliasing
            // ir3 base_workgroup_id (which nir_lower_compute_system_values adds into global_invocation_id).
            unsigned LoadComps = std::min<unsigned> (Comps, 3u);
            if (Bindings.ThreadsPerGridUboOffset != UINT32_MAX) {
              _nir_load_ubo_indices Idx = {};
              Idx.align_mul             = 16u;
              Idx.range_base            = 0u;
              Idx.range                 = Bindings.Ubo0SizeBytes;
              SvDef = _nir_build_load_ubo (&mB, LoadComps, 32u, nir_imm_int (&mB, 0),
                                           nir_imm_int (&mB, Bindings.ThreadsPerGridUboOffset), Idx);
            } else {
              SvDef = nir_imm_zero (&mB, LoadComps, 32u);
            }
            SvDef = ResizeVec (SvDef, Comps);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          }
          case AcSystemValue::ThreadIndexInThreadgroup:
            SvDef = nir_load_local_invocation_index (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadIndexInSimdgroup:
            SvDef = nir_load_subgroup_invocation (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::SimdgroupIndexInThreadgroup:
            SvDef = nir_load_subgroup_id (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          case AcSystemValue::ThreadsPerSimdgroup:
            SvDef = nir_load_subgroup_size (&mB);
            if (Bits != 32u) {
              SvDef = nir_u2uN (&mB, SvDef, Bits);
            }
            break;
          default:
            SvDef = nir_imm_zero (&mB, Comps, Bits);
            break;
        }
        mValues[LlvmArg] = AcNirVal::FromDef (SvDef);
        break;
      }

      default:
        mValues[LlvmArg] = EmitConstant (llvm::Constant::getNullValue (ArgTy));
        break;
    }
  }

  // Zero-initialize any function argument not listed in metadata.
  for (llvm::Argument &Arg : mFn.args ()) {
    if ((mValues.find (&Arg) == mValues.end ()) && (mPtrs.find (&Arg) == mPtrs.end ())) {
      mValues[&Arg] = EmitConstant (llvm::Constant::getNullValue (Arg.getType ()));
    }
  }

  if (MaxTex > 0u) {
    mSh->info.textures_used[0] = (MaxTex >= 32u) ? ~0u : ((1u << MaxTex) - 1u);
  }
  if (MaxSamp > 0u) {
    mSh->info.samplers_used[0] = (MaxSamp >= 32u) ? ~0u : ((1u << MaxSamp) - 1u);
  }

  (void)OutError;
  return true;
}

AcNirVal
AirToNirTranslator::EmitConstant (llvm::Constant *C)
{
  if (C == nullptr) {
    return AcNirVal::FromDef (nir_imm_int (&mB, 0));
  }
  llvm::Type *Ty = C->getType ();

  if (auto *St = llvm::dyn_cast<llvm::StructType> (Ty)) {
    AcNirVal Agg;
    Agg.Fields.reserve (St->getNumElements ());
    for (unsigned i = 0; i < St->getNumElements (); ++i) {
      llvm::Constant *El = C->getAggregateElement (i);
      Agg.Fields.push_back (El ? EmitConstant (El)
                               : EmitConstant (llvm::Constant::getNullValue (St->getElementType (i))));
    }
    return Agg;
  }
  if (auto *At = llvm::dyn_cast<llvm::ArrayType> (Ty)) {
    AcNirVal Agg;
    Agg.Fields.reserve (At->getNumElements ());
    for (unsigned i = 0; i < At->getNumElements (); ++i) {
      llvm::Constant *El = C->getAggregateElement (i);
      Agg.Fields.push_back (El ? EmitConstant (El)
                               : EmitConstant (llvm::Constant::getNullValue (At->getElementType ())));
    }
    return Agg;
  }
  if (Ty->isPointerTy ()) {
    AcPtrInfo Pi = ResolvePtr (C);
    if (Pi.OffsetDef != nullptr) {
      return AcNirVal::FromDef (Pi.OffsetDef);
    }
    return AcNirVal::FromDef (nir_imm_int64 (&mB, 0));
  }
  if (llvm::isa<llvm::UndefValue> (C) || llvm::isa<llvm::ConstantAggregateZero> (C)) {
    return AcNirVal::FromDef (nir_imm_zero (&mB, LlvmNumComponents (Ty), LlvmScalarBitSize (Ty)));
  }
  if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (C)) {
    unsigned Bits  = LlvmScalarBitSize (Ty);
    unsigned Comps = LlvmNumComponents (Ty);
    nir_def *S = (Bits == 1u) ? nir_imm_bool (&mB, !Ci->isZero ()) : nir_imm_intN_t (&mB, Ci->getZExtValue (), Bits);
    if (Comps <= 1u) {
      return AcNirVal::FromDef (S);
    }
    if (Comps <= 4u) {
      nir_def *Elems[4] = {S, S, S, S};
      return AcNirVal::FromDef (nir_vec (&mB, Elems, Comps));
    }
    AcNirVal Agg;
    Agg.Fields.assign (Comps, AcNirVal::FromDef (S));
    return Agg;
  }
  if (auto *Cf = llvm::dyn_cast<llvm::ConstantFP> (C)) {
    llvm::Type *ElemTy = Ty->getScalarType ();
    unsigned    Comps  = LlvmNumComponents (Ty);
    nir_def    *S      = nullptr;
    if (ElemTy->isFloatTy ()) {
      S = nir_imm_float (&mB, Cf->getValueAPF ().convertToFloat ());
    } else if (ElemTy->isHalfTy ()) {
      uint16_t Bits = static_cast<uint16_t> (Cf->getValueAPF ().bitcastToAPInt ().getZExtValue ());
      S             = nir_imm_intN_t (&mB, Bits, 16u);
    } else {
      S = nir_imm_double (&mB, Cf->getValueAPF ().convertToDouble ());
    }
    if (Comps <= 1u) {
      return AcNirVal::FromDef (S);
    }
    if (Comps <= 4u) {
      nir_def *Elems[4] = {S, S, S, S};
      return AcNirVal::FromDef (nir_vec (&mB, Elems, Comps));
    }
    AcNirVal Agg;
    Agg.Fields.assign (Comps, AcNirVal::FromDef (S));
    return Agg;
  }
  if (auto *VecTy = llvm::dyn_cast<llvm::FixedVectorType> (Ty)) {
    unsigned Count = VecTy->getNumElements ();
    if (Count <= 4u) {
      nir_def *Elems[4] = {};
      for (unsigned i = 0; i < Count; ++i) {
        llvm::Constant *Elem = C->getAggregateElement (i);
        Elems[i]             = ((Elem != nullptr) && (Elem != C))
                                 ? EmitConstant (Elem).Def
                                 : nir_imm_zero (&mB, 1u, LlvmScalarBitSize (VecTy->getElementType ()));
      }
      return AcNirVal::FromDef (nir_vec (&mB, Elems, Count));
    }
    AcNirVal Agg;
    Agg.Fields.reserve (Count);
    for (unsigned i = 0; i < Count; ++i) {
      llvm::Constant *Elem = C->getAggregateElement (i);
      Agg.Fields.push_back (((Elem != nullptr) && (Elem != C))
                              ? EmitConstant (Elem)
                              : EmitConstant (llvm::Constant::getNullValue (VecTy->getElementType ())));
    }
    return Agg;
  }

  return AcNirVal::FromDef (nir_imm_zero (&mB, LlvmNumComponents (Ty), LlvmScalarBitSize (Ty)));
}

AcNirVal
AirToNirTranslator::GetVal (llvm::Value *V)
{
  auto It = mValues.find (V);
  if (It != mValues.end ()) {
    return It->second;
  }
  if (auto *C = llvm::dyn_cast<llvm::Constant> (V)) {
    return EmitConstant (C);
  }
  return AcNirVal::FromDef (nir_imm_zero (&mB, LlvmNumComponents (V->getType ()), LlvmScalarBitSize (V->getType ())));
}

nir_def *
AirToNirTranslator::GetDef (llvm::Value *V)
{
  AcNirVal Val = GetVal (V);
  if (Val.Def != nullptr) {
    return Val.Def;
  }
  return nir_imm_zero (&mB, LlvmNumComponents (V->getType ()), LlvmScalarBitSize (V->getType ()));
}

AcPtrInfo
AirToNirTranslator::ResolvePtr (llvm::Value *PtrVal)
{
  auto It = mPtrs.find (PtrVal);
  if (It != mPtrs.end ()) {
    return It->second;
  }

  // Constant expression GEP / bitcast / addrspacecast.
  if (auto *Ce = llvm::dyn_cast<llvm::ConstantExpr> (PtrVal)) {
    if (Ce->getOpcode () == llvm::Instruction::GetElementPtr) {
      auto       *GepOp = llvm::cast<llvm::GEPOperator> (Ce);
      AcPtrInfo   Base  = ResolvePtr (GepOp->getPointerOperand ());
      llvm::APInt Off (64, 0);
      if (GepOp->accumulateConstantOffset (mDl, Off)) {
        int64_t Delta = Off.getSExtValue ();
        if (Base.Space == AcPtrSpace::Global64) {
          Base.OffsetDef = nir_iadd_imm (&mB, Base.OffsetDef, static_cast<uint64_t> (Delta));
        } else if (Base.OffsetDef != nullptr) {
          Base.OffsetDef = nir_iadd_imm (&mB, Base.OffsetDef, static_cast<uint32_t> (Delta));
        }
      }
      return Base;
    }
    if ((Ce->getOpcode () == llvm::Instruction::BitCast) || (Ce->getOpcode () == llvm::Instruction::AddrSpaceCast)) {
      return ResolvePtr (Ce->getOperand (0));
    }
  }

  if (auto *Gv = llvm::dyn_cast<llvm::GlobalVariable> (PtrVal)) {
    const auto &SampMap = mAirMod.GetBindings ().EmbeddedSamplerSlots;
    auto        Sit     = SampMap.find (Gv);
    if (Sit != SampMap.end ()) {
      AcPtrInfo Pi;
      Pi.Space = AcPtrSpace::Sampler;
      Pi.Slot  = Sit->second;
      return Pi;
    }
    auto Cit = mConstGlobalOffsets.find (Gv);
    if (Cit != mConstGlobalOffsets.end ()) {
      AcPtrInfo Pi;
      Pi.Space     = AcPtrSpace::ConstData32;
      Pi.Slot      = Cit->second;
      Pi.OffsetDef = nir_imm_int (&mB, Cit->second);
      return Pi;
    }
    auto Shit = mSharedGlobalOffsets.find (Gv);
    if (Shit != mSharedGlobalOffsets.end ()) {
      AcPtrInfo Pi;
      Pi.Space     = AcPtrSpace::Shared32;
      Pi.Slot      = Shit->second;
      Pi.OffsetDef = nir_imm_int (&mB, Shit->second);
      return Pi;
    }
  }

  if ((PtrVal == nullptr) || llvm::isa<llvm::ConstantPointerNull> (PtrVal) || llvm::isa<llvm::UndefValue> (PtrVal)) {
    AcPtrInfo Pi;
    Pi.Space     = AcPtrSpace::Global64;
    Pi.OffsetDef = nir_imm_int64 (&mB, 0);
    return Pi;
  }

  // Fallback: treat as 64-bit global pointer value.
  AcPtrInfo Pi;
  Pi.Space     = AcPtrSpace::Global64;
  Pi.OffsetDef = llvm::isa<llvm::Constant> (PtrVal) ? nir_imm_int64 (&mB, 0) : GetDef (PtrVal);
  if (Pi.OffsetDef->bit_size != 64u) {
    Pi.OffsetDef = nir_u2u64 (&mB, Pi.OffsetDef);
  }
  return Pi;
}

nir_def *
AirToNirTranslator::LoadScalarOrVecFromPtr (const AcPtrInfo &Ptr, unsigned NumComps, unsigned BitSize,
                                            uint32_t ExtraByteOff, uint32_t Align)
{
  uint32_t EffectiveAlign = std::max<uint32_t> (1u, Align);
  unsigned NirBits        = (BitSize == 1u) ? 8u : BitSize;
  nir_def *Res            = nullptr;

  if (Ptr.Space == AcPtrSpace::Global64) {
    nir_def *Addr = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    _nir_load_global_indices Idx = {};
    Idx.align_mul                = EffectiveAlign;
    Res                          = _nir_build_load_global (&mB, NumComps, NirBits, Addr, Idx);
  } else if (Ptr.Space == AcPtrSpace::ConstData32) {
    nir_def *Off = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    _nir_load_constant_indices Idx = {};
    Idx.base                       = 0u;
    Idx.range                      = mSh->constant_data_size;
    Idx.align_mul                  = EffectiveAlign;
    Res                            = _nir_build_load_constant (&mB, NumComps, NirBits, Off, Idx);
  } else if (Ptr.Space == AcPtrSpace::Shared32) {
    nir_def *Off = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    _nir_load_shared_indices Idx = {};
    Idx.align_mul                = EffectiveAlign;
    Res                          = _nir_build_load_shared (&mB, NumComps, NirBits, Off, Idx);
  } else if ((Ptr.Space == AcPtrSpace::LocalAlloca) && (Ptr.AllocaVar != nullptr)) {
    // Byte-addressed local array of uint32_t words.
    nir_def *ByteOff   = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    nir_def *Comps[4]  = {};
    unsigned ElemBytes = std::max<unsigned> (1u, NirBits / 8u);
    for (unsigned c = 0; c < NumComps; ++c) {
      nir_def         *ElemOff  = (c == 0u) ? ByteOff : nir_iadd_imm (&mB, ByteOff, c * ElemBytes);
      nir_def         *WordIdx  = nir_ushr_imm (&mB, ElemOff, 2u);
      nir_deref_instr *ArrDeref = nir_build_deref_var (&mB, Ptr.AllocaVar);
      nir_deref_instr *ElDeref  = nir_build_deref_array (&mB, ArrDeref, WordIdx);
      nir_def         *Word     = nir_load_deref (&mB, ElDeref);
      if (NirBits == 32u) {
        Comps[c] = Word;
      } else if (NirBits == 64u) {
        nir_deref_instr *HiDeref = nir_build_deref_array (&mB, ArrDeref, nir_iadd_imm (&mB, WordIdx, 1u));
        nir_def         *Hi      = nir_load_deref (&mB, HiDeref);
        Comps[c]                 = nir_pack_64_2x32_split (&mB, Word, Hi);
      } else {
        nir_def *Shift = nir_ishl_imm (&mB, nir_iand_imm (&mB, ElemOff, 3u), 3u);
        nir_def *Shr   = nir_ushr (&mB, Word, Shift);
        Comps[c]       = nir_u2uN (&mB, Shr, NirBits);
      }
    }
    Res = (NumComps == 1u) ? Comps[0] : nir_vec (&mB, Comps, NumComps);
  } else {
    Res = nir_imm_zero (&mB, NumComps, NirBits);
  }

  if (BitSize == 1u) {
    Res = nir_i2b (&mB, Res);
  }
  return Res;
}

void
AirToNirTranslator::StoreScalarOrVecToPtr (const AcPtrInfo &Ptr, nir_def *Val, uint32_t ExtraByteOff, uint32_t Align)
{
  uint32_t EffectiveAlign = std::max<uint32_t> (1u, Align);
  if (Val->bit_size == 1u) {
    Val = nir_b2i8 (&mB, Val);
  }
  uint32_t WriteMask = (1u << Val->num_components) - 1u;

  if (Ptr.Space == AcPtrSpace::Global64) {
    nir_def *Addr = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    _nir_store_global_indices Idx = {};
    Idx.write_mask                = WriteMask;
    Idx.align_mul                 = EffectiveAlign;
    _nir_build_store_global (&mB, Val, Addr, Idx);
  } else if (Ptr.Space == AcPtrSpace::Shared32) {
    nir_def *Off = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    _nir_store_shared_indices Idx = {};
    Idx.write_mask                = WriteMask;
    Idx.align_mul                 = EffectiveAlign;
    _nir_build_store_shared (&mB, Val, Off, Idx);
  } else if ((Ptr.Space == AcPtrSpace::LocalAlloca) && (Ptr.AllocaVar != nullptr)) {
    nir_def *ByteOff   = (ExtraByteOff != 0u) ? nir_iadd_imm (&mB, Ptr.OffsetDef, ExtraByteOff) : Ptr.OffsetDef;
    unsigned ElemBytes = std::max<unsigned> (1u, Val->bit_size / 8u);
    for (unsigned c = 0; c < Val->num_components; ++c) {
      nir_def         *Elem     = (Val->num_components == 1u) ? Val : nir_channel (&mB, Val, c);
      nir_def         *ElemOff  = (c == 0u) ? ByteOff : nir_iadd_imm (&mB, ByteOff, c * ElemBytes);
      nir_def         *WordIdx  = nir_ushr_imm (&mB, ElemOff, 2u);
      nir_deref_instr *ArrDeref = nir_build_deref_var (&mB, Ptr.AllocaVar);
      nir_deref_instr *ElDeref  = nir_build_deref_array (&mB, ArrDeref, WordIdx);
      if (Val->bit_size == 32u) {
        nir_store_deref (&mB, ElDeref, Elem, 0x1u);
      } else if (Val->bit_size == 64u) {
        nir_def         *Lo      = nir_unpack_64_2x32_split_x (&mB, Elem);
        nir_def         *Hi      = nir_unpack_64_2x32_split_y (&mB, Elem);
        nir_deref_instr *HiDeref = nir_build_deref_array (&mB, ArrDeref, nir_iadd_imm (&mB, WordIdx, 1u));
        nir_store_deref (&mB, ElDeref, Lo, 0x1u);
        nir_store_deref (&mB, HiDeref, Hi, 0x1u);
      } else {
        nir_def *OldWord = nir_load_deref (&mB, ElDeref);
        nir_def *Shift   = nir_ishl_imm (&mB, nir_iand_imm (&mB, ElemOff, 3u), 3u);
        uint32_t Mask    = (Val->bit_size == 16u) ? 0xFFFFu : 0xFFu;
        nir_def *Clear   = nir_iand (&mB, OldWord, nir_inot (&mB, nir_ishl (&mB, nir_imm_int (&mB, Mask), Shift)));
        nir_def *Ins     = nir_ishl (&mB, nir_u2u32 (&mB, Elem), Shift);
        nir_store_deref (&mB, ElDeref, nir_ior (&mB, Clear, Ins), 0x1u);
      }
    }
  }
}

AcNirVal
AirToNirTranslator::LoadFromPtr (const AcPtrInfo &Ptr, llvm::Type *Ty, uint32_t ExtraByteOff, uint32_t Align)
{
  if (auto *St = llvm::dyn_cast<llvm::StructType> (Ty)) {
    const llvm::StructLayout *Sl = mDl.getStructLayout (St);
    AcNirVal                  Agg;
    Agg.Fields.reserve (St->getNumElements ());
    for (unsigned i = 0; i < St->getNumElements (); ++i) {
      uint32_t FieldOff = ExtraByteOff + static_cast<uint32_t> (Sl->getElementOffset (i));
      Agg.Fields.push_back (LoadFromPtr (Ptr, St->getElementType (i), FieldOff, std::min (Align, 4u)));
    }
    return Agg;
  }
  if (auto *At = llvm::dyn_cast<llvm::ArrayType> (Ty)) {
    uint32_t ElemStride = static_cast<uint32_t> (mDl.getTypeAllocSize (At->getElementType ()));
    AcNirVal Agg;
    Agg.Fields.reserve (At->getNumElements ());
    for (unsigned i = 0; i < At->getNumElements (); ++i) {
      Agg.Fields.push_back (
        LoadFromPtr (Ptr, At->getElementType (), ExtraByteOff + i * ElemStride, std::min (Align, 4u)));
    }
    return Agg;
  }
  unsigned Comps = LlvmNumComponents (Ty);
  unsigned Bits  = LlvmScalarBitSize (Ty);
  if (Comps <= 4u) {
    return AcNirVal::FromDef (LoadScalarOrVecFromPtr (Ptr, Comps, Bits, ExtraByteOff, Align));
  }
  AcNirVal Agg;
  uint32_t ElemBytes = std::max<uint32_t> (1u, Bits / 8u);
  Agg.Fields.reserve (Comps);
  for (unsigned i = 0; i < Comps; ++i) {
    Agg.Fields.push_back (
      AcNirVal::FromDef (LoadScalarOrVecFromPtr (Ptr, 1u, Bits, ExtraByteOff + i * ElemBytes, ElemBytes)));
  }
  return Agg;
}

void
AirToNirTranslator::StoreToPtr (const AcPtrInfo &Ptr, llvm::Type *Ty, const AcNirVal &Val, uint32_t ExtraByteOff,
                                uint32_t Align)
{
  if (auto *St = llvm::dyn_cast<llvm::StructType> (Ty)) {
    const llvm::StructLayout *Sl = mDl.getStructLayout (St);
    for (unsigned i = 0; i < St->getNumElements () && i < Val.Fields.size (); ++i) {
      uint32_t FieldOff = ExtraByteOff + static_cast<uint32_t> (Sl->getElementOffset (i));
      StoreToPtr (Ptr, St->getElementType (i), Val.Fields[i], FieldOff, std::min (Align, 4u));
    }
    return;
  }
  if (auto *At = llvm::dyn_cast<llvm::ArrayType> (Ty)) {
    uint32_t ElemStride = static_cast<uint32_t> (mDl.getTypeAllocSize (At->getElementType ()));
    for (unsigned i = 0; i < At->getNumElements () && i < Val.Fields.size (); ++i) {
      StoreToPtr (Ptr, At->getElementType (), Val.Fields[i], ExtraByteOff + i * ElemStride, std::min (Align, 4u));
    }
    return;
  }
  if (Val.Def != nullptr) {
    StoreScalarOrVecToPtr (Ptr, Val.Def, ExtraByteOff, Align);
  }
}

bool
AirToNirTranslator::TranslateLoad (llvm::LoadInst &Load, std::string *OutError)
{
  (void)OutError;
  AcPtrInfo Ptr   = ResolvePtr (Load.getPointerOperand ());
  uint32_t  Align = static_cast<uint32_t> (Load.getAlign ().value ());
  mValues[&Load]  = LoadFromPtr (Ptr, Load.getType (), 0u, Align);
  return true;
}

bool
AirToNirTranslator::TranslateStore (llvm::StoreInst &Store, std::string *OutError)
{
  (void)OutError;
  AcPtrInfo Ptr   = ResolvePtr (Store.getPointerOperand ());
  uint32_t  Align = static_cast<uint32_t> (Store.getAlign ().value ());
  AcNirVal  Val   = GetVal (Store.getValueOperand ());
  StoreToPtr (Ptr, Store.getValueOperand ()->getType (), Val, 0u, Align);
  return true;
}

bool
AirToNirTranslator::TranslateGep (llvm::GetElementPtrInst &Gep, std::string *OutError)
{
  (void)OutError;
  AcPtrInfo Base = ResolvePtr (Gep.getPointerOperand ());

  bool     Is64    = (Base.Space == AcPtrSpace::Global64);
  unsigned OffBits = Is64 ? 64u : 32u;

  int64_t  ConstOff = 0;
  nir_def *DynOff   = nullptr;

  llvm::Type *CurTy = Gep.getSourceElementType ();
  for (unsigned idx = 0; idx < Gep.getNumIndices (); ++idx) {
    llvm::Value *IdxVal = Gep.getOperand (idx + 1u);
    if (idx == 0u) {
      int64_t Stride = static_cast<int64_t> (mDl.getTypeAllocSize (CurTy));
      if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (IdxVal)) {
        ConstOff += Ci->getSExtValue () * Stride;
      } else {
        nir_def *IdxDef = GetDef (IdxVal);
        if (IdxDef->bit_size != OffBits) {
          IdxDef = nir_i2iN (&mB, IdxDef, OffBits);
        }
        nir_def *Scaled = nir_imul_imm (&mB, IdxDef, static_cast<uint64_t> (Stride));
        DynOff          = (DynOff == nullptr) ? Scaled : nir_iadd (&mB, DynOff, Scaled);
      }
      continue;
    }

    if (auto *St = llvm::dyn_cast<llvm::StructType> (CurTy)) {
      unsigned FieldIdx = static_cast<unsigned> (llvm::cast<llvm::ConstantInt> (IdxVal)->getZExtValue ());
      ConstOff += static_cast<int64_t> (mDl.getStructLayout (St)->getElementOffset (FieldIdx));
      CurTy = St->getElementType (FieldIdx);
    } else if (auto *At = llvm::dyn_cast<llvm::ArrayType> (CurTy)) {
      CurTy          = At->getElementType ();
      int64_t Stride = static_cast<int64_t> (mDl.getTypeAllocSize (CurTy));
      if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (IdxVal)) {
        ConstOff += Ci->getSExtValue () * Stride;
      } else {
        nir_def *IdxDef = GetDef (IdxVal);
        if (IdxDef->bit_size != OffBits) {
          IdxDef = nir_i2iN (&mB, IdxDef, OffBits);
        }
        nir_def *Scaled = nir_imul_imm (&mB, IdxDef, static_cast<uint64_t> (Stride));
        DynOff          = (DynOff == nullptr) ? Scaled : nir_iadd (&mB, DynOff, Scaled);
      }
    } else if (auto *Vt = llvm::dyn_cast<llvm::FixedVectorType> (CurTy)) {
      CurTy          = Vt->getElementType ();
      int64_t Stride = static_cast<int64_t> (mDl.getTypeStoreSize (CurTy));
      if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (IdxVal)) {
        ConstOff += Ci->getSExtValue () * Stride;
      } else {
        nir_def *IdxDef = GetDef (IdxVal);
        if (IdxDef->bit_size != OffBits) {
          IdxDef = nir_i2iN (&mB, IdxDef, OffBits);
        }
        nir_def *Scaled = nir_imul_imm (&mB, IdxDef, static_cast<uint64_t> (Stride));
        DynOff          = (DynOff == nullptr) ? Scaled : nir_iadd (&mB, DynOff, Scaled);
      }
    }
  }

  nir_def *NewOff = Base.OffsetDef;
  if (NewOff == nullptr) {
    NewOff = nir_imm_zero (&mB, 1u, OffBits);
  }
  if (ConstOff != 0) {
    NewOff = nir_iadd_imm (&mB, NewOff, static_cast<uint64_t> (ConstOff));
  }
  if (DynOff != nullptr) {
    NewOff = nir_iadd (&mB, NewOff, DynOff);
  }

  AcPtrInfo Out = Base;
  Out.OffsetDef = NewOff;
  mPtrs[&Gep]   = Out;
  mValues[&Gep] = AcNirVal::FromDef (NewOff);
  return true;
}

// Accurate minimax polynomial approximations for inverse trig (matches GLSL/SPIR-V precision).
nir_def *
AirToNirTranslator::EmitAtanApprox (nir_def *X)
{
  unsigned Bits  = X->bit_size;
  nir_def *AbsX  = nir_fabs (&mB, X);
  nir_def *GtOne = nir_flt (&mB, nir_imm_floatN_t (&mB, 1.0, Bits), AbsX);
  nir_def *T     = nir_bcsel (&mB, GtOne, nir_frcp (&mB, AbsX), AbsX);
  nir_def *T2    = nir_fmul (&mB, T, T);
  // P(t^2) = c4*t^8 + c3*t^6 + c2*t^4 + c1*t^2 + c0 (Horner)
  nir_def *P = nir_imm_floatN_t (&mB, 0.0208351, Bits);
  P          = nir_fadd (&mB, nir_fmul (&mB, P, T2), nir_imm_floatN_t (&mB, -0.0851330, Bits));
  P          = nir_fadd (&mB, nir_fmul (&mB, P, T2), nir_imm_floatN_t (&mB, 0.1801410, Bits));
  P          = nir_fadd (&mB, nir_fmul (&mB, P, T2), nir_imm_floatN_t (&mB, -0.3302995, Bits));
  P          = nir_fadd (&mB, nir_fmul (&mB, P, T2), nir_imm_floatN_t (&mB, 0.9998660, Bits));
  nir_def *R = nir_fmul (&mB, P, T);
  R          = nir_bcsel (&mB, GtOne, nir_fsub (&mB, nir_imm_floatN_t (&mB, kPi * 0.5, Bits), R), R);
  return nir_bcsel (&mB, nir_flt (&mB, X, nir_imm_floatN_t (&mB, 0.0, Bits)), nir_fneg (&mB, R), R);
}

nir_def *
AirToNirTranslator::EmitAtan2Approx (nir_def *Y, nir_def *X)
{
  unsigned Bits   = X->bit_size;
  nir_def *Zero   = nir_imm_floatN_t (&mB, 0.0, Bits);
  nir_def *PiVal  = nir_imm_floatN_t (&mB, kPi, Bits);
  nir_def *HalfPi = nir_imm_floatN_t (&mB, kPi * 0.5, Bits);
  nir_def *XIsZ   = nir_feq (&mB, X, Zero);
  nir_def *SafeX  = nir_bcsel (&mB, XIsZ, nir_imm_floatN_t (&mB, 1.0, Bits), X);
  nir_def *Base   = EmitAtanApprox (nir_fdiv (&mB, Y, SafeX));
  nir_def *YNeg   = nir_flt (&mB, Y, Zero);
  nir_def *XNeg   = nir_flt (&mB, X, Zero);
  nir_def *Adj =
    nir_bcsel (&mB, XNeg, nir_bcsel (&mB, YNeg, nir_fsub (&mB, Base, PiVal), nir_fadd (&mB, Base, PiVal)), Base);
  nir_def *Axis = nir_bcsel (&mB, nir_feq (&mB, Y, Zero), Zero, nir_bcsel (&mB, YNeg, nir_fneg (&mB, HalfPi), HalfPi));
  return nir_bcsel (&mB, XIsZ, Axis, Adj);
}

nir_def *
AirToNirTranslator::EmitAcosApprox (nir_def *X)
{
  unsigned Bits = X->bit_size;
  nir_def *AbsX = nir_fmin (&mB, nir_fabs (&mB, X), nir_imm_floatN_t (&mB, 1.0, Bits));
  nir_def *Neg  = nir_flt (&mB, X, nir_imm_floatN_t (&mB, 0.0, Bits));
  // Abramowitz & Stegun 4.4.45 polynomial: sqrt(1 - |x|) * (a0 + a1*|x| + a2*|x|^2 + a3*|x|^3)
  nir_def *P = nir_imm_floatN_t (&mB, -0.0187293, Bits);
  P          = nir_fadd (&mB, nir_fmul (&mB, P, AbsX), nir_imm_floatN_t (&mB, 0.0742610, Bits));
  P          = nir_fadd (&mB, nir_fmul (&mB, P, AbsX), nir_imm_floatN_t (&mB, -0.2121144, Bits));
  P          = nir_fadd (&mB, nir_fmul (&mB, P, AbsX), nir_imm_floatN_t (&mB, 1.5707288, Bits));
  nir_def *R = nir_fmul (&mB, P, nir_fsqrt (&mB, nir_fsub (&mB, nir_imm_floatN_t (&mB, 1.0, Bits), AbsX)));
  return nir_bcsel (&mB, Neg, nir_fsub (&mB, nir_imm_floatN_t (&mB, kPi, Bits), R), R);
}

nir_def *
AirToNirTranslator::EmitAsinApprox (nir_def *X)
{
  unsigned Bits = X->bit_size;
  return nir_fsub (&mB, nir_imm_floatN_t (&mB, kPi * 0.5, Bits), EmitAcosApprox (X));
}

bool
AirToNirTranslator::TranslateAirConvert (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  // Pattern: air.convert.<dstKind>.<dstType>.<srcKind>.<srcType>
  // e.g. air.convert.f.f32.s.i32, air.convert.f.v4f16.f.v4f32, air.convert.s.i32.f.f32
  llvm::SmallVector<llvm::StringRef, 8> Parts;
  Name.split (Parts, '.');
  if (Parts.size () < 6u) {
    SetErr (OutError, "Malformed air.convert intrinsic: " + Name.str ());
    return false;
  }

  auto ParseKind = [] (llvm::StringRef K) -> nir_alu_type {
    if (K == "f") {
      return nir_type_float;
    }
    if (K == "s") {
      return nir_type_int;
    }
    return nir_type_uint;
  };

  nir_def     *Src     = GetDef (Call.getArgOperand (0));
  nir_alu_type DstBase = ParseKind (Parts[2]);
  nir_alu_type SrcBase = ParseKind (Parts[4]);
  unsigned     DstBits = LlvmScalarBitSize (Call.getType ());
  unsigned     SrcBits = Src->bit_size;

  // Handle boolean (i1) sources/destinations explicitly.
  if (SrcBits == 1u) {
    if (DstBase == nir_type_float) {
      nir_def *Res   = nir_b2fN (&mB, Src, DstBits);
      mValues[&Call] = AcNirVal::FromDef (Res);
      return true;
    }
    nir_def *Res   = nir_b2iN (&mB, Src, DstBits);
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }
  if (DstBits == 1u) {
    nir_def *Res =
      (SrcBase == nir_type_float) ? nir_fneu (&mB, Src, nir_imm_floatN_t (&mB, 0.0, SrcBits)) : nir_i2b (&mB, Src);
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }

  if ((SrcBase == DstBase) && (SrcBits == DstBits)) {
    mValues[&Call] = AcNirVal::FromDef (Src);
    return true;
  }

  nir_alu_type SrcType = static_cast<nir_alu_type> (SrcBase | SrcBits);
  nir_alu_type DstType = static_cast<nir_alu_type> (DstBase | DstBits);
  nir_op       Op      = nir_type_conversion_op (SrcType, DstType, nir_rounding_mode_undef);
  nir_def     *Res     = nir_build_alu1 (&mB, Op, Src);
  mValues[&Call]       = AcNirVal::FromDef (Res);
  return true;
}

bool
AirToNirTranslator::TranslateTextureSample (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  // Signatures:
  // air.sample_texture_2d.*(tex, samp, <2 x float> coord, i1 offset_en, <2 x i32> offset, i1 is_explicit_lod, float lod_or_bias, float min_lod, i32 ...)
  // air.sample_texture_1d.*(tex, samp, float coord, i1 offset_en, i32 offset, i1 is_explicit_lod, float lod_or_bias, float min_lod, i32 ...)
  // air.sample_texture_1d_array.*(tex, samp, float coord, i32 layer, i1 offset_en, i32 offset, i1 is_explicit_lod, float lod_or_bias, ...)
  // air.sample_texture_2d_array.*(tex, samp, <2 x float> coord, i32 layer, ...)
  // air.sample_texture_3d.*(tex, samp, <3 x float> coord, ...)
  // air.sample_texture_cube.*(tex, samp, <3 x float> coord, i1 is_explicit_lod, float lod_or_bias, ...)
  if (Call.arg_size () < 3u) {
    SetErr (OutError, "Too few operands for texture sample: " + Name.str ());
    return false;
  }

  AcPtrInfo TexPtr  = ResolvePtr (Call.getArgOperand (0));
  AcPtrInfo SampPtr = ResolvePtr (Call.getArgOperand (1));

  glsl_sampler_dim Dim      = GLSL_SAMPLER_DIM_2D;
  bool             IsArray  = false;
  unsigned         CoordArg = 2u;
  unsigned         LayerArg = 0u;
  unsigned         NextArg  = 3u;

  if (Name.contains ("texture_1d_array")) {
    Dim      = GLSL_SAMPLER_DIM_1D;
    IsArray  = true;
    LayerArg = 3u;
    NextArg  = 4u;
  } else if (Name.contains ("texture_1d")) {
    Dim = GLSL_SAMPLER_DIM_1D;
  } else if (Name.contains ("texture_2d_array")) {
    Dim      = GLSL_SAMPLER_DIM_2D;
    IsArray  = true;
    LayerArg = 3u;
    NextArg  = 4u;
  } else if (Name.contains ("texture_3d")) {
    Dim = GLSL_SAMPLER_DIM_3D;
  } else if (Name.contains ("texture_cube_array")) {
    Dim      = GLSL_SAMPLER_DIM_CUBE;
    IsArray  = true;
    LayerArg = 3u;
    NextArg  = 4u;
  } else if (Name.contains ("texture_cube")) {
    Dim = GLSL_SAMPLER_DIM_CUBE;
  }

  nir_def *Coord = GetDef (Call.getArgOperand (CoordArg));
  if (IsArray) {
    nir_def *Layer = nir_i2f32 (&mB, GetDef (Call.getArgOperand (LayerArg)));
    if (Coord->num_components == 1u) {
      Coord = nir_vec2 (&mB, Coord, Layer);
    } else if (Coord->num_components == 2u) {
      Coord = nir_vec3 (&mB, nir_channel (&mB, Coord, 0u), nir_channel (&mB, Coord, 1u), Layer);
    } else if (Coord->num_components == 3u) {
      Coord =
        nir_vec4 (&mB, nir_channel (&mB, Coord, 0u), nir_channel (&mB, Coord, 1u), nir_channel (&mB, Coord, 2u), Layer);
    }
  }

  // Apple AIR encodes either explicit gradients (air.sample_texture_*_grad with consecutive ddx/ddy
  // matching Coord's spatial float type) or LOD control as an i1 is_explicit_lod flag immediately
  // before the first scalar float argument (level(lod) when true, bias(b) when false and non-zero).
  // Vertex and compute shaders have no implicit derivatives -> force explicit LOD 0.
  nir_texop TexOp         = (mAirMod.GetBindings ().Stage == AcShaderStage::Fragment) ? nir_texop_tex : nir_texop_txl;
  nir_def  *LodVal        = nullptr;
  nir_def  *DdxDef        = nullptr;
  nir_def  *DdyDef        = nullptr;
  unsigned  LodValArgIdx  = Call.arg_size ();
  unsigned  LodFlagArgIdx = Call.arg_size ();
  unsigned  GradArgStart  = Call.arg_size ();

  if (Name.contains ("grad")) {
    llvm::Type *CoordTy = Call.getArgOperand (CoordArg)->getType ();
    for (unsigned i = NextArg; i + 1u < Call.arg_size (); ++i) {
      if ((Call.getArgOperand (i)->getType () == CoordTy) && (Call.getArgOperand (i + 1u)->getType () == CoordTy)) {
        GradArgStart = i;
        DdxDef       = GetDef (Call.getArgOperand (i));
        DdyDef       = GetDef (Call.getArgOperand (i + 1u));
        if (DdxDef->bit_size != 32u) {
          DdxDef = nir_f2f32 (&mB, DdxDef);
        }
        if (DdyDef->bit_size != 32u) {
          DdyDef = nir_f2f32 (&mB, DdyDef);
        }
        TexOp = nir_texop_txd;
        break;
      }
    }
  }

  if (TexOp != nir_texop_txd) {
    for (unsigned i = NextArg; i < Call.arg_size (); ++i) {
      if (Call.getArgOperand (i)->getType ()->isFloatingPointTy ()) {
        LodValArgIdx = i;
        break;
      }
    }
    if ((LodValArgIdx < Call.arg_size ()) && (LodValArgIdx > NextArg)) {
      llvm::Value *FlagVal = Call.getArgOperand (LodValArgIdx - 1u);
      if (FlagVal->getType ()->isIntegerTy (1u)) {
        LodFlagArgIdx      = LodValArgIdx - 1u;
        bool IsExplicitLod = true;
        if (auto *FlagCi = llvm::dyn_cast<llvm::ConstantInt> (FlagVal)) {
          IsExplicitLod = !FlagCi->isZero ();
        }
        llvm::Value *RawLod  = Call.getArgOperand (LodValArgIdx);
        bool         IsZeroF = false;
        if (auto *Cfp = llvm::dyn_cast<llvm::ConstantFP> (RawLod)) {
          IsZeroF = Cfp->isZero ();
        } else if (auto *C = llvm::dyn_cast<llvm::Constant> (RawLod)) {
          IsZeroF = C->isNullValue ();
        }

        if (IsExplicitLod) {
          nir_def *Def = GetDef (RawLod);
          if (Def->bit_size != 32u) {
            Def = nir_f2f32 (&mB, Def);
          }
          TexOp  = nir_texop_txl;
          LodVal = Def;
        } else if (!IsZeroF && (mAirMod.GetBindings ().Stage == AcShaderStage::Fragment)) {
          nir_def *Def = GetDef (RawLod);
          if (Def->bit_size != 32u) {
            Def = nir_f2f32 (&mB, Def);
          }
          TexOp  = nir_texop_txb;
          LodVal = Def;
        }
      }
    }
    if ((TexOp == nir_texop_txl) && (LodVal == nullptr)) {
      LodVal = nir_imm_float (&mB, 0.0f);
    }
  }

  // Optional constant texel offset when offset_enable is constant true (1D/2D/3D only, non-zero).
  nir_def *OffsetDef = nullptr;
  if (Dim != GLSL_SAMPLER_DIM_CUBE) {
    unsigned OffSearchStart = (GradArgStart == NextArg) ? (NextArg + 2u) : NextArg;
    unsigned OffSearchEnd   = std::min (LodFlagArgIdx, (GradArgStart > NextArg) ? GradArgStart : Call.arg_size ());
    if (OffSearchStart + 1u < OffSearchEnd) {
      llvm::Value *OffVal = Call.getArgOperand (OffSearchStart + 1u);
      if (OffVal->getType ()->isIntOrIntVectorTy ()) {
        if (auto *OffEn = llvm::dyn_cast<llvm::ConstantInt> (Call.getArgOperand (OffSearchStart))) {
          auto *OffConst = llvm::dyn_cast<llvm::Constant> (OffVal);
          if (!OffEn->isZero () && ((OffConst == nullptr) || !OffConst->isNullValue ())) {
            OffsetDef = GetDef (OffVal);
          }
        }
      }
    }
  }

  unsigned NumSrcs =
    1u + ((LodVal != nullptr) ? 1u : 0u) + ((DdxDef != nullptr) ? 2u : 0u) + ((OffsetDef != nullptr) ? 1u : 0u);
  nir_tex_instr *Tex    = nir_tex_instr_create (mSh, NumSrcs);
  Tex->op               = TexOp;
  Tex->sampler_dim      = Dim;
  Tex->is_array         = IsArray;
  Tex->coord_components = Coord->num_components;
  Tex->texture_index    = TexPtr.Slot;
  Tex->sampler_index    = SampPtr.Slot;

  // Determine destination component type/bit size from LLVM return type ({ <4 x T>, i8 } or <4 x T>).
  llvm::Type *ColorTy = Call.getType ();
  if (auto *RetSt = llvm::dyn_cast<llvm::StructType> (ColorTy)) {
    ColorTy = RetSt->getElementType (0);
  }
  unsigned DstBits = LlvmScalarBitSize (ColorTy);
  if (Name.contains (".v4i") || Name.contains (".v4s")) {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_int | DstBits);
  } else if (Name.contains (".v4u")) {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_uint | DstBits);
  } else {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_float | DstBits);
  }

  unsigned S    = 0u;
  Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_coord, Coord);
  if (LodVal != nullptr) {
    nir_tex_src_type Kind = (TexOp == nir_texop_txb) ? nir_tex_src_bias : nir_tex_src_lod;
    Tex->src[S++]         = nir_tex_src_for_ssa (Kind, LodVal);
  }
  if ((DdxDef != nullptr) && (DdyDef != nullptr)) {
    Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_ddx, DdxDef);
    Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_ddy, DdyDef);
  }
  if (OffsetDef != nullptr) {
    Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_offset, OffsetDef);
  }

  nir_def_init (&Tex->instr, &Tex->def, 4u, DstBits);
  nir_builder_instr_insert (&mB, &Tex->instr);

  nir_def *ColorDef = ResizeVec (&Tex->def, LlvmNumComponents (ColorTy));
  if (auto *RetSt = llvm::dyn_cast<llvm::StructType> (Call.getType ())) {
    AcNirVal Agg;
    Agg.Fields.push_back (AcNirVal::FromDef (ColorDef));
    for (unsigned i = 1u; i < RetSt->getNumElements (); ++i) {
      Agg.Fields.push_back (
        AcNirVal::FromDef (nir_imm_intN_t (&mB, 1u, LlvmScalarBitSize (RetSt->getElementType (i)))));
    }
    mValues[&Call] = std::move (Agg);
  } else {
    mValues[&Call] = AcNirVal::FromDef (ColorDef);
  }
  return true;
}

bool
AirToNirTranslator::TranslateTextureGather (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  // Signatures:
  // air.gather_texture_2d.*(tex, samp, <2 x float> uv, i1 off_en, <2 x i32> off, i32 comp, i32 mode)
  // air.gather_texture_2d_array.*(tex, samp, <2 x float> uv, i32 layer, i1 off_en, <2 x i32> off, i32 comp, i32 mode)
  // air.gather_texture_cube.*(tex, samp, <3 x float> uv, i32 comp, i32 mode)
  if (Call.arg_size () < 3u) {
    SetErr (OutError, "Too few operands for texture gather: " + Name.str ());
    return false;
  }

  AcPtrInfo        TexPtr   = ResolvePtr (Call.getArgOperand (0));
  AcPtrInfo        SampPtr  = ResolvePtr (Call.getArgOperand (1));
  glsl_sampler_dim Dim      = GLSL_SAMPLER_DIM_2D;
  bool             IsArray  = false;
  unsigned         CoordArg = 2u;
  unsigned         LayerArg = 0u;
  unsigned         NextArg  = 3u;
  bool             HasOff   = true;

  if (Name.contains ("texture_2d_array")) {
    Dim      = GLSL_SAMPLER_DIM_2D;
    IsArray  = true;
    LayerArg = 3u;
    NextArg  = 4u;
  } else if (Name.contains ("texture_cube_array")) {
    Dim      = GLSL_SAMPLER_DIM_CUBE;
    IsArray  = true;
    LayerArg = 3u;
    NextArg  = 4u;
    HasOff   = false;
  } else if (Name.contains ("texture_cube")) {
    Dim    = GLSL_SAMPLER_DIM_CUBE;
    HasOff = false;
  }

  nir_def *Coord = GetDef (Call.getArgOperand (CoordArg));
  if (IsArray) {
    nir_def *Layer = nir_i2f32 (&mB, GetDef (Call.getArgOperand (LayerArg)));
    if (Coord->num_components == 2u) {
      Coord = nir_vec3 (&mB, nir_channel (&mB, Coord, 0u), nir_channel (&mB, Coord, 1u), Layer);
    } else if (Coord->num_components == 3u) {
      Coord =
        nir_vec4 (&mB, nir_channel (&mB, Coord, 0u), nir_channel (&mB, Coord, 1u), nir_channel (&mB, Coord, 2u), Layer);
    }
  }

  nir_def *OffsetDef = nullptr;
  unsigned CompArg   = NextArg;
  if (HasOff) {
    if (NextArg + 1u < Call.arg_size ()) {
      if (auto *OffEn = llvm::dyn_cast<llvm::ConstantInt> (Call.getArgOperand (NextArg))) {
        if (!OffEn->isZero ()) {
          OffsetDef = GetDef (Call.getArgOperand (NextArg + 1u));
        }
      }
    }
    CompArg = NextArg + 2u;
  }

  unsigned Component = 0u;
  if (CompArg < Call.arg_size ()) {
    if (auto *CompCi = llvm::dyn_cast<llvm::ConstantInt> (Call.getArgOperand (CompArg))) {
      Component = static_cast<unsigned> (CompCi->getZExtValue () & 3u);
    }
  }

  unsigned       NumSrcs = 1u + ((OffsetDef != nullptr) ? 1u : 0u);
  nir_tex_instr *Tex     = nir_tex_instr_create (mSh, NumSrcs);
  Tex->op                = nir_texop_tg4;
  Tex->sampler_dim       = Dim;
  Tex->is_array          = IsArray;
  Tex->coord_components  = Coord->num_components;
  Tex->component         = Component;
  Tex->texture_index     = TexPtr.Slot;
  Tex->sampler_index     = SampPtr.Slot;

  llvm::Type *ColorTy = Call.getType ();
  if (auto *RetSt = llvm::dyn_cast<llvm::StructType> (ColorTy)) {
    ColorTy = RetSt->getElementType (0);
  }
  unsigned DstBits = LlvmScalarBitSize (ColorTy);
  if (Name.contains (".v4i") || Name.contains (".v4s")) {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_int | DstBits);
  } else if (Name.contains (".v4u")) {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_uint | DstBits);
  } else {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_float | DstBits);
  }

  unsigned S    = 0u;
  Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_coord, Coord);
  if (OffsetDef != nullptr) {
    Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_offset, OffsetDef);
  }

  nir_def_init (&Tex->instr, &Tex->def, 4u, DstBits);
  nir_builder_instr_insert (&mB, &Tex->instr);

  nir_def *ColorDef = ResizeVec (&Tex->def, LlvmNumComponents (ColorTy));
  if (auto *RetSt = llvm::dyn_cast<llvm::StructType> (Call.getType ())) {
    AcNirVal Agg;
    Agg.Fields.push_back (AcNirVal::FromDef (ColorDef));
    for (unsigned i = 1u; i < RetSt->getNumElements (); ++i) {
      Agg.Fields.push_back (
        AcNirVal::FromDef (nir_imm_intN_t (&mB, 1u, LlvmScalarBitSize (RetSt->getElementType (i)))));
    }
    mValues[&Call] = std::move (Agg);
  } else {
    mValues[&Call] = AcNirVal::FromDef (ColorDef);
  }
  return true;
}

bool
AirToNirTranslator::TranslateTextureRead (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  if (Call.arg_size () < 2u) {
    SetErr (OutError, "Too few operands for texture read: " + Name.str ());
    return false;
  }
  AcPtrInfo TexPtr = ResolvePtr (Call.getArgOperand (0));

  // AIR 2.9 inserts a read_sampler pointer at arg 1:
  //   air.read_texture_2d.*(tex, read_samp, <2 x i32> coord, <2 x i32> offset, i32 lod, i32 lod_mode)
  // Older AIR omits read_sampler:
  //   air.read_texture_2d.*(tex, <2 x i32> coord, i32 lod)
  bool     HasReadSamp = (Call.arg_size () >= 3u) && Call.getArgOperand (1)->getType ()->isPointerTy ();
  unsigned CoordIdx    = HasReadSamp ? 2u : 1u;

  glsl_sampler_dim Dim     = GLSL_SAMPLER_DIM_2D;
  bool             IsArray = false;
  bool             IsMs    = false;
  if (Name.contains ("texture_1d_array")) {
    Dim     = GLSL_SAMPLER_DIM_1D;
    IsArray = true;
  } else if (Name.contains ("texture_1d_buffer") || Name.contains ("texture_buffer")) {
    Dim = GLSL_SAMPLER_DIM_BUF;
  } else if (Name.contains ("texture_1d")) {
    Dim = GLSL_SAMPLER_DIM_1D;
  } else if (Name.contains ("texture_2d_ms_array")) {
    Dim     = GLSL_SAMPLER_DIM_MS;
    IsArray = true;
    IsMs    = true;
  } else if (Name.contains ("texture_2d_ms")) {
    Dim  = GLSL_SAMPLER_DIM_MS;
    IsMs = true;
  } else if (Name.contains ("texture_2d_array")) {
    Dim     = GLSL_SAMPLER_DIM_2D;
    IsArray = true;
  } else if (Name.contains ("texture_3d")) {
    Dim = GLSL_SAMPLER_DIM_3D;
  }

  nir_def *Coord = GetDef (Call.getArgOperand (CoordIdx));
  if (Coord->bit_size != 32u) {
    Coord = nir_u2u32 (&mB, Coord);
  }

  unsigned NextIdx = CoordIdx + 1u;
  if (IsArray && (NextIdx < Call.arg_size ())) {
    nir_def *Layer = GetDef (Call.getArgOperand (NextIdx++));
    if (Layer->bit_size != 32u) {
      Layer = nir_u2u32 (&mB, Layer);
    }
    if (Coord->num_components == 1u) {
      Coord = nir_vec2 (&mB, Coord, Layer);
    } else if (Coord->num_components == 2u) {
      Coord = nir_vec3 (&mB, nir_channel (&mB, Coord, 0u), nir_channel (&mB, Coord, 1u), Layer);
    }
  }

  nir_def *MsIndex = nullptr;
  if (IsMs && (NextIdx < Call.arg_size ())) {
    MsIndex = GetDef (Call.getArgOperand (NextIdx++));
    if (MsIndex->bit_size != 32u) {
      MsIndex = nir_u2u32 (&mB, MsIndex);
    }
  }

  // Apply optional texel offset present in AIR 2.9 read_sampler form to spatial coordinates.
  if (HasReadSamp && (NextIdx < Call.arg_size ()) && !IsMs) {
    llvm::Value *OffVal   = Call.getArgOperand (NextIdx++);
    bool         IsZeroCi = false;
    if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (OffVal)) {
      IsZeroCi = Ci->isZero ();
    }
    if (!llvm::isa<llvm::ConstantAggregateZero> (OffVal) && !IsZeroCi &&
        OffVal->getType ()->getScalarType ()->isIntegerTy ()) {
      nir_def *Off = GetDef (OffVal);
      if (Off->bit_size != 32u) {
        Off = nir_i2i32 (&mB, Off);
      }
      if (!IsArray && (Off->num_components == Coord->num_components)) {
        Coord = nir_iadd (&mB, Coord, Off);
      } else if (IsArray && (Off->num_components + 1u == Coord->num_components)) {
        nir_def *Parts[4] = {};
        for (unsigned c = 0; c < Off->num_components; ++c) {
          Parts[c] = nir_iadd (&mB, nir_channel (&mB, Coord, c), nir_channel (&mB, Off, c));
        }
        Parts[Off->num_components] = nir_channel (&mB, Coord, Off->num_components);
        Coord                      = nir_vec (&mB, Parts, Coord->num_components);
      }
    }
  }

  nir_def *Lod = nullptr;
  if (!IsMs && (Dim != GLSL_SAMPLER_DIM_BUF)) {
    if ((NextIdx < Call.arg_size ()) && Call.getArgOperand (NextIdx)->getType ()->isIntegerTy ()) {
      Lod = GetDef (Call.getArgOperand (NextIdx));
      if (Lod->bit_size != 32u) {
        Lod = nir_u2u32 (&mB, Lod);
      }
    } else {
      Lod = nir_imm_int (&mB, 0);
    }
  }

  unsigned       NumSrcs = 1u + ((Lod != nullptr) ? 1u : 0u) + ((MsIndex != nullptr) ? 1u : 0u);
  nir_tex_instr *Tex     = nir_tex_instr_create (mSh, NumSrcs);
  Tex->op                = IsMs ? nir_texop_txf_ms : nir_texop_txf;
  Tex->sampler_dim       = Dim;
  Tex->is_array          = IsArray;
  Tex->coord_components  = Coord->num_components;
  Tex->texture_index     = TexPtr.Slot;
  Tex->sampler_index     = 0u;

  llvm::Type *ColorTy = Call.getType ();
  if (auto *RetSt = llvm::dyn_cast<llvm::StructType> (ColorTy)) {
    ColorTy = RetSt->getElementType (0);
  }
  unsigned DstBits = LlvmScalarBitSize (ColorTy);
  if (Name.contains (".v4i") || Name.contains (".v4s") || Name.contains (".s.")) {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_int | DstBits);
  } else if (Name.contains (".v4u") || Name.contains (".u.")) {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_uint | DstBits);
  } else {
    Tex->dest_type = static_cast<nir_alu_type> (nir_type_float | DstBits);
  }

  unsigned S    = 0u;
  Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_coord, Coord);
  if (MsIndex != nullptr) {
    Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_ms_index, MsIndex);
  }
  if (Lod != nullptr) {
    Tex->src[S++] = nir_tex_src_for_ssa (nir_tex_src_lod, Lod);
  }

  nir_def_init (&Tex->instr, &Tex->def, 4u, DstBits);
  nir_builder_instr_insert (&mB, &Tex->instr);

  nir_def *ColorDef = ResizeVec (&Tex->def, LlvmNumComponents (ColorTy));
  if (auto *RetSt = llvm::dyn_cast<llvm::StructType> (Call.getType ())) {
    AcNirVal Agg;
    Agg.Fields.push_back (AcNirVal::FromDef (ColorDef));
    for (unsigned i = 1u; i < RetSt->getNumElements (); ++i) {
      Agg.Fields.push_back (
        AcNirVal::FromDef (nir_imm_intN_t (&mB, 1u, LlvmScalarBitSize (RetSt->getElementType (i)))));
    }
    mValues[&Call] = std::move (Agg);
  } else {
    mValues[&Call] = AcNirVal::FromDef (ColorDef);
  }
  return true;
}

bool
AirToNirTranslator::TranslateTextureWrite (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  // Signatures:
  // air.write_texture_1d.*(tex, i32 coord, <4 x T> color, i32 lod)
  // air.write_texture_1d_array.*(tex, i32 coord, i32 layer, <4 x T> color, i32 lod)
  // air.write_texture_2d.*(tex, <2 x i32> coord, <4 x T> color, i32 lod)
  // air.write_texture_2d_array.*(tex, <2 x i32> coord, i32 layer, <4 x T> color, i32 lod)
  // air.write_texture_3d.*(tex, <3 x i32> coord, <4 x T> color, i32 lod)
  if (Call.arg_size () < 3u) {
    SetErr (OutError, "Too few operands for texture write: " + Name.str ());
    return false;
  }
  AcPtrInfo        TexPtr  = ResolvePtr (Call.getArgOperand (0));
  glsl_sampler_dim Dim     = GLSL_SAMPLER_DIM_2D;
  bool             IsArray = false;
  if (Name.contains ("texture_1d_array")) {
    Dim     = GLSL_SAMPLER_DIM_1D;
    IsArray = true;
  } else if (Name.contains ("texture_1d")) {
    Dim = GLSL_SAMPLER_DIM_1D;
  } else if (Name.contains ("texture_2d_array")) {
    Dim     = GLSL_SAMPLER_DIM_2D;
    IsArray = true;
  } else if (Name.contains ("texture_3d")) {
    Dim = GLSL_SAMPLER_DIM_3D;
  }

  nir_def *Coord = GetDef (Call.getArgOperand (1));
  if (Coord->bit_size != 32u) {
    Coord = nir_u2u32 (&mB, Coord);
  }
  unsigned ColorArg = 2u;
  if (IsArray && (Call.arg_size () >= 4u)) {
    nir_def *Layer = GetDef (Call.getArgOperand (2));
    if (Layer->bit_size != 32u) {
      Layer = nir_u2u32 (&mB, Layer);
    }
    if (Coord->num_components == 1u) {
      Coord = nir_vec2 (&mB, Coord, Layer);
    } else if (Coord->num_components == 2u) {
      Coord = nir_vec3 (&mB, nir_channel (&mB, Coord, 0u), nir_channel (&mB, Coord, 1u), Layer);
    }
    ColorArg = 3u;
  }
  nir_def *Coord4 = ResizeVec (Coord, 4u);
  nir_def *Color  = ResizeVec (GetDef (Call.getArgOperand (ColorArg)), 4u);

  nir_alu_type SrcType = nir_type_float32;
  pipe_format  Fmt     = PIPE_FORMAT_R8G8B8A8_UNORM;
  if (Name.contains (".v4i") || Name.contains (".v4s") || Name.contains (".s.")) {
    SrcType = nir_type_int32;
    Fmt     = PIPE_FORMAT_R32G32B32A32_SINT;
    if (Color->bit_size != 32u) {
      Color = nir_i2i32 (&mB, Color);
    }
  } else if (Name.contains (".v4u") || Name.contains (".u.")) {
    SrcType = nir_type_uint32;
    Fmt     = PIPE_FORMAT_R32G32B32A32_UINT;
    if (Color->bit_size != 32u) {
      Color = nir_u2u32 (&mB, Color);
    }
  } else {
    if (Color->bit_size == 16u) {
      Color = nir_f2f32 (&mB, Color);
    }
  }

  _nir_image_store_indices Idx = {};
  Idx.image_dim                = Dim;
  Idx.image_array              = IsArray;
  Idx.format                   = Fmt;
  Idx.src_type                 = SrcType;
  _nir_build_image_store (&mB, nir_imm_int (&mB, TexPtr.Slot), Coord4, nir_imm_int (&mB, 0), Color,
                          nir_imm_int (&mB, 0), Idx);
  return true;
}

bool
AirToNirTranslator::TranslateTextureSize (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  if (Call.arg_size () < 1u) {
    SetErr (OutError, "Too few operands for texture size: " + Name.str ());
    return false;
  }
  AcPtrInfo        TexPtr  = ResolvePtr (Call.getArgOperand (0));
  glsl_sampler_dim Dim     = GLSL_SAMPLER_DIM_2D;
  bool             IsArray = false;
  if (Name.contains ("texture_1d_array")) {
    Dim     = GLSL_SAMPLER_DIM_1D;
    IsArray = true;
  } else if (Name.contains ("texture_1d_buffer") || Name.contains ("texture_buffer")) {
    Dim = GLSL_SAMPLER_DIM_BUF;
  } else if (Name.contains ("texture_1d")) {
    Dim = GLSL_SAMPLER_DIM_1D;
  } else if (Name.contains ("texture_2d_ms_array")) {
    Dim     = GLSL_SAMPLER_DIM_MS;
    IsArray = true;
  } else if (Name.contains ("texture_2d_ms")) {
    Dim = GLSL_SAMPLER_DIM_MS;
  } else if (Name.contains ("texture_2d_array")) {
    Dim     = GLSL_SAMPLER_DIM_2D;
    IsArray = true;
  } else if (Name.contains ("texture_3d")) {
    Dim = GLSL_SAMPLER_DIM_3D;
  } else if (Name.contains ("texture_cube_array")) {
    Dim     = GLSL_SAMPLER_DIM_CUBE;
    IsArray = true;
  } else if (Name.contains ("texture_cube")) {
    Dim = GLSL_SAMPLER_DIM_CUBE;
  }

  if (Name.starts_with ("air.get_num_mip_levels_")) {
    nir_tex_instr *Tex = nir_tex_instr_create (mSh, 0u);
    Tex->op            = nir_texop_query_levels;
    Tex->sampler_dim   = Dim;
    Tex->is_array      = IsArray;
    Tex->texture_index = TexPtr.Slot;
    Tex->dest_type     = nir_type_uint32;
    nir_def_init (&Tex->instr, &Tex->def, 1u, 32u);
    nir_builder_instr_insert (&mB, &Tex->instr);
    nir_def *Res  = &Tex->def;
    unsigned Bits = LlvmScalarBitSize (Call.getType ());
    if (Bits != 32u) {
      Res = nir_u2uN (&mB, Res, Bits);
    }
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }

  unsigned NumComps = 2u;
  if ((Dim == GLSL_SAMPLER_DIM_1D) || (Dim == GLSL_SAMPLER_DIM_BUF)) {
    NumComps = IsArray ? 2u : 1u;
  } else if (Dim == GLSL_SAMPLER_DIM_3D) {
    NumComps = 3u;
  } else if (IsArray) {
    NumComps = 3u;
  }

  bool     HasLod = (Dim != GLSL_SAMPLER_DIM_BUF) && (Dim != GLSL_SAMPLER_DIM_MS);
  nir_def *Lod    = nullptr;
  if (HasLod) {
    Lod = (Call.arg_size () >= 2u) ? GetDef (Call.getArgOperand (1)) : nir_imm_int (&mB, 0);
    if (Lod->bit_size != 32u) {
      Lod = nir_u2u32 (&mB, Lod);
    }
  }

  nir_tex_instr *Tex = nir_tex_instr_create (mSh, HasLod ? 1u : 0u);
  Tex->op            = nir_texop_txs;
  Tex->sampler_dim   = Dim;
  Tex->is_array      = IsArray;
  Tex->texture_index = TexPtr.Slot;
  Tex->dest_type     = nir_type_uint32;
  if (HasLod) {
    Tex->src[0] = nir_tex_src_for_ssa (nir_tex_src_lod, Lod);
  }
  nir_def_init (&Tex->instr, &Tex->def, NumComps, 32u);
  nir_builder_instr_insert (&mB, &Tex->instr);

  unsigned Chan = 0u;
  if (Name.contains ("height")) {
    Chan = 1u;
  } else if (Name.contains ("depth")) {
    Chan = 2u;
  } else if (Name.contains ("array_size")) {
    Chan = (Dim == GLSL_SAMPLER_DIM_1D) ? 1u : 2u;
  }
  if (Chan >= NumComps) {
    Chan = NumComps - 1u;
  }
  nir_def *DimVal = (NumComps == 1u) ? &Tex->def : nir_channel (&mB, &Tex->def, Chan);
  unsigned Bits   = LlvmScalarBitSize (Call.getType ());
  if (Bits != 32u) {
    DimVal = nir_u2uN (&mB, DimVal, Bits);
  }
  mValues[&Call] = AcNirVal::FromDef (DimVal);
  return true;
}

bool
AirToNirTranslator::TranslateAirPackUnpack (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  if (Call.arg_size () < 1u) {
    SetErr (OutError, "Too few operands for pack/unpack: " + Name.str ());
    return false;
  }

  nir_def *Src = GetDef (Call.getArgOperand (0));
  if (Name.starts_with ("air.unpack.")) {
    unsigned DstBits = LlvmScalarBitSize (Call.getType ());
    if (Src->bit_size != 32u) {
      Src = nir_u2u32 (&mB, Src);
    }
    if (Name.contains ("unorm4x8")) {
      nir_def *Inv = nir_imm_floatN_t (&mB, 1.0 / 255.0, DstBits);
      nir_def *C[4];
      for (unsigned i = 0; i < 4u; ++i) {
        nir_def *Byte = nir_iand_imm (&mB, nir_ushr_imm (&mB, Src, i * 8u), 0xFFu);
        C[i]          = nir_fmul (&mB, nir_u2fN (&mB, Byte, DstBits), Inv);
      }
      mValues[&Call] = AcNirVal::FromDef (nir_vec4 (&mB, C[0], C[1], C[2], C[3]));
      return true;
    }
    if (Name.contains ("snorm4x8")) {
      nir_def *Inv    = nir_imm_floatN_t (&mB, 1.0 / 127.0, DstBits);
      nir_def *NegOne = nir_imm_floatN_t (&mB, -1.0, DstBits);
      nir_def *C[4];
      for (unsigned i = 0; i < 4u; ++i) {
        nir_def *SByte = nir_ishr_imm (&mB, nir_ishl_imm (&mB, Src, 24u - i * 8u), 24u);
        C[i]           = nir_fmax (&mB, nir_fmul (&mB, nir_i2fN (&mB, SByte, DstBits), Inv), NegOne);
      }
      mValues[&Call] = AcNirVal::FromDef (nir_vec4 (&mB, C[0], C[1], C[2], C[3]));
      return true;
    }
    if (Name.contains ("unorm2x16")) {
      nir_def *Inv   = nir_imm_floatN_t (&mB, 1.0 / 65535.0, DstBits);
      nir_def *Lo    = nir_fmul (&mB, nir_u2fN (&mB, nir_iand_imm (&mB, Src, 0xFFFFu), DstBits), Inv);
      nir_def *Hi    = nir_fmul (&mB, nir_u2fN (&mB, nir_ushr_imm (&mB, Src, 16u), DstBits), Inv);
      mValues[&Call] = AcNirVal::FromDef (nir_vec2 (&mB, Lo, Hi));
      return true;
    }
    if (Name.contains ("snorm2x16")) {
      nir_def *Inv    = nir_imm_floatN_t (&mB, 1.0 / 32767.0, DstBits);
      nir_def *NegOne = nir_imm_floatN_t (&mB, -1.0, DstBits);
      nir_def *LoS    = nir_ishr_imm (&mB, nir_ishl_imm (&mB, Src, 16u), 16u);
      nir_def *HiS    = nir_ishr_imm (&mB, Src, 16u);
      nir_def *Lo     = nir_fmax (&mB, nir_fmul (&mB, nir_i2fN (&mB, LoS, DstBits), Inv), NegOne);
      nir_def *Hi     = nir_fmax (&mB, nir_fmul (&mB, nir_i2fN (&mB, HiS, DstBits), Inv), NegOne);
      mValues[&Call]  = AcNirVal::FromDef (nir_vec2 (&mB, Lo, Hi));
      return true;
    }
  } else if (Name.starts_with ("air.pack.")) {
    nir_def *SrcF = (Src->bit_size == 32u) ? Src : nir_f2f32 (&mB, Src);
    if (Name.contains ("unorm4x8")) {
      nir_def *Clamped = nir_fsat (&mB, SrcF);
      nir_def *Scaled  = nir_fround_even (&mB, nir_fmul_imm (&mB, Clamped, 255.0));
      nir_def *U       = nir_f2u32 (&mB, Scaled);
      nir_def *Packed  = nir_iand_imm (&mB, nir_channel (&mB, U, 0u), 0xFFu);
      for (unsigned i = 1u; i < std::min<unsigned> (U->num_components, 4u); ++i) {
        Packed = nir_ior (&mB, Packed, nir_ishl_imm (&mB, nir_iand_imm (&mB, nir_channel (&mB, U, i), 0xFFu), i * 8u));
      }
      mValues[&Call] = AcNirVal::FromDef (Packed);
      return true;
    }
    if (Name.contains ("snorm4x8")) {
      nir_def *Clamped = nir_fmin (&mB, nir_fmax (&mB, SrcF, nir_imm_float (&mB, -1.0f)), nir_imm_float (&mB, 1.0f));
      nir_def *Scaled  = nir_fround_even (&mB, nir_fmul_imm (&mB, Clamped, 127.0));
      nir_def *S       = nir_f2i32 (&mB, Scaled);
      nir_def *Packed  = nir_iand_imm (&mB, nir_channel (&mB, S, 0u), 0xFFu);
      for (unsigned i = 1u; i < std::min<unsigned> (S->num_components, 4u); ++i) {
        Packed = nir_ior (&mB, Packed, nir_ishl_imm (&mB, nir_iand_imm (&mB, nir_channel (&mB, S, i), 0xFFu), i * 8u));
      }
      mValues[&Call] = AcNirVal::FromDef (Packed);
      return true;
    }
    if (Name.contains ("unorm2x16")) {
      nir_def *Clamped = nir_fsat (&mB, SrcF);
      nir_def *Scaled  = nir_fround_even (&mB, nir_fmul_imm (&mB, Clamped, 65535.0));
      nir_def *U       = nir_f2u32 (&mB, Scaled);
      nir_def *Lo      = nir_iand_imm (&mB, nir_channel (&mB, U, 0u), 0xFFFFu);
      nir_def *Hi      = nir_ishl_imm (&mB, nir_iand_imm (&mB, nir_channel (&mB, U, 1u), 0xFFFFu), 16u);
      mValues[&Call]   = AcNirVal::FromDef (nir_ior (&mB, Lo, Hi));
      return true;
    }
    if (Name.contains ("snorm2x16")) {
      nir_def *Clamped = nir_fmin (&mB, nir_fmax (&mB, SrcF, nir_imm_float (&mB, -1.0f)), nir_imm_float (&mB, 1.0f));
      nir_def *Scaled  = nir_fround_even (&mB, nir_fmul_imm (&mB, Clamped, 32767.0));
      nir_def *S       = nir_f2i32 (&mB, Scaled);
      nir_def *Lo      = nir_iand_imm (&mB, nir_channel (&mB, S, 0u), 0xFFFFu);
      nir_def *Hi      = nir_ishl_imm (&mB, nir_iand_imm (&mB, nir_channel (&mB, S, 1u), 0xFFFFu), 16u);
      mValues[&Call]   = AcNirVal::FromDef (nir_ior (&mB, Lo, Hi));
      return true;
    }
  }

  SetErr (OutError, "Unsupported pack/unpack intrinsic: " + Name.str ());
  return false;
}

bool
AirToNirTranslator::TranslateAirAtomic (llvm::CallBase &Call, llvm::StringRef Name, std::string *OutError)
{
  // Patterns:
  //   air.atomic.global.store.i32(ptr, val, order, scope, ...)
  //   air.atomic.local.store.i32(ptr, val, order, scope, ...)
  //   air.atomic.{global,local}.load.i32(ptr, order, scope, ...)
  //   air.atomic.{global,local}.{add,sub,min,max,and,or,xor,xchg}.{u,s,f}.i32(ptr, val, order, scope, ...)
  //   air.atomic.{global,local}.cmpxchg.weak.*(ptr, expected_ptr, desired, ...)
  if (Call.arg_size () < 1u) {
    SetErr (OutError, "Too few operands for atomic intrinsic: " + Name.str ());
    return false;
  }

  AcPtrInfo Ptr     = ResolvePtr (Call.getArgOperand (0));
  bool      IsLocal = Name.starts_with ("air.atomic.local.") || (Ptr.Space == AcPtrSpace::Shared32);

  llvm::StringRef Rest = Name;
  if (Rest.starts_with ("air.atomic.global.")) {
    Rest = Rest.drop_front (18u);
  } else if (Rest.starts_with ("air.atomic.local.")) {
    Rest = Rest.drop_front (17u);
  } else if (Rest.starts_with ("air.atomic.")) {
    Rest = Rest.drop_front (11u);
  }
  llvm::StringRef OpName = Rest.split ('.').first;

  if (OpName == "store") {
    nir_def *Val = GetDef (Call.getArgOperand (1));
    if ((Val->bit_size == 32u) && (Ptr.Space == AcPtrSpace::Shared32 || Ptr.Space == AcPtrSpace::Global64)) {
      if (IsLocal) {
        _nir_shared_atomic_indices Idx = {};
        Idx.atomic_op                  = nir_atomic_op_xchg;
        (void)_nir_build_shared_atomic (&mB, 32u, Ptr.OffsetDef, Val, Idx);
      } else {
        _nir_global_atomic_indices Idx = {};
        Idx.atomic_op                  = nir_atomic_op_xchg;
        (void)_nir_build_global_atomic (&mB, 32u, Ptr.OffsetDef, Val, Idx);
      }
    } else {
      StoreScalarOrVecToPtr (Ptr, Val, 0u, std::max<uint32_t> (4u, Val->bit_size / 8u));
    }
    return true;
  }

  if (OpName == "load") {
    unsigned Bits  = LlvmScalarBitSize (Call.getType ());
    nir_def *Res   = LoadScalarOrVecFromPtr (Ptr, 1u, Bits, 0u, std::max<uint32_t> (4u, Bits / 8u));
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }

  if (OpName == "cmpxchg") {
    // AIR signature: i1 @air.atomic.{global,local}.cmpxchg.{weak,strong}.i32(ptr obj, ptr expected, i32 desired, ...)
    AcPtrInfo ExpPtr  = ResolvePtr (Call.getArgOperand (1));
    nir_def  *Desired = GetDef (Call.getArgOperand (2));
    unsigned  Bits    = Desired->bit_size;
    nir_def  *ExpVal  = LoadScalarOrVecFromPtr (ExpPtr, 1u, Bits, 0u, std::max<uint32_t> (4u, Bits / 8u));
    nir_def  *OldVal  = nullptr;
    if (IsLocal) {
      _nir_shared_atomic_swap_indices Idx = {};
      Idx.atomic_op                       = nir_atomic_op_cmpxchg;
      OldVal = _nir_build_shared_atomic_swap (&mB, Bits, Ptr.OffsetDef, ExpVal, Desired, Idx);
    } else {
      _nir_global_atomic_swap_indices Idx = {};
      Idx.atomic_op                       = nir_atomic_op_cmpxchg;
      OldVal = _nir_build_global_atomic_swap (&mB, Bits, Ptr.OffsetDef, ExpVal, Desired, Idx);
    }
    nir_def *Success = nir_ieq (&mB, OldVal, ExpVal);
    // Update *expected with old value on failure (always storing OldVal is valid when Success ? ExpVal : OldVal).
    StoreScalarOrVecToPtr (ExpPtr, OldVal, 0u, std::max<uint32_t> (4u, Bits / 8u));
    if (Call.getType ()->isIntegerTy (1u)) {
      mValues[&Call] = AcNirVal::FromDef (Success);
    } else if (!Call.getType ()->isVoidTy ()) {
      mValues[&Call] = AcNirVal::FromDef (OldVal);
    }
    return true;
  }

  nir_atomic_op AtomicOp = nir_atomic_op_iadd;
  bool          Negate   = false;
  if (OpName == "add" || OpName == "fetch_add") {
    AtomicOp = Rest.contains (".f.") ? nir_atomic_op_fadd : nir_atomic_op_iadd;
  } else if (OpName == "sub" || OpName == "fetch_sub") {
    AtomicOp = nir_atomic_op_iadd;
    Negate   = true;
  } else if (OpName == "min" || OpName == "fetch_min") {
    AtomicOp =
      Rest.contains (".s.") ? nir_atomic_op_imin : (Rest.contains (".f.") ? nir_atomic_op_fmin : nir_atomic_op_umin);
  } else if (OpName == "max" || OpName == "fetch_max") {
    AtomicOp =
      Rest.contains (".s.") ? nir_atomic_op_imax : (Rest.contains (".f.") ? nir_atomic_op_fmax : nir_atomic_op_umax);
  } else if (OpName == "and" || OpName == "fetch_and") {
    AtomicOp = nir_atomic_op_iand;
  } else if (OpName == "or" || OpName == "fetch_or") {
    AtomicOp = nir_atomic_op_ior;
  } else if (OpName == "xor" || OpName == "fetch_xor") {
    AtomicOp = nir_atomic_op_ixor;
  } else if (OpName == "xchg" || OpName == "exchange") {
    AtomicOp = nir_atomic_op_xchg;
  } else {
    SetErr (OutError, "Unsupported atomic intrinsic: " + Name.str ());
    return false;
  }

  nir_def *Val = GetDef (Call.getArgOperand (1));
  if (Negate) {
    Val = nir_ineg (&mB, Val);
  }
  nir_def *Res = nullptr;
  if (IsLocal) {
    _nir_shared_atomic_indices Idx = {};
    Idx.atomic_op                  = AtomicOp;
    Res                            = _nir_build_shared_atomic (&mB, Val->bit_size, Ptr.OffsetDef, Val, Idx);
  } else {
    _nir_global_atomic_indices Idx = {};
    Idx.atomic_op                  = AtomicOp;
    Res                            = _nir_build_global_atomic (&mB, Val->bit_size, Ptr.OffsetDef, Val, Idx);
  }
  if (!Call.getType ()->isVoidTy ()) {
    mValues[&Call] = AcNirVal::FromDef (Res);
  }
  return true;
}

bool
AirToNirTranslator::TranslateCall (llvm::CallBase &Call, std::string *OutError)
{
  llvm::Function *Callee = Call.getCalledFunction ();
  if (Callee == nullptr) {
    SetErr (OutError, "Indirect function calls are not supported");
    return false;
  }

  llvm::StringRef Name = Callee->getName ();

  // Ignore LLVM lifetime/debug hints.
  if (Name.starts_with ("llvm.lifetime.") || Name.starts_with ("llvm.dbg.") || Name == "llvm.assume") {
    return true;
  }

  // Texture operations.
  if (Name == "air.get_read_sampler") {
    AcPtrInfo Pi;
    Pi.Space       = AcPtrSpace::Sampler;
    Pi.Slot        = 0u;
    mPtrs[&Call]   = Pi;
    mValues[&Call] = AcNirVal::FromDef (nir_imm_int (&mB, 0));
    return true;
  }
  if (Name.starts_with ("air.is_null_texture_")) {
    AcPtrInfo TexPtr = ResolvePtr (Call.getArgOperand (0));
    mValues[&Call]   = AcNirVal::FromDef (nir_imm_bool (&mB, TexPtr.Space != AcPtrSpace::Texture));
    return true;
  }
  if (Name.starts_with ("air.sample_texture_")) {
    return TranslateTextureSample (Call, Name, OutError);
  }
  if (Name.starts_with ("air.gather_texture_")) {
    return TranslateTextureGather (Call, Name, OutError);
  }
  if (Name.starts_with ("air.read_texture_")) {
    return TranslateTextureRead (Call, Name, OutError);
  }
  if (Name.starts_with ("air.write_texture_")) {
    return TranslateTextureWrite (Call, Name, OutError);
  }
  if (Name.starts_with ("air.get_width_texture") || Name.starts_with ("air.get_height_texture") ||
      Name.starts_with ("air.get_depth_texture") || Name.starts_with ("air.get_array_size_texture") ||
      Name.starts_with ("air.get_num_mip_levels_texture")) {
    return TranslateTextureSize (Call, Name, OutError);
  }

  // Conversions, pack/unpack, and atomics.
  if (Name.starts_with ("air.convert.")) {
    return TranslateAirConvert (Call, Name, OutError);
  }
  if (Name.starts_with ("air.unpack.") || Name.starts_with ("air.pack.")) {
    return TranslateAirPackUnpack (Call, Name, OutError);
  }
  if (Name.starts_with ("air.atomic.")) {
    return TranslateAirAtomic (Call, Name, OutError);
  }

  // Fragment discard & workgroup barrier.
  if (Name == "air.discard_fragment") {
    nir_discard (&mB);
    return true;
  }
  if (Name.starts_with ("air.wg.barrier")) {
    nir_barrier (&mB, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                 static_cast<nir_variable_mode> (nir_var_mem_shared | nir_var_mem_global));
    return true;
  }

  // Derivatives.
  if (Name.starts_with ("air.dfdx.")) {
    mValues[&Call] = AcNirVal::FromDef (nir_ddx (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (Name.starts_with ("air.dfdy.")) {
    mValues[&Call] = AcNirVal::FromDef (nir_ddy (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (Name.starts_with ("air.fwidth.")) {
    nir_def *X = GetDef (Call.getArgOperand (0));
    mValues[&Call] =
      AcNirVal::FromDef (nir_fadd (&mB, nir_fabs (&mB, nir_ddx (&mB, X)), nir_fabs (&mB, nir_ddy (&mB, X))));
    return true;
  }

  // Strip "air.fast_" / "air." / "llvm." prefix to dispatch common math intrinsics cleanly.
  llvm::StringRef Op = Name;
  if (Op.starts_with ("air.fast_")) {
    Op = Op.drop_front (9u);
  } else if (Op.starts_with ("air.")) {
    Op = Op.drop_front (4u);
  } else if (Op.starts_with ("llvm.")) {
    Op = Op.drop_front (5u);
  }

  auto DotBase = Op.split ('.').first;

  if (DotBase == "fabs") {
    mValues[&Call] = AcNirVal::FromDef (nir_fabs (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if ((DotBase == "fmax") || (DotBase == "maxnum")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fmax (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if ((DotBase == "fmin") || (DotBase == "minnum")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fmin (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (DotBase == "fmax3") {
    nir_def *A     = GetDef (Call.getArgOperand (0));
    nir_def *B     = GetDef (Call.getArgOperand (1));
    nir_def *C     = GetDef (Call.getArgOperand (2));
    mValues[&Call] = AcNirVal::FromDef (nir_fmax (&mB, nir_fmax (&mB, A, B), C));
    return true;
  }
  if (DotBase == "fmin3") {
    nir_def *A     = GetDef (Call.getArgOperand (0));
    nir_def *B     = GetDef (Call.getArgOperand (1));
    nir_def *C     = GetDef (Call.getArgOperand (2));
    mValues[&Call] = AcNirVal::FromDef (nir_fmin (&mB, nir_fmin (&mB, A, B), C));
    return true;
  }
  if (DotBase == "fmedian3") {
    nir_def *A     = GetDef (Call.getArgOperand (0));
    nir_def *B     = GetDef (Call.getArgOperand (1));
    nir_def *C     = GetDef (Call.getArgOperand (2));
    nir_def *Lo    = nir_fmin (&mB, A, B);
    nir_def *Hi    = nir_fmax (&mB, A, B);
    mValues[&Call] = AcNirVal::FromDef (nir_fmax (&mB, Lo, nir_fmin (&mB, Hi, C)));
    return true;
  }
  if (DotBase == "max3") {
    nir_def *A = GetDef (Call.getArgOperand (0));
    nir_def *B = GetDef (Call.getArgOperand (1));
    nir_def *C = GetDef (Call.getArgOperand (2));
    if (Op.contains (".s.")) {
      mValues[&Call] = AcNirVal::FromDef (nir_imax (&mB, nir_imax (&mB, A, B), C));
    } else if (Op.contains (".u.")) {
      mValues[&Call] = AcNirVal::FromDef (nir_umax (&mB, nir_umax (&mB, A, B), C));
    } else {
      mValues[&Call] = AcNirVal::FromDef (nir_fmax (&mB, nir_fmax (&mB, A, B), C));
    }
    return true;
  }
  if (DotBase == "min3") {
    nir_def *A = GetDef (Call.getArgOperand (0));
    nir_def *B = GetDef (Call.getArgOperand (1));
    nir_def *C = GetDef (Call.getArgOperand (2));
    if (Op.contains (".s.")) {
      mValues[&Call] = AcNirVal::FromDef (nir_imin (&mB, nir_imin (&mB, A, B), C));
    } else if (Op.contains (".u.")) {
      mValues[&Call] = AcNirVal::FromDef (nir_umin (&mB, nir_umin (&mB, A, B), C));
    } else {
      mValues[&Call] = AcNirVal::FromDef (nir_fmin (&mB, nir_fmin (&mB, A, B), C));
    }
    return true;
  }
  if (DotBase == "median3") {
    nir_def *A = GetDef (Call.getArgOperand (0));
    nir_def *B = GetDef (Call.getArgOperand (1));
    nir_def *C = GetDef (Call.getArgOperand (2));
    if (Op.contains (".s.")) {
      nir_def *Lo    = nir_imin (&mB, A, B);
      nir_def *Hi    = nir_imax (&mB, A, B);
      mValues[&Call] = AcNirVal::FromDef (nir_imax (&mB, Lo, nir_imin (&mB, Hi, C)));
    } else if (Op.contains (".u.")) {
      nir_def *Lo    = nir_umin (&mB, A, B);
      nir_def *Hi    = nir_umax (&mB, A, B);
      mValues[&Call] = AcNirVal::FromDef (nir_umax (&mB, Lo, nir_umin (&mB, Hi, C)));
    } else {
      nir_def *Lo    = nir_fmin (&mB, A, B);
      nir_def *Hi    = nir_fmax (&mB, A, B);
      mValues[&Call] = AcNirVal::FromDef (nir_fmax (&mB, Lo, nir_fmin (&mB, Hi, C)));
    }
    return true;
  }
  if (DotBase == "clamp") {
    nir_def *X  = GetDef (Call.getArgOperand (0));
    nir_def *Lo = GetDef (Call.getArgOperand (1));
    nir_def *Hi = GetDef (Call.getArgOperand (2));
    if (Op.contains (".s.")) {
      mValues[&Call] = AcNirVal::FromDef (nir_imin (&mB, nir_imax (&mB, X, Lo), Hi));
    } else if (Op.contains (".u.")) {
      mValues[&Call] = AcNirVal::FromDef (nir_umin (&mB, nir_umax (&mB, X, Lo), Hi));
    } else {
      mValues[&Call] = AcNirVal::FromDef (nir_fmin (&mB, nir_fmax (&mB, X, Lo), Hi));
    }
    return true;
  }
  if (DotBase == "saturate") {
    mValues[&Call] = AcNirVal::FromDef (nir_fsat (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "sqrt") {
    mValues[&Call] = AcNirVal::FromDef (nir_fsqrt (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "rsqrt") {
    mValues[&Call] = AcNirVal::FromDef (nir_frsq (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "sin") {
    mValues[&Call] = AcNirVal::FromDef (nir_fsin (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "cos") {
    mValues[&Call] = AcNirVal::FromDef (nir_fcos (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "sinpi") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fsin (&mB, nir_fmul_imm (&mB, X, kPi)));
    return true;
  }
  if (DotBase == "cospi") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fcos (&mB, nir_fmul_imm (&mB, X, kPi)));
    return true;
  }
  if (DotBase == "tan") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fdiv (&mB, nir_fsin (&mB, X), nir_fcos (&mB, X)));
    return true;
  }
  if (DotBase == "tanpi") {
    nir_def *Px    = nir_fmul_imm (&mB, GetDef (Call.getArgOperand (0)), kPi);
    mValues[&Call] = AcNirVal::FromDef (nir_fdiv (&mB, nir_fsin (&mB, Px), nir_fcos (&mB, Px)));
    return true;
  }
  if (DotBase == "asin") {
    mValues[&Call] = AcNirVal::FromDef (EmitAsinApprox (GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "asinpi") {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fmul_imm (&mB, EmitAsinApprox (GetDef (Call.getArgOperand (0))), 1.0 / kPi));
    return true;
  }
  if (DotBase == "acos") {
    mValues[&Call] = AcNirVal::FromDef (EmitAcosApprox (GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "acospi") {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fmul_imm (&mB, EmitAcosApprox (GetDef (Call.getArgOperand (0))), 1.0 / kPi));
    return true;
  }
  if (DotBase == "atan") {
    mValues[&Call] = AcNirVal::FromDef (EmitAtanApprox (GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "atanpi") {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fmul_imm (&mB, EmitAtanApprox (GetDef (Call.getArgOperand (0))), 1.0 / kPi));
    return true;
  }
  if (DotBase == "atan2") {
    mValues[&Call] =
      AcNirVal::FromDef (EmitAtan2Approx (GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (DotBase == "atan2pi") {
    nir_def *Ang   = EmitAtan2Approx (GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1)));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul_imm (&mB, Ang, 1.0 / kPi));
    return true;
  }
  if (DotBase == "sinh") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *Ep    = nir_fexp2 (&mB, nir_fmul_imm (&mB, X, kLog2E));
    nir_def *En    = nir_fexp2 (&mB, nir_fmul_imm (&mB, nir_fneg (&mB, X), kLog2E));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul_imm (&mB, nir_fsub (&mB, Ep, En), 0.5));
    return true;
  }
  if (DotBase == "cosh") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *Ep    = nir_fexp2 (&mB, nir_fmul_imm (&mB, X, kLog2E));
    nir_def *En    = nir_fexp2 (&mB, nir_fmul_imm (&mB, nir_fneg (&mB, X), kLog2E));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul_imm (&mB, nir_fadd (&mB, Ep, En), 0.5));
    return true;
  }
  if (DotBase == "tanh") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *Lo    = nir_imm_floatN_t (&mB, -10.0, X->bit_size);
    nir_def *Hi    = nir_imm_floatN_t (&mB, 10.0, X->bit_size);
    nir_def *Clmp  = nir_fmin (&mB, nir_fmax (&mB, X, Lo), Hi);
    nir_def *E2x   = nir_fexp2 (&mB, nir_fmul_imm (&mB, Clmp, 2.0 * kLog2E));
    nir_def *One   = nir_imm_floatN_t (&mB, 1.0, X->bit_size);
    mValues[&Call] = AcNirVal::FromDef (nir_fdiv (&mB, nir_fsub (&mB, E2x, One), nir_fadd (&mB, E2x, One)));
    return true;
  }
  if (DotBase == "exp") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fexp2 (&mB, nir_fmul_imm (&mB, X, kLog2E)));
    return true;
  }
  if (DotBase == "exp2") {
    mValues[&Call] = AcNirVal::FromDef (nir_fexp2 (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "exp10") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fexp2 (&mB, nir_fmul_imm (&mB, X, 3.3219280948873623)));
    return true;
  }
  if (DotBase == "log") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul_imm (&mB, nir_flog2 (&mB, X), kLn2));
    return true;
  }
  if (DotBase == "log2") {
    mValues[&Call] = AcNirVal::FromDef (nir_flog2 (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "log10") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul_imm (&mB, nir_flog2 (&mB, X), 0.3010299956639812));
    return true;
  }
  if ((DotBase == "pow") || (DotBase == "powr")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fpow (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (DotBase == "pown") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *N     = nir_i2fN (&mB, GetDef (Call.getArgOperand (1)), X->bit_size);
    mValues[&Call] = AcNirVal::FromDef (nir_fpow (&mB, X, N));
    return true;
  }
  if (DotBase == "fdim") {
    nir_def *A     = GetDef (Call.getArgOperand (0));
    nir_def *B     = GetDef (Call.getArgOperand (1));
    mValues[&Call] = AcNirVal::FromDef (nir_fmax (&mB, nir_fsub (&mB, A, B), nir_imm_floatN_t (&mB, 0.0, A->bit_size)));
    return true;
  }
  if (DotBase == "ldexp") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *Exp   = GetDef (Call.getArgOperand (1));
    nir_def *Scale = nir_fexp2 (&mB, nir_i2fN (&mB, Exp, X->bit_size));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul (&mB, X, Scale));
    return true;
  }
  if (DotBase == "fmod") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *Y     = GetDef (Call.getArgOperand (1));
    nir_def *Q     = nir_ftrunc (&mB, nir_fdiv (&mB, X, Y));
    mValues[&Call] = AcNirVal::FromDef (nir_fsub (&mB, X, nir_fmul (&mB, Y, Q)));
    return true;
  }
  if (DotBase == "fract") {
    mValues[&Call] = AcNirVal::FromDef (nir_ffract (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "floor") {
    mValues[&Call] = AcNirVal::FromDef (nir_ffloor (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "ceil") {
    mValues[&Call] = AcNirVal::FromDef (nir_fceil (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "trunc") {
    mValues[&Call] = AcNirVal::FromDef (nir_ftrunc (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if ((DotBase == "rint") || (DotBase == "round") || (DotBase == "roundeven") || (DotBase == "nearbyint")) {
    mValues[&Call] = AcNirVal::FromDef (nir_fround_even (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if ((DotBase == "fma") || (DotBase == "fmuladd") || (DotBase == "mad")) {
    mValues[&Call] = AcNirVal::FromDef (
      nir_fadd (&mB, nir_fmul (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))),
                GetDef (Call.getArgOperand (2))));
    return true;
  }
  if (DotBase == "step") {
    nir_def *Edge  = GetDef (Call.getArgOperand (0));
    nir_def *X     = GetDef (Call.getArgOperand (1));
    nir_def *Zero  = nir_imm_floatN_t (&mB, 0.0, X->bit_size);
    nir_def *One   = nir_imm_floatN_t (&mB, 1.0, X->bit_size);
    mValues[&Call] = AcNirVal::FromDef (nir_bcsel (&mB, nir_flt (&mB, X, Edge), Zero, One));
    return true;
  }
  if (DotBase == "smoothstep") {
    nir_def *E0    = GetDef (Call.getArgOperand (0));
    nir_def *E1    = GetDef (Call.getArgOperand (1));
    nir_def *X     = GetDef (Call.getArgOperand (2));
    nir_def *T     = nir_fsat (&mB, nir_fdiv (&mB, nir_fsub (&mB, X, E0), nir_fsub (&mB, E1, E0)));
    nir_def *Three = nir_imm_floatN_t (&mB, 3.0, X->bit_size);
    nir_def *Two   = nir_imm_floatN_t (&mB, 2.0, X->bit_size);
    nir_def *Poly  = nir_fsub (&mB, Three, nir_fmul (&mB, Two, T));
    mValues[&Call] = AcNirVal::FromDef (nir_fmul (&mB, nir_fmul (&mB, T, T), Poly));
    return true;
  }
  if (DotBase == "isnan") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_fneu (&mB, X, X));
    return true;
  }
  if (DotBase == "isinf") {
    nir_def *X     = nir_fabs (&mB, GetDef (Call.getArgOperand (0)));
    nir_def *Inf   = nir_imm_floatN_t (&mB, INFINITY, X->bit_size);
    mValues[&Call] = AcNirVal::FromDef (nir_feq (&mB, X, Inf));
    return true;
  }
  if (DotBase == "isfinite") {
    nir_def *X     = nir_fabs (&mB, GetDef (Call.getArgOperand (0)));
    nir_def *Inf   = nir_imm_floatN_t (&mB, INFINITY, X->bit_size);
    mValues[&Call] = AcNirVal::FromDef (nir_flt (&mB, X, Inf));
    return true;
  }
  if (DotBase == "signbit") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (nir_ilt_imm (&mB, X, 0));
    return true;
  }
  if (DotBase == "mix") {
    mValues[&Call] = AcNirVal::FromDef (nir_flrp (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1)),
                                                  GetDef (Call.getArgOperand (2))));
    return true;
  }
  if (DotBase == "dot") {
    mValues[&Call] =
      AcNirVal::FromDef (nir_fdot (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (DotBase == "sign") {
    mValues[&Call] = AcNirVal::FromDef (nir_fsign (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "all") {
    mValues[&Call] = AcNirVal::FromDef (nir_ball (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "any") {
    mValues[&Call] = AcNirVal::FromDef (nir_bany (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if ((DotBase == "smax") || (DotBase == "max" && Op.contains (".s."))) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_imax (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if ((DotBase == "smin") || (DotBase == "min" && Op.contains (".s."))) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_imin (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if ((DotBase == "umax") || (DotBase == "max" && Op.contains (".u."))) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_umax (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if ((DotBase == "umin") || (DotBase == "min" && Op.contains (".u."))) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_umin (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (DotBase == "sclamp") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (
      nir_imin (&mB, nir_imax (&mB, X, GetDef (Call.getArgOperand (1))), GetDef (Call.getArgOperand (2))));
    return true;
  }
  if (DotBase == "uclamp") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    mValues[&Call] = AcNirVal::FromDef (
      nir_umin (&mB, nir_umax (&mB, X, GetDef (Call.getArgOperand (1))), GetDef (Call.getArgOperand (2))));
    return true;
  }
  if (Name.starts_with ("llvm.uadd.sat.") || Name.starts_with ("air.addsat.u.")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_uadd_sat (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (Name.starts_with ("llvm.sadd.sat.") || Name.starts_with ("air.addsat.s.")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_iadd_sat (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (Name.starts_with ("llvm.usub.sat.") || Name.starts_with ("air.subsat.u.")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_usub_sat (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (Name.starts_with ("llvm.ssub.sat.") || Name.starts_with ("air.subsat.s.")) {
    mValues[&Call] =
      AcNirVal::FromDef (nir_isub_sat (&mB, GetDef (Call.getArgOperand (0)), GetDef (Call.getArgOperand (1))));
    return true;
  }
  if (DotBase == "abs") {
    mValues[&Call] = AcNirVal::FromDef (nir_iabs (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "copysign") {
    nir_def *Mag   = nir_fabs (&mB, GetDef (Call.getArgOperand (0)));
    nir_def *Sgn   = GetDef (Call.getArgOperand (1));
    nir_def *IsNeg = nir_flt (&mB, Sgn, nir_imm_floatN_t (&mB, 0.0, Sgn->bit_size));
    mValues[&Call] = AcNirVal::FromDef (nir_bcsel (&mB, IsNeg, nir_fneg (&mB, Mag), Mag));
    return true;
  }
  if (DotBase == "fshl") {
    nir_def *A       = GetDef (Call.getArgOperand (0));
    nir_def *B       = GetDef (Call.getArgOperand (1));
    nir_def *Sh      = nir_umod (&mB, GetDef (Call.getArgOperand (2)), nir_imm_intN_t (&mB, A->bit_size, A->bit_size));
    nir_def *InvSh   = nir_isub (&mB, nir_imm_intN_t (&mB, A->bit_size, A->bit_size), Sh);
    nir_def *Sh32    = (Sh->bit_size == 32u) ? Sh : nir_u2u32 (&mB, Sh);
    nir_def *InvSh32 = (InvSh->bit_size == 32u) ? InvSh : nir_u2u32 (&mB, InvSh);
    nir_def *Res =
      nir_bcsel (&mB, nir_ieq_imm (&mB, Sh, 0u), A, nir_ior (&mB, nir_ishl (&mB, A, Sh32), nir_ushr (&mB, B, InvSh32)));
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }
  if (DotBase == "fshr") {
    nir_def *A       = GetDef (Call.getArgOperand (0));
    nir_def *B       = GetDef (Call.getArgOperand (1));
    nir_def *Sh      = nir_umod (&mB, GetDef (Call.getArgOperand (2)), nir_imm_intN_t (&mB, A->bit_size, A->bit_size));
    nir_def *InvSh   = nir_isub (&mB, nir_imm_intN_t (&mB, A->bit_size, A->bit_size), Sh);
    nir_def *Sh32    = (Sh->bit_size == 32u) ? Sh : nir_u2u32 (&mB, Sh);
    nir_def *InvSh32 = (InvSh->bit_size == 32u) ? InvSh : nir_u2u32 (&mB, InvSh);
    nir_def *Res =
      nir_bcsel (&mB, nir_ieq_imm (&mB, Sh, 0u), B, nir_ior (&mB, nir_ushr (&mB, B, Sh32), nir_ishl (&mB, A, InvSh32)));
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }
  if (DotBase == "rotate") {
    nir_def *X     = GetDef (Call.getArgOperand (0));
    nir_def *S     = GetDef (Call.getArgOperand (1));
    nir_def *S32   = (S->bit_size == 32u) ? S : nir_u2u32 (&mB, S);
    nir_def *Sh    = nir_iand_imm (&mB, S32, X->bit_size - 1u);
    nir_def *InvSh = nir_isub (&mB, nir_imm_int (&mB, X->bit_size), Sh);
    nir_def *Res =
      nir_bcsel (&mB, nir_ieq_imm (&mB, Sh, 0u), X, nir_ior (&mB, nir_ishl (&mB, X, Sh), nir_ushr (&mB, X, InvSh)));
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }
  if ((DotBase == "ctpop") || (DotBase == "popcount")) {
    mValues[&Call] = AcNirVal::FromDef (nir_bit_count (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if ((DotBase == "ctlz") || (DotBase == "clz")) {
    nir_def *X   = GetDef (Call.getArgOperand (0));
    nir_def *Msb = nir_ufind_msb (&mB, X);
    nir_def *Res = nir_bcsel (&mB, nir_ieq_imm (&mB, X, 0u), nir_imm_int (&mB, X->bit_size),
                              nir_isub (&mB, nir_imm_int (&mB, X->bit_size - 1u), Msb));
    if (X->bit_size != 32u) {
      Res = nir_u2uN (&mB, Res, X->bit_size);
    }
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }
  if ((DotBase == "cttz") || (DotBase == "ctz")) {
    nir_def *X   = GetDef (Call.getArgOperand (0));
    nir_def *Lsb = nir_find_lsb (&mB, X);
    nir_def *Res = nir_bcsel (&mB, nir_ieq_imm (&mB, X, 0u), nir_imm_int (&mB, X->bit_size), Lsb);
    if (X->bit_size != 32u) {
      Res = nir_u2uN (&mB, Res, X->bit_size);
    }
    mValues[&Call] = AcNirVal::FromDef (Res);
    return true;
  }
  if ((DotBase == "bitreverse") || (DotBase == "reverse_bits")) {
    mValues[&Call] = AcNirVal::FromDef (nir_bitfield_reverse (&mB, GetDef (Call.getArgOperand (0))));
    return true;
  }
  if (DotBase == "get_simdgroup_size") {
    nir_def *Sz   = nir_load_subgroup_size (&mB);
    unsigned Bits = LlvmScalarBitSize (Call.getType ());
    if (Bits != 32u) {
      Sz = nir_u2uN (&mB, Sz, Bits);
    }
    mValues[&Call] = AcNirVal::FromDef (Sz);
    return true;
  }
  if (DotBase == "get_thread_index_in_simdgroup") {
    nir_def *Idx  = nir_load_subgroup_invocation (&mB);
    unsigned Bits = LlvmScalarBitSize (Call.getType ());
    if (Bits != 32u) {
      Idx = nir_u2uN (&mB, Idx, Bits);
    }
    mValues[&Call] = AcNirVal::FromDef (Idx);
    return true;
  }
  if ((DotBase == "simd_sum") || (DotBase == "simd_min") || (DotBase == "simd_max") || (DotBase == "simd_and") ||
      (DotBase == "simd_or") || (DotBase == "simd_xor")) {
    nir_def *Val   = GetDef (Call.getArgOperand (0));
    bool     IsFlt = Call.getType ()->getScalarType ()->isFloatingPointTy ();
    nir_op   RedOp = nir_op_iadd;
    if (DotBase == "simd_sum") {
      RedOp = IsFlt ? nir_op_fadd : nir_op_iadd;
    } else if (DotBase == "simd_min") {
      RedOp = IsFlt ? nir_op_fmin : (Op.contains (".s.") ? nir_op_imin : nir_op_umin);
    } else if (DotBase == "simd_max") {
      RedOp = IsFlt ? nir_op_fmax : (Op.contains (".s.") ? nir_op_imax : nir_op_umax);
    } else if (DotBase == "simd_and") {
      RedOp = nir_op_iand;
    } else if (DotBase == "simd_or") {
      RedOp = nir_op_ior;
    } else if (DotBase == "simd_xor") {
      RedOp = nir_op_ixor;
    }
    _nir_reduce_indices Idx = {};
    Idx.reduction_op        = RedOp;
    Idx.cluster_size        = 0u;
    if (Val->num_components == 1u) {
      mValues[&Call] = AcNirVal::FromDef (_nir_build_reduce (&mB, Val, Idx));
    } else {
      nir_def *Comps[4] = {};
      for (unsigned c = 0; c < Val->num_components; ++c) {
        Comps[c] = _nir_build_reduce (&mB, nir_channel (&mB, Val, c), Idx);
      }
      mValues[&Call] = AcNirVal::FromDef (nir_vec (&mB, Comps, Val->num_components));
    }
    return true;
  }
  if (Name.starts_with ("llvm.memcpy.") || Name.starts_with ("llvm.memmove.")) {
    if (auto *LenCi = llvm::dyn_cast<llvm::ConstantInt> (Call.getArgOperand (2))) {
      AcPtrInfo Dst = ResolvePtr (Call.getArgOperand (0));
      AcPtrInfo Src = ResolvePtr (Call.getArgOperand (1));
      uint64_t  Len = LenCi->getZExtValue ();
      uint64_t  Off = 0;
      while (Off + 4u <= Len) {
        nir_def *W = LoadScalarOrVecFromPtr (Src, 1u, 32u, static_cast<uint32_t> (Off), 4u);
        StoreScalarOrVecToPtr (Dst, W, static_cast<uint32_t> (Off), 4u);
        Off += 4u;
      }
      while (Off < Len) {
        nir_def *B = LoadScalarOrVecFromPtr (Src, 1u, 8u, static_cast<uint32_t> (Off), 1u);
        StoreScalarOrVecToPtr (Dst, B, static_cast<uint32_t> (Off), 1u);
        Off += 1u;
      }
      return true;
    }
  }
  if (Name.starts_with ("llvm.memset.")) {
    if (auto *LenCi = llvm::dyn_cast<llvm::ConstantInt> (Call.getArgOperand (2))) {
      AcPtrInfo Dst  = ResolvePtr (Call.getArgOperand (0));
      nir_def  *Byte = GetDef (Call.getArgOperand (1));
      uint64_t  Len  = LenCi->getZExtValue ();
      for (uint64_t Off = 0; Off < Len; ++Off) {
        StoreScalarOrVecToPtr (Dst, Byte, static_cast<uint32_t> (Off), 1u);
      }
      return true;
    }
  }

  SetErr (OutError, "Unsupported intrinsic call: " + Name.str ());
  return false;
}

bool
AirToNirTranslator::TranslateInstruction (llvm::Instruction &Inst, std::string *OutError)
{
  if (auto *Phi = llvm::dyn_cast<llvm::PHINode> (&Inst)) {
    // Aggregates in PHIs are rare after SROA; handle scalar/vector PHIs natively.
    unsigned       Comps = LlvmNumComponents (Phi->getType ());
    unsigned       Bits  = LlvmScalarBitSize (Phi->getType ());
    nir_phi_instr *NPhi  = nir_phi_instr_create (mSh);
    nir_def_init (&NPhi->instr, &NPhi->def, Comps, Bits);
    nir_builder_instr_insert (&mB, &NPhi->instr);
    mValues[Phi] = AcNirVal::FromDef (&NPhi->def);
    if (Phi->getType ()->isPointerTy ()) {
      AcPtrInfo Pi;
      Pi.Space     = AcPtrSpace::Global64;
      Pi.OffsetDef = &NPhi->def;
      mPtrs[Phi]   = Pi;
    }
    mPendingPhis.push_back ({Phi, NPhi, Phi->getParent ()});
    return true;
  }

  if (auto *Alloca = llvm::dyn_cast<llvm::AllocaInst> (&Inst)) {
    uint64_t ByteSize = mDl.getTypeAllocSize (Alloca->getAllocatedType ());
    if (auto *Cnt = llvm::dyn_cast<llvm::ConstantInt> (Alloca->getArraySize ())) {
      ByteSize *= Cnt->getZExtValue ();
    }
    uint32_t      Words = static_cast<uint32_t> ((std::max<uint64_t> (ByteSize, 4u) + 3u) / 4u);
    std::string   Name  = "alloca_" + std::to_string (mTempAllocaCount++);
    nir_variable *Var =
      nir_local_variable_create (mImpl, glsl_array_type (glsl_uint_type (), Words, 4u), Name.c_str ());
    AcPtrInfo Pi;
    Pi.Space        = AcPtrSpace::LocalAlloca;
    Pi.AllocaVar    = Var;
    Pi.AllocaSize   = static_cast<uint32_t> (ByteSize);
    Pi.OffsetDef    = nir_imm_int (&mB, 0);
    mPtrs[Alloca]   = Pi;
    mValues[Alloca] = AcNirVal::FromDef (Pi.OffsetDef);
    return true;
  }

  if (auto *Load = llvm::dyn_cast<llvm::LoadInst> (&Inst)) {
    return TranslateLoad (*Load, OutError);
  }
  if (auto *Store = llvm::dyn_cast<llvm::StoreInst> (&Inst)) {
    return TranslateStore (*Store, OutError);
  }
  if (auto *Gep = llvm::dyn_cast<llvm::GetElementPtrInst> (&Inst)) {
    return TranslateGep (*Gep, OutError);
  }
  if (auto *Call = llvm::dyn_cast<llvm::CallBase> (&Inst)) {
    return TranslateCall (*Call, OutError);
  }

  if (auto *Un = llvm::dyn_cast<llvm::UnaryOperator> (&Inst)) {
    if (Un->getOpcode () == llvm::Instruction::FNeg) {
      mValues[Un] = AcNirVal::FromDef (nir_fneg (&mB, GetDef (Un->getOperand (0))));
      return true;
    }
  }

  if (auto *Bin = llvm::dyn_cast<llvm::BinaryOperator> (&Inst)) {
    nir_def *L = GetDef (Bin->getOperand (0));
    nir_def *R = GetDef (Bin->getOperand (1));
    if (L->bit_size != R->bit_size) {
      std::string              S;
      llvm::raw_string_ostream Os (S);
      Inst.print (Os);
      SetErr (OutError, "BinaryOperator bit_size mismatch (" + std::to_string (L->bit_size) + " vs " +
                          std::to_string (R->bit_size) + "): " + S);
      return false;
    }
    nir_def *D = nullptr;
    switch (Bin->getOpcode ()) {
      case llvm::Instruction::Add:
        D = nir_iadd (&mB, L, R);
        break;
      case llvm::Instruction::FAdd:
        D = nir_fadd (&mB, L, R);
        break;
      case llvm::Instruction::Sub:
        D = nir_isub (&mB, L, R);
        break;
      case llvm::Instruction::FSub:
        D = nir_fsub (&mB, L, R);
        break;
      case llvm::Instruction::Mul:
        D = nir_imul (&mB, L, R);
        break;
      case llvm::Instruction::FMul:
        D = nir_fmul (&mB, L, R);
        break;
      case llvm::Instruction::UDiv:
        D = nir_udiv (&mB, L, R);
        break;
      case llvm::Instruction::SDiv:
        D = nir_idiv (&mB, L, R);
        break;
      case llvm::Instruction::FDiv:
        D = nir_fdiv (&mB, L, R);
        break;
      case llvm::Instruction::URem:
        D = nir_umod (&mB, L, R);
        break;
      case llvm::Instruction::SRem:
        D = nir_irem (&mB, L, R);
        break;
      case llvm::Instruction::FRem:
        D = nir_frem (&mB, L, R);
        break;
      case llvm::Instruction::Shl:
        D = nir_ishl (&mB, L, (R->bit_size == 32u) ? R : nir_u2u32 (&mB, R));
        break;
      case llvm::Instruction::LShr:
        D = nir_ushr (&mB, L, (R->bit_size == 32u) ? R : nir_u2u32 (&mB, R));
        break;
      case llvm::Instruction::AShr:
        D = nir_ishr (&mB, L, (R->bit_size == 32u) ? R : nir_u2u32 (&mB, R));
        break;
      case llvm::Instruction::And:
        D = nir_iand (&mB, L, R);
        break;
      case llvm::Instruction::Or:
        D = nir_ior (&mB, L, R);
        break;
      case llvm::Instruction::Xor:
        D = nir_ixor (&mB, L, R);
        break;
      default:
        SetErr (OutError, "Unsupported LLVM BinaryOperator");
        return false;
    }
    mValues[Bin] = AcNirVal::FromDef (D);
    return true;
  }

  if (auto *ICmp = llvm::dyn_cast<llvm::ICmpInst> (&Inst)) {
    nir_def *L = GetDef (ICmp->getOperand (0));
    nir_def *R = GetDef (ICmp->getOperand (1));
    nir_def *D = nullptr;
    switch (ICmp->getPredicate ()) {
      case llvm::CmpInst::ICMP_EQ:
        D = nir_ieq (&mB, L, R);
        break;
      case llvm::CmpInst::ICMP_NE:
        D = nir_ine (&mB, L, R);
        break;
      case llvm::CmpInst::ICMP_UGT:
        D = nir_ult (&mB, R, L);
        break;
      case llvm::CmpInst::ICMP_UGE:
        D = nir_uge (&mB, L, R);
        break;
      case llvm::CmpInst::ICMP_ULT:
        D = nir_ult (&mB, L, R);
        break;
      case llvm::CmpInst::ICMP_ULE:
        D = nir_uge (&mB, R, L);
        break;
      case llvm::CmpInst::ICMP_SGT:
        D = nir_ilt (&mB, R, L);
        break;
      case llvm::CmpInst::ICMP_SGE:
        D = nir_ige (&mB, L, R);
        break;
      case llvm::CmpInst::ICMP_SLT:
        D = nir_ilt (&mB, L, R);
        break;
      case llvm::CmpInst::ICMP_SLE:
        D = nir_ige (&mB, R, L);
        break;
      default:
        SetErr (OutError, "Unsupported ICmp predicate");
        return false;
    }
    mValues[ICmp] = AcNirVal::FromDef (D);
    return true;
  }

  if (auto *FCmp = llvm::dyn_cast<llvm::FCmpInst> (&Inst)) {
    nir_def *L = GetDef (FCmp->getOperand (0));
    nir_def *R = GetDef (FCmp->getOperand (1));
    nir_def *D = nullptr;
    switch (FCmp->getPredicate ()) {
      case llvm::CmpInst::FCMP_FALSE:
        D = nir_imm_bool (&mB, false);
        break;
      case llvm::CmpInst::FCMP_TRUE:
        D = nir_imm_bool (&mB, true);
        break;
      case llvm::CmpInst::FCMP_OEQ:
      case llvm::CmpInst::FCMP_UEQ:
        D = nir_feq (&mB, L, R);
        break;
      case llvm::CmpInst::FCMP_ONE:
      case llvm::CmpInst::FCMP_UNE:
        D = nir_fneu (&mB, L, R);
        break;
      case llvm::CmpInst::FCMP_OGT:
      case llvm::CmpInst::FCMP_UGT:
        D = nir_flt (&mB, R, L);
        break;
      case llvm::CmpInst::FCMP_OGE:
      case llvm::CmpInst::FCMP_UGE:
        D = nir_fge (&mB, L, R);
        break;
      case llvm::CmpInst::FCMP_OLT:
      case llvm::CmpInst::FCMP_ULT:
        D = nir_flt (&mB, L, R);
        break;
      case llvm::CmpInst::FCMP_OLE:
      case llvm::CmpInst::FCMP_ULE:
        D = nir_fge (&mB, R, L);
        break;
      case llvm::CmpInst::FCMP_ORD:
        D = nir_iand (&mB, nir_feq (&mB, L, L), nir_feq (&mB, R, R));
        break;
      case llvm::CmpInst::FCMP_UNO:
        D = nir_ior (&mB, nir_fneu (&mB, L, L), nir_fneu (&mB, R, R));
        break;
      default:
        SetErr (OutError, "Unsupported FCmp predicate");
        return false;
    }
    mValues[FCmp] = AcNirVal::FromDef (D);
    return true;
  }

  if (auto *Sel = llvm::dyn_cast<llvm::SelectInst> (&Inst)) {
    nir_def *Cond = GetDef (Sel->getCondition ());
    nir_def *T    = GetDef (Sel->getTrueValue ());
    nir_def *F    = GetDef (Sel->getFalseValue ());
    if ((Cond->num_components == 1u) && (T->num_components > 1u)) {
      nir_def *C[4] = {Cond, Cond, Cond, Cond};
      Cond          = nir_vec (&mB, C, T->num_components);
    }
    nir_def *Res = nir_bcsel (&mB, Cond, T, F);
    mValues[Sel] = AcNirVal::FromDef (Res);
    if (Sel->getType ()->isPointerTy ()) {
      AcPtrInfo Pi = ResolvePtr (Sel->getTrueValue ());
      Pi.OffsetDef = Res;
      mPtrs[Sel]   = Pi;
    }
    return true;
  }

  if (auto *Cast = llvm::dyn_cast<llvm::CastInst> (&Inst)) {
    llvm::Value *SrcV    = Cast->getOperand (0);
    unsigned     DstBits = LlvmScalarBitSize (Cast->getType ());
    switch (Cast->getOpcode ()) {
      case llvm::Instruction::BitCast: {
        if (Cast->getType ()->isPointerTy () && SrcV->getType ()->isPointerTy ()) {
          mPtrs[Cast]   = ResolvePtr (SrcV);
          mValues[Cast] = GetVal (SrcV);
          return true;
        }
        nir_def *Src     = GetDef (SrcV);
        unsigned DstComp = LlvmNumComponents (Cast->getType ());
        if ((Src->num_components == DstComp) && (Src->bit_size == DstBits)) {
          mValues[Cast] = AcNirVal::FromDef (Src);
        } else {
          mValues[Cast] = AcNirVal::FromDef (nir_bitcast_vector (&mB, Src, DstBits));
        }
        return true;
      }
      case llvm::Instruction::AddrSpaceCast: {
        mPtrs[Cast]   = ResolvePtr (SrcV);
        mValues[Cast] = GetVal (SrcV);
        return true;
      }
      case llvm::Instruction::Trunc: {
        nir_def *Src  = GetDef (SrcV);
        mValues[Cast] = AcNirVal::FromDef ((DstBits == 1u) ? nir_i2b (&mB, nir_iand_imm (&mB, Src, 1u))
                                                           : nir_u2uN (&mB, Src, DstBits));
        return true;
      }
      case llvm::Instruction::ZExt: {
        nir_def *Src = GetDef (SrcV);
        mValues[Cast] =
          AcNirVal::FromDef ((Src->bit_size == 1u) ? nir_b2iN (&mB, Src, DstBits) : nir_u2uN (&mB, Src, DstBits));
        return true;
      }
      case llvm::Instruction::SExt: {
        nir_def *Src = GetDef (SrcV);
        if (Src->bit_size == 1u) {
          mValues[Cast] = AcNirVal::FromDef (
            nir_bcsel (&mB, Src, nir_imm_intN_t (&mB, ~uint64_t (0), DstBits), nir_imm_intN_t (&mB, 0, DstBits)));
        } else {
          mValues[Cast] = AcNirVal::FromDef (nir_i2iN (&mB, Src, DstBits));
        }
        return true;
      }
      case llvm::Instruction::FPTrunc:
      case llvm::Instruction::FPExt: {
        mValues[Cast] = AcNirVal::FromDef (nir_f2fN (&mB, GetDef (SrcV), DstBits));
        return true;
      }
      case llvm::Instruction::FPToUI: {
        mValues[Cast] = AcNirVal::FromDef (nir_f2uN (&mB, GetDef (SrcV), DstBits));
        return true;
      }
      case llvm::Instruction::FPToSI: {
        mValues[Cast] = AcNirVal::FromDef (nir_f2iN (&mB, GetDef (SrcV), DstBits));
        return true;
      }
      case llvm::Instruction::UIToFP: {
        nir_def *Src = GetDef (SrcV);
        mValues[Cast] =
          AcNirVal::FromDef ((Src->bit_size == 1u) ? nir_b2fN (&mB, Src, DstBits) : nir_u2fN (&mB, Src, DstBits));
        return true;
      }
      case llvm::Instruction::SIToFP: {
        nir_def *Src  = GetDef (SrcV);
        mValues[Cast] = AcNirVal::FromDef ((Src->bit_size == 1u) ? nir_fneg (&mB, nir_b2fN (&mB, Src, DstBits))
                                                                 : nir_i2fN (&mB, Src, DstBits));
        return true;
      }
      case llvm::Instruction::PtrToInt: {
        AcPtrInfo Pi  = ResolvePtr (SrcV);
        nir_def  *Src = (Pi.OffsetDef != nullptr) ? Pi.OffsetDef : nir_imm_int64 (&mB, 0);
        mValues[Cast] = AcNirVal::FromDef ((Src->bit_size == DstBits) ? Src : nir_u2uN (&mB, Src, DstBits));
        return true;
      }
      case llvm::Instruction::IntToPtr: {
        nir_def  *Src = GetDef (SrcV);
        nir_def  *A64 = (Src->bit_size == 64u) ? Src : nir_u2u64 (&mB, Src);
        AcPtrInfo Pi;
        Pi.Space      = AcPtrSpace::Global64;
        Pi.OffsetDef  = A64;
        mPtrs[Cast]   = Pi;
        mValues[Cast] = AcNirVal::FromDef (A64);
        return true;
      }
      default:
        SetErr (OutError, "Unsupported CastInst");
        return false;
    }
  }

  if (auto *EE = llvm::dyn_cast<llvm::ExtractElementInst> (&Inst)) {
    nir_def *Vec = GetDef (EE->getVectorOperand ());
    if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (EE->getIndexOperand ())) {
      unsigned Idx = static_cast<unsigned> (Ci->getZExtValue ());
      if (Idx < Vec->num_components) {
        mValues[EE] = AcNirVal::FromDef (nir_channel (&mB, Vec, Idx));
        return true;
      }
      mValues[EE] = AcNirVal::FromDef (nir_imm_zero (&mB, 1u, Vec->bit_size));
      return true;
    }
    nir_def *DynIdx = GetDef (EE->getIndexOperand ());
    mValues[EE]     = AcNirVal::FromDef (nir_vector_extract (&mB, Vec, DynIdx));
    return true;
  }

  if (auto *IE = llvm::dyn_cast<llvm::InsertElementInst> (&Inst)) {
    nir_def *Vec = GetDef (IE->getOperand (0));
    nir_def *Val = GetDef (IE->getOperand (1));
    if (auto *Ci = llvm::dyn_cast<llvm::ConstantInt> (IE->getOperand (2))) {
      unsigned Idx = static_cast<unsigned> (Ci->getZExtValue ());
      mValues[IE]  = AcNirVal::FromDef (nir_vector_insert_imm (&mB, Vec, Val, Idx));
      return true;
    }
    nir_def *DynIdx = GetDef (IE->getOperand (2));
    mValues[IE]     = AcNirVal::FromDef (nir_vector_insert (&mB, Vec, Val, DynIdx));
    return true;
  }

  if (auto *SV = llvm::dyn_cast<llvm::ShuffleVectorInst> (&Inst)) {
    nir_def *V0   = GetDef (SV->getOperand (0));
    nir_def *V1   = GetDef (SV->getOperand (1));
    unsigned N0   = V0->num_components;
    auto     Mask = SV->getShuffleMask ();
    unsigned OutN = static_cast<unsigned> (Mask.size ());
    if (OutN <= 4u) {
      nir_def *Comps[4] = {};
      for (unsigned i = 0; i < OutN; ++i) {
        int M = Mask[i];
        if (M < 0) {
          Comps[i] = nir_imm_zero (&mB, 1u, V0->bit_size);
        } else if (static_cast<unsigned> (M) < N0) {
          Comps[i] = nir_channel (&mB, V0, static_cast<unsigned> (M));
        } else if (static_cast<unsigned> (M) - N0 < V1->num_components) {
          Comps[i] = nir_channel (&mB, V1, static_cast<unsigned> (M) - N0);
        } else {
          Comps[i] = nir_imm_zero (&mB, 1u, V0->bit_size);
        }
      }
      mValues[SV] = AcNirVal::FromDef ((OutN == 1u) ? Comps[0] : nir_vec (&mB, Comps, OutN));
      return true;
    }
    SetErr (OutError, "ShuffleVector with >4 output lanes not yet supported");
    return false;
  }

  if (auto *EV = llvm::dyn_cast<llvm::ExtractValueInst> (&Inst)) {
    AcNirVal Cur = GetVal (EV->getAggregateOperand ());
    for (unsigned Idx : EV->indices ()) {
      if (Idx < Cur.Fields.size ()) {
        Cur = Cur.Fields[Idx];
      } else {
        Cur = EmitConstant (llvm::Constant::getNullValue (EV->getType ()));
        break;
      }
    }
    mValues[EV] = std::move (Cur);
    return true;
  }

  if (auto *IV = llvm::dyn_cast<llvm::InsertValueInst> (&Inst)) {
    AcNirVal Agg = GetVal (IV->getAggregateOperand ());
    AcNirVal Val = GetVal (IV->getInsertedValueOperand ());
    // Recursive index insertion.
    AcNirVal *Cur = &Agg;
    for (unsigned Idx : IV->indices ()) {
      if (Cur->Fields.size () <= Idx) {
        Cur->Fields.resize (Idx + 1u);
      }
      Cur = &Cur->Fields[Idx];
    }
    *Cur        = std::move (Val);
    mValues[IV] = std::move (Agg);
    return true;
  }

  if (auto *Freeze = llvm::dyn_cast<llvm::FreezeInst> (&Inst)) {
    mValues[Freeze] = GetVal (Freeze->getOperand (0));
    return true;
  }

  SetErr (OutError, std::string ("Unsupported LLVM instruction: ") + Inst.getOpcodeName ());
  return false;
}

bool
AirToNirTranslator::EmitReturnStores (llvm::Value *RetVal, std::string *OutError)
{
  (void)OutError;
  if ((RetVal == nullptr) || mOutputVars.empty ()) {
    return true;
  }

  AcNirVal Val = GetVal (RetVal);

  auto StoreOut = [&] (nir_variable *Var, const AcNirVal &FieldVal) {
    if ((Var == nullptr) || (FieldVal.Def == nullptr)) {
      return;
    }
    nir_def         *D         = FieldVal.Def;
    const glsl_type *VarTy     = Var->type;
    unsigned         WantComps = glsl_get_vector_elements (VarTy);
    unsigned         WantBits  = glsl_base_type_bit_size (glsl_get_base_type (VarTy));
    if (D->bit_size != WantBits) {
      if (glsl_base_type_is_float (glsl_get_base_type (VarTy))) {
        D = nir_f2fN (&mB, D, WantBits);
      } else if (D->bit_size == 1u) {
        D = nir_b2iN (&mB, D, WantBits);
      } else {
        D = nir_u2uN (&mB, D, WantBits);
      }
    }
    D = ResizeVec (D, WantComps);
    nir_store_var (&mB, Var, D, (1u << WantComps) - 1u);
  };

  if (Val.IsAggregate ()) {
    for (size_t i = 0; i < mOutputVars.size () && i < Val.Fields.size (); ++i) {
      StoreOut (mOutputVars[i], Val.Fields[i]);
    }
  } else if (!mOutputVars.empty ()) {
    StoreOut (mOutputVars[0], Val);
  }
  return true;
}

bool
AirToNirTranslator::TranslateTerminator (llvm::Instruction *Term, llvm::BasicBlock *Bb, nir_block *NirBb,
                                         std::string *OutError)
{
  if (auto *Ret = llvm::dyn_cast<llvm::ReturnInst> (Term)) {
    if (!EmitReturnStores (Ret->getReturnValue (), OutError)) {
      return false;
    }
    nir_goto (&mB, mImpl->end_block);
    return true;
  }

  if (auto *Ubr = llvm::dyn_cast<llvm::UncondBrInst> (Term)) {
    llvm::BasicBlock *Dst   = Ubr->getSuccessor ();
    mEdgePredMap[{Bb, Dst}] = NirBb;
    nir_goto (&mB, mBlockMap[Dst]);
    return true;
  }

  if (auto *Cbr = llvm::dyn_cast<llvm::CondBrInst> (Term)) {
    llvm::BasicBlock *TrueBb  = Cbr->getSuccessor (0);
    llvm::BasicBlock *FalseBb = Cbr->getSuccessor (1);
    if (TrueBb == FalseBb) {
      mEdgePredMap[{Bb, TrueBb}] = NirBb;
      nir_goto (&mB, mBlockMap[TrueBb]);
      return true;
    }
    nir_def *Cond               = GetDef (Cbr->getCondition ());
    mEdgePredMap[{Bb, TrueBb}]  = NirBb;
    mEdgePredMap[{Bb, FalseBb}] = NirBb;
    nir_goto_if (&mB, mBlockMap[TrueBb], Cond, mBlockMap[FalseBb]);
    return true;
  }

  if (auto *Sw = llvm::dyn_cast<llvm::SwitchInst> (Term)) {
    nir_def          *Sel       = GetDef (Sw->getCondition ());
    nir_block        *CurNirBlk = NirBb;
    llvm::BasicBlock *DefBb     = Sw->getDefaultDest ();

    // Group case values by destination block so each destination has a single incoming edge.
    std::map<llvm::BasicBlock *, std::vector<uint64_t>> CasesByDest;
    for (auto &Case : Sw->cases ()) {
      if (Case.getCaseSuccessor () != DefBb) {
        CasesByDest[Case.getCaseSuccessor ()].push_back (Case.getCaseValue ()->getZExtValue ());
      }
    }

    for (auto &[DestBb, CaseVals] : CasesByDest) {
      nir_def *Cond = nir_imm_false (&mB);
      for (uint64_t V : CaseVals) {
        Cond = nir_ior (&mB, Cond, nir_ieq_imm (&mB, Sel, V));
      }
      nir_block *NextCheck       = NewUnstructuredBlock ();
      mEdgePredMap[{Bb, DestBb}] = CurNirBlk;
      nir_goto_if (&mB, mBlockMap[DestBb], Cond, NextCheck);
      CurNirBlk = NextCheck;
      mB.cursor = nir_after_block (CurNirBlk);
    }

    mEdgePredMap[{Bb, DefBb}] = CurNirBlk;
    nir_goto (&mB, mBlockMap[DefBb]);
    return true;
  }

  if (llvm::isa<llvm::UnreachableInst> (Term)) {
    nir_goto (&mB, mImpl->end_block);
    return true;
  }

  SetErr (OutError, std::string ("Unsupported terminator: ") + Term->getOpcodeName ());
  return false;
}

bool
AirToNirTranslator::TranslateBlock (llvm::BasicBlock *Bb, nir_block *NirBb, std::string *OutError)
{
  mB.cursor = nir_after_block (NirBb);
  for (llvm::Instruction &Inst : *Bb) {
    if (Inst.isTerminator ()) {
      return TranslateTerminator (&Inst, Bb, NirBb, OutError);
    }
    if (!TranslateInstruction (Inst, OutError)) {
      return false;
    }
  }
  return true;
}

bool
AirToNirTranslator::PopulatePhis (std::string *OutError)
{
  (void)OutError;
  for (const auto &Item : mPendingPhis) {
    llvm::PHINode *Phi = Item.LlvmPhi;
    for (unsigned i = 0; i < Phi->getNumIncomingValues (); ++i) {
      llvm::BasicBlock *PredBb  = Phi->getIncomingBlock (i);
      llvm::Value      *InVal   = Phi->getIncomingValue (i);
      auto              EdgeIt  = mEdgePredMap.find ({PredBb, Item.OwnerBb});
      nir_block        *NirPred = (EdgeIt != mEdgePredMap.end ()) ? EdgeIt->second : mBlockMap[PredBb];
      if (NirPred == nullptr) {
        continue;
      }

      nir_def *Def = nullptr;
      auto     Vit = mValues.find (InVal);
      if ((Vit != mValues.end ()) && (Vit->second.Def != nullptr)) {
        Def = Vit->second.Def;
      } else {
        // Materialize constants at the end of the predecessor block (just before its jump).
        mB.cursor = nir_before_instr (nir_block_last_instr (NirPred));
        Def       = GetDef (InVal);
      }

      // Match component count / bit size with phi destination.
      if (Def->bit_size != Item.NirPhi->def.bit_size) {
        mB.cursor = nir_before_instr (nir_block_last_instr (NirPred));
        Def       = nir_u2uN (&mB, Def, Item.NirPhi->def.bit_size);
      }
      nir_phi_src *PhiSrc = nir_phi_instr_add_src (Item.NirPhi, NirPred, Def);
      list_addtail (&PhiSrc->src.use_link, &Def->uses);
    }
  }
  return true;
}

bool
AirToNirTranslator::TranslateFunction (std::string *OutError)
{
  // Switch NIR function impl to unstructured mode so Mesa's nir_lower_goto_ifs handles any CFG!
  mImpl->structured = false;

  // Use the initial NIR start block as a clean prologue block for argument/input setup,
  // then jump into the LLVM entry block (guarantees LLVM entry block can even be a loop header).
  nir_block *Prologue = nir_start_block (mImpl);
  mB                  = nir_builder_at (nir_after_block (Prologue));

  InitShaderConstants ();
  if (!InitInputsAndOutputs (OutError)) {
    return false;
  }

  // Pre-create one nir_block per LLVM BasicBlock in RPO / module order.
  std::vector<llvm::BasicBlock *> OrderedBbs;
  OrderedBbs.reserve (mFn.size ());
  for (llvm::BasicBlock &Bb : mFn) {
    mBlockMap[&Bb] = NewUnstructuredBlock ();
    OrderedBbs.push_back (&Bb);
  }

  if (OrderedBbs.empty ()) {
    nir_goto (&mB, mImpl->end_block);
    return true;
  }

  // Jump from prologue into LLVM entry block.
  nir_goto (&mB, mBlockMap[OrderedBbs[0]]);

  // Emit all blocks in reverse postorder so SSA definitions precede uses in acyclic regions.
  std::vector<llvm::BasicBlock *>                      Rpo;
  std::unordered_map<llvm::BasicBlock *, bool>         Visited;
  std::vector<std::pair<llvm::BasicBlock *, unsigned>> Stack;
  Stack.push_back ({OrderedBbs[0], 0u});
  Visited[OrderedBbs[0]] = true;
  while (!Stack.empty ()) {
    auto &[Cur, NextIdx]    = Stack.back ();
    llvm::Instruction *Term = Cur->getTerminator ();
    if ((Term != nullptr) && (NextIdx < Term->getNumSuccessors ())) {
      llvm::BasicBlock *Succ = Term->getSuccessor (NextIdx++);
      if (!Visited[Succ]) {
        Visited[Succ] = true;
        Stack.push_back ({Succ, 0u});
      }
    } else {
      Rpo.push_back (Cur);
      Stack.pop_back ();
    }
  }
  std::reverse (Rpo.begin (), Rpo.end ());

  for (llvm::BasicBlock *Bb : Rpo) {
    if (!TranslateBlock (Bb, mBlockMap[Bb], OutError)) {
      return false;
    }
  }

  // Remove any unreachable LLVM blocks that were never emitted so nir_lower_goto_ifs sees only live blocks.
  for (llvm::BasicBlock *Bb : OrderedBbs) {
    if (!Visited[Bb]) {
      nir_block *Dead = mBlockMap[Bb];
      exec_node_remove (&Dead->cf_node.node);
    }
  }

  if (!PopulatePhis (OutError)) {
    return false;
  }

  // Let Mesa's battle-tested CFG structurizer convert unstructured goto/goto_if into structured NIR!
  nir_lower_goto_ifs (mSh);

  // Clean up local alloca variables and optimize SSA before handing off to ir3.
  NIR_PASS (_, mSh, nir_lower_global_vars_to_local);
  NIR_PASS (_, mSh, nir_lower_vars_to_ssa);
  NIR_PASS (_, mSh, nir_opt_copy_prop);
  NIR_PASS (_, mSh, nir_opt_dce);

  return true;
}

nir_shader *
AirToNirTranslator::Run (std::string *OutError)
{
  const auto &Bindings  = mAirMod.GetBindings ();
  mSh                   = nir_shader_create (nullptr, ToMesaStage (Bindings.Stage), mNirOptions);
  mSh->info.name        = ralloc_strdup (mSh, Bindings.EntryName.c_str ());
  nir_function *MainFn  = nir_function_create (mSh, "main");
  MainFn->is_entrypoint = true;
  mImpl                 = nir_function_impl_create (MainFn);

  if (!TranslateFunction (OutError)) {
    ralloc_free (mSh);
    return nullptr;
  }

  if (mOpts.ValidateNir) {
    nir_validate_shader (mSh, "AcAirToNir");
  }

  return mSh;
}

} // namespace

nir_shader *
TranslateAirToNir (AcAirModule &AirMod, const nir_shader_compiler_options *NirOptions, const AcAirToNirOptions &Options,
                   std::string *OutError)
{
  if ((AirMod.GetModule () == nullptr) || (AirMod.GetEntryFunction () == nullptr)) {
    SetErr (OutError, "AcAirModule is not loaded");
    return nullptr;
  }
  AirToNirTranslator Translator (AirMod, NirOptions, Options);
  return Translator.Run (OutError);
}

} // namespace AcAdreno
