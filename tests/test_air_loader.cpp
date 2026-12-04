/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include "compiler/air/AcAirModule.h"
#include "compiler/mtlb/AcMetallib.h"

namespace {

// Compiles synthetic LLVM IR text to in-memory bitcode bytes for hermetic testing.
bool
AssembleIrToBitcode (const char *IrText, std::vector<uint8_t> &OutBc)
{
  llvm::LLVMContext  Ctx;
  llvm::SMDiagnostic Err;
  auto               Mod = llvm::parseAssemblyString (IrText, Err, Ctx);
  if (!Mod) {
    Err.print ("test_air_loader", llvm::errs ());
    return false;
  }
  llvm::SmallVector<char, 4096> Buf;
  llvm::raw_svector_ostream     Os (Buf);
  llvm::WriteBitcodeToFile (*Mod, Os);
  OutBc.assign (reinterpret_cast<const uint8_t *> (Buf.data ()),
                reinterpret_cast<const uint8_t *> (Buf.data () + Buf.size ()));
  return true;
}

bool
TestSyntheticAirPreprocess ()
{
  // Synthetic AIR fragment shader with:
  // - an internal fastcc helper function that must be force-inlined
  // - an embedded constexpr sampler (@__air_sampler_state)
  // - a function constant initializer (.MTL_FC_INIT_7_b) + static_init ctor
  static const char kSyntheticIr[] = R"IR(
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
@fc_enabled = internal unnamed_addr addrspace(2) global i8 undef, align 1
@fc_enabled.MTL_FC_INIT_7_b = internal unnamed_addr addrspace(2) externally_initialized constant i8 undef, section "air.fc_initializer", align 1
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @static_init, ptr null }]

declare i8 @air.normalize_function_constant_predicate.i8(i8)
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

define internal void @static_init() section "air.static_init" {
  %v = load i8, ptr addrspace(2) @fc_enabled.MTL_FC_INIT_7_b, align 1
  %n = call i8 @air.normalize_function_constant_predicate.i8(i8 %v)
  store i8 %n, ptr addrspace(2) @fc_enabled, align 1
  ret void
}

define internal fastcc <4 x float> @helper_tint(<4 x float> %c) {
  %r = fmul <4 x float> %c, <float 0.5, float 0.5, float 0.5, float 1.0>
  ret <4 x float> %r
}

define <4 x float> @synthetic_fs(<4 x float> %pos, <2 x float> %uv, ptr addrspace(1) %tex) {
entry:
  %flag = load i8, ptr addrspace(2) @fc_enabled, align 1
  %cond = icmp ne i8 %flag, 0
  br i1 %cond, label %tinted, label %plain

tinted:
  %s1 = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %c1 = extractvalue { <4 x float>, i8 } %s1, 0
  %t1 = call fastcc <4 x float> @helper_tint(<4 x float> %c1)
  ret <4 x float> %t1

plain:
  ret <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>
}

!air.fragment = !{!0}
!air.sampler_states = !{!6}
!0 = !{ptr @synthetic_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !7}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!5 = !{i32 1, !"air.fragment_input", !"user(texcoord)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!7 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!6 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
)IR";

  std::vector<uint8_t> Bc;
  if (!AssembleIrToBitcode (kSyntheticIr, Bc)) {
    fprintf (stderr, "FAIL: could not assemble synthetic AIR IR\n");
    return false;
  }

  // Case A: function constant 7 = 1 (tinted path survives, helper_tint inlined!)
  AcAdreno::AcFunctionConstantMap FcTrue;
  FcTrue[7] = {7u, {1u}};

  AcAdreno::AcAirModule ModTrue;
  std::string           Err;
  if (!ModTrue.LoadAndPreprocess (Bc.data (), Bc.size (), "synthetic_fs", &FcTrue, &Err)) {
    fprintf (stderr, "FAIL: synthetic_fs (fc=1) failed: %s\n", Err.c_str ());
    return false;
  }
  if (ModTrue.CountRemainingInternalCalls () != 0u) {
    fprintf (stderr, "FAIL: synthetic_fs still has %zu internal calls\n", ModTrue.CountRemainingInternalCalls ());
    return false;
  }
  const auto &B = ModTrue.GetBindings ();
  if ((B.Stage != AcAdreno::AcShaderStage::Fragment) || (B.EmbeddedSamplers.size () != 1u) ||
      (B.EmbeddedSamplers[0].MagFilter != AcAdreno::AcSamplerFilter::Linear) ||
      (B.EmbeddedSamplers[0].SAddress != AcAdreno::AcSamplerAddressMode::ClampToEdge) ||
      !B.EmbeddedSamplers[0].NormalizedCoords) {
    fprintf (stderr, "FAIL: unexpected binding/sampler decode for synthetic_fs\n");
    return false;
  }
  if (ModTrue.GetEntryFunction ()->size () != 1u) {
    fprintf (stderr, "FAIL: expected constant branch folding to 1 basic block, got %zu\n",
             ModTrue.GetEntryFunction ()->size ());
    return false;
  }

  // Case B: function constant 7 = 0 (plain path survives, texture sample eliminated!)
  AcAdreno::AcAirModule ModFalse;
  if (!ModFalse.LoadAndPreprocess (Bc.data (), Bc.size (), "synthetic_fs", nullptr, &Err)) {
    fprintf (stderr, "FAIL: synthetic_fs (fc=0) failed: %s\n", Err.c_str ());
    return false;
  }
  if (ModFalse.GetEntryFunction ()->size () != 1u) {
    fprintf (stderr, "FAIL: expected fc=0 branch fold to 1 basic block, got %zu\n",
             ModFalse.GetEntryFunction ()->size ());
    return false;
  }

  printf ("PASS: synthetic AIR preprocess (FC specialization, static_init, force-inline, constexpr sampler)\n");
  return true;
}

bool
TestMetallibFile (const std::string &Path)
{
  AcAdreno::AcMetallibArchive Archive;
  std::string                 Err;
  if (!Archive.LoadFile (Path, &Err)) {
    fprintf (stderr, "FAIL: LoadFile(%s): %s\n", Path.c_str (), Err.c_str ());
    return false;
  }

  size_t Tested = 0;
  for (const auto &Fn : Archive.GetFunctions ()) {
    if ((Fn.Type != AcAdreno::AcMetallibFunctionType::Vertex) &&
        (Fn.Type != AcAdreno::AcMetallibFunctionType::Fragment) &&
        (Fn.Type != AcAdreno::AcMetallibFunctionType::Kernel)) {
      continue;
    }

    const uint8_t *BcData = nullptr;
    size_t         BcSize = 0;
    if (!Archive.GetBitcode (Fn, &BcData, &BcSize)) {
      fprintf (stderr, "FAIL: GetBitcode(%s) failed\n", Fn.Name.c_str ());
      return false;
    }

    AcAdreno::AcAirModule AirMod;
    if (!AirMod.LoadAndPreprocess (BcData, BcSize, Fn.Name, nullptr, &Err)) {
      fprintf (stderr, "FAIL: LoadAndPreprocess(%s): %s\n", Fn.Name.c_str (), Err.c_str ());
      return false;
    }

    size_t RemCalls = AirMod.CountRemainingInternalCalls ();
    if (RemCalls != 0u) {
      fprintf (stderr, "FAIL: %s has %zu remaining internal calls\n", Fn.Name.c_str (), RemCalls);
      return false;
    }
    ++Tested;
  }

  printf ("PASS: %s -> %zu stage functions loaded, specialized, and force-inlined (0 remaining calls)\n", Path.c_str (),
          Tested);
  return Tested > 0u;
}

} // namespace

int
main (int argc, char **argv)
{
  if (!TestSyntheticAirPreprocess ()) {
    return 1;
  }

  // Optional external metallib paths passed as CLI args for offline regression.
  for (int i = 1; i < argc; ++i) {
    if (!TestMetallibFile (argv[i])) {
      return 1;
    }
  }

  return 0;
}
