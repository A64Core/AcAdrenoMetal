/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#if defined(__linux__)
#include <execinfo.h>
#include <unistd.h>
#endif

#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include "compiler/ir3/AcIr3Compiler.h"
#include "compiler/mtlb/AcMetallib.h"

namespace {

bool
AssembleIr (const char *IrText, std::vector<uint8_t> &OutBc)
{
  llvm::LLVMContext  Ctx;
  llvm::SMDiagnostic Err;
  auto               Mod = llvm::parseAssemblyString (IrText, Err, Ctx);
  if (!Mod) {
    Err.print ("test_air_to_ir3", llvm::errs ());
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
RunSyntheticTests (AcAdreno::AcIr3Compiler &Compiler)
{
  // 1. Compute kernel: out[gid] = in[gid] * 2.0f + c (with loop accumulation to test CFG structurization!)
  static const char kComputeIr[] = R"IR(
define void @vec_scale_add(ptr addrspace(1) %inBuf, ptr addrspace(1) %outBuf, ptr addrspace(2) %params, i32 %gid) {
entry:
  %idx64 = zext i32 %gid to i64
  %inPtr = getelementptr inbounds float, ptr addrspace(1) %inBuf, i64 %idx64
  %v0 = load float, ptr addrspace(1) %inPtr, align 4
  %bias = load float, ptr addrspace(2) %params, align 4
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i_next, %loop ]
  %acc = phi float [ %v0, %entry ], [ %acc_next, %loop ]
  %mul = fmul float %acc, 2.0
  %acc_next = fadd float %mul, %bias
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, 4
  br i1 %done, label %exit, label %loop

exit:
  %outPtr = getelementptr inbounds float, ptr addrspace(1) %outBuf, i64 %idx64
  store float %acc_next, ptr addrspace(1) %outPtr, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @vec_scale_add, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
)IR";

  // 2. Vertex shader: reads position + uv from constant buffer using vertex_id
  static const char kVertexIr[] = R"IR(
define <{ <4 x float>, <2 x float> }> @quad_vs(ptr addrspace(2) %verts, i32 %vid) {
entry:
  %idx64 = zext i32 %vid to i64
  %p = getelementptr inbounds <4 x float>, ptr addrspace(2) %verts, i64 %idx64
  %v = load <4 x float>, ptr addrspace(2) %p, align 16
  %x = extractelement <4 x float> %v, i32 0
  %y = extractelement <4 x float> %v, i32 1
  %u = extractelement <4 x float> %v, i32 2
  %w = extractelement <4 x float> %v, i32 3
  %pos0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %pos1 = insertelement <4 x float> %pos0, float %y, i32 1
  %uv0 = insertelement <2 x float> undef, float %u, i32 0
  %uv1 = insertelement <2 x float> %uv0, float %w, i32 1
  %r0 = insertvalue <{ <4 x float>, <2 x float> }> undef, <4 x float> %pos1, 0
  %r1 = insertvalue <{ <4 x float>, <2 x float> }> %r0, <2 x float> %uv1, 1
  ret <{ <4 x float>, <2 x float> }> %r1
}

!air.vertex = !{!0}
!0 = !{ptr @quad_vs, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4"}
!3 = !{!"air.vertex_output", !"user(texcoord)", !"air.arg_type_name", !"float2"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2}
!6 = !{i32 1, !"air.vertex_id", !"air.arg_type_name", !"uint"}
)IR";

  // 3. Fragment shader: samples texture2d using embedded constexpr sampler + math intrinsics
  static const char kFragmentIr[] = R"IR(
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare <4 x half> @air.convert.f.v4f16.f.v4f32(<4 x float>)

define <4 x half> @quad_fs(<4 x float> %pos, <2 x float> %uv, ptr addrspace(1) %tex) {
entry:
  %s = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %s, 0
  %h = call <4 x half> @air.convert.f.v4f16.f.v4f32(<4 x float> %c)
  ret <4 x half> %h
}

!air.fragment = !{!0}
!air.sampler_states = !{!6}
!0 = !{ptr @quad_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!3 = !{!4, !5, !7}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"user(texcoord)", !"air.center", !"air.perspective"}
!7 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>"}
!6 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
)IR";

  // 4. Compute shader exercising AIR 2.9 read_sampler, atomics, pack/unpack, bit ops, and 16-bit shifts.
  static const char kAir29ComputeIr[] = R"IR(
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32)
declare i32 @air.min.u.i32(i32, i32)
declare <4 x float> @air.unpack.unorm4x8.v4f32(i32)
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
declare float @air.fast_ldexp.f32(float, i32)
declare float @air.fast_fmax3.f32(float, float, float)
declare float @air.fast_fmin3.f32(float, float, float)
declare float @air.fast_fmedian3.f32(float, float, float)
declare float @air.fast_exp10.f32(float)
declare float @air.fast_log10.f32(float)
declare float @air.fast_tanh.f32(float)
declare i32 @air.max3.s.i32(i32, i32, i32)
declare i32 @air.min3.u.i32(i32, i32, i32)
declare i32 @air.reverse_bits.i32(i32)
declare i32 @air.rotate.i32(i32, i32)
declare float @air.simd_sum.f32(float)

define void @air29_intrinsics_cs(ptr addrspace(1) %texIn, ptr addrspace(1) %texOut, ptr addrspace(1) %atomicBuf, <2 x i32> %gid) {
entry:
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %rd = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %texIn, ptr addrspace(2) %rs, <2 x i32> %gid, <2 x i32> zeroinitializer, i32 0, i32 1)
  %c0 = extractvalue { <4 x float>, i8 } %rd, 0
  %x = extractelement <2 x i32> %gid, i32 0
  %x16 = trunc i32 %x to i16
  %sh16 = lshr i16 %x16, 2
  %sh32 = zext i16 %sh16 to i32
  %mn = call i32 @air.min.u.i32(i32 %sh32, i32 255)
  %mx3 = call i32 @air.max3.s.i32(i32 %mn, i32 1, i32 42)
  %mn3 = call i32 @air.min3.u.i32(i32 %mx3, i32 100, i32 200)
  %rb = call i32 @air.reverse_bits.i32(i32 %mn3)
  %rt = call i32 @air.rotate.i32(i32 %rb, i32 3)
  %up = call <4 x float> @air.unpack.unorm4x8.v4f32(i32 %rt)
  %r0 = extractelement <4 x float> %up, i32 0
  %r1 = extractelement <4 x float> %up, i32 1
  %r2 = extractelement <4 x float> %up, i32 2
  %ld = call float @air.fast_ldexp.f32(float %r0, i32 1)
  %fx = call float @air.fast_fmax3.f32(float %ld, float %r1, float %r2)
  %fn = call float @air.fast_fmin3.f32(float %fx, float %r1, float 1.0)
  %fm = call float @air.fast_fmedian3.f32(float %fn, float %r0, float %r2)
  %e10 = call float @air.fast_exp10.f32(float %fm)
  %l10 = call float @air.fast_log10.f32(float %e10)
  %th = call float @air.fast_tanh.f32(float %l10)
  %sm = call float @air.simd_sum.f32(float %th)
  %c1 = insertelement <4 x float> %c0, float %sm, i32 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %texOut, <2 x i32> %gid, <4 x float> %c1, i32 0)
  %old = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %atomicBuf, i32 1, i32 0, i32 1, i1 true)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @air29_intrinsics_cs, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, access::read>"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, access::write>"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2"}
)IR";

  // 5. Half-precision vertex attribute & varying pair (verifies 32-bit VFD/VPC IO promotion + f16 conversion).
  const char *kHalfVertexIr = R"IR(
%HalfVsOut = type { <4 x float>, <4 x half> }

define %HalfVsOut @half_vs(<4 x float> %pos, <4 x half> %col) {
entry:
  %s0 = insertvalue %HalfVsOut undef, <4 x float> %pos, 0
  %s1 = insertvalue %HalfVsOut %s0, <4 x half> %col, 1
  ret %HalfVsOut %s1
}

!air.vertex = !{!0}
!0 = !{ptr @half_vs, !1, !2}
!1 = !{!3, !4}
!2 = !{!5, !6}
!3 = !{!"air.position", !"air.arg_type_name", !"float4"}
!4 = !{!"air.vertex_output", !"air.arg_name", !"col", !"air.arg_type_name", !"half4"}
!5 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4"}
!6 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"half4"}
)IR";

  const char *kHalfFragmentIr = R"IR(
define <4 x half> @half_fs(<4 x half> %col) {
entry:
  %c2 = fmul <4 x half> %col, <half 0xH3800, half 0xH3800, half 0xH3800, half 0xH3C00>
  ret <4 x half> %c2
}

!air.fragment = !{!0}
!0 = !{ptr @half_fs, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!4 = !{i32 0, !"air.fragment_input", !"air.arg_name", !"col", !"air.arg_type_name", !"half4", !"air.center", !"air.perspective"}
)IR";

  struct Case {
    const char *Name;
    const char *Ir;
  };
  const Case Cases[] = {
    {"vec_scale_add", kComputeIr}, {"quad_vs", kVertexIr},
    {"quad_fs", kFragmentIr},      {"air29_intrinsics_cs", kAir29ComputeIr},
    {"half_vs", kHalfVertexIr},    {"half_fs", kHalfFragmentIr},
  };

  for (const auto &C : Cases) {
    std::vector<uint8_t> Bc;
    if (!AssembleIr (C.Ir, Bc)) {
      return false;
    }
    AcAdreno::AcCompileOptions Opts;
    Opts.CaptureDisassembly = true;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (Bc.data (), Bc.size (), C.Name, nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic '%s': %s\n", C.Name, Err.c_str ());
      return false;
    }
    if (std::string (C.Name) == "quad_fs") {
      if (Out.IjRegId[0] == 0xFCu) {
        fprintf (stderr, "FAIL: quad_fs did not allocate IJ_PERSP_PIXEL barycentric register\n");
        return false;
      }
      bool FoundSmooth = false;
      for (const auto &In : Out.Inputs) {
        if (!In.SysVal && In.Bary && !In.Flat) {
          FoundSmooth = true;
        }
      }
      if (!FoundSmooth) {
        fprintf (stderr, "FAIL: quad_fs perspective varying was unexpectedly lowered as flat\n");
        return false;
      }
      if (Out.Disassembly.find ("bary.f") == std::string::npos) {
        fprintf (stderr, "FAIL: quad_fs disassembly missing bary.f:\n%s\n", Out.Disassembly.c_str ());
        return false;
      }
    }
    if (std::string (C.Name) == "half_vs") {
      for (const auto &In : Out.Inputs) {
        if (!In.SysVal && In.Half) {
          fprintf (stderr, "FAIL: half_vs vertex input must be 32-bit for A6xx VFD\n");
          return false;
        }
      }
      for (const auto &O : Out.Outputs) {
        if (O.Half) {
          fprintf (stderr, "FAIL: half_vs varying output must be 32-bit for A6xx VPC\n");
          return false;
        }
      }
    }
    printf ("PASS: synthetic %-14s -> %3zu dwords, fullreg=%u, halfreg=%u, constlen=%u\n", C.Name,
            Out.IsaDwords.size (), Out.FullRegCount, Out.HalfRegCount, Out.ConstLenVec4);
  }

  // 6. Visible/linked function reference resolution (custom_fn.MTL_VISIBLE_FN_REF) by EntryName and GroupName.
  static const char kCallerFsIr[] = R"IR(
declare <4 x float> @custom_fn.MTL_VISIBLE_FN_REF(<4 x float>)

define <4 x float> @linked_fs(<4 x float> %col) {
entry:
  %out = call <4 x float> @custom_fn.MTL_VISIBLE_FN_REF(<4 x float> %col)
  ret <4 x float> %out
}

!air.fragment = !{!0}
!0 = !{ptr @linked_fs, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.fragment_input", !"air.arg_name", !"col", !"air.arg_type_name", !"float4", !"air.center", !"air.perspective"}
)IR";

  static const char kCalleeDirectIr[] = R"IR(
define <4 x float> @custom_fn(<4 x float> %in) {
entry:
  %scaled = fmul <4 x float> %in, <float 0.5, float 0.5, float 0.5, float 1.0>
  ret <4 x float> %scaled
}
)IR";

  static const char kCalleeGroupIr[] = R"IR(
define <4 x float> @tint_kernel(<4 x float> %in) {
entry:
  %tinted = fadd <4 x float> %in, <float 0.1, float 0.2, float 0.3, float 0.0>
  ret <4 x float> %tinted
}
)IR";

  std::vector<uint8_t> CallerBc;
  std::vector<uint8_t> DirectBc;
  std::vector<uint8_t> GroupBc;
  if (!AssembleIr (kCallerFsIr, CallerBc) || !AssembleIr (kCalleeDirectIr, DirectBc) ||
      !AssembleIr (kCalleeGroupIr, GroupBc)) {
    return false;
  }

  {
    AcAdreno::AcCompileOptions      Opts;
    AcAdreno::AcLinkedFunctionInput Lf;
    Lf.BitcodeData = DirectBc.data ();
    Lf.BitcodeSize = DirectBc.size ();
    Lf.EntryName   = "custom_fn";
    Opts.LinkedFunctions.push_back (Lf);

    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (CallerBc.data (), CallerBc.size (), "linked_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic linked_fs (EntryName): %s\n", Err.c_str ());
      return false;
    }
    printf ("PASS: synthetic linked_fs (EntryName) -> %3zu dwords\n", Out.IsaDwords.size ());
  }

  {
    AcAdreno::AcCompileOptions      Opts;
    AcAdreno::AcLinkedFunctionInput Lf;
    Lf.BitcodeData = GroupBc.data ();
    Lf.BitcodeSize = GroupBc.size ();
    Lf.EntryName   = "tint_kernel";
    Lf.GroupName   = "custom_fn";
    Opts.LinkedFunctions.push_back (Lf);

    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (CallerBc.data (), CallerBc.size (), "linked_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic linked_fs (GroupName): %s\n", Err.c_str ());
      return false;
    }
    printf ("PASS: synthetic linked_fs (GroupName) -> %3zu dwords\n", Out.IsaDwords.size ());
  }

  {
    AcAdreno::AcCompileOptions Opts;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (Compiler.CompileAirBitcode (CallerBc.data (), CallerBc.size (), "linked_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic linked_fs unexpectedly succeeded without linked functions\n");
      return false;
    }
    if (Err.find ("Unresolved visible function 'custom_fn.MTL_VISIBLE_FN_REF'") == std::string::npos) {
      fprintf (stderr, "FAIL: unexpected unresolved visible function error: %s\n", Err.c_str ());
      return false;
    }
    printf ("PASS: synthetic linked_fs (missing diagnostic): %s\n", Err.c_str ());
  }

  static const char kTexReadOffsetIr[] = R"IR(
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x i32>, i8 } @air.read_texture_2d.v4u32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

define <4 x float> @tex_read_off_fs(ptr addrspace(1) %tex, <4 x float> %pos) {
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %fx = extractelement <4 x float> %pos, i32 0
  %fy = extractelement <4 x float> %pos, i32 1
  %ix = fptoui float %fx to i32
  %iy = fptoui float %fy to i32
  %c0 = insertelement <2 x i32> undef, i32 %ix, i32 0
  %c1 = insertelement <2 x i32> %c0, i32 %iy, i32 1
  %rd = call { <4 x i32>, i8 } @air.read_texture_2d.v4u32(ptr addrspace(1) %tex, ptr addrspace(2) %rs, <2 x i32> %c1, <2 x i32> <i32 2, i32 -1>, i32 0, i32 0)
  %px = extractvalue { <4 x i32>, i8 } %rd, 0
  %r0 = extractelement <4 x i32> %px, i32 0
  %rf = uitofp i32 %r0 to float
  %o0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %rf, i32 0
  ret <4 x float> %o0
}

!air.fragment = !{!0}
!0 = !{ptr @tex_read_off_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<uint>"}
!5 = !{i32 1, !"air.position"}
)IR";

  {
    std::vector<uint8_t> ReadBc;
    if (!AssembleIr (kTexReadOffsetIr, ReadBc)) {
      fprintf (stderr, "FAIL: assemble synthetic tex_read_off_fs IR\n");
      return false;
    }
    AcAdreno::AcCompileOptions Opts;
    Opts.CaptureDisassembly = true;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (ReadBc.data (), ReadBc.size (), "tex_read_off_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic tex_read_off_fs: %s\n", Err.c_str ());
      return false;
    }
    if ((Out.Disassembly.find ("add.u") == std::string::npos) &&
        (Out.Disassembly.find ("add.s") == std::string::npos)) {
      fprintf (stderr, "FAIL: synthetic tex_read_off_fs missing integer offset add in ISA:\n%s\n",
               Out.Disassembly.c_str ());
      return false;
    }
    printf ("PASS: synthetic tex_read_off_fs -> %3zu dwords\n", Out.IsaDwords.size ());
  }

  // Verify saturating integer intrinsics (usub.sat / uadd.sat / ssub.sat / sadd.sat) + threads_per_grid.
  {
    static const char   *kSatAndGridIr = R"IR(
declare i32 @llvm.usub.sat.i32(i32, i32)
declare i32 @llvm.uadd.sat.i32(i32, i32)
declare i32 @llvm.ssub.sat.i32(i32, i32)
declare i32 @llvm.sadd.sat.i32(i32, i32)

define void @sat_grid_cs(ptr addrspace(1) %out, <2 x i32> %gid, <2 x i32> %grid) {
entry:
  %gx = extractelement <2 x i32> %gid, i32 0
  %tx = extractelement <2 x i32> %grid, i32 0
  %a = call i32 @llvm.usub.sat.i32(i32 %gx, i32 1)
  %b = call i32 @llvm.uadd.sat.i32(i32 %a, i32 %tx)
  %c = call i32 @llvm.ssub.sat.i32(i32 %b, i32 2)
  %d = call i32 @llvm.sadd.sat.i32(i32 %c, i32 3)
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gx
  store i32 %d, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @sat_grid_cs, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2"}
!5 = !{i32 2, !"air.threads_per_grid", !"air.arg_type_name", !"uint2"}
)IR";
    std::vector<uint8_t> SatBc;
    if (!AssembleIr (kSatAndGridIr, SatBc)) {
      fprintf (stderr, "FAIL: assemble synthetic sat_grid_cs IR\n");
      return false;
    }
    AcAdreno::AcCompileOptions Opts;
    Opts.AirOptions.VariableWorkgroupSize = true;
    Opts.CaptureDisassembly               = true;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (SatBc.data (), SatBc.size (), "sat_grid_cs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic sat_grid_cs: %s\n", Err.c_str ());
      return false;
    }
    if ((Out.Bindings.ThreadsPerGridUboOffset == UINT32_MAX) ||
        (Out.Bindings.Ubo0SizeBytes < Out.Bindings.ThreadsPerGridUboOffset + 16u)) {
      fprintf (stderr, "FAIL: synthetic sat_grid_cs missing UBO0 slot for threads_per_grid (off=%u ubo0=%u)\n",
               Out.Bindings.ThreadsPerGridUboOffset, Out.Bindings.Ubo0SizeBytes);
      return false;
    }
    printf ("PASS: synthetic sat_grid_cs -> %3zu dwords (threadsPerGridUboOff=%u, ubo0=%u)\n", Out.IsaDwords.size (),
            Out.Bindings.ThreadsPerGridUboOffset, Out.Bindings.Ubo0SizeBytes);
  }

  // Verify explicit LOD flag (i1 true before scalar float) lowers air.sample_texture_2d to sam.l.
  {
    static const char   *kSampleLodIr = R"IR(
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)

define <4 x float> @sample_lod_fs(<2 x float> %uv, ptr addrspace(1) %tex, ptr addrspace(2) %ubuf) {
entry:
  %lod = load float, ptr addrspace(2) %ubuf, align 4
  %s = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, i1 false, <2 x i32> zeroinitializer, i1 true, float %lod, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %s, 0
  ret <4 x float> %c
}

!air.fragment = !{!0}
!air.sampler_states = !{!6}
!0 = !{ptr @sample_lod_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !7}
!4 = !{i32 0, !"air.fragment_input", !"user(texcoord)", !"air.center", !"air.perspective"}
!5 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>"}
!7 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2}
!6 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
)IR";
    std::vector<uint8_t> LodBc;
    if (!AssembleIr (kSampleLodIr, LodBc)) {
      fprintf (stderr, "FAIL: assemble synthetic sample_lod_fs IR\n");
      return false;
    }
    AcAdreno::AcCompileOptions Opts;
    Opts.CaptureDisassembly = true;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (LodBc.data (), LodBc.size (), "sample_lod_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic sample_lod_fs: %s\n", Err.c_str ());
      return false;
    }
    if (Out.Disassembly.find ("saml") == std::string::npos) {
      fprintf (stderr, "FAIL: synthetic sample_lod_fs missing explicit-LOD saml in ISA:\n%s\n",
               Out.Disassembly.c_str ());
      return false;
    }
    printf ("PASS: synthetic sample_lod_fs -> %3zu dwords (saml verified)\n", Out.IsaDwords.size ());
  }

  // Verify air.sample_texture_2d_grad lowers explicit ddx/ddy gradients to samgq.
  {
    static const char   *kSampleGradIr = R"IR(
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
declare { <4 x float>, i8 } @air.sample_texture_2d_grad.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, <2 x float>, <2 x float>, i1, <2 x i32>, float, i32)

define <4 x float> @sample_grad_fs(<2 x float> %uv, ptr addrspace(1) %tex, ptr addrspace(2) %ubuf) {
entry:
  %ddx = load <2 x float>, ptr addrspace(2) %ubuf, align 8
  %s = call { <4 x float>, i8 } @air.sample_texture_2d_grad.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, <2 x float> %ddx, <2 x float> %ddx, i1 false, <2 x i32> zeroinitializer, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %s, 0
  ret <4 x float> %c
}

!air.fragment = !{!0}
!air.sampler_states = !{!6}
!0 = !{ptr @sample_grad_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !7}
!4 = !{i32 0, !"air.fragment_input", !"user(texcoord)", !"air.center", !"air.perspective"}
!5 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>"}
!7 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2}
!6 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
)IR";
    std::vector<uint8_t> GradBc;
    if (!AssembleIr (kSampleGradIr, GradBc)) {
      fprintf (stderr, "FAIL: assemble synthetic sample_grad_fs IR\n");
      return false;
    }
    AcAdreno::AcCompileOptions Opts;
    Opts.CaptureDisassembly = true;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (GradBc.data (), GradBc.size (), "sample_grad_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic sample_grad_fs: %s\n", Err.c_str ());
      return false;
    }
    if (Out.Disassembly.find ("samgq") == std::string::npos) {
      fprintf (stderr, "FAIL: synthetic sample_grad_fs missing samgq in ISA:\n%s\n", Out.Disassembly.c_str ());
      return false;
    }
    printf ("PASS: synthetic sample_grad_fs -> %3zu dwords (samgq verified)\n", Out.IsaDwords.size ());
  }

  // Verify fragment framebuffer fetch ([[color(0)]]) sets UsesFbRead and assigns FbReadTexSlot.
  {
    static const char   *kFbFetchIr = R"IR(
define <4 x float> @fbfetch_fs(<4 x float> %dst) {
entry:
  %half = fmul <4 x float> %dst, <float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01>
  %out = fadd <4 x float> %half, <float 1.000000e-01, float 2.000000e-01, float 3.000000e-01, float 5.000000e-01>
  ret <4 x float> %out
}

!air.fragment = !{!0}
!0 = !{ptr @fbfetch_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4}
!4 = !{i32 0, !"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
)IR";
    std::vector<uint8_t> FbBc;
    if (!AssembleIr (kFbFetchIr, FbBc)) {
      fprintf (stderr, "FAIL: assemble synthetic fbfetch_fs IR\n");
      return false;
    }
    AcAdreno::AcCompileOptions Opts;
    Opts.CaptureDisassembly = true;
    AcAdreno::AcCompiledShader Out;
    std::string                Err;
    if (!Compiler.CompileAirBitcode (FbBc.data (), FbBc.size (), "fbfetch_fs", nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: synthetic fbfetch_fs: %s\n", Err.c_str ());
      return false;
    }
    if (!Out.UsesFbRead || (Out.FbReadTexSlot != 0u) || !Out.UsesFragCoord || (Out.TotalIn != 0u) ||
        (Out.Disassembly.find ("isamm") == std::string::npos)) {
      fprintf (stderr, "FAIL: synthetic fbfetch_fs unexpected metadata (fb=%d slot=%u fc=%d totalIn=%u):\n%s\n",
               Out.UsesFbRead ? 1 : 0, Out.FbReadTexSlot, Out.UsesFragCoord ? 1 : 0, Out.TotalIn,
               Out.Disassembly.c_str ());
      return false;
    }
    printf ("PASS: synthetic fbfetch_fs -> %3zu dwords (isamm fb_read slot=%u totalIn=%u verified)\n",
            Out.IsaDwords.size (), Out.FbReadTexSlot, Out.TotalIn);
  }

  return true;
}

bool
RunMetallibRegression (AcAdreno::AcIr3Compiler &Compiler, const std::string &Path)
{
  AcAdreno::AcMetallibArchive Archive;
  std::string                 Err;
  if (!Archive.LoadFile (Path, &Err)) {
    fprintf (stderr, "FAIL: LoadFile(%s): %s\n", Path.c_str (), Err.c_str ());
    return false;
  }

  size_t Passed = 0;
  size_t Failed = 0;
  for (const auto &Fn : Archive.GetFunctions ()) {
    if ((Fn.Type != AcAdreno::AcMetallibFunctionType::Vertex) &&
        (Fn.Type != AcAdreno::AcMetallibFunctionType::Fragment) &&
        (Fn.Type != AcAdreno::AcMetallibFunctionType::Kernel)) {
      continue;
    }

    const uint8_t *BcData = nullptr;
    size_t         BcSize = 0;
    if (!Archive.GetBitcode (Fn, &BcData, &BcSize)) {
      fprintf (stderr, "FAIL: GetBitcode(%s)\n", Fn.Name.c_str ());
      ++Failed;
      continue;
    }

    AcAdreno::AcCompileOptions Opts;
    AcAdreno::AcCompiledShader Out;
    if (!Compiler.CompileAirBitcode (BcData, BcSize, Fn.Name, nullptr, Opts, &Out, &Err)) {
      fprintf (stderr, "FAIL: %s :: %s -> %s\n", Path.c_str (), Fn.Name.c_str (), Err.c_str ());
      ++Failed;
      continue;
    }
    ++Passed;
  }

  printf ("METALLIB %s: %zu passed, %zu failed\n", Path.c_str (), Passed, Failed);
  return (Failed == 0u) && (Passed > 0u);
}

} // namespace

int
main (int argc, char **argv)
{
#if defined(__linux__)
  auto CrashHandler = [] (int Sig) {
    void *Frames[48];
    int   N = backtrace (Frames, 48);
    fprintf (stderr, "\nCRASH signal=%d:\n", Sig);
    backtrace_symbols_fd (Frames, N, STDERR_FILENO);
    _exit (128 + Sig);
  };
  signal (SIGSEGV, CrashHandler);
  signal (SIGABRT, CrashHandler);
#endif
  AcAdreno::AcIr3Compiler Compiler (0x06090000ULL);
  if (!Compiler.IsValid ()) {
    fprintf (stderr, "FAIL: AcIr3Compiler initialization failed\n");
    return 1;
  }
  printf ("AcIr3Compiler ready: %s (chip_id=0x%08llx)\n", Compiler.GetGpuName ().c_str (),
          static_cast<unsigned long long> (Compiler.GetChipId ()));

  if (!RunSyntheticTests (Compiler)) {
    return 1;
  }

  bool AllOk = true;
  for (int i = 1; i < argc; ++i) {
    if (!RunMetallibRegression (Compiler, argv[i])) {
      AllOk = false;
    }
  }
  return AllOk ? 0 : 1;
}
