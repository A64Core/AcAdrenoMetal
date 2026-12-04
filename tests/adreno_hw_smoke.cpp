/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

// Hardware smoke test CLI for Adreno A6xx compute and SYSMEM 3D rendering.
// Verifies end-to-end AIR -> NIR -> ir3 -> A6xx PM4 -> AcQcomAdreno KMD:
//   1. Compute dispatch: out[i] = in[i] * 2.0f + 5.0f (1024 floats)
//   2. SYSMEM 3D solid color quad (64x64 BGRA8Unorm, A2D clear + VS/FS draw)
//   3. SYSMEM 3D textured quad with embedded AIR constexpr sampler (64x64 BGRA8Unorm)
//   4. 100-iteration stability stress loop

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include "compiler/ir3/AcIr3Compiler.h"
#include "hw/AcAdrenoPm4.h"
#include "kmd/AcAdrenoKmd.h"

namespace {

bool
AssembleIr (const char *IrText, std::vector<uint8_t> &OutBc)
{
  llvm::LLVMContext  Ctx;
  llvm::SMDiagnostic Err;
  auto               Mod = llvm::parseAssemblyString (IrText, Err, Ctx);
  if (!Mod) {
    Err.print ("adreno_hw_smoke", llvm::errs ());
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
RunComputeSmoke (AcAdreno::AcAdrenoKmd &Kmd, AcAdreno::AcIr3Compiler &Compiler, AcAdreno::AcLinearPool &Pool,
                 uint32_t PoolHandle, const AcAdreno::AcPoolSlice &Scratch)
{
  static const char kComputeIr[] = R"IR(
define void @smoke_cs(ptr addrspace(1) %inBuf, ptr addrspace(1) %outBuf, i32 %gid) {
  %i64 = zext i32 %gid to i64
  %pIn = getelementptr inbounds float, ptr addrspace(1) %inBuf, i64 %i64
  %v = load float, ptr addrspace(1) %pIn, align 4
  %m = fmul float %v, 2.0
  %r = fadd float %m, 5.0
  %pOut = getelementptr inbounds float, ptr addrspace(1) %outBuf, i64 %i64
  store float %r, ptr addrspace(1) %pOut, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @smoke_cs, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
)IR";

  std::vector<uint8_t>       Bc;
  AcAdreno::AcCompiledShader Cs;
  AcAdreno::AcCompileOptions Opts;
  std::string                Err;
  if (!AssembleIr (kComputeIr, Bc) ||
      !Compiler.CompileAirBitcode (Bc.data (), Bc.size (), "smoke_cs", nullptr, Opts, &Cs, &Err)) {
    fprintf (stderr, "[1/4 Compute] FAIL compile: %s\n", Err.c_str ());
    return false;
  }

  constexpr uint32_t    kCount = 1024u;
  AcAdreno::AcGpuBuffer InBuf, OutBuf;
  if (!Kmd.AllocBuffer (kCount * sizeof (float), true, &InBuf) ||
      !Kmd.AllocBuffer (kCount * sizeof (float), true, &OutBuf)) {
    fprintf (stderr, "[1/4 Compute] FAIL AllocBuffer\n");
    return false;
  }

  auto *InPtr  = reinterpret_cast<float *> (InBuf.CpuPtr);
  auto *OutPtr = reinterpret_cast<float *> (OutBuf.CpuPtr);
  for (uint32_t i = 0; i < kCount; ++i) {
    InPtr[i]  = static_cast<float> (i) * 0.5f;
    OutPtr[i] = -1.0f;
  }

  std::memset (Scratch.CpuPtr, 0, Scratch.Size);

  AcAdreno::AcPm4Stream           Pm4;
  AcAdreno::AcComputeDispatchDesc Desc;
  Desc.GridGroups[0] = kCount / 64u;
  Desc.Buffers       = {{0u, InBuf.GpuIova}, {1u, OutBuf.GpuIova}};
  Desc.ScratchTsIova = Scratch.GpuIova;
  if (!AcAdreno::EmitComputeDispatch (Pm4, Pool, Cs, Desc, &Err)) {
    fprintf (stderr, "[1/4 Compute] FAIL EmitComputeDispatch: %s\n", Err.c_str ());
    return false;
  }

  AcAdreno::AcPoolSlice Ib;
  uint64_t              Fence = 0;
  if (!Pm4.UploadToPool (Pool, &Ib)) {
    fprintf (stderr, "[1/4 Compute] FAIL UploadToPool\n");
    return false;
  }

  Kmd.FlushCache (InBuf.Handle, 0u, InBuf.Size, false);
  Kmd.FlushCache (OutBuf.Handle, 0u, OutBuf.Size, false);
  Kmd.FlushCache (PoolHandle, 0u, Pool.GetUsedBytes (), false);

  if (!Kmd.SubmitIB (Ib.GpuIova, Pm4.Count (), true, &Fence)) {
    fprintf (stderr, "[1/4 Compute] FAIL SubmitIB\n");
    return false;
  }

  Kmd.FlushCache (OutBuf.Handle, 0u, OutBuf.Size, true);
  Kmd.FlushCache (PoolHandle, Scratch.Offset, Scratch.Size, true);
  uint32_t ScratchTs = *reinterpret_cast<const volatile uint32_t *> (Scratch.CpuPtr);

  if (!Kmd.IsOfflineMock ()) {
    for (uint32_t i = 0; i < kCount; ++i) {
      float Expected = InPtr[i] * 2.0f + 5.0f;
      if (std::fabs (OutPtr[i] - Expected) > 1e-3f) {
        fprintf (stderr, "[1/4 Compute] FAIL mismatch at [%u]: got=%f expected=%f (fence=%llu scratchTs=0x%x)\n", i,
                 OutPtr[i], Expected, static_cast<unsigned long long> (Fence), ScratchTs);
        Kmd.FreeBuffer (InBuf);
        Kmd.FreeBuffer (OutBuf);
        return false;
      }
    }
  }

  Kmd.FreeBuffer (InBuf);
  Kmd.FreeBuffer (OutBuf);
  printf ("[1/4 Compute] PASS (fence=%llu, %zu ISA dwords, %u PM4 dwords)\n", static_cast<unsigned long long> (Fence),
          Cs.IsaDwords.size (), Pm4.Count ());
  return true;
}

bool
Run3DSmokeAndStress (AcAdreno::AcAdrenoKmd &Kmd, AcAdreno::AcIr3Compiler &Compiler, AcAdreno::AcLinearPool &Pool,
                     uint32_t PoolHandle, const AcAdreno::AcPoolSlice &Scratch)
{
  static const char kVsIr[] = R"IR(
define <{ <4 x float>, <2 x float> }> @quad_vs(ptr addrspace(2) %verts, i32 %vid) {
  %i64 = zext i32 %vid to i64
  %p = getelementptr inbounds <4 x float>, ptr addrspace(2) %verts, i64 %i64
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
!2 = !{!"air.position"}
!3 = !{!"air.vertex_output", !"user(texcoord)"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2}
!6 = !{i32 1, !"air.vertex_id"}
)IR";

  static const char kSolidFsIr[] = R"IR(
define <4 x float> @solid_fs(<4 x float> %pos, <2 x float> %uv) {
  ret <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>
}
!air.fragment = !{!0}
!0 = !{ptr @solid_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"user(texcoord)", !"air.arg_unused"}
)IR";

  static const char kTexFsIr[] = R"IR(
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
define <4 x float> @tex_fs(<4 x float> %pos, <2 x float> %uv, ptr addrspace(1) %tex) {
  %s = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %s, 0
  ret <4 x float> %c
}
!air.fragment = !{!0}
!air.sampler_states = !{!6}
!0 = !{ptr @tex_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0}
!3 = !{!4, !5, !7}
!4 = !{i32 0, !"air.position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"user(texcoord)", !"air.perspective"}
!7 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample"}
!6 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
)IR";

  std::vector<uint8_t>       VsBc, SolidBc, TexBc;
  AcAdreno::AcCompiledShader Vs, SolidFs, TexFs;
  AcAdreno::AcCompileOptions Opts;
  std::string                Err;
  if (!AssembleIr (kVsIr, VsBc) || !AssembleIr (kSolidFsIr, SolidBc) || !AssembleIr (kTexFsIr, TexBc) ||
      !Compiler.CompileAirBitcode (VsBc.data (), VsBc.size (), "quad_vs", nullptr, Opts, &Vs, &Err) ||
      !Compiler.CompileAirBitcode (SolidBc.data (), SolidBc.size (), "solid_fs", nullptr, Opts, &SolidFs, &Err) ||
      !Compiler.CompileAirBitcode (TexBc.data (), TexBc.size (), "tex_fs", nullptr, Opts, &TexFs, &Err)) {
    fprintf (stderr, "[2/4 3D] FAIL compile shaders: %s\n", Err.c_str ());
    return false;
  }

  constexpr uint32_t    kW = 64u, kH = 64u, kPitch = 256u;
  AcAdreno::AcGpuBuffer RtBuf, TexBuf, VbBuf;
  if (!Kmd.AllocBuffer (kPitch * kH, true, &RtBuf) || !Kmd.AllocBuffer (kPitch * kH, true, &TexBuf) ||
      !Kmd.AllocBuffer (4096u, true, &VbBuf)) {
    fprintf (stderr, "[2/4 3D] FAIL AllocBuffer\n");
    return false;
  }

  // Fullscreen quad (2 triangles): {x, y, u, v}.
  static const float kQuadVerts[6 * 4] = {
    -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f,  1.0f, 1.0f, 0.0f,
    -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f,  1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f,
  };
  std::memcpy (VbBuf.CpuPtr, kQuadVerts, sizeof (kQuadVerts));

  // Fill source texture with solid green (BGRA8: B=0, G=255, R=0, A=255 -> 0xFF00FF00).
  auto *TexPx = reinterpret_cast<uint32_t *> (TexBuf.CpuPtr);
  for (uint32_t i = 0; i < kW * kH; ++i) {
    TexPx[i] = 0xFF00FF00u;
  }
  Kmd.FlushCache (VbBuf.Handle, 0u, VbBuf.Size, false);
  Kmd.FlushCache (TexBuf.Handle, 0u, TexBuf.Size, false);
  Kmd.FlushCache (RtBuf.Handle, 0u, RtBuf.Size, false);

  bool AllOk = true;

  // ---- Test 2: SYSMEM 3D Solid Red Quad (BGRA8: B=0, G=0, R=255, A=255 -> 0xFFFF0000) ----
  {
    std::memset (Scratch.CpuPtr, 0, Scratch.Size);
    AcAdreno::AcPm4Stream      Pm4;
    AcAdreno::AcRenderPassDesc Rp;
    Rp.ColorGpuIova  = RtBuf.GpuIova;
    Rp.Width         = kW;
    Rp.Height        = kH;
    Rp.BytesPerRow   = kPitch;
    Rp.ColorFormat   = AcAdreno::AcPixelFormat::BGRA8Unorm;
    Rp.ClearColor    = true;
    Rp.ClearRgba[2]  = 1.0f; // Clear to blue before drawing red quad
    Rp.ScratchTsIova = Scratch.GpuIova;

    AcAdreno::AcDrawDesc Draw;
    Draw.VertexShader   = &Vs;
    Draw.FragmentShader = &SolidFs;
    Draw.VertexCount    = 6u;
    Draw.VsBuffers      = {{0u, VbBuf.GpuIova}};
    Rp.Draws.push_back (Draw);

    AcAdreno::AcPoolSlice Ib;
    uint64_t              Fence = 0;
    if (!AcAdreno::EmitSysmemRenderPass (Pm4, Pool, Rp, &Err) || !Pm4.UploadToPool (Pool, &Ib)) {
      fprintf (stderr, "[2/4 3D Solid] FAIL build: %s\n", Err.c_str ());
      AllOk = false;
    } else {
      Kmd.FlushCache (PoolHandle, 0u, Pool.GetUsedBytes (), false);
      if (!Kmd.SubmitIB (Ib.GpuIova, Pm4.Count (), true, &Fence)) {
        fprintf (stderr, "[2/4 3D Solid] FAIL SubmitIB\n");
        AllOk = false;
      } else {
        Kmd.FlushCache (RtBuf.Handle, 0u, RtBuf.Size, true);
        Kmd.FlushCache (PoolHandle, Scratch.Offset, Scratch.Size, true);
        uint32_t ScratchTs = *reinterpret_cast<const volatile uint32_t *> (Scratch.CpuPtr);
        auto    *RtPx      = reinterpret_cast<const uint32_t *> (RtBuf.CpuPtr);
        uint32_t Center    = RtPx[(kH / 2u) * kW + (kW / 2u)];
        if (!Kmd.IsOfflineMock () && (Center != 0xFFFF0000u)) {
          fprintf (stderr, "[2/4 3D Solid] FAIL center pixel=0x%08x expected=0xFFFF0000 (scratchTs=0x%x)\n", Center,
                   ScratchTs);
          AllOk = false;
        } else {
          printf ("[2/4 3D Solid] PASS (fence=%llu, center=0x%08x)\n", static_cast<unsigned long long> (Fence), Center);
        }
      }
    }
  }

  // ---- Test 3: SYSMEM 3D Textured Quad with embedded constexpr sampler (expect 0xFF00FF00) ----
  {
    std::memset (Scratch.CpuPtr, 0, Scratch.Size);
    AcAdreno::AcPm4Stream      Pm4;
    AcAdreno::AcRenderPassDesc Rp;
    Rp.ColorGpuIova  = RtBuf.GpuIova;
    Rp.Width         = kW;
    Rp.Height        = kH;
    Rp.BytesPerRow   = kPitch;
    Rp.ColorFormat   = AcAdreno::AcPixelFormat::BGRA8Unorm;
    Rp.ClearColor    = true;
    Rp.ScratchTsIova = Scratch.GpuIova;

    AcAdreno::AcDrawDesc Draw;
    Draw.VertexShader   = &Vs;
    Draw.FragmentShader = &TexFs;
    Draw.VertexCount    = 6u;
    Draw.VsBuffers      = {{0u, VbBuf.GpuIova}};
    Draw.FsTextures     = {{0u, TexBuf.GpuIova, kW, kH, kPitch, AcAdreno::AcPixelFormat::BGRA8Unorm}};
    Rp.Draws.push_back (Draw);

    AcAdreno::AcPoolSlice Ib;
    uint64_t              Fence = 0;
    if (!AcAdreno::EmitSysmemRenderPass (Pm4, Pool, Rp, &Err) || !Pm4.UploadToPool (Pool, &Ib)) {
      fprintf (stderr, "[3/4 3D Textured] FAIL build: %s\n", Err.c_str ());
      AllOk = false;
    } else {
      Kmd.FlushCache (PoolHandle, 0u, Pool.GetUsedBytes (), false);
      if (!Kmd.SubmitIB (Ib.GpuIova, Pm4.Count (), true, &Fence)) {
        fprintf (stderr, "[3/4 3D Textured] FAIL SubmitIB\n");
        AllOk = false;
      } else {
        Kmd.FlushCache (RtBuf.Handle, 0u, RtBuf.Size, true);
        Kmd.FlushCache (PoolHandle, Scratch.Offset, Scratch.Size, true);
        uint32_t ScratchTs = *reinterpret_cast<const volatile uint32_t *> (Scratch.CpuPtr);
        auto    *RtPx      = reinterpret_cast<const uint32_t *> (RtBuf.CpuPtr);
        uint32_t Center    = RtPx[(kH / 2u) * kW + (kW / 2u)];
        if (!Kmd.IsOfflineMock () && (Center != 0xFF00FF00u)) {
          fprintf (stderr, "[3/4 3D Textured] FAIL center pixel=0x%08x expected=0xFF00FF00 (scratchTs=0x%x)\n", Center,
                   ScratchTs);
          AllOk = false;
        } else {
          printf ("[3/4 3D Textured] PASS (fence=%llu, center=0x%08x)\n", static_cast<unsigned long long> (Fence),
                  Center);
        }
      }
    }
  }

  // ---- Test 4: 100-iteration stability stress loop ----
  uint64_t LastFence = 0;
  bool     StressOk  = true;
  for (uint32_t Iter = 0; Iter < 100u; ++Iter) {
    Pool.Rewind ();
    AcAdreno::AcPoolSlice ScratchSlice;
    Pool.Alloc (256u, 64u, &ScratchSlice);

    AcAdreno::AcPm4Stream      Pm4;
    AcAdreno::AcRenderPassDesc Rp;
    Rp.ColorGpuIova  = RtBuf.GpuIova;
    Rp.Width         = kW;
    Rp.Height        = kH;
    Rp.BytesPerRow   = kPitch;
    Rp.ColorFormat   = AcAdreno::AcPixelFormat::BGRA8Unorm;
    Rp.ClearColor    = true;
    Rp.ScratchTsIova = ScratchSlice.GpuIova;

    AcAdreno::AcDrawDesc Draw;
    Draw.VertexShader   = &Vs;
    Draw.FragmentShader = &TexFs;
    Draw.VertexCount    = 6u;
    Draw.VsBuffers      = {{0u, VbBuf.GpuIova}};
    Draw.FsTextures     = {{0u, TexBuf.GpuIova, kW, kH, kPitch, AcAdreno::AcPixelFormat::BGRA8Unorm}};
    Rp.Draws.push_back (Draw);

    AcAdreno::AcPoolSlice Ib;
    if (!AcAdreno::EmitSysmemRenderPass (Pm4, Pool, Rp, &Err) || !Pm4.UploadToPool (Pool, &Ib)) {
      fprintf (stderr, "[4/4 Stress] FAIL build at iter %u: %s\n", Iter, Err.c_str ());
      StressOk = false;
      break;
    }
    Kmd.FlushCache (PoolHandle, 0u, Pool.GetUsedBytes (), false);
    if (!Kmd.SubmitIB (Ib.GpuIova, Pm4.Count (), true, &LastFence)) {
      fprintf (stderr, "[4/4 Stress] FAIL SubmitIB at iter %u\n", Iter);
      StressOk = false;
      break;
    }
  }
  if (StressOk) {
    printf ("[4/4 Stress] PASS (100/100 frames, final fence=%llu)\n", static_cast<unsigned long long> (LastFence));
  } else {
    AllOk = false;
  }

  Kmd.FreeBuffer (RtBuf);
  Kmd.FreeBuffer (TexBuf);
  Kmd.FreeBuffer (VbBuf);
  return AllOk;
}

} // namespace

int
main (int argc, char **argv)
{
  bool ForceMock = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp (argv[i], "--mock") == 0) {
      ForceMock = true;
    }
  }

  AcAdreno::AcAdrenoKmd Kmd;
  std::string           Err;
  if (ForceMock) {
    Kmd.OpenOfflineMock (0x06090000u);
  } else {
#if defined(__APPLE__)
    if (!Kmd.Open (0u, &Err)) {
      fprintf (stderr, "FAIL: Kmd.Open(): %s\n", Err.c_str ());
      return 1;
    }
#else
    printf ("Non-macOS host detected; running in offline mock mode\n");
    Kmd.OpenOfflineMock (0x06090000u);
#endif
  }

  AcAdrenoDeviceInfo Info = {};
  if (!Kmd.GetInfo (&Info)) {
    fprintf (stderr, "FAIL: Kmd.GetInfo() failed\n");
    return 1;
  }
  printf ("AcQcomAdreno KMD: chipId=0x%08x gmem=%u KB maxFreq=%u MHz flags=0x%x\n", Info.chipId,
          Info.gmemSizeBytes / 1024u, Info.maxFreqMhz, Info.flags);

  AcAdreno::AcIr3Compiler Compiler (Info.chipId ? static_cast<uint64_t> (Info.chipId) : 0x06090000ULL);
  if (!Compiler.IsValid ()) {
    fprintf (stderr, "FAIL: AcIr3Compiler init failed for chipId=0x%08x\n", Info.chipId);
    return 1;
  }

  AcAdreno::AcGpuBuffer PoolBuf;
  if (!Kmd.AllocBuffer (2u * 1024u * 1024u, true, &PoolBuf)) {
    fprintf (stderr, "FAIL: AllocBuffer(2MB pool) failed\n");
    return 1;
  }
  AcAdreno::AcLinearPool Pool (PoolBuf);
  AcAdreno::AcPoolSlice  Scratch;
  Pool.Alloc (256u, 64u, &Scratch);

  bool OkCompute = RunComputeSmoke (Kmd, Compiler, Pool, PoolBuf.Handle, Scratch);
  bool Ok3D      = Run3DSmokeAndStress (Kmd, Compiler, Pool, PoolBuf.Handle, Scratch);
  bool Ok        = OkCompute && Ok3D;

  Kmd.FreeBuffer (PoolBuf);
  Kmd.Close ();
  return Ok ? 0 : 1;
}
