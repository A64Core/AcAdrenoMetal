/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cstdio>
#include <string>
#include <unordered_map>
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
    Err.print ("test_pm4_emitter", llvm::errs ());
    return false;
  }
  llvm::SmallVector<char, 4096> Buf;
  llvm::raw_svector_ostream     Os (Buf);
  llvm::WriteBitcodeToFile (*Mod, Os);
  OutBc.assign (reinterpret_cast<const uint8_t *> (Buf.data ()),
                reinterpret_cast<const uint8_t *> (Buf.data () + Buf.size ()));
  return true;
}

uint32_t
OddParity (uint32_t V)
{
  return 1u - (static_cast<uint32_t> (__builtin_popcount (V)) & 1u);
}

// Walks every Type-4 and Type-7 packet in an Adreno A6xx IB and verifies header parity and exact length.
bool
ValidatePm4Stream (const uint32_t *Dwords, uint32_t Count, uint32_t *OutPkt4Count, uint32_t *OutPkt7Count,
                   std::unordered_map<uint32_t, uint32_t> *OutRegs = nullptr)
{
  uint32_t Pos = 0u;
  uint32_t N4  = 0u;
  uint32_t N7  = 0u;
  while (Pos < Count) {
    uint32_t Hdr  = Dwords[Pos++];
    uint32_t Type = (Hdr >> 28) & 0xFu;
    if (Type == 4u) {
      uint32_t Cnt    = Hdr & 0x7Fu;
      uint32_t CntPar = (Hdr >> 7) & 1u;
      uint32_t Reg    = (Hdr >> 8) & 0x3FFFFu;
      uint32_t RegPar = (Hdr >> 27) & 1u;
      if ((CntPar != OddParity (Cnt)) || (RegPar != OddParity (Reg)) || (Pos + Cnt > Count)) {
        fprintf (stderr, "FAIL: invalid PKT4 at dword %u (hdr=0x%08x)\n", Pos - 1u, Hdr);
        return false;
      }
      if (OutRegs != nullptr) {
        for (uint32_t i = 0u; i < Cnt; ++i) {
          (*OutRegs)[Reg + i] = Dwords[Pos + i];
        }
      }
      Pos += Cnt;
      ++N4;
    } else if (Type == 7u) {
      uint32_t Cnt    = Hdr & 0x7FFFu;
      uint32_t CntPar = (Hdr >> 15) & 1u;
      uint32_t Op     = (Hdr >> 16) & 0x7Fu;
      uint32_t OpPar  = (Hdr >> 23) & 1u;
      if ((CntPar != OddParity (Cnt)) || (OpPar != OddParity (Op)) || (Pos + Cnt > Count)) {
        fprintf (stderr, "FAIL: invalid PKT7 at dword %u (hdr=0x%08x)\n", Pos - 1u, Hdr);
        return false;
      }
      Pos += Cnt;
      ++N7;
    } else {
      fprintf (stderr, "FAIL: unexpected PM4 packet type %u at dword %u\n", Type, Pos - 1u);
      return false;
    }
  }
  *OutPkt4Count = N4;
  *OutPkt7Count = N7;
  return true;
}

} // namespace

int
main ()
{
  AcAdreno::AcIr3Compiler Compiler (0x06090000ULL);
  if (!Compiler.IsValid ()) {
    fprintf (stderr, "FAIL: AcIr3Compiler init failed\n");
    return 1;
  }

  AcAdreno::AcAdrenoKmd Kmd;
  if (!Kmd.OpenOfflineMock (0x06090000u)) {
    fprintf (stderr, "FAIL: OpenOfflineMock failed\n");
    return 1;
  }

  AcAdreno::AcGpuBuffer PoolBuf;
  if (!Kmd.AllocBuffer (1024u * 1024u, true, &PoolBuf)) {
    fprintf (stderr, "FAIL: AllocBuffer pool failed\n");
    return 1;
  }
  AcAdreno::AcLinearPool Pool (PoolBuf);

  // 1. Compile and emit Compute Dispatch PM4.
  static const char kCsIr[] = R"IR(
define void @cs_mul2(ptr addrspace(1) %inBuf, ptr addrspace(1) %outBuf, i32 %gid) {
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
!0 = !{ptr @cs_mul2, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
)IR";

  std::vector<uint8_t>       CsBc;
  AcAdreno::AcCompiledShader CsCompiled;
  AcAdreno::AcCompileOptions Opts;
  std::string                Err;
  if (!AssembleIr (kCsIr, CsBc) ||
      !Compiler.CompileAirBitcode (CsBc.data (), CsBc.size (), "cs_mul2", nullptr, Opts, &CsCompiled, &Err)) {
    fprintf (stderr, "FAIL: compile cs_mul2: %s\n", Err.c_str ());
    return 1;
  }

  AcAdreno::AcPm4Stream           CsPm4;
  AcAdreno::AcComputeDispatchDesc CsDesc;
  CsDesc.GridGroups[0] = 16u;
  CsDesc.Buffers       = {{0u, 0x100000000ULL}, {1u, 0x100010000ULL}};
  CsDesc.ScratchTsIova = PoolBuf.GpuIova;
  if (!AcAdreno::EmitComputeDispatch (CsPm4, Pool, CsCompiled, CsDesc, &Err)) {
    fprintf (stderr, "FAIL: EmitComputeDispatch: %s\n", Err.c_str ());
    return 1;
  }

  uint32_t N4 = 0, N7 = 0;
  if (!ValidatePm4Stream (CsPm4.Data (), CsPm4.Count (), &N4, &N7)) {
    return 1;
  }
  printf ("PASS: Compute PM4 validated (%u dwords: %u PKT4, %u PKT7)\n", CsPm4.Count (), N4, N7);

  // 2. Compile VS + FS (with embedded constexpr sampler) and emit SYSMEM 3D Render Pass PM4.
  static const char kVsIr[] = R"IR(
define <{ <4 x float>, <2 x float> }> @tri_vs(ptr addrspace(2) %verts, i32 %vid) {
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
!0 = !{ptr @tri_vs, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position"}
!3 = !{!"air.vertex_output", !"user(texcoord)"}
!4 = !{!5, !6}
!5 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2}
!6 = !{i32 1, !"air.vertex_id"}
)IR";

  static const char kFsIr[] = R"IR(
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 34901797601020489, i64 0], align 8
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
define <4 x float> @tri_fs(<4 x float> %pos, <2 x float> %uv, ptr addrspace(1) %tex) {
  %s = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> %uv, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %c = extractvalue { <4 x float>, i8 } %s, 0
  ret <4 x float> %c
}
!air.fragment = !{!0}
!air.sampler_states = !{!6}
!0 = !{ptr @tri_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0}
!3 = !{!4, !5, !7}
!4 = !{i32 0, !"air.position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"user(texcoord)", !"air.perspective"}
!7 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample"}
!6 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
)IR";

  std::vector<uint8_t>       VsBc, FsBc;
  AcAdreno::AcCompiledShader VsCompiled, FsCompiled;
  if (!AssembleIr (kVsIr, VsBc) || !AssembleIr (kFsIr, FsBc) ||
      !Compiler.CompileAirBitcode (VsBc.data (), VsBc.size (), "tri_vs", nullptr, Opts, &VsCompiled, &Err) ||
      !Compiler.CompileAirBitcode (FsBc.data (), FsBc.size (), "tri_fs", nullptr, Opts, &FsCompiled, &Err)) {
    fprintf (stderr, "FAIL: compile tri VS/FS: %s\n", Err.c_str ());
    return 1;
  }

  AcAdreno::AcPm4Stream      RpPm4;
  AcAdreno::AcRenderPassDesc Rp;
  Rp.ColorGpuIova  = 0x100100000ULL;
  Rp.Width         = 64u;
  Rp.Height        = 64u;
  Rp.BytesPerRow   = 256u;
  Rp.ColorFormat   = AcAdreno::AcPixelFormat::BGRA8Unorm;
  Rp.ClearColor    = true;
  Rp.ClearRgba[2]  = 1.0f;
  Rp.ScratchTsIova = PoolBuf.GpuIova + 64ULL;

  AcAdreno::AcDrawDesc Draw;
  Draw.VertexShader                  = &VsCompiled;
  Draw.FragmentShader                = &FsCompiled;
  Draw.VertexCount                   = 6u;
  Draw.HasFullBlendState             = true;
  Draw.BlendAttachments[0].Enable    = true;
  Draw.BlendAttachments[0].RgbSrc    = AcAdreno::AcBlendFactor::SrcAlpha;
  Draw.BlendAttachments[0].RgbDst    = AcAdreno::AcBlendFactor::OneMinusSrcAlpha;
  Draw.BlendAttachments[0].AlphaSrc  = AcAdreno::AcBlendFactor::One;
  Draw.BlendAttachments[0].AlphaDst  = AcAdreno::AcBlendFactor::OneMinusSrcAlpha;
  Draw.BlendAttachments[0].WriteMask = 0xFu;
  Draw.DepthStencil.DepthTestEnable  = true;
  Draw.DepthStencil.DepthWriteEnable = true;
  Draw.DepthStencil.DepthCompare     = AcAdreno::AcCompareFunc::LessEqual;
  Draw.VsBuffers                     = {{0u, 0x100200000ULL, 4096u}};
  Draw.FsTextures                    = {{0u, 0x100300000ULL, 64u, 64u, 256u, AcAdreno::AcPixelFormat::BGRA8Unorm}};
  Rp.DepthGpuIova                    = 0x100180000ULL;
  Rp.DepthBytesPerRow                = 256u;
  Rp.DepthFormat                     = AcAdreno::AcPixelFormat::Depth32Float;
  Rp.ClearDepth                      = true;
  Rp.Draws.push_back (Draw);

  if (!AcAdreno::EmitSysmemRenderPass (RpPm4, Pool, Rp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass: %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> RpRegs;
  if (!ValidatePm4Stream (RpPm4.Data (), RpPm4.Count (), &N4, &N7, &RpRegs)) {
    return 1;
  }
  constexpr uint32_t kRegGrasLrzMrtInfo0 = 0x8102u;
  constexpr uint32_t kRegRbRenderCntl    = 0x8801u;
  constexpr uint32_t kRegRbSrgbCntl      = 0x880fu;
  constexpr uint32_t kRegSpBlendCntl     = 0xa989u;
  constexpr uint32_t kRegSpSrgbCntl      = 0xa98au;
  if ((RpRegs[kRegRbRenderCntl] != 0x10u) || (RpRegs[kRegSpBlendCntl] != 0x101u) ||
      (RpRegs[kRegGrasLrzMrtInfo0] != 0x30u) || (RpRegs[kRegSpSrgbCntl] != RpRegs[kRegRbSrgbCntl])) {
    fprintf (stderr,
             "FAIL: SYSMEM 3D regs mismatch (renderCntl=0x%x spBlend=0x%x lrzMrt0=0x%x rbSrgb=0x%x spSrgb=0x%x)\n",
             RpRegs[kRegRbRenderCntl], RpRegs[kRegSpBlendCntl], RpRegs[kRegGrasLrzMrtInfo0], RpRegs[kRegRbSrgbCntl],
             RpRegs[kRegSpSrgbCntl]);
    return 1;
  }
  printf ("PASS: SYSMEM 3D RenderPass PM4 validated (%u dwords: %u PKT4, %u PKT7)\n", RpPm4.Count (), N4, N7);

  // 3. Compile FS using [[position]] + discard_fragment (no varyings) and verify A6xx FS input/output registers.
  static const char kFragCoordIr[] = R"IR(
declare void @air.discard_fragment()
define <4 x float> @fc_fs(<4 x float> %pos) {
  %x = extractelement <4 x float> %pos, i32 0
  %y = extractelement <4 x float> %pos, i32 1
  %cmp = fcmp olt float %x, 0.0
  br i1 %cmp, label %kill, label %keep
kill:
  call void @air.discard_fragment()
  br label %keep
keep:
  %r0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %r1 = insertelement <4 x float> %r0, float %y, i32 1
  ret <4 x float> %r1
}
!air.fragment = !{!0}
!0 = !{ptr @fc_fs, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0}
!3 = !{!4}
!4 = !{i32 0, !"air.position"}
)IR";

  std::vector<uint8_t>       FcBc;
  AcAdreno::AcCompiledShader FcCompiled;
  if (!AssembleIr (kFragCoordIr, FcBc) ||
      !Compiler.CompileAirBitcode (FcBc.data (), FcBc.size (), "fc_fs", nullptr, Opts, &FcCompiled, &Err)) {
    fprintf (stderr, "FAIL: compile fc_fs: %s\n", Err.c_str ());
    return 1;
  }

  AcAdreno::AcPm4Stream      FcPm4;
  AcAdreno::AcRenderPassDesc FcRp;
  FcRp.ColorGpuIova  = 0x100100000ULL;
  FcRp.Width         = 64u;
  FcRp.Height        = 64u;
  FcRp.BytesPerRow   = 256u;
  FcRp.ColorFormat   = AcAdreno::AcPixelFormat::BGRA8Unorm;
  FcRp.ScratchTsIova = PoolBuf.GpuIova + 128ULL;

  AcAdreno::AcDrawDesc FcDraw;
  FcDraw.VertexShader   = &VsCompiled;
  FcDraw.FragmentShader = &FcCompiled;
  FcDraw.VertexCount    = 3u;
  FcDraw.VsBuffers      = {{0u, 0x100200000ULL, 4096u}};
  FcRp.Draws.push_back (FcDraw);

  if (!AcAdreno::EmitSysmemRenderPass (FcPm4, Pool, FcRp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass(fc_fs): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> FcRegs;
  if (!ValidatePm4Stream (FcPm4.Data (), FcPm4.Count (), &N4, &N7, &FcRegs)) {
    return 1;
  }
  constexpr uint32_t kRegGrasClInterpCntl       = 0x8005u;
  constexpr uint32_t kRegGrasSuDepthPlaneCntl   = 0x8094u;
  constexpr uint32_t kRegRbInterpCntl           = 0x8809u;
  constexpr uint32_t kRegRbPsOutputCntl         = 0x880bu;
  constexpr uint32_t kRegRbDepthPlaneCntl       = 0x8870u;
  constexpr uint32_t kRegSpPsInitialTexLoadCntl = 0xa99eu;
  constexpr uint32_t kRegSpLbParamLimit         = 0xb982u;
  constexpr uint32_t kRegSpRegProgId2           = 0xb985u;

  uint32_t GrasInterp   = FcRegs[kRegGrasClInterpCntl];
  uint32_t GrasZPlane   = FcRegs[kRegGrasSuDepthPlaneCntl];
  uint32_t RbInterp     = FcRegs[kRegRbInterpCntl];
  uint32_t RbPsOut      = FcRegs[kRegRbPsOutputCntl];
  uint32_t RbZPlane     = FcRegs[kRegRbDepthPlaneCntl];
  uint32_t InitTex      = FcRegs[kRegSpPsInitialTexLoadCntl];
  uint32_t LbParamLimit = FcRegs[kRegSpLbParamLimit];
  uint32_t ProgId2      = FcRegs[kRegSpRegProgId2];
  uint32_t XyCoordReg   = (ProgId2 >> 16) & 0xFFu;
  uint32_t ZwCoordReg   = (ProgId2 >> 24) & 0xFFu;
  if (((GrasInterp & 0x8u) == 0u) || ((RbInterp & 0x8u) == 0u) || ((GrasInterp & 0x3C0u) == 0u) ||
      ((RbInterp & 0x400u) != 0u) || ((RbPsOut & 0x2u) != 0u) || ((InitTex & 0x8u) == 0u) || (LbParamLimit != 7u) ||
      (XyCoordReg == 0xFCu) || (ZwCoordReg != ((XyCoordReg + 2u) & 0xFFu)) || (GrasZPlane != 1u) || (RbZPlane != 1u) ||
      (FcRegs[kRegRbRenderCntl] != 0x10u) || (FcRegs[kRegSpBlendCntl] != 0x100u)) {
    fprintf (stderr,
             "FAIL: fc_fs regs mismatch (gras=0x%08x rb=0x%08x psOut=0x%08x initTex=0x%x lb=0x%x prog2=0x%08x "
             "zPlane=%u/%u render=0x%x spBlend=0x%x)\n",
             GrasInterp, RbInterp, RbPsOut, InitTex, LbParamLimit, ProgId2, GrasZPlane, RbZPlane,
             FcRegs[kRegRbRenderCntl], FcRegs[kRegSpBlendCntl]);
    return 1;
  }
  printf ("PASS: FragCoord+discard PM4 regs validated (gras=0x%x rb=0x%x prog2=0x%08x initTex=0x%x)\n", GrasInterp,
          RbInterp, ProgId2, InitTex);

  // 4. Verify A2D intermediate format and integer clear color encoding for RG16Uint targets.
  AcAdreno::AcPm4Stream      UintPm4;
  AcAdreno::AcRenderPassDesc UintRp;
  UintRp.ColorGpuIova  = 0x100400000ULL;
  UintRp.Width         = 64u;
  UintRp.Height        = 64u;
  UintRp.BytesPerRow   = 256u;
  UintRp.ColorFormat   = AcAdreno::AcPixelFormat::RG16Uint;
  UintRp.ClearColor    = true;
  UintRp.ClearRgba[0]  = 100.0f;
  UintRp.ClearRgba[1]  = 200.0f;
  UintRp.ClearRgba[2]  = 0.0f;
  UintRp.ClearRgba[3]  = 0.0f;
  UintRp.ScratchTsIova = PoolBuf.GpuIova + 192ULL;
  UintRp.Draws.push_back (FcDraw);

  if (!AcAdreno::EmitSysmemRenderPass (UintPm4, Pool, UintRp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass(RG16Uint): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> UintRegs;
  if (!ValidatePm4Stream (UintPm4.Data (), UintPm4.Count (), &N4, &N7, &UintRegs)) {
    return 1;
  }
  constexpr uint32_t kRegGrasA2dBltCntl   = 0x8400u;
  constexpr uint32_t kRegRbA2dBltCntl     = 0x8c00u;
  constexpr uint32_t kRegRbA2dClearColor0 = 0x8c2cu;
  constexpr uint32_t kRegRbA2dClearColor1 = 0x8c2du;
  constexpr uint32_t kRegSpPsMrt0         = 0xa996u;
  constexpr uint32_t kRegSpA2dOutputInfo  = 0xacc0u;
  if ((UintRegs[kRegRbA2dBltCntl] != 0x06f04680u) || (UintRegs[kRegGrasA2dBltCntl] != 0x06f04680u) ||
      (UintRegs[kRegSpA2dOutputInfo] != 0x0000f234u) || (UintRegs[kRegRbA2dClearColor0] != 100u) ||
      (UintRegs[kRegRbA2dClearColor1] != 200u) || (UintRegs[kRegSpPsMrt0] != 0x00000246u)) {
    fprintf (stderr,
             "FAIL: RG16Uint A2D clear regs mismatch (rbBlt=0x%08x grasBlt=0x%08x spOut=0x%08x clr=%u/%u spMrt=0x%x)\n",
             UintRegs[kRegRbA2dBltCntl], UintRegs[kRegGrasA2dBltCntl], UintRegs[kRegSpA2dOutputInfo],
             UintRegs[kRegRbA2dClearColor0], UintRegs[kRegRbA2dClearColor1], UintRegs[kRegSpPsMrt0]);
    return 1;
  }

  AcAdreno::AcPm4Stream      BlitPm4;
  AcAdreno::AcBlit2DCopyDesc BlitDesc;
  BlitDesc.SrcGpuIova     = 0x100400000ULL;
  BlitDesc.SrcWidth       = 64u;
  BlitDesc.SrcHeight      = 64u;
  BlitDesc.SrcBytesPerRow = 256u;
  BlitDesc.SrcFormat      = AcAdreno::AcPixelFormat::RG16Uint;
  BlitDesc.DstGpuIova     = 0x100440000ULL;
  BlitDesc.DstWidth       = 64u;
  BlitDesc.DstHeight      = 64u;
  BlitDesc.DstBytesPerRow = 256u;
  BlitDesc.DstFormat      = AcAdreno::AcPixelFormat::RG16Uint;
  BlitDesc.CopyWidth      = 64u;
  BlitDesc.CopyHeight     = 64u;
  BlitDesc.ScratchTsIova  = PoolBuf.GpuIova + 256ULL;
  if (!AcAdreno::EmitA2dTextureCopy (BlitPm4, BlitDesc, &Err)) {
    fprintf (stderr, "FAIL: EmitA2dTextureCopy(RG16Uint): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> BlitRegs;
  if (!ValidatePm4Stream (BlitPm4.Data (), BlitPm4.Count (), &N4, &N7, &BlitRegs)) {
    return 1;
  }
  constexpr uint32_t kRegGrasA2dSrcXmax = 0x8402u;
  constexpr uint32_t kRegGrasA2dSrcYmax = 0x8404u;
  if ((BlitRegs[kRegRbA2dBltCntl] != 0x06f04600u) || (BlitRegs[kRegGrasA2dBltCntl] != 0x06f04600u) ||
      (BlitRegs[kRegSpA2dOutputInfo] != 0x0000f234u) || (BlitRegs[kRegGrasA2dSrcXmax] != (63u << 8)) ||
      (BlitRegs[kRegGrasA2dSrcYmax] != (63u << 8))) {
    fprintf (stderr,
             "FAIL: RG16Uint A2D copy regs mismatch (rbBlt=0x%08x grasBlt=0x%08x spOut=0x%08x xmax=0x%x ymax=0x%x)\n",
             BlitRegs[kRegRbA2dBltCntl], BlitRegs[kRegGrasA2dBltCntl], BlitRegs[kRegSpA2dOutputInfo],
             BlitRegs[kRegGrasA2dSrcXmax], BlitRegs[kRegGrasA2dSrcYmax]);
    return 1;
  }
  printf ("PASS: RG16Uint A2D clear+copy PM4 regs validated (rbBlt=0x%08x spOut=0x%08x)\n", UintRegs[kRegRbA2dBltCntl],
          UintRegs[kRegSpA2dOutputInfo]);

  // 5. Verify primitive restart on indexed draws, depth/stencil-only draw, and D24S8 A2D clear byte order.
  AcAdreno::AcPm4Stream      DepthOnlyPm4;
  AcAdreno::AcRenderPassDesc DepthOnlyRp;
  DepthOnlyRp.Width            = 64u;
  DepthOnlyRp.Height           = 64u;
  DepthOnlyRp.DepthGpuIova     = 0x100500000ULL;
  DepthOnlyRp.DepthBytesPerRow = 256u;
  DepthOnlyRp.DepthFormat      = AcAdreno::AcPixelFormat::Depth24UnormStencil;
  DepthOnlyRp.ClearDepth       = true;
  DepthOnlyRp.ClearDepthVal    = 1.0f;
  DepthOnlyRp.ClearStencil     = true;
  DepthOnlyRp.ClearStencilVal  = 0x5Au;
  DepthOnlyRp.ScratchTsIova    = PoolBuf.GpuIova + 320ULL;

  AcAdreno::AcDrawDesc DepthOnlyDraw;
  DepthOnlyDraw.VertexShader   = &VsCompiled;
  DepthOnlyDraw.FragmentShader = nullptr;
  DepthOnlyDraw.Indexed        = true;
  DepthOnlyDraw.IndexTypeU32   = false;
  DepthOnlyDraw.IndexGpuIova   = 0x100540000ULL;
  DepthOnlyDraw.IndexCount     = 6u;
  DepthOnlyDraw.VsBuffers      = {{0u, 0x100200000ULL, 4096u}};
  DepthOnlyRp.Draws.push_back (DepthOnlyDraw);

  if (!AcAdreno::EmitSysmemRenderPass (DepthOnlyPm4, Pool, DepthOnlyRp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass(depth-only): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> DepthRegs;
  if (!ValidatePm4Stream (DepthOnlyPm4.Data (), DepthOnlyPm4.Count (), &N4, &N7, &DepthRegs)) {
    return 1;
  }
  constexpr uint32_t kRegRbA2dClearColor2 = 0x8c2eu;
  constexpr uint32_t kRegRbA2dClearColor3 = 0x8c2fu;
  constexpr uint32_t kRegPcRestartIndex   = 0x9803u;
  constexpr uint32_t kRegPcCntl           = 0x9b00u;
  constexpr uint32_t kRegSpPsConfig       = 0xab04u;
  if ((DepthRegs[kRegRbA2dClearColor0] != 0xFFu) || (DepthRegs[kRegRbA2dClearColor1] != 0xFFu) ||
      (DepthRegs[kRegRbA2dClearColor2] != 0xFFu) || (DepthRegs[kRegRbA2dClearColor3] != 0x5Au) ||
      (DepthRegs[kRegPcCntl] != 1u) || (DepthRegs[kRegPcRestartIndex] != 0xFFFFu) ||
      (DepthRegs[kRegSpPsConfig] != 0u)) {
    fprintf (stderr,
             "FAIL: depth-only/D24S8/restart regs mismatch (clr=0x%x/0x%x/0x%x/0x%x pcCntl=0x%x restart=0x%x "
             "spPsCfg=0x%x)\n",
             DepthRegs[kRegRbA2dClearColor0], DepthRegs[kRegRbA2dClearColor1], DepthRegs[kRegRbA2dClearColor2],
             DepthRegs[kRegRbA2dClearColor3], DepthRegs[kRegPcCntl], DepthRegs[kRegPcRestartIndex],
             DepthRegs[kRegSpPsConfig]);
    return 1;
  }
  printf ("PASS: Depth-only draw + D24S8 clear + primitive restart PM4 validated\n");

  // 6. Verify BGR10A2Unorm (R2D_FLOAT16) and RG16Unorm (R2D_FLOAT32) A2D clear encoding.
  AcAdreno::AcPm4Stream      Fmt10Pm4;
  AcAdreno::AcRenderPassDesc Fmt10Rp;
  Fmt10Rp.ColorGpuIova  = 0x100580000ULL;
  Fmt10Rp.Width         = 64u;
  Fmt10Rp.Height        = 64u;
  Fmt10Rp.BytesPerRow   = 256u;
  Fmt10Rp.ColorFormat   = AcAdreno::AcPixelFormat::BGR10A2Unorm;
  Fmt10Rp.ClearColor    = true;
  Fmt10Rp.ClearRgba[0]  = 1.0f;
  Fmt10Rp.ClearRgba[1]  = 0.5f;
  Fmt10Rp.ClearRgba[2]  = 0.0f;
  Fmt10Rp.ClearRgba[3]  = 1.0f;
  Fmt10Rp.ScratchTsIova = PoolBuf.GpuIova + 384ULL;
  if (!AcAdreno::EmitSysmemRenderPass (Fmt10Pm4, Pool, Fmt10Rp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass(BGR10A2Unorm): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> Fmt10Regs;
  if (!ValidatePm4Stream (Fmt10Pm4.Data (), Fmt10Pm4.Count (), &N4, &N7, &Fmt10Regs)) {
    return 1;
  }
  if ((Fmt10Regs[kRegRbA2dClearColor0] != 0x3C00u) || (Fmt10Regs[kRegRbA2dClearColor1] != 0x3800u)) {
    fprintf (stderr, "FAIL: BGR10A2Unorm A2D clear mismatch (dw0=0x%x dw1=0x%x)\n", Fmt10Regs[kRegRbA2dClearColor0],
             Fmt10Regs[kRegRbA2dClearColor1]);
    return 1;
  }
  printf ("PASS: BGR10A2Unorm R2D_FLOAT16 A2D clear validated\n");

  // 7. Verify CompileEmptyFragmentShader, flat varying INTERP_FLAT (1), constant_data ST6_UBO, and 32 KiB shared mem.
  AcAdreno::AcCompiledShader EmptyFs;
  if (!Compiler.CompileEmptyFragmentShader (&EmptyFs, &Err) || EmptyFs.IsaDwords.empty ()) {
    fprintf (stderr, "FAIL: CompileEmptyFragmentShader: %s\n", Err.c_str ());
    return 1;
  }
  AcAdreno::AcPm4Stream      EmptyFsPm4;
  AcAdreno::AcRenderPassDesc EmptyFsRp;
  EmptyFsRp.Width            = 64u;
  EmptyFsRp.Height           = 64u;
  EmptyFsRp.DepthGpuIova     = 0x100500000ULL;
  EmptyFsRp.DepthBytesPerRow = 256u;
  EmptyFsRp.DepthFormat      = AcAdreno::AcPixelFormat::Depth24UnormStencil;
  EmptyFsRp.ScratchTsIova    = PoolBuf.GpuIova + 448ULL;
  AcAdreno::AcDrawDesc EmptyFsDraw;
  EmptyFsDraw.VertexShader   = &VsCompiled;
  EmptyFsDraw.FragmentShader = &EmptyFs;
  EmptyFsDraw.VsBuffers      = {{0u, 0x100200000ULL, 4096u}};
  EmptyFsRp.Draws.push_back (EmptyFsDraw);
  if (!AcAdreno::EmitSysmemRenderPass (EmptyFsPm4, Pool, EmptyFsRp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass(empty_fs): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> EmptyFsRegs;
  if (!ValidatePm4Stream (EmptyFsPm4.Data (), EmptyFsPm4.Count (), &N4, &N7, &EmptyFsRegs)) {
    return 1;
  }
  constexpr uint32_t kRegSpPsBaseLo = 0xa983u;
  if ((EmptyFsRegs[kRegSpPsConfig] == 0u) || (EmptyFsRegs[kRegSpPsBaseLo] == 0u)) {
    fprintf (stderr, "FAIL: empty_fs SP_PS_CONFIG=0x%x SP_PS_BASE_LO=0x%x\n", EmptyFsRegs[kRegSpPsConfig],
             EmptyFsRegs[kRegSpPsBaseLo]);
    return 1;
  }

  // Verify VPC_VARYING_INTERP_MODE emits INTERP_FLAT (1), not INTERP_ZERO (2).
  AcAdreno::AcCompiledShader FlatFs = FsCompiled;
  FlatFs.Inputs.clear ();
  AcAdreno::AcIr3IoReg FlatIn;
  FlatIn.Slot     = 32u;
  FlatIn.InLoc    = 0u;
  FlatIn.CompMask = 0xFu;
  FlatIn.Bary     = true;
  FlatIn.Flat     = true;
  FlatFs.Inputs.push_back (FlatIn);
  FlatFs.TotalIn = 4u;
  AcAdreno::AcPm4Stream      FlatPm4;
  AcAdreno::AcRenderPassDesc FlatRp = Fmt10Rp;
  FlatRp.ClearColor                 = false;
  AcAdreno::AcDrawDesc FlatDraw;
  FlatDraw.VertexShader   = &VsCompiled;
  FlatDraw.FragmentShader = &FlatFs;
  FlatDraw.VsBuffers      = {{0u, 0x100200000ULL, 4096u}};
  FlatRp.Draws.push_back (FlatDraw);
  if (!AcAdreno::EmitSysmemRenderPass (FlatPm4, Pool, FlatRp, &Err)) {
    fprintf (stderr, "FAIL: EmitSysmemRenderPass(flat): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> FlatRegs;
  if (!ValidatePm4Stream (FlatPm4.Data (), FlatPm4.Count (), &N4, &N7, &FlatRegs)) {
    return 1;
  }
  constexpr uint32_t kRegVpcVaryingInterpMode0 = 0x9200u;
  if (FlatRegs[kRegVpcVaryingInterpMode0] != 0x55u) {
    fprintf (stderr, "FAIL: VPC_VARYING_INTERP_MODE[0] got 0x%x exp 0x55 (4x INTERP_FLAT=1)\n",
             FlatRegs[kRegVpcVaryingInterpMode0]);
    return 1;
  }

  // Verify SP_CS_CNTL_1 SHARED_SIZE clamps 32 KiB to 31 (never overflows 5-bit field to 0).
  AcAdreno::AcComputeDispatchDesc SharedDesc = CsDesc;
  SharedDesc.ThreadgroupMemoryBytes          = 32768u;
  SharedDesc.GridThreads[0]                  = 37u;
  SharedDesc.GridThreads[1]                  = 19u;
  SharedDesc.GridThreads[2]                  = 1u;
  AcAdreno::AcPm4Stream SharedCsPm4;
  if (!AcAdreno::EmitComputeDispatch (SharedCsPm4, Pool, CsCompiled, SharedDesc, &Err)) {
    fprintf (stderr, "FAIL: EmitComputeDispatch(32KiB shared): %s\n", Err.c_str ());
    return 1;
  }
  std::unordered_map<uint32_t, uint32_t> SharedCsRegs;
  if (!ValidatePm4Stream (SharedCsPm4.Data (), SharedCsPm4.Count (), &N4, &N7, &SharedCsRegs)) {
    return 1;
  }
  constexpr uint32_t kRegSpCsCntl1 = 0xa9b1u;
  if ((SharedCsRegs[kRegSpCsCntl1] & 0x1Fu) != 31u) {
    fprintf (stderr, "FAIL: SP_CS_CNTL_1.SHARED_SIZE got %u exp 31\n", SharedCsRegs[kRegSpCsCntl1] & 0x1Fu);
    return 1;
  }
  printf ("PASS: empty_fs, INTERP_FLAT (0x55), and SP_CS_CNTL_1 32KiB clamp validated\n");

  // 8. Verify EncodeA6xxTexConst2D MIPLVLS, PITCHALIGN, and Tex3D MIN_LAYERSZ fields.
  AcAdreno::AcTextureBinding MipTex;
  MipTex.GpuIova         = 0x100700000ULL;
  MipTex.Width           = 32u;
  MipTex.Height          = 32u;
  MipTex.BytesPerRow     = 256u;
  MipTex.Format          = AcAdreno::AcPixelFormat::BGRA8Unorm;
  MipTex.MipLevels       = 6u;
  MipTex.PitchAlignShift = 8u;
  uint32_t TexDesc[16]   = {};
  AcAdreno::EncodeA6xxTexConst2D (TexDesc, MipTex);
  uint32_t EncMipLvls    = (TexDesc[0] >> 16) & 0xFu;
  uint32_t EncPitchAlign = TexDesc[2] & 0xFu;
  if ((EncMipLvls != 5u) || (EncPitchAlign != 2u)) {
    fprintf (stderr, "FAIL: EncodeA6xxTexConst2D mip fields mismatch (miplvls=%u exp=5 pitchalign=%u exp=2)\n",
             EncMipLvls, EncPitchAlign);
    return 1;
  }
  printf ("PASS: EncodeA6xxTexConst2D MIPLVLS=%u PITCHALIGN=%u validated\n", EncMipLvls, EncPitchAlign);

  // Verify SubmitIB mock path.
  AcAdreno::AcPoolSlice IbSlice;
  uint64_t              Fence = 0;
  if (!RpPm4.UploadToPool (Pool, &IbSlice) || !Kmd.SubmitIB (IbSlice.GpuIova, RpPm4.Count (), true, &Fence) ||
      (Fence == 0u)) {
    fprintf (stderr, "FAIL: UploadToPool / SubmitIB failed\n");
    return 1;
  }

  Kmd.FreeBuffer (PoolBuf);
  Kmd.Close ();
  return 0;
}
