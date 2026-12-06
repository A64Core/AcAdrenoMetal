/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <metal_stdlib>
using namespace metal;

struct QuadOut {
  float4 position [[position]];
  float2 uv;
};

struct ColorOut {
  float4 position [[position]];
  float4 color;
};

struct FlatOut {
  float4 position [[position]];
  float4 color [[flat]];
};

struct PackedIn {
  float2 pos [[attribute(0)]];
  float4 col [[attribute(1)]];
  float2 uv [[attribute(2)]];
  half2  extra [[attribute(3)]];
};

struct InstancedIn {
  float2 pos [[attribute(0)]];
  float4 rect [[attribute(1)]];  // xy = offset, zw = scale
  float4 color [[attribute(2)]];
};

vertex QuadOut cts_quad_vs(const device float4 *verts [[buffer(0)]],
                           constant float4     &params [[buffer(1)]],
                           uint                 vid [[vertex_id]])
{
  QuadOut out;
  float4  v    = verts[vid];
  out.position = float4(v.x, v.y, params.x, 1.0f);
  out.uv       = v.zw;
  return out;
}

fragment float4 cts_solid_fs(QuadOut in [[stage_in]], constant float4 &color [[buffer(0)]])
{
  (void)in;
  return color;
}

fragment float4 cts_tex_sample_fs(QuadOut          in [[stage_in]],
                                  texture2d<float> tex [[texture(0)]],
                                  sampler          samp [[sampler(0)]])
{
  return tex.sample(samp, in.uv);
}

fragment float4 cts_tex_sample_lod_fs(QuadOut          in [[stage_in]],
                                      texture2d<float> tex [[texture(0)]],
                                      sampler          samp [[sampler(0)]],
                                      constant float4 &params [[buffer(0)]])
{
  return tex.sample(samp, in.uv, level(params.x));
}

fragment float4 cts_tex_read_off_fs(QuadOut          in [[stage_in]],
                                    texture2d<float> tex [[texture(0)]],
                                    constant uint4  &params [[buffer(0)]])
{
  uint2 coord = uint2(uint(in.position.x), uint(in.position.y));
  uint2 off   = uint2(params.x, params.y);
  uint2 maxC  = uint2(tex.get_width() - 1u, tex.get_height() - 1u);
  return tex.read(min(coord + off, maxC));
}

fragment float4 cts_front_face_fs(QuadOut in [[stage_in]], bool frontFacing [[front_facing]])
{
  (void)in;
  return frontFacing ? float4(0.0f, 1.0f, 0.0f, 1.0f) : float4(1.0f, 0.0f, 0.0f, 1.0f);
}

fragment float4 cts_add_channel_fs(QuadOut          in [[stage_in]],
                                   texture2d<float> tex [[texture(0)]],
                                   sampler          samp [[sampler(0)]],
                                   constant float4 &delta [[buffer(0)]])
{
  return tex.sample(samp, in.uv) + delta;
}

vertex ColorOut cts_packed_attr_vs(PackedIn in [[stage_in]])
{
  ColorOut out;
  out.position = float4(in.pos, 0.0f, 1.0f);
  // Combine UChar4Normalized (col.xy), Short2Normalized (uv.x), and Half2 (extra.x) into output RGBA.
  out.color = float4(in.col.x, in.col.y, in.uv.x * 0.5f + 0.5f, float(in.extra.x));
  return out;
}

vertex ColorOut cts_instanced_vs(InstancedIn in [[stage_in]])
{
  ColorOut out;
  float2   p   = in.pos * in.rect.zw + in.rect.xy;
  out.position = float4(p, 0.0f, 1.0f);
  out.color    = in.color;
  return out;
}

fragment float4 cts_vcolor_fs(ColorOut in [[stage_in]])
{
  return in.color;
}

vertex FlatOut cts_flat_vs(const device float4 *posBuf [[buffer(0)]],
                           const device float4 *colBuf [[buffer(1)]],
                           uint                 vid [[vertex_id]])
{
  FlatOut out;
  out.position = float4(posBuf[vid].xy, 0.0f, 1.0f);
  out.color    = colBuf[vid];
  return out;
}

fragment float4 cts_flat_fs(FlatOut in [[stage_in]])
{
  return in.color;
}

kernel void cts_non_mult_cs(device uint      *outBuf [[buffer(0)]],
                            constant uint4   &dims [[buffer(1)]],
                            uint2             gid [[thread_position_in_grid]],
                            uint2             grid [[threads_per_grid]])
{
  if ((gid.x < dims.x) && (gid.y < dims.y)) {
    outBuf[gid.y * dims.x + gid.x] = (gid.y << 16u) | gid.x;
  }
  if ((gid.x == 0u) && (gid.y == 0u)) {
    outBuf[dims.x * dims.y]     = grid.x;
    outBuf[dims.x * dims.y + 1] = grid.y;
  }
}

kernel void cts_tg_blur_cs(const device float *inBuf [[buffer(0)]],
                           device float       *outBuf [[buffer(1)]],
                           uint                lid [[thread_position_in_threadgroup]],
                           uint                gid [[thread_position_in_grid]])
{
  threadgroup float sh[64];
  sh[lid] = inBuf[gid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint  prev  = (lid > 0u) ? (lid - 1u) : 0u;
  uint  next  = (lid < 63u) ? (lid + 1u) : 63u;
  outBuf[gid] = (sh[prev] + sh[lid] * 2.0f + sh[next]) * 0.25f;
}

kernel void cts_write_tex_cs(texture2d<float, access::write> outTex [[texture(0)]],
                             uint2                           gid [[thread_position_in_grid]])
{
  if ((gid.x < outTex.get_width()) && (gid.y < outTex.get_height())) {
    float r = float(gid.x) / float(max(outTex.get_width() - 1u, 1u));
    float g = float(gid.y) / float(max(outTex.get_height() - 1u, 1u));
    outTex.write(float4(r, g, 0.5f, 1.0f), gid);
  }
}

kernel void cts_read_tex_cs(texture2d<float, access::read> inTex [[texture(0)]],
                            device float4                 *outBuf [[buffer(0)]],
                            uint2                          gid [[thread_position_in_grid]])
{
  if ((gid.x < inTex.get_width()) && (gid.y < inTex.get_height())) {
    outBuf[gid.y * inTex.get_width() + gid.x] = inTex.read(gid);
  }
}

// ============================================================================
// CTS v2 Shaders: Full Formats, Views/Types, Samplers, Intrinsics, FBFetch, MRT
// ============================================================================

struct PointOut {
  float4 position [[position]];
  float  pointSize [[point_size]];
  float4 color;
};

struct Mrt2Out {
  float4 rt0 [[color(0)]];
  float4 rt1 [[color(1)]];
};

constant float4 kCtsLut[4] = {
  float4(0.25f, 0.50f, 0.75f, 1.0f),
  float4(0.50f, 0.25f, 0.75f, 1.0f),
  float4(0.75f, 0.50f, 0.25f, 1.0f),
  float4(0.10f, 0.80f, 0.40f, 1.0f),
};

fragment uint4 cts_solid_u32_fs(QuadOut in [[stage_in]], constant uint4 &color [[buffer(0)]])
{
  (void)in;
  return color;
}

fragment int4 cts_solid_i32_fs(QuadOut in [[stage_in]], constant int4 &color [[buffer(0)]])
{
  (void)in;
  return color;
}

fragment float4 cts_read_u32_fs(QuadOut in [[stage_in]], texture2d<uint> tex [[texture(0)]])
{
  uint2 c = uint2(min(uint(in.position.x), tex.get_width() - 1u),
                  min(uint(in.position.y), tex.get_height() - 1u));
  uint4 v = tex.read(c);
  return float4(v) / 255.0f;
}

fragment float4 cts_read_i32_fs(QuadOut in [[stage_in]], texture2d<int> tex [[texture(0)]])
{
  uint2 c = uint2(min(uint(in.position.x), tex.get_width() - 1u),
                  min(uint(in.position.y), tex.get_height() - 1u));
  int4  v = tex.read(c);
  return clamp((float4(v) / 127.0f) * 0.5f + 0.5f, 0.0f, 1.0f);
}

fragment float4 cts_tex_sample_snorm_fs(QuadOut          in [[stage_in]],
                                        texture2d<float> tex [[texture(0)]],
                                        sampler          samp [[sampler(0)]])
{
  // Map [-1, 1] signed normalized sample into [0, 1] for BGRA8 verification.
  return clamp(tex.sample(samp, in.uv) * 0.5f + 0.5f, 0.0f, 1.0f);
}

fragment float4 cts_tex_sample_bias_fs(QuadOut          in [[stage_in]],
                                       texture2d<float> tex [[texture(0)]],
                                       sampler          samp [[sampler(0)]],
                                       constant float4 &params [[buffer(0)]])
{
  return tex.sample(samp, in.uv, bias(params.x));
}

fragment float4 cts_tex_sample_grad_fs(QuadOut          in [[stage_in]],
                                       texture2d<float> tex [[texture(0)]],
                                       sampler          samp [[sampler(0)]],
                                       constant float4 &params [[buffer(0)]])
{
  return tex.sample(samp, in.uv, gradient2d(float2(params.x, 0.0f), float2(0.0f, params.y)));
}

fragment float4 cts_tex_gather_fs(QuadOut          in [[stage_in]],
                                  texture2d<float> tex [[texture(0)]],
                                  sampler          samp [[sampler(0)]],
                                  constant float4 &params [[buffer(0)]])
{
  (void)in;
  return tex.gather(samp, params.xy, int2(0), component::x);
}

fragment float4 cts_tex_query_fs(QuadOut in [[stage_in]], texture2d<float> tex [[texture(0)]])
{
  (void)in;
  return float4(float(tex.get_width()) / 255.0f,
                float(tex.get_height()) / 255.0f,
                float(tex.get_num_mip_levels()) / 16.0f,
                1.0f);
}

fragment float4 cts_tex_pixel_coord_fs(QuadOut          in [[stage_in]],
                                       texture2d<float> tex [[texture(0)]],
                                       sampler          samp [[sampler(0)]],
                                       constant float4 &dims [[buffer(0)]])
{
  return tex.sample(samp, in.uv * dims.xy + dims.zw);
}

fragment float4 cts_tex1d_sample_fs(QuadOut          in [[stage_in]],
                                    texture1d<float> tex [[texture(0)]],
                                    sampler          samp [[sampler(0)]])
{
  return tex.sample(samp, in.uv.x);
}

fragment float4 cts_tex3d_sample_fs(QuadOut          in [[stage_in]],
                                    texture3d<float> tex [[texture(0)]],
                                    sampler          samp [[sampler(0)]],
                                    constant float4 &params [[buffer(0)]])
{
  return tex.sample(samp, float3(in.uv, params.x));
}

fragment float4 cts_texcube_sample_fs(QuadOut            in [[stage_in]],
                                      texturecube<float> tex [[texture(0)]],
                                      sampler            samp [[sampler(0)]],
                                      constant float4   &dir [[buffer(0)]])
{
  (void)in;
  return tex.sample(samp, dir.xyz);
}

fragment float4 cts_tex2d_array_sample_fs(QuadOut                in [[stage_in]],
                                          texture2d_array<float> tex [[texture(0)]],
                                          sampler                samp [[sampler(0)]],
                                          constant uint4        &params [[buffer(0)]])
{
  return tex.sample(samp, in.uv, params.x);
}

fragment float4 cts_nv12_sample_fs(QuadOut          in [[stage_in]],
                                   texture2d<float> yTex [[texture(0)]],
                                   texture2d<float> uvTex [[texture(1)]],
                                   sampler          samp [[sampler(0)]])
{
  float  y  = yTex.sample(samp, in.uv).r;
  float2 uv = uvTex.sample(samp, in.uv).rg - float2(0.5f, 0.5f);
  float  r  = clamp(y + 1.402f * uv.y, 0.0f, 1.0f);
  float  g  = clamp(y - 0.344136f * uv.x - 0.714136f * uv.y, 0.0f, 1.0f);
  float  b  = clamp(y + 1.772f * uv.x, 0.0f, 1.0f);
  return float4(r, g, b, 1.0f);
}

fragment float4 cts_deriv_fs(QuadOut in [[stage_in]])
{
  float gx = abs(dfdx(in.uv.x)) * 64.0f;
  float gy = abs(dfdy(in.uv.y)) * 64.0f;
  float fw = fwidth(in.uv.x) * 64.0f;
  return clamp(float4(gx, gy, fw, 1.0f), 0.0f, 1.0f);
}

fragment float4 cts_half_const_discard_fs(QuadOut in [[stage_in]], constant uint4 &params [[buffer(0)]])
{
  if (in.position.x < 32.0f) {
    discard_fragment();
  }
  uint  idx  = params.x & 3u;
  half4 base = half4(kCtsLut[idx]);
  // Exercise private thread-local array indexing (pvtmem) alongside half4 math.
  float scratch[8];
  for (uint i = 0u; i < 8u; ++i) {
    scratch[i] = float(i) * 0.02f;
  }
  half delta = half(scratch[params.y & 7u]);
  half4 res  = clamp(base + half4(delta, -delta, delta, 0.0h), half4(0.0h), half4(1.0h));
  return float4(res);
}

fragment half4 cts_fbfetch_fs(QuadOut in [[stage_in]],
                              half4   dst [[color(0)]],
                              constant float4 &addCol [[buffer(0)]])
{
  (void)in;
  return clamp(dst * half4(0.5h) + half4(addCol), half4(0.0h), half4(1.0h));
}

fragment Mrt2Out cts_mrt2_fs(QuadOut         in [[stage_in]],
                             constant float4 &c0 [[buffer(0)]],
                             constant float4 &c1 [[buffer(1)]])
{
  (void)in;
  Mrt2Out out;
  out.rt0 = c0;
  out.rt1 = c1;
  return out;
}

vertex PointOut cts_point_vs(const device float4 *verts [[buffer(0)]],
                             constant float4     &color [[buffer(1)]],
                             uint                 vid [[vertex_id]])
{
  PointOut out;
  out.position  = float4(verts[vid].xy, 0.0f, 1.0f);
  out.pointSize = verts[vid].z;
  out.color     = color;
  return out;
}

fragment float4 cts_point_fs(PointOut in [[stage_in]])
{
  return in.color;
}

kernel void cts_3d_atomic_simd_cs(device atomic_uint *atomicCnt [[buffer(0)]],
                                  device uint        *outBuf [[buffer(1)]],
                                  constant uint4     &dims [[buffer(2)]],
                                  uint3               gid [[thread_position_in_grid]],
                                  uint3               grid [[threads_per_grid]],
                                  uint                lane [[thread_index_in_simdgroup]])
{
  float simdCount = simd_sum(1.0f);
  if ((gid.x < dims.x) && (gid.y < dims.y) && (gid.z < dims.z)) {
    atomic_fetch_add_explicit(&atomicCnt[0], 1u, memory_order_relaxed);
    uint idx    = (gid.z * dims.y + gid.y) * dims.x + gid.x;
    outBuf[idx] = (gid.z << 16u) | (gid.y << 8u) | gid.x;
  }
  if ((gid.x == 0u) && (gid.y == 0u) && (gid.z == 0u) && (lane == 0u)) {
    uint base        = dims.x * dims.y * dims.z;
    outBuf[base + 0] = grid.x;
    outBuf[base + 1] = grid.y;
    outBuf[base + 2] = grid.z;
    outBuf[base + 3] = uint(simdCount + 0.5f);
  }
}
