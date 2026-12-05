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
