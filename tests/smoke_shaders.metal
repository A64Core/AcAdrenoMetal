/*
 * Copyright (c) 2026, A64Core Contributors. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <metal_stdlib>
using namespace metal;

kernel void
smoke_cs (device const float *inBuf [[buffer (0)]], device float *outBuf [[buffer (1)]],
          constant float2 &params [[buffer (2)]], uint gid [[thread_position_in_grid]])
{
  outBuf[gid] = inBuf[gid] * params.x + params.y;
}

struct VsOut {
  float4 position [[position]];
  float2 texcoord [[user (texcoord)]];
};

vertex VsOut
quad_vs (constant float4 *verts [[buffer (0)]], uint vid [[vertex_id]])
{
  float4 v = verts[vid];
  VsOut  out;
  out.position = float4 (v.x, v.y, 0.0f, 1.0f);
  out.texcoord = float2 (v.z, v.w);
  return out;
}

fragment float4
solid_fs (VsOut in [[stage_in]])
{
  (void)in;
  return float4 (1.0f, 0.0f, 0.0f, 1.0f);
}

fragment float4
tex_ext_fs (VsOut in [[stage_in]], texture2d<float> tex [[texture (0)]], sampler samp [[sampler (0)]])
{
  return tex.sample (samp, in.texcoord);
}

fragment float4
tex_constexpr_fs (VsOut in [[stage_in]], texture2d<float> tex [[texture (0)]])
{
  constexpr sampler s (coord::normalized, address::clamp_to_edge, filter::nearest);
  return tex.sample (s, in.texcoord);
}
