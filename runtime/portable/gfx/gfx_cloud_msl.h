/*
 * One group of 256 threads integrates the sky into struct sky_light.
 * XI's cloud layers blend in display space. Decode the composite once.
 */
#pragma once

static const char CLOUD_MSL[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"static float3 radiance(texture2d_array<float, access::read> sky,\n"
	"                       uint2 p, uint face) {\n"
	"  return pow(max(sky.read(p, face).rgb, 0.f), float3(2.2f));\n"
	"}\n"
	"kernel void cloud_reduce(\n"
	"    texture2d_array<float, access::read> sky [[texture(0)]],\n"
	"    device float4 *light [[buffer(0)]],\n"
	"    uint id [[thread_index_in_threadgroup]]) {\n"
	"  float4x4 sum = float4x4(0.f);\n"
	"  uint n = sky.get_width();\n"
	"  for (uint i = id; i < n * n; i += 256) {\n"
	"    uint2 p = uint2(i % n, i / n);\n"
	"    float2 uv = (float2(p) + .5f) * (2.f / n) - 1.f;\n"
	"    float r = rsqrt(1.f + dot(uv, uv));\n"
	/* The solid angle of a cube texel falls off as distance cubed. */
	"    float w = r * r * r;\n"
	"    float4 top = float4(radiance(sky, p, 2), 1.f) * w;\n"
	"    sum[0] += top * r;\n"
	"    sum[1] += top * sqrt(saturate(1.f - r * r));\n"
	"    if (r > .96f) sum[3] += top;\n"
	/* Only the upper half of each side faces the sky. Face 3 is down. */
	"    if (uv.y >= 0.f) continue;\n"
	"    float h = -uv.y * r;\n"
	"    float3 rgb = radiance(sky, p, 0) + radiance(sky, p, 1)\n"
	"               + radiance(sky, p, 4) + radiance(sky, p, 5);\n"
	"    float4 sides = float4(rgb, 4.f) * w;\n"
	"    sum[0] += sides * h;\n"
	"    sum[1] += sides * sqrt(1.f - h * h);\n"
	"    if (h < .04f) sum[2] += sides;\n"
	"  }\n"
	"  threadgroup float4x4 tile[256];\n"
	"  tile[id] = sum;\n"
	"  for (uint k = 128; k; k >>= 1) {\n"
	"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"    if (id < k) tile[id] += tile[id + k];\n"
	"  }\n"
	"  if (id == 0) {\n"
	"    for (uint i = 0; i < 4; ++i) {\n"
	"      float4 a = tile[0][i];\n"
	"      light[i] = float4(a.rgb / max(a.w, 1e-6f), i == 0);\n"
	"    }\n"
	"  }\n"
	"}\n";
