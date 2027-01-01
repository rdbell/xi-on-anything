/* Materials for the scene renderer. PM matches metal_pbr_uniform. */
#pragma once

#include "gfx_pbr_glsl.h"

#define PBR_TYPES_MSL             \
	"#define vec2 float2\n"   \
	"#define vec3 float3\n"   \
	"#define mat2 float2x2\n" \
	"#define sat saturate\n"  \
	"#define dFdx dfdx\n"     \
	"#define dFdy dfdy\n"

#define PBR_END_MSL     \
	"#undef dFdy\n" \
	"#undef dFdx\n" \
	"#undef sat\n"  \
	"#undef mat2\n" \
	"#undef vec3\n" \
	"#undef vec2\n"

#define PBR_MSL                                                               \
	"struct PM {\n"                                                       \
	"  float4 scale, extra, color, emission, camera;\n"                   \
	"  uint flags;\n"                                                     \
	"  float water, has_water, time;\n"                                   \
	"  float4 canopy, bark;\n"                                            \
	"  float mip_scale;\n"                                                \
	"  uint door_shade, lamp_fade, limbs;\n"                              \
	"};\n"                                                                \
	"struct Surface {\n"                                                  \
	"  float3 n, v, base, f0;\n"                                          \
	"  float a2, rough, metal, ao, alpha, boost, skin, sheen;\n"          \
	"  float visibility, leaf;\n"                                         \
	"  bool water;\n"                                                     \
	"};\n"                                                                \
	"static float3 pbr_linear(float3 c) {\n"                              \
	"  return pow(max(c, 0.0), float3(2.2));\n"                           \
	"}\n"                                                                 \
	"static float pbr_day(float3 amb) {\n"                                \
	"  return clamp(dot(amb, float3(0.299, 0.587, 0.114)) * 2.15,\n"      \
	"               0.04, 1.0);\n"                                        \
	"}\n"                                                                 \
	"static float3 pbr_sun_tint(float day) {\n"                           \
	"  return mix(float3(1), float3(1.12, 1, 0.84), day * day);\n"        \
	"}\n"                                                                 \
	"static float2 pbr_hash(float2 p) {\n"                                \
	"  float3 v = fract(p.xyx * float3(0.1031, 0.1030, 0.0973));\n"       \
	"  v += dot(v, v.yzx + 33.33);\n"                                     \
	"  return fract((v.xx + v.yz) * v.zy);\n"                             \
	"}\n"                                                                 \
	"static float4 pbr_sample(texture2d<float> t, sampler s,\n"           \
	"                         float2 uv, float2 dx, float2 dy,\n"         \
	"                         bool tile) {\n"                             \
	"  if (!tile) return t.sample(s, uv, gradient2d(dx, dy));\n"          \
	"  float2 q =\n"                                                      \
	"      float2(uv.x, 1.15470054 * uv.y - 0.57735027 * uv.x) * 1.15;\n" \
	"  float2 i = floor(q), f = fract(q);\n"                              \
	"  float3 w = float3(1.0 - f.x - f.y, f.x, f.y);\n"                   \
	"  float2 b = i + float2(1, 0), c = i + float2(0, 1);\n"              \
	"  if (w.x < 0.0) {\n"                                                \
	"    i += 1.0;\n"                                                     \
	"    w = float3(-w.x, 1.0 - f.y, 1.0 - f.x);\n"                       \
	"  }\n"                                                               \
	"  w = pow(max(w, 1e-4), float3(3.5));\n"                             \
	"  w /= w.x + w.y + w.z;\n"                                           \
	"  return t.sample(s, uv + pbr_hash(i), gradient2d(dx, dy)) *\n"      \
	"             w.x +\n"                                                \
	"         t.sample(s, uv + pbr_hash(b), gradient2d(dx, dy)) *\n"      \
	"             w.y +\n"                                                \
	"         t.sample(s, uv + pbr_hash(c), gradient2d(dx, dy)) * w.z;\n" \
	"}\n"                                                                 \
	"static float2 pbr_parallax(texture2d<float> t, sampler s,\n"         \
	"                           float2 uv, float2 dx, float2 dy,\n"       \
	"                           float3 v, float scale) {\n"               \
	"  float2 step = -v.xy / max(v.z, 0.35) * (scale / 16.0);\n"          \
	"  float prev = 1.0;\n"                                               \
	"  for (int j = 0; j < 16; j++) {\n"                                  \
	"    float d = 1.0 - float(j) / 16.0 -\n"                             \
	"              t.sample(s, uv, gradient2d(dx, dy)).a;\n"              \
	"    if (d <= 0.0)\n"                                                 \
	"      return uv - step * saturate(-d / max(prev - d, 1e-5));\n"      \
	"    prev = d;\n"                                                     \
	"    uv += step;\n"                                                   \
	"  }\n"                                                               \
	"  return uv;\n"                                                      \
	"}\n"                                                                 \
	"/* Plant sheets also contain bark. Only bend the leaf normals. */\n" \
	"static float pbr_leaf(thread Surface& r, float3 n, float3 pos,\n"    \
	"                      float3 color, float4 nearby, float time) {\n"  \
	"  float green = color.g - max(color.r, color.b);\n"                  \
	"  float leaf = smoothstep(-0.015, 0.055, green);\n"                  \
	"  /* Solid leaves have half alpha in the source art. */\n"           \
	"  float edge = 1.0 - saturate(2.0 * nearby.a);\n"                    \
	"  float relief = clamp((color.g - nearby.g) * 3.0, -0.4, 0.4);\n"    \
	"  float thin = leaf * saturate(0.48 + 0.5 * edge + relief);\n"       \
	"  float phase = dot(pos, float3(1.7, 0.8, 1.1));\n"                  \
	"  float gust = sin(phase - time * 1.4);\n"                           \
	"  float flutter = sin(phase * 3.7 + 3.0 * pos.y - time * 3.8);\n"    \
	"  float3 wind = float3(gust, flutter * 0.45, gust * 0.6);\n"         \
	"  r.n = normalize(r.n + (r.n - n) * (1.8 * leaf) +\n"                \
	"                  wind * (0.13 * thin));\n"                          \
	"  r.ao *= 1.0 + leaf * (relief * 0.65 - 0.08);\n"                    \
	"  return thin;\n"                                                    \
	"}\n"                                                                 \
	"static Surface pbr_surface(constant PM& m, float3 pos, float3 n,\n"  \
	"                           float2 uv, float3 tint,\n"                \
	"                           texture2d<float> t, sampler s,\n"         \
	"                           texture2d<float> nm,\n"                   \
	"                           texture2d<float> orm,\n"                  \
	"                           texture2d<float> orig, bool actor,\n"     \
	"                           bool env, bool cutout, float aa,\n"       \
	"                           float3 sun, bool rt = false) {\n"         \
	"  Surface r;\n"                                                      \
	"  float3 eye = m.camera.xyz - pos;\n"                                \
	"  r.v = eye * rsqrt(max(dot(eye, eye), 1e-8));\n"                    \
	"  r.n = n;\n"                                                        \
	"  r.visibility = 1.0;\n"                                             \
	"  bool tile = (m.flags & 256u) != 0u;\n"                             \
	"  bool model = (m.flags & 128u) != 0u;\n"                            \
	"  uint stone = (1u << 22) | 32u | 1024u | 2048u;\n"                  \
	"  bool masonry = !actor && !model && !tile && !cutout &&\n"          \
	"                 (m.flags & stone) == stone;\n"                      \
	"  bool floor_tile = tile && !actor && abs(n.y) > 0.65;\n"            \
	"  if (floor_tile) uv = pos.xz * 0.34;\n"                             \
	"  float2 du = dfdx(uv), dv = dfdy(uv);\n"                            \
	"  float2 dx = du * m.mip_scale, dy = dv * m.mip_scale;\n"            \
	"  float h = 1.0;\n"                                                  \
	"  if (m.flags & 1024u) {\n"                                          \
	"    float3 px = dfdx(pos), py = dfdy(pos);\n"                        \
	"    float3 a = cross(py, n), b = cross(n, px);\n"                    \
	"    float3 T = a * du.x + b * dv.x, B = a * du.y + b * dv.y;\n"      \
	"    if (floor_tile) {\n"                                             \
	"      T = normalize(float3(1, 0, 0) - n * n.x);\n"                   \
	"      B = normalize(cross(n, T));\n"                                 \
	"    }\n"                                                             \
	"    float len = max(dot(T, T), dot(B, B));\n"                        \
	"    if (len > 1e-12) {\n"                                            \
	"      float inv = rsqrt(len);\n"                                     \
	"      /* Remove the projection sign, keeping mirrored UVs. */\n"     \
	"      if (!floor_tile && dot(px, a) < 0.0) inv = -inv;\n"            \
	"      T *= inv;\n"                                                   \
	"      B *= inv;\n"                                                   \
	"      if (!tile && (m.flags & 32u)) {\n"                             \
	"        float3 v = float3(dot(r.v, T), dot(r.v, B), dot(r.v, n));\n" \
	"        float fade =\n"                                              \
	"            (1.0 - smoothstep(10.0, 75.0, length(eye))) *\n"         \
	"            smoothstep(0.16, 0.48, v.z);\n"                          \
	"        if (m.extra.x * fade > 0.001)\n"                             \
	"          uv = pbr_parallax(nm, s, uv, dx, dy, v,\n"                 \
	"                            m.extra.x * fade);\n"                    \
	"      }\n"                                                           \
	"      float4 ns = pbr_sample(nm, s, uv, dx, dy, tile);\n"            \
	"      float2 xy = ns.xy * 2.0 - 1.0;\n"                              \
	"      if (!model || rt) xy.y = -xy.y;\n"                             \
	"      if (masonry) xy *= rsqrt(1.2 + 2.0 * dot(xy, xy));\n"          \
	"      float z = sqrt(max(1.0 - dot(xy, xy), 0.0));\n"                \
	"      r.n = normalize((T * xy.x + B * xy.y) * m.scale.x +\n"         \
	"                      n * max(z, 0.25));\n"                          \
	"      h = ns.a;\n"                                                   \
	"      if (!tile && (m.flags & 32u) && dot(n, sun) > 0.12) {\n"       \
	"        float scale =\n"                                             \
	"            m.extra.x *\n"                                           \
	"            (1.0 - smoothstep(10.0, 60.0, length(eye)));\n"          \
	"        float2 dir = float2(dot(sun, T), dot(sun, B)) /\n"           \
	"                     max(dot(n, sun), 0.35);\n"                      \
	"        float2 step = dir *\n"                                       \
	"                      min(1.0, 2.0 / max(length(dir), 1e-6)) *\n"    \
	"                      scale * 0.2;\n"                                \
	"        float occ = 0.0;\n"                                          \
	"        for (int j = 1; j <= 5 && scale > 0.001; j++) {\n"           \
	"          float d = nm.sample(s, uv + step * float(j),\n"            \
	"                              gradient2d(dx, dy))\n"                 \
	"                        .a;\n"                                       \
	"          occ = max(occ, (d - mix(h, 1.0, 0.2 * j)) * (2.6 / j));\n" \
	"        }\n"                                                         \
	"        r.visibility = clamp(1.0 - occ * 2.2, 0.22, 1.0);\n"         \
	"      }\n"                                                           \
	"    }\n"                                                             \
	"  }\n"                                                               \
	"  float4 texel = pbr_sample(t, s, uv, dx, dy, tile);\n"              \
	"  if ((m.flags & 24u) == 24u)\n"                                     \
	"    texel.a = orig.sample(s, uv, gradient2d(dx, dy)).a;\n"           \
	"  r.alpha = texel.a * m.color.a;\n"                                  \
	"  float3 map = model ? float3(1.0) : float3(1.0, 0.72, 0.0);\n"      \
	"  if (m.flags & 2048u)\n"                                            \
	"    map = pbr_sample(orm, s, uv, dx, dy, tile).rgb;\n"               \
	"  float3 color = saturate(texel.rgb * tint);\n"                      \
	"  r.base = pbr_linear(color) * m.color.rgb;\n"                       \
	"  r.rough = clamp(map.g * m.scale.y, 0.06, 0.98);\n"                 \
	"  r.metal = saturate(map.b * m.scale.z);\n"                          \
	"  r.skin = m.extra.z;\n"                                             \
	"  r.sheen = m.extra.w;\n"                                            \
	"  if (actor && !model && !(m.flags & 2048u)) {\n"                    \
	"    float lum = dot(color, float3(0.299, 0.587, 0.114));\n"          \
	"    float hi = max(color.r, max(color.g, color.b));\n"               \
	"    float sat = (hi - min(color.r, min(color.g, color.b))) /\n"      \
	"                max(hi, 1e-4);\n"                                    \
	"    float skin = smoothstep(0.02, 0.08, color.r - color.g) *\n"      \
	"                 smoothstep(0.015, 0.06, color.g - color.b) *\n"     \
	"                 smoothstep(0.14, 0.24, sat) *\n"                    \
	"                 (1.0 - smoothstep(0.50, 0.68, sat)) *\n"            \
	"                 smoothstep(0.12, 0.26, lum);\n"                     \
	"    if (env) skin = 0.0;\n"                                          \
	"    r.metal = env ? 0.72\n"                                          \
	"                  : 0.42 * smoothstep(0.32, 0.68, lum) *\n"          \
	"                        (1.0 - smoothstep(0.06, 0.22, sat));\n"      \
	"    r.rough = mix(0.76, 0.30, r.metal) - skin * 0.16;\n"             \
	"    r.skin = max(r.skin, skin * 0.65);\n"                            \
	"    r.sheen =\n"                                                     \
	"        max(r.sheen, (1.0 - r.metal) * (1.0 - skin) * 0.34);\n"      \
	"  }\n"                                                               \
	"  if (actor && (m.flags & 2048u) && r.skin < 0.01) {\n"              \
	"    r.sheen =\n"                                                     \
	"        max(r.sheen, (1.0 - r.metal) *\n"                            \
	"                         smoothstep(0.55, 0.85, r.rough) * 0.28);\n" \
	"  }\n"                                                               \
	"  if (tile) {\n"                                                     \
	"    float broad =\n"                                                 \
	"        pbr_wvn(pos.xz * 0.16 + pos.y * 0.11) * 0.65 +\n"            \
	"        pbr_wvn(pos.xz * 0.42 - float2(4.1, 2.7)) * 0.35;\n"         \
	"    r.base *= mix(float3(0.86, 0.85, 0.82),\n"                       \
	"                  float3(1.14, 1.11, 1.06), broad);\n"               \
	"  }\n"                                                               \
	"  r.water = (m.flags & 4u) &&\n"                                     \
	"            (m.has_water < 0.5 || abs(pos.y - m.water) < 0.18) &&\n" \
	"            abs(n.y) > 0.92;\n"                                      \
	"  if (r.water) {\n"                                                  \
	"    r.rough = 0.06;\n"                                               \
	"    r.metal = 0.0;\n"                                                \
	"    r.n = pbr_water_nrm(n, pos, m.time);\n"                          \
	"  } else if ((m.flags & 64u) && m.has_water > 0.5) {\n"              \
	"    float d = m.water - pos.y;\n"                                    \
	"    float w = sin(pos.x * 0.72 + pos.z * 0.58) * 0.24 +\n"           \
	"              sin(pos.x * 2.1 - pos.z * 1.7) * 0.11;\n"              \
	"    float wet =\n"                                                   \
	"        saturate((1.0 - smoothstep(-0.15, 2.4 + w, d) +\n"           \
	"                  (1.0 - h) * 0.52 *\n"                              \
	"                      (1.0 - smoothstep(0.1, 3.1 + w, d))) *\n"      \
	"                 m.extra.y);\n"                                      \
	"    float a = sin(pos.x * 1.4 + pos.y * 1.9) *\n"                    \
	"                  cos(pos.z * 1.3 - pos.y * 1.1) * 0.5 +\n"          \
	"              0.5;\n"                                                \
	"    float b =\n"                                                     \
	"        sin(pos.x * 4.3 - pos.z * 3.7 + pos.y * 2.8) * 0.5 + 0.5;\n" \
	"    float moss = (1.0 - smoothstep(0.15, 2.05 + w, d)) *\n"          \
	"                 smoothstep(-0.25, 0.18, d) *\n"                     \
	"                 smoothstep(0.32, 0.74,\n"                           \
	"                            (1.0 - h) * 0.62 +\n"                    \
	"                                (a * 0.6 + b * 0.4) * 0.58) *\n"     \
	"                 m.extra.y;\n"                                       \
	"    r.base =\n"                                                      \
	"        mix(r.base, float3(0.035, 0.068, 0.020), moss * 0.76);\n"    \
	"    r.base *= mix(1.0, 0.34, wet * (1.0 - moss * 0.45));\n"          \
	"    r.rough = mix(r.rough, 0.56, moss * 0.7);\n"                     \
	"    r.rough =\n"                                                     \
	"        mix(r.rough, 0.11, wet * (1.0 - moss * 0.65) * 0.9);\n"      \
	"    r.n = normalize(mix(r.n, n, wet * 0.24));\n"                     \
	"  }\n"                                                               \
	"  r.boost = max(m.scale.w, 0.1);\n"                                  \
	"  r.ao = mix(actor ? 0.32 : 0.20, 1.0, map.r);\n"                    \
	"  r.leaf = 0.0;\n"                                                   \
	"  if (cutout && (m.flags & (8192u | 16384u | 32768u)) == 8192u) {\n" \
	"    float4 nearby = t.sample(s, uv, min_lod_clamp(4.0));\n"          \
	"    r.leaf = pbr_leaf(r, n, pos, color, nearby, m.time);\n"          \
	"  }\n"                                                               \
	"  if (masonry && !r.water) {\n"                                      \
	"    /* Height separates stone from mortar "                          \
	"even in light joints. */\n"                                          \
	"    float face = smoothstep(0.25, 0.88, h);\n"                       \
	"    float2 q = pos.xz + float2(0.61, -0.78) * pos.y;\n"              \
	"    float wear = mix(pbr_wvn(q * 0.35), pbr_wvn(q * 1.23), 0.34);\n" \
	"    r.base *= mix(0.46, 1.50, face) * (0.72 + 0.56 * wear);\n"       \
	"    r.boost *= mix(0.18, 0.92, face);\n"                             \
	"    float finish = clamp(r.rough + 0.09 - "                          \
	"0.23 * wear, 0.38, 0.96);\n"                                         \
	"    r.rough = mix(0.88, finish, face);\n"                            \
	"  }\n"                                                               \
	"  r.a2 = pbr_a2(r.rough, r.n, rt ? aa * 0.15 : aa);\n"               \
	"  r.f0 = r.water ? float3(0.02)\n"                                   \
	"                 : mix(float3(0.04), r.base, r.metal);\n"            \
	"  return r;\n"                                                       \
	"}\n"                                                                 \
	"static float3 pbr_direct(Surface r, float3 L, float3 light,\n"       \
	"                         float spec) {\n"                            \
	"  float3 H = normalize(r.v + L);\n"                                  \
	"  float3 F = r.f0 + (1.0 - r.f0) *\n"                                \
	"                        pow(1.0 - saturate(dot(r.v, H)), 5.0);\n"    \
	"  float nl = dot(r.n, L);\n"                                         \
	"  float3 diff = max(nl, 0.0);\n"                                     \
	"  float wrap =\n"                                                    \
	"      saturate((nl + 0.35 * r.skin) / (1.0 + 0.35 * r.skin));\n"     \
	"  diff += float3(1.0, 0.42, 0.24) * saturate(wrap - diff.x) *\n"     \
	"          r.skin * 1.15;\n"                                          \
	"  return light *\n"                                                  \
	"         (r.base * (1.0 - r.metal) * diff +\n"                       \
	"          r.boost * spec * F * pbr_ggx(r.n, r.v, L, r.a2));\n"       \
	"}\n"                                                                 \
	"struct Sky { float4 top, side, horizon, zenith; };\n"                \
	"static float3 pbr_indirect(Surface r, float3 amb, float3 fog,\n"     \
	"                           float4 gi, float ao, float fill_scale,\n" \
	"                           float3 lamps, float4 env, bool actor,\n"  \
	"                           Sky dome, float calm = 0.,\n"             \
	"                           float4 rt_env = float4(0),\n"             \
	"                           float spec_occ = 1.) {\n"                 \
	"  float day = pbr_day(amb);\n"                                       \
	"  amb = pbr_linear(amb);\n"                                          \
	"  fog = pbr_linear(fog);\n"                                          \
	"  float3 sky = mix(amb, max(amb, fog * 0.55), 0.35 * day) *\n"       \
	"               mix(float3(0.55, 0.72, 1.05),\n"                      \
	"                   float3(0.68, 0.94, 1.38), day) *\n"               \
	"               (actor ? 1.35 : 1.45);\n"                             \
	"  float3 ground = amb *\n"                                           \
	"                  mix(float3(0.50, 0.48, 0.52),\n"                   \
	"                      float3(0.88, 0.74, 0.56), day) *\n"            \
	"                  (actor ? 1.05 : 1.15);\n"                          \
	"  float3 bounce = pow(max(gi.rgb, 0.0), float3(1.8)) * 1.85;\n"      \
	"  bool outdoor = dome.top.w > 0 && !r.water && r.leaf == 0;\n"       \
	"  if (outdoor) {\n"                                                  \
	"    float3 Y = float3(.2126, .7152, .0722);\n"                       \
	"    float3 fill = mix(dome.side.rgb, dome.top.rgb,\n"                \
	"                      saturate(-r.n.y));\n"                          \
	"    float energy = max(.025, dot(fill, Y));\n"                       \
	"    float3 tint = clamp(fill / energy, .48, 1.65);\n"                \
	"    float3 target = dot(sky, Y) * tint;\n"                           \
	"    sky = mix(sky, target, .54);\n"                                  \
	"    /* Two tints turn grey paving violet. Keep the game's hue. */\n" \
	"    if (calm > 0.) {\n"                                              \
	"      float3 raw = mix(amb, max(amb, fog * .55), .35 * day);\n"      \
	"      raw *= dot(sky, Y) / max(dot(raw, Y), 1e-5);\n"                \
	"#ifdef TOWN_SHADE\n"                                                 \
	"      sky = mix(sky, raw, calm);\n"                                  \
	"#else\n"                                                             \
	"      sky = mix(sky, raw, calm * smoothstep(.7, .9, -r.n.y));\n"     \
	"#endif\n"                                                            \
	"    }\n"                                                             \
	"  }\n"                                                               \
	"  float3 diffuse =\n"                                                \
	"      mix(ground, sky, saturate(0.5 - r.n.y * 0.5)) * gi.a +\n"      \
	"      bounce;\n"                                                     \
	"  diffuse += sky * (gi.a * r.leaf * (0.48 + 0.32 * r.n.y));\n"       \
	"  diffuse *= fill_scale;\n"                                          \
	"  float3 R = reflect(-r.v, r.n);\n"                                  \
	"  float3 high = mix(float3(0.008, 0.014, 0.036),\n"                  \
	"                    float3(0.07, 0.22, 0.62), day * day);\n"         \
	"  float3 skylight =\n"                                               \
	"      mix(fog * 0.9 + 0.008, high, pow(saturate(-R.y), 0.55));\n"    \
	"  if (outdoor) {\n"                                                  \
	"    float up = saturate(-R.y);\n"                                    \
	"    float3 sharp = mix(dome.horizon.rgb, dome.zenith.rgb,\n"         \
	"                       sqrt(up));\n"                                 \
	"    float3 broad = mix(dome.side.rgb, dome.top.rgb, up);\n"          \
	"    float3 lobe = mix(sharp, broad, r.rough * r.rough);\n"           \
	"    skylight = mix(skylight, lobe, .72);\n"                          \
	"  }\n"                                                               \
	"  float3 reflected =\n"                                              \
	"      mix(ground + bounce, skylight, saturate(0.5 - R.y * 0.5));\n"  \
	"  reflected =\n"                                                     \
	"      mix(reflected, pbr_linear(env.rgb) * 1.6, env.a * 0.75);\n"    \
	"  if (rt_env.a > 0.0)\n"                                             \
	"    reflected = mix(reflected, rt_env.rgb, rt_env.a);\n"             \
	"  float nv = saturate(dot(r.n, r.v));\n"                             \
	"  float3 F = r.f0 + (max(float3(1.0 - r.rough), r.f0) - r.f0) *\n"   \
	"                        pow(1.0 - nv, 5.0);\n"                       \
	"  float3 sheen =\n"                                                  \
	"      (sky + lamps * 0.45) *\n"                                      \
	"      (pow(1.0 - nv, 4.0) * r.sheen * (1.0 - r.metal) * 0.32);\n"    \
	"  float env_gain = mix(0.68, 1.12, rt_env.a);\n"                     \
	"  float3 env_light =\n"                                              \
	"      (reflected * F * env_gain * r.boost + sheen) * spec_occ;\n"    \
	"  return (diffuse * r.base * (1.0 - r.metal) * (r.ao * ao) +\n"      \
	"          env_light * mix(r.ao * ao, 1.0, rt_env.a)) +\n"            \
	"         r.base * (1.0 - r.metal) * lamps;\n"                        \
	"}\n"

/*
 * Warm light for shaded walls while the sun is low. The sky glows around
 * the sun, so walls facing it pick up the horizon color. Use no bounce
 * probes here. Their grid follows the camera and its edge would show.
 */
#define PBR_SUN_WALL_MSL                                                   \
	"static float3 pbr_sun_wall(Surface r, float3 geom, float3 sun,\n" \
	"                           float3 amb, float lit, float ao,\n"    \
	"                           Sky dome) {\n"                         \
	"  float high = -sun.y;\n"                                         \
	"  float on = smoothstep(.46, .72, pbr_day(amb));\n"               \
	"  on *= smoothstep(.02, .10, high);\n"                            \
	"  on *= 1. - smoothstep(.36, .60, high);\n"                       \
	"  /* Some awnings have no normals. */\n"                          \
	"  if (on <= 0. || dot(geom, geom) < 1e-8) return 0.;\n"           \
	"  on *= max(dot(r.n.xz, normalize(sun.xz)), 0.);\n"               \
	"  on *= 1. - smoothstep(.55, .85, abs(geom.y));\n"                \
	"  on *= 1. - .85 * smoothstep(.05, .5, lit);\n"                   \
	"  float3 Y = float3(.2126, .7152, .0722);\n"                      \
	"  float3 glow = dome.horizon.rgb;\n"                              \
	"  glow = clamp(glow / max(dot(glow, Y), .02), .6, 1.6);\n"        \
	"  on *= 1.2 * dot(pbr_linear(amb), Y) * (1. - r.metal);\n"        \
	"  return glow * r.base * (on * r.ao * ao);\n"                     \
	"}\n"

#define PBR_TEXTURES_MSL                                                      \
	"    constant PM& M [[buffer(16), function_constant(k_pbr)]],\n"      \
	"    texture2d<float> nm [[texture(9), function_constant(k_pbr)]],\n" \
	"    texture2d<float> orm [[texture(10), "                            \
	"function_constant(k_pbr)]],\n"                                       \
	"    texture2d<float> orig [[texture(11), "                           \
	"function_constant(k_pbr)]],\n"

/*
 * Reconstruct magnified plant cutouts from a 4 by 4 neighborhood.
 * XI dithers solid leaves between 119 and 136. Treat both as covered.
 * Center each gather so sampler rounding cannot select the next group.
 * Adjust the cutoff for the wider filter to keep straight edges in place.
 */
#define PBR_LEAF_MSL                                                          \
	"static float4 leaf_weights(float f) {\n"                             \
	"  float4 x = float4(-1, 0, 1, 2) - f;\n"                             \
	"  float4 w = saturate(1.0 - 0.25 * x * x);\n"                        \
	"  w = w * w * w;\n"                                                  \
	"  return w / dot(w, float4(1));\n"                                   \
	"}\n"                                                                 \
	"static float leaf_alpha(texture2d<float> t, sampler s, float2 uv,\n" \
	"                       float alpha) {\n"                             \
	"  float2 size = float2(t.get_width(), t.get_height());\n"            \
	"  float2 p = uv * size - 0.5;\n"                                     \
	"  float2 dx = dfdx(p), dy = dfdy(p);\n"                              \
	"  float footprint = max(dot(dx, dx), dot(dy, dy));\n"                \
	"  if (footprint >= 1.0) return alpha;\n"                             \
	"  float2 f = fract(p);\n"                                            \
	"  float4 x = leaf_weights(f.x), y = leaf_weights(f.y);\n"            \
	"  float2 center = (floor(p) + 1.0) / size;\n"                        \
	"  float4 a = t.gather(s, center, int2(-1, -1), component::w);\n"     \
	"  float4 b = t.gather(s, center, int2( 1, -1), component::w);\n"     \
	"  float4 c = t.gather(s, center, int2(-1,  1), component::w);\n"     \
	"  float4 d = t.gather(s, center, int2( 1,  1), component::w);\n"     \
	"  float4 rows;\n"                                                    \
	"  rows.x = dot(x, saturate(float4(a.wz, b.wz) * 2.15));\n"           \
	"  rows.y = dot(x, saturate(float4(a.xy, b.xy) * 2.15));\n"           \
	"  rows.z = dot(x, saturate(float4(c.wz, d.wz) * 2.15));\n"           \
	"  rows.w = dot(x, saturate(float4(c.xy, d.xy) * 2.15));\n"           \
	"  float mask = dot(y, rows);\n"                                      \
	"  float edge = saturate((mask - 0.2) / 1.2);\n"                      \
	"  float keep = max(smoothstep(0.04, 1.0, footprint),\n"              \
	"                   smoothstep(0.6, 0.85, mask));\n"                  \
	"  return mix(edge, alpha, keep);\n"                                  \
	"}\n"

/* Positive V covers the seed head. Negative V runs along stems and leaves. */
#define PBR_REED_MSL                                                   \
	"float reed_hash(float2 p) {\n"                                \
	"  float3 q = fract(p.xyx * float3(.1031, .1030, .0973));\n"   \
	"  q += dot(q, q.yzx + 33.33);\n"                              \
	"  return fract((q.x + q.y) * q.z);\n"                         \
	"}\n"                                                          \
	"float reed_fiber(float2 uv) {\n"                              \
	"  float2 f = fwidth(uv);\n"                                   \
	"  float2 p = uv * float2(5, 17);\n"                           \
	"  p.y += .4 * sin(3.1 * p.x);\n"                              \
	"  p.x += .4 * floor(p.y);\n"                                  \
	"  float2 cell = fract(p) - .5;\n"                             \
	"  float h = reed_hash(floor(p));\n"                           \
	"  float glint = 1 - smoothstep(.06, .55, length(cell));\n"    \
	"  float coat = .58 + .47 * h + .51 * glint;\n"                \
	"  float grain = reed_hash(floor(uv * float2(36, 164)));\n"    \
	"  coat += (grain - .5) * .38 * saturate(1 - f.y * 90);\n"     \
	"  float fade = saturate(1.4 - dot(f, float2(4, 18)));\n"      \
	"  float seed = mix(1., coat, fade);\n"                        \
	"  float x = uv.x * 17 + .23 * sin(uv.y * 15);\n"              \
	"  float stripe = .14 * sin(x * 6.28) + .08 * sin(x * 2.7);\n" \
	"  float stalk = 1 + stripe * saturate(1 - 17 * f.x);\n"       \
	"  return uv.y > 0 ? seed : stalk;\n"                          \
	"}\n"

#define PBR_RT_MSL                                                            \
	"static float pbr_rt_ign(float2 p) {\n"                               \
	"  return fract(52.9829189 *\n"                                       \
	"               fract(dot(p, float2(0.06711056, 0.00583715))));\n"    \
	"}\n"                                                                 \
	"static void pbr_rt_basis(float3 d, thread float3& T,\n"              \
	"                         thread float3& B) {\n"                      \
	"  float3 up = abs(d.y) < .99 ? float3(0, 1, 0) : float3(1, 0, 0);\n" \
	"  T = normalize(cross(d, up));\n"                                    \
	"  B = cross(d, T);\n"                                                \
	"}\n"                                                                 \
	"static float pbr_spec_occ(float nv, float ao, float rough) {\n"      \
	"  return saturate(pow(nv + ao, exp2(-16.0 * rough - 1.0)) -\n"       \
	"                  1.0 + ao);\n"                                      \
	"}\n"                                                                 \
	"static float pbr_rt_shadow(primitive_acceleration_structure as,\n"   \
	"                           device const uint2* attr, float3 pos,\n"  \
	"                           float3 ng, float3 L, float reach,\n"      \
	"                           float cone, float2 px, int taps) {\n"     \
	"  float3 T, B;\n"                                                    \
	"  pbr_rt_basis(L, T, B);\n"                                          \
	"  float side = dot(ng, L) >= 0.0 ? 1.0 : -1.0;\n"                    \
	"  float3 o = pos + ng * (0.014 * side) + L * 0.014;\n"               \
	"  float ang = pbr_rt_ign(px) * 6.2831853;\n"                         \
	"  intersector<triangle_data> is;\n"                                  \
	"  is.assume_geometry_type(geometry_type::triangle);\n"               \
	"  is.force_opacity(forced_opacity::opaque);\n"                       \
	"  float vis = 0.0;\n"                                                \
	"  float inv_n = 1.0 / float(taps);\n"                                \
	"  for (int k = 0; k < taps; ++k) {\n"                                \
	"    float rad = sqrt((float(k) + 0.5) * inv_n) * cone;\n"            \
	"    float ph = ang + float(k) * 2.3999632;\n"                        \
	"    float3 d = normalize(L + (T * cos(ph) + B * sin(ph)) * rad);\n"  \
	"    ray ry(o, d, 0.010, reach);\n"                                   \
	"    auto h = is.intersect(ry, as);\n"                                \
	"    if (h.type == intersection_type::none) {\n"                      \
	"      vis += 1.0;\n"                                                 \
	"      continue;\n"                                                   \
	"    }\n"                                                             \
	"    uint2 at = attr[h.primitive_id];\n"                              \
	"    uint fl = at.x >> 24;\n"                                         \
	"    float2 oct = unpack_unorm2x16_to_float(at.y) * 2. - 1.;\n"       \
	"    float3 hn = gi_unoct(oct);\n"                                    \
	"    if (dot(hn, d) > 0.0 && (fl & 2u) == 0u) {\n"                    \
	"      vis += 1.0;\n"                                                 \
	"      continue;\n"                                                   \
	"    }\n"                                                             \
	"    float dw = smoothstep(reach, 0.0, h.distance);\n"                \
	"    float block = ((fl & 16u) != 0u ? 0.32 : 1.0) * dw;\n"           \
	"    vis += 1.0 - block;\n"                                           \
	"  }\n"                                                               \
	"  return vis * inv_n;\n"                                             \
	"}\n"                                                                 \
	"static float4 pbr_rt_reflect(primitive_acceleration_structure as,\n" \
	"                             device const uint2* attr,\n"            \
	"                             float3 pos, float3 ng, float3 R,\n"     \
	"                             float3 Ld, float3 sun_lin,\n"           \
	"                             float3 amb_lin, float3 fog_lin,\n"      \
	"                             float day, Sky dome, float rough,\n"    \
	"                             bool has_sun, bool canopy) {\n"         \
	"  float3 o = pos + ng * 0.014;\n"                                    \
	"  float tmax = canopy ? 3.5 : 18.0;\n"                               \
	"  intersector<triangle_data> is;\n"                                  \
	"  is.assume_geometry_type(geometry_type::triangle);\n"               \
	"  is.force_opacity(forced_opacity::opaque);\n"                       \
	"  ray ry(o, R, 0.010, tmax);\n"                                      \
	"  auto h = is.intersect(ry, as);\n"                                  \
	"  float rw = smoothstep(0.72, 0.44, rough);\n"                       \
	"  if (h.type != intersection_type::none) {\n"                        \
	"    uint2 at = attr[h.primitive_id];\n"                              \
	"    uint fl = at.x >> 24;\n"                                         \
	"    float2 oct = unpack_unorm2x16_to_float(at.y) * 2. - 1.;\n"       \
	"    float3 hn = gi_unoct(oct);\n"                                    \
	"    if (dot(hn, R) > 0.0 && (fl & 2u) != 0u) hn = -hn;\n"            \
	"    if ((dot(hn, R) <= 0.0 || (fl & 2u) != 0u) &&\n"                 \
	"        (fl & 16u) == 0u) {\n"                                       \
	"      float3 raw = unpack_unorm4x8_to_float(at.x).rgb;\n"            \
	"      float3 alb = pbr_linear(raw);\n"                               \
	"      float nl = max(dot(hn, Ld), 0.0);\n"                           \
	"      float3 lit = amb_lin * 0.72 +\n"                               \
	"                   (has_sun ? sun_lin * nl * 0.45 : float3(0.0));\n" \
	"      float fade = saturate((tmax - h.distance) * 0.45);\n"          \
	"      return float4(alb * lit, fade * rw);\n"                        \
	"    }\n"                                                             \
	"  }\n"                                                               \
	"  float up = saturate(-R.y);\n"                                      \
	"  float3 zen = dome.top.w > 0.0\n"                                   \
	"                   ? mix(dome.horizon.rgb, dome.zenith.rgb,\n"       \
	"                         sqrt(up))\n"                                \
	"                   : mix(fog_lin * 0.9 + 0.01,\n"                    \
	"                         mix(float3(.02, .04, .08),\n"               \
	"                             float3(.18, .36, .72), day * day),\n"   \
	"                         pow(up, 0.55));\n"                          \
	"  float3 sky_hi = max(zen * 2.1,\n"                                  \
	"                      float3(0.48, 0.62, 0.74) * max(day, 0.45));\n" \
	"  float3 sky = mix(amb_lin * 0.85, sky_hi,\n"                        \
	"                   saturate(0.30 - R.y * 0.70));\n"                  \
	"  float lobe = pow(max(dot(R, Ld), 0.0),\n"                          \
	"                   mix(26.0, 4.0, rough * rough));\n"                \
	"  if (has_sun) sky += sun_lin * (lobe * 0.90);\n"                    \
	"  return float4(sky, rw);\n"                                         \
	"}\n"

#define PBR_WORLD_MSL                                                          \
	"  if (use_pbr) {\n"                                                   \
	"    constant WI& wi = I[i.inst];\n"                                   \
	"    float3 Ld = (k_pbr_rt && fixed)\n"                                \
	"                    ? wi.sun_dir.xyz\n"                               \
	"                    : (k_shadow\n"                                    \
	"                           ? S.dir.xyz\n"                             \
	"                           : (wi.sun_dir.w > 0.0\n"                   \
	"                                  ? wi.sun_dir.xyz\n"                 \
	"                                  : wi.sun2_dir.xyz));\n"             \
	"    float3 lc =\n"                                                    \
	"        wi.sun2_dir.w > 0.0 && dot(wi.sun2_dir.xyz, Ld) >\n"          \
	"                                   dot(wi.sun_dir.xyz, Ld)\n"         \
	"            ? wi.sun2_col.rgb\n"                                      \
	"            : wi.sun_col.rgb;\n"                                      \
	"    float day = pbr_day(wi.ambient.rgb);\n"                           \
	"    float3 sunlight = pbr_linear(lc) * pbr_sun_tint(day) * 2.15;\n"   \
	"    float3 lit_sun = 0.0;\n"                                          \
	"    float sp = k_spec ? SPc.k.x : 1.0;\n"                             \
	"    float rt_shv = shv;\n"                                            \
	"    float spec_occ = 1.0;\n"                                          \
	"    float4 rt_env = float4(0.0);\n"                                   \
	"    bool has_sun = wi.sun_dir.w > 0.0 || wi.sun2_dir.w > 0.0;\n"      \
	"    if (k_pbr_rt) {\n"                                                \
	"      float nv = saturate(dot(r.n, r.v));\n"                          \
	"      float cam_d = distance(i.wpos, M.camera.xyz);\n"                \
	"      spec_occ = pbr_spec_occ(nv, r.ao * pbr_ao, r.rough);\n"         \
	"      if (has_sun && length(Ld) > 0.1 && cam_d < 28.0) {\n"           \
	"        float3 dir = normalize(Ld);\n"                                \
	"        int taps = cam_d < 9.0 ? 4 : (cam_d < 18.0 ? 2 : 1);\n"       \
	"        float s_rt = pbr_rt_shadow(rt_as, rt_attr, i.wpos,\n"         \
	"                                   normalize(geom), dir,\n"           \
	"                                   fixed ? 2.4 : 8.0,\n"              \
	"                                   fixed ? 0.20 : 0.045,\n"           \
	"                                   i.pos.xy, taps);\n"                \
	"        float fade = 1.0 - smoothstep(20.0, 28.0, cam_d);\n"          \
	"        s_rt = mix(1.0, s_rt, fade);\n"                               \
	"        rt_shv = fixed ? mix(0.24, 1.0, s_rt) *\n"                    \
	"                             mix(1.0, pbr_ao, 0.35)\n"                \
	"                       : min(shv, s_rt);\n"                           \
	"      }\n"                                                            \
	"      if (!r.water && r.rough < 0.72 && cam_d < 20.0) {\n"            \
	"        float3 R = reflect(-r.v, r.n);\n"                             \
	"        float3 rld = length(Ld) > 0.1 ? normalize(Ld)\n"              \
	"                                      : float3(0, -1, 0);\n"          \
	"        float3 ramb = pbr_linear(wi.ambient.rgb);\n"                  \
	"        float3 rfog = pbr_linear(wi.fog_col.rgb);\n"                  \
	"        rt_env = pbr_rt_reflect(rt_as, rt_attr, i.wpos,\n"            \
	"                                normalize(geom), R, rld, sunlight,\n" \
	"                                ramb, rfog, day, dome, r.rough,\n"    \
	"                                has_sun, fixed);\n"                   \
	"        rt_env.a *= 1.0 - smoothstep(14.0, 20.0, cam_d);\n"           \
	"      }\n"                                                            \
	"    }\n"                                                              \
	"    if (has_sun) {\n"                                                 \
	"      lit_sun =\n"                                                    \
	"          pbr_direct(r, Ld, sunlight, sp * spec_occ) * rt_shv *\n"    \
	"          r.visibility;\n"                                            \
	"      if (k_pbr_rt && !r.water && r.rough < 0.75) {\n"                \
	"        float a2_area = clamp(r.a2 + 0.035, 0.02, 0.45);\n"           \
	"        float3 H = normalize(r.v + Ld);\n"                            \
	"        float vh = saturate(dot(r.v, H));\n"                          \
	"        float3 F = r.f0 + (1.0 - r.f0) * pow(1.0 - vh, 5.0);\n"       \
	"        lit_sun += sunlight * (r.boost * sp * spec_occ * rt_shv *\n"  \
	"                               (1.0 - r.rough * 0.50) * 0.85) *\n"    \
	"                   F * pbr_ggx(r.n, r.v, Ld, a2_area);\n"             \
	"      }\n"                                                            \
	"      if (M.flags & 8192u) {\n"                                       \
	"        float nl = dot(r.n, Ld);\n"                                   \
	"        float back = saturate(-nl);\n"                                \
	"        float facing = saturate(-dot(r.v, Ld));\n"                    \
	"        if (M.flags & 128u) {\n"                                      \
	"          float sss = back * (0.28 + 0.55 * pow(facing, 2.5)) +\n"    \
	"                      0.18 * (1.0 - abs(nl));\n"                      \
	"          float warm = saturate(r.base.r - r.base.g);\n"              \
	"          float3 tint = mix(float3(1.16, 1.08, 0.68),\n"              \
	"                            float3(1.24, 0.96, 0.72), warm);\n"       \
	"          lit_sun += sunlight * r.base * tint *\n"                    \
	"                     (sss * mix(0.35, 1.0, rt_shv));\n"               \
	"        } else {\n"                                                   \
	"          float through = back * (0.22 + 0.30 * facing * facing);\n"  \
	"          float wrap = 0.24 * (1.0 - abs(nl));\n"                     \
	"          float scatter = wrap + back * (0.36 + 0.42 * facing);\n"    \
	"          float3 tint = float3(1.20, 1.10, 0.65);\n"                  \
	"          lit_sun += sunlight * r.base * rt_shv *\n"                  \
	"                     (through + tint * (r.leaf * scatter));\n"        \
	"        }\n"                                                          \
	"      }\n"                                                            \
	"    }\n"                                                              \
	"    float3 lamps = pow(max(pbr_lamp, 0.0), float3(1.6)) * 2.4;\n"     \
	"    lamps = mix(lamps, lobes.diffuse, lamp_mix);\n"                   \
	"    /* MODULATE2X lifts doors above their frames in shade. */\n"      \
	"    float fill = 1.;\n"                                               \
	"    if (door && M.door_shade && dome.top.w > 0. &&\n"                 \
	"        wi.sun_dir.w > 0.) {\n"                                       \
	"      float low = 1. - smoothstep(.2, .65, -Ld.y);\n"                 \
	"      fill -= .32 * low * smoothstep(.46, .72, day);\n"               \
	"    }\n"                                                              \
	"    float calm = 0.;\n"                                               \
	"    if ((M.flags & (1u << 29)) && wi.sun_dir.w > 0.)\n"               \
	"      calm = .75 * (1. - smoothstep(.2, .65, -Ld.y)) *\n"             \
	"             smoothstep(.46, .72, day);\n"                            \
	"    float3 indirect =\n"                                              \
	"        pbr_indirect(r, wi.ambient.rgb, wi.fog_col.rgb, g,\n"         \
	"                     pbr_ao, fill, lamps, float4(0), false,\n"        \
	"                     dome, calm, rt_env, spec_occ);\n"                \
	"    if (k_sun_wall && (M.flags & (1u << 28)) && !door &&\n"           \
	"        !r.water && r.leaf == 0. && dome.top.w > 0. &&\n"             \
	"        wi.sun_dir.w > 0.)\n"                                         \
	"      indirect += pbr_sun_wall(r, geom, wi.sun_dir.xyz,\n"            \
	"                               wi.ambient.rgb,\n"                     \
	"                               shv * dot(r.n, Ld), pbr_ao,\n"         \
	"                               dome);\n"                              \
	"    float share = k_spec ? SPc.k.y : 1.;\n"                           \
	"    indirect += lobes.specular * (share * r.boost * lamp_mix);\n"     \
	"    for (int k = 0; k < 4 && lamp_mix < 1.; k++) {\n"                 \
	"      int li = wi.light[k];\n"                                        \
	"      if (li < 0) continue;\n"                                        \
	"      WL l = L[li];\n"                                                \
	"      float3 v = l.pos.xyz - i.wpos;\n"                               \
	"      float dist = length(v);\n"                                      \
	"      if (dist > l.pos.w) continue;\n"                                \
	"      float3 dir = v / max(dist, 1e-6);\n"                            \
	"      float at = 1.0 / max(l.att.x + l.att.y * dist +\n"              \
	"                               l.att.z * dist * dist,\n"              \
	"                           1e-6);\n"                                  \
	"      /* The tiled lamp fade skips this highlight. */\n"              \
	"      if (M.lamp_fade && l.pos.w > 0.)\n"                             \
	"        at *= 1. - smoothstep(.6 * l.pos.w, l.pos.w, dist);\n"        \
	"      float3 light = pbr_linear(l.diffuse.rgb) * (at * 2.5);\n"       \
	"      float3 diffuse =\n"                                             \
	"          r.base * (1.0 - r.metal) * max(dot(dir, r.n), 0.0);\n"      \
	"      indirect +=\n"                                                  \
	"          (pbr_direct(r, dir, light, share) - diffuse * light) *\n"   \
	"          (1. - lamp_mix);\n"                                         \
	"    }\n"                                                              \
	"    float3 vc = i.col.rgb;\n"                                         \
	"    if (M.flags & 2u) vc = mix(vc, max(vc, 0.28), 0.16);\n"           \
	"    /* Dark paint scales the light below, not occ. */\n"              \
	"    bool painted = (M.flags & (1u << 27)) != 0u;\n"                   \
	"    if (painted) {\n"                                                 \
	"      float3 deep = pbr_linear(min(2.0 * i.col.rgb, 1.0));\n"         \
	"      /* Shade and moonlight are too dim for the full paint. */\n"    \
	"      float3 soft = mix(float3(1.0), deep, 0.45);\n"                  \
	"      lit_sun *= mix(soft, deep, smoothstep(.46, .72, day));\n"       \
	"      indirect *= soft;\n"                                            \
	"      vc = max(vc, 0.5);\n"                                           \
	"    }\n"                                                              \
	"    float occ =\n"                                                    \
	"        (M.flags & 128u)\n"                                           \
	"            ? 1.0\n"                                                  \
	"            : mix(1.0,\n"                                             \
	"                  clamp(dot(vc, float3(0.299, 0.587, 0.114)) *\n"     \
	"                            1.85,\n"                                  \
	"                        0.52, 1.10),\n"                               \
	"                  0.4);\n"                                            \
	"    float3 result = lit_sun * mix(1.0, occ, 0.35) +\n"                \
	"                    indirect * occ + M.emission.rgb;\n"               \
	"    if (r.water) {\n"                                                 \
	"      float3 R = reflect(-r.v, r.n);\n"                               \
	"      R.y = min(R.y, -0.02);\n"                                       \
	"      float3 sky =\n"                                                 \
	"          pbr_water_sky_lin(normalize(R), Ld, M.time, sunlight,\n"    \
	"                            pbr_linear(wi.ambient.rgb),\n"            \
	"                            pbr_linear(wi.fog_col.rgb), day);\n"      \
	"      float caustic =\n"                                              \
	"          pbr_water_caustics(i.wpos.xz, M.time) *\n"                  \
	"          (0.3 + 0.7 * shv) *\n"                                      \
	"          saturate(dot(sunlight, float3(0.21, 0.72, 0.07)) *\n"       \
	"                   0.45);\n"                                          \
	"      float3 body = float3(0.018, 0.095, 0.118) *\n"                  \
	"                        mix(0.08, 1.0, day * day) *\n"                \
	"                        (0.55 + 0.45 * shv) +\n"                      \
	"                    float3(0.32, 0.62, 0.58) * caustic * 1.15;\n"     \
	"      float fresnel =\n"                                              \
	"          0.54 + pow(1.0 - saturate(dot(r.n, r.v)), 2.6) * 0.44;\n"   \
	"      float glint =\n"                                                \
	"          pow(saturate(dot(r.n, normalize(r.v + Ld))), 220.0) *\n"    \
	"          6.0 * shv;\n"                                               \
	"      result = mix(body, sky * 1.12, fresnel) + lamps * 0.35;\n"      \
	"      if (wi.sun_dir.w > 0.0 || wi.sun2_dir.w > 0.0)\n"               \
	"        result += sunlight * glint + lit_sun * 0.85;\n"               \
	"    }\n"                                                              \
	"    if ((M.flags & (8192u | 128u)) == 8192u)\n"                       \
	"      result = mix(pbr_linear(o.rgb), result, 0.55);\n"               \
	"    if (k_dune == DUNE_SAND || k_dune == DUNE_FOOT)\n"                \
	"      result = dune_shore(result, i.wpos, M, day);\n"                 \
	"    if (k_dune == DUNE_FOOT)\n"                                       \
	"      result = mix(pbr_linear(o.rgb), result, foot);\n"               \
	"    o.rgb = pow(max(result, 0.0), float3(1.0 / 2.2));\n"              \
	"  }\n"

#define PBR_CHAR_MSL                                                           \
	"  if (use_pbr) {\n"                                                   \
	"    constant CS& st = states[draw.state];\n"                          \
	"    float3 lamps = pow(max(2.0 * lmp, 0.0), float3(1.8)) * 1.6;\n"    \
	"    float3 ambient = st.ambient.rgb;\n"                               \
	"    float day = pbr_day(2.0 * ambient * st.ma.rgb);\n"                \
	"    float3 lin = 0.0;\n"                                              \
	"    for (int k = 0; k < 4; k++) {\n"                                  \
	"      CL l = st.light[k];\n"                                          \
	"      if (l.dir.w == 0.0 || (k_lamps && l.dir.w > 1.5)) continue;\n"  \
	"      float3 dir = l.dir.xyz;\n"                                      \
	"      float at = 1.0, vis = 1.0;\n"                                   \
	"      float3 balance = pbr_sun_tint(day) * 1.45;\n"                   \
	"      if (l.dir.w > 1.5) {\n"                                         \
	"        float3 v = l.pos.xyz - i.wp;\n"                               \
	"        float dist = length(v);\n"                                    \
	"        if (dist > l.pos.w) continue;\n"                              \
	"        dir = v / max(dist, 1e-6);\n"                                 \
	"        at = 1.0 / max(l.att.x + l.att.y * dist +\n"                  \
	"                           l.att.z * dist * dist,\n"                  \
	"                       1e-6);\n"                                      \
	"        balance = 1.65;\n"                                            \
	"      } else if (k_shadow && l.dir.w > 0.75 &&\n"                     \
	"                 dot(dir, H.dir.xyz) > 0.98) {\n"                     \
	"        vis = shv;\n"                                                 \
	"      }\n"                                                            \
	"      ambient += l.ambient.rgb * at;\n"                               \
	"      float3 light =\n"                                               \
	"          pbr_linear(2.0 * l.diffuse.rgb * st.md.rgb * at);\n"        \
	"      lin += pbr_direct(r, dir, light * balance * vis,\n"             \
	"                        k_spec ? SPc.k.x : 1.0);\n"                   \
	"    }\n"                                                              \
	"    lin += pbr_indirect(r, 2.0 * ambient * st.ma.rgb, i.fog_col,\n"   \
	"                        i.gi, pbr_ao, 1., lamps,\n"                   \
	"                        float4(evc.rgb, env_weight), true, Sky{});\n" \
	"    lin += pbr_linear(2.0 * st.me.rgb) * r.base;\n"                   \
	"    c = pow(max(lin, 0.0), float3(1.0 / 2.2));\n"                     \
	"  }\n"
