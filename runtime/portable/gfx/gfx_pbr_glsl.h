/*
 * Shared GLSL helper snippets for the Vulkan PBR world, character, water, and
 * sky shaders. Included by gfx_vulkan.c ahead of WORLD_GLSL, CHARS_GLSL, and
 * FOG_GLSL.
 */
#ifndef XI_GFX_PBR_GLSL_H
#define XI_GFX_PBR_GLSL_H

#define PBR_WORLD_HELPERS_GLSL                                             \
	"#if W_PBR && W_PIXEL && W_BINDLESS\n"                             \
	"bool pbr_tbn(vec3 N, vec3 P, vec2 uv, out mat3 tbn) {\n"          \
	"  vec3 dp1 = dFdx(P), dp2 = dFdy(P);\n"                           \
	"  vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);\n"                       \
	"  vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);\n"       \
	"  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;\n"                \
	"  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;\n"                \
	"  float invmax = max(dot(T, T), dot(B, B));\n"                    \
	"  if (!(invmax > 1e-12)) {\n"                                     \
	"    tbn = mat3(1.0);\n"                                           \
	"    return false;\n"                                              \
	"  }\n"                                                            \
	"  invmax = inversesqrt(invmax);\n"                                \
	"  /* Remove the projection sign, keeping mirrored UVs. */\n"      \
	"  if (dot(dp1, dp2perp) < 0.0) invmax = -invmax;\n"               \
	"  tbn = mat3(T * invmax, B * invmax, N);\n"                       \
	"  return true;\n"                                                 \
	"}\n"                                                              \
	"vec2 pbr_hex_hash(vec2 p) {\n"                                    \
	"  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));\n" \
	"  p3 += dot(p3, p3.yzx + 33.33);\n"                               \
	"  return fract((p3.xx + p3.yz) * p3.zy);\n"                       \
	"}\n"                                                              \
	"vec4 pbr_sample_hex(uint tid, uint sid, vec2 uv,\n"               \
	"                    vec2 dx, vec2 dy) {\n"                        \
	"  vec2 s = uv * 1.15;\n"                                          \
	"  vec2 sk = mat2(1.0, -0.57735027, 0.0, 1.15470054) * s;\n"       \
	"  vec2 i = floor(sk), f = fract(sk);\n"                           \
	"  float z = 1.0 - f.x - f.y;\n"                                   \
	"  vec2 v1, v2, v3;\n"                                             \
	"  vec3 w;\n"                                                      \
	"  if (z > 0.0) {\n"                                               \
	"    v1 = i;\n"                                                    \
	"    v2 = i + vec2(1.0, 0.0);\n"                                   \
	"    v3 = i + vec2(0.0, 1.0);\n"                                   \
	"    w = vec3(z, f.x, f.y);\n"                                     \
	"  } else {\n"                                                     \
	"    v1 = i + vec2(1.0, 1.0);\n"                                   \
	"    v2 = i + vec2(1.0, 0.0);\n"                                   \
	"    v3 = i + vec2(0.0, 1.0);\n"                                   \
	"    w = vec3(-z, 1.0 - f.y, 1.0 - f.x);\n"                        \
	"  }\n"                                                            \
	"  w = pow(max(w, vec3(1e-4)), vec3(3.5));\n"                      \
	"  w /= (w.x + w.y + w.z);\n"                                      \
	"  vec4 c1 = SAMPLE_2D_GRAD(tid, sid, uv + pbr_hex_hash(v1),\n"    \
	"                           dx, dy);\n"                            \
	"  vec4 c2 = SAMPLE_2D_GRAD(tid, sid, uv + pbr_hex_hash(v2),\n"    \
	"                           dx, dy);\n"                            \
	"  vec4 c3 = SAMPLE_2D_GRAD(tid, sid, uv + pbr_hex_hash(v3),\n"    \
	"                           dx, dy);\n"                            \
	"  return c1 * w.x + c2 * w.y + c3 * w.z;\n"                       \
	"}\n"                                                              \
	"vec3 pbr_apply_nrm(mat3 tbn, vec3 mapN, float strength) {\n"      \
	"  vec2 xy = mapN.xy * 2.0 - 1.0;\n"                               \
	"  xy.y = -xy.y;\n"                                                \
	"  float z = sqrt(max(1.0 - dot(xy, xy), 0.0));\n"                 \
	"  vec3 mn = normalize(vec3(xy * strength, max(z, 0.25)));\n"      \
	"  return normalize(tbn * mn);\n"                                  \
	"}\n" PBR_WATER_GLSL PBR_WORLD_PARALLAX_GLSL

/* The Metal shaders use the same water and reflection functions. */
#define PBR_WATER_GLSL                                                     \
	"float pbr_wh2(vec2 p) {\n"                                        \
	"  p = fract(p * vec2(123.34, 456.21));\n"                         \
	"  p += dot(p, p + 45.32);\n"                                      \
	"  return fract(p.x * p.y);\n"                                     \
	"}\n"                                                              \
	"float pbr_wvn(vec2 p) {\n"                                        \
	"  vec2 i = floor(p), f = fract(p);\n"                             \
	"  f = f * f * (3.0 - 2.0 * f);\n"                                 \
	"  float a = mix(pbr_wh2(i), pbr_wh2(i + vec2(1.0, 0.0)),\n"       \
	"                f.x);\n"                                          \
	"  float b = mix(pbr_wh2(i + vec2(0.0, 1.0)),\n"                   \
	"                pbr_wh2(i + vec2(1.0, 1.0)), f.x);\n"             \
	"  return mix(a, b, f.y);\n"                                       \
	"}\n"                                                              \
	"float pbr_wfbm(vec2 p) {\n"                                       \
	"  float s = 0.0, a = 0.5;\n"                                      \
	"  mat2 m = mat2(0.80, -0.60, 0.60, 0.80);\n"                      \
	"  for (int i = 0; i < 4; ++i) {\n"                                \
	"    s += a * pbr_wvn(p);\n"                                       \
	"    p = m * p * 2.03 + vec2(13.7, 7.3);\n"                        \
	"    a *= 0.5;\n"                                                  \
	"  }\n"                                                            \
	"  return s;\n"                                                    \
	"}\n"                                                              \
	"vec3 pbr_water_nrm(vec3 N, vec3 P, float t) {\n"                  \
	"  vec2 q = P.xz;\n"                                               \
	"  float a = sin(dot(q, vec2(0.85, 0.35)) + t * 1.4);\n"           \
	"  float b = cos(dot(q, vec2(-0.45, 1.15)) - t * 1.8);\n"          \
	"  float c = sin(dot(q, vec2(1.95, -1.35)) + t * 2.3);\n"          \
	"  float d = cos(dot(q, vec2(-2.75, -1.85)) - t * 2.9);\n"         \
	"  float e = sin(dot(q, vec2(4.2, 3.1)) + t * 3.6);\n"             \
	"  vec2 g = vec2(\n"                                               \
	"    a * 0.068 + c * 0.044 - d * 0.026 + e * 0.015,\n"             \
	"    b * 0.068 - c * 0.038 - d * 0.028 + e * 0.015);\n"            \
	"  return normalize(vec3(g.x, -1.0, g.y));\n"                      \
	"}\n"                                                              \
	"float pbr_caustic_cell(vec2 p, float t) {\n"                      \
	"  vec2 n = floor(p), f = fract(p);\n"                             \
	"  float md = 8.0;\n"                                              \
	"  for (int j = -1; j <= 1; ++j) {\n"                              \
	"    for (int i = -1; i <= 1; ++i) {\n"                            \
	"      vec2 g = vec2(float(i), float(j));\n"                       \
	"      vec2 o = vec2(pbr_wh2(n + g),\n"                            \
	"                    pbr_wh2(n + g + vec2(17.3, 31.7)));\n"        \
	"      o = 0.5 + 0.42 * sin(t * 1.3 + 6.2831 * o);\n"              \
	"      vec2 r = g + o - f;\n"                                      \
	"      md = min(md, dot(r, r));\n"                                 \
	"    }\n"                                                          \
	"  }\n"                                                            \
	"  return sqrt(md);\n"                                             \
	"}\n"                                                              \
	"float pbr_water_caustics(vec2 xz, float t) {\n"                   \
	"  vec2 p1 = xz * 0.48 + vec2(t * 0.08, -t * 0.05);\n"             \
	"  vec2 p2 = xz * 0.78 - vec2(t * 0.06, t * 0.09);\n"              \
	"  float a = pbr_caustic_cell(p1, t);\n"                           \
	"  float b = pbr_caustic_cell(p2, t);\n"                           \
	"  return pow(clamp(min(a, b) * 1.25, 0.0, 1.0), 3.0);\n"          \
	"}\n"                                                              \
	"vec3 pbr_water_sky_lin(vec3 dir, vec3 sdir, float t,\n"           \
	"                       vec3 sun_lin, vec3 amb_lin,\n"             \
	"                       vec3 fog_lin, float day_k) {\n"            \
	"  float up = sat(-dir.y);\n"                                      \
	"  float mu = dot(dir, sdir);\n"                                   \
	"  float dk2 = day_k * day_k;\n"                                   \
	"  vec3 zen = mix(vec3(0.005, 0.011, 0.032),\n"                    \
	"                 vec3(0.055, 0.19, 0.58), dk2);\n"                \
	"  vec3 mid = mix(fog_lin * 0.65 + vec3(0.008, 0.016, 0.042),\n  " \
	"               vec3(0.22, 0.48, 0.84), dk2);\n"                   \
	"  vec3 hor = mix(fog_lin * 1.05 + vec3(0.006, 0.010, 0.022),\n"   \
	"                 mix(fog_lin, vec3(0.82, 0.88, 0.94), 0.45),\n"   \
	"                 day_k);\n"                                       \
	"  vec3 col = mix(hor, mid, pow(up, 0.38));\n"                     \
	"  col = mix(col, zen, pow(up, 0.85));\n"                          \
	"  float az = pow(max(mu * 0.5 + 0.5, 0.0), 3.0);\n"               \
	"  col += sun_lin * (0.20 * pow(1.0 - up, 4.0) *\n"                \
	"                    (0.30 + 0.70 * az));\n"                       \
	"  float m0 = max(mu, 0.0);\n"                                     \
	"  col += sun_lin * (pow(m0, 10.0) * 0.18 +\n"                     \
	"                    pow(m0, 96.0) * 0.65);\n"                     \
	"  if (-dir.y > 0.018) {\n"                                        \
	"    float hp = 1.0 / (up + 0.14);\n"                              \
	"    vec2 p = dir.xz * hp * 1.35 + vec2(t * 0.008, t * 0.004);\n"  \
	"    float w1 = pbr_wfbm(p * 0.65 + vec2(2.4, -1.7));\n"           \
	"    vec2 wv = vec2(w1 * 0.85, -w1 * 0.55);\n"                     \
	"    float c0 = pbr_wfbm(p * 1.15 + wv);\n"                        \
	"    float dens = smoothstep(0.42, 0.76, c0);\n"                   \
	"    float c1 = pbr_wfbm((p + sdir.xz * 0.28) * 1.15 + wv);\n"     \
	"    float lit = exp(-max(c1 - c0, 0.0) * 4.5);\n"                 \
	"    vec3 c_sh = mix(amb_lin * 0.85 +\n"                           \
	"                    vec3(0.006, 0.010, 0.022),\n"                 \
	"                    vec3(0.24, 0.34, 0.52), dk2);\n"              \
	"    vec3 c_hi = mix(amb_lin * 1.6 + sun_lin * 0.22,\n"            \
	"                    sun_lin * 0.45 +\n"                           \
	"                    vec3(0.32, 0.30, 0.28), day_k);\n"            \
	"    vec3 cc = mix(c_sh, c_hi,\n"                                  \
	"                  clamp(lit * 0.78 + 0.22, 0.0, 1.0));\n"         \
	"    float ca = dens * smoothstep(0.018, 0.22, up) * 0.85;\n"      \
	"    col = mix(col, cc, ca);\n"                                    \
	"  }\n"                                                            \
	"  return col;\n"                                                  \
	"}\n"                                                              \
	"float pbr_ggx(vec3 N, vec3 V, vec3 L, float a2) {\n"              \
	"  vec3 H = normalize(V + L);\n"                                   \
	"  float nl = sat(dot(N, L));\n"                                   \
	"  float nv = max(dot(N, V), 1e-3);\n"                             \
	"  float nh = sat(dot(N, H));\n"                                   \
	"  float d = nh * nh * (a2 - 1.0) + 1.0;\n"                        \
	"  float D = a2 / (3.14159265 * d * d);\n"                         \
	"  float k = 0.5 * sqrt(a2);\n"                                    \
	"  float vis = 0.25 / ((nl * (1.0 - k) + k) *\n"                   \
	"                      (nv * (1.0 - k) + k));\n"                   \
	"  return min(D * vis * nl, 16.0);\n"                              \
	"}\n"                                                              \
	"float pbr_a2(float rough, vec3 N, float aa) {\n"                  \
	"  vec3 dx = dFdx(N), dy = dFdy(N);\n"                             \
	"  float var = 0.5 * (dot(dx, dx) + dot(dy, dy)) * aa;\n"          \
	"  float a = rough * rough;\n"                                     \
	"  return clamp(a * a + min(2.0 * var, 0.18), 0.002, 1.0);\n"      \
	"}\n"

#define PBR_WORLD_PARALLAX_GLSL                                            \
	"#if W_SHADOW\n"                                                   \
	"vec2 pbr_pom(uint nid, uint sid, vec2 uv, vec2 ddx, vec2 ddy,\n " \
	"            mat3 tbn, vec3 V, float scale, float cam_d,\n"        \
	"             out float out_h) {\n"                                \
	"  vec3 Vts = vec3(dot(V, tbn[0]), dot(V, tbn[1]),\n"              \
	"                  dot(V, tbn[2]));\n"                             \
	"  float fade = smoothstep(75.0, 10.0, cam_d) *\n"                 \
	"               smoothstep(0.16, 0.48, Vts.z);\n"                  \
	"  float s = scale * fade;\n"                                      \
	"  if (s < 0.001) {\n"                                             \
	"    out_h = SAMPLE_2D_GRAD(nid, sid, uv, ddx, ddy).a;\n"          \
	"    return uv;\n"                                                 \
	"  }\n"                                                            \
	"  vec2 pdir = -Vts.xy / max(Vts.z, 0.35);\n"                      \
	"  float plen = length(pdir);\n"                                   \
	"  if (plen > 2.2) pdir *= 2.2 / plen;\n"                          \
	"  vec2 delta = pdir * s;\n"                                       \
	"  const int NSTEP = 14;\n"                                        \
	"  float dl = 1.0 / float(NSTEP);\n"                               \
	"  vec2 duv = delta * dl;\n"                                       \
	"  float cur_l = 1.0;\n"                                           \
	"  vec2 cur_uv = uv;\n"                                            \
	"  float h = SAMPLE_2D_GRAD(nid, sid, cur_uv, ddx, ddy).a;\n"      \
	"  float prev_h = h;\n"                                            \
	"  for (int i = 0; i < NSTEP && h < cur_l; ++i) {\n"               \
	"    prev_h = h;\n"                                                \
	"    cur_uv += duv;\n"                                             \
	"    cur_l -= dl;\n"                                               \
	"    h = SAMPLE_2D_GRAD(nid, sid, cur_uv, ddx, ddy).a;\n"          \
	"  }\n"                                                            \
	"  float after = h - cur_l;\n"                                     \
	"  float before = (cur_l + dl) - prev_h;\n"                        \
	"  float w = clamp(after / max(after + before, 1e-4),\n"           \
	"                  0.0, 1.0);\n"                                   \
	"  vec2 res = cur_uv - duv * w;\n"                                 \
	"  out_h = clamp(mix(h, prev_h, w), 0.0, 1.0);\n"                  \
	"  return res;\n"                                                  \
	"}\n"                                                              \
	"float pbr_pom_shadow(uint nid, uint sid, vec2 uv, vec2 ddx,\n"    \
	"                     vec2 ddy, mat3 tbn, vec3 L, float h0,\n"     \
	"                     float scale, float cam_d) {\n"               \
	"  vec3 Lts = vec3(dot(L, tbn[0]), dot(L, tbn[1]),\n"              \
	"                  dot(L, tbn[2]));\n"                             \
	"  float s = scale * smoothstep(60.0, 10.0, cam_d);\n"             \
	"  if (s < 0.001 || Lts.z <= 0.12) return 1.0;\n"                  \
	"  vec2 ldir = Lts.xy / max(Lts.z, 0.35);\n"                       \
	"  float llen = length(ldir);\n"                                   \
	"  if (llen > 2.0) ldir *= 2.0 / llen;\n"                          \
	"  vec2 step_uv = ldir * s * 0.2;\n"                               \
	"  float step_h = (1.0 - h0) * 0.2;\n"                             \
	"  float occ = 0.0;\n"                                             \
	"  for (int i = 1; i <= 5; ++i) {\n"                               \
	"    float fi = float(i);\n"                                       \
	"    float sh = SAMPLE_2D_GRAD(nid, sid, uv + step_uv * fi,\n"     \
	"                              ddx, ddy).a;\n"                     \
	"    occ = max(occ, (sh - (h0 + step_h * fi)) * (2.6 / fi));\n"    \
	"  }\n"                                                            \
	"  return clamp(1.0 - occ * 2.2, 0.22, 1.0);\n"                    \
	"}\n"                                                              \
	"#endif\n"                                                         \
	"#if W_PBR_RT\n"                                                   \
	"layout(set = 0, binding = 29)\n"                                  \
	"  uniform accelerationStructureEXT w_gas;\n"                      \
	"layout(std430, set = 0, binding = 30)\n"                          \
	"  readonly buffer WAB { uvec2 w_attr[]; };\n"                     \
	"float pbr_sgn(float v) { return v >= 0.0 ? 1.0 : -1.0; }\n"       \
	"vec3 pbr_unoct(vec2 e) {\n"                                       \
	"  vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));\n"                 \
	"  if (v.z < 0.0)\n"                                               \
	"    v.xy = (1.0 - abs(v.yx)) *\n"                                 \
	"           vec2(pbr_sgn(v.x), pbr_sgn(v.y));\n"                   \
	"  return normalize(v);\n"                                         \
	"}\n"                                                              \
	"vec3 pbr_rt_reflect_lin(vec3 o, vec3 R, vec3 sun_lin,\n"          \
	"                        vec3 sdir, float has_sun,\n"              \
	"                        vec3 sky_lin, vec3 gnd_fill,\n"           \
	"                        vec3 sky_fill) {\n"                       \
	"  rayQueryEXT q;\n"                                               \
	"  rayQueryInitializeEXT(q, w_gas, gl_RayFlagsOpaqueEXT,\n"        \
	"                        0xFFu, o, 0.06, R, 200.0);\n"             \
	"  while (rayQueryProceedEXT(q)) {}\n"                             \
	"  if (rayQueryGetIntersectionTypeEXT(q, true) !=\n"               \
	"      gl_RayQueryCommittedIntersectionTriangleEXT)\n"             \
	"    return sky_lin;\n"                                            \
	"  uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(\n"   \
	"    q, true));\n"                                                 \
	"  uvec2 at = w_attr[prim];\n"                                     \
	"  vec4 alb = unpackUnorm4x8(at.x);\n"                             \
	"  vec3 hn = pbr_unoct(unpackUnorm2x16(at.y) * 2.0 - 1.0);\n"      \
	"  float t = rayQueryGetIntersectionTEXT(q, true);\n"              \
	"  if (dot(hn, R) > 0.0 && alb.a > 0.0) hn = -hn;\n"               \
	"  vec3 X = o + R * t + hn * 0.08;\n"                              \
	"  float nl = max(dot(hn, sdir), 0.0), vis = 1.0;\n"               \
	"  if (has_sun > 0.5 && nl > 0.0) {\n"                             \
	"    rayQueryEXT sq;\n"                                            \
	"    uint sf = gl_RayFlagsOpaqueEXT |\n"                           \
	"              gl_RayFlagsTerminateOnFirstHitEXT;\n"               \
	"    rayQueryInitializeEXT(sq, w_gas, sf, 0xFFu, X, 0.06,\n"       \
	"                          sdir, 220.0);\n"                        \
	"    while (rayQueryProceedEXT(sq)) {}\n"                          \
	"    bool miss = rayQueryGetIntersectionTypeEXT(sq, true) ==\n"    \
	"                gl_RayQueryCommittedIntersectionNoneEXT;\n"       \
	"    vis = miss ? 1.0 : 0.0;\n"                                    \
	"  }\n"                                                            \
	"  vec3 alb_l = pow(max(alb.rgb, vec3(0.0)), vec3(2.2));\n"        \
	"  float hu = sat(-hn.y * 0.5 + 0.5);\n"                           \
	"  vec3 amb = mix(gnd_fill, sky_fill, hu) * 1.15;\n"               \
	"  vec3 direct = sun_lin * (nl * vis * has_sun * 1.15);\n"         \
	"  vec3 hit_c = alb_l * (amb + direct) * 1.25;\n"                  \
	"  float ff = sat(t / 200.0);\n"                                   \
	"  return mix(hit_c, sky_lin, ff * ff);\n"                         \
	"}\n"                                                              \
	"#endif\n"                                                         \
	"#endif\n"

#define PBR_CHAR_HELPERS_GLSL                                         \
	"#if W_PBR && W_BINDLESS\n"                                   \
	"vec3 c_pbr_perturb(vec3 N, vec3 P, vec2 uv, vec3 mapN,\n"    \
	"                   float strength) {\n"                      \
	"  vec3 dp1 = dFdx(P), dp2 = dFdy(P);\n"                      \
	"  vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);\n"                  \
	"  vec3 dp2perp = cross(dp2, N), dp1perp = cross(N, dp1);\n"  \
	"  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;\n"           \
	"  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;\n"           \
	"  float invmax = max(dot(T, T), dot(B, B));\n"               \
	"  if (!(invmax > 1e-12)) return N;\n"                        \
	"  invmax = inversesqrt(invmax);\n"                           \
	"  if (dot(dp1, dp2perp) < 0.0) invmax = -invmax;\n"          \
	"  vec2 xy = mapN.xy * 2.0 - 1.0;\n"                          \
	"  xy.y = -xy.y;\n"                                           \
	"  float z = sqrt(max(1.0 - dot(xy, xy), 0.0));\n"            \
	"  vec3 mn = normalize(vec3(xy * strength, max(z, 0.25)));\n" \
	"  return normalize(mat3(T * invmax, B * invmax, N) * mn);\n" \
	"}\n"                                                         \
	"float c_pbr_ggx(vec3 N, vec3 V, vec3 L, float a2) {\n"       \
	"  vec3 H = normalize(V + L);\n"                              \
	"  float nl = sat(dot(N, L));\n"                              \
	"  float nv = max(dot(N, V), 1e-3);\n"                        \
	"  float nh = sat(dot(N, H));\n"                              \
	"  float d = nh * nh * (a2 - 1.0) + 1.0;\n"                   \
	"  float D = a2 / (3.14159265 * d * d);\n"                    \
	"  float k = 0.5 * sqrt(a2);\n"                               \
	"  float vis = 0.25 / ((nl * (1.0 - k) + k) *\n"              \
	"                      (nv * (1.0 - k) + k));\n"              \
	"  return min(D * vis * nl, 16.0);\n"                         \
	"}\n"                                                         \
	"float c_pbr_a2(float rough, vec3 N, float aa) {\n"           \
	"  vec3 dx = dFdx(N), dy = dFdy(N);\n"                        \
	"  float var = 0.5 * (dot(dx, dx) + dot(dy, dy)) * aa;\n"     \
	"  float a = rough * rough;\n"                                \
	"  return clamp(a * a + min(2.0 * var, 0.18), 0.002, 1.0);\n" \
	"}\n"                                                         \
	"#endif\n"

#define PBR_SKY_GLSL                                                      \
	"float psky_h2(vec2 p) {\n"                                       \
	"  p = fract(p * vec2(123.34, 456.21));\n"                        \
	"  p += dot(p, p + 45.32);\n"                                     \
	"  return fract(p.x * p.y);\n"                                    \
	"}\n"                                                             \
	"float psky_vn(vec2 p) {\n"                                       \
	"  vec2 i = floor(p), f = fract(p);\n"                            \
	"  f = f * f * (3.0 - 2.0 * f);\n"                                \
	"  float a = mix(psky_h2(i), psky_h2(i + vec2(1, 0)), f.x);\n"    \
	"  float b = mix(psky_h2(i + vec2(0, 1)),\n"                      \
	"                psky_h2(i + vec2(1, 1)), f.x);\n"                \
	"  return mix(a, b, f.y);\n"                                      \
	"}\n"                                                             \
	"float psky_fbm(vec2 p) {\n"                                      \
	"  float s = 0.0, a = 0.5;\n"                                     \
	"  mat2 m = mat2(0.80, -0.60, 0.60, 0.80);\n"                     \
	"  for (int i = 0; i < 5; ++i) {\n"                               \
	"    s += a * psky_vn(p);\n"                                      \
	"    p = m * p * 2.03 + vec2(13.7, 7.3);\n"                       \
	"    a *= 0.5;\n"                                                 \
	"  }\n"                                                           \
	"  return s;\n"                                                   \
	"}\n"                                                             \
	"vec3 pbr_eval_sky(vec3 dir, vec3 sdir, float t) {\n"             \
	"  float up = clamp(-dir.y, 0.0, 1.0);\n"                         \
	"  float mu = dot(dir, sdir);\n"                                  \
	"  vec3 zen = vec3(0.055, 0.19, 0.58);\n"                         \
	"  vec3 mid = vec3(0.22, 0.48, 0.84);\n"                          \
	"  vec3 hor = vec3(0.82, 0.88, 0.94);\n"                          \
	"  vec3 col = mix(hor, mid, pow(up, 0.38));\n"                    \
	"  col = mix(col, zen, pow(up, 0.85));\n"                         \
	"  float sun_az = pow(max(mu * 0.5 + 0.5, 0.0), 3.0);\n"          \
	"  float hz = pow(1.0 - up, 4.0) * (0.35 + 0.65 * sun_az);\n"     \
	"  col += vec3(0.55, 0.34, 0.16) * hz;\n"                         \
	"  float m0 = max(mu, 0.0);\n"                                    \
	"  float mie = pow(m0, 10.0) * 0.38 + pow(m0, 96.0) * 1.4;\n"     \
	"  float disc = smoothstep(0.99935, 0.99975, mu) * 10.0;\n"       \
	"  col += vec3(1.15, 0.96, 0.72) * (mie + disc);\n"               \
	"  if (-dir.y > 0.015) {\n"                                       \
	"    float hp = 1.0 / (up + 0.14);\n"                             \
	"    vec2 p = dir.xz * hp * 1.35 + vec2(t * 0.008, t * 0.004);\n" \
	"    float w1 = psky_fbm(p * 0.65 + vec2(2.4, -1.7));\n"          \
	"    vec2 wv = vec2(w1 * 0.85, -w1 * 0.55);\n"                    \
	"    float c0 = psky_fbm(p * 1.15 + wv);\n"                       \
	"    float det = psky_fbm(p * 3.1 - vec2(t * 0.012, 0.0));\n"     \
	"    float dens = smoothstep(0.42, 0.76,\n"                       \
	"                            c0 + (det - 0.5) * 0.22);\n"         \
	"    vec2 lp = p + sdir.xz * 0.28;\n"                             \
	"    float c1 = psky_fbm(lp * 1.15 + wv);\n"                      \
	"    float lit = exp(-max(c1 - c0, 0.0) * 4.5);\n"                \
	"    float sil = pow(m0, 7.0) * (1.0 - dens * 0.55) * 0.75;\n"    \
	"    vec3 cc = mix(vec3(0.24, 0.34, 0.52),\n"                     \
	"                  vec3(1.45, 1.38, 1.26),\n"                     \
	"                  clamp(lit * 0.78 + 0.22, 0.0, 1.0));\n"        \
	"    cc += vec3(1.2, 0.98, 0.75) * sil;\n"                        \
	"    float ca = dens * smoothstep(0.015, 0.22, up) * 0.92;\n"     \
	"    col = mix(col, cc, ca);\n"                                   \
	"  }\n"                                                           \
	"  return pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));\n"           \
	"}\n"

#endif
