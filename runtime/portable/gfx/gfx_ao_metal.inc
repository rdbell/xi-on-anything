/*
 * --- Scene renderer ambient occlusion (the scene_ao setting) ---
 *
 * gfx_metal.m includes this after gfx_gi_metal.inc, which owns the zone's
 * acceleration structure (the rays trace it) and gi_ts_mark. The shading side,
 * AO_MSL, is in gfx_ao_msl.h.
 *
 * AO is made once a frame at half size when the scene is done (gfx_scene_done,
 * before post effects). It uses the depth the zone and characters drew with, so
 * a character darkens the ground at its feet. Steps:
 *   ao_prep     half-size depth: nearest of each 2x2 (4x4 at quarter
 *               size, scene_ao_res), as view distance
 *               (0 is sky).
 *   ao_gtao     ground-truth AO (Jimenez et al. 2016, as XeGTAO). Per
 *               pixel, slices around the view find the horizon each way
 *               within scene_ao_radius world units, and integrate the
 *               cosine-weighted visible arc between them. FFXI_AO_CONTACT=1
 *               also uses the steepest nearby rise in each slice to shade
 *               the ground at the foot of objects. FFXI_AO_GROUNDING=1
 *               adds a wider horizon for solid objects on dry ground.
 *   ao_rays     or: short rays over the normal's hemisphere against the
 *               zone's structure (static geometry at its coarsest model,
 *               no characters). A hit within reach occludes by nearness.
 *   ao_resolve  3x3 depth-aware blur, then blend with last frame's result
 *               reprojected. Each pixel keeps its own sample count, so
 *               newly visible areas converge at once. Distance is stored
 *               beside the result.
 *   ao_leaf     FFXI_PBR_RT=1 only, at full size with its own ao_prep and
 *               ao_resolve: soft shadows from nearby leaves, and what glossy
 *               surfaces mirror. Ray code in the large surface shader costs
 *               several times more, even where it traces nothing.
 * The noise rotates each frame so the blend gathers different samples.
 *
 * The zone and characters draw before AO is made, so they read last frame's
 * result at their reprojected position (ao_at in AO_MSL). It scales only the
 * ambient term (game ambient, lamp ambient, bounce light), never the sun, moon
 * or direct lamp light. Areas last frame did not see get no AO that frame.
 */

static const char AO_KERNELS_MSL[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"using namespace metal::raytracing;\n" AO_CONTACT_MSL AO_GROUNDING_MSL
	/*
	 * vp: viewport in the target (x, y, w, h). hs: half size and its
	 * inverse. pr: P00, P11, P20, P21 (D3D projection, row-major). pz: P22,
	 * P32, P23 (+-1), far depth. prm: reach, steps, slices or rays, max
	 * reach in half pixels. tp: min blend weight, has last result, frame,
	 * max frames counted. pool: XZ bounds of the packed water. water:
	 * zone and pool heights, with Y increasing downward.
	 */
	"struct AoU { float4 vp, hs, pr, pz, prm, tp; float4x4 iv, pvp;\n"
	"             float4 pool, water; };\n"
	"static float ao_ign(float2 p) { return fract(52.9829189 * fract(dot(p, float2(0.06711056, 0.00583715)))); }\n"
	/* XeGTAO's, accurate to about 0.001 */
	"static float ao_acos(float x) {\n"
	"  float r = (-0.156583 * abs(x) + 1.5707963) * sqrt(saturate(1.0 - abs(x)));\n"
	"  return x >= 0.0 ? r : 3.14159265 - r;\n"
	"}\n"
	/*
	 * Half pixel h (its corner) at distance z in view space: x right, y up,
	 * z the distance.
	 */
	"static float3 ao_vpos(constant AoU& U, float2 h, float z) {\n"
	"  float2 ndc = float2((h.x + 0.5) * 2.0 * U.hs.z - 1.0, 1.0 - (h.y + 0.5) * 2.0 * U.hs.w);\n"
	"  float vz = z * U.pz.z;\n"
	"  return float3((ndc.x * z - vz * U.pr.z) / U.pr.x, (ndc.y * z - vz * U.pr.w) / U.pr.y, z);\n"
	"}\n"
	"static float3 ao_world(constant AoU& U, float3 P) { return (U.iv * float4(P.x, P.y, P.z * U.pz.z, 1.0)).xyz; }\n"
	/*
	 * Normal from the neighbors, toward the eye. Each axis uses the side
	 * whose depth is closer to this one, so edges stay sharp.
	 */
	"static float3 ao_normal(constant AoU& U, texture2d<float> hz,\n"
	"                        int2 p, float3 P, int stride = 1) {\n"
	"  int2 hi = int2(U.hs.xy) - 1;\n"
	"  int2 x = int2(stride, 0), y = int2(0, stride);\n"
	"  float zl = hz.read(uint2(clamp(p - x, int2(0), hi))).x;\n"
	"  float zr = hz.read(uint2(clamp(p + x, int2(0), hi))).x;\n"
	"  float zu = hz.read(uint2(clamp(p - y, int2(0), hi))).x;\n"
	"  float zd = hz.read(uint2(clamp(p + y, int2(0), hi))).x;\n"
	"  bool r = zr > 0.0 && (zl <= 0.0 || abs(zr - P.z) < abs(zl - P.z));\n"
	"  bool d = zd > 0.0 && (zu <= 0.0 || abs(zd - P.z) < abs(zu - P.z));\n"
	"  float3 dx = r ? ao_vpos(U, float2(p + x), zr) - P :\n"
	"      (zl > 0. ? P - ao_vpos(U, float2(p - x), zl) : float3(1,0,0));\n"
	"  float3 dy = d ? ao_vpos(U, float2(p + y), zd) - P :\n"
	"      (zu > 0. ? P - ao_vpos(U, float2(p - y), zu) : float3(0,1,0));\n"
	"  float3 n = normalize(cross(dx, dy));\n"
	"  return dot(n, P) > 0.0 ? -n : n;\n"
	"}\n"
	"kernel void ao_prep(constant AoU& U [[buffer(0)]], depth2d<float> dt [[texture(0)]],\n"
	"                    texture2d<float, access::write> hz [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
	"  if (p.x >= uint(U.hs.x) || p.y >= uint(U.hs.y)) return;\n"
	"  uint2 b = uint2(U.vp.xy + floor(float2(p) * U.vp.zw * U.hs.zw)), hi = uint2(dt.get_width(), dt.get_height()) - 1u;\n"
	"  uint2 n = uint2(clamp(ceil(U.vp.zw * U.hs.zw), 1.0, 4.0));\n" /* 2x2 at half size, 4x4 at quarter */
	"  float z = 1e30;\n"
	"  for (uint k = 0; k < n.x * n.y; ++k) {\n"
	"    float d = dt.read(min(b + uint2(k % n.x, k / n.x), hi));\n"
	/*
	 * sky, or nothing drawn irradiance map texels across, inside the border
	 * distance map texels across
	 */
	"    if (d >= U.pz.w) continue;\n"
	"    float vz = U.pz.y / (d * U.pz.z - U.pz.x);\n"
	"    z = min(z, vz * U.pz.z);\n"
	"  }\n"
	"  hz.write(float4(z < 1e29 && z > 0.0 ? z : 0.0), p);\n"
	"}\n"
	"kernel void ao_gtao(constant AoU& U [[buffer(0)]], texture2d<float> hz [[texture(0)]],\n"
	"                    texture2d<float, access::write> out [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
	"  if (p.x >= uint(U.hs.x) || p.y >= uint(U.hs.y)) return;\n"
	"  float z = hz.read(p).x;\n"
	/*
	 * Reach in texels each way (texels need not be square on screen),
	 * capped to prm.w texels near the eye.
	 */
	"  float R = U.prm.x;\n"
	"  float2 rpx = R / max(z, 1e-3) * float2(U.pr.x, U.pr.y) * 0.5 * U.hs.xy;\n"
	"  float big = max(rpx.x, rpx.y);\n"
	"  if (z <= 0.0 || big < 1.0) { out.write(float4(1.0), p); return; }\n"
	"  if (big > U.prm.w) { float k = U.prm.w / big; rpx *= k, R *= k; }\n"
	/* one texel step along the longer axis */
	"  float2 px1 = rpx / max(rpx.x, rpx.y);\n"
	"  float3 P = ao_vpos(U, float2(p), z), N = ao_normal(U, hz, int2(p), P), V = normalize(-P);\n"
	"  int steps = int(U.prm.y), slices = int(U.prm.z);\n"
	"  float fr = U.tp.z, n0 = ao_ign(float2(p) + 5.588238 * fr), n1 = ao_ign(float2(p) + float2(37.0, 17.0) + 5.588238 * fr);\n"
	"  float2 hi = U.hs.xy - 1.0;\n"
	"  float vis = 0.0;\n"
	"  float3 up = -float3(U.iv[0].y, U.iv[1].y, U.iv[2].y * U.pz.z);\n"
	"  float ground = smoothstep(.45, .85, dot(N, up));\n"
	"  float reach = min(.78, U.prm.x);\n"
	"  float contact = 0.0;\n"
	"  float radius = 1.75 * min(1., U.prm.x);\n"
	/* A wider slope estimate smooths uneven rows of half-size depth. */
	"  float3 slope = k_grounding ? ao_normal(U, hz, int2(p), P, 3) : N;\n"
	"  float shade = 0.;\n"
	"  for (int s = 0; s < slices; ++s) {\n"
	"    float peak = 0.0;\n"
	"    float2 prev = 0., horizon = 0., last = 0.;\n"
	"    float phi = (float(s) + n0) * (3.14159265 / float(slices));\n"
	"    float2 om = float2(cos(phi), -sin(phi));\n"
	"    float3 dv = float3(cos(phi), sin(phi), 0.0), od = dv - dot(dv, V) * V, ax = normalize(cross(od, V));\n"
	"    float3 pn = N - ax * dot(N, ax);\n"
	"    float pl = length(pn);\n"
	"    float cn = saturate(dot(pn, V) / max(pl, 1e-4)), n = (dot(od, pn) >= 0.0 ? 1.0 : -1.0) * ao_acos(cn);\n"
	"    float lo0 = cos(n + 1.5707963), lo1 = cos(n - 1.5707963), h0c = lo0, h1c = lo1;\n"
	/* Only the wide horizon uses the extra step beyond the GTAO radius. */
	"    for (int j = 0; j < steps + int(k_grounding); ++j) {\n"
	"      float t = (float(j) + fract(n1 + float(j) * 0.618034)) / float(steps);\n"
	"      float2 off = om * (t * t * rpx + px1);\n"
	"      float2 rise = 0.;\n"
	"      for (int side = 0; side < 2; ++side) {\n"
	"        float2 q = float2(p) + (side == 0 ? off : -off);\n"
	"        if (any(q < 0.0) || any(q > hi)) continue;\n"
	"        float zq = hz.read(uint2(q + 0.5)).x;\n"
	"        if (zq <= 0.0) continue;\n"
	"        float3 dd = ao_vpos(U, floor(q + 0.5), zq) - P;\n"
	"        float l = length(dd);\n"
	"        if (l < 1e-4) continue;\n"
	"        if (k_grounding) {\n"
	"          rise[side] = ao_rise(dd, l, up, slope, radius);\n"
	"          if (j == steps) continue;\n"
	"        }\n"
	"        float w = saturate((R - l) / (0.4 * R));\n"
	"        float c = dot(dd, V) / l;\n"
	"        if (k_contact) {\n"
	"          peak = max(peak, ao_contact(dd, l, up, N, reach));\n"
	"        }\n"
	"        if (side == 0) h0c = max(h0c, mix(lo0, c, w)); else h1c = max(h1c, mix(lo1, c, w));\n"
	"      }\n"
	"      if (k_grounding) {\n"
	/* Rounding can put consecutive steps on the same blade of grass. */
	"        float2 tap = floor(off + .5);\n"
	"        if (any(tap != last)) horizon = max(horizon, rise * prev);\n"
	"        prev = rise;\n"
	"        last = tap;\n"
	"      }\n"
	"    }\n"
	"    float h0 = -ao_acos(clamp(h1c, -1.0, 1.0)), h1 = ao_acos(clamp(h0c, -1.0, 1.0));\n"
	"    h0 = n + clamp(h0 - n, -1.5707963, 1.5707963), h1 = n + clamp(h1 - n, -1.5707963, 1.5707963);\n"
	"    float sn = sin(n);\n"
	"    contact += peak;\n"
	"    shade += sqrt(horizon.x) + sqrt(horizon.y);\n"
	"    vis += pl * ((cn + 2.0 * h0 * sn - cos(2.0 * h0 - n)) + (cn + 2.0 * h1 * sn - cos(2.0 * h1 - n))) * 0.25;\n"
	"  }\n"
	"  float ao = saturate(vis / float(slices));\n"
	"  if (k_contact) {\n"
	"    float mask = saturate(1.7 * contact / slices);\n"
	"    ao *= 1. - .78 * ground * mask;\n"
	"  }\n"
	"  if (k_grounding) {\n"
	"    float3 world = ao_world(U, P);\n"
	"    float dry = ao_dry(world, U.pool, U.water.xy);\n"
	"    float mask = saturate(2.45 * shade / slices);\n"
	"    float face = smoothstep(.45, .85, dot(slope, up));\n"
	"    ao *= ao_ground(mask, min(face, ground), dry, z, dot(P, up));\n"
	"  }\n"
	"  out.write(float4(ao), p);\n"
	"}\n"
	/*
	 * Zone triangle colors and normals (gi_flatten in gfx_gi_metal.inc): x
	 * is albedo and two-sidedness, y the octahedral normal.
	 */
	"static float3 ao_unoct(float2 e) {\n"
	"  float3 v = float3(e, 1.0 - abs(e.x) - abs(e.y));\n"
	"  if (v.z < 0.0) v.xy = (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);\n"
	"  return normalize(v);\n"
	"}\n"
	"kernel void ao_rays(constant AoU& U [[buffer(0)]], texture2d<float> hz [[texture(0)]],\n"
	"                    texture2d<float, access::write> out [[texture(1)]], primitive_acceleration_structure as [[buffer(1)]],\n"
	"                    device const uint2* attr [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {\n"
	"  if (p.x >= uint(U.hs.x) || p.y >= uint(U.hs.y)) return;\n"
	"  float z = hz.read(p).x;\n"
	"  if (z <= 0.0) { out.write(float4(1.0), p); return; }\n"
	"  float3 P = ao_vpos(U, float2(p), z), N = ao_normal(U, hz, int2(p), P);\n"
	"  float3 W = ao_world(U, P), Nw = normalize((U.iv * float4(N.x, N.y, N.z * U.pz.z, 0.0)).xyz);\n"
	"  float3 T = normalize(abs(Nw.y) < 0.99 ? cross(Nw, float3(0, 1, 0)) : cross(Nw, float3(1, 0, 0))), B = cross(Nw, T);\n"
	"  bool fine = U.prm.z >= 3.5;\n"
	"  float3 o = W + Nw * (0.03 + 0.002 * z);\n"
	"  float tmin = fine ? 0.010 : 0.0;\n"
	"  float R = U.prm.x, fr = U.tp.z;\n"
	"  float n0 = ao_ign(float2(p) + 5.588238 * fr), n1 = ao_ign(float2(p) + float2(37.0, 17.0) + 5.588238 * fr);\n"
	"  intersector<triangle_data> is;\n"
	"  is.assume_geometry_type(geometry_type::triangle);\n"
	"  is.force_opacity(forced_opacity::opaque);\n"
	"  int nr = int(U.prm.z);\n"
	"  float occ = 0.0;\n"
	"  for (int r = 0; r < nr; ++r) {\n"
	"    float u1 = fract(n0 + float(r) / float(nr)), u2 = fract(n1 + float(r) * 0.618034);\n" /* cosine-weighted */
	"    float sr = sqrt(u1), ph = 6.2831853 * u2;\n"
	"    float3 d = normalize(T * (sr * cos(ph)) + B * (sr * sin(ph)) + Nw * sqrt(max(1.0 - u1, 0.0)));\n"
	"    ray ry(o, d, tmin, R);\n"
	"    auto h = is.intersect(ry, as);\n"
	"    if (h.type == intersection_type::none) continue;\n"
	"    uint2 at = attr[h.primitive_id];\n"
	"    uint fl = at.x >> 24;\n"
	"    float3 hn = ao_unoct(unpack_unorm2x16_to_float(at.y) * 2.0 - 1.0);\n"
	/* backface: the coarse model under the drawn one */
	"    if (dot(hn, d) > 0.0 && (fl & 2u) == 0u) continue;\n"
	"    float f = 1.0 - h.distance / R;\n"
	"    float w = fine && (fl & 16u) != 0u ? 0.35 : 1.0;\n"
	"    occ += w * (fine ? (0.55 * f * f + 0.45 * f) : f);\n"
	"  }\n"
	"  out.write(float4(saturate(1.0 - occ / float(nr))), p);\n"
	"}\n"
	/*
	 * Soft shadows cast by nearby leaves and props. x is the canopy's fixed
	 * light, y the sun or moon. A direction's w is 0 when the frame has no
	 * such light.
	 */
	"struct LeafU { float4 canopy, sun; };\n"
	"static float leaf_shadow(primitive_acceleration_structure as,\n"
	"                         device const uint2* attr, float3 W,\n"
	"                         float3 N, float3 L, float gap, float reach,\n"
	"                         float cone, float2 noise) {\n"
	"  float3 up = abs(L.y) < .99 ? float3(0, 1, 0) : float3(1, 0, 0);\n"
	"  float3 T = normalize(cross(L, up)), B = cross(L, T);\n"
	"  float3 o = W + N * (dot(N, L) >= 0. ? gap : -gap) + L * gap;\n"
	"  intersector<triangle_data> is;\n"
	"  is.assume_geometry_type(geometry_type::triangle);\n"
	"  is.force_opacity(forced_opacity::opaque);\n"
	"  float vis = 0.;\n"
	"  for (int k = 0; k < 2; ++k) {\n"
	"    float r = sqrt((float(k) + noise.y) * .5) * cone;\n"
	"    float a = 6.2831853 * noise.x + float(k) * 2.3999632;\n"
	"    float3 d = normalize(L + (T * cos(a) + B * sin(a)) * r);\n"
	"    auto h = is.intersect(ray(o, d, .01, reach), as);\n"
	"    float block = 0.;\n"
	"    if (h.type != intersection_type::none) {\n"
	"      uint2 at = attr[h.primitive_id];\n"
	"      uint fl = at.x >> 24;\n"
	"      float2 oct = unpack_unorm2x16_to_float(at.y) * 2. - 1.;\n"
	"      bool back = dot(ao_unoct(oct), d) > 0. && (fl & 2u) == 0u;\n"
	"      block = back ? 0. : smoothstep(reach, 0., h.distance);\n"
	/* The rays see a cutout card as solid. */
	"      if (fl & 16u) block *= .32;\n"
	"    }\n"
	"    vis += .5 - .5 * block;\n"
	"  }\n"
	"  return vis;\n"
	"}\n"
	/*
	 * What a glossy surface here mirrors nearby: color, and how much of it
	 * hides the sky. The normal is flat, so a wide cone stands in for the
	 * surface detail.
	 */
	"static float4 leaf_mirror(primitive_acceleration_structure as,\n"
	"                          device const uint2* attr, float3 W,\n"
	"                          float3 N, float3 V, float gap, float reach,\n"
	"                          float2 noise) {\n"
	"  float3 R = reflect(V, N);\n"
	"  float3 up = abs(R.y) < .99 ? float3(0, 1, 0) : float3(1, 0, 0);\n"
	"  float3 T = normalize(cross(R, up)), B = cross(R, T);\n"
	"  float a = 6.2831853 * noise.x, r = .25 * sqrt(noise.y);\n"
	"  float3 d = normalize(R + (T * cos(a) + B * sin(a)) * r);\n"
	"  d = normalize(d + N * max(0., .02 - dot(d, N)));\n"
	"  intersector<triangle_data> is;\n"
	"  is.assume_geometry_type(geometry_type::triangle);\n"
	"  is.force_opacity(forced_opacity::opaque);\n"
	"  auto h = is.intersect(ray(W + N * gap, d, .01, reach), as);\n"
	"  if (h.type == intersection_type::none) return 0.;\n"
	"  uint2 at = attr[h.primitive_id];\n"
	"  uint fl = at.x >> 24;\n"
	"  float2 oct = unpack_unorm2x16_to_float(at.y) * 2. - 1.;\n"
	"  bool back = dot(ao_unoct(oct), d) > 0. && (fl & 2u) == 0u;\n"
	"  if (back || (fl & 16u)) return 0.;\n"
	"  float hide = saturate((reach - h.distance) * .45);\n"
	"  float3 color = unpack_unorm4x8_to_float(at.x).rgb;\n"
	"  return float4(pow(color, 2.2) * hide, hide);\n"
	"}\n"
	"kernel void ao_leaf(constant AoU& U [[buffer(0)]],\n"
	"                    primitive_acceleration_structure as [[buffer(1)]],\n"
	"                    device const uint2* attr [[buffer(2)]],\n"
	"                    constant LeafU& S [[buffer(3)]],\n"
	"                    texture2d<float> hz [[texture(0)]],\n"
	"                    texture2d<float, access::write> out [[texture(1)]],\n"
	"                    texture2d<float, access::write> gl [[texture(4)]],\n"
	"                    uint2 p [[thread_position_in_grid]]) {\n"
	"  if (any(p >= uint2(U.hs.xy))) return;\n"
	"  float z = hz.read(p).x;\n"
	"  float3 P = ao_vpos(U, float2(p), z);\n"
	"  float far = length(P);\n"
	"  float2 vis = 1.;\n"
	"  float4 mirror = 0.;\n"
	"  if (z > 0. && far < 28.) {\n"
	"    float3 n = ao_normal(U, hz, int2(p), P);\n"
	"    float3 W = ao_world(U, P);\n"
	"    float3 N = normalize((U.iv * float4(n.xy, n.z * U.pz.z, 0)).xyz);\n"
	"    float gap = .014 + .001 * z;\n"
	"    float2 q = float2(p) + 5.588238 * U.tp.z;\n"
	"    float2 noise = float2(ao_ign(q), ao_ign(q + float2(37, 17)));\n"
	"    if (S.canopy.w > 0.)\n"
	"      vis.x = leaf_shadow(as, attr, W, N, S.canopy.xyz, gap, 2.4, .2,\n"
	"                          noise);\n"
	"    if (S.sun.w > 0.)\n"
	"      vis.y = leaf_shadow(as, attr, W, N, S.sun.xyz, gap, 8., .045,\n"
	"                          noise);\n"
	"    vis = mix(vis, 1., smoothstep(20., 28., far));\n"
	/* The canopy would darken everything under it. Look less far. */
	"    if (far < 20.)\n"
	"      mirror = leaf_mirror(as, attr, W, N,\n"
	"          normalize((U.iv * float4(P.xy, z * U.pz.z, 0)).xyz), gap,\n"
	"          S.sun.w > 0. ? 18. : 3.5, noise.yx);\n"
	"  }\n"
	"  out.write(float4(vis, 0, 0), p);\n"
	"  gl.write(mirror, p);\n"
	"}\n"
	"constant bool k_leaf [[function_constant(2)]];\n"
	"kernel void ao_resolve(constant AoU& U [[buffer(0)]], texture2d<float> hz [[texture(0)]], texture2d<float> raw [[texture(1)]],\n"
	"                       texture2d<float> hist [[texture(2)]], texture2d<float, access::write> out [[texture(3)]],\n"
	"    texture2d<float> gl [[texture(4), function_constant(k_leaf)]],\n"
	"    texture2d<float> glh [[texture(5), function_constant(k_leaf)]],\n"
	"    texture2d<float, access::write> glo\n"
	"        [[texture(6), function_constant(k_leaf)]],\n"
	"                       uint2 p [[thread_position_in_grid]]) {\n"
	"  if (p.x >= uint(U.hs.x) || p.y >= uint(U.hs.y)) return;\n"
	"  float z = hz.read(p).x;\n"
	"  if (z <= 0.0) { out.write(float4(1.0, 0.0, 0.0, 0.0), p); return; }\n"
	"  int2 hi = int2(U.hs.xy) - 1;\n"
	"  float2 s = 0.0;\n"
	"  float4 m = 0.0;\n"
	"  float ws = 0.0;\n"
	"  for (int y = -1; y <= 1; ++y)\n"
	"    for (int x = -1; x <= 1; ++x) {\n"
	"      uint2 q = uint2(clamp(int2(p) + int2(x, y), int2(0), hi));\n"
	"      float zq = hz.read(q).x;\n"
	"      float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0) * saturate(1.0 - abs(zq - z) / (0.03 * z));\n"
	"      s += raw.read(q).xy * w, ws += w;\n"
	"      if (k_leaf) m += gl.read(q) * w;\n"
	"    }\n"
	"  s = ws > 0.0 ? s / ws : raw.read(p).xy;\n"
	"  if (k_leaf) m = ws > 0.0 ? m / ws : gl.read(p);\n"
	"  float2 a = s;\n"
	"  float cnt = 1.0;\n"
	"  if (U.tp.y > 0.5) {\n"
	"    float4 pc = U.pvp * float4(ao_world(U, ao_vpos(U, float2(p), z)), 1.0);\n"
	"    if (pc.w > 1e-4) {\n"
	"      float2 uv = float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);\n"
	"      float2 t = uv * U.hs.xy - 0.5, f = fract(t);\n"
	"      int2 b = int2(floor(t));\n"
	"      float4 hv = float4(0.0), hm = 0.0;\n"
	"      float hw = 0.0;\n"
	"      for (int k = 0; k < 4; ++k) {\n"
	"        int2 o = b + int2(k & 1, k >> 1);\n"
	"        if (any(o < 0) || any(o > hi)) continue;\n"
	"        float4 h = hist.read(uint2(o));\n"
	"        float w = ((k & 1) ? f.x : 1.0 - f.x) * ((k >> 1) ? f.y : 1.0 - f.y) * saturate(1.0 - abs(h.y - pc.w) / (0.05 * pc.w));\n"
	"        hv += h * w, hw += w;\n"
	"        if (k_leaf) hm += glh.read(uint2(o)) * w;\n"
	"      }\n"
	"      if (hw > 0.05) {\n"
	"        hv /= hw;\n"
	"        cnt = min(hv.z + 1.0, U.tp.w);\n"
	"        a = mix(hv.xw, s, max(1.0 / cnt, U.tp.x));\n"
	"        if (k_leaf) m = mix(hm / hw, m, max(1.0 / cnt, U.tp.x));\n"
	"      }\n"
	"    }\n"
	"  }\n"
	"  out.write(float4(a.x, z, cnt, a.y), p);\n"
	"  if (k_leaf) glo.write(m, p);\n"
	"}\n";

/* AoU of AO_KERNELS_MSL */
typedef struct AoU {
	float vp[4], hs[4], pr[4], pz[4], prm[4], tp[4];
	float iv[16], pvp[16];
	float pool[4], water[4];
} AoU;

/* AU of AO_MSL */
typedef struct AoShadeU {
	float pvp[16];
	float vp[4];
	float k[4];
} AoShadeU;

static struct {
	int tried;
	bool grounding;
	uint32_t pool_zone;
	float pool[4], level;
	id<MTLLibrary> lib;
	id<MTLComputePipelineState> prep, gtao, rays, resolve;
	id<MTLTexture> hz, raw, hist[2];
	int cur; /* hist[cur] is the last result */
	uint32_t hw, hh;
	uint32_t frame;
	/* this frame's zone draw: depth, target, camera, viewport (ao_note) */
	id<MTLTexture> depth, rt;
	uint64_t noted;
	float view[16], proj[16];
	uint32_t vp[4];
	/*
	 * last result's camera (row-major view x projection) and viewport; made
	 * is its frame
	 */
	float made_vp[16];
	uint32_t made_view[4];
	uint64_t made;
	int on; /* this batch's zone and characters use AO */
	AoShadeU su;
} g_ao;

/* The results of ao_leaf. hist[cur] and mirror[cur] are the last ones. */
static struct {
	id<MTLComputePipelineState> trace, resolve;
	id<MTLTexture> hz, raw, hist[2], mirror_raw, mirror[2];
	int cur;
	uint64_t noted, made;
	/* LeafU of AO_KERNELS_MSL, from this frame's zone draws */
	struct {
		float canopy[4], sun[4];
	} light;
} g_leaf;

static int ao_init(void)
{
	if (g_ao.tried)
		return g_ao.resolve != nil;
	g_ao.tried = 1;
	g_ao.lib = compile(AO_KERNELS_MSL);
	if (!g_ao.lib)
		return 0;
	id<MTLComputePipelineState> *pp[6] = { &g_ao.prep,	&g_ao.gtao,
					       &g_ao.rays,	&g_leaf.trace,
					       &g_leaf.resolve, &g_ao.resolve };
	NSString *names[6] = { @"ao_prep", @"ao_gtao",	  @"ao_rays",
			       @"ao_leaf", @"ao_resolve", @"ao_resolve" };
	for (int i = 0; i < 6; ++i) {
		NSError *err = nil;
		id<MTLFunction> fn;

		if (pp[i] == &g_ao.gtao) {
			const char *v = getenv("FFXI_AO_CONTACT");
			bool contact = v && atoi(v);
			const char *g = getenv("FFXI_AO_GROUNDING");
			g_ao.grounding = g && atoi(g);
			MTLFunctionConstantValues *fc =
				[[MTLFunctionConstantValues alloc] init];

			[fc setConstantValue:&contact
					type:MTLDataTypeBool
				     atIndex:0];
			[fc setConstantValue:&g_ao.grounding
					type:MTLDataTypeBool
				     atIndex:1];
			fn = [g_ao.lib newFunctionWithName:names[i]
					    constantValues:fc
						     error:&err];
			[fc release];
		} else if (i >= 4) {
			bool leaf = pp[i] == &g_leaf.resolve;
			MTLFunctionConstantValues *fc =
				[[MTLFunctionConstantValues alloc] init];

			[fc setConstantValue:&leaf
					type:MTLDataTypeBool
				     atIndex:2];
			fn = [g_ao.lib newFunctionWithName:names[i]
					    constantValues:fc
						     error:&err];
			[fc release];
		} else {
			fn = [g_ao.lib newFunctionWithName:names[i]];
		}
		*pp[i] =
			fn ? [made(FX_MADE_PIPELINE, "scene AO")
				     newComputePipelineStateWithFunction:fn
								   error:&err] :
			     nil;
		[fn release];
		if (!*pp[i] && i != 2 &&
		    i != 3) /* rays only where ray queries exist */
		{
			__atomic_fetch_add(&g_failures, 1, __ATOMIC_RELAXED);
			fprintf(stderr,
				"[recomp] gfx: scene occlusion: %s failed: %s\n",
				[names[i] UTF8String],
				err ? [[err localizedDescription] UTF8String] :
				      "?");
			g_ao.resolve = nil;
			return 0;
		}
	}
	return 1;
}

/*
 * Method and size per quality: 1 GTAO low (2 slices, 4 steps each way), 2 GTAO
 * high (3 slices, 6 steps), 3 rays low (1 per pixel), 4 rays high (2).
 */
static int ao_rays_q(void)
{
	return g_fxs.scene_ao_q >= 2.5f;
}

/*
 * Zone draw (gfx_world_draw): note its depth and camera, the first draw this
 * frame into the main target.
 */
static void ao_note(const GfxWorldFrame *f, id<MTLTexture> depth)
{
	if (g_fxs.scene_ao <= 0.0f || !depth || g_rt_face || g_rt_level ||
	    g_ao.noted == g_serial)
		return;
	if (g_ao.depth != depth)
		[g_ao.depth release], g_ao.depth = [depth retain];
	if (g_ao.rt != g_rt->tex)
		[g_ao.rt release], g_ao.rt = [g_rt->tex retain];
	memcpy(g_ao.view, f->view, 64), memcpy(g_ao.proj, f->proj, 64);
	uint32_t w = (uint32_t)g_rt->tex.width, h = (uint32_t)g_rt->tex.height;
	uint32_t x = f->vp[0] < w ? f->vp[0] : 0,
		 y = f->vp[1] < h ? f->vp[1] : 0;
	uint32_t vw = f->vp[2] && x + f->vp[2] <= w ? f->vp[2] : w - x,
		 vh = f->vp[3] && y + f->vp[3] <= h ? f->vp[3] : h - y;
	g_ao.vp[0] = x, g_ao.vp[1] = y, g_ao.vp[2] = vw, g_ao.vp[3] = vh;
	g_ao.noted = g_serial;
}

static int ao_tex(id<MTLTexture> *t, uint32_t w, uint32_t h, MTLPixelFormat f)
{
	if (*t && (*t).width == w && (*t).height == h)
		return 1;
	[*t release];
	MTLTextureDescriptor *d = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:f
					     width:w
					    height:h
					 mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	d.storageMode = MTLStorageModePrivate;
	*t = [made(FX_MADE_TEXTURE, "scene AO") newTextureWithDescriptor:d];
	return *t != nil;
}

static void inverse4(const float *m, float *out);

/* AO's skips: the reason now (NULL: it runs), and frames skipped so far */
static struct {
	const char *why;
	uint32_t n;
} g_ao_skip;

/* A frame without AO. The log says when it stops, and when the reason moves. */
static void ao_skipped(const char *why)
{
	if (!g_ao_skip.why)
		g_ao_skip.n = 0;
	if (g_ao_skip.why != why)
		fprintf(stderr,
			"[recomp] gfx: scene AO skipped: %s (from frame %llu)\n",
			why, (unsigned long long)g_serial);
	g_ao_skip.why = why;
	g_ao_skip.n++;
}

/* A frame with AO. The log says when it runs after a skip. */
static void ao_runs(void)
{
	if (g_ao_skip.why)
		fprintf(stderr,
			"[recomp] gfx: scene AO runs again after %u frames skipped\n",
			g_ao_skip.n);
	g_ao_skip.why = NULL;
}

/*
 * Reflections draw over the floor without writing depth. A pool can sit
 * above the zone water level. Keep its bounds while the zone is loaded.
 */
static void ao_water(AoU *u)
{
	const float (*v)[4] = g_pbr.shoreline.contents;
	float *b = g_ao.pool;

	u->water[0] = g_pbr.env.has_water_y ? g_pbr.env.water_y :
		      g_pbr.cfg.has_water_y ? g_pbr.cfg.water_y :
		      g_pbr.have_water	    ? g_pbr.water_y :
					      1e6f;
	if (!v) {
		g_ao.pool_zone = 0;
		u->water[1] = 1e6f;
		return;
	}
	if (g_ao.pool_zone != g_pbr.zone) {
		b[0] = b[2] = v[0][0];
		b[1] = b[3] = v[0][2];
		g_ao.level = v[0][1];
		for (uint32_t i = 1; i < g_pbr.surface.nvertices; i++) {
			b[0] = fminf(b[0], v[i][0]);
			b[1] = fminf(b[1], v[i][2]);
			b[2] = fmaxf(b[2], v[i][0]);
			b[3] = fmaxf(b[3], v[i][2]);
			g_ao.level = fminf(g_ao.level, v[i][1]);
		}
		g_ao.pool_zone = g_pbr.zone;
	}
	memcpy(u->pool, b, sizeof(u->pool));
	u->water[1] = g_ao.level;
	if (!g_pbr.surface.unlifted)
		u->water[1] -= fmaxf(g_fxs.water_lift, 0);
}

/* Zone draw: note the lights that leaves near the camera block. */
static void leaf_note(const GfxWorldInst *inst, uint32_t n)
{
	if (!g_pbr.rt)
		return;
	if (g_leaf.noted != g_serial)
		memset(&g_leaf.light, 0, sizeof(g_leaf.light));
	g_leaf.noted = g_serial;
	for (uint32_t i = 0; i < n; i++) {
		const float *d = inst[i].sun_dir;
		float *to = g_leaf.light.sun;

		if (d[3] >= UNDERSTORY_LIGHT)
			to = g_leaf.light.canopy;
		else if (g_shd.on)
			d = g_shd.u.dir;
		else if (d[3] <= 0)
			d = inst[i].sun2_dir;
		float len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);

		if (to[3] > 0 || d[3] <= 0 || len < .1f)
			continue;
		for (int c = 0; c < 3; c++)
			to[c] = d[c] / len;
		to[3] = 1;
	}
}

/* Make this frame's leaf shadows with the camera ao_make set up in u. */
static void leaf_make(AoU u, int cut)
{
	uint32_t div = g_ao.vp[2] > 2560 ? 2 : 1;
	uint32_t w = (g_ao.vp[2] + div - 1) / div;
	float shape = u.pr[1] != 0 ? fabsf(u.pr[0] / u.pr[1]) : 1;
	uint32_t h = MIN((uint32_t)((float)w * shape + .5f), g_ao.vp[3]);
	int fresh = !g_leaf.hist[0] || g_leaf.hist[0].width != w ||
		    g_leaf.hist[0].height != h;

	if (!g_pbr.rt || !g_leaf.trace || !g_leaf.resolve ||
	    g_leaf.noted != g_serial ||
	    (g_leaf.light.canopy[3] <= 0 && g_leaf.light.sun[3] <= 0))
		return;
	if (!ao_tex(&g_leaf.mirror_raw, w, h, MTLPixelFormatRGBA8Unorm) ||
	    !ao_tex(&g_leaf.mirror[0], w, h, MTLPixelFormatRGBA16Float) ||
	    !ao_tex(&g_leaf.mirror[1], w, h, MTLPixelFormatRGBA16Float) ||
	    !ao_tex(&g_leaf.hz, w, h, MTLPixelFormatR32Float) ||
	    !ao_tex(&g_leaf.raw, w, h, MTLPixelFormatRG16Float) ||
	    !ao_tex(&g_leaf.hist[0], w, h, MTLPixelFormatRGBA16Float) ||
	    !ao_tex(&g_leaf.hist[1], w, h, MTLPixelFormatRGBA16Float))
		return;
	u.hs[0] = (float)w, u.hs[1] = (float)h;
	u.hs[2] = 1 / u.hs[0], u.hs[3] = 1 / u.hs[1];
	u.tp[1] = !fresh && !cut && g_leaf.made + 1 >= g_serial;
	MTLComputePassDescriptor *cp =
		[MTLComputePassDescriptor computePassDescriptor];
	MTLSize grid = MTLSizeMake(w, h, 1), group = MTLSizeMake(8, 8, 1);
	int next = g_leaf.cur ^ 1;

	gi_ts_mark(cp, GFX_PASS_SCENE_AO_TRACE);
	id<MTLComputeCommandEncoder> e =
		[cmd() computeCommandEncoderWithDescriptor:cp];
	[e setBytes:&u length:sizeof(u) atIndex:0];
	[e setComputePipelineState:g_ao.prep];
	[e setTexture:g_ao.depth atIndex:0];
	[e setTexture:g_leaf.hz atIndex:1];
	[e dispatchThreads:grid threadsPerThreadgroup:group];
	[e memoryBarrierWithScope:MTLBarrierScopeTextures];
	[e setComputePipelineState:g_leaf.trace];
	[e setAccelerationStructure:g_gi.as atBufferIndex:1];
	[e setBuffer:g_gi.attr offset:0 atIndex:2];
	[e setBytes:&g_leaf.light length:sizeof(g_leaf.light) atIndex:3];
	[e setTexture:g_leaf.hz atIndex:0];
	[e setTexture:g_leaf.raw atIndex:1];
	[e setTexture:g_leaf.mirror_raw atIndex:4];
	[e dispatchThreads:grid threadsPerThreadgroup:group];
	[e memoryBarrierWithScope:MTLBarrierScopeTextures];
	[e setComputePipelineState:g_leaf.resolve];
	[e setTexture:g_leaf.mirror[g_leaf.cur] atIndex:5];
	[e setTexture:g_leaf.mirror[next] atIndex:6];
	[e setTexture:g_leaf.raw atIndex:1];
	[e setTexture:g_leaf.hist[g_leaf.cur] atIndex:2];
	[e setTexture:g_leaf.hist[next] atIndex:3];
	[e dispatchThreads:grid threadsPerThreadgroup:group];
	[e endEncoding];
	g_leaf.cur = next;
	g_leaf.made = g_serial;
}

/* Bind the last results. They share the AO's camera. White means none. */
static void leaf_bind(id<MTLRenderCommandEncoder> e)
{
	int have = g_ao.on && g_leaf.made && g_leaf.made == g_ao.made;

	[e setFragmentTexture:have ? g_leaf.hist[g_leaf.cur] : g_pbr.white
		      atIndex:15];
	[e setFragmentTexture:have ? g_leaf.mirror[g_leaf.cur] : g_pbr.white
		      atIndex:16];
}

/*
 * Scene done (gfx_scene_done): make this frame's AO from the zone's depth,
 * before post effects.
 */
static void ao_make(GfxTex *color)
{
	const char *why = NULL;

	if (g_fxs.scene_ao <= 0.0f)
		why = "it is off (scene_ao 0)";
	else if (g_ao.noted != g_serial)
		why = "no zone draw this frame";
	else if (!color || color->tex != g_ao.rt)
		why = "the scene's target is not the zone's";
	else if (!ao_init())
		why = "its shaders did not build";
	if (why) {
		ao_skipped(why);
		return;
	}
	int rays = ao_rays_q() && g_ao.rays && g_gi.as && g_gi.attr;
	@autoreleasepool {
		flush_pass();
		/*
		 * Half (or a quarter, scene_ao_res) the viewport wide, and
		 * as tall as keeps texels square on screen. The scene target
		 * can be a square stretched to the window; the projection
		 * gives the window's shape.
		 */
		const float *P = g_ao.proj;
		uint32_t div = g_fxs.scene_ao_res <= 1.5f ? 1 :
			       g_fxs.scene_ao_res >= 3.0f ? 4 :
							    2;
		uint32_t hw = (g_ao.vp[2] + div - 1) / div;
		float sq = P[5] != 0.0f ? fabsf(P[0] / P[5]) : 1.0f;
		uint32_t hh = (uint32_t)((float)hw * sq + 0.5f);
		if (hh > g_ao.vp[3])
			hh = g_ao.vp[3];
		if (hw < 8 || hh < 8) {
			ao_skipped("the viewport is too small");
			return;
		}
		int fresh = !g_ao.hist[0] || g_ao.hw != hw || g_ao.hh != hh;
		if (!ao_tex(&g_ao.hz, hw, hh, MTLPixelFormatR32Float) ||
		    !ao_tex(&g_ao.raw, hw, hh, MTLPixelFormatR16Float) ||
		    !ao_tex(&g_ao.hist[0], hw, hh, MTLPixelFormatRGBA16Float) ||
		    !ao_tex(&g_ao.hist[1], hw, hh, MTLPixelFormatRGBA16Float)) {
			ao_skipped("its textures could not be made");
			return;
		}
		ao_runs();
		g_ao.hw = hw, g_ao.hh = hh;
		float vpm[16], iv[16];
		mat_mul(vpm, g_ao.view, g_ao.proj);
		inverse4(g_ao.view, iv);
		AoU u;
		memset(&u, 0, sizeof u);
		u.vp[0] = (float)g_ao.vp[0], u.vp[1] = (float)g_ao.vp[1],
		u.vp[2] = (float)g_ao.vp[2], u.vp[3] = (float)g_ao.vp[3];
		u.hs[0] = (float)hw, u.hs[1] = (float)hh,
		u.hs[2] = 1.0f / (float)hw, u.hs[3] = 1.0f / (float)hh;
		u.pr[0] = P[0], u.pr[1] = P[5], u.pr[2] = P[8], u.pr[3] = P[9];
		u.pz[0] = P[10], u.pz[1] = P[14],
		u.pz[2] = P[11] < 0.0f ? -1.0f : 1.0f, u.pz[3] = 0.99999f;
		int q = g_fxs.scene_ao_q >= 4.5f ? 5 :
			g_fxs.scene_ao_q >= 3.5f ? 4 :
			g_fxs.scene_ao_q >= 2.5f ? 3 :
			g_fxs.scene_ao_q >= 1.5f ? 2 :
						   1;
		if (q >= 3 && !rays)
			q = 2;
		u.prm[0] = g_fxs.scene_ao_radius > 0.05f ?
				   g_fxs.scene_ao_radius :
				   0.05f;
		u.prm[1] = q == 1 ? 4.0f : 6.0f;
		u.prm[2] = q == 1 ? 2.0f :
			   q == 2 ? 3.0f :
			   q == 3 ? 1.0f :
			   q == 4 ? 2.0f :
				    4.0f;
		u.prm[3] = 0.06f * (float)hw;
		cam_cut_note(g_ao.view);
		int same = !fresh && g_ao.made + 1 >= g_serial &&
			   !memcmp(g_ao.made_view, g_ao.vp, sizeof g_ao.vp) &&
			   !cam_cut();
		u.tp[0] = 0.08f, u.tp[1] = same ? 1.0f : 0.0f,
		u.tp[2] = (float)(g_ao.frame++ & 63), u.tp[3] = 16.0f;
		memcpy(u.iv, iv, 64);
		if (g_ao.grounding && !rays)
			ao_water(&u);
		memcpy(u.pvp, g_ao.made_vp, 64);
		MTLComputePassDescriptor *cp =
			[MTLComputePassDescriptor computePassDescriptor];
		gi_ts_mark(cp, GFX_PASS_SCENE_AO);
		id<MTLComputeCommandEncoder> e =
			[cmd() computeCommandEncoderWithDescriptor:cp];
		MTLSize grid = MTLSizeMake(hw, hh, 1),
			tg = MTLSizeMake(8, 8, 1);
		[e setBytes:&u length:sizeof u atIndex:0];
		[e setComputePipelineState:g_ao.prep];
		[e setTexture:g_ao.depth atIndex:0];
		[e setTexture:g_ao.hz atIndex:1];
		[e dispatchThreads:grid threadsPerThreadgroup:tg];
		/*
		 * While timed, each step gets its own pass, since passes are
		 * timed by encoder start and end.
		 */
		int split = gfx_pass_timing_on();
		if (split) {
			[e endEncoding];
			cp = [MTLComputePassDescriptor computePassDescriptor];
			gi_ts_mark(cp, GFX_PASS_SCENE_AO_TRACE);
			e = [cmd() computeCommandEncoderWithDescriptor:cp];
			[e setBytes:&u length:sizeof u atIndex:0];
		} else
			[e memoryBarrierWithScope:MTLBarrierScopeTextures];
		[e setTexture:g_ao.hz atIndex:0];
		[e setTexture:g_ao.raw atIndex:1];
		if (q >= 3) {
			[e setComputePipelineState:g_ao.rays];
			[e setAccelerationStructure:g_gi.as atBufferIndex:1];
			[e setBuffer:g_gi.attr offset:0 atIndex:2];
		} else
			[e setComputePipelineState:g_ao.gtao];
		[e dispatchThreads:grid threadsPerThreadgroup:tg];
		if (split) {
			[e endEncoding];
			cp = [MTLComputePassDescriptor computePassDescriptor];
			gi_ts_mark(cp, GFX_PASS_SCENE_AO);
			e = [cmd() computeCommandEncoderWithDescriptor:cp];
			[e setBytes:&u length:sizeof u atIndex:0];
			[e setTexture:g_ao.hz atIndex:0];
		} else
			[e memoryBarrierWithScope:MTLBarrierScopeTextures];
		int nx = g_ao.cur ^ 1;
		[e setComputePipelineState:g_ao.resolve];
		[e setTexture:g_ao.raw atIndex:1];
		[e setTexture:g_ao.hist[g_ao.cur] atIndex:2];
		[e setTexture:g_ao.hist[nx] atIndex:3];
		[e dispatchThreads:grid threadsPerThreadgroup:tg];
		[e endEncoding];
		g_ao.cur = nx;
		if (rays)
			leaf_make(u, !same && !fresh);
		memcpy(g_ao.made_vp, vpm, 64);
		memcpy(g_ao.made_view, g_ao.vp, sizeof g_ao.vp);
		g_ao.made = g_serial;
		if (gfx_tracing)
			gfx_trace.scene.ao_ran = 1.0f;
		/* next frame's shading reads this */
		AoShadeU *s = &g_ao.su;
		memcpy(s->pvp, vpm, 64);
		s->vp[0] = (float)g_ao.vp[2], s->vp[1] = (float)g_ao.vp[3];
		s->vp[2] = s->vp[3] = 1.0f; /* the texture fills the viewport */
		static uint32_t told;
		if (++told % 3000 == 1)
			fprintf(stderr,
				"[recomp] gfx: scene occlusion: %s, %ux%u of a %ux%u viewport (projection %.3f %.3f), reach %.2f\n",
				q >= 5 ? "rays ultra" :
				q >= 3 ? (q == 4 ? "rays high" : "rays low") :
					 (q == 2 ? "GTAO high" : "GTAO low"),
				hw, hh, g_ao.vp[2], g_ao.vp[3], (double)P[0],
				(double)P[5], (double)u.prm[0]);
	}
}

/*
 * Binds AO for a batch's draws: AU at buffer 10, the result at texture 6, both
 * stages. 0 when off.
 */
static int ao_bind(id<MTLRenderCommandEncoder> e)
{
	g_ao.on = 0;
	if (g_fxs.scene_ao <= 0.0f || !g_ao.made || g_ao.made + 2 < g_serial ||
	    !g_ao.hist[g_ao.cur] || !g_rt || g_rt->tex != g_ao.rt ||
	    g_rt_face || g_rt_level)
		return 0;
	AoShadeU *s = &g_ao.su;
	s->k[0] = g_fxs.scene_ao,
	s->k[1] = g_fxs.scene_ao * g_fxs.scene_ao_chars,
	s->k[2] = g_fxs.scene_ao_debug, s->k[3] = 0.08f;
	[e setVertexBytes:s length:sizeof *s atIndex:10];
	[e setFragmentBytes:s length:sizeof *s atIndex:10];
	[e setFragmentTexture:g_ao.hist[g_ao.cur] atIndex:6];
	g_ao.on = 1;
	return 1;
}

/* 4x4 inverse by cofactors. A singular m gives the identity. */
static void inverse4(const float *m, float *out)
{
	float inv[16];
	inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] -
		 m[9] * m[6] * m[15] + m[9] * m[7] * m[14] +
		 m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
	inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] +
		 m[8] * m[6] * m[15] - m[8] * m[7] * m[14] -
		 m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
	inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] -
		 m[8] * m[5] * m[15] + m[8] * m[7] * m[13] +
		 m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
	inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] +
		  m[8] * m[5] * m[14] - m[8] * m[6] * m[13] -
		  m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
	inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] +
		 m[9] * m[2] * m[15] - m[9] * m[3] * m[14] -
		 m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
	inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] -
		 m[8] * m[2] * m[15] + m[8] * m[3] * m[14] +
		 m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
	inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] +
		 m[8] * m[1] * m[15] - m[8] * m[3] * m[13] -
		 m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
	inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] -
		  m[8] * m[1] * m[14] + m[8] * m[2] * m[13] +
		  m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
	inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] -
		 m[5] * m[2] * m[15] + m[5] * m[3] * m[14] +
		 m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
	inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] +
		 m[4] * m[2] * m[15] - m[4] * m[3] * m[14] -
		 m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
	inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] -
		  m[4] * m[1] * m[15] + m[4] * m[3] * m[13] +
		  m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
	inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] +
		  m[4] * m[1] * m[14] - m[4] * m[2] * m[13] -
		  m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
	inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] +
		 m[5] * m[2] * m[11] - m[5] * m[3] * m[10] -
		 m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
	inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] -
		 m[4] * m[2] * m[11] + m[4] * m[3] * m[10] +
		 m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
	inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] +
		  m[4] * m[1] * m[11] - m[4] * m[3] * m[9] -
		  m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
	inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] -
		  m[4] * m[1] * m[10] + m[4] * m[2] * m[9] +
		  m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
	float det =
		m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
	if (fabsf(det) < 1e-20f) {
		memset(out, 0, 64);
		out[0] = out[5] = out[10] = out[15] = 1.0f;
		return;
	}
	for (int i = 0; i < 16; ++i)
		out[i] = inv[i] / det;
}
