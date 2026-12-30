/*
 * Metal ambient occlusion helpers for gfx_ao_metal.inc. The zone and
 * character shaders read the result with AO_MSL.
 */
#pragma once

/*
 * The wider horizon needs support from two samples along the same ray.
 * A step toward the eye is likely a foreground cutout. Fade it quickly.
 * Give a vertical rise half the weight of horizontal distance so the
 * foot of a tall object casts a broader shadow. Exclude overhead leaves.
 */
#define AO_GROUNDING_MSL                                                     \
	"constant bool k_grounding [[function_constant(1)]];\n"              \
	"static float ao_dry(float3 p, float4 box, float2 water) {\n"        \
	"  float2 edge = max(box.xy - p.xz, p.xz - box.zw);\n"               \
	"  float bank = smoothstep(.1, .5, max(edge.x, edge.y));\n"          \
	"  float2 dry = smoothstep(.28, .52, water - p.y);\n"                \
	"  return dry.x * max(bank, dry.y);\n"                               \
	"}\n"                                                                \
	"static float ao_rise(float3 d, float l, float3 up,\n"               \
	"                     float3 n, float radius) {\n"                   \
	"  float y = dot(d, up);\n"                                          \
	"  float h = min(y, dot(d, n) + .10 * l);\n"                         \
	"  float arc = smoothstep(.17, .50, (h - .024) / l);\n"              \
	"  float front = smoothstep(-.27, -.04, d.z);\n"                     \
	"  float span = max(0., l * l - .75 * y * y) / (radius * radius);\n" \
	"  float soft = saturate(1. - span);\n"                              \
	"  float tight = saturate(1. - 14. * span);\n"                       \
	"  return arc * front * (.78 * soft * soft + .22 * tight);\n"        \
	"}\n"                                                                \
	"static float ao_ground(float shade, float ground, float dry,\n"     \
	"                       float z, float height) {\n"                  \
	"  float near = 1. - smoothstep(18., 36., z);\n"                     \
	"  float below = smoothstep(0., .45, -height);\n"                    \
	"  return 1. - .56 * shade * ground * dry * near * below;\n"         \
	"}\n"

/*
 * A blocker must rise above both the ground and the local slope. Give
 * the slope more leeway because half-size depth can tilt the normal on
 * some rows of level ground.
 */
#define AO_CONTACT_MSL                                                \
	"constant bool k_contact [[function_constant(0)]];\n"         \
	"static float ao_contact(float3 d, float l, float3 up,\n"     \
	"                        float3 n, float reach) {\n"          \
	"  float lift = min(dot(d, up), dot(d, n) + .27 * l);\n"      \
	"  float rise = smoothstep(.28, .72, (lift - .015) / l);\n"   \
	"  return rise * (1. - smoothstep(.15 * reach, reach, l));\n" \
	"}\n"

/*
 * AU holds the last occlusion made:
 *   pvp  view-projection it was made with. D3D row-major, so pvp * p in
 *        MSL is D3D's p * VP.
 *   vp   viewport size in pixels (x, y), and the share of the texture
 *        it fills (z, w).
 *   k    zone strength, character strength, debug, depth tolerance.
 *
 * ao_at returns the occlusion at a point, where pc is last frame's pvp * world
 * position. It does a bilinear gather of the half-size texture (x is the
 * occlusion, y the distance it was made at). Each tap is weighted by how close
 * its distance is to the point's. That keeps a character's occlusion off the
 * ground behind it, and gives none to areas new to the view. Returns 1 where
 * nothing matches.
 */
#define AO_MSL                                                                                                                                               \
	"struct AU { float4x4 pvp; float4 vp; float4 k; };\n"                                                                                                \
	"static float ao_at(constant AU& A, texture2d<float> ao, float4 pc) {\n"                                                                             \
	"  if (pc.w <= 1e-4) return 1.0;\n"                                                                                                                  \
	"  float2 uv = float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);\n"                                                                          \
	"  if (any(uv <= 0.0) || any(uv >= 1.0)) return 1.0;\n"                                                                                              \
	"  float2 tc = uv * A.vp.zw;\n"                                                                                                                      \
	"  float2 sz = float2(ao.get_width(), ao.get_height()), t = tc * sz - 0.5, f = fract(t);\n"                                                          \
	"  constexpr sampler ns(coord::normalized, filter::nearest, address::clamp_to_edge);\n"                                                              \
	"  float2 g = (floor(t) + 1.0) / sz;\n"                                                                                                              \
	"  float4 o = ao.gather(ns, g, int2(0), component::x), d = ao.gather(ns, g, int2(0), component::y);\n" /* gather's order: (0,1) (1,1) (1,0) (0,0) */ \
	"  float4 w = float4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));\n"                                                 \
	"  w *= saturate(1.0 - abs(d - pc.w) / (A.k.w * pc.w));\n"                                                                                           \
	"  float ws = w.x + w.y + w.z + w.w;\n"                                                                                                              \
	"  return ws > 1e-3 ? dot(o, w) / ws : 1.0;\n"                                                                                                       \
	"}\n"
