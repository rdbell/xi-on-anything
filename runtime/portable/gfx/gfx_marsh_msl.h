/*
 * The water and grass share a map with two texels per world unit.
 * The mask estimates how deep the flat bed would be at each point.
 * Each clump casts one soft shadow along the bank. Its four blades
 * bend in different directions. Each blade has three pairs of vertices
 * and a tip. The two edge distances soften its outline at pixel scale.
 */
#pragma once

#define MARSH_NOISE_MSL                                                   \
	"static float mud_hash(float2 p) {\n"                             \
	"  float3 q = fract(p.xyx * float3(.1031, .1030, .0973));\n"      \
	"  q += dot(q, q.yzx + 33.33);\n"                                 \
	"  return fract((q.x + q.y) * q.z);\n"                            \
	"}\n"                                                             \
	"static float mud(float2 p) {\n"                                  \
	"  float2 i = floor(p), f = fract(p);\n"                          \
	"  f = f*f*(3.0-2.0*f);\n"                                        \
	"  return mix(mix(mud_hash(i), mud_hash(i+float2(1,0)), f.x),\n"  \
	"             mix(mud_hash(i+float2(0,1)), mud_hash(i+1), f.x), " \
	"f.y);\n"                                                         \
	"}\n"

#define MARSH_MSL                                                             \
	"struct Marsh {\n"                                                    \
	"  float4x4 ivp, vp;\n"                                               \
	"  float4 rect, eye;\n"                                               \
	"  float time, bed, lawn;\n"                                          \
	"  ushort near_side, far_side;\n"                                     \
	"  float4 sun, tint;\n"                                               \
	"};\n" MARSH_NOISE_MSL "static float bank_rise(float4 mask) {\n"      \
	"  return dot(mask.gb, float2(65.28,.255));\n"                        \
	"}\n"                                                                 \
	"struct Tuft {\n"                                                     \
	"  float3 root;\n"                                                    \
	"  float4 h;\n"                                                       \
	"  float2 x, grid;\n"                                                 \
	"  float lod, patch, seed, size, angle, sway;\n"                      \
	"  bool near;\n"                                                      \
	"};\n"                                                                \
	"static bool bank_tuft(uint cell, constant Marsh& u,\n"               \
	"                      texture2d<float> mask, thread Tuft& b) {\n"    \
	"  constexpr sampler s(filter::linear,address::clamp_to_zero);\n"     \
	"  uint inner = uint(u.near_side)*u.near_side;\n"                     \
	"  bool near = cell < inner;\n"                                       \
	"  if (!near) cell -= inner;\n"                                       \
	"  uint count = near ? u.near_side : u.far_side;\n"                   \
	"  float pitch = near ? .135 : .42;\n"                                \
	"#ifdef MID_SIDE\n"                                                   \
	"  bool mid = !near && cell < MID_SIDE*MID_SIDE;\n"                   \
	"  if (!near && !mid) cell -= MID_SIDE*MID_SIDE;\n"                   \
	"  if (mid) count = MID_SIDE;\n"                                      \
	"  pitch = near ? .16 : mid ? .275 : .46;\n"                          \
	"#endif\n"                                                            \
	"  if (u.lawn > 0.) pitch *= .72;\n"                                  \
	"  float2 grid = float2(cell%count,cell/count) - float(count)*.5;\n"  \
	"  grid += floor(u.eye.xz / pitch);\n"                                \
	"  float2 jitter = float2(mud_hash(grid),mud_hash(grid+73.));\n"      \
	"  float2 x = (grid+jitter)*pitch;\n"                                 \
	"  float2 delta = x-u.eye.xz;\n"                                      \
	"  float dist = length(delta);\n"                                     \
	"  float lod;\n"                                                      \
	"#ifdef MID_SIDE\n"                                                   \
	"  /* Fade each layer before its grid edge comes into view. */\n"     \
	"  float end = near ? 11.3 : mid ? 18.9 : 33.;\n"                     \
	"  float start = near ? 6.2 : mid ? 11.5 : 18.;\n"                    \
	"  start += (end-start)*.42*mud_hash(grid-11.);\n"                    \
	"  float fade = smoothstep(start,end,dist);\n"                        \
	"  /* Fading height and width together thins distant tufts. */\n"     \
	"  if (!near) fade *= fade;\n"                                        \
	"  lod = (1.-fade)*smoothstep(.28,.7,dist);\n"                        \
	"#else\n"                                                             \
	"  if (u.lawn > 0.) {\n"                                              \
	"    lod = near ? 1.-smoothstep(4.3,6.1,dist)\n"                      \
	"      : smoothstep(3.8,5.6,dist)*(1.-smoothstep(9.,14.,dist));\n"    \
	"  } else {\n"                                                        \
	"    lod = near ? 1.-smoothstep(9.,12.8,dist)\n"                      \
	"      : smoothstep(7.,11.,dist)*(1.-smoothstep(22.,33.,dist));\n"    \
	"  }\n"                                                               \
	"#endif\n"                                                            \
	"  if (lod <= 0. || dist < .28) return false;\n"                      \
	"  float2 dims(mask.get_width(),mask.get_height());\n"                \
	"  float4 m = mask.sample(s,.5+2.*x/dims,level(0.));\n"               \
	"  float rise = bank_rise(m);\n"                                      \
	"  if (rise < .13 || m.a < (u.lawn > 0. ? .16:.55)) return false;\n"  \
	"#ifdef MID_SIDE\n"                                                   \
	"  lod *= smoothstep(.55,.62,m.a);\n"                                 \
	"#endif\n"                                                            \
	"  float3 root = float3(delta.x,u.bed-rise-u.eye.y,delta.y);\n"       \
	"  float4 h = u.vp * float4(root,1);\n"                               \
	"  if (h.w <= 0. || any(abs(h.xy)>h.w*1.3+.5)) return false;\n"       \
	"  float patch = mud(x*.82)+.48*(mud(x*3.1)-.5);\n"                   \
	"  float seed = mud_hash(grid-11.);\n"                                \
	"  if (seed > patch*1.06+.43) return false;\n"                        \
	"  b.root = root;\n"                                                  \
	"  b.h = h;\n"                                                        \
	"  b.grid = grid;\n"                                                  \
	"  b.x = x;\n"                                                        \
	"  b.lod = lod;\n"                                                    \
	"  b.patch = patch;\n"                                                \
	"  b.seed = seed;\n"                                                  \
	"  b.near = near;\n"                                                  \
	"  b.size = (.155+.251*patch)*lod*smoothstep(.1,.32,rise)*m.a;\n"     \
	"#ifdef MID_SIDE\n"                                                   \
	"  b.size *= 1.+.15*smoothstep(6.,20.,dist);\n"                       \
	"  b.size *= 1.+.12*smoothstep(12.,24.,dist);\n"                      \
	"  /* All three layers use the small contact shadow. */\n"            \
	"  b.near = true;\n"                                                  \
	"#else\n"                                                             \
	"  b.size *= near ? 1. : 1.3;\n"                                      \
	"#endif\n"                                                            \
	"  if (u.lawn > 0.) {\n"                                              \
	"    float edge = smoothstep(.16,.72,m.a);\n"                         \
	"    b.lod *= edge;\n"                                                \
	"    b.size *= .51*edge;\n"                                           \
	"  }\n"                                                               \
	"  b.angle = jitter.x*6.28;\n"                                        \
	"  b.sway = sin(dot(x,float2(1.38,.72))+u.time*1.65);\n"              \
	"  return true;\n"                                                    \
	"}\n"                                                                 \
	"static float3 leaf_light(constant Marsh& u, float3 eye,\n"           \
	"                         float3 n, float t) {\n"                     \
	"  float3 l = u.sun.xyz;\n"                                           \
	"  float nl = dot(n,l)*clamp(dot(n,eye)*6.,-1.,1.);\n"                \
	"  float forward = saturate(dot(-eye,l));\n"                          \
	"  float through = saturate(.28-.72*nl)*(.3+forward*forward);\n"      \
	"  float diffuse = .72+.51*saturate(nl);\n"                           \
	"  float3 lit = u.tint.rgb*(diffuse+through*t*float3(.72,.8,.36));\n" \
	"  return mix(float3(1.),lit,u.sun.w);\n"                             \
	"}\n"                                                                 \
	"struct Blade {\n"                                                    \
	"  float4 pos [[position]];\n"                                        \
	"  float3 rgb;\n"                                                     \
	"  float2 edge;\n"                                                    \
	"};\n"                                                                \
	"vertex Blade bank_vs(uint id [[vertex_id]], uint inst "              \
	"[[instance_id]],\n"                                                  \
	"                     constant Marsh& u [[buffer(0)]],\n"             \
	"                     texture2d<float> mask [[texture(0)]],\n"        \
	"                     texture2d<float> src [[texture(1)]]) {\n"       \
	"  Tuft b;\n"                                                         \
	"  if (!bank_tuft(inst/4,u,mask,b))\n"                                \
	"    return {float4(0,0,-1,1),0.,0.};\n"                              \
	"  float3 root = b.root;\n"                                           \
	"  float4 h = b.h;\n"                                                 \
	"  float blade = float(inst%4u);\n"                                   \
	"  float r = mud_hash(b.grid+blade*11.+5.);\n"                        \
	"  float a = b.angle + 2.4*blade + r;\n"                              \
	"  float curl = mud_hash(b.grid+blade*19.-33.);\n"                    \
	"  float size = b.size*(.75+.79*r);\n"                                \
	"  float t = float(id/2)/3.;\n"                                       \
	"  float2 right = normalize(float2(root.z,-root.x));\n"               \
	"  float side = id%2 ? 1. : -1.;\n"                                   \
	"#ifdef MID_SIDE\n"                                                   \
	"  float far = smoothstep(6.,20.,length(root.xz));\n"                 \
	"  float width = mix(.0105,.019,far)*(.82+.6*curl);\n"                \
	"#else\n"                                                             \
	"  float width = (b.near ? .0105 : .025)*(.82+.6*curl);\n"            \
	"#endif\n"                                                            \
	"  if (u.lawn > 0.) width *= b.near ? .59 : .35;\n"                   \
	"  float2 lean = float2(cos(a),sin(a));\n"                            \
	"  float2 drift = lean*(.09+(.16+.65*curl)*t*t);\n"                   \
	"  drift += t*t*b.sway*float2(.12,.06);\n"                            \
	"  float3 p = root;\n"                                                \
	"  p.xz += size*drift + right*width*side*(1.-t*t)*b.lod;\n"           \
	"  p.y += (u.lawn > 0. ? .028 : .068)*(1.-t);\n"                      \
	"  p.y -= size*t*(1.-.43*curl*t*t);\n"                                \
	"  float2 ndc = h.xy/h.w;\n"                                          \
	"  float2 at = u.rect.xy + (.5+ndc*float2(.5,-.5))*u.rect.zw;\n"      \
	"  constexpr sampler s(coord::pixel,filter::linear);\n"               \
	"  float2 lo = u.rect.xy+.5, hi = u.rect.xy+u.rect.zw-.5;\n"          \
	"  /* A single soil texel makes the whole clump flicker. */\n"        \
	"  float spread = clamp(.008*u.rect.w/h.w,.65,4.);\n"                 \
	"  float3 soil = 0.;\n"                                               \
	"  for (int j=0; j<4; ++j) {\n"                                       \
	"    float2 q = float2(j&1 ? 1. : -1.,j&2 ? 1.6 : .2);\n"             \
	"    float2 uv = clamp(at+q*spread,lo,hi);\n"                         \
	"    soil += .25*src.sample(s,uv,level(0.)).rgb;\n"                   \
	"  }\n"                                                               \
	"  float l = dot(soil,float3(.3,.6,.1));\n"                           \
	"  float wheat = saturate(.44+.48*(r-.5)+b.seed-b.patch);\n"          \
	"  float3 color = mix(float3(.73,.96,.46),float3(1.13,1.,.64),\n"     \
	"                     wheat);\n"                                      \
	"  float3 hue = clamp(soil/max(.05,l),.62,1.36);\n"                   \
	"  color *= mix(float3(1.),hue,.19);\n"                               \
	"  Blade out;\n"                                                      \
	"  out.pos = u.vp * float4(p,1);\n"                                   \
	"  float3 n = normalize(float3(-lean.x,-1.4*t,-lean.y));\n"           \
	"  float shade = mix(.4-.12*saturate(b.patch),1.55,t);\n"             \
	"  out.rgb = color * min(l*1.21+.009,.45)*shade*(.80+.41*r);\n"       \
	"  out.rgb *= leaf_light(u,normalize(-root),n,t);\n"                  \
	"  if (u.lawn > 0.) out.rgb = mix(soil,out.rgb,.58+.26*t);\n"         \
	"  out.edge = (1.-t*t)*float2(1.-side,1.+side);\n"                    \
	"  return out;\n"                                                     \
	"}\n"                                                                 \
	"fragment float4 bank_fs(Blade i [[stage_in]]) {\n"                   \
	"  float2 px = i.edge/max(fwidth(i.edge),float2(.001));\n"            \
	"  float coverage = saturate(.14+min(px.x,px.y));\n"                  \
	"  float fold = .93+.19*smoothstep(-.18,.18,i.edge.x-i.edge.y);\n"    \
	"  return float4(i.rgb*fold,coverage);\n"                             \
	"}\n"                                                                 \
	"struct BankShadow {\n"                                               \
	"  float4 pos [[position]];\n"                                        \
	"  float2 local;\n"                                                   \
	"  float2 shade [[flat]];\n"                                          \
	"};\n"                                                                \
	"vertex BankShadow bank_shadow_vs(uint id [[vertex_id]],\n"           \
	"                                 uint cell [[instance_id]],\n"       \
	"                                 constant Marsh& u [[buffer(0)]],\n" \
	"                                 texture2d<float> mask "             \
	"[[texture(0)]]) {\n"                                                 \
	"  Tuft b;\n"                                                         \
	"  if (!bank_tuft(cell,u,mask,b)) return {float4(0,0,-1,1),0.,0.};\n" \
	"  float2 cast = -u.sun.xz/max(.38,-u.sun.y);\n"                      \
	"  cast += b.sway*float2(.12,.06);\n"                                 \
	"  float len = length(cast);\n"                                       \
	"  float2 axis = len > .001 ? cast/len : float2(1,0);\n"              \
	"  float radius = (b.near ? .067 : .12)+.14*b.size;\n"                \
	"  if (u.lawn > 0.) radius *= .55;\n"                                 \
	"  float reach = .78*b.size*len/radius;\n"                            \
	"  float2 q = float2(id&1 ? 1. : -1., id&2 ? reach+1. : -1.);\n"      \
	"  float2 dx = radius*(q.y*axis+q.x*float2(-axis.y,axis.x));\n"       \
	"  constexpr sampler s(filter::linear,address::clamp_to_zero);\n"     \
	"  float2 dims(mask.get_width(),mask.get_height());\n"                \
	"  float4 m = mask.sample(s,.5+2.*(b.x+dx)/dims,level(0.));\n"        \
	"  float3 p = b.root;\n"                                              \
	"  p.xz += dx;\n"                                                     \
	"  float y = u.bed-bank_rise(m)-u.eye.y;\n"                           \
	"  p.y += clamp(y-p.y,-length(dx),length(dx))*m.a;\n"                 \
	"  float opacity = b.lod*(.65+.35*saturate(b.patch));\n"              \
	"  return {u.vp*float4(p,1),q,float2(reach,opacity)};\n"              \
	"}\n"                                                                 \
	"fragment float4 bank_shadow_fs(BankShadow i [[stage_in]],\n"         \
	"                                constant Marsh& u [[buffer(0)]],\n"  \
	"                                depth2d<float> depth "               \
	"[[texture(0)]]) {\n"                                                 \
	"  float d = depth.read(uint2(i.pos.xy));\n"                          \
	"  if (d <= 0. || d >= .99999) discard_fragment();\n"                 \
	"  float2 uv = (i.pos.xy-u.rect.xy)/u.rect.zw;\n"                     \
	"  float4 w = u.ivp*float4(uv*float2(2,-2)+float2(-1,1),d,1);\n"      \
	"  float gap = abs(1./max(w.w,.00001)-1./i.pos.w);\n"                 \
	"  float fade = 1.-smoothstep(.07,.23,gap);\n"                        \
	"  float2 q = i.local;\n"                                             \
	"  float contact = saturate(1.-dot(q,q));\n"                          \
	"  float t = saturate(q.y/max(.001,i.shade.x));\n"                    \
	"  q.y -= t*i.shade.x;\n"                                             \
	"  float cast = saturate(1.-dot(q,q)/(.35+.65*t));\n"                 \
	"  float shade = .35*contact*contact+.24*u.sun.w*cast*(1.-.62*t);\n"  \
	"  return float4(0,0,0,shade*fade*i.shade.y);\n"                      \
	"}\n"                                                                 \
	"static float3 marsh_reflection(constant Marsh& u, float3 p, "        \
	"float3 r,\n"                                                         \
	"                               depth2d<float> depth, "               \
	"texture2d<float> src,\n"                                             \
	"                               float3 ambient) {\n"                  \
	"  constexpr sampler s(coord::pixel, filter::linear, "                \
	"address::clamp_to_edge);\n"                                          \
	"  float4 base = u.vp * float4(p, 1), step = u.vp * float4(r, 0);\n"  \
	"  float2 dims = u.rect.zw * float2(.5,-.5);\n"                       \
	"  float2 center = u.rect.xy + .5 * u.rect.zw;\n"                     \
	"  float2 sky = center + dims * step.xy / max(step.w, .001);\n"       \
	"  float2 lo = u.rect.xy + 1., hi = u.rect.xy + u.rect.zw - 1.;\n"    \
	"  float2 target = clamp(sky, lo, hi);\n"                             \
	"  float3 light = 0.;\n"                                              \
	"  float count = 0.;\n"                                               \
	"  for (int i = 0; i < 5; ++i) {\n"                                   \
	"    float2 tap = u.rect.xy + u.rect.zw*float2(.1+.2*i,.12);\n"       \
	"    if (depth.read(uint2(tap)) >= .99999) {\n"                       \
	"      light += src.sample(s, tap).rgb;\n"                            \
	"      count += 1.;\n"                                                \
	"    }\n"                                                             \
	"  }\n"                                                               \
	"  if (count > 0.) ambient = light/count;\n"                          \
	"  if (step.w > 0. && depth.read(uint2(target)) >= .99999) {\n"       \
	"    float fade = smoothstep(0., .12*u.rect.w, "                      \
	"distance(sky,target));\n"                                            \
	"    ambient = mix(src.sample(s, target).rgb, ambient, "              \
	".08+.92*fade);\n"                                                    \
	"  }\n"                                                               \
	"  float t = .06;\n"                                                  \
	"  for (int i = 0; i < 14; ++i) {\n"                                  \
	"    float4 h = base + step*t;\n"                                     \
	"    float2 uv = center + dims * h.xy/h.w;\n"                         \
	"    float2 edge = .5*u.rect.zw - abs(uv-center);\n"                  \
	"    if (h.w <= 0. || any(edge < 1.)) break;\n"                       \
	"    float d = depth.read(uint2(uv));\n"                              \
	"    if (d < h.z/h.w) {\n"                                            \
	"      float4 hit = u.ivp * float4(h.xy/h.w, d, 1);\n"                \
	"      float gap = h.w - 1./hit.w;\n"                                 \
	"      float above = u.eye.w - u.eye.y - hit.y/hit.w;\n"              \
	"      if (gap < .08+.35*t && above > .01) {\n"                       \
	"        float blend = smoothstep(0., 9., min(edge.x,edge.y));\n"     \
	"        blend *= 1.-.23*smoothstep(4.,18.,t);\n"                     \
	"        return mix(ambient, src.sample(s, uv).rgb, blend);\n"        \
	"      }\n"                                                           \
	"    }\n"                                                             \
	"    t = t*1.48 + .04;\n"                                             \
	"  }\n"                                                               \
	"  return ambient;\n"                                                 \
	"}\n"                                                                 \
	"fragment float4 marsh_comp(PV in [[stage_in]],\n"                    \
	"                            constant Marsh& u [[buffer(0)]],\n"      \
	"                            depth2d<float> depth [[texture(0)]],\n"  \
	"                            texture2d<float> src [[texture(1)]],\n"  \
	"                            texture2d<float> mask "                  \
	"[[texture(2)]]) {\n"                                                 \
	"  constexpr sampler s(filter::linear, address::clamp_to_zero);\n"    \
	"  uint2 px = uint2(in.pos.xy);\n"                                    \
	"  float d = depth.read(px);\n"                                       \
	"  float2 ndc = in.uv * float2(2,-2) + float2(-1,1);\n"               \
	"  float4 w = u.ivp * float4(ndc, d, 1);\n"                           \
	"  if (d >= .99999 || w.w <= 0.) return src.read(px);\n"              \
	"  float3 ray = w.xyz / w.w;\n"                                       \
	"  float height = u.eye.w - u.eye.y;\n"                               \
	"  float below = ray.y - height;\n"                                   \
	"  if (below < -.18 || ray.y <= 0.) return src.read(px);\n"           \
	"  float3 p = ray * min(1., height / max(ray.y, .001));\n"            \
	"  float2 x = u.eye.xz + p.xz;\n"                                     \
	"  float2 size(mask.get_width(), mask.get_height());\n"               \
	"  float pool = mask.sample(s, .5 + 2.*x/size, level(0.)).r;\n"       \
	"  if (pool < .04) return src.read(px);\n"                            \
	"  float4 bed = src.read(px);\n"                                      \
	"  float dist = length(p);\n"                                         \
	"  float3 v = p/max(dist,.001);\n"                                    \
	"  float detail = 1.-smoothstep(4.,20.,dist);\n"                      \
	"  float patch = mud(x*1.6) - .5;\n"                                  \
	"  float grit = mud(x*13.) - .5;\n"                                   \
	"  float grain = mud(x*53.) - .5;\n"                                  \
	"  float bank = 1.-smoothstep(.53,.85,pool);\n"                       \
	"  float wet = "                                                      \
	"smoothstep(.04,.56,pool)*smoothstep(-.18,.01,below);\n"              \
	"  if (below < 0.) wet *= bank;\n"                                    \
	"  float film = smoothstep(.45,.74,pool+.18*patch+.08*grit*detail)\n" \
	"             * smoothstep(.0,.045,below);\n"                         \
	"  float soil = .83 + .22*patch + detail*(.49*grit+.38*grain);\n"     \
	"  float3 floorRGB = bed.rgb * mix(1.,soil,wet);\n"                   \
	"  if (film <= .001) return float4(floorRGB,bed.a);\n"                \
	"  float t = u.time;\n"                                               \
	"  float2 a = float2(.84,.54), b = float2(-.41,.91);\n"               \
	"  float2 q = float2(dot(a,x),dot(b,x));\n"                           \
	"  float2 slope = a*sin(q.x*8.+1.5*t+patch*2.)\n"                     \
	"               + b*sin(q.y*12.-1.9*t+patch*3.);\n"                   \
	"  slope += detail * (a*sin(q.x*21.+q.y*4.-2.7*t)\n"                  \
	"                   + b*sin(q.y*32.+q.x*8.+3.1*t))*.55;\n"            \
	"  float2 drift = float2(.33*t,-.27*t);\n"                            \
	"  float2 chop = float2(mud(q*6.+drift),mud(q*9.-drift))-.5;\n"       \
	"  slope += 1.55*detail*chop;\n"                                      \
	"  slope *= .011*(1.-.84*smoothstep(7.,26.,dist));\n"                 \
	"  float3 n = normalize(float3(slope.x,-1.,slope.y));\n"              \
	"  float3 r = reflect(v,n);\n"                                        \
	"  float3 ambient = float3(.93,1.,1.04)*min(.5,bed.g*1.7);\n"         \
	"  float3 reflected = marsh_reflection(u,p,r,depth,src,ambient);\n"   \
	"  float facing = saturate(dot(-v,n));\n"                             \
	"  float fresnel = .035 + .965*pow(1.-facing,5.);\n"                  \
	"  float path = (max(0.,below)+.36*smoothstep(.48,1.,pool))\n"        \
	"             / max(.16,v.y);\n"                                      \
	"  float3 trans = exp(-float3(1.15,.72,.83)*path);\n"                 \
	"  float3 scatter = float3(.48,.68,.56)*bed.g;\n"                     \
	"  float3 water = mix(scatter,floorRGB,trans);\n"                     \
	"  water = mix(water,reflected,.14+.73*fresnel);\n"                   \
	"  return float4(mix(floorRGB,water,film),bed.a);\n"                  \
	"}\n"
