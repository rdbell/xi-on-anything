/* Light the fir sprays and mossy limbs on Jugner's shared tree sheet. */
#pragma once

/*
 * spray_cover() compares leaf cover on both sides of a pixel along a world
 * direction. limb_relief() adds mossy lumps. World space hides UV joints.
 */
#define LIMB_MSL                                                               \
	"static float2 spray_cover(texture2d<float> t, sampler s,\n"           \
	"    float2 uv, float3 pos, float3 n, float3 dir) {\n"                 \
	"  float3 a = dfdx(pos), b = dfdy(pos);\n"                             \
	"  float2 du = dfdx(uv), dv = dfdy(uv);\n"                             \
	"  float3 u = cross(b,n), v = cross(n,a);\n"                           \
	"  float det = dot(a,u);\n"                                            \
	"  float2 way = (du*dot(u,dir)+dv*dot(v,dir))*sign(det);\n"            \
	"  way *= rsqrt(max(dot(way,way),1e-16));\n"                           \
	"  float2 size = float2(t.get_width(),t.get_height());\n"              \
	"  float2 lo = float2(.75,0.)+.5/size, hi = float2(1.,.25)-.5/size;\n" \
	"  float2 f = fract(uv);\n"                                            \
	"  float2 cover = 0.;\n"                                               \
	"  for (int j=1; j<=2; ++j) {\n"                                       \
	"    float2 step = way*(j == 1 ? 2.5 : 6.5)/size;\n"                   \
	"    float2 q0 = clamp(f+step,lo,hi), q1 = clamp(f-step,lo,hi);\n"     \
	"    cover.x += saturate(2.*t.sample(s,q0,level(0)).a);\n"             \
	"    cover.y += saturate(2.*t.sample(s,q1,level(0)).a);\n"             \
	"  }\n"                                                                \
	"  return cover*.5;\n"                                                 \
	"}\n"                                                                  \
	"static float limb_relief(texture2d<float> noise, float3 eye,\n"       \
	"                         float3 pos, thread float3& N) {\n"           \
	"  float3 p = pos*9.;\n"                                               \
	"  float px = max(length(dfdx(p)),length(dfdy(p)));\n"                 \
	"  float fade = 1.-smoothstep(14.,38.,distance(eye,pos));\n"           \
	"  float lump = bark_noise(noise,p*.55+3.);\n"                         \
	"  float tuft = bark_noise(noise,p.yzx*1.7+lump);\n"                   \
	"  float grit = bark_noise(noise,p.zxy*4.9+tuft);\n"                   \
	"  float h = .55*lump;\n"                                              \
	"  h += .34*tuft*(1.-smoothstep(.25,.8,px));\n"                        \
	"  h += .17*grit*(1.-smoothstep(.09,.3,px));\n"                        \
	"  float3 a = dfdx(pos), b = dfdy(pos);\n"                             \
	"  float3 u = cross(b,N), v = cross(N,a);\n"                           \
	"  float det = dot(a,u);\n"                                            \
	"  float3 slope = (u*dfdx(h)+v*dfdy(h))*sign(det)*.085/\n"             \
	"                 max(1.e-9,abs(det));\n"                              \
	"  N = normalize(N-fade*slope*rsqrt(1.+dot(slope,slope)));\n"          \
	"  return fade*(h-.53);\n"                                             \
	"}\n"

/* Most sprays hang with the sun behind them. Pass it through thin edges. */
#define LIMB_LIGHT_MSL                                                      \
	"  if (spray) {\n"                                                  \
	"    constant WI& wi = I[i.inst];\n"                                \
	"    float3 L = k_shadow ? S.dir.xyz : wi.sun_dir.xyz;\n"           \
	"    float3 n = normalize(N);\n"                                    \
	"    float px = max(length(dfdx(i.uv)),length(dfdy(i.uv)))*512.;\n" \
	"    float fine = 1.-smoothstep(.6,2.2,px);\n"                      \
	"    float2 sunny = spray_cover(orig,s,i.uv,i.wpos,n,L);\n"         \
	"    float3 up = float3(0.,-1.,0.);\n"                              \
	"    float2 above = spray_cover(orig,s,i.uv,i.wpos,n,up);\n"        \
	"    float thick = .25*(sunny.x+sunny.y+above.x+above.y);\n"        \
	"    thick = mix(.62,thick,fine);\n"                                \
	"    float2 q = float2((fract(i.uv.x)-.75)*4.,fract(i.uv.y)*4.);\n" \
	"    float along = saturate(length(q-float2(0.,1.))*.75);\n"        \
	"    float nl = dot(n,L), back = saturate(-nl);\n"                  \
	"    float3 V = normalize(M.camera.xyz-i.wpos);\n"                  \
	"    float through = saturate(-dot(V,L));\n"                        \
	"    float pass = mix(1.,.42,thick)*mix(.45,1.,along);\n"           \
	"    float wrap = .30*(1.-abs(nl));\n"                              \
	"    wrap += back*(.55+.55*through*through);\n"                     \
	"    bool second = wi.sun2_dir.w > 0. &&\n"                         \
	"        dot(wi.sun2_dir.xyz,L) > dot(wi.sun_dir.xyz,L);\n"         \
	"    float3 light = second ? wi.sun2_col.rgb : wi.sun_col.rgb;\n"   \
	"    light *= shv*wrap*pass*float3(1.02,.924,.546);\n"              \
	"    float side = 1.+.9*fine*(sunny.y-sunny.x);\n"                  \
	"    if (wi.sun_dir.w > 0. || wi.sun2_dir.w > 0.)\n"                \
	"      c += i.col.rgb*light*side;\n"                                \
	"    float open = .42*along-.06;\n"                                 \
	"    open += fine*(.55*(above.y-above.x)-.30*thick);\n"             \
	"    c = max(c+amb*open,0.);\n"                                     \
	"  }\n"                                                             \
	"  if (limb) {\n"                                                   \
	"    float down = normalize(N).y;\n"                                \
	"    c -= amb*(down > 0. ? .46 : .24)*down;\n"                      \
	"    c *= 1.+lumps*float3(1.35,1.5,1.2);\n"                         \
	"    c = max(c,0.);\n"                                              \
	"  }\n"
