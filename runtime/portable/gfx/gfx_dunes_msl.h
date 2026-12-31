/* Surface detail for the Valkurm Dunes world passes. */
#pragma once

/* Match the Metal function constant to one bit in the pipeline key. */
#define DUNE_PLANT 1
#define DUNE_FITTINGS 2
#define DUNE_LEDGE 4
#define DUNE_BRIDGE 8
#define DUNE_BEAM 16
#define DUNE_OUTPOST 32
#define DUNE_WRECK 64
#define DUNE_GATE 128
#define DUNE_CLIFF 256
#define DUNE_SAND 512
#define DUNE_FOOT 1024

/* Style of the exposed sand under a low cloud deck. */
#define DUNE_CLOUDY (1u << 30)

#define DUNE_TEXT(value) #value
#define DUNE_ID(name) "  " #name " = " DUNE_TEXT(name) ",\n"

/* The cove west of the ridge has its own sea level. */
#define DUNE_SEA_MSL                             \
	"static float dune_sea(float x) {\n"     \
	"  return x < -700. ? -4.044 : 3.956;\n" \
	"}\n"

/* World coordinates keep sand ridges continuous across UV seams. */
#define DUNE_SAND_MSL                                                          \
	"static void dune_sand(thread Surface& r, float3 pos, float up,\n"     \
	"                      float sun) {\n"                                 \
	"  float2 p = pos.xz;\n"                                               \
	"  float2 wind = float2(.8, .6);\n"                                    \
	"  float2 q = float2(dot(p,wind), dot(p,float2(-wind.y,wind.x)));\n"   \
	"  float px = max(length(dfdx(p)), length(dfdy(p)));\n"                \
	"  float bank = mud(q * float2(.22, .16));\n"                          \
	"  float drift = mud(q * float2(.65, .9) + 1.4 * bank);\n"             \
	"  float scour = mud(q * 2.15 + drift);\n"                             \
	"  float bed = mud(q * float2(4.3, 3.8) + scour);\n"                   \
	"  float grit = mud(p * 12. + bed) - .5;\n"                            \
	"  float fine = 1. - smoothstep(.035, .105, px);\n"                    \
	"  float a = q.x * 19. + 17. * bank + 8. * drift + 2.45 * scour;\n"    \
	"  float b = dot(q, float2(19., 6.)) - bank * 14.;\n"                  \
	"  b += 3. * scour + 4.7 * drift;\n"                                   \
	"  float2 phase = float2(a, b);\n"                                     \
	"  float2 fade = 1. - smoothstep(.42, 2.4, fwidth(phase));\n"          \
	"  float amount = smoothstep(.21, .79, drift + .38 * (scour - .5));\n" \
	"  float seam = smoothstep(.15, .72, bank + .53 * (bed - .5));\n"      \
	"  float2 wave = float2(.87 * amount, .63 * (1. - amount) * seam);\n"  \
	"  wave *= fade;\n"                                                    \
	"  wave *= 1. - smoothstep(-.55, .1, pos.y - dune_sea(pos.x));\n"      \
	"  float2 lee = sin(phase);\n"                                         \
	"  float2 slope = cos(phase) * (1. - .48 * lee);\n"                    \
	"  float crest = dot(wave, lee + .24 * (.5 - lee * lee));\n"           \
	"  float plume = .38 * bank + .36 * drift + .26 * scour;\n"            \
	"  float salt = smoothstep(.16, .77, plume + .1 * (bed - .5));\n"      \
	"  float3 ochre = mix(float3(.82,.68,.52),float3(1,.985,.94),salt);\n" \
	"  float tint = smoothstep(.43, 1., sun);\n"                           \
	"  float grain = .225 * grit * fine + .15 * (bed - .5);\n"             \
	"  float uneven = .16 * (scour - .5) + .19 * (bank - .5);\n"           \
	"  float relief = 1. + uneven + (.16 + .18 * tint) * crest + grain;\n" \
	"  float sand = smoothstep(.48, .88, up);\n"                           \
	"  float3 clay = ochre * (.89 - .35 * tint) * relief;\n"               \
	"  float2 cell = 2.1 * q + .13 * scour;\n"                             \
	"  float2 seed = pbr_hash(floor(cell));\n"                             \
	"  float2 offset = fract(cell) - .29 - .42 * seed;\n"                  \
	"  float2 dir = float2(cos(19. * seed.y), sin(19. * seed.y));\n"       \
	"  float2 side = float2(-dir.y, dir.x);\n"                             \
	"  float2 stone = float2(dot(offset, dir), dot(offset, side));\n"      \
	"  float size = .074 + .091 * seed.x * seed.x;\n"                      \
	"  float rad = length(stone * float2(.84, 1.38));\n"                   \
	"  float blur = clamp(px * 1.8, .047, .084);\n"                        \
	"  float spot = smoothstep(.6, .99, .77*seed.y + .72*(bed-drift));\n"  \
	"  spot *= fine * (1. - smoothstep(size - blur, size + blur, rad));\n" \
	"  float face = (offset.x + .5 * offset.y) / size;\n"                  \
	"  float fleck = smoothstep(-.65, .86, face);\n"                       \
	"  clay *= 1. + spot * (.45 * fleck - .41);\n"                         \
	"  r.base *= mix(float3(1), clay, sand);\n"                            \
	"  r.n.xz -= wind * (.11 * dot(slope, wave) * sand);\n"                \
	"  r.n = normalize(r.n);\n"                                            \
	"}\n"

/* World-space grains span the stretched patches on the cliff sheets. */
#define DUNE_RELIEF_MSL                                                      \
	"static float dune_relief(texture2d<float> tex,\n"                   \
	"    float3 p, thread float3& norm,\n"                               \
	"    float wash, float wind, float chip, float rock) {\n"            \
	"  if (tex.get_width() == 1) return 0.;\n"                           \
	"  float3 dx = dfdx(p), dy = dfdy(p);\n"                             \
	"  float span = max(length(dx),length(dy));\n"                       \
	"  float fine = 1.-smoothstep(.009,.043,span);\n"                    \
	"  float close = 1.-smoothstep(.047,.19,span);\n"                    \
	"  float layer = p.y+.19*wash+.083*wind+.035*chip;\n"                \
	"  float3 slab = float3(p.x,layer*3.7,p.z);\n"                       \
	"  float chalk = bark_noise(tex,slab*1.87);\n"                       \
	"  float pebble = bark_noise(tex,p*13.+2.*chalk);\n"                 \
	"  float pore = bark_noise(tex,p*52.+.81*pebble);\n"                 \
	"  float split = 1.-smoothstep(.027,.13,abs(chalk-.51));\n"          \
	"  split *= smoothstep(.37,.68,wind+pebble*.42);\n"                  \
	"  float joint = dot(float3(1.7,.92,1.2),float3(chip,wash,wind));\n" \
	"  float fold = sin(layer*13.8 + joint + 1.2*pebble);\n"             \
	"  float edge = smoothstep(.45,.93,fold)*(.5+.5*wind);\n"            \
	"  float h = .059*chalk + .027*edge - .042*split;\n"                 \
	"  h += .021*pebble + .005*pore*fine;\n"                             \
	"  float3 a1 = cross(dy,norm), a2 = cross(norm,dx);\n"               \
	"  float det = dot(dx,a1);\n"                                        \
	"  float3 slope = dfdx(h)*a1 + dfdy(h)*a2;\n"                        \
	"  slope *= sign(det)/max(.0000001,abs(det));\n"                     \
	"  slope /= 1.+length(slope);\n"                                     \
	"  norm = normalize(norm - slope*(.88*rock*close));\n"               \
	"  float form = .39*(chalk-.5)+.21*edge-.28*split;\n"                \
	"  form += .32*(pebble-.5) + fine*.56*(pore-.5);\n"                  \
	"  return close*form;\n"                                             \
	"}\n"

/* The cliff sheets blend rock, turf and sand. Keep their cutouts. */
#define DUNE_CLIFF_MSL                                                      \
	"static float3 dune_chalk(texture2d<float> tex, float3 c,\n"        \
	"    thread float3& n, float3 p, float2 uv,\n"                      \
	"    texture2d<float> t, sampler s) {\n"                            \
	"  float2 size = float2(t.get_width(), t.get_height());\n"          \
	"  float px = length(fwidth(uv)*size);\n"                           \
	"  float fade = 1.-smoothstep(.9,4.,px);\n"                         \
	"  float2 x = .33*dfdx(uv), y = .33*dfdy(uv);\n"                    \
	"  float3 a = t.sample(s, uv-y-x).rgb + t.sample(s, uv-y+x).rgb;\n" \
	"  float3 b = t.sample(s, uv+y-x).rgb + t.sample(s, uv+y+x).rgb;\n" \
	"  c = mix(c, .25*(a+b), .82);\n"                                   \
	"  float green = smoothstep(.015,.11,c.g-max(c.b,c.r));\n"          \
	"  float rock = (1.-green)*(1.-smoothstep(.76,.91,c.g));\n"         \
	"  float2 q = p.xz+float2(.15,.09)*p.y;\n"                          \
	"  float wash = mud(q*.29);\n"                                      \
	"  float wind = mud(q*.8+p.y*.42);\n"                               \
	"  float chip = mud(q*2.3+p.y*4.7+wind);\n"                         \
	"  float seam = mud(q*.45+.35*wind+.095*chip);\n"                   \
	"  float crack = 1.-smoothstep(.012,.059,abs(seam-.5));\n"          \
	"  float cut = crack*smoothstep(.35,.8,wind+.66-c.g);\n"            \
	"  float2 step = float2(0., 4./size.y);\n"                          \
	"  float hi = t.sample(s, uv-step).g;\n"                            \
	"  float lo = t.sample(s, uv+step).g;\n"                            \
	"  float rim = clamp(1.9*(lo-hi),-.6,.6)*fade;\n"                   \
	"  float3 norm = normalize(n);\n"                                   \
	"  float3 up = float3(0.,-1.,0.)+norm*norm.y;\n"                    \
	"  float wear = dune_relief(tex,p,norm,wash,wind,chip,rock);\n"     \
	"  n = normalize(norm+rock*up*rim);\n"                              \
	"  float l = .72*c.g+.14*(hi+lo)+.17*(wash-.5);\n"                  \
	"  float hue = smoothstep(.38,.78,l);\n"                            \
	"  float3 pale = float3(1.08,1.02,.91);\n"                          \
	"  float3 tint = mix(float3(.61,.59,.59),pale,hue);\n"              \
	"  float grain = .17*(chip-.5)+.16*rim-.34*cut;\n"                  \
	"  tint *= .98+.23*(wind-.5)+fade*grain+wear;\n"                    \
	"  float3 turf = float3(.91,1.05,.83)*(.69+.57*wash+.23*chip);\n"   \
	"  return c*mix(mix(float3(1.),tint,rock),turf,green);\n"           \
	"}\n"

/* The hull uses horizontal boards. The fences use vertical ones. */
#define DUNE_TIMBER_MSL                                                     \
	"static void dune_wood(thread Surface& r, float2 uv, float3 p,\n"   \
	"                      float3 n, int kind) {\n"                     \
	"  bool gate = kind == DUNE_GATE, wreck = kind == DUNE_WRECK;\n"    \
	"  float2 q = wreck ? uv.yx : uv;\n"                                \
	"  q.x *= gate ? 4. : wreck ? 16. : 12.;\n"                         \
	"  q.y *= gate ? 6. : wreck ? 2. : 3.;\n"                           \
	"  float2 du = float2(dfdx(q.x), dfdy(q.x));\n"                     \
	"  float px = abs(du.x) + abs(du.y);\n"                             \
	"  float fade = 1. - smoothstep(.22, .7, px);\n"                    \
	"  if (gate) fade *= smoothstep(.49, .52, uv.y);\n"                 \
	"  float knot = mud(q * float2(3., 1.5)) - .5;\n"                   \
	"  float warp = .11 * knot + .02 * sin(7. * q.y);\n"                \
	"  float fiber = mud(q * float2(8., 2.) + warp * 9.) - .5;\n"       \
	"  float grain = .37 * fiber * (1. - smoothstep(.017, .05, px));\n" \
	"  float u = q.x + .034 * knot;\n"                                  \
	"  float d = fract(u + .5) - .5;\n"                                 \
	"  float aa = 1.05 * px + .018;\n"                                  \
	"  float split = 1. - smoothstep(.022 - aa, .022 + aa, abs(d));\n"  \
	"  float bevel = 1. - smoothstep(.092 - aa, .092 + aa, abs(d));\n"  \
	"  float board = mud(float2(u - .5, 3.)) - .5;\n"                   \
	"  float patina = mud(p.xz * 1.12 + p.y * .5) - .5;\n"              \
	"  float tone = .52 * patina + .28 * knot + grain;\n"               \
	"  tone += fade * (1.1 * board + .46 * bevel);\n"                   \
	"  float3 wood = gate ? float3(2.78, 2.23, 1.77) :\n"               \
	"                wreck ? float3(1.3,.92,.71) :\n"                   \
	"      float3(1.27,1.03,.84);\n"                                    \
	"  float salt = smoothstep(.16, .46, r.base.g) * .77;\n"            \
	"  if (wreck) r.base *= 1. - .18 * salt;\n"                         \
	"  r.base *= mix(wood, float3(1.), salt) * exp2(tone);\n"           \
	"  float shadow = split * fade;\n"                                  \
	"  r.base *= 1. - .68 * shadow;\n"                                  \
	"  r.ao *= 1. - .51 * shadow;\n"                                    \
	"  r.boost *= 1. - .72 * shadow;\n"                                 \
	"  float3 x = dfdx(p), y = dfdy(p);\n"                              \
	"  float3 a = cross(y, n);\n"                                       \
	"  float3 t = du.x * a + du.y * cross(n, x);\n"                     \
	"  t *= sign(dot(x, a)) * rsqrt(max(dot(t, t), 1.e-16));\n"         \
	"  float slope = .19 * (fract(u) - .5) * (1. - split);\n"           \
	"  slope -= .35 * bevel * clamp(d / aa, -1., 1.);\n"                \
	"  r.n = normalize(r.n - .44 * (r.n - n) + fade * slope * t);\n"    \
	"}\n"

/* Project the seabed onto the moving surf below the original waves. */
#define DUNE_SHORE_MSL                                                        \
	"static float3 dune_shore(float3 result, float3 pos,\n"               \
	"                         constant PM& m, float day) {\n"             \
	"  bool hidden = pos.x < -700.;\n"                                    \
	"  float sea = dune_sea(pos.x);\n"                                    \
	"  float d = pos.y - sea;\n"                                          \
	"  float2 raw = hidden ? pos.zx : pos.xz;\n"                          \
	"  float2 eye = hidden ? m.camera.zx : m.camera.xz;\n"                \
	"  float h = max(.01, sea - m.camera.y);\n"                           \
	"  float2 p = mix(eye, raw, h / (h + max(0., d)));\n"                 \
	"  float span = max(fwidth(p.x), fwidth(p.y));\n"                     \
	"  float shore = hidden ? 758. : pos.x < 0. ? 118. : 158.;\n"         \
	"  float reach = -p.y - shore;\n"                                     \
	"  if (d < -.45 || reach < -10. || reach > 72.) return result;\n"     \
	"  float t = m.time * (2. * M_PI_F);\n"                               \
	"  float broad = mud(p * float2(.09, .14)) - .5;\n"                   \
	"  float chop = mud(p * float2(.45, .99)) - .5;\n"                    \
	"  float sway = .13*t + .097*p.x + broad;\n"                          \
	"  float2 q = p + float2(.075*cos(sway), .26*sin(sway));\n"           \
	"  float2 vane = float2(.85*q.x-.53*q.y, .53*q.x+.85*q.y);\n"         \
	"  float raft = mud(vane*1.1 + .42*chop) - .5;\n"                     \
	"  float grit = mud(q*3.8 + .85*raft) - .5;\n"                        \
	"  float fine = mud(vane*9.6 + grit) - .5;\n"                         \
	"  float mist = mud(q*22. + fine*1.12) - .5;\n"                       \
	"  float veil = 1. - smoothstep(.014,.072,span);\n"                   \
	"  float grain = grit * (1. - smoothstep(.11,.34,span));\n"           \
	"  grain += .86*fine * (1. - smoothstep(.054,.18,span));\n"           \
	"  grain += .89*mist * veil;\n"                                       \
	"  float tide = 1.8*sin(sway);\n"                                     \
	"  float front = reach + tide + broad*4.1 + chop*1.4 + .8*raft;\n"    \
	"  front += grain*.4;\n"                                              \
	"  float wet = smoothstep(-5.,-.55,front) * smoothstep(-.45,0.,d);\n" \
	"  wet *= 1. - smoothstep(35., 72., reach);\n"                        \
	"  float cover = smoothstep(-.3, .5, front);\n"                       \
	"  float crest = -p.y * .83 + broad * 3.8 + chop * 1.7 + .18 * t;\n"  \
	"  float rib = -p.y * 3.66 + .33 * p.x + 4.2 * chop + .32 * t;\n"     \
	"  float ripple = sin(rib) * (1. - smoothstep(.32, .84, span));\n"    \
	"  float deep = smoothstep(.01, 3.4, d);\n"                           \
	"  float3 source = mix(result, float3(day * day), .47);\n"            \
	"  float3 body =\n"                                                   \
	"      mix(float3(.09,.43,.43),float3(.004,.17,.29),deep);\n"         \
	"  float lift = 1. + .21*cos(crest) + ripple*.16 + chop*.34;\n"       \
	"  lift += .36*grain + .24*raft;\n"                                   \
	"  float froth = smoothstep(.21, 1.2, sin(crest) + "                  \
	"raft*.58 + grain);\n"                                                \
	"  froth *= smoothstep(-.29,.66,chop + grain + ripple*.18);\n"        \
	"  froth *= 1. - smoothstep(.26, 1., span);\n"                        \
	"  float edge = 1. - smoothstep(.04, 1., abs(front - .19));\n"        \
	"  edge *= smoothstep(-.3,.48,.2 + grain + raft + .55*chop);\n"       \
	"  edge *= 1. - .72*smoothstep(.11,.39,span);\n"                      \
	"  float lace = smoothstep(-.21,.39,grain + .18*sin(crest));\n"       \
	"  float3 flat = result * float3(.40, .39, .38);\n"                   \
	"  float3 color = mix(flat, source * body * lift, cover);\n"          \
	"  float3 foam = mix(source, max(source, float3(day * day)), .52);\n" \
	"  float mass = max(.86*edge, froth*cover*.84);\n"                    \
	"  color = mix(color, foam*1.68, mass*(.34 + .63*lace));\n"           \
	"  return mix(result, color, wet);\n"                                 \
	"}\n"

#define DUNE_MATERIALS_MSL                                                    \
	"enum {\n" DUNE_ID(DUNE_PLANT) DUNE_ID(DUNE_FITTINGS)                 \
		DUNE_ID(DUNE_LEDGE) DUNE_ID(DUNE_BRIDGE) DUNE_ID(DUNE_BEAM)   \
			DUNE_ID(DUNE_OUTPOST) DUNE_ID(DUNE_WRECK)             \
				DUNE_ID(DUNE_GATE) DUNE_ID(DUNE_CLIFF)        \
					DUNE_ID(DUNE_SAND) DUNE_ID(DUNE_FOOT) \
						DUNE_ID(DUNE_CLOUDY) "};\n"
