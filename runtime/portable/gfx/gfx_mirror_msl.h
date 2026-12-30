/*
 * A calm mirror for fountains, rivers and pools.
 * gfx_water_metal.inc adds it to the shoreline shader.
 *
 * Each pixel traces one ray and reads the image a few times around the hit.
 * Ripples shrink close to the camera, where they would tear bright edges.
 * The image folds back at the frame edge.
 * The curve is stronger than real water so dark rivers read at play distance.
 */
#pragma once

/*
 * mirror_trace returns the hit distance, or MIRROR_FAR for the sky.
 * A ray that is far behind a tree has passed it, so the trace goes on.
 * A wall that fills the top of the frame goes on above it at its own depth.
 */
#define MIRROR_TRACE_MSL                                                   \
	"constant float MIRROR_FAR = 900.;\n"                              \
	"static float mirror_inv(constant Reflection& u, float depth) {\n" \
	"    float z = (depth - u.settings.z) /\n"                         \
	"              (u.settings.w - u.settings.z);\n"                   \
	"    return (z + u.proj[2].z) / u.proj[3].z;\n"                    \
	"}\n"                                                              \
	"static float2 mirror_uv(constant Reflection& u, float3 p) {\n"    \
	"    float2 focal = float2(u.proj[0].x, u.proj[1].y);\n"           \
	"    return .5 + float2(.5,-.5) * focal * p.xy / -p.z\n"           \
	"         + u.offset.xy;\n"                                        \
	"}\n"                                                              \
	"static float2 mirror_fold(float2 at) {\n"                         \
	"    return clamp(1. - abs(1. - abs(at)), 0., .9999);\n"           \
	"}\n"                                                              \
	"static float mirror_trace(constant Reflection& u,\n"              \
	"                          depth2d<float> dep, float2 uv,\n"       \
	"                          float3 p, float3 q) {\n"                \
	"    float3 end = p + q * MIRROR_FAR;\n"                           \
	"    if (end.z >= -.01) return MIRROR_FAR;\n"                      \
	"    float2 size = float2(dep.get_width(), dep.get_height());\n"   \
	"    float2 delta = mirror_uv(u, end) - mirror_uv(u, p);\n"        \
	"    float2 room = select(uv, 1. - uv, delta > 0.);\n"             \
	"    room.x += 1.;\n"                                              \
	"    float2 far = room / max(abs(delta), 1e-5);\n"                 \
	"    float stop = min(1., min(far.x, far.y));\n"                   \
	"    float w0 = 1. / -p.z, w1 = 1. / -end.z;\n"                    \
	"    float last = 0., inv = 0.;\n"                                 \
	"    bool front = true;\n"                                         \
	"    for (int i = 1; i <= 20; i++) {\n"                            \
	"        float s = float(i) * .05;\n"                              \
	"        float f = stop * s * mix(s, 1., .35);\n"                  \
	"        float2 at = mirror_fold(uv + delta * f);\n"               \
	"        inv = mirror_inv(u, dep.read(uint2(at * size)));\n"       \
	"        bool behind = inv >= mix(w0, w1, f) && inv < w0;\n"       \
	"        if (behind && front) {\n"                                 \
	"            float lo = last, hi = f, seen = inv;\n"               \
	"            for (int j = 0; j < 4; j++) {\n"                      \
	"                float mid = .5 * (lo + hi);\n"                    \
	"                at = mirror_fold(uv + delta * mid);\n"            \
	"                float d = mirror_inv(u,\n"                        \
	"                    dep.read(uint2(at * size)));\n"               \
	"                if (d >= mix(w0, w1, mid) && d < w0)\n"           \
	"                    hi = mid, seen = d;\n"                        \
	"                else lo = mid;\n"                                 \
	"            }\n"                                                  \
	"            float z = 1. / mix(w0, w1, hi);\n"                    \
	"            if (z - 1. / seen < 1. + .1 * z)\n"                   \
	"                return MIRROR_FAR * hi * w1 / mix(w0, w1, hi);\n" \
	"        }\n"                                                      \
	"        front = !behind;\n"                                       \
	"        last = f;\n"                                              \
	"    }\n"                                                          \
	"    float2 at = mirror_fold(uv + delta * stop);\n"                \
	"    if (stop >= 1. || dep.read(uint2(at * size)) >= 1. ||\n"      \
	"        inv >= w0 || end.z >= p.z - .01)\n"                       \
	"        return MIRROR_FAR;\n"                                     \
	"    return min(MIRROR_FAR * (1. / inv + p.z) / (p.z - end.z),\n"  \
	"               MIRROR_FAR * .999);\n"                             \
	"}\n"

/*
 * Waves too small to draw still stretch the image towards the eye. A smaller
 * sideways spread softens upright edges. Squares stand in for linear light.
 * Open sky comes from the sky faces, since XI draws its clouds after the copy.
 * Alpha drops where something in front of the water hides the image.
 */
#define MIRROR_IMAGE_MSL                                                       \
	"static float4 mirror_image(constant Reflection& u,\n"                 \
	"                           texture2d<float> col,\n"                   \
	"                           depth2d<float> dep,\n"                     \
	"                           texture2d_array<float> sky, float2 uv,\n"  \
	"                           float3 p, float3 v, float2 slope,\n"       \
	"                           float span, bool flow) {\n"                \
	"    float2 away = normalize(v.xz + 1e-5);\n"                          \
	"    float2 side = float2(-away.y, away.x);\n"                         \
	"    float calm = smoothstep(3., 22., -p.z);\n"                        \
	"    float lean = dot(slope, side) * mix(.3, 1., calm);\n"             \
	"    slope = away * dot(slope, away) * mix(.6, 1., calm)\n"            \
	"          + side * lean;\n"                                           \
	"    float3 n = normalize(float3(side.x * lean, -1.,\n"                \
	"                                side.y * lean));\n"                   \
	"    if (flow) n = normalize(float3(slope.x, -1., slope.y));\n"        \
	"    float3 q = reflect(-v, n);\n"                                     \
	"    float reach = mirror_trace(u, dep, uv, p,\n"                      \
	"                               (u.view * float4(q, 0.)).xyz);\n"      \
	"    float2 size = float2(dep.get_width(), dep.get_height());\n"       \
	"    float3 sum = 0.;\n"                                               \
	"    float total = 0.;\n"                                              \
	"    float wide = .006 + .02 * smoothstep(.02, .4, span);\n"           \
	"    if (flow) wide *= 1.65;\n"                                        \
	"    const float shift[] = {.3, -.6, 0., .6, -.3};\n"                  \
	"    for (int i = 0; i < 5; i++) {\n"                                  \
	"        float k = float(i - 2) * .9;\n"                               \
	"        float2 bend = slope + wide * (away * k + side * shift[i]);\n" \
	"        n = normalize(float3(bend.x, -1., bend.y));\n"                \
	"        float3 r = reflect(-v, n);\n"                                 \
	"        r.y = min(r.y, flow ? .02 : -.01);\n"                         \
	"        r = normalize(r);\n"                                          \
	"        float w = exp(-.5 * k * k), in = 0.;\n"                       \
	"        float3 seen = 0.;\n"                                          \
	"        float3 hit = p + (u.view * float4(r, 0.)).xyz * reach;\n"     \
	"        if (hit.z < -.01) {\n"                                        \
	"            float2 at = mirror_uv(u, hit);\n"                         \
	"            float2 rim = min(at, 1. - at);\n"                         \
	"            in = smoothstep(0., .04, min(rim.x, rim.y));\n"           \
	"            at = mirror_fold(at);\n"                                  \
	"            float d = dep.read(uint2(at * size));\n"                  \
	"            if (mirror_inv(u, d) >= -1. / p.z) continue;\n"           \
	"            if (flow) w *= .18 + .82 * smoothstep(0., .12,\n"         \
	"                1. + p.z * mirror_inv(u, d));\n"                      \
	"            if (reach < MIRROR_FAR) in = 1.;\n"                       \
	"            if (d >= 1.) in = 0.;\n"                                  \
	"            if (in > 0.)\n"                                           \
	"                seen = col.sample(linear_water, at, level(0)).rgb;\n" \
	"            seen *= seen;\n"                                          \
	"        }\n"                                                          \
	"        if (in < 1.) {\n"                                             \
	"            float3 rgb = sky_water(sky, r);\n"                        \
	"            seen = mix(rgb * rgb, seen, in);\n"                       \
	"        }\n"                                                          \
	"        sum += w * seen;\n"                                           \
	"        total += w;\n"                                                \
	"    }\n"                                                              \
	"    return float4(sum / max(total, 1e-3), saturate(total * .6));\n"   \
	"}\n"

/*
 * The spray has no depth. Look along the surface for light from the impact.
 * Stop at the bank so light cannot cross into a separate stretch of water.
 */
static const char MIRROR_MSL[] = MIRROR_TRACE_MSL MIRROR_IMAGE_MSL
	"static float3 mirror_spray(constant Reflection& u, texture2d<float> col,\n"
	"                           depth2d<float> dep, float3 p, float3 v,\n"
	"                           float2 slope) {\n"
	"    float3 ray = float3(-v.x, 0., -v.z);\n"
	"    float3 delta = (u.view * float4(ray, 0.)).xyz;\n"
	"    float2 size = float2(dep.get_width(), dep.get_height());\n"
	"    float3 glow = 0.;\n"
	"    for (int i = 1; i <= 4; i++) {\n"
	"        float3 pt = p + delta * (float(i) * .18 * -p.z);\n"
	"        if (pt.z >= -.01) break;\n"
	"        float2 at = mirror_uv(u, pt);\n"
	"        if (any(at < 0.) || any(at >= 1.)) break;\n"
	"        float z = dep.read(uint2(at * size));\n"
	"        if (z >= 1. || mirror_inv(u, z) > -1. / pt.z) break;\n"
	"        float3 c = col.sample(linear_water, at, level(0)).rgb;\n"
	"        glow += c * smoothstep(.22, .48, min(c.g, c.b));\n"
	"    }\n"
	"    float glint = smoothstep(-.015, .018, dot(slope, ray.xz));\n"
	"    return glow * glint * .14;\n"
	"}\n"
	"struct Tint { float4 color; float keep, overlay, spray; };\n"
	"fragment float4 mirror_fs(Surface in [[stage_in]],\n"
	"    float4 now [[color(0)]],\n"
	"    constant Reflection& u [[buffer(5)]],\n"
	"    constant Tint& tint [[buffer(6)]],\n"
	"    texture2d<float> col [[texture(8)]],\n"
	"    depth2d<float> dep [[texture(9)]],\n"
	"    texture2d_array<float> sky [[texture(10)]]) {\n"
	"    float2 uv = in.pos.xy / float2(col.get_width(), col.get_height());\n"
	"    float2 ndc = (uv - u.offset.xy) * float2(2,-2) + float2(-1,1);\n"
	"    float2 focal = float2(u.proj[0].x, u.proj[1].y);\n"
	"    float3 p = float3(ndc / focal, -1.) / in.pos.w;\n"
	"    float3 pw = (u.iv * float4(p, 1.)).xyz;\n"
	"    float2 slope = surface_slope(pw.xz, u.settings.x);\n"
	"    float2 wide = fwidth(pw.xz);\n"
	"    float span = max(wide.x, wide.y);\n"
	"    float d = dep.read(uint2(in.pos.xy));\n"
	"    float a = in.alpha * (1. - smoothstep(65., 100., 1. / in.pos.w));\n"
	"    float3 v = normalize(u.iv[3].xyz - pw);\n"
	"    float view = smoothstep(0., .05, -v.y);\n"
	"    if (d < in.pos.z || d >= 1. || a * view <= 0.) return now;\n"
	/* Avoid bending the spray and the channel's painted flow. */
	"    if (tint.overlay > 0.) {\n"
	"        float foam = max(now.r, max(now.g, now.b));\n"
	"        if (foam >= .245) return now;\n"
	"        float4 image = mirror_image(u, col, dep, sky, uv, p, v,\n"
	"                                    slope * 1.35, span, true);\n"
	"        if (tint.spray > 0.)\n"
	"            image.rgb += mirror_spray(u, col, dep, p, v, slope);\n"
	"        float3 n = normalize(float3(slope.x, -1., slope.y));\n"
	"        float f = 1. - saturate(dot(n, v));\n"
	"        float gain = tint.overlay * (.12 + .88 * f * f * f);\n"
	"        gain *= 1. - smoothstep(.145, .245, foam);\n"
	"        gain *= smoothstep(0., .12, a) * view * image.a;\n"
	"        gain *= smoothstep(0., .025, 1. + p.z * mirror_inv(u, d));\n"
	"        float3 contrast = sqrt(image.rgb) - now.rgb;\n"
	"        float3 soft = contrast / (1. + 3. * abs(contrast));\n"
	"        float3 rgb = now.rgb + gain * soft;\n"
	"        return float4(rgb, now.a);\n"
	"    }\n"
	/* Subtract the tint to isolate foam and jets in the blended frame. */
	"    float4 color = float4(tint.color.rgb,\n"
	"                          saturate(tint.color.a * in.alpha));\n"
	"    float keep = tint.keep > 0. ? 1. : 1. - color.a;\n"
	"    float3 base = color.rgb * color.a\n"
	"                + keep * col.read(uint2(in.pos.xy)).rgb;\n"
	"    float3 extra = now.rgb - base;\n"
	"    float3 n = normalize(float3(slope.x, -1., slope.y));\n"
	"    float3 bed = water_bed(u, col, dep, uv, p, n, v, base,\n"
	"                           sky_water(sky, float3(0,-1,0)), color, keep);\n"
	"    base = mix(base, bed, saturate(a * 2.) * view);\n"
	"    slope *= mix(.9, 1.6, smoothstep(.002, .02, span));\n"
	"    float4 image = mirror_image(u, col, dep, sky, uv, p, v, slope,\n"
	"                                span, false);\n"
	"    n = normalize(float3(slope.x, -1., slope.y));\n"
	"    float f = 1. - saturate(dot(v, n));\n"
	"    f = smoothstep(0., .06, a) * view * image.a\n"
	"      * (.06 + .84 * f * f * f);\n"
	"    base = sqrt(mix(base * base, image.rgb, f));\n"
	/* Light stays over the image. Anything darker lies under it. */
	"    extra = max(extra, 0.) + min(extra, 0.) * (1. - f);\n"
	"    return float4(max(base + extra, 0.), now.a);\n"
	"}\n";
