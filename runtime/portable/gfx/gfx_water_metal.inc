/*
 * Some zones turn their tint off at night. The pack supplies the same
 * shoreline at all hours. The game still draws the changing tint.
 */
#include "gfx_water_msl.h"
#include "gfx_mirror_msl.h"

static const char POND_MSL[] =
	"struct Pond { float4x4 vp; float4 pixel; };\n"
	"struct Surface { float4 pos [[position]]; float alpha; };\n"
	"vertex Surface pond_vs(uint id [[vertex_id]],\n"
	"    device const float4 *vertices [[buffer(0)]],\n"
	"    constant Pond &u [[buffer(1)]]) {\n"
	"    float4 v = vertices[id];\n"
	"    v.y -= u.pixel.z;\n"
	"    float4 p = u.vp * float4(v.xyz, 1.);\n"
	"    p.xy += p.w * u.pixel.xy;\n"
	"    return {p, v.a};\n"
	"}\n"
	"fragment float4 pond_fs(Surface in [[stage_in]],\n"
	"    constant Reflection& u [[buffer(5)]],\n"
	"    texture2d<float> col [[texture(8)]],\n"
	"    depth2d<float> dep [[texture(9)]],\n"
	"    texture2d_array<float> sky [[texture(10)]]) {\n"
	"    float d = dep.read(uint2(in.pos.xy));\n"
	"    float a = in.alpha * (1. - smoothstep(65., 100., 1./in.pos.w));\n"
	"    if (d < in.pos.z || d >= 1.) a = 0.;\n"
	"    return reflect_water(u, col, dep, sky, in.pos, a, 1., 0.);\n"
	"}\n";

static int pond_mirror(void)
{
	return g_pbr.mirror &&
	       (g_pbr.zone == 123 || g_pbr.zone == 235 || g_pbr.zone == 241);
}

/*
 * The pool has textured water. The two channels have distinct tints.
 * Keep their finished color instead of sharing the river's tint.
 */
static float pond_overlay(const struct GfxPbrWaterStrip *s)
{
	if (g_pbr.zone == 123)
		return .85f;
	if (g_pbr.zone == 241 && (s->hash == 0x99f74ab9e889f75aull ||
				  s->hash == 0xe4c43bbba8f0aab7ull))
		return .68f;
	return 0;
}

static id<MTLRenderPipelineState>
water_pipeline(MTLPixelFormat fmt, const char *source_vs, const char *source_fs,
	       NSString *vertex, NSString *fragment)
{
	id<MTLRenderPipelineState> pipe = nil;
	NSString *source = [NSString
		stringWithFormat:
			@"#include <metal_stdlib>\nusing namespace metal;\n%s%s%s",
			REFLECTION_MSL, source_vs, source_fs];
	id<MTLLibrary> lib = compile(source.UTF8String);
	id<MTLFunction> vs = [lib newFunctionWithName:vertex];
	id<MTLFunction> fs = [lib newFunctionWithName:fragment];
	MTLRenderPipelineDescriptor *pd =
		[[MTLRenderPipelineDescriptor alloc] init];
	NSError *err = nil;

	if (!vs || !fs)
		goto done;
	pd.vertexFunction = vs;
	pd.fragmentFunction = fs;
	pd.colorAttachments[0].pixelFormat = fmt;
	pipe = [made(FX_MADE_PIPELINE, "water")
		newRenderPipelineStateWithDescriptor:pd
					       error:&err];
	if (!pipe)
		fprintf(stderr, "[recomp] gfx: water failed: %s\n",
			err.localizedDescription.UTF8String);
done:
	[vs release];
	[fs release];
	[lib release];
	[pd release];
	return pipe;
}

static id<MTLRenderPipelineState> pond_pipeline(MTLPixelFormat fmt)
{
	int mirror = pond_mirror();
	id<MTLRenderPipelineState> *pipe = mirror ? &g_pbr.mirror_pipe :
						    &g_pbr.surface_pipe;
	MTLPixelFormat *format = mirror ? &g_pbr.mirror_format :
					  &g_pbr.surface_format;

	if (*format == fmt)
		return *pipe;
	[*pipe release];
	*format = fmt;
	*pipe = water_pipeline(fmt, POND_MSL, mirror ? MIRROR_MSL : "",
			       @"pond_vs", mirror ? @"mirror_fs" : @"pond_fs");
	return *pipe;
}

static int pond_ready(GfxTex *color)
{
	const GfxWorldFrame *f = &g_pbr.frame;

	if (g_pbr.zone == 123 && !pond_mirror())
		return 0;
	if (!g_pbr.shoreline || g_fxs.water <= 0 || !color ||
	    color != g_pbr.zone_target || !g_pbr.have_view ||
	    g_pbr.zone_at != g_serial || g_cloud.bound != g_serial ||
	    g_pbr.sky_target != color || f->mode != 2 || f->proj[11] != -1)
		return 0;
	id<MTLTexture> ct = color->tex;
	id<MTLTexture> depth = color->depth_world ?: color->depth_seen;

	if (!depth || depth.width != ct.width || depth.height != ct.height ||
	    depth.sampleCount != 1 || ct.sampleCount != 1 || f->vp[0] ||
	    f->vp[1] || f->vp[2] != color->w || f->vp[3] != color->h)
		return 0;
	return pond_pipeline(ct.pixelFormat) &&
	       fx_tex(&g_fx.wcol, ct.pixelFormat, ct.width, ct.height);
}

/* Skip the copy and the pass when every strip is outside the frame. */
static int pond_visible(void)
{
	if (g_pbr.pond_vis_at == g_serial)
		return g_pbr.pond_vis;
	const struct GfxPbrWater *water = &g_pbr.surface;
	const float (*v)[4] = g_pbr.shoreline.contents;
	float m[16];
	int visible = 0;

	gfx_mat_mul(m, g_pbr.frame.view, g_pbr.frame.proj);
	for (uint32_t i = 0; i < water->nstrips; i++) {
		const struct GfxPbrWaterStrip *s = &water->strips[i];
		int out = 63;

		for (uint32_t j = 0; j < s->count && out; j++) {
			const float *p = v[s->first + j];
			float c[4];

			for (int k = 0; k < 4; k++)
				c[k] = p[0] * m[k] + p[1] * m[4 + k] +
				       p[2] * m[8 + k] + m[12 + k];
			/* The margin covers the lift and the pixel offset. */
			float w = 1.1f * c[3] + 1;

			out &= (c[0] < -w) | (c[0] > w) << 1 |
			       (c[1] < -w) << 2 | (c[1] > w) << 3 |
			       (c[3] < -1) << 4 | (c[3] > 101) << 5;
		}
		if (!out) {
			visible = 1;
			break;
		}
	}
	g_pbr.pond_vis_at = g_serial;
	g_pbr.pond_vis = visible;
	return visible;
}

/*
 * The game adds or blends a flat color over the water. Keep it, so the shader
 * can tell that color from the light of the jets and foam.
 */
static void pond_tint(const GfxDraw *d)
{
	size_t n = (d->count + 2ull) * 36;

	if (d->prim != GFX_TRIANGLESTRIP || d->u.stride[0] != 36)
		return;
	const uint8_t *v = pbr_stream(d, 0, n);
	struct GfxPbrWater strip = { .nstrips = 1 };
	uint32_t i;

	for (i = 0; i < g_pbr.surface.nstrips; i++) {
		strip.strips = &g_pbr.surface.strips[i];
		if (!pond_overlay(strip.strips) &&
		    gfx_pbr_water_matches(&strip, d->prim, d->count, v, n))
			break;
	}
	if (i == g_pbr.surface.nstrips)
		return;
	/* D3DCOLOR is stored as BGRA. The stage doubles it. */
	for (int i = 0; i < 3; i++)
		g_pbr.tint[i] =
			fminf(v[26 - i] / 255.f * d->u.tfactor[i] * 2, 1);
	/* Alpha varies along the strip. The stage multiplies it by four. */
	g_pbr.tint[3] = d->u.tfactor[3] * 4;
	g_pbr.tint_keep = d->pipe.dst == 2;
}

static int pond_copy(id<MTLTexture> ct)
{
	if (!fx_tex(&g_pbr.before, ct.pixelFormat, ct.width, ct.height))
		return 0;
	flush_pass();
	id<MTLBlitCommandEncoder> b = blit_enc(cmd());

	[b copyFromTexture:ct toTexture:g_pbr.before];
	[b endEncoding];
	g_pbr.before_at = g_serial;
	g_pbr.before_from = ct;
	return 1;
}

/*
 * Capture the waterfall after blending so the spray appears in the pool.
 * Elsewhere the earlier copy separates jets and foam from the water.
 */
static void pond_before(const GfxDraw *d)
{
	if (!pond_mirror() || g_pbr.zone == 123 || !d->pipe.blend ||
	    d->vs.rhw || g_rt_face || g_rt_level || !g_rt ||
	    g_rt != g_pbr.zone_target)
		return;
	if (g_pbr.before_at != g_serial) {
		if (!pond_ready(g_rt) || !pond_visible() ||
		    !pond_copy(g_rt->tex))
			return;
		memset(g_pbr.tint, 0, sizeof(g_pbr.tint));
		g_pbr.tint_keep = 1;
	}
	pond_tint(d);
}

static void pond_reflections(GfxTex *color)
{
	const GfxWorldFrame *f = &g_pbr.frame;
	const struct GfxPbrWater *water = &g_pbr.surface;
	int mirror = pond_mirror();

	if (!pond_ready(color) || (mirror && !pond_visible()))
		return;
	@autoreleasepool {
		id<MTLTexture> ct = color->tex;
		id<MTLTexture> depth = color->depth_world ?: color->depth_seen;

		if (mirror) {
			if (g_pbr.before_at != g_serial ||
			    g_pbr.before_from != ct) {
				if (!pond_copy(ct))
					return;
				memset(g_pbr.tint, 0, sizeof(g_pbr.tint));
				g_pbr.tint_keep = 1;
			}
			flush_pass();
		} else {
			flush_pass();
			id<MTLBlitCommandEncoder> b = blit_enc(cmd());

			[b copyFromTexture:ct
				     sourceSlice:0
				     sourceLevel:0
				       toTexture:g_fx.wcol
				destinationSlice:0
				destinationLevel:0
				      sliceCount:1
				      levelCount:1];
			[b endEncoding];
		}
		MTLRenderPassDescriptor *rp =
			[MTLRenderPassDescriptor renderPassDescriptor];

		rp.colorAttachments[0].texture = ct;
		rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		ts_mark(rp, GFX_PASS_OTHER);
		id<MTLRenderCommandEncoder> e = render_enc(cmd(), rp);
		struct {
			float vp[16], pixel[4];
		} u = { 0 };
		float proj[16];

		/* XI biases the water projection toward the camera. */
		memcpy(proj, f->proj, sizeof(proj));
		proj[14] *= 1.003f;
		gfx_mat_mul(u.vp, f->view, proj);
		u.pixel[0] = f->pixel[0];
		u.pixel[1] = -f->pixel[1];
		if (!water->unlifted)
			u.pixel[2] = fmaxf(g_fxs.water_lift, 0);
		float limits[2];

		memcpy(limits, f->vp + 4, sizeof(limits));
		MTLViewport vp = { 0,	      0,	 ct.width,
				   ct.height, limits[0], limits[1] };

		if (color->virt && g_up.mode == 2) {
			vp.originX = g_up.jit[0];
			vp.originY = g_up.jit[1];
		}
		[e setViewport:vp];
		[e setRenderPipelineState:pond_pipeline(ct.pixelFormat)];
		[e setVertexBuffer:g_pbr.shoreline offset:0 atIndex:0];
		[e setVertexBytes:&u length:sizeof(u) atIndex:1];
		reflection_set(e, 0, mirror ? g_pbr.before : g_fx.wcol, depth);
		for (uint32_t i = 0; i < water->nstrips; i++) {
			const struct GfxPbrWaterStrip *s = &water->strips[i];
			float overlay = pond_overlay(s);

			if (!mirror && overlay)
				continue;
			if (mirror) {
				float tint[8] = {
					g_pbr.tint[0],	  g_pbr.tint[1],
					g_pbr.tint[2],	  g_pbr.tint[3],
					g_pbr.tint_keep,  overlay,
					g_pbr.zone == 123
				};

				[e setFragmentBytes:tint
					     length:sizeof(tint)
					    atIndex:6];
			}
			[e drawPrimitives:MTLPrimitiveTypeTriangleStrip
				vertexStart:s->first
				vertexCount:s->count];
		}
		[e endEncoding];
	}
}
