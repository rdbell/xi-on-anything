/*
 * Some zones turn their tint off at night. The pack supplies the same
 * shoreline at all hours. The game still draws the changing tint.
 */
#include "gfx_water_msl.h"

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

static id<MTLRenderPipelineState> pond_pipeline(MTLPixelFormat fmt)
{
	if (g_pbr.surface_format == fmt)
		return g_pbr.surface_pipe;
	[g_pbr.surface_pipe release];
	g_pbr.surface_pipe = nil;
	g_pbr.surface_format = fmt;
	NSString *source = [NSString
		stringWithFormat:
			@"#include <metal_stdlib>\nusing namespace metal;\n%s%s",
			REFLECTION_MSL, POND_MSL];
	id<MTLLibrary> lib = compile(source.UTF8String);
	id<MTLFunction> vs = [lib newFunctionWithName:@"pond_vs"];
	id<MTLFunction> fs = [lib newFunctionWithName:@"pond_fs"];
	MTLRenderPipelineDescriptor *pd =
		[[MTLRenderPipelineDescriptor alloc] init];
	NSError *err = nil;

	if (!vs || !fs)
		goto done;
	pd.vertexFunction = vs;
	pd.fragmentFunction = fs;
	pd.colorAttachments[0].pixelFormat = fmt;
	g_pbr.surface_pipe = [made(FX_MADE_PIPELINE, "water")
		newRenderPipelineStateWithDescriptor:pd
					       error:&err];
	if (!g_pbr.surface_pipe)
		fprintf(stderr, "[recomp] gfx: water failed: %s\n",
			err.localizedDescription.UTF8String);
done:
	[vs release];
	[fs release];
	[lib release];
	[pd release];
	return g_pbr.surface_pipe;
}

static int pond_ready(GfxTex *color)
{
	const GfxWorldFrame *f = &g_pbr.frame;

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

static void pond_reflections(GfxTex *color)
{
	const GfxWorldFrame *f = &g_pbr.frame;
	const struct GfxPbrWater *water = &g_pbr.surface;

	if (!pond_ready(color))
		return;
	@autoreleasepool {
		id<MTLTexture> ct = color->tex;
		id<MTLTexture> depth = color->depth_world ?: color->depth_seen;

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
		[e setRenderPipelineState:g_pbr.surface_pipe];
		[e setVertexBuffer:g_pbr.shoreline offset:0 atIndex:0];
		[e setVertexBytes:&u length:sizeof(u) atIndex:1];
		reflection_set(e, 0, g_fx.wcol, depth);
		for (uint32_t i = 0; i < water->nstrips; i++) {
			const struct GfxPbrWaterStrip *s = &water->strips[i];

			[e drawPrimitives:MTLPrimitiveTypeTriangleStrip
				vertexStart:s->first
				vertexCount:s->count];
		}
		[e endEncoding];
	}
}
