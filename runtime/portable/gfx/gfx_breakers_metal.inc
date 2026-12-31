/* Valkurm's transparent tide strips have no water flag. */
#include "gfx_breakers_msl.h"

static void breakers_note(const GfxDraw *d)
{
	const uint8_t *vertices;
	float world[16];
	const float *shelf;

	if (!g_pbr.valkurm || !g_pbr.ocean || g_fxs.water <= 0 ||
	    !g_pbr.have_view || g_pbr.zone_at != g_serial ||
	    g_pbr.zone_target != g_rt || g_rt_face || g_rt_level ||
	    g_pbr.zone != 103 || memcmp(d->vp, g_pbr.frame.vp, sizeof(d->vp)))
		return;
	if (d->count != BREAKERS_COUNT) {
		if (d->tex[0] && breakers_fish(d, d->tex[0]->pbr_hash) &&
		    breakers_track(&g_pbr.school, g_pbr.fish_count, d->u.wv))
			g_pbr.fish_count++;
		return;
	}
	if (!breakers_strip(d, g_pbr.zone))
		return;
	gfx_mat_mul(world, d->u.wv, g_pbr.iv);
	shelf = breakers_shelf(world + 12, g_pbr.iv + 12);
	if (!shelf)
		return;
	vertices = pbr_stream(d, 0, BREAKERS_BYTES);
	if (!vertices ||
	    gfx_key_hash(vertices, BREAKERS_BYTES) != 0xe0917053cb3c7411ull)
		return;
	g_pbr.shelf = shelf;
	g_pbr.breakers_at = g_serial;
}

static void breakers_draw(GfxTex *color)
{
	const GfxWorldFrame *f = &g_pbr.frame;

#ifdef XI_STUDIO
	if (studio_debug)
		return;
#endif
	if (!g_pbr.valkurm || !g_pbr.ocean || g_pbr.zone != 103 || !color ||
	    g_pbr.breakers_at != g_serial || !g_pbr.shelf || g_fxs.water <= 0 ||
	    !g_pbr.have_view || g_pbr.zone_at != g_serial ||
	    g_pbr.zone_target != color || g_cloud.seen != g_serial ||
	    g_pbr.sky_target != color || f->mode != 2 || f->proj[11] != -1 ||
	    gfx_pbr_pack_get_zone() != 103)
		return;
	id<MTLTexture> ct = color->tex;
	id<MTLTexture> depth = color->depth_world ?: color->depth_seen;
	const float *eye = g_pbr.iv + 12;
	const float *tide = g_pbr.shelf;
	float along = tide[3] ? eye[2] : eye[0];
	float reach = -(tide[3] ? eye[0] : eye[2]) - tide[0];

	if (!g_pbr.grain || !depth || depth.width != ct.width ||
	    depth.height != ct.height || depth.sampleCount != 1 ||
	    ct.sampleCount != 1 || f->vp[0] || f->vp[1] ||
	    f->vp[2] != color->w || f->vp[3] != color->h)
		return;
	@autoreleasepool {
		if (g_pbr.breakers_format != ct.pixelFormat) {
			[g_pbr.breakers release];
			g_pbr.breakers_format = ct.pixelFormat;
			g_pbr.breakers =
				water_pipeline(ct.pixelFormat, BREAKERS_MSL, "",
					       @"breaker_vs", @"breaker_fs");
		}
		if (!g_pbr.breakers || !pond_copy(ct))
			return;
		MTLRenderPassDescriptor *rp =
			[MTLRenderPassDescriptor renderPassDescriptor];

		rp.colorAttachments[0].texture = ct;
		rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		ts_mark(rp, GFX_PASS_OTHER);
		id<MTLRenderCommandEncoder> e = render_enc(cmd(), rp);
		struct {
			float vp[16], pixel[4], tide[4];
		} u = { 0 };

		gfx_mat_mul(u.vp, f->view, f->proj);
		u.pixel[0] = f->pixel[0];
		u.pixel[1] = -f->pixel[1];
		if (color->virt && g_up.mode == 2) {
			u.pixel[0] += 2 * g_up.jit[0] / ct.width;
			u.pixel[1] -= 2 * g_up.jit[1] / ct.height;
		}
		u.pixel[2] = g_pbr.time;
		u.pixel[3] = along;
		/* Only the fragment stage needs the center of the bay. */
		u.tide[0] = tide[0];
		u.tide[1] = tide[1];
		u.tide[2] = breakers_cut(reach);
		u.tide[3] = tide[3];
		[e setRenderPipelineState:g_pbr.breakers];
		[e setVertexBytes:&u length:sizeof(u) atIndex:1];
		[e setFragmentBytes:tide length:sizeof(u.tide) atIndex:6];
		[e setFragmentBytes:&g_pbr.school
			     length:sizeof(g_pbr.school)
			    atIndex:7];
		[e setFragmentTexture:g_pbr.wash ?: g_pbr.white atIndex:11];
		[e setFragmentTexture:g_pbr.grain atIndex:12];
		reflection_set(e, -2, g_pbr.before, depth);
		[e drawPrimitives:MTLPrimitiveTypeTriangleStrip
			  vertexStart:0
			  vertexCount:258
			instanceCount:288];
		[e endEncoding];
	}
}
