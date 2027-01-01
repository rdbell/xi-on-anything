/*
 * Local Metal snapshots. The resource tables own a copy of each mesh
 * and texture. Only their indices travel with each draw.
 */
#include "gfx_studio.h"

#define STUDIO_VERSION 1

static NSData *studio_pixels(GfxTex *t)
{
	uint32_t w = t->w, h = t->h;
	uint32_t pitch =
		w * (t->tex.pixelFormat == MTLPixelFormatRGBA16Float ? 8 : 4);
	id<MTLBuffer> buf = [g_dev
		newBufferWithLength:pitch * h
			    options:MTLResourceStorageModeShared];

	if (!buf)
		return nil;
	queue_readback(t, 0, 0, w, h, pitch, buf);
	submit(1);
	NSData *pixels = [NSData dataWithBytes:buf.contents length:pitch * h];

	[buf release];
	return pixels;
}

static NSUInteger studio_pitch(GfxTex *t, uint32_t w)
{
	return t->block ? ((w + 3) / 4) * t->block : w * t->texel;
}

#ifdef XI_STUDIO_CAPTURE

/* Grass or an exterior wall may already cover part of the sky. */
static NSData *studio_depth(void)
{
	id<MTLTexture> depth = depth_attachment();
	NSUInteger n = (NSUInteger)g_rt->w * g_rt->h;

	if (!depth || depth.width != g_rt->w || depth.height != g_rt->h ||
	    depth.sampleCount != 1)
		return nil;
	int small = depth.pixelFormat == MTLPixelFormatDepth16Unorm;

	if (!small && depth.pixelFormat != MTLPixelFormatDepth32Float_Stencil8)
		return nil;
	MTLBlitOption opt = small ? MTLBlitOptionNone :
				    MTLBlitOptionDepthFromDepthStencil;
	NSUInteger stride = small ? 2 : 4;
	id<MTLBuffer> buf = [g_dev
		newBufferWithLength:n * stride
			    options:MTLResourceStorageModeShared];

	if (!buf)
		return nil;
	flush_pass();
	id<MTLBlitCommandEncoder> blit = blit_enc(cmd());

	[blit copyFromTexture:depth
			     sourceSlice:0
			     sourceLevel:0
			    sourceOrigin:MTLOriginMake(0, 0, 0)
			      sourceSize:MTLSizeMake(g_rt->w, g_rt->h, 1)
				toBuffer:buf
		       destinationOffset:0
		  destinationBytesPerRow:g_rt->w * stride
		destinationBytesPerImage:n * stride
				 options:opt];
	[blit endEncoding];
	submit(1);

	NSData *data = nil;
	const uint16_t *z16 = buf.contents;
	const float *z32 = buf.contents;

	for (NSUInteger i = 0; i < n; i++) {
		if (small ? z16[i] == UINT16_MAX : z32[i] == 1.f)
			continue;
		data = [NSData dataWithBytes:buf.contents length:n * stride];
		break;
	}
	[buf release];
	return data;
}

static NSMutableDictionary *studio_pending;
static GfxTex *studio_target, *studio_z;
static uint64_t studio_serial;
static NSString *studio_output;

static void studio_reset(void)
{
	[studio_pending release];
	studio_pending = nil;
	studio_target = studio_z = NULL;
}

/* Replaying early draws cannot reproduce a later clear of their target. */
static void studio_clear(void)
{
	if (studio_pending && studio_target == g_rt &&
	    !studio_pending[@"world"])
		studio_reset();
}

/* Only the world batch can claim a request. A cutout may be offscreen. */
static int studio_request(int claim)
{
	static int checked, plants;
	static NSString *request;
	static uint64_t missed;

	@autoreleasepool {
		if (!checked) {
			const char *path = getenv("FFXI_STUDIO_DIR");
			const char *flag = getenv("FFXI_STUDIO_PLANTS");

			checked = 1;
			plants = flag && !strcmp(flag, "1");
			if (path && *path) {
				NSString *dir = @(path);

				request = [[dir
					stringByAppendingPathComponent:@"request"]
					copy];
				studio_output =
					[[dir stringByAppendingPathComponent:
							@"frame.xiscene"] copy];
			}
		}
		if (!request || (!claim && !plants) || missed == g_serial)
			return 0;
		NSFileManager *fm = NSFileManager.defaultManager;

		if (![fm fileExistsAtPath:request] ||
		    [fm fileExistsAtPath:studio_output]) {
			/* Late requests need the next frame's first plant. */
			if (!claim)
				missed = g_serial;
			return 0;
		}
		return !claim || [fm removeItemAtPath:request error:NULL];
	}
}

static int studio_same_target(void)
{
	return studio_serial == g_serial && studio_target == g_rt &&
	       studio_z == g_ds && !g_rt_face && !g_rt_level;
}

int gfx_studio_requested(void)
{
	if (studio_pending) {
		if (studio_serial == g_serial && studio_pending[@"world"])
			return 0;
		if (!studio_same_target())
			studio_reset();
	}
	if (studio_request(1))
		return 1;
	studio_reset();
	return 0;
}

static int studio_backdrop(void)
{
	NSData *sky = studio_pixels(g_rt);

	if (!sky)
		return 0;
	studio_pending = [@{
		@"imageIDs": [NSMutableDictionary dictionary],
		@"textures": [NSMutableArray array],
		@"extra": [NSMutableArray array],
		@"sky": sky
	} mutableCopy];
	NSData *z = studio_depth();

	if (z)
		studio_pending[@"backdropDepth"] = z;
	if (g_ds && g_ds->fmt == F_D16)
		studio_pending[@"depth16"] = @YES;
	studio_serial = g_serial;
	studio_target = g_rt;
	studio_z = g_ds;
	return 1;
}

static NSDictionary *studio_texture(GfxTex *t)
{
	NSMutableArray *mips = [NSMutableArray array];

	if (!t || t->use != GFX_USE_SAMPLE || t->type != GFX_TEX_2D || t->bc)
		return nil;
	for (uint32_t i = 0; i < t->levels; i++) {
		uint32_t w, h;

		level_size(t, i, &w, &h);
		NSUInteger pitch = studio_pitch(t, w);
		NSUInteger rows = t->block ? (h + 3) / 4 : h;
		NSMutableData *image =
			[NSMutableData dataWithLength:rows * pitch];

		[t->tex getBytes:image.mutableBytes
			bytesPerRow:pitch
			 fromRegion:MTLRegionMake2D(0, 0, w, h)
			mipmapLevel:i];
		[mips addObject:image];
	}
	NSData *base = mips.firstObject;
	uint64_t hash = t->pbr_hash;

	if (!hash)
		hash = gfx_pbr_hash_tex(t->w, t->h, t->fmt, base.bytes,
					base.length);
	return @{
		@"w": @(t->w),
		@"h": @(t->h),
		@"fmt": @(t->fmt),
		@"hash": @(hash),
		@"levels": mips
	};
}

struct studio_table {
	NSMutableDictionary *ids;
	NSMutableArray *textures, *buffers;
};

static NSData *studio_items(struct studio_table *tab, const GfxWorldItem *items,
			    uint32_t count)
{
	NSMutableData *data =
		[NSMutableData dataWithLength:count * sizeof(*items)];
	GfxWorldItem *out = data.mutableBytes;

	for (uint32_t i = 0; i < count; i++) {
		GfxBuf *b = items[i].vb;
		GfxTex *t = items[i].tex;
		NSValue *vb = [NSValue valueWithPointer:b];
		NSValue *tex = [NSValue valueWithPointer:t];

		if (!b)
			return nil;
		if (!tab->ids[vb]) {
			[tab->buffers
				addObject:[NSData dataWithBytes:b->b.contents
							 length:b->size]];
			tab->ids[vb] = @(tab->buffers.count);
		}
		if (t && !tab->ids[tex]) {
			NSDictionary *image = studio_texture(t);

			if (!image)
				return nil;
			[tab->textures addObject:image];
			tab->ids[tex] = @(tab->textures.count);
		}
		uint64_t ids[2] = { [tab->ids[vb] unsignedLongLongValue],
				    [tab->ids[tex] unsignedLongLongValue] };

		out[i] = items[i];
		memcpy(&out[i], ids, sizeof(ids));
	}
	return data;
}

void gfx_studio_capture(const GfxWorldFrame *frame,
			const GfxShadowFrame *shadow, const GfxGiFrame *gi,
			const float *transforms, uint32_t count,
			const GfxWorldItem *items, uint32_t nitems)
{
	@autoreleasepool {
		if (!g_rt || g_rt->virt || g_rt->w != frame->vp[2] ||
		    g_rt->h != frame->vp[3]) {
			fprintf(stderr,
				"Studio needs a native-size viewport\n");
			studio_reset();
			return;
		}
		if (studio_pending && !studio_same_target())
			studio_reset();
		if (!studio_pending && !studio_backdrop()) {
			fprintf(stderr, "Studio cannot read the backdrop\n");
			return;
		}
		struct studio_table table = { studio_pending[@"imageIDs"],
					      studio_pending[@"textures"],
					      [NSMutableArray array] };
		NSData *draws = studio_items(&table, frame->item, frame->nitem);
		NSData *casters =
			studio_items(&table, shadow->item, shadow->nitem);
		NSData *zone = studio_items(&table, items, nitems);
		GfxGiFrame light = *gi;

		if (!draws || !casters || !zone) {
			studio_reset();
			fprintf(stderr, "Studio cannot read scene resources\n");
			return;
		}
		NSUInteger before = [studio_pending[@"extra"] count];

		if (before)
			studio_pending[@"before"] = @(before);
		if (g_pbr.on) {
			pbr_zone();
			lamp_zone(frame);
		}
		light.light = NULL;
		[studio_pending addEntriesFromDictionary:@{
			@"version": @(STUDIO_VERSION),
			@"zone": @(gfx_pbr_pack_get_zone()),
			@"weather": @(g_weather),
			@"fixed": @(g_fixed_light),
			@"daylight": @(frame->daylight),
			@"buffers": table.buffers,
			@"world": [NSData
				dataWithBytes:frame
				       length:offsetof(GfxWorldFrame, inst)],
			@"instances":
				[NSData dataWithBytes:frame->inst
					       length:frame->ninst *
						      sizeof(*frame->inst)],
			@"lights": [NSData dataWithBytes:frame->light
						  length:frame->nlight *
							 sizeof(*frame->light)],
			@"items": draws,
			@"shadow": [NSData
				dataWithBytes:shadow
				       length:offsetof(GfxShadowFrame, world)],
			@"casters": casters,
			@"matrices":
				[NSData dataWithBytes:shadow->world
					       length:shadow->nworld * 64UL],
			@"gi": [NSData dataWithBytes:&light
					      length:sizeof(light)],
			@"bounce": zone,
			@"transforms": [NSData dataWithBytes:transforms
						      length:count * 128UL],
			@"lamps": [NSData
				dataWithBytes:gi->light
				       length:gi->nlight * sizeof(*gi->light)],
			@"gameLights": @(g_lamps.ngame),
			@"cluster": [NSData
				dataWithBytes:g_lamps.l
				       length:g_lamps.n * sizeof(g_lamps.l[0])],
			@"effects": [NSData dataWithBytes:&g_fxs
						   length:sizeof(g_fxs)]
		}];
		if (pbr_have_sky()) {
			studio_pending[@"skylight"] = [NSData
				dataWithBytes:&g_pbr.dome
				       length:sizeof(g_pbr.dome)];
			studio_pending[@"skyMesh"] = [NSData
				dataWithBytes:g_pbr.sky_mesh
				       length:g_pbr.sky_count *
					      sizeof(struct sky_vertex)];
		}
	}
}

static int studio_save_draw(const GfxDraw *d)
{
	if (d->vs.prog || d->fs.prog)
		return 0;
	/* Sun flares blend over the world before the interface. */
	if (d->vs.rhw &&
	    (!d->pipe.blend || d->pipe.src != 5 || d->pipe.dst != 2 ||
	     d->pipe.op != 1 || d->pipe.write_mask != 15 || d->depth.zenable ||
	     d->depth.zwrite || d->depth.stencil || d->scissor[2] ||
	     g_rt_face || g_rt_level || !d->fs.nstages ||
	     d->fs.st[0].tex != 1 ||
	     (d->prim != GFX_TRIANGLELIST && d->prim != GFX_TRIANGLESTRIP)))
		return 0;
	@autoreleasepool {
		GfxDraw draw = *d;
		NSMutableArray *streams = [NSMutableArray array];
		NSMutableArray *images = [NSMutableArray array];
		NSMutableArray *textures = studio_pending[@"textures"];
		NSMutableDictionary *ids = studio_pending[@"imageIDs"];

		for (int i = 0; i < 8; i++) {
			GfxTex *t = i < d->fs.nstages && d->fs.st[i].tex ?
					    d->tex[i] :
					    NULL;
			NSValue *key = [NSValue valueWithPointer:t];

			if (t && !ids[key]) {
				NSDictionary *image = studio_texture(t);

				if (!image)
					return 0;
				[textures addObject:image];
				ids[key] = @(textures.count);
			}
			[images addObject:ids[key] ?: @0];
			draw.tex[i] = NULL;
		}
		for (int i = 0; i < GFX_NSTREAMS; i++) {
			GfxBuf *b = d->buf[i];
			const void *bytes = d->data[i];
			uint32_t size = bytes ? d->size[i] : 0;

			if (b) {
				if (d->buf_off[i] > b->size)
					return 0;
				bytes = (uint8_t *)b->b.contents +
					d->buf_off[i];
				size = b->size - d->buf_off[i];
			}
			[streams addObject:[NSData dataWithBytes:bytes
							  length:size]];
			draw.buf[i] = NULL;
			draw.data[i] = NULL;
			draw.buf_off[i] = 0;
			draw.size[i] = size;
		}
		const void *idx = d->indices;
		uint32_t n = vertex_count(d->prim, d->count);

		if (d->prim == GFX_TRIANGLEFAN)
			n = d->count + 2;
		size_t len = (size_t)n * d->index_size;

		if (d->ibuf) {
			if (len + d->ibuf_off > d->ibuf->size)
				return 0;
			idx = (uint8_t *)d->ibuf->b.contents + d->ibuf_off;
		}
		draw.indices = NULL;
		draw.ibuf = NULL;
		draw.vs_tokens = draw.ps_tokens = NULL;
		draw.site = 0;
		memset(draw.u.vsc, 0, sizeof(draw.u.vsc));
		memset(draw.u.psc, 0, sizeof(draw.u.psc));
		[studio_pending[@"extra"] addObject:@{
			@"state": [NSData dataWithBytes:&draw
						 length:sizeof(draw)],
			@"images": images,
			@"streams": streams,
			@"indices":
				[NSData dataWithBytes:idx length:idx ? len : 0]
		}];
	}
	return 1;
}

/* Save the backdrop before the first animated cutout on a native target. */
static void studio_extra(const GfxDraw *d)
{
	static uint64_t checked;

	if (studio_pending && studio_serial != g_serial)
		studio_reset();
	if (!studio_pending) {
		if (checked == g_serial || !g_rt || g_rt->virt || g_rt_level ||
		    g_rt_face || !d->caster || !d->tex[0] || !d->depth.zwrite ||
		    d->fs.alpha_func != 5 || d->vs.rhw || d->vs.prog ||
		    d->fs.prog)
			return;
		checked = g_serial;
		if (!studio_request(0))
			return;
		@autoreleasepool {
			if (!studio_backdrop())
				return;
		}
	}
	if (studio_target != g_rt)
		return;
	/* Fall back to the full backdrop if any early draw cannot replay. */
	if (!studio_pending[@"world"] &&
	    (!studio_same_target() || d->depth.stencil)) {
		studio_reset();
		return;
	}
	if (!studio_save_draw(d) && !studio_pending[@"world"])
		studio_reset();
}

static void studio_finish(GfxTex *color, const GfxScene *s)
{
	if (!studio_pending || color != studio_target || !s)
		return;
	if (studio_serial != g_serial || !studio_pending[@"world"]) {
		studio_reset();
		return;
	}
	@autoreleasepool {
		NSError *error = nil;

		[studio_pending removeObjectForKey:@"imageIDs"];
		studio_pending[@"cloudLight"] = @(g_cloud.bound == g_serial);
		studio_pending[@"time"] = @(g_pbr.time);
		studio_pending[@"scene"] =
			[NSData dataWithBytes:s length:sizeof(*s)];
		NSData *reference = studio_pixels(color);

		if (!reference) {
			fprintf(stderr, "Studio cannot read the reference\n");
			studio_reset();
			return;
		}
		studio_pending[@"reference"] = reference;
		NSData *data = [NSPropertyListSerialization
			dataWithPropertyList:studio_pending
				      format:NSPropertyListBinaryFormat_v1_0
				     options:0
				       error:&error];

		if (![data writeToFile:studio_output
			       options:NSDataWritingAtomic
				 error:&error])
			fprintf(stderr, "Studio write failed %s\n",
				error.localizedDescription.UTF8String);
		else
			fprintf(stderr, "Studio saved %lu bytes\n",
				data.length);
		studio_reset();
	}
}
#endif

#ifdef XI_STUDIO
#include "../../../tools/studio/viewer.inc"
#endif
