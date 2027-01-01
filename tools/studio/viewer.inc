/* Metal scene viewer. Only the standalone build links this entry point. */
static GfxWorldFrame world;
static GfxShadowFrame studio_shadow;
static GfxGiZone zone;
static GfxGiFrame bounce;
static GfxScene scene;
static GfxTex *color, *depth;
static id<MTLBuffer> backdrop, backdrop_depth;
static NSDictionary *snapshot;
static float wind;
static uint32_t width, height;
static GfxBuf **buffers;
static GfxTex **textures;

static void require(int ok, NSString *part)
{
	if (!ok) {
		fprintf(stderr, "Cannot load %s\n", part.UTF8String);
		exit(1);
	}
}

static NSData *blob(NSString *key)
{
	NSData *data = snapshot[key];

	require([data isKindOfClass:NSData.class], key);
	return data;
}

static void fixed(NSString *key, void *out, size_t size)
{
	NSData *data = blob(key);

	require(data.length == size, key);
	memcpy(out, data.bytes, size);
}

static void *array_data(NSString *key, size_t stride, uint32_t *count)
{
	NSData *data = blob(key);

	require(!(data.length % stride) && data.length / stride <= 1000000,
		key);
	*count = data.length / stride;
	return [[NSMutableData dataWithData:data] mutableBytes];
}

static GfxTex *load_texture(NSDictionary *entry)
{
	uint32_t w = [entry[@"w"] unsignedIntValue];
	uint32_t h = [entry[@"h"] unsignedIntValue];
	uint32_t fmt = [entry[@"fmt"] unsignedIntValue];
	NSArray *levels = entry[@"levels"];

	require(w && h && w <= 8192 && h <= 8192 && levels.count &&
			levels.count <= 1 + floor(log2(MAX(w, h))),
		@"texture size");
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, fmt, w, h, levels.count,
				   GFX_USE_SAMPLE);

	require(t && !t->bc, @"texture format");
	for (uint32_t i = 0; i < t->levels; i++) {
		NSData *image = levels[i];

		level_size(t, i, &w, &h);
		NSUInteger pitch = studio_pitch(t, w);
		NSUInteger rows = t->block ? (h + 3) / 4 : h;

		require([image isKindOfClass:NSData.class] &&
				image.length == pitch * rows,
			@"mip size");
		[t->tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
			  mipmapLevel:i
			    withBytes:image.bytes
			  bytesPerRow:pitch];
		t->filled |= 1u << i;
	}
	t->pbr_hash = [entry[@"hash"] unsignedLongLongValue];
	return t;
}

static void resources(void)
{
	NSArray *meshes = snapshot[@"buffers"], *images = snapshot[@"textures"];

	require(meshes.count && meshes.count <= 100000 && images.count <= 50000,
		@"resource counts");
	buffers = calloc(meshes.count + 1, sizeof(*buffers));
	textures = calloc(images.count + 1, sizeof(*textures));
	require(buffers && textures, @"resource table");
	for (NSUInteger i = 0; i < meshes.count; i++) {
		NSData *bytes = meshes[i];

		require([bytes isKindOfClass:NSData.class] && bytes.length &&
				bytes.length <= UINT32_MAX,
			@"buffer size");
		buffers[i + 1] = gfx_buf_create(bytes.length);
		require(buffers[i + 1] != NULL, @"mesh");
		gfx_buf_upload(buffers[i + 1], bytes.bytes, bytes.length);
	}
	for (NSUInteger i = 0; i < images.count; i++)
		textures[i + 1] = load_texture(images[i]);
}

static GfxWorldItem *load_items(NSString *key, uint32_t *n, uint32_t instances)
{
	GfxWorldItem *draws = array_data(key, sizeof(*draws), n);

	for (uint32_t i = 0; i < *n; i++) {
		GfxWorldItem *it = &draws[i];
		uint64_t ids[2];

		memcpy(ids, it, sizeof(ids));
		require(ids[0] && ids[0] <= [snapshot[@"buffers"] count] &&
				ids[1] <= [snapshot[@"textures"] count] &&
				it->inst < instances,
			key);
		it->vb = buffers[ids[0]];
		it->tex = textures[ids[1]];
		uint64_t len = it->prim == GFX_TRIANGLESTRIP ?
				       it->count + 2ULL :
				       it->count * 3ULL;

		require((it->prim == GFX_TRIANGLESTRIP ||
			 it->prim == GFX_TRIANGLELIST) &&
				it->first + len <= it->vb->size / 36,
			key);
	}
	return draws;
}

static GfxDraw *extras;
static NSUInteger nextras, nbefore;

static NSUInteger draw_index(NSNumber *value, NSUInteger limit, NSString *part)
{
	require(value && CFGetTypeID((CFTypeRef)value) == CFNumberGetTypeID() &&
			!CFNumberIsFloatType((CFNumberRef)value) &&
			value.unsignedIntegerValue <= limit,
		part);
	return value.unsignedIntegerValue;
}

static void load_extras(void)
{
	NSArray *extra = snapshot[@"extra"];
	NSNumber *before = snapshot[@"before"];

	require(!extra || [extra isKindOfClass:NSArray.class], @"draw list");
	nextras = extra.count;
	require(nextras <= 32768, @"draw count");
	/* Older snapshots bake every draw before the world into the sky. */
	nbefore = before ? draw_index(before, nextras, @"early draw count") : 0;
	extras = calloc(nextras, sizeof(*extras));
	require(!nextras || extras, @"draw allocation");
	for (NSUInteger i = 0; i < nextras; i++) {
		NSDictionary *part = extra[i];

		require([part isKindOfClass:NSDictionary.class], @"draw");
		NSData *data = part[@"state"], *idx = part[@"indices"];
		NSArray *streams = part[@"streams"], *images = part[@"images"];
		GfxDraw *d = &extras[i];

		require([data isKindOfClass:NSData.class] &&
				data.length == sizeof(*d) &&
				[idx isKindOfClass:NSData.class],
			@"draw size");
		require([streams isKindOfClass:NSArray.class] &&
				streams.count == GFX_NSTREAMS &&
				[images isKindOfClass:NSArray.class] &&
				images.count == 8,
			@"draw resources");
		memcpy(d, data.bytes, sizeof(*d));
		d->vs_tokens = d->ps_tokens = NULL;
		d->ibuf = NULL;
		require(!d->vs.prog && !d->fs.prog && d->fs.nstages <= 8 &&
				d->vs.nlights <= GFX_NLIGHTS &&
				d->vs.ntex <= 8 && d->count &&
				d->count <= 1000000 &&
				d->prim >= GFX_POINTLIST &&
				d->prim <= GFX_TRIANGLEFAN,
			@"fixed draw");
		for (int k = 0; k < GFX_NREGS; k++)
			require(!d->vs.el[k].used ||
					d->vs.el[k].stream < GFX_NSTREAMS,
				@"vertex layout");
		for (int k = 0; k < GFX_NSTREAMS; k++) {
			NSData *stream = streams[k];

			require([stream isKindOfClass:NSData.class] &&
					stream.length == d->size[k],
				@"stream");
			d->buf[k] = NULL;
			d->data[k] = stream.length ? stream.bytes : NULL;
		}
		for (int k = 0; k < 8; k++) {
			NSUInteger id = draw_index(
				images[k], [snapshot[@"textures"] count],
				@"texture index");

			d->tex[k] = textures[id];
		}
		uint32_t n = d->prim == GFX_TRIANGLEFAN ?
				     d->count + 2 :
				     vertex_count(d->prim, d->count);

		require((!idx.length && !d->index_size) ||
				((d->index_size == 2 || d->index_size == 4) &&
				 idx.length == n * d->index_size),
			@"index count");
		d->indices = idx.length ? idx.bytes : NULL;
	}
}

static float captured_daylight(void)
{
	if (snapshot[@"daylight"]) {
		float day = [snapshot[@"daylight"] floatValue];

		require(day >= 0 && day <= 1, @"daylight");
		return day;
	}
	if ([snapshot[@"fixed"] boolValue])
		return 1;
	/* An indoor object can have a fixed light even in an outdoor zone. */
	for (uint32_t i = 0; i < world.ninst; i++) {
		const GfxWorldInst *w = &world.inst[i];

		if (!w->fog[3] && w->sun_dir[3] > 0 && isfinite(w->sun_dir[1]))
			return gfx_lamp_daylight(-w->sun_dir[1]);
	}
	/* With no sky direction, fall back to shadows or ambient light. */
	float moon = g_fxs.moon_soft, soft = studio_shadow.soft;

	if (isfinite(moon) && moon > 1 && soft >= 1 && soft <= moon)
		return (moon - soft) / (moon - 1);
	const float *a = world.inst[0].ambient;
	float luma = .299f * a[0] + .587f * a[1] + .114f * a[2];
	float t = fminf(1, fmaxf(0, (2.15f * luma - .46f) / .26f));

	return t * t * (3 - 2 * t);
}

static void load_snapshot(void)
{
	fixed(@"world", &world, offsetof(GfxWorldFrame, inst));
	fixed(@"scene", &scene, sizeof(scene));
	fixed(@"effects", &g_fxs, sizeof(g_fxs));
	if (g_pbr.rt) {
		const char *exp_env = getenv("FFXI_FX_EXPOSURE");
		const char *tm_env = getenv("FFXI_FX_TONEMAP");

		g_fxs.scene_hdr = 1.0f;
		g_fxs.tonemap = tm_env ? strtof(tm_env, NULL) : 3.0f;
		g_fxs.exposure = exp_env ? strtof(exp_env, NULL) : 1.25f;
		g_fxs.scene_ao = 1.15f;
		g_fxs.scene_ao_q = 4.0f;
		g_fxs.scene_ao_res = 2.0f;
		g_fxs.scene_ao_radius = 1.1f;
	}
	fixed(@"shadow", &studio_shadow, offsetof(GfxShadowFrame, world));
	fixed(@"gi", &bounce, sizeof(bounce));
	wind = [snapshot[@"time"] floatValue];
	width = world.vp[2];
	height = world.vp[3];
	require(width && height && width <= 8192 && height <= 8192 &&
			!world.vp[0] && !world.vp[1],
		@"viewport");
	world.inst =
		array_data(@"instances", sizeof(*world.inst), &world.ninst);
	world.light =
		array_data(@"lights", sizeof(*world.light), &world.nlight);
	world.item = load_items(@"items", &world.nitem, world.ninst);
	require(world.nitem && world.ninst, @"visible geometry");
	world.daylight = captured_daylight();
	for (uint32_t i = 0; i < world.ninst; i++)
		for (int k = 0; k < GFX_WORLD_LIGHTS; k++)
			require(world.inst[i].light[k] < (int)world.nlight,
				@"light index");
	studio_shadow.world =
		array_data(@"matrices", 64, &studio_shadow.nworld);
	studio_shadow.item = load_items(@"casters", &studio_shadow.nitem,
					studio_shadow.nworld);
	require(studio_shadow.ncascades <= GFX_SHADOW_CASCADES &&
			studio_shadow.size <= 8192,
		@"shadow maps");
	for (uint32_t c = 0; c < studio_shadow.ncascades; c++)
		require(studio_shadow.item_at[c] <= studio_shadow.nitem &&
				studio_shadow.item_n[c] <=
					studio_shadow.nitem -
						studio_shadow.item_at[c],
			@"shadow range");
	bounce.light =
		array_data(@"lamps", sizeof(*bounce.light), &bounce.nlight);
	const float *pairs = array_data(@"transforms", 128, &zone.nworld);
	float *matrices =
		[NSMutableData dataWithLength:zone.nworld * 128UL].mutableBytes;

	zone.world = matrices;
	zone.world_inv = matrices + zone.nworld * 16;
	for (uint32_t i = 0; i < zone.nworld; i++) {
		memcpy(matrices + i * 16, pairs + i * 32, 64);
		memcpy(matrices + (zone.nworld + i) * 16, pairs + i * 32 + 16,
		       64);
	}
	zone.item = load_items(@"bounce", &zone.nitem, zone.nworld);
}

#include "camera.inc"

static void rebuild_zone(void)
{
	gfx_pbr_pack_set_zone([snapshot[@"zone"] unsignedIntValue]);
	gfx_gi_zone(&zone);
	while (g_gi_pend.cb) {
		[g_gi_pend.cb waitUntilCompleted];
		gi_zone_poll();
	}
}

static void prepare(void)
{
	int small = [snapshot[@"depth16"] boolValue];
	uint32_t fmt = small ? F_D16 : F_D24S8;

	color = gfx_tex_create(GFX_TEX_2D, 21, width, height, 1, GFX_USE_RT);
	depth = gfx_tex_create(GFX_TEX_2D, fmt, width, height, 1,
			       GFX_USE_DEPTH);
	require(color && depth, @"render targets");
	gfx_set_targets(color, 0, 0, depth);
	hdr_update(color);
	if (!standalone) {
		NSData *sky = blob(@"sky");
		NSUInteger pitch =
			width *
			(color->tex.pixelFormat == MTLPixelFormatRGBA16Float ?
				 8 :
				 4);

		require(sky.length == pitch * height, @"sky format");
		backdrop = [g_dev
			newBufferWithBytes:sky.bytes
				    length:sky.length
				   options:MTLResourceStorageModeShared];
		require(backdrop != nil, @"sky");
		if (snapshot[@"backdropDepth"]) {
			NSData *z = blob(@"backdropDepth");
			MTLResourceOptions opt = MTLResourceStorageModeShared;

			require(z.length == (NSUInteger)width * height *
						    (small ? 2 : 4),
				@"backdrop depth");
			backdrop_depth = [g_dev newBufferWithBytes:z.bytes
							    length:z.length
							   options:opt];
			require(backdrop_depth != nil, @"backdrop depth");
		}
	}
	gfx_set_weather([snapshot[@"weather"] intValue]);
	gfx_set_fixed_light([snapshot[@"fixed"] intValue]);
	g_fxs.fog_drift = 0;
	rebuild_zone();
}

/* Game lights have zero alpha. Older packs appended these records last. */
static bool captured_pack_light(const GfxWorldLight *l)
{
	return l->diffuse[3] == 1 && l->ambient[3] == 1 && l->att[0] == 1 &&
	       l->att[1] == .14f && l->att[2] == .045f && !l->att[3];
}

static uint32_t game_lamps(NSData *cluster)
{
	const GfxWorldLight *lights = cluster.bytes;
	uint32_t n = cluster.length / sizeof(*lights);

	require(n <= 256 && cluster.length == n * sizeof(*lights), @"cluster");
	if (snapshot[@"gameLights"])
		return draw_index(snapshot[@"gameLights"], n, @"game lights");
	if (!g_pbr.on || snapshot[@"daylight"])
		return n;
	pbr_zone();
	for (uint32_t i = 0; i < g_pbr.cfg.nlights; i++) {
		if (!g_pbr.cfg.lights[i].day_fade)
			continue;
		/* The old list can be clipped or come from another pack. */
		while (n && captured_pack_light(&lights[n - 1]))
			n--;
		break;
	}
	return n;
}

static void draw_scene(int refresh)
{
	@autoreleasepool {
		gfx_set_targets(color, 0, 0, depth);
		int use_sky = !moved && !studio_debug && hour < 0;

		gfx_clear(0, NULL, use_sky ? 2 : 3,
			  studio_debug ? 0 : 0xff809cbb, 1, 0, world.vp);
		if (use_sky) {
			flush_pass();
			id<MTLBlitCommandEncoder> blit = blit_enc(cmd());

			[blit copyFromBuffer:backdrop
				       sourceOffset:0
				  sourceBytesPerRow:backdrop.length / height
				sourceBytesPerImage:backdrop.length
					 sourceSize:MTLSizeMake(width, height,
								1)
					  toTexture:color->tex
				   destinationSlice:0
				   destinationLevel:0
				  destinationOrigin:MTLOriginMake(0, 0, 0)];
			if (backdrop_depth) {
				id<MTLBuffer> z = backdrop_depth;
				MTLBlitOption opt =
					MTLBlitOptionDepthFromDepthStencil;
				MTLSize size = MTLSizeMake(width, height, 1);

				if (!depth->has_stencil)
					opt = MTLBlitOptionNone;
				[blit copyFromBuffer:z
					       sourceOffset:0
					  sourceBytesPerRow:z.length / height
					sourceBytesPerImage:z.length
						 sourceSize:size
						  toTexture:depth->tex
					   destinationSlice:0
					   destinationLevel:0
					  destinationOrigin:MTLOriginMake(0, 0,
									  0)
						    options:opt];
			}
			[blit endEncoding];
		}
		GfxShadowFrame sf = studio_shadow;

		if (!refresh)
			sf.redraw = -1, sf.redraw_mask = 0;
		g_pbr.pumped = g_serial;
		g_pbr.time = wind;
		gfx_shadow_begin(&sf);
		gfx_gi_frame(&bounce);
		NSData *lights = blob(@"cluster");

		gfx_lamps(lights.bytes, game_lamps(lights));
		if (hour < 0 && snapshot[@"skylight"] &&
		    g_weather == [snapshot[@"weather"] intValue]) {
			fixed(@"skylight", &g_pbr.dome, sizeof(g_pbr.dome));
			if (snapshot[@"skyMesh"] && !g_pbr.sky_count) {
				NSData *mesh = blob(@"skyMesh");

				require(mesh.length <= sizeof(g_pbr.sky_mesh) &&
						!(mesh.length %
						  (60 *
						   sizeof(struct sky_vertex))),
					@"sky mesh");
				memcpy(g_pbr.sky_mesh, mesh.bytes, mesh.length);
				g_pbr.sky_count =
					mesh.length / sizeof(struct sky_vertex);
			}
			g_pbr.sky_at = g_serial;
			g_pbr.sky_target = g_rt;
		}
		if (use_sky)
			for (NSUInteger k = 0; k < nbefore; k++)
				gfx_draw(&extras[k]);
		require(gfx_world_draw(&world), @"world draw");
		if (studio_debug)
			return;
		if (use_sky)
			for (NSUInteger k = nbefore; k < nextras; k++)
				gfx_draw(&extras[k]);
		gfx_scene_done(color, &scene);
	}
}

static void write_image(NSData *pixels, NSString *file)
{
	NSBitmapImageRep *image = [[NSBitmapImageRep alloc]
		initWithBitmapDataPlanes:NULL
			      pixelsWide:width
			      pixelsHigh:height
			   bitsPerSample:8
			 samplesPerPixel:3
				hasAlpha:NO
				isPlanar:NO
			  colorSpaceName:NSDeviceRGBColorSpace
			     bytesPerRow:width * 3
			    bitsPerPixel:24];
	uint8_t *out = image.bitmapData;
	const __fp16 *half = pixels.bytes;
	const uint8_t *bytes = pixels.bytes;
	uint32_t n = width * height;
	int hdr = pixels.length == n * 8;

	require(out && (hdr || pixels.length == n * 4), @"pixels");
	for (uint32_t i = 0; i < n; i++)
		for (int k = 0; k < 3; k++)
			*out++ = hdr ? (uint8_t)(.5f +
						 255 * fminf(1,
							     fmaxf(0,
								   half[i * 4 +
									k]))) :
				       bytes[i * 4 + 2 - k];
	NSData *png = [image representationUsingType:NSBitmapImageFileTypePNG
					  properties:@{}];

	require([png writeToFile:file atomically:YES], file);
	[image release];
}

#include "live.inc"

static double number(const char *value, double lo, double hi);

static void render_route(NSString *path, NSString *folder, int frames, int mode,
			 int wind_only)
{
	NSString *csv = [NSString stringWithContentsOfFile:path
						  encoding:NSUTF8StringEncoding
						     error:NULL];
	NSArray *rows = [csv componentsSeparatedByCharactersInSet:
				     NSCharacterSet.newlineCharacterSet];
	NSFileManager *fm = NSFileManager.defaultManager;
	uint32_t count = 0;
	double start = CACurrentMediaTime();

	require(csv.length && ![fm fileExistsAtPath:folder] &&
			[fm createDirectoryAtPath:folder
				withIntermediateDirectories:NO
						 attributes:nil
						      error:NULL],
		@"route and new output folder");
	for (NSString *row in rows) {
		if (!row.length || [row hasPrefix:@"#"])
			continue;
		@autoreleasepool {
			NSString *name = [NSString
				stringWithFormat:@"%04u.png", count++];
			NSString *file =
				[folder stringByAppendingPathComponent:name];

			/* Match a fresh replay without rebuilding the zone. */
			if (!standalone && count > 1) {
				studio_pose_start = g_serial - 1;
				g_cam_seen = 0;
				g_gi.clear = g_gi.warm = 1;
				g_gi.phase = g_gi.seed = 0;
				g_gi.updated = 0;
				g_ao.frame = g_ao.made = 0;
				g_post.sh_serial = 0;
				g_fx.prev_serial = g_fx.gih_serial = 0;
			}
			if (wind_only) {
				wind = number(row.UTF8String, 0, 3600);
			} else {
				set_eye(row);
				/* Preserve the captured sun and shadow maps. */
				if (hour >= 0)
					relight(hour);
			}
			studio_debug = 0;
			settle(frames - 1);
			studio_debug = mode;
			draw_scene(frames == 1);
			write_image(studio_pixels(color), file);
			gfx_present(NULL);
		}
	}
	require(count > 0, @"nonempty camera route");
	printf("Saved %u views in %.3f s\n", count,
	       CACurrentMediaTime() - start);
}

/*
 * Merge command buffer intervals across frames. Bounce light can overlap
 * the previous frame and a slow CPU can leave gaps between submissions.
 */
static struct {
	dispatch_group_t pending;
	uint64_t (*iv)[2];
	uint32_t count, capacity;
} studio_gpu;

static void studio_time(id<MTLCommandBuffer> cb)
{
	if (!studio_gpu.pending || !cb)
		return;
	uint32_t i = studio_gpu.count++;

	if (i >= studio_gpu.capacity)
		return;
	uint64_t *interval = studio_gpu.iv[i];
	dispatch_group_t group = studio_gpu.pending;

	dispatch_group_enter(group);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		if (done.status == MTLCommandBufferStatusCompleted) {
			interval[0] = (uint64_t)(done.GPUStartTime * 1e9);
			interval[1] = (uint64_t)(done.GPUEndTime * 1e9);
		}
		dispatch_group_leave(group);
	}];
}

static void studio_report_gpu(uint32_t frames)
{
	uint32_t n = studio_gpu.count;
	uint64_t (*iv)[2] = studio_gpu.iv, busy = 0;
	int valid = n >= frames && n <= studio_gpu.capacity;

	dispatch_group_wait(studio_gpu.pending, DISPATCH_TIME_FOREVER);
	dispatch_release(studio_gpu.pending);
	studio_gpu.pending = NULL;
	for (uint32_t i = 0; valid && i < n; i++)
		valid = iv[i][0] && iv[i][1] > iv[i][0];
	if (valid) {
		uint32_t merged = iv_merge(iv, n);

		for (uint32_t i = 0; i < merged; i++)
			busy += iv[i][1] - iv[i][0];
		printf("GPU busy %.4f ms/frame over %u buffers\n",
		       (double)busy / 1e6 / frames, n);
	} else {
		fprintf(stderr, "GPU timing unavailable\n");
	}
	free(iv);
	studio_gpu.iv = NULL;
}

static void usage(void)
{
	fprintf(stderr,
		"scene-studio SCENE OUTPUT.png [--window] [--reference=FILE]\n"
		"  [--debug=0..7] [--inspect=x,y] [--camera=x,y,z,heading,pitch]\n"
		"  [--hour=0..24] [--weather=ID] [--fog=N] [--wind=SECONDS] [--frames=N]\n"
		"  [--shader=FILE] [--watch=FILE] [--benchmark=N] [--draw-ids]\n"
		"scene-studio SCENE NEW_FOLDER --route=FILE [--frames=N] [--draw-ids]\n"
		"scene-studio SCENE NEW_FOLDER --wind-route=FILE [--frames=N]\n"
		"scene-studio --export-shader FILE\n");
}

static double number(const char *value, double lo, double hi)
{
	char *end;
	double n = strtod(value, &end);

	require(*value && !*end && n >= lo && n <= hi, @(value));
	return n;
}

static int run_studio(int argc, char **argv)
{
	double start = CACurrentMediaTime();
	NSString *reference = nil, *camera = nil, *route = nil;
	const char *pick = NULL;
	int interactive = 0, limit = 0, frames = 16, bench = 0;
	int mode = 0, weather = -1, ids = 0;
	int wind_only = 0;
	float fog = -1;
	float sun = -1, clock = -1;
	SDL_Window *window = NULL;

	if (argc == 3 && !strcmp(argv[1], "--export-shader")) {
		NSData *src = [NSData dataWithBytes:WORLD_MSL
					     length:strlen(WORLD_MSL)];

		require([src writeToFile:@(argv[2])
				 options:NSDataWritingWithoutOverwriting
				   error:NULL],
			@"new shader path");
		return 0;
	}
	if (argc < 3) {
		usage();
		return 2;
	}
	for (int i = 3; i < argc; i++) {
		const char *arg = argv[i];

		if (!strcmp(arg, "--window"))
			interactive = 1;
		else if (!strncmp(arg, "--window-frames=", 16))
			limit = number(arg + 16, 1, 100000);
		else if (!strncmp(arg, "--frames=", 9))
			frames = number(arg + 9, 1, 4096);
		else if (!strncmp(arg, "--debug=", 8))
			mode = number(arg + 8, 0, 7);
		else if (!strncmp(arg, "--hour=", 7))
			sun = number(arg + 7, 0, 24);
		else if (!strncmp(arg, "--wind=", 7))
			clock = number(arg + 7, 0, 3600);
		else if (!strncmp(arg, "--fog=", 6))
			fog = number(arg + 6, 0, 100);
		else if (!strncmp(arg, "--weather=", 10))
			weather = number(arg + 10, 0, 255);
		else if (!strncmp(arg, "--benchmark=", 12))
			bench = number(arg + 12, 1, 10000);
		else if (!strncmp(arg, "--route=", 8) ||
			 !strncmp(arg, "--wind-route=", 13)) {
			require(!route, @"one route per run");
			wind_only = arg[2] == 'w';
			route = @(arg + (wind_only ? 13 : 8));
		} else if (!strcmp(arg, "--draw-ids"))
			ids = 1;
		else if (!strncmp(arg, "--camera=", 9))
			camera = @(arg + 9);
		else if (!strncmp(arg, "--inspect=", 10))
			pick = arg + 10;
		else if (!strncmp(arg, "--shader=", 9))
			shader_path = @(arg + 9);
		else if (!strncmp(arg, "--watch=", 8))
			watch_path = @(arg + 8);
		else if (!strncmp(arg, "--reference=", 12))
			reference = @(arg + 12);
		else {
			usage();
			return 2;
		}
	}
	NSString *file = @(argv[2]);

	if (!route)
		require([file.pathExtension.lowercaseString isEqual:@"png"] &&
				(!reference ||
				 ([reference.pathExtension.lowercaseString
					  isEqual:@"png"] &&
				  ![file isEqual:reference])),
			@"PNG output paths");
	snapshot = [NSDictionary dictionaryWithContentsOfFile:@(argv[1])];
	require([snapshot[@"version"] intValue] == STUDIO_VERSION,
		@"scene version");
	standalone = snapshot[@"placements"] != nil;
	require(!route || (!camera && !reference && !pick && !bench &&
			   !interactive && (!wind_only || clock < 0)),
		@"route options");
	require(!standalone || !reference, @"DAT has no client reference");
	setenv("FFXI_PBR_SYNC", "1", 1);
	setenv("FFXI_FX_FILE", "/dev/null", 1);
	if (interactive) {
		require(SDL_Init(SDL_INIT_VIDEO), @"SDL");
		window = SDL_CreateWindow("Scene Studio", 1280, 720,
					  gfx_window_flags());
		require(window != NULL, @"window");
	}
	gfx_set_sync_pipelines(1);
	require(gfx_init(window, 1), @"Metal");
	if (ids) {
		/* Pack replacements can change the order of the draws. */
		require(!mode && !g_pbr.on && !interactive && !bench &&
				!shader_path && !pick,
			@"unmodified draw ID pass");
		mode = 8;
	}
	resources();
	if (standalone)
		load_zone();
	else {
		load_snapshot();
		reset_view();
	}
	load_extras();
	prepare();
	if (camera)
		set_eye(camera);
	if (sun >= 0 || standalone)
		relight(sun < 0 ? 12 : sun);
	if (fog >= 0)
		g_fxs.fog_density = fog;
	if (weather >= 0)
		gfx_set_weather(weather);
	if (clock >= 0)
		wind = clock;
	if (shader_path) {
		shader_stamp = stamp(shader_path);
		require(world_init() && reload_shader(), @"shader");
	}
	material_stamp = stamp(watch_path);
	double ready = CACurrentMediaTime();

	if (route) {
		render_route(route, file, frames, mode, wind_only);
		goto done;
	}
	settle(frames - 1);
	studio_debug = mode;
	draw_scene(frames == 1);
	NSData *pixels = studio_pixels(color);
	double done = CACurrentMediaTime();

	write_image(pixels, file);
	if (reference)
		write_image(blob(@"reference"), reference);
	printf("Loaded %.3f s, rendered %.3f s, saved %.3f s\n", ready - start,
	       done - ready, CACurrentMediaTime() - done);
	gfx_present(NULL);
	if (pick) {
		uint32_t x, y;
		char tail;

		require(sscanf(pick, "%u,%u%c", &x, &y, &tail) == 2, @"x,y");
		printf("%s\n", inspect_pixel(x, y).UTF8String);
	}
	if (bench) {
		id<MTLCommandBuffer> start_fence = [g_queue commandBuffer];

		[start_fence commit];
		[start_fence waitUntilCompleted];
		studio_gpu.capacity = GT_IV * bench;
		studio_gpu.iv =
			calloc(studio_gpu.capacity, sizeof(*studio_gpu.iv));
		require(studio_gpu.iv != NULL, @"GPU timing");
		studio_gpu.pending = dispatch_group_create();
		double t = CACurrentMediaTime();

		for (int i = 0; i < bench; i++) {
			draw_scene(0);
			gfx_present(NULL);
		}
		id<MTLCommandBuffer> fence = [g_queue commandBuffer];

		[fence commit];
		[fence waitUntilCompleted];
		printf("Offscreen %.4f ms/frame over %d frames\n",
		       (CACurrentMediaTime() - t) * 1000 / bench, bench);
		studio_report_gpu(bench);
		printf("Metal allocated %.3f MB\n",
		       (double)g_dev.currentAllocatedSize / 1e6);
	}
	fflush(stdout);
	if (window)
		viewer(window, file, limit);
done:
	[backdrop release];
	[backdrop_depth release];
	metal_pbr_shutdown();
	free(extras);
	free(buffers);
	free(textures);
	return gfx_failures() != 0;
}

int main(int argc, char **argv)
{
	@autoreleasepool {
		@try {
			return run_studio(argc, argv);
		} @catch (NSException *exception) {
			fprintf(stderr, "Scene error %s\n",
				exception.reason.UTF8String);
			return 1;
		}
	}
}
