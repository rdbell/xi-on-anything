/* Compile edits against every active world pipeline before swapping. */
static NSString *shader_path, *watch_path;
static uint64_t shader_stamp, material_stamp;
static const char *modes[] = { "Lit",	  "Normals", "Roughness", "Depth",
			       "Shadows", "Bounce",  "Coverage",  "Albedo" };

static uint64_t stamp(NSString *path)
{
	struct stat st;

	if (!path || stat(path.fileSystemRepresentation, &st))
		return 0;
	return st.st_mtimespec.tv_sec * 1000000000ULL + st.st_mtimespec.tv_nsec;
}

static int reload_shader(void)
{
	NSError *err = nil;
	NSString *src = [NSString stringWithContentsOfFile:shader_path
						  encoding:NSUTF8StringEncoding
						     error:&err];
	id<MTLLibrary> lib =
		src ? [g_dev newLibraryWithSource:src options:nil error:&err] :
		      nil;

	if (!lib) {
		fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
		return 0;
	}
	id<MTLLibrary> old = g_world.lib;
	ScenePipe next[128] = { 0 };
	int ok = 1;

	g_world.lib = lib;
	for (uint32_t i = 0; i < g_world.npipe; i++) {
		next[i].key = g_world.pipe[i].key;
		world_start(&next[i]);
		if (atomic_load(&next[i].p) == PIPE_FAILED) {
			ok = 0;
			break;
		}
	}
	for (uint32_t i = 0; i < g_world.npipe; i++) {
		void *p = atomic_load(&next[i].p);

		if (ok)
			p = atomic_exchange(&g_world.pipe[i].p, p);
		if (p && p != PIPE_FAILED)
			[(id)p release];
	}
	if (ok)
		[old release];
	else {
		[lib release];
		g_world.lib = old;
	}
	return ok;
}

static int edit_material(void)
{
	const char *name = watch_path.lastPathComponent.UTF8String;
	unsigned long long hash, mesh = 0;
	int end = 0;

	if (!name)
		return 0;
	if (sscanf(name, "%16llx-%16llx.mat%n", &hash, &mesh, &end) != 2 ||
	    end != 37 || name[end]) {
		mesh = 0;
		end = 0;
		if (sscanf(name, "%16llx.mat%n", &hash, &end) != 1 ||
		    end != 20 || name[end])
			return 0;
	}
	struct metal_mat_entry *e = pbr_entry(gfx_pbr_pack_match(hash, mesh));

	return e && e->mat.params.flags &&
	       gfx_pbr_pack_edit(e->source, watch_path.fileSystemRepresentation,
				 &e->mat.params);
}

static void reload_materials(void)
{
	submit(1);
	for (GfxBuf *b = g_live_buf; b; b = b->live_next)
		canopy_release(&b->canopy);
	gfx_gi_zone(NULL);
	metal_pbr_shutdown();
	metal_pbr_init();
	rebuild_zone();
}

static void settle(int frames)
{
	for (int i = 0; i < frames; i++) {
		draw_scene(!i);
		gfx_present(NULL);
	}
}

/* The material can replace the mesh, so resolve the hit in draw order. */
static NSString *inspect_pixel(uint32_t x, uint32_t y)
{
	require(x < width && y < height, @"pixel");
	uint32_t mode = studio_debug;

	studio_debug = 8;
	draw_scene(0);
	NSData *data = studio_pixels(color);
	uint32_t i = (y * width + x) * 4;
	const __fp16 *p = data.bytes;
	const uint8_t *b = data.bytes;

	if (data.length == width * height * 8)
		studio_pick = lroundf(p[i] * 255) |
			      (lroundf(p[i + 1] * 255) << 8) |
			      (lroundf(p[i + 2] * 255) << 16);
	else
		studio_pick = b[i + 2] | b[i + 1] << 8 | b[i] << 16;
	gfx_present(NULL);
	studio_debug = mode;
	if (!studio_pick)
		return @"No world surface";
	memset(&studio_hit, 0, sizeof(studio_hit));
	draw_scene(0);
	gfx_present(NULL);
	studio_pick = 0;
	GfxWorldItem *it = &studio_hit;

	if (!it->tex)
		return @"No material";
	uint64_t hash = it->tex->pbr_hash;
	NSString *name = it->inst < [snapshot[@"names"] count] ?
				 snapshot[@"names"][it->inst] :
				 @"World";

	return [NSString
		stringWithFormat:
			@"%@ · mesh %016llx · texture %016llx · %ux%u · %@",
			name, it->mesh_hash, hash, it->tex->w, it->tex->h,
			gfx_pbr_pack_match(hash, it->mesh_hash) ? @"Pack" :
								  @"Original"];
}

static void move_eye(float dt)
{
	const bool *key = SDL_GetKeyboardState(NULL);
	float right = key[SDL_SCANCODE_D] - key[SDL_SCANCODE_A];
	float forward = key[SDL_SCANCODE_W] - key[SDL_SCANCODE_S];
	float down = key[SDL_SCANCODE_Q] - key[SDL_SCANCODE_E];
	float step = dt * (key[SDL_SCANCODE_LSHIFT] ? 18 : 4);

	if (!right && !forward && !down)
		return;
	eye.x += step * (camera_matrix[0] * right - camera_matrix[8] * forward);
	eye.y += step * (down - camera_matrix[9] * forward);
	eye.z +=
		step * (camera_matrix[2] * right - camera_matrix[10] * forward);
	look();
}

static void present_reference(id<MTLBuffer> ref, float split)
{
	if (!ref || split <= 0)
		return;
	flush_pass();
	id<MTLBlitCommandEncoder> blit = blit_enc(cmd());

	[blit copyFromBuffer:ref
		       sourceOffset:0
		  sourceBytesPerRow:ref.length / height
		sourceBytesPerImage:ref.length
			 sourceSize:MTLSizeMake(MAX(1, width * split), height,
						1)
			  toTexture:color->tex
		   destinationSlice:0
		   destinationLevel:0
		  destinationOrigin:MTLOriginMake(0, 0, 0)];
	[blit endEncoding];
}

static void viewer(SDL_Window *window, NSString *file, int limit)
{
	double last = CACurrentMediaTime(), poll = last;
	int play = 0, reload = 0, save = 0, frames = 0;
	float split = 0;
	NSData *data = standalone ? studio_pixels(color) : blob(@"reference");

	require(data.length ==
			width * height *
				(color->tex.pixelFormat ==
						 MTLPixelFormatRGBA16Float ?
					 8 :
					 4),
		@"reference dimensions");
	id<MTLBuffer> ref = [g_dev
		newBufferWithBytes:data.bytes
			    length:data.length
			   options:MTLResourceStorageModeShared];

	fprintf(stderr, "Right drag to look, WASD to move, Q/E down/up, "
			"left click to inspect, Tab to compare, 0-7 to debug, "
			"R reload, P save, Home reset, Esc exit\n");
	while (!limit || frames++ < limit) {
		@autoreleasepool {
			SDL_Event event;
			int w, h;
			double now = CACurrentMediaTime();
			float dt = fmin(now - last, .1);

			last = now;
			SDL_GetWindowSize(window, &w, &h);
			if (!w || !h) {
				SDL_Delay(10);
				continue;
			}
			while (SDL_PollEvent(&event)) {
				if (event.type == SDL_EVENT_QUIT ||
				    event.type ==
					    SDL_EVENT_WINDOW_CLOSE_REQUESTED)
					goto end;
				if (event.type == SDL_EVENT_MOUSE_MOTION &&
				    event.motion.state & SDL_BUTTON_RMASK) {
					eye.heading += event.motion.xrel * .08f;
					float y = event.motion.yrel * .12f;

					eye.pitch = fminf(
						89, fmaxf(-89, eye.pitch + y));
					look();
				}
				if (event.type == SDL_EVENT_MOUSE_MOTION &&
				    event.motion.state & SDL_BUTTON_LMASK &&
				    split)
					split = fminf(
						1, fmaxf(.001f,
							 event.motion.x / w));
				if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
				    event.button.x >= 0 && event.button.x < w &&
				    event.button.y >= 0 && event.button.y < h &&
				    event.button.button == SDL_BUTTON_LEFT &&
				    !split) {
					NSString *hit = inspect_pixel(
						event.button.x * width / w,
						event.button.y * height / h);

					SDL_SetWindowTitle(window,
							   hit.UTF8String);
					printf("%s\n", hit.UTF8String);
				}
				if (event.type != SDL_EVENT_KEY_DOWN ||
				    event.key.repeat)
					continue;
				SDL_Keycode key = event.key.key;

				if (key == SDLK_ESCAPE)
					goto end;
				if (key == SDLK_R)
					reload = 1;
				if (key == SDLK_SPACE)
					play = !play;
				if (key == SDLK_MINUS)
					g_fxs.fog_density *= .8f;
				if (key == SDLK_EQUALS)
					g_fxs.fog_density *= 1.25f;
				if (key == SDLK_F)
					g_fxs.fog_modern = !g_fxs.fog_modern;
				if (key == SDLK_P)
					save = 1;
				if (key == SDLK_TAB)
					split = split ? 0 : .5f;
				if (key == SDLK_HOME)
					reset_view();
				if (key == SDLK_LEFTBRACKET ||
				    key == SDLK_RIGHTBRACKET) {
					float step = key == SDLK_LEFTBRACKET ?
							     -1 :
							     1;

					relight(fmodf((hour < 0 ? 12 : hour) +
							      step + 24,
						      24));
					draw_scene(1);
					gfx_present(NULL);
				}
				if (key >= SDLK_0 && key <= SDLK_7) {
					studio_debug = key - SDLK_0;
					SDL_SetWindowTitle(window,
							   modes[studio_debug]);
				}
			}
			if (now >= poll || reload) {
				poll = now + 1. / 30;
				uint64_t material = stamp(watch_path);
				uint64_t shader = stamp(shader_path);

				if (reload ||
				    (material && material != material_stamp)) {
					material_stamp = material;
					double start = CACurrentMediaTime();
					int edit = !reload && edit_material();

					if (!edit) {
						reload_materials();
						settle(3);
					}
					fprintf(stderr, "%s reload %.1f ms\n",
						edit ? "Material" : "Pack",
						1000 * (CACurrentMediaTime() -
							start));
					SDL_SetWindowTitle(
						window, "Materials reloaded");
				}
				if (shader &&
				    (reload || shader != shader_stamp)) {
					shader_stamp = shader;
					double start = CACurrentMediaTime();
					int ok = reload_shader();
					const char *status =
						ok ? "Shader reloaded" :
						     "Shader failed, see terminal";

					fprintf(stderr, "%s %.1f ms\n", status,
						1000 * (CACurrentMediaTime() -
							start));
					SDL_SetWindowTitle(window, status);
				}
				reload = 0;
			}
			if (play)
				wind += dt;
			move_eye(dt);
			draw_scene(0);
			if (save || (limit && frames == limit)) {
				write_image(studio_pixels(color), file);
				printf("Saved %s --camera=%.6f,%.6f,%.6f,%.6f,%.6f\n",
				       file.UTF8String, eye.x, eye.y, eye.z,
				       eye.heading, eye.pitch);
				save = 0;
			}
			present_reference(ref, split);
			gfx_present(color);
		}
	}
end:
	[ref release];
}
