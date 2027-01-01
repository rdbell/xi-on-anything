/* The camera uses game coordinates. Positive Y points down. */
struct camera {
	float x, y, z, heading, pitch;
};

static struct camera eye;
static int moved, standalone;
static float hour = -1;
static float camera_matrix[16];

static void look(void)
{
	float yaw = eye.heading * M_PI / 128;
	float tilt = eye.pitch * M_PI / 180;
	float c = cosf(yaw), s = sinf(yaw), p = sinf(tilt), q = cosf(tilt);
	float matrix[16] = { -s,     0,	 -c,	0, c * p, -q,	 -s * p, 0,
			     -c * q, -p, s * q, 0, eye.x, eye.y, eye.z,	 1 };

	memcpy(camera_matrix, matrix, sizeof(matrix));
	require(gfx_mat_inverse(world.view, matrix), @"camera");
	gfx_mat_mul(world.view_proj, world.view, world.proj);
	memcpy(scene.view, world.view, 64);
	memcpy(bounce.cam, matrix + 12, 12);
	memcpy(studio_shadow.cam, matrix + 12, 12);
	moved = 1;
}

static void set_eye(NSString *value)
{
	char tail;
	int n = sscanf(value.UTF8String, "%f,%f,%f,%f,%f%c", &eye.x, &eye.y,
		       &eye.z, &eye.heading, &eye.pitch, &tail);

	require(n == 5 && isfinite(eye.x) && isfinite(eye.y) &&
			isfinite(eye.z) && isfinite(eye.heading) &&
			fabsf(eye.pitch) <= 90,
		@"x,y,z,heading,pitch");
	look();
}

static void reset_view(void)
{
	if (standalone) {
		set_eye(snapshot[@"camera"]);
		return;
	}
	fixed(@"world", &world, offsetof(GfxWorldFrame, inst));
	fixed(@"scene", &scene, sizeof(scene));
	require(gfx_mat_inverse(camera_matrix, world.view), @"camera");
	const float *m = camera_matrix;

	eye = (struct camera){ m[12], m[13], m[14],
			       atan2f(m[10], -m[8]) * 128 / M_PI,
			       -asinf(fminf(1, fmaxf(-1, m[9]))) * 180 / M_PI };
	memcpy(bounce.cam, m + 12, 12);
	memcpy(studio_shadow.cam, m + 12, 12);
	moved = 0;
}

/* The DAT has no live sky state. Fit a preview sun to the local view. */
static void relight(float h)
{
	float a = (h - 12) * M_PI / 12;
	float day = fmaxf(0, cosf(a));
	float sun[4] = { sinf(a), -fabsf(cosf(a)), .16f, 1 };
	GfxShadowFrame *sh = &studio_shadow;
	GfxWorldInst *inst = (GfxWorldInst *)world.inst;

	hour = h;
	world.daylight = gfx_lamp_daylight(cosf(a));
	gfx_normalize3(sun);
	memcpy(bounce.sun_dir, sun, 16);
	memcpy(sh->dir, sun, 16);
	memcpy(sh->sdir, sun, 16);
	for (int k = 0; k < 3; k++) {
		bounce.sun_col[k] =
			.12f + sqrtf(day) * (.98f - k * .28f * (1 - day));
		bounce.ambient[k] = .12f + day * .36f + k * .025f;
	}
	memset(bounce.sun2_dir, 0, 16);
	memset(bounce.sun2_col, 0, 16);
	for (uint32_t i = 0; i < world.ninst; i++) {
		memcpy(inst[i].ambient, bounce.ambient, 16);
		memcpy(inst[i].sun_dir, sun, 16);
		memcpy(inst[i].sun_col, bounce.sun_col, 16);
		memset(inst[i].sun2_dir, 0, 16);
		memset(inst[i].sun2_col, 0, 16);
		inst[i].fog[3] = 0;
	}
	memcpy(scene.sun_color, bounce.sun_col, 16);
	memcpy(scene.ambient, bounce.ambient, 16);
	sun[3] = 0;
	gfx_xform4(scene.sun_dir, sun, world.view);
	scene.sun_dir[3] = 1;
	sh->size = 2048;
	sh->ncascades = 1;
	sh->redraw = 0;
	sh->redraw_mask = 1;
	sh->world = zone.world;
	sh->nworld = zone.nworld;
	sh->item = zone.item;
	sh->nitem = zone.nitem;
	sh->strength = .85f;
	sh->soft = 1;
	SunCascade fit;

	gfx_sun_fit(&scene, camera_matrix, sh->dir, .1f, 55, sh->size, &fit);
	memcpy(sh->c[0].lmat, fit.S, 64);
	memcpy(sh->c[0].sdir, sh->dir, 16);
	sh->c[0].valid = 1;
	sh->c[0].radius = 55;
	sh->c[0].texel = fit.texel;
	sh->c[0].depth = fit.range;
}

static void load_zone(void)
{
	geo_preview_lists = 1;
	width = 1920;
	height = 1080;
	world.vp[2] = width;
	world.vp[3] = height;
	world.vp[5] = 0x3f800000;
	world.pixel[0] = 1.f / width;
	world.pixel[1] = 1.f / height;
	world.mode = 2;
	world.alpha_ref = 96;
	world.proj[0] = .865f;
	world.proj[5] = 1.458f;
	world.proj[10] = -1.0002f;
	world.proj[11] = -1;
	world.proj[14] = -.10002f;
	memcpy(scene.proj, world.proj, 64);
	memcpy(scene.vp, world.vp, sizeof(world.vp));
	scene.fog[0] = 25;
	scene.fog[1] = 160;
	scene.fog[2] = 1;
	scene.fogcolor[0] = .45f;
	scene.fogcolor[1] = .55f;
	scene.fogcolor[2] = .68f;
	g_fxs.scene = 2;
	g_fxs.scene_hdr = g_fxs.tonemap = 1;
	g_fxs.scene_ao = g_fxs.scene_shadows = g_fxs.fog_modern = 1;
	g_fxs.scene_ao_q = 2;
	bounce.strength = 1;
	bounce.quality = 2;
	bounce.bounce = .5f;
	bounce.sky = .6f;
	zone.world = array_data(@"placements", 64, &zone.nworld);
	require(zone.nworld > 0, @"placements");
	world.ninst = zone.nworld;
	float *inv =
		[NSMutableData dataWithLength:zone.nworld * 64UL].mutableBytes;
	GfxWorldInst *inst =
		[NSMutableData dataWithLength:zone.nworld * sizeof(*inst)]
			.mutableBytes;

	zone.world_inv = inv;
	world.inst = inst;
	for (uint32_t i = 0; i < world.ninst; i++) {
		memcpy(inst[i].world, zone.world + 16 * i, 64);
		require(gfx_mat_inverse(inv + 16 * i, inst[i].world),
			@"placement");
		memcpy(inst[i].world_inv, inv + 16 * i, 64);
		memcpy(inst[i].fog, scene.fog, 16);
		memcpy(inst[i].fog_col, scene.fogcolor, 16);
		memset(inst[i].light, 0xff, sizeof(inst[i].light));
	}
	world.item = load_items(@"items", &world.nitem, world.ninst);
	zone.item = world.item;
	zone.nitem = [snapshot[@"opaque"] unsignedIntValue];
	require(zone.nitem && zone.nitem <= world.nitem, @"opaque draws");
	reset_view();
}
