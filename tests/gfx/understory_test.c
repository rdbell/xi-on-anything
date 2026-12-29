/*
 * Check the light under Yuhtunga's canopy on Metal, without game data.
 *
 * A sheet covers the ground and a character stands beneath it. Run once with
 * FFXI_CANOPY_LIGHT=0 and once with 1. studio_understory_test.py builds it.
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../runtime/portable/gfx/gfx_pbr_pack.h"
#include "../../runtime/portable/gfx/gfx_understory.h"

#define SIZE 32

struct vertex {
	float pos[3], nrm[3];
	uint32_t color;
	float uv[2];
};

static const uint32_t view[6] = { 0, 0, SIZE, SIZE, 0, 0x3f800000 };
static GfxTex *target, *depth, *white, *leaf;
static GfxBuf *quad, *body, *body_uv, *body_index;

static void identity(float *m)
{
	memset(m, 0, 64);
	m[0] = m[5] = m[10] = m[15] = 1;
}

/* Up is -Y. Look down on the ground from Y = -10. */
static void look_down(float *m, float reach)
{
	memset(m, 0, 64);
	m[0] = m[9] = 1 / reach;
	m[6] = 1 / 12.f;
	m[14] = 10 / 12.f;
	m[15] = 1;
}

static void create(void)
{
	const uint32_t grey = 0xff808080, blade = 0x200000ff;
	const uint16_t order[] = { 0, 1, 2, 3 };
	struct vertex v[4] = { 0 };
	GfxCharVertex c[4] = { 0 };
	float uv[8] = { 0 };

	for (int i = 0; i < 4; i++) {
		v[i].pos[0] = i & 1 ? 1 : -1;
		v[i].pos[2] = i & 2 ? 1 : -1;
		v[i].nrm[1] = -1;
		v[i].color = 0xffffffff;
		memcpy(c[i].a, v[i].pos, 12);
		c[i].a[3] = 1;
		c[i].na[1] = -1;
	}
	target = gfx_tex_create(GFX_TEX_2D, 21, SIZE, SIZE, 1, GFX_USE_RT);
	depth = gfx_tex_create(GFX_TEX_2D, 75, SIZE, SIZE, 1, GFX_USE_DEPTH);
	white = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(white, 0, 0, &grey, 4);
	leaf = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(leaf, 0, 0, &blade, 4);
	quad = gfx_buf_create(sizeof(v));
	gfx_buf_upload(quad, v, sizeof(v));
	body = gfx_buf_create(sizeof(c));
	gfx_buf_upload(body, c, sizeof(c));
	body_uv = gfx_buf_create(sizeof(uv));
	gfx_buf_upload(body_uv, uv, sizeof(uv));
	body_index = gfx_buf_create(sizeof(order));
	gfx_buf_upload(body_index, order, sizeof(order));
	gfx_set_targets(target, 0, 0, depth);
}

/* Return the surface's brightness under the character and in the open. */
static void draw(const GfxWorldInst *light, float slant, GfxTex *tex,
		 const GfxWorldLight *lamp, int out[2])
{
	uint32_t pixels[SIZE * SIZE];
	float sheet[16], bone[16];
	GfxWorldInst ground = *light;
	GfxWorldItem item = { .vb = quad,
			      .tex = tex,
			      .count = 2,
			      .prim = GFX_TRIANGLESTRIP,
			      .flags = GFX_WORLD_TWOSIDED };
	GfxWorldFrame f = { .mode = 2,
			    .inst = &ground,
			    .ninst = 1,
			    .item = &item,
			    .nitem = 1,
			    .light = lamp,
			    .nlight = !!lamp };
	GfxCharState state = { 0 };
	GfxCharItem actor = { .vb = body,
			      .uv = body_uv,
			      .ib = body_index,
			      .index_size = 2,
			      .count = 2,
			      .prim = GFX_TRIANGLESTRIP,
			      .tex = white,
			      .nbones = 1 };
	GfxCharFrame chars = { .palette = bone,
			       .nbones = 1,
			       .state = &state,
			       .nstate = 1,
			       .item = &actor,
			       .nitem = 1 };
	GfxShadowFrame sh = { .size = 512,
			      .ncascades = 1,
			      .nchar = 1,
			      .strength = 1,
			      .soft = 1,
			      .redraw_mask = 1,
			      .world = sheet,
			      .nworld = 1,
			      .item = &item,
			      .nitem = 1,
			      .chars = &chars };

	identity(ground.world);
	identity(ground.world_inv);
	ground.world[0] = ground.world[10] = 8;
	ground.world_inv[0] = ground.world_inv[10] = .125f;
	identity(sheet);
	sheet[0] = sheet[10] = 9;
	sheet[13] = -6;
	identity(bone);
	bone[0] = bone[10] = 2;
	bone[13] = -1;
	identity(state.world);
	for (int i = 0; i < 4; i++)
		state.tfactor[i] = .5f;
	memcpy(chars.vp, view, sizeof(view));
	identity(f.view);
	look_down(f.proj, 8);
	memcpy(f.view_proj, f.proj, sizeof(f.proj));
	memcpy(state.wvp, f.proj, sizeof(f.proj));
	memcpy(f.vp, view, sizeof(view));
	f.pixel[0] = f.pixel[1] = 1.f / SIZE;
	look_down(sh.c[0].lmat, 10);
	sh.c[0].radius = 40;
	sh.c[0].texel = 20.f / sh.size;
	sh.c[0].depth = 12;
	sh.c[0].valid = 1;
	sh.dir[0] = slant;
	sh.dir[1] = -sqrtf(1 - slant * slant);
	sh.dir[3] = 1;
	sh.sdir[1] = -1;
	sh.sdir[3] = 1;
	/* The character's map is read one frame after it is drawn. */
	for (int i = 0; i < 3; i++) {
		gfx_clear(0, NULL, 3, 0xff000000, 1, 0, view);
		gfx_shadow_begin(&sh);
		assert(gfx_world_draw(&f));
		gfx_tex_read(target, 0, 0, pixels, SIZE * 4);
		gfx_present(NULL);
	}
	gfx_shadow_begin(NULL);
	out[0] = (pixels[SIZE * SIZE / 2 + SIZE / 2] >> 8) & 255;
	out[1] = (pixels[SIZE * 4 + 4] >> 8) & 255;
	printf("slant %.2f, under %d, open %d\n", slant, out[0], out[1]);
}

static void render(const GfxWorldInst *light, float slant, int out[2])
{
	draw(light, slant, white, NULL, out);
}

static GfxWorldInst understory(void)
{
	GfxWorldInst w = { .sun_dir = { 5e-4f, -1, 0, 1 },
			   .sun_col = { .8f, .8f, .8f, 1 },
			   .fog = { 0, 198, 0, 1 } };

	memset(w.light, -1, sizeof(w.light));
	return w;
}

static void check_tag(void)
{
	GfxWorldInst w = understory();

	assert(understory_light(123, &w));
	assert(!understory_light(104, &w));
	w.fog[1] = 396; /* twice the draw distance */
	assert(understory_light(123, &w));
	w = understory();
	w.sun_dir[0] = .0523f; /* turned 3 degrees with the sky */
	w.sun_dir[1] = -.9986f;
	assert(understory_light(123, &w));
	w = understory();
	w.fog[3] = 0; /* the open sun overhead, in cloud and in rain */
	w.fog[1] = 252.5f;
	assert(!understory_light(123, &w));
	w.fog[1] = 99;
	assert(!understory_light(123, &w));
	w = understory();
	w.sun_dir[3] = 0;
	assert(!understory_light(123, &w));
}

/* Weather and draw distance move the fog. Neither may move the shadow. */
static void check_weather(int on, int lit)
{
	static const float ends[] = { 99, 198, 252.5f, 549.5f };
	static const float scales[] = { .5f, 1, 2, 6 };
	GfxWorldInst w = understory();
	int fixed[2], moving[2];

	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 4; j++) {
			w.fog[1] = ends[i] * scales[j];
			w.fog[3] = 1;
			render(&w, 0, fixed);
			w.fog[3] = 0;
			render(&w, 0, moving);
			assert(moving[1] < 20 && fixed[0] < 20);
			assert(on ? fixed[1] == lit : fixed[1] == moving[1]);
		}
	}
}

/* The surface is one unit away, at the start of the fog and then its end. */
static void check_fog(int on, int lit)
{
	GfxWorldInst w = understory();
	int px[2];

	w.fog[2] = 1;
	w.fog_col[1] = .5f;
	for (int fixed = 0; fixed < 2; fixed++) {
		w.fog[3] = fixed;
		w.fog[0] = 1;
		w.fog[1] = 2;
		render(&w, 0, px);
		assert(on && fixed ? px[1] == lit : px[1] < 20);
		w.fog[0] = 0;
		w.fog[1] = 1;
		render(&w, 0, px);
		assert(abs(px[0] - 128) < 2 && px[0] == px[1]);
	}
}

/* A faint lamp must not let the sun through a leaf in the shade. */
static void check_leaf(int on)
{
	const GfxWorldLight lamp = { .pos = { 0, -3, 0, 40 },
				     .diffuse = { .02f, .02f, .02f },
				     .att = { 1 } };
	GfxWorldInst w = understory();

	for (int i = 0; i < 2; i++) {
		int plain[2], lamplit[2];

		w.light[0] = -1;
		draw(&w, i * .85f, leaf, NULL, plain);
		w.light[0] = 0;
		draw(&w, i * .85f, leaf, &lamp, lamplit);
		if (on)
			assert(abs(lamplit[1] - plain[1]) < 8);
	}
}

int main(void)
{
	const char *env = getenv("FFXI_CANOPY_LIGHT");
	int on = env && atoi(env);
	GfxWorldInst w = understory();
	int noon[2], late[2], sky[2], city[2], plain[2];

	check_tag();
	setenv("FFXI_FX_FILE", "/dev/null", 1);
	gfx_set_sync_pipelines(1);
	assert(gfx_init(NULL, 1));
	gfx_fx_set("scene", 2);
	gfx_fx_set("scene_shadows", 1);
	create();

	gfx_pbr_pack_set_zone(123);
	render(&w, 0, noon);
	render(&w, .85f, late);
	w.fog[3] = 0;
	render(&w, 0, sky);
	w.fog[3] = 1;
	gfx_pbr_pack_set_zone(235);
	render(&w, 0, city);
	w.fog[3] = 0;
	render(&w, 0, plain);
	assert(!memcmp(city, plain, sizeof(city)));

	assert(late[0] > 150 && late[1] > 150);
	assert(sky[1] < 20 && city[1] < 20);
	assert(on ? noon[1] == late[1] : noon[1] < 20);
	assert(noon[0] < 20);

	gfx_pbr_pack_set_zone(123);
	check_weather(on, late[1]);
	check_fog(on, late[1]);
	check_leaf(on);
	puts("Understory light passed.");
	return 0;
}
