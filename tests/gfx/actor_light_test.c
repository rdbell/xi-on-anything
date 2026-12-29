/*
 * Check a character's light under Yuhtunga's canopy on Metal, without game
 * data.
 *
 * A sheet stands between the sun and a flat character. The character goes
 * through gfx_chars_draw, so this runs the real actor shader. Run once with
 * FFXI_CANOPY_LIGHT=0 and once with 1, which must keep the light steady at
 * noon. studio_actor_light_test.py builds and runs it.
 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../runtime/portable/gfx.h"
#include "../../runtime/portable/gfx/gfx_pbr_pack.h"

#define SIZE 32
#define HOURS 6
#define TILTS 3

struct vertex {
	float pos[3], nrm[3];
	uint32_t color;
	float uv[2];
};

/* The sun's slant off the zenith in the saved captures. */
static const struct {
	const char *name;
	float slant;
	int noon; /* within the shader's sun cutoff */
} hours[HOURS] = {
	{ "11:05", .2123f, 0 },	 { "11:25", .1263f, 1 },
	{ "11:56", -.0097f, 1 }, { "12:35", -.1783f, 1 },
	{ "12:55", -.2631f, 0 }, { "15:48", -.8531f, 0 },
};

static const uint32_t view[6] = { 0, 0, SIZE, SIZE, 0, 0x3f800000 };
static GfxTex *target, *depth, *plain, *hd, *shine;
static GfxBuf *quad, *body[TILTS], *body_uv, *body_index;
static uint64_t frames = 0xcbf29ce484222325; /* a hash of every frame */

static int flag(const char *name)
{
	const char *env = getenv(name);

	return env && atoi(env);
}

static void identity(float *m)
{
	memset(m, 0, 64);
	m[0] = m[5] = m[10] = m[15] = 1;
}

/* Up is -Y. Look down on the character from Y = -10. */
static void look_down(float *m, float reach)
{
	memset(m, 0, 64);
	m[0] = m[9] = 1 / reach;
	m[6] = 1 / 12.f;
	m[14] = 10 / 12.f;
	m[15] = 1;
}

static GfxTex *texel(uint32_t color)
{
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);

	gfx_tex_upload(t, 0, 0, &color, 4);
	return t;
}

static GfxBuf *buffer(const void *data, uint32_t size)
{
	GfxBuf *b = gfx_buf_create(size);

	gfx_buf_upload(b, data, size);
	return b;
}

static void create(void)
{
	/* Normals facing up, tilted 60 degrees, and upright. */
	static const float normal[TILTS][2] = { { 0, -1 },
						{ .8660254f, -.5f },
						{ 1, 0 } };
	const uint16_t order[] = { 0, 1, 2, 3 };
	const float uv[8] = { 0 };
	struct vertex v[4] = { 0 };
	GfxCharVertex c[4] = { 0 };

	for (int i = 0; i < 4; i++) {
		v[i].pos[0] = i & 1 ? 9 : -9;
		v[i].pos[1] = -6;
		v[i].pos[2] = i & 2 ? 9 : -9;
		v[i].nrm[1] = -1;
		v[i].color = 0xffffffff;
		c[i].a[0] = i & 1 ? 2 : -2;
		c[i].a[1] = -1;
		c[i].a[2] = i & 2 ? 2 : -2;
		c[i].a[3] = 1;
	}
	quad = buffer(v, sizeof(v));
	for (int t = 0; t < TILTS; t++) {
		for (int i = 0; i < 4; i++)
			memcpy(c[i].na, normal[t], sizeof(normal[t]));
		body[t] = buffer(c, sizeof(c));
	}
	body_uv = buffer(uv, sizeof(uv));
	body_index = buffer(order, sizeof(order));
	target = gfx_tex_create(GFX_TEX_2D, 21, SIZE, SIZE, 1, GFX_USE_RT);
	depth = gfx_tex_create(GFX_TEX_2D, 75, SIZE, SIZE, 1, GFX_USE_DEPTH);
	plain = texel(0xff808080);
	hd = texel(0xff818181); /* the pack has a material for this one */
	shine = texel(0x20202020);
	gfx_set_targets(target, 0, 0, depth);
}

static GfxCharItem actor_item(int tilt, GfxTex *skin)
{
	return (GfxCharItem){ .vb = body[tilt],
			      .uv = body_uv,
			      .ib = body_index,
			      .index_size = 2,
			      .count = 2,
			      .prim = GFX_TRIANGLESTRIP,
			      .tex = skin,
			      .nbones = 1 };
}

/*
 * Draw the characters, with the sheet overhead or without. slope leans the
 * shadow map's view toward the sun.
 */
static void draw(GfxCharFrame *chars, float slant, float slope, int covered,
		 uint32_t *pixels)
{
	float still[16];
	GfxWorldItem cover = { .vb = quad,
			       .tex = plain,
			       .count = 2,
			       .prim = GFX_TRIANGLESTRIP,
			       .flags = GFX_WORLD_TWOSIDED };
	GfxShadowFrame sh = { .size = 512,
			      .ncascades = 1,
			      .nchar = 1,
			      .strength = 1,
			      .soft = 1,
			      .redraw_mask = 1,
			      .world = still,
			      .nworld = 1,
			      .item = &cover,
			      .nitem = covered,
			      .chars = chars };

	identity(still);
	memcpy(chars->vp, view, sizeof(view));
	chars->pixel[0] = chars->pixel[1] = 1.f / SIZE;
	look_down(sh.c[0].lmat, 10);
	sh.c[0].lmat[4] = slope / 10;
	sh.c[0].radius = 40;
	sh.c[0].texel = 20.f / sh.size;
	sh.c[0].depth = 12;
	sh.c[0].valid = 1;
	sh.item_n[0] = covered;
	sh.dir[0] = slant;
	sh.dir[1] = -sqrtf(1 - slant * slant);
	sh.dir[3] = 1;
	sh.sdir[1] = -1;
	sh.sdir[3] = 1;
	/* The character's map is read one frame after it is drawn. */
	for (int i = 0; i < 3; i++) {
		gfx_clear(0, NULL, 3, 0xff000000, 1, 0, view);
		gfx_shadow_begin(&sh);
		assert(gfx_chars_draw(chars));
		gfx_tex_read(target, 0, 0, pixels, SIZE * 4);
		gfx_present(NULL);
	}
	gfx_shadow_begin(NULL);
	for (int i = 0; i < SIZE * SIZE; i++)
		frames = (frames ^ pixels[i]) * 0x100000001b3;
}

static int bright(const uint32_t *pixels, int x)
{
	return (pixels[SIZE * SIZE / 2 + x] >> 8) & 255;
}

static void place(GfxCharState *s)
{
	identity(s->world);
	look_down(s->wvp, 8);
}

/* Return the character's brightness, with the sheet overhead or without. */
static int render(const GfxCharState *light, float slant, int tilt,
		  GfxTex *skin, int covered)
{
	uint32_t pixels[SIZE * SIZE];
	float still[16];
	GfxCharState state = *light;
	GfxCharItem actor = actor_item(tilt, skin);
	GfxCharFrame chars = { .palette = still,
			       .nbones = 1,
			       .state = &state,
			       .nstate = 1,
			       .item = &actor,
			       .nitem = 1 };

	identity(still);
	place(&state);
	draw(&chars, slant, 0, covered, pixels);
	return bright(pixels, SIZE / 2);
}

/* The area's light at half strength, so nothing clips. */
static GfxCharState understory(void)
{
	GfxCharState s = { .fog = { 0, 198, 0, 1 } };

	s.light[0].dir[0] = 5e-4f;
	s.light[0].dir[1] = -1;
	s.light[0].dir[3] = 1;
	for (int i = 0; i < 4; i++) {
		s.light[0].diffuse[i] = .35f;
		s.ambient[i] = .15f;
		s.mat_diffuse[i] = s.mat_ambient[i] = 1;
		s.tfactor[i] = .5f;
	}
	return s;
}

/* The open sky's sun or moon, where the game places it. */
static GfxCharState open_sky(float slant)
{
	GfxCharState s = understory();

	s.light[0].dir[0] = slant;
	s.light[0].dir[1] = -sqrtf(1 - slant * slant);
	s.fog[1] = 549.5f;
	s.fog[3] = 0;
	return s;
}

/* The shadow must stay on the sun, whatever the weather does to the fog. */
static void check_sun(GfxTex *skin)
{
	static const float ends[] = { 99, 198, 252.5f, 549.5f };

	for (int h = 0; h < HOURS; h++) {
		GfxCharState s = open_sky(hours[h].slant);
		int lit = render(&s, hours[h].slant, 0, skin, 0);
		int shade = render(&s, hours[h].slant, 0, skin, 1);

		printf("  %s open sun: lit %d, shade %d\n", hours[h].name, lit,
		       shade);
		assert(shade < lit * 3 / 4);
		for (int i = 0; i < 4; i++) {
			s.fog[1] = ends[i];
			assert(render(&s, hours[h].slant, 0, skin, 1) == shade);
		}
	}
}

/* Another zone's fixed light keeps its look. */
static void check_zone(GfxTex *skin)
{
	GfxCharState s = understory();
	int marked, unmarked;

	gfx_pbr_pack_set_zone(235);
	marked = render(&s, hours[2].slant, 0, skin, 1);
	s.fog[3] = 0;
	unmarked = render(&s, hours[2].slant, 0, skin, 1);
	gfx_pbr_pack_set_zone(123);
	assert(marked == unmarked);
}

/* A lamp must add light at any hour. Return whether noon then looks darker. */
static int check_lamp(GfxTex *skin)
{
	GfxCharState s = understory();
	int noon[2], late[2];

	for (int i = 0; i < 2; i++) {
		noon[i] = render(&s, hours[2].slant, 0, skin, 1);
		late[i] = render(&s, hours[5].slant, 0, skin, 1);
		s.light[1].dir[3] = 2;
		s.light[1].pos[1] = -3;
		s.light[1].pos[3] = 40;
		s.light[1].att[0] = 1;
		for (int c = 0; c < 3; c++)
			s.light[1].diffuse[c] = .2f;
	}
	printf("  lamp: noon %d to %d, 15:48 %d to %d\n", noon[0], noon[1],
	       late[0], late[1]);
	assert(noon[1] > noon[0] + 5 && late[1] > late[0] + 5);
	return noon[1] != late[1];
}

/*
 * A canopy actor beside one in the open sun, in one batch. Each keeps its own
 * light, and the open sun keeps its shadow. Return whether both look shaded.
 */
static int check_pair(GfxTex *skin)
{
	uint32_t pixels[SIZE * SIZE];
	float bones[32], slant = hours[2].slant;
	GfxCharState state[2] = { understory(), open_sky(slant) };
	GfxCharItem item[2] = { actor_item(0, skin), actor_item(0, skin) };
	GfxCharFrame chars = { .palette = bones,
			       .nbones = 2,
			       .state = state,
			       .nstate = 2,
			       .item = item,
			       .nitem = 2 };
	int alone[2], both[2];

	for (int i = 0; i < 2; i++) {
		identity(bones + 16 * i);
		bones[16 * i + 12] = i ? 4 : -4;
		place(&state[i]);
		item[i].palette = item[i].state = i;
	}
	chars.nitem = 1;
	for (int i = 0; i < 2; i++) {
		chars.item = &item[i];
		draw(&chars, slant, 0, 1, pixels);
		alone[i] = bright(pixels, SIZE / 4 + i * SIZE / 2);
	}
	chars.item = item;
	chars.nitem = 2;
	draw(&chars, slant, 0, 1, pixels);
	for (int i = 0; i < 2; i++)
		both[i] = bright(pixels, SIZE / 4 + i * SIZE / 2);
	printf("  canopy beside open sun: %d and %d\n", both[0], both[1]);
	assert(both[0] == alone[0] && both[1] == alone[1]);
	return both[0] < both[1] * 3 / 2;
}

/* Mirrored gear and a shiny layer. Return how many change with the hour. */
static int check_gear(GfxTex *skin)
{
	uint32_t pixels[SIZE * SIZE];
	float bones[16];
	GfxCharState state = understory();
	GfxCharEnv env = { .kind = { 1 } };
	int dark = 0;

	identity(bones);
	identity(env.wv);
	identity(env.tex);
	place(&state);
	for (int kind = 0; kind < 2; kind++) {
		GfxCharItem item = actor_item(0, skin);
		GfxCharFrame chars = { .palette = bones,
				       .nbones = 1,
				       .state = &state,
				       .nstate = 1,
				       .item = &item,
				       .nitem = 1,
				       .env = &env,
				       .nenv = 1 };
		int noon, late;

		item.mirror = !kind;
		item.env = kind;
		item.env_tex = kind ? shine : NULL;
		draw(&chars, hours[2].slant, 0, 1, pixels);
		noon = bright(pixels, SIZE / 2);
		draw(&chars, hours[5].slant, 0, 1, pixels);
		late = bright(pixels, SIZE / 2);
		printf("  %s: noon %d, 15:48 %d\n", kind ? "shiny" : "mirrored",
		       noon, late);
		if (kind && gfx_chars_env())
			assert(late !=
			       render(&state, hours[5].slant, 0, skin, 1));
		dark += noon != late;
	}
	return dark;
}

/* An actor throws the same shadow whether or not its light is fixed. */
static void check_cast(GfxTex *skin)
{
	uint32_t pixels[SIZE * SIZE];
	float bones[32], slant = hours[5].slant;
	float slope = slant / sqrtf(1 - slant * slant);
	GfxCharState state[2] = { open_sky(slant), open_sky(slant) };
	GfxCharItem item[2] = { actor_item(0, skin), actor_item(0, skin) };
	GfxCharFrame chars = { .palette = bones,
			       .nbones = 2,
			       .state = state,
			       .nstate = 2,
			       .item = item };
	int got[3];

	identity(bones);
	identity(bones + 16);
	bones[16 + 12] = 3 * slope;
	bones[16 + 13] = -3;
	place(&state[0]);
	place(&state[1]);
	item[1].palette = item[1].state = 1;
	for (int i = 0; i < 3; i++) {
		chars.nitem = i ? 2 : 1;
		state[1].fog[3] = i == 2;
		draw(&chars, slant, slope, 0, pixels);
		got[i] = bright(pixels, SIZE / 2);
	}
	printf("  thrown shadow: lit %d, shade %d, marked caster %d\n", got[0],
	       got[1], got[2]);
	assert(got[1] < got[0] * 3 / 4 && got[2] == got[1]);
}

/* Return how many hours and tilts lose the area's light to the shadow. */
static int check_canopy(GfxTex *skin, int on)
{
	GfxCharState s = understory();
	int dark = 0;

	for (int h = 0; h < HOURS; h++) {
		printf("  %s canopy:", hours[h].name);
		for (int t = 0; t < TILTS; t++) {
			int open = render(&s, hours[h].slant, t, skin, 0);
			int lit = render(&s, hours[h].slant, t, skin, 1);

			printf(" %d of %d", lit, open);
			dark += lit != open;
			if (!hours[h].noon)
				assert(lit == open);
			else if (!on && t < 2)
				assert(lit < open * 3 / 4);
		}
		puts("");
	}
	return dark;
}

int main(void)
{
	int on = flag("FFXI_CANOPY_LIGHT");
	int dark = 0;

	setenv("FFXI_FX_FILE", "/dev/null", 1);
	gfx_set_sync_pipelines(1);
	assert(gfx_init(NULL, 1));
	gfx_fx_set("scene", 2);
	gfx_fx_set("scene_shadows", 1);
	create();
	gfx_pbr_pack_set_zone(123);
	/* A pack material must change the picture, or it is not in use. */
	GfxCharState s = understory();
	int differs = render(&s, hours[5].slant, 0, plain, 0) !=
		      render(&s, hours[5].slant, 0, hd, 0);
	assert(differs || !getenv("FFXI_PBR_PACKS"));

	for (int i = 0; i < 1 + differs; i++) {
		GfxTex *skin = i ? hd : plain;

		puts(i ? "HD material" : "Plain");
		check_sun(skin);
		check_zone(skin);
		check_cast(skin);
		dark += check_lamp(skin);
		dark += check_pair(skin);
		dark += check_gear(skin);
		dark += check_canopy(skin, on);
	}
	printf("Canopy light %s, %d dark samples, frames %016llx.\n",
	       on ? "on" : "off", dark, (unsigned long long)frames);
	assert(!on == !!dark);
	return 0;
}
