/*
 * The graphics back end without the game (R3.2). Renders offscreen through
 * gfx.h, reads the pixels back and checks them: clears, D3D's pixel-center
 * rules for XYZRHW vertices, texturing and texture formats, fixed-function
 * lighting, fog, alpha test, blending, and the vs.1.1 / ps.1.1 translation.
 * Then it builds a sweep of fixed-function keys (every texture op, argument
 * modifier, fog mode, light type, texture coordinate source), so a generator
 * change that emits bad MSL fails here, not in the game.
 *
 * usage: gfx_test            exit status 0 when every check passes
 *        gfx_test --window   the same on a device made for an SDL window,
 *                            then two seconds of frames presented to it
 *                            (the CAMetalLayer path)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#include "gfx.h"
#ifdef __APPLE__
#include "gfx/gfx_pbr_pack.h"
#endif

#ifdef _WIN32
#define setenv(name, value, overwrite) _putenv_s(name, value)
#endif

#define W 32
#define H 32

static int g_fails;

#define CHECK(cond, ...)                                            \
	do {                                                        \
		if (!(cond)) {                                      \
			printf("FAIL %s:%d: ", __FILE__, __LINE__); \
			printf(__VA_ARGS__);                        \
			printf("\n");                               \
			g_fails++;                                  \
		}                                                   \
	} while (0)

static GfxTex *g_rt, *g_ds;
static uint32_t g_px[W * H];

static void identity(float *m)
{
	memset(m, 0, 64);
	m[0] = m[5] = m[10] = m[15] = 1;
}

static void readback(void)
{
	gfx_tex_read(g_rt, 0, 0, g_px, W * 4);
}

/* A8R8G8B8 as the D3D value */
static uint32_t px(int x, int y)
{
	return g_px[y * W + x];
}

static int near(uint32_t a, uint32_t b, int tol)
{
	for (int s = 0; s < 32; s += 8) {
		int d = (int)((a >> s) & 255) - (int)((b >> s) & 255);
		if (d < -tol || d > tol)
			return 0;
	}
	return 1;
}

static const uint32_t VP[6] = { 0, 0, W, H, 0, 0x3F800000u };

/* a draw with the device defaults the front end would produce */
static void defaults(GfxDraw *d)
{
	memset(d, 0, sizeof *d);
	identity(d->u.wvp), identity(d->u.wv), identity(d->u.wvit);
	for (int i = 0; i < 8; ++i)
		identity(d->u.texm[i]);
	d->u.vp[0] = 0, d->u.vp[1] = 0, d->u.vp[2] = W, d->u.vp[3] = H;
	d->u.tfactor[0] = d->u.tfactor[1] = d->u.tfactor[2] = d->u.tfactor[3] =
		1;
	d->pipe.write_mask = 0xF;
	d->cull = 1;
	d->depth.zfunc = 4;
	memcpy(d->vp, VP, sizeof VP);
	/* stage 0: MODULATE(TEXTURE, CURRENT), SELECTARG1(TEXTURE) alpha - D3D's defaults */
	d->fs.nstages = 1;
	d->fs.st[0] = (GfxStage){ 4, 2, 1, 1, 2, 2, 1, 1, 1, 0, 0, 2 };
}

/* XYZRHW | DIFFUSE | TEX1 (FVF 0x144), the game's UI vertex */
typedef struct {
	float x, y, z, rhw;
	uint32_t color;
	float u, v;
} UiVert;

static void layout_ui(GfxDraw *d)
{
	d->vs.rhw = 1;
	d->vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT4, 0 };
	d->vs.el[5] = (GfxElem){ 1, 0, GFX_D3DCOLOR, 0 };
	d->vs.el[7] = (GfxElem){ 1, 0, GFX_FLOAT2, 0 };
	d->vs.ntex = 1;
	d->u.stride[0] = sizeof(UiVert);
	d->u.offset[0] = 0, d->u.offset[5] = 16, d->u.offset[7] = 20;
}

static void quad(UiVert *v, float x0, float y0, float x1, float y1, uint32_t c,
		 float z)
{
	v[0] = (UiVert){ x0, y0, z, 1, c, 0, 0 };
	v[1] = (UiVert){ x1, y0, z, 1, c, 1, 0 };
	v[2] = (UiVert){ x0, y1, z, 1, c, 0, 1 };
	v[3] = (UiVert){ x1, y1, z, 1, c, 1, 1 };
}

static void draw_ui(GfxDraw *d, UiVert *v)
{
	d->data[0] = v, d->size[0] = 4 * sizeof(UiVert);
	d->prim = GFX_TRIANGLESTRIP, d->count = 2;
	gfx_draw(d);
}

static void test_clear(void)
{
	gfx_clear(0, NULL, 3, 0xFFFF0000u, 1.0f, 0, VP);
	readback();
	CHECK(px(0, 0) == 0xFFFF0000u && px(W - 1, H - 1) == 0xFFFF0000u,
	      "full clear: %08x", px(0, 0));
	int32_t r[4] = { 4, 4, 8, 8 };
	gfx_clear(1, r, 1, 0xFF00FF00u, 1.0f, 0, VP);
	readback();
	CHECK(px(4, 4) == 0xFF00FF00u && px(7, 7) == 0xFF00FF00u,
	      "rect clear inside: %08x %08x", px(4, 4), px(7, 7));
	CHECK(px(3, 4) == 0xFFFF0000u && px(8, 8) == 0xFFFF0000u,
	      "rect clear outside: %08x %08x", px(3, 4), px(8, 8));
}

static void test_rhw_edges(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	GfxDraw d;
	defaults(&d);
	layout_ui(&d);
	UiVert v[4];
	quad(v, 8, 8, 24, 24, 0xFF0000FFu, 0.5f);
	draw_ui(&d, v);
	readback();
	/* D3D: pixel centers on integers, so [8, 24) covers pixels 8..23 */
	CHECK(px(8, 8) == 0xFF0000FFu && px(23, 23) == 0xFF0000FFu,
	      "quad inside: %08x %08x", px(8, 8), px(23, 23));
	CHECK(px(7, 8) == 0xFF000000u && px(24, 23) == 0xFF000000u &&
		      px(8, 7) == 0xFF000000u && px(8, 24) == 0xFF000000u,
	      "quad edges: %08x %08x %08x %08x", px(7, 8), px(24, 23), px(8, 7),
	      px(8, 24));
}

/* D3D's front faces are clockwise on the screen: quad() winds so, so CULL_CCW (3, the default) keeps it and
 * CULL_CW (2) drops it - a back end that flips y on the way to its own window must flip the facing too */
static void test_cull(void)
{
	GfxDraw d;
	UiVert v[4];
	for (int cull = 2; cull <= 3; ++cull) {
		gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
		defaults(&d);
		layout_ui(&d);
		d.cull = (uint8_t)cull;
		quad(v, 8, 8, 24, 24, 0xFF00FF00u, 0.5f);
		draw_ui(&d, v);
		readback();
		uint32_t want = cull == 3 ? 0xFF00FF00u : 0xFF000000u;
		CHECK(px(16, 16) == want, "cull %s: %08x, want %08x",
		      cull == 3 ? "CCW keeps a clockwise quad" : "CW drops it",
		      px(16, 16), want);
	}
}

#ifdef __APPLE__
static uint32_t pbr_pixel(GfxWorldFrame *f)
{
	gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
	CHECK(gfx_world_draw(f), "PBR draw failed");
	readback();
	return px(20, 16);
}

/*
 * The red tile's normal tilts toward +U and -V. Mirroring the tile and
 * projection together keeps the same pixel covered while reversing U.
 */
static void test_pbr_normals(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldInst inst = f.inst[0];

	f.inst = &inst;
	f.ninst = 1;
	memset(inst.ambient, 0, sizeof(inst.ambient));
	inst.sun_dir[3] = 1;
	inst.sun_col[0] = 1;
	for (int mirror = 0; mirror < 2; ++mirror) {
		float sign = mirror ? -1.0f : 1.0f;

		inst.world[0] = inst.world_inv[0] = sign;
		f.view_proj[0] = f.proj[0] = sign * frame->proj[0];
		for (int axis = 0; axis < 2; ++axis) {
			int lit, dark;

			inst.sun_dir[axis] = axis ? 1.0f : sign;
			lit = (pbr_pixel(&f) >> 16) & 255;
			inst.sun_dir[axis] *= -1;
			dark = (pbr_pixel(&f) >> 16) & 255;
			inst.sun_dir[axis] = 0;
			CHECK(lit > dark + 64,
			      "normal axis %d mirror %d lit %d dark %d", axis,
			      mirror, lit, dark);
		}
	}
}

static void test_pbr_leaf(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldInst inst = f.inst[0];
	GfxWorldItem tile = f.item[0];
	uint32_t blue = 0x200000ff;
	uint32_t dark, lit;

	f.inst = &inst;
	f.item = &tile;
	f.ninst = f.nitem = 1;
	tile.tex = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tile.tex, 0, 0, &blue, 4);
	memset(inst.ambient, 0, sizeof(inst.ambient));
	dark = pbr_pixel(&f);
	/* The light shines through the back of the tile. */
	inst.sun_dir[2] = inst.sun_dir[3] = 1;
	inst.sun_col[0] = 1;
	lit = pbr_pixel(&f);
	CHECK(((lit >> 16) & 255) > ((dark >> 16) & 255) + 32,
	      "leaf transmission %08x to %08x", dark, lit);
	CHECK((lit >> 24) == 128, "leaf mask %08x", lit);
	gfx_tex_destroy(tile.tex);
}

/* A solid blue card makes the fallback visible at every pixel. */
static void test_reeds(void)
{
	const GfxElem position = { 1, 0, GFX_FLOAT3, 0 };
	const GfxElem uv = { 1, 1, GFX_FLOAT2, 0 };
	const GfxSampler linear = { 3, 3, 3, 2, 2, 0, 1, 0, 0 };
	const uint16_t idx[] = { 0, 1, 2, 1, 3, 2 };
	const uint32_t blue = 0xff0000cd;
	float pos[4][3], attr[4][6] = { 0 };
	uint32_t still[W * H];
	GfxDraw d;

	defaults(&d);
	d.vs.el[0] = position;
	d.vs.el[7] = uv;
	d.vs.ntex = 1;
	d.u.stride[0] = 12;
	d.u.stride[1] = 24;
	d.u.offset[7] = 16;
	d.u.params[1] = 96;
	d.u.wvp[5] = d.u.wvp[13] = -1;
	d.caster = d.depth.zwrite = 1;
	d.fs.alpha_func = 5;
	d.fs.st[0].tex = 1;
	d.data[0] = pos;
	d.data[1] = attr;
	d.size[0] = sizeof(pos);
	d.size[1] = sizeof(attr);
	d.prim = GFX_TRIANGLELIST;
	d.count = 2;
	d.indices = idx;
	d.index_size = 2;
	d.tex[0] = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(d.tex[0], 0, 0, &blue, 4);
	d.samp[0] = linear;
	for (int i = 0; i < 4; i++) {
		pos[i][0] = i & 1 ? 1 : -1;
		pos[i][1] = i < 2 ? -2 : 0;
		pos[i][2] = .5f;
		attr[i][4] = i & 1 ? .496f : .004f;
		attr[i][5] = i < 2 ? .008f : .984f;
	}
	for (int i = 0; i < 5; i++) {
		int stalks = 0, cards = 0;

		d.u.wv[14] = i == 2 ? 40 : i == 1 ? 16 : 2;
		if (i == 3)
			attr[0][4] = .875f;
		if (i == 4) {
			attr[0][4] = .004f;
			pos[0][0] += .4f;
			pos[1][0] += .4f;
		}
		gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
		gfx_draw(&d);
		readback();
		for (int j = 0; j < W * H; j++) {
			stalks += !!(g_px[j] & 0xff00);
			cards += g_px[j] == blue;
		}
		if (!i)
			memcpy(still, g_px, sizeof(still));
		if (i == 4)
			CHECK(memcmp(still, g_px, sizeof(still) / 2),
			      "reed tips did not move");
		if (i < 2 || i == 4)
			CHECK(stalks > 5 && stalks < W * H / 2 && !cards,
			      "reed mesh %d, %d stalks, %d cards", i, stalks,
			      cards);
		else
			CHECK(cards > W * H / 2 && !stalks,
			      "reed fallback %d, %d cards", i, cards);
	}

	/* Look down on the roots and put a white floor under the plants. */
	GfxScene scene = { 0 };
	int shaded = 0;

	identity(scene.view);
	identity(scene.proj);
	memcpy(scene.vp, VP, sizeof(VP));
	d.u.wvp[5] = 0;
	d.u.wvp[9] = 1;
	d.u.wvp[13] = -.5f;
	gfx_draw(&d);
	gfx_clear(0, NULL, 3, 0xffffffff, 1, 0, VP);
	gfx_scene_done(g_rt, &scene);
	readback();
	for (int i = 0; i < W * H; i++)
		shaded += (g_px[i] & 255) < 245;
	CHECK(shaded > 8 && shaded < W * H / 3, "reed shadows %d", shaded);
	gfx_tex_destroy(d.tex[0]);
}

static void test_moving_leaf(GfxTex *tex, const void *verts, int leaf)
{
	const GfxElem position = { 1, 0, GFX_FLOAT3, 0 };
	const GfxElem uv = { 1, 0, GFX_FLOAT2, 0 };
	const GfxSampler linear = { 3, 3, 3, 2, 2, 0, 1, 0, 0 };
	GfxDraw d;

	defaults(&d);
	d.vs.el[0] = position;
	d.vs.el[7] = uv;
	d.vs.ntex = 1;
	d.u.stride[0] = 36;
	d.u.offset[7] = 28;
	d.u.params[1] = 24;
	d.depth.zwrite = 1;
	d.fs.alpha_func = 5;
	d.fs.st[0].cop = 2;
	d.fs.st[0].tex = 1;
	d.data[0] = verts;
	d.size[0] = 4 * d.u.stride[0];
	d.prim = GFX_TRIANGLESTRIP;
	d.count = 2;
	d.tex[0] = tex;
	d.samp[0] = linear;
	for (int caster = 0; caster < 2; caster++) {
		int smooth = leaf && caster;

		d.caster = caster;
		gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
		gfx_draw(&d);
		readback();
		CHECK(!!(px(15, 7) & 255) == !smooth,
		      "moving cutout grew %d %d", leaf, caster);
		CHECK(!!(px(19, 12) & 255) == smooth,
		      "moving cutout shrank %d %d", leaf, caster);
	}
}

/* The leaf and the bark on this sheet have the same green channel. */
static void test_leaf_sheet(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldInst inst = f.inst[0];
	GfxWorldItem tile = f.item[0];
	uint32_t pixels[] = { 0x77000001, 0x77000002 };

	f.inst = &inst;
	f.item = &tile;
	tile.tex = gfx_tex_create(GFX_TEX_2D, 21, 2, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tile.tex, 0, 0, pixels, sizeof(pixels));
	memset(inst.ambient, 0, sizeof(inst.ambient));
	inst.sun_dir[3] = 1;
	inst.sun_col[1] = 1;
	for (int axis = 0; axis <= 2; axis += 2) {
		int leaf, bark;

		inst.sun_dir[axis] = 1;
		pbr_pixel(&f);
		leaf = (px(8, 16) >> 8) & 255;
		bark = (px(24, 16) >> 8) & 255;
		CHECK(leaf > bark + 12, "sun axis %d, leaf %d, bark %d", axis,
		      leaf, bark);
		tile.flags &= ~GFX_WORLD_ATEST;
		pbr_pixel(&f);
		leaf = (px(8, 16) >> 8) & 255;
		bark = (px(24, 16) >> 8) & 255;
		CHECK(abs(leaf - bark) <= 1, "opaque sheet %d, %d", leaf, bark);
		tile.flags |= GFX_WORLD_ATEST;
		inst.sun_dir[axis] = 0;
	}
	gfx_tex_destroy(tile.tex);
}

/* The card ends at mid-screen. Only the shoots can shade the upper half. */
/* The unmarked half of a mixed sheet keeps its original shading. */
static void test_bark(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldInst inst = f.inst[0];
	GfxWorldItem tile = f.item[0];
	uint32_t pixels[64];
	int left = 0, right = 0;

	f.inst = &inst;
	f.item = &tile;
	for (int i = 0; i < 64; i++)
		pixels[i] = 0x77565656;
	tile.tex = gfx_tex_create(GFX_TEX_2D, 21, 8, 8, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tile.tex, 0, 0, pixels, 32);
	for (int j = 0; j < 3; j++) {
		inst.ambient[j] = .5f;
		inst.sun_col[j] = inst.sun2_col[j] = 0;
	}
	for (int pass = 0; pass < 3; ++pass) {
		int ref;

		if (pass == 1) {
			inst.world[0] = inst.world[5] = .125f;
			inst.world_inv[0] = inst.world_inv[5] = 8;
			f.view_proj[0] = f.view_proj[5] = 8;
		}
		tile.flags = GFX_WORLD_TWOSIDED | GFX_WORLD_CLAMP;
		if (pass == 2)
			tile.flags |= GFX_WORLD_ATEST;
		pbr_pixel(&f);
		ref = px(3, 3) & 255;
		left = right = 0;
		for (int y = 1; y < H - 1; ++y) {
			for (int x = 1; x < W / 2 - 1; ++x) {
				int a = px(x, y) & 255;
				int b = px(W - x - 1, y) & 255;

				left += abs(a - ref) > 1;
				right += abs(b - ref) > 3;
			}
		}
		CHECK(ref && !left && (pass ? right > 30 : !right),
		      "bark mask %d, %d %d %d", pass, ref, left, right);
	}
	gfx_tex_destroy(tile.tex);
}

/* An oblique projection makes the curl visible in the silhouette. */
static void test_frond(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldItem tile = f.item[0];
	uint32_t texel = 0x7754923a;
	int changed = 0, folded = 0;
	uint8_t flat[H][W];

	f.item = &tile;
	f.view_proj[0] = .55f;
	f.view_proj[8] = 1;
	f.view_proj[12] = -.5f;
	tile.flags |= GFX_WORLD_TWOSIDED;
	tile.tex = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tile.tex, 0, 0, &texel, 4);
	for (int pass = 0; pass < 3; ++pass) {
		f.view[14] = pass ? 0 : -24;
		if (pass == 2)
			tile.flags &= ~GFX_WORLD_ATEST;
		pbr_pixel(&f);
		for (int y = 0; y < H; ++y) {
			for (int x = 0; x < W; ++x) {
				int lit = !!(px(x, y) & 0xffffff);

				if (!pass)
					flat[y][x] = lit;
				else if (pass == 1)
					folded += flat[y][x] != lit;
				else
					changed += flat[y][x] != lit;
			}
		}
	}
	CHECK(folded > 16 && !changed, "frond %d, opaque %d", folded, changed);
	gfx_tex_destroy(tile.tex);
}

static void test_canopy_shadow(const GfxWorldFrame *frame,
			       const GfxWorldItem *caster)
{
	GfxWorldFrame f = *frame;
	GfxWorldInst inst = f.inst[0];
	GfxWorldItem tile = f.item[0];
	GfxShadowFrame sh = { 0 };
	uint32_t white = 0xff808080;
	float probe = gfx_fx_get("scene_shadow_probe");
	float mode = gfx_fx_get("scene");

	gfx_fx_set("scene", 2);
	gfx_fx_set("scene_shadow_probe", 2);
	sh.size = 512;
	sh.ncascades = 1;
	sh.strength = 1;
	sh.nworld = sh.nitem = 1;
	sh.world = frame->inst[0].world;
	sh.item = caster;
	sh.c[0].valid = 1;
	sh.c[0].radius = 20;
	sh.c[0].depth = 1;
	sh.c[0].texel = 2.f / sh.size;
	identity(sh.c[0].lmat);
	sh.c[0].lmat[0] = .25f;
	sh.c[0].lmat[5] = 3;
	sh.dir[2] = sh.sdir[2] = -1;
	sh.dir[3] = sh.sdir[3] = 1;
	f.inst = &inst;
	f.item = &tile;
	tile.flags = GFX_WORLD_TWOSIDED;
	tile.tex = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tile.tex, 0, 0, &white, 4);
	inst.world[0] = 4;
	inst.world[5] = 1.f / 3;
	inst.world[14] = .45f;
	inst.world_inv[0] = .25f;
	inst.world_inv[5] = 3;
	inst.world_inv[14] = -.45f;
	f.proj[0] = f.view_proj[0] = .25f;
	f.proj[5] = f.view_proj[5] = 3;
	memset(inst.ambient, 0, sizeof(inst.ambient));
	inst.sun_dir[2] = -1;
	inst.sun_dir[3] = inst.sun_col[1] = 1;
	for (int i = 0; i < 3; i++) {
		int left = 0, right = 0;

		sh.redraw = i == 1 ? -1 : 0;
		sh.nitem = i == 0;
		gfx_shadow_begin(&sh);
		pbr_pixel(&f);
		for (int y = 0; y < 15; y++) {
			for (int x = 1; x < 14; x++) {
				left += ((px(x, y) >> 8) & 255) < 220;
				right += ((px(31 - x, y) >> 8) & 255) < 220;
			}
		}
		CHECK(!!left == (i < 2) && !right,
		      "canopy shadow pass %d, %d %d", i, left, right);
	}
	gfx_shadow_begin(NULL);
	gfx_fx_set("scene_shadow_probe", probe);
	gfx_fx_set("scene", mode);
	gfx_tex_destroy(tile.tex);
}

/* Only the left half of this sheet can grow past the card. */
static void test_canopy(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldItem tile = f.item[0];
	struct {
		float x, y, z, nx, ny, nz;
		uint32_t color;
		float u, v;
	} verts[4] = { 0 };
	uint32_t pixels[] = { 0xff307222, 0xff307223, 0, 0 };

	f.item = &tile;
	f.proj[0] = f.view_proj[0] = .25f;
	f.proj[5] = f.view_proj[5] = 3;
	tile.vb = gfx_buf_create(sizeof(verts));
	tile.tex = gfx_tex_create(GFX_TEX_2D, 21, 2, 2, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tile.tex, 0, 0, pixels, 8);
	for (int i = 0; i < 4; i++) {
		verts[i].x = (i & 1) ? 4 : -4;
		verts[i].y = (i & 2) ? -1 : 0;
		verts[i].z = .5f;
		verts[i].nz = -1;
		verts[i].color = 0xffffffff;
		verts[i].u = i & 1;
		verts[i].v = (i & 2) ? .25f : .5f;
	}
	gfx_buf_upload(tile.vb, verts, sizeof(verts));
	test_canopy_shadow(frame, &tile);
	for (int pass = 0; pass < 4; pass++) {
		int left = 0, right = 0;

		if (pass == 1)
			f.view[14] = -25;
		if (pass == 2) {
			f.view[14] = 0;
			tile.flags &= ~GFX_WORLD_ATEST;
		}
		if (pass == 3) {
			tile.flags |= GFX_WORLD_ATEST;
			for (int i = 0; i < 4; i++)
				verts[i].u = .75f;
			gfx_buf_upload(tile.vb, verts, sizeof(verts));
		}
		pbr_pixel(&f);
		for (int y = 0; y < 15; y++) {
			for (int x = 0; x < 14; x++) {
				left += !!(px(x, y) & 0xffffff);
				right += !!(px(W - 1 - x, y) & 0xffffff);
			}
		}
		CHECK(!!left == !pass && !right, "moss pass %d, %d %d", pass,
		      left, right);
	}
	gfx_tex_destroy(tile.tex);
	gfx_buf_destroy(tile.vb);
}

/* A staircase across four texels should resolve into a diagonal. */
static void test_leaf_edge(const GfxWorldFrame *frame)
{
	GfxWorldFrame f = *frame;
	GfxWorldItem tile = f.item[0];
	struct {
		float x, y, z, nx, ny, nz;
		uint32_t color;
		float u, v;
	} verts[4] = { 0 };
	uint32_t pixels[16];

	f.item = &tile;
	f.ninst = f.nitem = 1;
	f.alpha_ref = 96;
	identity(f.proj);
	identity(f.view_proj);
	tile.flags |= GFX_WORLD_ATEST | GFX_WORLD_CLAMP;
	tile.vb = gfx_buf_create(sizeof(verts));
	for (int i = 0; i < 4; i++) {
		verts[i].x = (i & 1) ? 1 : -1;
		verts[i].y = (i & 2) ? -1 : 1;
		verts[i].z = 0.5f;
		verts[i].nz = -1;
		verts[i].color = 0xffffffff;
		verts[i].u = i & 1;
		verts[i].v = i >> 1;
	}
	gfx_buf_upload(tile.vb, verts, sizeof(verts));
	test_leaf_sheet(&f);
	test_bark(&f);
	test_frond(&f);
	test_canopy(&f);
	for (int leaf = 0; leaf <= 1; leaf++) {
		for (int i = 0; i < 16; i++)
			pixels[i] = (i % 4 <= i / 4 ? 0x77000000u : 0) |
				    (1u + leaf);
		tile.tex =
			gfx_tex_create(GFX_TEX_2D, 21, 4, 4, 1, GFX_USE_SAMPLE);
		gfx_tex_upload(tile.tex, 0, 0, pixels, 16);
		test_moving_leaf(tile.tex, verts, leaf);
		pbr_pixel(&f);
		if (!leaf) {
			CHECK(px(15, 7) & 0xff0000, "ordinary cutout shrank");
			CHECK(!(px(19, 12) & 0xff0000), "ordinary cutout grew");
		} else {
			for (int y = 7; y <= 18; y++) {
				CHECK(px(y + 7, y) & 0xff0000,
				      "missing leaf at row %d", y);
				CHECK(!(px(y + 8, y) & 0xff0000),
				      "extra leaf at row %d", y);
			}
			/* Keep the same UV at x=15 while shrinking the leaf. */
			for (int i = 0; i < 4; i++)
				verts[i].u = 8 * verts[i].u - 7 * 15.0f / W;
			gfx_buf_upload(tile.vb, verts, sizeof(verts));
			pbr_pixel(&f);
			CHECK(px(15, 7) & 0xff0000, "distant leaf shrank");
		}
		gfx_tex_destroy(tile.tex);
	}
	gfx_buf_destroy(tile.vb);
}

static void test_fixed_albedo(GfxTex *tex, GfxWorldFrame *frame)
{
	const GfxElem position = { 1, 0, GFX_FLOAT3, 0 };
	const GfxElem uv = { 1, 0, GFX_FLOAT2, 0 };
	const int zones[] = { 11, 11, 12, 11, 0 };
	GfxDraw d;
	UiVert ui[4];
	uint32_t blue = 0xff0000ff;
	GfxTex *plain = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	float verts[4][5] = { { -1, 1, 0.5f, 0, 0 },
			      { 1, 1, 0.5f, 1, 0 },
			      { -1, -1, 0.5f, 0, 1 },
			      { 1, -1, 0.5f, 1, 1 } };

	gfx_tex_upload(plain, 0, 0, &blue, 4);
	defaults(&d);
	d.vs.el[0] = position;
	d.vs.el[7] = uv;
	d.vs.ntex = 1;
	d.u.stride[0] = sizeof(verts[0]);
	d.u.offset[7] = 12;
	d.fs.st[0].cop = 2;
	d.fs.st[0].tex = 1;
	d.data[0] = verts;
	d.size[0] = sizeof(verts);
	d.prim = GFX_TRIANGLESTRIP;
	d.count = 2;
	d.pipe.src = 2;
	d.pipe.dst = 1;
	d.pipe.op = 1;
	for (int i = 0; i < 6; ++i) {
		uint32_t expected = i ? blue : 0xffff0000;

		d.fs.alpha_func = i == 1 ? 5 : 0;
		d.caster = i != 2;
		d.pipe.blend = i == 3;
		d.depth.zwrite = i != 4;
		d.tex[0] = i == 5 ? plain : tex;
		gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
		gfx_draw(&d);
		readback();
		CHECK(px(16, 16) == expected, "fixed material %d: %08x", i,
		      px(16, 16));
	}
	d.fs.alpha_func = 5;
	for (int i = 0; i < 5; ++i) {
		uint32_t expected = i == 0 || i == 3 ? 0xff00ff00 : blue;

		d.tex[0] = i == 1 ? plain : tex;
		gfx_pbr_pack_set_zone(zones[i]);
		pbr_pixel(frame);
		gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
		gfx_draw(&d);
		readback();
		CHECK(px(16, 16) == expected, "tree cutout %d: %08x", i,
		      px(16, 16));
	}
	d.fs.alpha_func = 0;
	d.tex[0] = tex;
	layout_ui(&d);
	quad(ui, 0, 0, W, H, 0xffffffff, 0.5f);
	gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
	draw_ui(&d, ui);
	readback();
	CHECK(px(16, 16) == blue, "UI material %08x", px(16, 16));
	gfx_tex_destroy(plain);
}

static void test_solid_albedo(GfxWorldFrame *frame, GfxWorldItem *tile)
{
	const int zones[] = { 14, 14, 15, 16, 14, 0 };
	uint32_t flags = tile->flags;

	for (int i = 0; i < 6; i++) {
		int green = i == 0 || i == 4;
		uint32_t color;

		gfx_pbr_pack_set_zone(zones[i]);
		tile->flags = flags | (i == 1 ? GFX_WORLD_ATEST : 0);
		color = pbr_pixel(frame);
		CHECK(((color >> (green ? 8 : 16)) & 255) > 128 &&
			      ((color >> (green ? 16 : 8)) & 255) < 64,
		      "solid albedo %d got %08x", i, color);
	}
	tile->flags = flags;
}

static void test_marsh(GfxWorldFrame *frame)
{
	const uint32_t bed = 0xffa09060;
	const int zones[] = { 0, 5, 0, 6 };
	uint32_t dry = 0;
	GfxScene scene = { 0 };

	identity(scene.view);
	identity(scene.proj);
	scene.proj[11] = 1;
	scene.proj[14] = -.5f;
	scene.proj[15] = 0;
	memcpy(scene.vp, VP, sizeof(VP));
	for (int i = 0; i < 4; i++) {
		gfx_pbr_pack_set_zone(zones[i]);
		pbr_pixel(frame);
		/* At unit depth only the top right is inside the pool. */
		gfx_clear(0, NULL, 3, bed, .5f, 0, VP);
		readback();
		gfx_scene_done(g_rt, &scene);
		readback();
		if (!i)
			dry = px(24, 7);
		CHECK((px(24, 7) != dry) == (zones[i] == 5),
		      "marsh zone %d, bed %08x", zones[i], px(24, 7));
		CHECK(px(8, 7) == dry, "marsh crossed bank %08x", px(8, 7));
		CHECK(px(24, 16) == dry, "marsh covered foreground %08x",
		      px(24, 16));
	}
	/* Only the right half of the map has ground above water. */
	scene.view[5] = -1;
	uint32_t sky = 0;

	const int banks[] = { 0, 7, 7, 8, 0 };

	for (int i = 0; i < 5; i++) {
		int blades = 0;

		gfx_pbr_pack_set_zone(banks[i]);
		pbr_pixel(frame);
		gfx_clear(0, NULL, 3, bed, i == 2 ? 0 : 1, 0, VP);
		readback();
		gfx_scene_done(g_rt, &scene);
		readback();
		if (!i)
			sky = px(3, 22);
		uint32_t background = i == 2 ? dry : sky;

		for (int j = 0; j < W * H; j++)
			blades += g_px[j] != background;
		CHECK(banks[i] && i != 2 ? blades > 8 : !blades,
		      "bank %d, pixels %d", i, blades);
		CHECK(px(3, 22) == background, "grass off bank %08x",
		      px(3, 22));
	}
}

/* Red glass, a green pack light and a blue game light share one pixel. */
static void test_night_lamps(const GfxWorldFrame *frame)
{
	GfxWorldLight game = { .pos = { 0, 0, -.5f, 4 },
			       .diffuse = { 0, 0, .3f },
			       .att = { 1 } };
	GfxWorldInst inst = frame->inst[0];
	GfxWorldFrame f = *frame;
	float previous = gfx_fx_get("scene_lamps");
	float day[] = { 1, .5f, 0, 1, 1, 1 };
	uint32_t zone[] = { 9, 9, 9, 9, 10, 13 };
	uint32_t color[6];

	memset(inst.ambient, 0, sizeof(inst.ambient));
	f.inst = &inst;
	f.ninst = 1;
	gfx_fx_set("scene_lamps", 1);
	for (int i = 0; i < 6; i++) {
		gfx_present(NULL);
		gfx_pbr_pack_set_zone(zone[i]);
		gfx_lamps(&game, 1);
		f.daylight = day[i];
		color[i] = pbr_pixel(&f);
	}
	gfx_fx_set("scene_lamps", previous);
	gfx_pbr_pack_set_zone(0);
	for (int shift = 8; shift <= 16; shift += 8) {
		int off = (color[0] >> shift) & 255;
		int dusk = (color[1] >> shift) & 255;
		int on = (color[2] >> shift) & 255;

		CHECK(off + 15 < dusk && dusk + 15 < on,
		      "lamp channel %d got %d, %d, %d", shift, off, dusk, on);
	}
	CHECK(color[0] == color[3], "daylight did not put the lamps out");
	CHECK(color[2] == color[4], "night differs from the untimed pack");
	CHECK(color[1] == color[5], "half fade differs from half daylight");
	CHECK((color[0] & 255) > 32 && (color[0] & 255) == (color[2] & 255),
	      "game light changed %08x to %08x", color[0], color[2]);
}

/* The pack in pbr_render_test.py replaces a blue tile and two meshes. */
static void test_pbr(GfxWorldFrame *f, GfxWorldItem *tile)
{
	uint32_t blue = 0xff0000ff;
	uint32_t data[] = { blue, blue, 0, blue, blue, 0 };
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 2, 2, 1, GFX_USE_SAMPLE);
	uint32_t c;
	GfxCharState state = { 0 };
	GfxCharItem item = { .mesh_hash = 2, .nbones = 2 };
	float bones[32];
	GfxCharFrame cf = { .palette = bones,
			    .nbones = 2,
			    .state = &state,
			    .nstate = 1,
			    .item = &item,
			    .nitem = 1 };

	f->mode = 2;
	f->nitem = 1;
	tile->tex = t;
	gfx_tex_upload(t, 0, 0, data, 12);
	c = pbr_pixel(f);
	CHECK(((c >> 16) & 255) > 128 && (c & 255) < 64,
	      "padded upload missed red material %08x", c);
	test_solid_albedo(f, tile);
	test_pbr_normals(f);
	test_pbr_leaf(f);
	test_leaf_edge(f);
	test_reeds();
	test_marsh(f);
	test_fixed_albedo(t, f);
	gfx_tex_upload_rect(t, 0, 0, 0, 0, 1, 1, &blue, 4);
	c = pbr_pixel(f);
	CHECK((c & 255) > 128 && ((c >> 16) & 255) < 64,
	      "partial upload kept stale material %08x", c);

	identity(f->proj);
	identity(f->view_proj);
	tile->mesh_hash = 1;
	tile->center[2] = 0.5f;
	tile->extent[0] = tile->extent[1] = 1;
	c = pbr_pixel(f);
	CHECK(((c >> 8) & 255) > 128 && (c & 255) < 64,
	      "missing green prop %08x", c);
	gfx_pbr_pack_set_zone(3);
	c = pbr_pixel(f);
	CHECK((c & 255) > 128 && ((c >> 8) & 255) < 64,
	      "missing blue zone %08x", c);
	gfx_pbr_pack_set_zone(4);
	c = pbr_pixel(f);
	CHECK(((c >> 8) & 255) > 128, "incomplete zone hid prop %08x", c);
	gfx_pbr_pack_set_zone(0);
	c = pbr_pixel(f);
	CHECK(((c >> 8) & 255) > 128, "prop lost on exit %08x", c);
	test_night_lamps(f);
	gfx_tex_destroy(t);

	identity(bones);
	identity(bones + 16);
	identity(state.wvp);
	identity(state.world);
	memcpy(cf.vp, VP, sizeof(VP));
	for (int i = 0; i < 4; i++) {
		state.ambient[i] = state.mat_ambient[i] = 1;
		state.tfactor[i] = 0.5f;
	}
	gfx_clear(0, NULL, 3, 0xff000000, 1, 0, VP);
	CHECK(gfx_chars_draw(&cf), "character did not draw");
	readback();
	c = px(16, 16);
	CHECK(((c >> 8) & 255) > 128 && (c & 255) < 64,
	      "missing green character %08x", c);
	item.nbones = 1;
	CHECK(!gfx_chars_draw(&cf), "model used another actor's bone");
}

/* The 256x256 replacement has mips. Its one-pixel source has none. */
static void test_pbr_mips(GfxWorldFrame *f)
{
	GfxTex *rt = gfx_tex_create(GFX_TEX_2D, 21, 128, 128, 1, GFX_USE_RT);
	GfxTex *ds = gfx_tex_create(GFX_TEX_2D, 75, 128, 128, 1, GFX_USE_DEPTH);
	GfxTex *bb = gfx_tex_create(GFX_TEX_2D, 21, 128, 128, 1, GFX_USE_RT);
	GfxScene scene = { 0 };
	float scale = gfx_fx_get("render_scale"), mode = gfx_fx_get("upscale");

	f->mode = 2;
	f->nitem = 1;
	identity(f->proj);
	identity(f->view_proj);
	f->vp[2] = f->vp[3] = 128;
	f->pixel[0] = f->pixel[1] = 1.f / 128;
	identity(scene.view);
	identity(scene.proj);
	memcpy(scene.vp, f->vp, sizeof(scene.vp));
	gfx_set_targets(rt, 0, 0, ds);
	gfx_clear(0, NULL, 3, 0, 1, 0, f->vp);
	gfx_scene_done(rt, &scene);
	for (int i = 0; i <= 2; i++) {
		gfx_fx_set("render_scale", i ? .5f : 1);
		gfx_fx_set("upscale", i);
		gfx_present(bb);
		if (i == 1 && (!gfx_trace.scaler ||
			       strncmp(gfx_trace.scaler, "MetalFX", 7))) {
			puts("SKIP PBR mip scaling without MetalFX");
			break;
		}
		CHECK(!i || (gfx_trace.drawn_w == 64 &&
			     gfx_trace.drawn_h == 64),
		      "PBR mip mode %d did not halve the target", i);
		gfx_clear(0, NULL, 3, 0, 1, 0, f->vp);
		CHECK(gfx_world_draw(f), "mip test draw failed");
		/* Read the world before the scaler filters it. */
		gfx_copy(rt, 0, 0, 64, 64, 2, 2, g_rt, 0, 0, 0, 0);
		readback();
		uint32_t c = px(0, 0);

		/* Spatial picks green at 64. Native and temporal pick red. */
		CHECK(near(c, i == 1 ? 0xff00ff00 : 0xffff0000, 64),
		      "PBR mip mode %d got %08x", i, c);
	}
	gfx_fx_set("render_scale", scale);
	gfx_fx_set("upscale", mode);
	gfx_set_targets(g_rt, 0, 0, g_ds);
	gfx_tex_destroy(rt);
	gfx_tex_destroy(ds);
	gfx_tex_destroy(bb);
}
#endif

/*
 * Mirrored tiles miss the middle pixel by 0.0002 units on each side.
 * Red and green both exceed white under MODULATE2X. Blue stays below
 * the shoulder and alpha uses MODULATE4X.
 */
static void test_world_tiles(int pbr)
{
	struct {
		float x, y, z, nx, ny, nz;
		uint32_t color;
		float u, v;
	} verts[4] = { 0 };
	GfxWorldFrame f = { 0 };
	GfxWorldInst inst[2] = { 0 };
	GfxWorldItem item[2] = { 0 };
	uint32_t texel = 0x20ffa040;
	GfxTex *tex;
	GfxBuf *vb;

	if (!gfx_world_supported())
		return;
	for (int i = 0; i < 4; ++i) {
		verts[i].x = (i & 1) ? 0.03125f : 0.0002f;
		verts[i].y = (i & 2) ? -1 : 1;
		verts[i].z = 0.5f;
		verts[i].nz = -1;
		verts[i].color = 0xffffffff;
		verts[i].u = verts[i].x;
		verts[i].v = -verts[i].y;
	}
	vb = gfx_buf_create(sizeof(verts));
	gfx_buf_upload(vb, verts, sizeof(verts));
	tex = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(tex, 0, 0, &texel, 4);
	for (int i = 0; i < 2; ++i) {
		identity(inst[i].world);
		identity(inst[i].world_inv);
		inst[i].world[0] = inst[i].world_inv[0] = i ? -1 : 1;
		for (int j = 0; j < 3; ++j)
			inst[i].ambient[j] = 1;
		memset(inst[i].light, -1, sizeof(inst[i].light));
		item[i].inst = i;
		item[i].vb = vb;
		item[i].tex = tex;
		item[i].flags = GFX_WORLD_TWOSIDED;
		item[i].prim = GFX_TRIANGLESTRIP;
		item[i].count = 2;
	}
	identity(f.view);
	identity(f.proj);
	f.proj[0] = 32;
	memcpy(f.view_proj, f.proj, sizeof(f.proj));
	memcpy(f.vp, VP, sizeof(VP));
	f.pixel[0] = 1.0f / W;
	f.pixel[1] = 1.0f / H;
	f.inst = inst;
	f.item = item;
	f.ninst = f.nitem = 2;
	for (f.mode = 1; f.mode <= 2; ++f.mode) {
		gfx_clear(0, NULL, 3, 0xff000000, 1.0f, 0, VP);
		CHECK(gfx_world_draw(&f), "world tiles did not draw");
		readback();
		CHECK(near(px(8, 16), 0x80f4ea80, 1),
		      "world highlights %u: %08x", f.mode, px(8, 16));
		CHECK(px(16, 16) == px(8, 16) && px(24, 16) == px(8, 16),
		      "world edge %u: %08x", f.mode, px(16, 16));
	}
#ifdef __APPLE__
	if (pbr) {
		test_pbr(&f, item);
		texel = 0xff0067ff;
		gfx_tex_upload(tex, 0, 0, &texel, 4);
		item[0].tex = tex;
		item[0].mesh_hash = 0;
		for (int i = 0; i < 4; ++i) {
			verts[i].x = (i & 1) ? 1 : -1;
			verts[i].u = i & 1;
			verts[i].v = i >> 1;
		}
		gfx_buf_upload(vb, verts, sizeof(verts));
		test_pbr_mips(&f);
	}
#endif
	gfx_buf_destroy(vb);
	gfx_tex_destroy(tex);
}

static void test_texture(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	/* 2x2: red green / blue white, point sampled over a 16x16 quad */
	uint32_t tex[4] = { 0xFFFF0000u, 0xFF00FF00u, 0xFF0000FFu,
			    0xFFFFFFFFu };
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 2, 2, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(t, 0, 0, tex, 8);
	GfxDraw d;
	defaults(&d);
	layout_ui(&d);
	d.fs.st[0].tex = 1;
	d.tex[0] = t;
	d.samp[0] = (GfxSampler){ 3, 3, 3, 1, 1, 0, 1, 0, 0 };
	UiVert v[4];
	quad(v, 0, 0, 16, 16, 0xFFFFFFFFu, 0.5f);
	draw_ui(&d, v);
	readback();
	CHECK(px(2, 2) == 0xFFFF0000u && px(12, 2) == 0xFF00FF00u &&
		      px(2, 12) == 0xFF0000FFu && px(12, 12) == 0xFFFFFFFFu,
	      "texture: %08x %08x %08x %08x", px(2, 2), px(12, 2), px(2, 12),
	      px(12, 12));

	/* modulated by the vertex color */
	quad(v, 16, 0, 32, 16, 0xFF808080u, 0.5f);
	draw_ui(&d, v);
	readback();
	CHECK(near(px(28, 12), 0xFF808080u, 1), "modulate: %08x", px(28, 12));
	gfx_tex_destroy(t);

	/* R5G6B5 and DXT1 */
	uint16_t t565[4] = { 0xF800, 0x07E0, 0x001F, 0xFFFF };
	t = gfx_tex_create(GFX_TEX_2D, 23, 2, 2, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(t, 0, 0, t565, 4);
	d.tex[0] = t;
	quad(v, 0, 16, 16, 32, 0xFFFFFFFFu, 0.5f);
	draw_ui(&d, v);
	readback();
	CHECK(px(2, 18) == 0xFFFF0000u && px(12, 18) == 0xFF00FF00u &&
		      px(2, 28) == 0xFF0000FFu,
	      "R5G6B5: %08x %08x %08x", px(2, 18), px(12, 18), px(2, 28));
	gfx_tex_destroy(t);

	/* one DXT1 block, every texel color0 = pure green (0x07E0) */
	uint8_t dxt[8] = { 0xE0, 0x07, 0xE0, 0x07, 0, 0, 0, 0 };
	t = gfx_tex_create(GFX_TEX_2D, 0x31545844u /* DXT1 */, 4, 4, 1,
			   GFX_USE_SAMPLE);
	gfx_tex_upload(t, 0, 0, dxt, 8);
	d.tex[0] = t;
	quad(v, 16, 16, 32, 32, 0xFFFFFFFFu, 0.5f);
	draw_ui(&d, v);
	readback();
	CHECK(px(24, 24) == 0xFF00FF00u, "DXT1: %08x", px(24, 24));
	gfx_tex_destroy(t);
}

static void test_sdf(void)
{
	if (!gfx_sdf_supported())
		return;
	/*
	 * 8x1 step: R=0 left half, R=255 right half, grey B=0xCC. Over 32 px
	 * (4 px/texel, dFdx = 0.25), D3D integer pixel centers put u=0.5 at
	 * x=16, while x=15 (sd.r=0.25) and x=17 (sd.r=0.75) verify 1-pixel
	 * gradient sharpening.
	 */
	uint32_t ramp[8] = {
		0x000000CCu, 0x000000CCu, 0x000000CCu, 0x000000CCu,
		0x00FF00CCu, 0x00FF00CCu, 0x00FF00CCu, 0x00FF00CCu
	};
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 8, 1, 1, GFX_USE_SAMPLE);
	GfxDraw d;
	UiVert v[4];

	gfx_tex_upload(t, 0, 0, ramp, 32);
	defaults(&d);
	layout_ui(&d);
	d.tex[0] = t;
	d.samp[0].min = 2;
	d.samp[0].mag = 2;
	d.samp[0].addr_u = 3;
	d.samp[0].addr_v = 3;
	d.fs.st[0].tex = 3;
	quad(v, 0, 0, 32, 32, 0xFFFFFFFFu, 0.5f);
	gfx_clear(0, NULL, 3, 0x00000000u, 1.0f, 0, VP);
	draw_ui(&d, v);
	readback();
	CHECK(px(4, 8) == 0x00000000u, "sdf outside: %08x", px(4, 8));
	CHECK(px(15, 8) == 0x00000000u, "sdf sharp out: %08x", px(15, 8));
	CHECK(near(px(16, 8), 0x40CCCCCCu, 3), "sdf edge: %08x", px(16, 8));
	CHECK(near(px(17, 8), 0x80CCCCCCu, 2), "sdf sharp in: %08x", px(17, 8));
	CHECK(near(px(28, 8), 0x80CCCCCCu, 2), "sdf inside: %08x", px(28, 8));

	/* tex 4: premultiplied by coverage before the 0-128 alpha scale */
	d.fs.st[0].tex = 4;
	gfx_clear(0, NULL, 3, 0x00000000u, 1.0f, 0, VP);
	draw_ui(&d, v);
	readback();
	CHECK(near(px(16, 8), 0x40666666u, 3), "sdfa edge: %08x", px(16, 8));
	CHECK(near(px(28, 8), 0x80CCCCCCu, 2), "sdfa inside: %08x", px(28, 8));
	gfx_tex_destroy(t);

	/* rim-only pixel (R=0x20, G=0xE0, B=0xCC, A=0x80): black, half alpha */
	uint32_t rim = 0x8020E0CCu;

	t = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(t, 0, 0, &rim, 4);
	d.tex[0] = t;
	d.fs.st[0].tex = 3;
	gfx_clear(0, NULL, 3, 0x00000000u, 1.0f, 0, VP);
	draw_ui(&d, v);
	readback();
	CHECK(near(px(16, 8), 0x40000000u, 2), "sdf rim: %08x", px(16, 8));
	gfx_tex_destroy(t);
}

static void test_alpha(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	GfxDraw d;
	defaults(&d);
	layout_ui(&d);
	d.fs.st[0] = (GfxStage){
		2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2
	}; /* diffuse only */
	/* alpha test GREATER 0x80: a 0x40-alpha quad is discarded */
	d.fs.alpha_func = 5;
	d.u.params[1] = 128;
	UiVert v[4];
	quad(v, 0, 0, 16, 16, 0x40FFFFFFu, 0.5f);
	draw_ui(&d, v);
	/* blending SRCALPHA / INVSRCALPHA at 50% over black */
	d.fs.alpha_func = 8;
	d.pipe.blend = 1, d.pipe.src = 5, d.pipe.dst = 6, d.pipe.op = 1;
	quad(v, 16, 0, 32, 16, 0x80FFFFFFu, 0.5f);
	draw_ui(&d, v);
	readback();
	CHECK(px(8, 8) == 0xFF000000u, "alpha test: %08x", px(8, 8));
	CHECK(near(px(24, 8) & 0xFFFFFF, 0x808080u, 2), "blend: %08x",
	      px(24, 8));
}

static void test_depth(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	GfxDraw d;
	defaults(&d);
	layout_ui(&d);
	d.fs.st[0] = (GfxStage){ 2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2 };
	d.depth.zenable = 1, d.depth.zwrite = 1, d.depth.zfunc = 4;
	UiVert v[4];
	quad(v, 0, 0, 32, 32, 0xFFFF0000u, 0.25f);
	draw_ui(&d, v);
	quad(v, 0, 0, 16, 16, 0xFF00FF00u, 0.75f); /* behind: hidden */
	draw_ui(&d, v);
	quad(v, 16, 16, 32, 32, 0xFF0000FFu, 0.1f); /* in front */
	draw_ui(&d, v);
	readback();
	CHECK(px(8, 8) == 0xFFFF0000u && px(24, 24) == 0xFF0000FFu,
	      "depth: %08x %08x", px(8, 8), px(24, 24));
}

/* XYZ | NORMAL (FVF 0x012) through the transform and one directional light */
static void test_lighting(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	GfxDraw d;
	defaults(&d);
	float vert[4][6] = { { -1, 1, 0.5f, 0, 0, -1 },
			     { 1, 1, 0.5f, 0, 0, -1 },
			     { -1, -1, 0.5f, 0, 0, -1 },
			     { 1, -1, 0.5f, 0, 0, -1 } };
	d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.vs.el[3] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.u.stride[0] = 24, d.u.offset[3] = 12;
	d.vs.lighting = 1, d.vs.nlights = 1, d.vs.light_type[0] = 3,
	d.vs.normalize = 1;
	d.fs.st[0] = (GfxStage){ 2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2 };
	float half[4] = { 0.5f, 0.5f, 0.5f, 1 };
	memcpy(d.u.mat_d, half, 16);
	/* light straight at the surface (toward the light: -z), white; ambient 0.25 on a 1.0 material */
	d.u.light[0].diffuse[0] = d.u.light[0].diffuse[1] =
		d.u.light[0].diffuse[2] = 1;
	d.u.light[0].dir[2] = -1;
	d.u.ambient[0] = d.u.ambient[1] = d.u.ambient[2] = 0.25f;
	d.u.mat_a[0] = d.u.mat_a[1] = d.u.mat_a[2] = 1;
	d.data[0] = vert, d.size[0] = sizeof vert;
	d.prim = GFX_TRIANGLESTRIP, d.count = 2;
	gfx_draw(&d);
	readback();
	/* 0.25 ambient + 0.5 diffuse = 0.75 */
	CHECK(near(px(16, 16), 0xFFBFBFBFu, 2), "lighting: %08x", px(16, 16));
	/* specular with Power == 0 and l == -V: must stay finite, not NaN */
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	float vert2[4][6] = { { -1, 1, 0.5f, 0, 0, 1 },
			      { 1, 1, 0.5f, 0, 0, 1 },
			      { -1, -1, 0.5f, 0, 0, 1 },
			      { 1, -1, 0.5f, 0, 0, 1 } };
	d.vs.specular = 1;
	d.fs.specular_add = 1;
	d.u.params[0] = 0.0f;
	d.u.mat_s[0] = d.u.mat_s[1] = d.u.mat_s[2] = d.u.mat_s[3] = 1;
	d.u.light[0].specular[0] = d.u.light[0].specular[1] =
		d.u.light[0].specular[2] = 1;
	d.u.light[0].dir[2] = 1;
	d.data[0] = vert2;
	d.size[0] = sizeof(vert2);
	gfx_draw(&d);
	readback();
	CHECK(near(px(16, 16), 0xFFBFBFBFu, 2), "lighting specular edge: %08x",
	      px(16, 16));
	/* specular with Power == 0 and ndh > 0: (N.H)^0 == 1 -> +0.125 */
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	d.u.mat_s[0] = d.u.mat_s[1] = d.u.mat_s[2] = 0.125f;
	d.u.light[0].dir[2] = -1;
	d.data[0] = vert;
	d.size[0] = sizeof(vert);
	gfx_draw(&d);
	readback();
	CHECK(near(px(16, 16), 0xFFDFDFDFu, 2),
	      "lighting specular power 0: %08x", px(16, 16));
}

/* A point light just before the middle of a large quad: lit per pixel (light 2) its pool shows in
 * the middle; lit per vertex (light 0, and light 1: there the sun is per pixel, the game's torches
 * per vertex), the corners (almost edge-on to it) are all there is, and the middle stays dark. */
static void test_pixel_lighting(void)
{
	static const float modes[3] = { 2, 0, 1 };
	for (int pass = 0; pass < 3; ++pass) {
#ifdef FFXI_ANDROID_VULKAN
		if (pass == 0) {
			puts("gfx_test: skip per-pixel lighting (light 2): no Modern FX on Android");
			continue;
		}
#endif
		gfx_fx_set("light", modes[pass]);
		gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
		GfxDraw d;
		defaults(&d);
		float vert[4][6] = { { -1, 1, 0.5f, 0, 0, -1 },
				     { 1, 1, 0.5f, 0, 0, -1 },
				     { -1, -1, 0.5f, 0, 0, -1 },
				     { 1, -1, 0.5f, 0, 0, -1 } };
		d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
		d.vs.el[3] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
		d.u.stride[0] = 24, d.u.offset[3] = 12;
		d.vs.lighting = 1, d.vs.nlights = 1, d.vs.light_type[0] = 1,
		d.vs.normalize = 1;
		d.fs.st[0] = (GfxStage){ 2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2 };
		d.u.mat_d[0] = d.u.mat_d[1] = d.u.mat_d[2] = d.u.mat_d[3] = 1;
		d.u.light[0].diffuse[0] = d.u.light[0].diffuse[1] =
			d.u.light[0].diffuse[2] = 1;
		d.u.light[0].pos[2] = 0.4f, d.u.light[0].pos[3] = 10.0f;
		d.u.light[0].att[0] = 1;
		d.data[0] = vert, d.size[0] = sizeof vert;
		d.prim = GFX_TRIANGLESTRIP, d.count = 2;
		gfx_draw(&d);
		readback();
		uint32_t c = px(W / 2, H / 2) & 255;
		if (pass == 0)
			CHECK(c >= 230,
			      "per-pixel lighting: middle %u (want the light's pool)",
			      c);
		else
			CHECK(c <= 40,
			      "per-vertex point light (light %g): middle %u (want dark, from the corners)",
			      modes[pass], c);
	}
	gfx_fx_set("light", 0.0f);
}

static void test_fog(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	GfxDraw d;
	defaults(&d);
	layout_ui(&d);
	d.fs.st[0] = (GfxStage){ 2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2 };
	/* linear table fog from 0 to 2 on w = 1 (rhw 1): half fogged toward white */
	d.fs.fog = 3;
	d.u.params[2] = 0, d.u.params[3] = 2;
	d.u.fogcolor[0] = d.u.fogcolor[1] = d.u.fogcolor[2] = 1;
	UiVert v[4];
	quad(v, 0, 0, 32, 32, 0xFF000000u, 0.5f);
	draw_ui(&d, v);
	readback();
	CHECK(near(px(16, 16), 0xFF808080u, 2), "fog: %08x", px(16, 16));
	/* degenerate linear fog (start == end == w): finite, fully fogged */
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	d.u.params[2] = 1;
	d.u.params[3] = 1;
	draw_ui(&d, v);
	readback();
	CHECK(near(px(16, 16), 0xFFFFFFFFu, 2), "fog equal start/end: %08x",
	      px(16, 16));
}

static void test_shaders(void)
{
	gfx_clear(0, NULL, 3, 0xFF000000u, 1.0f, 0, VP);
	/* vs.1.1: m4x4 oPos, v0, c0 / mov oD0, c4 / mov oT0, v7 */
	static const uint32_t vs[] = {
		0xFFFE0101u,
		20,
		0x80000000u | (4u << 28) | (0xFu << 16),
		0x80000000u | (1u << 28) | (0xE4u << 16),
		0x80000000u | (2u << 28) | (0xE4u << 16),
		1,
		0x80000000u | (5u << 28) | (0xFu << 16),
		0x80000000u | (2u << 28) | (0xE4u << 16) | 4,
		1,
		0x80000000u | (6u << 28) | (0xFu << 16),
		0x80000000u | (1u << 28) | (0xE4u << 16) | 7,
		0x0000FFFFu,
	};
	/* ps.1.1: tex t0 / mul r0, t0, v0 */
	static const uint32_t ps[] = {
		0xFFFF0101u,
		66,
		0x80000000u | (3u << 28) | (0xFu << 16),
		5,
		0x80000000u | (0xFu << 16),
		0x80000000u | (3u << 28) | (0xE4u << 16),
		0x80000000u | (1u << 28) | (0xE4u << 16),
		0x0000FFFFu,
	};
	GfxDraw d;
	defaults(&d);
	d.vs.prog = 1, d.fs.prog = 1, d.vs_tokens = vs, d.ps_tokens = ps;
	d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.vs.el[7] = (GfxElem){ 1, 0, GFX_FLOAT2, 0 };
	d.vs.ntex = 8;
	d.u.stride[0] = 20, d.u.offset[7] = 12;
	identity(&d.u.vsc[0][0]); /* c0..c3 */
	d.u.vsc[4][0] = 1, d.u.vsc[4][1] = 0.5f, d.u.vsc[4][2] = 0,
	d.u.vsc[4][3] = 1;
	uint32_t white = 0xFFFFFFFFu;
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(t, 0, 0, &white, 4);
	d.tex[0] = t;
	d.fs.st[0].tex = 1;
	d.samp[0] = (GfxSampler){ 3, 3, 3, 1, 1, 0, 1, 0, 0 };
	float vert[4][5] = { { -1, 1, 0.5f, 0, 0 },
			     { 1, 1, 0.5f, 1, 0 },
			     { -1, -1, 0.5f, 0, 1 },
			     { 1, -1, 0.5f, 1, 1 } };
	d.data[0] = vert, d.size[0] = sizeof vert;
	d.prim = GFX_TRIANGLESTRIP, d.count = 2;
	gfx_draw(&d);
	readback();
	CHECK(near(px(16, 16), 0xFFFF8000u, 2), "vs/ps 1.1: %08x", px(16, 16));
	gfx_tex_destroy(t);
}

/* every texture op and argument form, fog mode, light type and coordinate source: all must build */
static void test_sweep(void)
{
	uint32_t before = gfx_failures();
	GfxDraw d;
	UiVert v[4];
	quad(v, 0, 0, 1, 1, 0xFFFFFFFFu, 0.5f);
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
	GfxTex *cube =
		gfx_tex_create(GFX_TEX_CUBE, 21, 1, 1, 1, GFX_USE_SAMPLE);
	for (int op = 1; op <= 26; ++op)
		for (int form = 0; form < 3; ++form) {
			defaults(&d);
			layout_ui(&d);
			int mod = form == 1 ? 0x10 : form == 2 ? 0x20 : 0;
			d.fs.nstages = 2;
			d.fs.st[0] = (GfxStage){ (uint8_t)op,
						 (uint8_t)(2 | mod),
						 (uint8_t)(0 | mod),
						 3,
						 (uint8_t)(op > 1 ? op : 2),
						 2,
						 0,
						 4,
						 1,
						 1,
						 0,
						 2 };
			d.fs.st[1] =
				(GfxStage){ (uint8_t)op, 1, (uint8_t)(5 | mod),
					    4,		 1, 1,
					    1,		 1, 5,
					    2,		 0, 3 };
			d.tex[0] = t, d.tex[1] = cube;
			d.fs.specular_add = (uint8_t)(op & 1);
			d.fs.fog = (uint8_t)(op % 5);
			d.fs.alpha_func = (uint8_t)(op % 9);
			d.vs.ntex = 2;
			draw_ui(&d, v);
		}
	for (int lt = 1; lt <= 3; ++lt)
		for (int gen = 0; gen < 4; ++gen) {
			defaults(&d);
			float vert[3][8] = { { 0 } };
			d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
			d.vs.el[3] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
			d.vs.el[7] = (GfxElem){ 1, 0, GFX_FLOAT2, 0 };
			d.u.stride[0] = 32, d.u.offset[3] = 12,
			d.u.offset[7] = 24;
			d.vs.lighting = 1, d.vs.specular = 1,
			d.vs.localviewer = (uint8_t)(gen & 1);
			d.vs.nlights = 3, d.vs.light_type[0] = (uint8_t)lt,
			d.vs.light_type[1] = 3, d.vs.light_type[2] = 1;
			d.vs.src_diffuse = (uint8_t)(gen % 3);
			d.vs.fog_vertex = (uint8_t)gen,
			d.vs.range_fog = (uint8_t)(lt & 1);
			d.vs.ntex = 2, d.vs.tci[0] = (uint8_t)(gen << 4),
			d.vs.ttf[0] = (uint8_t)(gen ? 3 : 2), d.vs.tci[1] = 0,
			d.vs.ttf[1] = 0x82;
			d.fs.nstages = 2;
			d.fs.st[1] = (GfxStage){ 4, 2, 1, 1, 2, 2,
						 1, 1, 1, 1, 1, 3 };
			d.tex[0] = d.tex[1] = t;
			d.fs.st[0].tex = 1;
			d.fs.fog = (uint8_t)(gen ? 4 : 0);
			d.vs.flat = d.fs.flat = (uint8_t)(lt == 2);
			d.data[0] = vert, d.size[0] = sizeof vert;
			d.prim = GFX_TRIANGLEFAN, d.count = 1;
			gfx_draw(&d);
		}
	gfx_finish();
	gfx_tex_destroy(t);
	gfx_tex_destroy(cube);
	CHECK(gfx_failures() == before, "%u keys failed to build",
	      gfx_failures() - before);
}

/* frames to a window: a back buffer the size of the window, cleared and drawn, presented */
static void run_window(SDL_Window *win)
{
	int ww = 0, wh = 0;
	SDL_GetWindowSizeInPixels(win, &ww, &wh);
	GfxTex *bb = gfx_tex_create(GFX_TEX_2D, 22, (uint32_t)ww, (uint32_t)wh,
				    1, GFX_USE_RT);
	uint32_t vp[6] = { 0, 0, (uint32_t)ww, (uint32_t)wh, 0, 0x3F800000u };
	gfx_set_targets(bb, 0, 0, NULL);
	Uint64 end = SDL_GetTicks() + 2000;
	for (int frame = 0; SDL_GetTicks() < end; ++frame) {
		SDL_Event e;
		while (SDL_PollEvent(&e))
			;
		gfx_clear(0, NULL, 1, 0xFF203040u, 1.0f, 0, vp);
		GfxDraw d;
		defaults(&d);
		layout_ui(&d);
		d.u.vp[2] = (float)ww, d.u.vp[3] = (float)wh;
		memcpy(d.vp, vp, sizeof vp);
		d.fs.st[0] = (GfxStage){ 2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2 };
		float x = (float)(frame % 120) / 120.0f * (float)(ww - 64);
		UiVert v[4];
		quad(v, x, (float)wh / 2 - 32, x + 64, (float)wh / 2 + 32,
		     0xFFFFA000u, 0.5f);
		draw_ui(&d, v);
		gfx_present(bb);
	}
	gfx_tex_destroy(bb);
}

/* --- the scene effects (gfx_scene_done, fx on) ---------------------------------------------------------
 * A 128x128 scene through a 90-degree perspective camera, left- or right-handed (FFXI's is
 * right-handed: the scene is at negative z), made of flat-colored quads; each test turns on the one
 * effect it checks. */
enum { SS = 128 };
static GfxTex *g_srt, *g_sds;
static float g_sproj[16], g_sz;
static int
	g_sindoors; /* scene_end's GfxScene.indoors: a zone's fixed light, not the sky's sun */
static float
	g_scam_x; /* scene_quad's camera: at x in the world (its quads given in view space, placed in the world) */
static uint32_t g_spx[SS * SS];
static const uint32_t SVP[6] = { 0, 0, SS, SS, 0, 0x3F800000u };

static void fx_only(const char *on, float v)
{
	static const char *const all[] = { "ao",    "fog",    "bloom", "rays",
					   "grade", "shadow", "sun" };
	for (size_t i = 0; i < sizeof all / sizeof all[0]; ++i)
		gfx_fx_set(all[i], 0.0f);
	if (on)
		gfx_fx_set(on, v);
}

static void scene_begin(int rh, uint32_t clear)
{
	if (!g_srt)
		g_srt = gfx_tex_create(GFX_TEX_2D, 21, SS, SS, 1, GFX_USE_RT),
		g_sds = gfx_tex_create(GFX_TEX_2D, 75, SS, SS, 1,
				       GFX_USE_DEPTH);
	gfx_set_targets(g_srt, 0, 0, g_sds);
	gfx_clear(0, NULL, 3, clear, 1.0f, 0, SVP);
	/* PerspectiveFovLH / RH: 90 degrees, square, near 0.5, far 100 */
	float zn = 0.5f, zf = 100.0f;
	g_sz = rh ? -1.0f : 1.0f;
	memset(g_sproj, 0, sizeof g_sproj);
	g_sproj[0] = g_sproj[5] = 1.0f, g_sproj[10] = g_sz * zf / (zf - zn),
	g_sproj[11] = g_sz, g_sproj[14] = -zn * zf / (zf - zn);
}

/* a quad (strip order) in view space, z given as a distance in front of the camera, of one color */
static void scene_quad(float q[4][3], uint32_t color)
{
	GfxDraw d;
	defaults(&d);
	/* the world matrix the identity, as a character's is: the vertices in the world, wv the view */
	identity(d.u.wv);
	d.u.wv[12] = -g_scam_x;
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			d.u.wvp[i * 4 + j] =
				d.u.wv[i * 4] * g_sproj[j] +
				d.u.wv[i * 4 + 1] * g_sproj[4 + j] +
				d.u.wv[i * 4 + 2] * g_sproj[8 + j] +
				d.u.wv[i * 4 + 3] * g_sproj[12 + j];
	d.u.vp[2] = d.u.vp[3] = SS;
	memcpy(d.vp, SVP, sizeof SVP);
	d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.u.stride[0] = 12;
	d.fs.st[0] = (GfxStage){
		2, 3, 1, 1, 2, 3, 1, 1, 1, 0, 0, 2
	}; /* SELECTARG1(TFACTOR) */
	d.u.tfactor[0] = ((color >> 16) & 255) / 255.0f,
	d.u.tfactor[1] = ((color >> 8) & 255) / 255.0f;
	d.u.tfactor[2] = (color & 255) / 255.0f, d.u.tfactor[3] = 1.0f;
	d.depth.zenable = 1, d.depth.zwrite = 1, d.depth.zfunc = 4;
	d.caster = 1;
	float v[4][3];
	for (int i = 0; i < 4; ++i)
		v[i][0] = q[i][0] + g_scam_x, v[i][1] = q[i][1],
		v[i][2] = q[i][2] * g_sz;
	d.data[0] = v, d.size[0] = sizeof v;
	d.prim = GFX_TRIANGLESTRIP, d.count = 2;
	gfx_draw(&d);
}

/* scene_end's, with the camera at x = cam_x in the world (the view a translation: what is drawn, in
 * view space, stays put) and the light's color and the ambient given */
static void scene_end_at(const float *sun, uint32_t fog, float cam_x,
			 float sun_light, float ambient)
{
	GfxScene sc;
	memset(&sc, 0, sizeof sc);
	memcpy(sc.proj, g_sproj, 64);
	identity(sc.view);
	sc.view[12] = -cam_x;
	memcpy(sc.vp, SVP, sizeof SVP);
	sc.ambient[0] = sc.ambient[1] = sc.ambient[2] = ambient;
	if (sun) {
		float l = sqrtf(sun[0] * sun[0] + sun[1] * sun[1] +
				sun[2] * sun[2]);
		sc.sun_dir[0] = sun[0] / l, sc.sun_dir[1] = sun[1] / l,
		sc.sun_dir[2] = sun[2] / l * g_sz, sc.sun_dir[3] = 1;
		sc.sun_color[0] = sc.sun_color[1] = sc.sun_color[2] = sun_light;
	}
	sc.fog[2] = 1.0f; /* the game fogged its world */
	sc.fogcolor[0] = ((fog >> 16) & 255) / 255.0f,
	sc.fogcolor[1] = ((fog >> 8) & 255) / 255.0f,
	sc.fogcolor[2] = (fog & 255) / 255.0f;
	gfx_scene_done(g_srt, &sc);
	gfx_tex_read(g_srt, 0, 0, g_spx, SS * 4);
}

/* the scene done, with a directional light toward sun (view space, left-handed; NULL for none) and
 * a fog color; its pixels read back */
static void scene_end(const float *sun, uint32_t fog)
{
	GfxScene sc;
	memset(&sc, 0, sizeof sc);
	memcpy(sc.proj, g_sproj, 64);
	identity(sc.view);
	memcpy(sc.vp, SVP, sizeof SVP);
	if (sun) {
		float l = sqrtf(sun[0] * sun[0] + sun[1] * sun[1] +
				sun[2] * sun[2]);
		sc.sun_dir[0] = sun[0] / l, sc.sun_dir[1] = sun[1] / l,
		sc.sun_dir[2] = sun[2] / l * g_sz, sc.sun_dir[3] = 1;
		sc.sun_color[0] = sc.sun_color[1] = sc.sun_color[2] = 1;
	}
	sc.fog[2] = 1.0f; /* the game fogged its world */
	sc.fogcolor[0] = ((fog >> 16) & 255) / 255.0f,
	sc.fogcolor[1] = ((fog >> 8) & 255) / 255.0f,
	sc.fogcolor[2] = (fog & 255) / 255.0f;
	sc.indoors = g_sindoors;
	gfx_scene_done(g_srt, &sc);
	gfx_tex_read(g_srt, 0, 0, g_spx, SS * 4);
}

static uint32_t spx(int x, int y, int shift)
{
	return (g_spx[y * SS + x] >> shift) & 255;
}

/* a wall 6 ahead and a floor 3 below meeting it (at row 96) */
static void wall_and_floor(uint32_t color)
{
	float wall[4][3] = {
		{ -8, 8, 6 }, { 8, 8, 6 }, { -8, -3, 6 }, { 8, -3, 6 }
	};
	float floor[4][3] = {
		{ -8, -3, 6 }, { 8, -3, 6 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	scene_quad(wall, color);
	scene_quad(floor, color);
}

/* Occlusion darkens the wall where it meets the floor and leaves the open wall as it was: at each
 * quality (its taps a frame), by 10 levels or more (of 140) in a single frame. The wall is mid grey: what is near
 * white glows (fx_comp), and the occlusion leaves it. */
static void test_scene_ao(int rh)
{
	for (int q = 0; q < 3; ++q) {
		fx_only("ao", 0.8f);
		gfx_fx_set("ao_quality", (float)q);
		scene_begin(rh, 0xFF000000u);
		wall_and_floor(0xFF8C8C8Cu);
		scene_end(NULL, 0);
		uint32_t open = spx(64, 30, 0), corner = spx(64, 94, 0);
		CHECK(open >= 130 && open <= 150,
		      "occlusion (%s, quality %d): open wall %u (want about 140)",
		      rh ? "RH" : "LH", q, open);
		CHECK(corner + 10 <= open,
		      "occlusion (%s, quality %d): wall at the floor %u (want 10 darker than %u)",
		      rh ? "RH" : "LH", q, corner, open);
	}
	gfx_fx_set("ao_quality", 0.0f);
}

/* A block floating 0.7 before a wall (inside the occlusion's reach, but far nearer the camera than
 * the wall) leaves no halo on it: it hides the wall, it does not shade it. */
static void test_scene_ao_halo(void)
{
	fx_only("ao", 1.0f);
	scene_begin(1, 0xFF000000u);
	float wall[4][3] = {
		{ -8, 8, 6 }, { 8, 8, 6 }, { -8, -8, 6 }, { 8, -8, 6 }
	};
	float block[4][3] = { { -0.5f, 0.5f, 5.3f },
			      { 0.5f, 0.5f, 5.3f },
			      { -0.5f, -0.5f, 5.3f },
			      { 0.5f, -0.5f, 5.3f } };
	scene_quad(wall, 0xFFFFFFFFu);
	scene_quad(block, 0xFFFFFFFFu);
	scene_end(NULL, 0);
	/* the block spans 64 +- 6 pixels; the wall 3 pixels past its edge */
	uint32_t beside = spx(73, 64, 0), below = spx(64, 73, 0);
	CHECK(beside >= 245 && below >= 245,
	      "occlusion: wall around a floating block %u %u (want no halo)",
	      beside, below);
}

/* Height fog: the far wall takes more of the fog's color than the floor just ahead; with height
 * falloff, the floor (below the camera) more than the wall's top at the same distance. */
static void test_scene_fog(void)
{
	fx_only("fog", 0.08f);
	gfx_fx_set("fog_falloff", 0.0f), gfx_fx_set("fog_max", 1.0f);
	scene_begin(1, 0xFF000000u);
	wall_and_floor(0xFFFFFFFFu);
	scene_end(NULL, 0xFFFF0000u);
	uint32_t far_g = spx(64, 40, 8), near_g = spx(64, 126, 8),
		 far_r = spx(64, 40, 16);
	CHECK(far_r >= 250 && far_g <= 200, "fog: far wall %u/%u (want red)",
	      far_r, far_g);
	CHECK(near_g >= far_g + 25,
	      "fog: near floor green %u, far wall %u (want less fog near)",
	      near_g, far_g);
	/* falloff: more fog below the camera than above it, at the wall */
	gfx_fx_set("fog_falloff", 0.5f), gfx_fx_set("fog_height", 0.0f);
	scene_begin(1, 0xFF000000u);
	wall_and_floor(0xFFFFFFFFu);
	scene_end(NULL, 0xFFFF0000u);
	uint32_t high = spx(64, 20, 8), low = spx(64, 90, 8);
	CHECK(low + 20 < high,
	      "fog: below the camera %u, above %u (want more fog below)", low,
	      high);
	/* from one frame to the next the fog's color eases: red, then blue is still mostly red */
	gfx_fx_set("fog_falloff", 0.0f);
	scene_begin(1, 0xFF000000u);
	wall_and_floor(0xFF000000u);
	scene_end(NULL, 0xFFFF0000u);
	gfx_present(NULL);
	scene_begin(1, 0xFF000000u);
	wall_and_floor(0xFF000000u);
	scene_end(NULL, 0xFF0000FFu);
	uint32_t r = spx(64, 40, 16), b = spx(64, 40, 0);
	CHECK(r > 2 * b,
	      "fog: a new color the next frame %u red, %u blue (want it eased: mostly red)",
	      r, b);
	gfx_fx_set("fog_falloff", 0.08f), gfx_fx_set("fog_height", 2.0f),
		gfx_fx_set("fog_max", 0.5f);
}

#ifdef __APPLE__
/*
 * Both walls lie beyond the shadow march. The one-pixel post at
 * column 75 falls between the rays at both resolutions.
 */
static void draw_fog_skyline(int q)
{
	GfxShadowFrame sh = { .size = 64,
			      .ncascades = 1,
			      .dir = { 0, -1, 0, 1 },
			      .strength = 1,
			      .c = { { .radius = 100, .valid = 1 } } };
	GfxScene sc = { .fog = { 0, 30, 1 },
			.fogcolor = { 1, 0, 0 },
			.sun_color = { 0, 1, 0 },
			.sun_dir = { 0, -1, 0, 1 } };
	float back[4][3] = {
		{ -90, 90, 90 }, { 0, 90, 90 }, { -90, -90, 90 }, { 0, -90, 90 }
	};
	float wall[4][3] = {
		{ -8, 64, 64 }, { 0, 64, 64 }, { -8, -64, 64 }, { 0, -64, 64 }
	};
	float post[4][3] = {
		{ 11, 64, 64 }, { 12, 64, 64 }, { 11, -64, 64 }, { 12, -64, 64 }
	};

	identity(sc.view);
	memcpy(sc.vp, SVP, sizeof(SVP));
	if (q)
		gfx_fx_set("shafts_q", q);
	scene_begin(1, 0xFF000000u);
	memcpy(sc.proj, g_sproj, sizeof(g_sproj));
	gfx_shadow_begin(q ? &sh : NULL);
	scene_quad(back, 0xFF0000FFu);
	scene_quad(wall, 0xFF0000FFu);
	scene_quad(post, 0xFF0000FFu);
	gfx_scene_done(g_srt, &sc);
	gfx_tex_read(g_srt, 0, 0, g_spx, SS * 4);
}

static void test_fog_skyline(void)
{
	const uint32_t *row = &g_spx[64 * SS];

	if (gfx_window_flags() & SDL_WINDOW_VULKAN)
		return;
	fx_only(NULL, 0);
	gfx_fx_set("aa", 0);
	gfx_fx_set("fog_modern", 1);
	gfx_fx_set("fog_thin", 0);
	gfx_fx_set("fog_ground", 0);
	gfx_fx_set("post_shafts", 1);
	gfx_fx_set("shafts_g", 0);
	for (int q = 0; q <= 2; ++q) {
		gfx_fx_set("fog_density", 1);
		draw_fog_skyline(q);
		/* Red air over blue walls. Only the walls supply blue. */
		for (int x = 55; x <= 63; x += 8) {
			float z = x == 55 ? 90.0f : 64.0f;
			float dx = (x - 63.5f) / 64.0f;
			float dist = z * sqrtf(1.0f + dx * dx);
			int blue = (int)roundf(255 * exp2f(-dist / 30.0f));
			int b = spx(x, 64, 0), r = spx(x, 64, 16);

			CHECK(abs(b - blue) <= 2 && abs(r + blue - 255) <= 2,
			      "fog %d wall at %.1f got %#x, want %d blue", q,
			      dist, row[x], blue);
		}
		CHECK(near(row[75], row[63], 4),
		      "fog %d post %#x differs from wall %#x", q, row[75],
		      row[63]);
		gfx_present(NULL);
		if (!q)
			continue;
		gfx_fx_set("fog_density", 3);
		draw_fog_skyline(q);
		/* Full sun overhead with an isotropic phase gives 0.35 / 4. */
		CHECK(spx(64, 64, 16) < 5 && abs((int)spx(64, 64, 8) - 22) < 3,
		      "fog %d sky %#x (want only green shafts)", q, row[64]);
		CHECK(spx(63, 64, 16) > 130 && spx(63, 64, 0) < 30,
		      "fog %d missed the wall edge %#x", q, row[63]);
		CHECK(near(row[75], row[63], 10),
		      "fog %d post %#x differs from wall %#x", q, row[75],
		      row[63]);
		gfx_present(NULL);
	}
	gfx_fx_set("fog_density", 0);
	draw_fog_skyline(2);
	CHECK(near(row[63], 0xFF0000FFu, 1) && near(row[64], 0xFF000000u, 1),
	      "zero density wall %#x sky %#x", row[63], row[64]);
	gfx_present(NULL);
	gfx_shadow_begin(NULL);
	gfx_fx_set("shafts_g", 0.6f);
	gfx_fx_set("fog_density", 1);
	gfx_fx_set("fog_thin", 0.03f);
	gfx_fx_set("fog_ground", 0.5f);
	gfx_fx_set("post_shafts", 0);
	gfx_fx_set("fog_modern", 0);
	gfx_fx_set("aa", 1);
}
#endif

/* Bloom: a bright square glows onto the dark wall around it. */
static void test_scene_bloom(void)
{
	fx_only("bloom", 1.0f);
	gfx_fx_set("threshold", 0.5f);
	scene_begin(1, 0xFF000000u);
	float lamp[4][3] = { { -0.5f, 0.5f, 5 },
			     { 0.5f, 0.5f, 5 },
			     { -0.5f, -0.5f, 5 },
			     { 0.5f, -0.5f, 5 } };
	float wall[4][3] = {
		{ -8, 8, 6 }, { 8, 8, 6 }, { -8, -8, 6 }, { 8, -8, 6 }
	};
	scene_quad(lamp, 0xFFFFFFFFu);
	scene_quad(wall, 0xFF101010u);
	scene_end(NULL, 0);
	/* the lamp spans 64 +- 6.4 pixels; 4 pixels past its edge */
	uint32_t glow = spx(75, 64, 0), far = spx(120, 120, 0);
	CHECK(glow >= 28, "bloom: next to the lamp %u (want a glow over 16)",
	      glow);
	CHECK(far <= 24, "bloom: far corner %u (want the wall's 16)", far);
	gfx_fx_set("threshold", 0.75f);
}

/* God rays: with the sun behind the top of a wall (the sky above it bright), light spills down over
 * the wall below the skyline; with the sun behind the camera, none. */
static void test_scene_rays(void)
{
	float wall[4][3] = {
		{ -8, 0, 6 }, { 8, 0, 6 }, { -8, -8, 6 }, { 8, -8, 6 }
	};
	const float sun[3] = { 0, 0.1f, 1 }, behind[3] = { 0, 0.1f, -1 };
	uint32_t lit[2];
	for (int k = 0; k < 2; ++k) {
		fx_only("rays", 1.0f);
		scene_begin(1, 0xFFFFFFFFu); /* white sky */
		scene_quad(wall, 0xFF202020u);
		scene_end(k ? behind : sun, 0);
		lit[k] = spx(64, 72, 0); /* 8 rows below the skyline */
	}
	CHECK(lit[0] >= 60,
	      "god rays: wall below the sun %u (want lit over its 32)", lit[0]);
	CHECK(lit[1] <= 40,
	      "god rays: sun behind the camera %u (want the wall's 32)",
	      lit[1]);
}

/* Sun shadows: a post standing on the floor, the sun beyond it and high: the floor before the post
 * (toward the camera) is in its shadow, the floor beside it is not; with the sun behind the camera,
 * or no sun, no shadow. The shaded case again at 16 and 8 steps, and at ao_quality 1's (12). */
static void test_scene_shadow(void)
{
	const float beyond[3] = { 0, 0.5f, 1 }, behind[3] = { 0, 0.5f, -1 };
	const float *suns[5] = { beyond, behind, NULL, beyond, beyond };
	const float steps[5] = { 16, 16, 16, 8, 0 };
	for (int k = 0; k < 5; ++k) {
		fx_only("shadow", 1.0f);
		gfx_fx_set("contact_steps", steps[k]);
		gfx_fx_set("ao_quality", 1.0f);
		gfx_fx_set("shadow_length", 3.0f);
		scene_begin(1, 0xFF000000u);
		float floor[4][3] = { { -8, -3, 20 },
				      { 8, -3, 20 },
				      { -8, -3, 0.6f },
				      { 8, -3, 0.6f } };
		float post[4][3] = {
			{ -1, 0, 6 }, { 1, 0, 6 }, { -1, -3, 6 }, { 1, -3, 6 }
		};
		scene_quad(floor, 0xFFFFFFFFu);
		scene_quad(post, 0xFFFFFFFFu);
		scene_end(suns[k], 0);
		/* the floor 5 ahead: row 102; before the post (x 0) and beside it (x 3) */
		uint32_t before = spx(64, 102, 0), beside = spx(102, 102, 0);
		CHECK(beside >= 245,
		      "sun shadows (%d): open floor %u (want lit)", k, beside);
		if (suns[k] == beyond)
			CHECK(before <= 160,
			      "sun shadows (%d steps): floor before the post %u (want shaded)",
			      (int)steps[k], before);
		else
			CHECK(before >= 245,
			      "sun shadows (%d): floor before the post %u (want lit: the sun is %s)",
			      k, before,
			      k == 1 ? "behind the camera" : "absent");
	}
	gfx_fx_set("shadow_length", 0.6f);
	gfx_fx_set("contact_steps", 0.0f);
	gfx_fx_set("ao_quality", 0.0f);
}

/*
 * No acne: a floor alone, under a low sun, casts no shadow on itself out to
 * 20 units, with nothing (sun_min 0) to ignore near-surface casters. A
 * position rebuilt from depth without undoing the half-pixel fixup sits below
 * the floor by centimetres that grow with distance, which turns the floor
 * black past a few units.
 */
static void test_scene_no_acne(void)
{
	const float beyond[3] = { 0, 0.5f, 1 };
	fx_only("sun", 1.0f);
	gfx_fx_set("temporal", 0.0f);
	gfx_fx_set("sun_min", 0.0f);
	scene_begin(1, 0xFF000000u);
	float floor[4][3] = {
		{ -8, -3, 30 }, { 8, -3, 30 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	scene_quad(floor, 0xFFFFFFFFu);
	scene_end(beyond, 0);
	for (int y = 127; y >= 73;
	     y -= 6) /* the floor from about 1.5 to 20 units ahead */
		CHECK(spx(64, y, 0) >= 245,
		      "no acne: the floor alone at row %d %u (want lit)", y,
		      spx(64, y, 0));
	gfx_present(NULL);
	gfx_fx_set("temporal", 0.85f);
}

/*
 * The sun's shadow map: a post 10 ahead, 3 high, the sun beyond it and up at
 * about 27 degrees. Its shadow reaches 6 along the floor toward the camera,
 * far past what contact shadows see. Beside it the floor is lit, and with the
 * sun behind the camera the floor before it is lit too.
 */
static void test_scene_sun_map(void)
{
	const float beyond[3] = { 0, 0.5f, 1 }, behind[3] = { 0, 0.5f, -1 };
	for (int k = 0; k < 2; ++k) {
		fx_only("sun", 1.0f);
		scene_begin(1, 0xFF000000u);
		float floor[4][3] = { { -8, -3, 30 },
				      { 8, -3, 30 },
				      { -8, -3, 0.6f },
				      { 8, -3, 0.6f } };
		float post[4][3] = { { -1, 0, 10 },
				     { 1, 0, 10 },
				     { -1, -3, 10 },
				     { 1, -3, 10 } };
		scene_quad(floor, 0xFFFFFFFFu);
		scene_quad(post, 0xFFFFFFFFu);
		scene_end(k ? behind : beyond, 0);
		/* the floor 7 ahead: row 91; before the post (x 0) and beside it (x 4) */
		uint32_t before = spx(64, 91, 0), beside = spx(100, 91, 0);
		CHECK(beside >= 245, "sun map (%d): open floor %u (want lit)",
		      k, beside);
		if (k == 0)
			CHECK(before <= 160,
			      "sun map: floor in the post's shadow %u (want shaded)",
			      before);
		else
			CHECK(before >= 245,
			      "sun map: sun behind the camera, floor before the post %u (want lit)",
			      before);
	}
}

/* The game's own character shadows stand aside only while the sun's are drawn (d3d8.c
 * game_shadow_hidden): after a frame with the post's shadow, gfx_sun_shadows_shown; in a Mog House
 * (moghouse 0: none of the sun's there) the shadow goes and, 30 frames on, so does the claim. So too
 * under a zone's fixed light (GfxScene.indoors: Ru'Hmet, a cave), which the moghouse setting scales. */
static void test_scene_shown(void)
{
	const float beyond[3] = { 0, 0.5f, 1 };
	float floor[4][3] = {
		{ -8, -3, 30 }, { 8, -3, 30 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	float post[4][3] = {
		{ -1, 0, 10 }, { 1, 0, 10 }, { -1, -3, 10 }, { 1, -3, 10 }
	};
	fx_only("sun", 1.0f);
	gfx_fx_set("moghouse", 0.0f);
	for (int k = 0; k < 3; ++k) {
		gfx_set_moghouse(k == 1);
		g_sindoors = k == 2;
		for (int f = 0; f < (k ? 32 : 1); ++f) {
			scene_begin(1, 0xFF000000u);
			scene_quad(floor, 0xFFFFFFFFu);
			scene_quad(post, 0xFFFFFFFFu);
			scene_end(beyond, 0);
			if (f + 1 < (k ? 32 : 1))
				gfx_present(NULL);
		}
		uint32_t before = spx(64, 91, 0);
		if (k == 0)
			CHECK(gfx_sun_shadows_shown() && before <= 160,
			      "sun shown: %d, the post's shadow %u (want shown, shaded)",
			      gfx_sun_shadows_shown(), before);
		else
			CHECK(!gfx_sun_shadows_shown() && before >= 245,
			      "sun shown %s: %d, the floor %u (want not, lit)",
			      k == 1 ? "in a Mog House" : "under a fixed light",
			      gfx_sun_shadows_shown(), before);
		gfx_present(NULL);
		if (k ==
		    1) /* back under the sun between the two: the shadow returns */
		{
			gfx_set_moghouse(0);
			scene_begin(1, 0xFF000000u);
			scene_quad(floor, 0xFFFFFFFFu);
			scene_quad(post, 0xFFFFFFFFu);
			scene_end(beyond, 0);
			CHECK(spx(64, 91, 0) <= 160,
			      "out of the Mog House: the post's shadow %u (want shaded)",
			      spx(64, 91, 0));
			gfx_present(NULL);
		}
	}
	gfx_set_moghouse(0);
	g_sindoors = 0;
}

/* A new place takes its own light at once: frames under a strong sun (the post's shadow at full
 * strength), then the camera jumps 200 units into a room lit mostly by its ambient (a moghouse) - the
 * shadows fade with how much of the light is the sun's, and there that is next to none: the floor
 * before the post is lit in the first frame, not black for the seconds an ease would take. */
static void test_scene_new_place(void)
{
	const float beyond[3] = { 0, 0.5f, 1 };
	float floor[4][3] = {
		{ -8, -3, 30 }, { 8, -3, 30 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	float post[4][3] = {
		{ -1, 0, 10 }, { 1, 0, 10 }, { -1, -3, 10 }, { 1, -3, 10 }
	};
	uint32_t before = 0;
	for (int frame = 0; frame < 4; ++frame) {
		fx_only("sun", 1.0f);
		gfx_fx_set("temporal", 0.0f);
		g_scam_x = frame < 3 ? 0.0f : 200.0f;
		scene_begin(1, 0xFF000000u);
		scene_quad(floor, 0xFFFFFFFFu);
		scene_quad(
			post,
			0xFFFFFFFFu); /* a character: it casts with sun_casters 1 */
		if (frame < 3)
			scene_end_at(beyond, 0, g_scam_x, 1.0f,
				     0.1f); /* outdoors: the sun's light */
		else
			scene_end_at(beyond, 0, g_scam_x, 0.1f,
				     1.0f); /* the room: its ambient */
		g_scam_x = 0.0f;
		before = spx(64, 91, 0);
		if (frame == 2)
			CHECK(before <= 160,
			      "new place: the post's shadow outdoors %u (want shaded)",
			      before);
		gfx_present(NULL);
	}
	CHECK(before >= 235,
	      "new place: the floor before the post in a room lit by its ambient %u (want lit at once)",
	      before);
	gfx_fx_set("temporal", 0.85f);
}

/* a card from buffer b (x -1..1, y -3..0 at z 0: strip order) placed at t (view space, right-handed)
 * by its own world matrix, as the zone's copies of one mesh are; tex (NULL none) its alpha's texture, with
 * an alpha test or not */
static void scene_card(GfxBuf *b, float tx, float ty, float tz, GfxTex *tex,
		       int alpha_test)
{
	float w[16];
	identity(w);
	w[12] = tx, w[13] = ty, w[14] = tz;
	GfxDraw d;
	defaults(&d);
	memcpy(d.u.wv, w, 64);
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			d.u.wvp[i * 4 + j] = w[i * 4] * g_sproj[j] +
					     w[i * 4 + 1] * g_sproj[4 + j] +
					     w[i * 4 + 2] * g_sproj[8 + j] +
					     w[i * 4 + 3] * g_sproj[12 + j];
	d.u.vp[2] = d.u.vp[3] = SS;
	memcpy(d.vp, SVP, sizeof SVP);
	d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.u.stride[0] = 12;
	d.fs.st[0] = (GfxStage){ 2, 3, 1, 1, 2, 3, 1, 1, 1, 0, 0, 2 };
	if (tex) {
		d.fs.st[0].aa1 = 2,
		d.fs.st[0].tex =
			1; /* the alpha the texture's, at the position's x and y */
		d.vs.el[GFX_R_TEXCOORD0] = (GfxElem){ 1, 0, GFX_FLOAT2, 0 };
		d.vs.ntex = 1;
		d.tex[0] = tex;
		d.samp[0] = (GfxSampler){ 3, 3, 3, 1, 1, 0, 1, 0, 0 };
	}
	if (alpha_test)
		d.fs.alpha_func = 5, d.u.params[1] = 128;
	d.depth.zenable = 1, d.depth.zwrite = 1, d.depth.zfunc = 4;
	d.caster = 1;
	d.buf[0] = b, d.size[0] = 48;
	d.prim = GFX_TRIANGLESTRIP, d.count = 2;
	gfx_draw(&d);
}

static void scene_floor(void)
{
	float floor[4][3] = {
		{ -8, -3, 30 }, { 8, -3, 30 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	scene_quad(floor, 0xFFFFFFFFu);
}

/* The zone out of view still casts, and copies of one mesh are told apart. Three cards from one
 * buffer, each placed by its own matrix: A a unit behind the camera, B and C 10 ahead. The sun is
 * behind the camera, so A's shadow falls forward onto the floor in view. Frame 1 draws all three,
 * frame 2 only C: A (out of view) must still cast, and B (in plain view, not drawn: it went) must
 * not. With one entry per buffer, C overwrites A and A's shadow is lost. */
static void test_scene_sun_cache(void)
{
	const float behind[3] = { 0, 0.5f, -1 };
	float card[4][3] = {
		{ -1, 0, 0 }, { 1, 0, 0 }, { -1, -3, 0 }, { 1, -3, 0 }
	};
	GfxBuf *b = gfx_buf_create(sizeof card);
	gfx_buf_upload(b, card, sizeof card);
	gfx_fx_set("sun_casters", 0.0f); /* the zone casts too */
	gfx_fx_set("temporal", 0.0f);
	for (int frame = 0; frame < 2; ++frame) {
		fx_only("sun", 1.0f);
		scene_begin(1, 0xFF000000u);
		scene_floor();
		if (frame == 0)
			scene_card(b, 0, 0, 1, NULL, 0),
				scene_card(b, 0, 0, -10, NULL, 0);
		scene_card(b, 4, 0, -10, NULL, 0);
		scene_end(behind, 0);
		/* A's shadow: the floor 4 ahead (row 112); B's: 13 ahead (row 79), hidden behind B in frame 1 */
		uint32_t a_sh = spx(64, 112, 0), b_sh = spx(64, 79, 0),
			 open = spx(20, 112, 0);
		CHECK(open >= 245,
		      "sun cache (frame %d): open floor %u (want lit)", frame,
		      open);
		CHECK(a_sh <= 160,
		      "sun cache (frame %d): floor in the shadow of the card behind the camera %u (want shaded%s)",
		      frame, a_sh,
		      frame ? ", from the copy kept out of view" : "");
		if (frame)
			CHECK(b_sh >= 245,
			      "sun cache: floor behind the card in view the game stopped drawing %u (want lit: it went)",
			      b_sh);
		gfx_present(NULL);
	}
	/* characters alone cast (sun_casters 1; the default, 0, is everything): the zone's cards, drawn again, do not */
	gfx_fx_set("sun_casters", 1.0f);
	fx_only("sun", 1.0f);
	scene_begin(1, 0xFF000000u);
	scene_floor();
	scene_card(b, 0, 0, 1, NULL, 0);
	scene_end(behind, 0);
	CHECK(spx(64, 112, 0) >= 245,
	      "sun casters 1: the floor in the zone's card's shadow %u (want lit: the zone does not cast)",
	      spx(64, 112, 0));
	gfx_present(NULL);
	gfx_fx_set("temporal", 0.85f);
	gfx_buf_destroy(b);
}

/*
 * A texture the game destroys. A card a unit behind the camera is drawn with
 * it for its alpha test, out of view, and drawn from the cache (shaded the
 * frame after).
 * - Texture destroyed between frames: the cached card goes.
 * - Destroyed partway through the scene that drew it: the card goes into no
 *   cache.
 * Either way no later frame draws it, since that would read the destroyed
 * texture (#83: on Vulkan, a destroyed image view). gfx_metal.m's cache holds
 * its own reference to the texture, so there the card still casts until its
 * entry goes. A card with no alpha test casts with no texture, so it stays.
 */
static void test_scene_sun_cache_tex(void)
{
	const float behind[3] = { 0, 0.5f, -1 };
	float card[4][3] = {
		{ -1, 0, 0 }, { 1, 0, 0 }, { -1, -3, 0 }, { 1, -3, 0 }
	};
	GfxBuf *b[3];
	uint32_t opaque = 0xFFFFFFFFu;
	gfx_fx_set("sun_casters", 0.0f); /* the zone casts too */
	gfx_fx_set("temporal", 0.0f);
	for (int k = 0; k < 3;
	     ++k) /* the alpha test's texture destroyed after its frame, during it; no alpha test */
	{
		int mid = k == 1, alpha_test = k < 2;
		b[k] = gfx_buf_create(
			sizeof card); /* a card of its own (its own entry in the cache) */
		gfx_buf_upload(b[k], card, sizeof card);
		GfxTex *t =
			gfx_tex_create(GFX_TEX_2D, 21, 1, 1, 1, GFX_USE_SAMPLE);
		gfx_tex_upload(t, 0, 0, &opaque, 4);
		for (int frame = 0; frame < 6;
		     ++frame) /* past the frames a destroyed texture's views are kept for */
		{
			fx_only("sun", 1.0f);
			scene_begin(1, 0xFF000000u);
			scene_floor();
			if (frame == 0)
				scene_card(b[k], 0, 0, 1, t, alpha_test);
			if (frame == 0 && mid)
				gfx_tex_destroy(t), t = NULL;
			scene_end(behind, 0);
			uint32_t sh = spx(
				64, 112,
				0); /* the card's shadow: the floor 4 ahead */
			if (frame == 1 && !mid)
				CHECK(sh <= 160,
				      "sun cache: floor in the shadow of a textured card out of view %u (want shaded, from the cache)",
				      sh);
			if (frame > 1 && !alpha_test)
				CHECK(sh <= 160,
				      "sun cache (frame %d): floor in the shadow of a card with no alpha test whose texture went %u (want shaded)",
				      frame, sh);
#ifndef __APPLE__
			if (frame > (mid ? 0 : 1) && alpha_test)
				CHECK(sh >= 245,
				      "sun cache (frame %d): floor in the shadow of a card whose texture went %s %u (want lit: not drawn again)",
				      frame, mid ? "as it was drawn" : "after",
				      sh);
#endif
			gfx_present(NULL);
			if (frame == 1 && !mid)
				gfx_tex_destroy(t), t = NULL;
		}
	}
	gfx_fx_set("temporal", 0.85f);
	for (int k = 0; k < 3; ++k)
		gfx_buf_destroy(b[k]);
}

/* Over time: a post (a character) stands for three frames, then steps sideways. Its shadow is at full
 * strength at once where it now falls and gone where it was: the history is held to what this frame
 * sees around each point (without that: faint at the new spot, a trail at the old). */
static void test_scene_temporal(void)
{
	const float beyond[3] = { 0, 0.5f, 1 };
	uint32_t now = 0, was = 0;
	for (int frame = 0; frame < 4; ++frame) {
		fx_only("sun", 1.0f);
		gfx_fx_set("temporal", 0.85f);
		scene_begin(1, 0xFF000000u);
		scene_floor();
		float x = frame < 3 ? 0.0f : -3.0f;
		float post[4][3] = { { x - 1, 0, 10 },
				     { x + 1, 0, 10 },
				     { x - 1, -3, 10 },
				     { x + 1, -3, 10 } };
		scene_quad(post, 0xFFFFFFFFu);
		scene_end(beyond, 0);
		/* the floor 7 ahead (row 91): under x -3 (column 37) and x 0 (column 64) */
		now = spx(37, 91, 0), was = spx(64, 91, 0);
		gfx_present(NULL);
	}
	CHECK(now <= 160,
	      "temporal: the post's shadow where it stepped to %u (want shaded at once)",
	      now);
	CHECK(was >= 245,
	      "temporal: where the post's shadow was %u (want lit: no trail)",
	      was);
}

/* Hard edges: with sun_soft 0 a post's shadow edge has at most 2 partly lit pixels along a row, fewer
 * than with the default softness. */
static void test_scene_sun_hard(void)
{
	const float beyond[3] = { 0, 0.5f, 1 };
	int partial[2];
	for (int k = 0; k < 2; ++k) {
		fx_only("sun", 1.0f);
		gfx_fx_set("temporal", 0.0f);
		gfx_fx_set("sun_soft", k ? 0.0f : 0.03f);
		gfx_fx_set("sun_detail", k ? 8192.0f : 4096.0f);
		scene_begin(1, 0xFF000000u);
		scene_floor();
		float post[4][3] = { { -1, 0, 10 },
				     { 1, 0, 10 },
				     { -1, -3, 10 },
				     { 1, -3, 10 } };
		scene_quad(post, 0xFFFFFFFFu);
		scene_end(beyond, 0);
		partial[k] = 0;
		for (int x = 64; x < 100; ++x) {
			uint32_t v = spx(x, 91, 0);
			partial[k] += v > 70 && v < 245;
		}
		gfx_present(NULL);
	}
	CHECK(partial[1] <= 2 && partial[1] <= partial[0],
	      "hard shadows: %d partly lit pixels at the edge (soft: %d; want 2 or fewer)",
	      partial[1], partial[0]);
	gfx_fx_set("sun_soft", 0.0f), gfx_fx_set("sun_detail", 4096.0f),
		gfx_fx_set("temporal", 0.85f);
}

/* Resolution: a pole 0.2 wide casts a thin shadow, dark in its middle and gone a few pixels beside
 * it (the near cascade's centimetre texels, no blur over it). */
static void test_scene_sun_sharp(void)
{
	const float beyond[3] = { 0, 0.5f, 1 };
	fx_only("sun", 1.0f);
	gfx_fx_set("temporal", 0.0f);
	scene_begin(1, 0xFF000000u);
	float floor[4][3] = {
		{ -8, -3, 30 }, { 8, -3, 30 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	float pole[4][3] = { { -0.1f, 0, 10 },
			     { 0.1f, 0, 10 },
			     { -0.1f, -3, 10 },
			     { 0.1f, -3, 10 } };
	scene_quad(floor, 0xFFFFFFFFu);
	scene_quad(pole, 0xFFFFFFFFu);
	scene_end(beyond, 0);
	uint32_t mid = spx(64, 91, 0), side = spx(68, 91, 0);
	CHECK(mid <= 140, "sharp shadows: under a 0.2-wide pole %u (want dark)",
	      mid);
	CHECK(side >= 235, "sharp shadows: 4 pixels beside it %u (want lit)",
	      side);
	gfx_fx_set("temporal", 0.85f);
}

/*
 * The scene filter. A 1024x1024 scene of 8-pixel stripes drawn at 32x32 onto
 * a large target (512x512, as the world onto the back buffer) is gray. One
 * bilinear sample per pixel would be white (every pixel lands on a white
 * row): the shimmer. Onto a small target (this test's 32x32, as the game's
 * 256x256 ones) it is that one sample, filter or not. The game never filtered
 * those, and rebuilding the scene's mips for each costs a crowd's whole frame.
 */
static void test_scene_filter(void)
{
	enum { B = 1024, L = 512 };
	static uint32_t big[L * L];
	GfxTex *large = gfx_tex_create(GFX_TEX_2D, 21, L, L, 1, GFX_USE_RT);
	const uint32_t lvp[6] = { 0, 0, L, L, 0, 0x3F800000u };
	GfxTex *rt = gfx_tex_create(GFX_TEX_2D, 21, B, B, 1, GFX_USE_RT);
	const uint32_t bvp[6] = { 0, 0, B, B, 0, 0x3F800000u };
	gfx_set_targets(rt, 0, 0, NULL);
	gfx_clear(0, NULL, 1, 0xFF000000u, 1.0f, 0, bvp);
	static UiVert rows[B / 16][6];
	for (int i = 0; i < B / 16; ++i) {
		UiVert q[4];
		quad(q, 0, (float)(16 * i), B, (float)(16 * i + 8), 0xFFFFFFFFu,
		     0.5f);
		rows[i][0] = q[0], rows[i][1] = q[1], rows[i][2] = q[2],
		rows[i][3] = q[1], rows[i][4] = q[3], rows[i][5] = q[2];
	}
	GfxDraw stripes, d;
	defaults(&stripes);
	layout_ui(&stripes);
	stripes.u.vp[2] = stripes.u.vp[3] = B;
	memcpy(stripes.vp, bvp, sizeof bvp);
	stripes.fs.st[0] = (GfxStage){ 2, 0, 1, 1, 2, 0, 1, 1, 1, 0, 0, 2 };
	stripes.data[0] = rows, stripes.size[0] = sizeof rows;
	stripes.prim = GFX_TRIANGLELIST, stripes.count = 2 * (B / 16);
	gfx_draw(&stripes);
	GfxScene sc;
	memset(&sc, 0, sizeof sc); /* no camera: the filter alone */
	/* pass 0: filter on, onto the large target; 1: filter off, onto it; 2: filter on, onto the small target,
     * the scene drawn to again first (its mips behind, as the world between the game's small targets) */
	for (int pass = 0; pass < 3; ++pass) {
		gfx_fx_set("filter", pass == 1 ? 0.0f : 1.0f);
		if (pass == 2)
			gfx_draw(&stripes);
		gfx_scene_done(rt, &sc);
		if (pass < 2) {
			gfx_set_targets(large, 0, 0, NULL);
			gfx_clear(0, NULL, 1, 0xFF000000u, 1.0f, 0, lvp);
		} else
			gfx_set_targets(g_rt, 0, 0, g_ds);
		defaults(&d);
		layout_ui(&d);
		if (pass < 2) {
			d.u.vp[2] = d.u.vp[3] = L;
			memcpy(d.vp, lvp, sizeof lvp);
		}
		d.tex[0] = rt;
		d.samp[0] = (GfxSampler){
			3, 3, 3, 2, 2, 0, 0, 0, 0
		}; /* CLAMP, LINEAR, no mips: the game's */
		d.fs.st[0] = (GfxStage){ 2, 2, 1, 1, 2, 2, 1, 1, 1, 1, 0, 2 };
		UiVert v[4];
		quad(v, 0, 0, W, H, 0xFFFFFFFFu, 0);
		for (int i = 0; i < 4;
		     ++i) /* each screen pixel's center on a texel's center (row 32y + 16) */
			v[i].u += 0.5f / B, v[i].v += 0.5f / B;
		draw_ui(&d, v);
		uint32_t c;
		if (pass < 2) {
			gfx_tex_read(large, 0, 0, big, L * 4);
			c = big[16 * L + 16] & 255;
		} else {
			readback();
			c = px(16, 16) & 255;
		}
		if (pass == 0)
			CHECK(c >= 100 && c <= 156,
			      "scene filter: stripes at 1/32 size %u (want gray)",
			      c);
		else if (pass == 1)
			CHECK(c >= 250,
			      "scene filter off: %u (want the white row one sample finds)",
			      c);
		else
			CHECK(c >= 250,
			      "scene filter onto a small target: %u (want the one sample, as the game's)",
			      c);
		gfx_set_targets(rt, 0, 0, NULL);
	}
	gfx_fx_set("filter", 1.0f);
	gfx_set_targets(g_rt, 0, 0, g_ds);
	gfx_tex_destroy(rt);
	gfx_tex_destroy(large);
}

/* A large render target the game samples itself (FFXI's character shadow, projected around the
 * player) with a mip filter reads its one level, not the empty chain the scene filter may add. */
static void test_large_target_mips(void)
{
	enum { B = 1024 };
	GfxTex *rt = gfx_tex_create(GFX_TEX_2D, 21, B, B, 1, GFX_USE_RT);
	const uint32_t bvp[6] = { 0, 0, B, B, 0, 0x3F800000u };
	gfx_set_targets(rt, 0, 0, NULL);
	gfx_clear(0, NULL, 1, 0xFFFF0000u, 1.0f, 0, bvp);
	gfx_set_targets(g_rt, 0, 0, g_ds);
	GfxDraw d;
	defaults(&d);
	layout_ui(&d);
	d.tex[0] = rt;
	d.samp[0] = (GfxSampler){
		3, 3, 3, 2, 2, 2, 0, 0, 0
	}; /* LINEAR, mips LINEAR */
	d.fs.st[0] = (GfxStage){ 2, 2, 1, 1, 2, 2, 1, 1, 1, 1, 0, 2 };
	UiVert v[4];
	quad(v, 0, 0, W, H, 0xFFFFFFFFu, 0);
	draw_ui(&d, v);
	readback();
	CHECK(near(px(16, 16), 0xFFFF0000u, 2),
	      "large target through a mip filter: %08x (want its red)",
	      px(16, 16));
	gfx_tex_destroy(rt);
}

/* Ray tracing's world through an alpha test, from indexed draws: a card before a wall, its left half
 * cut away by its texture's alpha (GREATER 128), drawn from static buffers with 16-bit indices that start
 * past a storage buffer's alignment. In the clay view the rays pass the cut half to the wall behind
 * (grey: where the drawn depth says) and meet the other half (grey too); traced solid, they would meet
 * the card in front of the wall's drawn depth (red). */
static void test_scene_rt_alpha(void)
{
	if (!gfx_rt_supported())
		return;
	typedef struct {
		float x, y, z, u, v;
	} CardVert;
	CardVert cv[4] = { { -2, 2, 5, 0, 0 },
			   { 2, 2, 5, 1, 0 },
			   { -2, -2, 5, 0, 1 },
			   { 2, -2, 5, 1, 1 } };
	uint16_t idx[8] = {
		0xFFFF, 0xFFFF, 0, 1, 2, 2, 1, 3
	}; /* (the first two words skipped: ibuf_off 4) */
	GfxBuf *vb = gfx_buf_create(sizeof cv);
	GfxBuf *ib = gfx_buf_create(sizeof idx);
	gfx_buf_upload(vb, cv, sizeof cv);
	gfx_buf_upload(ib, idx, sizeof idx);
	uint32_t texel[2] = { 0x00FFFFFFu, 0xFFFFFFFFu };
	GfxTex *t = gfx_tex_create(GFX_TEX_2D, 21, 2, 1, 1, GFX_USE_SAMPLE);
	gfx_tex_upload(t, 0, 0, texel, 8);
	fx_only("sun", 1.0f);
	gfx_fx_set("rt", 1.0f);
	gfx_fx_set("debug", 8.0f);
	float wall[4][3] = {
		{ -8, 8, 8 }, { 8, 8, 8 }, { -8, -8, 8 }, { 8, -8, 8 }
	};
	GfxDraw d;
	defaults(&d);
	identity(d.u.wv);
	d.u.vp[2] = d.u.vp[3] = SS;
	memcpy(d.vp, SVP, sizeof SVP);
	d.vs.el[GFX_R_POSITION] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.vs.el[GFX_R_TEXCOORD0] = (GfxElem){ 1, 0, GFX_FLOAT2, 0 };
	d.u.offset[GFX_R_TEXCOORD0] = 12;
	d.u.stride[0] = sizeof(CardVert);
	d.vs.ntex = 1;
	d.fs.st[0] = (GfxStage){
		2, 2, 1, 1, 2, 2, 1, 1, 1, 1, 0, 2
	}; /* the texture's colour and alpha */
	d.tex[0] = t;
	d.samp[0] = (GfxSampler){ 3, 3, 3, 1, 1, 0, 1, 0, 0 };
	d.fs.alpha_func = 5, d.u.params[1] = 128;
	d.depth.zenable = 1, d.depth.zwrite = 1, d.depth.zfunc = 4;
	d.caster = 1;
	d.buf[0] = vb, d.size[0] = sizeof cv;
	d.indices = idx + 2, d.index_size = 2, d.ibuf = ib, d.ibuf_off = 4;
	d.prim = GFX_TRIANGLELIST, d.count = 2;
	for (int solid = 0; solid < 2; ++solid) {
		/* solid: the same card from the frame's own vertices, as a character's are - traced solid (rt_alpha) */
		scene_begin(0, 0xFF000000u);
		memcpy(d.u.wvp, g_sproj, 64); /* (scene_begin's projection) */
		scene_quad(wall, 0xFF404040u);
		d.buf[0] = solid ? NULL : vb, d.data[0] = solid ? cv : NULL;
		d.ibuf = solid ? NULL : ib;
		gfx_draw(&d);
		scene_end(NULL, 0);
		uint32_t lr = spx(51, 64, 16), lb = spx(51, 64, 0),
			 rr = spx(77, 64, 16), rb = spx(77, 64, 0);
		if (solid)
			CHECK(lr > lb + 40,
			      "clay, a character's alpha test traced solid: the card's cut half %u %u (want red: met before the wall)",
			      lr, lb);
		else
			CHECK(lr > 30 && abs((int)lr - (int)lb) < 12,
			      "clay through an alpha test: the card's cut half %u %u (want grey: the wall)",
			      lr, lb);
		CHECK(rr > 30 && abs((int)rr - (int)rb) < 12,
		      "clay through an alpha test: the card's solid half %u %u (want grey: the card)",
		      rr, rb);
		gfx_present(NULL);
	}
	gfx_tex_destroy(t);
	gfx_buf_destroy(vb);
	gfx_buf_destroy(ib);
}

/* The bounce light (gi): a wall the sun lights throws light on the floor before it - the gather from its
 * map, and traced (rt), where the GPU can trace rays (none where it cannot: then only the map's). The
 * debug view (6) shows it alone, three times over. */
static void test_scene_gi(void)
{
	const float behind[3] = { 0.3f, 0.6f, -1 };
	for (int traced = 0; traced < 2; ++traced) {
		fx_only("sun", 1.0f);
		gfx_fx_set("gi", 1.0f);
		gfx_fx_set("rt", (float)traced);
		gfx_fx_set("debug", 6.0f);
		uint32_t near = 0;
		for (int f = 0; f < 3; ++f) /* (the history settles) */
		{
			scene_begin(0, 0xFF000000u);
			wall_and_floor(0xFFFFFFFFu);
			scene_end(behind, 0);
			near = spx(64, 100, 16);
		}
		CHECK(near >= 8,
		      "bounce light (%s): the floor at the lit wall %u (want some)",
		      traced ? "traced" : "map", near);
	}
	gfx_fx_set("gi", 0.0f), gfx_fx_set("rt", 0.0f),
		gfx_fx_set("debug", 0.0f);
}

/* Ray tracing's world (rt_capture) in its debug view (clay, 8): rays from the camera meet the floor and
 * the post where they were drawn (grey, not red or blue), the sky where nothing was, and the post's
 * shadow on the floor is traced. Only where the GPU traces rays (gfx_rt_supported). */
static void test_scene_rt(void)
{
	if (!gfx_rt_supported()) {
		printf("gfx_test: ray tracing not on this GPU: its tests skipped\n");
		return;
	}
	const float beyond[3] = { 0, 0.5f, 1 };
	float floor[4][3] = {
		{ -8, -3, 30 }, { 8, -3, 30 }, { -8, -3, 0.6f }, { 8, -3, 0.6f }
	};
	float post[4][3] = {
		{ -1, 0, 10 }, { 1, 0, 10 }, { -1, -3, 10 }, { 1, -3, 10 }
	};
	fx_only("sun", 1.0f);
	gfx_fx_set("rt", 1.0f);
	gfx_fx_set("debug", 8.0f);
	scene_begin(1, 0xFF000000u);
	scene_quad(floor, 0xFFFFFFFFu);
	scene_quad(post, 0xFFFFFFFFu);
	scene_end(beyond, 0);
	uint32_t r = spx(100, 91, 16), g = spx(100, 91, 8), b = spx(100, 91, 0);
	CHECK(r > 60 && abs((int)r - (int)b) < 12 && abs((int)r - (int)g) < 12,
	      "clay: open floor %u %u %u (want grey where it was drawn)", r, g,
	      b);
	uint32_t shade = spx(64, 91, 0), post_c = spx(64, 70, 16),
		 post_b = spx(64, 70, 0);
	CHECK(shade + 40 <= b,
	      "clay: floor in the post's traced shadow %u (want darker than %u)",
	      shade, b);
	CHECK(abs((int)post_c - (int)post_b) < 12 && post_c > 30,
	      "clay: the post %u %u (want grey)", post_c, post_b);
	uint32_t sky_r = spx(64, 4, 16), sky_b = spx(64, 4, 0);
	CHECK(sky_b > sky_r + 30,
	      "clay: the sky %u %u (want blue-grey: no ray met anything)",
	      sky_r, sky_b);
	gfx_fx_set("rt", 0.0f), gfx_fx_set("debug", 0.0f);
}

/* The water (GfxDraw.water, drawn after the scene is done): a half-clear blue plane 1 above a red
 * floor. As the game drew it, half and half; deep (clarity far under its depth) all blue; with an edge
 * fading in over far more than its depth, the floor shows through; the game's own alpha stays the
 * least it is covered by. */
static void water_quad(float y, uint32_t color, float alpha, uint8_t src,
		       uint8_t dst)
{
	GfxDraw d;
	defaults(&d);
	memcpy(d.u.wvp, g_sproj, 64);
	d.u.vp[2] = d.u.vp[3] = SS;
	memcpy(d.vp, SVP, sizeof SVP);
	d.vs.el[0] = (GfxElem){ 1, 0, GFX_FLOAT3, 0 };
	d.u.stride[0] = 12;
	d.fs.st[0] = (GfxStage){
		2, 3, 1, 1, 2, 3, 1, 1, 1, 0, 0, 2
	}; /* SELECTARG1(TFACTOR) */
	d.u.tfactor[0] = ((color >> 16) & 255) / 255.0f,
	d.u.tfactor[1] = ((color >> 8) & 255) / 255.0f;
	d.u.tfactor[2] = (color & 255) / 255.0f, d.u.tfactor[3] = alpha;
	d.depth.zenable = 1, d.depth.zwrite = 0, d.depth.zfunc = 4;
	d.pipe.blend = 1, d.pipe.src = src, d.pipe.dst = dst, d.pipe.op = 1;
	d.water = 1;
	float v[4][3] = {
		{ -40, y, 40 }, { 40, y, 40 }, { -40, y, 0.6f }, { 40, y, 0.6f }
	};
	for (int i = 0; i < 4; ++i)
		v[i][2] *=
			g_sz; /* view space: the scene's view is the identity */
	d.data[0] = v, d.size[0] = sizeof v;
	d.prim = GFX_TRIANGLESTRIP, d.count = 2;
	gfx_draw(&d);
	gfx_tex_read(g_srt, 0, 0, g_spx, SS * 4);
}

static void water_frame(float water, float clarity, float soft)
{
	gfx_present(
		NULL); /* a frame of its own: its water is drawn after its scene */
	gfx_fx_set("water", water), gfx_fx_set("water_clarity", clarity),
		gfx_fx_set("water_soft", soft);
	scene_begin(1, 0xFF000000u);
	float floor[4][3] = { { -40, -3, 40 },
			      { 40, -3, 40 },
			      { -40, -3, 0.6f },
			      { 40, -3, 0.6f } };
	scene_quad(floor, 0xFFFF0000u);
	scene_end(NULL, 0);
	water_quad(-2, 0xFF0000FFu, 0.5f, 5, 6);
}

static void test_scene_water(void)
{
	fx_only(NULL, 0);
	static const char *const calm[] = { "water_ripple", "water_foam",
					    "water_reflect", "water_spec",
					    "water_refract" };
	for (size_t i = 0; i < sizeof calm / sizeof calm[0]; ++i)
		gfx_fx_set(calm[i], 0.0f);
	/* row 100: the water 3.6 ahead, the floor 1.8 behind it */
	water_frame(0.0f, 3.0f, 0.15f);
	uint32_t r = spx(64, 100, 16), b = spx(64, 100, 0);
	CHECK(r >= 110 && r <= 145 && b >= 110 && b <= 145,
	      "water off: %u red %u blue (want half and half)", r, b);
	water_frame(1.0f, 0.01f, 0.15f);
	r = spx(64, 100, 16), b = spx(64, 100, 0);
	CHECK(r <= 10 && b >= 245, "water, deep: %u red %u blue (want blue)", r,
	      b);
	water_frame(1.0f, 1000.0f, 0.15f);
	r = spx(64, 100, 16), b = spx(64, 100, 0);
	CHECK(r >= 110 && r <= 145 && b >= 110 && b <= 145,
	      "water, clear: %u red %u blue (want the game's half)", r, b);
	water_frame(1.0f, 0.01f, 100.0f);
	r = spx(64, 100, 16), b = spx(64, 100, 0);
	CHECK(r >= 240 && b <= 15,
	      "water, soft edge: %u red %u blue (want the floor)", r, b);
	for (size_t i = 0; i < sizeof calm / sizeof calm[0]; ++i)
		gfx_fx_set(calm[i], 1.0f);
	gfx_fx_set("water_ripple", 0.25f), gfx_fx_set("water_foam", 0.6f),
		gfx_fx_set("water_reflect", 0.6f);
	gfx_fx_set("water_spec", 2.0f), gfx_fx_set("water_refract", 0.015f);
	/* all of it on (ripples, foam, sky, sun): it builds and draws; and additive water only fades in */
	water_frame(1.0f, 3.0f, 0.15f);
	water_frame(1.0f, 3.0f, 100.0f);
	water_quad(-2, 0xFF0000FFu, 1.0f, 2, 2);
	b = spx(64, 100, 0);
	CHECK(b <= 60,
	      "water, additive with a soft edge: %u blue (want little added)",
	      b);
	gfx_fx_set("water_clarity", 3.0f), gfx_fx_set("water_soft", 0.15f);
}

/* The settings Config > Modern reads and writes: FFXI_FX from the environment, the rest at their
 * defaults, each kept as set; a key no back end knows reads as 0 */
static void test_fx_settings(void)
{
#ifdef FFXI_ANDROID_VULKAN
	/* Android has no Modern FX: every key reads 0 and setting one does nothing */
	CHECK(gfx_fx_get("fx") == 0.0f,
	      "fx settings: fx %g (want 0 on Android)", gfx_fx_get("fx"));
	CHECK(gfx_fx_get("aniso") == 0.0f,
	      "fx settings: aniso %g (want 0 on Android)", gfx_fx_get("aniso"));
	gfx_fx_set("bloom", 1.25f);
	CHECK(gfx_fx_get("bloom") == 0.0f,
	      "fx settings: bloom kept as %g (want 0 on Android)",
	      gfx_fx_get("bloom"));
#else
	CHECK(gfx_fx_get("fx") == 1.0f,
	      "fx settings: fx %g (want 1, from FFXI_FX)", gfx_fx_get("fx"));
	CHECK(gfx_fx_get("aniso") == 16.0f,
	      "fx settings: aniso %g (want its default, 16)",
	      gfx_fx_get("aniso"));
	/*
	 * The older effects on the game's own draws stay off unless the
	 * environment turns them on. So where no scene renderer draws, the
	 * sun's shadows cannot hold the game's own at Off
	 * (host/modern.c game_shadows_follow).
	 */
	static const char *const older[] = { "light",  "sun",  "ao",	"gi",
					     "shadow", "rays", "bloom", "fog" };
	for (size_t i = 0; i < SDL_arraysize(older); ++i)
		CHECK(gfx_fx_get(older[i]) == 0.0f,
		      "fx settings: %s %g (want 0: the older effects are off)",
		      older[i], gfx_fx_get(older[i]));
	if (!gfx_world_supported())
		CHECK(!gfx_sun_shadows_on(),
		      "fx settings: the sun's shadows on with no scene renderer");
	CHECK(gfx_fx_get("water_lift") == 0.15f,
	      "fx settings: water_lift %g (want its default, 0.15)",
	      gfx_fx_get("water_lift"));
	float was = gfx_fx_get("bloom");
	gfx_fx_set("bloom", 1.25f);
	CHECK(gfx_fx_get("bloom") == 1.25f,
	      "fx settings: bloom %g after setting 1.25", gfx_fx_get("bloom"));
	gfx_fx_set("bloom", was);
#endif
	gfx_fx_set("no_such_setting", 3.0f);
	CHECK(gfx_fx_get("no_such_setting") == 0.0f,
	      "fx settings: an unknown key reads %g",
	      gfx_fx_get("no_such_setting"));
}

/* The test's own fx.txt beside gfx_test (FFXI_FX_FILE), never the player's. */
static char g_fx_file[1024];

/*
 * A settings file cannot turn on what no menu sets any more. A file with the
 * older effects on leaves them off, while a key the menus still set takes the
 * file's value.
 */
static void test_fx_file(void)
{
#ifndef FFXI_ANDROID_VULKAN
	static const char *const older[] = { "light",  "sun",  "ao",	"gi",
					     "shadow", "rays", "bloom", "fog" };
	FILE *f = fopen(g_fx_file, "w");

	CHECK(f, "fx file: cannot write %s", g_fx_file);
	if (!f)
		return;
	fputs("light=2\nsun=0.45\nao=0.8\ngi=1\nshadow=0.3\nrays=0.6\n"
	      "bloom=0.3\nfog=0.004\nwater_lift=0.3\n",
	      f);
	fclose(f);
	/*
	 * fx_reload looks at most twice a second, and some back ends call it
	 * every 30 frames.
	 */
	SDL_Delay(600);
	for (int i = 0; i < 30; ++i)
		gfx_present(NULL);
	for (size_t i = 0; i < SDL_arraysize(older); ++i)
		CHECK(gfx_fx_get(older[i]) == 0.0f,
		      "fx file: %s %g (want 0: the file cannot turn it on)",
		      older[i], gfx_fx_get(older[i]));
	CHECK(gfx_fx_get("water_lift") == 0.3f,
	      "fx file: water_lift %g (want the file's 0.3)",
	      gfx_fx_get("water_lift"));
	remove(g_fx_file);
	gfx_fx_set("water_lift", 0.15f);
#endif
}

static void test_scene_effects(void)
{
	test_large_target_mips();
#if defined(FFXI_ANDROID_VULKAN) || defined(GFX_GL)
	puts("gfx_test: skip the scene effects: none on this back end");
	CHECK(gfx_failures() == 0, "back end: %u failures", gfx_failures());
#else
	test_scene_ao(0);
	test_scene_ao(1);
	test_scene_ao_halo();
	test_scene_fog();
	test_scene_bloom();
	test_scene_rays();
	/* The effects keep a zone's light for a few frames. */
	for (int i = 0; i < 4; ++i)
		gfx_present(NULL);
	test_scene_shadow();
	test_scene_no_acne();
	test_scene_sun_map();
	test_scene_shown();
	test_scene_new_place();
	test_scene_sun_cache_tex();
	test_scene_sun_cache();
	test_scene_temporal();
	test_scene_sun_hard();
	test_scene_sun_sharp();
	test_scene_water();
	test_scene_gi();
	test_scene_rt();
	test_scene_rt_alpha();
#ifdef __APPLE__
	test_fog_skyline();
#endif
	CHECK(gfx_failures() == 0, "scene effects: %u failures",
	      gfx_failures());
	gfx_set_targets(g_rt, 0, 0, g_ds);
	test_scene_filter();
	gfx_tex_destroy(g_srt);
	gfx_tex_destroy(g_sds);
#endif
}

int main(int argc, char **argv)
{
	SDL_Window *win = NULL;
	int window = argc > 1 && !strcmp(argv[1], "--window");

#ifdef __linux__
	/* SDL loads Vulkan through its video driver even without a window. */
	if (!window) {
		SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
		if (!SDL_Init(SDL_INIT_VIDEO)) {
			printf("no video driver: %s\n", SDL_GetError());
			return 1;
		}
	}
#endif
	if (window) {
		if (!SDL_Init(SDL_INIT_VIDEO) ||
		    !(win = SDL_CreateWindow(
			      "gfx_test", 640, 360,
			      (SDL_WindowFlags)gfx_window_flags()))) {
			printf("no window: %s\n", SDL_GetError());
			return 1;
		}
	}
	gfx_set_sync_pipelines(1);
	setenv("FFXI_FX", "1",
	       1); /* the scene effects run only where a test asks (test_scene_effects) */
	const char *base = SDL_GetBasePath();

	snprintf(g_fx_file, sizeof(g_fx_file), "%sgfx_test_fx.txt",
		 base ? base : "");
	remove(g_fx_file);
	/* The test's own settings file (test_fx_file), not the player's. */
	setenv("FFXI_FX_FILE", g_fx_file, 1);
	if (!gfx_init(win, 1)) {
		printf("no graphics back end\n");
		return 1;
	}
	g_rt = gfx_tex_create(GFX_TEX_2D, 21, W, H, 1, GFX_USE_RT);
	g_ds = gfx_tex_create(GFX_TEX_2D, 75, W, H, 1, GFX_USE_DEPTH);
	gfx_set_targets(g_rt, 0, 0, g_ds);
#ifdef __APPLE__
	if (argc > 1 && !strcmp(argv[1], "--pbr")) {
		test_world_tiles(1);
		gfx_present(NULL);
		printf("PBR readback failures %d\n", g_fails);
		return g_fails != 0;
	}
#endif
	test_fx_settings();
	test_fx_file();
	test_clear();
	test_rhw_edges();
	test_cull();
	test_world_tiles(0);
	test_texture();
	test_sdf();
	test_alpha();
	test_depth();
	test_lighting();
	test_pixel_lighting();
	test_fog();
	test_shaders();
	test_sweep();
	test_scene_effects();
	gfx_present(NULL);
	if (win) {
		run_window(win);
		CHECK(gfx_failures() == 0, "window frames: %u failures",
		      gfx_failures());
		SDL_DestroyWindow(win);
	}
	printf(g_fails ? "gfx_test: %d failed\n" : "gfx_test: ok\n", g_fails);
	return g_fails != 0;
}
