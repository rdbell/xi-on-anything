/* Exercise harbor and beach layouts without shipping the game's geometry. */
#include <assert.h>
#include <stdio.h>

#include "../../runtime/portable/gfx/gfx_ocean.h"
#include "../../runtime/portable/gfx/gfx_breakers.h"

#define MHAURA 0xa2150dd1adce46cfull
#define SELBINA 0xcc947ed3cd241209ull

static const float view[] = { 1, 0,   0,   0, 0,  .8f, -.6f, 0,
			      0, .6f, .8f, 0, 15, 3,   8,    1 };

static GfxDraw wave(void)
{
	GfxDraw d = {
		.water = 1,
		.prim = GFX_TRIANGLESTRIP,
		.count = 117,
		.cull = 1,
		.fill = 3,
		.vs.ntex = 2,
		.vs.ttf[0] = 2,
		.vs.el[GFX_R_POSITION] = { .used = 1, .type = GFX_FLOAT3 },
		.vs.el[GFX_R_NORMAL] = { .used = 1, .type = GFX_FLOAT3 },
		.vs.el[GFX_R_DIFFUSE] = { .used = 1, .type = GFX_D3DCOLOR },
		.vs.el[GFX_R_TEXCOORD0] = { .used = 1, .type = GFX_FLOAT2 },
		.u.stride[0] = 36,
		.u.offset[GFX_R_NORMAL] = 12,
		.u.offset[GFX_R_DIFFUSE] = 24,
		.u.offset[GFX_R_TEXCOORD0] = 28,
		.u.wv = { 10, 0, 0, 0, 0, 8, -6, 0, 0, 6, 8, 0, 15, 2.952f,
			  8.036f, 1 },
		.u.wvp = { 10, 0, 0, 0, 0, 8, 6, 6, 0, 6, -8, -8, 15, 2.832f,
			   -8.2263f, -8.126f },
		.fs.alpha_func = 8,
		.fs.nstages = 2,
		.fs.st = { { 4, 2, 3, 1, 5, 2, 3, 1, 1, 1, 0, 2 },
			   { 6, 1, 0, 1, 6, 1, 0, 1, 1, 0, 0, 2 } },
		.pipe = { .blend = 1,
			  .src = 5,
			  .dst = 6,
			  .op = 1,
			  .write_mask = 15 },
		.depth = { .zenable = 1, .zwrite = 1, .zfunc = 4 },
	};

	return d;
}

static void strips(void)
{
	GfxDraw d = wave();

	assert(ocean_wave(&d));
	assert(ocean_strip(&d, 249, MHAURA, view) == 0x7a056be2c178d768ull);
	d.u.texm[0][8] = .37f;
	d.u.tfactor[3] = .188f;
	d.count = 2373;
	assert(ocean_wave(&d));
	assert(ocean_strip(&d, 249, MHAURA, view) == 0x0a39344a63270941ull);
	assert(!ocean_strip(&d, 240, MHAURA, view));
	assert(!ocean_strip(&d, 250, MHAURA, view));
	assert(!ocean_strip(&d, 249, SELBINA, view));
	d.vs.lighting = 1;
	assert(!ocean_strip(&d, 249, MHAURA, view));
	d.count = 5211;
	assert(!ocean_strip(&d, 248, SELBINA, view));
	d.u.wv[13] = 3.64f;
	d.u.wv[14] = 7.52f;
	assert(ocean_strip(&d, 248, SELBINA, view) == 0xbff50cac844e621full);
	d.vs.lighting = 0;
	assert(!ocean_strip(&d, 248, SELBINA, view));
}

static void placement(void)
{
	GfxDraw d = wave();

	d.u.wv[12] += .01f;
	assert(!ocean_strip(&d, 249, MHAURA, view));
	d = wave();
	d.u.wv[5] = 1;
	assert(!ocean_strip(&d, 249, MHAURA, view));
	d = wave();
	d.u.wv[13] = NAN;
	assert(!ocean_strip(&d, 249, MHAURA, view));
	d = wave();
	d.u.wvp[15] = INFINITY;
	assert(!ocean_strip(&d, 249, MHAURA, view));
	d = wave();
	d.u.wvp[7] = 0;
	assert(!ocean_strip(&d, 249, MHAURA, view));
}

static void state(void)
{
	GfxDraw d = wave();

	d.water = 0;
	assert(!ocean_wave(&d));
	d = wave();
	d.pipe.dst = 2;
	d.pipe.op = 3;
	assert(!ocean_wave(&d));
	d = wave();
	d.depth.zwrite = 0;
	assert(!ocean_wave(&d));
	d = wave();
	d.vs.el[GFX_R_TEXCOORD0].stream = 1;
	assert(!ocean_wave(&d));
	d = wave();
	d.fs.st[1].aop = 2;
	assert(!ocean_wave(&d));
	d = wave();
	d.u.offset[GFX_R_NORMAL] = 24;
	assert(!ocean_wave(&d));
	d = wave();
	d.vertex_start = 1;
	assert(!ocean_wave(&d));
	d = wave();
	d.index_size = 2;
	assert(!ocean_wave(&d));
}

/* Keep the local strip keys in sync with the renderer's hash function. */
static void stream_key(void)
{
	uint8_t data[119 * 36 + 1] = { 0 };
	uint8_t *v = data + 1;
	size_t n = sizeof(data) - 1;
	uint64_t key = 0x275b81d05e6cf9a2ull;

	for (size_t i = 0; i + 8 <= n; i += 8)
		memset(v + i, i / 8, 8);
	assert(gfx_key_hash(v, n) == key);
	v[n - 1] = 1;
	assert(gfx_key_hash(v, n) != key);
}

static void geometry(void)
{
	uint8_t data[119 * 36] = { 0 };
	GfxDraw d = wave();

	assert(!gfx_ocean_surface(&d, 249, MHAURA, 128, 256, view, data,
				  sizeof(data)));
	assert(!gfx_ocean_surface(&d, 249, MHAURA, 128, 256, view, data,
				  sizeof(data) - 1));
	assert(!gfx_ocean_surface(&d, 249, MHAURA, 128, 256, view, NULL, 0));
	d.count = UINT32_MAX;
	assert(!gfx_ocean_surface(&d, 249, MHAURA, 128, 256, view, data,
				  sizeof(data)));
}

static void breakers(void)
{
	static const float shore[][3] = {
		{ -819.05f, -4.044f, 148.91f },
		{ -180.6f, 3.956f, -174.29f },
		{ 299.4f, 3.956f, -215.29f },
	};
	static const float eyes[][3] = {
		{ -752, -6, 150 },
		{ -191, 2, -96 },
		{ 248, 3, -156 },
	};
	static const float distances[] = { 758, 118, 158 };
	static const float ebb[] = { -829.9041f, -4.0438f, 148.9136f };
	GfxDraw d = wave();

	assert(!breakers_cut(-6));
	assert(breakers_cut(-5.25f) == 1);
	assert(breakers_cut(27.3125f) == 73);
	assert(breakers_cut(400) == 144);
	assert(breakers_shelf(ebb, eyes[0]) ==
	       breakers_shelf(shore[0], eyes[0]));
	assert(!breakers_strip(&d, 103));
	d.water = 0;
	d.count = BREAKERS_COUNT;
	d.depth.zwrite = 0;
	d.fs.nstages = 1;
	assert(breakers_strip(&d, 103));
	assert(!breakers_strip(&d, 248));
	assert(!breakers_strip(&d, 113));
	d.depth.zwrite = 1;
	assert(!breakers_strip(&d, 103));
	d.depth.zwrite = 0;
	d.count--;
	assert(!breakers_strip(&d, 103));
	d.count++;
	d.u.stride[0] = 40;
	assert(!breakers_strip(&d, 103));
	for (int i = 0; i < 3; i++) {
		const float *s = breakers_shelf(shore[i], eyes[i]);
		float wrong[3];

		assert(s && s[0] == distances[i]);
		assert(s[1] == shore[i][1] && s[3] == (i == 0));
		assert(!breakers_shelf(shore[i], eyes[(i + 1) % 3]));
		memcpy(wrong, shore[i], sizeof(wrong));
		wrong[i ? 2 : 0] -= 100;
		assert(!breakers_shelf(wrong, eyes[i]));
		wrong[i ? 2 : 0] = NAN;
		assert(!breakers_shelf(wrong, eyes[i]));
		memcpy(wrong, shore[i], sizeof(wrong));
		wrong[1] += 1;
		assert(!breakers_shelf(wrong, eyes[i]));
		wrong[1] = NAN;
		assert(!breakers_shelf(wrong, eyes[i]));
		memcpy(wrong, eyes[i], sizeof(wrong));
		wrong[1] = s[1];
		assert(!breakers_shelf(shore[i], wrong));
	}
}

static void fish(void)
{
	const uint64_t small = 0x1b489fb1ad094e7full;
	const uint64_t large = 0x633c5c2990367affull;
	struct breakers_school school = { 0 };
	GfxDraw d = wave();
	float wv[16] = { 0 };

	d.prim = GFX_TRIANGLELIST;
	d.water = 0;
	d.u.stride[0] = 36;
	d.count = 122;
	assert(breakers_fish(&d, small));
	assert(!breakers_fish(&d, large));
	d.count = 204;
	assert(breakers_fish(&d, large));
	assert(!breakers_fish(&d, small));
	d.depth.zwrite = 0;
	assert(!breakers_fish(&d, large));

	wv[0] = wv[5] = wv[10] = .25f;
	wv[12] = 7;
	wv[14] = -11.75f;
	assert(breakers_track(&school, 0, wv));
	assert(school.bounds[0][0] == 7 && school.bounds[0][3] == .25f);
	assert(!school.layers[10] && !school.layers[13]);
	assert(school.layers[11] == 1 && school.layers[12] == 1);
	wv[14] = -12.75f;
	assert(breakers_track(&school, 31, wv));
	assert(school.layers[12] == 0x80000001u);
	assert(school.layers[11] == 1 && school.layers[13] == 0x80000000u);
	assert(!breakers_track(&school, 32, wv));
	wv[14] = -127.99f;
	assert(breakers_track(&school, 1, wv) && school.layers[127] == 2);
	wv[14] = -128;
	assert(!breakers_track(&school, 2, wv));
	wv[14] = 1;
	assert(!breakers_track(&school, 2, wv));
	wv[14] = -.25f;
	assert(breakers_track(&school, 2, wv) && school.layers[0] == 4);
	wv[0] = NAN;
	assert(!breakers_track(&school, 3, wv));
}

int main(void)
{
	strips();
	breakers();
	fish();
	placement();
	state();
	stream_key();
	geometry();
	puts("Ocean wave checks passed");
	return 0;
}
