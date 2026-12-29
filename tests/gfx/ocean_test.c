/* Exercise both harbor layouts without shipping the game's geometry. */
#include <assert.h>
#include <stdio.h>

#include "../../runtime/portable/gfx/gfx_ocean.h"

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

int main(void)
{
	strips();
	placement();
	state();
	stream_key();
	geometry();
	puts("Ocean wave checks passed");
	return 0;
}
