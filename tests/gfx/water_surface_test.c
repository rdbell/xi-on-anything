/* Test the game's surface tints without a graphics device. */
#include <assert.h>
#include <stdio.h>

#include "../../runtime/portable/gfx/gfx_water_surface.h"

static const float identity[] = {
	1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1
};

static GfxDraw tint(void)
{
	GfxDraw d = {
		.water = 1,
		.prim = GFX_TRIANGLESTRIP,
		.count = 2,
		.u.stride[0] = 36,
		.u.offset[GFX_R_DIFFUSE] = 24,
		.vs.el[GFX_R_POSITION] = { .used = 1, .type = GFX_FLOAT3 },
		.vs.el[GFX_R_DIFFUSE] = { .used = 1, .type = GFX_D3DCOLOR },
		.fs.nstages = 1,
		.fs.st[0] = { .cop = 5,
			      .ca1 = 1,
			      .ca2 = 3,
			      .aop = 6,
			      .aa1 = 1,
			      .aa2 = 3 },
		.depth = { .zenable = 1, .zfunc = 4 },
		.pipe = { .blend = 1,
			  .src = 5,
			  .dst = 2,
			  .op = 1,
			  .write_mask = 15 },
	};

	memcpy(d.u.wv, identity, sizeof(identity));
	return d;
}

static void geometry(void)
{
	float v[4][9] = { { 0, 1, 0 }, { 0, 1, 1 }, { 1, 1, 0 }, { 1, 1, 1 } };
	float iv[16] = { 1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1 };
	GfxDraw d = tint();

	d.data[0] = v;
	d.size[0] = sizeof(v);
	assert(gfx_water_surface(&d, identity, NULL, 0));
	d.pipe.dst = 6;
	d.depth.zwrite = 1;
	d.fs.fog = 3;
	assert(gfx_water_surface(&d, identity, NULL, 0));

	/* A pitched camera leaves the same surface horizontal. */
	assert(!gfx_water_surface(&d, iv, NULL, 0));
	d.u.wv[5] = d.u.wv[10] = 0;
	d.u.wv[6] = 100;
	d.u.wv[9] = -100;
	d.u.wv[14] = 120;
	assert(gfx_water_surface(&d, iv, NULL, 0));
	v[3][1] += .001f;
	assert(!gfx_water_surface(&d, iv, NULL, 0));
	v[3][1] = 1;
	v[1][2] = NAN;
	assert(!gfx_water_surface(&d, iv, NULL, 0));
	v[1][2] = 1;
	iv[9] = INFINITY;
	assert(!gfx_water_surface(&d, iv, NULL, 0));
}

static void state(void)
{
	GfxDraw d = tint();

	assert(gfx_water_tint(&d));
	d.water = 0;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.fs.st[0].tex = 1;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.fs.st[0].cop = 4;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.fs.alpha_func = 5;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.fs.nstages++;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.pipe.dst = 1;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.pipe.op++;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.vs.prog = 1;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.vs.el[GFX_R_POSITION].stream = 1;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.u.stride[0] = 12;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.vertex_start = 1;
	assert(!gfx_water_tint(&d));
	d = tint();
	d.index_size = 2;
	assert(!gfx_water_tint(&d));
}

static void bounds(void)
{
	uint8_t data[4 * 36 + 1] = { 0 };
	GfxDraw d = tint();

	assert(!gfx_water_surface(&d, identity, NULL, 0));
	assert(!gfx_water_surface(&d, NULL, data, sizeof(data)));
	assert(!gfx_water_surface(&d, identity, data, 4 * 36 - 1));
	assert(gfx_water_surface(&d, identity, data + 1, 4 * 36));
	d.count = UINT32_MAX;
	assert(!gfx_water_surface(&d, identity, data, sizeof(data)));
}

int main(void)
{
	geometry();
	state();
	bounds();
	puts("Water surface checks passed");
	return 0;
}
