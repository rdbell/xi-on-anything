/* Valkurm's three beach shelves share an untextured tide strip. */
#pragma once

#include <math.h>

#include "../gfx.h"
#include "gfx_key.h"

/* Match School in the shader. Each metre of depth holds a bit per fish. */
struct breakers_school {
	float bounds[32][4];
	uint32_t layers[128];
};

static int breakers_fish(const struct GfxDraw *d, uint64_t key)
{
	if (d->prim != GFX_TRIANGLELIST || d->water || d->vs.rhw ||
	    !d->depth.zwrite || d->u.stride[0] != 36 || d->indices || d->ibuf ||
	    d->index_size)
		return 0;
	return (d->count == 122 && key == 0x1b489fb1ad094e7full) ||
	       (d->count == 204 && key == 0x633c5c2990367affull);
}

static int breakers_track(struct breakers_school *school, unsigned int i,
			  const float *wv)
{
	float radius = 0, z = -wv[14];
	int first, last;

	if (i >= 32 || !(z > 0 && z < 128))
		return 0;
	/* Both fish meshes fit within two units of their origin. */
	for (int a = 0; a < 12; a += 4) {
		const float *v = wv + a;
		float scale = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];

		if (!isfinite(scale) || !isfinite(wv[12 + a / 4]))
			return 0;
		radius = fmaxf(radius, scale);
	}
	radius = 2 * sqrtf(radius);
	if (!(radius > 0 && radius < 4))
		return 0;
	for (int a = 0; a < 3; a++)
		school->bounds[i][a] = wv[12 + a];
	school->bounds[i][3] = radius * radius;
	first = (int)fmaxf(0, z - radius);
	last = (int)fminf(127, z + radius);
	for (int j = first; j <= last; j++)
		school->layers[j] |= 1u << i;
	return 1;
}

#define BREAKERS_COUNT 1523
#define BREAKERS_BYTES ((BREAKERS_COUNT + 2) * 36)

/* Count the rows between the beach and the eye on the breaker_vs grid. */
static unsigned int breakers_cut(float reach)
{
	unsigned int row;

	for (row = 0; row < 144; row++) {
		float y = row / 144.f;

		if (-5.25f + 27 * y + 305 * y * y * y * y > reach)
			break;
	}
	return row;
}

static int breakers_strip(const struct GfxDraw *d, uint32_t zone)
{
	return zone == 103 && d->count == BREAKERS_COUNT &&
	       d->prim == GFX_TRIANGLESTRIP && !d->tex[0] && !d->water &&
	       !d->caster && !d->indices && !d->ibuf && !d->index_size &&
	       !d->vertex_start && !d->u.vofs && d->u.stride[0] == 36 &&
	       !d->vs.rhw && !d->vs.prog && !d->fs.prog && d->fs.nstages == 1 &&
	       d->fs.alpha_func == 8 && d->pipe.blend && d->pipe.src == 5 &&
	       d->pipe.dst == 6 && d->pipe.op == 1 &&
	       d->pipe.write_mask == 15 && d->depth.zenable &&
	       !d->depth.zwrite && d->depth.zfunc == 4 && !d->depth.stencil &&
	       !d->zbias && !d->scissor[0] && !d->scissor[1] &&
	       !d->scissor[2] && !d->scissor[3];
}

/*
 * Multiple strips can be visible from the cliffs. Match their origins
 * before projecting the waves. Hidden Beach faces west and sits higher.
 * Each row gives the shore distance, level, center and axis swap.
 */
static const float *breakers_shelf(const float *origin, const float *eye)
{
	static const float shelves[][4] = {
		{ 758, -4.044f, 149, 1 },
		{ 118, 3.956f, -181, 0 },
		{ 158, 3.956f, 299, 0 },
	};
	const float *s = shelves[origin[0] < -700 ? 0 : origin[0] < 0 ? 1 : 2];
	int along = s[3] ? 2 : 0;
	int across = 2 - along;
	/* The game moves the strip towards shore as it stretches. */
	float reach = -origin[across] - s[0];

	if (reach > 0 && reach < 128 && fabsf(origin[along] - s[2]) < 1 &&
	    fabsf(origin[1] - s[1]) < .01f && eye[1] < s[1] &&
	    fabsf(eye[along] - s[2]) < 150 && eye[across] + s[0] < 130)
		return s;
	return NULL;
}
