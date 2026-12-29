/* The original floating reed cards have two panels with a common fold. */
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../gfx.h"
#include "gfx_pbr_pack.h"

struct bed_vertex {
	float pos[3], normal[3];
	uint8_t color[4];
	float uv[2];
};

_Static_assert(sizeof(struct bed_vertex) == 36, "reed vertex layout");

struct bed_mesh {
	struct bed_vertex v[36];
	uint16_t indices[144];
};

static void bed_lerp(struct bed_vertex *out, const struct bed_vertex *a,
		     const struct bed_vertex *b, float t)
{
	for (int j = 0; j < 3; j++) {
		out->pos[j] = a->pos[j] + t * (b->pos[j] - a->pos[j]);
		out->normal[j] =
			a->normal[j] + t * (b->normal[j] - a->normal[j]);
	}
	for (int j = 0; j < 4; j++)
		out->color[j] =
			a->color[j] + t * (b->color[j] - a->color[j]) + .5f;
	for (int j = 0; j < 2; j++)
		out->uv[j] = a->uv[j] + t * (b->uv[j] - a->uv[j]);
}

static int bed_build(struct bed_mesh *out, const struct GfxPbrReedBeds *beds,
		     const GfxU *u, const uint8_t *pos, const uint8_t *attr,
		     const void *indices)
{
	static const uint16_t order[] = { 0, 1, 2, 1, 3, 2, 4, 0, 5, 0, 2, 5 };
	static const int texel[][2] = { { 64, 1 },   { 125, 1 }, { 64, 62 },
					{ 125, 62 }, { 1, 1 },	 { 1, 62 } };
	static const int tips[] = { 4, 0, 1 }, roots[] = { 5, 2, 3 };
	struct bed_vertex v[6];
	float anchors[3][2];
	float c = u->axis_xz[0] / 32767.f, s = u->axis_xz[1] / 32767.f;

	if (!pos || !attr || !indices || (!c && !s) ||
	    memcmp(indices, order, sizeof(order)))
		return 0;
	for (int j = 0; j < 6; j++) {
		memcpy(v[j].pos, pos + 12 * j, 12);
		memcpy((uint8_t *)&v[j] + 12, attr + 24 * j, 24);
		if (v[j].uv[0] != texel[j][0] / 128.f ||
		    v[j].uv[1] != texel[j][1] / 64.f)
			return 0;
	}
	for (int j = 0; j < 3; j++) {
		const float *p = v[roots[j]].pos;

		if (!(fabsf(p[1] - 1.3471f) < .01f &&
		      fabsf(v[tips[j]].pos[1] + 3.69674f) < .01f))
			return 0;
		anchors[j][0] = u->origin_xz[0] + c * p[0] - s * p[2];
		anchors[j][1] = u->origin_xz[1] + s * p[0] + c * p[2];
	}
	const float *depth = gfx_pbr_find_reed_bed(beds, anchors);

	if (!depth)
		return 0;
	/* Keep the waterline fixed and move both ends of each root fork. */
	for (int j = 0; j < 9; j++) {
		int a = j < 4 ? 0 : 1, b = a + 1;
		float t = (j - 4 * a) * .25f;
		struct bed_vertex *p = &out->v[j];

		bed_lerp(p, &v[tips[a]], &v[tips[b]], t);
		bed_lerp(p + 27, &v[roots[a]], &v[roots[b]], t);
		float h = p[27].pos[1] - p->pos[1];

		bed_lerp(p + 9, p, p + 27, -p->pos[1] / h);
		bed_lerp(p + 18, p, p + 27, (.34f - p->pos[1]) / h);
		p[18].pos[1] += depth[j];
		p[27].pos[1] += depth[j];
	}
	for (int j = 0; j < 24; j++) {
		int i = j + j / 8;
		uint16_t *q = out->indices + 6 * j;

		q[0] = i;
		q[1] = q[3] = i + 1;
		q[2] = q[5] = i + 9;
		q[4] = i + 10;
	}
	return 1;
}
