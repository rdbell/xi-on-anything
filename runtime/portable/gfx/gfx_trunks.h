/* Flare the lowest ring of Jugner's six-sided trunks. */
#pragma once

#include "gfx_canopy.h"

#define TRUNK_FACES 12
/* Each side has two fans with eight and five edges and two centres. */
#define TRUNK_VERTICES (6 * 15)
#define TRUNK_INDICES (6 * (8 + 5 - 2) * 3)

struct trunk_band {
	uint32_t face[TRUNK_FACES];
	simd_float2 center;
	float height;
};

static int trunk_reviewed(uint64_t texture, uint64_t mesh)
{
	if (texture != 0xc8c89b7359fb867dULL)
		return 0;
	switch (mesh) {
	case 0x1924cb34acc7e497ULL:
	case 0x78e2be27ab29e65fULL:
	case 0xd6e80268fabe6cb7ULL:
	case 0x2f743a4ea91801bbULL:
		return 1;
	default:
		return 0;
	}
}

/* The root and the hanging strips share a draw. Only the foot is at Y=0. */
static int trunk_fit(struct trunk_band *band, const struct canopy_vertex *v,
		     const uint16_t *index, uint32_t count)
{
	uint32_t n = 0, feet = 0;

	if (count % 3)
		return 0;
	*band = (struct trunk_band){ 0 };
	for (uint32_t i = 0; i < count; i += 3) {
		int base = 0;

		for (int j = 0; j < 3; j++)
			base += v[index[i + j]].pos[1] == 0;
		if (!base)
			continue;
		if (base == 3 || n == TRUNK_FACES)
			return 0;
		band->face[n++] = i;
		for (int j = 0; j < 3; j++) {
			const struct canopy_vertex *p = v + index[i + j];
			const float *a = p->pos;

			if (!(p->uv[0] >= .5f && p->uv[0] <= .75f))
				return 0;
			if (a[1] != 0) {
				if (!(a[1] >= -1.3f && a[1] <= -.7f))
					return 0;
				band->height -= a[1];
			} else if (base == 2) {
				band->center += (simd_float2){ a[0], a[2] };
				feet++;
			}
		}
	}
	if (n != TRUNK_FACES || feet != 12)
		return 0;
	band->center /= 12;
	band->height /= 18;
	return 1;
}

static simd_float4 trunk_offset(const struct trunk_band *band, const float *p,
				float weight)
{
	simd_float2 point = { p[0], p[2] };
	simd_float2 ray = point - band->center;
	float angle = atan2f(ray.y, ray.x);
	float ridge = .5f + .5f * cosf(6 * angle + .28f * sinf(2 * angle));
	float spread = .13f + .035f * cosf(3 * angle + 1);

	/* Keep the joint still and let the flare follow the six ridges. */
	ray = simd_normalize(ray) * band->height * weight * weight *
	      (.018f + spread * ridge);
	return (simd_float4){ ray.x, 0, ray.y, 0 };
}

/* Sample each face separately so the bark keeps its own UVs at a seam. */
static void trunk_sample(const struct trunk_band *band, struct canopy_vertex *v,
			 simd_float4 *offset, const struct canopy_vertex *p[3],
			 simd_float3 w)
{
	float color[4] = { 0 };
	float weight = 0;

	*v = (struct canopy_vertex){ 0 };
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			v->pos[j] += w[i] * p[i]->pos[j];
			v->nrm[j] += w[i] * p[i]->nrm[j];
		}
		for (int j = 0; j < 2; j++)
			v->uv[j] += w[i] * p[i]->uv[j];
		for (int j = 0; j < 4; j++)
			color[j] += w[i] * p[i]->color[j];
		if (p[i]->pos[1] == 0)
			weight += w[i];
	}
	for (int j = 0; j < 4; j++)
		v->color[j] = (uint8_t)(color[j] + .5f);
	*offset = trunk_offset(band, v->pos, weight);
}

/* Keep the upper edge whole. Split both sides of each diagonal equally. */
static void trunk_expand(const struct trunk_band *band, struct canopy_vertex *v,
			 simd_float4 *offset, uint16_t *index, uint32_t nv,
			 uint32_t ni)
{
	for (int i = 0; i < TRUNK_FACES; i++) {
		const struct canopy_vertex *p[3];
		uint16_t *face = index + band->face[i];
		uint32_t center = nv++;

		for (int j = 0; j < 3; j++)
			p[j] = v + face[j];
		trunk_sample(band, v + center, offset + center, p,
			     (simd_float3){ 1, 1, 1 } / 3);
		for (int j = 0; j < 3; j++) {
			int next = (j + 1) % 3;
			int ends = (p[j]->pos[1] == 0) + (p[next]->pos[1] == 0);
			int steps = 1 << ends;

			for (int k = 0; k < steps; k++, nv++) {
				simd_float3 w = { 0 };

				w[next] = (float)k / steps;
				w[j] = 1 - w[next];
				trunk_sample(band, v + nv, offset + nv, p, w);
			}
		}
		for (uint32_t j = center + 1; j < nv; j++) {
			uint16_t *dst = face;

			if (j > center + 1) {
				dst = index + ni;
				ni += 3;
			}
			dst[0] = center;
			dst[1] = j;
			dst[2] = j + 1 == nv ? center + 1 : j + 1;
		}
	}
}
