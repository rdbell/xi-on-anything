/* Curve Jugner's limbs and their moss hems through the original joints. */
#pragma once

#include "gfx_canopy.h"

#define HEM_MAX 128
#define HEM_STEPS 4
/* A split face gains at most six vertices and six triangles. */
#define HEM_VERTICES 6
#define HEM_INDICES 18

/* The top edge of one moss quad, from joint to joint. */
struct hem {
	simd_float3 pos[2], slope[2];
	float u[2], row;
};

struct hem_set {
	struct hem hem[HEM_MAX];
	uint32_t count;
};

static simd_float3 hem_pos(const struct canopy_vertex *v)
{
	return (simd_float3){ v->pos[0], v->pos[1], v->pos[2] };
}

/* The box holds two rows of moss. Return the top of this face's row. */
static float hem_row(const struct canopy_vertex *v, const float *box)
{
	float mid = (box[1] + box[3]) * .5f;
	float y = (v[0].uv[1] + v[1].uv[1] + v[2].uv[1]) / 3;

	return y < mid ? box[1] : mid;
}

static int hem_top(const struct canopy_vertex *v, float row)
{
	return v->uv[1] - row < .012f;
}

/* Join the straightest neighbour. A turn over 60 degrees ends the curve. */
static void hem_slopes(struct hem_set *set)
{
	for (uint32_t i = 0; i < set->count; i++) {
		struct hem *h = set->hem + i;
		simd_float3 dir = simd_normalize(h->pos[1] - h->pos[0]);

		for (int e = 0; e < 2; e++) {
			float best = .5f;

			h->slope[e] = (simd_float3){ 0 };
			for (uint32_t j = 0; j < set->count * 2; j++) {
				const struct hem *o = set->hem + j / 2;
				simd_float3 d =
					o->pos[!(j & 1)] - o->pos[j & 1];
				float c;

				if (j / 2 == i ||
				    simd_distance(o->pos[j & 1], h->pos[e]) >
					    .002f)
					continue;
				d = simd_normalize(e ? d : -d);
				c = simd_dot(d, dir);
				if (c > best) {
					best = c;
					/* Aim midway between both edges. */
					h->slope[e] = (d + dir) / (1 + c) - dir;
				}
			}
		}
	}
}

static void hem_collect(struct hem_set *set, const struct canopy_vertex *src,
			uint32_t count, int strip, const float *box)
{
	set->count = 0;
	for (uint32_t i = 0; i < count; i++) {
		const struct canopy_vertex *v = src + (strip ? i : i * 3);
		float row = hem_row(v, box);

		if (!(canopy_area(v) > 0) || !canopy_inside(v, box))
			continue;
		for (int j = 0; j < 3; j++) {
			const struct canopy_vertex *a = v + j;
			const struct canopy_vertex *b = v + (j + 1) % 3;

			if (!hem_top(a, row) || !hem_top(b, row) ||
			    fabsf(a->uv[0] - b->uv[0]) < .015f)
				continue;
			if (set->count == HEM_MAX) {
				set->count = 0;
				return;
			}
			set->hem[set->count++] = (struct hem){
				.pos = { hem_pos(a), hem_pos(b) },
				.u = { a->uv[0], b->uv[0] },
				.row = row,
			};
		}
	}
	hem_slopes(set);
}

/* Offset from the straight edge. It is zero at both joints. */
static simd_float3 hem_curve(const struct hem *h, float s)
{
	float size = simd_distance(h->pos[0], h->pos[1]);
	float r = 1 - s;

	return (h->slope[0] * r - h->slope[1] * s) * (s * r * size);
}

/*
 * Average the hems that run beside an edge from end to end. The limb and
 * the moss on both sides of it use the same result. Quarter steps give
 * equal floats from either end, so faces that share an edge stay closed.
 */
static int hem_bow(const struct hem_set *set, simd_float3 a, simd_float3 b,
		   float s, simd_float3 *bow)
{
	simd_float3 sum = { 0 };
	int n = 0;

	for (uint32_t i = 0; i < set->count; i++) {
		const struct hem *h = set->hem + i;
		simd_float3 edge = h->pos[1] - h->pos[0];
		float size = simd_dot(edge, edge);
		float x = simd_dot(a - h->pos[0], edge) / size;
		float y = simd_dot(b - h->pos[0], edge) / size;
		int flip = x > y;

		if (fabsf(x - flip) > .25f || fabsf(y - !flip) > .25f ||
		    simd_distance(a, h->pos[0] + x * edge) > .65f ||
		    simd_distance(b, h->pos[0] + y * edge) > .65f)
			continue;
		sum += hem_curve(h, flip ? 1 - s : s);
		n++;
	}
	*bow = n ? sum / n : sum;
	return n;
}

/*
 * Find the top edge above a moss face. Neighbours can mirror their UVs at
 * a joint, so take the one whose far end is closest to this face.
 */
static const struct hem *hem_above(const struct hem_set *set,
				   const struct canopy_vertex *v,
				   const float *box)
{
	const struct hem *best = NULL;
	float row = hem_row(v, box), nearest = INFINITY;

	for (uint32_t i = 0; i < set->count * 2; i++) {
		const struct hem *h = set->hem + i / 2;
		float side = INFINITY;
		int e = i & 1, top = 0;

		if (h->row != row)
			continue;
		for (int j = 0; j < 3; j++) {
			simd_float3 p = hem_pos(v + j);

			top |= hem_top(v + j, row) &&
			       fabsf(v[j].uv[0] - h->u[e]) < .004f &&
			       simd_distance(p, h->pos[e]) < .002f;
			if (fabsf(v[j].uv[0] - h->u[!e]) < .004f)
				side = fminf(side,
					     simd_distance(p, h->pos[!e]));
		}
		if (top && side < nearest) {
			nearest = side;
			best = h;
		}
	}
	return best;
}

/* Move each column of moss with the point it hangs from. */
static simd_float4 hem_moss(const struct hem_set *set, const struct hem *h,
			    const struct canopy_vertex *v)
{
	float s = (v->uv[0] - h->u[0]) / (h->u[1] - h->u[0]);
	simd_float3 bow;

	hem_bow(set, h->pos[0], h->pos[1], simd_clamp(s, 0.f, 1.f), &bow);
	return simd_make_float4(bow, 0);
}

/* Start from the same end on both faces so rounding cannot open a seam. */
static void hem_sample(struct canopy_vertex *v, const struct canopy_vertex *a,
		       const struct canopy_vertex *b, float s)
{
	float r = 1 - s;

	if (memcmp(a->pos, b->pos, sizeof(a->pos)) > 0) {
		const struct canopy_vertex *swap = a;

		a = b;
		b = swap;
		r = s;
		s = 1 - s;
	}
	for (int i = 0; i < 3; i++) {
		v->pos[i] = r * a->pos[i] + s * b->pos[i];
		v->nrm[i] = r * a->nrm[i] + s * b->nrm[i];
	}
	for (int i = 0; i < 2; i++)
		v->uv[i] = r * a->uv[i] + s * b->uv[i];
	for (int i = 0; i < 4; i++)
		v->color[i] =
			(uint8_t)(r * a->color[i] + s * b->color[i] + .5f);
}

/*
 * Split the wood along each hem. The caller leaves HEM_VERTICES and
 * HEM_INDICES of room per face. Returns zero if a face cannot be split.
 */
static int hem_split(const struct hem_set *set, const float *box,
		     struct canopy_vertex *v, simd_float4 *offset,
		     uint16_t *index, uint32_t *nv, uint32_t *ni)
{
	uint32_t count = *ni;

	for (uint32_t i = 0; i < count; i += 3) {
		uint16_t f[3], side[2][HEM_STEPS + 1], *dst = index + i;
		const struct canopy_vertex tri[3] = { v[dst[0]], v[dst[1]],
						      v[dst[2]] };
		int along[3], n = 0, k = 0;

		if (canopy_inside(tri, box))
			continue;
		for (int j = 0; j < 3; j++) {
			simd_float3 bow;

			along[j] = !!hem_bow(set, hem_pos(tri + j),
					     hem_pos(tri + (j + 1) % 3), .5f,
					     &bow);
			n += along[j];
		}
		if (!n)
			continue;
		if (n == 3)
			return 0;
		/* Start at the corner between two long edges, or before one. */
		while (!along[k] || (n == 2 && !along[(k + 2) % 3]))
			k++;
		for (int j = 0; j < 3; j++)
			f[j] = dst[(k + j) % 3];
		for (int e = 0; e < 2; e++) {
			side[e][0] = f[0];
			side[e][HEM_STEPS] = f[1 + e];
			for (int j = 1; j < HEM_STEPS; j++) {
				const struct canopy_vertex *a = v + f[0];
				const struct canopy_vertex *b = v + f[1 + e];
				float s = (float)j / HEM_STEPS;
				simd_float3 bow;

				if (e >= n) {
					side[e][j] = f[2];
					continue;
				}
				hem_sample(v + *nv, a, b, s);
				hem_bow(set, hem_pos(a), hem_pos(b), s, &bow);
				offset[*nv] = simd_make_float4(bow, 0);
				side[e][j] = (*nv)++;
			}
		}
		if (n == 1)
			side[1][0] = f[2];
		for (int j = 0; j < HEM_STEPS; j++) {
			const uint16_t face[2][3] = {
				{ side[0][j], side[0][j + 1], side[1][j + 1] },
				{ side[0][j], side[1][j + 1], side[1][j] },
			};

			for (int e = 0; e < (n == 2 && j ? 2 : 1); e++) {
				memcpy(dst, face[e], sizeof(face[e]));
				dst = index + *ni;
				*ni += 3;
			}
		}
		/* The loop reserves one slot more than it fills. */
		*ni -= 3;
	}
	return 1;
}
