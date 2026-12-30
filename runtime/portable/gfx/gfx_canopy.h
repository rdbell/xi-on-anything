/* Sample the original cutouts in local space so instances share roots. */
#pragma once

#include <simd/simd.h>

#include "../gfx.h"

#define CANOPY_ROOTS 24576

/* The fixed overhead light still points up at night in Yuhtunga. */
static inline int canopy_backlit(uint32_t zone, uint64_t sheet, uint32_t flags,
				 const struct GfxWorldInst *light)
{
	if (!(flags & GFX_WORLD_ATEST) || (flags & GFX_WORLD_BLEND) ||
	    light->sun_dir[3] <= 0 || light->sun_dir[1] >= 0 ||
	    light->sun_col[0] <= .5f)
		return 0;
	if (zone == 123)
		return sheet == 0x5705f111f52b647cull ||
		       sheet == 0x3d0777ebdf090f1dull ||
		       sheet == 0x2ee986fcf41c1373ull;
	return zone == 104 && (sheet == 0xc8c89b7359fb867dull ||
			       sheet == 0x53c9ced168c3f15bull);
}

struct canopy_vertex {
	float pos[3], nrm[3];
	uint8_t color[4];
	float uv[2];
};

static float canopy_random(uint32_t *state)
{
	*state = 1664525u * *state + 1013904223u;
	return (float)(*state >> 8) / 16777216.f;
}

struct canopy_grid {
	const uint16_t *index;
	const simd_float4 *offset;
	simd_float4 *roots;
};

/* Concentrate strands where they hang below the painted edge. */
static int canopy_fringe(const uint8_t *mask, uint32_t w, uint32_t x,
			 uint32_t y, uint32_t bottom)
{
	for (uint32_t i = y + 1; i < bottom && i <= y + 4; i++)
		if (mask[i * w + x] < 96)
			return 1;
	return 0;
}

/* Interpolate the same displacement as the sheet at each attachment. */
static uint32_t canopy_roots(struct canopy_vertex *out,
			     const struct canopy_vertex *src, uint32_t count,
			     int strip, const float *box, int moss,
			     const uint8_t *mask, uint32_t wtex, uint32_t htex,
			     const struct canopy_grid *grid)
{
	uint32_t state = 123, n = 0, seen = 0, stride = 1;

	for (uint32_t i = 0; i < count; i++) {
		struct canopy_vertex tri[3];
		const struct canopy_vertex *v = tri;
		const uint16_t *idx = grid ? grid->index + i * 3 : NULL;
		simd_float3 p[3];
		float area;
		int samples;

		if (idx) {
			for (int j = 0; j < 3; j++)
				tri[j] = src[idx[j]];
		} else {
			v = src + (strip ? i : i * 3);
		}
		for (int j = 0; j < 3; j++)
			memcpy(&p[j], v[j].pos, 12);
		area = simd_length(simd_cross(p[1] - p[0], p[2] - p[0])) * .5f;
		if (!(area > 0))
			continue;
		samples =
			(int)fminf(CANOPY_ROOTS, area * (moss ? 264 : 10) +
							 canopy_random(&state));
		for (int j = 0; j < samples; j++) {
			struct canopy_vertex *r;
			float uv[2];
			float a = canopy_random(&state);
			float b = canopy_random(&state);
			simd_float3 w, pos;
			int k;

			if (a + b > 1)
				a = 1 - a, b = 1 - b;
			w = (simd_float3){ 1 - a - b, a, b };
			for (k = 0; k < 2; k++) {
				float x = w.x * v[0].uv[k] + w.y * v[1].uv[k] +
					  w.z * v[2].uv[k];

				if (!(x >= box[k] && x < box[k + 2]))
					break;
				uv[k] = x;
			}
			if (k < 2)
				continue;
			uint32_t x = (uint32_t)(uv[0] * wtex);
			uint32_t y = (uint32_t)(uv[1] * htex);

			if (x >= wtex || y >= htex || mask[y * wtex + x] < 96)
				continue;
			if (moss && canopy_random(&state) > .14f &&
			    !canopy_fringe(mask, wtex, x, y, box[3] * htex))
				continue;
			if (seen++ % stride)
				continue;
			/* Preserve nearby groups when thinning the tree. */
			if (n == CANOPY_ROOTS) {
				stride *= 2;
				n /= 2;
				for (uint32_t s = 0; s < n; s++) {
					out[s] = out[2 * s];
					if (idx)
						grid->roots[s] =
							grid->roots[2 * s];
				}
			}
			r = out + n;
			memcpy(r->uv, uv, sizeof(uv));
			pos = w.x * p[0] + w.y * p[1] + w.z * p[2];
			memcpy(r->pos, &pos, 12);
			for (k = 0; k < 3; k++)
				r->nrm[k] = canopy_random(&state);
			for (k = 0; k < 4; k++)
				r->color[k] = (uint8_t)(w.x * v[0].color[k] +
							w.y * v[1].color[k] +
							w.z * v[2].color[k]);
			if (idx) {
				const simd_float4 *d = grid->offset;

				grid->roots[n] = w.x * d[idx[0]] +
						 w.y * d[idx[1]] +
						 w.z * d[idx[2]];
			}
			n++;
		}
	}
	return n;
}

/* Each row has one fewer vertex. Both sides share the same edge samples. */
static void canopy_subdivide(struct canopy_vertex *out, uint16_t *index,
			     uint32_t first, const struct canopy_vertex *v,
			     uint32_t steps, int flip)
{
	for (uint32_t y = 0; y <= steps; y++) {
		uint32_t row = steps - y + 1;

		for (uint32_t x = 0; x < row; x++) {
			struct canopy_vertex *r = out++;
			uint32_t a = first + x;
			float u = (float)x / steps, b = (float)y / steps;
			float w = (float)(steps - x - y) / steps;

			for (int i = 0; i < 3; i++) {
				r->pos[i] = w * v[0].pos[i] + u * v[1].pos[i] +
					    b * v[2].pos[i];
				r->nrm[i] = w * v[0].nrm[i] + u * v[1].nrm[i] +
					    b * v[2].nrm[i];
			}
			for (int i = 0; i < 2; i++)
				r->uv[i] = w * v[0].uv[i] + u * v[1].uv[i] +
					   b * v[2].uv[i];
			for (int i = 0; i < 4; i++)
				r->color[i] =
					(uint8_t)(w * v[0].color[i] +
						  u * v[1].color[i] +
						  b * v[2].color[i] + .5f);
			if (x + 1 == row)
				continue;
			*index++ = a;
			*index++ = a + (flip ? row : 1);
			*index++ = a + (flip ? 1 : row);
			if (x + 2 == row)
				continue;
			*index++ = a + row + 1;
			*index++ = a + (flip ? 1 : row);
			*index++ = a + (flip ? row : 1);
		}
		first += row;
	}
}

static int canopy_inside(const struct canopy_vertex *v, const float *box)
{
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 2; j++)
			if (!(v[i].uv[j] >= box[j] && v[i].uv[j] <= box[j + 2]))
				return 0;
	return 1;
}

static float canopy_area(const struct canopy_vertex *v)
{
	simd_float3 p[3];

	for (int j = 0; j < 3; j++)
		memcpy(&p[j], v[j].pos, 12);
	return simd_length(simd_cross(p[1] - p[0], p[2] - p[0])) * .5f;
}

static simd_float3 canopy_sin(simd_float3 p)
{
	return (simd_float3){ sinf(p.x), sinf(p.y), sinf(p.z) };
}

/* The pale blade spans columns 39 to 79. Its rib ends on row 159. */
static simd_float4 canopy_taper(const struct canopy_vertex *v)
{
	float x = (128 * v->uv[0] - 59) / 20;
	float t = (256 * v->uv[1] - 1) / 158;
	float tip = 1 - t;
	float base = t * t;
	float wave = sinf(10 * t + .7f * v->pos[0] + .33f * v->pos[2]);
	float curl = (.05f + .02f * wave) * x * x - .065f * sinf(3.14f * t);
	simd_float3 n, d;

	memcpy(&n, v->nrm, 12);
	curl += .06f * tip * tip * (.4f + wave);
	d = n * curl * fminf(1, tip * 3);
	/* Seat the narrow end of the cutout below the soil. */
	d += (simd_float3){ .08f * x * n.z, .095f, -.08f * x * n.x } *
	     (base * base);
	return (simd_float4){ d.x, d.y, d.z, tip * tip };
}

/* Local displacement and wind weight. Keep hanging strips on the limb. */
static simd_float4 canopy_offset(const struct canopy_vertex *v,
				 const float *box, int moss, int frond)
{
	simd_float3 p, a, b, d;
	float u = (v->uv[0] - box[0]) / (box[2] - box[0]);
	float t = (v->uv[1] - box[1]) / (box[3] - box[1]);
	float wave, wind;

	memcpy(&p, v->pos, 12);
	if (frond) {
		float x = 2 * (2 * u - floorf(2 * u)) - 1;
		float tip = 1 - t;
		float curl;

		memcpy(&a, v->nrm, 12);
		wave = sinf(10 * t + .7f * p.x + .33f * p.z);
		curl = (.18f + .07f * wave) * x * x - .1f * sinf(3.14f * t);
		curl += .17f * tip * tip * (.4f + wave);
		d = a * curl * fminf(1, tip * 3);
		wind = tip * tip;
	} else {
		a = p * (simd_float3){ .98f, .39f, .82f };
		b = canopy_sin(a.yzx + a.zxy * 1.32f);
		d = b * (simd_float3){ .26f, .22f, .26f } +
		    canopy_sin(a * 2.2f - b) * .08f;
		wind = .72f + .28f * b.z;
		if (moss) {
			/* Some sheets have two rows of hanging moss. */
			float tip = sinf(t * 6.2831853f);

			tip *= tip;
			d *= tip * (simd_float3){ .47f, .11f, .47f };
			wind *= .68f * tip;
		}
	}
	return (simd_float4){ d.x, d.y, d.z, wind };
}

#define CANOPY_GROUP 64

struct canopy_bounds {
	simd_float3 center, extent;
};

/* Neighbouring samples usually come from the same small patch. */
static void canopy_bounds(struct canopy_bounds *box,
			  const struct canopy_vertex *v,
			  const simd_float4 *motion, uint32_t count)
{
	simd_float3 lo = (simd_float3){ 0 }, hi = lo;

	for (uint32_t i = 0; i < count; i++) {
		simd_float3 p, q;

		memcpy(&p, v[i].pos, 12);
		q = p + motion[i].xyz;
		if (i % CANOPY_GROUP == 0)
			lo = hi = p;
		lo = simd_min(lo, simd_min(p, q));
		hi = simd_max(hi, simd_max(p, q));
		if ((i + 1) % CANOPY_GROUP == 0 || i + 1 == count) {
			box->center = (lo + hi) * .5f;
			box->extent = (hi - lo) * .5f;
			box++;
		}
	}
}

static simd_float4 canopy_extent(simd_float4x4 m, simd_float3 r)
{
	return simd_abs(m.columns[0]) * r.x + simd_abs(m.columns[1]) * r.y +
	       simd_abs(m.columns[2]) * r.z;
}

/* Expand for the longest shoot and the wind before testing clip space. */
static int canopy_visible(const struct canopy_bounds *box, simd_float4x4 world,
			  simd_float4x4 vp, simd_float3 eye)
{
	simd_float4 p = simd_mul(world, simd_make_float4(box->center, 1));
	simd_float3 r = canopy_extent(world, box->extent).xyz;
	simd_float3 d = simd_max(simd_abs(p.xyz - eye) - r, (simd_float3){ 0 });
	simd_float4 c, e;

	if (simd_length_squared(d) > 12.2f * 12.2f)
		return 0;
	c = simd_mul(vp, p);
	e = canopy_extent(vp, r + 1.6f);
	return fabsf(c.x) <= c.w + e.w + e.x && fabsf(c.y) <= c.w + e.w + e.y;
}
