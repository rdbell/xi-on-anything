/* Bounds for consecutive triangles of the world-space Valkurm meshes. */
#pragma once

#include <math.h>
#include <simd/simd.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Low leaves can sink into the sand. Rope and fittings stay anchored. */
#define WORLD_ROSETTES 3
#define WORLD_FITTINGS 4
#define WORLD_LEDGE 5
#define VALKURM_MIN_TRIS 64

struct valkurm_bounds {
	simd_float3 center, extent;
	uint32_t end;
};

static struct valkurm_bounds *valkurm_bounds(const uint8_t *v, uint32_t n)
{
	uint32_t cap = (n + VALKURM_MIN_TRIS - 1) / VALKURM_MIN_TRIS;
	struct valkurm_bounds *boxes = malloc(cap * sizeof(*boxes));
	uint32_t i = 0;

	if (!boxes)
		return NULL;
	for (struct valkurm_bounds *b = boxes; i < n; b++) {
		uint32_t first = i;
		simd_float3 lo, hi, prev;

		memcpy(&lo, v, 12);
		hi = prev = lo;
		for (; i < n && i - first < 1024; i++, v += 3 * 36) {
			simd_float3 p, q, r;

			memcpy(&p, v, 12);
			/* Split where the mesh jumps to another patch. */
			if (i - first >= VALKURM_MIN_TRIS &&
			    simd_any(simd_abs(p - prev) > 32))
				break;
			memcpy(&q, v + 36, 12);
			memcpy(&r, v + 72, 12);
			lo = simd_min(lo, simd_min(p, simd_min(q, r)));
			hi = simd_max(hi, simd_max(p, simd_max(q, r)));
			prev = p;
		}
		b->center = (lo + hi) * .5f;
		/* Allow for the world shader's grid snap and roundoff. */
		b->extent = (hi - lo) * .5f + .01f;
		b->end = i;
	}
	return boxes;
}

/* Shadow maps clamp depth. Test only the four sides in both passes. */
static simd_float4x4 valkurm_planes(const float *vp, const float *pixel)
{
	simd_float4x4 m;

	for (int i = 0; i < 4; i++, vp += 4) {
		float x = vp[0], y = vp[1], w = vp[3];

		if (pixel) {
			x += w * pixel[0];
			y -= w * pixel[1];
		}
		m.columns[i] = simd_make_float4(w + x, w - x, w + y, w - y);
	}
	return m;
}

static int valkurm_visible(const struct valkurm_bounds *b, simd_float4x4 m,
			   int detail, simd_float3 eye)
{
	simd_float3 p = b->center, r = b->extent;
	simd_float4 d, e;

	if (detail) {
		simd_float3 v = simd_abs(p - eye);
		simd_float3 near = simd_max(v - r, (simd_float3){ 0 });

		if (detail == WORLD_ROSETTES) {
			/* Bound the drop at the nearest and farthest leaf. */
			float a = fmaxf(simd_length(near) - 80, 0);
			float z = fmaxf(simd_length(v + r) - 80, 0) + 1.7f;

			p.y += (a + z) * .5f;
			r.y += (z - a) * .5f;
		} else {
			/* One unit beyond the fragment fade. */
			float limit = detail == WORLD_LEDGE ? 113 : 82;

			if (simd_length_squared(near) > limit * limit)
				return 0;
		}
	}
	d = simd_mul(m, simd_make_float4(p, 1));
	e = simd_abs(m.columns[0]) * r.x + simd_abs(m.columns[1]) * r.y +
	    simd_abs(m.columns[2]) * r.z;
	return !simd_any(d + e < 0);
}
