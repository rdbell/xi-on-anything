/* The flat tint layer under the game's animated water effects. */
#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../gfx.h"

static int gfx_water_tint(const struct GfxDraw *d)
{
	GfxStage s = d->fs.st[0];
	GfxElem p = d->vs.el[GFX_R_POSITION], c = d->vs.el[GFX_R_DIFFUSE];

	/* Windurst adds its tint. Bastok blends it by alpha. */
	return d->water && d->prim == GFX_TRIANGLESTRIP && d->count &&
	       d->count <= 16384 && !d->indices && !d->ibuf && !d->index_size &&
	       !d->vertex_start && !d->u.vofs && !d->vs.rhw && !d->vs.prog &&
	       !d->vs.lighting && !d->vs.flat && !d->fs.prog &&
	       (!d->fs.alpha_func || d->fs.alpha_func == 8) &&
	       d->fs.nstages == 1 && !s.tex && s.cop == 5 && s.aop == 6 &&
	       s.ca1 == 1 && s.aa1 == 1 && s.ca2 == 3 && s.aa2 == 3 &&
	       d->pipe.blend && d->pipe.src == 5 &&
	       (d->pipe.dst == 2 || d->pipe.dst == 6) && d->pipe.op == 1 &&
	       d->pipe.write_mask == 15 && d->depth.zenable &&
	       d->depth.zfunc == 4 && !d->depth.stencil &&
	       d->u.stride[0] == 36 && p.used && !p.stream &&
	       p.type == GFX_FLOAT3 && !d->u.offset[GFX_R_POSITION] && c.used &&
	       !c.stream && c.type == GFX_D3DCOLOR &&
	       d->u.offset[GFX_R_DIFFUSE] == 24;
}

/*
 * Pass stream zero at its buffer offset, or NULL for the draw's own bytes.
 * A waterfall can have the same normals as still water. Check the height
 * of every corner using only the world matrix's vertical component.
 */
static int gfx_water_surface(const struct GfxDraw *d, const float *iv,
			     const uint8_t *vertices, size_t bytes)
{
	float y[3], lo = INFINITY, hi = -INFINITY;

	if (!d || !iv || !gfx_water_tint(d))
		return 0;
	if (!vertices) {
		vertices = (const uint8_t *)d->data[0];
		bytes = d->size[0];
	}
	if (!vertices || bytes < (d->count + 2) * 36)
		return 0;
	/* Translation is common to the whole strip. */
	for (int k = 0; k < 3; k++) {
		const float *r = d->u.wv + 4 * k;

		if (!isfinite(d->u.wv[12 + k]) || !isfinite(iv[12 + k]))
			return 0;
		y[k] = r[0] * iv[1] + r[1] * iv[5] + r[2] * iv[9];
	}
	if (!(fabsf(y[0]) + fabsf(y[1]) + fabsf(y[2]) > 0))
		return 0;
	for (uint32_t i = 0; i < d->count + 2; i++) {
		float v[3], h;

		memcpy(v, vertices + 36 * i, sizeof(v));
		h = v[0] * y[0] + v[1] * y[1] + v[2] * y[2];
		if (!isfinite(h))
			return 0;
		if (h < lo)
			lo = h;
		if (h > hi)
			hi = h;
		if (hi - lo > .002f)
			return 0;
	}
	return 1;
}
