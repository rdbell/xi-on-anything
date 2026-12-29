/* Mhaura and Selbina stack their waves in a different order. */
#pragma once

#include <math.h>
#include <string.h>

#include "../gfx.h"
#include "gfx_key.h"

static int ocean_wave(const struct GfxDraw *d)
{
	static const GfxElem elements[GFX_NREGS] = {
		[GFX_R_POSITION] = { .used = 1, .type = GFX_FLOAT3 },
		[GFX_R_NORMAL] = { .used = 1, .type = GFX_FLOAT3 },
		[GFX_R_DIFFUSE] = { .used = 1, .type = GFX_D3DCOLOR },
		[GFX_R_TEXCOORD0] = { .used = 1, .type = GFX_FLOAT2 },
	};
	/* The texture scrolls, so the UV matrix varies each frame. */
	static const GfxStage stages[] = {
		{ 4, 2, 3, 1, 5, 2, 3, 1, 1, 1, 0, 2 },
		{ 6, 1, 0, 1, 6, 1, 0, 1, 1, 0, 0, 2 },
	};

	return d->water && d->prim == GFX_TRIANGLESTRIP && !d->indices &&
	       !d->ibuf && !d->index_size && !d->vertex_start && !d->u.vofs &&
	       d->cull == 1 && d->fill == 3 && !d->zbias && !d->scissor[0] &&
	       !d->scissor[1] && !d->scissor[2] && !d->scissor[3] &&
	       !d->vs.rhw && !d->vs.prog && !d->vs.flat && !d->fs.prog &&
	       d->vs.ntex == 2 && !d->vs.tci[0] && !d->vs.tci[1] &&
	       d->vs.ttf[0] == 2 && !d->vs.ttf[1] && !d->fs.flat &&
	       d->fs.nstages == 2 && d->fs.alpha_func == 8 &&
	       !memcmp(d->fs.st, stages, sizeof(stages)) && d->pipe.blend &&
	       d->pipe.src == 5 && d->pipe.dst == 6 && d->pipe.op == 1 &&
	       d->pipe.write_mask == 15 && d->depth.zenable &&
	       d->depth.zwrite && d->depth.zfunc == 4 && !d->depth.stencil &&
	       d->u.stride[0] == 36 &&
	       !memcmp(d->vs.el, elements, sizeof(elements)) &&
	       !d->u.offset[GFX_R_POSITION] &&
	       d->u.offset[GFX_R_NORMAL] == 12 &&
	       d->u.offset[GFX_R_DIFFUSE] == 24 &&
	       d->u.offset[GFX_R_TEXCOORD0] == 28;
}

/* Both models have a scale of ten. The water lift affects only clip space. */
static int ocean_placement(const struct GfxU *u, const float *view, float y)
{
	for (int i = 0; i < 16; i++)
		if (!isfinite(u->wvp[i]))
			return 0;
	for (int i = 0; i < 12; i += 4)
		if (u->wvp[i + 3] != -u->wv[i + 2])
			return 0;
	for (int i = 0; i < 12; i++)
		if (!(fabsf(u->wv[i] - 10.f * view[i]) < .0001f))
			return 0;
	for (int i = 12; i < 16; i++) {
		float expected = view[i] + y * view[i - 8];

		if (!(fabsf(u->wv[i] - expected) < .0001f))
			return 0;
	}
	return 1;
}

/*
 * Port Windurst and Kazham share both wave textures with these harbors.
 * gfx_key_hash covers every expanded vertex, including strip joins.
 * These keys use the little-endian streams on Metal.
 */
static uint64_t ocean_strip(const struct GfxDraw *d, uint32_t zone,
			    uint64_t texture, const float *view)
{
	if (zone == 249 && texture == 0xa2150dd1adce46cfull &&
	    !d->vs.lighting && ocean_placement(&d->u, view, -.06f)) {
		if (d->count == 117)
			return 0x7a056be2c178d768ull;
		if (d->count == 2373)
			return 0x0a39344a63270941ull;
	}
	if (zone == 248 && texture == 0xcc947ed3cd241209ull &&
	    d->vs.lighting == 1 && d->count == 5211 &&
	    ocean_placement(&d->u, view, .8f))
		return 0xbff50cac844e621full;
	return 0;
}

static int gfx_ocean_surface(const struct GfxDraw *d, uint32_t zone,
			     uint64_t texture, uint32_t width, uint32_t height,
			     const float *view, const uint8_t *vertices,
			     size_t bytes)
{
	uint64_t key;

	if (!d || !view || !vertices || width != 128 || height != 256 ||
	    !ocean_wave(d))
		return 0;
	key = ocean_strip(d, zone, texture, view);
	return key && bytes == (d->count + 2ull) * 36 &&
	       gfx_key_hash(vertices, bytes) == key;
}
