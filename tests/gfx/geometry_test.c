/* Test the Metal geometry reader with in-memory stand-ins for GPU buffers. */
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../../runtime/portable/gfx.h"

struct GfxTex {
	uint64_t pbr_hash;
};

static int uploads;

static GfxBuf *pbr_buffer(const void *data, uint32_t size)
{
	assert(data && size == 108);
	uploads++;
	return malloc(size);
}

void gfx_buf_destroy(GfxBuf *b)
{
	uploads--;
	free(b);
}

#include "../../runtime/portable/gfx/gfx_geometry_metal.inc"

static int load(const void *data, size_t size)
{
	FILE *fp = tmpfile();
	int ok;

	assert(fp);
	assert(fwrite(data, size, 1, fp) == 1);
	rewind(fp);
	ok = geo_read(fp, 235);
	fclose(fp);
	if (!ok)
		geo_clear();
	return ok;
}

int main(void)
{
	struct geo_vertex tri[] = {
		{ .pos = { 0, 0, 0 }, .normal = { 0, 0, -1 } },
		{ .pos = { 2, 0, 0 }, .normal = { 0, 0, -1 } },
		{ .pos = { 0, 4, 0 }, .normal = { 0, 0, -1 } },
	};
	GfxTex tex = { .pbr_hash = 12 };
	GfxWorldItem it = { .mesh_hash = 9,
			    .tex = &tex,
			    .first = 4,
			    .count = 8,
			    .inst = 7,
			    .prim = GFX_TRIANGLESTRIP };
	unsigned char data[273] = "XIGEO001";

	geo_load(0);
	memcpy(data + 8, (uint32_t[]){ 235, 2 }, 8);
	for (int i = 0; i < 2; i++) {
		unsigned char *p = data + 16 + i * 128;

		memcpy(p, (uint64_t[]){ 8 + i, 11 }, 16);
		memcpy(p + 16, (uint32_t[]){ 1 }, 4);
		memcpy(p + 20, tri, sizeof(tri));
	}
	assert(!load(data, 271));
	assert(!load(data, 273));
	assert(!uploads);
	assert(load(data, 272) && uploads == 2);
	assert(!geo_replace(&it));
	tex.pbr_hash = 11;
	it.flags = GFX_WORLD_ATEST | GFX_WORLD_TWOSIDED;
	assert(!geo_replace(&it));
	it.flags = GFX_WORLD_BLEND;
	assert(!geo_replace(&it));
	it.flags = GFX_WORLD_ATEST;
	it.prim = GFX_TRIANGLELIST;
	assert(!geo_replace(&it));
#ifdef XI_STUDIO
	geo_preview_lists = 1;
	assert(geo_replace(&it) == 1);
	geo_preview_lists = 0;
#endif
	it.prim = GFX_TRIANGLESTRIP;
	assert(geo_replace(&it) == 1);
	assert(it.flags == GFX_WORLD_ATEST);
	assert(it.inst == 7 && it.tex == &tex && it.mesh_hash == 9);
	assert(it.count == 1 && !it.first && it.prim == GFX_TRIANGLELIST);
	assert(it.center[0] == 1 && it.extent[1] == 2);
	geo_clear();
	assert(!uploads);
	memcpy(data + 164, (float[]){ NAN }, 4);
	assert(!load(data, 272) && !uploads);
	memcpy(data + 164, tri, sizeof(tri));
	data[144] = 8;
	assert(!load(data, 272) && !uploads);
	data[144] = 9;
	data[8] = 87;
	assert(!load(data, 272) && !uploads);
	puts("Geometry reader passed");
	return 0;
}
