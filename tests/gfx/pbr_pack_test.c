/*
 * Unit tests for gfx_pbr_pack: DDS parsing (BC1/BC3/BC4/BC5/BC7/RGBA8),
 * pack.json priority layering, zone.json loading, and async worker streaming.
 */
#define _DEFAULT_SOURCE
#include "gfx_pbr_pack.h"
#include "gfx_reed_beds.h"
#include "gfx_palm.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void wr_u32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xffu);
	p[1] = (uint8_t)((v >> 8) & 0xffu);
	p[2] = (uint8_t)((v >> 16) & 0xffu);
	p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static size_t build_dds_dx10(uint8_t *out, size_t cap, uint32_t w, uint32_t h,
			     uint32_t mips, uint32_t dxgi, uint32_t block,
			     uint8_t fill)
{
	size_t off = 148u;

	memset(out, 0, cap);
	wr_u32(out + 0, 0x20534444u);
	wr_u32(out + 4, 124u);
	wr_u32(out + 8, 0x1007u | (mips > 1 ? 0x20000u : 0u));
	wr_u32(out + 12, h);
	wr_u32(out + 16, w);
	wr_u32(out + 28, mips);
	wr_u32(out + 76, 32u);
	wr_u32(out + 80, 0x4u);
	memcpy(out + 84, "DX10", 4);
	wr_u32(out + 128, dxgi);
	wr_u32(out + 132, 3u);
	wr_u32(out + 144, 1u);
	for (uint32_t l = 0; l < mips; ++l) {
		uint32_t mw = (w >> l) ? (w >> l) : 1u;
		uint32_t mh = (h >> l) ? (h >> l) : 1u;
		size_t sz = block ? (size_t)((mw + 3u) / 4u) *
					    ((mh + 3u) / 4u) * block :
				    (size_t)mw * mh * 4u;

		assert(off + sz <= cap);
		memset(out + off, (uint8_t)(fill + l), sz);
		off += sz;
	}
	return off;
}

static size_t build_dds_fourcc(uint8_t *out, size_t cap, uint32_t w, uint32_t h,
			       const char fourcc[4], uint32_t block,
			       uint8_t fill)
{
	size_t sz = (size_t)((w + 3u) / 4u) * ((h + 3u) / 4u) * block;

	assert(128u + sz <= cap);
	memset(out, 0, cap);
	wr_u32(out + 0, 0x20534444u);
	wr_u32(out + 4, 124u);
	wr_u32(out + 8, 0x1007u);
	wr_u32(out + 12, h);
	wr_u32(out + 16, w);
	wr_u32(out + 28, 1u);
	wr_u32(out + 76, 32u);
	wr_u32(out + 80, 0x4u);
	memcpy(out + 84, fourcc, 4);
	memset(out + 128, fill, sz);
	return 128u + sz;
}

static void write_file(const char *path, const void *buf, size_t sz)
{
	FILE *f = fopen(path, "wb");

	assert(f != NULL);
	assert(fwrite(buf, 1, sz, f) == sz);
	fclose(f);
}

static void test_dds_parser(void)
{
	uint8_t buf[4096];
	struct GfxPbrImage img;
	size_t sz;

	/* BC7 DX10 SRGB with full 4-level mip chain (8x8 -> 1x1). */
	sz = build_dds_dx10(buf, sizeof(buf), 8, 8, 4, 99, 16, 0x30);
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_BC7);
	assert(img.w == 8 && img.h == 8 && img.levels == 4);
	assert(img.mips[0].offset == 0 && img.mips[0].size == 64);
	assert(img.mips[1].offset == 64 && img.mips[1].size == 16);
	assert(img.mips[2].offset == 80 && img.mips[2].size == 16);
	assert(img.mips[3].offset == 96 && img.mips[3].size == 16);
	assert(img.data_size == 112);
	assert(img.data[0] == 0x30 && img.data[96] == 0x33);
	gfx_pbr_image_free(&img);

	/* Truncated BC7 must fail cleanly. */
	assert(gfx_pbr_parse_dds(buf, sz - 1, &img) == 0);

	/* BC5 DX10 (83) and legacy ATI2. */
	sz = build_dds_dx10(buf, sizeof(buf), 16, 8, 2, 83, 16, 0x50);
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_BC5 && img.levels == 2);
	assert(img.mips[0].size == 128 && img.mips[1].size == 32);
	gfx_pbr_image_free(&img);

	sz = build_dds_fourcc(buf, sizeof(buf), 4, 4, "ATI2", 16, 0x77);
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_BC5 && img.data[0] == 0x77);
	gfx_pbr_image_free(&img);

	/* Legacy DXT1 / DXT5 / ATI1. */
	sz = build_dds_fourcc(buf, sizeof(buf), 8, 4, "DXT1", 8, 0x11);
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_BC1 && img.data_size == 16);
	gfx_pbr_image_free(&img);

	sz = build_dds_fourcc(buf, sizeof(buf), 8, 4, "DXT5", 16, 0x22);
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_BC3 && img.data_size == 32);
	gfx_pbr_image_free(&img);

	sz = build_dds_fourcc(buf, sizeof(buf), 4, 4, "ATI1", 8, 0x44);
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_BC4 && img.data_size == 8);
	gfx_pbr_image_free(&img);

	/* BGRA8 DX10 swaps R and B into RGBA8. */
	sz = build_dds_dx10(buf, sizeof(buf), 2, 2, 1, 87, 0, 0);
	buf[148] = 0x10;
	buf[149] = 0x20;
	buf[150] = 0x30;
	buf[151] = 0xff;
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_RGBA8);
	assert(img.data[0] == 0x30 && img.data[1] == 0x20 &&
	       img.data[2] == 0x10 && img.data[3] == 0xff);
	gfx_pbr_image_free(&img);

	/* Bad magic / zero dimensions rejected. */
	buf[0] = 'X';
	assert(gfx_pbr_parse_dds(buf, sz, &img) == 0);
}

static void load_async(uint64_t hash, struct GfxPbrLoadedMat *m)
{
	assert(gfx_pbr_pack_request(hash) == 1);
	for (int tries = 0; tries < 2000; ++tries) {
		if (gfx_pbr_pack_poll(m)) {
			assert(m->ok && m->hash == hash);
			return;
		}
		usleep(1000);
	}
	assert(0 && "material load timed out");
}

static void test_water_match(void)
{
	uint8_t v[108] = { 0 };
	struct GfxPbrWaterStrip strip = { .hash = 0x92e8e554f60656e1ull,
					  .count = 3 };
	struct GfxPbrWater water = { .strips = &strip, .nstrips = 1 };

	assert(gfx_pbr_water_matches(&water, 5, 1, v, sizeof(v)));
	assert(!gfx_pbr_water_matches(&water, 4, 1, v, sizeof(v)));
	assert(!gfx_pbr_water_matches(&water, 5, 1, v, sizeof(v) - 1));
	assert(!gfx_pbr_water_matches(&water, 5, UINT32_MAX, v, sizeof(v)));
	v[107] = 1;
	assert(!gfx_pbr_water_matches(&water, 5, 1, v, sizeof(v)));
}

static void test_water(const char *base, const char *hero)
{
	static const struct {
		uint32_t offset, value;
	} invalid[] = {
		{ 0, 0 }, /* magic */
		{ 4, 2 }, /* version */
		{ 8, 235 }, /* zone */
		{ 12, 0 }, /* no strips */
		{ 12, UINT32_MAX }, /* oversized table */
		{ 16, 0 }, /* zero hash */
		{ 28, 2 }, /* short strip */
		{ 32, 0xbf800000 }, /* negative distance */
		{ 36, 0x7f800000 }, /* infinity */
		{ 40, 0 }, /* tag */
		{ 44, 1 }, /* mixed surface heights */
		{ 44, 2 }, /* unknown flags */
		{ 56, 2 }, /* overlap */
		{ 56, 4 }, /* gap */
		{ 60, UINT32_MAX }, /* overflowing range */
		{ 80, 0x7fc00000 }, /* NaN */
		{ 84, 0x7f7fffff }, /* extreme position */
		{ 92, 0xbf800000 }, /* negative alpha */
		{ 172, 0x40000000 }, /* alpha over one */
	};
	uint8_t data[16 + 2 * 32 + 6 * 16 + 16] = "XWTR";
	size_t size = sizeof(data) - 16;
	const char *json = "{\"water_y\":2.5}";
	struct GfxPbrZoneCfg cfg;
	struct GfxPbrWater water;
	char low[704], high[704];

	assert(!gfx_pbr_load_water(0, &water));
	assert(!gfx_pbr_load_water(238, &water));
	assert(!water.strips && !water.vertices);
	snprintf(low, sizeof(low), "%s/maps", base);
	assert(!mkdir(low, 0755));
	snprintf(low, sizeof(low), "%s/maps/238", base);
	assert(!mkdir(low, 0755));
	snprintf(low, sizeof(low), "%s/maps/238/zone.json", base);
	write_file(low, json, strlen(json));
	snprintf(low, sizeof(low), "%s/maps/238/water.bin", base);
	snprintf(high, sizeof(high), "%s/zones/238", hero);
	assert(!mkdir(high, 0755));
	snprintf(high, sizeof(high), "%s/zones/238/water.bin", hero);

	wr_u32(data + 4, 1);
	wr_u32(data + 8, 238);
	wr_u32(data + 12, 2);
	for (int i = 0; i < 2; i++) {
		uint8_t *p = data + 16 + i * 32;

		wr_u32(p, i + 1);
		wr_u32(p + 8, 3 * i);
		wr_u32(p + 12, 3);
		wr_u32(p + 16, 0x3f800000);
		wr_u32(p + 20, 0x40000000);
		memcpy(p + 24, i ? "wt02" : "wt01", 4);
	}
	wr_u32(data + 52, 0xfedcba98);
	wr_u32(data + 80, 0xbf800000);
	wr_u32(data + 172, 0x3f000000);
	write_file(low, data, size);
	wr_u32(data + 16, 3);
	write_file(high, data, size);
	assert(gfx_pbr_pack_load_zone(238, &cfg));
	assert(cfg.has_water_y && cfg.water_y == 2.5f);
	gfx_pbr_zone_cfg_free(&cfg);
	assert(gfx_pbr_load_water(238, &water));
	assert(water.nstrips == 2 && water.nvertices == 6);
	assert(!water.unlifted);
	assert(water.strips[0].hash == 3);
	assert(water.strips[1].hash == 0xfedcba9800000002ull);
	assert(water.strips[1].first == 3 && water.strips[1].count == 3);
	assert(water.vertices[0][0] == -1 && water.vertices[5][3] == .5f);
	gfx_pbr_water_free(&water);
	assert(!water.strips && !water.vertices && !water.nvertices);

	write_file(high, data, size - 1);
	assert(gfx_pbr_load_water(238, &water));
	assert(water.strips[0].hash == 1);
	gfx_pbr_water_free(&water);
	assert(!unlink(low));
	assert(!gfx_pbr_load_water(238, &water));
	write_file(high, data, size - 16);
	assert(!gfx_pbr_load_water(238, &water));
	write_file(high, data, size + 16);
	assert(!gfx_pbr_load_water(238, &water));
	for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); i++) {
		uint8_t bad[sizeof(data)];

		memcpy(bad, data, size);
		wr_u32(bad + invalid[i].offset, invalid[i].value);
		write_file(high, bad, size);
		assert(!gfx_pbr_load_water(238, &water));
		assert(!water.nstrips && !water.nvertices);
		assert(!water.strips && !water.vertices);
	}
	wr_u32(data + 44, 1);
	wr_u32(data + 76, 1);
	write_file(high, data, size);
	assert(gfx_pbr_load_water(238, &water));
	assert(water.unlifted);
	gfx_pbr_water_free(&water);
}

static void test_palm_sand(void)
{
	static const int u[] = { 112, 127, 1, 16, 32, 48, 63, 65, 80, 96 };
	static const int starts[] = { 0, 4, 6, 8, 10, 14, 16, 18 };
	struct palm_attr ring[20] = { 0 };
	uint16_t idx[48];

	for (int i = 0; i < 8; i++) {
		int a = starts[i], b = (a + 2) % 20;
		uint16_t quad[] = { a, a + 1, b, a + 1, b + 1, b };

		memcpy(idx + i * 6, quad, sizeof(quad));
	}
	for (int start = 0; start <= 5; start += 5) {
		for (int i = 0; i < 20; i++) {
			ring[i].uv[0] = u[(start + i / 2) % 10] / 512.f;
			ring[i].uv[1] = (i & 1 ? 95.f : 17.f) / 128.f;
		}
		assert(palm_sand(ring, idx));
	}
	assert(!palm_sand(NULL, idx));
	assert(!palm_sand(ring, NULL));
	idx[47] = 1;
	assert(!palm_sand(ring, idx));
	idx[47] = 0;
	ring[19].uv[1] = 63.f / 128.f;
	assert(!palm_sand(ring, idx));
}

static void test_palm(int base)
{
	static const uint8_t order[] = { 0, 1, 2, 1, 3, 2, 1, 4, 3, 4, 5, 3,
					 6, 7, 1, 7, 4, 1, 8, 6, 0, 6, 1, 0 };
	static const int u[] = { 63, 1, 63, 1, 63, 63, 1, 63, 63 };
	static const int v[] = { 64, 64, 127, 127, 64, 127, 1, 1, 1 };
	struct palm_mesh in = { 0 }, out;
	int first = base ? 336 : 0;
	int count = first / 3 + 96;
	int n = base + 108;

	for (int i = 0; i < 12; i++) {
		int start = base + 9 * i;

		for (int j = 0; j < 24; j++)
			in.idx[first + 24 * i + j] = start + order[j];
		for (int j = 0; j < 9; j++) {
			int k = start + j;

			in.pos[k][0] = i + (v[j] - 1) / 32.f;
			in.pos[k][1] = -10;
			in.pos[k][2] = (u[j] - 1) / 64.f;
			in.attr[k].normal[0] = 1;
			memset(in.attr[k].color, 128, 4);
			in.attr[k].uv[0] = u[j] / 128.f;
			in.attr[k].uv[1] = v[j] / 128.f;
		}
	}
	assert(palm_build(&out, count, in.pos, in.attr, in.idx, 1));
	assert(!memcmp(out.idx, in.idx, 6 * count));
	assert(!memcmp(out.pos, in.pos, 12 * n));
	assert(!memcmp(out.attr, in.attr, 24 * n));
	for (int i = 0; i < 288; i++)
		assert(out.idx[first + 288 + i] == in.idx[first + i] + 108);
	for (int i = 0; i < 12; i++) {
		int root = n + i * 9 + 6;
		int tip = root - 3;
		struct palm_attr *a = &out.attr[tip];

		assert(!memcmp(out.pos[root], in.pos[root - 108], 12));
		assert(out.pos[tip][0] > i && out.pos[tip][0] < i + 3.5f);
		assert(out.pos[tip][1] > -10 && out.pos[tip][2] > 0);
		assert(a->normal[2] > 0 && a->normal[0] < 1);
		assert(a->color[0] < 128 && a->color[3] == 128);
		assert(!memcmp(a->uv, in.attr[tip - 108].uv, 8));
	}
	assert(palm_build(&out, count, in.pos, in.attr, in.idx, 0));
	assert(!memcmp(out.pos[n + 3], in.pos[base + 6], 12));
	assert(palm_build(&out, count, in.pos, in.attr, in.idx, 1));
	/* Follow a moving frond without shifting its neighbors. */
	float x = out.pos[n + 3][0];

	for (int i = 0; i < 9; i++)
		in.pos[base + i][0] += 2;
	assert(palm_build(&out, count, in.pos, in.attr, in.idx, 1));
	assert(out.pos[n + 6][0] == 2 && out.pos[n + 15][0] == 1);
	assert(fabsf(out.pos[n + 3][0] - x - 2) < 1e-5f);
	assert(!palm_build(&out, 112, in.pos, in.attr, in.idx, 1));
	assert(!palm_build(&out, count, NULL, in.attr, in.idx, 1));
	assert(!palm_build(&out, count, in.pos, NULL, in.idx, 1));
	assert(!palm_build(&out, count, in.pos, in.attr, NULL, 1));
	in.idx[first + 287] = n;
	assert(!palm_build(&out, count, in.pos, in.attr, in.idx, 1));
	in.idx[first + 287] = n - 9;
	in.attr[n - 1].uv[0] = .51f;
	assert(!palm_build(&out, count, in.pos, in.attr, in.idx, 1));
	if (base) {
		in.attr[n - 1].uv[0] = 63.f / 128;
		in.idx[0] = base;
		assert(!palm_build(&out, count, in.pos, in.attr, in.idx, 1));
	}
}

static void check_reed_mesh(const struct bed_mesh *mesh)
{
	for (int i = 0; i < 9; i++) {
		const struct bed_vertex *v = mesh->v + i;
		float depth = i * .25f;
		float x = i < 4 ? 1 + i * 15.75f : 64 + (i - 4) * 15.25f;

		assert(v->pos[0] == i - 4.125f);
		assert(v->uv[0] == x / 128 && v[27].uv[0] == x / 128);
		assert(fabsf(v[9].pos[1]) < .00001f);
		assert(fabsf(v[9].uv[1] - .714191f) < .00001f);
		assert(fabsf(v[18].pos[1] - depth - .34f) < .00001f);
		assert(fabsf(v[18].uv[1] - .778440f) < .00001f);
		assert(fabsf(v[27].pos[1] - depth - 1.3471f) < .00001f);
		assert(v[27].pos[0] == i - 4 &&
		       v[27].pos[2] == abs(i - 4) * .5f);
		assert(v[27].uv[1] == 62.f / 64);
		assert(v[9].color[0] == 53 && v[9].color[3] == 128);
		assert(fabsf(v[9].normal[2] + .732922f) < .00001f);
	}
	for (int row = 0; row < 3; row++) {
		for (int col = 0; col < 8; col++) {
			const uint16_t *q = mesh->indices + 6 * (row * 8 + col);
			int a = row * 9 + col;

			assert(q[0] == a && q[1] == a + 1 && q[2] == a + 9);
			assert(q[3] == q[1] && q[4] == a + 10 && q[5] == q[2]);
		}
	}
}

static void test_reed_card(const char *path)
{
	/* Only the tips move with the wind. */
	float xyz[][3] = {
		{ -.125f, -3.69674f, 0 },  { 3.875f, -3.69674f, 2 },
		{ 0, 1.3471f, 0 },	   { 4, 1.3471f, 2 },
		{ -4.125f, -3.69674f, 2 }, { -4, 1.3471f, 2 },
	};
	struct {
		float normal[3];
		uint8_t color[4];
		float uv[2];
	} stream[6] = { 0 };
	const void *pos = xyz, *attr = stream;
	uint16_t idx[] = { 0, 1, 2, 1, 3, 2, 4, 0, 5, 0, 2, 5 };
	float texel[] = { 64, 125, 64, 125, 1, 1 };
	GfxU u = { .origin_xz = { 6, 9 }, .axis_xz = { 0, 32767 } };
	/* A quarter turn puts the three roots at (4,5), (6,9), (4,13). */
	float record[] = { 4,	5,    6, 9,	4,    13,    0, .25f,
			   .5f, .75f, 1, 1.25f, 1.5f, 1.75f, 2 };
	uint8_t data[16 + sizeof(record)] = "XRBD";
	struct GfxPbrReedBeds beds;
	struct bed_mesh mesh;

	wr_u32(data + 4, 1);
	wr_u32(data + 8, 238);
	wr_u32(data + 12, 1);
	for (int i = 0; i < 15; i++) {
		uint32_t bits;

		memcpy(&bits, &record[i], sizeof(bits));
		wr_u32(data + 16 + 4 * i, bits);
	}
	write_file(path, data, sizeof(data));
	assert(gfx_pbr_load_reed_beds(238, &beds));
	for (int i = 0; i < 6; i++) {
		int root = i == 2 || i == 3 || i == 5;

		stream[i].normal[root ? 2 : 1] = -1;
		memset(stream[i].color, root ? 26 : 128, 3);
		stream[i].color[3] = 128;
		stream[i].uv[0] = texel[i] / 128;
		stream[i].uv[1] = (root ? 62.f : 1.f) / 64;
	}
	assert(bed_build(&mesh, &beds, &u, pos, attr, idx));
	check_reed_mesh(&mesh);

	assert(!bed_build(&mesh, &beds, &u, NULL, attr, idx));
	assert(!bed_build(&mesh, &beds, &u, pos, NULL, idx));
	assert(!bed_build(&mesh, &beds, &u, pos, attr, NULL));
	idx[11] = 4;
	assert(!bed_build(&mesh, &beds, &u, pos, attr, idx));
	idx[11] = 5;
	stream[4].uv[0] = 0;
	assert(!bed_build(&mesh, &beds, &u, pos, attr, idx));
	stream[4].uv[0] = 1.f / 128;
	xyz[2][1] += .02f;
	assert(!bed_build(&mesh, &beds, &u, pos, attr, idx));
	xyz[2][1] = 1.3471f;
	u.axis_xz[1] = 0;
	assert(!bed_build(&mesh, &beds, &u, pos, attr, idx));
	u.axis_xz[1] = 32767;
	u.origin_xz[0] += .1f;
	assert(!bed_build(&mesh, &beds, &u, pos, attr, idx));
	u.origin_xz[0] = 6;
	xyz[0][0] = .125f;
	assert(bed_build(&mesh, &beds, &u, pos, attr, idx));
	assert(mesh.v[4].pos[0] == .125f && mesh.v[31].pos[0] == 0);
	gfx_pbr_reed_beds_free(&beds);
}

static void test_reed_beds(const char *base, const char *hero)
{
	static const struct {
		uint32_t offset, value;
	} invalid[] = {
		{ 0, 0 },
		{ 4, 2 },
		{ 8, 239 },
		{ 12, 0 },
		{ 12, UINT32_MAX },
		{ 16, 0x7f800000 }, /* infinite anchor */
		{ 36, 0x7f7fffff }, /* extreme coordinate */
		{ 40, 0xbf800000 }, /* negative extension */
		{ 44, 0x7fc00000 }, /* NaN */
		{ 132, 0x40400000 }, /* extension over 2.5 */
	};
	uint8_t data[16 + 2 * 60 + 1] = "XRBD";
	size_t size = sizeof(data) - 1;
	float anchors[3][2] = { { 1, 0 }, { 0, 0 }, { -1, 0 } };
	struct GfxPbrReedBeds beds;
	const float *hit;
	char low[704], high[704];

	assert(!gfx_pbr_load_reed_beds(238, &beds));
	assert(!gfx_pbr_find_reed_bed(&beds, anchors));
	snprintf(low, sizeof(low), "%s/maps/238/reeds.bin", base);
	snprintf(high, sizeof(high), "%s/zones/238/reeds.bin", hero);
	wr_u32(data + 4, 1);
	wr_u32(data + 8, 238);
	wr_u32(data + 12, 2);
	wr_u32(data + 16, 0x3f800000);
	wr_u32(data + 32, 0xbf800000);
	memcpy(data + 76, data + 16, 60);
	/* Only the middle anchor differs, by 1/32 of a world unit. */
	wr_u32(data + 24, 0x3d000000);
	wr_u32(data + 132, 0x40200000);
	write_file(low, data, size);
	wr_u32(data + 100, 0x3f000000);
	write_file(high, data, size);
	assert(gfx_pbr_load_reed_beds(238, &beds) && beds.count == 2);
	hit = gfx_pbr_find_reed_bed(&beds, anchors);
	assert(hit && hit[0] == .5f && hit[8] == 2.5f);
	anchors[0][1] = .02f;
	assert(gfx_pbr_find_reed_bed(&beds, anchors) == hit);
	anchors[0][1] = .021f;
	assert(!gfx_pbr_find_reed_bed(&beds, anchors));
	anchors[0][1] = 0;
	anchors[1][0] = .015625f;
	assert(!gfx_pbr_find_reed_bed(&beds, anchors)); /* ambiguous */
	anchors[1][0] = 0;
	anchors[2][0] = -.985f;
	anchors[2][1] = .015f;
	assert(!gfx_pbr_find_reed_bed(&beds, anchors));
	gfx_pbr_reed_beds_free(&beds);
	assert(!beds.count && !beds.beds);

	write_file(high, data, size - 1);
	assert(gfx_pbr_load_reed_beds(238, &beds));
	anchors[2][0] = -1;
	anchors[2][1] = 0;
	hit = gfx_pbr_find_reed_bed(&beds, anchors);
	assert(hit && !hit[0] && hit[8] == 2.5f);
	gfx_pbr_reed_beds_free(&beds);
	assert(!unlink(low));
	assert(!gfx_pbr_load_reed_beds(238, &beds));
	write_file(high, data, size + 1);
	assert(!gfx_pbr_load_reed_beds(238, &beds));
	for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); i++) {
		uint8_t bad[sizeof(data)];

		memcpy(bad, data, size);
		wr_u32(bad + invalid[i].offset, invalid[i].value);
		write_file(high, bad, size);
		assert(!gfx_pbr_load_reed_beds(238, &beds));
		assert(!beds.count && !beds.beds);
	}
	test_reed_card(high);
}

static void test_packs_and_async(void)
{
	char root[] = "/tmp/xi_pbr_test_XXXXXX";
	char p1[512], p2[512], sub[640], fpath[768];
	uint8_t dds[2048];
	size_t sz;
	struct GfxPbrLoadedMat m;
	struct GfxPbrZoneCfg zcfg;
	const struct GfxPbrMatParams *leaf;
	const char *mat_leaf =
		"foliage=1\ncanopy=frond .25 0 .75 .5\nbark=palm 0 .5 1 1\n";
	const char *mat_low = "roughness_scale=0.9\nantitile=0\n";
	const char *mat_hi =
		"roughness_scale=0.35\nantitile=1\nsubsurface=0.6\nsheen=0.4\n"
		"canopy=moss 0 0 .5 .25\nface_normal=0.8\ndoor_bevel_mask=1\n";
	const char *pj1 =
		"{\"name\":\"base\",\"priority\":10,\"zones_dir\":\"maps\"}\n";
	const char *pj2 = "{\"name\":\"hero\",\"version\":1,\"priority\":50}\n";
	char zj[256];

	snprintf(zj, sizeof(zj),
		 "{\"water_y\":8.0,\"hide\":[{\"hash\":\"%s\",%s}]}\n",
		 "0011223344556677", "\"min\":[-1,-2,-3],\"max\":[4,5,6]");
	assert(mkdtemp(root) != NULL);
	snprintf(p1, sizeof(p1), "%s/pack_base", root);
	snprintf(p2, sizeof(p2), "%s/pack_hero", root);
	assert(mkdir(p1, 0755) == 0);
	assert(mkdir(p2, 0755) == 0);

	snprintf(fpath, sizeof(fpath), "%s/pack.json", p1);
	write_file(fpath, pj1, strlen(pj1));
	snprintf(fpath, sizeof(fpath), "%s/pack.json", p2);
	write_file(fpath, pj2, strlen(pj2));

	snprintf(sub, sizeof(sub), "%s/materials", p1);
	assert(mkdir(sub, 0755) == 0);
	snprintf(fpath, sizeof(fpath), "%s/0011223344556677.mat", sub);
	write_file(fpath, mat_low, strlen(mat_low));
	sz = build_dds_dx10(dds, sizeof(dds), 4, 4, 1, 98, 16, 0xaa);
	snprintf(fpath, sizeof(fpath), "%s/0011223344556677_albedo.dds", sub);
	write_file(fpath, dds, sz);
	snprintf(fpath, sizeof(fpath), "%s/0000000000000001_albedo.dds", sub);
	write_file(fpath, dds, sz);
	snprintf(fpath, sizeof(fpath), "%s/0000000000000001.mat", sub);
	write_file(fpath, mat_low, strlen(mat_low));
	sz = build_dds_dx10(dds, sizeof(dds), 4, 4, 1, 83, 16, 0xbb);
	snprintf(fpath, sizeof(fpath), "%s/0011223344556677_normal.dds", sub);
	write_file(fpath, dds, sz);

	/* Higher-priority pack overrides albedo and .mat, inherits normal. */
	snprintf(sub, sizeof(sub), "%s/materials", p2);
	assert(mkdir(sub, 0755) == 0);
	snprintf(fpath, sizeof(fpath), "%s/0011223344556677.mat", sub);
	const char *bad = "canopy=frond 0 0 1 1\ncanopy=sprig 1 0 .5 1\n"
			  "bark=pale 0 0 .5 .5\nbark=rough nan 0 .5 .5\n"
			  "face_normal=.6\nface_normal=nan\n";
	struct GfxPbrMatParams params = { 0 };

	write_file(fpath, bad, strlen(bad));
	gfx_pbr_parse_mat_file(fpath, &params);
	assert(params.face_normal == 0);
	assert(!(params.flags & (PBR_MOSS | PBR_SPRIG | PBR_FROND)));
	assert(!(params.flags & (PBR_BARK | PBR_PALE | PBR_PALM)));
	assert(!(params.flags & PBR_SOURCE_CUTOUT));
	const char *reset = "source_cutout=1\nsource_cutout=0\n";

	write_file(fpath, reset, strlen(reset));
	gfx_pbr_parse_mat_file(fpath, &params);
	assert(!(params.flags & PBR_SOURCE_CUTOUT));
	const char *shade = "painted_shade=1\n";
	uint32_t flags = params.flags;

	write_file(fpath, shade, strlen(shade));
	gfx_pbr_parse_mat_file(fpath, &params);
	assert(params.flags == (flags | PBR_PAINTED_SHADE));
	shade = "painted_shade=0\n";
	write_file(fpath, shade, strlen(shade));
	gfx_pbr_parse_mat_file(fpath, &params);
	assert(params.flags == flags);
	write_file(fpath, mat_hi, strlen(mat_hi));
	snprintf(fpath, sizeof(fpath), "%s/0000000000000001.mat", sub);
	write_file(fpath, mat_leaf, strlen(mat_leaf));
	snprintf(fpath, sizeof(fpath), "%s/0000000000000002.mat", sub);
	write_file(fpath, mat_leaf, strlen(mat_leaf));
	sz = build_dds_dx10(dds, sizeof(dds), 4, 4, 1, 98, 16, 0xcc);
	snprintf(fpath, sizeof(fpath), "%s/0011223344556677_albedo.dds", sub);
	write_file(fpath, dds, sz);

	/* Zone override in hero pack. */
	snprintf(sub, sizeof(sub), "%s/zones", p2);
	assert(mkdir(sub, 0755) == 0);
	snprintf(sub, sizeof(sub), "%s/zones/235", p2);
	assert(mkdir(sub, 0755) == 0);
	snprintf(fpath, sizeof(fpath), "%s/zone.json", sub);
	write_file(fpath, zj, strlen(zj));
	snprintf(sub, sizeof(sub), "%s/zones/102", p2);
	assert(mkdir(sub, 0755) == 0);
	snprintf(fpath, sizeof(fpath), "%s/zone.json", sub);
	snprintf(zj, sizeof(zj),
		 "{\"terrain_y\":-2.5,\"short_grass\":true,\n"
		 "\"marsh_grass\":[\"0011223344556677\"]}");
	write_file(fpath, zj, strlen(zj));

	/* Mount parent container directory; auto-discovers both packs. */
	assert(gfx_pbr_pack_init(root, 0) == 2);
	assert(gfx_pbr_pack_has(0x0011223344556677ull) == 1);
	assert(gfx_pbr_pack_has(0xdeadbeefcafebabeull) == 0);

	/* Leaf settings are ready before the first image request. */
	assert(!gfx_pbr_pack_settings(0x0011223344556677ull));
	assert(!gfx_pbr_pack_settings(0xdeadbeefcafebabeull));
	assert(gfx_pbr_pack_settings(2));
	leaf = gfx_pbr_pack_settings(1);
	assert(leaf && (leaf->flags & PBR_FOLIAGE));
	assert((leaf->flags & PBR_FROND) && (leaf->flags & PBR_KEEP_ALPHA));
	assert(leaf->canopy[0] == .25f && leaf->canopy[2] == .75f);
	assert(!(leaf->flags & PBR_HAS_ALBEDO));
	assert((leaf->flags & PBR_BARK) && (leaf->flags & PBR_PALM));
	assert(leaf->bark[1] == .5f && leaf->bark[3] == 1);
	load_async(1, &m);
	assert(m.params.flags == (leaf->flags | PBR_HAS_ALBEDO));
	assert(m.albedo.data && m.albedo.data[0] == 0xaa);
	assert(m.params.nrm == 1 && m.params.rough == 1);
	assert(m.params.face_normal == 0);
	assert(!(m.params.flags & PBR_DOOR_BEVEL_MASK));
	gfx_pbr_loaded_free(&m);
	load_async(2, &m);
	assert(m.params.flags == leaf->flags && !m.albedo.data);
	gfx_pbr_loaded_free(&m);

	load_async(0x0011223344556677ull, &m);
	assert(m.albedo.fmt == GFX_PBR_FMT_BC7 && m.albedo.data[0] == 0xcc);
	assert(m.normal.fmt == GFX_PBR_FMT_BC5 && m.normal.data[0] == 0xbb);
	assert((m.params.flags & PBR_ANTITILE) != 0);
	assert(m.params.flags & PBR_MOSS);
	assert(m.params.canopy[2] == .5f && m.params.canopy[3] == .25f);
	assert(m.params.rough > 0.34f && m.params.rough < 0.36f);
	assert(m.params.subsurface > 0.59f && m.params.subsurface < 0.61f);
	assert(m.params.sheen > 0.39f && m.params.sheen < 0.41f);
	assert(m.params.face_normal == 0.8f);
	assert(m.params.flags & PBR_DOOR_BEVEL_MASK);
	gfx_pbr_loaded_free(&m);

	/* Zone config loading. */
	assert(gfx_pbr_pack_load_zone(235, &zcfg) == 1);
	assert(zcfg.has_water_y == 1 && zcfg.water_y == 8.0f);
	assert(!zcfg.short_grass);
	assert(zcfg.nhides == 1);
	assert(zcfg.hides[0].hash == 0x0011223344556677ull);
	assert(zcfg.hides[0].mn[0] == -1.0f && zcfg.hides[0].mx[2] == 6.0f);
	gfx_pbr_zone_cfg_free(&zcfg);
	assert(gfx_pbr_pack_load_zone(102, &zcfg) == 1);
	assert(zcfg.has_terrain_y && zcfg.terrain_y == -2.5f);
	assert(zcfg.short_grass);
	assert(!zcfg.has_marsh_y && !zcfg.has_water_y);
	assert(zcfg.ngrass == 1 && zcfg.grass[0] == 0x0011223344556677ull);
	gfx_pbr_zone_cfg_free(&zcfg);
	assert(gfx_pbr_pack_load_zone(999, &zcfg) == 0);
	test_water_match();
	test_water(p1, p2);
	test_reed_beds(p1, p2);

	gfx_pbr_pack_shutdown();
	assert(gfx_pbr_pack_active() == 0);
	assert(!gfx_pbr_pack_settings(1));

	/* Clean up temp dir. */
	snprintf(fpath, sizeof(fpath), "rm -rf '%s'", root);
	assert(system(fpath) == 0);
}

static const uint8_t PNG_1X1[70] = {
	0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
	0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
	0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
	0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x10, 0x32, 0x09, 0xab,
	0x00, 0x00, 0x02, 0x0d, 0x01, 0x15, 0xa9, 0x7e, 0xa5, 0xc6, 0x00, 0x00,
	0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
};

static void test_hash_and_env(void)
{
	static const uint8_t px1[4] = { 0x12, 0x34, 0x56, 0x78 };
	static const uint8_t px2[4] = { 0x12, 0x34, 0x56, 0x79 };
	struct GfxPbrImage img;
	struct GfxPbrEnvCfg env;
	uint64_t h1 = gfx_pbr_hash_tex(4, 4, 21, px1, sizeof(px1));
	uint64_t h2 = gfx_pbr_hash_tex(4, 4, 21, px1, sizeof(px1));
	uint64_t h3 = gfx_pbr_hash_tex(4, 4, 21, px2, sizeof(px2));
	uint64_t h4 = gfx_pbr_hash_tex(8, 4, 21, px1, sizeof(px1));
	uint64_t h5 = gfx_pbr_hash_tex(4, 4, 22, px1, sizeof(px1));

	assert(h1 != 0 && h1 == h2);
	assert(h1 != h3 && h1 != h4 && h1 != h5);

	/* Decode PNG directly from memory. */
	assert(gfx_pbr_load_image_mem(PNG_1X1, sizeof(PNG_1X1), &img) == 1);
	assert(img.fmt == GFX_PBR_FMT_RGBA8 && img.w == 1 && img.h == 1);
	assert(img.data[0] == 0x12 && img.data[1] == 0x34 &&
	       img.data[2] == 0x56 && img.data[3] == 0x78);
	gfx_pbr_image_free(&img);

	/* Zone atomic round-trip. */
	gfx_pbr_pack_set_zone(235u);
	assert(gfx_pbr_pack_get_zone() == 235u);
	gfx_pbr_pack_set_zone(0u);
	assert(gfx_pbr_pack_get_zone() == 0u);

	/* Environment variable defaults and overrides. */
	unsetenv("FFXI_PBR_PACKS");
	unsetenv("FFXI_PBR_DIR");
	unsetenv("FFXI_PBR_DUMP");
	unsetenv("FFXI_PBR_WATER_Y");
	unsetenv("FFXI_PBR_GLOBAL");
	unsetenv("FFXI_PBR_SYNC");
	unsetenv("FFXI_PBR_NO_RT");
	unsetenv("FFXI_PBR_VRAM_MB");
	gfx_pbr_pack_read_env(&env);
	assert(env.packs == NULL && env.dump == NULL);
	assert(env.global_set == 0 && env.has_water_y == 0);
	assert(env.sync == 0 && env.no_rt == 0);
	assert(env.vram_budget == 512u * 1024u * 1024u);

	setenv("FFXI_PBR_DIR", "/tmp/legacy_dir", 1);
	setenv("FFXI_PBR_GLOBAL", "0", 1);
	setenv("FFXI_PBR_WATER_Y", "6.25", 1);
	setenv("FFXI_PBR_SYNC", "1", 1);
	setenv("FFXI_PBR_NO_RT", "1", 1);
	setenv("FFXI_PBR_VRAM_MB", "128", 1);
	gfx_pbr_pack_read_env(&env);
	assert(strcmp(env.packs, "/tmp/legacy_dir") == 0);
	assert(env.global_set == 1 && env.global_val == 0);
	assert(env.has_water_y == 1 && env.water_y == 6.25f);
	assert(env.sync == 1 && env.no_rt == 1);
	assert(env.vram_budget == 128u * 1024u * 1024u);

	/* FFXI_PBR_PACKS takes precedence over legacy FFXI_PBR_DIR. */
	setenv("FFXI_PBR_PACKS", "/tmp/new_packs", 1);
	setenv("FFXI_PBR_VRAM_MB", "0", 1);
	gfx_pbr_pack_read_env(&env);
	assert(strcmp(env.packs, "/tmp/new_packs") == 0);
	assert(env.vram_budget == 0u);
}

static void test_legacy_and_priority(void)
{
	char root[] = "/tmp/xi_pbr_prio_XXXXXX";
	char p_flat[512], p_low[512], p_hi[512], extra[512];
	char sub[640], fpath[768], list[1200];
	uint8_t dds[2048];
	size_t sz;
	struct GfxPbrLoadedMat m;
	const char *pj_low = "{\"name\":\"low\",\"priority\":10}\n";
	const char *pj_hi = "{\"name\":\"hi\",\"priority\":20}\n";

	assert(mkdtemp(root) != NULL);
	snprintf(p_flat, sizeof(p_flat), "%s/flat", root);
	snprintf(p_low, sizeof(p_low), "%s/low", root);
	snprintf(p_hi, sizeof(p_hi), "%s/hi", root);
	snprintf(extra, sizeof(extra), "%s/extra", root);
	assert(mkdir(p_flat, 0755) == 0);
	assert(mkdir(p_low, 0755) == 0);
	assert(mkdir(p_hi, 0755) == 0);
	assert(mkdir(extra, 0755) == 0);

	/* Legacy flat dir (no pack.json): .dds wins over .png in same pack. */
	snprintf(fpath, sizeof(fpath), "%s/1111222233334444_albedo.png",
		 p_flat);
	write_file(fpath, PNG_1X1, sizeof(PNG_1X1));
	sz = build_dds_dx10(dds, sizeof(dds), 4, 4, 1, 98, 16, 0x42);
	snprintf(fpath, sizeof(fpath), "%s/1111222233334444_albedo.dds",
		 p_flat);
	write_file(fpath, dds, sz);

	assert(gfx_pbr_pack_init(p_flat, 1) == 1);
	assert(gfx_pbr_pack_load_sync(0x1111222233334444ull, &m) == 1);
	assert(m.albedo.fmt == GFX_PBR_FMT_BC7 && m.albedo.data[0] == 0x42);
	gfx_pbr_loaded_free(&m);
	gfx_pbr_pack_shutdown();

	/* Cross-pack priority: high-prio .png overrides low-prio .dds. */
	snprintf(fpath, sizeof(fpath), "%s/pack.json", p_low);
	write_file(fpath, pj_low, strlen(pj_low));
	snprintf(fpath, sizeof(fpath), "%s/pack.json", p_hi);
	write_file(fpath, pj_hi, strlen(pj_hi));

	snprintf(sub, sizeof(sub), "%s/materials", p_low);
	assert(mkdir(sub, 0755) == 0);
	snprintf(fpath, sizeof(fpath), "%s/5555666677778888_albedo.dds", sub);
	write_file(fpath, dds, sz);
	snprintf(fpath, sizeof(fpath),
		 "%s/5555666677778888-0000000000000007_albedo.dds", sub);
	write_file(fpath, dds, sz);
	snprintf(fpath, sizeof(fpath), "%s/crate_albedo.dds", sub);
	write_file(fpath, dds, sz);

	snprintf(sub, sizeof(sub), "%s/materials", p_hi);
	assert(mkdir(sub, 0755) == 0);
	snprintf(fpath, sizeof(fpath), "%s/5555666677778888_albedo.png", sub);
	write_file(fpath, PNG_1X1, sizeof(PNG_1X1));

	snprintf(fpath, sizeof(fpath), "%s/crate_albedo.png", extra);
	write_file(fpath, PNG_1X1, sizeof(PNG_1X1));

	snprintf(list, sizeof(list), "%s:%s", p_low, p_hi);
	assert(gfx_pbr_pack_init(list, 1) == 2);
	assert(gfx_pbr_pack_load_sync(0x5555666677778888ull, &m) == 1);
	assert(m.albedo.fmt == GFX_PBR_FMT_RGBA8 && m.albedo.w == 1);
	assert(m.albedo.data[0] == 0x12 && m.albedo.data[3] == 0x78);
	gfx_pbr_loaded_free(&m);

	/* A higher layer can replace even a mesh-specific map. */
	assert(gfx_pbr_pack_match(0x5555666677778888ull, 7) ==
	       gfx_pbr_pack_match(0x5555666677778888ull, 0));

	/* Prop lookup: extra_dir beats packs; pack lookup finds .dds. */
	assert(gfx_pbr_pack_find_prop_tex(extra, "crate", "albedo", fpath,
					  sizeof(fpath)) == 1);
	assert(strstr(fpath, "/extra/crate_albedo.png") != NULL);
	assert(gfx_pbr_pack_find_prop_tex(NULL, "crate", "albedo", fpath,
					  sizeof(fpath)) == 1);
	assert(strstr(fpath, "/low/materials/crate_albedo.dds") != NULL);

	gfx_pbr_pack_shutdown();
	snprintf(fpath, sizeof(fpath), "rm -rf '%s'", root);
	assert(system(fpath) == 0);
}

/* These pairs share a hash bucket with the ordinary texture. */
static void test_mesh_materials(void)
{
	char dir[] = "/tmp/xi_pbr_mesh_XXXXXX";
	char name[256];
	const struct pbr_idx_ent *base, *a, *b;
	struct GfxPbrLoadedMat m;
	const char *low = "roughness_scale=0.5\n";
	const char *high = "roughness_scale=0.8\n";
	const char *pair = "roughness_scale=0.3\n";
	const char *cutout = "source_cutout=1\n";
	uint64_t mesh = 0x9e3779b97f4a7c14ull;
	uint64_t other = 0x3c6ef372fe94f82bull;
	unsigned int seen = 0;

	assert(mkdtemp(dir));
	snprintf(name, sizeof(name), "%s/0000000000000001.mat", dir);
	write_file(name, high, strlen(high));
	snprintf(name, sizeof(name), "%s/0000000000000001_normal.png", dir);
	write_file(name, PNG_1X1, sizeof(PNG_1X1));
	snprintf(name, sizeof(name), "%s/0000000000000001-%016llx.mat", dir,
		 (unsigned long long)mesh);
	write_file(name, pair, strlen(pair));
	snprintf(name, sizeof(name), "%s/0000000000000002-%016llx.mat", dir,
		 (unsigned long long)other);
	write_file(name, low, strlen(low));
	snprintf(name, sizeof(name), "%s/0000000000000003.mat", dir);
	write_file(name, low, strlen(low));
	snprintf(name, sizeof(name),
		 "%s/0000000000000003-0000000000000004_normal.png", dir);
	write_file(name, PNG_1X1, sizeof(PNG_1X1));
	snprintf(name, sizeof(name), "%s/0000000000000005-0000000000000006.mat",
		 dir);
	write_file(name, cutout, strlen(cutout));
	snprintf(name, sizeof(name),
		 "%s/0000000000000005-0000000000000006_albedo.png", dir);
	write_file(name, PNG_1X1, sizeof(PNG_1X1));
	snprintf(name, sizeof(name), "%s/0000000000000001-0000000000000006.mat",
		 dir);
	write_file(name, cutout, strlen(cutout));
	assert(gfx_pbr_pack_init(dir, 0) == 1);
	assert(gfx_pbr_match_load_sync(gfx_pbr_pack_match(5, 6), &m));
	assert(m.params.flags & PBR_SOURCE_CUTOUT);
	assert(m.params.flags & PBR_KEEP_ALPHA);
	assert(m.albedo.data);
	gfx_pbr_loaded_free(&m);
	assert(!gfx_pbr_pack_match(5, 7));
	assert(!gfx_pbr_match_load_sync(gfx_pbr_pack_match(1, 6), &m));
	base = gfx_pbr_pack_match(1, 0);
	a = gfx_pbr_pack_match(1, mesh);
	b = gfx_pbr_pack_match(2, other);
	assert(base && a && b && a != b && a != base);
	assert(gfx_pbr_pack_match(1, other) == base);
	assert(!gfx_pbr_pack_match(2, mesh));
	assert(!gfx_pbr_pack_has(2));
	/* The pair inherits the texture's normal map in the same pack. */
	assert(!gfx_pbr_match_settings(base));
	assert(gfx_pbr_match_settings(a)->rough == 0.3f);
	assert(gfx_pbr_match_settings(b)->rough == 0.5f);
	assert(gfx_pbr_pack_match(3, 4) != gfx_pbr_pack_match(3, 0));
	assert(gfx_pbr_match_settings(gfx_pbr_pack_match(3, 4))->rough == 0.5f);
	assert(gfx_pbr_match_request(a));
	assert(gfx_pbr_match_request(b));
	assert(gfx_pbr_pack_request(1));
	for (int i = 0; i < 2000 && seen != 7; i++) {
		if (!gfx_pbr_pack_poll(&m)) {
			usleep(1000);
			continue;
		}
		assert(m.ok);
		if (m.entry == base) {
			assert(m.hash == 1 && m.params.rough == 0.8f);
			assert(m.normal.data);
			seen |= 1;
		} else if (m.entry == a) {
			assert(m.hash == 1 && m.params.rough == 0.3f);
			assert(m.normal.data);
			seen |= 2;
		} else {
			assert(m.entry == b && m.hash == 2);
			assert(m.params.rough == 0.5f && !m.normal.data);
			seen |= 4;
		}
		gfx_pbr_loaded_free(&m);
	}
	assert(seen == 7);
	gfx_pbr_pack_shutdown();

	assert(gfx_pbr_pack_init(dir, 1) == 1);
	a = gfx_pbr_pack_match(1, mesh);
	assert(gfx_pbr_match_load_sync(a, &m));
	assert(m.entry == a && m.params.rough == 0.3f && m.normal.data);
	gfx_pbr_loaded_free(&m);
	gfx_pbr_pack_shutdown();
	snprintf(name, sizeof(name), "rm -rf '%s'", dir);
	assert(system(name) == 0);
}

int main(void)
{
	test_palm_sand();
	test_palm(0);
	test_palm(120);
	test_dds_parser();
	test_hash_and_env();
	test_packs_and_async();
	test_legacy_and_priority();
	test_mesh_materials();
	printf("pbr_pack_test: PASS\n");
	return 0;
}
