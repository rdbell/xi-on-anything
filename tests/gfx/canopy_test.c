/* Test canopy geometry and light selection without a Metal device. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../runtime/portable/gfx/gfx_canopy.h"

#define CHECK(c)                                                               \
	do {                                                                   \
		if (!(c)) {                                                    \
			fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, \
				#c);                                           \
			exit(1);                                               \
		}                                                              \
	} while (0)

static const struct canopy_vertex sheet[] = {
	{ { 0, 0, 2 }, { 0, 0, 1 }, { 20, 120, 40, 255 }, { 0, 0 } },
	{ { 4, 0, 2 }, { 1, 0, 1 }, { 60, 120, 120, 135 }, { 1, 0 } },
	{ { 0, 2, 2 }, { 0, 1, 1 }, { 20, 40, 80, 175 }, { 0, 1 } },
	{ { 4, 2, 2 }, { 1, 1, 1 }, { 60, 40, 160, 55 }, { 1, 1 } },
};

static const float box[] = { 0, 0, 1, 1 };
static const uint8_t opaque[] = { 255 };
static struct canopy_vertex roots[CANOPY_ROOTS];

static void test_backlight(void)
{
	const uint64_t roof = 0x5705f111f52b647cull;
	const uint64_t fir = 0xc8c89b7359fb867dull;
	uint32_t cut = GFX_WORLD_ATEST;
	struct GfxWorldInst light = {
		.sun_dir = { 0, -1, 0, 1 },
		.sun_col = { 1, 1, 1, 1 },
	};

	CHECK(canopy_backlit(123, roof, cut, &light));
	CHECK(canopy_backlit(104, fir, cut | GFX_WORLD_TWOSIDED, &light));
	CHECK(!canopy_backlit(104, roof, cut, &light));
	CHECK(!canopy_backlit(123, fir, cut, &light));
	CHECK(!canopy_backlit(241, fir, cut, &light));
	CHECK(!canopy_backlit(123, 0, cut, &light));
	CHECK(!canopy_backlit(123, roof, 0, &light));
	CHECK(!canopy_backlit(104, fir, cut | GFX_WORLD_BLEND, &light));
	light.sun_dir[3] = 0;
	CHECK(!canopy_backlit(123, roof, cut, &light));
	light.sun_dir[3] = 1;
	light.sun_dir[1] = .7f;
	CHECK(!canopy_backlit(104, fir, cut, &light));
	light.sun_dir[1] = -1;
	light.sun_col[0] = .415f;
	light.sun_col[1] = .432f;
	light.sun_col[2] = .535f;
	CHECK(!canopy_backlit(123, roof, cut, &light));
}

static void check_vertex(const struct canopy_vertex *p, int root)
{
	float u = p->uv[0], v = p->uv[1];
	float tol = root ? 1.0001f : .5001f;

	CHECK(u >= 0 && u <= 1 && v >= 0 && v <= 1);
	CHECK(fabsf(p->pos[0] - 4 * u) < 1e-5f);
	CHECK(fabsf(p->pos[1] - 2 * v) < 1e-5f);
	CHECK(fabsf(p->pos[2] - 2) < 1e-5f);
	CHECK(fabsf(p->color[0] - (20 + 40 * u)) <= tol);
	CHECK(fabsf(p->color[1] - (120 - 80 * v)) <= tol);
	CHECK(fabsf(p->color[2] - (40 + 80 * u + 40 * v)) <= tol);
	CHECK(fabsf(p->color[3] - (255 - 120 * u - 80 * v)) <= tol);
	if (root) {
		for (int j = 0; j < 3; j++)
			CHECK(p->nrm[j] >= 0 && p->nrm[j] < 1);
	} else {
		CHECK(p->nrm[0] == u && p->nrm[1] == v);
		CHECK(fabsf(p->nrm[2] - 1) < 1e-5f);
	}
}

static void check_faces(const struct canopy_vertex *vertices,
			const uint16_t *index, uint32_t first, uint32_t nv,
			uint32_t ntri)
{
	double sum = 0;

	for (uint32_t i = 0; i < ntri; i++) {
		const float *p[3];
		float area;

		for (int k = 0; k < 3; k++) {
			uint32_t idx = *index++;

			CHECK(idx >= first && idx < first + nv);
			p[k] = vertices[idx - first].pos;
		}
		area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) -
		       (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
		CHECK(fabsf(.5f * area - 4.f / ntri) < 1e-5f);
		sum += .5 * area;
	}
	CHECK(fabs(sum - 4.) < 1e-5);
}

static void test_surface(uint32_t steps, int strip)
{
	const struct canopy_vertex reverse[] = { sheet[2], sheet[1], sheet[3] };
	uint32_t nv = (steps + 1) * (steps + 2) / 2;
	uint32_t ntri = steps * steps;
	uint32_t first = 32768 - 2 * nv;
	struct canopy_vertex *a = malloc(2 * nv * sizeof(*a));
	uint16_t *index = malloc(3 * ntri * sizeof(*index));
	uint32_t edge = 0;

	CHECK(a && index);
	canopy_subdivide(a, index, first, sheet, steps, 0);
	check_faces(a, index, first, nv, ntri);
	canopy_subdivide(a + nv, index, first + nv, strip ? sheet + 1 : reverse,
			 steps, strip);
	check_faces(a + nv, index, first + nv, nv, ntri);
	for (uint32_t i = 0; i < 2 * nv; i++)
		check_vertex(a + i, 0);

	/* The first triangle ends each row on the other's first row. */
	for (uint32_t y = 0; y <= steps; y++) {
		uint32_t other = nv + (strip ? y : steps - y);

		edge += steps - y;
		CHECK(!memcmp(a + edge, a + other, sizeof(*a)));
		edge++;
	}
	free(index);
	free(a);
}

static void test_seeds(void)
{
	const struct canopy_vertex list[] = {
		sheet[0], sheet[0], sheet[1], sheet[0], sheet[1],
		sheet[2], sheet[1], sheet[2], sheet[3],
	};
	struct canopy_vertex saved[80];
	uint32_t n, strands;

	CHECK(canopy_area(list) == 0);
	CHECK(canopy_area(sheet) == 4);
	n = canopy_roots(roots, sheet, 2, 1, box, 0, opaque, 1, 1, NULL);
	CHECK(n == 80);
	for (uint32_t i = 0; i < n; i++)
		check_vertex(roots + i, 1);
	CHECK(memcmp(roots[0].nrm, roots[1].nrm, sizeof(roots[0].nrm)));
	memcpy(saved, roots, sizeof(saved));
	memset(roots, 0, sizeof(saved));
	CHECK(canopy_roots(roots, list, 3, 0, box, 0, opaque, 1, 1, NULL) == n);
	CHECK(!memcmp(saved, roots, sizeof(saved)));
	strands = canopy_roots(roots, sheet, 2, 1, box, 1, opaque, 1, 1, NULL);
	CHECK(strands > 200 && strands < 400);
	CHECK(canopy_roots(roots, sheet, 2, 1, box, 0, opaque, 1, 1, NULL) ==
	      n);
	CHECK(!memcmp(saved, roots, sizeof(saved)));
}

static void test_mask(void)
{
	const uint8_t mask[] = { 255, 0, 255, 95, 96, 255 };
	const float part[] = { 0, 0, .75f, 1 };
	int seen[6] = { 0 };
	uint32_t n;

	CHECK(canopy_inside(sheet, box));
	CHECK(!canopy_inside(sheet, part));
	n = canopy_roots(roots, sheet, 2, 1, part, 1, mask, 3, 2, NULL);
	for (uint32_t i = 0; i < n; i++) {
		float u = roots[i].uv[0], v = roots[i].uv[1];

		CHECK(u >= 0 && u < .75f && v >= 0 && v < 1);
		seen[(int)(v * 2) * 3 + (int)(u * 3)] = 1;
	}
	for (int i = 0; i < 6; i++)
		CHECK(seen[i] == (mask[i] >= 96));
}

static void test_fringe(void)
{
	uint8_t mask[16];
	uint32_t count, edge = 0, inner = 0;

	memset(mask, 255, sizeof(mask));
	mask[12] = 0;
	CHECK(!canopy_fringe(mask, 1, 0, 7, 16));
	CHECK(!canopy_fringe(mask, 1, 0, 8, 12));
	CHECK(canopy_fringe(mask, 1, 0, 8, 16));
	CHECK(canopy_fringe(mask, 1, 0, 11, 16));
	CHECK(!canopy_fringe(mask, 1, 0, 15, 16));
	count = canopy_roots(roots, sheet, 2, 1, box, 1, mask, 1, 16, NULL);
	for (uint32_t i = 0; i < count; i++) {
		float y = roots[i].uv[1] * 16;

		if (y >= 8 && y < 12)
			edge++;
		if (y >= 4 && y < 8)
			inner++;
	}
	CHECK(inner && edge > 4 * inner);
}

static void test_budget(void)
{
	static simd_float4 motion[CANOPY_ROOTS];
	struct canopy_vertex v[9];
	uint16_t index[9];
	simd_float4 offset[9];
	struct canopy_grid grid = { index, offset, motion };
	int kept[3] = { 0 };
	uint32_t count;

	for (int i = 0; i < 9; ++i) {
		index[i] = i;
		v[i] = sheet[i % 3];
		v[i].pos[0] *= 25;
		v[i].pos[1] *= 50;
		v[i].pos[2] = i / 3;
		offset[i] = simd_make_float4(0, 0, 0, i / 3);
	}
	count = canopy_roots(roots, v, 3, 0, box, 0, opaque, 1, 1, &grid);
	CHECK(count == 3 * CANOPY_ROOTS / 4);
	for (uint32_t i = 0; i < count; i++) {
		int group = (int)roundf(roots[i].pos[2]);

		CHECK(group >= 0 && group < 3);
		CHECK(fabsf(motion[i].w - group) < .00001f);
		kept[group]++;
	}
	for (int i = 0; i < 3; i++)
		CHECK(kept[i] == CANOPY_ROOTS / 4);
}

static void test_limits(void)
{
	struct canopy_vertex tri[] = { sheet[0], sheet[1], sheet[2] };
	const uint8_t clear[] = { 0 };

	CHECK(!canopy_roots(roots, tri, 0, 0, box, 0, opaque, 1, 1, NULL));
	CHECK(!canopy_roots(roots, tri, 1, 0, box, 0, clear, 1, 1, NULL));
	tri[2].pos[1] = 3;
	tri[2].pos[2] = 6;
	CHECK(canopy_area(tri) == 10);
	tri[1].pos[0] = 100;
	tri[2].pos[1] = 100;
	CHECK(canopy_roots(roots, tri, 1, 0, box, 0, opaque, 1, 1, NULL) ==
	      CANOPY_ROOTS);
	tri[1].uv[0] = NAN;
	CHECK(!canopy_inside(tri, box));
	CHECK(!canopy_roots(roots, tri, 1, 0, box, 0, opaque, 1, 1, NULL));
}

static void test_attachment(void)
{
	struct canopy_vertex v[15];
	simd_float4 d[15], motion[80];
	uint16_t index[48];
	const struct canopy_grid grid = { index, d, motion };
	uint32_t n;

	canopy_subdivide(v, index, 0, sheet, 4, 0);
	for (int i = 0; i < 15; ++i) {
		float u = v[i].uv[0], w = v[i].uv[1];

		d[i] = simd_make_float4(u, w, u + w, .6f);
		if (w == 0) {
			simd_float4 moss = canopy_offset(v + i, box, 1, 0);

			CHECK(simd_length(moss) < 1.e-6f);
		}
		if (w == 1) {
			simd_float4 tip = canopy_offset(v + i, box, 0, 1);

			CHECK(simd_length(tip) < 1.e-6f);
		}
	}
	n = canopy_roots(roots, v, 16, 0, box, 0, opaque, 1, 1, &grid);
	CHECK(n >= 32 && n <= 48);
	for (uint32_t i = 0; i < n; i++) {
		float u = roots[i].uv[0], w = roots[i].uv[1];
		simd_float4 want = { u, w, u + w, .6f };

		check_vertex(roots + i, 1);
		CHECK(simd_length(motion[i] - want) < 1.e-5f);
	}
}

static void test_frond_taper(void)
{
	struct canopy_vertex v = {
		.nrm = { 0, 0, -1 },
		.color = { 120, 128, 100, 255 },
		.uv = { 59.f / 128, 159.f / 256 },
	};
	simd_float4 root = canopy_taper(&v);

	CHECK(root.x == 0 && root.z == 0 && root.w == 0);
	CHECK(root.y > 0 && root.y < .1f);
	CHECK(v.color[0] == 120 && v.color[1] == 128 && v.color[2] == 100);
	CHECK(v.color[3] == 255);
	for (int side = -1; side <= 1; side += 2) {
		simd_float4 edge;
		struct canopy_vertex margin = v;

		margin.uv[0] = (59 + side * 20) / 128.f;
		edge = canopy_taper(&margin);
		CHECK(!memcmp(v.color, margin.color, sizeof(v.color)));
		CHECK(edge.x * side < 0 && fabsf(edge.x) < .1f);
		CHECK(edge.y == root.y && edge.z == 0 && edge.w == 0);
	}
	v.uv[1] = 1.f / 256;
	CHECK(canopy_taper(&v).w == 1);
}

static void test_bounds(void)
{
	struct canopy_bounds b[2];
	struct canopy_vertex v[CANOPY_GROUP + 1] = { 0 };
	simd_float4 motion[CANOPY_GROUP + 1] = { 0 };
	simd_float4x4 world = matrix_identity_float4x4;
	simd_float4x4 clip = world;
	simd_float3 eye = { 0 };

	v[0].pos[0] = 3;
	motion[1].y = -2;
	v[CANOPY_GROUP].pos[0] = -4;
	canopy_bounds(b, v, motion, CANOPY_GROUP + 1);
	CHECK(b[0].center.x == 1.5f && b[0].extent.x == 1.5f);
	CHECK(b[0].center.y == -1 && b[0].extent.y == 1);
	CHECK(canopy_visible(b, world, clip, eye));
	CHECK(!canopy_visible(b + 1, world, clip, eye));
	world.columns[3].x = 4;
	CHECK(!canopy_visible(b, world, clip, eye));
	CHECK(canopy_visible(b + 1, world, clip, eye));
	world.columns[0].x = -.75f;
	CHECK(canopy_visible(b, world, clip, eye));
	eye.z = -13;
	CHECK(!canopy_visible(b, world, clip, eye));
}

int main(void)
{
	const uint32_t steps[] = { 1, 2, 4, 8, 20 };

	for (uint32_t i = 0; i < sizeof(steps) / sizeof(*steps); i++) {
		test_surface(steps[i], 0);
		test_surface(steps[i], 1);
	}
	test_seeds();
	test_backlight();
	test_attachment();
	test_frond_taper();
	test_bounds();
	test_mask();
	test_fringe();
	test_budget();
	test_limits();
	puts("Canopy tests passed");
	return 0;
}
