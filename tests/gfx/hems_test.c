/* Exercise the limb and hem curves without Metal or game data. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../runtime/portable/gfx/gfx_hems.h"

#define CHECK(c)                                                               \
	do {                                                                   \
		if (!(c)) {                                                    \
			fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, \
				#c);                                           \
			exit(1);                                               \
		}                                                              \
	} while (0)

#define SPANS 2
#define SIDES 3
#define WOOD (SPANS * SIDES * 2)

static const float box[] = { 0, 0, .5f, .25f };
static const simd_float3 joint[] = { { 0, -6, 0 },
				     { 2.4f, -6.6f, 0 },
				     { 4.8f, -6, 0 } };
static struct canopy_vertex moss[SPANS * 6];
static struct canopy_vertex wood[WOOD * (3 + HEM_VERTICES)];
static simd_float4 offset[WOOD * (3 + HEM_VERTICES)];
static uint16_t faces[WOOD * (3 + HEM_INDICES)];

static struct canopy_vertex corner(simd_float3 p, float u, float v)
{
	return (struct canopy_vertex){
		.pos = { p.x, p.y, p.z },
		.nrm = { 0, 1, 0 },
		.color = { 40, 80, 120, 255 },
		.uv = { u, v },
	};
}

static void quad(struct canopy_vertex *v, const struct canopy_vertex *c)
{
	const int order[] = { 0, 1, 2, 1, 3, 2 };

	for (int i = 0; i < 6; i++)
		v[i] = c[order[i]];
}

static void make_limb(int mirror)
{
	const simd_float3 drop = { 0, 2, 0 };

	for (int i = 0; i < SPANS; i++) {
		struct canopy_vertex c[4];

		for (int j = 0; j < 2; j++) {
			float u = (j ^ (mirror & i)) ? .25f : .002f;

			c[j] = corner(joint[i + j], u, .002f);
			c[2 + j] = corner(joint[i + j] + drop, u, .123f);
		}
		quad(moss + i * 6, c);
		for (int k = 0; k < SIDES; k++) {
			for (int j = 0; j < 4; j++) {
				float a =
					(k + j / 2) % SIDES * 2 * M_PI / SIDES;
				simd_float3 r = { 0, cosf(a), sinf(a) };

				c[j] = corner(joint[i + j % 2] + r * .25f,
					      .75f + .1f * (j % 2),
					      .25f + .05f * (k + j / 2));
			}
			quad(wood + (i * SIDES + k) * 6, c);
		}
	}
	for (int i = 0; i < WOOD * 3; i++)
		faces[i] = i;
}

static void test_curve(const struct hem_set *set)
{
	simd_float3 a, b, slope[2];

	CHECK(set->count == SPANS);
	for (int i = 0; i < SPANS; i++) {
		const struct hem *h = set->hem + i;
		simd_float3 edge = h->pos[1] - h->pos[0];

		CHECK(simd_length(hem_curve(h, 0)) == 0);
		CHECK(simd_length(hem_curve(h, 1)) == 0);
		CHECK(simd_length(hem_curve(h, .5f)) > .03f);
		CHECK(simd_length(hem_curve(h, .5f)) < .2f);
		CHECK(fabsf(simd_dot(hem_curve(h, .3f), edge)) < 1e-5f);
	}
	/* The curve leaves the shared joint the way it came in. */
	a = joint[1] - joint[0];
	b = joint[2] - joint[1];
	slope[0] = a - hem_curve(set->hem, .999f) * 1000;
	slope[1] = b + hem_curve(set->hem + 1, .001f) * 1000;
	CHECK(simd_dot(simd_normalize(slope[0]), simd_normalize(slope[1])) >
	      .9999f);
}

static void test_moss(const struct hem_set *set)
{
	for (int i = 0; i < SPANS * 2; i++) {
		const struct canopy_vertex *v = moss + i * 3;
		const struct hem *h = hem_above(set, v, box);
		struct canopy_vertex p = v[0];
		simd_float4 top, tip;

		CHECK(h == set->hem + i / 2);
		for (int j = 0; j < 3; j++)
			CHECK(simd_length(hem_moss(set, h, v + j)) < 1e-6f);
		p.uv[0] = .126f;
		top = hem_moss(set, h, &p);
		p.uv[1] = .12f;
		tip = hem_moss(set, h, &p);
		CHECK(simd_equal(top, tip) && top.w == 0);
		CHECK(simd_length(top) > .03f);
	}
}

static void test_wood(const struct hem_set *set)
{
	uint32_t nv = WOOD * 3, ni = nv, seams = 0;
	struct canopy_vertex saved[WOOD * 3];

	memcpy(saved, wood, sizeof(saved));
	CHECK(hem_split(set, box, wood, offset, faces, &nv, &ni));
	CHECK(!memcmp(saved, wood, sizeof(saved)));
	CHECK(nv == WOOD * (3 + HEM_VERTICES));
	CHECK(ni == WOOD * (3 + HEM_INDICES));
	for (uint32_t i = 0; i < ni; i++)
		CHECK(faces[i] < nv);
	for (uint32_t i = 0; i < nv; i++) {
		int twin = 0;

		if (i < WOOD * 3) {
			CHECK(simd_length(offset[i]) == 0);
			continue;
		}
		CHECK(wood[i].color[1] == 80 && wood[i].color[3] == 255);
		/* Each new point sits on an edge that two faces share. */
		for (uint32_t j = WOOD * 3; j < nv; j++) {
			if (j == i || memcmp(wood[i].pos, wood[j].pos, 12))
				continue;
			CHECK(simd_equal(offset[i], offset[j]));
			twin++;
		}
		CHECK(twin == 1);
		seams++;
	}
	CHECK(seams == WOOD * HEM_VERTICES);
}

int main(void)
{
	struct hem_set set, empty = { .count = 0 };
	uint32_t nv = WOOD * 3, ni = nv;
	simd_float3 bow;

	/* Mirrored quads meet at a joint with the same U. */
	make_limb(1);
	hem_collect(&set, moss, SPANS * 2, 0, box);
	test_moss(&set);
	make_limb(0);
	hem_collect(&set, moss, SPANS * 2, 0, box);
	test_curve(&set);
	test_moss(&set);
	/* A trunk edge crosses the limb, so it stays straight. */
	CHECK(!hem_bow(&set, (simd_float3){ 0, -8, 0 },
		       (simd_float3){ 0, -4, 0 }, .5f, &bow));
	CHECK(!hem_above(&empty, moss, box));
	CHECK(hem_split(&empty, box, wood, offset, faces, &nv, &ni));
	CHECK(nv == WOOD * 3 && ni == nv);
	test_wood(&set);
	puts("Hem tests passed");
	return 0;
}
