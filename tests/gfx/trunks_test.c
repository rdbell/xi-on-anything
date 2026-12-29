/* Exercise the trunk fans without Metal or game data. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../runtime/portable/gfx/gfx_trunks.h"

#define SOURCE (3 * TRUNK_FACES + 3)
#define TOTAL (SOURCE + TRUNK_VERTICES)

static struct canopy_vertex vertices[TOTAL];
static simd_float4 offsets[TOTAL];
static uint16_t indices[SOURCE + TRUNK_INDICES];

static void make_trunk(void)
{
	struct canopy_vertex ring[6][2];

	for (int i = 0; i < 6; i++) {
		float a = i * M_PI / 3;

		for (int j = 0; j < 2; j++) {
			float r = j ? .85f : 1;

			ring[i][j] = (struct canopy_vertex){
				.pos = { r * cosf(a), -j, r * sinf(a) },
				.nrm = { cosf(a), 0, sinf(a) },
				.color = { 80 + 90 * j, 40, 80, 255 },
				.uv = { .5f, .75f - .125f * j },
			};
		}
	}
	for (int i = 0; i < 6; i++) {
		struct canopy_vertex *v = vertices + 6 * i;
		int next = (i + 1) % 6;

		v[0] = ring[i][0];
		v[1] = v[4] = ring[next][0];
		v[2] = v[3] = ring[i][1];
		v[5] = ring[next][1];
		v[1].uv[0] = v[4].uv[0] = v[5].uv[0] = .75f;
	}
	for (int i = 0; i < SOURCE; i++) {
		indices[i] = i;
		if (i >= SOURCE - 3)
			vertices[i].pos[1] = -2;
	}
}

static void check_seams(void)
{
	int seams = 0, pinned = 0;

	for (int i = SOURCE; i < TOTAL; i++) {
		const struct canopy_vertex *v = vertices + i;

		assert(offsets[i].y == 0 && offsets[i].w == 0);
		assert(simd_length(offsets[i]) < .19f);
		if (v->pos[1] == -1) {
			assert(simd_length(offsets[i]) == 0);
			pinned++;
		} else {
			assert(simd_length(offsets[i]) > 0);
		}
		assert(v->color[0] == (int)roundf(80 - 90 * v->pos[1]));
		assert(v->color[3] == 255);
		for (int j = SOURCE; j < i; j++) {
			if (memcmp(v->pos, vertices[j].pos, sizeof(v->pos)))
				continue;
			assert(simd_equal(offsets[i], offsets[j]));
			if (v->uv[0] != vertices[j].uv[0])
				seams++;
		}
	}
	assert(pinned == 18 && seams > 0);
}

int main(void)
{
	struct trunk_band band;
	uint64_t mesh = 0x1924cb34acc7e497ULL;
	uint64_t texture = 0xc8c89b7359fb867dULL;

	assert(trunk_reviewed(texture, mesh));
	assert(!trunk_reviewed(texture, mesh + 1));
	assert(!trunk_reviewed(texture + 1, mesh));
	make_trunk();
	assert(!trunk_fit(&band, vertices, indices, SOURCE - 6));
	assert(!trunk_fit(&band, vertices, indices, SOURCE - 1));
	vertices[0].uv[0] = .25f;
	assert(!trunk_fit(&band, vertices, indices, SOURCE));
	vertices[0].uv[0] = .5f;
	assert(trunk_fit(&band, vertices, indices, SOURCE));
	trunk_expand(&band, vertices, offsets, indices, SOURCE, SOURCE);
	for (int i = SOURCE - 3; i < SOURCE; i++)
		assert(indices[i] == i);
	for (int i = 0; i < SOURCE + TRUNK_INDICES; i += 3) {
		if (i == SOURCE - 3)
			continue;
		for (int j = 0; j < 3; j++) {
			int k = indices[i + j];

			assert(k >= SOURCE && k < TOTAL);
			assert(k != indices[i + (j + 1) % 3]);
		}
	}
	check_seams();
	puts("Trunk checks passed");
	return 0;
}
