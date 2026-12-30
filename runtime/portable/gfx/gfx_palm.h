/* The four animated palms in Valkurm share a twelve-frond crown. */
#pragma once

#include <stdint.h>
#include <string.h>

struct palm_attr {
	float normal[3];
	uint8_t color[4];
	float uv[2];
};

_Static_assert(sizeof(struct palm_attr) == 24, "palm attribute layout");

/* A second pass covers the bottom bark ring with a strip of pale sand. */
static int palm_sand(const void *attr, const void *idx)
{
	static const uint16_t tris[] = {
		0,  1,	2,  1,	3,  2,	4,  5,	6,  5,	7,  6,	6,  7,	8,  7,
		9,  8,	8,  9,	10, 9,	11, 10, 10, 11, 12, 11, 13, 12, 14, 15,
		16, 15, 17, 16, 16, 17, 18, 17, 19, 18, 18, 19, 0,  19, 1,  0,
	};
	static const uint8_t u[] = { 112, 127, 1, 16, 32, 48, 63, 65, 80, 96 };
	struct palm_attr ring[20];
	int start;

	if (!attr || !idx || memcmp(idx, tris, sizeof(tris)))
		return 0;
	memcpy(ring, attr, sizeof(ring));
	start = ring[0].uv[0] == 48.f / 512.f ? 5 : 0;
	for (int i = 0; i < 20; i++) {
		float x = u[(start + i / 2) % 10] / 512.f;
		float y = (i & 1 ? 95.f : 17.f) / 128.f;

		if (ring[i].uv[0] != x || ring[i].uv[1] != y)
			return 0;
	}
	return 1;
}

/* Two of the crowns share a draw with a 120-vertex trunk. */
struct palm_mesh {
	float pos[120 + 2 * 108][3];
	struct palm_attr attr[120 + 2 * 108];
	uint16_t idx[336 + 2 * 288];
};

static int palm_build(struct palm_mesh *m, unsigned int count, const void *pos,
		      const void *attr, const void *idx, float growth)
{
	static const uint8_t order[24] = { 0, 1, 2, 1, 3, 2, 1, 4, 3, 4, 5, 3,
					   6, 7, 1, 7, 4, 1, 8, 6, 0, 6, 1, 0 };
	static const uint8_t u[] = { 63, 1, 63, 1, 63, 63, 1, 63, 63 };
	static const uint8_t v[] = { 64, 64, 127, 127, 64, 127, 1, 1, 1 };
	static const float length[] = { .74f, .70f, .80f, .77f };
	static const float turn[][2] = {
		{ .94552f, .32557f },
		{ .92050f, .39073f },
		{ .96126f, .27564f },
	};
	int base = count == 208 ? 120 : 0;
	int first = count == 208 ? 336 : 0;

	if ((count != 96 && count != 208) || !pos || !attr || !idx)
		return 0;
	memcpy(m->idx, idx, (first + 288) * sizeof(uint16_t));
	for (int i = 0; i < first; i++)
		if (m->idx[i] >= base)
			return 0;
	memcpy(m->pos, pos, (base + 108) * sizeof(m->pos[0]));
	memcpy(m->attr, attr, (base + 108) * sizeof(m->attr[0]));

	for (int i = 0; i < 12; i++) {
		int start = base + 9 * i;
		const float *root = m->pos[start + 6];
		float c = turn[i % 3][0], s = turn[i % 3][1];
		float scale = length[i % 4] * growth;

		/* The short palm also has a 96-triangle trunk draw. */
		for (int j = 0; j < 24; j++) {
			int k = first + 24 * i + j;

			if (m->idx[k] != start + order[j])
				return 0;
			m->idx[k + 288] = m->idx[k] + 108;
		}
		/* Keep each joint on its moving root and bend the tips down. */
		for (int j = 0; j < 9; j++) {
			int k = start + j;
			const struct palm_attr *a = &m->attr[k];
			struct palm_attr *b = &m->attr[k + 108];
			float *p = m->pos[k + 108];
			float x = m->pos[k][0] - root[0];
			float y = m->pos[k][1] - root[1];
			float z = m->pos[k][2] - root[2];
			float t = a->uv[1] - 1.f / 128.f;

			if (a->uv[0] != u[j] / 128.f ||
			    a->uv[1] != v[j] / 128.f)
				return 0;
			p[0] = root[0] + scale * (c * x - s * z);
			p[1] = root[1] + scale * y + growth * .78f * t * t;
			p[2] = root[2] + scale * (s * x + c * z);
			*b = *a;
			x = a->normal[0];
			z = a->normal[2];
			b->normal[0] = c * x - s * z;
			b->normal[2] = s * x + c * z;
			for (int q = 0; q < 3; q++)
				b->color[q] = a->color[q] * 7 / 8;
		}
	}
	return 1;
}
