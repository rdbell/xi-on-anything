/* Metal's animated reed cards. Local Y points down. */
#ifndef XI_GFX_REEDS_H
#define XI_GFX_REEDS_H

#include <math.h>
#include <simd/vector_types.h>
#include <stdint.h>
#include <string.h>

struct reed_vertex {
	float p[3], n[3];
	uint32_t color;
	float uv[2], card, weight;
};

struct reed_shape {
	float base[30][2][3];
	unsigned int narrow, count, near;
};

struct reed_batch {
	struct reed_shape shape;
	GfxBuf *vb, *ib;
	float height[30];
	unsigned int indices, contacts;
	uint64_t used;
};

struct reed_mesh {
	struct reed_vertex v[65535];
	uint16_t idx[65535 * 6];
	unsigned int nv, ni, nroots;
	simd_float3 roots[270];
};

struct reed_stem {
	simd_float3 base, rise, bend;
	float height, phase, tint;
};

static const simd_float3 reed_up = { 0, -1, 0 };

static inline simd_float3 reed_dir(float angle)
{
	simd_float3 v = { cosf(angle), 0, sinf(angle) };

	return v;
}

static inline float reed_random(uint32_t *seed)
{
	*seed = *seed * 1664525u + 1013904223u;
	return (float)(*seed >> 8) / 16777216.0f;
}

static inline uint32_t reed_color(simd_float3 rgb)
{
	return 0xff000000u | ((uint32_t)rgb.x << 16) | ((uint32_t)rgb.y << 8) |
	       (uint32_t)rgb.z;
}

static inline void reed_vertex(struct reed_mesh *m, simd_float3 p,
			       simd_float3 n, uint32_t color, float u, float y)
{
	struct reed_vertex *v = &m->v[m->nv++];

	memcpy(v->p, &p, sizeof(v->p));
	memcpy(v->n, &n, sizeof(v->n));
	v->color = color;
	v->uv[0] = u;
	v->uv[1] = y;
}

static inline void reed_triangle(struct reed_mesh *m, int a, int b, int c)
{
	m->idx[m->ni++] = a;
	m->idx[m->ni++] = b;
	m->idx[m->ni++] = c;
}

/* Join a pair of rings or two rows of a folded blade. */
static void reed_strip(struct reed_mesh *m, int width, int closed)
{
	int start = (int)m->nv - 2 * width;

	for (int i = 0; i < width - !closed; ++i) {
		int a = start + i;
		int b = i + 1 == width ? start : a + 1;

		reed_triangle(m, a, b, a + width);
		reed_triangle(m, b, b + width, a + width);
	}
}

static inline simd_float3 reed_point(const struct reed_stem *s, float t)
{
	return s->base + t * (s->rise + t * s->bend);
}

/* Clusters of fine husks break up the outline of a close seed head. */
static void reed_husks(struct reed_mesh *m, const struct reed_stem *s,
		       float length, float radius, simd_float3 head,
		       uint32_t seed)
{
	for (int i = 0; i < 16; i++) {
		float t = 1 - length * (1 - i * .058f);
		float size = .011f + .018f * reed_random(&seed);
		float spread = .92f + .66f * reed_random(&seed);
		simd_float3 out = reed_dir(s->phase + i * 2.4f);
		simd_float3 side = { out.z, 0, -out.x };
		simd_float3 n = out * .8f + reed_up * .6f;
		simd_float3 base = reed_point(s, t) + out * (.68f * radius);
		simd_float3 tip =
			reed_point(s, t + size) + out * (spread * radius);
		simd_float3 c =
			head * s->tint * (.75f + .34f * reed_random(&seed));
		int a = m->nv;

		reed_vertex(m, base - side * (.28f * radius), n,
			    reed_color(c * .76f), 0, .05f * i);
		reed_vertex(m, base + side * (.28f * radius), n, reed_color(c),
			    .4f, .05f * i);
		reed_vertex(m, tip, n, reed_color(c * 1.19f), .2f,
			    .05f * i + .2f);
		reed_triangle(m, a, a + 1, a + 2);
	}
}

static void reed_spike(struct reed_mesh *m, const struct reed_stem *s, int near,
		       uint32_t seed)
{
	const simd_float3 straw = { 119, 109, 79 };
	const simd_float3 bud = { 97, 110, 68 };
	const simd_float3 gold = { 144, 122, 86 };
	simd_float3 head = bud + (gold - bud) * reed_random(&seed);
	int sides = near ? 6 : 4;
	int shaft = near ? 9 : 5;
	int rings = near ? 8 : 4;
	float length = 0.07f + 0.065f * reed_random(&seed);
	float radius = s->height * (0.006f + .0025f * reed_random(&seed));
	simd_float3 axis[6];

	for (int j = 0; j < sides; j++)
		axis[j] = reed_dir(s->phase + 6.283185f * j / sides);
	for (int i = 0; i <= shaft + rings; ++i) {
		float u = (float)(i - shaft) / rings;
		float t = i < shaft ? (1 - length) * i / shaft :
				      1 - length + length * u;
		simd_float3 p = reed_point(s, t);
		float r = radius * (.72f - .40f * t);
		simd_float3 color = straw * (.28f + .72f * sqrtf(t));

		if (i > shaft) {
			r = radius * (.74f + .26f * sinf(3.14159f * u));
			if (i == shaft + rings)
				r = 0;
			color = head * (.68f + .36f * u);
		}
		for (int j = 0; j < sides; j++) {
			float grain = i > shaft ?
					      .81f + .38f * reed_random(&seed) :
					      (.76f + .12f * (j % 3));
			simd_float3 n = axis[j] * .78f + reed_up * .62f;

			reed_vertex(m, p + axis[j] * r * (.7f + .3f * grain), n,
				    reed_color(color * s->tint * grain), j % 2,
				    u);
		}
		if (i)
			reed_strip(m, sides, 1);
	}
	if (near)
		reed_husks(m, s, length, radius, head, seed);
}

static void reed_blade(struct reed_mesh *m, const struct reed_stem *s,
		       float angle, int steps, uint32_t seed)
{
	const simd_float3 green = { 70, 89, 44 };
	const simd_float3 dry = { 130, 120, 73 };
	simd_float3 pigment = green + (dry - green) * reed_random(&seed);
	simd_float3 out = reed_dir(angle);
	float reach = .35f + .48f * reed_random(&seed);
	float arc = s->height * (.08f + .18f * reed_random(&seed));
	float droop = .21f + 1.2f * reed_random(&seed);
	float twist = 2.6f * (reed_random(&seed) - .5f);
	float size = s->height * (.006f + .010f * reed_random(&seed));

	for (int i = 0; i <= steps; i++) {
		float t = (float)i / steps;
		float width = size * (.56f + 1.9f * t) * (1 - t);
		simd_float3 side = reed_dir(angle + 1.570796f + twist * t);
		simd_float3 p = reed_point(s, reach * t);
		simd_float3 color = pigment * s->tint * (.3f + .77f * t);
		simd_float3 n = reed_up * .8f - out * .6f;

		p += arc * t * t * (out - reed_up * droop * t);
		reed_vertex(m, p - side * width, n - side * .3f,
			    reed_color(color * .83f), 0, t - 2);
		reed_vertex(m, p + n * width * .38f, n,
			    reed_color(color * 1.13f), .5f, t - 2);
		reed_vertex(m, p + side * width, n + side * .3f,
			    reed_color(color * .97f), 1, t - 2);
		if (i)
			reed_strip(m, 3, 0);
	}
}

/* Root, tip and height as fractions of the two reed panels. */
struct reed_guide {
	float root, tip, height;
};

static void reed_card(struct reed_mesh *m, const simd_float3 p[4], int narrow,
		      int near, uint32_t seed)
{
	static const struct reed_guide wide[] = {
		{ .05f, .02f, .32f }, { .14f, .14f, .96f },
		{ .25f, .41f, .93f }, { .37f, .15f, .72f },
		{ .48f, .85f, .99f }, { .55f, .93f, .83f },
		{ .62f, .93f, .58f }, { .72f, .80f, .65f },
		{ .87f, .95f, .41f },
	};
	static const struct reed_guide thin[] = {
		{ .18f, .09f, .54f },
		{ .31f, .99f, .81f },
		{ .50f, .25f, .93f },
		{ .67f, .94f, .61f },
	};
	const struct reed_guide *guides = narrow ? thin : wide;
	int count = narrow ? 4 : 9;
	simd_float3 span = p[3] - p[2];
	simd_float3 across = { -span.z, 0, span.x };

	for (int i = 0; i < count; ++i) {
		struct reed_stem s;
		const struct reed_guide *g = &guides[i];
		simd_float3 a = p[2] + span * g->root;
		simd_float3 b = p[0] + (p[1] - p[0]) * g->root;
		float h = g->height * (.93f + .1f * reed_random(&seed));

		s.base = a + across * (.11f * (reed_random(&seed) - .5f));
		s.rise = (b - a) * h;
		s.height = -s.rise.y;
		s.bend = span * (g->tip - g->root) +
			 across * (.24f * (reed_random(&seed) - .5f));
		s.phase = 6.283185f * reed_random(&seed);
		s.tint = .81f + .29f * reed_random(&seed);
		m->roots[m->nroots++] = s.base;
		reed_spike(m, &s, near, seed);
		for (int j = 0; j < 2; j++) {
			reed_random(&seed);
			reed_blade(m, &s, s.phase + j * 2.52f, near ? 8 : 5,
				   seed);
		}
		if (near) {
			s.rise *= .65f;
			s.bend *= .45f;
			reed_blade(m, &s, s.phase + 4.6f, 6, seed ^ 9467);
		}
	}
}

/* Lift the shadow just above the flat marsh floor. */
static void reed_contacts(struct reed_mesh *m)
{
	for (unsigned int i = 0; i < m->nroots; i++) {
		simd_float3 p = m->roots[i];
		int start = m->nv;

		p.y = -.008f;
		reed_vertex(m, p, reed_up, 0x8011100b, 0, 0);
		for (int j = 0; j < 8; j++) {
			simd_float3 edge = p + .14f * reed_dir(j * .785398f);

			reed_vertex(m, edge, reed_up, 0x0011100b, 0, 0);
			reed_triangle(m, start, start + j + 1,
				      start + 1 + (j + 1) % 8);
		}
	}
}

#endif
