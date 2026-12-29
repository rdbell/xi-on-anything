#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

struct sky_light {
	float top[4], side[4], horizon[4], zenith[4];
};

struct sky_vertex {
	float x, y, z;
	uint32_t color;
};

/*
 * The sky dome has ten quads per band. All longitudes have the same
 * colors. Sample the first edge of each band, even behind the camera.
 * Height on the unit sphere measures solid angle per turn.
 */
static int sky_integrate(struct sky_light *out, const uint8_t *data,
			 unsigned int triangles)
{
	struct sky_light s = { 0 };
	float last = 0, weight = 0;
	uint32_t color = 0;

	if (!data || triangles < 60 || triangles > 640 || triangles % 20)
		return 0;
	for (unsigned int i = 0; i < triangles; i += 20) {
		struct sky_vertex edge[2];

		memcpy(edge, data + i * 3 * sizeof(*edge), sizeof(edge));
		for (int j = 0; j < 2; j++) {
			struct sky_vertex v = edge[j];
			float radius = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);

			if (!(fabsf(radius - 52428) < 2))
				return 0;
		}
		float h = fminf(-edge[1].y / 52428, 1);

		if (fabsf(last + edge[0].y / 52428) > 0.001f ||
		    (i && edge[0].color != color) || h <= last)
			return 0;
		float mid = (last + h) * 0.5f;
		float w = sqrtf(1 - mid * mid) * (h - last);

		color = edge[1].color;
		for (int k = 0; k < 3; k++) {
			int shift = 16 - k * 8;
			float c = (color >> shift) & 255;
			float first = (edge[0].color >> shift) & 255;

			if (!i)
				s.horizon[k] = powf(first / 255, 2.2f);
			float a = i ? s.zenith[k] : s.horizon[k];

			s.zenith[k] = powf(c / 255, 2.2f);
			float avg = (a + s.zenith[k]) * 0.5f;

			s.top[k] += avg * (h * h - last * last);
			s.side[k] += avg * w;
		}
		weight += w;
		last = h;
	}
	if (last < 0.999f)
		return 0;
	for (int k = 0; k < 3; k++)
		s.side[k] /= weight;
	s.top[3] = 1;
	*out = s;
	return 1;
}
