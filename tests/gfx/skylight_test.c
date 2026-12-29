/* Test the sky dome integration without a Metal device. */
#include <assert.h>
#include <stdio.h>

#include "../../runtime/portable/gfx/gfx_skylight.h"

static struct sky_vertex dome[180];

static void band(int i, uint32_t low, uint32_t high)
{
	for (int j = 0; j < 2; j++) {
		float h = (i + j) / 3.0f;
		struct sky_vertex *v = &dome[60 * i + j];

		v->z = sqrtf(1 - h * h) * 52428;
		v->y = -h * 52428;
		v->color = j ? high : low;
	}
}

int main(void)
{
	struct sky_light s;
	const uint8_t *data = (const uint8_t *)dome;

	for (int i = 0; i < 3; i++)
		band(i, 0x80808080, 0x80808080);
	assert(sky_integrate(&s, data, 60));
	assert(s.top[3] == 1);
	for (int i = 0; i < 3; i++) {
		float gray = powf(128.0f / 255, 2.2f);

		assert(fabsf(s.top[i] - gray) < 1e-5f);
		assert(fabsf(s.side[i] - gray) < 1e-5f);
	}

	band(0, 0xffff0000, 0xffff0000);
	band(1, 0xffff0000, 0xff0000ff);
	band(2, 0xff0000ff, 0xff0000ff);
	assert(sky_integrate(&s, data, 60));
	assert(s.horizon[0] == 1 && s.zenith[2] == 1);
	assert(s.side[0] > s.top[0] && s.side[2] < s.top[2]);
	assert(s.side[1] == 0 && s.top[1] == 0);

	assert(!sky_integrate(&s, NULL, 60));
	assert(!sky_integrate(&s, data, 59));
	dome[121].y = 0;
	assert(!sky_integrate(&s, data, 60));
	dome[121] = dome[120];
	assert(!sky_integrate(&s, data, 60));
	dome[121].z = NAN;
	assert(!sky_integrate(&s, data, 60));
	puts("Sky lighting passed");
	return 0;
}
