/* Check the camera and shadow bounds without a Metal device. */
#include <assert.h>

#include "../../runtime/portable/gfx/gfx_valkurm_cull.h"

static const float identity[16] = {
	[0] = 1,
	[5] = 1,
	[10] = 1,
	[15] = 1,
};

static const simd_float3 eye = { 0 };

static void patches(void)
{
	enum { N = VALKURM_MIN_TRIS + 1 };
	float verts[N][3][9] = { 0 };
	struct valkurm_bounds *b;

	verts[0][1][0] = -20;
	verts[N - 2][2][1] = 10;
	verts[N - 1][0][0] = 80;
	verts[N - 1][1][0] = 81;
	verts[N - 1][2][0] = 82;
	b = valkurm_bounds((const uint8_t *)verts, N);
	assert(b && b[0].end == N - 1 && b[1].end == N);
	assert(b[0].center.x - b[0].extent.x < -20);
	assert(b[0].center.y + b[0].extent.y > 10);
	assert(b[1].center.x == 81 && b[1].extent.x > 1);
	free(b);
}

static void screen_edges(void)
{
	const float pixel[2] = { .01f, .01f };
	simd_float4x4 shadow = valkurm_planes(identity, NULL);
	simd_float4x4 camera = valkurm_planes(identity, pixel);
	struct valkurm_bounds b = { .center = { -1.005f, 1.005f, -100 } };

	assert(!valkurm_visible(&b, shadow, 0, eye));
	assert(valkurm_visible(&b, camera, 0, eye));
	b.extent.x = b.extent.y = .01f;
	assert(valkurm_visible(&b, shadow, 0, eye));
	b.center.z = 1000;
	assert(valkurm_visible(&b, shadow, 0, eye));
}

static void distance(void)
{
	simd_float4x4 planes = valkurm_planes(identity, NULL);
	struct valkurm_bounds b = { .center = { 0, 0, 100 } };

	assert(!valkurm_visible(&b, planes, WORLD_FITTINGS, eye));
	assert(valkurm_visible(&b, planes, WORLD_LEDGE, eye));
	b.extent.z = 20;
	assert(valkurm_visible(&b, planes, WORLD_FITTINGS, eye));
	b.center.z = 140;
	assert(!valkurm_visible(&b, planes, WORLD_LEDGE, eye));
	assert(!valkurm_visible(&b, planes, WORLD_ROSETTES, eye));
	assert(valkurm_visible(&b, planes, 0, eye));
	b = (struct valkurm_bounds){ .center = { 0, -23.5f, 100 } };
	assert(!valkurm_visible(&b, planes, 0, eye));
	assert(valkurm_visible(&b, planes, WORLD_ROSETTES, eye));
}

int main(void)
{
	patches();
	screen_edges();
	distance();
	return 0;
}
