/*
 * Test the two queries in a small guest window with no game data.
 * Build as C11 with -ffp-contract=off -Iruntime -Ihost -lm.
 */
#include <assert.h>
#include <stdio.h>

#define RT_GUEST_WINDOW 1
#include "runtime.h"
#include "frame.h"

#define FFXI_ACTOR_FORM_1_4 1
#define FFXI_ACTOR_FORM_54 2
#define FFXI_ACTOR_FORM_3D_51 3
#define FFXI_ACTOR_SCALE 4
#define FFXI_SCENE_RES_MGR 0x100

static unsigned char window[0xc0000];
unsigned char *rt_guest_base = window;
uint32_t rt_reloc_delta;
struct sim_clock frame_sim = { .active = 1, .fps = 30 };
int gfx_profiling;
static int fallbacks;

static void fallback(Guest *g)
{
	(void)g;
	fallbacks++;
}

const GuestFn rt_orig_ground_sweep = fallback;
const GuestFn rt_orig_attachment_offset = fallback;

#include "movement.inc"

int xi_mapped(uint32_t addr, uint32_t bytes)
{
	return addr && (uint64_t)addr + bytes <= sizeof(window);
}

static void expect_fallback(Guest *g, uint32_t addr, uint32_t bad)
{
	static unsigned char untouched[sizeof(window)];
	Guest saved = *g;
	uint32_t value = rd32(addr);
	int before = fallbacks;

	wr32(addr, bad);
	memcpy(untouched, window, sizeof(window));
	ground_sweep(g);
	assert(fallbacks == before + 1);
	assert(!memcmp(&saved, g, sizeof(saved)));
	assert(!memcmp(untouched, window, sizeof(window)));
	wr32(addr, value);
}

static void identity(uint32_t m)
{
	for (int i = 0; i < 4; i++)
		wrf32(m + 20 * i, 1);
}

/* Two copies of one triangle in a cell. The nearer one comes last. */
static void ground(void)
{
	uint32_t w = 0x1000, grid = 0x40000, cell = grid + 16;
	uint32_t mesh = grid + 64, verts = mesh + 16, face = verts + 48;
	uint32_t from = 0x200, to = 0x210, dest = 0x220;
	Guest g = { .ecx = w, .esp = 0x300 };

	wr32(w + 0x60, grid);
	wr32(w + 0x48, 1);
	wr32(w + 0x4c, 1);
	wr32(grid, cell);
	wr32(cell, 2);
	for (int i = 0; i < 2; i++) {
		uint32_t m = 0x41000 + i * 256;

		wr32(cell + 4 + 8 * i, m);
		wr32(cell + 8 + 8 * i, mesh);
		identity(m);
		identity(m + 64);
		wrf32(m + 52, 1 - i);
		wrf32(m + 116, i - 1);
		wrf32(m + 0x90, 1);
		wr32(m + 0xa8, i + 10);
		wrf32(m + 0xb4, 1 - i);
		wrf32(m + 0xb8, 1 - i);
		wr32(m + 0xbc, 1);
	}
	wr32(mesh, verts);
	wr32(mesh + 4, verts + 36);
	wr32(mesh + 8, face);
	wr16(mesh + 12, 1);
	wrf32(verts + 20, 2);
	wrf32(verts + 24, 2);
	wrf32(verts + 40, -1);
	wr16(face + 2, 0x8001);
	wr16(face + 4, 2);
	ground_write(from, (struct ground_vec){ 0.5f, -1, 0.5f });
	ground_write(to, (struct ground_vec){ 0.5f, 2, 0.5f });
	wr32(g.esp + 4, from);
	wr32(g.esp + 8, to);
	wr32(g.esp + 12, dest);
	ground_sweep(&g);
	assert(g.eax == 1 && g.esp == 0x310);
	assert(rdf32(dest) == 0.5f && rdf32(dest + 4) == 0);
	assert(rd32(w + 0x1807c) == 11 && rd32(w + 0x34148) == 2);
	assert(rdf32(w + 0x34140) == 1 && rdf32(w + 0x1a118) == 1);
	assert(!ground_grid(w, to, from, dest));
	assert(!rd32(w + 0x1807c) && rdf32(dest) == 0.5f);
	assert(!ground_grid(w, from, from, dest));
	wrf32(to + 4, 0);
	assert(!ground_grid(w, from, to, dest));
	wrf32(from + 4, 0);
	wrf32(to + 4, 1);
	assert(ground_grid(w, from, to, dest) == 1);

	/* The first triangle hits before the second entry fails. */
	g.esp = 0x300;
	wrf32(from + 4, -1);
	wrf32(to + 4, 2);
	wr32(w + 0x1807c, 42);
	expect_fallback(&g, cell + 12, 0);
	expect_fallback(&g, cell + 16, 0);
	expect_fallback(&g, cell + 12, sizeof(window) - 4);
	expect_fallback(&g, cell + 20, 0x48000);
	expect_fallback(&g, grid, 0);
	expect_fallback(&g, w + 0x60, 0);
	expect_fallback(&g, w + 0x48, INT32_MAX);
	expect_fallback(&g, mesh + 4, 0);
	expect_fallback(&g, mesh + 8, UINT32_MAX - 3);
	expect_fallback(&g, mesh, UINT32_MAX - 8);
	wr32(w + 0x48, 2);
	wr32(grid + 4, cell + 32);
	expect_fallback(&g, cell + 36, 0x48000);
	wr32(w + 0x48, 1);
	wr32(cell, 0x2002);
	assert(!ground_grid(w, from, to, dest));
	assert(ground_index(-0.5f) == 0 && ground_index(-4) == -1);
	assert(ground_index(NAN) == -1 && ground_index(INFINITY) == -1);
}

static void attachment(void)
{
	uint32_t actor = 0x42000, vt = 0x43000, entity = 0x44000;
	uint32_t model = 0x45000, pool = 0x50000, body = 0xa0000;
	uint32_t matrix = 0xa2000, dest = 0x220, record = body + 0x38;
	Guest g = { .ecx = actor, .esp = 0x300 };

	wr32(actor, vt);
	wr32(vt + 0x34c, FFXI_ACTOR_FORM_1_4);
	wr32(vt + 0x358, FFXI_ACTOR_FORM_54);
	wr32(vt + 0x36c, FFXI_ACTOR_FORM_3D_51);
	wr32(vt + 0x110, FFXI_ACTOR_SCALE);
	wr32(actor + 0x70, entity);
	wr32(entity + 0x170, 5);
	wrf32(entity + 0x204, 2);
	wrf32(actor + 0x678, 3);
	wr8(actor + 0x6a4, 0x10);
	wr32(actor + 0x6b8, model);
	wr32(FFXI_SCENE_RES_MGR, pool);
	wr32(pool + 8, body);
	wr32(body + 40, pool + 8);
	wr32(model + 12, pool + 8);
	wr32(model + 20, matrix);
	identity(matrix);
	wrf32(matrix + 48, 5);
	wrf32(record + 14, 0.25f);
	wrf32(record + 22, 0.75f);
	wr32(g.esp + 4, 0);
	wr32(g.esp + 8, dest);
	attachment_offset(&g);
	assert(g.eax == 1 && g.esp == 0x30c);
	assert(rdf32(dest) == 2.25f && rdf32(dest + 4) == -2.6f);
	assert(rdf32(dest + 8) == 0.75f && rdf32(dest + 12) == 1);
	assert(rdf32(0x308) == -1.3f && !fallbacks);
	g.esp = 0x300;
	wr32(g.esp + 8, dest);
	wr32(body + 28, 1);
	attachment_offset(&g);
	assert(fallbacks == 1 && g.esp == 0x300 && rt_arg(&g, 1) == dest);
	wr32(body + 28, 0);
	wr32(g.esp + 4, 2);
	attachment_offset(&g);
	assert(fallbacks == 2);
	wr32(g.esp + 4, 0);
	wr32(model + 20, UINT32_MAX - 12);
	attachment_offset(&g);
	assert(fallbacks == 3 && rt_arg(&g, 1) == dest);
	wr32(body + 40, sizeof(window));
	attachment_offset(&g);
	assert(fallbacks == 4 && rt_arg(&g, 1) == dest);
}

int main(void)
{
	ground();
	fallbacks = 0;
	attachment();
	puts("movement_test: ok");
	return 0;
}
