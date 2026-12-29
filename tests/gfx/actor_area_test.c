/*
 * Check the actor area lookup in a small guest window, without game data.
 * studio_actor_light_test.py builds and runs it.
 */
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RT_GUEST_WINDOW 1
#include "runtime.h"
#include "gthread.h"
#include "gfx/gfx_pbr_pack.h"

#define FFXI_SCENE_ENV 0x100

enum {
	METHOD = 0x9000,
	VTABLE = 0x1000,
	OPEN = 0x2000, /* the main area */
	CANOPY = 0x2100,
	EMPTY = 0x2200, /* no weather record */
	OPEN_RECORD = 0x3000,
	CANOPY_RECORD = 0x3010,
	ACTORS = 0x4000,
	ACTOR_SIZE = 0x10,
	WINDOW = 0x10000
};

static unsigned char window[WINDOW];
unsigned char *rt_guest_base = window;
uint32_t rt_reloc_delta;
static uint32_t zone = 123;
static int calls, checks, lines;
static char last[256];

uint32_t gfx_pbr_pack_get_zone(void)
{
	return zone;
}

int xi_mapped(uint32_t addr, uint32_t bytes)
{
	checks++;
	return addr && (uint64_t)addr + bytes <= sizeof(window);
}

static void method(Guest *g)
{
	(void)g;
}

GuestFn rt_lookup_any(uint32_t addr)
{
	return addr == METHOD ? method : NULL;
}

/* The game's method takes only the actor and returns its area's id. */
uint32_t guest_thiscall(uint32_t fn, uint32_t self, unsigned int nargs,
			const uint32_t *args)
{
	assert(fn == METHOD && !nargs && !args);
	calls++;
	return rd32(self + 4);
}

void rt_log(const char *fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(last, sizeof(last), fmt, ap);
	va_end(ap);
	lines++;
}

#include "../../host/actor_area.inc"

static uint32_t frame = 1;

static uint32_t actor(int i, uint32_t id)
{
	uint32_t a = ACTORS + i * ACTOR_SIZE;

	wr32(a, VTABLE);
	wr32(a + 4, id);
	return a;
}

static void area(uint32_t at, uint32_t next, uint32_t id, uint32_t record)
{
	wr32(at + AREA_NEXT, next);
	wr32(at + AREA_ID, id);
	wr32(at + AREA_RECORD, record);
}

static void reset(void)
{
	memset(window, 0, sizeof(window));
	memset(g_actor_areas, 0, sizeof(g_actor_areas));
	wr32(FFXI_SCENE_ENV, OPEN);
	wr32(VTABLE + ACTOR_AREA, METHOD);
	area(OPEN, CANOPY, 1, OPEN_RECORD);
	area(CANOPY, EMPTY, 2, CANOPY_RECORD);
	area(EMPTY, 0, 3, 0);
	wr8(OPEN_RECORD, 0xfe);
	wr8(CANOPY_RECORD, 1);
	zone = 123;
	calls = checks = lines = 0;
	frame++;
}

static void set_flags(const char *light, const char *log)
{
	setenv("FFXI_CANOPY_LIGHT", light, 1);
	setenv("FFXI_ACTOR_AREA_LOG", log, 1);
	g_actor_area_on = -1;
}

static void test_inert(void)
{
	uint32_t a;

	reset();
	a = actor(0, 2);
	set_flags("0", "1");
	assert(!actor_fixed(a, frame));
	unsetenv("FFXI_CANOPY_LIGHT");
	g_actor_area_on = -1;
	assert(!actor_fixed(a, frame));
	set_flags("1", "0");
	zone = 124;
	assert(!actor_fixed(a, frame));
	zone = 0;
	assert(!actor_fixed(a, frame));
	zone = 123;
	assert(!actor_fixed(0, frame));
	assert(!calls && !checks && !lines);
	assert(actor_fixed(a, frame) && calls == 1);
}

static void test_areas(void)
{
	reset();
	assert(!actor_fixed(actor(0, 1), frame));
	assert(actor_fixed(actor(1, 2), frame));
	assert(!actor_fixed(actor(2, 3), frame));
	/* No name, or one the zone lacks, means the main area. */
	assert(!actor_fixed(actor(3, 0), frame));
	assert(!actor_fixed(actor(4, 99), frame));
	wr8(OPEN_RECORD, 1);
	assert(actor_fixed(actor(5, 0), frame));
	assert(actor_fixed(actor(6, 99), frame));
}

/* Damaged data leaves the actor unmarked and never calls a stray pointer. */
static void test_damage(void)
{
	uint32_t a;

	reset();
	assert(!actor_fixed(WINDOW + 0x100, frame));
	a = actor(0, 2);
	wr32(a, WINDOW - 4);
	assert(!actor_fixed(a, ++frame));
	wr32(a, VTABLE);
	wr32(VTABLE + ACTOR_AREA, METHOD + 1);
	assert(!actor_fixed(a, ++frame) && !calls);
	wr32(VTABLE + ACTOR_AREA, METHOD);
	wr32(CANOPY + AREA_RECORD, WINDOW);
	assert(!actor_fixed(a, ++frame));
	wr32(CANOPY + AREA_RECORD, CANOPY_RECORD);
	assert(actor_fixed(a, ++frame));
	wr32(FFXI_SCENE_ENV, 0);
	assert(!actor_fixed(a, ++frame));
	wr32(FFXI_SCENE_ENV, WINDOW);
	assert(!actor_fixed(a, ++frame));
	/* A list that ends outside memory, then one that never ends. */
	wr32(FFXI_SCENE_ENV, OPEN);
	wr8(OPEN_RECORD, 1);
	wr32(a + 4, 99);
	wr32(EMPTY + AREA_NEXT, WINDOW);
	assert(!actor_fixed(a, ++frame));
	wr32(EMPTY + AREA_NEXT, OPEN);
	checks = 0;
	assert(!actor_fixed(a, ++frame) && checks < 2 * AREA_LIMIT);
}

/* Every piece of an actor agrees within a frame, even as others draw. */
static void test_once(void)
{
	uint32_t a, b;

	reset();
	a = actor(0, 2);
	b = actor(1, 1);
	for (int i = 0; i < 20; i++) {
		assert(actor_fixed(a, frame));
		assert(!actor_fixed(b, frame));
		wr32(a + 4, 1);
	}
	assert(calls == 2);
	assert(!actor_fixed(a, ++frame) && calls == 3);
	wr32(a + 4, 2);
	assert(actor_fixed(a, ++frame) && calls == 4);
}

/* More actors than places. Each still gets its own answer. */
static void test_crowd(void)
{
	enum { CROWD = 1000 };

	reset();
	for (int pass = 0; pass < 3; pass++) {
		for (int i = 0; i < CROWD; i++)
			assert(actor_fixed(actor(i, 1 + i % 2), frame) ==
			       i % 2);
		if (!pass)
			assert(calls == CROWD);
	}
	/* A normal crowd asks once each. */
	calls = 0;
	frame++;
	for (int pass = 0; pass < 3; pass++)
		for (int i = 0; i < 64; i++)
			assert(actor_fixed(actor(i, 1 + i % 2), frame) ==
			       i % 2);
	assert(calls == 64);
}

/* Actors that want the same place still ask once each. */
static void test_shared_place(void)
{
	uint32_t same[ACTOR_PROBES];
	const struct actor_area *place;
	int n = 0;

	reset();
	place = actor_slot(actor(0, 2), frame);
	for (int i = 0; i < 1000 && n < 3; i++)
		if (actor_slot(actor(i, 2), frame) == place)
			same[n++] = actor(i, 2);
	assert(n == 3);
	for (int pass = 0; pass < 3; pass++)
		for (int i = 0; i < n; i++)
			assert(actor_fixed(same[i], frame));
	assert(calls == n);
}

/* The log has one line for each change, not one for each frame. */
static void test_log(void)
{
	uint32_t a;

	reset();
	set_flags("1", "1");
	a = actor(0, 1);
	for (int i = 0; i < 10; i++)
		actor_fixed(a, ++frame);
	assert(lines == 1 && strstr(last, "fixed 0, first seen"));
	wr32(a + 4, 2);
	for (int i = 0; i < 10; i++)
		actor_fixed(a, ++frame);
	assert(lines == 2 && strstr(last, "area 00000002") &&
	       strstr(last, "fixed 1\n"));
	set_flags("1", "0");
	wr32(a + 4, 1);
	actor_fixed(a, ++frame);
	assert(lines == 2);
}

int main(void)
{
	test_inert();
	test_areas();
	test_damage();
	test_once();
	test_crowd();
	test_shared_place();
	test_log();
	puts("actor area: ok");
	return 0;
}
