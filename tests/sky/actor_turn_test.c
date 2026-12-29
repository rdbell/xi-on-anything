/*
 * Check actors' lights while the sun and moon trade places, without a client.
 *
 * actor_turn_test.py copies char_state and what it calls out of host/scene.c
 * into ACTOR_STATE_INC. This runs them with host/sky.inc and
 * host/actor_area.inc in a small guest window. A canopy actor and an open one
 * take turns with the game's one set of light slots, as in a real frame.
 */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RT_GUEST_WINDOW 1
#include "runtime.h"
#include "gthread.h"
#include "gfx.h"
#include "gfx/gfx_pbr_pack.h"

#define FFXI_SCENE_ENV 0x10u
#define FFXI_SCENE_CLOCK 0x14u
#define FFXI_SCENE_ACTOR_LIGHTS 0x5000u
#define HAVE_ACTOR_AREA 1

enum {
	MAIN = 0x100, /* the open area, whose sun the sky follows */
	CANOPY = 0x400,
	MAIN_RECORD = 0x600,
	CANOPY_RECORD = 0x610,
	MATERIAL = 0x700,
	VTABLE = 0x1000,
	METHOD = 0x9000,
	ACTORS = 0x6000,
	CROWD = 600,
	LIGHT = 0x68,
	WINDOW = 0x10000
};

static unsigned char window[WINDOW];
unsigned char *rt_guest_base = window;
uint32_t rt_reloc_delta;
int gfx_tracing;
struct gfx_trace gfx_trace;
static uint32_t g_frame_no, zone;
static uint64_t now_ns;
static float g_wf[3];
static GfxCharState *g_cstates;
static uint32_t g_ncstates, g_capcstates;

uint32_t gfx_pbr_pack_get_zone(void)
{
	return zone;
}

int xi_mapped(uint32_t addr, uint32_t bytes)
{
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

uint32_t guest_thiscall(uint32_t fn, uint32_t self, unsigned int nargs,
			const uint32_t *args)
{
	(void)fn, (void)nargs, (void)args;
	return rd32(self + 4);
}

float gfx_fx_get(const char *name)
{
	if (!strcmp(name, "sky_chase"))
		return 2.0f;
	return !strcmp(name, "sky_clock_scale") ? 1.0f : 0.0f;
}

uint64_t gfx_now_ns(void)
{
	return now_ns;
}

void gfx_set_fixed_light(int on)
{
	(void)on;
}

void rt_log(const char *fmt, ...)
{
	(void)fmt;
}

#include "../../host/actor_area.inc"
#include "../../host/sky.inc"
#include ACTOR_STATE_INC

enum order { OPEN_FIRST, CANOPY_FIRST, OPEN_ONLY, CANOPY_ONLY };

static const float overhead[3] = { 0.0f, 1.0f, 0.0f };
static const float slanted[3] = { 0.6f, 0.64f, -0.48f };
static double ticks;
static int failed;
static const char *part = "";

static void check(int ok, const char *what)
{
	if (ok)
		return;
	if (failed++ < 20)
		fprintf(stderr, "FAIL %s at %.3f: %s\n", part,
			ticks / SKY_TICKS_H, what);
}

static void put(uint32_t a, const float *v)
{
	memcpy(window + a, v, 12);
}

/* Place the game's sun, and turn its main light by share toward it. */
static void game(float share)
{
	float a = (float)(ticks / SKY_DAY * 6.283);
	float sun[3] = { -sinf(a), -cosf(a), 0.0f }, v[3], n = 0.0f;

	wr32(FFXI_SCENE_CLOCK, (uint32_t)ticks);
	put(MAIN + SKY_SUN, sun);
	for (int i = 0; i < 3; i++) {
		float to = sun[1] >= 0.0f ? sun[i] : -sun[i];

		v[i] = rdf32(MAIN + SKY_MAIN_DIR + 4 * i);
		v[i] += (to - v[i]) * share;
		n += v[i] * v[i];
	}
	for (int i = 0; i < 3; i++)
		v[i] /= sqrtf(n);
	put(MAIN + SKY_MAIN_DIR, v);
}

static uint32_t actor(int i, uint32_t area)
{
	uint32_t a = ACTORS + i * 0x10;

	wr32(a, VTABLE);
	wr32(a + 4, area);
	return a;
}

static void start(const char *name, double hour, const char *flag)
{
	part = name;
	memset(window, 0, sizeof(window));
	memset(&g_sky, 0, sizeof(g_sky));
	memset(g_actor_areas, 0, sizeof(g_actor_areas));
	setenv("FFXI_CANOPY_LIGHT", flag, 1);
	g_actor_area_on = -1;
	zone = 123;
	wr32(FFXI_SCENE_ENV, MAIN);
	wr32(MAIN + AREA_NEXT, CANOPY);
	wr32(MAIN + AREA_ID, 1);
	wr32(MAIN + AREA_RECORD, MAIN_RECORD);
	wr32(MAIN + SKY_ENV_TIME, 0xffffffffu);
	wr32(CANOPY + AREA_ID, 2);
	wr32(CANOPY + AREA_RECORD, CANOPY_RECORD);
	wr8(CANOPY_RECORD, 1);
	wr32(VTABLE + ACTOR_AREA, METHOD);
	ticks = hour * SKY_TICKS_H;
	now_ns = 1000000000ull;
	game(1.0f);
}

static void step(int fps)
{
	g_frame_no++;
	g_ncstates = 0;
	now_ns += 1000000000ull / fps;
	ticks = fmod(ticks + SKY_RATE / fps, SKY_DAY);
	game(0.1f);
}

static void slot(int k, uint32_t type, const float *dir)
{
	uint32_t l = FFXI_SCENE_ACTOR_LIGHTS + LIGHT * k;
	static const float color[3] = { 0.5f, 0.4f, 0.3f };
	static const float range[3] = { 9.0f, 0.0f, 0.0f };

	wr32(l, type);
	put(l + 4, color);
	put(l + 0x40, dir);
	put(l + 0x34, slanted);
	put(l + 0x4c, range);
	put(l + 0x5c, range);
}

/* Fill the shared slots for this actor, then take its state as a draw does. */
static GfxCharState draw(uint32_t who, int covered)
{
	static const float id[16] = { 1, 0, 0, 0, 0, 1, 0, 0,
				      0, 0, 1, 0, 0, 0, 0, 1 };
	float sky[3];

	for (int i = 0; i < 3; i++)
		sky[i] = rdf32(MAIN + SKY_MAIN_DIR + 4 * i);
	slot(0, 3, covered ? overhead : sky);
	slot(1, 3, slanted);
	slot(2, 1, slanted);
	slot(3, 0, slanted);
	uint32_t at = char_state(who, id, id, 0xff404040u, MATERIAL,
				 0x80808080u, 0, 0, 0, 0);

	return g_cstates[at];
}

/* The light as the game gives it, turned with the sky or not. */
static int lit(const GfxCharState *s, int covered, int turned)
{
	for (int k = 0; k < 2; k++) {
		float v[3];

		for (int i = 0; i < 3; i++)
			v[i] = rdf32(FFXI_SCENE_ACTOR_LIGHTS + LIGHT * k +
				     0x40 + 4 * i);
		float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);

		for (int i = 0; i < 3; i++)
			v[i] = -v[i] / n;
		if (turned)
			sky_turn(v);
		if (memcmp(v, s->light[k].dir, sizeof(v)) ||
		    s->light[k].dir[3] != 1.0f)
			return 0;
	}
	return s->fog[3] == (covered && !turned) &&
	       s->light[2].dir[3] == 2.0f && s->light[3].dir[3] == 0.0f;
}

/* How well the overhead light reaches the top of a head, 0 to 1. */
static float head(const GfxCharState *s)
{
	return fmaxf(0.0f, -s->light[0].dir[1]);
}

struct run {
	float darkest;
	int frames;
	GfxCharState *open, *canopy;
	unsigned char *sky; /* g_sky after each frame, but its frame number */
};

static struct run swap(const char *name, double hour, int fps, const char *flag,
		       enum order order)
{
	int frames = 40 * fps, fixed = atoi(flag);
	struct run r = { 1.0f, frames, calloc(frames, sizeof(GfxCharState)),
			 calloc(frames, sizeof(GfxCharState)),
			 calloc(frames, sizeof(g_sky)) };

	start(name, hour - 0.1, flag);
	uint32_t in = actor(0, 1), under = actor(1, 2);

	for (int f = 0; f < frames; f++) {
		step(fps);
		for (int i = 0; i < 2; i++) {
			int covered = i ^ (order == CANOPY_FIRST);

			if ((order == OPEN_ONLY && covered) ||
			    (order == CANOPY_ONLY && !covered))
				continue;
			GfxCharState s = draw(covered ? under : in, covered);

			check(lit(&s, covered, !(covered && fixed)),
			      covered ? "the canopy actor's light" :
					"the open actor's light");
			if (covered)
				r.canopy[f] = s;
			else
				r.open[f] = s;
			if (covered)
				r.darkest = fminf(r.darkest, head(&s));
		}
		check(g_sky.frame == g_frame_no, "the sky ran this frame");
		uint32_t at = g_sky.frame;

		g_sky.frame = 0;
		memcpy(r.sky + f * sizeof(g_sky), &g_sky, sizeof(g_sky));
		g_sky.frame = at;
	}
	return r;
}

static void drop(struct run *r)
{
	free(r->open);
	free(r->canopy);
	free(r->sky);
}

static int same(const void *a, const void *b, int n, size_t size)
{
	return !memcmp(a, b, n * size);
}

/* Only the light's direction and the mark may differ with the flag. */
static int same_but_light(const struct run *a, const struct run *b)
{
	for (int f = 0; f < a->frames; f++) {
		GfxCharState s = a->canopy[f], t = b->canopy[f];

		for (int k = 0; k < 4; k++)
			memcpy(s.light[k].dir, t.light[k].dir, 12);
		s.fog[3] = t.fog[3];
		if (memcmp(&s, &t, sizeof(s)))
			return 0;
	}
	return 1;
}

static void transition(const char *name, double hour, int fps)
{
	struct run off = swap(name, hour, fps, "0", OPEN_FIRST);
	struct run on = swap(name, hour, fps, "1", OPEN_FIRST);

	printf("%-8s %d fps: least light on the head %.3f, with the flag %.3f\n",
	       name, fps, (double)off.darkest, (double)on.darkest);
	/* Without easing the game's light shows, so nothing turns far. */
	check(sky_ease_on() ? off.darkest < 0.2f : off.darkest > 0.99f,
	      "the flag off keeps the old light");
	check(on.darkest == 1.0f, "the fixed light stays overhead");
	check(same(on.open, off.open, on.frames, sizeof(*on.open)),
	      "the open actor does not depend on the flag");
	check(same_but_light(&on, &off), "colours do not depend on the flag");
	for (int o = CANOPY_FIRST; o <= CANOPY_ONLY; o++) {
		struct run r = swap(name, hour, fps, "1", o);

		check(same(r.sky, off.sky, r.frames, sizeof(g_sky)),
		      "the sky does not depend on who draws");
		if (o != CANOPY_ONLY)
			check(same(r.open, on.open, r.frames, sizeof(*r.open)),
			      "the open actor does not depend on order");
		if (o != OPEN_ONLY)
			check(same(r.canopy, on.canopy, r.frames,
				   sizeof(*r.canopy)),
			      "the canopy actor does not depend on order");
		drop(&r);
	}
	drop(&off);
	drop(&on);
}

/* Stop inside the swap, where a wrong turn shows. Only easing turns far. */
static void turning(const char *name)
{
	start(name, 17.95, "1");
	for (int i = 0; i < 40 * 60; i++) {
		step(60);
		sky_frame();
		if (g_sky.have &&
		    (sky_ease_on() ? g_sky.c < 0.0f : g_sky.s > 0.01f))
			return;
	}
	check(0, "the light never turned");
}

static void test_unmarked(void)
{
	turning("other zone");
	zone = 124;
	GfxCharState s = draw(actor(1, 2), 1);

	check(lit(&s, 1, 1), "another zone keeps the old light");

	turning("unknown");
	s = draw(0, 1);
	check(lit(&s, 1, 1), "no actor");
	s = draw(WINDOW + 0x100, 1);
	check(lit(&s, 1, 1), "an address outside memory");
	s = draw(actor(2, 99), 1);
	check(lit(&s, 1, 1), "an area the zone lacks");
	wr32(CANOPY + AREA_RECORD, 0);
	s = draw(actor(3, 2), 1);
	check(lit(&s, 1, 1), "an area with no record");
}

/* Many actors share the slots and outgrow the state list in one frame. */
static void test_crowd(void)
{
	static GfxCharState seen[CROWD];

	turning("crowd");
	for (int i = 0; i < CROWD; i++) {
		seen[i] = draw(actor(i, 1 + i % 2), i % 2);
		check(lit(&seen[i], i % 2, !(i % 2)), "each keeps its own");
	}
	check(g_ncstates == CROWD &&
		      same(g_cstates, seen, CROWD, sizeof(*seen)),
	      "later actors leave earlier states alone");
}

/* The mark and the light change together, one frame after the area does. */
static void test_walk(void)
{
	GfxCharState s;
	uint32_t a;

	turning("walk");
	a = actor(0, 2);
	s = draw(a, 1);
	check(lit(&s, 1, 0), "under the canopy");
	wr32(a + 4, 1);
	s = draw(a, 1);
	check(lit(&s, 1, 0), "the rest of the actor that frame");
	step(60);
	s = draw(a, 1);
	check(lit(&s, 1, 1), "in the open");
	wr32(a + 4, 2);
	step(60);
	s = draw(a, 1);
	check(lit(&s, 1, 0), "back under the canopy");
}

/* A main area with no sky ends our clock's light, whoever draws. */
static void test_no_sky(void)
{
	turning("no sky");
	wr8(MAIN_RECORD, 1);
	step(60);
	GfxCharState s = draw(actor(1, 2), 1);

	check(lit(&s, 1, 0), "the fixed light");
	check(!g_sky.have && g_sky.frame == g_frame_no, "the sky is reset");
}

int main(void)
{
	for (int fps = 30; fps <= 60; fps += 30) {
		transition("sunrise", 6.0, fps);
		transition("sunset", 18.0, fps);
	}
	test_unmarked();
	test_crowd();
	test_walk();
	test_no_sky();
	free(g_cstates);
	puts(failed ? "FAILED" : "passed");
	return !!failed;
}
