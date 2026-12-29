/*
 * Whether the light on an actor comes from an area with no sky.
 *
 * The game lights an actor by the area it names. That area's weather record
 * says whether its light is fixed. scene.c puts the answer in the character's
 * state, so the back end does not take a fixed overhead light for the sun.
 *
 * Only for Yuhtunga's canopy, with FFXI_CANOPY_LIGHT=1. Otherwise nothing here
 * reads the game's memory. FFXI_ACTOR_AREA_LOG=1 logs each actor's area when
 * its area or mark changes.
 *
 * The offsets are the 2025-11-12 build's.
 */
#include "svc/xi.h"

enum {
	ACTOR_AREA_ZONE = 123,
	ACTOR_AREA = 0x188, /* the actor's method for its area's id */
	AREA_NEXT = 0x04,
	AREA_ID = 0x08,
	AREA_RECORD = 0x18,
	AREA_LIMIT = 256, /* a longer list is damaged */
	ACTOR_SLOTS = 256,
	ACTOR_PROBES = 8,
	ACTOR_LOG_LINES = 2000
};

struct actor_area {
	uint32_t actor, frame, id;
	int fixed;
};

static struct actor_area g_actor_areas[ACTOR_SLOTS];
static int g_actor_area_on = -1, g_actor_area_log;

/* The area by that id, else the main one, as the game's 101870f0 does. */
static uint32_t area_find(uint32_t head, uint32_t id)
{
	uint32_t area = head;

	if (!id)
		return head;
	for (int i = 0; i < AREA_LIMIT; i++) {
		if (!area)
			return head;
		if (!xi_mapped(area, AREA_RECORD + 4))
			return 0;
		if (rd32(area + AREA_ID) == id)
			return area;
		area = rd32(area + AREA_NEXT);
	}
	return 0;
}

static int area_fixed(uint32_t area)
{
	uint32_t record;

	if (!area || !xi_mapped(area, AREA_RECORD + 4))
		return 0;
	record = rd32(area + AREA_RECORD);
	return record && xi_mapped(record, 1) && (rd8(record) & 1);
}

/* Returns 0 when the pointer is not an actor whose method we can call. */
static int actor_area_id(uint32_t actor, uint32_t *id)
{
	uint32_t vtable, method;

	if (!xi_mapped(actor, 4))
		return 0;
	vtable = rd32(actor);
	if (!xi_mapped(vtable, ACTOR_AREA + 4))
		return 0;
	method = rd32(vtable + ACTOR_AREA);
	if (!rt_lookup_any(method))
		return 0;
	*id = guest_thiscall(method, actor, 0, NULL);
	return 1;
}

/*
 * The actor's slot, or a free or older one to reuse. NULL when this frame's
 * other actors hold every place it could go.
 */
static struct actor_area *actor_slot(uint32_t actor, uint32_t frame)
{
	uint32_t at = (actor >> 4) * 0x9e3779b1u >> 24;
	struct actor_area *spare = NULL;

	for (int i = 0; i < ACTOR_PROBES; i++) {
		struct actor_area *s = &g_actor_areas[(at + i) % ACTOR_SLOTS];

		if (s->actor == actor)
			return s;
		if (!spare && (!s->actor || s->frame != frame))
			spare = s;
	}
	return spare;
}

static void actor_area_note(const struct actor_area *old,
			    const struct actor_area *now)
{
	static int lines;
	char name[5] = { 0 };

	if (old && old->actor == now->actor && old->id == now->id &&
	    old->fixed == now->fixed)
		return;
	if (lines++ >= ACTOR_LOG_LINES)
		return;
	for (int i = 0; i < 4; i++) {
		uint8_t c = now->id >> (8 * i);

		name[i] = c >= 0x20 && c < 0x7f ? c : '.';
	}
	rt_log("[recomp] actor area: frame %u, actor %08x, area %08x %s, fixed %d%s\n",
	       now->frame, now->actor, now->id, name, now->fixed,
	       old && old->actor == now->actor ? "" : ", first seen");
}

/* 1 when the actor's light is fixed. Asks the game once per actor and frame. */
static int actor_fixed(uint32_t actor, uint32_t frame)
{
	struct actor_area now = { .actor = actor, .frame = frame }, *slot;
	uint32_t head;

	if (g_actor_area_on < 0) {
		const char *on = getenv("FFXI_CANOPY_LIGHT");
		const char *log = getenv("FFXI_ACTOR_AREA_LOG");

		g_actor_area_on = on && atoi(on);
		g_actor_area_log = log && atoi(log);
	}
	if (!g_actor_area_on || !actor ||
	    gfx_pbr_pack_get_zone() != ACTOR_AREA_ZONE)
		return 0;
	slot = actor_slot(actor, frame);
	if (slot && slot->actor == actor && slot->frame == frame)
		return slot->fixed;
	head = rd32(FFXI_SCENE_ENV);
	if (head && actor_area_id(actor, &now.id))
		now.fixed = area_fixed(area_find(head, now.id));
	if (g_actor_area_log)
		actor_area_note(slot, &now);
	if (slot)
		*slot = now;
	return now.fixed;
}
