/* Find the fixed light under Yuhtunga's canopy. */
#pragma once

#include "../gfx.h"

#define UNDERSTORY_ZONE 123

/* sun_dir[3] in the uploaded copy. The shader keeps the zone shadow off it. */
#define UNDERSTORY_LIGHT 2.0f

/*
 * The zone's data marks this light as fixed. The open sky never is. Fog and
 * direction cannot tell them apart in cloud, rain or a long draw distance.
 */
static int understory_light(uint32_t zone, const struct GfxWorldInst *w)
{
	return zone == UNDERSTORY_ZONE && w->sun_dir[3] > 0 && w->fog[3] > 0;
}
