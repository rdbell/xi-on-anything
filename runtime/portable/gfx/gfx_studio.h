/* The capture build consumes these resources before the next batch. */
#pragma once

#include "../gfx.h"

int gfx_studio_requested(void);
void gfx_studio_capture(const GfxWorldFrame *frame,
			const GfxShadowFrame *shadow, const GfxGiFrame *gi,
			const float *transforms, uint32_t count,
			const GfxWorldItem *items, uint32_t nitems);
