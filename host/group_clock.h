/*
 * The group clock client (docs/running.md). A test server runs
 * one map and its clients on one game clock. The map grants frames. The
 * client runs them at the session's rate and reports the ones it finished.
 *
 * FFXI_GROUP_CLOCK_FD names a connected AF_UNIX SOCK_SEQPACKET socket.
 * frame.c calls these on the game thread at each frame boundary. They
 * touch no game memory, so tests/host/group_clock_test.c drives them over
 * a socket pair. Linux only. Elsewhere the channel never opens.
 */
#pragma once

#include <stdint.h>
#include <string.h>

#include "sim_clock.h"

#if defined(__linux__) && !defined(__ANDROID__)
#define GROUP_CLOCK 1
#endif

#define GROUP_FPS 30
#define GROUP_ACK_FRAMES 3 /* report progress at least this often */
#define GROUP_DEBT_FRAMES 3 /* a late client catches up at most this many */

enum group_state {
	GROUP_OFF, /* no channel */
	GROUP_IDLE, /* waiting for ARM, at the player's own pace */
	GROUP_RUN, /* armed: each frame needs a grant */
	GROUP_DRAINED, /* DONE sent, held until RELEASE */
	GROUP_FAILED, /* held for good, channel closed */
};

struct group_clock {
	enum group_state state;
	int fd;
	uint32_t session, last; /* E, and the last one released */
	unsigned int rate;
	uint64_t earth_ms; /* T, the Unix ms at frame zero */
	uint64_t origin; /* sim_clock frames at frame zero */
	uint64_t grant; /* frames the map allows since frame zero */
	uint64_t acked; /* frames last reported */
	int draining, zoned;
	char note[96]; /* the last change, for the log. The caller clears it. */
};

#if GROUP_CLOCK
/*
 * Takes over fd, a decimal descriptor number. fps must be GROUP_FPS.
 * Returns 0, with the reason in note, when the channel cannot be used.
 */
int group_open(struct group_clock *g, const char *fd, unsigned int fps);
/*
 * At a frame boundary, with s->active current: reads the map's messages,
 * reports finished frames and zone changes, and drops pacing debt past
 * GROUP_DEBT_FRAMES. Call again after each wait at the same boundary.
 */
void group_frame(struct group_clock *g, struct sim_clock *s, uint64_t now);
/* 1 while the next frame must wait for the map. Pacing is separate. */
int group_held(const struct group_clock *g, const struct sim_clock *s);
/* Waits up to ns for the map. 0, at once, when there is no channel. */
int group_sleep_ns(struct group_clock *g, uint64_t ns);
/* The session's Earth time in Unix ms, or 0 outside a session. */
uint64_t group_earth_ms(const struct group_clock *g, const struct sim_clock *s);
#else
static inline int group_open(struct group_clock *g, const char *fd,
			     unsigned int fps)
{
	(void)fd;
	(void)fps;
	memcpy(g->note, "needs Linux", sizeof("needs Linux"));
	return 0;
}

static inline void group_frame(struct group_clock *g, struct sim_clock *s,
			       uint64_t now)
{
	(void)g;
	(void)s;
	(void)now;
}

static inline int group_held(const struct group_clock *g,
			     const struct sim_clock *s)
{
	(void)g;
	(void)s;
	return 0;
}

static inline int group_sleep_ns(struct group_clock *g, uint64_t ns)
{
	(void)g;
	(void)ns;
	return 0;
}

static inline uint64_t group_earth_ms(const struct group_clock *g,
				      const struct sim_clock *s)
{
	(void)g;
	(void)s;
	return 0;
}
#endif
