/*
 * The group clock client (group_clock.h). One ASCII message per packet:
 * a word, then unsigned decimal numbers, single spaces. The map sends
 * ARM, GRANT, DRAIN, RELEASE and FAIL. The client sends READY, ACK, ZONE,
 * BACK and DONE. A is the count of frames finished since ARM.
 *
 * A broken session holds the game for good and closes the channel, so the
 * map sees the loss at once. Before ARM and after RELEASE a broken channel
 * only closes, and the game keeps the player's pace.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* SO_DOMAIN */
#endif

#include "group_clock.h"

#if GROUP_CLOCK
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define NS 1000000000ull
#define MSG_MAX 1024

static void note(struct group_clock *g, const char *fmt, ...)
{
	va_list ap;

	va_start(ap, fmt);
	vsnprintf(g->note, sizeof(g->note), fmt, ap);
	va_end(ap);
}

static int armed(const struct group_clock *g)
{
	return g->state == GROUP_RUN || g->state == GROUP_DRAINED;
}

static void fail(struct group_clock *g, const char *why)
{
	if (armed(g))
		note(g, "session %" PRIu32 " failed, held: %s", g->session,
		     why);
	else
		note(g, "closed: %s", why);
	close(g->fd);
	g->fd = -1;
	g->state = armed(g) ? GROUP_FAILED : GROUP_OFF;
}

static int say(struct group_clock *g, const char *fmt, ...)
{
	char m[MSG_MAX + 1];
	va_list ap;
	ssize_t n;
	int len;

	va_start(ap, fmt);
	len = vsnprintf(m, sizeof(m), fmt, ap);
	va_end(ap);
	do
		n = send(g->fd, m, (size_t)len, MSG_DONTWAIT | MSG_NOSIGNAL);
	while (n < 0 && errno == EINTR);
	if (n == len)
		return 1;
	fail(g, n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) ?
			"the map stopped reading" :
			"lost the map");
	return 0;
}

/*
 * Splits m into its word and up to max numbers, in place. Returns how many
 * numbers, or -1 when it breaks the format.
 */
static int split(char *m, const char **word, uint64_t *num, int max)
{
	char *p = m;
	int n = 0;

	*word = m;
	while (*p >= 'A' && *p <= 'Z')
		p++;
	if (p == m)
		return -1;
	while (*p) {
		uint64_t v = 0;

		if (*p != ' ' || n == max)
			return -1;
		*p++ = 0;
		if (*p < '0' || *p > '9')
			return -1;
		for (; *p >= '0' && *p <= '9'; p++) {
			unsigned int d = (unsigned int)(*p - '0');

			if (v > (UINT64_MAX - d) / 10)
				return -1;
			v = v * 10 + d;
		}
		num[n++] = v;
	}
	return n;
}

/* Returns why the client refuses ARM, or NULL once armed. */
static const char *arm(struct group_clock *g, struct sim_clock *s,
		       const uint64_t *v, uint64_t now)
{
	if (g->state != GROUP_IDLE)
		return "ARM during a session";
	if (v[0] == g->last)
		return "ARM reused a session";
	if (v[1] != 2 && v[1] != 5 && v[1] != 10 && v[1] != 15 && v[1] != 20)
		return "unsupported ARM rate";
	if (!v[2])
		return "ARM time is zero";
	if (!s->active)
		return "ARM outside the world";
	if (s->pending)
		return "ARM during a step";
	g->session = (uint32_t)v[0];
	g->rate = (unsigned int)v[1];
	g->earth_ms = v[2];
	g->origin = s->frames;
	g->grant = g->acked = 0;
	g->draining = g->zoned = 0;
	sim_rate(s, g->rate, now);
	s->owned = 1;
	g->state = GROUP_RUN;
	if (say(g, "READY %" PRIu32, g->session))
		note(g, "session %" PRIu32 " armed at %ux", g->session,
		     g->rate);
	return NULL;
}

static void release(struct group_clock *g, struct sim_clock *s, uint64_t now)
{
	s->owned = 0;
	sim_rate(s, 1, now);
	g->last = g->session;
	g->state = GROUP_IDLE;
	note(g, "session %" PRIu32 " released at frame %" PRIu64, g->session,
	     g->grant);
}

/* Returns why the message breaks the session, or NULL. */
static const char *handle(struct group_clock *g, struct sim_clock *s, char *m,
			  uint64_t now)
{
	const char *w;
	uint64_t v[3];
	int n = split(m, &w, v, 3);

	if (n < 1 || !v[0] || v[0] > UINT32_MAX)
		return "malformed message";
	if (!strcmp(w, "ARM") && n == 3)
		return arm(g, s, v, now);
	if (!armed(g))
		return "message before ARM";
	if (v[0] != g->session)
		return "wrong session";
	if (!strcmp(w, "FAIL") && n == 1)
		return "the map failed it";
	if (!strcmp(w, "GRANT") && n == 2 && g->state == GROUP_RUN &&
	    !g->draining) {
		if (v[1] < g->grant)
			return "GRANT went back";
		g->grant = v[1];
	} else if (!strcmp(w, "DRAIN") && n == 2 && g->state == GROUP_RUN &&
		   !g->draining) {
		if (v[1] != g->grant)
			return "DRAIN is not the last grant";
		g->draining = 1;
	} else if (!strcmp(w, "RELEASE") && n == 1 &&
		   g->state == GROUP_DRAINED) {
		release(g, s, now);
	} else {
		return "unexpected message";
	}
	return NULL;
}

/* Returns why the channel broke, or NULL once it has nothing to read. */
static const char *receive(struct group_clock *g, struct sim_clock *s,
			   uint64_t now)
{
	char m[MSG_MAX + 1];
	const char *why;
	ssize_t n;

	while (g->state >= GROUP_IDLE && g->state <= GROUP_DRAINED) {
		/* MSG_TRUNC gives a long packet's real size. */
		n = recv(g->fd, m, MSG_MAX, MSG_DONTWAIT | MSG_TRUNC);
		if (n < 0 && errno == EINTR)
			continue;
		if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
			return NULL;
		if (n < 0)
			return "lost the map";
		if (!n)
			return "the map closed the channel";
		if (n > MSG_MAX)
			return "message too long";
		m[n] = 0;
		if (strlen(m) != (size_t)n)
			return "malformed message";
		why = handle(g, s, m, now);
		if (why)
			return why;
	}
	return NULL;
}

static int ack(struct group_clock *g, uint64_t a)
{
	if (a == g->acked)
		return 1;
	if (!say(g, "ACK %" PRIu32 " %" PRIu64, g->session, a))
		return 0;
	g->acked = a;
	return 1;
}

/* Returns 0 when a message could not go out. */
static int report_zone(struct group_clock *g, const struct sim_clock *s,
		       uint64_t a)
{
	if (!s->active && !g->zoned) {
		if (!ack(g, a) ||
		    !say(g, "ZONE %" PRIu32 " %" PRIu64, g->session, a))
			return 0;
		g->zoned = 1;
		note(g, "left the world at frame %" PRIu64, a);
	} else if (s->active && g->zoned) {
		if (!say(g, "BACK %" PRIu32 " %" PRIu64, g->session, a))
			return 0;
		g->zoned = 0;
		note(g, "back in the world at frame %" PRIu64, a);
	}
	return 1;
}

static void report(struct group_clock *g, const struct sim_clock *s)
{
	/* At 20x the whole six-frame window lasts only 10 ms. */
	unsigned int interval = g->rate > 10 ? 1 : GROUP_ACK_FRAMES;
	uint64_t a = s->frames - g->origin;

	if (a > g->grant) {
		fail(g, "ran past the grant");
		return;
	}
	if (!report_zone(g, s, a) || !s->active)
		return;
	if ((a >= g->acked + interval || a == g->grant) && !ack(g, a))
		return;
	if (g->draining && a == g->grant &&
	    say(g, "DONE %" PRIu32 " %" PRIu64, g->session, a)) {
		g->state = GROUP_DRAINED;
		note(g, "session %" PRIu32 " drained at frame %" PRIu64,
		     g->session, a);
	}
}

/*
 * Pace from the anchor, but forget lateness past GROUP_DEBT_FRAMES. After
 * a stall or a long hold the next frame keeps the rate, with no burst.
 */
static void forgive(const struct group_clock *g, struct sim_clock *s,
		    uint64_t now)
{
	uint64_t n = s->frames - s->anchor_frame + 1 + GROUP_DEBT_FRAMES;

	if (now >= s->anchor_ns + n * NS / (s->fps * g->rate))
		sim_anchor(s, now);
}

int group_open(struct group_clock *g, const char *fd, unsigned int fps)
{
	int type = 0, domain = 0;
	socklen_t tl = sizeof(type), dl = sizeof(domain);
	char *end;
	long n;

	memset(g, 0, sizeof(*g));
	g->fd = -1;
	errno = 0;
	n = strtol(fd, &end, 10);
	if (*fd < '0' || *fd > '9' || *end || errno || n > INT_MAX) {
		note(g, "FFXI_GROUP_CLOCK_FD is not a descriptor");
		return 0;
	}
	if (getsockopt((int)n, SOL_SOCKET, SO_TYPE, &type, &tl) ||
	    getsockopt((int)n, SOL_SOCKET, SO_DOMAIN, &domain, &dl) ||
	    type != SOCK_SEQPACKET || domain != AF_UNIX) {
		note(g, "descriptor %ld is not a Unix seqpacket socket", n);
		return 0;
	}
	if (fps != GROUP_FPS) {
		note(g, "needs FFXI_TIME_SCALE and FFXI_SIM_FPS=%d", GROUP_FPS);
		close((int)n);
		return 0;
	}
	fcntl((int)n, F_SETFD, FD_CLOEXEC);
	g->fd = (int)n;
	g->state = GROUP_IDLE;
	note(g, "waiting on descriptor %ld", n);
	return 1;
}

void group_frame(struct group_clock *g, struct sim_clock *s, uint64_t now)
{
	const char *why = receive(g, s, now);

	if (why)
		fail(g, why);
	if (g->state != GROUP_RUN)
		return;
	report(g, s);
	if (g->state == GROUP_RUN && s->active)
		forgive(g, s, now);
}

int group_held(const struct group_clock *g, const struct sim_clock *s)
{
	switch (g->state) {
	case GROUP_RUN:
		return s->active && s->frames - g->origin >= g->grant;
	case GROUP_DRAINED:
	case GROUP_FAILED:
		return 1;
	default:
		return 0;
	}
}

int group_sleep_ns(struct group_clock *g, uint64_t ns)
{
	struct pollfd p = { .fd = g->fd, .events = POLLIN };
	struct timespec wait = { .tv_sec = ns / NS, .tv_nsec = ns % NS };

	if (g->state < GROUP_IDLE || g->state > GROUP_DRAINED)
		return 0;
	ppoll(&p, 1, &wait, NULL);
	return 1;
}

uint64_t group_earth_ms(const struct group_clock *g, const struct sim_clock *s)
{
	if (g->state < GROUP_RUN)
		return 0;
	return g->earth_ms + (s->frames - g->origin) * 1000 / s->fps;
}
#endif
