/*
 * host/group_clock.c over a socket pair, with no game. The test plays the
 * map on one end. A struct sim_clock stands in for the game's frames: each
 * boundary calls group_frame, and a frame runs only when group_held says
 * it may.
 *
 * Build it with host/group_clock.c, -std=c11 -D_GNU_SOURCE -I host -lm.
 * It needs Linux.
 */
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "group_clock.h"

#define T 1700000000000ull
#define MS 1000000ull

static int failed;

static void check(int ok, const char *what)
{
	if (!ok) {
		printf("FAIL %s\n", what);
		failed = 1;
	}
}

static void map_say(int fd, const char *m)
{
	check(send(fd, m, strlen(m), 0) == (ssize_t)strlen(m), m);
}

/* The next message from the client must be want, already sent. */
static void map_hears(int fd, const char *want)
{
	char m[1100];
	ssize_t n = recv(fd, m, sizeof(m) - 1, MSG_DONTWAIT);

	m[n > 0 ? n : 0] = 0;
	if (n <= 0 || strcmp(m, want)) {
		printf("FAIL heard \"%s\", want \"%s\"\n", m, want);
		failed = 1;
	}
}

static void map_hears_nothing(int fd, const char *what)
{
	char m[1100];
	ssize_t n = recv(fd, m, sizeof(m) - 1, MSG_DONTWAIT);

	m[n > 0 ? n : 0] = 0;
	if (n >= 0) {
		printf("FAIL %s: heard \"%s\"\n", what, m);
		failed = 1;
	}
}

static void map_sees_close(int fd, const char *what)
{
	char m[16];

	check(recv(fd, m, sizeof(m), MSG_DONTWAIT) == 0, what);
}

struct rig {
	struct group_clock g;
	struct sim_clock s;
	int map;
	uint64_t now;
};

static void rig_open(struct rig *r)
{
	int sv[2];
	char fd[16];

	memset(r, 0, sizeof(*r));
	socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv);
	r->map = sv[0];
	r->s.fps = GROUP_FPS;
	r->s.active = 1;
	r->now = 1000 * MS;
	sim_rate(&r->s, 1, r->now);
	/* some frames at 1x before the owner arms the group */
	for (int i = 0; i < 7; i++)
		sim_advance(&r->s);
	snprintf(fd, sizeof(fd), "%d", sv[1]);
	check(group_open(&r->g, fd, GROUP_FPS), "open");
	check(r->g.state == GROUP_IDLE, "open: idle");
}

static void rig_close(struct rig *r)
{
	if (r->g.state != GROUP_OFF && r->g.state != GROUP_FAILED)
		close(r->g.fd);
	close(r->map);
}

static uint64_t frames(const struct rig *r)
{
	return r->s.frames - r->g.origin;
}

/* A frame boundary: frame.c's sim_present without the waits. */
static void boundary(struct rig *r)
{
	group_frame(&r->g, &r->s, r->now);
	r->g.note[0] = 0;
}

/* Runs frames until the map's grant holds the client. */
static void run_to_hold(struct rig *r)
{
	boundary(r);
	for (int i = 0; i < 10000 && !group_held(&r->g, &r->s); i++) {
		sim_advance(&r->s);
		boundary(r);
	}
}

static void arm_group(struct rig *r, const char *m, const char *ready)
{
	map_say(r->map, m);
	boundary(r);
	map_hears(r->map, ready);
	check(r->g.state == GROUP_RUN, "arm: running");
	check(r->s.owned, "arm: owned");
	check(group_held(&r->g, &r->s), "arm: held at frame zero");
	check(r->g.origin == r->s.frames, "arm: origin");
}

static void bad_open(void)
{
	struct group_clock g;
	int sv[2], p[2];
	char fd[16], m[4];

	check(!group_open(&g, "", GROUP_FPS), "open: empty");
	check(!group_open(&g, "x", GROUP_FPS), "open: word");
	check(!group_open(&g, "-1", GROUP_FPS), "open: negative");
	check(!group_open(&g, "+3", GROUP_FPS), "open: sign");
	check(!group_open(&g, "99999999999", GROUP_FPS), "open: huge");
	check(g.state == GROUP_OFF && g.note[0], "open: off with a note");
	pipe(p);
	snprintf(fd, sizeof(fd), "%d", p[0]);
	check(!group_open(&g, fd, GROUP_FPS), "open: pipe");
	close(p[0]);
	close(p[1]);
	socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
	snprintf(fd, sizeof(fd), "%d", sv[1]);
	check(!group_open(&g, fd, GROUP_FPS), "open: stream");
	close(sv[0]);
	close(sv[1]);
	socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv);
	snprintf(fd, sizeof(fd), "%d", sv[1]);
	check(!group_open(&g, fd, 60), "open: 60 fps");
	check(recv(sv[0], m, sizeof(m), MSG_DONTWAIT) == 0,
	      "open: 60 fps closes the channel");
	close(sv[0]);
}

static void one_session(void)
{
	struct rig r;

	rig_open(&r);
	boundary(&r);
	check(!group_held(&r.g, &r.s), "idle: not held");
	check(!group_earth_ms(&r.g, &r.s), "idle: no calendar");
	arm_group(&r, "ARM 7 10 1700000000000", "READY 7");
	check(r.s.rate == 10, "arm: rate");
	check(group_earth_ms(&r.g, &r.s) == T, "arm: calendar at T");
	boundary(&r);
	map_hears_nothing(r.map, "no ACK at frame zero");

	map_say(r.map, "GRANT 7 5");
	boundary(&r);
	map_hears_nothing(r.map, "no ACK on receipt");
	run_to_hold(&r);
	check(frames(&r) == 5, "grant 5: ran 5");
	map_hears(r.map, "ACK 7 3");
	map_hears(r.map, "ACK 7 5");
	map_hears_nothing(r.map, "grant 5: no more");
	check(group_earth_ms(&r.g, &r.s) == T + 166, "calendar at frame 5");

	/* A grant replaces the ceiling. It never adds. */
	map_say(r.map, "GRANT 7 9");
	map_say(r.map, "GRANT 7 12");
	run_to_hold(&r);
	check(frames(&r) == 12, "grants replace");
	map_hears(r.map, "ACK 7 8");
	map_hears(r.map, "ACK 7 11");
	map_hears(r.map, "ACK 7 12");
	map_hears_nothing(r.map, "grant 12: no more");

	map_say(r.map, "GRANT 7 20");
	boundary(&r);
	sim_advance(&r.s);
	sim_advance(&r.s);
	r.s.active = 0;
	boundary(&r);
	map_hears(r.map, "ACK 7 14");
	map_hears(r.map, "ZONE 7 14");
	check(!group_held(&r.g, &r.s), "zoning: loading runs");
	boundary(&r);
	map_hears_nothing(r.map, "zoning: once");
	r.s.active = 1;
	boundary(&r);
	map_hears(r.map, "BACK 7 14");
	check(group_earth_ms(&r.g, &r.s) == T + 466, "back: calendar");

	map_say(r.map, "DRAIN 7 20");
	run_to_hold(&r);
	check(frames(&r) == 20, "drain: ran to 20");
	map_hears(r.map, "ACK 7 17");
	map_hears(r.map, "ACK 7 20");
	map_hears(r.map, "DONE 7 20");
	check(r.g.state == GROUP_DRAINED, "drain: drained");
	boundary(&r);
	check(group_held(&r.g, &r.s), "drained: held");
	map_hears_nothing(r.map, "drained: quiet");

	map_say(r.map, "RELEASE 7");
	boundary(&r);
	check(r.g.state == GROUP_IDLE, "release: idle");
	check(!r.s.owned && r.s.rate == 1, "release: 1x");
	check(!group_held(&r.g, &r.s), "release: runs");
	check(!group_earth_ms(&r.g, &r.s), "release: player's calendar");

	/* The next session starts at its own frame zero. */
	sim_advance(&r.s);
	boundary(&r);
	arm_group(&r, "ARM 8 5 1700000001000", "READY 8");
	check(r.s.rate == 5, "re-arm: rate");
	map_say(r.map, "GRANT 8 3");
	run_to_hold(&r);
	map_hears(r.map, "ACK 8 3");
	map_say(r.map, "DRAIN 8 3");
	boundary(&r);
	map_hears(r.map, "DONE 8 3");
	map_say(r.map, "RELEASE 8");
	boundary(&r);
	check(r.g.state == GROUP_IDLE, "re-arm: released");

	map_say(r.map, "ARM 8 5 1700000002000");
	boundary(&r);
	check(r.g.state == GROUP_OFF, "re-arm: reused session refused");
	check(!r.s.owned && !group_held(&r.g, &r.s), "refused: keeps 1x");
	map_sees_close(r.map, "refused: channel closed");
	rig_close(&r);
}

/* One armed session, one message from the map that must fail it. */
static void breaks(const char *setup, const char *m, const char *what)
{
	struct rig r;
	char junk[64];

	rig_open(&r);
	arm_group(&r, "ARM 1 2 1700000000000", "READY 1");
	if (setup) {
		map_say(r.map, setup);
		run_to_hold(&r);
		while (recv(r.map, junk, sizeof(junk), MSG_DONTWAIT) > 0)
			;
	}
	if (m)
		send(r.map, m, strlen(m), 0);
	else
		shutdown(r.map, SHUT_WR);
	boundary(&r);
	check(r.g.state == GROUP_FAILED, what);
	check(r.s.owned && group_held(&r.g, &r.s), what);
	r.s.active = 0;
	check(group_held(&r.g, &r.s), what);
	check(!group_sleep_ns(&r.g, 1000 * MS), what);
	if (m)
		map_sees_close(r.map, what);
	boundary(&r);
	rig_close(&r);
}

static void failures(void)
{
	char big[1100];

	memset(big, 'A', sizeof(big) - 1);
	big[sizeof(big) - 1] = 0;
	breaks(NULL, "GRANT 2 5", "wrong session");
	breaks("GRANT 1 5", "GRANT 1 4", "grant went back");
	breaks(NULL, "GRANT 1  5", "double space");
	breaks(NULL, "GRANT 1 5 ", "trailing space");
	breaks(NULL, "grant 1 5", "lower case");
	breaks(NULL, "GRANT 1 x", "not a number");
	breaks(NULL, "GRANT 1 -5", "signed");
	breaks(NULL, "GRANT 1 99999999999999999999", "overflow");
	breaks(NULL, "GRANT 1", "missing number");
	breaks(NULL, "GRANT 1 5 6", "extra number");
	breaks(NULL, "GRANT 4294967297 5", "session over 32 bits");
	breaks(NULL, big, "too long");
	breaks(NULL, "STEP 1 5", "unknown word");
	breaks(NULL, "FAIL 1", "map failed it");
	breaks(NULL, "RELEASE 1", "release before done");
	breaks(NULL, "ARM 2 2 1700000000000", "arm during a session");
	breaks("GRANT 1 5", "DRAIN 1 4", "drain short of the grant");
	breaks(NULL, NULL, "map hung up");

	struct rig r;

	rig_open(&r);
	arm_group(&r, "ARM 1 2 1700000000000", "READY 1");
	map_say(r.map, "DRAIN 1 0");
	boundary(&r);
	map_hears(r.map, "DONE 1 0");
	map_say(r.map, "GRANT 1 5");
	boundary(&r);
	check(r.g.state == GROUP_FAILED, "grant after drain");
	rig_close(&r);

	rig_open(&r);
	arm_group(&r, "ARM 1 2 1700000000000", "READY 1");
	map_say(r.map, "GRANT 1 5");
	map_say(r.map, "GRANT 1 4");
	boundary(&r);
	check(r.g.state == GROUP_FAILED, "grant went back before running");
	rig_close(&r);

	rig_open(&r);
	send(r.map, "GRANT 1\0 5", 10, 0);
	boundary(&r);
	check(r.g.state == GROUP_OFF, "idle: NUL closes");
	rig_close(&r);
}

/* Before ARM, or refusing it, the client closes and keeps its pace. */
static void refuses(const char *m, int active, unsigned int pending,
		    const char *what)
{
	struct rig r;

	rig_open(&r);
	r.s.active = active;
	r.s.pending = pending;
	if (m)
		map_say(r.map, m);
	else
		shutdown(r.map, SHUT_WR);
	boundary(&r);
	check(r.g.state == GROUP_OFF, what);
	check(!r.s.owned && !group_held(&r.g, &r.s), what);
	check(r.s.rate == 1, what);
	if (m)
		map_sees_close(r.map, what);
	rig_close(&r);
}

static void idle(void)
{
	refuses("ARM 1 10 1700000000000", 0, 0, "arm outside the world");
	refuses("ARM 1 10 1700000000000", 1, 24, "arm during a step");
	refuses("ARM 1 3 1700000000000", 1, 0, "arm at 3x");
	refuses("ARM 1 21 1700000000000", 1, 0, "arm at 21x");
	refuses("ARM 1 10 0", 1, 0, "arm at time zero");
	refuses("ARM 0 10 1700000000000", 1, 0, "arm session zero");
	refuses("GRANT 1 5", 1, 0, "grant before arm");
	refuses(NULL, 1, 0, "owner hung up before arm");
}

/* Frames due at once, without the clock moving. */
static unsigned int burst(struct rig *r)
{
	unsigned int n = 0;

	boundary(r);
	while (n < 1000 && !group_held(&r->g, &r->s) &&
	       !sim_wait_ns(&r->s, r->now)) {
		sim_advance(&r->s);
		boundary(r);
		n++;
	}
	return n;
}

/* Waits out the pace, as frame.c does, then runs one frame. */
static void paced_frame(struct rig *r)
{
	boundary(r);
	r->now += sim_wait_ns(&r->s, r->now);
	while (sim_wait_ns(&r->s, r->now))
		r->now += sim_wait_ns(&r->s, r->now);
	sim_advance(&r->s);
}

static void fast_rate(const char *arm, unsigned int rate)
{
	struct rig r;
	uint64_t start;

	rig_open(&r);
	arm_group(&r, arm, "READY 1");
	map_say(r.map, "GRANT 1 6");
	start = r.now;
	for (int i = 1; i <= 6; i++) {
		char reply[32];

		paced_frame(&r);
		boundary(&r);
		snprintf(reply, sizeof(reply), "ACK 1 %d", i);
		map_hears(r.map, reply);
		boundary(&r);
		map_hears_nothing(r.map, "one ACK per completed frame");
	}
	check(r.now - start == 200 * MS / rate, "six frames on pace");
	check(group_held(&r.g, &r.s) && frames(&r) == 6, "held at six");
	check(group_earth_ms(&r.g, &r.s) == T + 200, "200 game ms");
	r.now += 1200 * MS;
	map_say(r.map, "GRANT 1 12");
	check(!burst(&r), "no burst after a long hold");
	rig_close(&r);
}

static void pacing(void)
{
	struct rig r;
	uint64_t start, a;

	rig_open(&r);
	arm_group(&r, "ARM 1 10 1700000000000", "READY 1");
	map_say(r.map, "GRANT 1 100000");
	start = r.now;
	while (r.now - start < 1000 * MS)
		paced_frame(&r);
	a = frames(&r);
	check(a >= 299 && a <= 301, "10x: 300 frames a second");

	r.now += 2000 * MS;
	check(burst(&r) == 0, "stall: no burst");
	paced_frame(&r);
	check(sim_wait_ns(&r.s, r.now) > 0, "stall: back on pace");

	r.now += 2 * 3333334;
	check(burst(&r) == 2, "hiccup: debt repaid");
	/* Late by up to 10 frames, in quarters: never more than the debt. */
	for (int i = 0; i <= 40; i++) {
		paced_frame(&r);
		r.now += i * 3333333ull / 4;
		check(burst(&r) <= GROUP_DEBT_FRAMES, "late: bounded debt");
	}
	rig_close(&r);

	rig_open(&r);
	arm_group(&r, "ARM 1 10 1700000000000", "READY 1");
	map_say(r.map, "GRANT 1 3");
	run_to_hold(&r);
	for (int i = 0; i < 200; i++) {
		r.now += 5 * MS;
		boundary(&r);
	}
	map_say(r.map, "GRANT 1 1000");
	check(burst(&r) <= GROUP_DEBT_FRAMES, "after a hold: bounded");
	rig_close(&r);
}

static uint64_t wall_ms(void)
{
	struct timespec t;

	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000 + (uint64_t)t.tv_nsec / 1000000;
}

static void grant_during_pacing(void)
{
	struct rig r;
	uint64_t due;

	rig_open(&r);
	arm_group(&r, "ARM 1 20 1700000000000", "READY 1");
	map_say(r.map, "GRANT 1 2");
	boundary(&r);
	paced_frame(&r);
	boundary(&r);
	map_hears(r.map, "ACK 1 1");
	due = sim_wait_ns(&r.s, r.now);
	check(due > 0 && due < SIM_POLL_NS, "short frame deadline");
	map_say(r.map, "GRANT 1 3");
	check(group_sleep_ns(&r.g, due), "wait for the socket");
	boundary(&r);
	check(r.g.grant == 3, "pacing received the grant");
	check(sim_wait_ns(&r.s, r.now) == due, "grant kept deadline");
	map_hears_nothing(r.map, "grant alone sends no ACK");
	map_say(r.map, "FAIL 1");
	group_sleep_ns(&r.g, due);
	boundary(&r);
	check(group_held(&r.g, &r.s), "failure during pacing holds");
	rig_close(&r);
}

static void sleep_wakes(void)
{
	struct rig r;
	uint64_t t0;

	rig_open(&r);
	arm_group(&r, "ARM 1 2 1700000000000", "READY 1");
	map_say(r.map, "GRANT 1 1");
	t0 = wall_ms();
	check(group_sleep_ns(&r.g, 2000 * MS), "sleep: has a channel");
	check(wall_ms() - t0 < 1000, "sleep: wakes for a grant");
	boundary(&r);
	check(!group_held(&r.g, &r.s), "sleep: grant opens the gate");
	t0 = wall_ms();
	group_sleep_ns(&r.g, 20 * MS);
	check(wall_ms() - t0 >= 15, "sleep: waits when quiet");
	rig_close(&r);
}

int main(void)
{
	bad_open();
	one_session();
	failures();
	idle();
	pacing();
	fast_rate("ARM 1 15 1700000000000", 15);
	fast_rate("ARM 1 20 1700000000000", 20);
	grant_during_pacing();
	sleep_wakes();
	printf(failed ? "group_clock_test: FAILED\n" :
			"group_clock_test: ok\n");
	return failed;
}
