/*
 * The lobby waits on a flag in each window. Supply the same choice the
 * window would return and let the game handle the reply and network I/O.
 * Only the four initial prompts, in order, belong to direct login.
 */
#pragma once

#include <stdint.h>
#include <string.h>

#include "addons/game.h"

enum login_step {
	LOGIN_OFF,
	LOGIN_NOTICE,
	LOGIN_PLAY,
	LOGIN_LIST,
	LOGIN_CONFIRM,
	LOGIN_ZONING,
	LOGIN_READY,
	LOGIN_FAILED,
};

struct direct_login {
	const char *name;
	enum login_step step;
	uint16_t next_send;
};

static inline int login_start(struct direct_login *login, const char *name)
{
	static const char letters[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
	size_t len = strlen(name);

	if (!len || len > 15 || strspn(name, letters) != len)
		return 0;
	login->name = name;
	login->step = LOGIN_NOTICE;
	return 1;
}

static inline int login_pending(const struct direct_login *login)
{
	return login->step >= LOGIN_NOTICE && login->step <= LOGIN_ZONING;
}

static inline int login_fast_send(const char *value)
{
	return value && !strcmp(value, "1");
}

/*
 * Datagram 3 carries GAMEOK and the status request. The server needs
 * acknowledgments to send the rest of the initial inventory.
 * Sending before the previous ACK would repeat unconfirmed requests.
 * Expire only the send timer. The game still builds and sends each packet.
 */
static inline void login_send(struct direct_login *login, uint32_t conn,
			      uint32_t clock)
{
	uint16_t next = login->next_send;
	uint32_t delay;

	if (!next)
		return;
	if (!conn || conn > UINT32_MAX - 0x4180 ||
	    xi_game_rd8(conn + 12) != 3 || xi_game_rd16(conn + 6) != next) {
		login->next_send = 0;
		return;
	}
	if (xi_game_rd16(conn + 10) != next - 1)
		return;
	delay = xi_game_rd32(conn + 0x417c);
	/* Bound the burst even if the server never sends a wallet. */
	if (delay && xi_game_wr(clock + 0x18, &delay, sizeof(delay)))
		login->next_send = next < 16 ? next + 1 : 0;
}

/* Equipment can report loaded before the wallet in bag 0, slot 0. */
static inline void login_inventory(struct direct_login *login, const uint8_t *p,
				   size_t n)
{
	if (n >= 16 && p[0] == 0x20 && !(p[1] & 1) && p[12] == 0xff &&
	    p[13] == 0xff && !p[14] && !p[15])
		login->next_send = 0;
}

/*
 * The network worker checks for outgoing commands between event waits.
 * A queued command alone does not wake it. Keep a short, blocking poll.
 */
static inline uint32_t login_poll_ms(const struct direct_login *login,
				     uint32_t caller, uint32_t ms)
{
	if (caller == FFXI_LOGIN_POLL && ms == 100 && login_pending(login))
		return 4;
	return ms;
}

/*
 * Phase 5, step 3 holds each fade for 60 frames before checking its
 * colour. Let the fade start, then end the hold once the colour settles.
 * The game still checks the result before opening the map connection.
 */
static inline void login_fade(const struct direct_login *login, uint32_t game)
{
	uint32_t left, zero = 0;

	if (login->step != LOGIN_ZONING || xi_game_rd32(game + 0x44) != 5 ||
	    xi_game_rd16(game + 4) != 3)
		return;
	left = xi_game_rd32(FFXI_LOGIN_FADE);
	if (left && left < 60 &&
	    xi_game_rd32(game + 0x31c) == xi_game_rd32(game + 0x334))
		xi_game_wr(FFXI_LOGIN_FADE, &zero, sizeof(zero));
}

static inline int login_name(uint32_t addr, const char *name)
{
	char buf[16];

	return xi_game_rd(addr, buf, sizeof(buf)) &&
	       !strncmp(buf, name, sizeof(buf));
}

/*
 * The list has 16 rows. Each holds the name at +0x44 and a nonzero
 * character ID at +0x68. The game reads the selected row separately.
 */
static inline int login_select(uint32_t flag, const char *name)
{
	uint32_t list = flag - 0x1c;
	uint32_t slot = 16;

	for (uint32_t i = 0; i < 16; i++) {
		uint32_t row = list + i * 0xb0;

		if (!xi_game_rd32(row + 0x68) || !login_name(row + 0x44, name))
			continue;
		if (slot != 16)
			return 0;
		slot = i;
	}
	return slot != 16 && xi_game_wr(FFXI_LOGIN_SLOT, &slot, sizeof(slot));
}

static inline int login_choice(struct direct_login *login, uint32_t site,
			       uint32_t flag, uint32_t caller)
{
	uint32_t yes = 0, done = 1;

	if (flag < 0x30 || flag > UINT32_MAX - 0xc00 || xi_game_rd32(flag))
		return 0;
	switch (login->step) {
	case LOGIN_NOTICE:
	case LOGIN_PLAY:
		if (site != (login->step == LOGIN_NOTICE ? FFXI_LOGIN_NOTICE :
							   FFXI_LOGIN_PLAY))
			return 0;
		if (!xi_game_wr(flag - 4, &yes, sizeof(yes)))
			return 0;
		break;
	case LOGIN_LIST:
		if (site != FFXI_LOGIN_LIST || !login_select(flag, login->name))
			return 0;
		break;
	case LOGIN_CONFIRM:
		/* The same dialog also asks about creating a character. */
		if (site != FFXI_LOGIN_PROMPT || caller != FFXI_LOGIN_ENTER ||
		    xi_game_rd32(flag - 0x18) != 13 ||
		    !login_name(flag - 0x10, login->name) ||
		    !xi_game_wr(flag - 0x1c, &yes, sizeof(yes)))
			return 0;
		break;
	default:
		return 0;
	}
	if (!xi_game_wr(flag, &done, sizeof(done)))
		return 0;
	login->step++;
	return 1;
}
