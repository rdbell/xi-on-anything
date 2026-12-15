/* Drive the lobby with fake windows. No guest, network or input device. */
#include <assert.h>
#include <stdio.h>

#define FFXI_LOGIN_NOTICE 1
#define FFXI_LOGIN_PLAY 2
#define FFXI_LOGIN_LIST 3
#define FFXI_LOGIN_PROMPT 4
#define FFXI_LOGIN_ENTER 5
#define FFXI_LOGIN_SLOT 8
#define FFXI_LOGIN_FADE 12
#define FFXI_LOGIN_POLL 16

#include "direct_login.h"

enum { WINDOW = 0x100, FLAG = WINDOW + 0x1c, CONFIRM = WINDOW + 0x30 };
static unsigned char mem[0x5000];

int xi_game_rd(uint32_t a, void *out, uint32_t n)
{
	if (n > sizeof(mem) || a > sizeof(mem) - n)
		return 0;
	memcpy(out, mem + a, n);
	return 1;
}

uint8_t xi_game_rd8(uint32_t a)
{
	uint8_t value = 0;

	xi_game_rd(a, &value, 1);
	return value;
}

uint16_t xi_game_rd16(uint32_t a)
{
	uint16_t value = 0;

	xi_game_rd(a, &value, 2);
	return value;
}

uint32_t xi_game_rd32(uint32_t a)
{
	uint32_t value = 0;

	xi_game_rd(a, &value, sizeof(value));
	return value;
}

int xi_game_wr(uint32_t a, const void *in, uint32_t n)
{
	if (n > sizeof(mem) || a > sizeof(mem) - n)
		return 0;
	memcpy(mem + a, in, n);
	return 1;
}

static void row(unsigned int slot, const char *name)
{
	uint32_t base = WINDOW + slot * 0xb0;

	assert(xi_game_wr(base + 0x44, name, strlen(name) + 1));
	mem[base + 0x68] = 1;
}

static void choose(void)
{
	struct direct_login login = { 0 };

	assert(!login_pending(&login));
	assert(!login_start(&login, ""));
	assert(!login_start(&login, "A B"));
	assert(!login_start(&login, "abcdefghijklmnop"));
	assert(login_start(&login, "Abel"));
	assert(login_pending(&login));
	assert(!login_choice(&login, FFXI_LOGIN_PLAY, FLAG, 0));
	assert(!login_choice(&login, FFXI_LOGIN_NOTICE, UINT32_MAX, 0));
	assert(!login_choice(&login, FFXI_LOGIN_NOTICE, sizeof(mem), 0));
	mem[FLAG - 4] = 1;
	assert(login_choice(&login, FFXI_LOGIN_NOTICE, FLAG, 0));
	assert(!mem[FLAG - 4] && mem[FLAG]);
	assert(!login_choice(&login, FFXI_LOGIN_PLAY, FLAG, 0));
	mem[FLAG] = 0;
	assert(login_choice(&login, FFXI_LOGIN_PLAY, FLAG, 0));

	mem[FLAG] = 0;
	row(0, "Abela");
	row(3, "abel");
	assert(!login_choice(&login, FFXI_LOGIN_LIST, FLAG, 0));
	row(15, "Abel");
	row(5, "Abel");
	assert(!login_choice(&login, FFXI_LOGIN_LIST, FLAG, 0));
	mem[WINDOW + 5 * 0xb0 + 0x68] = 0;
	assert(login_choice(&login, FFXI_LOGIN_LIST, FLAG, 0));
	assert(xi_game_rd32(FFXI_LOGIN_SLOT) == 15);
	assert(mem[FLAG]);

	memset(mem, 0, sizeof(mem));
	mem[CONFIRM - 0x1c] = 1;
	mem[CONFIRM - 0x18] = 13;
	assert(!login_choice(&login, FFXI_LOGIN_PROMPT, CONFIRM,
			     FFXI_LOGIN_ENTER));
	memcpy(mem + CONFIRM - 0x10, "Abel", 5);
	assert(!login_choice(&login, FFXI_LOGIN_PROMPT, CONFIRM, 0));
	mem[CONFIRM - 0x18] = 5;
	assert(!login_choice(&login, FFXI_LOGIN_PROMPT, CONFIRM,
			     FFXI_LOGIN_ENTER));
	assert(mem[CONFIRM - 0x1c] && !mem[CONFIRM]);
	mem[CONFIRM - 0x18] = 13;
	assert(login_choice(&login, FFXI_LOGIN_PROMPT, CONFIRM,
			    FFXI_LOGIN_ENTER));
	assert(!mem[CONFIRM - 0x1c] && mem[CONFIRM]);
	assert(login.step == LOGIN_ZONING);
	assert(!login_choice(&login, FFXI_LOGIN_NOTICE, FLAG, 0));
	login.step = LOGIN_READY;
	assert(!login_pending(&login));
	login.step = LOGIN_FAILED;
	assert(!login_pending(&login));
}

static void handoff(void)
{
	struct direct_login login = { 0 };
	uint32_t poll = FFXI_LOGIN_POLL;
	uint32_t game = WINDOW;

	assert(login_poll_ms(&login, poll, 100) == 100);
	assert(login_start(&login, "Abel"));
	assert(login_poll_ms(&login, poll, 100) == 4);
	assert(login_poll_ms(&login, poll + 1, 100) == 100);
	assert(login_poll_ms(&login, poll, 0) == 0);
	assert(login_poll_ms(&login, poll, UINT32_MAX) == UINT32_MAX);

	memset(mem, 0, sizeof(mem));
	mem[game + 0x44] = 5;
	mem[game + 4] = 3;
	mem[FFXI_LOGIN_FADE] = 59;
	login_fade(&login, game);
	assert(mem[FFXI_LOGIN_FADE] == 59);
	login.step = LOGIN_ZONING;
	assert(login_poll_ms(&login, poll, 100) == 4);
	mem[FFXI_LOGIN_FADE] = 60;
	login_fade(&login, game);
	assert(mem[FFXI_LOGIN_FADE] == 60);
	mem[FFXI_LOGIN_FADE] = 59;
	mem[game + 0x334] = 128;
	login_fade(&login, game);
	assert(mem[FFXI_LOGIN_FADE] == 59);
	mem[game + 0x31c] = 128;
	login_fade(&login, game);
	assert(!xi_game_rd32(FFXI_LOGIN_FADE));
	mem[FFXI_LOGIN_FADE] = 59;
	mem[game + 0x44] = 6;
	login_fade(&login, game);
	assert(mem[FFXI_LOGIN_FADE] == 59);
	login.step = LOGIN_READY;
	assert(login_poll_ms(&login, poll, 100) == 100);
	login.step = LOGIN_FAILED;
	assert(login_poll_ms(&login, poll, 100) == 100);
}

static void first_sends(void)
{
	struct direct_login login = { .next_send = 3 };
	uint32_t conn = WINDOW, clock = 0x40;
	uint32_t delay = 1600;
	uint8_t wallet[44] = { 0x20, 22, [12] = 0xff, [13] = 0xff };

	assert(!login_fast_send(NULL));
	assert(!login_fast_send(""));
	assert(!login_fast_send("0"));
	assert(!login_fast_send("10"));
	assert(login_fast_send("1"));

	memset(mem, 0, sizeof(mem));
	mem[conn + 12] = 3;
	mem[conn + 6] = 3;
	mem[conn + 10] = 1;
	mem[clock + 8] = 33;
	assert(xi_game_wr(conn + 0x417c, &delay, sizeof(delay)));
	login_send(&login, conn, clock);
	assert(login.next_send == 3 && !xi_game_rd32(clock + 0x18));
	mem[conn + 10] = 2;
	login_send(&login, conn, clock);
	assert(login.next_send == 4 && xi_game_rd32(clock + 0x18) == delay);
	assert(xi_game_rd32(conn + 0x417c) == delay);
	assert(xi_game_rd32(clock + 8) == 33);

	delay = 1200;
	assert(xi_game_wr(conn + 0x417c, &delay, sizeof(delay)));
	mem[conn + 6] = 4;
	login_send(&login, conn, clock);
	assert(login.next_send == 4 && xi_game_rd32(clock + 0x18) == 1600);
	mem[conn + 10] = 3;
	login_send(&login, conn, clock);
	assert(login.next_send == 5 && xi_game_rd32(clock + 0x18) == delay);

	login_inventory(&login, wallet, 15);
	wallet[14] = 1;
	login_inventory(&login, wallet, sizeof(wallet));
	wallet[14] = 0;
	wallet[15] = 1;
	login_inventory(&login, wallet, sizeof(wallet));
	assert(login.next_send == 5);
	wallet[15] = 0;
	login_inventory(&login, wallet, sizeof(wallet));
	assert(!login.next_send);
	memset(mem + clock, 0, 0x40);
	login_send(&login, conn, clock);
	assert(!xi_game_rd32(clock + 0x18));
	login.next_send = 3;
	login_send(&login, conn, clock);
	assert(!login.next_send && !xi_game_rd32(clock + 0x18));
	login.next_send = 4;
	mem[conn + 12] = 2;
	login_send(&login, conn, clock);
	assert(!login.next_send && !xi_game_rd32(clock + 0x18));

	mem[conn + 12] = 3;
	mem[conn + 6] = 16;
	mem[conn + 10] = 15;
	login.next_send = 16;
	login_send(&login, conn, clock);
	assert(!login.next_send && xi_game_rd32(clock + 0x18) == delay);
}

int main(void)
{
	choose();
	handoff();
	first_sends();
	puts("direct_login_test: ok");
	return 0;
}
