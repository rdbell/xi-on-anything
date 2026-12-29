/*
 * Check the main light as the sun and moon trade places, without a client.
 *
 * This runs host/sky.inc against a small model of the game's environment.
 * The model places the sun from the clock and turns the main light a tenth
 * of the way toward the sun or moon each frame, as the game does. Set
 * FFXI_SKY_EASE before running. transition_test.py runs both settings.
 * With a file name it also writes every frame around both swaps, and a
 * whole day, as CSV.
 */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FFXI_SCENE_ENV 0x10u
#define FFXI_SCENE_CLOCK 0x14u
#define ENV 0x100u
#define RECORD 0x800u

static uint8_t mem[0x1000];
static uint32_t g_frame_no;
static uint64_t now_ns;
static float fx_scale, fx_offset;
static int gfx_tracing;
static struct {
	struct {
		float game_step, sun_step, sun_lag, amb_step, sky_hour;
		float sun_fade;
	} scene;
} gfx_trace;

static uint8_t rd8(uint32_t a)
{
	return mem[a];
}

static uint16_t rd16(uint32_t a)
{
	uint16_t v;

	memcpy(&v, mem + a, sizeof(v));
	return v;
}

static uint32_t rd32(uint32_t a)
{
	uint32_t v;

	memcpy(&v, mem + a, sizeof(v));
	return v;
}

static float rdf32(uint32_t a)
{
	float v;

	memcpy(&v, mem + a, sizeof(v));
	return v;
}

static void wr32(uint32_t a, uint32_t v)
{
	memcpy(mem + a, &v, sizeof(v));
}

static float gfx_fx_get(const char *name)
{
	if (!strcmp(name, "sky_chase"))
		return 2.0f;
	if (!strcmp(name, "sky_clock_scale"))
		return fx_scale;
	if (!strcmp(name, "sky_clock_offset"))
		return fx_offset;
	return 0.0f;
}

static uint64_t gfx_now_ns(void)
{
	return now_ns;
}

static void rt_log(const char *fmt, ...)
{
	va_list ap;

	/* The step counts drown out the rest. */
	if (strstr(fmt, "stepped"))
		return;
	va_start(ap, fmt);
	vfprintf(stderr, fmt, ap);
	va_end(ap);
}

#ifndef SKY_INC
#define SKY_INC "../../host/sky.inc"
#endif
#include SKY_INC

#define STEP 90 /* clock ticks between two moves of the game's sun */

static double ticks; /* the game's clock */
static double drift; /* hours the game's sun is ahead of its clock */
static float target[3]; /* the sun or moon, whichever is up */
static int failed;
static FILE *csv;
static const char *part = "";

static void check(int ok, const char *what)
{
	if (ok)
		return;
	fprintf(stderr, "FAIL %s at %.3f: %s\n", part, ticks / SKY_TICKS_H,
		what);
	failed = 1;
}

static void put(uint32_t a, const float *v)
{
	memcpy(mem + a, v, 12);
}

/* Place the game's sun, and turn its main light by share toward it. */
static void game(float share)
{
	double t = floor(ticks / STEP) * STEP + drift * SKY_TICKS_H;
	double a = t / SKY_DAY * 6.283;
	double tilt = (int16_t)rd16(ENV + SKY_ENV_TILT) * 0.017452778;
	float sun[3] = { (float)-sin(a), (float)(-cos(a) * cos(tilt)),
			 (float)(-cos(a) * sin(tilt)) };
	float v[3], n = 0.0f;

	wr32(FFXI_SCENE_CLOCK, (uint32_t)ticks);
	put(ENV + SKY_SUN, sun);
	for (int i = 0; i < 3; ++i) {
		target[i] = sun[1] >= 0.0f ? sun[i] : -sun[i];
		v[i] = rdf32(ENV + SKY_MAIN_DIR + 4 * i);
		v[i] += (target[i] - v[i]) * share;
		n += v[i] * v[i];
	}
	for (int i = 0; i < 3; ++i)
		v[i] /= sqrtf(n);
	put(ENV + SKY_MAIN_DIR, v);
}

static void start(const char *name, double hour, double ahead, int tilt)
{
	memset(&g_sky, 0, sizeof(g_sky));
	memset(mem, 0, sizeof(mem));
	wr32(FFXI_SCENE_ENV, ENV);
	wr32(ENV + 0x18, RECORD);
	wr32(ENV + SKY_ENV_TIME, 0xffffffffu);
	wr32(ENV + SKY_ENV_TILT, (uint16_t)tilt);
	fx_scale = 1.0f;
	fx_offset = 0.0f;
	part = name;
	ticks = hour * SKY_TICKS_H;
	drift = ahead;
	game(1.0f);
}

static void frame(int fps)
{
	++g_frame_no;
	now_ns += 1000000000ull / fps;
	ticks = fmod(ticks + SKY_RATE / fps, SKY_DAY);
	game(0.1f);
	sky_frame();
}

static void main_light(float *g)
{
	for (int i = 0; i < 3; ++i)
		g[i] = rdf32(ENV + SKY_MAIN_DIR + 4 * i);
}

static float share_at(float height)
{
	float t = fminf(1.0f, fabsf(height) / SKY_SWAP);

	return t * t * (3.0f - 2.0f * t);
}

static void row(float turn, float k)
{
	float g[3];

	if (!csv)
		return;
	main_light(g);
	fprintf(csv, "%s,%.5f,%.4f,%.6f,%.5f,%d,%d,%.6f,%.6f,%.6f\n", part,
		ticks / SKY_TICKS_H, turn * SKY_DEG, k,
		sky_angle(g, g_sky.shown) * SKY_DEG, g_sky.clocked,
		g_sky.swapping, g_sky.shown[0], g_sky.shown[1], g_sky.shown[2]);
}

/* The light dims toward the horizon and stays dim until the turn ends. */
static void swap(const char *name, double hour, int tilt, int fps)
{
	float last = NAN, brightest = 0.0f, jump = 0.0f, far = 0.0f;
	int turning = 0;

	start(name, hour - 0.5, 0.0, tilt);
	for (int i = 0; i < 144 * fps; ++i) {
		float g[3];

		frame(fps);
		main_light(g);
		float turn = sky_angle(g, target), k = sky_swap();
		float want = share_at(rdf32(ENV + SKY_SUN + 4));

		row(turn, k);
		if (turn > SKY_OFF) {
			++turning;
			brightest = fmaxf(brightest, k);
		}
		if (!isnan(last))
			jump = fmaxf(jump, fabsf(k - last));
		last = k;
		if (!g_sky.eased)
			far = fmaxf(far, fabsf(k - want));
	}
	printf("%-8s tilt %3d, %2d fps: %3d turning frames, brightest %.4f, largest step %.4f\n",
	       name, tilt, fps, turning, (double)brightest, (double)jump);
	check(turning > 20, "the main light turned");
	check(brightest < 0.05f, "the light stays dim through the turn");
	check(jump < 0.06f, "the light changes gradually");
	check(far < 0.03f, "the light follows the sun's height");
	check(last == 1.0f, "the light is full again");
}

/* Away from the horizon the clock's light shows at full strength. */
static void hours(void)
{
	static const double at[10] = { 0, 3, 5, 7, 9, 12, 15, 17, 19, 22 };

	for (int h = 0; h < 10; ++h) {
		start("hours", at[h], 0.0, 20);
		for (int i = 0; i < 300; ++i) {
			frame(60);
			float k = sky_swap();

			check(k == 1.0f, "full light");
			check(g_sky.clocked && !g_sky.swapping, "our clock");
			check(sky_angle(g_sky.shown, target) < 0.01f,
			      "the sun or moon keeps its place");
		}
	}
}

static int shows_game(void)
{
	float g[3];

	main_light(g);
	return !g_sky.clocked && sky_angle(g_sky.shown, g) < 1e-3f;
}

/* A sun that is really off the clock keeps the game's light at once. */
static void drifted(const char *name, double hour, double ahead)
{
	start(name, hour, ahead, 0);
	for (int i = 0; i < 60; ++i) {
		frame(60);
		float k = sky_swap();

		check(shows_game(), "the game's light is shown");
		check(k == 1.0f, "the game's light is full");
	}
}

/* With easing the clock moves to the game's sun after two seconds. */
static void resync(void)
{
	float g[3];

	start("resync", 12.0, 1.0, 0);
	for (int i = 0; i < 600; ++i)
		frame(60);
	main_light(g);
	check(g_sky.resyncs == 1, "the clock moved once");
	check(sky_angle(g_sky.shown, g) < SKY_OFF, "the lights match");
	check(sky_swap() == 1.0f, "the light is full");

	/* No time of day puts the sun here, so show the game's light. */
	start("off path", 12.0, 0.0, 0);
	for (int i = 0; i < 600; ++i) {
		static const float side[3] = { 0.0f, 0.6f, 0.8f };

		++g_frame_no, now_ns += 1000000000ull / 60;
		put(ENV + SKY_MAIN_DIR, side);
		sky_frame();
	}
	check(shows_game(), "the game's light is shown");
	check(sky_swap() == 1.0f, "the light is full");
}

/* A test clock is shown as it is, however far from the game's. */
static void test_clock(void)
{
	start("test clock", 12.0, 0.0, 0);
	fx_offset = 6.0f;
	frame(60);
	check(g_sky.clocked && !g_sky.swapping, "the test clock is shown");
	check(sky_swap() < 0.01f, "the light is dim at its sunset");
	start("test clock", 18.0, 0.0, 0);
	fx_offset = -6.0f;
	for (int i = 0; i < 120; ++i) {
		frame(60);
		check(g_sky.clocked && sky_swap() == 1.0f,
		      "the light is full at its noon");
	}
}

static void day(void)
{
	start("day", 0.0, 0.0, 20);
	for (int i = 0; i < 24 * 144 * 60; ++i) {
		float g[3];

		frame(60);
		main_light(g);
		row(sky_angle(g, target), sky_swap());
	}
}

int main(int argc, char **argv)
{
	static const int tilts[] = { 0, 20, -35 };

	if (argc > 1) {
		csv = fopen(argv[1], "w");
		if (!csv)
			return 2;
		fputs("part,hour,turn,light,lag,clocked,swapping,x,y,z\n", csv);
	}
	for (int i = 0; i < 3; ++i)
		for (int fps = 30; fps <= 60; fps += 30) {
			swap("sunrise", 6.0, tilts[i], fps);
			swap("sunset", 18.0, tilts[i], fps);
		}
	hours();
	if (sky_ease_on()) {
		resync();
	} else {
		drifted("noon drift", 12.0, 1.0);
		drifted("dusk drift", 17.87, 0.26);
		drifted("dawn drift", 5.87, 0.26);
	}
	test_clock();
	if (csv) {
		day();
		fclose(csv);
	}
	puts(failed ? "FAILED" : "passed");
	return failed;
}
