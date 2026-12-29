/*
 * Offline FFXI material classifier for Phase 2 automated PBR cooking.
 *
 * Separates repeating world ground/wall tiles (eligible for world-space
 * anti-tiling) from trim sheets, decals, cutout foliage, UI, VFX/sky/water,
 * and character materials using DAT provenance, category/name tokens, alpha
 * histograms, edge-wrap continuity, and color/gradient statistics.
 */
#ifndef XI_TOOLS_PBR_CLASSIFY_H
#define XI_TOOLS_PBR_CLASSIFY_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "pbr_dat.h"

enum pbr_alpha_mode {
	ALPHA_OPAQUE = 0,
	ALPHA_CUTOUT = 1,
	ALPHA_SOFT = 2,
};

enum pbr_mortar {
	MORTAR_NONE,
	MORTAR_LIGHT,
	MORTAR_DARK,
};

enum pbr_mat_class {
	MAT_SKIP = 0,
	MAT_COBBLE,
	MAT_STONE,
	MAT_ROCK,
	MAT_BRICK,
	MAT_PLASTER,
	MAT_WOOD,
	MAT_FOLIAGE,
	MAT_GRASS,
	MAT_DIRT,
	MAT_SAND,
	MAT_SNOW,
	MAT_ICE,
	MAT_METAL,
	MAT_CLOTH,
	MAT_TILE,
	MAT_TRIM,
	MAT_CHAR_SKIN,
	MAT_CHAR_ARMOR,
	MAT_CHAR_GOLD,
	MAT_CHAR_LEATHER,
	MAT_CHAR_CLOTH,
	MAT_CLASS_COUNT,
};

struct pbr_mat_preset {
	const char *name;
	float nrm_gain;
	float nrm_scale;
	float r_lo;
	float r_hi;
	float m_lo;
	float m_hi;
	float ao_floor;
	float spec_boost;
	float pom_scale;
	float wet_zone;
	float subsurface;
	float sheen;
	float grain_amp;
	int allow_antitile;
};

struct pbr_class_info {
	enum pbr_mat_class cls;
	enum pbr_alpha_mode alpha_mode;
	enum pbr_mortar mortar;
	int detail; /* Explicit high-resolution selection. */
	int surface; /* Preserve the source pattern on automatic selections. */
	int compact;
	int reconstruct;
	int dilate_cutout;
	int tileable;
	int is_char;
	float tile_h;
	float tile_v;
	struct pbr_mat_preset preset;
};

static const struct pbr_mat_preset PBR_PRESETS[MAT_CLASS_COUNT] = {
	[MAT_SKIP] = { "skip", 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0 },
	[MAT_COBBLE] = { "cobble", 4.6f, 1.20f, 0.42f, 0.90f, 0.0f, 0.0f, 0.46f,
			 1.20f, 0.020f, 0.85f, 0.0f, 0.0f, 0.015f, 1 },
	[MAT_STONE] = { "stone", 4.2f, 1.35f, 0.56f, 0.90f, 0.0f, 0.0f, 0.42f,
			1.05f, 0.0f, 0.85f, 0.0f, 0.0f, 0.014f, 1 },
	[MAT_ROCK] = { "rock", 4.3f, 1.40f, 0.64f, 0.92f, 0.0f, 0.0f, 0.40f,
		       0.92f, 0.0f, 0.85f, 0.0f, 0.0f, 0.016f, 1 },
	[MAT_BRICK] = { "brick", 4.2f, 1.40f, 0.60f, 0.92f, 0.0f, 0.0f, 0.40f,
			0.95f, 0.018f, 0.85f, 0.0f, 0.0f, 0.014f, 1 },
	[MAT_PLASTER] = { "plaster", 2.8f, 1.05f, 0.72f, 0.93f, 0.0f, 0.0f,
			  0.58f, 0.68f, 0.0f, 0.70f, 0.0f, 0.0f, 0.010f, 1 },
	[MAT_WOOD] = { "wood", 3.4f, 1.20f, 0.62f, 0.88f, 0.0f, 0.0f, 0.48f,
		       0.82f, 0.0f, 0.80f, 0.0f, 0.0f, 0.012f, 1 },
	[MAT_FOLIAGE] = { "foliage", 2.4f, 0.90f, 0.68f, 0.90f, 0.0f, 0.0f,
			  0.64f, 0.52f, 0.0f, 0.0f, 0.0f, 0.0f, 0.008f, 0 },
	[MAT_GRASS] = { "grass", 3.0f, 1.10f, 0.72f, 0.92f, 0.0f, 0.0f, 0.56f,
			0.55f, 0.0f, 0.65f, 0.0f, 0.0f, 0.012f, 1 },
	[MAT_DIRT] = { "dirt", 3.6f, 1.20f, 0.74f, 0.94f, 0.0f, 0.0f, 0.50f,
		       0.65f, 0.0f, 0.85f, 0.0f, 0.0f, 0.016f, 1 },
	[MAT_SAND] = { "sand", 2.8f, 1.05f, 0.68f, 0.90f, 0.0f, 0.0f, 0.58f,
		       0.78f, 0.0f, 0.90f, 0.0f, 0.0f, 0.014f, 1 },
	[MAT_SNOW] = { "snow", 2.4f, 0.95f, 0.52f, 0.82f, 0.0f, 0.0f, 0.66f,
		       0.95f, 0.0f, 0.0f, 0.0f, 0.0f, 0.010f, 1 },
	[MAT_ICE] = { "ice", 2.2f, 0.90f, 0.14f, 0.36f, 0.0f, 0.0f, 0.68f,
		      1.35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.006f, 1 },
	[MAT_METAL] = { "metal", 2.6f, 1.05f, 0.32f, 0.64f, 0.45f, 0.88f, 0.48f,
			1.30f, 0.0f, 0.50f, 0.0f, 0.0f, 0.005f, 0 },
	[MAT_CLOTH] = { "cloth", 2.8f, 1.05f, 0.76f, 0.94f, 0.0f, 0.0f, 0.58f,
			0.60f, 0.0f, 0.0f, 0.0f, 0.35f, 0.012f, 0 },
	[MAT_TILE] = { "tile", 3.0f, 1.15f, 0.30f, 0.58f, 0.0f, 0.0f, 0.50f,
		       1.25f, 0.0f, 0.75f, 0.0f, 0.0f, 0.008f, 1 },
	[MAT_TRIM] = { "trim", 3.6f, 1.25f, 0.54f, 0.88f, 0.0f, 0.0f, 0.44f,
		       1.00f, 0.0f, 0.65f, 0.0f, 0.0f, 0.010f, 0 },
	[MAT_CHAR_SKIN] = { "char_skin", 1.6f, 0.55f, 0.48f, 0.68f, 0.0f, 0.0f,
			    0.72f, 0.70f, 0.0f, 0.0f, 0.55f, 0.0f, 0.003f, 0 },
	[MAT_CHAR_ARMOR] = { "char_armor", 3.4f, 1.25f, 0.22f, 0.52f, 0.35f,
			     0.94f, 0.46f, 1.45f, 0.0f, 0.0f, 0.0f, 0.0f,
			     0.005f, 0 },
	[MAT_CHAR_GOLD] = { "char_gold", 3.2f, 1.15f, 0.20f, 0.42f, 0.65f,
			    0.96f, 0.50f, 1.55f, 0.0f, 0.0f, 0.0f, 0.0f, 0.004f,
			    0 },
	[MAT_CHAR_LEATHER] = { "char_leather", 3.0f, 1.15f, 0.44f, 0.72f, 0.0f,
			       0.10f, 0.52f, 1.00f, 0.0f, 0.0f, 0.0f, 0.15f,
			       0.008f, 0 },
	[MAT_CHAR_CLOTH] = { "char_cloth", 2.8f, 1.05f, 0.76f, 0.94f, 0.0f,
			     0.0f, 0.58f, 0.60f, 0.0f, 0.0f, 0.0f, 0.45f,
			     0.010f, 0 },
};

static int str_has(const char *s, const char *sub)
{
	return s && sub && strstr(s, sub) != NULL;
}

static int str_in_list(const char *s, const char *const *list)
{
	for (int i = 0; list[i]; ++i) {
		if (!strcmp(s, list[i]))
			return 1;
	}
	return 0;
}

/* Returns 1 if the DAT category belongs to UI, sky, weather, water, or VFX. */
static int pbr_is_excluded_cat(const char *cat, const char *name)
{
	static const char *const skip_cats[] = {
		"menu",	   "font",   "icon",	 "map",	  "lobb",    "titl",
		"moji",	   "comp",   "item",	 "stat",  "mark",    "evnt",
		"effect",  "moon",   "star",	 "clod",  "mist",    "suny",
		"fine",	   "rain",   "snow",	 "thdr",  "dust",    "wind",
		"fogd",	   "dark",   "warp",	 "light", "twlight", "ramp",
		"rmp",	   "funsui", "sea",	 "water", "riv",     "umi",
		"miz",	   "abuk",   "smk",	 "fire",  "kem",     "lf01",
		"lf02",	   "lf03",   "lf04",	 "lt",	  "sky",     "sakura",
		"tit_big", "kingyo", "sim_map4", NULL,
	};

	if (str_in_list(cat, skip_cats))
		return 1;
	if (!strncmp(cat, "lf0", 3) || !strncmp(cat, "sim_", 4) ||
	    !strncmp(cat, "menu", 4) || !strncmp(cat, "font", 4))
		return 1;
	if (str_has(name, "water") || str_has(name, "mizu") ||
	    str_has(name, "umi0") || str_has(name, "sea0") ||
	    str_has(name, "riv0") || str_has(name, "abuk") ||
	    str_has(name, "nami") || str_has(name, "clod") ||
	    str_has(name, "suny") || str_has(name, "moon") ||
	    str_has(name, "star0"))
		return 1;
	return 0;
}

static int pbr_name_non_tileable(const char *name)
{
	static const char *const tokens[] = {
		"door",	 "win",	  "mad",   "flag",  "hata",  "sign",  "arch",
		"gate",	 "fount", "fun",   "ent",   "item",  "shop",  "box",
		"crate", "gait",  "lamp",  "stat",  "post",  "pil",   "stair",
		"step",	 "rail",  "fence", "trim",  "curb",  "crest", "emblem",
		"monit", "tak",	  "3fa",   "bas_h", "kabe2", "ido",   "tobi",
		"kanb",	 "_w0",	  NULL,
	};

	for (int i = 0; tokens[i]; ++i) {
		if (str_has(name, tokens[i]))
			return 1;
	}
	return 0;
}

/*
 * Measures alpha channel structure under FFXI's PS2 alpha convention.
 *
 * Opaque FFXI DXT3 surfaces often store all-zero alpha or small non-cutout
 * mask regions over full textured RGB. True cutouts have dark background RGB
 * where alpha < 28 (needing color dilation to prevent mip halos) or sit on
 * non-tiling trim/banner/foliage sheets.
 */
static enum pbr_alpha_mode pbr_analyze_alpha(const uint8_t *rgba, uint32_t w,
					     uint32_t h, float tile_h,
					     float tile_v, const char *name,
					     int *out_dilate)
{
	size_t n = (size_t)w * (size_t)h;
	uint8_t mn = 255u, mx = 0u;
	size_t n_zero = 0, n_mid = 0, n_hi = 0;
	double lum_zero = 0.0, lum_hi = 0.0;
	double f_zero, f_mid, m_zero, m_hi;
	int textured_zero;

	*out_dilate = 0;
	for (size_t i = 0; i < n; ++i) {
		const uint8_t *p = rgba + i * 4u;
		uint8_t a = p[3];
		double lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];

		if (a < mn)
			mn = a;
		if (a > mx)
			mx = a;
		if (a < 28u) {
			n_zero++;
			lum_zero += lum;
		} else if (a < 100u) {
			n_mid++;
		} else {
			n_hi++;
			lum_hi += lum;
		}
	}
	if (mx < 16u || mn >= 100u)
		return ALPHA_OPAQUE;
	if (n_hi == 0)
		return ALPHA_SOFT;
	f_zero = (double)n_zero / (double)n;
	f_mid = (double)n_mid / (double)n;
	m_zero = n_zero ? lum_zero / (double)n_zero : 0.0;
	m_hi = lum_hi / (double)n_hi;
	/* Over 85% zero alpha with bright RGB is an opaque FFXI surface. */
	if (f_zero > 0.85 && m_zero >= 30.0)
		return ALPHA_OPAQUE;
	/* Dark transparent background means a genuine alpha-tested cutout. */
	if (f_zero > 0.015 && m_zero < 32.0 && m_zero < m_hi * 0.58) {
		*out_dilate = 1;
		return ALPHA_CUTOUT;
	}
	textured_zero = m_zero >= 32.0 && m_zero >= m_hi * 0.62;
	if (textured_zero && tile_h < 1.65f && tile_v < 1.65f &&
	    !pbr_name_non_tileable(name))
		return ALPHA_OPAQUE;
	if (f_mid > 0.12)
		return ALPHA_SOFT;
	if (f_zero > 0.015)
		return ALPHA_CUTOUT;
	return ALPHA_OPAQUE;
}

/*
 * Compares wrap-around border jumps against interior pixel gradients.
 * Values near 1.0 indicate seamless tiling; >1.7 indicates a cut/atlas edge.
 */
static void pbr_measure_tiling(const uint8_t *rgba, uint32_t w, uint32_t h,
			       float *out_h, float *out_v)
{
	double edge_h = 0.0, int_h = 0.0;
	double edge_v = 0.0, int_v = 0.0;
	size_t ih_n = 0, iv_n = 0;

	if (w < 8u || h < 8u) {
		*out_h = 9.0f;
		*out_v = 9.0f;
		return;
	}
	for (uint32_t y = 0; y < h; ++y) {
		const uint8_t *a = rgba + ((size_t)y * w) * 4u;
		const uint8_t *b = rgba + ((size_t)y * w + (w - 1u)) * 4u;

		edge_h += abs((int)a[0] - (int)b[0]) +
			  abs((int)a[1] - (int)b[1]) +
			  abs((int)a[2] - (int)b[2]);
		for (uint32_t x = 0; x + 1u < w; x += 4u) {
			const uint8_t *p0 = rgba + ((size_t)y * w + x) * 4u;
			const uint8_t *p1 = p0 + 4;

			int_h += abs((int)p0[0] - (int)p1[0]) +
				 abs((int)p0[1] - (int)p1[1]) +
				 abs((int)p0[2] - (int)p1[2]);
			ih_n++;
		}
	}
	for (uint32_t x = 0; x < w; ++x) {
		const uint8_t *a = rgba + (size_t)x * 4u;
		const uint8_t *b = rgba + ((size_t)(h - 1u) * w + x) * 4u;

		edge_v += abs((int)a[0] - (int)b[0]) +
			  abs((int)a[1] - (int)b[1]) +
			  abs((int)a[2] - (int)b[2]);
		for (uint32_t y = 0; y + 1u < h; y += 4u) {
			const uint8_t *p0 = rgba + ((size_t)y * w + x) * 4u;
			const uint8_t *p1 = p0 + (size_t)w * 4u;

			int_v += abs((int)p0[0] - (int)p1[0]) +
				 abs((int)p0[1] - (int)p1[1]) +
				 abs((int)p0[2] - (int)p1[2]);
			iv_n++;
		}
	}
	edge_h /= (double)h;
	edge_v /= (double)w;
	int_h = ih_n ? int_h / (double)ih_n : 1.0;
	int_v = iv_n ? int_v / (double)iv_n : 1.0;
	*out_h = (float)(edge_h / (int_h > 4.0 ? int_h : 4.0));
	*out_v = (float)(edge_v / (int_v > 4.0 ? int_v : 4.0));
}

struct pbr_color_stats {
	float mean_lum;
	float std_lum;
	float mean_sat;
	float green_frac;
	float brown_frac;
	float skin_frac;
	float grey_frac;
	float blue_frac;
	float gold_frac;
	float aniso;
};

static void pbr_measure_stats(const uint8_t *rgba, uint32_t w, uint32_t h,
			      int skip_zero_alpha, struct pbr_color_stats *st)
{
	double sum_l = 0.0, sum_l2 = 0.0, sum_s = 0.0;
	double gx_sum = 0.0, gy_sum = 0.0;
	size_t cnt = 0, n_grn = 0, n_brn = 0, n_skn = 0, n_gry = 0;
	size_t n_blu = 0, n_gld = 0;

	memset(st, 0, sizeof(*st));
	for (uint32_t y = 0; y < h; ++y) {
		for (uint32_t x = 0; x < w; ++x) {
			const uint8_t *p = rgba + ((size_t)y * w + x) * 4u;
			float r, g, b, mx, mn, sat, lum;

			if (skip_zero_alpha && p[3] < 28u)
				continue;
			r = p[0] / 255.0f;
			g = p[1] / 255.0f;
			b = p[2] / 255.0f;
			mx = fmaxf(r, fmaxf(g, b));
			mn = fminf(r, fminf(g, b));
			sat = mx > 1e-4f ? (mx - mn) / mx : 0.0f;
			lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
			sum_l += lum;
			sum_l2 += lum * lum;
			sum_s += sat;
			if (g > r * 1.07f && g > b * 1.12f && sat > 0.14f)
				n_grn++;
			if (r > g * 1.05f && g > b * 1.15f && sat > 0.18f &&
			    lum > 0.10f && lum < 0.65f)
				n_brn++;
			if (r > 0.35f && r > g * 1.08f && g > b * 1.08f &&
			    sat > 0.14f && sat < 0.58f && lum > 0.28f)
				n_skn++;
			if (sat < 0.16f)
				n_gry++;
			if (b > r * 1.12f && b > g * 0.95f && sat > 0.16f)
				n_blu++;
			if (r > 0.40f && g > 0.30f && b < g * 0.72f &&
			    sat > 0.30f)
				n_gld++;
			if (x + 1u < w && y + 1u < h) {
				const uint8_t *px = p + 4;
				const uint8_t *py = p + (size_t)w * 4u;
				float lx = 0.2126f * px[0] + 0.7152f * px[1] +
					   0.0722f * px[2];
				float ly = 0.2126f * py[0] + 0.7152f * py[1] +
					   0.0722f * py[2];
				float lc = lum * 255.0f;

				gx_sum += fabsf(lx - lc);
				gy_sum += fabsf(ly - lc);
			}
			cnt++;
		}
	}
	if (!cnt)
		return;
	st->mean_lum = (float)(sum_l / (double)cnt);
	{
		double v = sum_l2 / (double)cnt -
			   (double)st->mean_lum * (double)st->mean_lum;

		st->std_lum = v > 0.0 ? (float)sqrt(v) : 0.0f;
	}
	st->mean_sat = (float)(sum_s / (double)cnt);
	st->green_frac = (float)((double)n_grn / (double)cnt);
	st->brown_frac = (float)((double)n_brn / (double)cnt);
	st->skin_frac = (float)((double)n_skn / (double)cnt);
	st->grey_frac = (float)((double)n_gry / (double)cnt);
	st->blue_frac = (float)((double)n_blu / (double)cnt);
	st->gold_frac = (float)((double)n_gld / (double)cnt);
	st->aniso = (float)((gx_sum + 1.0) / (gy_sum + 1.0));
}

static enum pbr_mat_class pbr_classify_char(const struct pbr_dat_tex *t,
					    const struct pbr_color_stats *st)
{
	if (str_has(t->name, "hed") || str_has(t->name, "face") ||
	    str_has(t->name, "hair") || str_has(t->name, "skin") ||
	    str_has(t->name, "kao") || str_has(t->name, "h1") ||
	    str_has(t->name, "h2") || str_has(t->name, "h3") ||
	    str_has(t->name, "h4"))
		return MAT_CHAR_SKIN;
	if (str_has(t->name, "gold") || str_has(t->name, "kin"))
		return MAT_CHAR_GOLD;
	if (st->skin_frac > 0.42f && st->grey_frac < 0.28f)
		return MAT_CHAR_SKIN;
	if (st->gold_frac > 0.35f && st->std_lum > 0.14f)
		return MAT_CHAR_GOLD;
	if (st->grey_frac > 0.48f && st->std_lum > 0.14f)
		return MAT_CHAR_ARMOR;
	if (st->brown_frac > 0.38f)
		return MAT_CHAR_LEATHER;
	return MAT_CHAR_CLOTH;
}

static enum pbr_mat_class pbr_classify_world(const struct pbr_dat_tex *t,
					     enum pbr_alpha_mode amode,
					     int tileable,
					     const struct pbr_color_stats *st)
{
	const char *n = t->name;

	if (str_has(n, "iron") || str_has(n, "tets") || str_has(n, "tetu") ||
	    str_has(n, "metl") || str_has(n, "metal") || str_has(n, "kanagu") ||
	    str_has(n, "arch") || str_has(n, "gait") || str_has(n, "lamp") ||
	    str_has(n, "rail"))
		return MAT_METAL;
	if (str_has(n, "flag") || str_has(n, "hata") || str_has(n, "nuno") ||
	    str_has(n, "tent") || str_has(n, "rug"))
		return MAT_CLOTH;
	if (str_has(n, "kusa") || str_has(n, "leaf") || str_has(n, "moss") ||
	    str_has(n, "grs") || str_has(n, "gr2") || str_has(n, "grass") ||
	    str_has(n, "tree") || str_has(n, "hana"))
		return amode == ALPHA_OPAQUE && tileable ? MAT_GRASS :
							   MAT_FOLIAGE;
	if (str_has(n, "mud") || str_has(n, "tuti") || str_has(n, "tsuc") ||
	    str_has(n, "dirt") || str_has(n, "soil"))
		return MAT_DIRT;
	if (str_has(n, "wood") || str_has(n, "bark") || str_has(n, "door") ||
	    str_has(n, "box") || str_has(n, "item") || str_has(n, "ki_") ||
	    str_has(n, "log") || str_has(n, "plank"))
		return MAT_WOOD;
	if (str_has(n, "suna") || str_has(n, "sand"))
		return MAT_SAND;
	if (str_has(n, "yuki") || str_has(n, "snow"))
		return MAT_SNOW;
	if (str_has(n, "ice") || str_has(n, "koor"))
		return MAT_ICE;
	if (str_has(n, "reng") || str_has(n, "brik") || str_has(n, "brick"))
		return MAT_BRICK;
	if (str_has(n, "yuka") || str_has(n, "road") || str_has(n, "flr") ||
	    str_has(n, "cobl"))
		return MAT_COBBLE;
	if (str_has(n, "roof") || str_has(n, "yane") || str_has(n, "tile"))
		return MAT_TILE;
	if (str_has(n, "iwa") || str_has(n, "rock") || str_has(n, "gus_") ||
	    str_has(n, "clif") || str_has(n, "munt") || str_has(n, "lav"))
		return MAT_ROCK;
	if (str_has(n, "kabe") || str_has(n, "wall") || str_has(n, "ston") ||
	    str_has(n, "ron_"))
		return tileable ? MAT_STONE : MAT_TRIM;

	/* Fall back to pixel-space surface classification. */
	if (amode == ALPHA_CUTOUT) {
		if (st->green_frac > 0.16f)
			return MAT_FOLIAGE;
		if (st->grey_frac > 0.60f && st->mean_lum < 0.45f)
			return MAT_METAL;
		return MAT_TRIM;
	}
	if (amode == ALPHA_SOFT)
		return MAT_TRIM;
	if (st->green_frac > 0.30f)
		return tileable ? MAT_GRASS : MAT_FOLIAGE;
	if (st->mean_lum > 0.78f && st->grey_frac > 0.65f)
		return st->blue_frac > 0.18f ? MAT_ICE : MAT_SNOW;
	if (st->blue_frac > 0.40f && st->mean_lum > 0.40f)
		return MAT_ICE;
	if (st->brown_frac > 0.45f && (st->aniso > 1.35f || st->aniso < 0.74f))
		return MAT_WOOD;
	if (st->brown_frac > 0.42f && st->mean_lum > 0.48f &&
	    st->std_lum < 0.12f)
		return MAT_SAND;
	if (st->brown_frac > 0.38f && tileable)
		return MAT_DIRT;
	if (st->mean_lum > 0.62f && st->std_lum < 0.13f &&
	    st->grey_frac > 0.45f)
		return MAT_PLASTER;
	if (!tileable)
		return MAT_TRIM;
	if (st->std_lum > 0.15f && st->grey_frac > 0.40f)
		return MAT_ROCK;
	return MAT_STONE;
}

static void pbr_classify_tex(const struct pbr_dat_tex *t,
			     struct pbr_class_info *out)
{
	struct pbr_color_stats st;
	uint32_t hi_dim, lo_dim;
	int is_char, tileable;

	memset(out, 0, sizeof(*out));
	if (!t || !t->rgba || t->w < 16u || t->h < 16u) {
		out->cls = MAT_SKIP;
		out->preset = PBR_PRESETS[MAT_SKIP];
		return;
	}
	if (t->provenance == DAT_PROV_UI ||
	    pbr_is_excluded_cat(t->category, t->name)) {
		out->cls = MAT_SKIP;
		out->preset = PBR_PRESETS[MAT_SKIP];
		return;
	}
	is_char = (t->provenance == DAT_PROV_SKEL) ||
		  !strcmp(t->category, "tim");
	out->is_char = is_char;
	pbr_measure_tiling(t->rgba, t->w, t->h, &out->tile_h, &out->tile_v);
	out->alpha_mode = pbr_analyze_alpha(t->rgba, t->w, t->h, out->tile_h,
					    out->tile_v, t->name,
					    &out->dilate_cutout);
	/* Skip pure soft-alpha sprite/decal sheets outside geometry models. */
	if (out->alpha_mode == ALPHA_SOFT && strcmp(t->category, "model") &&
	    strcmp(t->category, "tim")) {
		out->cls = MAT_SKIP;
		out->preset = PBR_PRESETS[MAT_SKIP];
		return;
	}
	hi_dim = t->w > t->h ? t->w : t->h;
	lo_dim = t->w < t->h ? t->w : t->h;
	tileable = !is_char && out->alpha_mode == ALPHA_OPAQUE &&
		   hi_dim <= lo_dim * 2u && out->tile_h < 1.70f &&
		   out->tile_v < 1.70f && !pbr_name_non_tileable(t->name);

	pbr_measure_stats(t->rgba, t->w, t->h, out->dilate_cutout, &st);
	if (is_char)
		out->cls = pbr_classify_char(t, &st);
	else
		out->cls =
			pbr_classify_world(t, out->alpha_mode, tileable, &st);
	out->preset = PBR_PRESETS[out->cls];
	out->tileable = tileable && out->preset.allow_antitile;
	if (!out->tileable)
		out->preset.pom_scale = 0.0f;
}

#endif
