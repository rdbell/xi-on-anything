/*
 * Offline FFXI .DAT texture extractor and upload-time FNV-1a hasher.
 *
 * Parses VTABLE/FTABLE across ROM..ROM10, walks .DAT resource chunks to
 * classify zone vs skeletal vs UI archives, decodes DXT1/DXT3/DXT5 and raw
 * BGRA32 0x20 texture chunks, and hashes level-0 bytes identically to
 * gfx_pbr_hash_tex() at runtime upload.
 */
#ifndef XI_TOOLS_PBR_DAT_H
#define XI_TOOLS_PBR_DAT_H

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PBR_FOURCC(a, b, c, d)                                          \
	((uint32_t)(a) | ((uint32_t)(b) << 8) | ((uint32_t)(c) << 16) | \
	 ((uint32_t)(d) << 24))

enum {
	DAT_FMT_A8R8G8B8 = 21,
	DAT_PROV_OTHER = 0,
	DAT_PROV_ZONE = 1,
	DAT_PROV_SKEL = 2,
	DAT_PROV_UI = 3,
};

struct pbr_dat_tex {
	uint64_t hash;
	uint32_t w;
	uint32_t h;
	uint32_t d3d_fmt;
	int provenance;
	char category[9];
	char name[9];
	char dat_rel[128];
	uint8_t *rgba;
};

static uint16_t dat_rd16(const uint8_t *p)
{
	return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t dat_rd32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
}

static uint64_t dat_fnv1a(uint64_t h, const uint8_t *p, size_t n)
{
	for (size_t i = 0; i < n; ++i) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

/* Must match gfx_pbr_hash_tex() in runtime/portable/gfx/gfx_pbr_pack.c. */
static uint64_t dat_hash_tex(uint32_t w, uint32_t h, uint32_t fmt,
			     const uint8_t *data, size_t bytes)
{
	uint32_t hdr[3] = { w, h, fmt };
	uint64_t hv = 14695981039346656037ull;

	hv = dat_fnv1a(hv, (const uint8_t *)hdr, sizeof(hdr));
	if (data && bytes)
		hv = dat_fnv1a(hv, data, bytes);
	return hv ? hv : 1ull;
}

static void dat_trim8(const uint8_t *src, char out[9])
{
	int n = 0;

	for (int i = 0; i < 8; ++i) {
		unsigned char c = src[i];

		out[i] = (char)tolower(c);
		if (c && c != ' ')
			n = i + 1;
	}
	out[n] = '\0';
}

static void dat_rgb565(uint16_t c, uint8_t out[4])
{
	out[0] = (uint8_t)(((c >> 11) & 31u) * 255u / 31u);
	out[1] = (uint8_t)(((c >> 5) & 63u) * 255u / 63u);
	out[2] = (uint8_t)((c & 31u) * 255u / 31u);
	out[3] = 255u;
}

static void dat_dxt_colors(const uint8_t *b, int dxt1, uint8_t pal[4][4])
{
	uint16_t c0 = dat_rd16(b);
	uint16_t c1 = dat_rd16(b + 2);

	dat_rgb565(c0, pal[0]);
	dat_rgb565(c1, pal[1]);
	for (int k = 0; k < 3; ++k) {
		if (!dxt1 || c0 > c1) {
			pal[2][k] = (uint8_t)((2 * pal[0][k] + pal[1][k]) / 3);
			pal[3][k] = (uint8_t)((pal[0][k] + 2 * pal[1][k]) / 3);
		} else {
			pal[2][k] = (uint8_t)((pal[0][k] + pal[1][k]) / 2);
			pal[3][k] = 0;
		}
	}
	pal[2][3] = 255u;
	pal[3][3] = (uint8_t)(!dxt1 || c0 > c1 ? 255u : 0u);
}

static int dat_decode_dxt(const uint8_t *src, size_t n, int kind, uint32_t w,
			  uint32_t h, uint8_t *rgba)
{
	size_t block = kind == 1 ? 8u : 16u;
	uint32_t bw = (w + 3u) / 4u;
	uint32_t bh = (h + 3u) / 4u;

	if ((size_t)bw * bh * block > n)
		return 0;
	for (uint32_t by = 0; by < bh; ++by) {
		for (uint32_t bx = 0; bx < bw; ++bx, src += block) {
			const uint8_t *cb = kind == 1 ? src : src + 8;
			uint8_t pal[4][4], alpha[16];
			uint32_t bits;

			dat_dxt_colors(cb, kind == 1, pal);
			bits = dat_rd32(cb + 4);
			if (kind == 3) {
				for (int i = 0; i < 16; ++i) {
					unsigned int v =
						(src[i / 2] >> ((i & 1) * 4)) &
						15u;

					alpha[i] = (uint8_t)(v * 17u);
				}
			} else if (kind == 5) {
				uint8_t a[8] = { src[0], src[1] };
				uint64_t ab = 0;

				for (int i = 2; i < 8; ++i) {
					int k0, k1, den;

					if (a[0] > a[1]) {
						k0 = 8 - i;
						k1 = i - 1;
						den = 7;
					} else if (i < 6) {
						k0 = 6 - i;
						k1 = i - 1;
						den = 5;
					} else {
						a[i] = i == 6 ? 0u : 255u;
						continue;
					}
					a[i] = (uint8_t)((k0 * a[0] +
							  k1 * a[1]) /
							 den);
				}
				for (int i = 0; i < 6; ++i)
					ab |= (uint64_t)src[2 + i] << (8 * i);
				for (int i = 0; i < 16; ++i)
					alpha[i] = a[(ab >> (3 * i)) & 7u];
			}
			for (int i = 0; i < 16; ++i) {
				uint32_t x = bx * 4u + (uint32_t)(i & 3);
				uint32_t y = by * 4u + (uint32_t)(i >> 2);
				uint8_t *d;
				const uint8_t *c;

				if (x >= w || y >= h)
					continue;
				d = rgba + ((size_t)y * w + x) * 4u;
				c = pal[(bits >> (2 * i)) & 3u];
				d[0] = c[0];
				d[1] = c[1];
				d[2] = c[2];
				d[3] = kind == 1 ? c[3] : alpha[i];
			}
		}
	}
	return 1;
}

static uint8_t *dat_read_file(const char *path, size_t *out_sz)
{
	FILE *f = fopen(path, "rb");
	long sz;
	uint8_t *buf;

	*out_sz = 0;
	if (!f)
		return NULL;
	if (fseek(f, 0, SEEK_END) != 0) {
		fclose(f);
		return NULL;
	}
	sz = ftell(f);
	if (sz < 16 || sz > 64L * 1024L * 1024L) {
		fclose(f);
		return NULL;
	}
	rewind(f);
	buf = (uint8_t *)malloc((size_t)sz);
	if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
		free(buf);
		fclose(f);
		return NULL;
	}
	fclose(f);
	*out_sz = (size_t)sz;
	return buf;
}

/* Resolves an FFXI file id across ROM..ROM9 VTABLE/FTABLE pairs. */
static int dat_resolve_fid(const char *game_dir, uint32_t fid, char *out,
			   size_t cap)
{
	for (int r = 1; r <= 9; ++r) {
		char vp[768], fp[768];
		size_t vsz = 0, fsz = 0;
		uint8_t *vt, *ft;
		uint16_t x;

		if (r == 1) {
			snprintf(vp, sizeof(vp), "%s/VTABLE.DAT", game_dir);
			snprintf(fp, sizeof(fp), "%s/FTABLE.DAT", game_dir);
		} else {
			snprintf(vp, sizeof(vp), "%s/ROM%d/VTABLE%d.DAT",
				 game_dir, r, r);
			snprintf(fp, sizeof(fp), "%s/ROM%d/FTABLE%d.DAT",
				 game_dir, r, r);
		}
		vt = dat_read_file(vp, &vsz);
		if (!vt)
			continue;
		if (fid >= vsz || vt[fid] == 0) {
			free(vt);
			continue;
		}
		free(vt);
		ft = dat_read_file(fp, &fsz);
		if (!ft)
			continue;
		if ((size_t)fid * 2u + 2u > fsz) {
			free(ft);
			continue;
		}
		x = dat_rd16(ft + (size_t)fid * 2u);
		free(ft);
		if (r == 1)
			snprintf(out, cap, "%s/ROM/%u/%u.DAT", game_dir,
				 (unsigned int)(x >> 7),
				 (unsigned int)(x & 127u));
		else
			snprintf(out, cap, "%s/ROM%d/%u/%u.DAT", game_dir, r,
				 (unsigned int)(x >> 7),
				 (unsigned int)(x & 127u));
		return 1;
	}
	return 0;
}

/* Maps an FFXI zone id (1..299) to its primary zone geometry file id. */
static uint32_t dat_zone_fid(uint32_t zone_id)
{
	if (zone_id >= 1u && zone_id <= 255u)
		return 100u + zone_id;
	if (zone_id >= 256u && zone_id <= 299u)
		return 83891u + (zone_id - 256u);
	return 0u;
}

/* Inspects top-level chunks of a DAT buffer to determine archive provenance. */
static int dat_classify_buffer(const uint8_t *buf, size_t sz)
{
	int has_zone = 0, has_skel = 0, has_ui = 0;
	size_t off = 0;

	while (off + 16u <= sz) {
		uint32_t info = dat_rd32(buf + off + 4);
		unsigned int ct = info & 0x7fu;
		size_t cl = (size_t)((info >> 7) & 0x7ffffu) * 16u;

		if (cl < 16u || off + cl > sz)
			break;
		if (ct == 0x1cu || ct == 0x2eu)
			has_zone = 1;
		else if (ct == 0x2au || ct == 0x29u)
			has_skel = 1;
		else if (ct == 0x31u)
			has_ui = 1;
		off += cl;
	}
	if (has_zone)
		return DAT_PROV_ZONE;
	if (has_skel)
		return DAT_PROV_SKEL;
	if (has_ui)
		return DAT_PROV_UI;
	return DAT_PROV_OTHER;
}

/*
 * Parses one 0x20 chunk payload into a decoded RGBA8 image and exact upload
 * hash. Returns 1 on success, 0 for unsupported or truncated payloads.
 */
static int dat_parse_tex_chunk(const uint8_t *p, size_t n, int provenance,
			       const char *dat_rel, struct pbr_dat_tex *out)
{
	int32_t w, h;
	unsigned int bpp;
	const uint8_t *src;
	size_t left;
	char fcc[4] = { 0 };

	memset(out, 0, sizeof(*out));
	if (n < 57u)
		return 0;
	w = (int32_t)dat_rd32(p + 21);
	h = (int32_t)dat_rd32(p + 25);
	bpp = dat_rd16(p + 31);
	if (w <= 0 || h <= 0 || w > 4096 || h > 4096)
		return 0;
	src = p + 57;
	left = n - 57u;
	if (left >= 4u) {
		for (int i = 0; i < 4; ++i)
			fcc[i] = (char)src[3 - i];
	}
	dat_trim8(p + 1, out->category);
	dat_trim8(p + 9, out->name);
	snprintf(out->dat_rel, sizeof(out->dat_rel), "%s",
		 dat_rel ? dat_rel : "");
	out->provenance = provenance;
	out->w = (uint32_t)w;
	out->h = (uint32_t)h;

	if (left >= 12u && !memcmp(fcc, "DXT", 3) &&
	    (fcc[3] == '1' || fcc[3] == '3' || fcc[3] == '5')) {
		int kind = fcc[3] - '0';
		size_t blk = kind == 1 ? 8u : 16u;
		size_t dsz =
			(size_t)((w + 3) / 4) * (size_t)((h + 3) / 4) * blk;
		uint32_t fmt = PBR_FOURCC(fcc[0], fcc[1], fcc[2], fcc[3]);

		if (12u + dsz > left)
			return 0;
		out->rgba = (uint8_t *)malloc((size_t)w * (size_t)h * 4u);
		if (!out->rgba)
			return 0;
		if (!dat_decode_dxt(src + 12, left - 12u, kind, (uint32_t)w,
				    (uint32_t)h, out->rgba)) {
			free(out->rgba);
			out->rgba = NULL;
			return 0;
		}
		out->d3d_fmt = fmt;
		out->hash = dat_hash_tex((uint32_t)w, (uint32_t)h, fmt,
					 src + 12, dsz);
		return 1;
	}
	if (bpp == 32u && left >= (size_t)w * (size_t)h * 4u) {
		size_t px = (size_t)w * (size_t)h;

		out->rgba = (uint8_t *)malloc(px * 4u);
		if (!out->rgba)
			return 0;
		for (size_t i = 0; i < px; ++i) {
			out->rgba[i * 4u + 0] = src[i * 4u + 2];
			out->rgba[i * 4u + 1] = src[i * 4u + 1];
			out->rgba[i * 4u + 2] = src[i * 4u + 0];
			out->rgba[i * 4u + 3] = src[i * 4u + 3];
		}
		out->d3d_fmt = DAT_FMT_A8R8G8B8;
		out->hash = dat_hash_tex((uint32_t)w, (uint32_t)h,
					 DAT_FMT_A8R8G8B8, src, px * 4u);
		return 1;
	}
	return 0;
}

static void dat_tex_free(struct pbr_dat_tex *t)
{
	if (!t)
		return;
	free(t->rgba);
	memset(t, 0, sizeof(*t));
}

/*
 * Walks all 0x20 texture chunks in a DAT buffer and passes each decoded
 * texture to cb. If cb returns 0 it assumes ownership of tex->rgba; if cb
 * returns non-zero the walker frees tex->rgba immediately.
 */
static int dat_walk_textures(const uint8_t *buf, size_t sz, const char *dat_rel,
			     int (*cb)(struct pbr_dat_tex *tex, void *ctx),
			     void *ctx)
{
	int prov = dat_classify_buffer(buf, sz);
	size_t off = 0;
	int count = 0;

	while (off + 16u <= sz) {
		uint32_t info = dat_rd32(buf + off + 4);
		unsigned int ct = info & 0x7fu;
		size_t cl = (size_t)((info >> 7) & 0x7ffffu) * 16u;

		if (cl < 16u || off + cl > sz)
			break;
		if (ct == 0x20u && cl > 16u) {
			struct pbr_dat_tex tex;

			if (dat_parse_tex_chunk(buf + off + 16, cl - 16u, prov,
						dat_rel, &tex)) {
				count++;
				if (cb(&tex, ctx) != 0)
					dat_tex_free(&tex);
			}
		}
		off += cl;
	}
	return count;
}

#endif
