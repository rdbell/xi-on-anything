/*
 * UV-faithful PBR texture synthesizer and BC7/BC5 DDS mipmap encoder.
 *
 * All functions are re-entrant and thread-safe so pbr_cook.c can cook many
 * textures in parallel across worker threads.
 */
#ifndef XI_TOOLS_PBR_SYNTH_H
#define XI_TOOLS_PBR_SYNTH_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pbr_classify.h"

static float synth_clampf(float v, float lo, float hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

static uint8_t synth_u8(float v)
{
	return (uint8_t)(synth_clampf(v, 0.0f, 1.0f) * 255.0f + 0.5f);
}

static void synth_wr32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xffu);
	p[1] = (uint8_t)((v >> 8) & 0xffu);
	p[2] = (uint8_t)((v >> 16) & 0xffu);
	p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static int synth_idx(int x, int n, int wrap)
{
	if (wrap) {
		int r = x % n;

		return r < 0 ? r + n : r;
	}
	return x < 0 ? 0 : (x >= n ? n - 1 : x);
}

/* Deterministic zero-mean surface micro-grain hash in [-1, 1]. */
static float synth_grain(uint32_t x, uint32_t y, uint64_t seed)
{
	uint64_t h = seed ^ ((uint64_t)x * 0x9e3779b185ebca87ull) ^
		     ((uint64_t)y * 0xc2b2ae3d27d4eb4full);

	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return ((float)(h & 0xffffu) / 32767.5f) - 1.0f;
}

static int synth_dilate_pixel(const float *rgb, const uint8_t *valid,
			      uint32_t w, uint32_t h, uint32_t x, uint32_t y,
			      float out[3])
{
	float sr = 0.0f, sg = 0.0f, sb = 0.0f;
	int cnt = 0;

	for (int dy = -1; dy <= 1; ++dy) {
		int ny = (int)y + dy;

		if (ny < 0 || ny >= (int)h)
			continue;
		for (int dx = -1; dx <= 1; ++dx) {
			int nx = (int)x + dx;
			size_t ni;

			if (nx < 0 || nx >= (int)w)
				continue;
			ni = (size_t)ny * w + (size_t)nx;
			if (!valid[ni])
				continue;
			sr += rgb[ni * 3u];
			sg += rgb[ni * 3u + 1u];
			sb += rgb[ni * 3u + 2u];
			cnt++;
		}
	}
	if (!cnt)
		return 0;
	out[0] = sr / (float)cnt;
	out[1] = sg / (float)cnt;
	out[2] = sb / (float)cnt;
	return 1;
}

static int synth_dilate_step(float *rgb, float *tmp, uint8_t *valid,
			     uint8_t *next_valid, uint32_t w, uint32_t h)
{
	size_t n = (size_t)w * (size_t)h;
	int changed = 0;

	memcpy(tmp, rgb, n * 3u * sizeof(float));
	memcpy(next_valid, valid, n);
	for (uint32_t y = 0; y < h; ++y) {
		for (uint32_t x = 0; x < w; ++x) {
			size_t idx = (size_t)y * w + x;
			float avg[3];

			if (valid[idx])
				continue;
			if (synth_dilate_pixel(rgb, valid, w, h, x, y, avg)) {
				tmp[idx * 3u + 0] = avg[0];
				tmp[idx * 3u + 1] = avg[1];
				tmp[idx * 3u + 2] = avg[2];
				next_valid[idx] = 1u;
				changed = 1;
			}
		}
	}
	memcpy(rgb, tmp, n * 3u * sizeof(float));
	memcpy(valid, next_valid, n);
	return changed;
}

/*
 * Pushes opaque pixel RGB into transparent cutout pixels so bicubic upscaling,
 * mipmaps, and normal gradients do not bleed edge halos.
 */
static void synth_dilate_alpha(const uint8_t *rgba, uint32_t w, uint32_t h,
			       int dilate_cutout, int leaf, float *rgb_out)
{
	size_t n = (size_t)w * (size_t)h;
	uint8_t *valid = NULL;
	uint8_t *next_valid = NULL;
	float *tmp = NULL;
	int any_valid = 0, any_empty = 0;

	for (size_t i = 0; i < n; ++i) {
		rgb_out[i * 3u + 0] = rgba[i * 4u + 0] / 255.0f;
		rgb_out[i * 3u + 1] = rgba[i * 4u + 1] / 255.0f;
		rgb_out[i * 3u + 2] = rgba[i * 4u + 2] / 255.0f;
	}
	if (!dilate_cutout)
		return;
	valid = (uint8_t *)malloc(n);
	next_valid = (uint8_t *)malloc(n);
	tmp = (float *)malloc(n * 3u * sizeof(float));
	if (!valid || !next_valid || !tmp) {
		free(valid);
		free(next_valid);
		free(tmp);
		return;
	}
	for (size_t i = 0; i < n; ++i) {
		const uint8_t *p = rgba + i * 4u;
		int dark = p[0] < 40u && p[1] < 40u && p[2] < 40u;

		valid[i] = p[3] >= 28u || (!leaf && !dark);
		any_valid |= valid[i];
		any_empty |= !valid[i];
	}
	if (any_valid && any_empty) {
		for (int iter = 0; iter < 8; ++iter) {
			if (!synth_dilate_step(rgb_out, tmp, valid, next_valid,
					       w, h))
				break;
		}
	}
	free(valid);
	free(next_valid);
	free(tmp);
}

static float synth_catmull_w(float t)
{
	float a = fabsf(t);

	if (a < 1.0f)
		return (1.5f * a - 2.5f) * a * a + 1.0f;
	if (a < 2.0f)
		return ((-0.5f * a + 2.5f) * a - 4.0f) * a + 2.0f;
	return 0.0f;
}

/* UV-faithful Catmull-Rom bicubic resample preserving exact texel centers. */
static float *synth_upscale_rgb(const float *src, uint32_t sw, uint32_t sh,
				uint32_t dw, uint32_t dh, int wrap)
{
	float *dst = (float *)malloc((size_t)dw * dh * 3u * sizeof(float));

	if (!dst)
		return NULL;
	if (sw == dw && sh == dh) {
		memcpy(dst, src, (size_t)dw * dh * 3u * sizeof(float));
		return dst;
	}
	for (uint32_t y = 0; y < dh; ++y) {
		float fy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
		int iy = (int)floorf(fy);
		float ty = fy - (float)iy;
		float wy[4];

		for (int j = 0; j < 4; ++j)
			wy[j] = synth_catmull_w((float)(j - 1) - ty);
		for (uint32_t x = 0; x < dw; ++x) {
			float fx = ((float)x + 0.5f) * (float)sw / (float)dw -
				   0.5f;
			int ix = (int)floorf(fx);
			float tx = fx - (float)ix;
			float wx[4], acc[3] = { 0, 0, 0 };
			float *dp = dst + ((size_t)y * dw + x) * 3u;

			for (int i = 0; i < 4; ++i)
				wx[i] = synth_catmull_w((float)(i - 1) - tx);
			for (int j = 0; j < 4; ++j) {
				int sy = synth_idx(iy + j - 1, (int)sh, wrap);

				for (int i = 0; i < 4; ++i) {
					int sx = synth_idx(ix + i - 1, (int)sw,
							   wrap);
					float w = wx[i] * wy[j];
					const float *sp =
						src +
						((size_t)sy * sw + sx) * 3u;

					acc[0] += sp[0] * w;
					acc[1] += sp[1] * w;
					acc[2] += sp[2] * w;
				}
			}
			dp[0] = synth_clampf(acc[0], 0.0f, 1.0f);
			dp[1] = synth_clampf(acc[1], 0.0f, 1.0f);
			dp[2] = synth_clampf(acc[2], 0.0f, 1.0f);
		}
	}
	return dst;
}

static void synth_blur_1ch(const float *src, float *dst, float *tmp, uint32_t w,
			   uint32_t h, float sigma, int wrap)
{
	int rad = (int)ceilf(sigma * 2.5f);
	float k[33];
	float sum = 0.0f;

	if (rad < 1) {
		memcpy(dst, src, (size_t)w * h * sizeof(float));
		return;
	}
	if (rad > 16)
		rad = 16;
	for (int i = -rad; i <= rad; ++i) {
		float v = expf(-(float)(i * i) / (2.0f * sigma * sigma));

		k[i + rad] = v;
		sum += v;
	}
	for (int i = 0; i <= 2 * rad; ++i)
		k[i] /= sum;
	/* Keep the inner loops contiguous, even on wrapping tiles. */
	for (uint32_t y = 0; y < h; ++y) {
		const float *row = src + (size_t)y * w;
		float *trow = tmp + (size_t)y * w;

		memset(trow, 0, w * sizeof(float));
		for (int i = -rad; i <= rad; ++i) {
			float weight = k[i + rad];
			int start = i < 0 ? -i : 0;
			int end = i > 0 ? (int)w - i : (int)w;
			int x = 0;

			for (; x < start && x < (int)w; ++x)
				trow[x] +=
					row[synth_idx(x + i, w, wrap)] * weight;
			for (; x < end; ++x)
				trow[x] += row[x + i] * weight;
			for (; x < (int)w; ++x)
				trow[x] +=
					row[synth_idx(x + i, w, wrap)] * weight;
		}
	}
	for (uint32_t y = 0; y < h; ++y) {
		float *drow = dst + (size_t)y * w;

		memset(drow, 0, w * sizeof(float));
		for (int j = -rad; j <= rad; ++j) {
			int sy = synth_idx((int)y + j, h, wrap);
			const float *row = tmp + (size_t)sy * w;

			for (uint32_t x = 0; x < w; ++x)
				drow[x] += row[x] * k[j + rad];
		}
	}
}

/* --- Fast BC4/BC5 and BC7 Mode 6 block encoders --- */

static void synth_bc4_block(const uint8_t vals[16], uint8_t out[8])
{
	uint8_t mn = 255u, mx = 0u;
	int pal[8];
	uint64_t bits = 0;

	for (int i = 0; i < 16; ++i) {
		if (vals[i] < mn)
			mn = vals[i];
		if (vals[i] > mx)
			mx = vals[i];
	}
	out[0] = mx;
	out[1] = mn;
	if (mx == mn) {
		memset(out + 2, 0, 6);
		return;
	}
	pal[0] = mx;
	pal[1] = mn;
	for (int k = 1; k <= 6; ++k)
		pal[k + 1] = ((7 - k) * mx + k * mn + 3) / 7;
	for (int i = 0; i < 16; ++i) {
		int best = 0, bd = 1000;

		for (int k = 0; k < 8; ++k) {
			int d = abs((int)vals[i] - pal[k]);

			if (d < bd) {
				bd = d;
				best = k;
			}
		}
		bits |= ((uint64_t)best) << (3 * i);
	}
	for (int b = 0; b < 6; ++b)
		out[2 + b] = (uint8_t)((bits >> (8 * b)) & 0xffu);
}

static void synth_put_bits(uint8_t out[16], int *bp, uint32_t val, int nbits)
{
	for (int i = 0; i < nbits; ++i) {
		int p = (*bp)++;

		if ((val >> i) & 1u)
			out[p >> 3] |= (uint8_t)(1u << (p & 7));
	}
}

static void synth_bc7_mode6(const uint8_t px[16][4], uint8_t out[16])
{
	static const int w4[16] = { 0,	4,  9,	13, 17, 21, 26, 30,
				    34, 38, 43, 47, 51, 55, 60, 64 };
	float mean[4] = { 0, 0, 0, 0 };
	float axis[4] = { 0.5f, 0.7f, 0.3f, 0.1f };
	float cov[4][4];
	float tmin = 1e9f, tmax = -1e9f;
	int imin = 0, imax = 0, p0, p1, bp = 0;
	uint8_t q0[4], q1[4];
	int idx[16];

	for (int i = 0; i < 16; ++i)
		for (int c = 0; c < 4; ++c)
			mean[c] += px[i][c];
	for (int c = 0; c < 4; ++c)
		mean[c] *= 0.0625f;

	memset(cov, 0, sizeof(cov));
	for (int i = 0; i < 16; ++i) {
		float d[4];

		for (int c = 0; c < 4; ++c)
			d[c] = px[i][c] - mean[c];
		for (int a = 0; a < 4; ++a)
			for (int b = 0; b < 4; ++b)
				cov[a][b] += d[a] * d[b];
	}
	for (int it = 0; it < 6; ++it) {
		float na[4] = { 0, 0, 0, 0 }, len = 0.0f;

		for (int a = 0; a < 4; ++a)
			for (int b = 0; b < 4; ++b)
				na[a] += cov[a][b] * axis[b];
		for (int a = 0; a < 4; ++a)
			len += na[a] * na[a];
		if (len < 1e-6f)
			break;
		len = sqrtf(len);
		for (int a = 0; a < 4; ++a)
			axis[a] = na[a] / len;
	}
	for (int i = 0; i < 16; ++i) {
		float t = 0.0f;

		for (int c = 0; c < 4; ++c)
			t += (px[i][c] - mean[c]) * axis[c];
		if (t < tmin) {
			tmin = t;
			imin = i;
		}
		if (t > tmax) {
			tmax = t;
			imax = i;
		}
	}
	p0 = (px[imin][0] + px[imin][1] + px[imin][2]) & 1;
	p1 = (px[imax][0] + px[imax][1] + px[imax][2]) & 1;
	for (int c = 0; c < 4; ++c) {
		q0[c] = (uint8_t)((px[imin][c] & 0xfeu) | (uint8_t)p0);
		q1[c] = (uint8_t)((px[imax][c] & 0xfeu) | (uint8_t)p1);
	}
	for (int i = 0; i < 16; ++i) {
		int best = 0, be = 1 << 30;

		for (int k = 0; k < 16; ++k) {
			int err = 0;

			for (int c = 0; c < 4; ++c) {
				int v = ((64 - w4[k]) * q0[c] + w4[k] * q1[c] +
					 32) >>
					6;
				int d = (int)px[i][c] - v;

				err += d * d;
			}
			if (err < be) {
				be = err;
				best = k;
			}
		}
		idx[i] = best;
	}
	/* Anchor pixel 0 uses 3 bits (0..7); swap endpoints if >= 8. */
	if (idx[0] >= 8) {
		int tp = p0;

		for (int c = 0; c < 4; ++c) {
			uint8_t t = q0[c];

			q0[c] = q1[c];
			q1[c] = t;
		}
		p0 = p1;
		p1 = tp;
		for (int i = 0; i < 16; ++i)
			idx[i] = 15 - idx[i];
	}
	memset(out, 0, 16);
	synth_put_bits(out, &bp, 1u << 6, 7);
	for (int c = 0; c < 4; ++c) {
		synth_put_bits(out, &bp, q0[c] >> 1, 7);
		synth_put_bits(out, &bp, q1[c] >> 1, 7);
	}
	synth_put_bits(out, &bp, (uint32_t)p0, 1);
	synth_put_bits(out, &bp, (uint32_t)p1, 1);
	synth_put_bits(out, &bp, (uint32_t)idx[0], 3);
	for (int i = 1; i < 16; ++i)
		synth_put_bits(out, &bp, (uint32_t)idx[i], 4);
}

enum synth_filter {
	MIP_AVERAGE,
	MIP_NORMAL,
	MIP_FOLIAGE,
};

/* Hidden RGB must not darken distant leaves. Keep the average mask. */
static void synth_leaf_mip(const uint8_t *p[4], uint8_t *d)
{
	unsigned int weight = p[0][3] + p[1][3] + p[2][3] + p[3][3];

	if (!weight)
		return;
	for (int c = 0; c < 3; c++) {
		unsigned int sum = 0;

		for (int i = 0; i < 4; i++)
			sum += p[i][c] * p[i][3];
		d[c] = (sum + weight / 2) / weight;
	}
}

static uint8_t *synth_mip_down(const uint8_t *src, uint32_t w, uint32_t h,
			       uint32_t *ow, uint32_t *oh,
			       enum synth_filter filter)
{
	uint32_t nw = w > 1u ? w >> 1 : 1u;
	uint32_t nh = h > 1u ? h >> 1 : 1u;
	uint8_t *dst = (uint8_t *)malloc((size_t)nw * nh * 4u);

	*ow = nw;
	*oh = nh;
	if (!dst)
		return NULL;
	for (uint32_t y = 0; y < nh; ++y) {
		for (uint32_t x = 0; x < nw; ++x) {
			uint32_t x0 = x * 2u < w ? x * 2u : w - 1u;
			uint32_t x1 = x * 2u + 1u < w ? x * 2u + 1u : w - 1u;
			uint32_t y0 = y * 2u < h ? y * 2u : h - 1u;
			uint32_t y1 = y * 2u + 1u < h ? y * 2u + 1u : h - 1u;
			const uint8_t *p[4] = {
				src + ((size_t)y0 * w + x0) * 4u,
				src + ((size_t)y0 * w + x1) * 4u,
				src + ((size_t)y1 * w + x0) * 4u,
				src + ((size_t)y1 * w + x1) * 4u,
			};
			uint8_t *d = dst + ((size_t)y * nw + x) * 4u;

			if (filter == MIP_NORMAL) {
				float nx = 0.0f, ny = 0.0f, nz = 0.0f, l;

				for (int k = 0; k < 4; ++k) {
					nx += p[k][0] / 127.5f - 1.0f;
					ny += p[k][1] / 127.5f - 1.0f;
					nz += p[k][2] / 127.5f - 1.0f;
				}
				l = sqrtf(nx * nx + ny * ny + nz * nz);
				if (l > 1e-5f) {
					nx /= l;
					ny /= l;
					nz /= l;
				} else {
					nx = 0.0f;
					ny = 0.0f;
					nz = 1.0f;
				}
				d[0] = synth_u8(nx * 0.5f + 0.5f);
				d[1] = synth_u8(ny * 0.5f + 0.5f);
				d[2] = synth_u8(nz * 0.5f + 0.5f);
				d[3] = (uint8_t)((p[0][3] + p[1][3] + p[2][3] +
						  p[3][3] + 2) /
						 4);
			} else {
				for (int c = 0; c < 4; ++c)
					d[c] = (uint8_t)((p[0][c] + p[1][c] +
							  p[2][c] + p[3][c] +
							  2) /
							 4);
				if (filter == MIP_FOLIAGE)
					synth_leaf_mip(p, d);
			}
		}
	}
	return dst;
}

static void synth_encode_dds_block(const uint8_t *cur, uint32_t mw, uint32_t mh,
				   uint32_t gx, uint32_t gy, int is_bc5,
				   uint8_t out[16])
{
	uint8_t tile[16][4];
	uint8_t rr[16], gg[16];

	for (uint32_t ty = 0; ty < 4u; ++ty) {
		uint32_t sy = gy * 4u + ty;

		if (sy >= mh)
			sy = mh - 1u;
		for (uint32_t tx = 0; tx < 4u; ++tx) {
			uint32_t sx = gx * 4u + tx;
			const uint8_t *sp;
			int k = (int)(ty * 4u + tx);

			if (sx >= mw)
				sx = mw - 1u;
			sp = cur + ((size_t)sy * mw + sx) * 4u;
			memcpy(tile[k], sp, 4);
			rr[k] = sp[0];
			gg[k] = sp[1];
		}
	}
	if (is_bc5) {
		synth_bc4_block(rr, out);
		synth_bc4_block(gg, out + 8);
	} else {
		synth_bc7_mode6(tile, out);
	}
}

static int synth_encode_dds(FILE *f, const uint8_t *rgba0, uint32_t w,
			    uint32_t h, int is_bc5, enum synth_filter filter,
			    int skip)
{
	uint32_t mips = 1u, mw, mh;
	uint8_t hdr[148];
	uint8_t *cur;

	cur = malloc((size_t)w * h * 4u);
	if (!cur)
		return 0;
	memcpy(cur, rgba0, (size_t)w * h * 4u);
	for (int i = 0; i < skip; ++i) {
		uint8_t *next = synth_mip_down(cur, w, h, &w, &h, filter);

		free(cur);
		if (!next)
			return 0;
		cur = next;
	}
	mw = w;
	mh = h;
	while ((w >> mips) || (h >> mips))
		mips++;
	if (mips > 16u)
		mips = 16u;
	memset(hdr, 0, sizeof(hdr));
	synth_wr32(hdr + 0, 0x20534444u);
	synth_wr32(hdr + 4, 124u);
	synth_wr32(hdr + 8, 0x1007u | (mips > 1u ? 0x20000u : 0u));
	synth_wr32(hdr + 12, h);
	synth_wr32(hdr + 16, w);
	synth_wr32(hdr + 28, mips);
	synth_wr32(hdr + 76, 32u);
	synth_wr32(hdr + 80, 0x4u);
	memcpy(hdr + 84, "DX10", 4);
	synth_wr32(hdr + 108, 0x401008u);
	synth_wr32(hdr + 128, is_bc5 ? 83u : 98u);
	synth_wr32(hdr + 132, 3u);
	synth_wr32(hdr + 144, 1u);

	if (fwrite(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
		free(cur);
		return 0;
	}
	for (uint32_t l = 0; l < mips; ++l) {
		uint32_t bx = (mw + 3u) / 4u, by = (mh + 3u) / 4u;
		size_t bsz = (size_t)bx * by * 16u;
		uint8_t *blk = (uint8_t *)malloc(bsz);

		if (!blk) {
			free(cur);
			return 0;
		}
		for (uint32_t gy = 0; gy < by; ++gy) {
			for (uint32_t gx = 0; gx < bx; ++gx) {
				uint8_t *dst =
					blk + ((size_t)gy * bx + gx) * 16u;

				synth_encode_dds_block(cur, mw, mh, gx, gy,
						       is_bc5, dst);
			}
		}
		if (fwrite(blk, 1, bsz, f) != bsz) {
			free(blk);
			free(cur);
			return 0;
		}
		free(blk);
		if (l + 1u < mips) {
			uint32_t nw = 1u, nh = 1u;
			uint8_t *nxt =
				synth_mip_down(cur, mw, mh, &nw, &nh, filter);

			free(cur);
			cur = nxt;
			mw = nw;
			mh = nh;
			if (!cur)
				return 0;
		} else {
			free(cur);
			cur = NULL;
		}
	}
	return 1;
}

static int synth_write_dds(const char *path, const uint8_t *rgba0, uint32_t w,
			   uint32_t h, int is_bc5, enum synth_filter filter,
			   int skip)
{
	FILE *f = fopen(path, "wb");
	int ok;

	if (!f)
		return 0;
	ok = synth_encode_dds(f, rgba0, w, h, is_bc5, filter, skip);
	return !fclose(f) && ok;
}

/* Masked masonry can have painted RGB on both sides of the mask. */
static int synth_detail_allowed(const struct pbr_class_info *ci,
				const struct pbr_dat_tex *t)
{
	return ci->cls != MAT_SKIP && !ci->is_char && !ci->dilate_cutout &&
	       ci->alpha_mode != ALPHA_SOFT && t->w <= 2048 && t->h <= 2048;
}

static int synth_masonry_preset(struct pbr_class_info *ci,
				const struct pbr_dat_tex *t,
				enum pbr_mortar mortar)
{
	struct pbr_mat_preset *pr = &ci->preset;
	uint32_t size = t->w > t->h ? t->w : t->h;

	if (!synth_detail_allowed(ci, t))
		return 0;
	if (ci->cls != MAT_COBBLE && ci->cls != MAT_STONE &&
	    ci->cls != MAT_BRICK && ci->cls != MAT_TRIM)
		return 0;
	ci->mortar = mortar;
	ci->detail = 1;
	pr->nrm_gain = 7.5f;
	pr->spec_boost = 0.85f;
	pr->wet_zone = 0.45f;
	pr->nrm_scale = 0.82f;
	pr->grain_amp = 0.024f;
	if (ci->cls == MAT_COBBLE) {
		pr->r_lo = 0.54f;
	} else {
		pr->ao_floor = mortar == MORTAR_LIGHT ? 0.76f : 0.64f;
		if (mortar == MORTAR_LIGHT && ci->cls == MAT_TRIM)
			pr->ao_floor = 0.62f;
		pr->nrm_scale = 0.83f;
	}
	/* Displaced UVs can cross into the next panel on a trim sheet. */
	pr->pom_scale = ci->tileable ?
				synth_clampf(0.95f / size, 0.002f, 0.007f) :
				0.0f;
	return 1;
}

/* Keep the stone face level until the edge of a joint. */
static float synth_joint_height(float ridge, float grit)
{
	float joint = synth_clampf((ridge - 0.10f) / 0.70f, 0, 1);

	joint *= joint * (3.0f - 2.0f * joint);
	return 0.85f - 0.56f * joint + 0.30f * grit;
}

/* Pits darken the same spots they dent. The exposed edges wear faster. */
static void synth_masonry_wear(float *rgb, float *height, float grain)
{
	float edge = *height * (1.0f - *height);
	float pit = fmaxf(-grain - 0.14f, 0.0f);
	float tint = 0.115f * grain - 0.23f * pit;

	*height += grain * (0.12f + 0.8f * edge) - 0.60f * pit;
	for (int c = 0; c < 3; ++c)
		rgb[c] += tint;
}

/*
 * A joint has a stone on either side. Compare along both axes and
 * diagonals to keep painted gradients from turning into bevels.
 */
static float synth_joint_ridge(const float *fine, int x, int y, int w, int h,
			       int step, int wrap, float sign)
{
	static const int axis[][2] = {
		{ 1, 0 },
		{ 0, 1 },
		{ 1, 1 },
		{ 1, -1 },
	};
	float mid = fine[(size_t)y * w + x];
	float ridge = 0.0f;

	for (int d = 0; d < 4; ++d) {
		int dx = axis[d][0] * step, dy = axis[d][1] * step;
		int x0 = synth_idx(x - dx, w, wrap);
		int x1 = synth_idx(x + dx, w, wrap);
		int y0 = synth_idx(y - dy, h, wrap);
		int y1 = synth_idx(y + dy, h, wrap);
		float a = sign * (mid - fine[(size_t)y0 * w + x0]);
		float b = sign * (mid - fine[(size_t)y1 * w + x1]);

		ridge = fmaxf(ridge, fminf(a, b));
	}
	return ridge;
}

/*
 * Separate narrow joints from painted shading before sharpening the tile.
 * Local contrast keeps the same bevel on both light and dark stones.
 */
static void synth_masonry_height(const struct pbr_class_info *ci, uint32_t w,
				 uint32_t h, int scale, const float *lum,
				 float *height, float *fine, float *base,
				 float *tmp)
{
	float sign = ci->mortar == MORTAR_LIGHT ? 1.0f : -1.0f;
	int wrap = ci->tileable;
	int step = 3 * scale;

	synth_blur_1ch(lum, fine, tmp, w, h, 0.7f * scale, wrap);
	synth_blur_1ch(fine, base, tmp, w, h, 1.2f * scale, wrap);
	for (int y = 0; y < (int)h; ++y) {
		for (int x = 0; x < (int)w; ++x) {
			size_t i = (size_t)y * w + x;
			float sum = 0.0f, sq = 0.0f;
			float mean, contrast, ridge, grit;

			for (int j = -2; j <= 2; ++j) {
				int sy = synth_idx(y + j * step, h, wrap);

				for (int k = -2; k <= 2; ++k) {
					int sx = synth_idx(x + k * step, w,
							   wrap);
					float v = base[(size_t)sy * w + sx];

					sum += v;
					sq += v * v;
				}
			}
			mean = sum / 25.0f;
			contrast = sqrtf(sq / 25.0f - mean * mean + 0.0008f);
			ridge = sign * (fine[i] - mean) / contrast;
			if (ci->cls != MAT_COBBLE) {
				float peak = synth_joint_ridge(
					fine, x, y, w, h, step, wrap, sign);

				ridge = 0.35f * ridge + 0.65f * peak / contrast;
			}
			/* Pale mortar can have dark cracks. */
			if (ci->mortar == MORTAR_LIGHT && ci->cls == MAT_TRIM) {
				float line = synth_joint_ridge(
					fine, x, y, w, h, 2 * scale, wrap, -1);
				float crack = 0.68f * (line / contrast - 0.12f);

				ridge = fmaxf(ridge, crack);
			}
			grit = synth_clampf(lum[i] - fine[i], -0.1f, 0.1f);
			height[i] = synth_joint_height(ridge, grit);
			if (ci->cls != MAT_COBBLE)
				height[i] = 0.84f + 0.76f * (height[i] - 0.85f);
		}
	}
}

/* A name like "door" says little about the material or grain. */
static int synth_surface_preset(struct pbr_class_info *ci,
				const struct pbr_dat_tex *t)
{
	if (!synth_detail_allowed(ci, t) || ci->alpha_mode != ALPHA_OPAQUE)
		return 0;
	if (ci->cls != MAT_GRASS && ci->cls != MAT_DIRT &&
	    ci->cls != MAT_SAND && ci->cls != MAT_SNOW && ci->cls != MAT_ROCK &&
	    ci->cls != MAT_PLASTER)
		ci->cls = MAT_TRIM;
	ci->preset = PBR_PRESETS[ci->cls];
	ci->preset.nrm_scale = 0.72f;
	ci->preset.nrm_gain = 5.4f;
	ci->preset.ao_floor = 0.75f;
	ci->detail = 1;
	ci->surface = 1;
	return 1;
}

static int synth_detail_preset(struct pbr_class_info *ci,
			       const struct pbr_dat_tex *t,
			       enum pbr_mat_class surface)
{
	struct pbr_mat_preset *pr = &ci->preset;

	if (surface == MAT_FOLIAGE) {
		if (ci->cls == MAT_SKIP || ci->is_char ||
		    ci->alpha_mode != ALPHA_CUTOUT ||
		    strcmp(t->category, "model") || t->w > 1024 || t->h > 1024)
			return 0;
		ci->cls = MAT_FOLIAGE;
		*pr = PBR_PRESETS[MAT_FOLIAGE];
		ci->detail = 1;
		ci->surface = 1;
		ci->tileable = 0;
		pr->nrm_gain = 4.8f;
		pr->nrm_scale = 0.62f;
		pr->spec_boost = 0.24f;
		pr->ao_floor = 0.84f;
		pr->grain_amp = 0.0f;
		pr->sheen = 0.045f;
		return 1;
	}
	if (!synth_detail_allowed(ci, t))
		return 0;
	ci->cls = surface;
	*pr = PBR_PRESETS[surface];
	ci->detail = 1;
	ci->tileable = 0;
	pr->pom_scale = 0;
	pr->wet_zone = 0.35f;
	pr->ao_floor = 0.70f;
	pr->nrm_gain = 8.0f;
	pr->nrm_scale = 0.87f;
	pr->grain_amp = 0.018f;
	if (surface == MAT_TILE) {
		pr->r_lo = 0.53f;
		pr->r_hi = 0.91f;
		pr->spec_boost = 0.77f;
	}
	if (surface == MAT_CLOTH) {
		pr->nrm_gain = 4.4f;
		pr->nrm_scale = 0.67f;
	}
	return 1;
}

/* Slightly curved grain, interpolated along the length of each fiber. */
static float synth_fiber(float x, float y, uint64_t seed)
{
	float v = y / 23.0f;
	int i = (int)floorf(v);
	float b = v - i;
	float drift = 1.6f * sinf(0.033f * y + 0.007f * x);
	float u = (x + drift) * 0.55f;
	int j = (int)floorf(u);
	float a = u - j;
	float p = synth_grain(j, i, seed) * (1 - a) +
		  synth_grain(j + 1, i, seed) * a;
	float q = synth_grain(j, i + 1, seed) * (1 - a) +
		  synth_grain(j + 1, i + 1, seed) * a;

	return p + (q - p) * b;
}

/* Blend grain directions where horizontal and vertical planks meet. */
static void synth_wood_direction(const float *src, float *dir, float *tmp,
				 float *work, int w, int h, int scale)
{
	for (int y = 0; y < h; ++y) {
		int ya = synth_idx(y - scale, h, 0);
		int yb = synth_idx(y + scale, h, 0);

		for (int x = 0; x < w; ++x) {
			int xa = synth_idx(x - scale, w, 0);
			int xb = synth_idx(x + scale, w, 0);
			float du = fabsf(src[y * w + xa] - src[y * w + xb]);
			float dv = fabsf(src[ya * w + x] - src[yb * w + x]);

			work[y * w + x] = (du - dv) / (du + dv + 0.01f);
		}
	}
	synth_blur_1ch(work, dir, tmp, w, h, scale, 0);
}

static void synth_finish(const struct pbr_class_info *ci, uint64_t hash, int w,
			 int h, int scale, float *rgb, const float *lum,
			 float *height, float *b1, float *b2, float *tmp,
			 float *dir)
{
	int wood = ci->cls == MAT_WOOD;
	int canvas = ci->cls == MAT_CLOTH;
	int stone = ci->cls == MAT_STONE;
	int tile = ci->cls == MAT_TILE;
	float relief = tile ? 1.85f : (wood ? 1.40f : 0.90f);

	synth_blur_1ch(lum, b1, tmp, w, h, 0.65f * scale, ci->tileable);
	synth_blur_1ch(lum, b2, tmp, w, h, 1.50f * scale, ci->tileable);
	if (wood)
		synth_wood_direction(b1, dir, tmp, height, w, h, scale);
	for (int y = 0; y < h; ++y) {
		for (int x = 0; x < w; ++x) {
			int i = y * w + x;
			float fine = lum[i] - b1[i];
			float mid = b1[i] - b2[i];
			float bump = (mid + 0.7f * fine) * relief;
			float v = 0.46f * (fine + 0.6f * mid);
			float tint = v / (1.0f + 8.0f * fabsf(v));
			float grain = synth_grain(x, y, hash);
			float pattern = 0.0f;

			if (wood) {
				float k = synth_clampf(0.65f + dir[i], 0, 1);
				float u = synth_fiber(x, y, hash);
				float t = synth_fiber(y, x, hash ^ 0x7af1u);
				float f = t + (u - t) * k;

				pattern = 0.078f * f;
			} else if (canvas) {
				float warp = cosf(1.57079633f * x);
				float weft = cosf(1.57079633f * y);

				pattern = 0.018f * (warp + weft) +
					  0.010f * warp * weft;
			} else if (stone || tile) {
				pattern = 0.039f * synth_fiber(x, y * 5, hash);
			}
			pattern *= 0.56f;
			if (ci->cls != MAT_FOLIAGE)
				for (int c = 0; c < 3; c++)
					rgb[i * 3 + c] += tint + pattern;
			height[i] = 0.69f + 0.88f * (bump + pattern * 1.35f +
						     grain * 0.014f);
		}
	}
}

/* Wide, separable box filter for the light painted across many stones. */
static void synth_stone_light(const float *src, float *dst, float *tmp, int w,
			      int h, int radius, int wrap)
{
	for (int axis = 0; axis < 2; axis++) {
		int n = axis ? h : w;
		int stride = axis ? w : 1;
		const float *in = axis ? tmp : src;
		float *out = axis ? dst : tmp;

		for (int j = 0; j < (axis ? w : h); j++) {
			int start = axis ? j : j * w;
			double sum = 0;

			for (int i = -radius; i <= radius; i++)
				sum += in[start +
					  stride * synth_idx(i, n, wrap)];
			for (int i = 0; i < n; i++) {
				int l = synth_idx(i - radius, n, wrap);
				int r = synth_idx(i + radius + 1, n, wrap);

				out[start + i * stride] =
					sum / (2 * radius + 1);
				sum += in[start + r * stride] -
				       in[start + l * stride];
			}
		}
	}
}

/*
 * Retain the joint bevels. On flatter faces, reduce normal noise and
 * let the unresolved variation broaden the highlight instead.
 */
static void synth_stone_slopes(int w, int h, int wrap, uint8_t *normal,
			       float *rough, float *slope, float *low,
			       float *tmp)
{
	int n = w * h;

	for (int c = 0; c < 2; c++) {
		for (int i = 0; i < n; i++)
			slope[i] = normal[4 * i + c] / 255.0f - 0.5f;
		synth_blur_1ch(slope, low, tmp, w, h, 6, wrap);
		for (int i = 0; i < n; i++) {
			float v = fabsf(slope[i] - low[i]);

			rough[i] += 0.19f * fminf(4 * v, 1);
		}
		synth_blur_1ch(slope, low, tmp, w, h, 1.65f, wrap);
		for (int i = 0; i < n; i++) {
			float edge = synth_clampf(
				(fabsf(slope[i]) - 0.03f) * 5.6f, 0, 1);
			float smooth = 0.46f * low[i] + 0.18f * slope[i];
			float blend = 0.68f * (1 - edge);

			normal[4 * i + c] = synth_u8(
				0.5f + slope[i] + blend * (smooth - slope[i]));
		}
	}
}

static void synth_stone(int w, int h, int wrap, uint8_t *albedo,
			uint8_t *normal, uint8_t *orm, const float *height,
			float *lum, float *low, float *wide, float *tmp,
			float *rough)
{
	int n = w * h;
	int radius = (w < h ? w : h) / 12;
	double sum = 0;

	for (int i = 0; i < n; i++) {
		const uint8_t *p = albedo + 4 * i;

		lum[i] = (0.25f * p[0] + 0.65f * p[1] + 0.1f * p[2]) / 255;
		sum += lum[i];
	}
	synth_stone_light(lum, wide, tmp, w, h, radius, wrap);
	synth_blur_1ch(lum, low, tmp, w, h, 4, wrap);
	for (int i = 0; i < n; i++) {
		float grain = lum[i] - low[i];
		float light = synth_clampf(sum / n - wide[i], -0.1f, 0.1f);
		float lift = 0.34f * light + 0.27f * grain;
		float gain = 1 + lift / fmaxf(lum[i], 0.15f);

		for (int c = 0; c < 3; c++) {
			uint8_t *p = albedo + i * 4 + c;

			*p = synth_u8(*p * gain / 255);
		}
		rough[i] = 0.76f * fminf(13 * fabsf(grain), 1);
	}

	synth_stone_slopes(w, h, wrap, normal, rough, lum, low, tmp);
	synth_blur_1ch(rough, lum, tmp, w, h, 6, wrap);
	synth_blur_1ch(height, low, tmp, w, h, 3, wrap);
	synth_stone_light(low, wide, tmp, w, h, 24, wrap);
	for (int i = 0; i < n; i++) {
		uint8_t *p = normal + 4 * i;
		float x = p[0] / 127.5f - 1, y = p[1] / 127.5f - 1;
		float cavity = synth_clampf(3 * (wide[i] - low[i]), 0, 1);
		float face = synth_clampf(2.24f * (low[i] - 0.33f), 0, 1);
		float wear = synth_clampf(2.24f * (wide[i] - 0.33f), 0, 1);
		float r = 0.296f + lum[i] + 0.096f * (1 - wear);

		p[2] = synth_u8(0.5f +
				0.5f * sqrtf(fmaxf(0, 1 - x * x - y * y)));
		p[3] = synth_u8(0.6f * low[i] + 0.4f * height[i]);
		orm[4 * i] = synth_u8(0.92f - 0.32f * cavity + 0.06f * face);
		orm[4 * i + 1] = synth_u8(synth_clampf(r, 0.34f, 0.74f));
	}
}

/* Reflect the fine grain where trim panels do not tile. */
static int synth_mirror(int i, int n)
{
	int x = synth_idx(i, 2 * n, 1);

	return x < n ? x : 2 * n - 1 - x;
}

/*
 * Two smaller, rotated samples of the wall's own grain break up the
 * broad plaster. Keep this fine color variation out of the joint relief.
 */
static void synth_plaster(int w, int h, uint8_t *rgb, float *lum, float *band,
			  float *tmp)
{
	for (int i = 0; i < w * h; i++) {
		const uint8_t *p = rgb + 4 * i;

		lum[i] = (0.25f * p[0] + 0.65f * p[1] + 0.1f * p[2]) / 255;
	}
	synth_blur_1ch(lum, band, tmp, w, h, 4.0f, 0);
	for (int i = 0; i < w * h; i++)
		band[i] = synth_clampf(lum[i] - band[i], -0.05f, 0.05f);
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			int i = y * w + x;
			int a = synth_mirror(3 * y - x, h) * w +
				synth_mirror(3 * x + y, w);
			int b = synth_mirror(2 * y + 5 * x, h) * w +
				synth_mirror(2 * x - 5 * y, w);
			float grain = band[a] + 0.75f * band[b];
			float gain = 1.0f + 1.4f * grain;

			for (int c = 0; c < 3; c++) {
				uint8_t *p = rgb + 4 * i + c;

				*p = synth_u8(*p * gain / 255);
			}
		}
	}
}

/*
 * Synthesizes UV-faithful albedo, multi-scale normal (+ height), ORM DDS
 * files, and a .mat sidecar for one extracted FFXI texture.
 */
static int synth_cook_material(const struct pbr_dat_tex *t,
			       const struct pbr_class_info *ci,
			       const char *mats_dir, uint32_t scale,
			       const struct pbr_dat_tex *art)
{
	const struct pbr_mat_preset *pr = &ci->preset;
	uint32_t dw, dh;
	const struct pbr_dat_tex *src = art ? art : t;
	int wrap = ci->tileable;
	int compact = ci->compact && ci->cls != MAT_COBBLE;
	int leaf = ci->detail && ci->cls == MAT_FOLIAGE;
	int dilate = leaf ? !art : ci->dilate_cutout;
	enum synth_filter filter = leaf ? MIP_FOLIAGE : MIP_AVERAGE;
	int bc5 = pr->pom_scale <= 0.001f;
	size_t n;
	float *base_rgb = NULL, *up_rgb = NULL;
	float *lum = NULL, *b1 = NULL, *b2 = NULL, *tmp = NULL;
	float *height = NULL, *gx = NULL, *gy = NULL;
	uint8_t *alb_u8 = NULL, *nrm_u8 = NULL, *orm_u8 = NULL;
	char p_alb[768], p_nrm[768], p_orm[768], p_mat[768];
	int ok = 0;
	uint32_t cap = 1024u;

	if (ci->detail) {
		scale = ci->surface ? 4u : 8u;
		cap = 4096u;
	}
	while (scale > 1u && (t->w * scale > cap || t->h * scale > cap))
		scale /= 2;
	dw = t->w * scale;
	dh = t->h * scale;
	n = (size_t)dw * (size_t)dh;
	base_rgb =
		(float *)malloc((size_t)src->w * src->h * 3u * sizeof(float));
	if (!base_rgb)
		return 0;
	synth_dilate_alpha(src->rgba, src->w, src->h, dilate, leaf, base_rgb);
	up_rgb = synth_upscale_rgb(base_rgb, src->w, src->h, dw, dh, wrap);
	free(base_rgb);
	base_rgb = NULL;

	lum = (float *)malloc(n * sizeof(float));
	b1 = (float *)malloc(n * sizeof(float));
	b2 = (float *)malloc(n * sizeof(float));
	tmp = (float *)malloc(n * sizeof(float));
	height = (float *)malloc(n * sizeof(float));
	gx = (float *)calloc(n, sizeof(float));
	gy = (float *)calloc(n, sizeof(float));
	alb_u8 = (uint8_t *)malloc(n * 4u);
	nrm_u8 = (uint8_t *)malloc(n * 4u);
	orm_u8 = (uint8_t *)malloc(n * 4u);
	if (!up_rgb || !lum || !b1 || !b2 || !tmp || !height || !gx || !gy ||
	    !alb_u8 || !nrm_u8 || !orm_u8)
		goto done;

	/* Multi-scale unsharp detail + subtle tactile micro-grain on albedo. */
	for (size_t i = 0; i < n; ++i)
		lum[i] = 0.2126f * up_rgb[i * 3u] +
			 0.7152f * up_rgb[i * 3u + 1u] +
			 0.0722f * up_rgb[i * 3u + 2u];
	if (ci->mortar) {
		synth_masonry_height(ci, dw, dh, scale, lum, height, b1, b2,
				     tmp);
		if (ci->cls != MAT_COBBLE) {
			for (size_t i = 0; i < n; ++i) {
				float band = 0.65f * (lum[i] - b1[i]) +
					     0.35f * (b1[i] - b2[i]);
				float lift = (art ? 0.25f : 0.6f) * band;
				float tone;

				if (ci->mortar == MORTAR_LIGHT &&
				    ci->cls == MAT_TRIM)
					lift += 0.66f * (b1[i] - b2[i]);
				tone = lift / (1.0f + fabsf(lift) * 6.0f);
				for (int c = 0; c < 3; ++c)
					up_rgb[i * 3 + c] += tone;
			}
		}
		/* Vary the worn edges without moving the painted seams. */
		for (uint32_t y = 0; y < dh; ++y)
			for (uint32_t x = 0; x < dw; ++x)
				b1[(size_t)y * dw + x] =
					synth_grain(x, y, t->hash);
		if (ci->cls != MAT_COBBLE) {
			synth_blur_1ch(b1, b2, tmp, dw, dh, 3.6f, wrap);
			for (size_t i = 0; i < n; ++i) {
				float v = synth_clampf(14.0f * b2[i], -1, 1);
				float edge = height[i] * (1.0f - height[i]);
				float tint = 0.034f * v * (0.35f + edge);

				height[i] += tint;
				for (int c = 0; c < 3; ++c)
					up_rgb[i * 3 + c] += tint;
			}
		}
		synth_blur_1ch(b1, b2, tmp, dw, dh, 1.3f, wrap);
		for (size_t i = 0; i < n; ++i)
			synth_masonry_wear(up_rgb + i * 3u, height + i, b2[i]);
	} else if (ci->detail) {
		/* Borrow the gradient buffer for wood grain direction. */
		synth_finish(ci, t->hash, dw, dh, scale, up_rgb, lum, height,
			     b1, b2, tmp, gx);
		memset(gx, 0, n * sizeof(float));
	}
	synth_blur_1ch(lum, b1, tmp, dw, dh, 1.3f, wrap);
	synth_blur_1ch(lum, b2, tmp, dw, dh, 4.2f, wrap);
	for (uint32_t y = 0; y < dh; ++y) {
		for (uint32_t x = 0; x < dw; ++x) {
			size_t i = (size_t)y * dw + x;
			float detail = (lum[i] - b1[i]) * 0.55f +
				       (b1[i] - b2[i]) * 0.22f;
			float gr = synth_grain(x, y, t->hash) * pr->grain_amp;
			float delta = detail + gr;
			uint32_t sx = (uint32_t)((uint64_t)x * t->w / dw);
			uint32_t sy = (uint32_t)((uint64_t)y * t->h / dh);
			uint8_t a = t->rgba[((size_t)sy * t->w + sx) * 4u + 3u];

			if (ci->detail)
				height[i] = synth_clampf(height[i] + gr, 0, 1);
			for (int c = 0; c < 3; ++c) {
				float base = up_rgb[i * 3u + (size_t)c];
				float change = delta;
				float v;

				/* Preserve hue in dark leaves. */
				if (leaf)
					change *= base / (lum[i] + 0.05f);
				v = synth_clampf(base + change, 0.01f, 0.99f);

				up_rgb[i * 3u + (size_t)c] = v;
				alb_u8[i * 4u + (size_t)c] = synth_u8(v);
			}
			alb_u8[i * 4u + 3u] =
				ci->alpha_mode == ALPHA_OPAQUE ? 255u : a;
		}
	}

	/* Build detrended heightfield normalized across [2%, 98%]. */
	if (!ci->detail) {
		float maxd = (float)(dw > dh ? dw : dh);
		float macro_sig = synth_clampf(maxd * 0.05f, 4.0f, 16.0f);
		double mean = 0.0;
		uint32_t hist[256];
		float h_min = 1e9f, h_max = -1e9f, lo, hi;
		size_t acc = 0, p02 = n / 50u, p98 = n - n / 50u;
		int i02 = 0, i98 = 255;

		for (size_t i = 0; i < n; ++i)
			lum[i] = 0.2126f * up_rgb[i * 3u] +
				 0.7152f * up_rgb[i * 3u + 1u] +
				 0.0722f * up_rgb[i * 3u + 2u];
		synth_blur_1ch(lum, b1, tmp, dw, dh, macro_sig, wrap);
		for (size_t i = 0; i < n; ++i)
			mean += b1[i];
		mean /= (double)n;
		for (size_t i = 0; i < n; ++i) {
			float v = lum[i] - 0.55f * (b1[i] - (float)mean);

			height[i] = v;
			if (v < h_min)
				h_min = v;
			if (v > h_max)
				h_max = v;
		}
		memset(hist, 0, sizeof(hist));
		if (h_max - h_min > 1e-4f) {
			float inv = 255.0f / (h_max - h_min);

			for (size_t i = 0; i < n; ++i) {
				int bin = (int)((height[i] - h_min) * inv);

				if (bin < 0)
					bin = 0;
				if (bin > 255)
					bin = 255;
				hist[bin]++;
			}
			for (int k = 0; k < 256; ++k) {
				acc += hist[k];
				if (acc >= p02) {
					i02 = k;
					break;
				}
			}
			acc = 0;
			for (int k = 0; k < 256; ++k) {
				acc += hist[k];
				if (acc >= p98) {
					i98 = k;
					break;
				}
			}
		}
		lo = h_min + (h_max - h_min) * ((float)i02 / 255.0f);
		hi = h_min + (h_max - h_min) * ((float)i98 / 255.0f);
		if (hi - lo < 0.05f)
			hi = lo + 0.05f;
		for (size_t i = 0; i < n; ++i)
			height[i] = synth_clampf((height[i] - lo) / (hi - lo),
						 0.0f, 1.0f);
	}

	/* Multi-scale Scharr gradients (fine + medium + macro bevels). */
	{
		static const float sigs[3] = { 0.7f, 2.0f, 4.8f };
		static const float weights[] = { 0.44f, 0.36f, 0.20f };
		/* Broad bevels make the whole stone look rounded. */
		static const float bevel[] = { 0.78f, 0.22f };
		const float *wts = ci->detail ? bevel : weights;
		int scales = ci->detail ? 2 : 3;

		for (int sc = 0; sc < scales; ++sc) {
			synth_blur_1ch(height, b1, tmp, dw, dh, sigs[sc], wrap);
			for (uint32_t y = 0; y < dh; ++y) {
				int ym = synth_idx((int)y - 1, (int)dh, wrap);
				int yp = synth_idx((int)y + 1, (int)dh, wrap);

				for (uint32_t x = 0; x < dw; ++x) {
					int xm = synth_idx((int)x - 1, (int)dw,
							   wrap);
					int xp = synth_idx((int)x + 1, (int)dw,
							   wrap);
					float tl = b1[(size_t)ym * dw + xm];
					float tc = b1[(size_t)ym * dw + x];
					float tr = b1[(size_t)ym * dw + xp];
					float ml = b1[(size_t)y * dw + xm];
					float mr = b1[(size_t)y * dw + xp];
					float bl = b1[(size_t)yp * dw + xm];
					float bc = b1[(size_t)yp * dw + x];
					float br = b1[(size_t)yp * dw + xp];
					float dx = (3.0f * (tr - tl) +
						    10.0f * (mr - ml) +
						    3.0f * (br - bl)) *
						   (1.0f / 32.0f);
					float dy = (3.0f * (bl - tl) +
						    10.0f * (bc - tc) +
						    3.0f * (br - tr)) *
						   (1.0f / 32.0f);
					size_t i = (size_t)y * dw + x;

					gx[i] += dx * wts[sc];
					gy[i] += dy * wts[sc];
				}
			}
		}
	}

	/* Local blur for micro-AO cavity map. */
	synth_blur_1ch(height, b2, tmp, dw, dh, 4.5f, wrap);

	for (size_t i = 0; i < n; ++i) {
		float nx = -gx[i] * pr->nrm_gain;
		float ny = gy[i] * pr->nrm_gain;
		/* Limit the slope at grazing angles on walls. */
		float nz = ci->detail && ci->cls != MAT_COBBLE ?
				   sqrtf(1.0f + (nx * nx + ny * ny) * 1.3f) :
				   1.0f;
		float invl = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz + 1e-8f);
		float hval = height[i];
		float cavity = synth_clampf((hval - b2[i]) * 1.85f + 0.72f,
					    0.0f, 1.0f);
		float ao = pr->ao_floor +
			   (1.0f - pr->ao_floor) *
				   synth_clampf(0.55f * hval + 0.45f * cavity,
						0.0f, 1.0f);
		float gmag = synth_clampf(sqrtf(gx[i] * gx[i] + gy[i] * gy[i]) *
						  4.0f,
					  0.0f, 1.0f);
		float smooth = synth_clampf(
			0.65f * hval + 0.35f * (1.0f - gmag), 0.0f, 1.0f);
		float rough =
			synth_clampf(pr->r_hi - (pr->r_hi - pr->r_lo) * smooth,
				     0.04f, 0.98f);
		float metal = 0.0f;

		if (pr->m_hi > 0.01f) {
			float r = up_rgb[i * 3u + 0];
			float g = up_rgb[i * 3u + 1u];
			float b = up_rgb[i * 3u + 2u];
			float mx = fmaxf(r, fmaxf(g, b));
			float mn = fminf(r, fminf(g, b));
			float sat = mx > 1e-4f ? (mx - mn) / mx : 0.0f;
			float mm;

			if (ci->cls == MAT_CHAR_GOLD) {
				mm = synth_clampf((lum[i] - 0.15f) * 2.2f, 0.0f,
						  1.0f);
			} else {
				float steel =
					synth_clampf((lum[i] - 0.12f) * 2.4f,
						     0.0f, 1.0f) *
					(1.0f -
					 synth_clampf((sat - 0.25f) * 2.5f,
						      0.0f, 1.0f));
				float brass =
					synth_clampf((r - b) * 3.0f, 0.0f,
						     1.0f) *
					synth_clampf((lum[i] - 0.20f) * 2.5f,
						     0.0f, 1.0f);

				mm = synth_clampf(fmaxf(steel, brass * 0.9f) *
							  (0.4f + 0.6f * hval),
						  0.0f, 1.0f);
			}
			metal = pr->m_lo + (pr->m_hi - pr->m_lo) * mm;
		}
		nrm_u8[i * 4u + 0] = synth_u8(nx * invl * 0.5f + 0.5f);
		nrm_u8[i * 4u + 1u] = synth_u8(ny * invl * 0.5f + 0.5f);
		nrm_u8[i * 4u + 2u] = synth_u8(nz * invl * 0.5f + 0.5f);
		nrm_u8[i * 4u + 3u] = synth_u8(hval);

		orm_u8[i * 4u + 0] = synth_u8(ao);
		orm_u8[i * 4u + 1u] = synth_u8(rough);
		orm_u8[i * 4u + 2u] = synth_u8(metal);
		orm_u8[i * 4u + 3u] = 255u;
	}

	if (ci->reconstruct)
		synth_stone(dw, dh, wrap, alb_u8, nrm_u8, orm_u8, height, lum,
			    b1, b2, tmp, gx);
	if (ci->reconstruct && ci->alpha_mode == ALPHA_CUTOUT)
		synth_plaster(dw, dh, alb_u8, lum, b1, tmp);

	snprintf(p_alb, sizeof(p_alb), "%s/%016llx_albedo.dds", mats_dir,
		 (unsigned long long)t->hash);
	snprintf(p_nrm, sizeof(p_nrm), "%s/%016llx_normal.dds", mats_dir,
		 (unsigned long long)t->hash);
	snprintf(p_orm, sizeof(p_orm), "%s/%016llx_orm.dds", mats_dir,
		 (unsigned long long)t->hash);
	snprintf(p_mat, sizeof(p_mat), "%s/%016llx.mat", mats_dir,
		 (unsigned long long)t->hash);

	/* POM reads height from normal.a (BC7 RGBA); others use BC5 RG. */
	if (!synth_write_dds(p_alb, alb_u8, dw, dh, 0, filter, 0) ||
	    !synth_write_dds(p_nrm, nrm_u8, dw, dh, bc5, MIP_NORMAL,
			     compact && bc5) ||
	    !synth_write_dds(p_orm, orm_u8, dw, dh, 0, MIP_AVERAGE,
			     compact ? 2 : 0))
		goto done;

	{
		FILE *mf = fopen(p_mat, "wb");

		if (!mf)
			goto done;
		fprintf(mf, "# %s/%s (%s, %ux%u -> %ux%u, tile %.2f/%.2f)\n",
			t->category, t->name, pr->name, t->w, t->h, dw, dh,
			ci->tile_h, ci->tile_v);
		fprintf(mf, "normal_scale=%.2f\n", pr->nrm_scale);
		fprintf(mf, "roughness_scale=1.00\n");
		fprintf(mf, "metallic_scale=1.00\n");
		fprintf(mf, "spec_boost=%.2f\n", pr->spec_boost);
		fprintf(mf, "pom_scale=%.3f\n", pr->pom_scale);
		/* Reconstructed maps already carry wear and roughness. */
		if (!ci->reconstruct && ci->mortar && pr->pom_scale > 0.001f)
			fprintf(mf, "masonry=1\n");
		fprintf(mf, "wet_zone=%.2f\n", pr->wet_zone);
		fprintf(mf, "antitile=%d\n", ci->tileable && !ci->detail);
		fprintf(mf, "keep_alpha=1\n");
		if (leaf)
			fprintf(mf, "foliage=1\n");
		if (ci->detail && !ci->mortar && ci->alpha_mode == ALPHA_OPAQUE)
			fprintf(mf, "fixed_albedo=1\n");
		fprintf(mf, "subsurface=%.2f\n", pr->subsurface);
		fprintf(mf, "sheen=%.2f\n", pr->sheen);
		fclose(mf);
	}
	ok = 1;

done:
	free(up_rgb);
	free(lum);
	free(b1);
	free(b2);
	free(tmp);
	free(height);
	free(gx);
	free(gy);
	free(alb_u8);
	free(nrm_u8);
	free(orm_u8);
	return ok;
}

#endif
