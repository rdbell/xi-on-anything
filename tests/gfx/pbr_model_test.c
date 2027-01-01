/*
 * Unit tests for Phase 3 model override manifest layering (gfx_pbr_pack.c)
 * and backend-neutral glTF 2.0 (.glb) skinned character / shared prop loading
 * (gfx_pbr_model.h).
 */
#define _DEFAULT_SOURCE
#include "gfx.h"
#include "gfx_pbr_pack.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define CGLTF_IMPLEMENTATION
#include "../../third_party/cgltf/cgltf.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include "gfx_pbr_model.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void wr_u32(uint8_t *p, uint32_t v)
{
	p[0] = (uint8_t)(v & 0xffu);
	p[1] = (uint8_t)((v >> 8) & 0xffu);
	p[2] = (uint8_t)((v >> 16) & 0xffu);
	p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static int write_glb(const char *path, const char *json, const uint8_t *bin,
		     size_t bin_len)
{
	size_t jlen = strlen(json);
	size_t jpad = (jlen + 3u) & ~3u;
	size_t bpad = (bin_len + 3u) & ~3u;
	size_t total = 12u + 8u + jpad + 8u + bpad;
	uint8_t hdr[12], ch[8];
	FILE *f = fopen(path, "wb");

	if (!f)
		return 0;
	wr_u32(hdr + 0, 0x46546c67u); /* "glTF" */
	wr_u32(hdr + 4, 2u);
	wr_u32(hdr + 8, (uint32_t)total);
	assert(fwrite(hdr, 1, 12, f) == 12);

	wr_u32(ch + 0, (uint32_t)jpad);
	wr_u32(ch + 4, 0x4e4f534au); /* "JSON" */
	assert(fwrite(ch, 1, 8, f) == 8);
	assert(fwrite(json, 1, jlen, f) == jlen);
	for (size_t i = jlen; i < jpad; ++i)
		fputc(' ', f);

	wr_u32(ch + 0, (uint32_t)bpad);
	wr_u32(ch + 4, 0x004e4942u); /* "BIN\0" */
	assert(fwrite(ch, 1, 8, f) == 8);
	assert(fwrite(bin, 1, bin_len, f) == bin_len);
	for (size_t i = bin_len; i < bpad; ++i)
		fputc(0, f);
	fclose(f);
	return 1;
}

static void write_text(const char *path, const char *text)
{
	FILE *f = fopen(path, "wb");

	assert(f != NULL);
	assert(fwrite(text, 1, strlen(text), f) == strlen(text));
	fclose(f);
}

static int nearf(float a, float b)
{
	return fabsf(a - b) < 1e-3f;
}

static void test_bone_name_parser(void)
{
	uint32_t b = 999u;

	assert(gfx_pbr_parse_bone_name("bone_0", &b) == 1 && b == 0u);
	assert(gfx_pbr_parse_bone_name("Bone_12", &b) == 1 && b == 12u);
	assert(gfx_pbr_parse_bone_name("b7", &b) == 1 && b == 7u);
	assert(gfx_pbr_parse_bone_name("joint-33", &b) == 1 && b == 33u);
	assert(gfx_pbr_parse_bone_name("42", &b) == 1 && b == 42u);
	assert(gfx_pbr_parse_bone_name("root", &b) == 0);
	assert(gfx_pbr_parse_bone_name("bone_256", &b) == 0);
	assert(gfx_pbr_parse_bone_name("bone_1a", &b) == 0);
	assert(gfx_pbr_parse_bone_name("", &b) == 0);
}

static void join_parts(char *out, size_t cap, const char *const *parts)
{
	size_t n = 0;

	out[0] = '\0';
	for (size_t i = 0; parts[i]; ++i) {
		size_t l = strlen(parts[i]);

		assert(n + l < cap);
		memcpy(out + n, parts[i], l);
		n += l;
	}
	out[n] = '\0';
}

/* Builds a 3-joint skinned triangle GLB with known inverse bind matrices. */
static void make_skinned_test_glb(const char *path)
{
	uint8_t bin[512];
	size_t off = 0;
	static const float pos[9] = { 1.0f, 2.0f, 3.0f, 4.0f, 2.0f,
				      3.0f, 1.0f, 5.0f, 3.0f };
	static const float nrm[9] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
				      1.0f, 0.0f, 0.0f, 1.0f };
	static const float uv[6] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f };
	static const uint8_t jts[12] = { 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0 };
	static const float wts[12] = { 0.1f, 0.5f, 0.3f, 0.1f, 0.1f, 0.5f,
				       0.3f, 0.1f, 0.1f, 0.5f, 0.3f, 0.1f };
	static const uint16_t idx[3] = { 0, 1, 2 };
	/* 3 inverse bind matrices: translate (-1,0,0), (0,-2,0), (0,0,-3). */
	float ibms[48];
	char json[2048];
	static const char *const parts[] = {
		"{\"asset\":{\"version\":\"2.0\"},",
		"\"buffers\":[{\"byteLength\":356}],",
		"\"bufferViews\":[",
		"{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},",
		"{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36},",
		"{\"buffer\":0,\"byteOffset\":72,\"byteLength\":24},",
		"{\"buffer\":0,\"byteOffset\":96,\"byteLength\":12},",
		"{\"buffer\":0,\"byteOffset\":108,\"byteLength\":48},",
		"{\"buffer\":0,\"byteOffset\":156,\"byteLength\":6},",
		"{\"buffer\":0,\"byteOffset\":164,\"byteLength\":192}],",
		"\"accessors\":[",
		"{\"bufferView\":0,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC3\"},",
		"{\"bufferView\":1,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC3\"},",
		"{\"bufferView\":2,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC2\"},",
		"{\"bufferView\":3,\"componentType\":5121,",
		"\"count\":3,\"type\":\"VEC4\"},",
		"{\"bufferView\":4,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC4\"},",
		"{\"bufferView\":5,\"componentType\":5123,",
		"\"count\":3,\"type\":\"SCALAR\"},",
		"{\"bufferView\":6,\"componentType\":5126,",
		"\"count\":3,\"type\":\"MAT4\"}],",
		"\"meshes\":[{\"primitives\":[{\"attributes\":{",
		"\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,",
		"\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],",
		"\"skins\":[{\"inverseBindMatrices\":6,\"joints\":[1,2,3]}],",
		"\"nodes\":[{\"mesh\":0,\"skin\":0},",
		"{\"name\":\"bone_2\"},{\"name\":\"bone_5\"},",
		"{\"name\":\"bone_9\"}]}",
		NULL,
	};

	memset(bin, 0, sizeof(bin));
	memset(ibms, 0, sizeof(ibms));
	for (int j = 0; j < 3; ++j) {
		float *m = ibms + j * 16;

		m[0] = m[5] = m[10] = m[15] = 1.0f;
	}
	ibms[12] = -1.0f;
	ibms[16 + 13] = -2.0f;
	ibms[32 + 14] = -3.0f;

	/*
	 * Offsets: pos=0(36), nrm=36(36), uv=72(24), jts=96(12), wts=108(48),
	 * idx=156(6->pad 164), ibms=164(192) -> total=356.
	 */
	memcpy(bin + 0, pos, sizeof(pos));
	memcpy(bin + 36, nrm, sizeof(nrm));
	memcpy(bin + 72, uv, sizeof(uv));
	memcpy(bin + 96, jts, sizeof(jts));
	memcpy(bin + 108, wts, sizeof(wts));
	memcpy(bin + 156, idx, sizeof(idx));
	memcpy(bin + 164, ibms, sizeof(ibms));
	off = 356u;

	join_parts(json, sizeof(json), parts);
	assert(write_glb(path, json, bin, off) == 1);
}

/* Builds an unskinned glTF Y-up triangle (height 2.0, Y in [0, 2]). */
static void make_prop_test_glb(const char *path)
{
	uint8_t bin[128];
	char json[1024];
	static const float pos[9] = { -1.0f, 0.0f, 0.0f, 1.0f, 0.0f,
				      0.0f,  0.0f, 2.0f, 0.0f };
	static const float uv[6] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f };
	static const uint16_t idx[3] = { 0, 1, 2 };
	static const char *const parts[] = {
		"{\"asset\":{\"version\":\"2.0\"},",
		"\"buffers\":[{\"byteLength\":68}],",
		"\"bufferViews\":[",
		"{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},",
		"{\"buffer\":0,\"byteOffset\":36,\"byteLength\":24},",
		"{\"buffer\":0,\"byteOffset\":60,\"byteLength\":6}],",
		"\"accessors\":[",
		"{\"bufferView\":0,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC3\"},",
		"{\"bufferView\":1,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC2\"},",
		"{\"bufferView\":2,\"componentType\":5123,",
		"\"count\":3,\"type\":\"SCALAR\"}],",
		"\"meshes\":[{\"primitives\":[{\"attributes\":{",
		"\"POSITION\":0,\"TEXCOORD_0\":1},\"indices\":2}]}],",
		"\"nodes\":[{\"mesh\":0}]}",
		NULL,
	};

	memset(bin, 0, sizeof(bin));
	memcpy(bin + 0, pos, sizeof(pos));
	memcpy(bin + 36, uv, sizeof(uv));
	memcpy(bin + 60, idx, sizeof(idx));
	join_parts(json, sizeof(json), parts);
	assert(write_glb(path, json, bin, 68u) == 1);
}

static void test_skinned_and_prop_loaders(const char *dir)
{
	char char_glb[512], prop_glb[512];
	struct GfxPbrModelSpec sp;
	struct GfxPbrCharData cd;
	struct GfxPbrPropData pd;

	snprintf(char_glb, sizeof(char_glb), "%s/skinned.glb", dir);
	snprintf(prop_glb, sizeof(prop_glb), "%s/prop.glb", dir);
	make_skinned_test_glb(char_glb);
	make_prop_test_glb(prop_glb);

	/* 1. Native FFXI space skinned load with joint-name bone mapping. */
	memset(&sp, 0, sizeof(sp));
	sp.kind = GFX_PBR_MODEL_CHAR;
	sp.space = GFX_PBR_SPACE_FFXI;
	sp.scale = 1.0f;
	snprintf(sp.glb_path, sizeof(sp.glb_path), "%s", char_glb);
	assert(gfx_pbr_load_char_glb(&sp, &cd) == 1);
	assert(cd.nprims == 1u);
	assert(cd.max_bone == 9u);
	assert(cd.prims[0].nverts == 3u && cd.prims[0].nidx == 3u);
	{
		const GfxCharVertex *v = &cd.prims[0].verts[0];
		uint32_t ba = v->bones & 0xffu;
		uint32_t bb = (v->bones >> 8) & 0xffu;
		/* Forward bind poses: M_5 = T(0,2,0), M_9 = T(0,0,3). */
		float rx =
			(v->a[0] + 0.0f * v->a[3]) + (v->b[0] + 0.0f * v->b[3]);
		float ry =
			(v->a[1] + 2.0f * v->a[3]) + (v->b[1] + 0.0f * v->b[3]);
		float rz =
			(v->a[2] + 0.0f * v->a[3]) + (v->b[2] + 3.0f * v->b[3]);

		assert(ba == 5u && bb == 9u);
		assert(nearf(v->a[3], 0.625f));
		assert(nearf(v->b[3], 0.375f));
		assert(nearf(rx, 1.0f) && nearf(ry, 2.0f) && nearf(rz, 3.0f));
	}
	gfx_pbr_char_data_free(&cd);

	/* 2. Explicit bone_map overrides joint names + glTF Y-up flip. */
	sp.space = GFX_PBR_SPACE_GLTF;
	sp.bone_map_len = 3u;
	sp.bone_map[0] = 10u;
	sp.bone_map[1] = 20u;
	sp.bone_map[2] = 30u;
	assert(gfx_pbr_load_char_glb(&sp, &cd) == 1);
	assert(cd.max_bone == 30u);
	assert((cd.prims[0].verts[0].bones & 0xffu) == 20u);
	assert(((cd.prims[0].verts[0].bones >> 8) & 0xffu) == 30u);
	/* Winding flipped on Y-negation: (0, 1, 2) -> (0, 2, 1). */
	assert(cd.prims[0].indices[0] == 0u && cd.prims[0].indices[1] == 2u &&
	       cd.prims[0].indices[2] == 1u);
	gfx_pbr_char_data_free(&cd);

	/* 3. Shared 3D prop GLB + fit_bounds ground alignment. */
	memset(&sp, 0, sizeof(sp));
	sp.kind = GFX_PBR_MODEL_PROP;
	sp.space = GFX_PBR_SPACE_GLTF;
	sp.scale = 1.0f;
	sp.fit_bounds = 1;
	snprintf(sp.glb_path, sizeof(sp.glb_path), "%s", prop_glb);
	assert(gfx_pbr_load_prop_glb(&sp, &pd) == 1);
	assert(pd.nprims == 1u && pd.prims[0].ntris == 1u);
	/* Y in [0, 2] flips to [-2, 0] in FFXI Y-down space. */
	assert(nearf(pd.mn[1], -2.0f) && nearf(pd.mx[1], 0.0f));
	{
		float L[16];
		float sub_c[3] = { 10.0f, -4.0f, 20.0f };
		float sub_e[3] = { 1.0f, 3.0f, 1.0f };
		/* Base (0,0,0) -> (10,-1,20), top (0,-2,0) -> (10,-7,20). */
		float bx, by, bz, tx, ty, tz;

		gfx_pbr_prop_local_matrix(&sp, pd.mn, pd.mx, sub_c, sub_e, L);
		bx = L[12];
		by = L[13];
		bz = L[14];
		tx = -2.0f * L[4] + L[12];
		ty = -2.0f * L[5] + L[13];
		tz = -2.0f * L[6] + L[14];
		assert(nearf(bx, 10.0f) && nearf(by, -1.0f) &&
		       nearf(bz, 20.0f));
		assert(nearf(tx, 10.0f) && nearf(ty, -7.0f) &&
		       nearf(tz, 20.0f));
	}
	gfx_pbr_prop_data_free(&pd);

	unlink(char_glb);
	unlink(prop_glb);
}

static void test_pack_model_manifest_and_priority(const char *dir)
{
	char p_base[512], p_hero[512], m_base[576], m_hero[576];
	char f_buf[640], list[1100];
	const struct GfxPbrModelSpec *sp;

	snprintf(p_base, sizeof(p_base), "%s/pack_base", dir);
	snprintf(p_hero, sizeof(p_hero), "%s/pack_hero", dir);
	snprintf(m_base, sizeof(m_base), "%s/models", p_base);
	snprintf(m_hero, sizeof(m_hero), "%s/models", p_hero);
	assert(mkdir(p_base, 0755) == 0);
	assert(mkdir(p_hero, 0755) == 0);
	assert(mkdir(m_base, 0755) == 0);
	assert(mkdir(m_hero, 0755) == 0);

	snprintf(f_buf, sizeof(f_buf), "%s/pack.json", p_base);
	write_text(f_buf, "{\"name\":\"base\",\"priority\":10}\n");
	snprintf(f_buf, sizeof(f_buf), "%s/pack.json", p_hero);
	write_text(f_buf, "{\"name\":\"hero\",\"priority\":50}\n");

	snprintf(f_buf, sizeof(f_buf), "%s/base_body.glb", m_base);
	make_skinned_test_glb(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/hero_body.glb", m_hero);
	make_skinned_test_glb(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/prop_aabbccddeeff0011.glb", m_base);
	make_prop_test_glb(f_buf);

	{
		char mjson[512];
		static const char *const base_parts[] = {
			"{\"models\":[{\"id\":\"base_body\",\"kind\":\"char\",",
			"\"file\":\"base_body.glb\",",
			"\"mesh_hash\":\"1111222233334444\",",
			"\"tex_hash\":\"9999000011112222\",",
			"\"race\":\"hume_f\",\"slot\":\"body\",",
			"\"look_id\":0,\"bone_map\":[2,5,9]}]}\n",
			NULL,
		};
		static const char *const hero_parts[] = {
			"{\"models\":[{\"id\":\"hero_body\",\"kind\":\"char\",",
			"\"file\":\"hero_body.glb\",",
			"\"mesh_hash\":\"1111222233334444\",",
			"\"tex_hash\":\"5555666677778888\",\"scale\":1.05}]}\n",
			NULL,
		};

		snprintf(f_buf, sizeof(f_buf), "%s/models.json", m_base);
		join_parts(mjson, sizeof(mjson), base_parts);
		write_text(f_buf, mjson);
		snprintf(f_buf, sizeof(f_buf), "%s/models.json", m_hero);
		join_parts(mjson, sizeof(mjson), hero_parts);
		write_text(f_buf, mjson);
	}

	snprintf(list, sizeof(list), "%s:%s", p_base, p_hero);
	assert(gfx_pbr_pack_init(list, 1) == 2);
	assert(gfx_pbr_pack_model_count() == 3u);

	/* Higher-priority hero pack overrides base pack on mesh_hash clash. */
	sp = gfx_pbr_pack_find_char_model(0x1111222233334444ull, 0ull);
	assert(sp != NULL && !strcmp(sp->name, "hero_body"));
	assert(nearf(sp->scale, 1.05f));

	/* Exact (mesh_hash, tex_hash) pair disambiguates shared geometry. */
	sp = gfx_pbr_pack_find_char_model(0x1111222233334444ull,
					  0x9999000011112222ull);
	assert(sp != NULL && !strcmp(sp->name, "base_body"));
	sp = gfx_pbr_pack_find_char_model(0x1111222233334444ull,
					  0x5555666677778888ull);
	assert(sp != NULL && !strcmp(sp->name, "hero_body"));

	/* Lookup by tex_hash alone also finds hero_body. */
	sp = gfx_pbr_pack_find_char_model(0ull, 0x5555666677778888ull);
	assert(sp != NULL && !strcmp(sp->name, "hero_body"));

	/* Drop-in prop_<hash>.glb auto-registered with fit_bounds=1. */
	sp = gfx_pbr_pack_find_prop_model(0ull, 0xaabbccddeeff0011ull);
	assert(sp != NULL && sp->kind == GFX_PBR_MODEL_PROP);
	assert(sp->fit_bounds == 1 && sp->space == GFX_PBR_SPACE_GLTF);

	gfx_pbr_pack_shutdown();

	snprintf(f_buf, sizeof(f_buf), "%s/pack.json", p_base);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/pack.json", p_hero);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/models.json", m_base);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/models.json", m_hero);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/base_body.glb", m_base);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/hero_body.glb", m_hero);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/prop_aabbccddeeff0011.glb", m_base);
	unlink(f_buf);
	rmdir(m_base);
	rmdir(m_hero);
	rmdir(p_base);
	rmdir(p_hero);
}

/* Builds a 2-node glTF Y-up zone GLB (1 visible mesh + 1 _collision node). */
static void make_zone_test_glb(const char *path)
{
	uint8_t bin[128];
	char json[1024];
	static const float pos[9] = { 10.0f, 4.0f,  20.0f, 12.0f, 4.0f,
				      20.0f, 10.0f, 6.0f,  20.0f };
	static const float uv[6] = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f };
	static const uint16_t idx[3] = { 0, 1, 2 };
	static const char *const parts[] = {
		"{\"asset\":{\"version\":\"2.0\"},",
		"\"buffers\":[{\"byteLength\":68}],",
		"\"bufferViews\":[",
		"{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},",
		"{\"buffer\":0,\"byteOffset\":36,\"byteLength\":24},",
		"{\"buffer\":0,\"byteOffset\":60,\"byteLength\":6}],",
		"\"accessors\":[",
		"{\"bufferView\":0,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC3\"},",
		"{\"bufferView\":1,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC2\"},",
		"{\"bufferView\":2,\"componentType\":5123,",
		"\"count\":3,\"type\":\"SCALAR\"}],",
		"\"meshes\":[{\"primitives\":[{\"attributes\":{",
		"\"POSITION\":0,\"TEXCOORD_0\":1},\"indices\":2}]}],",
		"\"nodes\":[{\"name\":\"bridge_deck\",\"mesh\":0},",
		"{\"name\":\"_collision\",\"mesh\":0}]}",
		NULL,
	};

	memset(bin, 0, sizeof(bin));
	memcpy(bin + 0, pos, sizeof(pos));
	memcpy(bin + 36, uv, sizeof(uv));
	memcpy(bin + 60, idx, sizeof(idx));
	join_parts(json, sizeof(json), parts);
	assert(write_glb(path, json, bin, 68u) == 1);
}

static void test_shared_images(const char *dir)
{
	/* A single RGBA pixel, also used for roughness and occlusion. */
	static const uint8_t png[] = {
		0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00,
		0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01,
		0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f,
		0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41,
		0x54, 0x78, 0x9c, 0x63, 0x10, 0x54, 0x32, 0x76, 0x01, 0x00,
		0x01, 0x59, 0x00, 0xab, 0x13, 0x2a, 0x25, 0xab, 0x00, 0x00,
		0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
	};
	static const char *const parts[] = {
		"{\"asset\":{\"version\":\"2.0\"},",
		"\"buffers\":[{\"byteLength\":106}],",
		"\"bufferViews\":[{\"buffer\":0,\"byteLength\":36},",
		"{\"buffer\":0,\"byteOffset\":36,\"byteLength\":70}],",
		"\"accessors\":[{\"bufferView\":0,\"componentType\":5126,",
		"\"count\":3,\"type\":\"VEC3\"}],",
		"\"images\":[{\"bufferView\":1,\"mimeType\":\"image/png\"}],",
		"\"textures\":[{\"source\":0},{\"source\":0}],",
		"\"materials\":[{\"pbrMetallicRoughness\":{",
		"\"baseColorTexture\":{\"index\":0},",
		"\"metallicRoughnessTexture\":{\"index\":1}},",
		"\"normalTexture\":{\"index\":1}},",
		"{\"pbrMetallicRoughness\":{",
		"\"baseColorTexture\":{\"index\":1},",
		"\"metallicRoughnessTexture\":{\"index\":0}},",
		"\"occlusionTexture\":{\"index\":1}},",
		"{\"occlusionTexture\":{\"index\":0}}],",
		"\"meshes\":[{\"primitives\":[",
		"{\"attributes\":{\"POSITION\":0},\"material\":0},",
		"{\"attributes\":{\"POSITION\":0},\"material\":1},",
		"{\"attributes\":{\"POSITION\":0},\"material\":2}]}],",
		"\"nodes\":[{\"mesh\":0},{\"mesh\":0}]}",
		NULL,
	};
	char json[1024];
	struct GfxPbrZoneMesh zone = { 0 };
	struct GfxPbrPropData first, second;
	struct GfxPbrPropPrim *p;
	uint8_t bin[36 + sizeof(png)] = { 0 };

	snprintf(zone.glb_path, sizeof(zone.glb_path), "%s/maps.glb", dir);
	join_parts(json, sizeof(json), parts);
	memcpy(bin + 36, png, sizeof(png));
	assert(write_glb(zone.glb_path, json, bin, sizeof(bin)));
	assert(gfx_pbr_load_zone_glb(&zone, &first));
	assert(first.nprims == 6);
	p = first.prims;
	assert(p[0].albedo && p[0].albedo == p[0].normal);
	assert(p[0].albedo == p[1].albedo && p[0].albedo == p[3].albedo);
	assert(!p[2].albedo && !p[2].normal);
	for (int i = 0; i < 3; i++)
		assert(p[i].orm && p[i].orm == p[i + 3].orm);
	assert(p[0].orm->pixels.data[0] == 255);
	assert(p[1].orm->pixels.data[0] == 17);
	assert(p[1].orm->pixels.data[1] == 34);
	assert(p[1].orm->pixels.data[3] == 255);
	assert(p[2].orm->pixels.data[1] == 255);
	assert(p[2].orm->pixels.data[2] == 0);

	assert(gfx_pbr_load_zone_glb(&zone, &second));
	assert(second.prims[0].albedo != p[0].albedo);
	gfx_pbr_prop_data_free(&first);
	assert(second.prims[0].albedo->pixels.data[0] == 17);
	assert(second.prims[0].albedo->pixels.data[3] == 68);
	gfx_pbr_prop_data_free(&second);
	unlink(zone.glb_path);
}

static void test_daylight(void)
{
	assert(gfx_lamp_daylight(-1.0f) == 0);
	assert(gfx_lamp_daylight(0.44f) == 0);
	assert(nearf(gfx_lamp_daylight(0.575f), 0.15625f));
	assert(nearf(gfx_lamp_daylight(0.71f), 0.5f));
	assert(nearf(gfx_lamp_daylight(0.845f), 0.84375f));
	assert(gfx_lamp_daylight(0.98f) == 1);
	assert(gfx_lamp_daylight(1.0f) == 1);
}

static void test_zone_layer3_loader(const char *dir)
{
	char p_z[512], z_root[576], z235[600], z250[600], f_buf[660];
	struct GfxPbrZoneCfg zc;
	struct GfxPbrPropData pd;

	snprintf(p_z, sizeof(p_z), "%s/pack_zone", dir);
	snprintf(z_root, sizeof(z_root), "%s/zones", p_z);
	snprintf(z235, sizeof(z235), "%s/235", z_root);
	snprintf(z250, sizeof(z250), "%s/250", z_root);
	assert(mkdir(p_z, 0755) == 0);
	assert(mkdir(z_root, 0755) == 0);
	assert(mkdir(z235, 0755) == 0);
	assert(mkdir(z250, 0755) == 0);

	snprintf(f_buf, sizeof(f_buf), "%s/pack.json", p_z);
	write_text(
		f_buf,
		"{\"name\":\"zone-l3\",\"version\":\"0.1\",\"priority\":40}\n");
	snprintf(f_buf, sizeof(f_buf), "%s/bridge.glb", z235);
	make_zone_test_glb(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/dropin.glb", z250);
	make_zone_test_glb(f_buf);
	{
		char zjson[1024];
		static const char *const zparts[] = {
			"{\"water_y\":8.0,\"hide_all\":false,",
			"\"tree_cutout\":\"0123456789abcdef\",",
			"\"solid_albedo\":\"fedcba9876543210\",",
			"\"no_halo\":[{\"pos\":[5,-3,22],\"range\":6,",
			"\"quadratic\":0.125},{\"pos\":[4,3,2]},",
			"{\"pos\":[1,2,3],\"range\":6,",
			"\"quadratic\":\"variable\"},",
			"{\"range\":6,\"quadratic\":0.25}],",
			"\"hide_meshes\":[\"676df391d028af78\",",
			"\"05c518a5512333cc\"],",
			"\"hide\":[{\"mesh_hash\":\"1111222233334444\",",
			"\"min\":[-10,-5,-10],\"max\":[10,5,10]}],",
			"\"meshes\":[{\"file\":\"bridge.glb\",",
			"\"space\":\"gltf\",\"world_space\":true,",
			"\"wet\":true},{\"file\":\"bridge.glb\",",
			"\"day_fade\":0.4,\"emissive\":[0.3,0.2,0.1]}],",
			"\"lights\":[{\"pos\":[-204,3,-198],\"range\":16,",
			"\"color\":[1.0,0.7,0.35]},",
			"{\"day_fade\":1,\"pos\":[-200,3,-198]},",
			"{\"pos\":[-196,3,-198],\"day_fade\":1.1}]}\n",
			NULL,
		};

		snprintf(f_buf, sizeof(f_buf), "%s/zone.json", z235);
		join_parts(zjson, sizeof(zjson), zparts);
		write_text(f_buf, zjson);
	}

	assert(gfx_pbr_pack_init(p_z, 1) == 1);
	assert(gfx_pbr_pack_load_zone(235, &zc) == 1);
	assert(zc.tree_cutout == 0x0123456789abcdefull);
	assert(zc.solid_albedo == 0xfedcba9876543210ull);
	assert(zc.no_halo.count == 2);
	{
		float pos[] = { 5.01f, -3, 22, 6 };
		float att[] = { 0, 0, 0.125f };

		assert(gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		pos[0] += 0.05f;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		pos[0] = 5;
		pos[3] = 7;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		pos[3] = 6;
		att[2] = 0.25f;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		att[2] = 0.125f;
		att[0] = 1;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
	}
	{
		float pos[] = { 1, 2, 3, 6 };
		float att[] = { 0, 0, 1.2485f };

		assert(gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		att[2] = 0.25f;
		assert(gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		att[1] = 1;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		att[1] = 0;
		att[2] = 0;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
		att[2] = -1;
		assert(!gfx_pbr_hide_halo(&zc.no_halo, pos, att));
	}
	assert(zc.has_water_y == 1 && nearf(zc.water_y, 8.0f));
	assert(zc.nhide_meshes == 2u);
	assert(zc.hide_meshes[0] == 0x676df391d028af78ull);
	assert(zc.nhides == 1u && zc.hides[0].has_box == 1);
	assert(zc.hides[0].mesh_hash == 0x1111222233334444ull);
	assert(zc.nlights == 3u && nearf(zc.lights[0].range, 16.0f));
	assert(!zc.lights[0].day_fade && zc.lights[1].day_fade);
	assert(!zc.lights[2].day_fade);
	assert(zc.nmeshes == 2u && zc.meshes[0].world_space == 1);
	assert(!zc.meshes[0].day_fade);
	assert(nearf(zc.meshes[1].day_fade, .4f));
	assert(nearf(zc.meshes[1].emissive[0], 0.3f));
	assert(zc.meshes[0].space == GFX_PBR_SPACE_GLTF);
	assert(zc.meshes[0].wet == 1);

	/* World-space load skips _collision and flips Y-up to Y-down. */
	assert(gfx_pbr_load_zone_glb(&zc.meshes[0], &pd) == 1);
	assert(pd.nprims == 1u && pd.prims[0].ntris == 1u);
	assert(nearf(pd.mn[0], 10.0f) && nearf(pd.mx[0], 12.0f));
	assert(nearf(pd.mn[1], -6.0f) && nearf(pd.mx[1], -4.0f));
	assert(nearf(pd.prims[0].wet, 1.0f));
	gfx_pbr_prop_data_free(&pd);
	gfx_pbr_zone_cfg_free(&zc);

	/* Ignore malformed overrides without losing the rest of the zone. */
	{
		char zjson[512];
		static const char *const zparts[] = {
			"{\"tree_cutout\":null,\"solid_albedo\":false,",
			"\"no_halo\":[{\"pos\":[1,2,3],\"range\":6,",
			"\"quadratic\":null},{\"pos\":[1],\"range\":6},",
			"{\"pos\":[1,2,3],\"range\":6,\"quadratic\":0},",
			"{\"pos\":[1,2,3],\"range\":6,\"quadratic\":\"bad\"},",
			"{\"pos\":[1,2,3],\"range\":{},\"quadratic\":0.1}],",
			"\"lights\":[{\"day_fade\":true,\"pos\":[1,2,3]}],",
			"\"water_y\":9.75}",
			NULL,
		};

		snprintf(f_buf, sizeof(f_buf), "%s/zone.json", z235);
		join_parts(zjson, sizeof(zjson), zparts);
		write_text(f_buf, zjson);
	}
	assert(gfx_pbr_pack_load_zone(235, &zc) == 1);
	assert(!zc.tree_cutout && !zc.solid_albedo && !zc.no_halo.count);
	assert(zc.nlights == 1 && !zc.lights[0].day_fade);
	assert(zc.has_water_y && nearf(zc.water_y, 9.75f));
	gfx_pbr_zone_cfg_free(&zc);

	/* Drop-in GLB files in zones/250 work with no zone.json. */
	assert(gfx_pbr_pack_load_zone(250, &zc) == 1);
	assert(!zc.tree_cutout);
	assert(!zc.solid_albedo);
	assert(!zc.no_halo.count);
	assert(zc.nmeshes == 1u && zc.meshes[0].world_space == 1);
	assert(!zc.meshes[0].day_fade);
	gfx_pbr_zone_cfg_free(&zc);

	gfx_pbr_pack_shutdown();

	snprintf(f_buf, sizeof(f_buf), "%s/pack.json", p_z);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/zone.json", z235);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/bridge.glb", z235);
	unlink(f_buf);
	snprintf(f_buf, sizeof(f_buf), "%s/dropin.glb", z250);
	unlink(f_buf);
	rmdir(z235);
	rmdir(z250);
	rmdir(z_root);
	rmdir(p_z);
}

int main(void)
{
	char tmpl[] = "/tmp/xi_pbr_mdl_test_XXXXXX";
	char *root = mkdtemp(tmpl);

	assert(root != NULL);
	test_bone_name_parser();
	test_skinned_and_prop_loaders(root);
	test_pack_model_manifest_and_priority(root);
	test_daylight();
	test_zone_layer3_loader(root);
	test_shared_images(root);
	rmdir(root);
	printf("pbr_model_test: PASS\n");
	return 0;
}
