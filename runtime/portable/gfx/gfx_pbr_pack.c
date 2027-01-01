/*
 * Layered PBR override pack loader, DDS parser, and async decode queue.
 *
 * Mounts pack directories sorted by pack.json priority, indexes material hashes
 * once at startup, parses BC1-BC7/RGBA8 DDS files and PNGs on background
 * worker threads, and hands finished images to the render thread without
 * blocking frame submission.
 */
#include "gfx_pbr_pack.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <dirent.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#endif

#include <ctype.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#include "../../../third_party/stb/stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#define PBR_MAX_PACKS 128
#define PBR_QUEUE_CAP 512
#define PBR_WORKERS 2
#define PBR_FOURCC(a, b, c, d)                                          \
	((uint32_t)(a) | ((uint32_t)(b) << 8) | ((uint32_t)(c) << 16) | \
	 ((uint32_t)(d) << 24))

enum {
	SLOT_MAT = 0,
	SLOT_ALBEDO = 1,
	SLOT_NORMAL = 2,
	SLOT_ORM = 3,
	SLOT_COUNT = 4,
};

struct pbr_pack {
	char root[512];
	char name[128];
	char mats_dir[128];
	char zones_dir[128];
	char models_dir[128];
	int version;
	int priority;
	int order;
};

struct pbr_idx_ent {
	uint64_t hash, mesh;
	uint8_t mesh_slots, shared_settings;
	uint8_t pack[SLOT_COUNT];
	uint8_t rank[SLOT_COUNT];
	struct GfxPbrMatParams *settings;
};

struct pbr_model_ref {
	uint64_t hash;
	uint32_t model_id;
};

struct pbr_model_map {
	struct pbr_model_ref *ent;
	uint32_t cap;
	uint32_t used;
};

struct pbr_mutex {
#ifdef _WIN32
	CRITICAL_SECTION cs;
#else
	pthread_mutex_t mu;
#endif
};

struct pbr_cond {
#ifdef _WIN32
	CONDITION_VARIABLE cv;
#else
	pthread_cond_t cv;
#endif
};

struct pbr_thread {
#ifdef _WIN32
	HANDLE h;
#else
	pthread_t th;
#endif
};

struct pbr_dir {
#ifdef _WIN32
	HANDLE h;
	WIN32_FIND_DATAA data;
	int first;
#else
	void *d;
#endif
};

static struct {
	int init;
	int sync_mode;
	struct pbr_pack packs[PBR_MAX_PACKS];
	uint32_t npacks;
	struct pbr_idx_ent *idx;
	uint32_t idx_cap;
	uint32_t idx_used;
	int have_pairs;

	struct GfxPbrModelSpec *models;
	uint32_t nmodels;
	uint32_t capmodels;
	struct pbr_model_map char_pair;
	struct pbr_model_map char_mesh;
	struct pbr_model_map char_tex;
	struct pbr_model_map prop_pair;
	struct pbr_model_map prop_mesh;
	struct pbr_model_map prop_tex;

	struct pbr_mutex mu;
	struct pbr_cond cv_req;
	struct pbr_thread workers[PBR_WORKERS];
	int nworkers;
	int stop;

	const struct pbr_idx_ent *req_q[PBR_QUEUE_CAP];
	uint32_t req_head;
	uint32_t req_tail;
	uint32_t req_cnt;

	const struct pbr_idx_ent *inflight[PBR_QUEUE_CAP];
	uint32_t ninflight;

	struct GfxPbrLoadedMat ready_q[PBR_QUEUE_CAP];
	uint32_t ready_head;
	uint32_t ready_tail;
	uint32_t ready_cnt;
} g_pk;

#ifdef _WIN32
static LONG g_zone_id;

static void pbr_mutex_init(struct pbr_mutex *m)
{
	InitializeCriticalSection(&m->cs);
}

static void pbr_mutex_destroy(struct pbr_mutex *m)
{
	DeleteCriticalSection(&m->cs);
}

static void pbr_mutex_lock(struct pbr_mutex *m)
{
	EnterCriticalSection(&m->cs);
}

static void pbr_mutex_unlock(struct pbr_mutex *m)
{
	LeaveCriticalSection(&m->cs);
}

static void pbr_cond_init(struct pbr_cond *c)
{
	InitializeConditionVariable(&c->cv);
}

static void pbr_cond_destroy(struct pbr_cond *c)
{
	(void)c;
}

static void pbr_cond_wait(struct pbr_cond *c, struct pbr_mutex *m)
{
	SleepConditionVariableCS(&c->cv, &m->cs, INFINITE);
}

static void pbr_cond_signal(struct pbr_cond *c)
{
	WakeConditionVariable(&c->cv);
}

static void pbr_cond_broadcast(struct pbr_cond *c)
{
	WakeAllConditionVariable(&c->cv);
}

static int pbr_can_read(const char *path)
{
	return _access(path, 4) == 0;
}

static int is_dir_path(const char *path)
{
	struct _stat st;

	return _stat(path, &st) == 0 && (st.st_mode & _S_IFDIR) != 0;
}

static int is_file_path(const char *path)
{
	struct _stat st;

	return _stat(path, &st) == 0 && (st.st_mode & _S_IFREG) != 0;
}

static int pbr_dir_open(struct pbr_dir *d, const char *path)
{
	char pat[704];

	snprintf(pat, sizeof(pat), "%s\\*", path);
	d->h = FindFirstFileExA(pat, FindExInfoBasic, &d->data,
				FindExSearchNameMatch, NULL, 0);
	d->first = 1;
	return d->h != INVALID_HANDLE_VALUE;
}

static const char *pbr_dir_next(struct pbr_dir *d)
{
	if (d->first) {
		d->first = 0;
		return d->data.cFileName;
	}
	if (!FindNextFileA(d->h, &d->data))
		return NULL;
	return d->data.cFileName;
}

static void pbr_dir_close(struct pbr_dir *d)
{
	if (d->h != INVALID_HANDLE_VALUE) {
		FindClose(d->h);
		d->h = INVALID_HANDLE_VALUE;
	}
}

static int is_pack_sep(char ch)
{
	return ch == ';';
}
#else
static atomic_uint g_zone_id;

static void pbr_mutex_init(struct pbr_mutex *m)
{
	pthread_mutex_init(&m->mu, NULL);
}

static void pbr_mutex_destroy(struct pbr_mutex *m)
{
	pthread_mutex_destroy(&m->mu);
}

static void pbr_mutex_lock(struct pbr_mutex *m)
{
	pthread_mutex_lock(&m->mu);
}

static void pbr_mutex_unlock(struct pbr_mutex *m)
{
	pthread_mutex_unlock(&m->mu);
}

static void pbr_cond_init(struct pbr_cond *c)
{
	pthread_cond_init(&c->cv, NULL);
}

static void pbr_cond_destroy(struct pbr_cond *c)
{
	pthread_cond_destroy(&c->cv);
}

static void pbr_cond_wait(struct pbr_cond *c, struct pbr_mutex *m)
{
	pthread_cond_wait(&c->cv, &m->mu);
}

static void pbr_cond_signal(struct pbr_cond *c)
{
	pthread_cond_signal(&c->cv);
}

static void pbr_cond_broadcast(struct pbr_cond *c)
{
	pthread_cond_broadcast(&c->cv);
}

static int pbr_can_read(const char *path)
{
	return access(path, R_OK) == 0;
}

static int is_dir_path(const char *path)
{
	struct stat st;

	return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int is_file_path(const char *path)
{
	struct stat st;

	return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int pbr_dir_open(struct pbr_dir *d, const char *path)
{
	d->d = opendir(path);
	return d->d != NULL;
}

static const char *pbr_dir_next(struct pbr_dir *d)
{
	struct dirent *de = readdir((DIR *)d->d);

	return de ? de->d_name : NULL;
}

static void pbr_dir_close(struct pbr_dir *d)
{
	if (d->d) {
		closedir((DIR *)d->d);
		d->d = NULL;
	}
}

static int is_pack_sep(char ch)
{
	return ch == ':' || ch == ';';
}
#endif

void gfx_pbr_pack_read_env(struct GfxPbrEnvCfg *out)
{
	const char *packs = getenv("FFXI_PBR_PACKS");
	const char *dir = getenv("FFXI_PBR_DIR");
	const char *dump = getenv("FFXI_PBR_DUMP");
	const char *wy = getenv("FFXI_PBR_WATER_Y");
	const char *glob = getenv("FFXI_PBR_GLOBAL");
	const char *sync = getenv("FFXI_PBR_SYNC");
	const char *nort = getenv("FFXI_PBR_NO_RT");
	const char *vram = getenv("FFXI_PBR_VRAM_MB");

	memset(out, 0, sizeof(*out));
	out->vram_budget = 512u * 1024u * 1024u;
	if (packs && packs[0])
		out->packs = packs;
	else if (dir && dir[0])
		out->packs = dir;
	if (dump && dump[0])
		out->dump = dump;
	if (glob && glob[0]) {
		out->global_set = 1;
		out->global_val = glob[0] != '0';
	}
	if (wy && wy[0]) {
		out->has_water_y = 1;
		out->water_y = (float)atof(wy);
	}
	if (sync && sync[0] && sync[0] != '0')
		out->sync = 1;
	if (nort && nort[0] && nort[0] != '0')
		out->no_rt = 1;
	if (vram && vram[0]) {
		int mb = atoi(vram);

		out->vram_budget = mb > 0 ? (size_t)mb * 1024u * 1024u : 0u;
	}
}

static uint64_t fnv1a_bytes(uint64_t h, const uint8_t *p, size_t n)
{
	for (size_t i = 0; i < n; ++i) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

uint64_t gfx_pbr_hash_tex(uint32_t w, uint32_t h, uint32_t fmt,
			  const uint8_t *data, size_t bytes)
{
	uint32_t hdr[3] = { w, h, fmt };
	uint64_t hash = 14695981039346656037ull;

	hash = fnv1a_bytes(hash, (const uint8_t *)hdr, sizeof(hdr));
	if (data && bytes)
		hash = fnv1a_bytes(hash, data, bytes);
	return hash ? hash : 1ull;
}

static uint32_t rd_u32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
}

static uint8_t *read_file_limit(const char *path, size_t *out_sz, long limit)
{
	FILE *f = fopen(path, "rb");
	uint8_t *buf;
	long sz;

	if (!f)
		return NULL;
	if (fseek(f, 0, SEEK_END) != 0) {
		fclose(f);
		return NULL;
	}
	sz = ftell(f);
	if (sz <= 0 || sz > limit) {
		fclose(f);
		return NULL;
	}
	rewind(f);
	buf = (uint8_t *)malloc((size_t)sz + 1u);
	if (!buf) {
		fclose(f);
		return NULL;
	}
	if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
		free(buf);
		fclose(f);
		return NULL;
	}
	buf[sz] = '\0';
	fclose(f);
	*out_sz = (size_t)sz;
	return buf;
}

static uint8_t *read_whole_file(const char *path, size_t *out_sz)
{
	return read_file_limit(path, out_sz, 256L * 1024L * 1024L);
}

/* --- Minimal JSON cursor for pack.json and zone.json --- */

struct jcur {
	const char *p;
	const char *end;
};

static void jskip_ws(struct jcur *c)
{
	while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' ||
				 *c->p == '\n' || *c->p == '\r'))
		c->p++;
}

static int jmatch(struct jcur *c, char ch)
{
	jskip_ws(c);
	if (c->p < c->end && *c->p == ch) {
		c->p++;
		return 1;
	}
	return 0;
}

static int jread_str(struct jcur *c, char *out, size_t cap)
{
	size_t n = 0;

	jskip_ws(c);
	if (c->p >= c->end || *c->p != '"')
		return 0;
	c->p++;
	while (c->p < c->end && *c->p != '"') {
		char ch = *c->p++;

		if (ch == '\\') {
			if (c->p >= c->end)
				return 0;
			ch = *c->p++;
			if (ch == 'n')
				ch = '\n';
			else if (ch == 't')
				ch = '\t';
			else if (ch == 'r')
				ch = '\r';
		}
		if (out && n + 1u < cap)
			out[n++] = ch;
	}
	if (c->p >= c->end || *c->p != '"')
		return 0;
	c->p++;
	if (out && cap)
		out[n] = '\0';
	return 1;
}

static int jread_num(struct jcur *c, double *out)
{
	char *end = NULL;
	double v;

	jskip_ws(c);
	if (c->p >= c->end)
		return 0;
	if (*c->p != '-' && !isdigit((unsigned char)*c->p))
		return 0;
	v = strtod(c->p, &end);
	if (end == c->p)
		return 0;
	c->p = end;
	if (out)
		*out = v;
	return 1;
}

static int jskip_val(struct jcur *c, int depth);

static int jskip_arr(struct jcur *c, int depth)
{
	if (jmatch(c, ']'))
		return 1;
	for (;;) {
		if (!jskip_val(c, depth + 1))
			return 0;
		if (jmatch(c, ','))
			continue;
		return jmatch(c, ']');
	}
}

static int jskip_obj(struct jcur *c, int depth)
{
	if (jmatch(c, '}'))
		return 1;
	for (;;) {
		if (!jread_str(c, NULL, 0) || !jmatch(c, ':'))
			return 0;
		if (!jskip_val(c, depth + 1))
			return 0;
		if (jmatch(c, ','))
			continue;
		return jmatch(c, '}');
	}
}

static int jskip_val(struct jcur *c, int depth)
{
	if (depth > 16)
		return 0;
	jskip_ws(c);
	if (c->p >= c->end)
		return 0;
	if (*c->p == '"')
		return jread_str(c, NULL, 0);
	if (*c->p == '{') {
		c->p++;
		return jskip_obj(c, depth);
	}
	if (*c->p == '[') {
		c->p++;
		return jskip_arr(c, depth);
	}
	if (*c->p == '-' || isdigit((unsigned char)*c->p))
		return jread_num(c, NULL);
	if (c->end - c->p >= 4 && !memcmp(c->p, "true", 4)) {
		c->p += 4;
		return 1;
	}
	if (c->end - c->p >= 5 && !memcmp(c->p, "false", 5)) {
		c->p += 5;
		return 1;
	}
	if (c->end - c->p >= 4 && !memcmp(c->p, "null", 4)) {
		c->p += 4;
		return 1;
	}
	return 0;
}

static int jread_vec3(struct jcur *c, float out[3])
{
	double v[3];

	if (!jmatch(c, '['))
		return 0;
	for (int i = 0; i < 3; ++i) {
		if (!jread_num(c, &v[i]))
			return 0;
		if (i < 2 && !jmatch(c, ','))
			return 0;
	}
	if (!jmatch(c, ']'))
		return 0;
	out[0] = (float)v[0];
	out[1] = (float)v[1];
	out[2] = (float)v[2];
	return 1;
}

static int jread_bool(struct jcur *c, int *out)
{
	jskip_ws(c);
	if (c->end - c->p >= 4 && !memcmp(c->p, "true", 4)) {
		c->p += 4;
		if (out)
			*out = 1;
		return 1;
	}
	if (c->end - c->p >= 5 && !memcmp(c->p, "false", 5)) {
		c->p += 5;
		if (out)
			*out = 0;
		return 1;
	}
	{
		double v = 0.0;

		if (jread_num(c, &v)) {
			if (out)
				*out = v != 0.0;
			return 1;
		}
	}
	return 0;
}

static void parse_pack_json(const char *path, struct pbr_pack *pk)
{
	size_t sz = 0;
	uint8_t *raw = read_whole_file(path, &sz);
	struct jcur c;

	if (!raw)
		return;
	c.p = (const char *)raw;
	c.end = c.p + sz;
	if (!jmatch(&c, '{')) {
		free(raw);
		return;
	}
	while (!jmatch(&c, '}')) {
		char key[64];

		if (!jread_str(&c, key, sizeof(key)) || !jmatch(&c, ':'))
			break;
		if (!strcmp(key, "name")) {
			jread_str(&c, pk->name, sizeof(pk->name));
		} else if (!strcmp(key, "materials_dir")) {
			jread_str(&c, pk->mats_dir, sizeof(pk->mats_dir));
		} else if (!strcmp(key, "zones_dir")) {
			jread_str(&c, pk->zones_dir, sizeof(pk->zones_dir));
		} else if (!strcmp(key, "models_dir")) {
			jread_str(&c, pk->models_dir, sizeof(pk->models_dir));
		} else if (!strcmp(key, "priority")) {
			double v = 0.0;

			if (jread_num(&c, &v))
				pk->priority = (int)v;
		} else if (!strcmp(key, "version")) {
			double v = 1.0;

			if (jread_num(&c, &v))
				pk->version = (int)v;
			else if (!jskip_val(&c, 0))
				break;
		} else if (!jskip_val(&c, 0)) {
			break;
		}
		if (!jmatch(&c, ',')) {
			jmatch(&c, '}');
			break;
		}
	}
	free(raw);
}

static int parse_hex64(const char *s, uint64_t *out)
{
	uint64_t v = 0;

	if (!s)
		return 0;
	for (int i = 0; i < 16; ++i) {
		unsigned char ch = (unsigned char)s[i];
		uint64_t d;

		if (ch >= '0' && ch <= '9')
			d = (uint64_t)(ch - '0');
		else if (ch >= 'a' && ch <= 'f')
			d = (uint64_t)(ch - 'a' + 10);
		else if (ch >= 'A' && ch <= 'F')
			d = (uint64_t)(ch - 'A' + 10);
		else
			return 0;
		v = (v << 4) | d;
	}
	*out = v;
	return 1;
}

static void parse_zone_hide_obj(struct jcur *c, struct GfxPbrZoneCfg *cfg)
{
	struct GfxPbrZoneHide h;
	int got_h = 0, got_mh = 0, got_mn = 0, got_mx = 0;

	memset(&h, 0, sizeof(h));
	while (!jmatch(c, '}')) {
		char key[32];

		if (!jread_str(c, key, sizeof(key)) || !jmatch(c, ':'))
			break;
		if (!strcmp(key, "hash") || !strcmp(key, "tex_hash")) {
			char hs[32];

			if (jread_str(c, hs, sizeof(hs)))
				got_h = parse_hex64(hs, &h.hash);
		} else if (!strcmp(key, "mesh_hash")) {
			char hs[32];

			if (jread_str(c, hs, sizeof(hs)))
				got_mh = parse_hex64(hs, &h.mesh_hash);
		} else if (!strcmp(key, "min")) {
			got_mn = jread_vec3(c, h.mn);
		} else if (!strcmp(key, "max")) {
			got_mx = jread_vec3(c, h.mx);
		} else if (!jskip_val(c, 1)) {
			break;
		}
		if (!jmatch(c, ',')) {
			jmatch(c, '}');
			break;
		}
	}
	h.has_box = got_mn && got_mx;
	if ((got_h || got_mh) && (h.has_box || got_mh) &&
	    cfg->nhides < GFX_PBR_MAX_HIDES)
		cfg->hides[cfg->nhides++] = h;
}

static float parse_day_fade(struct jcur *c)
{
	double value;

	if (!jread_num(c, &value)) {
		jskip_val(c, 1);
		return 0;
	}
	return value >= 0 && value <= 1 ? (float)value : 0;
}

static void parse_zone_mesh_obj(struct jcur *c, const char *zdir,
				struct GfxPbrZoneCfg *cfg)
{
	struct GfxPbrZoneMesh zm;
	char rel[256] = { 0 };

	memset(&zm, 0, sizeof(zm));
	zm.space = GFX_PBR_SPACE_GLTF;
	zm.world_space = 1;
	zm.sx_mul = 1.0f;
	zm.sz_mul = 1.0f;
	while (!jmatch(c, '}')) {
		char key[32];

		if (!jread_str(c, key, sizeof(key)) || !jmatch(c, ':'))
			break;
		if (!strcmp(key, "file") || !strcmp(key, "glb")) {
			jread_str(c, rel, sizeof(rel));
		} else if (!strcmp(key, "space")) {
			char sv[32];

			if (jread_str(c, sv, sizeof(sv)))
				zm.space = !strcmp(sv, "ffxi") ?
						   GFX_PBR_SPACE_FFXI :
						   GFX_PBR_SPACE_GLTF;
		} else if (!strcmp(key, "world_space")) {
			jread_bool(c, &zm.world_space);
		} else if (!strcmp(key, "double_sided")) {
			jread_bool(c, &zm.double_sided);
		} else if (!strcmp(key, "alpha_test")) {
			jread_bool(c, &zm.alpha_test);
		} else if (!strcmp(key, "wet")) {
			jread_bool(c, &zm.wet);
		} else if (!strcmp(key, "foliage")) {
			jread_bool(c, &zm.foliage);
		} else if (!strcmp(key, "pos")) {
			jread_vec3(c, zm.pos);
		} else if (!strcmp(key, "emissive")) {
			jread_vec3(c, zm.emissive);
		} else if (!strcmp(key, "day_fade")) {
			zm.day_fade = parse_day_fade(c);
		} else if (!strcmp(key, "height_y")) {
			double v = 0.0;

			if (jread_num(c, &v))
				zm.height_y = (float)v;
		} else if (!strcmp(key, "rot_deg")) {
			double v = 0.0;

			if (jread_num(c, &v))
				zm.rot_deg = (float)v;
		} else if (!strcmp(key, "sx")) {
			double v = 1.0;

			if (jread_num(c, &v) && v > 1e-4)
				zm.sx_mul = (float)v;
		} else if (!strcmp(key, "sz")) {
			double v = 1.0;

			if (jread_num(c, &v) && v > 1e-4)
				zm.sz_mul = (float)v;
		} else if (!jskip_val(c, 1)) {
			break;
		}
		if (!jmatch(c, ',')) {
			jmatch(c, '}');
			break;
		}
	}
	if (!rel[0] || cfg->nmeshes >= GFX_PBR_MAX_ZONE_MESHES) {
		cfg->missing_mesh = 1;
		return;
	}
	if (rel[0] == '/')
		snprintf(zm.glb_path, sizeof(zm.glb_path), "%s", rel);
	else
		snprintf(zm.glb_path, sizeof(zm.glb_path), "%s/%s", zdir, rel);
	if (is_file_path(zm.glb_path))
		cfg->meshes[cfg->nmeshes++] = zm;
	else
		cfg->missing_mesh = 1;
}

int gfx_pbr_hide_halo(const struct GfxPbrHaloMask *mask, const float pos[4],
		      const float att[3])
{
	if (!mask->count || att[0] || att[1] || !(att[2] > 0))
		return 0;
	for (uint32_t i = 0; i < mask->count; i++) {
		float x = pos[0] - mask->lights[i].pos[0];
		float y = pos[1] - mask->lights[i].pos[1];
		float z = pos[2] - mask->lights[i].pos[2];

		if (pos[3] == mask->lights[i].range &&
		    (!mask->lights[i].quadratic ||
		     att[2] == mask->lights[i].quadratic) &&
		    x * x + y * y + z * z < 0.05f * 0.05f)
			return 1;
	}
	return 0;
}

static void parse_zone_light_obj(struct jcur *c, struct GfxPbrZoneCfg *cfg,
				 int hide_halo)
{
	struct GfxPbrZoneLight l;
	int got_p = 0, variable = 0;
	double falloff = 0;

	memset(&l, 0, sizeof(l));
	l.range = hide_halo ? 0.0f : 14.0f;
	l.col[0] = 1.0f;
	l.col[1] = 0.82f;
	l.col[2] = 0.52f;
	while (!jmatch(c, '}')) {
		char key[32];
		struct jcur field;

		if (!jread_str(c, key, sizeof(key)) || !jmatch(c, ':'))
			break;
		/* A short vector must not stop the rest of the zone loading. */
		field = *c;
		if (!jskip_val(c, 1))
			break;
		if (!strcmp(key, "pos")) {
			got_p = jread_vec3(&field, l.pos);
		} else if (!strcmp(key, "color") || !strcmp(key, "col")) {
			jread_vec3(&field, l.col);
		} else if (!strcmp(key, "day_fade")) {
			l.day_fade = parse_day_fade(&field);
		} else if (hide_halo && !strcmp(key, "quadratic")) {
			char mode[16];

			falloff = 0;
			variable = jread_str(&field, mode, sizeof(mode)) &&
				   !strcmp(mode, "variable");
			if (!variable)
				jread_num(&field, &falloff);
		} else if (!strcmp(key, "range")) {
			double v = 14.0;

			if (jread_num(&field, &v) && v > 0.1)
				l.range = (float)v;
		}
		if (!jmatch(c, ',')) {
			jmatch(c, '}');
			break;
		}
	}
	if (!got_p)
		return;
	if (hide_halo) {
		struct GfxPbrHaloMask *mask = &cfg->no_halo;
		uint32_t i = mask->count;

		if (i >= GFX_PBR_MAX_ZONE_LIGHTS || !l.range)
			return;
		if (!variable && (falloff < FLT_MIN || falloff > FLT_MAX))
			return;
		memcpy(mask->lights[i].pos, l.pos, sizeof(l.pos));
		mask->lights[i].range = l.range;
		mask->lights[i].quadratic = (float)falloff;
		mask->count++;
	} else if (cfg->nlights < GFX_PBR_MAX_ZONE_LIGHTS) {
		cfg->lights[cfg->nlights++] = l;
	}
}

static void zone_add_hide_mesh(struct GfxPbrZoneCfg *cfg, uint32_t *cap,
			       uint64_t mh)
{
	if (!mh)
		return;
	if (cfg->nhide_meshes == *cap) {
		uint32_t nc = *cap ? *cap * 2u : 64u;
		uint64_t *np = (uint64_t *)realloc(cfg->hide_meshes,
						   (size_t)nc * sizeof(*np));

		if (!np)
			return;
		cfg->hide_meshes = np;
		*cap = nc;
	}
	cfg->hide_meshes[cfg->nhide_meshes++] = mh;
}

static int parse_zone_json(const char *path, const char *zdir,
			   struct GfxPbrZoneCfg *cfg, int *saw_meshes)
{
	size_t sz = 0;
	uint8_t *raw = read_whole_file(path, &sz);
	struct jcur c;
	uint32_t hm_cap = 0;

	if (!raw)
		return 0;
	c.p = (const char *)raw;
	c.end = c.p + sz;
	if (!jmatch(&c, '{')) {
		free(raw);
		return 0;
	}
	while (!jmatch(&c, '}')) {
		char key[64];

		if (!jread_str(&c, key, sizeof(key)) || !jmatch(&c, ':'))
			break;
		if (!strcmp(key, "water_y")) {
			double v = 0.0;

			if (jread_num(&c, &v)) {
				cfg->water_y = (float)v;
				cfg->has_water_y = 1;
			}
		} else if (!strcmp(key, "marsh_y")) {
			double v;

			if (jread_num(&c, &v)) {
				cfg->marsh_y = (float)v;
				cfg->has_marsh_y = 1;
			}
		} else if (!strcmp(key, "terrain_y")) {
			double v;

			if (jread_num(&c, &v)) {
				cfg->terrain_y = (float)v;
				cfg->has_terrain_y = 1;
			}
		} else if (!strcmp(key, "short_grass")) {
			jread_bool(&c, &cfg->short_grass);
		} else if (!strcmp(key, "tree_cutout") ||
			   !strcmp(key, "solid_albedo")) {
			char hash[32];
			uint64_t *out = !strcmp(key, "tree_cutout") ?
						&cfg->tree_cutout :
						&cfg->solid_albedo;

			if (!jread_str(&c, hash, sizeof(hash)))
				jskip_val(&c, 0);
			else if (strlen(hash) == 16)
				parse_hex64(hash, out);
		} else if (!strcmp(key, "marsh_grass") && jmatch(&c, '[')) {
			while (!jmatch(&c, ']')) {
				char hash[32];
				uint64_t id;

				if (!jread_str(&c, hash, sizeof(hash)))
					break;
				if (cfg->ngrass < 8 && parse_hex64(hash, &id))
					cfg->grass[cfg->ngrass++] = id;
				if (!jmatch(&c, ',')) {
					jmatch(&c, ']');
					break;
				}
			}
		} else if (!strcmp(key, "hide_all")) {
			jread_bool(&c, &cfg->hide_all);
		} else if (!strcmp(key, "hide_meshes") && jmatch(&c, '[')) {
			while (!jmatch(&c, ']')) {
				char hs[32];
				uint64_t mh = 0;

				if (jread_str(&c, hs, sizeof(hs)) &&
				    parse_hex64(hs, &mh))
					zone_add_hide_mesh(cfg, &hm_cap, mh);
				else if (!jskip_val(&c, 1))
					break;
				if (!jmatch(&c, ',')) {
					jmatch(&c, ']');
					break;
				}
			}
		} else if (!strcmp(key, "hide") && jmatch(&c, '[')) {
			while (!jmatch(&c, ']')) {
				if (jmatch(&c, '{'))
					parse_zone_hide_obj(&c, cfg);
				else if (!jskip_val(&c, 1))
					break;
				if (!jmatch(&c, ',')) {
					jmatch(&c, ']');
					break;
				}
			}
		} else if (!strcmp(key, "meshes") && jmatch(&c, '[')) {
			*saw_meshes = 1;
			while (!jmatch(&c, ']')) {
				if (jmatch(&c, '{'))
					parse_zone_mesh_obj(&c, zdir, cfg);
				else if (!jskip_val(&c, 1))
					break;
				if (!jmatch(&c, ',')) {
					jmatch(&c, ']');
					break;
				}
			}
		} else if ((!strcmp(key, "lights") ||
			    !strcmp(key, "no_halo")) &&
			   jmatch(&c, '[')) {
			int hide = !strcmp(key, "no_halo");

			while (!jmatch(&c, ']')) {
				if (jmatch(&c, '{'))
					parse_zone_light_obj(&c, cfg, hide);
				else if (!jskip_val(&c, 1))
					break;
				if (!jmatch(&c, ',')) {
					jmatch(&c, ']');
					break;
				}
			}
		} else if (!jskip_val(&c, 0)) {
			break;
		}
		if (!jmatch(&c, ',')) {
			jmatch(&c, '}');
			break;
		}
	}
	free(raw);
	return 1;
}

/* --- DDS parser (BC1, BC3, BC4, BC5, BC7, RGBA8) --- */

static enum GfxPbrFmt dds_dx10_fmt(uint32_t dxgi, uint32_t *block, int *swap_rb)
{
	*block = 0;
	*swap_rb = 0;
	switch (dxgi) {
	case 98: /* DXGI_FORMAT_BC7_UNORM */
	case 99: /* DXGI_FORMAT_BC7_UNORM_SRGB */
		*block = 16;
		return GFX_PBR_FMT_BC7;
	case 83: /* DXGI_FORMAT_BC5_UNORM */
		*block = 16;
		return GFX_PBR_FMT_BC5;
	case 80: /* DXGI_FORMAT_BC4_UNORM */
		*block = 8;
		return GFX_PBR_FMT_BC4;
	case 77: /* DXGI_FORMAT_BC3_UNORM */
	case 78: /* DXGI_FORMAT_BC3_UNORM_SRGB */
		*block = 16;
		return GFX_PBR_FMT_BC3;
	case 71: /* DXGI_FORMAT_BC1_UNORM */
	case 72: /* DXGI_FORMAT_BC1_UNORM_SRGB */
		*block = 8;
		return GFX_PBR_FMT_BC1;
	case 28: /* DXGI_FORMAT_R8G8B8A8_UNORM */
	case 29: /* DXGI_FORMAT_R8G8B8A8_UNORM_SRGB */
		return GFX_PBR_FMT_RGBA8;
	case 87: /* DXGI_FORMAT_B8G8R8A8_UNORM */
	case 91: /* DXGI_FORMAT_B8G8R8A8_UNORM_SRGB */
		*swap_rb = 1;
		return GFX_PBR_FMT_RGBA8;
	default:
		return GFX_PBR_FMT_NONE;
	}
}

static enum GfxPbrFmt dds_legacy_fmt(const uint8_t *buf, uint32_t *block,
				     int *swap_rb, int *opaque_a)
{
	uint32_t pf_flags = rd_u32(buf + 80);
	uint32_t fourcc = rd_u32(buf + 84);
	uint32_t bits = rd_u32(buf + 88);
	uint32_t rm = rd_u32(buf + 92);
	uint32_t gm = rd_u32(buf + 96);
	uint32_t bm = rd_u32(buf + 100);

	*block = 0;
	*swap_rb = 0;
	*opaque_a = 0;
	if (pf_flags & 0x4u) {
		if (fourcc == PBR_FOURCC('D', 'X', 'T', '1')) {
			*block = 8;
			return GFX_PBR_FMT_BC1;
		}
		if (fourcc == PBR_FOURCC('D', 'X', 'T', '5')) {
			*block = 16;
			return GFX_PBR_FMT_BC3;
		}
		if (fourcc == PBR_FOURCC('A', 'T', 'I', '1') ||
		    fourcc == PBR_FOURCC('B', 'C', '4', 'U')) {
			*block = 8;
			return GFX_PBR_FMT_BC4;
		}
		if (fourcc == PBR_FOURCC('A', 'T', 'I', '2') ||
		    fourcc == PBR_FOURCC('B', 'C', '5', 'U')) {
			*block = 16;
			return GFX_PBR_FMT_BC5;
		}
		return GFX_PBR_FMT_NONE;
	}
	if ((pf_flags & 0x40u) && bits == 32u) {
		*opaque_a = (pf_flags & 0x1u) == 0;
		if (rm == 0x000000ffu && gm == 0x0000ff00u && bm == 0x00ff0000u)
			return GFX_PBR_FMT_RGBA8;
		if (rm == 0x00ff0000u && gm == 0x0000ff00u &&
		    bm == 0x000000ffu) {
			*swap_rb = 1;
			return GFX_PBR_FMT_RGBA8;
		}
	}
	return GFX_PBR_FMT_NONE;
}

int gfx_pbr_parse_dds(const uint8_t *buf, size_t len, struct GfxPbrImage *out)
{
	uint32_t w, h, mips, max_mips, block = 0;
	enum GfxPbrFmt fmt;
	int swap_rb = 0, opaque_a = 0;
	size_t data_off = 128u;
	size_t total = 0;

	memset(out, 0, sizeof(*out));
	if (!buf || len < 128u)
		return 0;
	if (rd_u32(buf) != 0x20534444u || rd_u32(buf + 4) != 124u)
		return 0;
	h = rd_u32(buf + 12);
	w = rd_u32(buf + 16);
	if (!w || !h || w > 16384u || h > 16384u)
		return 0;
	mips = rd_u32(buf + 28);
	if (!mips)
		mips = 1u;
	max_mips = 1u;
	while ((w >> max_mips) || (h >> max_mips))
		max_mips++;
	if (mips > max_mips)
		mips = max_mips;
	if (mips > GFX_PBR_MAX_MIPS)
		mips = GFX_PBR_MAX_MIPS;
	if ((rd_u32(buf + 80) & 0x4u) &&
	    rd_u32(buf + 84) == PBR_FOURCC('D', 'X', '1', '0')) {
		uint32_t dxgi, dim, arr;

		if (len < 148u)
			return 0;
		dxgi = rd_u32(buf + 128);
		dim = rd_u32(buf + 132);
		arr = rd_u32(buf + 144);
		if (dim != 3u || !arr)
			return 0;
		fmt = dds_dx10_fmt(dxgi, &block, &swap_rb);
		data_off = 148u;
	} else {
		fmt = dds_legacy_fmt(buf, &block, &swap_rb, &opaque_a);
	}
	if (fmt == GFX_PBR_FMT_NONE)
		return 0;
	for (uint32_t l = 0; l < mips; ++l) {
		uint32_t mw = (w >> l) ? (w >> l) : 1u;
		uint32_t mh = (h >> l) ? (h >> l) : 1u;
		size_t sz;

		if (block)
			sz = (size_t)((mw + 3u) / 4u) *
			     (size_t)((mh + 3u) / 4u) * block;
		else
			sz = (size_t)mw * (size_t)mh * 4u;
		if (!sz || sz > len - data_off - total ||
		    total + sz > 0x7fffffffu)
			return 0;
		out->mips[l].offset = (uint32_t)total;
		out->mips[l].size = (uint32_t)sz;
		out->mips[l].w = mw;
		out->mips[l].h = mh;
		total += sz;
	}
	out->data = (uint8_t *)malloc(total);
	if (!out->data)
		return 0;
	memcpy(out->data, buf + data_off, total);
	if (fmt == GFX_PBR_FMT_RGBA8 && (swap_rb || opaque_a)) {
		for (size_t i = 0; i < total; i += 4u) {
			if (swap_rb) {
				uint8_t t = out->data[i];

				out->data[i] = out->data[i + 2];
				out->data[i + 2] = t;
			}
			if (opaque_a)
				out->data[i + 3] = 255u;
		}
	}
	out->fmt = fmt;
	out->w = w;
	out->h = h;
	out->levels = mips;
	out->data_size = total;
	out->vram_bytes = total;
	return 1;
}

static int ends_with_ci(const char *s, const char *suf)
{
	size_t ls = strlen(s);
	size_t lf = strlen(suf);

	if (ls < lf)
		return 0;
	s += ls - lf;
	for (size_t i = 0; i < lf; ++i) {
		if (tolower((unsigned char)s[i]) !=
		    tolower((unsigned char)suf[i]))
			return 0;
	}
	return 1;
}

static int finish_rgba8_stbi(unsigned char *px, int w, int h,
			     struct GfxPbrImage *out)
{
	size_t bytes;

	if (!px || w <= 0 || h <= 0) {
		if (px)
			stbi_image_free(px);
		return 0;
	}
	bytes = (size_t)w * (size_t)h * 4u;
	out->data = (uint8_t *)malloc(bytes);
	if (!out->data) {
		stbi_image_free(px);
		return 0;
	}
	memcpy(out->data, px, bytes);
	stbi_image_free(px);
	out->fmt = GFX_PBR_FMT_RGBA8;
	out->w = (uint32_t)w;
	out->h = (uint32_t)h;
	out->levels = 1u;
	out->mips[0].offset = 0;
	out->mips[0].size = (uint32_t)bytes;
	out->mips[0].w = (uint32_t)w;
	out->mips[0].h = (uint32_t)h;
	out->data_size = bytes;
	/* Account for full GPU mip chain generated on upload. */
	out->vram_bytes = bytes + bytes / 3u;
	return 1;
}

int gfx_pbr_load_image_mem(const uint8_t *buf, size_t len,
			   struct GfxPbrImage *out)
{
	int w = 0, h = 0, ch = 0;
	unsigned char *px;

	memset(out, 0, sizeof(*out));
	if (!buf || !len || len > 0x7fffffffu)
		return 0;
	px = stbi_load_from_memory(buf, (int)len, &w, &h, &ch, 4);
	return finish_rgba8_stbi(px, w, h, out);
}

int gfx_pbr_load_image_file(const char *path, struct GfxPbrImage *out)
{
	int w = 0, h = 0, ch = 0;
	unsigned char *px;

	memset(out, 0, sizeof(*out));
	if (!path || !path[0])
		return 0;
	if (ends_with_ci(path, ".dds")) {
		size_t sz = 0;
		uint8_t *raw = read_whole_file(path, &sz);
		int ok;

		if (!raw)
			return 0;
		ok = gfx_pbr_parse_dds(raw, sz, out);
		free(raw);
		return ok;
	}
	px = stbi_load(path, &w, &h, &ch, 4);
	return finish_rgba8_stbi(px, w, h, out);
}

void gfx_pbr_image_free(struct GfxPbrImage *img)
{
	if (!img)
		return;
	free(img->data);
	memset(img, 0, sizeof(*img));
}

void gfx_pbr_loaded_free(struct GfxPbrLoadedMat *m)
{
	if (!m)
		return;
	gfx_pbr_image_free(&m->albedo);
	gfx_pbr_image_free(&m->normal);
	gfx_pbr_image_free(&m->orm);
	memset(m, 0, sizeof(*m));
}

static void parse_region(struct GfxPbrMatParams *p, const char *value, int bark)
{
	float *uv = bark ? p->bark : p->canopy;
	char kind[16], tail;
	uint32_t mask = bark ? PBR_BARK | PBR_PALE | PBR_PALM :
			       PBR_SPRIG | PBR_MOSS | PBR_FROND;

	p->flags &= ~mask;
	if (sscanf(value, "%15s %f %f %f %f %c", kind, uv, uv + 1, uv + 2,
		   uv + 3, &tail) != 5)
		return;
	for (int i = 0; i < 2; i++)
		if (!(uv[i] >= 0 && uv[i] < uv[i + 2] && uv[i + 2] <= 1))
			return;
	if (bark) {
		if (!strcmp(kind, "rough"))
			p->flags |= PBR_BARK;
		else if (!strcmp(kind, "pale"))
			p->flags |= PBR_BARK | PBR_PALE;
		else if (!strcmp(kind, "palm"))
			p->flags |= PBR_BARK | PBR_PALM;
	} else if (!strcmp(kind, "sprig")) {
		p->flags |= PBR_SPRIG;
	} else if (!strcmp(kind, "moss")) {
		p->flags |= PBR_MOSS;
	} else if (!strcmp(kind, "frond")) {
		p->flags |= PBR_FROND;
	}
}

void gfx_pbr_parse_mat_file(const char *path, struct GfxPbrMatParams *p)
{
	FILE *f = fopen(path, "rb");
	char line[128];

	if (!f)
		return;
	while (fgets(line, sizeof(line), f)) {
		char *eq = strchr(line, '=');
		float v;

		if (!eq)
			continue;
		*eq++ = '\0';
		v = (float)atof(eq);
		if (!strcmp(line, "normal_scale"))
			p->nrm = v;
		else if (!strcmp(line, "roughness_scale"))
			p->rough = v;
		else if (!strcmp(line, "metallic_scale"))
			p->metal = v;
		else if (!strcmp(line, "spec_boost"))
			p->spec = v;
		else if (!strcmp(line, "pom_scale")) {
			p->pom = v;
			if (v > 0.001f)
				p->flags |= PBR_POM;
			else
				p->flags &= ~(uint32_t)PBR_POM;
		} else if (!strcmp(line, "masonry")) {
			if (v > 0.5f)
				p->flags |= PBR_MASONRY;
			else
				p->flags &= ~(uint32_t)PBR_MASONRY;
		} else if (!strcmp(line, "wet_zone")) {
			p->wet = v;
			if (v > 0.01f)
				p->flags |= PBR_WET_ZONE;
			else
				p->flags &= ~(uint32_t)PBR_WET_ZONE;
		} else if (!strcmp(line, "delit")) {
			if (v > 0.5f)
				p->flags |= PBR_DELIT;
			else
				p->flags &= ~(uint32_t)PBR_DELIT;
		} else if (!strcmp(line, "water")) {
			if (v > 0.5f)
				p->flags |= PBR_WATER;
			else
				p->flags &= ~(uint32_t)PBR_WATER;
		} else if (!strcmp(line, "foliage")) {
			if (v > 0.5f)
				p->flags |= PBR_FOLIAGE;
			else
				p->flags &= ~(uint32_t)PBR_FOLIAGE;
		} else if (!strcmp(line, "canopy")) {
			parse_region(p, eq, 0);
		} else if (!strcmp(line, "bark")) {
			parse_region(p, eq, 1);
		} else if (!strcmp(line, "reeds")) {
			if (v > 0.5f)
				p->flags |= PBR_REEDS;
			else
				p->flags &= ~(uint32_t)PBR_REEDS;
		} else if (!strcmp(line, "door_bevel_mask")) {
			if (v > 0.5f)
				p->flags |= PBR_DOOR_BEVEL_MASK;
			else
				p->flags &= ~(uint32_t)PBR_DOOR_BEVEL_MASK;
		} else if (!strcmp(line, "source_cutout")) {
			if (v > 0.5f)
				p->flags |= PBR_SOURCE_CUTOUT;
			else
				p->flags &= ~(uint32_t)PBR_SOURCE_CUTOUT;
		} else if (!strcmp(line, "painted_shade")) {
			if (v > 0.5f)
				p->flags |= PBR_PAINTED_SHADE;
			else
				p->flags &= ~(uint32_t)PBR_PAINTED_SHADE;
		} else if (!strcmp(line, "fixed_albedo")) {
			if (v > 0.5f)
				p->flags |= PBR_FIXED_ALBEDO;
			else
				p->flags &= ~(uint32_t)PBR_FIXED_ALBEDO;
		} else if (!strcmp(line, "keep_alpha")) {
			if (v > 0.5f)
				p->flags |= PBR_KEEP_ALPHA;
			else
				p->flags &= ~(uint32_t)PBR_KEEP_ALPHA;
		} else if (!strcmp(line, "antitile")) {
			if (v > 0.5f)
				p->flags |= PBR_ANTITILE;
			else
				p->flags &= ~(uint32_t)PBR_ANTITILE;
		} else if (!strcmp(line, "subsurface")) {
			p->subsurface = v;
		} else if (!strcmp(line, "sheen")) {
			p->sheen = v;
		} else if (!strcmp(line, "face_normal")) {
			p->face_normal = v >= 0 && v <= 1 ? v : 0;
		}
	}
	fclose(f);
}

/* --- Open-addressed material index --- */

static uint32_t hash_slot(uint64_t h, uint32_t cap)
{
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return (uint32_t)(h & (cap - 1u));
}

static uint64_t model_pair_key(uint64_t mesh_hash, uint64_t tex_hash)
{
	uint64_t k = mesh_hash ^ (tex_hash * 0x9e3779b97f4a7c15ull);

	return k ? k : 1ull;
}

static uint32_t material_slot(uint64_t hash, uint64_t mesh, uint32_t cap)
{
	return hash_slot(mesh ? model_pair_key(mesh, hash) : hash, cap);
}

static int idx_grow(uint32_t new_cap)
{
	struct pbr_idx_ent *nt;

	nt = (struct pbr_idx_ent *)calloc(new_cap, sizeof(*nt));
	if (!nt)
		return 0;
	for (uint32_t i = 0; i < new_cap; ++i)
		memset(nt[i].pack, 0xff, sizeof(nt[i].pack));
	for (uint32_t i = 0; i < g_pk.idx_cap; ++i) {
		if (!g_pk.idx[i].hash)
			continue;
		uint32_t s = material_slot(g_pk.idx[i].hash, g_pk.idx[i].mesh,
					   new_cap);

		while (nt[s].hash)
			s = (s + 1u) & (new_cap - 1u);
		nt[s] = g_pk.idx[i];
	}
	free(g_pk.idx);
	g_pk.idx = nt;
	g_pk.idx_cap = new_cap;
	return 1;
}

static struct pbr_idx_ent *idx_find(uint64_t h, uint64_t mesh, int create)
{
	uint32_t s;

	if (!h)
		return NULL;
	if (!g_pk.idx_cap) {
		if (!create || !idx_grow(512u))
			return NULL;
	} else if (create && (g_pk.idx_used + 1u) * 10u >= g_pk.idx_cap * 7u) {
		if (!idx_grow(g_pk.idx_cap * 2u))
			return NULL;
	}
	s = material_slot(h, mesh, g_pk.idx_cap);
	while (g_pk.idx[s].hash) {
		if (g_pk.idx[s].hash == h && g_pk.idx[s].mesh == mesh)
			return &g_pk.idx[s];
		s = (s + 1u) & (g_pk.idx_cap - 1u);
	}
	if (!create)
		return NULL;
	g_pk.idx[s].hash = h;
	g_pk.idx[s].mesh = mesh;
	if (mesh)
		g_pk.have_pairs = 1;
	memset(g_pk.idx[s].pack, 0xff, sizeof(g_pk.idx[s].pack));
	memset(g_pk.idx[s].rank, 0, sizeof(g_pk.idx[s].rank));
	g_pk.idx_used++;
	return &g_pk.idx[s];
}

static void idx_record(uint64_t h, uint64_t mesh, int slot, uint8_t pack_idx,
		       uint8_t rank)
{
	struct pbr_idx_ent *e = idx_find(h, mesh, 1);

	if (!e)
		return;
	if (e->pack[slot] == 0xffu ||
	    (e->pack[slot] == pack_idx && rank > e->rank[slot])) {
		e->pack[slot] = pack_idx;
		e->rank[slot] = rank;
	}
}

static void scan_material_dir(const char *dir, uint8_t pack_idx, int in_mats)
{
	struct pbr_dir d;
	const char *n;

	if (!pbr_dir_open(&d, dir))
		return;
	while ((n = pbr_dir_next(&d)) != NULL) {
		uint64_t h = 0, mesh = 0;
		const char *suf;
		uint8_t base = in_mats ? 2u : 0u;

		if (n[0] == '.' || strlen(n) < 20u)
			continue;
		if (!parse_hex64(n, &h))
			continue;
		suf = n + 16;
		if (*suf == '-') {
			if (!parse_hex64(suf + 1, &mesh) || !mesh)
				continue;
			suf += 17;
		}
		if (!strcmp(suf, ".mat"))
			idx_record(h, mesh, SLOT_MAT, pack_idx,
				   (uint8_t)(base + 2u));
		else if (!strcmp(suf, "_albedo.dds"))
			idx_record(h, mesh, SLOT_ALBEDO, pack_idx,
				   (uint8_t)(base + 2u));
		else if (!strcmp(suf, "_albedo.png"))
			idx_record(h, mesh, SLOT_ALBEDO, pack_idx,
				   (uint8_t)(base + 1u));
		else if (!strcmp(suf, "_normal.dds"))
			idx_record(h, mesh, SLOT_NORMAL, pack_idx,
				   (uint8_t)(base + 2u));
		else if (!strcmp(suf, "_normal.png"))
			idx_record(h, mesh, SLOT_NORMAL, pack_idx,
				   (uint8_t)(base + 1u));
		else if (!strcmp(suf, "_orm.dds"))
			idx_record(h, mesh, SLOT_ORM, pack_idx,
				   (uint8_t)(base + 2u));
		else if (!strcmp(suf, "_orm.png"))
			idx_record(h, mesh, SLOT_ORM, pack_idx,
				   (uint8_t)(base + 1u));
	}
	pbr_dir_close(&d);
}

/* Pack priority wins per slot. At equal rank prefer the exact pair. */
static void merge_pairs(void)
{
	for (uint32_t i = 0; i < g_pk.idx_cap; i++) {
		struct pbr_idx_ent *e = &g_pk.idx[i];
		struct pbr_idx_ent *base;

		if (!e->mesh)
			continue;
		base = idx_find(e->hash, 0, 0);
		for (int s = 0; s < SLOT_COUNT; s++) {
			if (base && base->pack[s] < e->pack[s]) {
				e->pack[s] = base->pack[s];
				e->rank[s] = base->rank[s];
			} else if (e->pack[s] != 0xffu) {
				e->mesh_slots |= 1u << s;
			}
		}
		if (base && e->mesh_slots &&
		    !(e->mesh_slots & (1u << SLOT_MAT)))
			base->shared_settings = 1;
	}
}

static void slot_path(const struct pbr_idx_ent *e, int slot, char *out,
		      size_t cap)
{
	static const char *const dds_suf[SLOT_COUNT] = { ".mat", "_albedo.dds",
							 "_normal.dds",
							 "_orm.dds" };
	static const char *const png_suf[SLOT_COUNT] = { ".mat", "_albedo.png",
							 "_normal.png",
							 "_orm.png" };
	uint8_t pi = e->pack[slot];
	uint8_t rk = e->rank[slot];
	const struct pbr_pack *pk;
	const char *suf;
	char key[34];

	out[0] = '\0';
	if (pi >= g_pk.npacks || !rk)
		return;
	pk = &g_pk.packs[pi];
	suf = (rk & 1u) ? png_suf[slot] : dds_suf[slot];
	if (e->mesh_slots & (1u << slot))
		snprintf(key, sizeof(key), "%016llx-%016llx",
			 (unsigned long long)e->hash,
			 (unsigned long long)e->mesh);
	else
		snprintf(key, sizeof(key), "%016llx",
			 (unsigned long long)e->hash);
	if (rk > 2u)
		snprintf(out, cap, "%s/%s/%s%s", pk->root, pk->mats_dir, key,
			 suf);
	else
		snprintf(out, cap, "%s/%s%s", pk->root, key, suf);
}

/* --- Pack mounting and priority sorting --- */

static void mount_one_pack(const char *dir)
{
	struct pbr_pack *pk;
	char jp[640];
	const char *base, *bs;

	if (g_pk.npacks >= PBR_MAX_PACKS || !is_dir_path(dir))
		return;
	pk = &g_pk.packs[g_pk.npacks];
	memset(pk, 0, sizeof(*pk));
	snprintf(pk->root, sizeof(pk->root), "%s", dir);
	base = strrchr(dir, '/');
	bs = strrchr(dir, '\\');
	if (bs && (!base || bs > base))
		base = bs;
	snprintf(pk->name, sizeof(pk->name), "%s",
		 base && base[1] ? base + 1 : dir);
	snprintf(pk->mats_dir, sizeof(pk->mats_dir), "materials");
	snprintf(pk->zones_dir, sizeof(pk->zones_dir), "zones");
	snprintf(pk->models_dir, sizeof(pk->models_dir), "models");
	pk->version = 1;
	pk->priority = 0;
	pk->order = (int)g_pk.npacks;
	snprintf(jp, sizeof(jp), "%s/pack.json", pk->root);
	if (is_file_path(jp))
		parse_pack_json(jp, pk);
	g_pk.npacks++;
}

/* --- Model override manifest and drop-in scanner --- */

static int model_map_grow(struct pbr_model_map *m, uint32_t ncap)
{
	struct pbr_model_ref *nt =
		(struct pbr_model_ref *)calloc(ncap, sizeof(*nt));

	if (!nt)
		return 0;
	for (uint32_t i = 0; i < m->cap; ++i) {
		if (!m->ent[i].hash)
			continue;
		uint32_t s = hash_slot(m->ent[i].hash, ncap);

		while (nt[s].hash)
			s = (s + 1u) & (ncap - 1u);
		nt[s] = m->ent[i];
	}
	free(m->ent);
	m->ent = nt;
	m->cap = ncap;
	return 1;
}

/* First writer wins so higher-priority packs stay on top. */
static void model_map_put(struct pbr_model_map *m, uint64_t h,
			  uint32_t model_id)
{
	uint32_t s;

	if (!h || !model_id)
		return;
	if ((m->used + 1u) * 10u >= m->cap * 7u) {
		uint32_t ncap = m->cap ? m->cap * 2u : 64u;

		if (!model_map_grow(m, ncap))
			return;
	}
	s = hash_slot(h, m->cap);
	while (m->ent[s].hash) {
		if (m->ent[s].hash == h)
			return;
		s = (s + 1u) & (m->cap - 1u);
	}
	m->ent[s].hash = h;
	m->ent[s].model_id = model_id;
	m->used++;
}

static uint32_t model_map_get(const struct pbr_model_map *m, uint64_t h)
{
	uint32_t s;

	if (!h || !m->cap)
		return 0;
	s = hash_slot(h, m->cap);
	while (m->ent[s].hash) {
		if (m->ent[s].hash == h)
			return m->ent[s].model_id;
		s = (s + 1u) & (m->cap - 1u);
	}
	return 0;
}

static void model_map_free(struct pbr_model_map *m)
{
	free(m->ent);
	memset(m, 0, sizeof(*m));
}

static void register_model_spec(const struct GfxPbrModelSpec *src)
{
	struct GfxPbrModelSpec *dst;

	if (!src || src->kind == GFX_PBR_MODEL_NONE || !src->glb_path[0] ||
	    (!src->mesh_hash && !src->tex_hash))
		return;
	if (!is_file_path(src->glb_path))
		return;
	if (g_pk.nmodels == g_pk.capmodels) {
		uint32_t ncap = g_pk.capmodels ? g_pk.capmodels * 2u : 32u;
		struct GfxPbrModelSpec *nm = (struct GfxPbrModelSpec *)realloc(
			g_pk.models, (size_t)ncap * sizeof(*nm));

		if (!nm)
			return;
		g_pk.models = nm;
		g_pk.capmodels = ncap;
	}
	dst = &g_pk.models[g_pk.nmodels++];
	*dst = *src;
	dst->id = g_pk.nmodels;
	if (dst->kind == GFX_PBR_MODEL_CHAR) {
		if (dst->mesh_hash && dst->tex_hash)
			model_map_put(&g_pk.char_pair,
				      model_pair_key(dst->mesh_hash,
						     dst->tex_hash),
				      dst->id);
		model_map_put(&g_pk.char_mesh, dst->mesh_hash, dst->id);
		model_map_put(&g_pk.char_tex, dst->tex_hash, dst->id);
	} else if (dst->kind == GFX_PBR_MODEL_PROP) {
		if (dst->mesh_hash && dst->tex_hash)
			model_map_put(&g_pk.prop_pair,
				      model_pair_key(dst->mesh_hash,
						     dst->tex_hash),
				      dst->id);
		model_map_put(&g_pk.prop_mesh, dst->mesh_hash, dst->id);
		model_map_put(&g_pk.prop_tex, dst->tex_hash, dst->id);
	}
}

static uint16_t parse_race_token(const char *s)
{
	static const char *const names[] = {
		"hume_m", "hume_f", "elvaan_m", "elvaan_f", "taru_m",
		"taru_f", "mithra", "galka",	NULL,
	};

	for (uint16_t i = 0; names[i]; ++i) {
		if (!strcmp(s, names[i]))
			return (uint16_t)(i + 1u);
	}
	return 0;
}

static uint16_t parse_slot_token(const char *s)
{
	static const char *const names[] = {
		"face", "head", "body", "hands",  "legs",
		"feet", "main", "sub",	"ranged", NULL,
	};

	for (uint16_t i = 0; names[i]; ++i) {
		if (!strcmp(s, names[i]))
			return (uint16_t)(i + 1u);
	}
	return 0;
}

static void parse_model_obj(struct jcur *c, const char *mdir, int priority)
{
	struct GfxPbrModelSpec sp;
	char rel_file[256] = { 0 };
	int space_set = 0;

	memset(&sp, 0, sizeof(sp));
	sp.kind = GFX_PBR_MODEL_CHAR;
	sp.scale = 1.0f;
	sp.priority = priority;
	while (!jmatch(c, '}')) {
		char key[64];

		if (!jread_str(c, key, sizeof(key)) || !jmatch(c, ':'))
			break;
		if (!strcmp(key, "id") || !strcmp(key, "name")) {
			jread_str(c, sp.name, sizeof(sp.name));
		} else if (!strcmp(key, "file") || !strcmp(key, "glb")) {
			jread_str(c, rel_file, sizeof(rel_file));
		} else if (!strcmp(key, "kind")) {
			char kv[32];

			if (jread_str(c, kv, sizeof(kv))) {
				if (!strcmp(kv, "prop") ||
				    !strcmp(kv, "foliage") ||
				    !strcmp(kv, "world"))
					sp.kind = GFX_PBR_MODEL_PROP;
				else
					sp.kind = GFX_PBR_MODEL_CHAR;
			}
		} else if (!strcmp(key, "space")) {
			char sv[32];

			if (jread_str(c, sv, sizeof(sv))) {
				space_set = 1;
				sp.space = !strcmp(sv, "gltf") ?
						   GFX_PBR_SPACE_GLTF :
						   GFX_PBR_SPACE_FFXI;
			}
		} else if (!strcmp(key, "mesh_hash")) {
			char hs[32];

			if (jread_str(c, hs, sizeof(hs)))
				parse_hex64(hs, &sp.mesh_hash);
		} else if (!strcmp(key, "tex_hash")) {
			char hs[32];

			if (jread_str(c, hs, sizeof(hs)))
				parse_hex64(hs, &sp.tex_hash);
		} else if (!strcmp(key, "race")) {
			char rv[32];
			double v = 0.0;

			if (jread_str(c, rv, sizeof(rv)))
				sp.race = parse_race_token(rv);
			else if (jread_num(c, &v))
				sp.race = (uint16_t)v;
		} else if (!strcmp(key, "slot")) {
			char sv[32];
			double v = 0.0;

			if (jread_str(c, sv, sizeof(sv)))
				sp.slot = parse_slot_token(sv);
			else if (jread_num(c, &v))
				sp.slot = (uint16_t)v;
		} else if (!strcmp(key, "look_id")) {
			double v = 0.0;

			if (jread_num(c, &v))
				sp.look_id = (uint16_t)v;
		} else if (!strcmp(key, "default_bone")) {
			double v = 0.0;

			if (jread_num(c, &v) && v >= 0.0 && v < 256.0)
				sp.default_bone = (uint16_t)v;
		} else if (!strcmp(key, "bone_map") && jmatch(c, '[')) {
			while (!jmatch(c, ']')) {
				double v = 0.0;

				if (!jread_num(c, &v))
					break;
				if (sp.bone_map_len < GFX_PBR_MAX_BONE_MAP &&
				    v >= 0.0 && v < 256.0)
					sp.bone_map[sp.bone_map_len++] =
						(uint8_t)v;
				if (!jmatch(c, ',')) {
					jmatch(c, ']');
					break;
				}
			}
		} else if (!strcmp(key, "scale")) {
			double v = 1.0;

			if (jread_num(c, &v) && v > 1e-4)
				sp.scale = (float)v;
		} else if (!strcmp(key, "rot_deg")) {
			double v = 0.0;

			if (jread_num(c, &v))
				sp.rot_deg = (float)v;
		} else if (!strcmp(key, "offset")) {
			jread_vec3(c, sp.offset);
		} else if (!strcmp(key, "emissive")) {
			jread_vec3(c, sp.emissive);
		} else if (!strcmp(key, "fit_bounds")) {
			jread_bool(c, &sp.fit_bounds);
		} else if (!strcmp(key, "double_sided")) {
			jread_bool(c, &sp.double_sided);
		} else if (!strcmp(key, "alpha_test")) {
			jread_bool(c, &sp.alpha_test);
		} else if (!jskip_val(c, 1)) {
			break;
		}
		if (!jmatch(c, ',')) {
			jmatch(c, '}');
			break;
		}
	}
	if (!space_set)
		sp.space = sp.kind == GFX_PBR_MODEL_PROP ? GFX_PBR_SPACE_GLTF :
							   GFX_PBR_SPACE_FFXI;
	if (!rel_file[0])
		return;
	if (rel_file[0] == '/' ||
	    (isalpha((unsigned char)rel_file[0]) && rel_file[1] == ':'))
		snprintf(sp.glb_path, sizeof(sp.glb_path), "%s", rel_file);
	else
		snprintf(sp.glb_path, sizeof(sp.glb_path), "%s/%s", mdir,
			 rel_file);
	if (!sp.name[0])
		snprintf(sp.name, sizeof(sp.name), "%s", rel_file);
	register_model_spec(&sp);
}

static void scan_model_manifest(const char *mdir, int priority)
{
	char jp[704];
	size_t sz = 0;
	uint8_t *raw;
	struct jcur c;

	snprintf(jp, sizeof(jp), "%s/models.json", mdir);
	raw = read_whole_file(jp, &sz);
	if (!raw)
		return;
	c.p = (const char *)raw;
	c.end = (const char *)raw + sz;
	if (!jmatch(&c, '{')) {
		free(raw);
		return;
	}
	while (!jmatch(&c, '}')) {
		char key[64];

		if (!jread_str(&c, key, sizeof(key)) || !jmatch(&c, ':'))
			break;
		if (!strcmp(key, "models") && jmatch(&c, '[')) {
			while (!jmatch(&c, ']')) {
				if (jmatch(&c, '{'))
					parse_model_obj(&c, mdir, priority);
				else if (!jskip_val(&c, 1))
					break;
				if (!jmatch(&c, ',')) {
					jmatch(&c, ']');
					break;
				}
			}
		} else if (!jskip_val(&c, 0)) {
			break;
		}
		if (!jmatch(&c, ',')) {
			jmatch(&c, '}');
			break;
		}
	}
	free(raw);
}

static void scan_model_dir(const char *mdir, int priority)
{
	struct pbr_dir d;
	const char *name;

	scan_model_manifest(mdir, priority);
	if (!pbr_dir_open(&d, mdir))
		return;
	while ((name = pbr_dir_next(&d)) != NULL) {
		const char *hs = name;
		enum GfxPbrModelKind kind = GFX_PBR_MODEL_CHAR;
		uint64_t h = 0;
		struct GfxPbrModelSpec sp;

		if (!ends_with_ci(name, ".glb"))
			continue;
		if (!strncmp(name, "prop_", 5)) {
			kind = GFX_PBR_MODEL_PROP;
			hs = name + 5;
		} else if (!strncmp(name, "char_", 5)) {
			kind = GFX_PBR_MODEL_CHAR;
			hs = name + 5;
		}
		if (strlen(hs) != 20u || !parse_hex64(hs, &h))
			continue;
		memset(&sp, 0, sizeof(sp));
		sp.kind = kind;
		sp.space = kind == GFX_PBR_MODEL_PROP ? GFX_PBR_SPACE_GLTF :
							GFX_PBR_SPACE_FFXI;
		sp.mesh_hash = h;
		sp.tex_hash = h;
		sp.scale = 1.0f;
		sp.fit_bounds = kind == GFX_PBR_MODEL_PROP;
		sp.priority = priority;
		snprintf(sp.name, sizeof(sp.name), "%s", name);
		snprintf(sp.glb_path, sizeof(sp.glb_path), "%s/%s", mdir, name);
		register_model_spec(&sp);
	}
	pbr_dir_close(&d);
}

static int dir_has_direct_materials(const char *dir)
{
	char sub[640];
	struct pbr_dir d;
	const char *n;

	snprintf(sub, sizeof(sub), "%s/materials", dir);
	if (is_dir_path(sub))
		return 1;
	snprintf(sub, sizeof(sub), "%s/models", dir);
	if (is_dir_path(sub))
		return 1;
	if (!pbr_dir_open(&d, dir))
		return 0;
	while ((n = pbr_dir_next(&d)) != NULL) {
		uint64_t h;

		if (strlen(n) >= 20u && parse_hex64(n, &h)) {
			pbr_dir_close(&d);
			return 1;
		}
	}
	pbr_dir_close(&d);
	return 0;
}

static void mount_path_or_container(const char *dir)
{
	char jp[640];
	struct pbr_dir d;
	const char *n;
	int found_child = 0;

	if (!is_dir_path(dir))
		return;
	snprintf(jp, sizeof(jp), "%s/pack.json", dir);
	if (is_file_path(jp) || dir_has_direct_materials(dir)) {
		mount_one_pack(dir);
		return;
	}
	if (!pbr_dir_open(&d, dir))
		return;
	while ((n = pbr_dir_next(&d)) != NULL) {
		char child[640], cjp[704];

		if (n[0] == '.')
			continue;
		snprintf(child, sizeof(child), "%s/%s", dir, n);
		snprintf(cjp, sizeof(cjp), "%s/pack.json", child);
		if (is_dir_path(child) && is_file_path(cjp)) {
			mount_one_pack(child);
			found_child = 1;
		}
	}
	pbr_dir_close(&d);
	if (!found_child)
		mount_one_pack(dir);
}

static int pack_cmp(const void *a, const void *b)
{
	const struct pbr_pack *pa = (const struct pbr_pack *)a;
	const struct pbr_pack *pb = (const struct pbr_pack *)b;

	if (pa->priority != pb->priority)
		return pb->priority - pa->priority;
	return pb->order - pa->order;
}

/* --- Material load and background workers --- */

static const struct GfxPbrMatParams mat_defaults = {
	.nrm = 1,
	.rough = 1,
	.metal = 1,
	.spec = 1,
	.flags = PBR_ON | PBR_KEEP_ALPHA,
};

static int owns_image(const struct pbr_idx_ent *e, int slot)
{
	int mat = !!(e->mesh_slots & (1u << SLOT_MAT));
	int image = !!(e->mesh_slots & (1u << slot));

	return e->pack[slot] == e->pack[SLOT_MAT] && mat == image;
}

/*
 * Zone lighting needs the leaf masks before images finish streaming.
 * Index settings-only overrides once, even when they inherit images.
 * Materials that ship their own images stay on the normal load path.
 */
static void index_settings(void)
{
	for (uint32_t i = 0; i < g_pk.idx_cap; ++i) {
		struct pbr_idx_ent *e = &g_pk.idx[i];
		uint8_t pack = e->pack[SLOT_MAT];
		char path[768];

		if (pack == 0xffu || owns_image(e, SLOT_ALBEDO) ||
		    owns_image(e, SLOT_NORMAL) || owns_image(e, SLOT_ORM))
			continue;
		e->settings = malloc(sizeof(*e->settings));
		if (!e->settings)
			return;
		*e->settings = mat_defaults;
		slot_path(e, SLOT_MAT, path, sizeof(path));
		gfx_pbr_parse_mat_file(path, e->settings);
	}
}

#ifdef XI_STUDIO
/* Only the synchronous viewer can change a borrowed settings record. */
int gfx_pbr_pack_edit(const struct pbr_idx_ent *e, const char *file,
		      struct GfxPbrMatParams *params)
{
	struct GfxPbrMatParams next = mat_defaults;
	struct stat a, b;
	char path[768];

	/* Reload the whole pack if several cached materials use this file. */
	if (!e || !g_pk.sync_mode || e->shared_settings)
		return 0;
	slot_path(e, SLOT_MAT, path, sizeof(path));
	if (stat(path, &a) || stat(file, &b) || a.st_dev != b.st_dev ||
	    a.st_ino != b.st_ino)
		return 0;
	gfx_pbr_parse_mat_file(path, &next);
	/* Leaf masks and draw flags can change the zone and its shadows. */
	if (next.flags != (params->flags & ~PBR_HAS_ALBEDO) ||
	    memcmp(next.canopy, params->canopy, sizeof(next.canopy)) ||
	    memcmp(next.bark, params->bark, sizeof(next.bark)))
		return 0;
	if (e->settings)
		*e->settings = next;
	next.flags = params->flags;
	*params = next;
	return 1;
}
#endif

int gfx_pbr_match_load_sync(const struct pbr_idx_ent *e,
			    struct GfxPbrLoadedMat *out)
{
	char pm[768], pa[768], pn[768], po[768];
	int any = 0;

	if (!out)
		return 0;
	memset(out, 0, sizeof(*out));
	if (!e)
		return 0;
	out->entry = e;
	out->hash = e->hash;
	out->params = mat_defaults;
	if (e->settings) {
		out->params = *e->settings;
		any = 1;
	} else if (e->pack[SLOT_MAT] != 0xffu) {
		slot_path(e, SLOT_MAT, pm, sizeof(pm));
		gfx_pbr_parse_mat_file(pm, &out->params);
		any = 1;
	}
	/* A cutout must not pick up another mesh's maps from lower packs. */
	if (out->params.flags & PBR_SOURCE_CUTOUT) {
		int maps = 0;

		if (!(e->mesh_slots & (1u << SLOT_MAT)) ||
		    out->params.flags !=
			    (PBR_ON | PBR_SOURCE_CUTOUT | PBR_KEEP_ALPHA))
			return 0;
		for (int s = SLOT_ALBEDO; s < SLOT_COUNT; s++) {
			if (e->pack[s] == 0xffu)
				continue;
			if (!owns_image(e, s) || ++maps > 1)
				return 0;
		}
		if (!maps)
			return 0;
		any = 0;
	}
	slot_path(e, SLOT_ALBEDO, pa, sizeof(pa));
	slot_path(e, SLOT_NORMAL, pn, sizeof(pn));
	slot_path(e, SLOT_ORM, po, sizeof(po));
	if (pa[0] && gfx_pbr_load_image_file(pa, &out->albedo)) {
		out->params.flags |= PBR_HAS_ALBEDO;
		any = 1;
	}
	if (pn[0] && gfx_pbr_load_image_file(pn, &out->normal))
		any = 1;
	if (po[0] && gfx_pbr_load_image_file(po, &out->orm))
		any = 1;
	out->ok = any;
	return any;
}

static int inflight_has(const struct pbr_idx_ent *entry)
{
	for (uint32_t i = 0; i < g_pk.ninflight; ++i) {
		if (g_pk.inflight[i] == entry)
			return 1;
	}
	return 0;
}

static void inflight_drop(const struct pbr_idx_ent *entry)
{
	for (uint32_t i = 0; i < g_pk.ninflight; ++i) {
		if (g_pk.inflight[i] == entry) {
			g_pk.inflight[i] = g_pk.inflight[--g_pk.ninflight];
			return;
		}
	}
}

static void worker_loop(void)
{
	for (;;) {
		const struct pbr_idx_ent *entry;
		struct GfxPbrLoadedMat res;

		pbr_mutex_lock(&g_pk.mu);
		while (!g_pk.stop && g_pk.req_cnt == 0)
			pbr_cond_wait(&g_pk.cv_req, &g_pk.mu);
		if (g_pk.stop) {
			pbr_mutex_unlock(&g_pk.mu);
			break;
		}
		entry = g_pk.req_q[g_pk.req_head];
		g_pk.req_head = (g_pk.req_head + 1u) % PBR_QUEUE_CAP;
		g_pk.req_cnt--;
		pbr_mutex_unlock(&g_pk.mu);

		gfx_pbr_match_load_sync(entry, &res);

		pbr_mutex_lock(&g_pk.mu);
		inflight_drop(entry);
		if (!g_pk.stop && g_pk.ready_cnt < PBR_QUEUE_CAP) {
			g_pk.ready_q[g_pk.ready_tail] = res;
			g_pk.ready_tail =
				(g_pk.ready_tail + 1u) % PBR_QUEUE_CAP;
			g_pk.ready_cnt++;
		} else {
			gfx_pbr_loaded_free(&res);
		}
		pbr_mutex_unlock(&g_pk.mu);
	}
}

#ifdef _WIN32
static DWORD WINAPI worker_entry(LPVOID arg)
{
	(void)arg;
	worker_loop();
	return 0;
}

static int pbr_thread_start(struct pbr_thread *t)
{
	t->h = CreateThread(NULL, 0, worker_entry, NULL, 0, NULL);
	return t->h != NULL;
}

static void pbr_thread_join(struct pbr_thread *t)
{
	if (t->h) {
		WaitForSingleObject(t->h, INFINITE);
		CloseHandle(t->h);
		t->h = NULL;
	}
}
#else
static void *worker_entry(void *arg)
{
	(void)arg;
	worker_loop();
	return NULL;
}

static int pbr_thread_start(struct pbr_thread *t)
{
	return pthread_create(&t->th, NULL, worker_entry, NULL) == 0;
}

static void pbr_thread_join(struct pbr_thread *t)
{
	pthread_join(t->th, NULL);
}
#endif

int gfx_pbr_pack_init(const char *pack_list, int sync_mode)
{
	const char *p;

	if (g_pk.init)
		gfx_pbr_pack_shutdown();
	memset(&g_pk, 0, sizeof(g_pk));
	g_pk.sync_mode = sync_mode;
	if (!pack_list || !pack_list[0])
		return 0;
	p = pack_list;
	while (*p) {
		char dir[512];
		size_t n = 0;

		while (*p && !is_pack_sep(*p)) {
			if (n + 1u < sizeof(dir))
				dir[n++] = *p;
			p++;
		}
		while (n > 1u && (dir[n - 1u] == '/' || dir[n - 1u] == '\\')) {
			if (n == 3u && dir[1] == ':')
				break;
			n--;
		}
		dir[n] = '\0';
		if (n > 0)
			mount_path_or_container(dir);
		if (*p)
			p++;
	}
	if (!g_pk.npacks)
		return 0;
	qsort(g_pk.packs, g_pk.npacks, sizeof(g_pk.packs[0]), pack_cmp);
	for (uint32_t i = 0; i < g_pk.npacks; ++i) {
		char mdir[640], mdldir[640];

		snprintf(mdir, sizeof(mdir), "%s/%s", g_pk.packs[i].root,
			 g_pk.packs[i].mats_dir);
		if (is_dir_path(mdir))
			scan_material_dir(mdir, (uint8_t)i, 1);
		scan_material_dir(g_pk.packs[i].root, (uint8_t)i, 0);
		snprintf(mdldir, sizeof(mdldir), "%s/%s", g_pk.packs[i].root,
			 g_pk.packs[i].models_dir);
		if (is_dir_path(mdldir))
			scan_model_dir(mdldir, g_pk.packs[i].priority);
	}
	if (g_pk.have_pairs)
		merge_pairs();
	if (!sync_mode)
		index_settings();
	pbr_mutex_init(&g_pk.mu);
	pbr_cond_init(&g_pk.cv_req);
	g_pk.init = 1;
	if (!sync_mode) {
		for (int i = 0; i < PBR_WORKERS; ++i) {
			if (pbr_thread_start(&g_pk.workers[i]))
				g_pk.nworkers++;
		}
	}
	fprintf(stderr,
		"[recomp] gfx: PBR mounted %u pack(s), %u materials, %u models (%s)\n",
		g_pk.npacks, g_pk.idx_used, g_pk.nmodels,
		g_pk.nworkers ? "async" : "sync");
	for (uint32_t i = 0; i < g_pk.npacks; ++i) {
		fprintf(stderr, "[recomp] gfx:   pack[%u] '%s' prio=%d (%s)\n",
			i, g_pk.packs[i].name, g_pk.packs[i].priority,
			g_pk.packs[i].root);
	}
	return (int)g_pk.npacks;
}

void gfx_pbr_pack_shutdown(void)
{
	if (!g_pk.init)
		return;
	pbr_mutex_lock(&g_pk.mu);
	g_pk.stop = 1;
	pbr_cond_broadcast(&g_pk.cv_req);
	pbr_mutex_unlock(&g_pk.mu);
	for (int i = 0; i < g_pk.nworkers; ++i)
		pbr_thread_join(&g_pk.workers[i]);
	while (g_pk.ready_cnt > 0) {
		gfx_pbr_loaded_free(&g_pk.ready_q[g_pk.ready_head]);
		g_pk.ready_head = (g_pk.ready_head + 1u) % PBR_QUEUE_CAP;
		g_pk.ready_cnt--;
	}
	pbr_cond_destroy(&g_pk.cv_req);
	pbr_mutex_destroy(&g_pk.mu);
	for (uint32_t i = 0; i < g_pk.idx_cap; ++i)
		free(g_pk.idx[i].settings);
	free(g_pk.idx);
	free(g_pk.models);
	model_map_free(&g_pk.char_pair);
	model_map_free(&g_pk.char_mesh);
	model_map_free(&g_pk.char_tex);
	model_map_free(&g_pk.prop_pair);
	model_map_free(&g_pk.prop_mesh);
	model_map_free(&g_pk.prop_tex);
	memset(&g_pk, 0, sizeof(g_pk));
}

int gfx_pbr_pack_active(void)
{
	return g_pk.init ? (int)g_pk.npacks : 0;
}

const struct pbr_idx_ent *gfx_pbr_pack_match(uint64_t hash, uint64_t mesh)
{
	if (!g_pk.init || !g_pk.idx_used || !hash)
		return NULL;
	if (mesh && g_pk.have_pairs) {
		const struct pbr_idx_ent *e = idx_find(hash, mesh, 0);

		if (e && e->mesh_slots)
			return e;
	}
	return idx_find(hash, 0, 0);
}

int gfx_pbr_pack_has(uint64_t hash)
{
	return gfx_pbr_pack_match(hash, 0) != NULL;
}

const struct GfxPbrMatParams *
gfx_pbr_match_settings(const struct pbr_idx_ent *entry)
{
	return entry ? entry->settings : NULL;
}

const struct GfxPbrMatParams *gfx_pbr_pack_settings(uint64_t hash)
{
	return gfx_pbr_match_settings(gfx_pbr_pack_match(hash, 0));
}

int gfx_pbr_pack_request(uint64_t hash)
{
	return gfx_pbr_match_request(gfx_pbr_pack_match(hash, 0));
}

int gfx_pbr_match_request(const struct pbr_idx_ent *entry)
{
	int ok = 0;

	if (!entry)
		return 0;
	pbr_mutex_lock(&g_pk.mu);
	if (inflight_has(entry)) {
		ok = 1;
	} else if (g_pk.req_cnt + g_pk.ready_cnt + PBR_WORKERS <
			   PBR_QUEUE_CAP &&
		   g_pk.ninflight < PBR_QUEUE_CAP) {
		g_pk.req_q[g_pk.req_tail] = entry;
		g_pk.req_tail = (g_pk.req_tail + 1u) % PBR_QUEUE_CAP;
		g_pk.req_cnt++;
		g_pk.inflight[g_pk.ninflight++] = entry;
		pbr_cond_signal(&g_pk.cv_req);
		ok = 1;
	}
	pbr_mutex_unlock(&g_pk.mu);
	return ok;
}

int gfx_pbr_pack_poll(struct GfxPbrLoadedMat *out)
{
	int ok = 0;

	if (!g_pk.init || !out)
		return 0;
	pbr_mutex_lock(&g_pk.mu);
	if (g_pk.ready_cnt > 0) {
		*out = g_pk.ready_q[g_pk.ready_head];
		g_pk.ready_head = (g_pk.ready_head + 1u) % PBR_QUEUE_CAP;
		g_pk.ready_cnt--;
		ok = 1;
	}
	pbr_mutex_unlock(&g_pk.mu);
	return ok;
}

int gfx_pbr_pack_load_sync(uint64_t hash, struct GfxPbrLoadedMat *out)
{
	int ok;

	if (!g_pk.init || !out)
		return 0;
	ok = gfx_pbr_match_load_sync(gfx_pbr_pack_match(hash, 0), out);
	out->hash = hash;
	return ok;
}

void gfx_pbr_pack_set_zone(uint32_t zone_id)
{
#ifdef _WIN32
	InterlockedExchange(&g_zone_id, (LONG)zone_id);
#else
	atomic_store_explicit(&g_zone_id, zone_id, memory_order_release);
#endif
}

uint32_t gfx_pbr_pack_get_zone(void)
{
#ifdef _WIN32
	return (uint32_t)InterlockedCompareExchange(&g_zone_id, 0, 0);
#else
	return atomic_load_explicit(&g_zone_id, memory_order_acquire);
#endif
}

static void scan_zone_glbs(const char *zdir, struct GfxPbrZoneCfg *out)
{
	struct pbr_dir d;
	const char *name;

	if (!pbr_dir_open(&d, zdir))
		return;
	while ((name = pbr_dir_next(&d)) != NULL) {
		struct GfxPbrZoneMesh zm;

		if (name[0] == '.' || !ends_with_ci(name, ".glb"))
			continue;
		if (out->nmeshes >= GFX_PBR_MAX_ZONE_MESHES)
			break;
		memset(&zm, 0, sizeof(zm));
		zm.space = GFX_PBR_SPACE_GLTF;
		zm.world_space = 1;
		zm.wet = 1;
		zm.sx_mul = 1.0f;
		zm.sz_mul = 1.0f;
		snprintf(zm.glb_path, sizeof(zm.glb_path), "%s/%s", zdir, name);
		if (is_file_path(zm.glb_path))
			out->meshes[out->nmeshes++] = zm;
	}
	pbr_dir_close(&d);
}

void gfx_pbr_zone_cfg_free(struct GfxPbrZoneCfg *cfg)
{
	if (!cfg)
		return;
	free(cfg->hide_meshes);
	memset(cfg, 0, sizeof(*cfg));
}

int gfx_pbr_pack_load_zone(uint32_t zone_id, struct GfxPbrZoneCfg *out)
{
	memset(out, 0, sizeof(*out));
	if (!g_pk.init || !zone_id)
		return 0;
	for (uint32_t i = 0; i < g_pk.npacks; ++i) {
		char zdir[640], zjp[704];
		int saw_meshes = 0;
		int has_json = 0;

		snprintf(zdir, sizeof(zdir), "%s/%s/%u", g_pk.packs[i].root,
			 g_pk.packs[i].zones_dir, zone_id);
		if (!is_dir_path(zdir))
			continue;
		snprintf(zjp, sizeof(zjp), "%s/zone.json", zdir);
		if (is_file_path(zjp))
			has_json = parse_zone_json(zjp, zdir, out, &saw_meshes);
		if (!saw_meshes)
			scan_zone_glbs(zdir, out);
		if (has_json || out->nmeshes) {
			snprintf(out->dir, sizeof(out->dir), "%s", zdir);
			return 1;
		}
	}
	return 0;
}

int gfx_pbr_water_matches(const struct GfxPbrWater *water, uint32_t prim,
			  uint32_t count, const uint8_t *data, size_t bytes)
{
	uint32_t header[2] = { prim, count };
	uint64_t hash = 0;

	if (!data || !water || (count + 2ull) * 36 != bytes)
		return 0;
	for (uint32_t i = 0; i < water->nstrips; i++) {
		const struct GfxPbrWaterStrip *s = &water->strips[i];

		if (s->count != count + 2ull)
			continue;
		if (!hash) {
			hash = fnv1a_bytes(14695981039346656037ull,
					   (const uint8_t *)header,
					   sizeof(header));
			hash = fnv1a_bytes(hash, data, bytes);
		}
		if (s->hash == hash)
			return 1;
	}
	return 0;
}

void gfx_pbr_water_free(struct GfxPbrWater *water)
{
	if (!water)
		return;
	free(water->strips);
	free(water->vertices);
	memset(water, 0, sizeof(*water));
}

static float rd_f32(const uint8_t *p)
{
	uint32_t bits = rd_u32(p);
	float f;

	memcpy(&f, &bits, sizeof(f));
	return f;
}

enum {
	ZONE_COORD_LIMIT = 65536,
	WATER_MAX_STRIPS = 1024,
	WATER_MAX_VERTICES = 262144,
	WATER_MAX_BYTES = 16 + 32 * WATER_MAX_STRIPS + 16 * WATER_MAX_VERTICES,
};

/* XWTR v1 stores a strip table followed by tightly packed float4 vertices. */
static int parse_water(const uint8_t *p, size_t len, uint32_t zone,
		       struct GfxPbrWater *out)
{
	uint32_t first = 0;

	if (len < 16 || len % 16 || memcmp(p, "XWTR", 4) ||
	    rd_u32(p + 4) != 1 || rd_u32(p + 8) != zone)
		return 0;
	out->nstrips = rd_u32(p + 12);
	if (!out->nstrips || out->nstrips > WATER_MAX_STRIPS ||
	    len < 16 + 32 * out->nstrips)
		return 0;
	out->nvertices = (len - 16 - 32 * out->nstrips) / 16;
	if (out->nvertices < 3 * out->nstrips ||
	    out->nvertices > WATER_MAX_VERTICES)
		return 0;
	out->strips = calloc(out->nstrips, sizeof(*out->strips));
	if (!out->strips)
		return 0;
	p += 16;
	/* All strips in a pass share the same vertex transform. */
	out->unlifted = rd_u32(p + 28);
	if (out->unlifted > 1)
		return 0;
	for (uint32_t i = 0; i < out->nstrips; i++, p += 32) {
		struct GfxPbrWaterStrip *s = &out->strips[i];
		float d0 = rd_f32(p + 16), d1 = rd_f32(p + 20);

		s->hash = rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
		s->first = rd_u32(p + 8);
		s->count = rd_u32(p + 12);
		if (!s->hash || s->first != first || s->count < 3 ||
		    s->count > out->nvertices - first ||
		    rd_u32(p + 28) != out->unlifted ||
		    !(d0 >= 0 && d0 < d1 && d1 <= ZONE_COORD_LIMIT))
			return 0;
		for (int j = 24; j < 28; j++)
			if (!(p[j] >= 'a' && p[j] <= 'z') &&
			    !(p[j] >= '0' && p[j] <= '9'))
				return 0;
		first += s->count;
	}
	if (first != out->nvertices)
		return 0;
	out->vertices = malloc(out->nvertices * sizeof(*out->vertices));
	if (!out->vertices)
		return 0;
	for (uint32_t i = 0; i < out->nvertices; i++, p += 16) {
		float *v = out->vertices[i];

		for (int j = 0; j < 3; j++) {
			v[j] = rd_f32(p + j * 4);
			if (!(v[j] >= -ZONE_COORD_LIMIT &&
			      v[j] <= ZONE_COORD_LIMIT))
				return 0;
		}
		v[3] = rd_f32(p + 12);
		if (!(v[3] >= 0 && v[3] <= 1))
			return 0;
	}
	return 1;
}

int gfx_pbr_load_water(uint32_t zone_id, struct GfxPbrWater *out)
{
	if (!out)
		return 0;
	memset(out, 0, sizeof(*out));
	if (!g_pk.init || !zone_id)
		return 0;
	for (uint32_t i = 0; i < g_pk.npacks; i++) {
		const struct pbr_pack *pk = &g_pk.packs[i];
		char path[704];
		uint8_t *raw;
		size_t len;
		int ok;

		snprintf(path, sizeof(path), "%s/%s/%u/water.bin", pk->root,
			 pk->zones_dir, zone_id);
		if (!is_file_path(path))
			continue;
		raw = read_file_limit(path, &len, WATER_MAX_BYTES);
		if (!raw)
			continue;
		ok = parse_water(raw, len, zone_id, out);
		free(raw);
		if (ok)
			return 1;
		gfx_pbr_water_free(out);
	}
	return 0;
}

struct GfxPbrReedBed {
	float anchors[3][2], extension[9];
};

enum { REED_BED_SIZE = 60, REED_MAX_BEDS = 4096 };

void gfx_pbr_reed_beds_free(struct GfxPbrReedBeds *beds)
{
	if (!beds)
		return;
	free(beds->beds);
	memset(beds, 0, sizeof(*beds));
}

static int parse_reed_beds(const uint8_t *p, size_t len, uint32_t zone,
			   struct GfxPbrReedBeds *out)
{
	if (len < 16 || memcmp(p, "XRBD", 4) || rd_u32(p + 4) != 1 ||
	    rd_u32(p + 8) != zone)
		return 0;
	out->count = rd_u32(p + 12);
	if (!out->count || out->count > REED_MAX_BEDS ||
	    len != 16 + REED_BED_SIZE * out->count)
		return 0;
	out->beds = malloc(out->count * sizeof(*out->beds));
	if (!out->beds)
		return 0;
	p += 16;
	for (uint32_t i = 0; i < out->count; i++) {
		struct GfxPbrReedBed *bed = &out->beds[i];

		for (int j = 0; j < 6; j++, p += 4) {
			float v = rd_f32(p);

			if (!(v >= -ZONE_COORD_LIMIT && v <= ZONE_COORD_LIMIT))
				return 0;
			bed->anchors[j / 2][j % 2] = v;
		}
		for (int j = 0; j < 9; j++, p += 4) {
			float v = rd_f32(p);

			if (!(v >= 0 && v <= 2.5f))
				return 0;
			bed->extension[j] = v;
		}
	}
	return 1;
}

int gfx_pbr_load_reed_beds(uint32_t zone_id, struct GfxPbrReedBeds *out)
{
	if (!out)
		return 0;
	memset(out, 0, sizeof(*out));
	if (!g_pk.init || !zone_id)
		return 0;
	for (uint32_t i = 0; i < g_pk.npacks; i++) {
		const struct pbr_pack *pk = &g_pk.packs[i];
		char path[704];
		uint8_t *raw;
		size_t len;
		int ok;

		snprintf(path, sizeof(path), "%s/%s/%u/reeds.bin", pk->root,
			 pk->zones_dir, zone_id);
		if (!is_file_path(path))
			continue;
		raw = read_file_limit(path, &len,
				      16 + REED_BED_SIZE * REED_MAX_BEDS);
		if (!raw)
			continue;
		ok = parse_reed_beds(raw, len, zone_id, out);
		free(raw);
		if (ok)
			return 1;
		gfx_pbr_reed_beds_free(out);
	}
	return 0;
}

const float *gfx_pbr_find_reed_bed(const struct GfxPbrReedBeds *beds,
				   const float anchors[3][2])
{
	const float *hit = NULL;

	if (!beds || !beds->beds || !anchors)
		return NULL;
	for (uint32_t i = 0; i < beds->count; i++) {
		const struct GfxPbrReedBed *bed = &beds->beds[i];
		int j;

		for (j = 0; j < 3; j++) {
			float x = anchors[j][0] - bed->anchors[j][0];
			float z = anchors[j][1] - bed->anchors[j][1];

			if (!(x * x + z * z <= .02f * .02f))
				break;
		}
		if (j < 3)
			continue;
		if (hit)
			return NULL;
		hit = bed->extension;
	}
	return hit;
}

int gfx_pbr_pack_find_prop_tex(const char *extra_dir, const char *mat_key,
			       const char *slot, char *out_path, size_t out_sz)
{
	static const char *const exts[2] = { ".dds", ".png" };

	if (!mat_key || !slot || !out_path || !out_sz)
		return 0;
	out_path[0] = '\0';
	if (extra_dir && extra_dir[0]) {
		for (int e = 0; e < 2; ++e) {
			snprintf(out_path, out_sz, "%s/%s_%s%s", extra_dir,
				 mat_key, slot, exts[e]);
			if (pbr_can_read(out_path))
				return 1;
		}
	}
	if (!g_pk.init)
		return 0;
	for (uint32_t i = 0; i < g_pk.npacks; ++i) {
		for (int e = 0; e < 2; ++e) {
			snprintf(out_path, out_sz, "%s/%s/%s_%s%s",
				 g_pk.packs[i].root, g_pk.packs[i].mats_dir,
				 mat_key, slot, exts[e]);
			if (pbr_can_read(out_path))
				return 1;
			snprintf(out_path, out_sz, "%s/%s_%s%s",
				 g_pk.packs[i].root, mat_key, slot, exts[e]);
			if (pbr_can_read(out_path))
				return 1;
		}
	}
	out_path[0] = '\0';
	return 0;
}

uint32_t gfx_pbr_pack_model_count(void)
{
	return g_pk.init ? g_pk.nmodels : 0u;
}

const struct GfxPbrModelSpec *gfx_pbr_pack_model_get(uint32_t id)
{
	if (!g_pk.init || !id || id > g_pk.nmodels)
		return NULL;
	return &g_pk.models[id - 1u];
}

const struct GfxPbrModelSpec *gfx_pbr_pack_find_char_model(uint64_t mesh_hash,
							   uint64_t tex_hash)
{
	uint32_t id = 0;

	if (!g_pk.init || !g_pk.nmodels)
		return NULL;
	if (mesh_hash && tex_hash)
		id = model_map_get(&g_pk.char_pair,
				   model_pair_key(mesh_hash, tex_hash));
	if (!id)
		id = model_map_get(&g_pk.char_mesh, mesh_hash);
	if (!id)
		id = model_map_get(&g_pk.char_tex, tex_hash);
	return id ? &g_pk.models[id - 1u] : NULL;
}

const struct GfxPbrModelSpec *gfx_pbr_pack_find_prop_model(uint64_t mesh_hash,
							   uint64_t tex_hash)
{
	uint32_t id = 0;

	if (!g_pk.init || !g_pk.nmodels)
		return NULL;
	if (mesh_hash && tex_hash)
		id = model_map_get(&g_pk.prop_pair,
				   model_pair_key(mesh_hash, tex_hash));
	if (!id)
		id = model_map_get(&g_pk.prop_mesh, mesh_hash);
	if (!id)
		id = model_map_get(&g_pk.prop_tex, tex_hash);
	return id ? &g_pk.models[id - 1u] : NULL;
}
