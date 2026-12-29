/*
 * Offline FFXI PBR texture baseline cooker.
 *
 * Extracts textures directly from the user's local FFXI .DAT archives,
 * classifies materials (repeating ground/wall tiles vs trim sheets, cutout
 * foliage, characters, and skipped UI/VFX), synthesizes UV-faithful PBR maps
 * in BC7/BC5 DDS with full mipmaps, and writes a ready-to-mount pack.json.
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#endif

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <direct.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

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
#define STBI_MAX_DIMENSIONS 4096
#include "../../third_party/stb/stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "pbr_synth.h"

#define COOK_BATCH_CAP 256u
#define COOK_MAX_JOBS 16

/* --- Cross-platform filesystem, timing, and threading helpers --- */

struct cook_mutex {
#ifdef _WIN32
	CRITICAL_SECTION cs;
#else
	pthread_mutex_t mu;
#endif
};

static void cook_mutex_init(struct cook_mutex *m)
{
#ifdef _WIN32
	InitializeCriticalSection(&m->cs);
#else
	pthread_mutex_init(&m->mu, NULL);
#endif
}

static void cook_mutex_destroy(struct cook_mutex *m)
{
#ifdef _WIN32
	DeleteCriticalSection(&m->cs);
#else
	pthread_mutex_destroy(&m->mu);
#endif
}

static void cook_mutex_lock(struct cook_mutex *m)
{
#ifdef _WIN32
	EnterCriticalSection(&m->cs);
#else
	pthread_mutex_lock(&m->mu);
#endif
}

static void cook_mutex_unlock(struct cook_mutex *m)
{
#ifdef _WIN32
	LeaveCriticalSection(&m->cs);
#else
	pthread_mutex_unlock(&m->mu);
#endif
}

static double cook_now_sec(void)
{
#ifdef _WIN32
	return (double)GetTickCount64() * 0.001;
#else
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int cook_cpu_count(void)
{
	int n = 4;

#ifdef _WIN32
	SYSTEM_INFO si;

	GetSystemInfo(&si);
	n = (int)si.dwNumberOfProcessors;
#else
	long c = sysconf(_SC_NPROCESSORS_ONLN);

	if (c > 0)
		n = (int)c;
#endif
	if (n < 1)
		n = 1;
	if (n > COOK_MAX_JOBS)
		n = COOK_MAX_JOBS;
	return n;
}

static int cook_file_exists(const char *path)
{
#ifdef _WIN32
	struct _stat st;

	return _stat(path, &st) == 0 && (st.st_mode & _S_IFREG) != 0;
#else
	struct stat st;

	return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

static int cook_is_dir(const char *path)
{
#ifdef _WIN32
	struct _stat st;

	return _stat(path, &st) == 0 && (st.st_mode & _S_IFDIR) != 0;
#else
	struct stat st;

	return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static int cook_mkdir_one(const char *path)
{
#ifdef _WIN32
	if (_mkdir(path) == 0 || errno == EEXIST)
		return 1;
	return cook_is_dir(path);
#else
	if (mkdir(path, 0755) == 0 || errno == EEXIST)
		return 1;
	return cook_is_dir(path);
#endif
}

static int cook_mkdir_p(const char *path)
{
	char tmp[768];
	size_t len;

	if (!path || !path[0])
		return 0;
	snprintf(tmp, sizeof(tmp), "%s", path);
	len = strlen(tmp);
	while (len > 1u && (tmp[len - 1u] == '/' || tmp[len - 1u] == '\\'))
		tmp[--len] = '\0';
	for (size_t i = 1; i < len; ++i) {
		if (tmp[i] == '/' || tmp[i] == '\\') {
			char ch = tmp[i];

			if (i == 2u && tmp[1] == ':')
				continue;
			tmp[i] = '\0';
			if (!cook_mkdir_one(tmp))
				return 0;
			tmp[i] = ch;
		}
	}
	return cook_mkdir_one(tmp);
}

static int ends_with_dat(const char *name)
{
	size_t n = strlen(name);

	if (n < 4u)
		return 0;
	name += n - 4u;
	return name[0] == '.' && tolower((unsigned char)name[1]) == 'd' &&
	       tolower((unsigned char)name[2]) == 'a' &&
	       tolower((unsigned char)name[3]) == 't';
}

/* --- Dynamic path list and open-addressed hash set --- */

struct path_list {
	char **items;
	size_t count;
	size_t cap;
};

static int path_list_push(struct path_list *pl, const char *path)
{
	char *dup;
	size_t n;

	if (pl->count == pl->cap) {
		size_t ncap = pl->cap ? pl->cap * 2u : 256u;
		char **ni = (char **)realloc(pl->items, ncap * sizeof(*ni));

		if (!ni)
			return 0;
		pl->items = ni;
		pl->cap = ncap;
	}
	n = strlen(path) + 1u;
	dup = (char *)malloc(n);
	if (!dup)
		return 0;
	memcpy(dup, path, n);
	pl->items[pl->count++] = dup;
	return 1;
}

static void path_list_free(struct path_list *pl)
{
	for (size_t i = 0; i < pl->count; ++i)
		free(pl->items[i]);
	free(pl->items);
	memset(pl, 0, sizeof(*pl));
}

static int cmp_str_ptr(const void *a, const void *b)
{
	const char *const *sa = (const char *const *)a;
	const char *const *sb = (const char *const *)b;

	return strcmp(*sa, *sb);
}

static void walk_dat_dir(const char *dir, struct path_list *out)
{
#ifdef _WIN32
	char pat[768];
	WIN32_FIND_DATAA fd;
	HANDLE h;

	snprintf(pat, sizeof(pat), "%s\\*", dir);
	h = FindFirstFileExA(pat, FindExInfoBasic, &fd, FindExSearchNameMatch,
			     NULL, 0);
	if (h == INVALID_HANDLE_VALUE)
		return;
	do {
		char sub[768];

		if (!strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, ".."))
			continue;
		snprintf(sub, sizeof(sub), "%s/%s", dir, fd.cFileName);
		if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
			walk_dat_dir(sub, out);
		else if (ends_with_dat(fd.cFileName))
			path_list_push(out, sub);
	} while (FindNextFileA(h, &fd));
	FindClose(h);
#else
	void *dh = opendir(dir);
	struct dirent *de;

	if (!dh)
		return;
	while ((de = readdir((DIR *)dh)) != NULL) {
		char sub[768];

		if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
			continue;
		snprintf(sub, sizeof(sub), "%s/%s", dir, de->d_name);
		if (cook_is_dir(sub))
			walk_dat_dir(sub, out);
		else if (ends_with_dat(de->d_name))
			path_list_push(out, sub);
	}
	closedir((DIR *)dh);
#endif
}

struct hash_set {
	uint64_t *keys;
	size_t cap;
	size_t count;
};

static size_t hset_slot(uint64_t k, size_t cap)
{
	k ^= k >> 33;
	k *= 0xff51afd7ed558ccdull;
	k ^= k >> 33;
	return (size_t)(k & (cap - 1u));
}

static int hset_grow(struct hash_set *hs, size_t ncap)
{
	uint64_t *nk = (uint64_t *)calloc(ncap, sizeof(*nk));

	if (!nk)
		return 0;
	for (size_t i = 0; i < hs->cap; ++i) {
		uint64_t k = hs->keys[i];
		size_t s;

		if (!k)
			continue;
		s = hset_slot(k, ncap);
		while (nk[s])
			s = (s + 1u) & (ncap - 1u);
		nk[s] = k;
	}
	free(hs->keys);
	hs->keys = nk;
	hs->cap = ncap;
	return 1;
}

/* Returns 1 if key was newly inserted, 0 if already present. */
static int hset_insert(struct hash_set *hs, uint64_t key)
{
	size_t s;

	if (!key)
		key = 1ull;
	if ((hs->count + 1u) * 10u >= hs->cap * 7u) {
		size_t ncap = hs->cap ? hs->cap * 2u : 4096u;

		if (!hset_grow(hs, ncap))
			return 0;
	}
	s = hset_slot(key, hs->cap);
	while (hs->keys[s]) {
		if (hs->keys[s] == key)
			return 0;
		s = (s + 1u) & (hs->cap - 1u);
	}
	hs->keys[s] = key;
	hs->count++;
	return 1;
}

static int hset_has(const struct hash_set *hs, uint64_t key)
{
	size_t s;

	if (!hs->cap)
		return 0;
	s = hset_slot(key, hs->cap);
	while (hs->keys[s]) {
		if (hs->keys[s] == key)
			return 1;
		s = (s + 1u) & (hs->cap - 1u);
	}
	return 0;
}

static void hset_free(struct hash_set *hs)
{
	free(hs->keys);
	memset(hs, 0, sizeof(*hs));
}

/* --- Multithreaded cooking batch --- */

struct cook_job {
	struct pbr_dat_tex tex;
	struct pbr_class_info ci;
};

struct cook_batch {
	struct cook_job jobs[COOK_BATCH_CAP];
	size_t count;
	size_t next;
	const char *mats_dir;
	const char *art_dir;
	uint32_t scale;
	struct cook_mutex mu;
	size_t cooked;
	size_t failed;
};

/* A painted replacement supplies RGB only. The game owns the alpha mask. */
static int cook_material(struct cook_batch *b, const struct cook_job *job)
{
	const struct pbr_dat_tex *t = &job->tex;
	struct pbr_dat_tex art = { 0 };
	int ok;

	if (b->art_dir) {
		char path[1024];
		int w, h, n;
		FILE *file;

		n = snprintf(path, sizeof(path), "%s/%016llx.png", b->art_dir,
			     (unsigned long long)t->hash);
		if (n < 0 || (size_t)n >= sizeof(path))
			return 0;
		file = fopen(path, "rb");
		if (file) {
			art.rgba = stbi_load_from_file(file, &w, &h, NULL,
						       STBI_rgb_alpha);
			fclose(file);
			if (!art.rgba || w < (int)t->w || h < (int)t->h ||
			    w % t->w || h % t->h || w / t->w != h / t->h ||
			    w / t->w > 8) {
				fprintf(stderr, "Invalid art %s\n", path);
				stbi_image_free(art.rgba);
				return 0;
			}
			art.w = w;
			art.h = h;
		} else if (errno != ENOENT) {
			perror(path);
			return 0;
		}
	}
	ok = synth_cook_material(t, &job->ci, b->mats_dir, b->scale,
				 art.rgba ? &art : NULL);
	stbi_image_free(art.rgba);
	return ok;
}

static void cook_worker_run(struct cook_batch *b)
{
	for (;;) {
		size_t idx;
		int ok;

		cook_mutex_lock(&b->mu);
		idx = b->next;
		if (idx < b->count)
			b->next++;
		cook_mutex_unlock(&b->mu);
		if (idx >= b->count)
			break;
		ok = cook_material(b, &b->jobs[idx]);
		cook_mutex_lock(&b->mu);
		if (ok)
			b->cooked++;
		else
			b->failed++;
		cook_mutex_unlock(&b->mu);
	}
}

#ifdef _WIN32
static DWORD WINAPI cook_worker_trampoline(LPVOID arg)
{
	cook_worker_run((struct cook_batch *)arg);
	return 0;
}
#else
static void *cook_worker_trampoline(void *arg)
{
	cook_worker_run((struct cook_batch *)arg);
	return NULL;
}
#endif

static void cook_batch_flush(struct cook_batch *b, int njobs)
{
	int nt;

	if (!b->count)
		return;
	b->next = 0;
	nt = njobs;
	if ((size_t)nt > b->count)
		nt = (int)b->count;
	if (nt <= 1) {
		cook_worker_run(b);
	} else {
#ifdef _WIN32
		HANDLE th[COOK_MAX_JOBS];
		int started = 0;

		for (int i = 0; i < nt; ++i) {
			th[i] = CreateThread(NULL, 0, cook_worker_trampoline, b,
					     0, NULL);
			if (th[i])
				started++;
		}
		if (!started)
			cook_worker_run(b);
		for (int i = 0; i < nt; ++i) {
			if (th[i]) {
				WaitForSingleObject(th[i], INFINITE);
				CloseHandle(th[i]);
			}
		}
#else
		pthread_t th[COOK_MAX_JOBS];
		int ok_th[COOK_MAX_JOBS];
		int started = 0;

		for (int i = 0; i < nt; ++i) {
			ok_th[i] = pthread_create(&th[i], NULL,
						  cook_worker_trampoline,
						  b) == 0;
			if (ok_th[i])
				started++;
		}
		if (!started)
			cook_worker_run(b);
		for (int i = 0; i < nt; ++i) {
			if (ok_th[i])
				pthread_join(th[i], NULL);
		}
#endif
	}
	for (size_t i = 0; i < b->count; ++i)
		dat_tex_free(&b->jobs[i].tex);
	b->count = 0;
}

/* --- Cooker state and DAT callback --- */

struct cook_cfg {
	const char *game_dir;
	const char *out_dir;
	const char *pack_name;
	const char *report_path;
	const char *source_dir;
	int priority;
	uint32_t scale;
	int njobs;
	int all_zones;
	int want_chars;
	int dry_run;
	int force;
	int compact;
	int reconstruct;
};

static const struct {
	const char *name;
	enum pbr_mortar mortar;
	enum pbr_mat_class finish;
} surfaces[] = {
	{ "--light-mortar", MORTAR_LIGHT, MAT_SKIP },
	{ "--masked-mortar", MORTAR_LIGHT, MAT_TRIM },
	{ "--dark-mortar", MORTAR_DARK, MAT_SKIP },
	{ "surface", MORTAR_NONE, MAT_CLASS_COUNT },
	{ "foliage", MORTAR_NONE, MAT_FOLIAGE },
	{ "wood", MORTAR_NONE, MAT_WOOD },
	{ "stone", MORTAR_NONE, MAT_STONE },
	{ "tile", MORTAR_NONE, MAT_TILE },
	{ "trim", MORTAR_NONE, MAT_TRIM },
	{ "metal", MORTAR_NONE, MAT_METAL },
	{ "cloth", MORTAR_NONE, MAT_CLOTH },
};

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

struct cook_ctx {
	struct cook_cfg cfg;
	char mats_dir[768];
	struct hash_set seen;
	struct hash_set selected[ARRAY_SIZE(surfaces)];
	size_t requested, matched;
	struct cook_batch batch;
	FILE *report;
	size_t dats_scanned;
	size_t dats_matched;
	size_t tex_total;
	size_t tex_unique;
	size_t tex_skipped;
	size_t tex_cached;
	size_t class_counts[MAT_CLASS_COUNT];
	size_t tileable_count;
};

static void free_selection(struct cook_ctx *ctx)
{
	for (size_t i = 0; i < ARRAY_SIZE(surfaces); ++i)
		hset_free(&ctx->selected[i]);
}

static size_t find_surface(const struct cook_ctx *ctx, uint64_t hash)
{
	for (size_t i = 0; i < ARRAY_SIZE(surfaces); ++i) {
		if (hset_has(&ctx->selected[i], hash))
			return i;
	}
	return ARRAY_SIZE(surfaces);
}

static int select_surface(struct cook_ctx *ctx, const char *kind, const char *s)
{
	uint64_t hash;

	if (strlen(s) != 16 || strspn(s, "0123456789abcdefABCDEF") != 16)
		return 0;
	hash = strtoull(s, NULL, 16);
	if (!hash || find_surface(ctx, hash) != ARRAY_SIZE(surfaces))
		return 0;
	for (size_t i = 0; i < ARRAY_SIZE(surfaces); ++i) {
		if (!strcmp(kind, surfaces[i].name) &&
		    hset_insert(&ctx->selected[i], hash)) {
			ctx->requested++;
			return 1;
		}
	}
	return 0;
}

static const char *alpha_name(enum pbr_alpha_mode m)
{
	if (m == ALPHA_CUTOUT)
		return "cutout";
	if (m == ALPHA_SOFT)
		return "soft";
	return "opaque";
}

static int write_source(const char *dir, const struct pbr_dat_tex *tex)
{
	char path[768];
	size_t pixels = (size_t)tex->w * tex->h;
	FILE *f;
	int n, ok;

	n = snprintf(path, sizeof(path), "%s/%016llx.rgba", dir,
		     (unsigned long long)tex->hash);
	if (n < 0 || (size_t)n >= sizeof(path))
		return 0;
	f = fopen(path, "wb");
	if (!f)
		return 0;
	ok = fwrite(tex->rgba, 4, pixels, f) == pixels;
	return !fclose(f) && ok;
}

static int on_dat_tex(struct pbr_dat_tex *tex, void *vctx)
{
	struct cook_ctx *ctx = (struct cook_ctx *)vctx;
	struct pbr_class_info ci;

	ctx->tex_total++;
	if (!hset_insert(&ctx->seen, tex->hash))
		return 1;
	ctx->tex_unique++;
	pbr_classify_tex(tex, &ci);
	if (ctx->requested) {
		size_t i = find_surface(ctx, tex->hash);
		int masked = 0;

		if (i == ARRAY_SIZE(surfaces))
			return 1;
		if (surfaces[i].mortar) {
			masked = surfaces[i].finish == MAT_TRIM;
			if (masked && (ci.alpha_mode != ALPHA_CUTOUT ||
				       ci.cls != MAT_TRIM))
				return 1;
			if (!synth_masonry_preset(&ci, tex, surfaces[i].mortar))
				return 1;
		} else if (surfaces[i].finish == MAT_CLASS_COUNT) {
			if (!synth_surface_preset(&ci, tex))
				return 1;
		} else if (!synth_detail_preset(&ci, tex, surfaces[i].finish)) {
			return 1;
		}
		ci.compact = ctx->cfg.compact;
		ci.reconstruct = ctx->cfg.reconstruct &&
				 (ci.alpha_mode == ALPHA_OPAQUE || masked) &&
				 (ci.mortar || surfaces[i].finish == MAT_STONE);
		ctx->matched++;
	}
	ctx->class_counts[ci.cls]++;
	if (ci.tileable)
		ctx->tileable_count++;
	if (ctx->report) {
		fprintf(ctx->report,
			"%016llx\t%s\t%s\t%s\t%u\t%u\t%s\t%s\t%d\t%.2f\t%.2f\t%.3f\t%.2f\n",
			(unsigned long long)tex->hash, tex->dat_rel,
			tex->category, tex->name, tex->w, tex->h,
			ci.preset.name, alpha_name(ci.alpha_mode), ci.tileable,
			ci.tile_h, ci.tile_v, ci.preset.pom_scale,
			ci.preset.wet_zone);
	}
	if (ctx->cfg.source_dir && !write_source(ctx->cfg.source_dir, tex)) {
		fprintf(stderr, "Failed to export %016llx.rgba\n",
			(unsigned long long)tex->hash);
		ctx->batch.failed++;
		return 1;
	}
	if (ci.cls == MAT_SKIP) {
		ctx->tex_skipped++;
		return 1;
	}
	if (ctx->cfg.dry_run)
		return 1;
	if (!ctx->cfg.force) {
		char p_mat[768], p_alb[768];

		snprintf(p_mat, sizeof(p_mat), "%s/%016llx.mat", ctx->mats_dir,
			 (unsigned long long)tex->hash);
		snprintf(p_alb, sizeof(p_alb), "%s/%016llx_albedo.dds",
			 ctx->mats_dir, (unsigned long long)tex->hash);
		if (cook_file_exists(p_mat) && cook_file_exists(p_alb)) {
			ctx->tex_cached++;
			return 1;
		}
	}
	ctx->batch.jobs[ctx->batch.count].tex = *tex;
	ctx->batch.jobs[ctx->batch.count].ci = ci;
	ctx->batch.count++;
	if (ctx->batch.count >= COOK_BATCH_CAP)
		cook_batch_flush(&ctx->batch, ctx->cfg.njobs);
	return 0;
}

static void rel_dat_name(const char *path, const char *game_dir, char *out,
			 size_t cap)
{
	if (game_dir && game_dir[0]) {
		size_t gl = strlen(game_dir);

		if (!strncmp(path, game_dir, gl) &&
		    (path[gl] == '/' || path[gl] == '\\')) {
			snprintf(out, cap, "%s", path + gl + 1u);
			return;
		}
	}
	snprintf(out, cap, "%s", path);
}

static void process_dat_file(struct cook_ctx *ctx, const char *path,
			     int filter_prov)
{
	size_t sz = 0;
	uint8_t *buf = dat_read_file(path, &sz);
	char rel[128];
	int prov;

	ctx->dats_scanned++;
	if (!buf)
		return;
	prov = dat_classify_buffer(buf, sz);
	if (filter_prov) {
		int want = (ctx->cfg.all_zones && prov == DAT_PROV_ZONE) ||
			   (ctx->cfg.want_chars && prov == DAT_PROV_SKEL);

		if (!want) {
			free(buf);
			return;
		}
	}
	ctx->dats_matched++;
	rel_dat_name(path, ctx->cfg.game_dir, rel, sizeof(rel));
	dat_walk_textures(buf, sz, rel, on_dat_tex, ctx);
	free(buf);
}

static int resolve_zone_path(const char *game_dir, uint32_t zone_id, char *out,
			     size_t cap)
{
	uint32_t fid = dat_zone_fid(zone_id);
	size_t n;

	if (!fid || !dat_resolve_fid(game_dir, fid, out, cap))
		return 0;
	if (cook_file_exists(out))
		return 1;
	n = strlen(out);
	if (n >= 4u && !strcmp(out + n - 4u, ".DAT")) {
		memcpy(out + n - 4u, ".dat", 4);
		if (cook_file_exists(out))
			return 1;
	}
	return 0;
}

static int parse_zone_list(const char *spec, const char *game_dir,
			   struct path_list *out)
{
	const char *p = spec;

	while (*p) {
		char *end = NULL;
		unsigned long a, b;

		while (*p == ',' || *p == ' ')
			p++;
		if (!*p)
			break;
		a = strtoul(p, &end, 10);
		if (end == p)
			return 0;
		b = a;
		p = end;
		if (*p == '-') {
			p++;
			b = strtoul(p, &end, 10);
			if (end == p || b < a)
				return 0;
			p = end;
		}
		for (unsigned long z = a; z <= b; ++z) {
			char dp[768];

			if (resolve_zone_path(game_dir, (uint32_t)z, dp,
					      sizeof(dp)))
				path_list_push(out, dp);
			else
				fprintf(stderr,
					"pbr_cook: zone %lu not found in VTABLE\n",
					z);
		}
		if (*p == ',')
			p++;
	}
	return 1;
}

static int write_pack_json(const struct cook_cfg *cfg)
{
	char jp[768];
	FILE *f;

	snprintf(jp, sizeof(jp), "%s/pack.json", cfg->out_dir);
	f = fopen(jp, "wb");
	if (!f)
		return 0;
	fprintf(f, "{\n");
	fprintf(f, "  \"name\": \"%s\",\n", cfg->pack_name);
	fprintf(f, "  \"version\": 1,\n");
	fprintf(f, "  \"priority\": %d,\n", cfg->priority);
	fprintf(f, "  \"materials_dir\": \"materials\",\n");
	fprintf(f, "  \"zones_dir\": \"zones\",\n");
	fprintf(f, "  \"models_dir\": \"models\"\n");
	fprintf(f, "}\n");
	fclose(f);
	return 1;
}

static const char encode_usage[] =
	"  --encode-dds albedo|normal|orm IN.png OUT.dds [--skip-mips 0|1|2]\n";

static int encode_map(int argc, char **argv)
{
	int w, h, ok, normal, skip = 0;
	uint8_t *rgba;
	FILE *out;

	if ((argc != 5 && argc != 7) ||
	    (strcmp(argv[2], "normal") && strcmp(argv[2], "albedo") &&
	     strcmp(argv[2], "orm"))) {
		fputs(encode_usage, stderr);
		return 1;
	}
	if (argc == 7) {
		if (strcmp(argv[5], "--skip-mips") || strlen(argv[6]) != 1 ||
		    argv[6][0] < '0' || argv[6][0] > '2') {
			fputs(encode_usage, stderr);
			return 1;
		}
		skip = argv[6][0] - '0';
	}
	normal = !strcmp(argv[2], "normal");
	rgba = stbi_load(argv[3], &w, &h, NULL, STBI_rgb_alpha);
	if (!rgba) {
		fprintf(stderr, "Cannot read PNG %s\n", argv[3]);
		return 1;
	}
	out = fopen(argv[4], "wbx");
	if (!out) {
		perror(argv[4]);
		stbi_image_free(rgba);
		return 1;
	}
	ok = synth_encode_dds(out, rgba, w, h, normal,
			      normal ? MIP_NORMAL : MIP_AVERAGE, skip);
	stbi_image_free(rgba);
	if (fclose(out) || !ok) {
		fprintf(stderr, "Cannot write DDS %s\n", argv[4]);
		remove(argv[4]);
		return 1;
	}
	return 0;
}

static void print_usage(FILE *f)
{
	fprintf(f, "Usage: pbr_cook [options]\n");
	fputs(encode_usage, f);
	fprintf(f, "  --game <dir>      FFXI install directory\n");
	fprintf(f, "  --out <dir>       Output PBR pack directory\n");
	fprintf(f,
		"  --zones <list>    Zone ids or ranges (e.g. 235,236,196)\n");
	fprintf(f, "  --all-zones       Cook all zone DATs in ROM..ROM10\n");
	fprintf(f,
		"  --chars           Include character/NPC/mob skeletal DATs\n");
	fprintf(f,
		"  --dat <file>      Cook an explicit .DAT file (repeatable)\n");
	fprintf(f,
		"  --scale <1|2>     Upscale factor (default 2, max 1024px)\n");
	fprintf(f,
		"  --light-mortar H  Select a tile with pale joints by hash\n"
		"  --dark-mortar H   Select a tile with dark joints by hash\n"
		"  --masked-mortar H Select a masked wall with pale joints\n"
		"  --detail KIND H   Wood, stone, tile, trim, metal or cloth\n"
		"                    Use surface for 4x detail or foliage\n"
		"                    for 4x leaf cutouts\n"
		"                    Repeat to cook only selected materials\n"
		"                    Up to 8x for selections (max 4096px)\n"
		"  --reconstruct-stone  Separate baked light and roughness\n"
		"                    for opaque stone and reviewed masked walls\n"
		"  --compact         Reduce selected normal and ORM maps\n"
		"  --art-dir DIR     Optional RGB art for selections, H.png\n");
	fprintf(f,
		"  --jobs <N>        Worker thread count (default CPU count)\n");
	fprintf(f,
		"  --name <str>      pack.json name (default pbr-baseline)\n");
	fprintf(f, "  --priority <int>  pack.json priority (default 10)\n");
	fprintf(f,
		"  --report <tsv>    Write per-texture classification TSV\n");
	fprintf(f, "  --source-dir DIR  Save H.rgba during a dry run\n");
	fprintf(f,
		"  --dry-run         Classify only, write no DDS/.mat files\n");
	fprintf(f, "  --force           Overwrite existing cooked materials\n");
}

int main(int argc, char **argv)
{
	struct cook_ctx ctx;
	struct path_list explicit_dats;
	struct path_list scanned_dats;
	const char *zones_spec = NULL;
	double t0 = cook_now_sec();
	int status = 1;

	if (argc > 1 && !strcmp(argv[1], "--encode-dds"))
		return encode_map(argc, argv);
	memset(&ctx, 0, sizeof(ctx));
	memset(&explicit_dats, 0, sizeof(explicit_dats));
	memset(&scanned_dats, 0, sizeof(scanned_dats));
	ctx.cfg.pack_name = "pbr-baseline";
	ctx.cfg.priority = 10;
	ctx.cfg.scale = 2u;
	ctx.cfg.njobs = cook_cpu_count();

	for (int i = 1; i < argc; ++i) {
		const char *a = argv[i];

		if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
			print_usage(stdout);
			status = 0;
			goto out;
		} else if (!strcmp(a, "--game") && i + 1 < argc) {
			ctx.cfg.game_dir = argv[++i];
		} else if (!strcmp(a, "--out") && i + 1 < argc) {
			ctx.cfg.out_dir = argv[++i];
		} else if (!strcmp(a, "--zones") && i + 1 < argc) {
			zones_spec = argv[++i];
		} else if (!strcmp(a, "--dat") && i + 1 < argc) {
			path_list_push(&explicit_dats, argv[++i]);
		} else if (!strcmp(a, "--all-zones")) {
			ctx.cfg.all_zones = 1;
		} else if (!strcmp(a, "--chars")) {
			ctx.cfg.want_chars = 1;
		} else if (!strcmp(a, "--art-dir") && i + 1 < argc) {
			ctx.batch.art_dir = argv[++i];
		} else if (!strcmp(a, "--reconstruct-stone")) {
			ctx.cfg.reconstruct = 1;
		} else if (!strcmp(a, "--compact")) {
			ctx.cfg.compact = 1;
		} else if (!strcmp(a, "--light-mortar") ||
			   !strcmp(a, "--dark-mortar") ||
			   !strcmp(a, "--masked-mortar") ||
			   !strcmp(a, "--detail")) {
			const char *kind = a;

			if (!strcmp(a, "--detail")) {
				if (i + 1 >= argc || argv[i + 1][0] == '-') {
					fprintf(stderr,
						"Missing detail kind\n");
					goto out;
				}
				kind = argv[++i];
			}
			if (i + 1 >= argc ||
			    !select_surface(&ctx, kind, argv[++i])) {
				fprintf(stderr, "Invalid selection: %s %s\n",
					kind, argv[i]);
				goto out;
			}
		} else if (!strcmp(a, "--scale") && i + 1 < argc) {
			int s = atoi(argv[++i]);

			ctx.cfg.scale = s == 1 ? 1u : 2u;
		} else if (!strcmp(a, "--jobs") && i + 1 < argc) {
			int j = atoi(argv[++i]);

			if (j < 1)
				j = 1;
			if (j > COOK_MAX_JOBS)
				j = COOK_MAX_JOBS;
			ctx.cfg.njobs = j;
		} else if (!strcmp(a, "--name") && i + 1 < argc) {
			ctx.cfg.pack_name = argv[++i];
		} else if (!strcmp(a, "--priority") && i + 1 < argc) {
			ctx.cfg.priority = atoi(argv[++i]);
		} else if (!strcmp(a, "--report") && i + 1 < argc) {
			ctx.cfg.report_path = argv[++i];
		} else if (!strcmp(a, "--source-dir") && i + 1 < argc) {
			ctx.cfg.source_dir = argv[++i];
		} else if (!strcmp(a, "--dry-run")) {
			ctx.cfg.dry_run = 1;
		} else if (!strcmp(a, "--force")) {
			ctx.cfg.force = 1;
		} else {
			fprintf(stderr, "pbr_cook: unknown option '%s'\n", a);
			print_usage(stderr);
			goto out;
		}
	}

	if (ctx.cfg.reconstruct && !ctx.requested) {
		fprintf(stderr, "--reconstruct-stone needs a selection\n");
		goto out;
	}
	if (ctx.cfg.compact && !ctx.requested) {
		fprintf(stderr, "--compact needs a selection\n");
		goto out;
	}
	if (ctx.batch.art_dir &&
	    (!ctx.requested || !cook_is_dir(ctx.batch.art_dir))) {
		fprintf(stderr, "--art-dir needs a folder and a selection\n");
		goto out;
	}
	if (ctx.cfg.source_dir &&
	    (!ctx.cfg.dry_run || !cook_is_dir(ctx.cfg.source_dir))) {
		fprintf(stderr, "--source-dir needs --dry-run and a folder\n");
		goto out;
	}
	if (!zones_spec && !ctx.cfg.all_zones && !ctx.cfg.want_chars &&
	    !explicit_dats.count) {
		fprintf(stderr,
			"pbr_cook: pass --zones, --all-zones, --chars, or --dat\n");
		print_usage(stderr);
		goto out;
	}
	if ((zones_spec || ctx.cfg.all_zones || ctx.cfg.want_chars) &&
	    !ctx.cfg.game_dir) {
		fprintf(stderr, "pbr_cook: --game <dir> is required\n");
		goto out;
	}
	if (!ctx.cfg.dry_run && !ctx.cfg.out_dir) {
		fprintf(stderr,
			"pbr_cook: --out <dir> is required unless --dry-run\n");
		goto out;
	}
	if (zones_spec &&
	    !parse_zone_list(zones_spec, ctx.cfg.game_dir, &explicit_dats)) {
		fprintf(stderr, "pbr_cook: invalid --zones list '%s'\n",
			zones_spec);
		goto out;
	}

	if (!ctx.cfg.dry_run) {
		snprintf(ctx.mats_dir, sizeof(ctx.mats_dir), "%s/materials",
			 ctx.cfg.out_dir);
		if (!cook_mkdir_p(ctx.mats_dir)) {
			fprintf(stderr, "pbr_cook: failed to create %s\n",
				ctx.mats_dir);
			goto out;
		}
		if (!write_pack_json(&ctx.cfg)) {
			fprintf(stderr,
				"pbr_cook: failed to write pack.json\n");
			goto out;
		}
	}
	if (ctx.cfg.report_path) {
		ctx.report = fopen(ctx.cfg.report_path, "wb");
		if (!ctx.report) {
			fprintf(stderr, "pbr_cook: failed to open report %s\n",
				ctx.cfg.report_path);
			goto out;
		}
		fprintf(ctx.report,
			"hash\tdat\tcat\tname\tw\th\tclass\talpha\ttileable\ttile_h\ttile_v\tpom\twet\n");
	}

	cook_mutex_init(&ctx.batch.mu);
	ctx.batch.mats_dir = ctx.mats_dir;
	ctx.batch.scale = ctx.cfg.scale;

	for (size_t i = 0; i < explicit_dats.count; ++i)
		process_dat_file(&ctx, explicit_dats.items[i], 0);

	if (ctx.cfg.all_zones || ctx.cfg.want_chars) {
		for (int r = 1; r <= 10; ++r) {
			char rdir[768];

			if (r == 1)
				snprintf(rdir, sizeof(rdir), "%s/ROM",
					 ctx.cfg.game_dir);
			else
				snprintf(rdir, sizeof(rdir), "%s/ROM%d",
					 ctx.cfg.game_dir, r);
			if (cook_is_dir(rdir))
				walk_dat_dir(rdir, &scanned_dats);
		}
		if (scanned_dats.count > 1u)
			qsort(scanned_dats.items, scanned_dats.count,
			      sizeof(char *), cmp_str_ptr);
		for (size_t i = 0; i < scanned_dats.count; ++i)
			process_dat_file(&ctx, scanned_dats.items[i], 1);
	}

	cook_batch_flush(&ctx.batch, ctx.cfg.njobs);
	cook_mutex_destroy(&ctx.batch.mu);
	if (ctx.report)
		fclose(ctx.report);

	if (ctx.matched != ctx.requested) {
		fprintf(stderr, "pbr_cook: matched %zu of %zu selections\n",
			ctx.matched, ctx.requested);
		ctx.batch.failed += ctx.requested - ctx.matched;
	}
	fprintf(stderr,
		"pbr_cook: dats=%zu matched=%zu tex=%zu unique=%zu cooked=%zu cached=%zu skipped=%zu failed=%zu tileable=%zu time=%.2fs\n",
		ctx.dats_scanned, ctx.dats_matched, ctx.tex_total,
		ctx.tex_unique, ctx.batch.cooked, ctx.tex_cached,
		ctx.tex_skipped, ctx.batch.failed, ctx.tileable_count,
		cook_now_sec() - t0);
	fprintf(stderr, "pbr_cook: classes:");
	for (int c = 0; c < MAT_CLASS_COUNT; ++c) {
		if (ctx.class_counts[c])
			fprintf(stderr, " %s=%zu", PBR_PRESETS[c].name,
				ctx.class_counts[c]);
	}
	fprintf(stderr, "\n");

	status = ctx.batch.failed ? 1 : 0;
out:
	free_selection(&ctx);
	hset_free(&ctx.seen);
	path_list_free(&explicit_dats);
	path_list_free(&scanned_dats);
	return status;
}
