/*
 * Layered PBR override pack loader, DDS parser, and async decode queue.
 *
 * Keeps disk I/O, JSON parsing, DDS validation, and PNG decoding off the
 * render thread and independent of any graphics API.
 */
#ifndef XI_GFX_PBR_PACK_H
#define XI_GFX_PBR_PACK_H

#include <stddef.h>
#include <stdint.h>

enum {
	PBR_ON = 1,
	PBR_DELIT = 2,
	PBR_WATER = 4,
	PBR_KEEP_ALPHA = 8,
	PBR_HAS_ALBEDO = 16,
	PBR_POM = 32,
	PBR_WET_ZONE = 64,
	PBR_PROP = 128,
	PBR_ANTITILE = 256,
	PBR_UNTEX = 512,
	PBR_FIXED_ALBEDO = 1u << 12,
	PBR_FOLIAGE = 1u << 13,
	PBR_REEDS = 1u << 14,
	PBR_SPRIG = 1u << 16,
	PBR_MOSS = 1u << 17,
	PBR_FROND = 1u << 18,
	PBR_BARK = 1u << 19,
	PBR_PALE = 1u << 20,
	PBR_PALM = 1u << 21,
	PBR_MASONRY = 1u << 22,
	PBR_DOOR_BEVEL_MASK = 1u << 23,
	PBR_SOURCE_CUTOUT = 1u << 24,
	PBR_PAINTED_SHADE = 1u << 27,
};

enum GfxPbrFmt {
	GFX_PBR_FMT_NONE = 0,
	GFX_PBR_FMT_RGBA8 = 1,
	GFX_PBR_FMT_BC1 = 2,
	GFX_PBR_FMT_BC3 = 3,
	GFX_PBR_FMT_BC4 = 4,
	GFX_PBR_FMT_BC5 = 5,
	GFX_PBR_FMT_BC7 = 6,
};

#define GFX_PBR_MAX_MIPS 16
#define GFX_PBR_MAX_HIDES 128
#define GFX_PBR_MAX_ZONE_MESHES 64
#define GFX_PBR_MAX_ZONE_LIGHTS 32
#define GFX_PBR_MAX_BONE_MAP 128

enum GfxPbrModelKind {
	GFX_PBR_MODEL_NONE = 0,
	GFX_PBR_MODEL_CHAR = 1,
	GFX_PBR_MODEL_PROP = 2,
};

enum GfxPbrCoordSpace {
	GFX_PBR_SPACE_FFXI = 0,
	GFX_PBR_SPACE_GLTF = 1,
};

struct GfxPbrModelSpec {
	uint32_t id;
	enum GfxPbrModelKind kind;
	enum GfxPbrCoordSpace space;
	uint64_t mesh_hash;
	uint64_t tex_hash;
	uint16_t race;
	uint16_t slot;
	uint16_t look_id;
	uint16_t default_bone;
	uint32_t bone_map_len;
	uint8_t bone_map[GFX_PBR_MAX_BONE_MAP];
	float scale;
	float offset[3];
	float rot_deg;
	float emissive[3];
	int fit_bounds;
	int double_sided;
	int alpha_test;
	int priority;
	char name[64];
	char glb_path[640];
};

struct GfxPbrMip {
	uint32_t offset;
	uint32_t size;
	uint32_t w;
	uint32_t h;
};

struct GfxPbrImage {
	enum GfxPbrFmt fmt;
	uint32_t w;
	uint32_t h;
	uint32_t levels;
	struct GfxPbrMip mips[GFX_PBR_MAX_MIPS];
	uint8_t *data;
	size_t data_size;
	size_t vram_bytes;
};

struct GfxPbrMatParams {
	float nrm;
	float rough;
	float metal;
	float spec;
	float pom;
	float wet;
	float subsurface;
	float sheen;
	uint32_t flags;
	float canopy[4], bark[4];
	float face_normal;
};

struct pbr_idx_ent;

struct GfxPbrLoadedMat {
	const struct pbr_idx_ent *entry;
	uint64_t hash;
	struct GfxPbrMatParams params;
	struct GfxPbrImage albedo;
	struct GfxPbrImage normal;
	struct GfxPbrImage orm;
	int ok;
};

struct GfxPbrZoneHide {
	uint64_t hash; /* tex_hash (0 if matching by mesh_hash only) */
	uint64_t mesh_hash; /* submesh FNV-1a hash (0 if tex_hash only) */
	int has_box;
	float mn[3];
	float mx[3];
};

struct GfxPbrZoneMesh {
	char glb_path[640];
	enum GfxPbrCoordSpace space;
	int world_space;
	int double_sided;
	int alpha_test;
	int wet;
	int foliage;
	float pos[3];
	float height_y;
	float rot_deg;
	float sx_mul;
	float sz_mul;
	float emissive[3];
	float day_fade; /* Only the emission fades. */
};

struct GfxPbrZoneLight {
	float pos[3];
	float range;
	float col[3];
	float day_fade;
};

/* Some game lights illuminate a wall from well outside the lantern. */
struct GfxPbrHaloMask {
	uint32_t count;
	struct {
		float pos[3], range;
		float quadratic; /* Zero matches any positive falloff. */
	} lights[GFX_PBR_MAX_ZONE_LIGHTS];
};

int gfx_pbr_hide_halo(const struct GfxPbrHaloMask *mask, const float pos[4],
		      const float att[3]);

struct GfxPbrWaterStrip {
	uint64_t hash;
	uint32_t first, count;
};

struct GfxPbrWater {
	uint32_t nstrips, nvertices;
	uint32_t unlifted;
	struct GfxPbrWaterStrip *strips;
	float (*vertices)[4]; /* world XYZ and shore alpha */
};

struct GfxPbrReedBeds {
	uint32_t count;
	struct GfxPbrReedBed *beds;
};

struct GfxPbrZoneCfg {
	int has_water_y;
	float water_y;
	int hide_all;
	uint32_t nhides;
	struct GfxPbrZoneHide hides[GFX_PBR_MAX_HIDES];
	uint64_t *hide_meshes;
	uint32_t nhide_meshes;
	int missing_mesh;
	uint32_t nmeshes;
	struct GfxPbrZoneMesh meshes[GFX_PBR_MAX_ZONE_MESHES];
	uint32_t nlights;
	struct GfxPbrZoneLight lights[GFX_PBR_MAX_ZONE_LIGHTS];
	struct GfxPbrHaloMask no_halo;
	char dir[512];
	int has_marsh_y;
	float marsh_y;
	int has_terrain_y;
	float terrain_y;
	int short_grass;
	uint64_t tree_cutout;
	uint64_t solid_albedo;
	uint32_t ngrass;
	uint64_t grass[8];
};

struct GfxPbrEnvCfg {
	const char *packs;
	const char *dump;
	int global_set;
	int global_val;
	int has_water_y;
	float water_y;
	int sync;
	int no_rt;
	size_t vram_budget;
};

/* Reads shared FFXI_PBR_* environment configuration into out. */
void gfx_pbr_pack_read_env(struct GfxPbrEnvCfg *out);

/* Canonical FNV-1a texture hash (dimensions, D3D format, level-0 bytes). */
uint64_t gfx_pbr_hash_tex(uint32_t w, uint32_t h, uint32_t fmt,
			  const uint8_t *data, size_t bytes);

/*
 * Mounts one or more pack roots (colon-separated on POSIX, semicolon-separated
 * on Windows), reads pack.json priorities, indexes materials, and starts
 * background worker threads when sync_mode is 0. Returns mounted pack count.
 */
int gfx_pbr_pack_init(const char *pack_list, int sync_mode);
void gfx_pbr_pack_shutdown(void);
int gfx_pbr_pack_active(void);

/* O(1) lock-free check against the mounted pack material index. */
int gfx_pbr_pack_has(uint64_t hash);

/* Async settings-only override, borrowed until pack shutdown, or NULL. */
const struct GfxPbrMatParams *gfx_pbr_pack_settings(uint64_t hash);

/* A match is stable until shutdown. Pass zero for texture-only draws. */
const struct pbr_idx_ent *gfx_pbr_pack_match(uint64_t hash, uint64_t mesh);
const struct GfxPbrMatParams *
gfx_pbr_match_settings(const struct pbr_idx_ent *entry);
int gfx_pbr_match_request(const struct pbr_idx_ent *entry);
int gfx_pbr_match_load_sync(const struct pbr_idx_ent *entry,
			    struct GfxPbrLoadedMat *out);

#ifdef XI_STUDIO
int gfx_pbr_pack_edit(const struct pbr_idx_ent *e, const char *file,
		      struct GfxPbrMatParams *params);
#endif

/* Queues an async material load; returns 1 if queued or already in flight. */
int gfx_pbr_pack_request(uint64_t hash);

/* Non-blocking pop of one finished load; caller frees with loaded_free(). */
int gfx_pbr_pack_poll(struct GfxPbrLoadedMat *out);

/* Synchronous material load for sync mode and unit tests. */
int gfx_pbr_pack_load_sync(uint64_t hash, struct GfxPbrLoadedMat *out);

void gfx_pbr_image_free(struct GfxPbrImage *img);
void gfx_pbr_loaded_free(struct GfxPbrLoadedMat *m);

/* Parses a DDS buffer (BC1/BC3/BC4/BC5/BC7/RGBA8) into a tight image copy. */
int gfx_pbr_parse_dds(const uint8_t *buf, size_t len, struct GfxPbrImage *out);

/* Loads a .dds or .png/.jpg file from disk. */
int gfx_pbr_load_image_file(const char *path, struct GfxPbrImage *out);

/* Decodes a PNG/JPEG image buffer in memory into RGBA8 out. */
int gfx_pbr_load_image_mem(const uint8_t *buf, size_t len,
			   struct GfxPbrImage *out);

void gfx_pbr_parse_mat_file(const char *path, struct GfxPbrMatParams *p);

/* Current FFXI zone id (atomic, written by the network packet tap). */
void gfx_pbr_pack_set_zone(uint32_t zone_id);
uint32_t gfx_pbr_pack_get_zone(void);

/* Loads zones/<zone_id>/zone.json (and drop-in *.glb) from mounted packs. */
int gfx_pbr_pack_load_zone(uint32_t zone_id, struct GfxPbrZoneCfg *out);

/* Frees heap allocations inside a GfxPbrZoneCfg filled by load_zone. */
void gfx_pbr_zone_cfg_free(struct GfxPbrZoneCfg *cfg);

/*
 * Loads the highest priority valid water.bin independently of zone.json.
 * Returns zero with empty output on failure. Free before reusing out.
 */
int gfx_pbr_load_water(uint32_t zone_id, struct GfxPbrWater *out);
void gfx_pbr_water_free(struct GfxPbrWater *water);
int gfx_pbr_water_matches(const struct GfxPbrWater *water, uint32_t prim,
			  uint32_t count, const uint8_t *data, size_t bytes);

/* Load the highest priority valid reeds.bin. Free before reusing out. */
int gfx_pbr_load_reed_beds(uint32_t zone_id, struct GfxPbrReedBeds *out);
void gfx_pbr_reed_beds_free(struct GfxPbrReedBeds *beds);

/* Three world XZ points in increasing U identify nine borrowed extensions. */
const float *gfx_pbr_find_reed_bed(const struct GfxPbrReedBeds *beds,
				   const float anchors[3][2]);

/* Finds a named prop texture (.dds before .png) in extra_dir or packs. */
int gfx_pbr_pack_find_prop_tex(const char *extra_dir, const char *mat_key,
			       const char *slot, char *out_path, size_t out_sz);

/* Model override index (models/models.json and drop-in <hash>.glb files). */
uint32_t gfx_pbr_pack_model_count(void);
const struct GfxPbrModelSpec *gfx_pbr_pack_model_get(uint32_t id);
const struct GfxPbrModelSpec *gfx_pbr_pack_find_char_model(uint64_t mesh_hash,
							   uint64_t tex_hash);
const struct GfxPbrModelSpec *gfx_pbr_pack_find_prop_model(uint64_t mesh_hash,
							   uint64_t tex_hash);

#endif
