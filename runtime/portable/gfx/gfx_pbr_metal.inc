/*
 * Metal owns the uploads. The pack reader and the conversion of glTF meshes
 * to the game's vertex formats are shared with Vulkan.
 */
#define CGLTF_IMPLEMENTATION
#include "../../../third_party/cgltf/cgltf.h"
#include "gfx_pbr_model.h"
#include "gfx_reeds.h"
#include "gfx_reed_beds.h"
#include "gfx_palm.h"
#include "gfx_skylight.h"
#include "gfx_dunes_msl.h"
#include "gfx_valkurm_cull.h"
#include <float.h>

struct metal_material {
	id<MTLTexture> albedo, normal, orm;
	struct GfxPbrMatParams params;
	float day_fade;
	float color[4], emission[3];
	int dune_detail;
	struct valkurm_bounds *bounds;
};

struct metal_mat_entry {
	const struct pbr_idx_ent *source;
	uint64_t used;
	size_t bytes;
	struct metal_material mat;
	struct metal_mat_entry *next;
	int pending, failed;
};

/* A primitive borrows its images from the model. Its texture carries its
 * own material because two primitives can share just the base image.
 */
struct metal_prim {
	GfxBuf *vb, *uv, *ib;
	GfxTex tex;
	struct metal_material mat;
	uint32_t count, flags;
	float center[3];
};

struct metal_model {
	int tried;
	struct metal_prim *prims;
	uint32_t count, max_bone;
	float mn[3], mx[3];
	GfxTex *images;
};

struct metal_placement {
	const struct GfxPbrModelSpec *spec;
	struct metal_model *model;
	uint32_t inst;
	float mn[3], mx[3];
};

struct metal_batch {
	GfxWorldItem *items;
	GfxWorldInst *inst;
	float *world, *inv;
	struct metal_placement *placements;
	size_t nitems, ninst, nworld, ninv, nplacements;
};

/* Other zones share these textures. Keep the artwork local to Valkurm. */
static const uint64_t valkurm_plants[] = {
	0x0702817f8bb2d53eull,
	0x123e6c3ddd305064ull,
	0xef5b1defd050a8a1ull,
	0x67ed6488d4403e49ull,
};

enum { PLANT_COUNT = sizeof(valkurm_plants) / sizeof(valkurm_plants[0]) };

static struct {
	struct GfxPbrEnvCfg env;
	int on, global, sky, doors, clouds, lamps, reflect, ocean;
	int mirror, rt;
	int door_shade, lamp_fade, paving_tint, town_shade, valkurm;
	struct sky_vertex sky_mesh[640 * 3];
	unsigned int sky_count;
	struct sky_light dome;
	GfxTex *sky_target, *zone_target;
	uint64_t sky_at, zone_at;
	GfxWorldFrame frame;
	GfxWorldInst exterior;
	struct metal_mat_entry *buckets[1024];
	size_t bytes;
	uint64_t pumped, drawn;
	float time, daylight;
	id<MTLTexture> white, cube, grain;
	id<MTLTexture> tree_cutout, solid_albedo;
	struct metal_model *models;
	uint32_t zone;
	struct GfxPbrZoneCfg cfg;
	struct GfxPbrWater surface;
	struct GfxPbrReedBeds beds;
	id<MTLTexture> palms[PLANT_COUNT], roots, wash;
	id<MTLBuffer> shoreline;
	id<MTLRenderPipelineState> surface_pipe, mirror_pipe;
	MTLPixelFormat surface_format, mirror_format;
	id<MTLRenderPipelineState> breakers;
	MTLPixelFormat breakers_format;
	uint64_t breakers_at;
	struct breakers_school school;
	unsigned int fish_count;
	const float *shelf;
	id<MTLTexture> before; /* the frame before its blended effects */
	id<MTLTexture> before_from;
	uint64_t before_at;
	uint64_t pond_vis_at;
	int pond_vis;
	float tint[4], tint_keep;
	id<MTLTexture> marsh, marsh_src;
	id<MTLLibrary> field_grass;
	id<MTLRenderPipelineState> marsh_pipe, grass_pipe, grass_shadow;
	MTLPixelFormat grass_depth;
	struct metal_model meshes[GFX_PBR_MAX_ZONE_MESHES];
	uint32_t nvisible;
	struct metal_batch batch;
	struct reed_batch reeds[8];
	struct reed_shadow {
		struct reed_batch *batch;
		GfxTex *color, *depth;
		float wvp[16];
		uint32_t vp[6];
		int32_t scissor[4];
	} shadows[64];
	uint64_t shadow_frame;
	unsigned int nshadows;
	GfxCharItem *chars;
	size_t nchars;
	float iv[16], water_y;
	int have_view, have_water;
} g_pbr;

static id<MTLTexture> pbr_upload_ex(const struct GfxPbrImage *img, int gen_mips)
{
	static const MTLPixelFormat formats[] = {
		[GFX_PBR_FMT_RGBA8] = MTLPixelFormatRGBA8Unorm,
		[GFX_PBR_FMT_BC1] = MTLPixelFormatBC1_RGBA,
		[GFX_PBR_FMT_BC3] = MTLPixelFormatBC3_RGBA,
		[GFX_PBR_FMT_BC4] = MTLPixelFormatBC4_RUnorm,
		[GFX_PBR_FMT_BC5] = MTLPixelFormatBC5_RGUnorm,
		[GFX_PBR_FMT_BC7] = MTLPixelFormatBC7_RGBAUnorm,
	};
	MTLTextureDescriptor *d;
	id<MTLTexture> t;
	int bc = img->fmt != GFX_PBR_FMT_RGBA8;
	int mip = gen_mips && !bc && img->levels == 1 &&
		  (img->w > 1 || img->h > 1);

	if (!img->data || !img->levels || (bc && !g_bc) ||
	    img->fmt < GFX_PBR_FMT_RGBA8 || img->fmt > GFX_PBR_FMT_BC7 ||
	    !img->w || !img->h || img->w > 16384 || img->h > 16384 ||
	    img->levels > 32u - __builtin_clz(img->w | img->h))
		return nil;
	d = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:formats[img->fmt]
					     width:img->w
					    height:img->h
					 mipmapped:mip ? YES : NO];
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead;
	if (!mip)
		d.mipmapLevelCount = img->levels;
	t = [g_dev newTextureWithDescriptor:d];
	for (uint32_t i = 0; i < img->levels && t; i++) {
		const struct GfxPbrMip *m = &img->mips[i];
		uint32_t rows = bc ? (m->h + 3) / 4 : m->h;

		[t replaceRegion:MTLRegionMake2D(0, 0, m->w, m->h)
			mipmapLevel:i
			  withBytes:img->data + m->offset
			bytesPerRow:m->size / rows];
	}
	if (mip && t && t.mipmapLevelCount > 1 && g_queue) {
		id<MTLCommandBuffer> cb = [g_queue commandBuffer];
		id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];

		[be generateMipmapsForTexture:t];
		[be endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
	}
	return t;
}

static id<MTLTexture> pbr_upload(const struct GfxPbrImage *img)
{
	return pbr_upload_ex(img, 0);
}

static void cloud_shutdown(void);
static void metal_pbr_shutdown(void);

static void metal_pbr_init(void)
{
	struct GfxPbrEnvCfg *env = &g_pbr.env;
	uint32_t white = 0xffffffff;
	MTLTextureDescriptor *d;

	const char *sky = getenv("FFXI_PBR_SKY");
	const char *clouds = getenv("FFXI_PBR_CLOUDS");
	const char *doors = getenv("FFXI_PBR_DOORS");
	const char *door_shade = getenv("FFXI_PBR_DOOR_SHADE");
	const char *lamps = getenv("FFXI_PBR_LAMPS");
	const char *lamp_fade = getenv("FFXI_PBR_LAMP_FADE");
	const char *paving = getenv("FFXI_PBR_PAVING_TINT");
	const char *town = getenv("FFXI_PBR_TOWN_SHADE");
	const char *dunes = getenv("FFXI_PBR_VALKURM");
	const char *water = getenv("FFXI_PBR_WATER");
	const char *ocean = getenv("FFXI_PBR_OCEAN");
	const char *mirror = getenv("FFXI_PBR_WATER_MIRROR");
	const char *rt = getenv("FFXI_PBR_RT");

	g_pbr.sky = !sky || atoi(sky);
	g_pbr.clouds = g_pbr.sky && (!clouds || atoi(clouds));
	g_pbr.doors = !doors || atoi(doors);
	g_pbr.door_shade = door_shade && atoi(door_shade);
	g_pbr.paving_tint = paving && atoi(paving);
	g_pbr.town_shade = town && atoi(town);
	g_pbr.valkurm = dunes && !strcmp(dunes, "1");
	g_pbr.lamps = lamps && atoi(lamps);
	g_pbr.lamp_fade = lamp_fade && atoi(lamp_fade);
	g_pbr.reflect = water && atoi(water);
	/* mirror_fs reads the frame it draws into. */
	g_pbr.mirror = g_pbr.reflect && mirror && atoi(mirror) &&
		       [g_dev supportsFamily:MTLGPUFamilyApple1];
	g_pbr.ocean = g_pbr.reflect && ocean && atoi(ocean);
	g_pbr.rt = rt && atoi(rt);
	gfx_pbr_pack_read_env(env);
	if (env->packs)
		g_pbr_hashing = gfx_pbr_pack_init(env->packs, env->sync) > 0;
	g_pbr.global = env->global_set ? env->global_val : g_pbr_hashing;
	g_pbr.on = g_pbr_hashing || g_pbr.global;
	if (!g_pbr.on)
		return;
#if !TARGET_OS_IPHONE && !defined(XI_STUDIO)
	atexit(metal_pbr_shutdown);
#endif
	gfx_fx_default("scene", 2.0f);
	if (g_pbr.rt) {
		gfx_fx_default("scene_hdr", 1.0f);
		gfx_fx_default("tonemap", 3.0f);
		gfx_fx_default("exposure", 1.25f);
		gfx_fx_default("scene_ao", 1.15f);
		gfx_fx_default("scene_ao_q", 4.0f);
		gfx_fx_default("scene_ao_res", 2.0f);
		gfx_fx_default("scene_ao_radius", 1.1f);
	}
	g_pbr.models =
		calloc(gfx_pbr_pack_model_count(), sizeof(*g_pbr.models));
	d = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
					     width:1
					    height:1
					 mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	g_pbr.white = [g_dev newTextureWithDescriptor:d];
	d.textureType = MTLTextureTypeCube;
	g_pbr.cube = [g_dev newTextureWithDescriptor:d];
	[g_pbr.white replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
		       mipmapLevel:0
			 withBytes:&white
		       bytesPerRow:4];
}

static struct metal_mat_entry *pbr_entry(const struct pbr_idx_ent *source)
{
	size_t bucket = ((uintptr_t)source >> 4) & 1023;
	struct metal_mat_entry **head = &g_pbr.buckets[bucket];
	struct metal_mat_entry *e;

	if (!source)
		return NULL;

	for (e = *head; e; e = e->next)
		if (e->source == source)
			return e;
	e = calloc(1, sizeof(*e));
	if (e) {
		e->source = source;
		e->next = *head;
		*head = e;
	}
	return e;
}

static void pbr_drop(struct metal_mat_entry *e)
{
	[e->mat.albedo release];
	[e->mat.normal release];
	[e->mat.orm release];
	memset(&e->mat, 0, sizeof(e->mat));
	g_pbr.bytes -= e->bytes;
	e->bytes = 0;
}

/* Store the next slice in green so one filtered sample spans a volume. */
static id<MTLTexture> pbr_grain(void)
{
	uint8_t (*data)[256][2] = malloc(256 * 256 * 2);
	uint32_t seed = 123;
	MTLTextureDescriptor *d;
	id<MTLTexture> t;

	if (!data)
		return nil;
	for (int y = 0; y < 256; y++) {
		for (int x = 0; x < 256; x++) {
			seed = seed * 1664525u + 1013904223u;
			data[y][x][0] = seed >> 24;
		}
	}
	for (int y = 0; y < 256; y++)
		for (int x = 0; x < 256; x++)
			data[y][x][1] = data[(y + 17) & 255][(x + 31) & 255][0];
	d = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
					     width:256
					    height:256
					 mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	t = [g_dev newTextureWithDescriptor:d];
	[t replaceRegion:MTLRegionMake2D(0, 0, 256, 256)
		mipmapLevel:0
		  withBytes:data
		bytesPerRow:512];
	free(data);
	return t;
}

static void pbr_commit(struct metal_mat_entry *e, struct GfxPbrLoadedMat *m)
{
	struct metal_material *mat = &e->mat;

	e->pending = 0;
	e->failed = !m->ok;
	if (m->ok) {
		mat->params = m->params;
		if (!g_pbr.grain && (mat->params.flags & PBR_BARK))
			g_pbr.grain = pbr_grain();
		mat->albedo = pbr_upload(&m->albedo);
		mat->normal = pbr_upload(&m->normal);
		mat->orm = pbr_upload(&m->orm);
		if (!mat->albedo)
			mat->params.flags &= ~PBR_HAS_ALBEDO;
		for (int i = 0; i < 4; i++)
			mat->color[i] = 1;
		e->used = g_serial;
		e->bytes = mat->albedo.allocatedSize +
			   mat->normal.allocatedSize + mat->orm.allocatedSize;
		g_pbr.bytes += e->bytes;
	}
	gfx_pbr_loaded_free(m);
}

static struct metal_material *pbr_resolve(const GfxTex *tex, uint64_t mesh)
{
	struct metal_mat_entry *e;
	struct GfxPbrLoadedMat m;

	if (tex->material)
		return tex->material;
	e = pbr_entry(gfx_pbr_pack_match(tex->pbr_hash, mesh));
	if (!e || e->failed || e->pending)
		return NULL;
	e->used = g_serial;
	if (!e->mat.params.flags) {
		if (!g_pbr.env.sync) {
			e->pending = gfx_pbr_match_request(e->source);
			return NULL;
		}
		gfx_pbr_match_load_sync(e->source, &m);
		pbr_commit(e, &m);
	}
	return e->failed ? NULL : &e->mat;
}

static id<MTLTexture> pbr_shadow_texture(const GfxTex *t, uint64_t mesh)
{
	struct metal_material *m = g_pbr.on ? pbr_resolve(t, mesh) : NULL;

	if (m && m->albedo && !(m->params.flags & PBR_KEEP_ALPHA))
		return m->albedo;
	return t->view;
}

static void pbr_pump(void)
{
	struct GfxPbrLoadedMat m;
	size_t uploaded = 0;

	if (g_pbr.pumped == g_serial)
		return;
	g_pbr.pumped = g_serial;
	g_pbr.time = (float)fmod(CACurrentMediaTime(), 3600);
	if (!g_pbr_hashing)
		return;
	for (int i = 0; i < 4 && uploaded < 16u << 20; i++) {
		struct metal_mat_entry *e;

		if (!gfx_pbr_pack_poll(&m))
			break;
		e = pbr_entry(m.entry);
		if (e) {
			pbr_commit(e, &m);
			uploaded += e->bytes;
		} else {
			gfx_pbr_loaded_free(&m);
		}
	}
	while (g_pbr.env.vram_budget && g_pbr.bytes > g_pbr.env.vram_budget) {
		struct metal_mat_entry *oldest = NULL;

		for (size_t i = 0; i < 1024; i++)
			for (struct metal_mat_entry *e = g_pbr.buckets[i]; e;
			     e = e->next)
				if (e->bytes && e->used + 1 < g_serial &&
				    (!oldest || e->used < oldest->used))
					oldest = e;
		if (!oldest)
			break;
		pbr_drop(oldest);
	}
}

/* The game draws moving grass and reeds outside the static zone batch. */
static uint32_t pbr_fixed_leaf(const GfxDraw *d)
{
	struct metal_material *m;

	if (!d->caster || d->water || !d->depth.zwrite || d->pipe.blend ||
	    d->vs.rhw || d->fs.prog || d->fs.nstages != 1 ||
	    d->fs.st[0].tex != 1 || d->fs.st[0].projected ||
	    d->fs.alpha_func != 5 || !d->tex[0] || d->tex[0] == g_rt)
		return 0;
	pbr_pump();
	m = pbr_resolve(d->tex[0], 0);
	if (!m || !(m->params.flags & PBR_FOLIAGE) ||
	    !(m->params.flags & PBR_KEEP_ALPHA))
		return 0;
	return m->params.flags;
}

static const uint8_t *pbr_stream(const GfxDraw *d, int i, size_t bytes)
{
	GfxBuf *b = d->buf[i];

	if (!b)
		return d->size[i] >= bytes ? d->data[i] : NULL;
	if (d->buf_off[i] > b->size || b->size - d->buf_off[i] < bytes)
		return NULL;
	return (const uint8_t *)[b->b contents] + d->buf_off[i];
}

static int pbr_element(const GfxDraw *d, int reg, int type, int offset)
{
	GfxElem el = d->vs.el[reg];

	return el.used && !el.stream && el.type == type &&
	       d->u.offset[reg] == offset;
}

static id<MTLTexture> pbr_valkurm_plant(const GfxDraw *d)
{
	if (!g_pbr.valkurm || g_pbr.zone != 103 || !d->tex[0] ||
	    d->fs.alpha_func != 5 || d->vs.prog || d->water ||
	    d->fs.nstages != 1 || d->fs.st[0].tex != 1 ||
	    d->fs.st[0].projected || gfx_pbr_pack_get_zone() != 103)
		return nil;
	for (int i = 0; i < PLANT_COUNT; i++)
		if (d->tex[0]->pbr_hash == valkurm_plants[i])
			return g_pbr.palms[i];
	return nil;
}

/* Animated palms and reed beds use the same two vertex streams. */
static int pbr_draw_plant(const GfxDraw *d)
{
	static const GfxElem layout[GFX_NREGS] = {
		[GFX_R_POSITION] = { 1, 0, GFX_FLOAT3, 0 },
		[GFX_R_NORMAL] = { 1, 1, GFX_FLOAT3, 0 },
		[GFX_R_DIFFUSE] = { 1, 1, GFX_D3DCOLOR, 0 },
		[GFX_R_TEXCOORD0] = { 1, 1, GFX_FLOAT2, 0 },
	};
	const GfxU *u = &d->u;
	const void *idx = d->indices;
	uint64_t key = d->tex[0] ? d->tex[0]->pbr_hash : 0;
	int bed = d->count == 4;

	if (bed) {
		if (!g_pbr.beds.count ||
		    g_pbr.zone != gfx_pbr_pack_get_zone() ||
		    (key != 0x96059e3042827bb6ull &&
		     key != 0x4888f74970714b66ull))
			return 0;
	} else if (d->count == 16) {
		if (key != 0x81a1b22490e61093ull || !g_pbr.valkurm ||
		    !g_pbr.palms[0] || g_pbr.zone != 103 ||
		    gfx_pbr_pack_get_zone() != 103 || !d->pipe.blend ||
		    d->pipe.src != 5 || d->pipe.dst != 6 || d->depth.zwrite ||
		    d->caster || d->water || d->fs.nstages != 1 ||
		    d->fs.st[0].tex != 1 || d->fs.st[0].projected)
			return 0;
	} else if (key != valkurm_plants[0] || !pbr_valkurm_plant(d)) {
		return 0;
	}
	if (d->prim != GFX_TRIANGLELIST || d->vs.rhw || d->vs.prog ||
	    !d->vs.lighting || d->fs.prog || d->fs.alpha_func != 5 ||
	    u->stride[0] != 12 || u->stride[1] != 24 || u->vofs ||
	    d->index_size != 2 || d->vertex_start ||
	    memcmp(d->vs.el, layout, sizeof(layout)) ||
	    u->offset[GFX_R_POSITION] || u->offset[GFX_R_NORMAL] ||
	    u->offset[GFX_R_DIFFUSE] != 12 || u->offset[GFX_R_TEXCOORD0] != 16)
		return 0;
	if (d->ibuf) {
		if (d->ibuf_off > d->ibuf->size ||
		    d->ibuf->size - d->ibuf_off < d->count * 6)
			return 0;
		idx = (const uint8_t *)[d->ibuf->b contents] + d->ibuf_off;
	}
	if (d->count == 16)
		return pbr_stream(d, 0, 20 * 12) &&
		       palm_sand(pbr_stream(d, 1, 20 * 24), idx);
	if (!d->caster || d->pipe.blend || !d->depth.zwrite)
		return 0;
	struct palm_mesh mesh;
	GfxDraw draw = *d;
	unsigned int n;

	if (bed) {
		struct bed_mesh reeds;

		if (!bed_build(&reeds, &g_pbr.beds, u, pbr_stream(d, 0, 72),
			       pbr_stream(d, 1, 144), idx))
			return 0;
		for (int i = 0; i < 36; i++) {
			memcpy(mesh.pos[i], reeds.v[i].pos, 12);
			memcpy(&mesh.attr[i], (const uint8_t *)&reeds.v[i] + 12,
			       24);
		}
		memcpy(mesh.idx, reeds.indices, sizeof(reeds.indices));
		draw.count = 48;
		n = 36;
	} else {
		/* Let the original crown take over against the horizon. */
		const float *v = u->wv + 12;
		float dist = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
		float t = fminf(1.f, (59.f - dist) / 36.f);

		if (t <= 0.f)
			return 0;
		n = d->count == 208 ? 228 : 108;
		if (!palm_build(&mesh, d->count, pbr_stream(d, 0, n * 12),
				pbr_stream(d, 1, n * 24), idx,
				t * t * (3.f - 2.f * t)))
			return 0;
		draw.count += 96;
		n += 108;
	}
	draw.buf[0] = draw.buf[1] = draw.ibuf = NULL;
	draw.ibuf_off = draw.buf_off[0] = draw.buf_off[1] = 0;
	draw.indices = mesh.idx;
	draw.data[0] = mesh.pos;
	draw.size[0] = n * 12;
	draw.data[1] = mesh.attr;
	draw.size[1] = n * 24;
	return draw_encode(&draw);
}

static void pbr_sky(const GfxDraw *d)
{
	if (!g_pbr.on || !g_pbr.sky || d->prim != GFX_TRIANGLELIST ||
	    d->count > 640 || d->vs.lighting || d->vs.prog || d->vs.rhw ||
	    d->pipe.blend || d->depth.zwrite || d->indices || d->ibuf ||
	    d->vertex_start || d->u.vofs || d->u.wv[12] || d->u.wv[13] ||
	    d->u.wv[14] || !pbr_element(d, GFX_R_POSITION, GFX_FLOAT3, 0) ||
	    !pbr_element(d, GFX_R_DIFFUSE, GFX_D3DCOLOR, 12))
		return;
	const uint8_t *v = pbr_stream(d, 0, d->count * 3 * 16);

	if (sky_integrate(&g_pbr.dome, v, d->count)) {
		g_pbr.sky_count = d->count * 3;
		memcpy(g_pbr.sky_mesh, v,
		       g_pbr.sky_count * sizeof(struct sky_vertex));
		g_pbr.sky_at = g_serial;
		g_pbr.sky_target = g_rt;
	}
}

static int pbr_have_sky(void)
{
	return g_pbr.sky && g_pbr.sky_at == g_serial &&
	       g_pbr.sky_target == g_rt;
}

static int reed_layout(struct reed_shape *shape, simd_float3 *tips,
		       const GfxDraw *d)
{
	const uint8_t *pos, *attr;
	const GfxU *u = &d->u;
	float dist = u->wv[12] * u->wv[12] + u->wv[13] * u->wv[13] +
		     u->wv[14] * u->wv[14];

	/*
	 * Nine stems per card, each with up to 231 vertices and a
	 * nine-vertex shadow. Thirty cards fit in 16-bit indices.
	 */
	if (dist > 32 * 32 || d->vs.prog || d->prim != GFX_TRIANGLELIST ||
	    d->count > 60 || d->count % 2 || !d->indices ||
	    d->index_size != 2 || u->vofs || u->stride[0] != 12 ||
	    u->stride[1] != 24 || u->offset[GFX_R_TEXCOORD0] != 16 ||
	    u->offset[GFX_R_POSITION] || d->vs.el[GFX_R_POSITION].stream ||
	    d->vs.el[GFX_R_POSITION].type != GFX_FLOAT3 ||
	    d->vs.el[GFX_R_TEXCOORD0].type != GFX_FLOAT2 ||
	    d->vs.el[GFX_R_TEXCOORD0].stream != 1)
		return 0;
	pos = pbr_stream(d, 0, d->count * 24);
	attr = pbr_stream(d, 1, d->count * 48);
	if (!pos || !attr)
		return 0;
	shape->count = d->count / 2;
	shape->near = dist < 11 * 11;
	for (unsigned int i = 0; i < d->count / 2; i++) {
		static const int order[] = { 0, 1, 2, 1, 3, 2 };
		simd_float3 p[4] = { 0 };
		float uv[4][2];
		uint16_t idx[6];
		int narrow;

		memcpy(idx, (const uint8_t *)d->indices + i * 12, sizeof(idx));
		for (int j = 0; j < 6; j++)
			if (idx[j] != i * 4 + order[j])
				return 0;
		for (int j = 0; j < 4; j++) {
			unsigned int k = i * 4 + j;

			memcpy(&p[j], pos + k * 12, 12);
			memcpy(uv[j], attr + k * 24 + 16, 8);
		}
		/* The last quarter of this atlas is water lilies. */
		narrow = uv[0][0] > .5f;
		for (int j = 0; j < 4; j++) {
			float x = narrow ? (j & 1 ? .746f : .504f) :
					   (j & 1 ? .496f : .004f);
			float y = j >= 2 ? .988f : .008f;

			if (!(fabsf(uv[j][0] - x) < .005f &&
			      fabsf(uv[j][1] - y) < .006f))
				return 0;
		}
		if (!(p[2].y - p[0].y > .25f))
			return 0;
		memcpy(shape->base[i][0], &p[2], 12);
		memcpy(shape->base[i][1], &p[3], 12);
		shape->narrow |= (unsigned int)narrow << i;
		tips[i] = p[0] - p[2];
	}
	return 1;
}

static GfxBuf *pbr_buffer(const void *data, uint32_t size);

static void reed_release(struct reed_batch *b)
{
	gfx_buf_destroy(b->vb);
	gfx_buf_destroy(b->ib);
	memset(b, 0, sizeof(*b));
}

/* Instances share the same roots. Only their tips move in the wind. */
static struct reed_batch *reed_batch(const struct reed_shape *shape,
				     const simd_float3 *tips)
{
	struct reed_batch *b = g_pbr.reeds;
	struct reed_mesh *m;

	for (unsigned int i = 0; i < 8; i++) {
		struct reed_batch *e = &g_pbr.reeds[i];

		if (!memcmp(shape, &e->shape, sizeof(*shape))) {
			e->used = g_serial;
			return e;
		}
		if (e->used < b->used)
			b = e;
	}
	/* Queued shadows still need this frame's buffers. */
	if (b->used == g_serial)
		return NULL;
	m = calloc(1, sizeof(*m));
	if (!m)
		return NULL;
	reed_release(b);
	for (unsigned int i = 0; i < shape->count; i++) {
		simd_float3 p[4] = { 0 };
		unsigned int first = m->nv;
		uint32_t seed;

		memcpy(&p[2], shape->base[i][0], 12);
		memcpy(&p[3], shape->base[i][1], 12);
		b->height[i] = -tips[i].y;
		p[0] = p[2] + reed_up * b->height[i];
		p[1] = p[3] + reed_up * b->height[i];
		memcpy(&seed, &p[2], sizeof(seed));
		seed ^= i * 2654435761u;
		reed_card(m, p, (shape->narrow >> i) & 1, shape->near, seed);
		for (unsigned int j = first; j < m->nv; j++) {
			struct reed_vertex *v = &m->v[j];

			v->card = i;
			v->weight = (p[2].y - v->p[1]) / b->height[i];
		}
	}
	b->indices = m->ni;
	reed_contacts(m);
	b->contacts = m->ni - b->indices;
	b->vb = pbr_buffer(m->v, m->nv * sizeof(*m->v));
	b->ib = pbr_buffer(m->idx, m->ni * sizeof(*m->idx));
	free(m);
	if (!b->vb || !b->ib) {
		reed_release(b);
		return NULL;
	}
	b->used = g_serial;
	b->shape = *shape;
	return b;
}

static int pbr_draw_reeds(const GfxDraw *d)
{
	struct reed_shape shape = { 0 };
	simd_float3 tips[30];
	struct reed_batch *b;
	GfxDraw draw;

	if (!reed_layout(&shape, tips, d))
		return 0;
	b = reed_batch(&shape, tips);
	if (!b)
		return 0;
	draw = *d;
	/* The reed shader reads one tip per unused texture matrix column. */
	for (unsigned int i = 0; i < shape.count; i++) {
		tips[i].y += b->height[i];
		memcpy(&draw.u.texm[i / 4][i % 4 * 4], &tips[i], 12);
	}
	draw.vs.reed_wind = 1;
	draw.tex[0] = NULL;
	draw.cull = 1;
	draw.vs.ntex = 1;
	draw.vs.tci[0] = draw.vs.ttf[0] = 0;
	draw.fs.foliage = 2;
	memset(draw.vs.el, 0, sizeof(draw.vs.el));
	draw.vs.el[GFX_R_POSITION].used = 1;
	draw.vs.el[GFX_R_POSITION].type = GFX_FLOAT3;
	draw.vs.el[GFX_R_NORMAL] = draw.vs.el[GFX_R_POSITION];
	draw.vs.el[GFX_R_DIFFUSE].used = 1;
	draw.vs.el[GFX_R_DIFFUSE].type = GFX_D3DCOLOR;
	draw.vs.el[GFX_R_TEXCOORD0].used = 1;
	draw.vs.el[GFX_R_TEXCOORD0].type = GFX_FLOAT2;
	draw.vs.el[GFX_R_BLENDWEIGHT] = draw.vs.el[GFX_R_TEXCOORD0];
	draw.u.offset[GFX_R_BLENDWEIGHT] = 36;
	draw.u.offset[GFX_R_TEXCOORD0] = 28;
	draw.u.offset[GFX_R_POSITION] = 0;
	draw.u.offset[GFX_R_NORMAL] = 12;
	draw.u.offset[GFX_R_DIFFUSE] = 24;
	draw.u.stride[0] = sizeof(struct reed_vertex);
	draw.fs.nstages = 0;
	draw.fs.alpha_func = 0;
	draw.buf[0] = b->vb;
	draw.buf_off[0] = 0;
	draw.buf[1] = NULL;
	draw.data[0] = draw.data[1] = NULL;
	draw.ibuf = b->ib;
	draw.ibuf_off = 0;
	draw.indices = [b->ib->b contents];
	draw.count = b->indices / 3;
	if (!draw_encode(&draw))
		return 0;
	if (g_pbr.shadow_frame != g_serial) {
		g_pbr.shadow_frame = g_serial;
		g_pbr.nshadows = 0;
	}
	if (!g_rt_face && !g_rt_level && g_pbr.nshadows < 64) {
		struct reed_shadow *shadow = &g_pbr.shadows[g_pbr.nshadows++];

		shadow->batch = b;
		shadow->color = g_rt;
		shadow->depth = g_ds;
		memcpy(shadow->wvp, d->u.wvp, sizeof(shadow->wvp));
		memcpy(shadow->vp, d->vp, sizeof(shadow->vp));
		memcpy(shadow->scissor, d->scissor, sizeof(shadow->scissor));
	}
	return 1;
}

/* The marsh floor arrives after the reeds. Blend onto the finished floor. */
static void reed_shadows(GfxTex *color)
{
	const GfxElem pos = { 1, 0, GFX_FLOAT3, 0 };
	const GfxElem rgb = { 1, 0, GFX_D3DCOLOR, 0 };
	GfxDraw draw = { 0 };

	if (g_pbr.shadow_frame != g_serial || !g_pbr.nshadows ||
	    g_rt != color || !g_ds || g_rt_face || g_rt_level)
		return;
	draw.cull = 1;
	draw.vs.el[GFX_R_POSITION] = pos;
	draw.vs.el[GFX_R_DIFFUSE] = rgb;
	draw.u.offset[GFX_R_DIFFUSE] = offsetof(struct reed_vertex, color);
	draw.u.stride[0] = sizeof(struct reed_vertex);
	draw.depth.zenable = 1;
	draw.depth.zfunc = 4;
	draw.pipe.blend = 1;
	draw.pipe.src = 5;
	draw.pipe.dst = 6;
	draw.pipe.op = 1;
	draw.pipe.write_mask = 7;
	draw.prim = GFX_TRIANGLELIST;
	draw.index_size = 2;
	for (unsigned int i = 0; i < g_pbr.nshadows; i++) {
		struct reed_shadow *shadow = &g_pbr.shadows[i];
		struct reed_batch *b = shadow->batch;

		if (shadow->color != color || shadow->depth != g_ds)
			continue;
		memcpy(draw.u.wvp, shadow->wvp, sizeof(shadow->wvp));
		memcpy(draw.vp, shadow->vp, sizeof(shadow->vp));
		/* The vertex shader uses these for the half-pixel offset. */
		for (int j = 0; j < 4; j++)
			draw.u.vp[j] = draw.vp[j];
		memcpy(draw.scissor, shadow->scissor, sizeof(shadow->scissor));
		draw.buf[0] = b->vb;
		draw.ibuf = b->ib;
		draw.ibuf_off = b->indices * 2;
		draw.indices =
			(const uint16_t *)[b->ib->b contents] + b->indices;
		draw.count = b->contacts / 3;
		draw_encode(&draw);
	}
	g_pbr.nshadows = 0;
}

/* Animated plants and doors bypass the static zone batch. */
static id<MTLTexture> pbr_fixed_albedo(const GfxDraw *d, GfxSampler *sk,
				       int *door)
{
	id<MTLTexture> art;

	if (!d->caster || d->water || !d->depth.zwrite || d->pipe.blend ||
	    d->vs.prog || d->vs.rhw || d->fs.prog || d->fs.nstages != 1 ||
	    d->fs.st[0].tex != 1 || d->fs.st[0].projected)
		return nil;
	if (d->fs.alpha_func == 5) {
		art = pbr_valkurm_plant(d);
		/* The same tree can appear in other zones during a warp. */
		if (g_pbr.tree_cutout && d->tex[0] &&
		    d->tex[0]->pbr_hash == g_pbr.cfg.tree_cutout &&
		    g_pbr.zone == gfx_pbr_pack_get_zone())
			art = g_pbr.tree_cutout;
		if (!art)
			return nil;
	} else {
		struct metal_material *m;

		if (d->fs.alpha_func && d->fs.alpha_func != 8)
			return nil;
		pbr_pump();
		m = pbr_resolve(d->tex[0], 0);
		if (!m || !m->albedo || !(m->params.flags & PBR_FIXED_ALBEDO))
			return nil;
		art = m->albedo;
		*door = 1;
	}
	sk->mag = sk->min = 2;
	sk->max_level = sk->lod_cap = 0;
	if (art.mipmapLevelCount > 1) {
		sk->mip = 2;
		sk->min = 3;
		sk->max_aniso = 8;
	}
	return art;
}

/* One upload per image, even when many GLB primitives refer to it. */
static id<MTLTexture> pbr_model_image(struct metal_model *model,
				      struct pbr_mdl_image *map)
{
	GfxTex *t;

	if (!map)
		return nil;
	if (map->texture)
		return map->texture->view;
	t = calloc(1, sizeof(*t));
	if (!t)
		return nil;
	t->view = pbr_upload_ex(&map->pixels, g_pbr.rt);
	LIVE_ADD(model->images, t);
	map->texture = t;
	return t->view;
}

static int pbr_primitive(struct metal_model *model, struct metal_prim *p,
			 struct pbr_mdl_image *a, struct pbr_mdl_image *n,
			 struct pbr_mdl_image *o)
{
	struct metal_material *m = &p->mat;

	m->albedo = a ? pbr_model_image(model, a) : g_pbr.white;
	m->normal = pbr_model_image(model, n);
	m->orm = pbr_model_image(model, o);
	if (!m->albedo)
		return 0;
	p->tex.material = m;
	p->tex.view = m->albedo;
	p->tex.w = m->albedo.width;
	p->tex.h = m->albedo.height;
	p->tex.levels = m->albedo.mipmapLevelCount;
	p->tex.filled = (1u << p->tex.levels) - 1;
	m->params.flags = PBR_ON | PBR_HAS_ALBEDO | PBR_PROP;
	return 1;
}

static void pbr_free_model(struct metal_model *model)
{
	for (uint32_t i = 0; i < model->count; i++) {
		struct metal_prim *p = &model->prims[i];

		free(p->mat.bounds);
		gfx_buf_destroy(p->vb);
		gfx_buf_destroy(p->uv);
		gfx_buf_destroy(p->ib);
	}
	while (model->images)
		gfx_tex_destroy(model->images);
	free(model->prims);
	memset(model, 0, sizeof(*model));
}

static GfxBuf *pbr_buffer(const void *data, uint32_t size)
{
	GfxBuf *b = gfx_buf_create(size);

	if (b && !b->b) {
		gfx_buf_destroy(b);
		return NULL;
	}
	gfx_buf_upload(b, data, size);
	return b;
}

#include "gfx_geometry_metal.inc"

static int pbr_load_char(struct metal_model *model,
			 const struct GfxPbrModelSpec *spec)
{
	struct GfxPbrCharData data;
	int ok = 0;

	if (!gfx_pbr_load_char_glb(spec, &data))
		return 0;
	model->prims = calloc(data.nprims, sizeof(*model->prims));
	model->max_bone = data.max_bone;
	if (!model->prims)
		goto done;
	for (uint32_t i = 0; i < data.nprims; i++) {
		const struct GfxPbrCharPrim *s = &data.prims[i];
		struct metal_prim *p = &model->prims[model->count++];

		p->vb = pbr_buffer(s->verts, s->nverts * sizeof(*s->verts));
		p->uv = pbr_buffer(s->uvs, s->nverts * 8);
		p->ib = pbr_buffer(s->indices, s->nidx * 4);
		if (!p->vb || !p->uv || !p->ib ||
		    !pbr_primitive(model, p, s->albedo, s->normal, s->orm))
			goto done;
		p->count = s->nidx / 3;
		memcpy(p->mat.color, s->base_color, sizeof(p->mat.color));
		p->mat.params.nrm = s->nrm;
		p->mat.params.rough = s->rough;
		p->mat.params.metal = s->metal;
		p->mat.params.spec = s->spec;
		p->mat.params.subsurface = s->subsurface;
		p->mat.params.sheen = s->sheen;
	}
	ok = model->count != 0;
done:
	gfx_pbr_char_data_free(&data);
	return ok;
}

static int pbr_load_prop(struct metal_model *model,
			 const struct GfxPbrModelSpec *spec,
			 const struct GfxPbrZoneMesh *zone)
{
	struct GfxPbrPropData data;
	int ok = 0;

	if (!(zone ? gfx_pbr_load_zone_glb(zone, &data) :
		     gfx_pbr_load_prop_glb(spec, &data)))
		return 0;
	model->prims = calloc(data.nprims, sizeof(*model->prims));
	if (!model->prims)
		goto done;
	memcpy(model->mn, data.mn, 12);
	memcpy(model->mx, data.mx, 12);
	for (uint32_t i = 0; i < data.nprims; i++) {
		const struct GfxPbrPropPrim *s = &data.prims[i];
		struct metal_prim *p = &model->prims[model->count++];

		p->vb = pbr_buffer(s->verts, s->nverts * 36);
		if (!p->vb ||
		    !pbr_primitive(model, p, s->albedo, s->normal, s->orm))
			goto done;
		p->count = s->ntris;
		p->flags = GFX_WORLD_NORMALIZE |
			   (s->double_sided ? GFX_WORLD_TWOSIDED : 0) |
			   (s->alpha_test ? GFX_WORLD_ATEST : 0);
		for (int j = 0; j < 4; j++)
			p->mat.color[j] = 1;
		memcpy(p->mat.emission, s->emissive, 12);
		p->mat.day_fade = zone ? zone->day_fade : 0;
		p->mat.params.nrm = s->nrm;
		p->mat.params.rough = s->rough;
		p->mat.params.metal = s->metal;
		p->mat.params.spec = s->spec;
		p->mat.params.pom = s->pom;
		p->mat.params.wet = s->wet;
		if (zone && zone->wet)
			p->mat.params.wet = 1;
		if (p->mat.params.wet)
			p->mat.params.flags |= PBR_WET_ZONE;
		if (zone && zone->foliage) {
			p->mat.params.flags |= PBR_FOLIAGE;
			p->mat.params.sheen = 0.36f;
		}
		if (s->nverts) {
			float mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
			float mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };

			for (uint32_t v = 0; v < s->nverts; v++) {
				float pt[3];

				memcpy(pt, s->verts + (size_t)v * 36u, 12);
				for (int c = 0; c < 3; c++) {
					if (pt[c] < mn[c])
						mn[c] = pt[c];
					if (pt[c] > mx[c])
						mx[c] = pt[c];
				}
			}
			for (int c = 0; c < 3; c++)
				p->center[c] = 0.5f * (mn[c] + mx[c]);
		}
	}
	ok = model->count != 0;
done:
	gfx_pbr_prop_data_free(&data);
	return ok;
}

static struct metal_model *pbr_model(const struct GfxPbrModelSpec *spec)
{
	struct metal_model *model;

	if (!spec || !g_pbr.models)
		return NULL;
	model = &g_pbr.models[spec->id - 1];
	if (!model->tried) {
		int ok = spec->kind == GFX_PBR_MODEL_CHAR ?
				 pbr_load_char(model, spec) :
				 pbr_load_prop(model, spec, NULL);

		if (!ok)
			pbr_free_model(model);
		model->tried = 1;
		fprintf(stderr, "[recomp] gfx: Metal %s %s (%u primitives)\n",
			ok ? "loaded" : "could not load", spec->glb_path,
			model->count);
	}
	return model->count ? model : NULL;
}

static void pbr_clear_terrain_pipelines(void)
{
	[g_pbr.marsh_pipe release];
	[g_pbr.grass_pipe release];
	[g_pbr.grass_shadow release];
	g_pbr.marsh_pipe = g_pbr.grass_pipe = g_pbr.grass_shadow = nil;
}

static void pbr_zone_clear(void)
{
	geo_clear();
	g_pbr.nvisible = 0;
	[g_pbr.wash release];
	g_pbr.wash = nil;
	g_pbr.breakers_at = 0;
	[g_pbr.roots release];
	g_pbr.roots = nil;
	for (int i = 0; i < PLANT_COUNT; i++) {
		[g_pbr.palms[i] release];
		g_pbr.palms[i] = nil;
	}
	[g_pbr.tree_cutout release];
	g_pbr.tree_cutout = nil;
	[g_pbr.solid_albedo release];
	g_pbr.solid_albedo = nil;
	for (uint32_t i = 0; i < g_pbr.cfg.nmeshes; i++)
		pbr_free_model(&g_pbr.meshes[i]);
	[g_pbr.shoreline release];
	g_pbr.shoreline = nil;
	gfx_pbr_water_free(&g_pbr.surface);
	gfx_pbr_reed_beds_free(&g_pbr.beds);
	[g_pbr.marsh release];
	[g_pbr.marsh_src release];
	g_pbr.marsh = g_pbr.marsh_src = nil;
	[g_pbr.field_grass release];
	g_pbr.field_grass = nil;
	pbr_clear_terrain_pipelines();
	gfx_pbr_zone_cfg_free(&g_pbr.cfg);
}

static void lamp_zone_reset(void);
static id<MTLLibrary> field_grass_library(void);
static id<MTLTexture> pbr_zone_sheet(uint64_t hash);

static id<MTLTexture> pbr_zone_image(const char *name)
{
	char path[544];
	struct GfxPbrImage image;
	id<MTLTexture> texture;

	snprintf(path, sizeof(path), "%s/%s", g_pbr.cfg.dir, name);
	if (!gfx_pbr_load_image_file(path, &image))
		return nil;
	texture = pbr_upload(&image);
	gfx_pbr_image_free(&image);
	return texture;
}

static int valkurm_detail(const char *path)
{
	const char *base = strrchr(path, '/');
	const char *name = base ? base + 1 : path;

	if (!strcmp(name, "valkurm_beds.glb") ||
	    !strcmp(name, "valkurm_groves.glb"))
		return WORLD_ROSETTES;
	if (!strcmp(name, "valkurm_craft.glb") ||
	    !strcmp(name, "valkurm_coast.glb"))
		return WORLD_FITTINGS;
	if (!strcmp(name, "valkurm_rock.glb"))
		return WORLD_LEDGE;
	return 0;
}

static void valkurm_prepare(struct metal_model *model,
			    const struct GfxPbrZoneMesh *z, int detail)
{
	for (uint32_t i = 0; i < model->count; i++) {
		struct metal_prim *p = &model->prims[i];

		p->mat.dune_detail = detail;
		if (z->world_space)
			p->mat.bounds =
				valkurm_bounds(p->vb->b.contents, p->count);
	}
}

/* Keep the same order for coincident triangles and join adjacent runs. */
static uint32_t valkurm_draw(id<MTLRenderCommandEncoder> e,
			     const GfxWorldItem *it, const float *vp,
			     const float *pixel, int detail)
{
	const struct valkurm_bounds *b = it->tex->material->bounds;
	simd_float4x4 planes = valkurm_planes(vp, pixel);
	uint32_t n = it->count, first = 0, drawn = 0;
	simd_float3 eye;

	if (detail == WORLD_ROSETTES && (it->flags & GFX_WORLD_ATEST))
		detail = 0;
	memcpy(&eye, g_pbr.iv + 12, 12);
	for (uint32_t i = 0;; i = b->end, b++) {
		if (i < n && valkurm_visible(b, planes, detail, eye))
			continue;
		if (first < i) {
			[e drawPrimitives:MTLPrimitiveTypeTriangle
				vertexStart:3 * first
				vertexCount:3 * (i - first)];
			drawn++;
		}
		if (i == n)
			break;
		first = b->end;
	}
	return drawn;
}

/* Animated palms bypass the static zone. Only light maps need this copy. */
static void valkurm_shade(void)
{
	struct GfxPbrZoneCfg *cfg = &g_pbr.cfg;
	uint32_t i = cfg->nmeshes;
	struct GfxPbrZoneMesh *z;

	if (i >= GFX_PBR_MAX_ZONE_MESHES)
		return;
	z = &cfg->meshes[i];
	*z = (struct GfxPbrZoneMesh){ .space = GFX_PBR_SPACE_FFXI,
				      .world_space = 1,
				      .alpha_test = 1 };
	snprintf(z->glb_path, sizeof(z->glb_path), "%s/shade.glb", cfg->dir);
	if (pbr_load_prop(&g_pbr.meshes[i], NULL, z)) {
		valkurm_prepare(&g_pbr.meshes[i], z, 0);
		cfg->nmeshes++;
	} else {
		pbr_free_model(&g_pbr.meshes[i]);
	}
}

static void pbr_zone_models(uint32_t id)
{
	if (!id || !gfx_pbr_pack_load_zone(id, &g_pbr.cfg))
		return;
	if (g_pbr.cfg.missing_mesh) {
		fprintf(stderr, "[recomp] gfx: incomplete zone %u in %s\n", id,
			g_pbr.cfg.dir);
		pbr_zone_clear();
		return;
	}
	for (uint32_t i = 0; i < g_pbr.cfg.nmeshes;) {
		struct GfxPbrZoneMesh *z = &g_pbr.cfg.meshes[i];
		int detail = id == 103 ? valkurm_detail(z->glb_path) : 0;

		if (detail && !g_pbr.valkurm) {
			g_pbr.cfg.nmeshes--;
			memmove(z, z + 1, (g_pbr.cfg.nmeshes - i) * sizeof(*z));
			continue;
		}
		if (!pbr_load_prop(&g_pbr.meshes[i], NULL, z)) {
			fprintf(stderr, "[recomp] gfx: cannot load %s\n",
				z->glb_path);
			/* A missing mesh must not leave a hole. */
			pbr_zone_clear();
			return;
		}
		if (detail)
			valkurm_prepare(&g_pbr.meshes[i], z, detail);
		i++;
	}
	g_pbr.nvisible = g_pbr.cfg.nmeshes;
	if (id == 103 && g_pbr.valkurm) {
		for (int i = 0; i < PLANT_COUNT; i++) {
			char name[24];

			snprintf(name, sizeof(name), "%016llx.dds",
				 (unsigned long long)valkurm_plants[i]);
			g_pbr.palms[i] = pbr_zone_image(name);
		}
		if (g_pbr.palms[0]) {
			g_pbr.roots = pbr_zone_image("roots.dds");
			valkurm_shade();
			g_pbr.wash = pbr_zone_image("wash.png");
		}
	}
	if (g_pbr.cfg.has_marsh_y ||
	    (g_pbr.cfg.has_terrain_y && g_pbr.cfg.ngrass)) {
		char zone[16];
		const char *grass = getenv("FFXI_PBR_GRASS_ZONE");

		g_pbr.marsh = pbr_zone_image("marsh.png");
		if (!g_pbr.marsh)
			fprintf(stderr,
				"[recomp] gfx: cannot load %s/marsh.png\n",
				g_pbr.cfg.dir);
		snprintf(zone, sizeof(zone), "%u", id);
		if (g_pbr.marsh && !g_pbr.cfg.has_marsh_y &&
		    !g_pbr.cfg.short_grass && grass && !strcmp(grass, zone))
			g_pbr.field_grass = field_grass_library();
	}
	g_pbr.tree_cutout = pbr_zone_sheet(g_pbr.cfg.tree_cutout);
	g_pbr.solid_albedo = pbr_zone_sheet(g_pbr.cfg.solid_albedo);
	fprintf(stderr, "[recomp] gfx: Metal zone %u (%u meshes, %u lamps)\n",
		id, g_pbr.cfg.nmeshes, g_pbr.cfg.nlights);
}

static id<MTLTexture> pbr_zone_sheet(uint64_t hash)
{
	char name[24];

	if (!hash)
		return nil;
	snprintf(name, sizeof(name), "%016llx.dds", (unsigned long long)hash);
	return pbr_zone_image(name);
}

static void pbr_zone(void)
{
	uint32_t id = gfx_pbr_pack_get_zone();

	if (id == g_pbr.zone)
		return;
	lamp_zone_reset();
	pbr_zone_clear();
	g_pbr.drawn = 0;
	g_pbr.zone = id;
	g_pbr.have_water = 0;
	pbr_zone_models(id);
	geo_load(id);
	if (id)
		gfx_pbr_load_reed_beds(id, &g_pbr.beds);
	if (id && g_pbr.reflect && gfx_pbr_load_water(id, &g_pbr.surface)) {
		struct GfxPbrWater *water = &g_pbr.surface;
		size_t n = water->nvertices * sizeof(*water->vertices);

		g_pbr.shoreline = [g_dev
			newBufferWithBytes:water->vertices
				    length:n
				   options:MTLResourceStorageModeShared];
		free(water->vertices);
		water->vertices = NULL;
	}
}

static void metal_pbr_shutdown(void)
{
	if (!g_pbr.on)
		return;
	cloud_shutdown();
	[g_pbr.surface_pipe release];
	[g_pbr.mirror_pipe release];
	[g_pbr.breakers release];
	[g_pbr.before release];
	pbr_zone_clear();
	for (uint32_t i = 0; g_pbr.models && i < gfx_pbr_pack_model_count();
	     i++)
		pbr_free_model(&g_pbr.models[i]);
	free(g_pbr.models);
	for (size_t i = 0; i < 1024; i++) {
		struct metal_mat_entry *e = g_pbr.buckets[i];

		while (e) {
			struct metal_mat_entry *next = e->next;

			pbr_drop(e);
			free(e);
			e = next;
		}
	}
	free(g_pbr.batch.items);
	free(g_pbr.batch.inst);
	free(g_pbr.batch.world);
	free(g_pbr.batch.inv);
	free(g_pbr.batch.placements);
	free(g_pbr.chars);
	for (unsigned int i = 0; i < 8; i++)
		reed_release(&g_pbr.reeds[i]);
	[g_pbr.white release];
	[g_pbr.cube release];
	[g_pbr.grain release];
	gfx_pbr_pack_shutdown();
	memset(&g_pbr, 0, sizeof(g_pbr));
	g_pbr_hashing = 0;
}

static int pbr_hidden(const GfxWorldItem *it, const float *world)
{
	const struct GfxPbrZoneCfg *z = &g_pbr.cfg;
	uint64_t hash = it->tex ? it->tex->pbr_hash : 0;

	if (z->hide_all)
		return 1;
	for (uint32_t i = 0; i < z->nhide_meshes; i++)
		if (it->mesh_hash && z->hide_meshes[i] == it->mesh_hash)
			return 1;
	for (uint32_t i = 0; i < z->nhides; i++) {
		const struct GfxPbrZoneHide *h = &z->hides[i];
		float c[3];

		if ((h->hash && h->hash != hash) ||
		    (h->mesh_hash && h->mesh_hash != it->mesh_hash))
			continue;
		if (!h->has_box)
			return 1;
		pbr_mdl_xform_pt(world, it->center, c);
		if (c[0] >= h->mn[0] && c[0] <= h->mx[0] && c[1] >= h->mn[1] &&
		    c[1] <= h->mx[1] && c[2] >= h->mn[2] && c[2] <= h->mx[2])
			return 1;
	}
	return 0;
}

/* Scratch arrays have no live contents between batches. */
static void *pbr_scratch(void *ptr, size_t *cap, size_t n, size_t stride)
{
	if (*cap < n) {
		free(ptr);
		ptr = calloc(n + n / 2, stride);
		*cap = ptr ? n + n / 2 : 0;
	}
	return ptr;
}

/* Group the pieces of one prop before fitting its replacement to them. */
static void pbr_place(struct metal_placement *list, uint32_t *count,
		      const GfxWorldItem *it, struct metal_model *model,
		      const struct GfxPbrModelSpec *spec)
{
	uint32_t j;
	struct metal_placement *d;

	for (j = 0; j < *count; j++)
		if (list[j].inst == it->inst && list[j].model == model)
			break;
	d = &list[j];
	d->inst = it->inst;
	d->model = model;
	d->spec = spec;
	for (int a = 0; a < 3; a++) {
		float lo = it->center[a] - it->extent[a];
		float hi = it->center[a] + it->extent[a];

		d->mn[a] = j == *count ? lo : fminf(lo, d->mn[a]);
		d->mx[a] = j == *count ? hi : fmaxf(hi, d->mx[a]);
	}
	if (j == *count)
		(*count)++;
}

static void pbr_zone_matrix(float *out, const struct GfxPbrZoneMesh *z,
			    const struct metal_model *m)
{
	float h = m->mx[1] - m->mn[1];
	float sc = z->height_y > 0 && h > 1e-4f ? z->height_y / h : 1;
	float r = z->rot_deg * 0.0174532925f;
	float x = (m->mn[0] + m->mx[0]) * 0.5f;
	float y = m->mx[1];
	float v = (m->mn[2] + m->mx[2]) * 0.5f;

	memset(out, 0, 64);
	out[0] = out[5] = out[10] = out[15] = 1;
	if (z->world_space)
		return;
	out[0] = sc * z->sx_mul * cosf(r);
	out[2] = -sc * z->sx_mul * sinf(r);
	out[5] = sc;
	out[8] = sc * z->sz_mul * sinf(r);
	out[10] = sc * z->sz_mul * cosf(r);
	out[12] = z->pos[0] - x * out[0] - v * out[8];
	out[13] = z->pos[1] - y * sc;
	out[14] = z->pos[2] - x * out[2] - v * out[10];
}

static void pbr_prop_matrix(float *out, const float *world,
			    const struct metal_placement *p)
{
	float center[3], extent[3], local[16];

	for (int i = 0; i < 3; i++) {
		center[i] = 0.5f * (p->mn[i] + p->mx[i]);
		extent[i] = 0.5f * (p->mx[i] - p->mn[i]);
	}
	gfx_pbr_prop_local_matrix(p->spec, p->model->mn, p->model->mx, center,
				  extent, local);
	gfx_mat_mul(out, local, world);
}

static uint32_t pbr_nearest_inst(const GfxWorldFrame *f, uint32_t ni,
				 const float center[3])
{
	uint32_t best = 0;
	float best_d2 = FLT_MAX;

	for (uint32_t k = 0; k < ni; k++) {
		const float *w = f->inst[k].world;
		float dx = w[12] - center[0];
		float dy = w[13] - center[1];
		float dz = w[14] - center[2];
		float d2 = dx * dx + dy * dy + dz * dz;

		if (d2 < best_d2) {
			best_d2 = d2;
			best = k;
		}
	}
	return best;
}

/*
 * The visible pass carries lighting per instance. Light maps also include
 * trees outside the camera view and need only the transforms.
 */
static void pbr_world(GfxWorldFrame *f, GfxGiZone *z)
{
	struct metal_batch *b = &g_pbr.batch;
	const struct GfxPbrZoneCfg *cfg = &g_pbr.cfg;
	const GfxWorldItem *items = f ? f->item : z->item;
	uint32_t n = f ? f->nitem : z->nitem;
	uint32_t ni = f ? f->ninst : z->nworld;
	uint32_t nmeshes = f ? g_pbr.nvisible : cfg->nmeshes;
	uint32_t np = 0, kept = 0, opaque = 0;
	size_t extra = 0, extra_inst = 0;
	uint32_t triangles = 0;
	int local_light = f && g_pbr.rt && ni > 1;

	if (f && g_pbr.drawn == g_serial)
		nmeshes = 0;
	if ((!geo_count && !gfx_pbr_pack_model_count() && !nmeshes &&
	     !cfg->hide_all && !cfg->nhides && !cfg->nhide_meshes) ||
	    (f && !ni))
		return;
	b->placements = pbr_scratch(b->placements, &b->nplacements, n,
				    sizeof(*b->placements));
	b->items = pbr_scratch(b->items, &b->nitems, n, sizeof(*b->items));
	if (n && (!b->placements || !b->items))
		return;
	for (uint32_t i = 0; i < n; i++) {
		const GfxWorldItem *it = &items[i];
		const struct GfxPbrModelSpec *spec;
		struct metal_model *model;
		const float *w;

		if (it->inst >= ni)
			continue;
		w = f ? f->inst[it->inst].world : z->world + 16 * it->inst;
		if (pbr_hidden(it, w))
			continue;
		spec = gfx_pbr_pack_find_prop_model(
			it->mesh_hash, it->tex ? it->tex->pbr_hash : 0);
		model = pbr_model(spec);
		if (model) {
			pbr_place(b->placements, &np, it, model, spec);
			continue;
		}
		b->items[kept] = *it;
		triangles += geo_replace(&b->items[kept++]);
		/* GI flattens every instance into one triangle buffer. */
		if (triangles > 2000000)
			return;
		if (!(it->flags & GFX_WORLD_BLEND))
			opaque = kept;
	}
	extra_inst = np;
	for (uint32_t i = 0; i < np; i++)
		extra += b->placements[i].model->count;
	for (uint32_t i = 0; i < nmeshes; i++) {
		extra += g_pbr.meshes[i].count;
		if (local_light && cfg->meshes[i].world_space)
			extra_inst += g_pbr.meshes[i].count;
		else
			extra_inst += 1;
	}
	if (extra > UINT32_MAX - kept || extra_inst > UINT32_MAX - ni)
		return;
	if (kept == n && !extra) {
		if (triangles && f)
			f->item = b->items;
		if (triangles && z)
			z->item = b->items;
		return;
	}
	if (kept + extra > b->nitems) {
		size_t cap = kept + extra;
		GfxWorldItem *more = realloc(b->items, cap * sizeof(*more));

		if (!more)
			return;
		b->items = more;
		b->nitems = cap;
	}
	if (kept > opaque && extra)
		memmove(b->items + opaque + extra, b->items + opaque,
			(kept - opaque) * sizeof(*b->items));
	uint32_t total = ni + (uint32_t)extra_inst;

	if (f) {
		b->inst = pbr_scratch(b->inst, &b->ninst, total,
				      sizeof(*b->inst));
		if (!b->inst)
			return;
		memcpy(b->inst, f->inst, ni * sizeof(*b->inst));
	} else {
		b->world = pbr_scratch(b->world, &b->nworld, total, 64);
		b->inv = pbr_scratch(b->inv, &b->ninv, total, 64);
		if (!b->world || !b->inv)
			return;
		if (ni)
			memcpy(b->world, z->world, ni * 64);
		if (ni && z->world_inv)
			memcpy(b->inv, z->world_inv, ni * 64);
	}
	uint32_t next_dst = ni;

	for (uint32_t i = 0; i < np + nmeshes; i++) {
		struct metal_placement *p = i < np ? &b->placements[i] : NULL;
		struct metal_model *m = p ? p->model : &g_pbr.meshes[i - np];
		int per_prim = !p && local_light &&
			       cfg->meshes[i - np].world_space;
		uint32_t base_dst = next_dst;

		if (!per_prim) {
			float *w = f ? b->inst[base_dst].world :
				       b->world + 16 * base_dst;
			float *iv = f ? b->inst[base_dst].world_inv :
					b->inv + 16 * base_dst;

			if (f)
				b->inst[base_dst] = f->inst[p ? p->inst : 0];
			if (p)
				pbr_prop_matrix(w,
						f ? f->inst[p->inst].world :
						    z->world + 16 * p->inst,
						p);
			else
				pbr_zone_matrix(w, &cfg->meshes[i - np], m);
			if (!gfx_mat_inverse(iv, w))
				return;
			next_dst++;
		}
		for (uint32_t j = 0; j < m->count; j++) {
			struct metal_prim *pr = &m->prims[j];
			uint32_t dst = base_dst;

			if (per_prim) {
				uint32_t near =
					pbr_nearest_inst(f, ni, pr->center);

				dst = next_dst++;
				b->inst[dst] = f->inst[near];
				pbr_zone_matrix(b->inst[dst].world,
						&cfg->meshes[i - np], m);
				if (!gfx_mat_inverse(b->inst[dst].world_inv,
						     b->inst[dst].world))
					return;
			}
			GfxWorldItem *it = &b->items[opaque++];

			*it = (GfxWorldItem){ .vb = pr->vb,
					      .tex = &pr->tex,
					      .count = pr->count,
					      .prim = GFX_TRIANGLELIST,
					      .inst = dst,
					      .flags = pr->flags };
			it->samp.addr_u = it->samp.addr_v = it->samp.addr_w = 1;
			it->samp.min = it->samp.mag = it->samp.mip = 2;
		}
	}
	if (f) {
		if (nmeshes)
			g_pbr.drawn = g_serial;
		f->item = b->items;
		f->nitem = kept + extra;
		f->inst = b->inst;
		f->ninst = total;
	} else {
		z->item = b->items;
		z->nitem = kept + extra;
		z->world = b->world;
		z->world_inv = b->inv;
		z->nworld = total;
	}
}

static void pbr_chars(GfxCharFrame *f)
{
	uint32_t n = 0;

	if (!gfx_pbr_pack_model_count())
		return;
	for (uint32_t i = 0; i < f->nitem; i++) {
		const GfxCharItem *it = &f->item[i];
		const struct GfxPbrModelSpec *spec =
			gfx_pbr_pack_find_char_model(
				it->mesh_hash, it->tex ? it->tex->pbr_hash : 0);
		struct metal_model *m = pbr_model(spec);
		uint32_t count = 1;

		if (m && (it->palette >= f->nbones ||
			  m->max_bone >= f->nbones - it->palette ||
			  (it->nbones && m->max_bone >= it->nbones)))
			m = NULL;
		if (m) {
			count = m->count;
			for (uint32_t k = 0; k < n; k++) {
				const GfxCharItem *a = &g_pbr.chars[k];

				if (a->palette == it->palette &&
				    a->state == it->state &&
				    a->vb == m->prims[0].vb) {
					count = 0;
					break;
				}
			}
		}
		if (count > UINT32_MAX - n)
			return;
		if (n + count > g_pbr.nchars) {
			size_t cap = (size_t)f->nitem + n + count;
			GfxCharItem *more =
				realloc(g_pbr.chars, cap * sizeof(*more));

			if (!more)
				return;
			g_pbr.chars = more;
			g_pbr.nchars = cap;
		}
		if (!m) {
			g_pbr.chars[n++] = *it;
			continue;
		}
		for (uint32_t j = 0; j < count; j++) {
			struct metal_prim *pr = &m->prims[j];
			GfxCharItem *d = &g_pbr.chars[n++];

			*d = *it;
			d->vb = pr->vb;
			d->uv = pr->uv;
			d->ib = pr->ib;
			d->tex = &pr->tex;
			d->first = d->mirror = d->env = 0;
			d->prim = GFX_TRIANGLELIST;
			d->index_size = 4;
			d->count = pr->count;
		}
	}
	f->item = g_pbr.chars;
	f->nitem = n;
}

enum {
	METAL_PBR_NORMAL = 1u << 10,
	METAL_PBR_ORM = 1u << 11,
	METAL_PBR_BANK = 1u << 15,
	METAL_PBR_SUN_WALL = 1u << 28,
	METAL_PBR_PAVING_TINT = 1u << 29,
};

/* The layout matches PM in gfx_pbr_msl.h. */
struct metal_pbr_uniform {
	float scale[4], extra[4], color[4], emission[4], camera[4];
	uint32_t flags;
	float water, has_water, time;
	float canopy[4], bark[4];
	float mip_scale;
	uint32_t door_shade, lamp_fade, limbs;
};

/* These sheets are shared with other zones, including Dynamis. */
static int valkurm_material(uint64_t texture)
{
	switch (texture) {
	case 0x102aacb35cab2970ull:
		return DUNE_BRIDGE;
	case 0x7663a535604afea7ull:
	case 0x55d24442f27949b8ull:
	case 0xd16e37dedacd040eull:
		return DUNE_SAND;
	case 0xde308445b921978eull:
	case 0x8427de3fbef51258ull:
		return DUNE_CLIFF;
	case 0xbd5a48b3971f315full:
	case 0x81a1b22490e61093ull:
		return DUNE_FOOT;
	case 0x6d572dfeb1b14cfbull:
		return DUNE_GATE;
	case 0x3e25d8f963e78150ull:
		return DUNE_WRECK;
	case 0x35a9326317fa28c2ull:
		return DUNE_OUTPOST;
	case 0x4e6c2004d6cfb541ull:
	case 0xa560eaf0d1703958ull:
	case 0x30760668740e9d84ull:
	case 0xf1d4a5ca09b8815aull:
	case 0xaa2a8452481b59a1ull:
	case 0x5662a6635ef22bffull:
		return DUNE_BEAM;
	default:
		return 0;
	}
}

/* Solid surfaces in Bastok Markets and Windurst Woods share one shade. */
static int town_shade(uint32_t flags)
{
	uint32_t skip = PBR_PROP | PBR_FOLIAGE | PBR_REEDS | PBR_SPRIG |
			PBR_MOSS | PBR_FROND | PBR_BARK | PBR_SOURCE_CUTOUT;

	return g_pbr.town_shade && (g_pbr.zone == 235 || g_pbr.zone == 241) &&
	       (flags & PBR_ON) && !(flags & skip);
}

static const struct GfxPbrMatParams *pbr_bind(const GfxTex *t, uint64_t mesh,
					      int global, int character,
					      int solid, GfxSampler *sk,
					      int *simple)
{
	struct metal_material *m = pbr_resolve(t, mesh);
	struct metal_pbr_uniform u = { 0 };
	id<MTLTexture> base = t->view, normal = nil, orm = nil;
	int cutout = m && (m->params.flags & PBR_SOURCE_CUTOUT);

	/* A shared sheet may also cover bark or a different detail level. */
	if (cutout) {
		if (character || !mesh || t->levels != 1 ||
		    (m->albedo &&
		     (m->albedo.width != t->w || m->albedo.height != t->h ||
		      m->albedo.mipmapLevelCount != 1)))
			m = NULL;
	}

	if (m) {
		const struct GfxPbrMatParams *p = &m->params;
		float level = 1.0f - m->day_fade * g_pbr.daylight;

		u.flags = p->flags;
		memcpy(u.canopy, p->canopy, sizeof(u.canopy));
		memcpy(u.bark, p->bark, sizeof(u.bark));
		u.scale[0] = p->nrm;
		u.scale[1] = p->rough;
		u.scale[2] = p->metal;
		u.scale[3] = p->spec;
		u.extra[0] = p->pom;
		u.extra[1] = p->wet;
		u.extra[2] = p->subsurface;
		u.extra[3] = p->sheen;
		memcpy(u.color, m->color, 16);
		for (int i = 0; i < 3; i++)
			u.emission[i] = m->emission[i] * level;
		u.emission[3] = p->face_normal;
		if (m->albedo)
			base = m->albedo;
		if (g_pbr.solid_albedo && solid && !character && !cutout &&
		    t->pbr_hash == g_pbr.cfg.solid_albedo &&
		    g_pbr.zone == gfx_pbr_pack_get_zone())
			base = g_pbr.solid_albedo;
		normal = m->normal;
		orm = m->orm;
	} else if (!cutout && g_pbr.global && global) {
		u.flags = PBR_ON | PBR_WET_ZONE;
		u.scale[0] = 1;
		u.scale[1] = 1.1f;
		u.scale[3] = character ? 1 : 0.85f;
		u.extra[1] = 0.65f;
		for (int i = 0; i < 4; i++)
			u.color[i] = 1;
	}
	if (normal)
		u.flags |= METAL_PBR_NORMAL;
	if (orm)
		u.flags |= METAL_PBR_ORM;
	if (g_pbr.have_view)
		memcpy(u.camera, g_pbr.iv + 12, 12);
	u.has_water = g_pbr.env.has_water_y || g_pbr.cfg.has_water_y ||
		      g_pbr.have_water;
	u.water = g_pbr.env.has_water_y ? g_pbr.env.water_y :
		  g_pbr.cfg.has_water_y ? g_pbr.cfg.water_y :
					  g_pbr.water_y;
	if (u.flags && !character && t->w == 1 && t->h == 1 &&
	    !(u.flags & PBR_HAS_ALBEDO)) {
		u.flags |= PBR_UNTEX;
		if (u.has_water)
			u.flags |= PBR_WATER;
	}
	/* City paths and lawns share a texture. Keep the painted soil. */
	if (!character && g_pbr.marsh && !g_pbr.cfg.short_grass &&
	    t->pbr_hash) {
		for (uint32_t i = 0; i < g_pbr.cfg.ngrass; i++) {
			if (g_pbr.cfg.grass[i] != t->pbr_hash)
				continue;
			u.flags |= METAL_PBR_BANK;
			/* Only the marsh fades soil at the waterline. */
			u.camera[3] = g_pbr.cfg.has_marsh_y ?
					      g_pbr.cfg.marsh_y :
					      FLT_MAX;
			break;
		}
	}
	/* A plain tree keeps its leaf lighting and bark relief. */
	if (simple) {
		uint32_t leaves = PBR_SPRIG | PBR_MOSS | PBR_FROND;
		uint32_t maps = PBR_HAS_ALBEDO | METAL_PBR_NORMAL |
				METAL_PBR_ORM;
		int tree = (u.flags & leaves) ? (u.flags & PBR_FOLIAGE) :
						(u.flags & PBR_BARK);

		*simple = !(u.flags & PBR_ON) || (tree && !(u.flags & maps)) ||
			  (cutout && !normal);
	}
	/* The low sun light is tuned for Bastok Markets. */
	if (!character && g_pbr.zone == 235 && (u.flags & PBR_ON) &&
	    !(u.flags & (PBR_PROP | PBR_FOLIAGE | PBR_SOURCE_CUTOUT)))
		u.flags |= METAL_PBR_SUN_WALL;
	/* Two cobbles meet in the Markets. Tint both or the join shows. */
	if (g_pbr.paving_tint && !character && g_pbr.zone == 235 &&
	    (u.flags & PBR_ON) &&
	    (t->pbr_hash == 0x1480bf01110a7df4ull ||
	     t->pbr_hash == 0x6a9192ac9262bb3bull))
		u.flags |= METAL_PBR_PAVING_TINT;
	if (solid && town_shade(u.flags))
		u.flags |= METAL_PBR_PAVING_TINT;
	u.time = g_pbr.time;
	u.door_shade = g_pbr.door_shade;
	u.lamp_fade = g_pbr.lamp_fade;
	u.limbs = m && !character && t->pbr_hash == 0xc8c89b7359fb867dull;
	/* Single-level originals bypass the sampler bias. Their replacement
	 * maps can still have mip chains.
	 */
	u.mip_scale = t->levels == 1 && rt_upscaled() ? g_up.mip_scale : 1;
	if (u.flags & PBR_ANTITILE)
		sk->addr_u = sk->addr_v = 1;
	/* Changing minification alone can move the alpha test by a pixel. */
	if (m && !cutout) {
		sk->mag = sk->min = 2;
		sk->max_level = sk->lod_cap = 0;
	}
	if (u.flags && !cutout &&
	    ((base.mipmapLevelCount > 1 &&
	      (base != t->view ||
	       (t->levels < 32 && t->filled == (1u << t->levels) - 1))) ||
	     normal.mipmapLevelCount > 1 || orm.mipmapLevelCount > 1)) {
		sk->mip = 2;
		if (sk->min >= 2) {
			float an = g_fxs.aniso > 1 ? g_fxs.aniso : 16;

			sk->min = 3;
			sk->max_aniso = (uint8_t)fminf(an, 16);
		}
	}
	[g_enc setFragmentBytes:&u length:sizeof(u) atIndex:16];
	[g_enc setFragmentTexture:base atIndex:0];
	[g_enc setFragmentTexture:normal ?: g_pbr.white atIndex:9];
	[g_enc setFragmentTexture:orm ?: g_pbr.white atIndex:10];
	[g_enc setFragmentTexture:t->view atIndex:11];
	if (!character)
		[g_enc setFragmentTexture:g_pbr.grain ?: g_pbr.white
				  atIndex:12];
	return m ? &m->params : NULL;
}

static void pbr_track_water(const GfxDraw *d)
{
	size_t off = d->u.offset[0];
	float v[3], eye[3], p[3];

	if (!g_pbr.on || !g_pbr.have_view || g_pbr.env.has_water_y ||
	    g_pbr.cfg.has_water_y)
		return;
	if (d->data[0] && off + 12 <= d->size[0]) {
		memcpy(v, (const uint8_t *)d->data[0] + off, 12);
	} else if (d->buf[0] && d->buf[0]->b.contents) {
		off += d->buf_off[0] + (size_t)d->vertex_start * d->u.stride[0];
		if (off + 12 > d->buf[0]->size)
			return;
		memcpy(v, (const uint8_t *)d->buf[0]->b.contents + off, 12);
	} else {
		return;
	}
	pbr_mdl_xform_pt(d->u.wv, v, eye);
	pbr_mdl_xform_pt(g_pbr.iv, eye, p);
	if (isfinite(p[1]) && fabsf(p[1]) < 5000 &&
	    (!g_pbr.have_water || p[1] > g_pbr.water_y + 0.05f)) {
		g_pbr.have_water = 1;
		g_pbr.water_y = p[1];
	}
}

static void pbr_env(const GfxCharFrame *f, const GfxCharItem *it)
{
	GfxCharEnv env = { 0 };
	id<MTLTexture> flat = g_pbr.white, cube = g_pbr.cube;
	const GfxSampler *sk = &it->samp;

	if (it->env && it->env <= f->nenv && it->env_tex) {
		GfxTex *t = it->env_tex;

		env = f->env[it->env - 1];
		env.kind[1] = t->type == GFX_TEX_CUBE ? 2 : 1;
		if (t->type == GFX_TEX_CUBE)
			cube = t->view;
		else
			flat = t->view;
		t->used = g_serial;
		sk = &it->env_samp;
	}
	[g_enc setVertexBytes:&env length:sizeof(env) atIndex:16];
	[g_enc setFragmentTexture:flat atIndex:12];
	[g_enc setFragmentTexture:cube atIndex:13];
	[g_enc setFragmentSamplerState:sampler(sk) atIndex:2];
}
