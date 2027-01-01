/*
 * Vulkan PBR material cache, async streaming uploads, GLB/prop mesh loader,
 * and texture/geometry dump helpers. Included by gfx_vulkan.c after
 * gfx_tex_upload().
 */
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define CGLTF_IMPLEMENTATION
#include "../../../third_party/cgltf/cgltf.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include "gfx_pbr_model.h"

static int g_pbr_no_rt;

static struct pbr_entry *pbr_find_entry(uint64_t hash, int create)
{
	for (uint32_t i = 0; i < g_pbr.nentries; ++i)
		if (g_pbr.entries[i].hash == hash)
			return &g_pbr.entries[i];
	if (!create)
		return NULL;
	if (g_pbr.nentries == g_pbr.capentries) {
		uint32_t nc = g_pbr.capentries ? g_pbr.capentries * 2 : 256;
		struct pbr_entry *p = (struct pbr_entry *)realloc(
			g_pbr.entries, nc * sizeof(*p));
		if (!p)
			return NULL;
		g_pbr.entries = p;
		g_pbr.capentries = nc;
	}
	struct pbr_entry *e = &g_pbr.entries[g_pbr.nentries++];

	memset(e, 0, sizeof(*e));
	e->hash = hash;
	return e;
}

static struct pbr_prop *pbr_mesh_alloc_prop(void)
{
	if (g_mesh.nprops == g_mesh.capprops) {
		uint32_t nc = g_mesh.capprops ? g_mesh.capprops * 2u : 128u;
		struct pbr_prop *np = (struct pbr_prop *)realloc(
			g_mesh.props, (size_t)nc * sizeof(*np));

		if (!np)
			return NULL;
		g_mesh.props = np;
		g_mesh.capprops = nc;
	}
	{
		struct pbr_prop *p = &g_mesh.props[g_mesh.nprops++];

		memset(p, 0, sizeof(*p));
		return p;
	}
}

static void mesh_parse_props(void)
{
	const char *mdir = getenv("FFXI_MESH_DIR");

	if (!mdir || !mdir[0])
		return;
	snprintf(g_mesh.dir, sizeof(g_mesh.dir), "%s", mdir);
	char ppath[640];

	snprintf(ppath, sizeof(ppath), "%s/scene.props", g_mesh.dir);
	FILE *f = fopen(ppath, "rb");

	if (!f)
		return;
	char line[1024];

	while (fgets(line, sizeof(line), f)) {
		char *s = line;

		while (*s == ' ' || *s == '\t')
			++s;
		if (*s == '#' || *s == '\n' || *s == '\r' || !*s)
			continue;
		if (!strncmp(s, "water_y ", 8)) {
			g_pbr.water_y = (float)atof(s + 8);
			g_pbr.has_water_y = 1;
		} else if (!strncmp(s, "hide_tex ", 9) &&
			   g_mesh.nhides < GFX_PBR_MAX_HIDES) {
			unsigned long long hh = 0;
			struct pbr_hide *h = &g_mesh.hides[g_mesh.nhides];

			memset(h, 0, sizeof(*h));
			if (sscanf(s + 9, "%llx %f %f %f %f %f %f", &hh,
				   &h->mn[0], &h->mn[1], &h->mn[2], &h->mx[0],
				   &h->mx[1], &h->mx[2]) == 7) {
				h->hash = (uint64_t)hh;
				h->has_box = 1;
				g_mesh.nhides++;
			}
		} else if (!strncmp(s, "light ", 6) &&
			   g_mesh.nlights < GFX_PBR_MAX_ZONE_LIGHTS) {
			struct GfxPbrZoneLight *l =
				&g_mesh.lights[g_mesh.nlights];

			l->day_fade = 0;
			if (sscanf(s + 6, "%f %f %f %f %f %f %f", &l->pos[0],
				   &l->pos[1], &l->pos[2], &l->range,
				   &l->col[0], &l->col[1], &l->col[2]) == 7)
				g_mesh.nlights++;
		} else if (!strncmp(s, "prop ", 5)) {
			char fn[256], mk[128];
			uint32_t fl = 0;
			float er = 0, eg = 0, eb = 0;

			if (sscanf(s + 5, "%255s %127s %u %f %f %f", fn, mk,
				   &fl, &er, &eg, &eb) >= 2) {
				struct pbr_prop *p = pbr_mesh_alloc_prop();

				if (!p)
					continue;
				snprintf(p->mesh_path, sizeof(p->mesh_path),
					 "%s/%s", g_mesh.dir, fn);
				snprintf(p->mat_key, sizeof(p->mat_key), "%s",
					 mk);
				p->flags = fl;
				p->em[0] = er;
				p->em[1] = eg;
				p->em[2] = eb;
			}
		} else if (!strncmp(s, "glb ", 4) && g_mesh.nglbs < 64) {
			char fn[256];
			struct pbr_glb_spec g;

			memset(&g, 0, sizeof(g));
			g.sx_mul = 1.0f;
			g.sz_mul = 1.0f;
			int n = sscanf(s + 4,
				       "%255s %f %f %f %f %f %u %f %f %f %f %f",
				       fn, &g.pos[0], &g.pos[1], &g.pos[2],
				       &g.height_y, &g.rot_deg, &g.flags,
				       &g.sx_mul, &g.sz_mul, &g.em[0], &g.em[1],
				       &g.em[2]);
			if (n >= 7) {
				if (fn[0] == '/')
					snprintf(g.glb_path, sizeof(g.glb_path),
						 "%s", fn);
				else
					snprintf(g.glb_path, sizeof(g.glb_path),
						 "%s/%s", g_mesh.dir, fn);
				g_mesh.glbs[g_mesh.nglbs++] = g;
			}
		}
	}
	fclose(f);
	g_mesh.on = 1;
	fprintf(stderr,
		"[recomp] gfx: MESH dir %s (props=%u glbs=%u hides=%u lights=%u water_y=%.2f)\n",
		g_mesh.dir, g_mesh.nprops, g_mesh.nglbs, g_mesh.nhides,
		g_mesh.nlights, g_pbr.has_water_y ? g_pbr.water_y : 0.0f);
}

static void pbr_init(void)
{
	struct GfxPbrEnvCfg env;

	gfx_pbr_pack_read_env(&env);
	g_pbr.vram_budget = env.vram_budget;
	g_pbr.sync = env.sync;
	g_pbr_no_rt = env.no_rt;
	if (env.packs) {
		snprintf(g_pbr.dir, sizeof(g_pbr.dir), "%s", env.packs);
		if (gfx_pbr_pack_init(env.packs, g_pbr.sync) > 0)
			atexit(gfx_pbr_pack_shutdown);
		g_pbr.on = 1;
		g_pbr.global = 1;
	}
	if (env.global_set) {
		g_pbr.global = env.global_val;
		if (g_pbr.global)
			g_pbr.on = 1;
	}
	if (env.has_water_y) {
		g_pbr.water_y = env.water_y;
		g_pbr.has_water_y = 1;
	}
	if (env.dump) {
		snprintf(g_pbr.dump, sizeof(g_pbr.dump), "%s", env.dump);
		mkdir(g_pbr.dump, 0755);
		g_pbr.dumping = 1;
		fprintf(stderr, "[recomp] gfx: PBR texture dump to %s\n",
			g_pbr.dump);
	}
	if (g_pbr_no_rt)
		fprintf(stderr,
			"[recomp] gfx: PBR hardware RT reflections disabled\n");
	mesh_parse_props();
}

static void pbr_hash_upload(GfxTex *t, const uint8_t *data, uint32_t row_bytes,
			    uint32_t rows)
{
	uint64_t h = gfx_pbr_hash_tex(t->w, t->h, t->fmt, data,
				      (size_t)row_bytes * rows);

	if (t->pbr_hash != h) {
		t->pbr_albedo = NULL;
		t->pbr_normal = NULL;
		t->pbr_orm = NULL;
		t->pbr_hash = h;
		t->pbr_cache_idx = 0;
		t->pbr_cache_gen = 0;
		t->pbr_cache_epoch = 0;
		t->pbr_checked = 0;
		t->pbr_dumped = 0;
		t->pbr_flags = 0;
	}
	if (!g_pbr.dumping)
		return;
	struct pbr_entry *e = pbr_find_entry(h, 1);

	if (e) {
		e->fmt = t->fmt;
		e->w = t->w;
		e->h = t->h;
		e->block = t->block;
		e->texel = t->texel;
	}
	if (t->pbr_dumped)
		return;
	t->pbr_dumped = 1;
	char path[640];

	snprintf(path, sizeof(path), "%s/%016llx.raw", g_pbr.dump,
		 (unsigned long long)h);
	if (access(path, F_OK) == 0)
		return;
	FILE *f = fopen(path, "wb");

	if (!f)
		return;
	uint32_t file_hdr[8] = { FOURCC('X', 'I', 'T', 'X'),
				 t->w,
				 t->h,
				 t->fmt,
				 t->block,
				 t->texel,
				 row_bytes,
				 rows };
	fwrite(file_hdr, sizeof(uint32_t), 8, f);
	fwrite(data, 1, (size_t)row_bytes * rows, f);
	fclose(f);
}

static void pbr_note_draw(const GfxTex *t, int kind, uint32_t tris)
{
	if (!g_pbr.dumping || !t || !t->pbr_hash)
		return;
	struct pbr_entry *e = pbr_find_entry(t->pbr_hash, 0);

	if (!e)
		return;
	if (kind == 0) {
		e->w_draws++;
		e->w_tris += tris;
	} else if (kind == 1) {
		e->c_draws++;
		e->c_tris += tris;
	} else {
		e->water_draws++;
	}
}

static void pbr_flush_manifest(void)
{
	if (!g_pbr.dumping || !g_pbr.nentries)
		return;
	if (g_pbr.last_flush && g_serial - g_pbr.last_flush < 15)
		return;
	g_pbr.last_flush = g_serial;
	char path[640], tmp[656];

	snprintf(path, sizeof(path), "%s/manifest.tsv", g_pbr.dump);
	snprintf(tmp, sizeof(tmp), "%s/manifest.tsv.tmp", g_pbr.dump);
	FILE *f = fopen(tmp, "wb");

	if (!f)
		return;
	fprintf(f,
		"hash\tw\th\tfmt\tblock\ttexel\tworld_draws\tworld_tris\tchar_draws\tchar_tris\twater_draws\n");
	for (uint32_t i = 0; i < g_pbr.nentries; ++i) {
		const struct pbr_entry *e = &g_pbr.entries[i];

		fprintf(f,
			"%016llx\t%u\t%u\t%u\t%u\t%u\t%llu\t%llu\t%llu\t%llu\t%llu\n",
			(unsigned long long)e->hash, e->w, e->h, e->fmt,
			e->block, e->texel, (unsigned long long)e->w_draws,
			(unsigned long long)e->w_tris,
			(unsigned long long)e->c_draws,
			(unsigned long long)e->c_tris,
			(unsigned long long)e->water_draws);
	}
	fclose(f);
	rename(tmp, path);
}

static GfxTex *pbr_upload_rgba(const unsigned char *px, uint32_t uw,
			       uint32_t uh)
{
	if (!px || !uw || !uh)
		return NULL;
	uint32_t levels = 1;

	while ((uw >> levels) || (uh >> levels))
		levels++;
	GfxTex *t = tex_make(GFX_TEX_2D, F_A8R8G8B8, uw, uh, levels,
			     GFX_USE_SAMPLE, VK_FORMAT_R8G8B8A8_UNORM, 1, 0, 0);
	if (!t)
		return NULL;
	size_t bytes = (size_t)uw * uh * 4;
	VkBuffer buf;
	VkDeviceSize off;
	void *dst = ring(bytes, 16, &buf, &off);

	memcpy(dst, px, bytes);
	VkCommandBuffer cb = upcmd();
	VkBufferImageCopy c = { 0 };

	c.bufferOffset = off;
	c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	c.imageSubresource.layerCount = 1;
	c.imageExtent.width = uw;
	c.imageExtent.height = uh;
	c.imageExtent.depth = 1;
	tex_transition_range(cb, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			     t->last_stage, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
			     VK_ACCESS_2_TRANSFER_WRITE_BIT, 0, 1);
	vkCmdCopyBufferToImage(cb, buf, t->img,
			       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
	if (levels > 1) {
		tex_transition_range(cb, t,
				     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				     VK_PIPELINE_STAGE_2_COPY_BIT,
				     VK_ACCESS_2_TRANSFER_WRITE_BIT,
				     VK_PIPELINE_STAGE_2_BLIT_BIT,
				     VK_ACCESS_2_TRANSFER_READ_BIT, 0, 1);
		tex_transition_range(
			cb, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t->last_stage, 0,
			VK_PIPELINE_STAGE_2_BLIT_BIT,
			VK_ACCESS_2_TRANSFER_WRITE_BIT, 1, levels - 1);
		for (uint32_t l = 1; l < levels; ++l) {
			uint32_t sw, sh, dw, dh;
			VkImageBlit b = { 0 };

			level_size(t, l - 1, &sw, &sh);
			level_size(t, l, &dw, &dh);
			b.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			b.srcSubresource.mipLevel = l - 1;
			b.srcSubresource.layerCount = 1;
			b.srcOffsets[1].x = (int32_t)sw;
			b.srcOffsets[1].y = (int32_t)sh;
			b.srcOffsets[1].z = 1;
			b.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			b.dstSubresource.mipLevel = l;
			b.dstSubresource.layerCount = 1;
			b.dstOffsets[1].x = (int32_t)dw;
			b.dstOffsets[1].y = (int32_t)dh;
			b.dstOffsets[1].z = 1;
			vkCmdBlitImage(cb, t->img,
				       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				       t->img,
				       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
				       &b, VK_FILTER_LINEAR);
			tex_transition_range(
				cb, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				VK_PIPELINE_STAGE_2_BLIT_BIT,
				VK_ACCESS_2_TRANSFER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_BLIT_BIT,
				VK_ACCESS_2_TRANSFER_READ_BIT, l, 1);
		}
		tex_transition_range(
			cb, t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT |
				VK_PIPELINE_STAGE_2_BLIT_BIT,
			VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, levels);
	} else {
		tex_transition_range(
			cb, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT,
			VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
				VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, 1);
	}
	t->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	t->last_stage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	t->last_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	t->filled = levels < 32 ? (1u << levels) - 1u : ~0u;
	t->used = g_serial;
	return t;
}

static int pbr_vk_fmt(enum GfxPbrFmt fmt, uint32_t *base_fmt, VkFormat *vf,
		      uint32_t *block)
{
	switch (fmt) {
	case GFX_PBR_FMT_RGBA8:
		*base_fmt = F_A8R8G8B8;
		*vf = VK_FORMAT_R8G8B8A8_UNORM;
		*block = 0;
		return 1;
	case GFX_PBR_FMT_BC1:
		*base_fmt = FOURCC('D', 'X', 'T', '1');
		*vf = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
		*block = 8;
		return 1;
	case GFX_PBR_FMT_BC3:
		*base_fmt = FOURCC('D', 'X', 'T', '5');
		*vf = VK_FORMAT_BC3_UNORM_BLOCK;
		*block = 16;
		return 1;
	case GFX_PBR_FMT_BC4:
		*base_fmt = FOURCC('D', 'X', 'T', '1');
		*vf = VK_FORMAT_BC4_UNORM_BLOCK;
		*block = 8;
		return 1;
	case GFX_PBR_FMT_BC5:
		*base_fmt = FOURCC('D', 'X', 'T', '5');
		*vf = VK_FORMAT_BC5_UNORM_BLOCK;
		*block = 16;
		return 1;
	case GFX_PBR_FMT_BC7:
		*base_fmt = FOURCC('D', 'X', 'T', '5');
		*vf = VK_FORMAT_BC7_UNORM_BLOCK;
		*block = 16;
		return 1;
	default:
		return 0;
	}
}

static GfxTex *pbr_upload_image(const struct GfxPbrImage *img)
{
	uint32_t base_fmt = 0, block = 0;
	VkFormat vf = VK_FORMAT_UNDEFINED;
	size_t align, total = 0;
	size_t mip_off[GFX_PBR_MAX_MIPS];
	VkBufferImageCopy regions[GFX_PBR_MAX_MIPS];
	VkBuffer buf;
	VkDeviceSize off;
	uint8_t *dst;
	VkCommandBuffer cb;
	GfxTex *t;

	if (!img || !img->data || !img->w || !img->h || !img->levels ||
	    img->levels > GFX_PBR_MAX_MIPS)
		return NULL;
	if (!pbr_vk_fmt(img->fmt, &base_fmt, &vf, &block))
		return NULL;
	if (block && !g_has_bc)
		return NULL;
	if (img->fmt == GFX_PBR_FMT_RGBA8 && img->levels == 1u) {
		g_pbr.png_loaded++;
		return pbr_upload_rgba(img->data, img->w, img->h);
	}
	t = tex_make(GFX_TEX_2D, base_fmt, img->w, img->h, img->levels,
		     GFX_USE_SAMPLE, vf, 1, 0, 0);
	if (!t)
		return NULL;
	align = (size_t)g_props.limits.optimalBufferCopyOffsetAlignment;
	if (align < 16u)
		align = 16u;
	for (uint32_t l = 0; l < img->levels; ++l) {
		total = (total + align - 1u) & ~(align - 1u);
		mip_off[l] = total;
		total += img->mips[l].size;
	}
	dst = (uint8_t *)ring(total, align, &buf, &off);
	memset(regions, 0, sizeof(regions));
	for (uint32_t l = 0; l < img->levels; ++l) {
		memcpy(dst + mip_off[l], img->data + img->mips[l].offset,
		       img->mips[l].size);
		regions[l].bufferOffset = off + mip_off[l];
		regions[l].imageSubresource.aspectMask =
			VK_IMAGE_ASPECT_COLOR_BIT;
		regions[l].imageSubresource.mipLevel = l;
		regions[l].imageSubresource.layerCount = 1;
		regions[l].imageExtent.width = img->mips[l].w;
		regions[l].imageExtent.height = img->mips[l].h;
		regions[l].imageExtent.depth = 1;
	}
	cb = upcmd();
	tex_transition_range(cb, t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			     t->last_stage, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
			     VK_ACCESS_2_TRANSFER_WRITE_BIT, 0, img->levels);
	vkCmdCopyBufferToImage(cb, buf, t->img,
			       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			       img->levels, regions);
	tex_transition_range(cb, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			     VK_PIPELINE_STAGE_2_COPY_BIT,
			     VK_ACCESS_2_TRANSFER_WRITE_BIT,
			     VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
				     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
				     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0,
			     img->levels);
	t->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	t->last_stage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	t->last_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	t->filled = img->levels < 32 ? (1u << img->levels) - 1u : ~0u;
	t->used = g_serial;
	g_pbr.dds_loaded++;
	return t;
}

static GfxTex *pbr_load_tex_file(const char *path)
{
	struct GfxPbrImage img;
	GfxTex *t;

	if (!gfx_pbr_load_image_file(path, &img))
		return NULL;
	t = pbr_upload_image(&img);
	gfx_pbr_image_free(&img);
	return t;
}

static uint32_t pbr_mat_slot(uint64_t h, uint32_t cap)
{
	h ^= h >> 33;
	h *= 0xff51afd7ed558ccdull;
	h ^= h >> 33;
	return (uint32_t)(h & (cap - 1u));
}

static int pbr_cache_grow(uint32_t new_cap)
{
	struct pbr_gpu_mat *nm;

	nm = (struct pbr_gpu_mat *)calloc(new_cap, sizeof(*nm));
	if (!nm)
		return 0;
	for (uint32_t i = 0; i < g_pbr.mat_cap; ++i) {
		uint32_t s;

		if (!g_pbr.mats[i].hash)
			continue;
		s = pbr_mat_slot(g_pbr.mats[i].hash, new_cap);
		while (nm[s].hash)
			s = (s + 1u) & (new_cap - 1u);
		nm[s] = g_pbr.mats[i];
	}
	free(g_pbr.mats);
	g_pbr.mats = nm;
	g_pbr.mat_cap = new_cap;
	g_pbr.cache_epoch++;
	return 1;
}

static uint32_t pbr_cache_find(uint64_t h, int create)
{
	uint32_t s;

	if (!h)
		return ~0u;
	if (!g_pbr.mat_cap) {
		if (!create || !pbr_cache_grow(1024u))
			return ~0u;
	} else if (create &&
		   (g_pbr.mat_used + 1u) * 10u >= g_pbr.mat_cap * 7u) {
		if (!pbr_cache_grow(g_pbr.mat_cap * 2u))
			return ~0u;
	}
	s = pbr_mat_slot(h, g_pbr.mat_cap);
	while (g_pbr.mats[s].hash) {
		if (g_pbr.mats[s].hash == h)
			return s;
		s = (s + 1u) & (g_pbr.mat_cap - 1u);
	}
	if (!create)
		return ~0u;
	g_pbr.mats[s].hash = h;
	g_pbr.mats[s].state = PBR_MAT_EMPTY;
	g_pbr.mats[s].gen = 1u;
	g_pbr.mat_used++;
	return s;
}

static void pbr_vram_evict(size_t target)
{
	uint32_t dropped = 0;

	if (!g_pbr.vram_budget || !g_pbr.mats)
		return;
	while (g_pbr.vram_used > target) {
		uint32_t best = ~0u;
		uint64_t oldest = ~0ull;

		for (uint32_t i = 0; i < g_pbr.mat_cap; ++i) {
			struct pbr_gpu_mat *m = &g_pbr.mats[i];

			if (m->state != PBR_MAT_READY || !m->vram_bytes)
				continue;
			if (m->last_used + FRAMES + 2u >= g_serial)
				continue;
			if (m->last_used < oldest) {
				oldest = m->last_used;
				best = i;
			}
		}
		if (best == ~0u)
			break;
		{
			struct pbr_gpu_mat *m = &g_pbr.mats[best];

			if (m->albedo) {
				gfx_tex_destroy(m->albedo);
				m->albedo = NULL;
			}
			if (m->normal) {
				gfx_tex_destroy(m->normal);
				m->normal = NULL;
			}
			if (m->orm) {
				gfx_tex_destroy(m->orm);
				m->orm = NULL;
			}
			if (g_pbr.vram_used >= m->vram_bytes)
				g_pbr.vram_used -= m->vram_bytes;
			else
				g_pbr.vram_used = 0;
			m->vram_bytes = 0;
			m->state = PBR_MAT_EMPTY;
			m->gen++;
			g_pbr.evicted++;
			dropped++;
		}
	}
	if (dropped) {
		fprintf(stderr,
			"[recomp] gfx: PBR evicted %u material(s), vram=%.1f/%.1f MB\n",
			dropped, (double)g_pbr.vram_used / (1024.0 * 1024.0),
			(double)g_pbr.vram_budget / (1024.0 * 1024.0));
	}
}

static size_t pbr_commit_loaded(struct GfxPbrLoadedMat *lm)
{
	uint32_t idx = pbr_cache_find(lm->hash, 1);
	struct pbr_gpu_mat *m;
	size_t bytes = 0;

	if (idx == ~0u)
		return 0;
	m = &g_pbr.mats[idx];
	if (m->state == PBR_MAT_READY)
		return 0;
	if (!lm->ok) {
		m->state = PBR_MAT_FAILED;
		m->gen++;
		return 0;
	}
	m->params = lm->params;
	if (lm->albedo.data) {
		m->albedo = pbr_upload_image(&lm->albedo);
		if (m->albedo) {
			bindless_tex_fast(m->albedo);
			bytes += lm->albedo.vram_bytes;
		} else {
			m->params.flags &= ~(uint32_t)PBR_HAS_ALBEDO;
		}
	}
	if (lm->normal.data) {
		m->normal = pbr_upload_image(&lm->normal);
		if (m->normal) {
			bindless_tex_fast(m->normal);
			bytes += lm->normal.vram_bytes;
		}
	}
	if (lm->orm.data) {
		m->orm = pbr_upload_image(&lm->orm);
		if (m->orm) {
			bindless_tex_fast(m->orm);
			bytes += lm->orm.vram_bytes;
		}
	}
	m->vram_bytes = bytes;
	m->last_used = g_serial;
	m->state = PBR_MAT_READY;
	m->gen++;
	g_pbr.vram_used += bytes;
	g_pbr.loaded++;
	return bytes;
}

static void pbr_stream_pump(void)
{
	struct GfxPbrLoadedMat lm;
	uint32_t count = 0;
	size_t bytes = 0;

	if (!g_pbr.on || !gfx_pbr_pack_active())
		return;
	if (g_pbr.pump_serial == g_serial)
		return;
	g_pbr.pump_serial = g_serial;
	while ((g_pbr.sync || (count < 4u && bytes < 16u * 1024u * 1024u)) &&
	       gfx_pbr_pack_poll(&lm)) {
		bytes += pbr_commit_loaded(&lm);
		gfx_pbr_loaded_free(&lm);
		count++;
	}
	if (g_pbr.vram_budget && g_pbr.vram_used > g_pbr.vram_budget)
		pbr_vram_evict(g_pbr.vram_budget);
}

static void pbr_apply_mat_to_tex(GfxTex *t, struct pbr_gpu_mat *m, uint32_t idx)
{
	t->pbr_albedo = m->albedo;
	t->pbr_normal = m->normal;
	t->pbr_orm = m->orm;
	t->pbr_nrm = m->params.nrm;
	t->pbr_rough = m->params.rough;
	t->pbr_metal = m->params.metal;
	t->pbr_spec = m->params.spec;
	t->pbr_pom = m->params.pom;
	t->pbr_wet = m->params.wet;
	t->pbr_sss = m->params.subsurface;
	t->pbr_sheen = m->params.sheen;
	t->pbr_flags = m->params.flags;
	t->pbr_cache_idx = idx;
	t->pbr_cache_gen = m->gen;
	t->pbr_cache_epoch = g_pbr.cache_epoch;
	m->last_used = g_serial;
}

static void pbr_resolve(GfxTex *t)
{
	uint32_t idx;
	struct pbr_gpu_mat *m;

	if (!g_pbr.on || !t || !t->pbr_hash)
		return;
	if (!gfx_pbr_pack_active()) {
		t->pbr_checked = 1;
		return;
	}
	/* Fast path: cached slot still valid and resident. */
	if (t->pbr_cache_gen && t->pbr_cache_epoch == g_pbr.cache_epoch &&
	    t->pbr_cache_idx < g_pbr.mat_cap) {
		m = &g_pbr.mats[t->pbr_cache_idx];
		if (m->hash == t->pbr_hash && m->gen == t->pbr_cache_gen &&
		    m->state == PBR_MAT_READY) {
			m->last_used = g_serial;
			return;
		}
	}
	/* Clear stale pointers before re-binding or requesting. */
	if (t->pbr_flags) {
		t->pbr_albedo = NULL;
		t->pbr_normal = NULL;
		t->pbr_orm = NULL;
		t->pbr_flags = 0;
		t->pbr_cache_gen = 0;
	}
	if (t->pbr_checked)
		return;
	if (!gfx_pbr_pack_has(t->pbr_hash)) {
		t->pbr_checked = 1;
		return;
	}
	idx = pbr_cache_find(t->pbr_hash, 1);
	if (idx == ~0u)
		return;
	m = &g_pbr.mats[idx];
	if (m->state == PBR_MAT_READY) {
		pbr_apply_mat_to_tex(t, m, idx);
		return;
	}
	if (m->state == PBR_MAT_FAILED) {
		t->pbr_checked = 1;
		return;
	}
	if (m->state == PBR_MAT_PENDING)
		return;
	if (g_pbr.sync) {
		struct GfxPbrLoadedMat lm;

		if (gfx_pbr_pack_load_sync(t->pbr_hash, &lm)) {
			pbr_commit_loaded(&lm);
			gfx_pbr_loaded_free(&lm);
			idx = pbr_cache_find(t->pbr_hash, 0);
			if (idx != ~0u &&
			    g_pbr.mats[idx].state == PBR_MAT_READY)
				pbr_apply_mat_to_tex(t, &g_pbr.mats[idx], idx);
		} else {
			m->state = PBR_MAT_FAILED;
			t->pbr_checked = 1;
		}
		return;
	}
	if (gfx_pbr_pack_request(t->pbr_hash))
		m->state = PBR_MAT_PENDING;
}

static GfxTex *pbr_mdl_orm_unit(void);
static uint32_t g_nglb_tex;

/* The zone owns each upload once, regardless of how many props use it. */
static void pbr_zone_own_texture(GfxTex *t)
{
	if (t && g_mesh.from_pack) {
		t->zone_next = g_mesh.zone_textures;
		g_mesh.zone_textures = t;
	}
}

static GfxTex *pbr_mdl_upload(struct pbr_mdl_image *map, int zone)
{
	if (!map)
		return NULL;
	if (!map->texture) {
		map->texture = pbr_upload_image(&map->pixels);
		if (zone)
			pbr_zone_own_texture(map->texture);
	}
	return map->texture;
}

static void pbr_zone_meshes_clear(void)
{
	if (!g_mesh.from_pack)
		return;
	for (uint32_t i = 0; i < g_mesh.nprops; ++i) {
		struct pbr_prop *p = &g_mesh.props[i];

		if (p->vb)
			gfx_buf_destroy(p->vb);
	}
	g_nglb_tex = 0;
	while (g_mesh.zone_textures) {
		GfxTex *t = g_mesh.zone_textures;

		g_mesh.zone_textures = t->zone_next;
		gfx_tex_destroy(t);
	}
	g_mesh.nprops = 0;
	g_mesh.nglbs = 0;
	g_mesh.nzmeshes = 0;
	g_mesh.nhides = 0;
	free(g_mesh.hide_meshes);
	g_mesh.hide_meshes = NULL;
	g_mesh.nhide_meshes = 0;
	g_mesh.hide_all = 0;
	g_mesh.nlights = 0;
	g_mesh.no_halo.count = 0;
	g_mesh.total_tris = 0;
	g_mesh.on = 0;
	g_mesh.loaded = 0;
	g_mesh.from_pack = 0;
}

static void pbr_zone_load_one(const struct GfxPbrZoneMesh *zm)
{
	struct GfxPbrPropData pd;
	uint32_t loaded_prims = 0, loaded_tris = 0;

	if (!gfx_pbr_load_zone_glb(zm, &pd)) {
		fprintf(stderr, "[recomp] gfx: zone GLB load failed %s\n",
			zm->glb_path);
		return;
	}
	for (uint32_t i = 0; i < pd.nprims; ++i) {
		const struct GfxPbrPropPrim *src = &pd.prims[i];
		struct pbr_prop *p = pbr_mesh_alloc_prop();
		uint32_t bytes = src->nverts * 36u;

		if (!p)
			break;
		p->vb = gfx_buf_create(bytes);
		if (!p->vb) {
			g_mesh.nprops--;
			continue;
		}
		gfx_buf_upload(p->vb, src->verts, bytes);
		snprintf(p->mesh_path, sizeof(p->mesh_path), "%s",
			 zm->glb_path);
		p->nverts = src->nverts;
		p->ntris = src->ntris;
		p->flags = (src->double_sided ? 1u : 0u) |
			   (src->alpha_test ? 2u : 0u) | (zm->wet ? 8u : 0u);
		p->albedo = pbr_mdl_upload(src->albedo, 1);
		if (!p->albedo)
			p->albedo = g_white2d;
		p->normal = pbr_mdl_upload(src->normal, 1);
		p->orm = src->orm ? pbr_mdl_upload(src->orm, 1) :
				    pbr_mdl_orm_unit();
		p->nrm = src->nrm;
		p->rough = src->rough;
		p->metal = src->metal;
		p->spec = src->spec;
		p->pom = src->pom;
		p->wet = src->wet;
		memcpy(p->em, src->emissive, sizeof(p->em));
		p->day_fade = zm->day_fade;
		p->pbr_flags = PBR_ON | PBR_PROP | PBR_HAS_ALBEDO |
			       (zm->wet ? PBR_WET_ZONE : 0u);
		if (p->albedo)
			bindless_tex_fast(p->albedo);
		if (p->normal)
			bindless_tex_fast(p->normal);
		if (p->orm)
			bindless_tex_fast(p->orm);
		g_mesh.total_tris += p->ntris;
		loaded_prims++;
		loaded_tris += p->ntris;
	}
	gfx_pbr_prop_data_free(&pd);
	fprintf(stderr,
		"[recomp] gfx: zone GLB loaded %s (%u prims, %u tris)\n",
		zm->glb_path, loaded_prims, loaded_tris);
}

static void pbr_apply_zone_cfg(void)
{
	uint32_t zid = gfx_pbr_pack_get_zone();
	struct GfxPbrZoneCfg zc;

	if (zid && g_pbr.zone_cfg_id == zid)
		return;
	g_pbr.zone_water_has = 0;
	g_pbr.zone_water_y = 0.0f;
	g_pbr.zone_cfg_id = zid;
	pbr_zone_meshes_clear();
	if (!zid || !gfx_pbr_pack_active())
		return;
	if (!gfx_pbr_pack_load_zone(zid, &zc))
		return;
	if (zc.has_water_y) {
		g_pbr.zone_water_y = zc.water_y;
		g_pbr.zone_water_has = 1;
	}
	if (!g_mesh.on) {
		uint32_t nh = zc.nhides < GFX_PBR_MAX_HIDES ? zc.nhides :
							      GFX_PBR_MAX_HIDES;
		uint32_t nl = zc.nlights < GFX_PBR_MAX_ZONE_LIGHTS ?
				      zc.nlights :
				      GFX_PBR_MAX_ZONE_LIGHTS;

		snprintf(g_mesh.dir, sizeof(g_mesh.dir), "%s", zc.dir);
		g_mesh.hide_all = zc.hide_all;
		for (uint32_t i = 0; i < nh; ++i) {
			g_mesh.hides[i].hash = zc.hides[i].hash;
			g_mesh.hides[i].mesh_hash = zc.hides[i].mesh_hash;
			g_mesh.hides[i].has_box = zc.hides[i].has_box;
			memcpy(g_mesh.hides[i].mn, zc.hides[i].mn, 12);
			memcpy(g_mesh.hides[i].mx, zc.hides[i].mx, 12);
		}
		g_mesh.nhides = nh;
		if (zc.nhide_meshes) {
			g_mesh.hide_meshes = (uint64_t *)malloc(
				(size_t)zc.nhide_meshes * sizeof(uint64_t));
			if (g_mesh.hide_meshes) {
				memcpy(g_mesh.hide_meshes, zc.hide_meshes,
				       (size_t)zc.nhide_meshes *
					       sizeof(uint64_t));
				g_mesh.nhide_meshes = zc.nhide_meshes;
			}
		}
		memcpy(g_mesh.lights, zc.lights, nl * sizeof(*zc.lights));
		g_mesh.nlights = nl;
		g_mesh.no_halo = zc.no_halo;
		for (uint32_t i = 0; i < zc.nmeshes; ++i) {
			const struct GfxPbrZoneMesh *zm = &zc.meshes[i];

			if (zm->world_space) {
				if (g_mesh.nzmeshes < GFX_PBR_MAX_ZONE_MESHES)
					g_mesh.zmeshes[g_mesh.nzmeshes++] = *zm;
			} else if (g_mesh.nglbs < GFX_PBR_MAX_ZONE_MESHES) {
				struct pbr_glb_spec gs;

				memset(&gs, 0, sizeof(gs));
				snprintf(gs.glb_path, sizeof(gs.glb_path), "%s",
					 zm->glb_path);
				memcpy(gs.pos, zm->pos, 12);
				gs.height_y = zm->height_y;
				gs.rot_deg = zm->rot_deg;
				gs.sx_mul = zm->sx_mul;
				gs.sz_mul = zm->sz_mul;
				gs.flags = (zm->double_sided ? 1u : 0u) |
					   (zm->alpha_test ? 2u : 0u) |
					   (zm->wet ? 8u : 0u);
				memcpy(gs.em, zm->emissive, 12);
				gs.day_fade = zm->day_fade;
				g_mesh.glbs[g_mesh.nglbs++] = gs;
			}
		}
		if (g_mesh.nzmeshes || g_mesh.nglbs || g_mesh.nhides ||
		    g_mesh.nhide_meshes || g_mesh.hide_all || g_mesh.nlights ||
		    g_mesh.no_halo.count) {
			g_mesh.from_pack = 1;
			g_mesh.on = g_mesh.nzmeshes || g_mesh.nglbs;
			g_mesh.loaded = 0;
		}
	}
	fprintf(stderr,
		"[recomp] gfx: PBR zone %u config (%s, water_y=%s%.2f, meshes=%u, hide_meshes=%u, hides=%u, lights=%u)\n",
		zid, zc.dir, zc.has_water_y ? "" : "auto/",
		zc.has_water_y ? zc.water_y : 0.0f, zc.nmeshes, zc.nhide_meshes,
		zc.nhides, zc.nlights);
	gfx_pbr_zone_cfg_free(&zc);
}

static GfxTex *mesh_find_tex(const char *mat_key, const char *slot)
{
	char path[768];

	if (!gfx_pbr_pack_find_prop_tex(g_mesh.dir, mat_key, slot, path,
					sizeof(path)))
		return NULL;
	return pbr_load_tex_file(path);
}

struct glb_tex_ent {
	char path[640];
	int img_idx, occ_idx, mode;
	GfxTex *tex;
};

static struct glb_tex_ent g_glb_tex[128];

static const uint8_t *glb_img_bytes(const cgltf_image *img, size_t *out_sz)
{
	if (!img || !img->buffer_view || !img->buffer_view->buffer ||
	    !img->buffer_view->buffer->data)
		return NULL;
	*out_sz = (size_t)img->buffer_view->size;
	return (const uint8_t *)img->buffer_view->buffer->data +
	       img->buffer_view->offset;
}

static GfxTex *glb_get_tex(const char *path, const cgltf_data *data,
			   const cgltf_image *img, const cgltf_image *occ_img,
			   int mode)
{
	struct GfxPbrImage dec;
	GfxTex *t;

	if (!img)
		return NULL;
	int ii = (int)(img - data->images);
	int oi = occ_img ? (int)(occ_img - data->images) : -1;

	for (uint32_t i = 0; i < g_nglb_tex; ++i)
		if (g_glb_tex[i].img_idx == ii && g_glb_tex[i].occ_idx == oi &&
		    g_glb_tex[i].mode == mode &&
		    !strcmp(g_glb_tex[i].path, path))
			return g_glb_tex[i].tex;
	size_t sz = 0;
	const uint8_t *raw = glb_img_bytes(img, &sz);

	if (!raw || !sz)
		return NULL;
	if (!gfx_pbr_load_image_mem(raw, sz, &dec))
		return NULL;
	if (mode == 2 && occ_img != img) {
		size_t np = (size_t)dec.w * (size_t)dec.h;
		int copied = 0;

		if (occ_img) {
			size_t osz = 0;
			const uint8_t *oraw = glb_img_bytes(occ_img, &osz);
			struct GfxPbrImage odec;

			if (oraw && osz &&
			    gfx_pbr_load_image_mem(oraw, osz, &odec)) {
				if (odec.w == dec.w && odec.h == dec.h) {
					for (size_t k = 0; k < np; ++k)
						dec.data[k * 4] =
							odec.data[k * 4];
					copied = 1;
				}
				gfx_pbr_image_free(&odec);
			}
		}
		if (!copied) {
			for (size_t k = 0; k < np; ++k)
				dec.data[k * 4] = 255u;
		}
	}
	t = pbr_upload_rgba(dec.data, dec.w, dec.h);
	pbr_zone_own_texture(t);
	gfx_pbr_image_free(&dec);
	if (t)
		bindless_tex_fast(t);
	if (g_nglb_tex < 128) {
		struct glb_tex_ent *e = &g_glb_tex[g_nglb_tex++];

		snprintf(e->path, sizeof(e->path), "%s", path);
		e->img_idx = ii;
		e->occ_idx = oi;
		e->mode = mode;
		e->tex = t;
	}
	return t;
}

static void glb_xform_m4(const float *m, const float *p, float *o)
{
	o[0] = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
	o[1] = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
	o[2] = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
}

static void glb_xform_n3(const float *m, const float *n, float *o)
{
	o[0] = m[0] * n[0] + m[4] * n[1] + m[8] * n[2];
	o[1] = m[1] * n[0] + m[5] * n[1] + m[9] * n[2];
	o[2] = m[2] * n[0] + m[6] * n[1] + m[10] * n[2];
}

static uint32_t glb_pack_bgra(float r, float g, float b, float a)
{
	uint32_t ri = (uint32_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f + 0.5f);
	uint32_t gi = (uint32_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f + 0.5f);
	uint32_t bi = (uint32_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f + 0.5f);
	uint32_t ai = (uint32_t)(fminf(fmaxf(a, 0.0f), 1.0f) * 255.0f + 0.5f);

	return (ai << 24) | (ri << 16) | (gi << 8) | bi;
}

static cgltf_size glb_read_idx(const cgltf_accessor *ia, cgltf_size vi)
{
	return ia ? cgltf_accessor_read_index(ia, vi) : vi;
}

static void glb_read_normal(const cgltf_accessor *na, cgltf_size idx,
			    const float *wm, float sx, float sy, float sz,
			    float cr, float sr, float out[3])
{
	float vn[3] = { 0, 1, 0 }, wn[3];

	cgltf_accessor_read_float(na, idx, vn, 3);
	glb_xform_n3(wm, vn, wn);
	float nx = wn[0] / sx;
	float ny = wn[1] / sy;
	float nz = wn[2] / sz;
	float rx = nx * cr + nz * sr;
	float rz = -nx * sr + nz * cr;
	float ry = -ny;
	float rl = sqrtf(rx * rx + ry * ry + rz * rz);

	if (rl > 1e-6f) {
		rx /= rl;
		ry /= rl;
		rz /= rl;
	} else {
		rx = 0;
		ry = -1;
		rz = 0;
	}
	out[0] = rx;
	out[1] = ry;
	out[2] = rz;
}

static uint32_t glb_read_vcol(const cgltf_accessor *ca, cgltf_size idx,
			      const float bcf[4])
{
	float vc[4] = { bcf[0], bcf[1], bcf[2], bcf[3] };

	if (ca) {
		float cv[4] = { 1, 1, 1, 1 };

		cgltf_accessor_read_float(ca, idx, cv, 4);
		for (int c = 0; c < 4; ++c)
			vc[c] *= cv[c];
	}
	return glb_pack_bgra(vc[0], vc[1], vc[2], vc[3]);
}

static void glb_load_one(const struct pbr_glb_spec *gs)
{
	cgltf_options opts;
	cgltf_data *data = NULL;

	memset(&opts, 0, sizeof(opts));
	if (cgltf_parse_file(&opts, gs->glb_path, &data) !=
	    cgltf_result_success) {
		fprintf(stderr, "[recomp] gfx: GLB parse failed %s\n",
			gs->glb_path);
		return;
	}
	if (cgltf_load_buffers(&opts, data, gs->glb_path) !=
	    cgltf_result_success) {
		fprintf(stderr, "[recomp] gfx: GLB buffer load failed %s\n",
			gs->glb_path);
		cgltf_free(data);
		return;
	}
	float mn[3] = { 1e30f, 1e30f, 1e30f };
	float mx[3] = { -1e30f, -1e30f, -1e30f };
	int use_nodes = data->nodes_count > 0;
	cgltf_size count = use_nodes ? data->nodes_count : data->meshes_count;
	float ident[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };

	for (cgltf_size ni = 0; ni < count; ++ni) {
		const cgltf_mesh *mesh = use_nodes ? data->nodes[ni].mesh :
						     &data->meshes[ni];
		if (!mesh)
			continue;
		float wm[16];

		if (use_nodes)
			cgltf_node_transform_world(&data->nodes[ni], wm);
		else
			memcpy(wm, ident, sizeof(wm));
		for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
			const cgltf_primitive *pr = &mesh->primitives[pi];

			if (pr->type != cgltf_primitive_type_triangles)
				continue;
			const cgltf_accessor *pa = NULL;

			for (cgltf_size ai = 0; ai < pr->attributes_count; ++ai)
				if (pr->attributes[ai].type ==
				    cgltf_attribute_type_position)
					pa = pr->attributes[ai].data;
			if (!pa)
				continue;
			for (cgltf_size vi = 0; vi < pa->count; ++vi) {
				float vp[3] = { 0, 0, 0 }, wp[3];

				cgltf_accessor_read_float(pa, vi, vp, 3);
				glb_xform_m4(wm, vp, wp);
				for (int c = 0; c < 3; ++c) {
					if (wp[c] < mn[c])
						mn[c] = wp[c];
					if (wp[c] > mx[c])
						mx[c] = wp[c];
				}
			}
		}
	}
	float raw_x = mx[0] - mn[0], raw_y = mx[1] - mn[1],
	      raw_z = mx[2] - mn[2];
	if (raw_y < 1e-4f) {
		cgltf_free(data);
		return;
	}
	float u = gs->height_y > 0.0f ? (gs->height_y / raw_y) : 1.0f;
	float sx = u * gs->sx_mul, sy = u, sz = u * gs->sz_mul;
	float mid_x = 0.5f * (mn[0] + mx[0]);
	float mid_z = 0.5f * (mn[2] + mx[2]);
	float base_y = mn[1];
	float rad = gs->rot_deg * 0.0174532925f;
	float cr = cosf(rad), sr = sinf(rad);
	uint32_t loaded_prims = 0, loaded_tris = 0;

	for (cgltf_size ni = 0; ni < count; ++ni) {
		const cgltf_mesh *mesh = use_nodes ? data->nodes[ni].mesh :
						     &data->meshes[ni];
		if (!mesh)
			continue;
		float wm[16];

		if (use_nodes)
			cgltf_node_transform_world(&data->nodes[ni], wm);
		else
			memcpy(wm, ident, sizeof(wm));
		for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi) {
			const cgltf_primitive *pr = &mesh->primitives[pi];

			if (pr->type != cgltf_primitive_type_triangles)
				continue;
			const cgltf_accessor *pa = NULL, *na = NULL, *ta = NULL,
					     *ca = NULL;
			for (cgltf_size ai = 0; ai < pr->attributes_count;
			     ++ai) {
				const cgltf_attribute *at = &pr->attributes[ai];

				if (at->type == cgltf_attribute_type_position)
					pa = at->data;
				else if (at->type ==
					 cgltf_attribute_type_normal)
					na = at->data;
				else if (at->index == 0 &&
					 at->type ==
						 cgltf_attribute_type_texcoord)
					ta = at->data;
				else if (at->index == 0 &&
					 at->type == cgltf_attribute_type_color)
					ca = at->data;
			}
			if (!pa)
				continue;
			cgltf_size nidx = pr->indices ? pr->indices->count :
							pa->count;
			uint32_t ntris = (uint32_t)(nidx / 3);

			if (!ntris || ntris > 1000000u)
				continue;
			uint32_t nverts = ntris * 3u;
			uint32_t bytes = nverts * 36u;
			uint8_t *vbuf = (uint8_t *)malloc(bytes);

			if (!vbuf)
				continue;
			const cgltf_material *mat = pr->material;
			float bcf[4] = { 1, 1, 1, 1 };

			if (mat && mat->has_pbr_metallic_roughness) {
				const float *f = mat->pbr_metallic_roughness
							 .base_color_factor;

				for (int c = 0; c < 3; ++c)
					bcf[c] = powf(fmaxf(f[c], 0.0f),
						      1.0f / 2.2f);
				bcf[3] = f[3];
			}
			for (uint32_t ti = 0; ti < ntris; ++ti) {
				cgltf_size idx[3];
				float tp[3][3], tn[3][3], tuv[3][2];
				uint32_t tcol[3];

				for (int k = 0; k < 3; ++k) {
					cgltf_size vi = (cgltf_size)ti * 3 + k;
					float vp[3] = { 0, 0, 0 }, wp[3];

					idx[k] = glb_read_idx(pr->indices, vi);
					cgltf_accessor_read_float(pa, idx[k],
								  vp, 3);
					glb_xform_m4(wm, vp, wp);
					float lx = (wp[0] - mid_x) * sx;
					float ly = (wp[1] - base_y) * sy;
					float lz = (wp[2] - mid_z) * sz;

					tp[k][0] =
						gs->pos[0] + lx * cr + lz * sr;
					tp[k][1] = gs->pos[1] - ly;
					tp[k][2] =
						gs->pos[2] - lx * sr + lz * cr;
					if (na)
						glb_read_normal(na, idx[k], wm,
								sx, sy, sz, cr,
								sr, tn[k]);
					if (ta) {
						float uv[2] = { 0, 0 };

						cgltf_accessor_read_float(
							ta, idx[k], uv, 2);
						tuv[k][0] = uv[0];
						tuv[k][1] = uv[1];
					} else {
						tuv[k][0] = 0.0f;
						tuv[k][1] = 0.0f;
					}
					tcol[k] =
						glb_read_vcol(ca, idx[k], bcf);
				}
				if (!na) {
					float e1[3] = { tp[2][0] - tp[0][0],
							tp[2][1] - tp[0][1],
							tp[2][2] - tp[0][2] };
					float e2[3] = { tp[1][0] - tp[0][0],
							tp[1][1] - tp[0][1],
							tp[1][2] - tp[0][2] };
					float fn[3] = {
						e1[1] * e2[2] - e1[2] * e2[1],
						e1[2] * e2[0] - e1[0] * e2[2],
						e1[0] * e2[1] - e1[1] * e2[0]
					};
					float fl = sqrtf(fn[0] * fn[0] +
							 fn[1] * fn[1] +
							 fn[2] * fn[2]);
					if (fl > 1e-6f) {
						fn[0] /= fl;
						fn[1] /= fl;
						fn[2] /= fl;
					} else {
						fn[0] = 0;
						fn[1] = -1;
						fn[2] = 0;
					}
					for (int k = 0; k < 3; ++k)
						memcpy(tn[k], fn, sizeof(fn));
				}
				static const int ord[3] = { 0, 2, 1 };

				for (int k = 0; k < 3; ++k) {
					int s = ord[k];
					uint8_t *dst =
						vbuf +
						(size_t)(ti * 3u + k) * 36u;
					memcpy(dst, tp[s], 12);
					memcpy(dst + 12, tn[s], 12);
					memcpy(dst + 24, &tcol[s], 4);
					memcpy(dst + 28, tuv[s], 8);
				}
			}
			GfxBuf *vb = gfx_buf_create(bytes);

			if (!vb) {
				free(vbuf);
				continue;
			}
			gfx_buf_upload(vb, vbuf, bytes);
			free(vbuf);
			struct pbr_prop *p = pbr_mesh_alloc_prop();

			if (!p) {
				gfx_buf_destroy(vb);
				continue;
			}
			snprintf(p->mesh_path, sizeof(p->mesh_path), "%s",
				 gs->glb_path);
			p->vb = vb;
			p->nverts = nverts;
			p->ntris = ntris;
			p->flags = gs->flags;
			p->day_fade = gs->day_fade;
			p->nrm = 1.0f;
			p->rough = 0.72f;
			p->metal = 0.0f;
			p->spec = 1.0f;
			p->pom = 0.0f;
			p->wet = (p->flags & 8u) ? 1.0f : 0.0f;
			p->em[0] = gs->em[0];
			p->em[1] = gs->em[1];
			p->em[2] = gs->em[2];
			if (mat) {
				if (mat->double_sided)
					p->flags |= 1u;
				if (mat->alpha_mode == cgltf_alpha_mode_mask)
					p->flags |= 2u;
				if (mat->has_pbr_metallic_roughness) {
					const cgltf_pbr_metallic_roughness *mr =
						&mat->pbr_metallic_roughness;
					p->rough = mr->roughness_factor;
					p->metal = mr->metallic_factor;
					if (mr->base_color_texture.texture)
						p->albedo = glb_get_tex(
							gs->glb_path, data,
							mr->base_color_texture
								.texture->image,
							NULL, 0);
					const cgltf_texture *ot =
						mat->occlusion_texture.texture;
					const cgltf_texture *mt =
						mr->metallic_roughness_texture
							.texture;
					const cgltf_image *oi = ot ? ot->image :
								     NULL;

					if (mt)
						p->orm = glb_get_tex(
							gs->glb_path, data,
							mt->image, oi, 2);
				}
				if (mat->normal_texture.texture) {
					float ns = mat->normal_texture.scale;

					p->normal = glb_get_tex(
						gs->glb_path, data,
						mat->normal_texture.texture
							->image,
						NULL, 1);
					p->nrm = ns > 0.0f ? ns : 1.0f;
				}
				for (int c = 0; c < 3; ++c)
					p->em[c] +=
						mat->emissive_factor[c] * 2.0f;
			}
			if (!p->orm)
				p->orm = g_white2d;
			p->pbr_flags = PBR_ON | PBR_PROP |
				       (p->albedo ? PBR_HAS_ALBEDO : 0u) |
				       ((p->flags & 8u) ? PBR_WET_ZONE : 0u);
			if (p->albedo)
				bindless_tex_fast(p->albedo);
			if (p->normal)
				bindless_tex_fast(p->normal);
			if (p->orm)
				bindless_tex_fast(p->orm);
			g_mesh.total_tris += ntris;
			loaded_prims++;
			loaded_tris += ntris;
		}
	}
	fprintf(stderr,
		"[recomp] gfx: GLB %s -> %u prims, %u tris (raw %.2fx%.2fx%.2f -> %.2fm)\n",
		gs->glb_path, loaded_prims, loaded_tris, raw_x, raw_y, raw_z,
		gs->height_y);
	cgltf_free(data);
}

static void mesh_ensure_loaded(void)
{
	if (!g_mesh.on || g_mesh.loaded || !g_dev)
		return;
	g_mesh.loaded = 1;
	g_mesh.total_tris = 0;
	uint32_t orig_props = g_mesh.nprops;

	for (uint32_t i = 0; i < orig_props; ++i) {
		struct pbr_prop *p = &g_mesh.props[i];
		FILE *f = fopen(p->mesh_path, "rb");

		if (!f) {
			fprintf(stderr, "[recomp] gfx: MESH missing %s\n",
				p->mesh_path);
			continue;
		}
		uint32_t hdr[2] = { 0, 0 };

		if (fread(hdr, sizeof(uint32_t), 2, f) != 2 ||
		    hdr[0] != FOURCC('X', 'I', 'M', 'H') || hdr[1] < 3 ||
		    hdr[1] > 4000000u) {
			fclose(f);
			continue;
		}
		uint32_t nverts = hdr[1];
		uint32_t bytes = nverts * 36u;
		void *buf = malloc(bytes);

		if (!buf || fread(buf, 1, bytes, f) != bytes) {
			free(buf);
			fclose(f);
			continue;
		}
		fclose(f);
		p->vb = gfx_buf_create(bytes);
		if (!p->vb) {
			free(buf);
			continue;
		}
		gfx_buf_upload(p->vb, buf, bytes);
		free(buf);
		p->nverts = nverts;
		p->ntris = nverts / 3u;
		g_mesh.total_tris += p->ntris;
		p->nrm = 1.0f;
		p->rough = 1.0f;
		p->metal = 1.0f;
		p->spec = 1.0f;
		p->pom = 0.0f;
		p->wet = (p->flags & 8u) ? 1.0f : 0.0f;
		p->pbr_flags = PBR_ON | PBR_PROP |
			       ((p->flags & 8u) ? PBR_WET_ZONE : 0u);
		p->albedo = mesh_find_tex(p->mat_key, "albedo");
		p->normal = mesh_find_tex(p->mat_key, "normal");
		p->orm = mesh_find_tex(p->mat_key, "orm");
		if (p->albedo) {
			p->pbr_flags |= PBR_HAS_ALBEDO;
			bindless_tex_fast(p->albedo);
		}
		if (p->normal)
			bindless_tex_fast(p->normal);
		if (p->orm)
			bindless_tex_fast(p->orm);
		char mp[768];

		snprintf(mp, sizeof(mp), "%s/%s.mat", g_mesh.dir, p->mat_key);
		if (access(mp, R_OK) != 0 && g_pbr.dir[0])
			snprintf(mp, sizeof(mp), "%s/%s.mat", g_pbr.dir,
				 p->mat_key);
		if (access(mp, R_OK) == 0) {
			struct GfxPbrMatParams mp_p = {
				p->nrm, p->rough, p->metal, p->spec,	 p->pom,
				p->wet, 0.0f,	  0.0f,	    p->pbr_flags
			};

			gfx_pbr_parse_mat_file(mp, &mp_p);
			p->nrm = mp_p.nrm;
			p->rough = mp_p.rough;
			p->metal = mp_p.metal;
			p->spec = mp_p.spec;
			p->pom = mp_p.pom;
			p->wet = mp_p.wet;
			p->pbr_flags = mp_p.flags;
		}
		p->pbr_flags |= PBR_ON | PBR_PROP;
		p->pbr_flags &= ~(uint32_t)PBR_KEEP_ALPHA;
	}
	for (uint32_t gi = 0; gi < g_mesh.nglbs; ++gi)
		glb_load_one(&g_mesh.glbs[gi]);
	for (uint32_t zi = 0; zi < g_mesh.nzmeshes; ++zi)
		pbr_zone_load_one(&g_mesh.zmeshes[zi]);
	fprintf(stderr,
		"[recomp] gfx: MESH loaded %u props (%u zone glbs, %u legacy glbs, %u total tris)\n",
		g_mesh.nprops, g_mesh.nzmeshes, g_mesh.nglbs,
		g_mesh.total_tris);
}

static void pbr_xform_pt(const float *m, const float *p, float *o)
{
	o[0] = p[0] * m[0] + p[1] * m[4] + p[2] * m[8] + m[12];
	o[1] = p[0] * m[1] + p[1] * m[5] + p[2] * m[9] + m[13];
	o[2] = p[0] * m[2] + p[1] * m[6] + p[2] * m[10] + m[14];
}

static int pbr_item_hidden(const GfxWorldItem *it, const float *world_mat)
{
	uint64_t th, mh;
	float wc[3];
	int have_wc = 0;

	if (!it)
		return 0;
	if (g_mesh.hide_all)
		return 1;
	mh = it->mesh_hash;
	if (mh && g_mesh.nhide_meshes) {
		for (uint32_t i = 0; i < g_mesh.nhide_meshes; ++i) {
			if (g_mesh.hide_meshes[i] == mh)
				return 1;
		}
	}
	if (!g_mesh.nhides)
		return 0;
	th = it->tex ? it->tex->pbr_hash : 0ull;
	for (uint32_t i = 0; i < g_mesh.nhides; ++i) {
		const struct pbr_hide *hd = &g_mesh.hides[i];

		if (hd->mesh_hash && hd->mesh_hash != mh)
			continue;
		if (hd->hash && hd->hash != th)
			continue;
		if (!hd->has_box)
			return 1;
		if (!have_wc) {
			pbr_xform_pt(world_mat, it->center, wc);
			have_wc = 1;
		}
		if (wc[0] >= hd->mn[0] && wc[0] <= hd->mx[0] &&
		    wc[1] >= hd->mn[1] && wc[1] <= hd->mx[1] &&
		    wc[2] >= hd->mn[2] && wc[2] <= hd->mx[2])
			return 1;
	}
	return 0;
}

static void pbr_dump_world_geom(const GfxWorldFrame *f)
{
	if (!g_pbr.dumping || g_serial < 60 || !f || !f->nitem || !f->ninst)
		return;
	if (g_pbr.geom_frame != g_serial) {
		if (g_pbr.geom_frame && g_serial - g_pbr.geom_frame < 90)
			return;
		g_pbr.geom_frame = g_serial;
		g_pbr.geom_done = 0;
		g_pbr.water_dumped = 0;
		g_pbr.char_dumped = 0;
	}
	char path[640];

	snprintf(path, sizeof(path), "%s/scene_geom.tsv", g_pbr.dump);
	int first = !g_pbr.geom_done;

	g_pbr.geom_done = 1;
	FILE *fp = fopen(path, first ? "wb" : "ab");

	if (!fp)
		return;
	if (first) {
		float iv[16];

		if (gfx_mat_inverse(iv, f->view))
			fprintf(fp,
				"CAM\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n",
				iv[12], iv[13], iv[14], iv[8], iv[9], iv[10],
				f->inst[0].sun_dir[0], f->inst[0].sun_dir[1],
				f->inst[0].sun_dir[2]);
	}
	for (uint32_t i = 0; i < f->nitem; ++i) {
		const GfxWorldItem *it = &f->item[i];

		if (!it->vb || !it->vb->pbr_cpu || !it->count ||
		    it->inst >= f->ninst)
			continue;
		uint32_t nv = it->prim == GFX_TRIANGLESTRIP ? it->count + 2u :
							      it->count * 3u;
		uint32_t maxv = it->vb->pbr_cpu_size / 36u;

		if (it->first >= maxv || !nv)
			continue;
		if (it->first + nv > maxv)
			nv = maxv - it->first;
		float mn[3] = { 1e30f, 1e30f, 1e30f };
		float mx[3] = { -1e30f, -1e30f, -1e30f };
		const float *m = f->inst[it->inst].world;

		for (uint32_t k = 0; k < nv; ++k) {
			const float *vp =
				(const float *)(it->vb->pbr_cpu +
						(size_t)(it->first + k) * 36u);
			float wp[3];

			pbr_xform_pt(m, vp, wp);
			for (int c = 0; c < 3; ++c) {
				if (wp[c] < mn[c])
					mn[c] = wp[c];
				if (wp[c] > mx[c])
					mx[c] = wp[c];
			}
		}
		unsigned long long h =
			it->tex ? (unsigned long long)it->tex->pbr_hash : 0ull;
		fprintf(fp,
			"WORLD\t%016llx\t%u\t%u\t%u\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n",
			h, it->inst, it->count, it->flags, mn[0], mn[1], mn[2],
			mx[0], mx[1], mx[2]);
	}
	fclose(fp);
	{
		char mpath[640];
		FILE *mp;

		snprintf(mpath, sizeof(mpath), "%s/models_dump.tsv",
			 g_pbr.dump);
		mp = fopen(mpath, first ? "wb" : "ab");
		if (mp) {
			for (uint32_t i = 0; i < f->nitem; ++i) {
				const GfxWorldItem *it = &f->item[i];
				unsigned long long mh =
					(unsigned long long)it->mesh_hash;
				unsigned long long th =
					it->tex ? (unsigned long long)
							  it->tex->pbr_hash :
						  0ull;

				fprintf(mp,
					"WORLD\t%016llx\t%016llx\t%u\t%u\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n",
					mh, th, it->inst, it->count,
					it->center[0], it->center[1],
					it->center[2], it->extent[0],
					it->extent[1], it->extent[2]);
			}
			fclose(mp);
		}
	}
}

static const float *pbr_water_iv(void);
static int pbr_water_iv_valid(void);

static void pbr_dump_water_geom(const GfxDraw *d)
{
	if (!g_pbr.dumping || g_serial < 35 || g_pbr.water_dumped >= 12 || !d ||
	    !d->water)
		return;
	const float *iv = pbr_water_iv();
	const uint8_t *src = (const uint8_t *)d->data[0];
	uint32_t cap = d->size[0];
	uint32_t base = (uint32_t)d->u.offset[0];
	uint32_t v0 = 0;

	if (!src && d->buf[0] && d->buf[0]->pbr_cpu) {
		src = d->buf[0]->pbr_cpu;
		cap = d->buf[0]->pbr_cpu_size;
		base = d->buf_off[0] + (uint32_t)d->u.offset[0];
		v0 = d->vertex_start;
	}
	if (!src || !cap)
		return;
	uint32_t st = (uint32_t)d->u.stride[0];

	if (st < 12u || st > 256u)
		return;
	uint32_t nv = d->prim == GFX_TRIANGLESTRIP ? d->count + 2u :
						     d->count * 3u;
	if (!nv)
		return;
	float mn[3] = { 1e30f, 1e30f, 1e30f };
	float mx[3] = { -1e30f, -1e30f, -1e30f };
	int ok = 0;

	for (uint32_t k = 0; k < nv; ++k) {
		uint32_t off = base + (v0 + k) * st;

		if (off + 12u > cap)
			break;
		const float *vp = (const float *)(src + off);
		float ep[3], wp[3];

		pbr_xform_pt(d->u.wv, vp, ep);
		pbr_xform_pt(iv, ep, wp);
		for (int c = 0; c < 3; ++c) {
			if (wp[c] < mn[c])
				mn[c] = wp[c];
			if (wp[c] > mx[c])
				mx[c] = wp[c];
		}
		ok = 1;
	}
	if (!ok)
		return;
	char path[640];

	snprintf(path, sizeof(path), "%s/scene_geom.tsv", g_pbr.dump);
	FILE *fp = fopen(path, "ab");

	if (!fp)
		return;
	fprintf(fp, "WATER\t%u\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n", d->count,
		mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]);
	fclose(fp);
	g_pbr.water_dumped++;
}

static void pbr_track_water_y(const GfxDraw *d)
{
	if (!g_pbr.on || g_pbr.has_water_y || !d || !d->water ||
	    !pbr_water_iv_valid())
		return;
	const float *iv = pbr_water_iv();
	float vp[3];
	uint32_t base = (uint32_t)d->u.offset[0];
	uint32_t st = (uint32_t)d->u.stride[0];

	if (d->data[0] && base + 12u <= d->size[0]) {
		memcpy(vp, (const uint8_t *)d->data[0] + base, 12u);
	} else if (d->buf[0] && d->buf[0]->has_first_pos &&
		   d->vertex_start == 0 && d->buf_off[0] == 0 && base == 0) {
		memcpy(vp, d->buf[0]->first_pos, 12u);
	} else if (d->buf[0] && d->buf[0]->p && st >= 12u && st <= 256u) {
		uint32_t off = d->buf_off[0] + base + d->vertex_start * st;

		if (off + 12u > d->buf[0]->size)
			return;
		memcpy(vp, (const uint8_t *)d->buf[0]->p + off, 12u);
	} else {
		return;
	}
	float ep[3], wp[3];

	pbr_xform_pt(d->u.wv, vp, ep);
	pbr_xform_pt(iv, ep, wp);
	if (!isfinite(wp[1]) || fabsf(wp[1]) > 5000.0f)
		return;
	if (!g_pbr.auto_water_has || wp[1] > g_pbr.auto_water_y + 0.05f) {
		g_pbr.auto_water_y = wp[1];
		g_pbr.auto_water_has = 1;
		fprintf(stderr, "[recomp] gfx: PBR auto water level y=%.2f\n",
			wp[1]);
	}
}

static void pbr_dump_char_geom(const GfxCharFrame *f)
{
	if (!g_pbr.dumping || g_serial < 35 || g_pbr.char_dumped || !f ||
	    !f->nstate)
		return;
	char path[640], mpath[640];

	snprintf(path, sizeof(path), "%s/scene_geom.tsv", g_pbr.dump);
	FILE *fp = fopen(path, "ab");

	if (fp) {
		for (uint32_t s = 0; s < f->nstate; ++s) {
			const float *m = f->state[s].world;

			fprintf(fp, "CHAR\t%u\t%.3f\t%.3f\t%.3f\n", s, m[12],
				m[13], m[14]);
		}
		fclose(fp);
	}
	snprintf(mpath, sizeof(mpath), "%s/models_dump.tsv", g_pbr.dump);
	fp = fopen(mpath, "ab");
	if (fp) {
		for (uint32_t i = 0; i < f->nitem; ++i) {
			const GfxCharItem *it = &f->item[i];
			unsigned long long mh =
				(unsigned long long)it->mesh_hash;
			unsigned long long th =
				it->tex ?
					(unsigned long long)it->tex->pbr_hash :
					0ull;

			fprintf(fp, "CHAR\t%016llx\t%016llx\t%u\t%u\t%u\n", mh,
				th, it->nbones, it->count, it->mirror);
		}
		fclose(fp);
	}
	g_pbr.char_dumped = 1;
}

/* --- Phase 3: Layer 2 skinned character & shared 3D prop model cache --- */

struct pbr_char_gpu_prim {
	GfxBuf *vb;
	GfxBuf *uv;
	GfxBuf *ib;
	uint32_t nidx;
	uint32_t ntris;
	GfxTex *albedo;
	GfxTex *normal;
	GfxTex *orm;
	float nrm;
	float rough;
	float metal;
	float spec;
	float sss;
	float sheen;
	uint32_t pbr_flags;
	int double_sided;
	int alpha_test;
};

struct pbr_char_gpu {
	uint32_t model_id;
	int state; /* 0 unloaded, 1 ready, -1 failed */
	uint32_t max_bone;
	struct pbr_char_gpu_prim *prims;
	uint32_t nprims;
};

struct pbr_prop_gpu_prim {
	GfxBuf *vb;
	uint32_t nverts;
	uint32_t ntris;
	GfxTex *albedo;
	GfxTex *normal;
	GfxTex *orm;
	float nrm;
	float rough;
	float metal;
	float spec;
	float pom;
	float wet;
	float em[3];
	uint32_t pbr_flags;
	int double_sided;
	int alpha_test;
};

struct pbr_prop_gpu {
	uint32_t model_id;
	int state; /* 0 unloaded, 1 ready, -1 failed */
	float mn[3];
	float mx[3];
	struct pbr_prop_gpu_prim *prims;
	uint32_t nprims;
};

static struct {
	struct pbr_char_gpu *chars;
	struct pbr_prop_gpu *props;
	uint32_t cap;
	GfxTex *orm_unit;
} g_mdl;

static GfxTex *pbr_mdl_solid_tex(const float col_lin[4])
{
	uint8_t px[4];

	for (int c = 0; c < 3; ++c) {
		float v = powf(fmaxf(col_lin[c], 0.0f), 1.0f / 2.2f);

		if (v > 1.0f)
			v = 1.0f;
		px[c] = (uint8_t)(v * 255.0f + 0.5f);
	}
	px[3] = (uint8_t)(fminf(fmaxf(col_lin[3], 0.0f), 1.0f) * 255.0f + 0.5f);
	return pbr_upload_rgba(px, 1u, 1u);
}

static GfxTex *pbr_mdl_orm_unit(void)
{
	if (!g_mdl.orm_unit) {
		static const uint8_t px[4] = { 255u, 255u, 255u, 255u };

		g_mdl.orm_unit = pbr_upload_rgba(px, 1u, 1u);
	}
	return g_mdl.orm_unit;
}

static int pbr_mdl_ensure_cap(uint32_t need)
{
	struct pbr_char_gpu *nc;
	struct pbr_prop_gpu *np;

	if (need <= g_mdl.cap)
		return 1;
	nc = (struct pbr_char_gpu *)realloc(g_mdl.chars,
					    (size_t)need * sizeof(*nc));
	if (!nc)
		return 0;
	memset(nc + g_mdl.cap, 0, (size_t)(need - g_mdl.cap) * sizeof(*nc));
	g_mdl.chars = nc;
	np = (struct pbr_prop_gpu *)realloc(g_mdl.props,
					    (size_t)need * sizeof(*np));
	if (!np)
		return 0;
	memset(np + g_mdl.cap, 0, (size_t)(need - g_mdl.cap) * sizeof(*np));
	g_mdl.props = np;
	g_mdl.cap = need;
	return 1;
}

static struct pbr_char_gpu *pbr_char_gpu_get(const GfxCharItem *it, int load)
{
	const struct GfxPbrModelSpec *sp;
	struct pbr_char_gpu *cg;
	struct GfxPbrCharData cd;
	uint32_t cnt = gfx_pbr_pack_model_count();

	if (!g_pbr.on || !cnt || !it)
		return NULL;
	sp = gfx_pbr_pack_find_char_model(it->mesh_hash,
					  it->tex ? it->tex->pbr_hash : 0ull);
	if (!sp || !sp->id || sp->id > cnt)
		return NULL;
	if (!pbr_mdl_ensure_cap(cnt))
		return NULL;
	cg = &g_mdl.chars[sp->id - 1u];
	if (cg->state == 1)
		return cg;
	if (cg->state < 0 || !load)
		return NULL;
	if (!gfx_pbr_load_char_glb(sp, &cd)) {
		cg->state = -1;
		fprintf(stderr, "[recomp] gfx: char GLB load failed %s\n",
			sp->glb_path);
		return NULL;
	}
	cg->prims = (struct pbr_char_gpu_prim *)calloc(cd.nprims,
						       sizeof(*cg->prims));
	if (!cg->prims) {
		gfx_pbr_char_data_free(&cd);
		cg->state = -1;
		return NULL;
	}
	cg->model_id = sp->id;
	cg->max_bone = cd.max_bone;
	for (uint32_t i = 0; i < cd.nprims; ++i) {
		const struct GfxPbrCharPrim *src = &cd.prims[i];
		struct pbr_char_gpu_prim *dst = &cg->prims[cg->nprims];

		dst->vb = gfx_buf_create(src->nverts *
					 (uint32_t)sizeof(GfxCharVertex));
		dst->uv = gfx_buf_create(src->nverts * 8u);
		dst->ib = gfx_buf_create(src->nidx * 4u);
		if (!dst->vb || !dst->uv || !dst->ib) {
			if (dst->vb)
				gfx_buf_destroy(dst->vb);
			if (dst->uv)
				gfx_buf_destroy(dst->uv);
			if (dst->ib)
				gfx_buf_destroy(dst->ib);
			continue;
		}
		gfx_buf_upload(dst->vb, src->verts,
			       src->nverts * (uint32_t)sizeof(GfxCharVertex));
		gfx_buf_upload(dst->uv, src->uvs, src->nverts * 8u);
		gfx_buf_upload(dst->ib, src->indices, src->nidx * 4u);
		dst->nidx = src->nidx;
		dst->ntris = src->nidx / 3u;
		dst->albedo = src->albedo ? pbr_mdl_upload(src->albedo, 0) :
					    pbr_mdl_solid_tex(src->base_color);
		if (!dst->albedo)
			dst->albedo = g_white2d;
		dst->normal = pbr_mdl_upload(src->normal, 0);
		dst->orm = src->orm ? pbr_mdl_upload(src->orm, 0) :
				      pbr_mdl_orm_unit();
		dst->nrm = src->nrm;
		dst->rough = src->rough;
		dst->metal = src->metal;
		dst->spec = src->spec;
		dst->sss = src->subsurface;
		dst->sheen = src->sheen;
		dst->double_sided = src->double_sided;
		dst->alpha_test = src->alpha_test;
		dst->pbr_flags = PBR_ON | PBR_HAS_ALBEDO;
		cg->nprims++;
	}
	gfx_pbr_char_data_free(&cd);
	if (!cg->nprims) {
		free(cg->prims);
		cg->prims = NULL;
		cg->state = -1;
		return NULL;
	}
	cg->state = 1;
	fprintf(stderr,
		"[recomp] gfx: char GLB loaded '%s' (%u prims, max_bone=%u)\n",
		sp->name, cg->nprims, cg->max_bone);
	return cg;
}

static struct pbr_prop_gpu *pbr_prop_gpu_get(const GfxWorldItem *it, int load,
					     const struct GfxPbrModelSpec **out)
{
	const struct GfxPbrModelSpec *sp;
	struct pbr_prop_gpu *pg;
	struct GfxPbrPropData pd;
	uint32_t cnt = gfx_pbr_pack_model_count();

	if (out)
		*out = NULL;
	if (!g_pbr.on || !cnt || !it)
		return NULL;
	sp = gfx_pbr_pack_find_prop_model(it->mesh_hash,
					  it->tex ? it->tex->pbr_hash : 0ull);
	if (!sp || !sp->id || sp->id > cnt)
		return NULL;
	if (out)
		*out = sp;
	if (!pbr_mdl_ensure_cap(cnt))
		return NULL;
	pg = &g_mdl.props[sp->id - 1u];
	if (pg->state == 1)
		return pg;
	if (pg->state < 0 || !load)
		return NULL;
	if (!gfx_pbr_load_prop_glb(sp, &pd)) {
		pg->state = -1;
		fprintf(stderr, "[recomp] gfx: prop GLB load failed %s\n",
			sp->glb_path);
		return NULL;
	}
	pg->prims = (struct pbr_prop_gpu_prim *)calloc(pd.nprims,
						       sizeof(*pg->prims));
	if (!pg->prims) {
		gfx_pbr_prop_data_free(&pd);
		pg->state = -1;
		return NULL;
	}
	pg->model_id = sp->id;
	memcpy(pg->mn, pd.mn, sizeof(pg->mn));
	memcpy(pg->mx, pd.mx, sizeof(pg->mx));
	for (uint32_t i = 0; i < pd.nprims; ++i) {
		const struct GfxPbrPropPrim *src = &pd.prims[i];
		struct pbr_prop_gpu_prim *dst = &pg->prims[pg->nprims];

		dst->vb = gfx_buf_create(src->nverts * 36u);
		if (!dst->vb)
			continue;
		gfx_buf_upload(dst->vb, src->verts, src->nverts * 36u);
		dst->nverts = src->nverts;
		dst->ntris = src->ntris;
		dst->albedo = src->albedo ? pbr_mdl_upload(src->albedo, 0) :
					    g_white2d;
		dst->normal = pbr_mdl_upload(src->normal, 0);
		dst->orm = src->orm ? pbr_mdl_upload(src->orm, 0) :
				      pbr_mdl_orm_unit();
		dst->nrm = src->nrm;
		dst->rough = src->rough;
		dst->metal = src->metal;
		dst->spec = src->spec;
		dst->pom = src->pom;
		dst->wet = src->wet;
		memcpy(dst->em, src->emissive, sizeof(dst->em));
		dst->double_sided = src->double_sided;
		dst->alpha_test = src->alpha_test;
		dst->pbr_flags = PBR_ON | PBR_HAS_ALBEDO | PBR_PROP;
		pg->nprims++;
	}
	gfx_pbr_prop_data_free(&pd);
	if (!pg->nprims) {
		free(pg->prims);
		pg->prims = NULL;
		pg->state = -1;
		return NULL;
	}
	pg->state = 1;
	fprintf(stderr, "[recomp] gfx: prop GLB loaded '%s' (%u prims)\n",
		sp->name, pg->nprims);
	return pg;
}

static void pbr_char_gpu_sample(struct pbr_char_gpu *cg)
{
	if (!cg || cg->state != 1)
		return;
	for (uint32_t i = 0; i < cg->nprims; ++i) {
		struct pbr_char_gpu_prim *pr = &cg->prims[i];

		if (pr->albedo)
			tex_sample_fast(pr->albedo);
		if (pr->normal)
			tex_sample_fast(pr->normal);
		if (pr->orm)
			tex_sample_fast(pr->orm);
	}
}

static void pbr_prop_gpu_sample(struct pbr_prop_gpu *pg)
{
	if (!pg || pg->state != 1)
		return;
	for (uint32_t i = 0; i < pg->nprims; ++i) {
		struct pbr_prop_gpu_prim *pr = &pg->prims[i];

		if (pr->albedo)
			tex_sample_fast(pr->albedo);
		if (pr->normal)
			tex_sample_fast(pr->normal);
		if (pr->orm)
			tex_sample_fast(pr->orm);
	}
}

struct pbr_prop_inst_draw {
	struct pbr_prop_gpu *pg;
	const struct GfxPbrModelSpec *sp;
	uint32_t src_inst;
	uint32_t dst_inst;
	float mn[3];
	float mx[3];
	float local[16];
};

struct pbr_char_ov_draw {
	struct pbr_char_gpu *cg;
	const GfxCharItem *orig;
	uint32_t palette;
	uint32_t state;
};

struct pbr_prop_ov_list {
	struct pbr_prop_inst_draw *items;
	uint32_t count;
	uint32_t cap;
	uint8_t *replaced;
	uint32_t rep_cap;
};

static struct pbr_prop_ov_list g_wov;
static struct pbr_prop_ov_list g_sov;

static void pbr_prop_ov_collect(struct pbr_prop_ov_list *ov,
				const GfxWorldItem *items, uint32_t nitem,
				uint32_t ninst, int load_and_sample)
{
	ov->count = 0;
	if (!g_pbr.on || !gfx_pbr_pack_model_count() || !items || !nitem)
		return;
	if (nitem > ov->rep_cap) {
		uint32_t nc = nitem < 1024u ? 1024u : nitem * 2u;
		uint8_t *nr = (uint8_t *)realloc(ov->replaced, nc);

		if (!nr)
			return;
		ov->replaced = nr;
		ov->rep_cap = nc;
	}
	memset(ov->replaced, 0, nitem);
	for (uint32_t i = 0; i < nitem; ++i) {
		const GfxWorldItem *it = &items[i];
		const struct GfxPbrModelSpec *sp = NULL;
		struct pbr_prop_gpu *pg;
		int found = -1;

		if (!it->vb || !it->count || it->inst >= ninst)
			continue;
		pg = pbr_prop_gpu_get(it, load_and_sample, &sp);
		if (!pg || !sp)
			continue;
		ov->replaced[i] = 1u;
		if (load_and_sample)
			pbr_prop_gpu_sample(pg);
		for (uint32_t k = 0; k < ov->count; ++k) {
			if (ov->items[k].src_inst == it->inst &&
			    ov->items[k].pg == pg) {
				found = (int)k;
				break;
			}
		}
		if (found >= 0) {
			struct pbr_prop_inst_draw *d = &ov->items[found];

			for (int a = 0; a < 3; ++a) {
				float lo = it->center[a] - it->extent[a];
				float hi = it->center[a] + it->extent[a];

				if (lo < d->mn[a])
					d->mn[a] = lo;
				if (hi > d->mx[a])
					d->mx[a] = hi;
			}
			continue;
		}
		if (ov->count == ov->cap) {
			uint32_t nc = ov->cap ? ov->cap * 2u : 64u;
			struct pbr_prop_inst_draw *ni =
				(struct pbr_prop_inst_draw *)realloc(
					ov->items, (size_t)nc * sizeof(*ni));

			if (!ni)
				continue;
			ov->items = ni;
			ov->cap = nc;
		}
		{
			struct pbr_prop_inst_draw *d = &ov->items[ov->count++];

			d->pg = pg;
			d->sp = sp;
			d->src_inst = it->inst;
			d->dst_inst = 0;
			for (int a = 0; a < 3; ++a) {
				d->mn[a] = it->center[a] - it->extent[a];
				d->mx[a] = it->center[a] + it->extent[a];
			}
		}
	}
	for (uint32_t k = 0; k < ov->count; ++k) {
		struct pbr_prop_inst_draw *d = &ov->items[k];
		float c[3], e[3];

		for (int a = 0; a < 3; ++a) {
			c[a] = 0.5f * (d->mn[a] + d->mx[a]);
			e[a] = 0.5f * (d->mx[a] - d->mn[a]);
		}
		gfx_pbr_prop_local_matrix(d->sp, d->pg->mn, d->pg->mx, c, e,
					  d->local);
	}
}

static int pbr_char_ov_seen(const struct pbr_char_ov_draw *list, uint32_t count,
			    uint32_t pal, uint32_t state, uint32_t model_id)
{
	for (uint32_t i = 0; i < count; ++i) {
		if (list[i].palette == pal && list[i].state == state &&
		    list[i].cg->model_id == model_id)
			return 1;
	}
	return 0;
}

static uint32_t pbr_pack_u8(float v, float scale)
{
	float x = fminf(fmaxf(v / scale, 0.0f), 1.0f);

	return (uint32_t)(x * 255.0f + 0.5f);
}
