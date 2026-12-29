/* Static foliage buffers shared by the scene and the sun maps. */
#include "gfx_canopy.h"

/* Store the bend stream first so the floats stay aligned. */
#define CANOPY_STRIDE (sizeof(simd_float4) + sizeof(struct canopy_vertex))

/*
 * A few sheets cover most of the forest. Read each shared texture once
 * to avoid emitting a branch for every hole between leaves.
 */
static const uint8_t *canopy_mask(GfxTex *t)
{
	uint32_t w = t->w, h = t->h;
	uint32_t pitch = t->block ? ((w + 3) / 4) * t->block : w * 4;
	uint8_t *src, *pixels, *mask;

	if (t->coverage)
		return t->coverage;
	if (t->upload > atomic_load(&g_completed) || !t->tex || w > 4096 ||
	    h > 4096 || (!t->block && t->texel != 4) ||
	    t->tex.storageMode != MTLStorageModeShared)
		return NULL;
	src = malloc((size_t)pitch * (t->block ? (h + 3) / 4 : h));
	if (!src)
		return NULL;
	[t->tex getBytes:src
		bytesPerRow:pitch
		 fromRegion:MTLRegionMake2D(0, 0, w, h)
		mipmapLevel:0];
	pixels = src;
	if (t->block) {
		pixels = malloc((size_t)w * h * 4);
		if (pixels)
			decode_dxt(t->fmt, src, pitch, w, h, pixels);
		free(src);
		if (!pixels)
			return NULL;
	}
	mask = malloc((size_t)w * h);
	if (mask)
		for (uint32_t i = 0; i < w * h; i++)
			mask[i] = pixels[i * 4 + 3];
	free(pixels);
	t->coverage = mask;
	return mask;
}

/*
 * Size both buffers before allocating. Oversized meshes use the game's
 * vertices. Mixed sheets keep their non-plant triangles intact.
 */
static void canopy_surface(struct canopy_mesh *mesh,
			   const struct canopy_vertex *src, uint32_t count,
			   int strip, const struct GfxPbrMatParams *m)
{
	uint32_t nv = 0, ni = 0, steps = (m->flags & PBR_FROND) ? 8 : 4;
	uint32_t stems = 0, other = 0;
	const float *box = m->canopy;

	if (count > 8192)
		return;
	for (uint32_t i = 0; i < count; i++) {
		const struct canopy_vertex *v = src + (strip ? i : i * 3);

		if (!(canopy_area(v) > 0))
			continue;
		if (canopy_inside(v, box))
			stems++;
		else
			other++;
	}
	if (!stems)
		return;
	if (count < 10 && (m->flags & PBR_MOSS))
		steps = 20;
	while (steps > 1) {
		nv = stems * (steps + 1) * (steps + 2) / 2 + other * 3;
		ni = stems * steps * steps * 3 + other * 3;
		if (nv <= 32768)
			break;
		steps /= 2;
	}
	if (steps == 1)
		return;
	id<MTLBuffer> vb = [g_dev
		newBufferWithLength:nv * CANOPY_STRIDE
			    options:MTLResourceStorageModeShared];
	id<MTLBuffer> ib = [g_dev
		newBufferWithLength:ni * sizeof(uint16_t)
			    options:MTLResourceStorageModeShared];

	if (!vb || !ib) {
		[vb release];
		[ib release];
		return;
	}
	simd_float4 *offset = vb.contents;
	struct canopy_vertex *vertices = (void *)(offset + nv);
	uint16_t *indices = ib.contents;

	nv = 0;
	for (uint32_t i = 0; i < count; i++) {
		const struct canopy_vertex *v = src + (strip ? i : i * 3);
		uint32_t n;

		if (!(canopy_area(v) > 0))
			continue;
		n = canopy_inside(v, box) ? steps : 1;
		canopy_subdivide(vertices + nv, indices, nv, v, n,
				 strip && (i & 1));
		for (uint32_t j = 0; j < (n + 1) * (n + 2) / 2; j++, nv++) {
			offset[nv] =
				n == 1 ? (simd_float4){ 0 } :
					 canopy_offset(vertices + nv, box,
						       m->flags & PBR_MOSS,
						       m->flags & PBR_FROND);
		}
		indices += n * n * 3;
	}
	mesh->vb = vb;
	mesh->ib = ib;
}

static void canopy_shoots(struct canopy_mesh *mesh,
			  const struct canopy_vertex *src,
			  const GfxWorldItem *it,
			  const struct GfxPbrMatParams *m, const uint8_t *mask)
{
	uint32_t count = it->count, n;
	simd_float4 *motion = malloc(CANOPY_ROOTS * CANOPY_STRIDE);
	struct canopy_grid grid = { 0 };
	struct canopy_vertex *roots;

	if (!motion)
		return;
	roots = (void *)(motion + CANOPY_ROOTS);
	if (mesh->vb) {
		grid.offset = mesh->vb.contents;
		grid.index = mesh->ib.contents;
		grid.roots = motion;
		count = mesh->ib.length / (3 * sizeof(uint16_t));
		src = (const void *)(grid.offset +
				     mesh->vb.length / CANOPY_STRIDE);
	}
	n = canopy_roots(roots, src, count, it->prim == GFX_TRIANGLESTRIP,
			 m->canopy, m->flags & PBR_MOSS, mask, it->tex->w,
			 it->tex->h, mesh->vb ? &grid : NULL);
	if (n) {
		if (!mesh->vb)
			memset(motion, 0, n * sizeof(*motion));
		if (n > CANOPY_GROUP) {
			uint32_t groups = (n + CANOPY_GROUP - 1) / CANOPY_GROUP;

			mesh->bounds = malloc(groups * sizeof(*mesh->bounds));
			if (mesh->bounds)
				canopy_bounds(mesh->bounds, roots, motion, n);
		}
		memmove(motion + n, roots, n * sizeof(*roots));
		mesh->roots = [g_dev
			newBufferWithBytes:motion
				    length:n * CANOPY_STRIDE
				   options:MTLResourceStorageModeShared];
	}
	free(motion);
}

static int canopy_near(const GfxWorldItem *it, const float *world,
		       const float *eye)
{
	float center[3], dist = 0;

	pbr_mdl_xform_pt(world, it->center, center);
	for (int i = 0; i < 3; i++) {
		float d = fabsf(center[i] - eye[i]);

		for (int j = 0; j < 3; j++)
			d -= fabsf(world[j * 4 + i]) * it->extent[j];
		if (d > 0)
			dist += d * d;
	}
	return dist < 18 * 18;
}

static struct canopy_mesh *canopy_prepare(const GfxWorldItem *it,
					  const float *world,
					  const struct GfxPbrMatParams *m,
					  const float *eye)
{
	GfxBuf *vb = it->vb;
	struct canopy_mesh *mesh = &vb->canopy;
	const struct canopy_vertex *src;
	const uint8_t *mask = NULL;
	uint32_t total = vb->size / sizeof(*src);
	int strip = it->prim == GFX_TRIANGLESTRIP;

	if (!m || !(m->flags & (PBR_MOSS | PBR_SPRIG | PBR_FROND)) ||
	    !(it->flags & GFX_WORLD_ATEST) || (it->flags & GFX_WORLD_BLEND) ||
	    !(m->flags & PBR_FOLIAGE) || !(m->flags & PBR_KEEP_ALPHA) ||
	    !it->tex->pbr_hash || !canopy_near(it, world, eye))
		return NULL;
	if (mesh->hash == it->tex->pbr_hash && mesh->first == it->first &&
	    mesh->count == it->count && mesh->prim == it->prim)
		return mesh;
	src = vb->b.contents;
	if (!src || it->first > total || total - it->first < 3)
		return NULL;
	total -= it->first;
	if (it->count > (strip ? total - 2 : total / 3))
		return NULL;
	if (!(m->flags & PBR_FROND)) {
		mask = canopy_mask(it->tex);
		if (!mask)
			return NULL;
	}
	src += it->first;
	canopy_release(mesh);
	canopy_surface(mesh, src, it->count, strip, m);
	if (mask)
		canopy_shoots(mesh, src, it, m, mask);
	mesh->hash = it->tex->pbr_hash;
	mesh->first = it->first;
	mesh->count = it->count;
	mesh->prim = it->prim;
	return mesh;
}

struct world_draw_state {
	uint32_t inst, flags, moss, style;
	float eye[4];
};

static void canopy_state(struct world_draw_state *dc,
			 const struct GfxPbrMatParams *m, const float *eye)
{
	dc->moss = !!(m->flags & PBR_MOSS);
	dc->style = m->flags;
	memcpy(dc->eye, eye, 12);
	dc->eye[3] = g_pbr.time;
}

static void canopy_bind(id<MTLRenderCommandEncoder> e, id<MTLBuffer> b)
{
	NSUInteger n = b.length / CANOPY_STRIDE;

	[e setVertexBuffer:b offset:n * sizeof(simd_float4) atIndex:0];
	[e setVertexBuffer:b offset:0 atIndex:5];
}

static void canopy_sheet(id<MTLRenderCommandEncoder> e,
			 const struct canopy_mesh *mesh)
{
	canopy_bind(e, mesh->vb);
	[e drawIndexedPrimitives:MTLPrimitiveTypeTriangle
		       indexCount:mesh->ib.length / sizeof(uint16_t)
			indexType:MTLIndexTypeUInt16
		      indexBuffer:mesh->ib
		indexBufferOffset:0];
}

/* Each nine-vertex strip repeats its endpoints to join the next leaf. */
static uint32_t canopy_draw(id<MTLRenderCommandEncoder> e,
			    const GfxWorldItem *it,
			    const struct world_draw_state *dc,
			    const struct canopy_mesh *mesh, const float *world,
			    const float *vp)
{
	uint32_t n = mesh->roots.length / CANOPY_STRIDE;
	uint32_t first = 0, drawn = 0;
	simd_float4x4 w, clip;
	simd_float3 eye;

	memcpy(&w, world, sizeof(w));
	memcpy(&clip, vp, sizeof(clip));
	memcpy(&eye, dc->eye, 12);
	/* Join consecutive visible groups in a single draw. */
	for (uint32_t i = 0; i < n + CANOPY_GROUP; i += CANOPY_GROUP) {
		uint32_t end = i < n ? i : n;

		if (i < n && (!mesh->bounds ||
			      canopy_visible(mesh->bounds + i / CANOPY_GROUP, w,
					     clip, eye)))
			continue;
		if (first < end) {
			if (!drawn) {
				canopy_bind(e, mesh->roots);
				[e setFragmentTexture:it->tex->view atIndex:0];
			}
			[e drawPrimitives:MTLPrimitiveTypeTriangleStrip
				  vertexStart:0
				  vertexCount:dc->moss ? 7 : 54
				instanceCount:end - first
				 baseInstance:first];
			drawn++;
		}
		first = i + CANOPY_GROUP;
	}
	return drawn;
}
