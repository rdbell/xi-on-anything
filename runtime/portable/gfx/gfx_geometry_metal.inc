/*
 * Local triangle lists from tools/pbr/geometry.py. The original item
 * supplies its material, instance and lighting in every world pass.
 */
struct geo_key {
	uint64_t mesh, texture;
};

struct geo_mesh {
	struct geo_key key;
	GfxBuf *vb;
	uint32_t count;
	float center[3], extent[3];
};

static struct geo_mesh geo_meshes[256];
static uint32_t geo_count;
#ifdef XI_STUDIO
/* DAT previews expand the client's strips into lists before upload. */
static int geo_preview_lists;
#endif

static void geo_clear(void)
{
	while (geo_count)
		gfx_buf_destroy(geo_meshes[--geo_count].vb);
}

static int geo_compare(const void *a, const void *b)
{
	const struct geo_key *x = a, *y = b;

	if (x->mesh != y->mesh)
		return x->mesh < y->mesh ? -1 : 1;
	return (x->texture > y->texture) - (x->texture < y->texture);
}

struct geo_vertex {
	float pos[3], normal[3];
	uint32_t color;
	float uv[2];
};

static int geo_bounds(struct geo_mesh *m, const struct geo_vertex *v)
{
	float lo[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
	float hi[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };

	for (uint32_t i = 0; i < m->count * 3; i++, v++) {
		float norm = 0;

		for (int k = 0; k < 3; k++) {
			float p = v->pos[k];

			if (!(fabsf(p) <= 10000))
				return 0;
			lo[k] = fminf(lo[k], p);
			hi[k] = fmaxf(hi[k], p);
			norm += v->normal[k] * v->normal[k];
		}
		if (!(norm >= .01f && norm <= 4 && fabsf(v->uv[0]) <= 8192 &&
		      fabsf(v->uv[1]) <= 8192))
			return 0;
	}
	for (int k = 0; k < 3; k++) {
		m->center[k] = (lo[k] + hi[k]) * .5f;
		m->extent[k] = (hi[k] - lo[k]) * .5f;
	}
	return 1;
}

static int geo_read(FILE *fp, uint32_t zone)
{
	struct {
		char magic[8];
		uint32_t zone, count;
	} header;
	uint32_t left = 500000;

	if (fread(&header, sizeof(header), 1, fp) != 1 ||
	    memcmp(header.magic, "XIGEO001", 8) || header.zone != zone ||
	    !header.count || header.count > 256)
		return 0;
	for (; geo_count < header.count; geo_count++) {
		struct geo_mesh *m = &geo_meshes[geo_count];
		struct geo_vertex *v;
		uint32_t size;

		if (fread(&m->key, sizeof(m->key), 1, fp) != 1 ||
		    !m->key.mesh || !m->key.texture ||
		    (geo_count && geo_compare(&m[-1].key, &m->key) >= 0) ||
		    fread(&m->count, sizeof(m->count), 1, fp) != 1 ||
		    !m->count || m->count > 65536 || m->count > left)
			return 0;
		left -= m->count;
		size = m->count * 3 * sizeof(*v);
		v = malloc(size);
		if (!v || fread(v, size, 1, fp) != 1 || !geo_bounds(m, v)) {
			free(v);
			return 0;
		}
		m->vb = pbr_buffer(v, size);
		free(v);
		if (!m->vb)
			return 0;
	}
	return fgetc(fp) == EOF && !ferror(fp);
}

static void geo_load(uint32_t zone)
{
	const char *dir = getenv("FFXI_PBR_GEOMETRY");
	char path[1024];
	FILE *fp;
	int n;

	if (!dir || !*dir || !zone)
		return;
	n = snprintf(path, sizeof(path), "%s/%u.xigeo", dir, zone);
	if (n < 0 || (size_t)n >= sizeof(path))
		return;
	fp = fopen(path, "rb");
	if (!fp)
		return;
	if (!geo_read(fp, zone)) {
		geo_clear();
		fprintf(stderr, "[recomp] gfx: invalid geometry in %s\n", path);
	} else {
		fprintf(stderr,
			"[recomp] gfx: Metal zone %u, %u geometry meshes\n",
			zone, geo_count);
	}
	fclose(fp);
}

static uint32_t geo_replace(GfxWorldItem *it)
{
	struct geo_key key;
	const struct geo_mesh *m;
	int source = it->prim == GFX_TRIANGLESTRIP;

#ifdef XI_STUDIO
	source |= geo_preview_lists && it->prim == GFX_TRIANGLELIST;
#endif
	if (!geo_count || !it->mesh_hash || !it->tex || !source ||
	    (it->flags & (GFX_WORLD_BLEND | GFX_WORLD_TWOSIDED)))
		return 0;
	key = (struct geo_key){ it->mesh_hash, it->tex->pbr_hash };
	m = bsearch(&key, geo_meshes, geo_count, sizeof(*m), geo_compare);
	if (!m)
		return 0;
	it->vb = m->vb;
	it->first = 0;
	it->count = m->count;
	it->prim = GFX_TRIANGLELIST;
	memcpy(it->center, m->center, sizeof(it->center));
	memcpy(it->extent, m->extent, sizeof(it->extent));
	return m->count;
}

/* Match the Windurst decks cut by tools/pbr/geometry_deck.py. */
static int geo_deck(const GfxWorldItem *it)
{
	static const uint64_t decks[] = {
		0x9427da4ee9911747ull, 0x98444c49775b4188ull,
		0xf0b5b87e66d2fd22ull, 0x210d8d2706baad49ull,
		0x5e74927b8e89a68cull, 0xb5f751f05b812933ull,
	};

	if (!geo_count || g_pbr.zone != 241 || it->prim != GFX_TRIANGLELIST ||
	    it->tex->pbr_hash != 0xf2def95152e93517ull ||
	    (it->flags & (GFX_WORLD_ATEST | GFX_WORLD_BLEND)))
		return 0;
	for (size_t i = 0; i < sizeof(decks) / sizeof(*decks); i++)
		if (it->mesh_hash == decks[i])
			return 1;
	return 0;
}
