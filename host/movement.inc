/*
 * Two movement queries for fixed-step headless runs. Both use the game's
 * single-precision arithmetic. Keep the order of additions, even where
 * two coordinates of the same point use different orders.
 */
#include "addons/xi.h"

extern GuestFn rt_wrap_ground_sweep, rt_wrap_attachment_offset;
extern const GuestFn rt_orig_ground_sweep, rt_orig_attachment_offset;

struct ground_vec {
	float x, y, z;
};

struct ground_query {
	uint32_t world, matrix, face;
	struct ground_vec from, to, point, normal;
	float low, high, best;
};

/* Check the offset before adding it to a 32-bit guest address. */
static int movement_span(uint32_t base, uint64_t offset, uint32_t size)
{
	return base && offset <= UINT32_MAX - base &&
	       xi_mapped(base + offset, size);
}

static struct ground_vec ground_read(uint32_t p)
{
	return (struct ground_vec){ rdf32(p), rdf32(p + 4), rdf32(p + 8) };
}

static void ground_write(uint32_t p, struct ground_vec v)
{
	wrf32(p, v.x);
	wrf32(p + 4, v.y);
	wrf32(p + 8, v.z);
}

static struct ground_vec ground_sub(struct ground_vec a, struct ground_vec b)
{
	return (struct ground_vec){ a.x - b.x, a.y - b.y, a.z - b.z };
}

static float ground_dot(struct ground_vec a, struct ground_vec b)
{
	return a.z * b.z + a.y * b.y + a.x * b.x;
}

static float ground_axis(uint32_t m, struct ground_vec p)
{
	return rdf32(m + 32) * p.z + rdf32(m + 16) * p.y + rdf32(m) * p.x +
	       rdf32(m + 48);
}

static struct ground_vec ground_point(uint32_t m, struct ground_vec p)
{
	return (struct ground_vec){ ground_axis(m, p), ground_axis(m + 4, p),
				    ground_axis(m + 8, p) };
}

static float ground_end_axis(uint32_t m, struct ground_vec p)
{
	return rdf32(m) * p.x + rdf32(m + 32) * p.z + rdf32(m + 16) * p.y +
	       rdf32(m + 48);
}

/* The game tests each component of the cross product separately. */
static int ground_outside(struct ground_vec a, struct ground_vec b,
			  struct ground_vec p, struct ground_vec n)
{
	struct ground_vec d = ground_sub(b, a), q = ground_sub(p, a);

	return (d.y * q.z - d.z * q.y) * n.x < -0.0001f ||
	       (d.z * q.x - d.x * q.z) * n.y < -0.0001f ||
	       (d.x * q.y - d.y * q.x) * n.z < -0.0001f;
}

static void ground_hit(struct ground_query *q, uint32_t m, uint32_t face,
		       struct ground_vec p, struct ground_vec n)
{
	struct ground_vec point = ground_point(m, p);
	struct ground_vec delta = ground_sub(q->from, point);
	float distance = ground_dot(delta, delta);

	if (q->best <= distance)
		return;
	q->best = distance;
	q->matrix = m;
	q->face = face;
	q->point = point;
	q->normal = n;
}

/* Leave all guest outputs untouched until the whole sweep succeeds. */
static void ground_commit(const struct ground_query *q, uint32_t dest)
{
	uint32_t m = q->matrix, face = q->face, w = q->world;
	uint32_t material, flags = 0;
	struct ground_vec n = q->normal;

	ground_write(dest, q->point);
	ground_write(w + 0x1a114, n);
	/* The normal uses a packed 3x3 matrix. */
	for (unsigned int i = 0; i < 12; i += 4) {
		uint32_t a = m + 0x80 + i;

		wrf32(w + 0x3413c + i, rdf32(a + 24) * n.z +
					       rdf32(a + 12) * n.y +
					       rdf32(a) * n.x);
	}
	for (unsigned int i = 0; i < 4; i++)
		flags |= (rd16(face + i * 2) >> 15) << i;
	material = rd32(m + 0xa4);
	wr32(w + 0x34148, flags);
	wr32(w + 0x3414c, (int32_t)(material << 6) >> 12);
	wr32(w + 0x34150, (material >> 2) & 1);
	wr32(w + 0x34154, ((material >> 26) & 3) << 3 | ((material >> 3) & 7));
	wr32(w + 0x34158, rd32(m + 0xb0));
	wr32(w + 0x3415c, rd32(m + 0xac));
	wr32(w + 0x1807c, rd32(m + 0xa8));
}

static int ground_vertex(uint32_t base, uint32_t index, struct ground_vec *v)
{
	if (!movement_span(base, 12 * index, 12))
		return 0;
	*v = ground_read(base + 12 * index);
	return 1;
}

static int ground_mesh(struct ground_query *q, uint32_t m, uint32_t mesh)
{
	struct ground_vec start, end, d, unit;
	uint32_t verts, normals, face;
	float inv;
	int count;

	if (!xi_mapped(m, 0xc0) || !xi_mapped(mesh, 14))
		return 0;
	if (rdf32(m + 0xb4) > q->high || rdf32(m + 0xb8) < q->low ||
	    rd32(q->world + 4) == rd32(m + 0xbc))
		return 1;

	start = ground_point(m + 0x40, q->from);
	end.x = ground_axis(m + 0x40, q->to);
	end.y = ground_end_axis(m + 0x44, q->to);
	end.z = ground_end_axis(m + 0x48, q->to);
	d = ground_sub(end, start);
	if (d.x == 0 && d.y == 0 && d.z == 0)
		return 1;
	inv = 1.0f / sqrtf(ground_dot(d, d));
	unit = (struct ground_vec){ d.x * inv, d.y * inv, d.z * inv };

	verts = rd32(mesh);
	normals = rd32(mesh + 4);
	face = rd32(mesh + 8);
	count = (int16_t)rd16(mesh + 12);
	if (count <= 0 || !verts || !normals || !xi_mapped(face, 8 * count))
		return 0;
	for (int i = 0; i < count; i++, face += 8) {
		uint32_t index = rd16(face + 6) & 0x7fff;
		struct ground_vec a, b, c, p, v, n;
		float den, t;

		if (!ground_vertex(normals, index, &v))
			return 0;
		n = (struct ground_vec){ -v.x, -v.y, -v.z };
		if (ground_dot(n, unit) <= 0)
			continue;
		den = ground_dot(n, d);
		if (den == 0)
			continue;
		if (!ground_vertex(verts, rd16(face) & 0x7fff, &a))
			return 0;
		t = (ground_dot(n, start) - ground_dot(n, a)) * (-1.0f / den);
		if (t < 0 || t >= 1)
			continue;
		p = (struct ground_vec){ start.x + d.x * t, start.y + d.y * t,
					 start.z + d.z * t };
		if (!ground_vertex(verts, rd16(face + 2) & 0x3fff, &b))
			return 0;
		if (ground_outside(a, b, p, n))
			continue;
		if (!ground_vertex(verts, rd16(face + 4) & 0x3fff, &c))
			return 0;
		if (!ground_outside(b, c, p, n) && !ground_outside(c, a, p, n))
			ground_hit(q, m, face, p, n);
	}
	return 1;
}

static int ground_cell(struct ground_query *q, uint32_t cell)
{
	uint32_t flags, bytes, entry, end;

	if (!xi_mapped(cell, 4))
		return 0;
	flags = rd32(cell);
	bytes = 8 * (flags & 0x7ff);
	entry = cell + 4;
	end = entry + bytes;
	/* The last word links to another list. Let the game follow it. */
	if (!xi_mapped(entry, bytes + 4) || rd32(end))
		return 0;
	if (flags & 0x2000)
		return 1;
	for (; entry != end; entry += 8)
		if (!ground_mesh(q, rd32(entry), rd32(entry + 4)))
			return 0;
	return 1;
}

/* Coordinates just below zero truncate to cell zero. */
static int ground_index(float coord)
{
	float cell = coord * 0.25f;

	return cell > -1 && cell < 0x1p31f ? (int)cell : -1;
}

/* A negative result hands the original query back to the game. */
static int ground_grid(uint32_t w, uint32_t from, uint32_t to, uint32_t dest)
{
	struct ground_query q = { .world = w, .best = 1e6f };
	uint32_t grid;
	int width, height, x, z, span, first_x, first_z, last_x;

	if (!xi_mapped(w, 0x64) || !movement_span(w, 0x1807c, 4) ||
	    !movement_span(w, 0x1a114, 12) || !movement_span(w, 0x3413a, 38) ||
	    !xi_mapped(from, 12) || !xi_mapped(to, 12) || !xi_mapped(dest, 12))
		return -1;
	grid = rd32(w + 0x60);
	width = (int32_t)rd32(w + 0x48);
	height = (int32_t)rd32(w + 0x4c);
	if (!grid || width <= 0 || height <= 0 ||
	    (uint64_t)width * height > (UINT32_MAX - grid) / 4)
		return -1;
	q.from = ground_read(from);
	q.to = ground_read(to);
	q.low = fminf(q.from.y, q.to.y);
	q.high = fmaxf(q.from.y, q.to.y);
	x = ground_index(rdf32(w + 0x40) + q.from.x);
	z = ground_index(rdf32(w + 0x44) + q.from.z);
	if (x < 0 || z < 0 || x >= width || z >= height)
		goto miss;

	span = rd8(w + 0x3413a) ? 2 : 1;
	first_x = x < span ? 0 : x - span;
	first_z = z < span ? 0 : z - span;
	last_x = x + span < width ? x + span : width - 1;
	for (int r = first_z; r < height && r <= z + span; r++) {
		uint32_t row = grid + 4u * r * width;

		if (!xi_mapped(row + 4u * first_x, 4 * (last_x - first_x + 1)))
			return -1;
		for (int c = first_x; c <= last_x; c++)
			if (!ground_cell(&q, rd32(row + 4u * c)))
				return -1;
	}
	if (q.matrix) {
		ground_commit(&q, dest);
		return 1;
	}
miss:
	wr32(w + 0x1807c, 0);
	return 0;
}

static void ground_sweep(Guest *g)
{
	uint32_t from = rt_arg(g, 0), to = rt_arg(g, 1), dest = rt_arg(g, 2);
	int hit;

	if (!frame_sim.active || gfx_profiling || (g->fcw & 0x300) ||
	    dest == from || dest == to)
		goto guest;
	hit = ground_grid(g->ecx, from, to, dest);
	if (hit < 0)
		goto guest;
	rt_return(g, hit, 12);
	return;

guest:
	rt_orig_ground_sweep(g);
}

/*
 * The skeleton handle points into a pool. Free slots point back into
 * the pool. A live resource inherits its load state from its root.
 */
static uint32_t attachment_record(uint32_t model, uint32_t id)
{
	uint32_t pool = rd32(FFXI_SCENE_RES_MGR + RD);
	uint32_t slot = rd32(model + 12);
	uint32_t body, obj;

	if (!pool || pool > UINT32_MAX - 0x40004 || slot < pool + 8 ||
	    slot > pool + 0x40004 || !xi_mapped(slot, 4))
		return 0;
	body = rd32(slot);
	if (!body || (body >= pool + 8 && body <= pool + 0x40004))
		return 0;
	obj = body;
	for (int depth = 0; depth < 20; depth++) {
		uint32_t link, next;

		if (!xi_mapped(obj, 0x38))
			return 0;
		link = rd32(obj + 40);
		if (!xi_mapped(link, 4))
			return 0;
		next = rd32(link);
		if (!next)
			return 0;
		if (next == obj) {
			/* Each bone takes 30 bytes, each attachment 26. */
			uint32_t bones = rd16(body + 0x32);
			uint32_t offset = 0x38 + 30 * bones + 26 * id;

			if (rd32(obj + 28) || !movement_span(body, offset, 26))
				return 0;
			return body + offset;
		}
		obj = next;
	}
	return 0;
}

static int attachment_methods(uint32_t vt)
{
	return xi_mapped(vt, 0x370) &&
	       rd32(vt + 0x34c) == FFXI_ACTOR_FORM_1_4 + RD &&
	       rd32(vt + 0x358) == FFXI_ACTOR_FORM_54 + RD &&
	       rd32(vt + 0x36c) == FFXI_ACTOR_FORM_3D_51 + RD &&
	       rd32(vt + 0x110) == FFXI_ACTOR_SCALE + RD;
}

/* Only the translation row contributes to the transformed origin. */
static void attachment_point(float *p, uint32_t matrix, uint32_t record)
{
	float x = rdf32(record + 14), y = rdf32(record + 18);
	float z = rdf32(record + 22);

	for (int i = 0; i < 4; i++, matrix += 4)
		p[i] = x * rdf32(matrix) + rdf32(matrix + 48) +
		       z * rdf32(matrix + 32) + y * rdf32(matrix + 16);
}

static void attachment_offset(Guest *g)
{
	uint32_t actor = g->ecx, id = rt_arg(g, 0), dest = rt_arg(g, 1);
	uint32_t parent, type, form, model;
	int lower_root, lower_half, has_pose;
	float p[4], scale, adjust = 0;

	/* Attachment 2 uses a separate transform. */
	if (!frame_sim.active || gfx_profiling || (g->fcw & 0x300) || id == 2 ||
	    id >= 128 || !xi_mapped(actor, 0x760) || !xi_mapped(dest, 16) ||
	    !attachment_methods(rd32(actor)))
		goto guest;
	parent = rd32(actor + 0x70);
	if (parent && !xi_mapped(parent, 0x208))
		goto guest;
	type = parent ? rd32(parent + 0x170) : 0;
	form = rd32(actor + 0xa4);
	lower_root = ((form < 1 || form > 4) && type == 5) ||
		     (form != 0x54 && type == 0x55);
	lower_half = (form < 0x3d || form > 0x51) && type >= 0x3f &&
		     type <= 0x53;
	model = rd32(actor + 0x6b8);
	if (model && !xi_mapped(model, 24))
		goto guest;
	has_pose = (rd8(actor + 0x6a4) & 0x10) && model;
	if (has_pose || lower_root || lower_half) {
		uint32_t record = model ? attachment_record(model, id) : 0;
		uint32_t matrix;
		int index;

		if (!record)
			goto guest;
		index = (int16_t)rd16(record);
		if (!index)
			adjust = lower_root ? -1.3f : lower_half ? -0.5f : 0;
		if (has_pose) {
			matrix = rd32(model + 20);
			if (index < 0 ||
			    !movement_span(matrix, 64u * index, 64))
				goto guest;
			attachment_point(p, matrix + 64u * index, record);
		}
	}
	if (!has_pose)
		memcpy(p, GUEST_PTR(actor + 0x678), sizeof(p));
	scale = parent ? rdf32(parent + 0x204) : -1;
	if (scale < 0)
		scale = rdf32(actor + 0x75c);
	if (scale < 0)
		scale = rdf32(actor + 0x754);
	for (int i = 0; i < 3; i++)
		p[i] -= rdf32(actor + 0x678 + 4 * i);
	p[1] += scale * adjust;
	memcpy(GUEST_PTR(dest), p, sizeof(p));
	/* The guest reuses the output argument as a temporary. */
	wrf32(g->esp + 8, adjust);
	rt_return(g, has_pose, 8);
	return;

guest:
	rt_orig_attachment_offset(g);
}
