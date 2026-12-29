"""Round Windurst's earth banks and raise ledges from their painted beds.

The banks are tiles of one sheet that meet grass, ground and each other.
Work on the whole zone at once, so both sides of a joint get the same
points. An edge shared with any other surface keeps its source vertices.
Points only move sideways, so every height stays as authored.
"""

import collections
import dataclasses

import numpy as np

from pbr import geometry_relief

TEXTURE = 0xfab416a06ac154ea
PADDING = .6

_BLENDED = 0x8000
_STEP = .8
_LEVELS = 10
_BULGE = .3
_LEDGE = .15
_CREASE = .2
# Hold the first row beside a fixed edge, then ease into the ledges.
_HOLD = .3
_EASE = 1.2


@dataclasses.dataclass
class _Bank:
    """One source mesh, with its corners welded into nodes."""
    key: tuple
    rows: np.ndarray
    nodes: np.ndarray
    ids: np.ndarray
    worlds: list
    groups: list = dataclasses.field(default_factory=list)
    free: np.ndarray = None


def _weld(points, tolerance=.01):
    """Number points in space. Cell borders must not split a pair."""
    points, inverse = np.unique(points, axis=0, return_inverse=True)
    cells = collections.defaultdict(list)
    ids = np.empty(len(points), dtype=int)
    centers = []
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)
    for i, point in enumerate(points):
        cell = np.floor(point / tolerance).astype(int)
        near = [j for o in offsets for j in cells.get(tuple(cell + o), ())
                if np.linalg.norm(centers[j] - point) < tolerance]
        if near:
            ids[i] = near[0]
        else:
            ids[i] = len(centers)
            cells[tuple(cell)].append(len(centers))
            centers.append(point)
    return ids[inverse.reshape(-1)]


def _level(world):
    """Check for a rigid placement that keeps up pointing up."""
    turn = world[:3, :3]
    return (np.allclose(turn @ turn.T, np.eye(3), atol=1e-4) and
            abs(turn[1, 1] - 1) < 1e-4)


def _collect(objects, models, textures, triangles, texture):
    """Split the zone into banks and the surfaces that must not move."""
    banks = {}
    others = []
    placed = collections.defaultdict(list)
    for item in objects:
        world = np.array(item['world'], dtype=float).reshape(4, 4)
        placed[item['name']].append(world)
    for name, worlds in placed.items():
        for sub in models.get(name, {'subs': ()})['subs']:
            sheet = textures.get(sub['tex_key'])
            if not sheet or not sub['tris']:
                continue
            rows = triangles(sub)
            if not rows.size:
                continue
            blended = bool(sub['flags'] & _BLENDED)
            if (sheet[0] == texture and not sub['flags'] and sub['mesh_hash']
                    and not name.startswith('_')
                    and all(_level(w) for w in worlds)):
                key = sub['mesh_hash'], texture
                if key in banks:
                    banks[key].worlds.extend(worlds)
                    continue
                nodes, ids = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                                       return_inverse=True)
                banks[key] = _Bank(key, rows, nodes, ids.reshape(-1, 3),
                                   list(worlds))
                continue
            others.extend((rows, world, blended) for world in worlds)
    return list(banks.values()), others


def _neighbours(banks, others):
    """Weld every bank tile with the surfaces that touch it."""
    near = [b.nodes @ w[:3, :3] + w[3, :3] for b in banks for w in b.worlds]
    cells = np.unique(np.floor(np.concatenate(near)).astype(int), axis=0)
    spread = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 1, 3)
    known = {tuple(c) for c in (cells + spread).reshape(-1, 3)}
    fixed = []
    for rows, world, blended in others:
        points = rows[..., :3] @ world[:3, :3] + world[3, :3]
        use = [any(tuple(c) in known for c in tri)
               for tri in np.floor(points).astype(int)]
        if any(use):
            normals = _turn(rows[use][..., 3:6], np.linalg.inv(world).T)
            fixed.append((points[use], normals, blended))
    counts = [len(p) for p in near] + [p[0].size // 3 for p in fixed]
    ids = _weld(np.concatenate(near + [p[0].reshape(-1, 3) for p in fixed]))
    parts = np.split(ids, np.cumsum(counts)[:-1])
    tiles = iter(parts)
    for bank in banks:
        bank.groups = [next(tiles) for _ in bank.worlds]
    return [(next(tiles).reshape(-1, 3), normals, blended)
            for _, normals, blended in fixed], ids.max() + 1


def _turn(vectors, matrix):
    """Rotate directions and restore unit length."""
    result = vectors @ matrix[:3, :3]
    size = np.linalg.norm(result, axis=-1, keepdims=True)
    return result / np.maximum(size, 1e-12)


def _pairs(ids):
    return np.sort(np.stack((ids, np.roll(ids, -1, 1)), -1), -1)


def _edges(banks, fixed):
    """Find the edges that both sides can refine, and their steps."""
    covered = {tuple(t) for ids, _, blended in fixed if blended
               for t in np.sort(ids, 1)}
    faces = collections.defaultdict(list)
    blocked = set()
    for ids, _, blended in fixed:
        if not blended:
            blocked.update(map(tuple, _pairs(ids).reshape(-1, 2)))
    for bank in banks:
        bank.free = np.ones(len(bank.ids), dtype=bool)
        for groups in bank.groups:
            bank.free &= [tuple(t) not in covered
                          for t in np.sort(groups[bank.ids], 1)]
    for bank in banks:
        a, b, c = np.moveaxis(bank.nodes[bank.ids], 1, 0)
        cross = np.cross(a - b, c - a)
        for world, groups in zip(bank.worlds, bank.groups):
            pairs = _pairs(groups[bank.ids])
            blocked.update(map(tuple, pairs[~bank.free].reshape(-1, 2)))
            for normal, face in zip(_turn(cross, world)[bank.free],
                                    pairs[bank.free]):
                for name in map(tuple, face):
                    faces[name].append(normal)
    # A tunnel roof meets its wall at a real corner. Leave that straight.
    blocked.update(e for e, n in faces.items()
                   if len(n) != 2 or n[0] @ n[1] < _CREASE)

    # Every copy of a tile must agree, so a fixed edge spreads to all.
    levels = {}
    while True:
        size = len(blocked)
        levels.clear()
        for bank in banks:
            pairs = _pairs(bank.ids)
            delta = np.diff(bank.nodes[pairs], axis=2)[..., 0, :]
            steps = np.ceil(np.linalg.norm(delta, axis=2) / _STEP - .02)
            steps = np.clip(steps, 2, _LEVELS).astype(int)
            copies = [_pairs(g[bank.ids]) for g in bank.groups]
            for i, j in np.ndindex(bank.ids.shape):
                names = [tuple(c[i, j]) for c in copies]
                if any(n in blocked for n in names):
                    blocked.update(names)
                for n in names:
                    levels[n] = max(levels.get(n, 0), steps[i, j])
        if len(blocked) == size:
            break
    return {n: 1 if n in blocked else v for n, v in levels.items()}


def _gather(banks, values, groups, count, turn):
    """Average a value at each joint in world space."""
    total = np.zeros((count,) + values[0].shape[1:])
    number = np.zeros(count)
    for bank, value, ids in zip(banks, values, groups):
        for world, group in zip(bank.worlds, ids):
            np.add.at(total, group, value @ world[:3, :3] if turn else value)
            np.add.at(number, group, 1)
    return (total.T / np.maximum(number, 1)).T, number > 0


def _share(banks, values, groups, count, turn=False):
    """Agree on one value wherever tiles meet.

    A tile placed more than once must look the same in every copy, so its
    neighbours follow it.
    """
    def spread(mean, bank, ids):
        return np.mean([mean[g] @ w[:3, :3].T if turn else mean[g]
                        for w, g in zip(bank.worlds, ids)], axis=0)

    values = list(values)
    copied = [i for i, b in enumerate(banks) if len(b.worlds) > 1]
    lead = np.zeros((count,) + values[0].shape[1:])
    known = np.zeros(count, dtype=bool)
    if copied:
        tiles = [banks[i] for i in copied]
        names = [groups[i] for i in copied]
        for _ in range(12):
            lead, known = _gather(tiles, [values[i] for i in copied], names,
                                  count, turn)
            for i in copied:
                values[i] = spread(lead, banks[i], groups[i])
    mean, _ = _gather(banks, values, groups, count, turn)
    mean[known] = lead[known]
    return [v if i in copied else spread(mean, banks[i], groups[i])
            for i, v in enumerate(values)]


def _unit(vectors):
    size = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(size, 1e-12)


def _normals(banks, fixed, count):
    """Agree on one normal per joint. Follow a fixed neighbour if it fits."""
    anchor = np.zeros((count, 3))
    for ids, normals, blended in fixed:
        if not blended:
            np.add.at(anchor, ids.reshape(-1), normals.reshape(-1, 3))
    size = np.linalg.norm(anchor, axis=1)
    anchor = _unit(anchor)
    values = []
    for bank in banks:
        total = np.zeros_like(bank.nodes)
        np.add.at(total, bank.ids.reshape(-1),
                  bank.rows[..., 3:6].reshape(-1, 3))
        normals = _unit(total)
        local = _unit(np.mean([anchor[g] @ w[:3, :3].T for w, g in
                               zip(bank.worlds, bank.groups)], axis=0))
        # A path or floor may meet the foot at a real crease.
        use = (local * normals).sum(1) > .8
        use &= np.all([size[g] > 0 for g in bank.groups], axis=0)
        normals[use] = local[use]
        values.append(normals)
    groups = [b.groups for b in banks]
    return [_unit(v) for v in _share(banks, values, groups, count, True)]


def height(sheet):
    """Turn the painted beds into ledges, light rock out and cracks in."""
    paint = np.asarray(sheet, dtype=float)[..., :3] @ [.2126, .7152, .0722]
    fy = 2 * np.pi * np.fft.fftfreq(paint.shape[0])[:, None]
    fx = 2 * np.pi * np.fft.rfftfreq(paint.shape[1])
    # Beds run along u. Keep only what the grid can follow.
    detail = np.exp(-.5 * ((fx * 12)**2 + (fy * 6)**2))
    broad = np.exp(-.5 * 40**2 * (fx**2 + fy**2))
    field = np.fft.irfft2(np.fft.rfft2(paint) * (detail - broad),
                          s=paint.shape)
    scale = np.percentile(np.abs(field), 95)
    if scale < 1e-6:
        return np.zeros_like(field)
    return np.tanh(field / scale)


def _tessellate(steps):
    """Split one face so each side follows its own number of steps."""
    size = max(3, *steps)
    if size == 3:
        coords, faces = np.full((1, 3), 1 / 3), np.empty((0, 3), dtype=int)
    else:
        coords, faces = geometry_relief.lattice(size - 3)
        coords = (1 + coords * (size - 3)) / size
    points = [np.eye(3)]
    side = []
    first = 3
    for i, count in enumerate(steps):
        t = np.arange(1, count)[:, None] / count
        points.append((1 - t) * np.eye(3)[i] + t * np.eye(3)[(i + 1) % 3])
        side.append([i, *range(first, first + count - 1), (i + 1) % 3])
        first += count - 1
    result = [tuple(f) for f in faces + first]
    for i, outer in enumerate(side):
        j, k = (i + 1) % 3, (i + 2) % 3
        rim = np.flatnonzero(np.isclose(coords[:, k], 1 / size))
        rim = rim[np.argsort(coords[rim, j])]
        where = coords[rim, j] + .5 / size
        a = b = 0
        while a < len(outer) - 1 or b < len(rim) - 1:
            ahead = (a + .5) / (len(outer) - 1)
            if b == len(rim) - 1 or (a < len(outer) - 1 and
                                     ahead <= (where[b] + where[b + 1]) / 2):
                result.append((outer[a], outer[a + 1], first + rim[b]))
                a += 1
            else:
                result.append((outer[a], first + rim[b + 1], first + rim[b]))
                b += 1
    return np.concatenate((*points, coords)), np.array(result)


def _curve(corners, normals, bent, weights):
    """Evaluate a cubic patch. A side with no bend stays on its chord."""
    controls = {}
    for i in range(3):
        j = (i + 1) % 3
        chord = corners[j] - corners[i]
        a = -(chord @ normals[i]) * normals[i] / 3
        b = (chord @ normals[j]) * normals[j] / 3
        a[1] = b[1] = 0
        lift = .375 * np.linalg.norm(a + b)
        scale = min(bent[i], _BULGE / max(lift, 1e-9))
        controls[i, j] = corners[i] + chord / 3 + scale * a
        controls[j, i] = corners[j] - chord / 3 + scale * b
    middle = sum(controls.values()) / 6
    middle += (middle - corners.mean(0)) / 2
    result = (weights**3) @ corners + 6 * weights.prod(1)[:, None] * middle
    for (i, j), point in controls.items():
        result += 3 * (weights[:, i]**2 * weights[:, j])[:, None] * point
    return result


def _upright(normals, worlds):
    """Fade to nothing on slopes a player could stand on."""
    tilt = np.mean([abs(_turn(normals, w)[:, 1]) for w in worlds], axis=0)
    return 1 - _ease((tilt - .35) / .35)


def _refine(bank, normals, levels, cache):
    """Build shared points and triangles in the bank's own space."""
    upright = _upright(normals, bank.worlds)
    points, bases = list(bank.nodes), list(normals)
    names = [[(int(g),) for g in group] for group in bank.groups]
    shared = {}
    pieces = []
    for f, ids in enumerate(bank.ids):
        corners = bank.nodes[ids]
        sides = [(ids[i], ids[(i + 1) % 3]) for i in range(3)]
        steps = [levels[tuple(sorted((int(bank.groups[0][a]),
                                      int(bank.groups[0][b]))))]
                 for a, b in sides] if bank.free[f] else [1, 1, 1]
        if not bank.free[f]:
            pieces.append((f, np.eye(3), np.array([[0, 1, 2]]), ids))
            continue
        weights, faces = cache.setdefault(tuple(steps),
                                          _tessellate(steps))
        bent = upright[ids] * upright[np.roll(ids, -1)] * (np.array(steps) > 1)
        curved = _curve(corners, normals[ids], bent, weights)
        smooth = _unit(weights @ normals[ids])
        index = list(ids)
        for (a, b), count in zip(sides, steps):
            for k in range(1, count):
                key = (a, b, k) if a < b else (b, a, count - k)
                if key not in shared:
                    shared[key] = len(points)
                    points.append(curved[len(index)])
                    bases.append(smooth[len(index)])
                    for name, group in zip(names, bank.groups):
                        ga, gb = int(group[a]), int(group[b])
                        name.append((ga, gb, k, count) if ga < gb else
                                    (gb, ga, count - k, count))
                index.append(shared[key])
        start = len(points)
        points.extend(curved[len(index):])
        bases.extend(smooth[len(index):])
        for i, name in enumerate(names):
            name.extend((-1, id(bank), i, k)
                        for k in range(start, len(points)))
        index.extend(range(start, len(points)))
        pieces.append((f, weights, faces, np.array(index)))
    return np.array(points), np.array(bases), names, pieces


def _distance(points, segments):
    """Measure how far each point lies from the nearest fixed edge."""
    result = np.full(len(points), np.inf)
    for a, b in segments:
        d = b - a
        t = np.clip((points - a) @ d / (d @ d), 0, 1)
        result = np.minimum(result, np.linalg.norm(
            points - a - t[:, None] * d, axis=1))
    return result


def _ease(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def _facing(points, pieces):
    """Sum the face normals around each point."""
    total = np.zeros_like(points)
    for _, _, faces, index in pieces:
        corners = index[faces]
        a, b, c = np.moveaxis(points[corners], 1, 0)
        cross = np.cross(a - b, c - a)
        for column in corners.T:
            np.add.at(total, column, cross)
    return total


def _fixed_edges(banks, levels):
    """List the fixed sides of refined faces in world space."""
    result = {}
    for bank in banks:
        for world, group in zip(bank.worlds, bank.groups):
            place = bank.nodes @ world[:3, :3] + world[3, :3]
            for ids in bank.ids[bank.free]:
                for a, b in zip(ids, np.roll(ids, -1)):
                    name = tuple(sorted((int(group[a]), int(group[b]))))
                    if levels[name] == 1:
                        result[name] = place[[a, b]]
    return np.array(list(result.values())).reshape((-1, 2, 3))


def _ledges(banks, parts, levels, paint):
    """Push the beds out along the bank, easing off beside fixed edges."""
    segments = _fixed_edges(banks, levels)
    result = []
    for bank, (points, bases, _, pieces) in zip(banks, parts):
        total, number = np.zeros(len(points)), np.zeros(len(points))
        for f, weights, _, index in pieces:
            if bank.free[f]:
                # pylint: disable-next=protected-access
                np.add.at(total, index, geometry_relief._sample(
                    paint, weights @ bank.rows[f, :, 7:9]))
                np.add.at(number, index, 1)
        value = np.zeros(len(points))
        for world in bank.worlds:
            place = points @ world[:3, :3] + world[3, :3]
            low, high = place.min(0) - 2, place.max(0) + 2
            near = segments[((segments.max(1) > low) &
                             (segments.min(1) < high)).all(1)]
            value += _ease((_distance(place, near) - _HOLD) / _EASE)
        value *= _LEDGE * _upright(bases, bank.worlds) / len(bank.worlds)
        result.append(value * total / np.maximum(number, 1))
    return result


def generate(objects, models, textures, triangles, texture=TEXTURE):
    """Return source rows and refined faces for each bank mesh."""
    banks, others = _collect(objects, models, textures, triangles, texture)
    if not banks:
        return {}
    fixed, count = _neighbours(banks, others)
    levels = _edges(banks, fixed)
    normals = _normals(banks, fixed, count)
    cache = {}
    parts = [_refine(b, n, levels, cache) for b, n in zip(banks, normals)]
    known = {}
    groups = [[np.array([known.setdefault(n, len(known)) for n in names])
               for names in part[2]] for part in parts]
    _, width, tall, raw = next(v for v in textures.values() if v[0] == texture)
    paint = height(np.frombuffer(raw, np.uint8).reshape((tall, width, 4)))
    offsets = _share(banks, _ledges(banks, parts, levels, paint), groups,
                     len(known))
    moved = [p[0] + o[:, None] * p[1] * [1, 0, 1]
             for p, o in zip(parts, offsets)]
    before, after = (
        [_unit(v) for v in _share(
            banks, [_facing(p, part[3]) for p, part in zip(source, parts)],
            groups, len(known), True)]
        for source in ([p[0] for p in parts], moved))
    result = {}
    for bank, part, points, offset, old, new in zip(
            banks, parts, moved, offsets, before, after):
        if not bank.free.any():
            continue
        shade = part[1] + (abs(offset) > 1e-9)[:, None] * (new - old)
        shade = _unit(shade)
        faces = []
        for f, weights, split, index in part[3]:
            grid = geometry_relief.interpolate(bank.rows[f:f + 1], weights)[0]
            grid[:, :3] = points[index]
            grid[:, 3:6] = shade[index]
            faces.append(grid[split])
        result[bank.key] = bank.rows, np.concatenate(faces)
    return result
