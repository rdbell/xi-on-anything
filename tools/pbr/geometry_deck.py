"""Cut real gaps along the painted plank seams of Windurst's bridge decks.

The straight panels in t_win04d paint their planks across U. Every gap
follows a painted V line. Plank tops keep their height, UVs and shading.

Far gaps are too thin to draw cleanly, so the Metal world shader closes
them with distance. The color of each gap vertex holds its depth and the
normal of the flat deck. A viewer without deck_fade shows those colors.

A gap cut short by the next panel shows a thin upright wall. It blinks
sooner than an open gap, so it also closes sooner.
"""

import collections

import numpy as np

SHEET = 0xf2def95152e93517
_COUNTS = {0x9427da4ee9911747: 40, 0x98444c49775b4188: 66,
           0xf0b5b87e66d2fd22: 64, 0x210d8d2706baad49: 24,
           0x5e74927b8e89a68c: 64, 0xb5f751f05b812933: 32}
PAIRS = tuple((mesh, SHEET) for mesh in _COUNTS)

# Seam centers in source texels, measured on the 256 pixel sheet.
_SEAMS = (12.15, 23.9, 35.5, 47.15, 58.5, 69.55, 81.5, 93.5, 104.65, 115.55,
          126.9)
# Half of the gap, in texels from its center and metres below the top.
# One texel covers about 36 mm of deck.
_PROFILE = ((1.1, 0.), (.7, .005), (.4, .016), (.25, .031))
_THICK = .25
_COLOR = 0x80808080
# Alpha steps per metre. deck_fade in gfx_metal.m uses the same scale.
_STEPS = 4000
# Metres from an end wall to the far lip of its gap.
_REACH = .045

_OFFSETS = np.array([-o for o, _ in _PROFILE] +
                    [o for o, _ in reversed(_PROFILE)])
_DROPS = np.array([d for _, d in _PROFILE] +
                  [d for _, d in reversed(_PROFILE)])
_CUTS = np.add.outer(_SEAMS, _OFFSETS).ravel() / 256
_DEPTHS = np.tile(_DROPS, len(_SEAMS))


def _slopes():
    """Round the plank edge by averaging the slopes at each bend."""
    slope = np.diff(_DEPTHS) / np.diff(_CUTS)
    mean = np.zeros(len(_CUTS))
    mean[1:-1] = (slope[:-1] + slope[1:]) / 2
    # The plank top stays flat right up to the bend.
    mean[_DEPTHS == 0] = 0
    return mean


_BENDS = _slopes()


def _ring(face):
    """Add a point where each side crosses a cut."""
    ring = []
    for a, b in zip(face, np.roll(face, -1, axis=0)):
        ring.append(a)
        # Neighbors must compute the same point from the same end.
        p, q = sorted((a, b), key=lambda r: tuple(r[:3]))
        low, high = sorted((a[8], b[8]))
        cuts = _CUTS[(_CUTS > low + 1e-6) & (_CUTS < high - 1e-6)]
        for v in cuts if a[8] < b[8] else cuts[::-1]:
            t = (v - p[8]) / (q[8] - p[8])
            point = (1 - t) * p + t * q
            point[6], point[8] = p[6], v
            ring.append(point)
    return np.array(ring)


def _across(face):
    """Return the level direction and rate of V over the surface."""
    edges = face[1:, :3] - face[0, :3]
    rate = np.linalg.pinv(edges) @ (face[1:, 8] - face[0, 8])
    rate[1] = 0
    return rate


def _planks(face, top):
    """Split one triangle at the cuts and lower the gaps."""
    ring = _ring(face)
    weight = (top + _THICK - ring[:, 1]) / _THICK
    ring[:, 9] = weight * np.interp(ring[:, 8], _CUTS, _DEPTHS)
    ring[:, 1] += ring[:, 9]
    if abs(face[:, 1] - top).max() < 1e-3:
        bend = np.interp(ring[:, 8], _CUTS, _BENDS)
        lean = bend[:, None] * _across(face)
        ring[:, 3:6] += abs(ring[:, 4:5]) * lean
        ring[:, 3:6] /= np.linalg.norm(ring[:, 3:6], axis=1)[:, None]
    v = ring[:, 8]
    stops = [v.min(), *_CUTS[(_CUTS > v.min() + 1e-6) &
                             (_CUTS < v.max() - 1e-6)], v.max()]
    faces = []
    for low, high in zip(stops, stops[1:]):
        part = ring[(v >= low - 1e-9) & (v <= high + 1e-9)]
        faces.extend(part[[0, i, i + 1]] for i in range(1, len(part) - 1))
    return faces


def _open_edges(faces):
    """Find edges with no matching neighbor."""
    edges = {}
    count = collections.Counter()
    for i, face in enumerate(faces):
        keys = [tuple(p) for p in face[:, :3]]
        for k in range(3):
            edge = keys[k], keys[(k + 1) % 3]
            edges[edge] = i, k
            count[edge] += 1
    return {(a, b): where for (a, b), where in edges.items()
            if count[a, b] > count[b, a]}


def _ends(faces, top):
    """Close each gap with the end of the plank it runs into.

    Only the top few millimetres show from a walk. Round that edge into the
    deck, or it draws a black line that blinks with distance.
    """
    walls = []
    for i, k in _open_edges(faces).values():
        face = faces[i]
        a, b = face[k].copy(), face[(k + 1) % 3].copy()
        level = np.cross(face[1, :3] - face[0, :3], face[2, :3] - face[0, :3])
        if abs(level[1]) < .1 * np.linalg.norm(level):
            continue
        if max(a[1], b[1]) < top + 1e-6:
            continue
        inward = np.cross(b[:3] - a[:3], [0., 1., 0.])
        inward /= np.linalg.norm(inward)
        inward *= np.sign(inward @ (face[(k + 2) % 3, :3] - a[:3]))
        high = np.array([a, b])
        high[:, 1], high[:, 9] = top, 0
        high[:, 3:6] = high[:, 10:]
        for point in (a, b):
            point[3:6] = inward if point[9] > 0 else point[10:]
        # A little U keeps the texture axes defined on a vertical face.
        high[:, 7] += np.where(high[:, 7] < .25, 1, -1) * (
            np.array([a[1], b[1]]) - top) / 13
        for wall in ((b, a, high[0]), (b, high[0], high[1])):
            wall = np.array(wall)
            if len(np.unique(wall[:, :3], axis=0)) == 3:
                walls.append(wall)
    return faces + walls


def _short(faces, walls):
    """Mark gaps that end in a wall along their length with a minus depth.

    Walls across a gap keep the usual fade, or they would pull the whole
    gap closed. Points that touch share a mark, so edges stay closed.
    """
    points = faces.reshape(-1, faces.shape[2])
    near = np.zeros(len(points), dtype=bool)
    for wall in walls:
        if np.ptp(wall[:, 8]) > 1e-6:
            continue
        a, b = wall[np.argsort(-wall[:, 9])[:2]][:, [0, 2]]
        along = b - a
        if along @ along < 1e-12:
            continue
        away = points[:, [0, 2]] - a
        t = np.clip(away @ along / (along @ along), 0, 1)
        near |= np.linalg.norm(away - t[:, None] * along, axis=1) < _REACH
    points[near, 9] *= -1
    return faces


def _join(faces):
    """Share every point along a joint so no pinhole can open."""
    depths = {tuple(p[:3]): p[9] for face in faces for p in face}
    for _ in range(8):
        edges = _open_edges(faces)
        points = np.unique([p for edge in edges for p in edge], axis=0)
        splits = {}
        for (a, b), (i, k) in edges.items():
            a, b = np.array(a), np.array(b)
            along = b - a
            t = (points - a) @ along / (along @ along)
            gap = np.linalg.norm(points - a - t[:, None] * along, axis=1)
            size = np.linalg.norm(along)
            hit = (gap < 2e-5) & (t * size > 1e-4) & ((1 - t) * size > 1e-4)
            if hit.any():
                order = np.argsort(t[hit])
                splits.setdefault(i, (k, points[hit][order], t[hit][order]))
        if not splits:
            return faces
        result = [f for i, f in enumerate(faces) if i not in splits]
        for i, (k, near, t) in splits.items():
            a, b, c = np.roll(faces[i], -k, axis=0)
            line = (1 - t[:, None]) * a + t[:, None] * b
            line[:, :3], line[:, 6] = near, a[6]
            line[:, 9] = [depths[tuple(p)] for p in near]
            line = [a, *line, b]
            result.extend(np.array([p, q, c]) for p, q in zip(line, line[1:]))
        faces = result
    return None


def _plain(rows, top):
    """Find rim panels painted out of step with the deck beside them.

    A notch there would miss the gap. Those rims stay whole.
    """
    level = abs(rows[..., 1] - top) < 1e-3
    flat = level.all(axis=1)

    def sides(face):
        return zip(face, np.roll(face, -1, axis=0))

    seams = {(tuple(b[:3]), tuple(a[:3])): (b[8], a[8])
             for face in rows[flat] for a, b in sides(face)}
    whole = np.zeros(len(rows), dtype=bool)
    diagonals = set()
    for i in np.flatnonzero(level.sum(axis=1) == 2):
        for a, b in sides(rows[i]):
            edge = tuple(a[:3]), tuple(b[:3])
            if abs(a[1] - b[1]) > 1e-3:
                diagonals.add((i, edge[::-1]))
            elif edge in seams:
                whole[i] = not np.allclose(seams[edge], (a[8], b[8]),
                                           atol=1e-5)
            else:
                whole[i] = True
    # The other half of the panel shares its diagonal.
    halves = {edge for i, edge in diagonals if whole[i]}
    for i in np.flatnonzero(level.sum(axis=1) == 1):
        whole[i] = any((tuple(a[:3]), tuple(b[:3])) in halves
                       for a, b in sides(rows[i]))
    return whole


def _store_flat(faces):
    """Pack the depth and flat normal columns into the color.

    Alpha is above 128 for an open gap and below it for a short one.
    """
    steps = np.rint(faces[..., 9] * _STEPS).astype(int)
    rgb = np.rint(np.clip(faces[..., 10:], -1, 1) * 127) + 128
    result = faces[..., :9].copy()
    packed = (128 + steps) * (1 << 24) + rgb @ [1 << 16, 1 << 8, 1]
    result[..., 6] = np.where(steps != 0, packed, _COLOR)
    return result


def flatten(faces, fade=1.):
    """Close the gaps as deck_fade does at one distance."""
    result = np.array(faces, dtype=float)
    packed = result[..., 6].astype(np.int64)
    gap = packed != _COLOR
    result[..., 1] -= fade * abs((packed >> 24) - 128) / _STEPS
    rgb = (packed[gap][:, None] >> [16, 8, 0]) & 255
    result[gap, 3:6] += fade * ((rgb - 128) / 127 - result[gap, 3:6])
    result[..., 6] = _COLOR
    return result


def generate(rows, mesh):
    """Return the cut deck or decline an unexpected source."""
    rows = np.asarray(rows, dtype=float)
    if (mesh not in _COUNTS or rows.shape != (_COUNTS[mesh], 3, 9)
            or not np.isfinite(rows).all()):
        return None
    y, u, v = rows[..., 1], rows[..., 7], rows[..., 8]
    top = y.min()
    if (np.any(np.minimum(abs(y - top), abs(y - top - _THICK)) > 1e-3) or
            np.any(rows[..., 6] != _COLOR)):
        return None
    straight = ((u < .501) & (v < .5)).all(axis=1)
    if not straight.all():
        return None
    # Carry the depth and flat normal until the mesh is complete.
    rows = np.concatenate([rows, np.zeros((*rows.shape[:2], 1)),
                           rows[..., 3:6]], axis=2)
    faces = []
    for face, whole in zip(rows, _plain(rows, top)):
        faces.extend([face] if whole else _planks(face, top))
    faces = np.array(faces)
    # Match points at the precision the pack stores.
    faces[..., :3] = faces[..., :3].astype(np.float32)
    count = len(faces)
    faces = _ends(list(faces), top)
    walls = faces[count:]
    faces = _join(faces)
    if faces is None:
        return None
    return _store_flat(_short(np.array(faces), walls))
