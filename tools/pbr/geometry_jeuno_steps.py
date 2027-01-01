"""Round the public stairs and the stone curb around Port Jeuno's landings."""

import collections

import numpy as np

from pbr import geometry_relief

_PORT = 0xa1dbd878ecc70f0e
_FLIGHT = 0x0e95d63c9ff63a8a
_LANDING = 0x32da2aeb8b94b6e3

# Source triangles, exposed edges and split panels at the landings.
_SURVEY = {
    244: {
        0x6ee2c3224eb24a3b: (12, 3, 0),
        0xaa97e3fe9d0fe92c: (112, 28, 0),
        0x22c379e97d9b4bcf: (100, 25, 0),
        0xd0047177e914f7dc: (28, 7, 0),
    },
    245: {
        0xa673fe3884ef9f35: (885, 49, 2),
        0xcf1ffe2126a29e4f: (97, 23, 3),
    },
    246: {_PORT: (360, 24, 0), _FLIGHT: (404, 84, 0),
          _LANDING: (16, 4, 0)},
}
_COUNTS = {key: counts for zone in _SURVEY.values()
           for key, counts in zone.items()}
PAIRS = {
    244: tuple((mesh, 0xd28c6330c68c8f45) for mesh in _SURVEY[244]),
    245: tuple((mesh, 0xccda9b471e51feb5) for mesh in _SURVEY[245]),
    246: ((_PORT, 0x33539e3636f8943f), (_FLIGHT, 0x33539e3636f8943f),
          (_LANDING, 0x7de178ad1f05318d)),
}
_RADIUS = .056


def _normals(rows):
    a, b, c = np.moveaxis(rows[..., :3], 1, 0)
    cross = np.cross(c - a, b - a)
    length = np.linalg.norm(cross, axis=1)
    if np.any(length < 1e-9):
        return None
    return cross / length[:, None]


def _neighbors(rows):
    """Share positions across atlas seams, but keep both sets of UVs."""
    _, ids = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                       return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = list(zip(ids.flat, np.roll(ids, -1, 1).flat))
    index = {edge: divmod(i, 3) for i, edge in enumerate(edges)}
    if len(index) != len(edges):
        return None
    adjacent = [index.get((v, u), (-1, -1)) for u, v in edges]
    return np.asarray(adjacent).reshape((-1, 3, 2))


def _lips(rows, normals, neighbors):
    """A rising face must meet a tread along its upper edge."""
    for i in np.flatnonzero(normals[:, 1] < -.998):
        for j, (k, side) in enumerate(neighbors[i]):
            if k < 0 or abs(normals[k, 1]) > .04:
                continue
            a, b, c = np.roll(rows[i, :, :3], -j, axis=0)
            depth = (a - c) @ normals[k]
            height = rows[k, (side + 2) % 3, 1] - a[1]
            if (.35 < depth < .85 and .18 < height < .35
                    and abs(a[1] - b[1]) < .01
                    and 1.9 < np.linalg.norm(a - b) < 4.1):
                yield (i, j, depth), (k, side, height)


def _panel(rows, neighbors, edge):
    """Find the other half of the tread or riser across its diagonal."""
    i, j, _ = edge
    first = np.roll(rows[i], -j, axis=0)
    a, b, c = first[:, :3]
    reverse = np.linalg.norm(c - a) > np.linalg.norm(c - b)
    k, side = neighbors[i, (j + 1 + int(reverse)) % 3]
    if k < 0:
        return None
    second = np.roll(rows[k], -side, axis=0)
    if reverse:
        first = first[[1, 0, 2]]
        second = second[[0, 2, 1]]
    else:
        second = second[[1, 2, 0]]
    if not np.array_equal(first[1:, 6:], second[[0, 2], 6:]):
        return None
    corners = np.vstack((first, second[1]))
    a, b, c, d = corners[:, :3]
    # The two Port landings narrow by ten centimetres at the back.
    if np.linalg.norm((b - a) - (d - c)) > .11:
        return None
    return k, corners, reverse


def _panel_ends(panels):
    """Match both the tread and the riser before rounding across a joint."""
    ends = collections.defaultdict(list)
    for _, corners, _ in panels:
        for a, b in zip(corners[:2], corners[2:]):
            ends[tuple(a[:3])].append(tuple(b[:3]))
    return [(point, *sides) for point, sides in ends.items()]


def _round_face(panel, offset, joined):
    """Sample each side of the original diagonal with barycentric weights."""
    _, corners, reverse = panel
    a, b, c, d = corners[:, :3]
    left, right = tuple(a) in joined, tuple(b) in joined
    t = np.repeat(np.linspace(0., 1., 4), 2)
    x = np.tile([0 if left else .025, 1 if right else .975], 4)
    y = t * _RADIUS / np.tile([np.linalg.norm(c - a),
                               np.linalg.norm(d - b)], 4)
    far = np.maximum(0., x + y - 1)
    weights = np.column_stack((1 - x - y + far, x - far, y - far, far))
    strip = geometry_relief.interpolate(corners[None], weights)[0]
    strip[:, :3] += np.outer((1 - t)**2, offset)

    # Return to the square profile at a wall. Leave its contact edge whole.
    faces = []
    for i in range(4, 10, 2):
        faces.extend([[i, i + 1, i + 2], [i + 1, i + 3, i + 2]])
        if not left:
            faces.append([0, i, i + 2])
        if not right:
            faces.append([i + 1, 1, i + 3])
    faces.extend([[10, 11, 2], [11, 3, 2]])
    if not left:
        faces.append([0, 10, 2])
    if not right:
        faces.append([11, 1, 3])
    result = np.vstack((corners, strip))[faces]
    return result[:, ::-1] if reverse else result


def _curb(rows, normals, neighbors, used):
    """Roll the slanted rim without moving the paving or canopy anchors."""
    y = rows[..., 1]
    rim = (((abs(y + .1) < .002) | (abs(y) < .002)).all(1)
           & (np.ptp(y, axis=1) > .09) & (normals[:, 1] < -.55)
           & (normals[:, 1] > -.90))
    if rim.sum() != 80 or np.any(used & rim):
        return None
    used |= rim
    ends = 0
    parts = []
    for i in np.flatnonzero(rim):
        high = y[i] < -.05
        j = np.argmax(high if high.sum() == 1 else ~high)
        row = np.roll(rows[i], -j, axis=0)
        sides = []
        for corner, edge in ((1, j), (2, (j + 2) % 3)):
            other = neighbors[i, edge, 0]
            if other < 0 or not rim[other]:
                ends += 1
                sides.append(row[corner:corner + 1])
                continue
            t = np.array([0., .2, .4, .6, .76, .87, .94, 1.])
            height = np.array([0., .03, .1, .23, .42, .6, .79, 1.])
            if not high[j]:
                t = 1 - t[::-1]
                height = 1 - height[::-1]
            weights = np.column_stack((1 - t[1:], t[1:]))
            strip = geometry_relief.interpolate(row[None, [0, corner]], weights)
            drop = row[corner, 1] - row[0, 1]
            strip[0, :, 1] = row[0, 1] + drop * height[1:]
            sides.append(strip[0])
        left, right = sides[0], sides[1]
        parts.append([row[0], left[0], right[0]])
        for a, b in zip(left, left[1:]):
            parts.append([a, b, right[0]])
            if len(right) > 1:
                parts.append([b, right[1], right[0]])
                right = right[1:]
        for a, b in zip(right, right[1:]):
            parts.append([left[-1], b, a])
    return np.array(parts) if ends == 4 else None


def generate(rows, mesh):
    """Return the dressed steps or decline an incomplete source profile."""
    rows = np.asarray(rows, dtype=float)
    if (mesh not in _COUNTS or rows.shape != (_COUNTS[mesh][0], 3, 9)
            or not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    normals = _normals(rows)
    neighbors = _neighbors(rows)
    if normals is None or neighbors is None:
        return None
    lips = list(_lips(rows, normals, neighbors))
    if len(lips) != _COUNTS[mesh][1]:
        return None
    used = np.zeros(len(rows), dtype=bool)
    parts = []
    pairs = []
    ends = collections.Counter()
    for top, front in lips:
        panels = [_panel(rows, neighbors, edge) for edge in (top, front)]
        if any(panel is None for panel in panels):
            continue
        for edge, panel in zip((top, front), panels):
            if used[edge[0]] or used[panel[0]]:
                return None
            used[edge[0]] = used[panel[0]] = True
        pairs.append((front[0], panels))
        ends.update(_panel_ends(panels))
    if len(lips) - len(pairs) != _COUNTS[mesh][2]:
        return None
    joined = {end[0] for end, count in ends.items() if count == 2}
    for i, panels in pairs:
        offset = .25 * _RADIUS * ([0, 1, 0] - np.rint(normals[i]))
        parts.extend(_round_face(panel, offset, joined) for panel in panels)
    stair_count = sum(map(len, parts))
    if mesh == _PORT:
        curb = _curb(rows, normals, neighbors, used)
        if curb is None:
            return None
        parts.append(curb)
    result = np.concatenate(parts)
    normals = _normals(result)
    if normals is None:
        return None
    # The source shades both faces like a ramp. Retain some of that soft
    # lighting at the corners where a step meets the wall.
    adjusted = .83 * normals[:, None] + .17 * result[..., 3:6]
    adjusted[stair_count:] += .85 * result[stair_count:, :, 3:6]
    size = np.linalg.norm(adjusted, axis=2, keepdims=True)
    result[..., 3:6] = adjusted / size
    return np.concatenate((rows[~used], result))
