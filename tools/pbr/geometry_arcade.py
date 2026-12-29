"""Fit curved shoulders to San d'Oria's flat-topped stone arches."""

import numpy as np

from pbr import geometry_relief

_TERRACE = 0x6bdb8ed7d9c2646a
_GATE = 0xe2b1409d9de53249
_RIBS = 0xbbd427f835aae0e1
_VAULT = 0x3a1f6b96284eda46
PAIRS = (
    (_TERRACE, 0xd0f66cf7ec7bde34),
    (_GATE, 0xa9c1c77f481799dd),
    (_RIBS, 0xd0f66cf7ec7bde34),
    (_VAULT, 0xd2f60ba981448d33),
)
GROUPS = (PAIRS[2:],)

_STEPS = 8
_T = np.arange(_STEPS + 1) / _STEPS
_WEIGHTS = np.column_stack((1 - _T, _T))


def _boundary(points, edges):
    """Find exposed chords, rejecting repeated faces."""
    start = points[edges]
    end = np.roll(points, -1, 1)[edges]
    pairs = {(tuple(a), tuple(b)) for a, b in zip(start, end)}
    if len(pairs) != len(start):
        return None
    return {(a, b) for a, b in pairs if (b, a) not in pairs}


def _paired(points, edges, terrace):
    """Each cut needs a matching cut on the other side of the joint."""
    boundary = _boundary(points, edges)
    if boundary is None:
        return False
    if terrace:
        return not boundary
    # The gate meets a mirrored instance on its local X = 0 plane.
    return len(boundary) == 2 and all(a[0] == b[0] == 0 for a, b in boundary)


def _curve(start, end, terrace):
    """Interpolate the bend across diagonals as the tunnel turns."""
    strip = geometry_relief.interpolate(np.stack((start, end), 1), _WEIGHTS)
    bend = _T * (1 - _T)
    if terrace:
        bend = bend * np.clip((strip[..., 2] - 20) / 1.37, 0, 1)
    strip[..., :3] += bend[..., None] * strip[..., 9:]
    return strip[..., :9]


def _split(rows, edges, offsets, terrace):
    """Keep UVs on their source triangles, even along strip diagonals."""
    count = edges.sum(axis=1)
    parts = [rows[count == 0]]
    rows = np.concatenate((rows, offsets), axis=2)
    for size in (1, 2):
        take = count == size
        mask = edges[take]
        apex = mask.argmax(1) if size == 1 else mask.argmin(1) + 2
        index = (apex[:, None] + np.arange(3)) % 3
        tri = rows[take][np.arange(len(index))[:, None], index]
        a, b, c = np.moveaxis(tri, 1, 0)
        left = _curve(a, b, terrace)
        if size == 1:
            right = np.broadcast_to(c[:, None, :9], left.shape)
        else:
            right = _curve(a, c, terrace)
            odd = np.stack((left[:, 1:-1], right[:, 2:], right[:, 1:-1]), 2)
            parts.append(odd.reshape(-1, 3, 9))
        even = np.stack((left[:, :-1], left[:, 1:], right[:, 1:]), 2)
        parts.append(even.reshape(-1, 3, 9))
    return np.concatenate(parts)


def _shoulders(rows, terrace):
    """Find chords from the piers to the crown on both six-metre spans."""
    if terrace:
        axis, center, spring, rise = 0, 19.99, -1.8, 2.
    else:
        axis, center, spring, rise = 2, 0., -2.8, 1.8
    span = rows[..., axis] - center
    height = spring - rows[..., 1]
    lower = (abs(height) < .01) & (abs(abs(span) - 3) < .02)
    upper = (abs(height - rise) < .05) & (abs(abs(span) - 1.5) < .02)
    if terrace:
        lower |= (abs(height) < .01) & (abs(abs(span) - 3.8) < .02)
        upper |= (abs(height - 2.8) < .01) & (abs(abs(span) - 1.65) < .06)
    edges = (lower & np.roll(upper, -1, 1)) | (upper & np.roll(lower, -1, 1))
    if terrace:
        front = rows[..., 2] > 20
        edges &= front | np.roll(front, -1, 1)
    side = np.sign(span.mean(1))
    expected = 10 if terrace else 5
    if (edges.sum() != 2 * expected or
            any(edges[side == sign].sum() != expected for sign in (-1, 1))
            or not _paired(rows[..., :3], edges, terrace)):
        return None

    # Bend the outside trim and its diagonals by the same amount as the
    # inside edge to preserve the width of the band.
    offsets = np.zeros((len(rows), 3))
    offsets[:, axis] = side * 1.5
    offsets[:, 1] = -rise
    offsets = np.broadcast_to(.46 * offsets[:, None], rows[..., :3].shape)
    return _split(rows, edges, offsets, terrace)


def _tunnel(rows, ribs):
    """Match five stone ribs to the ceiling through the turn."""
    points = rows[..., :3]
    lower = abs(points[..., 1] + 1.802) < .01
    upper = abs(points[..., 1] + 3.754) < .01
    if ribs:
        upper |= abs(points[..., 1] + 3.454) < .01
    edges = (lower & np.roll(upper, -1, 1)) | (upper & np.roll(lower, -1, 1))
    boundary = _boundary(points, edges)
    if (boundary is None or len(boundary) != (20 if ribs else 4) or
            edges.sum() != (120 if ribs else 72)):
        return None

    # Short chords give the local span at each end of a diagonal.
    # Leave the two mouths straight where other models meet the ceiling.
    bends = {}
    for a, b in zip(points[edges], np.roll(points, -1, 1)[edges]):
        exposed = (tuple(a), tuple(b)) in boundary
        if a[1] < b[1]:
            if not exposed:
                continue
            a, b = b, a
        inner = b[1] > -3.6
        span = np.linalg.norm((a - b)[[0, 2]])
        if abs(span - (1.19 if inner else 1.49)) > .01:
            if exposed:
                return None
            continue
        if tuple(a) in bends or tuple(b) in bends:
            return None
        if ribs and exposed == inner:
            return None
        direction = (a - b) * (1.49 / span)
        direction[1] = -1.952
        # Give the rib backs an extra 25 mm to overlap the ceiling.
        scale = .46
        if exposed:
            scale = .50 if ribs else 0.
        bends[tuple(a)] = bends[tuple(b)] = direction * scale
    if len(bends) != (80 if ribs else 40):
        return None

    offsets = np.zeros_like(points)
    for i, j in zip(*np.where(edges | np.roll(edges, 1, 1))):
        bend = bends.get(tuple(points[i, j]))
        if bend is None:
            return None
        offsets[i, j] = bend
    moving = offsets[..., 1] != 0
    edges &= moving | np.roll(moving, -1, 1)
    if edges.sum() != (120 if ribs else 68):
        return None
    return _split(rows, edges, offsets, False)


def generate(rows, mesh):
    """Round both shoulders without moving the piers or flat crown."""
    rows = np.asarray(rows, dtype=float)
    if (mesh not in (_TERRACE, _GATE, _RIBS, _VAULT) or
            rows.ndim != 3 or rows.shape[1:] != (3, 9) or
            not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    if mesh in (_RIBS, _VAULT):
        return _tunnel(rows, mesh == _RIBS)
    return _shoulders(rows, mesh == _TERRACE)
