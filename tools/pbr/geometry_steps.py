"""Follow the arc of Bastok's shop steps at the painted slab joints."""

import numpy as np

from pbr import geometry_arch

_SHOP = 0x3753288e05b05276
PAIRS = ((_SHOP, 0x02d13744ae384863),)


def _joined(points, moving, ground):
    """Only the paving edge can move without a matching neighbor."""
    start = points.reshape(-1, 3)
    end = np.roll(points, -1, axis=1).reshape(-1, 3)
    edges = {(tuple(a), tuple(b)) for a, b in zip(start, end)}
    if len(edges) != len(start):
        return False
    selected = (moving | np.roll(moving, -1, axis=1)).ravel()
    for a, b in zip(start[selected], end[selected]):
        if a[1] == b[1] == ground:
            continue
        if (tuple(b), tuple(a)) not in edges:
            return False
    return True


def _profile(rows):
    """Require two parallel risers with the same six convex spans."""
    x, y, z = np.moveaxis(rows[..., :3], -1, 0)
    levels = np.unique(y)
    if len(levels) != 3:
        return None
    spans = np.unique(x[y == levels[2]])
    if len(spans) != 7 or np.min(np.diff(spans)) < 1:
        return None
    front = np.array([z[(y == levels[2]) & (x == s)].min() for s in spans])
    run = z - np.interp(x, spans, front)
    depth = run[y == levels[0]].min()
    turns = np.diff(np.diff(front) / np.diff(spans))
    if depth < .5 or np.any(turns <= 0):
        return None
    moving = (x > spans[0]) & (x < spans[-1]) & (run < 1.5 * depth)
    if not _joined(rows[..., :3], moving, levels[2]):
        return None

    for i, distance in enumerate((depth, 0)):
        on_face = ((abs(run - distance) < .0001) & (y >= levels[i])
                   & (y <= levels[i + 1]))
        faces = on_face.all(axis=1)
        left = x[faces].min(axis=1)
        right = x[faces].max(axis=1)
        if (not np.array_equal(np.sort(left), np.repeat(spans[:-1], 2))
                or not np.array_equal(np.sort(right), np.repeat(spans[1:], 2))):
            return None
    return spans, front, depth, turns


def _curve(spans, turns):
    """Blend each turn over two slabs on either side of the corner."""
    joints = np.interp(np.arange(25) / 4, np.arange(7), spans)
    width = np.diff(spans).min() / 2
    distances = abs(joints[:, None] - spans[1:-1])
    offset = np.maximum(width - distances, 0)**2 @ turns / (4 * width)

    # Center the bend on the original outline. Pin both side caps.
    ends = np.minimum(joints - spans[0], spans[-1] - joints)
    offset -= .5 * offset.max() * np.minimum(ends / width, 1)
    return joints, offset


def generate(rows, mesh):
    """Bend the existing beveled steps or decline an unfamiliar profile."""
    rows = np.asarray(rows, dtype=float)
    if (mesh != _SHOP or rows.ndim != 3 or rows.shape[1:] != (3, 9)
            or not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    profile = _profile(rows)
    if profile is None:
        return None
    spans, front, depth, turns = profile
    joints, offset = _curve(spans, turns)
    if abs(offset).max() > .02:
        return None
    faces = geometry_arch.architecture(rows, mesh)
    if faces is None:
        return None

    # One straight face per slab. Both UV islands follow the same bend.
    # Fade it out behind the upper lip before the doorstep.
    x, _, z = np.moveaxis(faces[..., :3], -1, 0)
    run = z - np.interp(x, spans, front)
    weight = np.clip((1.5 * depth - run) / (.4 * depth), 0, 1)
    z += weight * np.interp(x, joints, offset)

    a, b, c = np.moveaxis(faces[..., :3], 1, 0)
    normal = np.cross(c - a, b - a)
    length = np.linalg.norm(normal, axis=1)
    if np.any(length < 1e-9):
        return None
    faces[..., 3:6] = (normal / length[:, None])[:, None]
    return faces
