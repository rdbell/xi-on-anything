"""Round stone vaults across material seams without moving their supports."""

import numpy as np

_GATE = (
    (0xed73e22f934e2727, 0x62c982ec77f8353d),
    (0xf93cdfcfeae19db8, 0x62c982ec77f8353d),
    (0x76fed80554995da8, 0xa78de73ab26b3b36),
    (0x5220fa1117504830, 0x09ca6508d7149ec2),
    (0x0237335b8c2b232c, 0x09ca6508d7149ec2),
)
_BRIDGE = (
    (0xb9282d7f595f4d8a, 0xa78de73ab26b3b36),
    (0x5a316b33bae41b51, 0x8869f3dd365a4d6f),
    (0x845bc6a522ee7ea2, 0x62c982ec77f8353d),
)
_WEST = (
    (0xaf4b73f8422defbe, 0x67fc63cf4e3deb46),
    (0xee3a370aa7811766, 0x0fbd1905e91f1e1d),
    (0xe9ef4ea79904a064, 0x8869f3dd365a4d6f),
)
_EAST = (
    (0xbaa419bd69be5198, 0x67fc63cf4e3deb46),
    (0x25571d71f09c5a08, 0x0fbd1905e91f1e1d),
    (0x09d7e0423bdd878b, 0x8869f3dd365a4d6f),
)
GROUPS = (_GATE, _BRIDGE, _WEST + _EAST)
PAIRS = sum(GROUPS, ())
_SHIFT = np.arange(4, dtype=np.uint32) * 8
_STEPS = 6


def _edges(xy, base, bands, sweep):
    """Find chords spanning one sector of a barrel vault."""
    radial = xy - base
    radius = np.linalg.norm(radial, axis=2)
    angle = np.arctan2(radial[..., 0], -radial[..., 1])
    delta = abs(angle - np.roll(angle, -1, axis=1))
    ring = np.logical_or.reduce([(radius > lo) & (radius < hi)
                                 for lo, hi in bands])
    ring &= radial[..., 1] < -.8
    return (ring & np.roll(ring, -1, axis=1) &
            (delta > np.deg2rad(sweep[0])) & (delta < np.deg2rad(sweep[1])))


def _arc(start, end, base, exit_edge):
    """Subdivide both directions of a shared edge at identical positions."""
    t = np.arange(_STEPS + 1)[:, None]
    rows = ((_STEPS - t) * start[:, None] + t * end[:, None]) / _STEPS
    points = rows[..., :2]
    ray = points - base
    length = np.linalg.norm(ray, axis=2, keepdims=True)
    radius = ((_STEPS - t) * length[:, :1] + t * length[:, -1:]) / _STEPS
    # Return to the original profile where an adjoining model takes over.
    fade = 1
    if exit_edge:
        z, length_z = exit_edge
        fade = np.clip((rows[..., 2:3] - z) / length_z, 0, 1)
    points += (radius / length - 1) * ray * fade
    rows[:, 0] = start
    rows[:, -1] = end
    return rows


def _split(faces, edges, base, exit_edge):
    """Cut a wall into fans and a vault into strips along its curved edges."""
    count = edges.sum(axis=1)
    if not count.any() or (count > 2).any():
        return None
    colors = (faces[..., 6:7].astype(np.uint32) >> _SHIFT) & 255
    faces = np.concatenate((faces, colors), axis=2)
    parts = [faces[count == 0]]
    for n in (1, 2):
        take = count == n
        if not take.any():
            continue
        mask = edges[take]
        apex = mask.argmax(axis=1) if n == 1 else mask.argmin(axis=1) + 2
        tri = faces[take]
        indices = (apex[:, None] + np.arange(3)) % 3
        a, b, c = np.moveaxis(tri[np.arange(len(tri))[:, None], indices], 1, 0)
        left = _arc(a, b, base[take], exit_edge)
        if n == 1:
            right = np.broadcast_to(c[:, None], left.shape)
        else:
            right = _arc(a, c, base[take], exit_edge)
            strip = np.stack((left[:, 1:-1], right[:, 2:], right[:, 1:-1]), 2)
            parts.append(strip.reshape(-1, 3, 13))
        strip = np.stack((left[:, :-1], left[:, 1:], right[:, 1:]), 2)
        parts.append(strip.reshape(-1, 3, 13))
    rows = np.concatenate(parts)
    rows[..., 6] = (np.rint(rows[..., 9:]).astype(np.uint32) << _SHIFT).sum(2)
    return rows[..., :9].copy()


def arches(rows, mesh):
    """Round the openings in Bastok's gatehouse, viaduct and tunnel."""
    rows = np.asarray(rows, dtype=np.float64)
    if (rows.ndim != 3 or rows.shape[1:] != (3, 9) or
            not np.isfinite(rows).all()):
        return None
    base = np.empty((len(rows), 1, 2))
    sweep = (15, 35)
    exit_edge = None
    if any(mesh == key for key, _ in _GATE):
        exit_edge = (13.62, -.84)
        base[:] = (0, -4.05)
        bands = ((3.8, 4.1), (4.4, 4.74))
    elif any(mesh == key for key, _ in _BRIDGE):
        base[:, 0, 0] = np.where(rows[..., 0].mean(axis=1) > 0, 12.433, -11.567)
        base[:, 0, 1] = -1
        bands = ((3.6, 3.81), (4.96, 5.2))
    elif any(mesh == key for key, _ in _WEST + _EAST):
        west = any(mesh == key for key, _ in _WEST)
        base[:] = (16.4 if west else -20.4, 2.2)
        bands = ((4.5, 6.41),)
        sweep = (8, 17)
        exit_edge = (-20, 4)
    else:
        return None
    edges = _edges(rows[..., :2], base, bands, sweep)
    return _split(rows, edges, base, exit_edge)
