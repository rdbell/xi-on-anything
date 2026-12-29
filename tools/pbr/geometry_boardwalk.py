"""Soften the shading on Windurst Woods' triangular boardwalk rails."""

import numpy as np

_COUNTS = {0xf971ccc752bdd430: (368, 96), 0x01252bf79b1ae630: (340, 102)}
PAIRS = tuple((mesh, 0xf2def95152e93517) for mesh in _COUNTS)


def _edge(start, end):
    """Turn the normals in equal steps along a straight painted edge."""
    # Both triangles must get the same points in opposite order.
    t = np.linspace(0., 1., 5)[:, None]
    edge = (1 - t) * start + t * end
    normals = edge[:, 3:6]
    # Bisect the angle twice. The original normals turn up to 127 degrees.
    normals[2] /= np.linalg.norm(normals[2])
    for i in (1, 3):
        middle = normals[i - 1] + normals[i + 1]
        normals[i] = middle / np.linalg.norm(middle)
    return edge


def _facet(face):
    """Split across the grain, keeping the source diagonal and winding."""
    u = face[:, 7]
    along = np.flatnonzero(u == np.roll(u, -1))
    if len(along) != 1 or not .058 < np.ptp(u) < .063:
        return None
    b, c, a = np.roll(face, -along[0], axis=0)
    if a[8] not in (b[8], c[8]) or b[8] == c[8]:
        return None
    end = b if a[8] == b[8] else c
    if not .16 < np.linalg.norm(end[:3] - a[:3]) < .23:
        return None
    dots = np.array([b[3:6], c[3:6]]) @ a[3:6]
    if np.any((dots < -.61) | (dots > -.09)):
        return None
    left = _edge(a, b)
    right = _edge(a, c)
    first = np.stack((left[:-1], left[1:], right[1:]), axis=1)
    second = np.stack((left[1:-1], right[2:], right[1:-1]), axis=1)
    return np.concatenate((first, second))


def _paired(faces):
    """Check the long seams and the UV diagonal of every panel."""
    edges = set()
    for face in faces:
        for a, b in zip(face, np.roll(face, -1, axis=0)):
            if a[8] == b[8]:
                continue
            # The grain wraps at a long edge, never across a diagonal.
            size = 6 if a[7] == b[7] else 9
            edges.add((tuple(a[:size]), tuple(b[:size])))
    return (len(edges) == 2 * len(faces) and
            all((b, a) in edges for a, b in edges))


def generate(rows, mesh):
    """Refine only the two reviewed runs below the deck."""
    rows = np.asarray(rows, dtype=float)
    if (mesh not in _COUNTS or rows.shape != (_COUNTS[mesh][0], 3, 9)
            or not np.isfinite(rows).all()):
        return None
    y = rows[..., 1]
    rail = ((abs(y + 3.35) < .001) | (abs(y + 3.15) < .001)).all(axis=1)
    faces = rows[rail]
    if (len(faces) != _COUNTS[mesh][1] or np.any(faces[..., 6] != 0x80505050) or
            not _paired(faces) or
            not np.allclose(np.linalg.norm(faces[..., 3:6], axis=2), 1)):
        return None
    parts = [rows[~rail]]
    for face in faces:
        part = _facet(face)
        if part is None:
            return None
        parts.append(part)
    return np.concatenate(parts)
