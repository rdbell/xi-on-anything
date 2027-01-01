"""Fold the original sailcloth over the two mirrored Port Jeuno arcades."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import geometry
from pbr import san_arch

_SOURCE = {
    'c': 0x94ba0a9ca38d399b,
    'i': 0x49760fb957123aff,
    'e': 0x45c29e135bcb123b,
    's': 0x518974989b89db29,
}
_IRON, _GOLD, _BLUE, _CORD = range(4)
_X = np.array([1., 0., 0.])
_Y = np.array([0., 1., 0.])


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _subdivide(rows):
    """Share the same six cuts on both sides of every stitched edge."""
    weights = []
    faces = []
    for i in range(7):
        for j in range(i + 1):
            k = len(weights)
            weights.append([6 - i, i - j, j])
            if j:
                faces.append((k - i - 1, k - 1, k))
            if 0 < j < i:
                faces.append((k - i - 1, k, k - i))
    nodes = (np.array(weights) / 6 @ rows).reshape(-1, 5)
    verts, ids = np.unique(nodes.round(5), axis=0, return_inverse=True)
    offsets = np.arange(len(rows))[:, None, None] * len(weights)
    return verts, ids.reshape(-1)[np.array(faces) + offsets].reshape(-1, 3)


def _fold(points):
    """Fan the creases out from each rib, including the curved tent end."""
    x, y, z = points.T
    radial = np.minimum(x + 9, 0.)
    out = _unit(np.column_stack((radial * .56, np.minimum(y + 1.3, 0.), z)))
    angle = np.arctan2(-.734 * radial, abs(z))
    phase = np.where(x < -9, 6 * angle, (x + 9) * math.pi / 4)
    bow = abs(np.sin(phase))
    rise = np.clip((-y - 1.75) / 2.32, 0., 1.)
    pull = .72 - .47 * rise + .08 * np.sin(2 * phase + rise)
    pull += .055 * bow * np.sin(x + 2 * y)
    crease = np.exp(-((bow - pull) / .19)**2)
    loft = bow * (1 - .84 * crease)
    depth = .023 + .194 * loft * (1 - .96 * rise**2)
    shade = .99 - .215 * crease - .15 * (1 - bow)**3
    shade -= .065 * (1 - rise)**4
    return points + depth[:, None] * out, shade


def _normals(points, faces):
    """Smooth across UV seams without merging the two sides of a stitch."""
    _, group = np.unique(points, axis=0, return_inverse=True)
    group = group.reshape(-1)
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    cross = np.cross(c - a, b - a)
    for corner in faces.T:
        np.add.at(normals, group[corner], cross)
    return _unit(normals[group])


def cloth(sub):
    """Retain the original panel seams and all cloth markings."""
    rows = geometry.triangles(sub)[:, :, [0, 1, 2, 7, 8]]
    verts, faces = _subdivide(rows)
    points, shade = _fold(verts[:, :3])
    normals = _normals(points, faces)
    mesh = bastok_arch.Mesh()
    mesh.verts = [(p, n, (s, s, s, 1.), uv)
                  for p, n, s, uv in zip(points, normals, shade, verts[:, 3:])]
    mesh.tris = faces
    return mesh


def _binding():
    """Keep both gold lines on the cloth where the hem gets thin."""
    iron = [61, 57, 52]
    brass = [161, 130, 83]
    blue = [67, 84, 106]
    rope = [134, 110, 78]
    colors = [rope, [157, 130, 91], [45, 58, 75], blue, [73, 92, 116],
              blue, [149, 120, 77], brass, [52, 65, 84], blue, [50, 63, 84],
              brass, [178, 143, 89], [93, 73, 48]]
    stops = [0, 3, 6, 13, 24, 30, 33, 35, 38, 45, 53, 56, 60, 63]
    trim = np.column_stack([np.interp(np.arange(64), stops, channel)
                            for channel in zip(*colors)])
    sheet = np.vstack(([iron] * 64, [brass] * 64, trim, [rope] * 64))
    sheet = np.tile(sheet[:, None], (1, 192, 1))
    rng = np.random.default_rng(246)
    sheet[128:192] *= rng.normal(1., .042, (64, 192, 1))
    return Image.fromarray(sheet.astype('uint8'))


def _strip(mesh, first, second, material, reverse=True):
    start, end = (material + np.array([.02, .98])) / 4
    uv = [(.01, start), (.99, start), (.99, end), (.01, end)]
    for i in range(len(first) - 1):
        mesh.face([first[i], first[i + 1], second[i + 1], second[i]],
                  uv, reverse)


def _pipe(mesh, path, radius, material, guide=_Y):
    points = np.asarray(path)
    axis = _unit(np.gradient(points, axis=0))
    left = _unit(np.cross(guide, axis))
    up = np.cross(left, axis)
    angle = np.linspace(0, math.tau, 7)[:, None, None]
    rings = points + radius * (np.cos(angle) * left + np.sin(angle) * up)
    for first, second in zip(rings, rings[1:]):
        _strip(mesh, first, second, material)


def _valance(mesh, sign, x):
    """Pull four scallops across the straight rail between each pair of ribs."""
    t = np.linspace(0., 1., 65)
    bow = np.sin(math.pi * t)
    wave = abs(np.sin(2 * math.tau * t))
    edge = np.array([0., .25, .388, .5, .629, .75, 1.])
    z = np.interp(t, edge, [2.3, 2.174, 2.129, 2.122, 2.128, 2.174, 2.3])
    y = np.interp(t, edge, [1.75, 1.951, 2.02, 2.029, 2.02, 1.951, 1.75])
    hem, _ = _fold(np.column_stack((x + 4 * t, -y, sign * z)))
    outside = np.array([0., 0., sign])
    # The iron rail is straight while the canvas curves back between ribs.
    bottom = -1.645 - .125 * bow + (.174 - .04 * bow) * wave
    pleat = np.sin(8 * math.tau * t) * wave
    lower = np.column_stack((x + 4 * t, bottom, sign * (2.4 + .06 * wave)))
    welt = hem + .027 * outside - .022 * _Y
    roll = .68 * welt + .32 * lower
    roll[:, 2] = sign * (2.398 + .038 * wave + .027 * pleat)
    turn = lower + (.015 + .017 * pleat)[:, None] * outside
    turn[:, 1] -= np.minimum(.115, .49 * (bottom - welt[:, 1]))
    shade = .96 + .04 * pleat - .14 * (1 - wave)**2
    _ribbon(mesh, [welt, roll, turn, lower], [0., .25, .49, 1.], sign, shade)


def _ribbon(mesh, rows, levels, sign, shade):
    """Round the cloth over the rail without a seam at every bend."""
    points = np.vstack(rows)
    width = len(rows[0])
    cells = np.arange(len(points)).reshape(-1, width)[:-1, :-1]
    pattern = np.array([[0, width + 1, 1], [0, width, width + 1]])
    faces = (cells[..., None, None] + pattern).reshape(-1, 3)
    if sign < 0:
        faces = faces[:, ::-1]
    normals = _normals(points, faces)
    u = np.linspace(.01, .99, width)
    v = (_BLUE + .02 + .96 * np.array(levels)) / 4
    uv = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    shade = np.tile(shade, len(rows))
    mesh.tris.extend(faces + len(mesh.verts))
    mesh.verts.extend((p, n, (s, s, s, 1.), tex)
                      for p, n, s, tex in zip(points, normals, shade, uv))


def _sample_path(path, count):
    parts = [np.linspace(a, b, count, endpoint=False)
             for a, b in zip(path, path[1:])]
    return np.vstack(parts + [path[-1:]])


def _cap(mesh):
    """Lash each tent rib from the crown to the original anchor."""
    for angle in np.linspace(-math.pi / 2, math.pi / 2, 7):
        x = -9 - math.cos(angle) * np.array([.774, 2.167, 3.132, 3.476])
        z = math.sin(angle) * np.array([.57, 1.592, 2.299, 2.549])
        rib = np.column_stack((x, [-3.931, -3.159, -1.751, -.15], z))
        line, _ = _fold(rib)
        _pipe(mesh, line, .034, _CORD)
        _pipe(mesh, [line[-1] - .13 * _Y, line[-1]], .05, _GOLD, _X)
    arc = np.linspace(-math.pi / 2, math.pi / 2, 7)
    x = -9 - 3.132 * np.cos(arc)
    z = 2.299 * np.sin(arc)
    arc = np.column_stack((x, np.full_like(x, -1.751), z))
    points = _sample_path(arc, 8)
    outward = _unit((points + [9, 0, 0]) * [.56, 0., 1.])
    top, _ = _fold(points - .083 * _Y)
    lower, _ = _fold(points + .105 * _Y)
    top += .011 * outward
    lower += .059 * outward
    _ribbon(mesh, [top, lower], [0., 1.], 1, np.ones(len(top)))


def _support(mesh, x, sign):
    anchor = np.array([x, 0., sign * 2.3])
    for height in (.38, 1.37):
        for offset, radius, metal in [(-.055, .092, _GOLD),
                                      (0., .084, _IRON),
                                      (.055, .092, _GOLD)]:
            top = anchor - (height + offset) * _Y
            _pipe(mesh, [top, top + .056 * _Y], radius, metal, _X)
    # Bend a single brace through the post so the two arms share a joint.
    brace = np.array([[-.65, -1.7, 0.], [-.39, -1.57, 0.], [-.17, -1.44, 0.],
                      [0., -1.23, 0.], [.17, -1.44, 0.], [.39, -1.57, 0.],
                      [.65, -1.7, 0.]])
    _pipe(mesh, anchor + brace, .036, _IRON, np.array([0., 0., 1.]))


def fittings():
    """Follow both eaves and bind the rising sail to the last rib."""
    mesh = bastok_arch.Mesh()
    _cap(mesh)
    for sign in (-1, 1):
        for x in (-9, -5, -1, 3):
            _valance(mesh, sign, x)
        for x in (-3, 5):
            _support(mesh, x, sign)
        sheet = np.array([[7., -1.75, 2.3], [8., -2.546, 1.908],
                          [9., -3.054, 1.596], [10., -3.48, 1.085],
                          [11., -3.934, .575], [13., -4.07, 0.]])
        sheet *= [1., 1., sign]
        points = _sample_path(sheet, 6)
        rim, _ = _fold(points)
        lip = rim + [0., .077, .033 * sign]
        _ribbon(mesh, [rim, lip], [0., 1.], sign, np.ones(len(lip)))
        _pipe(mesh, rim, .029, _CORD)
        _pipe(mesh, lip, .019, _GOLD)
    return mesh


def awnings(objects, models, textures):
    """Return the canvas and its hardware in Port Jeuno world coordinates."""
    tents = [item for item in objects if item['name'] == 'tento']
    if not tents:
        raise ValueError('No Port Jeuno arcades')
    source = models.get('tento', {}).get('subs', ())
    parts = {}
    for name, key in _SOURCE.items():
        sub = next((s for s in source if s['mesh_hash'] == key and
                    s['tex_key'] == ('model', name) and s['flags'] == 0x2000),
                   None)
        if not sub:
            raise ValueError(f'Unexpected arcade mesh {name}')
        if name in ('c', 'i'):
            if sub['tex_key'] not in textures:
                raise ValueError(f'Missing canvas {name}')
            _, width, height, rgba = textures[sub['tex_key']]
            sheet = Image.frombytes('RGBA', (width, height), rgba)
            parts['sail_' + name] = cloth(sub), sheet.convert('RGB')
    parts['piping'] = fittings(), _binding()
    result = []
    for name, (local, image) in parts.items():
        placed = bastok_arch.Mesh()
        for item in tents:
            san_arch.place(placed, local, item)
        part = placed.primitive(name, image, divisor=1)
        part['double_sided'] = True
        result.append(part)
    return result
