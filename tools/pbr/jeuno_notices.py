"""Fit Lower Jeuno's painted notices and door grilles to the street walls."""

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch


# Only the decal draws use the paper islands on these shared sheets.
_WALLS = {
    'block01': {'door': 0xc69515ca015bd67e, 'ura_01': 0xe2e43439d537c81f},
    'block01b': {'ura_01': 0xed39dbe4b9147eb6},
    'block02': {'door': 0xe50dbaaa83d4c8f1, 'stone01': 0x0eca8208ef47cb73,
                'ura_01': 0x977286495e136495},
    'block02b': {'door': 0xfc9893aab64b0199, 'stone01': 0xafa9ad1940fa3077,
                 'ura_01': 0x472e846baaf29bad},
    'block03': {'door': 0x541e9c47a155cc20, 'stone01': 0xadd66f4377a3642d,
                'ura_01': 0xe9159b4e02cb1cb6},
    'block04': {'door': 0x887a61b7bb7850f3, 'stone01': 0xb9c8fccb2df48b0d,
                'ura_01': 0x9ff066bbec040c7b},
    'gete01': {'door': 0x5ef2e90506818f34, 'stone01': 0x48d780ed634c0563,
               'ura_01': 0x0029467093a0e6c4},
    'gete01a': {'stone01': 0xcea8030dc8a16d31, 'ura_01': 0x35a5212dc0803735},
    'hasira00a': {'stone01': 0x8c4f300afbedfe1e, 'door': 0xd2488dace9e6646b},
    'hasira01': {'stone01': 0x8c4f300afbedfe1e, 'door': 0xd2488dace9e6646b},
}
_SHEETS = {
    'door': (0x85b8dbbec5a66f58, 128, 256),
    'stone01': (0x881ff7957ae6fb8c, 256, 256),
    'ura_01': (0x15f0ce8619f0c282, 128, 256),
    'box': (0x99f218d0c7b65558, 256, 128),
    'stone02': (0x4b866f9bef69e991, 256, 256),
}
# Leave the torn edges on the original alpha layer. Each crop ends with its
# depth. The colored posters need extra clearance for the game's depth bias.
_PAPERS = {
    'door': [(42, 130, 62, 158, .022), (109, 116, 127, 127, .022)],
    'stone01': [(199, 172, 226, 189, .008), (235, 163, 253, 188, .008),
                (189, 229, 202, 247, .008), (181, 230, 195, 252, .016),
                (222, 229, 237, 245, .008), (208, 226, 223, 243, .016),
                (234, 230, 247, 248, .016)],
    'ura_01': [(23, 130, 38, 158, .008), (65, 105, 73, 126, .008)],
    'box': [(210, 84, 238, 114, .008)],
}
_TILE = 32
_SCALE = 6
_ATLAS = (_TILE * 4, _TILE * 3)
_UV = ((.025, .025), (.475, .025), (.475, .475), (.025, .475))


def _sheet(textures, name):
    item = textures.get(('model', name))
    if not item or item[:3] != _SHEETS[name]:
        raise ValueError(f'Unexpected Lower Jeuno texture {name}')
    return Image.frombytes('RGBA', item[1:3], item[3])


def _print(tile, colored):
    """Ease between adjacent texels so ink cannot ring onto the paper."""
    pixels = tile.astype(float)
    for _ in range(2):
        n = len(pixels)
        pos = (np.arange(_SCALE * n) + .5) / _SCALE - .5
        pos = np.clip(pos, 0, n - 1)
        start = pos.astype(int)
        end = np.minimum(start + 1, n - 1)
        t = (pos - start)[:, None, None]
        blend = t * t * (3 - 2 * t)
        if not colored:
            blend *= blend * (3 - 2 * blend)
        pixels = pixels[start] + blend * (pixels[end] - pixels[start])
        pixels = pixels.swapaxes(0, 1)
    light = pixels @ [.299, .587, .114]
    if colored:
        tone = np.interp(light, (0, 52, 90, 124, 153, 220, 255),
                         (0, 55, 79, 132, 195, 226, 255))
    else:
        pivot = np.clip(np.median(tile @ [.299, .587, .114]), 125, 163)
        tone = np.interp(light, (0, 42, pivot - 24, pivot + 22, 228, 255),
                         (0, 38, pivot * .61, pivot + 49, 228, 255))
    rgb = pixels * (tone / np.maximum(1., light))[..., None]
    return Image.fromarray(np.clip(rgb + .5, 0, 255).astype(np.uint8))


def _atlas(textures):
    """Give each sheet its own margin so filtering cannot pick up the wall."""
    image = Image.new('RGB', tuple(s * _SCALE for s in _ATLAS))
    shifts = {}
    for name, boxes in _PAPERS.items():
        source = _sheet(textures, name)
        for j, (l, t, r, b, _) in enumerate(boxes):
            y, x = divmod(len(shifts), 4)
            tile = source.crop((l, t, r, b))
            if name != 'box' and tile.getchannel('A').getextrema()[0] < 64:
                raise ValueError(f'Unexpected cutout on {name} notice {j}')
            rgb = np.asarray(tile.convert('RGB'))
            tile = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), 'edge')
            patch = _print(tile, name == 'door')
            origin = np.array([x, y]) * _TILE
            image.paste(patch, tuple(origin * _SCALE))
            shifts[name, j] = origin + 1 - [l, t]
    return image, shifts


def _sub(models, name, sheet, key, flags=0):
    for sub in models.get(name, {}).get('subs', ()):
        if (sub['mesh_hash'] == key and sub['flags'] == flags and
                sub['tex_key'] == ('model', sheet)):
            return sub
    raise ValueError(f'Unexpected {name} mesh for {sheet} in Lower Jeuno')


def _walls(sub):
    """The decal strips restart on each new plane."""
    first = 0
    tris = sub['tris']
    for i in range(1, len(tris)):
        if set(tris[i]).isdisjoint(tris[i - 1]):
            yield np.array(tris[first:i])
            first = i
    yield np.array(tris[first:])


def _paper(mesh, points, uv, normal, depth):
    """Turn up the lower edge and return the sides to the wall."""
    reverse = np.cross(points[1] - points[0], points[2] - points[0]) @ normal
    up = normal * depth
    seam = .88 * points[[3, 2]] + .12 * points[:2]
    fold = .88 * uv[[3, 2]] + .12 * uv[:2]
    lip = points[[3, 2]] + (depth + .006) * normal
    top = points[:2] + up
    for a, b, c, d, tone in ((top, seam + up, uv[:2], fold, 1.),
                             (seam + up, lip, fold, uv[[3, 2]], .95)):
        mesh.face([a[0], a[1], b[1], b[0]], [c[0], c[1], d[1], d[0]],
                  reverse > 0, tone)
    rim = np.vstack((top, seam[1] + up, lip[::-1], seam[0] + up))
    bed = np.vstack((points[:2], seam[1], points[[2, 3]], seam[0]))
    tex = np.vstack((uv[:2], fold[1], uv[2:], fold[0]))
    inner = tex + .05 * (uv.mean(axis=0) - tex)
    for i in range(len(rim)):
        mesh.face([rim[i - 1], rim[i], bed[i], bed[i - 1]],
                  [tex[i - 1], tex[i], inner[i], inner[i - 1]],
                  reverse < 0, .42)


def _posters(mesh, sub, sheet, shifts):
    """Follow the source triangles even when one sheet spans a UV seam."""
    size = np.array(_SHEETS[sheet][1:])
    verts = sub['verts']
    coords = np.array([v[3] for v in verts]) * size
    positions = np.array([v[0] for v in verts])
    for faces in _walls(sub):
        p = positions[faces]
        a, b, c = p[0]
        normal = np.cross(c - a, b - a)
        normal /= np.linalg.norm(normal)
        uv = coords[faces]
        basis = np.linalg.inv(np.dstack((uv, np.ones(uv.shape[:2]))))
        for j, (l, t, r, d, depth) in enumerate(_PAPERS[sheet]):
            box = np.array([[l, t], [r, t], [r, d], [l, d]])
            for offset in ((0, 0), (1, 0), (0, 1), (1, 1)):
                corners = box + size * offset
                weights = np.c_[corners, np.ones(4)] @ basis
                margin = weights.min(axis=2)
                if margin.max(axis=0).min() < -1e-5:
                    continue
                pick = margin.argmax(axis=0)
                points = (weights @ p)[pick, np.arange(4)]
                tex = (box + shifts[sheet, j]) / _ATLAS
                _paper(mesh, points, tex, normal, depth)


def _molding(mesh, outline, profile):
    """All openings share their outer edges. Cut each bevel inward."""
    path = np.asarray(outline)
    edges = np.roll(path, -1, axis=0) - path
    side = edges[:, ::-1] * [-1, 1] / np.linalg.norm(edges, axis=1)[:, None]
    mid = .5 * (side + np.roll(side, 1, axis=0))
    cut = mid / np.sum(mid * mid, axis=1)[:, None]
    rings = [np.c_[path + u * cut, np.full(len(path), -z)]
             for u, z, _ in profile]
    for a, b, (_, _, shade) in zip(rings, rings[1:], profile):
        for i in range(len(path)):
            mesh.face([a[i - 1], a[i], b[i], b[i - 1]], _UV, False, shade)


def _opening(mesh, points, x=1, y=1, width=.017):
    path = np.asarray(points) * [.0302 * x, .03125 * y]
    side = np.roll(path, -1, axis=0)
    area = (path[:, 0] * side[:, 1] - path[:, 1] * side[:, 0]).sum()
    if area < 0:
        path = path[::-1]
    _molding(mesh, path, [(0., .052, .97), (.009, .048, .64),
                          (width, .008, 0.)])


def _grille():
    """Trace the paired scrolls, eyes and diamonds in the stone02 inset."""
    mesh = bastok_arch.Mesh()
    base = [(-.23, -.782), (.23, -.782), (.23, .782), (-.23, .782)]
    # Keep the painted backing in the recesses between the metal scrolls.
    uv = np.array([(45, 12), (60, 12), (60, 62), (45, 62)]) / 64
    mesh.face(np.c_[base, np.full(4, -.006)], uv, False, .63)
    frame = [(-.251, -.80575), (.251, -.80575), (.251, .80575), (-.251, .80575)]
    _molding(mesh, frame, [(0., 0., .81), (.009, .056, .97),
                           (.017, .059, .82), (.0245, .052, 0.)])
    # Positions are in source texels relative to the center of the grille.
    a, b, c, d = (0, 8), (3.75, 4), (7.5, 0), (7.5, 8)
    e, eye, f = (0, 13.3), (1.5, 14.8), (7.5, 14.5)
    g, h = (3.75, 20), (7.5, 25)
    lower = [eye, (2.6, 12.8), (4.3, 11.8), (6.35, 12.25), f]
    upper = [f, (6.64, 16.61), (5.2, 17.6), (3.45, 17.46), (2.2, 16.5), eye]
    stem = [f, (6.18, 15.75), (4.82, 16.09), (3.52, 15.57), (3.02, 14.48)]
    bud = [(4.17, 13.59), (5.03, 13.18), (5.84, 13.94),
           (5.17, 14.89), (4.36, 14.62)]
    # Wind around the bud and return along the same stem. The bevels
    # meet at the crest without crossing inside the curl.
    scroll = stem + bud[:1] + bud[::-1] + stem[::-1]
    for y in (-1, 1):
        tip = (0, 25) if y < 0 else (0, 22.5)
        corner = [g, h, tip] if y < 0 else [g, h, (0, 25), tip]
        _opening(mesh, [(0, 0), b, a, (-3.75, 4)], y=y)
        _opening(mesh, [e, eye, (0, 16.3), (-1.5, 14.8)], y=y)
        _opening(mesh, [(0, 16.3), g, tip, (-3.75, 20)], y=y)
        for x in (-1, 1):
            for cell in ([b, c, d], [a, b, d] + lower[::-1] + [e],
                         upper[2:] + [(0, 16.3), g], corner):
                _opening(mesh, cell, x, y)
            for cell in (lower[:-1] + scroll + upper[1:-1], bud,
                         [h, g] + upper[2::-1]):
                _opening(mesh, cell, x, y, .012)
    for x in (-1, 1):
        _opening(mesh, [(0, 0), (3.75, -4), c, b], x=x)
        center = np.array([x * .11325, 0., -.006])
        rim = center + np.array([[0., -.055, 0.], [.049, 0., 0.],
                                 [0., .055, 0.], [-.049, 0., 0.]])
        for i in range(4):
            mesh.face([rim[i - 1], rim[i], center - [0., 0., .032]],
                      _UV[:3], False, .84)
    return mesh


def _frame(mesh):
    path = [(-.287, -.311), (.285, -.311), (.285, .381), (-.287, .381)]
    _molding(mesh, path, [(0., .059, .67), (.012, .098, .97),
                          (.023, .101, .54), (.032, .092, .94),
                          (.042, .094, .64), (.05, .065, 0.)])


def _local(name, models, shifts):
    pages, trim = bastok_arch.Mesh(), bastok_arch.Mesh()
    for sheet, key in _WALLS.get(name, {}).items():
        sub = _sub(models, name, sheet, key, 0x8000)
        _posters(pages, sub, sheet, shifts)
    if name == 'bord01':
        sub = _sub(models, name, 'box', 0xd684c6659e4463bd)
        # Only the recessed face uses the printed part of the board.
        face = dict(verts=sub['verts'], tris=sub['tris'][6:8])
        _posters(pages, face, 'box', shifts)
        _frame(trim)
    if name == 'iriguti':
        _sub(models, name, 'stone02', 0x9ccbe2d340fe184d)
        grille = _grille()
        for x in (-1.595, 1.594):
            anchor = dict(pos=(x, -2.1, .001), rot=(0., 0., 0.),
                          scale=(1., 1., 1.))
            san_arch.place(trim, grille, anchor)
    return pages, trim


def notices(number, objects, models, textures):
    """Fit paper, plaque frames and matched grilles to Lower Jeuno."""
    if number != 245:
        raise ValueError('Expected Lower Jeuno')
    image, shifts = _atlas(textures)
    patina = _sheet(textures, 'stone02').crop((160, 184, 224, 248))
    paper, metal = bastok_arch.Mesh(), bastok_arch.Mesh()
    local = {}
    for obj in objects:
        name = obj['name']
        if name not in _WALLS and name not in ('bord01', 'iriguti'):
            continue
        if name not in local:
            local[name] = _local(name, models, shifts)
        pages, trim = local[name]
        if pages.tris:
            san_arch.place(paper, pages, obj)
        if trim.tris:
            san_arch.place(metal, trim, obj)
    parts = []
    if paper.tris:
        parts.append(paper.primitive('jeuno_notices', image, divisor=1))
    if metal.tris:
        part = metal.primitive('jeuno_filigree', patina, divisor=1)
        part.update(metallic=.09, roughness=.79)
        parts.append(part)
    if not parts:
        raise ValueError('No notice or grille placements in Lower Jeuno')
    return parts
