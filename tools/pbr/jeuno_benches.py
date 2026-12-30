"""Fit timber slats and iron straps to the low benches in Ru'Lude Gardens."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_SEAT = 0xf77a18cfd16b0e24
_SHEET = ('model', 'map13')
_X, _DOWN, _Z = np.eye(3)
_IRON = ((.02, .02), (.48, .02), (.48, .98), (.02, .98))
_BRASS = tuple((u + .5, v) for u, v in _IRON)


def _oak(textures):
    """Keep the four painted boards. Exclude the straps at either end."""
    key, width, height, rgba = textures.get(_SHEET, (None,) * 4)
    if (key, width, height) != (0x10bff5675aaa2c73, 256, 256):
        raise ValueError('Unexpected bench texture')
    sheet = Image.frombytes('RGBA', (width, height), rgba).convert('RGB')
    grain = []
    rng = np.random.default_rng(243)
    y, x = np.mgrid[:48, :768]
    for row in (214, 224, 234, 244):
        wood = sheet.crop((15, row, 113, row + 7)).resize((768, 48))
        fibers = Image.fromarray(rng.normal(0., .08, (48, 34)).astype('f'))
        wave = y + 1.7 * np.sin(x * .019 + row + .08 * y)
        knot = ((x - rng.integers(90, 678)) / 31)**2
        knot += ((y - rng.integers(10, 38)) / 8)**2
        wave += 6 * np.exp(-knot)
        tone = (1. + np.asarray(fibers.resize(wood.size)) +
                .074 * np.sin(wave * 1.32) - .26 * np.exp(-3 * knot) +
                rng.normal(0., .036, x.shape))
        grain.append(np.asarray(wood) * tone[..., None] * [1.09, .99, .91])
    return Image.fromarray(np.clip(np.vstack(grain), 0, 255).astype('uint8'))


def _metal():
    y, x = np.mgrid[:64, :64]
    patina = np.random.default_rng(11).normal(.92, .063, x.shape)
    patina += .08 * np.sin(.28 * x + .17 * y)
    patina += .32 * np.exp(-((abs(x - 31.5) - 26) / 3)**2)
    tone = patina[..., None]
    sheet = np.hstack((tone * [69, 67, 62], tone * [182, 141, 85]))
    return Image.fromarray(np.clip(sheet, 0, 255).astype('uint8'))


def _board(mesh, outline, bottom, top, row, seat=False):
    """Miter the bevels where the outer slats meet the clipped corners."""
    path = np.array([(x, 0., z) for x, z in outline])
    side = np.cross(np.roll(path, -1, axis=0) - path, _DOWN)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    mid = .5 * (side + np.roll(side, 1, axis=0))
    inset = mid / np.sum(mid**2, axis=1, keepdims=True)
    low, high = (row + np.array([.05, .95])) / 4
    bevel = .011 if seat else .006
    profile = [(bottom, bevel, low), (bottom + bevel, 0., low + .02),
               (top - bevel, 0., high - .02), (top, bevel, high)]
    rings = [path + cut * inset - h * _DOWN for h, cut, _ in profile]
    for j, (a, b) in enumerate(zip(rings, rings[1:])):
        v, w = profile[j][2], profile[j + 1][2]
        shade = (.54, .94, .84)[j] if seat else (.4, .85, .41)[j]
        for i in range(len(path)):
            face = [a[i - 1], a[i], b[i], b[i - 1]]
            axis = 0 if abs(a[i, 0] - a[i - 1, 0]) > .15 else 2
            uv = [(.5 + p[axis] / 3.1, t) for p, t in zip(face, (v, v, w, w))]
            mesh.face(face, uv, True, shade)
    if seat:
        start, end = path[:, 2].min(), path[:, 2].max()
        for rim, up in ((rings[0], False), (rings[-1], True)):
            scale = (high - low) / (end - start)
            uv = [(.5 + x / 3.1, low + scale * (z - start)) for x, _, z in rim]
            mesh.face(rim, uv, up, 1. if up else .52)


def _timber():
    mesh = bastok_arch.Mesh()
    outer = [(-1.401, -.308), (1.401, -.308), (1.503, -.206),
             (1.503, -.163), (-1.503, -.163), (-1.503, -.206)]
    inner = [(-1.503, -.151), (1.503, -.151), (1.503, -.006), (-1.503, -.006)]
    for row, outline in enumerate((outer, inner, np.negative(inner),
                                   np.negative(outer))):
        _board(mesh, outline, .335, .456, row, seat=True)
    # Shade the original seat where it closes the gaps between boards.
    for z in (-.157, 0., .157):
        seam = np.array([[-1.5, -.441, z - .006], [1.5, -.441, z - .006],
                         [1.5, -.441, z + .006], [-1.5, -.441, z + .006]])
        mesh.face(seam, [(.03, .1), (.97, .1), (.97, .12), (.03, .12)],
                  True, .27)
    base = [(-1.273, -.211), (1.273, -.211), (1.273, .211), (-1.273, .211)]
    for i in range(3):
        _board(mesh, base, .114 * i, .114 * (i + 1), 3 - i)
    return mesh


def _rivet(mesh, center, normal):
    """Seat a low brass dome in the strap."""
    angles = np.arange(8) * math.tau / 8
    across = np.cross(normal, _X)
    axes = np.outer(np.cos(angles), _X) + np.outer(np.sin(angles), across)
    rim = center + .031 * axes - .002 * normal
    crown = center + .021 * axes + .009 * normal
    tip = center + .014 * normal
    for i in range(8):
        mesh.face([rim[i - 1], rim[i], crown[i], crown[i - 1]], _BRASS, True)
        mesh.face([crown[i - 1], crown[i], tip], _BRASS[:3], True)


def _straps():
    """Bend each strap over the seat and tuck it under the overhang."""
    mesh = bastok_arch.Mesh()
    # Height, distance from the center and half width at each bend.
    half = [(0., .228, .078), (.048, .228, .078), (.066, .223, .055),
            (.271, .223, .055), (.29, .23, .076), (.322, .23, .076),
            (.326, .303, .058), (.344, .321, .058), (.444, .321, .058),
            (.466, .299, .058)]
    path = [(h, -z, w) for h, z, w in half] + half[::-1]
    for x in (-1.19, 1.19):
        rows = []
        for h, z, width in path:
            center = np.array([x, -h, z])
            inward = .015 * (_DOWN if h == .466 else -np.sign(z) * _Z)
            rows.append([center - width * _X + inward,
                         center - (width - .012) * _X,
                         center + (width - .012) * _X,
                         center + width * _X + inward])
        for a, b in zip(rows, rows[1:]):
            for i in range(3):
                mesh.face([a[i], a[i + 1], b[i + 1], b[i]], _IRON, True)
        for z in (-.2355, -.0785, .0785, .2355):
            _rivet(mesh, np.array([x, -.466, z]), -_DOWN)
        for sign in (-1, 1):
            for h, z in ((.101, .223), (.232, .223), (.394, .321)):
                _rivet(mesh, np.array([x, -h, sign * z]), sign * _Z)
    return mesh


def benches(objects, models, textures):
    """Place the slats and cast hardware on each surveyed garden bench."""
    subs = models.get('isu', {}).get('subs', ())
    if not any(s['mesh_hash'] == _SEAT and s['tex_key'] == _SHEET and
               not s['flags'] for s in subs):
        raise ValueError('Unexpected garden bench mesh')
    wood, iron = bastok_arch.Mesh(), bastok_arch.Mesh()
    boards, straps = _timber(), _straps()
    for item in objects:
        if item['name'] == 'isu':
            san_arch.place(wood, boards, item)
            san_arch.place(iron, straps, item)
    if not wood.tris:
        raise ValueError('Missing garden bench placements')
    seat = wood.primitive('bench_oak', _oak(textures), divisor=1)
    metal = iron.primitive('bench_straps', _metal(), divisor=1)
    metal.update(metallic=.48, roughness=.51)
    return [seat, metal]
