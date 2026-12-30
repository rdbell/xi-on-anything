"""Fit weathered coping and bronze post caps to Port Jeuno's seawall."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import geometry
from pbr import san_arch

_WALLS = {
    'way01': 0x4e02e1821541444e,
    'way04': 0x9f2a2f6f2699dd6d,
    'way05': 0x0e14bb57733d6587,
    'way06': 0x82b899fea00dfea0,
    'gawa01': 0x6b65b5380f79b8d5,
}
_LIMESTONE = 0xba4785bf70f1d3ff
_SLOPE = 0x9fa48b36e91d89bc
_POST = 0xd588ca3f7d3e6849
_X, _DOWN, _Z = np.eye(3)
_PATINA = [(.02, .02), (.98, .02), (.98, .48), (.02, .48)]
_BRASS = [(u, v + .5) for u, v in _PATINA]


def _carve(stone):
    """Reserve the wave for the sloped blocks above the terminal."""
    y, x = np.mgrid[:128, :256]
    phase = math.pi * x / 48
    height = abs(y - 43)
    wave = abs(height - 14 * abs(np.sin(phase)))
    diamond = abs(np.cos(phase)) * 15 + height
    line = np.minimum(wave, abs(diamond - 6))
    line = np.minimum(line, abs(height - 22))
    groove = np.clip(1. - (line - 1.) / 2.5, 0., 1.)
    lip = 1. - .18 * np.clip((y - 104) / 14., 0., 1.)
    lip -= .25 * np.clip((4. - abs(y - 98)) / 3., 0., 1.)
    relief = lip - .23 * groove + .4 * np.gradient(groove, axis=0)
    tones = np.vstack((lip, relief))
    sheet = np.vstack((stone, stone)) * tones[..., None]
    return Image.fromarray(np.clip(sheet, 0, 255).astype('uint8'))


def _sheets(textures):
    tile = textures.get(('model', 'm'))
    if not tile or tile[:3] != (_LIMESTONE, 256, 128):
        raise ValueError('Missing Port Jeuno limestone')
    _, width, height, raw = tile
    stone = Image.frombytes('RGBA', (width, height), raw).convert('RGB')
    stone = np.asarray(stone, dtype=float)
    grain = stone.mean(2, keepdims=True) / 120.
    bronze = np.vstack((grain * [108, 117, 106], grain * [176, 145, 101]))
    metal = Image.fromarray(np.clip(bronze, 0, 255).astype('uint8'))
    return _carve(stone), metal


def _coping(mesh, start, end, front, rise):
    """Keep a narrow mortar joint between the chamfered ends."""
    profile = np.array([(-.55, .015 - rise), (-.55, -.038 - rise),
                        (-.51, -.076 - rise), (-.025, -.076 - .08 * rise),
                        (.065, -.038), (.088, -.006), (.088, .095),
                        (.051, .134), (-.018, .155), (-.51, .085 - rise)])
    section = profile[:, :1] * _Z + profile[:, 1:] * _DOWN
    center = section.mean(0)
    inset = center + .94 * (section - center)
    count = max(1, round((end - start) / 1.35))
    cuts = np.linspace(start, end, count + 1)
    origin = front * _Z - 1.2 * _DOWN
    v = np.array([.025, .07, .11, .56, .66, .71, .85, .9, .94, .98])
    v = (v + bool(rise)) / 2
    for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
        a = origin + left * _X
        b = origin + right * _X
        rings = [a + .004 * _X + inset, a + .021 * _X + section,
                 b - .021 * _X + section, b - .004 * _X + inset]
        u = np.array([.02, .03, .76, .77]) + .1875 * (i % 2)
        mesh.loft(rings, u, v, 1. - .028 * (i * 3 % 5))


def _wall(sub, rise=0.):
    """Trace only edges shared by the parapet and its original top."""
    points = geometry.triangles(sub)[:, :, :3]
    level = abs(points[:, :, 1] + 1.2) < .003
    front = points[level, 2].max()
    edge = level & (abs(points[:, :, 2] - front) < .004)
    pairs = edge & (edge.sum(1) == 2)[:, None]
    spans = np.sort(points[pairs, 0].reshape(-1, 2), axis=1)
    mesh = bastok_arch.Mesh()
    for start, end in np.unique(spans, axis=0):
        _coping(mesh, start, end, front, rise)
    return mesh


def _cap(mesh):
    """Follow the taper of the stone neck and turn the lip out over it."""
    outline = np.array([[-.78, -1], [.78, -1], [1, -.78], [1, .78],
                        [.78, 1], [-.78, 1], [-1, .78], [-1, -.78]])
    axes = outline[:, :1] * _X + outline[:, 1:] * _Z
    ring = axes * .27 - 1.22 * _DOWN
    for height, radius, uv in [
            (1.236, .338, _PATINA), (1.265, .36, _BRASS),
            (1.322, .36, _PATINA), (1.341, .344, _BRASS),
            (1.407, .253, _PATINA), (1.45, .237, _BRASS),
            (1.47, .246, _PATINA), (1.492, .246, _BRASS),
            (1.59, .219, _PATINA), (1.616, .201, _BRASS),
            (1.638, .155, _PATINA)]:
        upper = axes * radius - height * _DOWN
        for j in range(len(ring)):
            mesh.face([ring[j - 1], ring[j], upper[j], upper[j - 1]],
                      uv, True)
        ring = upper
    mesh.face(ring, .2 * outline + [.5, .25], True)


def _rose(mesh):
    """Set a faceted compass rose in the recessed face of the post."""
    center = .301 * _Z - .928 * _DOWN
    angle = np.arange(16) * math.pi / 8
    axes = np.outer(np.cos(angle), _X) + np.outer(np.sin(angle), _DOWN)
    ring = center + .19 * axes - .006 * _Z
    for radius, depth, uv in [(.19, .024, _PATINA), (.173, .04, _BRASS),
                              (.15, .04, _BRASS), (.136, .024, _PATINA)]:
        lip = center + radius * axes + depth * _Z
        for i in range(len(ring)):
            mesh.face([ring[i - 1], ring[i], lip[i], lip[i - 1]], uv, True)
        ring = lip
    mesh.face(ring, axes[:, :2] * .2 + [.5, .25], True, .64)
    star = np.tile([.153, .054, .106, .054], 4)
    rim = center + star[:, None] * axes + .022 * _Z
    for i in range(len(rim)):
        mesh.face([rim[i - 1], rim[i], center + .096 * _Z], _BRASS[:3],
                  True, .8 if i % 2 else 1.)


def _source(models, name, sheet, key):
    for sub in models.get(name, {}).get('subs', ()):
        if (sub['mesh_hash'] == key and sub['tex_key'] == ('model', sheet)
                and not sub['flags']):
            return sub
    raise ValueError(f'Unexpected quay mesh {name} on {sheet}')


def quay(objects, models, textures):
    """Return the stone and metal primitives for the Port Jeuno zone mesh."""
    walls = {name: _wall(_source(models, name, 'a', key))
             for name, key in _WALLS.items()}
    slope = _wall(_source(models, 'gawa01', 'm', _SLOPE), .30)
    _source(models, 'saku3', 'e', _POST)
    post = bastok_arch.Mesh()
    _cap(post)
    _rose(post)
    stone, metal = bastok_arch.Mesh(), bastok_arch.Mesh()
    for item in objects:
        name = item['name']
        if name in walls:
            san_arch.place(stone, walls[name], item)
            if name == 'gawa01':
                san_arch.place(stone, slope, item)
        elif name == 'saku3':
            san_arch.place(metal, post, item)
    if not stone.tris or not metal.tris:
        raise ValueError('Missing Port Jeuno parapet or posts')
    limestone, bronze = _sheets(textures)
    caps = metal.primitive('quay_bronze', bronze, divisor=1)
    caps.update(metallic=.31, roughness=.63)
    return [stone.primitive('quay_stone', limestone, divisor=1), caps]
