"""Fit stone caps and ironwork to Upper Jeuno's ropes and parapets."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_X, _DOWN, _Z = np.eye(3)
_SQUARE = np.array([(-1, -.87), (-.87, -1), (.87, -1), (1, -.87),
                    (1, .87), (.87, 1), (-.87, 1), (-1, .87)])
_ANGLES = math.tau * np.arange(8) / 8
_ROUND = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_DIAMOND = np.array([(1, 0), (0, 1.65), (-1, 0), (0, -1.65)])
_SURVEY = {
    'saku': [('komono_1', 0xd6d5ade471d5007c),
             ('stone_wh', 0x8352b9bfc6dbb71f),
             ('stone_gr', 0x9aea89f2a18d8dc8)],
    'tesuri01': [('stone_bl', 0x3c84d344a62e99b3)],
    'tesuri02': [('stone_bl', 0xc078730ac3c99728)],
    'way08': [('stone_gr', 0x1f9a226156d76049)],
    'way13': [('stone_gr', 0x5174cdff757ffb6)],
}


def _mould(mesh, center, axis, profile, section=_SQUARE):
    """Sweep a bevelled section. The first ring faces back along the axis."""
    across = _X if axis[0] == 0 else _Z
    side = np.cross(across, axis)
    outline = section[:, :1] * across + section[:, 1:] * side
    rings = [center + h * axis + r * outline for h, r in profile]
    uv = [(.03, .05), (.03, .95), (.97, .95), (.97, .05)]
    for a, b in zip(rings, rings[1:]):
        for i in range(len(section)):
            mesh.face([a[i - 1], b[i - 1], b[i], a[i]], uv, True)
    ends = .5 + .46 * section / np.max(abs(section), axis=0)
    mesh.face(rings[0], ends, True)
    mesh.face(rings[-1], ends, False)


def _boss(iron, brass, center, axis, size):
    """Seat a brass stud in a pointed iron backplate."""
    _mould(iron, center, axis, [(-.02, size), (.023, size),
                               (.041, .8 * size)], _DIAMOND)
    _mould(brass, center, axis, [(.03, size * .51), (.053, size * .51),
                                (.076, size * .19)], _DIAMOND)


def _rope_posts(stone, iron, brass):
    for x, sign in [(-1.6002, 1), (1.7998, -1)]:
        center = x * _X
        _mould(stone, center, _DOWN,
               [(-1.623, .078), (-1.551, .132), (-1.498, .132),
                (-1.472, .176), (-1.413, .176), (-1.368, .136)])
        _mould(stone, center, _DOWN,
               [(-.464, .152), (-.404, .176), (-.327, .176),
                (-.292, .195), (-.19, .195), (-.159, .181)])
        _mould(iron, center, _DOWN,
               [(-1.388, .149), (-1.354, .158), (-1.19, .158),
                (-1.154, .146)])
        for direction in (_Z, -_Z):
            pos = center - 1.272 * _DOWN + .156 * direction
            _mould(brass, pos, direction, [(-.006, .053), (.012, .053),
                                          (.032, .023)], _DIAMOND)
        # The braided rope leaves each post at a slope of about one in two.
        socket = center + sign * .14 * _X - 1.27 * _DOWN - .0015 * _Z
        axis = (sign * _X + .52 * _DOWN) / math.hypot(1, .52)
        _mould(iron, socket, axis, [(-.04, .083), (.056, .083),
                                    (.114, .054)], _ROUND)
        _mould(brass, socket, axis, [(.088, .061), (.104, .073),
                                     (.14, .073), (.15, .046)], _ROUND)


def _newel(stone, iron, brass):
    _mould(stone, 0., _DOWN,
           [(-1.67, .093), (-1.573, .17), (-1.433, .227), (-1.396, .242),
            (-1.367, .328), (-1.337, .366), (-1.26, .366), (-1.214, .327)])
    _mould(iron, 0., _DOWN,
           [(-1.24, .324), (-1.195, .338), (-1.079, .338), (-1.04, .325)])
    _mould(brass, 0., _DOWN, [(-1.182, .336), (-1.171, .347),
                              (-1.145, .347), (-1.134, .336)])
    _mould(stone, 0., _DOWN, [(-.299, .325), (-.253, .325), (-.199, .363),
                              (-.062, .363), (.008, .339)])
    for side in (_X, -_X, _Z, -_Z):
        _boss(iron, brass, .3 * side - .888 * _DOWN, side, .119)


def _buttress(stone, iron, brass):
    """Carry the coping over the sloped front of the promenade wall."""
    center = -.5 * _Z
    _mould(stone, center, _DOWN, [(-.35, .323), (-.25, .364),
                                  (-.08, .364), (.019, .335)],
           _SQUARE * [1, .54])
    _mould(stone, .068 * _Z, _DOWN, [(-2.089, .289), (-2.038, .341),
                                     (-1.937, .341), (-1.901, .323)],
           _SQUARE * [1, 1.83])
    _mould(iron, center, _DOWN, [(-1.708, .324), (-1.66, .349),
                                 (-1.466, .349), (-1.412, .324)],
           _SQUARE * [1, .57])
    _mould(brass, center, _DOWN, [(-1.619, .346), (-1.605, .361),
                                  (-1.557, .361), (-1.543, .346)],
           _SQUARE * [1, .57])
    _boss(iron, brass, -.65 * _Z - 1.167 * _DOWN, -_Z, .178)


def _stairs(stone, iron, brass):
    """Follow both parapets from way08 onto the lower landing in way13."""
    slope = .5 * _DOWN - _Z
    axis = slope / math.hypot(1, .5)
    for x in (-9.25, -4.75):
        top = x * _X - 7.5 * _Z - .212 * _DOWN
        for start in range(6):
            sill = top + start * 2.87 * axis + .209 * _DOWN
            _mould(stone, sill, axis, [(-.08, .91), (-.05, 1.),
                                       (2.78, 1.), (2.81, .91)],
                   _SQUARE * [.278, .064])
        _mould(iron, top, axis, [(-.112, .063), (17.11, .063)], _ROUND)
        for distance in (.23, 3.5, 7.5, 11.5, 14.91):
            pos = top + distance * slope
            _mould(iron, pos, _DOWN, [(0., .048), (.097, .048),
                                      (.148, .117), (.301, .117)])
            _mould(brass, pos, axis, [(-.085, .059), (-.065, .081),
                                      (.065, .081), (.085, .059)], _ROUND)


def _materials(textures, stone, iron, brass):
    _, w, h, data = textures['model', 'stone_bl']
    image = Image.frombytes('RGBA', (w, h), data).convert('RGB')
    grain = np.asarray(image.convert('L').resize((64, 64)), float)
    wear = (.4 + .6 * grain / max(1., grain.mean()))[..., None]

    def finish(mesh, name, color):
        metal = Image.fromarray(np.clip(wear * color, 0, 255).astype('uint8'))
        part = mesh.primitive(name, metal, divisor=1)
        part.update(metallic=.42, roughness=.48)
        return part

    return [stone.primitive('rail_stone', image),
            finish(iron, 'rail_iron', [78, 74, 68]),
            finish(brass, 'rail_brass', [147, 118, 79])]


def rails(objects, models, textures):
    """Build zone 244 primitives from the first three load_zone_dat results."""
    for name, survey in _SURVEY.items():
        subs = models.get(name, {}).get('subs', ())
        for sheet, key in survey:
            if not any(s['mesh_hash'] == key and not s['flags'] and
                       s['tex_key'] == ('model', sheet) for s in subs):
                raise ValueError(f'Unexpected railing mesh {name} {sheet}')

    parts = {}
    for name, build in [('saku', _rope_posts), ('tesuri01', _newel),
                        ('tesuri02', _buttress), ('way08', _stairs)]:
        parts[name] = [bastok_arch.Mesh() for _ in range(3)]
        build(*parts[name])
    meshes = [bastok_arch.Mesh() for _ in range(3)]
    for item in objects:
        for mesh, part in zip(meshes, parts.get(item['name'], ())):
            san_arch.place(mesh, part, item)
    if not all(mesh.tris for mesh in meshes):
        raise ValueError('Missing Upper Jeuno railings')
    return _materials(textures, *meshes)
