"""Dress Port Jeuno's seawall, terminal roofs and winged clock."""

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
_FINS = 0xd49165c4605fb73a
_FRIEZE = 0x6a7e4ed78807214c
_DIAL = 0x3c13bd13cf23bf7d
_WINGS = 0xeebebec0653fb7a6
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
    bronze = np.vstack((grain * [82, 111, 98], grain * [199, 156, 94]))
    metal = Image.fromarray(np.clip(bronze, 0, 255).astype('uint8'))
    return _carve(stone), metal


def _cap_uv(profile, brass=False):
    """Keep the cut ends clear of the wave carving."""
    ends = (profile - profile.min(0)) / np.ptp(profile, axis=0)
    return ends * [.92, .38] + [.04, .04 + .5 * brass]


def _trim(mesh, a, b, face, half, depth, shade=1., brass=False):
    """Bevel the two exposed edges. Sink the back into the source mesh."""
    side = np.cross(b - a, face)
    side *= half / np.linalg.norm(side)
    bevel = max(.68, 1. - .48 * depth / half)
    section = np.array([[-1, -.35], [1, -.35], [1, .54],
                        [bevel, 1], [-bevel, 1], [-1, .54]])
    ring = section[:, :1] * side + section[:, 1:] * depth * face
    v = np.array([.05, .42, .39, .34, .09, .06]) + .5 * brass
    mesh.loft([a + ring, b + ring], [.04, .96], v, shade,
              cap_uv=_cap_uv(section, brass))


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
    ends = _cap_uv(profile)
    for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
        a = origin + left * _X
        b = origin + right * _X
        rings = [a + .004 * _X + inset, a + .021 * _X + section,
                 b - .021 * _X + section, b - .004 * _X + inset]
        u = np.array([.02, .03, .76, .77]) + .1875 * (i % 2)
        mesh.loft(rings, u, v, 1. - .028 * (i * 3 % 5), cap_uv=ends)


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
        foot = front * _Z - .107 * _DOWN
        _trim(mesh, foot + (start + .01) * _X, foot + (end - .01) * _X,
              _Z, .106, .089, .95)
    return mesh


def _fillet(mesh, height):
    """Turn along the lip of the carved frieze and bed the tip in the roof."""
    start = -8. * _X - height * _DOWN + 9.506 * _Z
    knee = start + 3. * _X
    end = knee + (height - 1.35) * (2. * _X + _DOWN)
    slope = (.5 * _X - _DOWN) / math.sqrt(1.25)
    miter = (slope - _DOWN) / (1. - slope[1])
    section = np.array([[-.092, -.015], [.092, -.015], [.092, .025],
                        [.047, .063], [-.047, .063], [-.092, .025]])
    rings = [p + section[:, :1] * axis + section[:, 1:] * _Z
             for p, axis in [(start, -_DOWN), (knee, miter), (end, slope)]]
    mesh.loft(rings, [.02, .33, .98], [.52, .97, .92, .83, .68, .58],
              .86, cap_uv=_cap_uv(section, True))


def _terminal(stone, metal):
    """Frame the original scrollwork under the two street-facing roofs."""
    for height in (5.35, 4.15):
        _fillet(metal, height)
    for rib in (4., 8.):
        for x in (-14.463, -9.537):
            cap = x * _X - 11.193 * _DOWN + rib * _Z
            span = .401 * _Z
            _trim(stone, cap - span, cap + span, -_DOWN, .413, .18)
            band = cap - .168 * _DOWN
            _trim(metal, band - .36 * _Z, band + .36 * _Z, -_DOWN,
                  .37, .063, brass=True)
    eave = -8.98 * _DOWN - 9.5 * _X
    _trim(stone, eave + 2.01 * _Z, eave + 9.8 * _Z, _X, .13, .62)
    _trim(metal, eave + 2.04 * _Z + .6 * _X, eave + 9.77 * _Z + .6 * _X,
          _X, .049, .061, brass=True)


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


def _bezel(mesh, center, scale, count):
    angle = np.arange(count) * math.tau / count
    axes = np.outer(np.cos(angle), _X) + np.outer(np.sin(angle), _DOWN)
    ring = center + scale * (.19 * axes - .006 * _Z)
    for radius, depth, uv in [(.19, .024, _PATINA), (.173, .04, _BRASS),
                              (.15, .04, _BRASS), (.136, .024, _PATINA)]:
        lip = center + scale * (radius * axes + depth * _Z)
        for i in range(len(ring)):
            mesh.face([ring[i - 1], ring[i], lip[i], lip[i - 1]], uv, True)
        ring = lip
    return ring, axes


def _rose(mesh):
    """Set a faceted compass rose in the recessed face of the post."""
    center = .301 * _Z - .928 * _DOWN
    ring, axes = _bezel(mesh, center, 1., 16)
    mesh.face(ring, axes[:, :2] * .2 + [.5, .25], True, .64)
    star = np.tile([.153, .054, .106, .054], 4)
    rim = center + star[:, None] * axes + .022 * _Z
    for i in range(len(rim)):
        mesh.face([rim[i - 1], rim[i], center + .096 * _Z], _BRASS[:3],
                  True, .8 if i % 2 else 1.)


def _mooring_ring(mesh):
    """Hang a bronze ring below the compass, clear of the post footing."""
    center = .357 * _Z - .454 * _DOWN
    angle = np.arange(16) * math.pi / 8
    radial = np.outer(np.cos(angle), _X) + np.outer(np.sin(angle), _DOWN)
    rim = center + .123 * radial
    section = np.arange(6) * math.pi / 3
    sleeve = .026 * (np.outer(np.cos(section), _Z)[:, None, :] +
                     np.sin(section)[:, None, None] * radial)
    rings = rim + sleeve
    for j, ring in enumerate(rings):
        prev = rings[j - 1]
        for i in range(len(ring)):
            mesh.face([prev[i - 1], prev[i], ring[i], ring[i - 1]],
                      _BRASS, False, .86)
    pin = .32 * _Z - .582 * _DOWN
    _trim(mesh, pin - .052 * _X, pin + .052 * _X, _Z, .067, .074)


def _post(mesh):
    _cap(mesh)
    _rose(mesh)
    _mooring_ring(mesh)
    foot = .301 * _Z - .114 * _DOWN
    _trim(mesh, foot - .326 * _X, foot + .326 * _X, _Z, .113, .082)
    bead = foot - .133 * _DOWN
    _trim(mesh, bead - .312 * _X, bead + .312 * _X, _Z, .034, .058,
          brass=True)


def _clock(mesh):
    """Leave the original dial visible between the cast rims."""
    _bezel(mesh, 5.30 * _Z - 12. * _DOWN, 7.45, 32)
    for sign in (-1, 1):
        for x, y, tip, height, z in [(1.61, 17.48, 5.33, 17.8, 4.29),
                                     (1.88, 16.85, 4.28, 17.02, 3.99),
                                     (2.22, 16.24, 3.44, 16.34, 3.68)]:
            a = sign * x * _X - y * _DOWN + z * _Z
            b = sign * tip * _X - height * _DOWN + z * _Z
            _trim(mesh, a, b, _Z, .104, .126, brass=True)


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
    _source(models, 'gawa01', 'r', _FINS)
    _source(models, 'gawa01', 's', _FRIEZE)
    _source(models, 'saku3', 'e', _POST)
    _source(models, 'tokei', 'j', _DIAL)
    _source(models, 'tokei', 'm', _WINGS)
    terminal = bastok_arch.Mesh()
    _terminal(slope, terminal)
    post = bastok_arch.Mesh()
    _post(post)
    clock = bastok_arch.Mesh()
    _clock(clock)
    stone, metal = bastok_arch.Mesh(), bastok_arch.Mesh()
    has_post = False
    for item in objects:
        name = item['name']
        if name in walls:
            san_arch.place(stone, walls[name], item)
            if name == 'gawa01':
                san_arch.place(stone, slope, item)
                san_arch.place(metal, terminal, item)
        elif name == 'saku3':
            san_arch.place(metal, post, item)
            has_post = True
        elif name == 'tokei':
            san_arch.place(metal, clock, item)
    if not stone.tris or not has_post:
        raise ValueError('Missing Port Jeuno parapet or posts')
    limestone, bronze = _sheets(textures)
    caps = metal.primitive('quay_bronze', bronze, divisor=1)
    caps.update(metallic=.31, roughness=.63)
    return [stone.primitive('quay_stone', limestone, divisor=1), caps]
