"""Fit timber casings and dressed step edges to Jeuno's shop entrances."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_X, _UP, _OUT = np.eye(3)
_CASING_U = (.58, .03, .97, .44, .91, .09, .56)
# A narrower strip keeps the sunlit shop grain from shimmering in motion.
_SHOP_U = (.25, .15, .72, .54, .62, .46, .54)

# Each anchor is the midpoint between the hinges. The steps start at the
# front edge of the landing. Their pitch is half a unit in both districts.
_UPPER = {
    'h_syoku0': (0x43351a3cd3c8a46c, (0, -1, -6.4), 0, (2.3, 3.097, 4)),
    'h_minka0': (0x7309ceb488623001, (0, -1, -6.5), 0, (2., 2., 4)),
    'h_shop0': (0x5d2351577f873ce2, (-10.2, -.5, 0), 1, (2., 1.5, 3)),
    'h_kusuri0': (0xbedd2ee507a3da8a, (8, -.5, 0), -1, (1.95, 2., 2)),
}
_LOWER = {
    'syoukou': (0x7f9d56c0c08058e8, 'kaidan'),
    'block03': (0x28c98d1084182739, 'door'),
}
_WOOD = {
    244: ('doors', 0x82a2cf9ff4be9740, (256, 128), (54, 31, 89, 119)),
    245: ('door', 0x85b8dbbec5a66f58, (128, 256), (6, 10, 37, 58)),
}


def _image(pixels):
    return Image.fromarray(np.clip(pixels, 0, 255).astype('uint8'))


def _oak(number, textures):
    """Run long fibres through a strip from the local door sheet."""
    name, key, size, crop = _WOOD[number]
    digest, w, h, data = textures.get(('model', name), (None,) * 4)
    if digest != key or (w, h) != size:
        raise ValueError(f'Unexpected {name} texture in zone {number}')
    source = Image.frombytes('RGBA', size, data).convert('RGB').crop(crop)
    rng = np.random.default_rng(341)
    y, x = np.mgrid[:512, :128]
    knot = ((x - 34) / 16)**2 + ((y - 152) / 33)**2
    wave = x + 2.6 * np.sin(.018 * y + .041 * x) + 7 * np.exp(-knot)
    fibres = Image.fromarray(rng.normal(0, .12, (18, 128)).astype('f'))
    grain = (.12 * np.sin(wave * .97) + np.asarray(fibres.resize((128, 512)))
             + rng.normal(0, .05, x.shape) - .23 * np.exp(-knot * 3))
    wood = np.asarray(source.resize((128, 512))) * [1.35, 1.13, .91]
    return _image(wood * (1. + grain[..., None]))


def _stone():
    rng = np.random.default_rng(81)
    tone = rng.normal(0, 10, (192, 192))
    for size in (5, 13, 32, 76):
        pores = Image.fromarray(rng.normal(0., 8., (size, size)).astype('f'))
        tone += np.asarray(pores.resize(tone.shape))
    pits = rng.normal(0., 1., tone.shape)
    tone -= 27 * (pits > 1.6)
    return _image(tone[..., None] + [141, 140, 139])


def _brass():
    y, x = np.mgrid[:64, :64]
    tone = np.random.default_rng(17).normal(.96, .057, x.shape)
    tone += .08 * np.sin(x * .22 + y * .34)
    tone += .24 * np.exp(-((abs(x - 31.5) - 26) / 3)**2)
    return _image(tone[..., None] * [186, 139, 78])


def _sweep(mesh, points, sides, width, depth, shade, caps=(True, True),
           u=_CASING_U):
    """Miter a chamfered casing. Keep the grain along its length."""
    bevel = min(width * .31, depth * .33)
    profile = np.array([[-width, -depth], [width, -depth], [width, -bevel],
                        [width - bevel, 0], [bevel - width, 0],
                        [-width, -bevel]])
    rings = [p + profile[:, :1] * side + profile[:, 1:] * _OUT
             for p, side in zip(points, sides)]
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        v, w = .02 + .96 * np.array([i, i + 1]) / (len(rings) - 1)
        for j, light in enumerate((.62, .48, .64, .97, 1., .91)):
            l, r = u[j:j + 2]
            uv = [(l, v), (l, w), (r, w), (r, v)]
            mesh.face([a[j - 1], b[j - 1], b[j], a[j]], uv, True,
                      shade * light)
    ends = [.5, .96] + profile * [.46 / width, .92 / depth]
    if caps[0]:
        mesh.face(rings[0], ends, True, .72 * shade)
    if caps[1]:
        mesh.face(rings[-1], ends, False, .72 * shade)


def _bar(mesh, a, b, width, depth, shade=1., caps=(True, True),
         u=_CASING_U):
    side = np.cross(b - a, _OUT)
    side /= np.linalg.norm(side)
    _sweep(mesh, (a, b), (side, side), width, depth, shade, caps, u)


def _boss(mesh, point, radius):
    t = np.arange(8) * math.tau / 8
    rim = point + radius * (np.outer(np.cos(t), _X) +
                            np.outer(np.sin(t), _UP))
    tip = point + .58 * radius * _OUT
    for i in range(8):
        mesh.face([rim[i - 1], rim[i], tip], [(.07, .1), (.93, .1), (.5, .9)],
                  True)


def _casing(parts, radius, height, depth):
    wood, metal, stone = parts
    for sign in (-1, 1):
        base = sign * radius * _X + depth * _OUT
        top = base + height * _UP
        _bar(wood, base + .12 * _UP, top, .098, .24, caps=(False, False))
        foot = base + .136 * _UP + .062 * _OUT
        _bar(stone, foot - .118 * _X, foot + .118 * _X, .136, .29, .83)
        for h in (.316, height - .19):
            mid = base + h * _UP + .025 * _OUT
            _bar(metal, mid - .112 * _X, mid + .112 * _X, .066, .082, .51)
            for x in (-.053, .053):
                _boss(metal, mid + x * _X, .028)
        mid = base + 1.42 * _UP + .018 * _OUT
        _bar(metal, mid - .174 * _UP, mid + .174 * _UP, .052, .032, .52)
        _boss(metal, mid - .002 * _OUT, .051)
        for h in (-.123, .123):
            _boss(metal, mid + h * _UP, .024)
        for y0, y1 in ((.39, 1.26), (1.58, height - .26)):
            line = base + .008 * _OUT
            _bar(metal, line + y0 * _UP, line + y1 * _UP, .013, .016, .65)
    t = np.linspace(0, math.pi, 25)
    points = (radius * np.outer(np.cos(t), _X) +
              np.outer(height + .708 * np.sin(t), _UP) + depth * _OUT)
    sides = (np.outer(np.cos(t) / radius, _X) +
             np.outer(np.sin(t) / .708, _UP))
    sides /= np.linalg.norm(sides, axis=1, keepdims=True)
    _sweep(wood, points, sides, .098, .24, .95, caps=(False, False))
    _sweep(metal, points[1:-1] + .019 * _OUT, sides[1:-1], .014, .026, .82)


def _course(mesh, edges, section, shade):
    """Cut the joints back from the crown to leave a thin shadow line."""
    grain = np.linalg.norm(np.diff(section, axis=0), axis=1)
    u = .04 + np.r_[0, np.cumsum(grain)] * .78
    for j, (a, b) in enumerate(zip(edges, edges[1:])):
        x = np.array([a + .002, a + .009, b - .009, b - .002])
        v = np.array([.04, .051, .949, .96])
        if j % 2:
            v = v[::-1]
        u0 = u + .057 * j
        for k, (p, q) in enumerate(zip(section, section[1:])):
            for m, light in enumerate((.77, 1., .68)):
                i = np.array([m, m, m + 1, m + 1])
                face = np.array([p, q, q, p]) + x[i, None] * _X
                face[(i == 0) | (i == 3)] -= .009 * (_UP + _OUT)
                uv = np.column_stack((u0[[k, k + 1, k + 1, k]], v[i]))
                mesh.face(face, uv, True, shade[k] * light * (1 - .027 * j))


def _steps(stone, half, first, count):
    """Match the tread heights, including the short last step in Lower."""
    low = first == 1.2
    drop = 1 / 6 if count == 3 else .25
    for i in range(count):
        h = -.756 if low and i == 3 else -drop * i
        nose = first + .5 * i
        bottom = -drop * (i + 1) + .007
        back = -.215 if first == 1.5 and not i else -.497
        course = [[back, h + .011], [-.022, h + .011],
                  [.008, h + .008], [.028, h - .013], [.029, h - .039],
                  [.014, h - .061], [.01, h - .084], [.01, bottom]]
        shades = [.98, .96, 1., .93, .68, .64, .8]
        if low and not i:
            # The open doors sweep over the top landing.
            course = [[.002, -.008]] + course[3:]
            shades = shades[2:]
        cut = np.linspace(-half, half, 4)
        if i % 2:
            cut = np.r_[-half, (cut[1:] + cut[:-1]) / 2, half]
        cut[1:-1] += .085 * np.sin(i * 3.65 + cut[1:-1] * 2)
        path = [y * _UP + (nose + z) * _OUT for z, y in course]
        _course(stone, cut, path, shades)


def _threshold(parts):
    _, metal, stone = parts
    mid = .612 * _OUT - .04 * _UP
    _bar(stone, mid - 1.31 * _X, mid + 1.31 * _X, .055, .19, .72)
    mid += .05 * _UP - .046 * _OUT
    _bar(metal, mid - 1.24 * _X, mid + 1.24 * _X, .012, .031, .76)


def _entrance(parts, name):
    if name in _UPPER:
        _casing(parts, 1.433, 3.1, .758)
        _steps(parts[2], *_UPPER[name][3])
    elif name == 'syoukou':
        _casing(parts, 1.71, 3., .49)
        _steps(parts[2], 1.498, 1.2, 4)
    else:
        wood, metal, _ = parts
        for sign in (-1, 1):
            base = 1.196 * sign * _X + .364 * _OUT
            _bar(wood, base + .09 * _UP, base + 2.9 * _UP, .109, .224,
                 u=_SHOP_U)
            foot = base + .102 * _UP + .028 * _OUT
            _bar(parts[2], foot - .138 * _X, foot + .138 * _X, .11, .24, .79)
            for h in (.22, 1.27, 2.71):
                mid = base + h * _UP + .024 * _OUT
                _bar(metal, mid - .119 * _X, mid + .119 * _X, .06, .066, .54)
                _boss(metal, mid, .042)
        mid = 2.963 * _UP + .537 * _OUT
        _bar(wood, mid - 1.34 * _X, mid + 1.34 * _X, .064, .325,
             u=_SHOP_U)
        _threshold(parts)


def _anchors(name):
    if name in _UPPER:
        _, center, turns, _ = _UPPER[name]
        yield center, turns
    elif name == 'syoukou':
        for x in (-8., 8.):
            yield (x, -1., 8.299), 2
    else:
        yield (31.995, -.1, 10.568), 0


def _parts():
    return tuple(bastok_arch.Mesh() for _ in range(3))


def _local(name):
    parts = _parts()
    _entrance(parts, name)
    local = _parts()
    for pos, turns in _anchors(name):
        anchor = dict(pos=pos, rot=(math.pi, turns * math.pi / 2, 0.),
                      scale=(1., 1., 1.))
        for dest, part in zip(local, parts):
            if part.tris:
                san_arch.place(dest, part, anchor)
    return local


def doors(number, objects, models, textures):
    """Place casings on static façades, independently of the swinging doors."""
    survey = ({k: (v[0], 'stairs') for k, v in _UPPER.items()}
              if number == 244 else _LOWER)
    local = {}
    for name, (key, sheet) in survey.items():
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and not s['flags'] and
                   s['tex_key'] == ('model', sheet) for s in subs):
            raise ValueError(f'Unexpected entrance mesh {name} in {number}')
        local[name] = _local(name)
    parts = _parts()
    for item in objects:
        for mesh, part in zip(parts, local.get(item['name'], ())):
            if part.tris:
                san_arch.place(mesh, part, item)
    wood, metal, stone = parts
    if not stone.tris:
        raise ValueError(f'No entrance placements in zone {number}')
    result = []
    if wood.tris:
        result.append(wood.primitive('door_oak', _oak(number, textures)))
    brass = metal.primitive('door_brass', _brass(), divisor=1)
    brass.update(metallic=.49, roughness=.53)
    return result + [brass, stone.primitive('door_stone', _stone(), divisor=1)]
