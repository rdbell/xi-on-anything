"""Fit handrails along the covered Port Jeuno shop and stable stairs."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_X, _DOWN, _Z = np.eye(3)
_UP = -_DOWN
_POSTS = (-8.55, -5.775, -3., 1., 5., 8.1, 11.2)
_CURB = 2.3 * _Z
_PROFILE = np.array([[-1., -.69], [-.69, -1.], [.69, -1.], [1., -.69],
                     [1., .69], [.69, 1.], [-.69, 1.], [-1., .69]])
_SOURCE = {
    'tento': ('e', 0x45c29e135bcb123b, 0x2000),
    'kaidan3': ('g', 0xa1dbd878ecc70f0e, 0),
    'k_zakka': ('l', 0x70332ec6086093a6, 0),
    'k_choko': ('l', 0x5dc0340e70a261a9, 0),
}


def _sheet(textures, key, digest):
    source = textures.get(('model', key))
    if not source or source[0] != digest:
        raise ValueError(f'Unexpected Port Jeuno sheet {key}')
    _, w, h, raw = source
    return Image.frombytes('RGBA', (w, h), raw)


def _finish(array):
    return Image.fromarray(np.clip(array, 0, 255).astype('uint8'))


def _timber(sheet):
    plank = sheet.crop((73, 158, 116, 169)).convert('L')
    grain = np.array(plank.resize((256, 48)), float)
    y, x = np.mgrid[:48, :256]
    grain = .25 + .75 * grain / max(1., grain.mean())
    grain += .084 * np.sin(1.82 * y + .5 * np.sin(x * .037 + .3 * y))
    grain += np.random.default_rng(243).normal(0., .042, x.shape)
    return _finish(grain[..., None] * [92, 68, 50])


def _metal(color):
    y, x = np.mgrid[:32, :64]
    tone = np.random.default_rng(246).normal(.96, .049, x.shape)
    tone += .06 * np.cos(.15 * x + .26 * y)
    return _finish(tone[..., None] * color)


def _weave(textures, stable):
    """Lift each painted emblem from the local sign sheet."""
    if stable:
        image = _sheet(textures, 'mark_02', 0x3b00becb924ff1a5)
        mark = image.crop((65, 1, 95, 31))
    else:
        image = _sheet(textures, 'mark_01', 0x3bbb0155ba451d2e)
        mark = image.crop((33, 33, 63, 63))
    red = np.array(mark.getchannel('R').resize((72, 72)), float)
    pigment = np.clip((red - 98) / 88, 0., 1.)
    if not stable:
        pigment = 1. - pigment
    wear = np.array(mark.getchannel('A').resize((128, 128)), float) / 136
    y, x = np.mgrid[:128, :128]
    thread = np.random.default_rng(246).normal(.96, .046, x.shape)
    thread += .047 * np.sin(x * 1.7 + y)
    border = np.minimum.reduce([x, 127 - x, 127 - y, y])
    line = ((border >= 4) & (border < 9)) | (border == 14)
    mask = line.astype(float)
    mask[27:99, 28:100] = pigment
    mask *= .64 + .36 * wear
    thread *= .84 + .16 * wear
    cloth = np.array([45., 72., 103.] if stable else [108., 51., 49.])
    ochre = [204, 169, 108]
    tone = cloth + (ochre - cloth) * mask[..., None]
    return _finish(tone * thread[..., None])


def _loft(mesh, rings, section, shade=1.):
    """Map the cut ends separately from the grain along the shaft."""
    u = np.linspace(.015, .985, len(rings))
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        uv = [(u[i], .03), (u[i + 1], .03), (u[i + 1], .97), (u[i], .97)]
        for j in range(len(section)):
            mesh.face([a[j - 1], b[j - 1], b[j], a[j]], uv, True, shade)
    ends = .5 + .47 * section
    mesh.face(rings[0], ends, True, shade)
    mesh.face(rings[-1], ends, False, shade)


def _turn(mesh, center, axis, profile, shade=1.):
    across = _Z if axis[0] else _X
    side = np.cross(across, axis)
    section = _PROFILE[:, :1] * across + _PROFILE[:, 1:] * side
    rings = [center + d * axis + r * section for d, r in profile]
    _loft(mesh, rings, _PROFILE, shade)


def _footing(textures):
    """Shade the stone directly under each iron shoe."""
    image = _sheet(textures, 'g', 0x33539e3636f8943f)
    block = image.crop((15, 73, 52, 104)).convert('RGB').resize((96, 96))
    y, x = np.mgrid[-1:1:96j, -1:1:96j]
    radius = np.sqrt(.25 * (x**2 + y**2) + .75 * np.maximum(x**2, y**2))
    shade = .99 - .86 * np.exp(-3.3 * radius**5)
    return _finish(np.array(block) * shade[..., None])


def _plinth(mesh, center):
    """Project contact shade onto the shoulder. Keep the bevel clear."""
    outline = _PROFILE[:, :1] * _X - _PROFILE[:, 1:] * _Z
    low = center - .012 * _UP + .339 * outline
    bevel = center + .027 * _UP + .339 * outline
    cap = center + .058 * _UP + .302 * outline
    for a, b, light in [(low, bevel, .56), (bevel, cap, .86)]:
        for j in range(8):
            uv = [(.15, .014), (.15, .072), (.85, .072), (.85, .014)]
            mesh.face([a[j - 1], b[j - 1], b[j], a[j]], uv, True, light)
    mesh.face(cap, .5 + .49 * _PROFILE, False)


def _post(wood, iron, brass, stone, x):
    center = x * _X + _CURB
    _plinth(stone, center)
    _turn(iron, center, _UP, [(.033, .207), (.112, .207), (.187, .141),
                              (.217, .139), (.267, .1)], .78)
    _turn(brass, center, _UP, [(.171, .142), (.18, .154),
                               (.217, .154), (.229, .124)])
    _turn(wood, center, _UP, [(.208, .106), (.837, .088),
                              (.91, .108), (1.012, .108)])
    _turn(iron, center, _UP, [(.808, .084), (.849, .126), (.986, .126),
                              (1.014, .14), (1.039, .13)])
    _turn(brass, center, _UP, [(.812, .086), (.838, .121), (.868, .121)])
    if x in (-3., 5.):
        _turn(brass, center, _UP, [(1.018, .127), (1.059, .127),
                                   (1.115, .065)])
    else:
        _turn(brass, center, _UP, [(1.031, .118), (1.072, .118),
                                   (1.133, .036)])


def _scroll(mesh, center, sign):
    path = np.array([[.075, .456], [.316, .483], [.534, .569], [.719, .696],
                     [.797, .807], [.787, .87], [.684, .876], [.622, .816],
                     [.634, .75], [.684, .74], [.702, .776]])
    curve = center + path[:, :1] * sign * _X + path[:, 1:] * _UP
    tangent = np.gradient(curve, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    across = np.cross(_Z, tangent)
    outline = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    rings = [p + .026 * outline[:, :1] * _Z + .022 * outline[:, 1:] * a
             for p, a in zip(curve, across)]
    _loft(mesh, rings, outline)


def _swag(mesh, a, b):
    """Seat both ends of a bowed crossbar inside the uprights."""
    u = np.linspace(0., 1., 9)
    x = a + .042 + (b - a - .084) * u
    h = .333 - .132 * (4 * u * (1 - u))
    curve = _CURB + x[:, None] * _X + h[:, None] * _UP
    section = .036 * (_PROFILE[:, :1] * _Z + _PROFILE[:, 1:] * _DOWN)
    _loft(mesh, [p + section for p in curve], _PROFILE)


def _cloth(mesh, center):
    """Pin the top to the wood. Let the pointed hem fall free."""
    u = np.linspace(0., 1., 13)
    x = (u - .5) * .89
    ripple = .020 * np.sin(u * math.tau * 3 + .23)
    rows = []
    for v in (0., .1, .35, .6, .78, 1.):
        h = .963 - v * .81 + .136 * abs(2 * u - 1) * v**3
        z = .09 + ripple * v + .052 * v**2
        row = center + x[:, None] * _X + h[:, None] * _UP + z[:, None] * _Z
        rows.append((v, row))
    for (v, a), (w, b) in zip(rows, rows[1:]):
        for i in range(1, len(u)):
            left, right = .008 + .984 * u[i - 1:i + 1]
            uv = [(left, v), (right, v), (right, w), (left, w)]
            mesh.face([a[i - 1], a[i], b[i], b[i - 1]], uv, True)


def _rail():
    parts = [bastok_arch.Mesh() for _ in range(5)]
    wood, iron, brass, stone, cloth = parts
    for x in _POSTS:
        _post(wood, iron, brass, stone, x)
    for i, (a, b) in enumerate(zip(_POSTS, _POSTS[1:])):
        _turn(wood, _CURB + .939 * _UP, _X,
              [(a + .06, .084), (b - .06, .084)])
        _swag(iron, a, b)
        for x, sign in [(a, 1), (b, -1)]:
            center = _CURB + x * _X
            _scroll(iron, center, sign)
            _turn(brass, center + .939 * _UP, sign * _X,
                  [(.112, .098), (.202, .098), (.226, .083)])
        if i in (0, 2, 5):
            mid = .5 * (a + b) * _X + _CURB
            _cloth(cloth, mid)
            for shift in (-.34, .34):
                center = mid + shift * _X + .933 * _UP
                _turn(brass, center, _Z, [(.079, .042), (.12, .043),
                                         (.135, .025)])
    # Sailcloth screens daylight over the closed half of the stairs.
    for mesh in parts:
        for i, (p, n, color, uv) in enumerate(mesh.verts):
            shadow = .74 + .26 * np.clip((p[0] - 4.) / 5., 0., 1.)
            rgb = tuple(channel * shadow for channel in color[:3])
            mesh.verts[i] = p, n, (*rgb, 1.), uv
    return parts


def market(number, objects, models, textures):
    """Return the timber, metal and cloth on both Port stairways."""
    if number != 246:
        raise ValueError('Market stairs require Port Jeuno')
    for name, (sheet, key, flags) in _SOURCE.items():
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and s['flags'] == flags and
                   s['tex_key'] == ('model', sheet) for s in subs):
            raise ValueError(f'Unexpected stairway mesh {name}')
    sheet = _sheet(textures, 'l', 0x4a4cc60565676df3)
    tents = [o for o in objects if o['name'] == 'tento']
    # Both stairs share a curb mesh. Only the stable tent mirrors its X axis.
    anchors = set()
    for tent in tents:
        if any(tent['rot']):
            raise ValueError('Rotated Port Jeuno stairway')
        anchors.add((tuple(np.round(tent['pos'], 3)), tuple(tent['scale'])))
    if len(tents) != 2 or anchors != {
            ((-42., -.1, 8.), (1., 1., 1.)),
            ((-32., -.1, -8.), (-1., 1., 1.))}:
        raise ValueError('Expected two Port Jeuno stairways')
    wood, iron, brass, stone, shop, stable = [bastok_arch.Mesh()
                                              for _ in range(6)]
    parts = _rail()
    for tent in tents:
        cloth = stable if tent['scale'][0] < 0 else shop
        for sign in (-1., 1.):
            sx, sy, sz = tent['scale']
            item = dict(tent, scale=(sx, sy, sign * sz))
            for mesh, part in zip([wood, iron, brass, stone, cloth], parts):
                san_arch.place(mesh, part, item)
    result = [wood.primitive('market_oak', _timber(sheet), divisor=1)]
    result.append(stone.primitive('market_stone', _footing(textures),
                                  divisor=1))
    for mesh, name, color in [(iron, 'iron', [58, 53, 52]),
                              (brass, 'brass', [170, 130, 80])]:
        part = mesh.primitive('market_' + name, _metal(color), divisor=1)
        part.update(metallic=.35, roughness=.49)
        result.append(part)
    for mesh, name in [(shop, 'shop'), (stable, 'stable')]:
        fabric = _weave(textures, mesh is stable)
        part = mesh.primitive('market_' + name, fabric, divisor=1)
        part['double_sided'] = True
        result.append(part)
    return result
