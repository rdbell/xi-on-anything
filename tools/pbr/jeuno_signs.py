"""Carve the frames around Jeuno's original painted shop signs."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_SHOPS = {
    244: {
        'k_choko': 0xd8be2cd8b7fa8445,
        'k_zakka': 0x2560f80f17131a99,
        'k_buki': 0x2560f80f17131a99,
        'k_bougu': 0x2560f80f17131a99,
        'k_kusuri': 0x2560f80f17131a99,
    },
    246: {
        'k_choko': 0x5dc0340e70a261a9,
        'k_choko1': 0x9e7698db48ba63e5,
        'k_zakka': 0x70332ec6086093a6,
        'k_zakka1': 0x404f4b252170eaa3,
    },
}
_TIMBER = {244: ('kanban', (4, 36, 48, 44)), 246: ('l', (98, 208, 123, 247))}
_UV = ((.02, .04), (.98, .04), (.98, .96), (.02, .96))


def _materials(textures, number):
    sheet, box = _TIMBER[number]
    _, w, h, data = textures['model', sheet]
    wood = Image.frombytes('RGBA', (w, h), data).crop(box).convert('RGB')
    if number == 246:
        wood = wood.transpose(Image.Transpose.ROTATE_90)
    grain = np.array(wood.resize((128, 32)), dtype=float)
    grain *= 81. / max(1., grain.mean())
    y, x = np.mgrid[:32, :128]
    noise = np.random.default_rng(29).normal(size=x.shape)
    wear = .92 + .08 * np.sin(.16 * x + .13 * y) + .05 * noise
    gold = wear[..., None] * [230, 177, 92]
    walnut = grain * [1.12, .84, .67]
    return [Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
            for a in (walnut, gold)]


def _rail(mesh, path, profile, shade=1., taper=False):
    """Sweep a molding along the board. Miters share the same cut."""
    path = np.array(path)
    edges = np.diff(path, axis=0)
    side = edges[:, ::-1] * [1, -1] / np.linalg.norm(edges, axis=1)[:, None]
    closed = np.array_equal(path[0], path[-1])
    ends = (side[-1], side[0]) if closed else (side[0], side[-1])
    sides = np.vstack((ends[0], side, ends[1]))
    mid = .5 * (sides[1:] + sides[:-1])
    cuts = mid / np.sum(mid * mid, axis=1)[:, None]
    if taper:
        cuts[[0, -1]] *= .14

    # The sign hangs in the Z,Y plane. Relief faces positive X.
    rows = [np.column_stack((np.full(len(path), x), (path + r * cuts)[:, ::-1]))
            for r, x in profile]
    for a, b in zip(rows, rows[1:]):
        for i in range(1, len(path)):
            mesh.face([a[i - 1], a[i], b[i], b[i - 1]], _UV, True, shade)
    if not closed:
        for i in (0, -1):
            mesh.face([row[i] for row in rows], _UV, i == 0, shade)


def _stud(mesh, u, v, depth, width, height):
    rim = np.array([[depth, v - height, u], [depth, v, u + width],
                    [depth, v + height, u], [depth, v, u - width]])
    tip = np.array([depth + .028, v, u])
    for i in range(4):
        mesh.face([rim[i - 1], rim[i], tip], _UV[:3], False)


def _frame(wood, gold, width, height, depth):
    """Leave the full emblem opening clear on both faces."""
    path = [(-width, -height), (width, -height), (width, height),
            (-width, height), (-width, -height)]
    _rail(wood, path, [(r, depth + x) for r, x in [
        (0., -.006), (.007, .021), (.016, .028), (.023, .017),
        (.04, .016), (.047, .037), (.056, .033), (.063, -.008)]])
    _rail(gold, path, [(.005, depth + .008), (.011, depth + .036),
                       (.022, depth + .031), (.025, depth + .012)])
    _rail(gold, path, [(.042, depth + .012), (.048, depth + .044),
                       (.059, depth + .041), (.062, depth - .005)], .82)
    for u, v in path[:-1]:
        _stud(gold, u + math.copysign(.033, u), v + math.copysign(.033, v),
              depth + .015, .031, .031)


def _crest(wood, gold):
    """Follow the scalloped edge and the paired curls on the stable sign."""
    arch = [(-.731, -.323), (-.57, -.561), (-.308, -.734), (0., -.794),
            (.308, -.734), (.57, -.561), (.731, -.323)]
    curl = np.array([(.66, -.392), (.516, -.439), (.448, -.455),
                     (.392, -.44), (.342, -.454), (.298, -.494),
                     (.251, -.566), (.205, -.606), (.15, -.62),
                     (.094, -.607), (.057, -.571), (.054, -.53),
                     (.079, -.5), (.119, -.492), (.15, -.509),
                     (.158, -.539), (.136, -.559)])
    for flip in (-1, 1):
        edge = np.array(arch[::flip]) * [1, flip]
        _rail(wood, edge, [(-.077, .019), (-.062, .058),
                           (-.019, .067), (-.003, .016)], .78, taper=True)
        _rail(gold, edge, [(-.049, .05), (-.039, .077),
                           (-.016, .076), (-.009, .04)], taper=True)
        for side in (-1, 1):
            _rail(gold, curl * [side, flip],
                  [(-.017, .02), (-.008, .058), (.007, .061), (.017, .02)])
        _stud(gold, 0., flip * .614, .023, .05, .094)


def _shop_trim(wood, gold):
    top = [(-.799, -.42), (-.615, -.565), (-.343, -.685), (0., -.733),
           (.343, -.685), (.615, -.565), (.799, -.42)]
    bottom = [(.536, .707), (.215, .812), (0., .861),
              (-.215, .812), (-.536, .707)]
    for path in (top, bottom):
        _rail(wood, path, [(-.098, .056), (-.085, .082),
                           (-.031, .108), (-.014, .05)], taper=True)
        _rail(gold, path, [(-.068, .08), (-.054, .116),
                           (-.03, .119), (-.022, .069)], taper=True)
    for u in (-.43, 0., .43):
        _stud(gold, u, .599, .061, .046, .065)


def _board(stable):
    wood, gold = bastok_arch.Mesh(), bastok_arch.Mesh()
    if stable:
        _frame(wood, gold, .358, .353, .125)
        _crest(wood, gold)
        center = (0., .1495, -1.5)
    else:
        _frame(wood, gold, .355, .355, .033)
        _shop_trim(wood, gold)
        center = (0., .036, -1.4)
    parts = [bastok_arch.Mesh(), bastok_arch.Mesh()]
    for side in (-1, 1):
        face = dict(pos=center, scale=(side, 1., 1.), rot=(0., 0., 0.))
        for mesh, part in zip(parts, (wood, gold)):
            san_arch.place(mesh, part, face)
    return parts


def signs(number, objects, models, textures):
    """Fit the trim to surveyed hanging signs in Upper and Port Jeuno."""
    survey = _SHOPS[number]
    sheet, _ = _TIMBER[number]
    shapes = {}
    wood, gold = bastok_arch.Mesh(), bastok_arch.Mesh()
    for item in objects:
        name = item['name']
        if name not in survey:
            continue
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == survey[name] and not s['flags'] and
                   s['tex_key'] == ('model', sheet) for s in subs):
            raise ValueError(f'Unexpected sign mesh {name} in {number}')
        stable = name.startswith('k_choko')
        if stable not in shapes:
            shapes[stable] = _board(stable)
        for mesh, part in zip((wood, gold), shapes[stable]):
            san_arch.place(mesh, part, item)
    if not shapes:
        raise ValueError(f'No shop signs in zone {number}')
    timber, gilt = _materials(textures, number)
    trim = gold.primitive('sign_gilt', gilt, divisor=1)
    trim.update(metallic=.38, roughness=.44)
    return [wood.primitive('sign_wood', timber, divisor=1), trim]
