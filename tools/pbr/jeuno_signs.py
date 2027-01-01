"""Restore the paint, frames and ironwork on Jeuno's shop signs."""

import math

import numpy as np
from PIL import Image
from PIL import ImageFilter

from pbr import bastok_arch
from pbr import pbr_model_export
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
# The standing boards have one tilted face. They share their marks with
# the two-sided signs overhead.
_EASELS = {
    'kn_buki': (0x3c272e9b9abe3a18, 'k_buki'),
    'kn_kusu': (0xd3618219dfe133d8, 'k_kusuri'),
    'kn_syok': (0xd073eca0cb146bd0, 'cup'),
    'kn_zak': (0x10a4ff50ed916ea4, 'k_zakka'),
}
_MARKS = {
    'k_choko': (0xfadb71b0ed251888, 65, 33),
    'k_zakka': (0xf2e73a087f90f45b, 1, 33),
    'k_buki': (0x54cf953717714f17, 33, 1),
    'k_bougu': (0xe4379bb838b39b93, 1, 1),
    'k_kusuri': (0xb9a75d30e6e2b9f7, 33, 33),
    'cup': (None, 65, 1),
}
_SIZE = 128
_SHEETS = {
    'sin_1': 0xeb1dfe972eaed226,
    'mark_01': 0x3bbb0155ba451d2e,
    'mark_02': 0x3b00becb924ff1a5,
}


def _mark(textures, number, name):
    """Port has clean copies of the same marks on its guide signs."""
    if number == 244:
        _, u, v = _MARKS[name]
        sheet = 'sin_1'
    elif name == 'k_choko':
        sheet, u, v = 'mark_02', 65, 1
    else:
        sheet, u, v = 'mark_01', 33, 33
    src = textures.get(('model', sheet))
    if not src or src[:3] != (_SHEETS[sheet], 128, 64):
        raise ValueError(f'Unexpected shop artwork {sheet} in {number}')
    image = Image.frombytes('RGBA', src[1:3], src[3])
    return image.crop((u, v, u + 30, v + 30))


def _paint(textures, number, name):
    """Separate the two pigments before applying the wear in the alpha."""
    mark = _mark(textures, number, name)
    rgb = np.array(mark.convert('RGB'), float)
    red = rgb[..., 0]
    low, high = np.percentile(red, (10, 90))
    dark = np.median(rgb[red <= low], axis=0)
    light = np.median(rgb[red >= high], axis=0)

    # A monotone ramp narrows the transition without ringing on either side.
    size = (_SIZE, _SIZE)
    field = mark.getchannel('R').resize(size, Image.Resampling.BILINEAR)
    field = np.asarray(field.filter(ImageFilter.GaussianBlur(1.8)), float)
    mask = (field - low) / max(1., high - low)
    blend = np.clip((mask - .39) / .22, 0, 1)[..., None]
    wear = np.asarray(mark.getchannel('A').resize(size), float)[..., None] / 136

    if number == 246:
        # The hanging boards have their own patina baked into the timber.
        stable = name == 'k_choko'
        box = (16, 82, 44, 110) if stable else (8, 207, 36, 236)
        _, w, h, pixels = textures['model', 'l']
        board = Image.frombytes('RGBA', (w, h), pixels).crop(box)
        tone = np.asarray(board.convert('L').resize(size), float)[..., None]
        if stable:
            dark = np.array([49, 56, 65])
            light = np.array([211, 176, 94]) * np.clip(tone / 139, .57, 1.13)
        else:
            dark = np.array([55, 54, 56])
            light = np.array([164, 153, 131]) * np.clip(tone / 135, .68, 1.15)
    elif name == 'k_choko':
        light = light * [1.28, 1.23, 1.12] * (.59 + .5 * wear)
        dark = dark * (.68 + .37 * wear)
    else:
        light = light * [1.13, 1.04, .91] * (.57 + .58 * wear)
        dark = dark * (1.37 - .4 * wear)

    color = (1. - blend) * dark + blend * light
    return Image.fromarray(color.clip(0, 255).astype('uint8'))


def _panel(mesh, width, height, depth, slot, count, side):
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    points = np.array([(depth + .026, v * (height + .01), u * (width + .01))
                       for u, v in corners])
    uv = [((slot + .5 + .495 * u * side) / count, .5 + .495 * v)
          for u, v in corners]
    mesh.face(points, uv, False)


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


def _inset(path):
    """Stop the inlay short of the rail so their end caps never coincide."""
    strip = np.array(path)
    ends = strip[[1, -2]] - strip[[0, -1]]
    strip[[0, -1]] += .014 * ends / np.linalg.norm(ends, axis=1)[:, None]
    return strip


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
        _rail(gold, _inset(edge), [(-.049, .05), (-.039, .077),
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
        _rail(gold, _inset(path), [(-.068, .08), (-.054, .116),
                                   (-.03, .119), (-.022, .069)], taper=True)
    for u in (-.43, 0., .43):
        _stud(gold, u, .599, .061, .046, .065)


def _bracket(iron, gold, stable):
    """Follow the iron arm from its socket to the diamond at the tip."""
    if stable:
        path = [(-.18, -.065), (-.39, -.146), (-.529, -.267), (-.625, -.444),
                (-.674, -.75), (-1.5, -.75)]
    else:
        path = [(-.18, -.05), (-.35, -.1), (-.427, -.19), (-.495, -.448),
                (-.721, -.672), (-1.038, -.799), (-1.4, -.825)]
    _rail(iron, path, [(-.047, 0.), (-.031, .04), (.031, .04), (.047, 0.)])
    _rail(gold, _inset(path), [(-.01, .036), (-.007, .047), (.007, .047),
                               (.01, .036)], .75)
    for a, b in (np.array(path[:2]), np.array(path[-2:])):
        axis = (b - a) / np.linalg.norm(b - a)
        pos = a + .103 * axis
        _rail(gold, [pos - .026 * axis, pos + .026 * axis],
              [(-.066, 0.), (-.048, .061), (.048, .061), (.066, 0.)])
    _stud(gold, *path[-1], .065, .052, .073)
    for y in (-.124, .19):
        _stud(gold, -.09, y, .136, .058, .063)
    # The scroll joins the mounting plate to the inside of the bend.
    stem = [(-.174, -.19), (-.212, -.307), (-.257, -.397), (-.326, -.469),
            (-.41, -.515), (-.498, -.526), (-.583, -.504), (-.63, -.467)]
    turn = [(-.21, -.31), (-.216, -.395), (-.248, -.452), (-.305, -.473),
            (-.356, -.454), (-.379, -.412), (-.374, -.366), (-.344, -.34),
            (-.308, -.34), (-.29, -.364)]
    scale = [1. if stable else .85, 1.]
    _rail(iron, np.array(stem) * scale,
          [(-.025, 0.), (-.015, .031), (.015, .031), (.025, 0.)])
    _rail(gold, np.array(turn) * scale,
          [(-.016, 0.), (-.011, .024), (.011, .024), (.016, 0.)], .9)


def _board(stable, easel, slot, count):
    wood, gold = bastok_arch.Mesh(), bastok_arch.Mesh()
    iron, brass = bastok_arch.Mesh(), bastok_arch.Mesh()
    if easel:
        size = (.328, .294, 0.)
        center = (0., -.91188, -.34939)
        # The stand leans back. Its face normal is (0, -.23, -.973).
        rotation = (-math.pi / 2, math.acos(.23), -math.pi / 2)
        for y, lip in ((-.479, .032), (.463, .04)):
            _rail(wood, [(-.499, y), (.499, y)],
                  [(-.032, .025), (-.019, .073), (.019, .073), (lip, .025)])
            _rail(gold, [(-.482, y), (.482, y)],
                  [(-.012, .07), (-.007, .082), (.007, .082), (.012, .07)])
        for u in (-.398, .398):
            for y in (-.479, .463):
                _stud(gold, u, y, .071, .025, .031)
    elif stable:
        size = (.358, .353, .125)
        center = (0., .1495, -1.5)
        rotation = (0., 0., 0.)
        _crest(wood, gold)
    else:
        size = (.355, .355, .033)
        center = (0., .036, -1.4)
        rotation = (0., 0., 0.)
        _shop_trim(wood, gold)
    _frame(wood, gold, *size)
    if not easel:
        _bracket(iron, brass, stable)

    parts = [bastok_arch.Mesh() for _ in range(4)]
    for side in (1,) if easel else (-1, 1):
        face = dict(pos=center, scale=(side, 1., 1.), rot=rotation)
        paint = bastok_arch.Mesh()
        _panel(paint, *size, slot, count, side)
        for mesh, part in zip(parts, (wood, gold, paint)):
            san_arch.place(mesh, part, face)
        if not easel:
            face['pos'] = (0., 0., 0.)
            san_arch.place(parts[1], brass, face)
            san_arch.place(parts[3], iron, face)
    return parts


def _validate(number, name, models):
    subs = models.get(name, {}).get('subs', ())
    draws = {(s['mesh_hash'], s['tex_key'], s['flags']) for s in subs}
    if name in _EASELS:
        wood, sheet = 0x97546d50733f1403, 'e_kanban'
        mark, key = _EASELS[name]
    else:
        wood, sheet = _SHOPS[number][name], _TIMBER[number][0]
        key = name.removesuffix('1')
        mark = _MARKS[key][0]
    required = {(wood, ('model', sheet), 0)}
    if number == 244:
        required.add((mark, ('model', 'sin_1'), 32768))
        if name not in _EASELS:
            arm = 0xb7b9620700fb191b if key == 'k_choko' else 0x5ad69bbfdee40f19
            required.add((arm, ('model', 'bronze'), 0))
    if not required <= draws:
        raise ValueError(f'Unexpected sign mesh {name} in {number}')
    return key


def _collar(mesh, profile, cut, stone=False):
    """Wrap the shaft and its offset footing with clipped square sections."""
    # Each side of the original block takes half the strip on the sheet.
    # Opposite faces mirror it. The narrow joins cover the corner cuts.
    spans = ((.018, .482), (.482, .518), (.518, .982), (.982, .998),
             (.982, .518), (.518, .482), (.482, .018), (.018, .002))
    rings = []
    for height, r, _ in profile:
        c = r - cut
        outline = [(-r, c), (-c, r), (c, r), (r, c),
                   (r, -c), (c, -r), (-c, -r), (-r, -c)]
        rings.append(np.array([(x - .0005, -height, z + .023)
                               for x, z in outline]))
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        h, _, shade = profile[i]
        top = profile[i + 1][0]
        for j in range(8):
            uv = _UV
            if stone:
                u, v = spans[j]
                low, high = .99 - .94 * h, .99 - .94 * top
                uv = [(u, low), (u, high), (v, high), (v, low)]
            mesh.face([a[j - 1], b[j - 1], b[j], a[j]], uv, True, shade)


def _post(stone, iron, gilt):
    """Seat the shoe between the stone shoulder and the painted shaft seam."""
    _collar(stone, [(-.006, .429, .63), (.028, .429, .83), (.079, .422, 1.),
                    (.895, .36, .71), (.917, .358, .94), (.941, .368, .94),
                    (.987, .368, 1.), (1.035, .326, .62), (1.043, .278, 1.)],
            .032, stone=True)
    _collar(iron, [(1.03, .312, .73), (1.055, .32, .91), (1.099, .32, .98),
                   (1.148, .275, .94), (1.244, .271, .74), (1.26, .285, .76),
                   (1.301, .285, .86), (1.319, .27, .6), (1.328, .238, .61)],
            .03)
    _collar(gilt, [(1.247, .272, .52), (1.263, .289, .62),
                   (1.286, .289, .58), (1.297, .277, .48)], .03)


def _granite(mesh, textures):
    """Use the same pits for stone color and relief."""
    sheet = textures.get(('model', 'e'))
    if not sheet or sheet[:3] != (0x4278fe3430b77ffb, 256, 128):
        raise ValueError('Unexpected sign post artwork')
    crop = Image.frombytes('RGBA', sheet[1:3], sheet[3]).crop((32, 26, 64, 64))
    image = crop.convert('RGB').resize((256, 160))
    rng = np.random.default_rng(246)
    bed = Image.fromarray(rng.normal(size=(56, 88)).astype('f'))
    grain = np.asarray(bed.resize(image.size))
    grit = rng.normal(size=grain.shape)
    pits = np.clip(-grain - .58 * grit - 1.15, 0., 1.)
    tone = 8 * grain + 6 * grit - 27 * pits
    rgb = np.asarray(image, float) + tone[..., None]
    # The foot of the iron shoe shades the stone below it.
    height = np.linspace(1., 0., len(rgb))[:, None, None]
    rgb *= 1.12 - .26 * height**5
    tex = Image.fromarray(np.clip(rgb, 0, 255).astype('uint8'))
    post = mesh.primitive('sign_granite', tex, divisor=1)
    dy, dx = np.gradient(.13 * grain + .04 * grit - .12 * pits)
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    data = np.clip(127.5 * (normal + 1), 0, 255).astype('uint8')
    post['normal_png'] = pbr_model_export.encode_png_rgba(
        *image.size, Image.fromarray(data).convert('RGBA').tobytes())
    return post


def _mount_posts(iron, gold, objects, models, textures):
    posts = [item for item in objects if item['name'] == 'k_hasira']
    if not posts:
        return []
    draws = models.get('k_hasira', {}).get('subs', ())
    expected = {(0x5f774682a3ce3b82, ('model', 's'), 0),
                (0x34422b7244c77013, ('model', 'e'), 0)}
    if {(s['mesh_hash'], s['tex_key'], s['flags']) for s in draws} != expected:
        raise ValueError('Unexpected sign post mesh')
    stone = bastok_arch.Mesh()
    base, shoe, rim = [bastok_arch.Mesh() for _ in range(3)]
    _post(base, shoe, rim)
    for item in posts:
        san_arch.place(stone, base, item)
        san_arch.place(iron, shoe, item)
        san_arch.place(gold, rim, item)
    return [_granite(stone, textures)]


def signs(number, objects, models, textures):
    """Fit the original shop marks and their hardware to both districts."""
    survey = set(_SHOPS[number])
    if number == 244:
        survey.update(_EASELS)
    marks = list(_MARKS) if number == 244 else ['k_choko', 'k_zakka']
    shapes = {}
    parts = [bastok_arch.Mesh() for _ in range(4)]
    for item in objects:
        name = item['name']
        if name not in survey:
            continue
        if name not in shapes:
            key = _validate(number, name, models)
            shapes[name] = _board(key == 'k_choko', name in _EASELS,
                                  marks.index(key), len(marks))
        for mesh, part in zip(parts, shapes[name]):
            if part.tris:
                san_arch.place(mesh, part, item)
    if not shapes:
        raise ValueError(f'No shop signs in zone {number}')
    atlas = Image.new('RGB', (_SIZE * len(marks), _SIZE))
    for i, name in enumerate(marks):
        atlas.paste(_paint(textures, number, name), (i * _SIZE, 0))
    timber, gilt = _materials(textures, number)
    wood, gold, paint, iron = parts
    posts = []
    if number == 246:
        posts = _mount_posts(iron, gold, objects, models, textures)
    trim = gold.primitive('sign_gilt', gilt, divisor=1)
    trim.update(metallic=.38, roughness=.44)
    result = [wood.primitive('sign_wood', timber, divisor=1), trim,
              paint.primitive('sign_paint', atlas, divisor=1)]
    if iron.tris:
        metal = gilt.convert('L').point(lambda v: v * .4).convert('RGB')
        arm = iron.primitive('sign_iron', metal, divisor=1)
        arm.update(metallic=.52, roughness=.5)
        result.append(arm)
    return result + posts
