"""Fit oak, fired clay and cast trim to Jeuno's casks and planters."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import pbr_model_export
from pbr import san_arch

_X, _DOWN, _Z = np.eye(3)
_CASKS = {
    244: ('talu', 0xd20eff2465c1059b, 'komono_1', (193, 108, 255, 132)),
    245: ('c_talu', 0xb57284e970e3f489, 'cho_01', (193, 225, 215, 254)),
    246: ('talu', 0x5a6ea01e27e318d3, 'e', (193, 20, 255, 45)),
}
_TROUGH = ('_ju_w03_h', 0x1915e1275ee4a67b, 'ju_w03c')
_URNS = [('_ju_w01_h', 0x17414816e16362f7, 'ju_w01c'),
         ('_ju_w02_h', 0x96c59952c8c0a305, 'ju_w02c')]
_IRON = ((.02, .02), (.02, .98), (.48, .98), (.48, .02))
_BRASS = tuple((u + .5, v) for u, v in _IRON)

# The viewer samples one mip level per prop. Filter the grain before packing.
_MAP_SIZES = {
    'oak': (512, 384),
    'hardware': (192, 32),
    'ju_w01c': (384, 480),
    'ju_w02c': (208, 260),
    'ju_w03c': (352, 80),
}


def _image(textures, name):
    _, width, height, data = textures['model', name]
    return Image.frombytes('RGBA', (width, height), data).convert('RGB')


def _noise(rng, size, width, height):
    samples = rng.standard_normal((height, width)).astype('f')
    return np.asarray(Image.fromarray(samples).resize(size))


def _material(mesh, name, color, relief, rough, metal=0.):
    """Bake the same wear into the colour, slope and finish."""
    size = _MAP_SIZES[name]

    def pixels(rgb):
        image = Image.fromarray(np.clip(rgb, 0, 255).astype('uint8'))
        return image.resize(size, Image.Resampling.LANCZOS)

    def png(rgb):
        image = pixels(rgb).convert('RGBA')
        return pbr_model_export.encode_png_rgba(*image.size, image.tobytes())

    height = Image.fromarray(relief.astype('f'))
    filtered = height.resize(size, Image.Resampling.LANCZOS)
    dy, dx = np.gradient(np.asarray(filtered), height.height / size[1],
                         height.width / size[0])
    normal = np.stack((-dx, -dy, np.ones_like(dx)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    orm = np.empty_like(color)
    orm[..., 0] = 1.
    orm[..., 1] = rough
    orm[..., 2] = metal
    part = mesh.primitive(name, pixels(color), divisor=1)
    part.update(normal_png=png(128 + 127 * normal), orm_png=png(255 * orm))
    return part


def _patina(mesh):
    """Keep the rubbed edges bright and let oxide collect in the grooves."""
    size = (192, 64)
    rng = np.random.default_rng(77)
    y = np.arange(64)[:, None]
    scale = _noise(rng, size, 16, 7)
    pits = _noise(rng, size, 96, 36)
    scratches = _noise(rng, size, 8, 64)
    edge = abs(y - 31.5)
    rim = np.exp(-((edge - 26) / 3)**2)
    cut = np.exp(-((edge - 20) / 1.7)**2)
    stain = np.clip(.54 * scale + .32 * pits + cut - .51, 0., 1.)
    tone = 1. + .64 * rim - .31 * cut + .08 * pits + .061 * scratches
    iron = tone[..., None] * [88, 85, 81] + stain[..., None] * [18, -10, -24]
    brass = tone[..., None] * [183, 143, 89] + stain[..., None] * [-81, -19, 5]
    relief = .53 * rim - .48 * cut + .07 * pits + .05 * scratches
    rough = .54 - .18 * rim + .18 * stain
    metal = .49 + .17 * rim - .31 * stain
    return _material(mesh, 'hardware', np.hstack((iron, brass)),
                     np.tile(relief, 2), np.tile(rough, 2), np.tile(metal, 2))


def _oak(mesh, image, crop):
    """Bend the grain around knots. Keep the local wood under the fibres."""
    wood = image.crop(crop)
    if wood.width < wood.height:
        wood = wood.transpose(Image.Transpose.ROTATE_90)
    size = (768, 512)
    y, x = np.indices(size[::-1])
    x = x / 1.5
    rng = np.random.default_rng(31)
    wave = x + 2.8 * _noise(rng, size, 13, 4) + _noise(rng, size, 31, 10)
    knots = np.zeros_like(wave)
    pores = _noise(rng, size, 404, 60)
    for u, v in [(43, 76), (149, 308), (289, 166), (365, 420), (483, 237)]:
        radius = np.hypot((wave - u) / 10, (y - v) / 18)
        wave -= 1.75 * (wave - u) * np.exp(-radius * .74)
        knots += np.exp(-radius**2) * (.6 + .4 * np.cos(radius * 14 + pores))
    wave *= 1.5
    left = np.floor(wave).astype(int)
    offset = wave - left
    fibers = _noise(rng, size, 306, 18) + .56 * _noise(rng, size, 768, 43)
    grain = ((1 - offset) * fibers[y, left % size[0]] +
             offset * fibers[y, (left + 1) % size[0]])
    checks = np.clip(-grain - .41 * pores - .88, 0., 1.)
    edge = abs(x % 64 - 31.5)
    seam = np.clip((edge - 29.) / 2., 0., 1.)
    wear = np.exp(-((edge - 27.8) / 2.)**2)
    rays = np.clip(_noise(rng, size, 135, 448) - 1.3, 0., 1.)
    tone = (1. + .108 * grain - .113 * checks + .048 * pores - .43 * knots -
            .52 * seam + .15 * wear + .14 * rays +
            .1 * _noise(rng, size, 59, 6))
    wood = np.asarray(wood.resize(size), dtype='f')
    oak = (.46 * wood + .54 * wood.mean((0, 1))) * [1.59, 1.33, 1.06]
    relief = .16 * grain + .064 * pores - .24 * checks - .32 * knots - .6 * seam
    rough = .69 + .085 * checks + .043 * pores + .1 * knots
    return _material(mesh, 'oak', oak * tone[..., None], relief, rough)


def _urn_sheet(image, small):
    """Give the shoulder, belly and soil separate parts of the atlas."""
    neck = image.crop((12, 70, 52, 84)).resize((512, 192))
    wall = np.array(image.crop((0, 84, 128, 127)), dtype='f')
    # The top corners of each painted panel taper into black padding.
    for side in (0, 64):
        gap = np.arange(side - 3, side + 3)
        wall[:12, gap] = np.linspace(wall[:12, side - 4], wall[:12, side + 3],
                                     8, axis=1)[:, 1:-1]
    wall = .76 * wall + .24 * wall.mean(axis=1, keepdims=True)
    body = Image.fromarray(wall.astype('uint8')).resize((512, 320))
    bed = (97, 33, 127, 63) if small else (97, 49, 111, 63)
    soil = image.crop(bed).resize((128, 128))
    return np.vstack((neck, body, np.tile(soil, (1, 4, 1)))).astype('f')


def _border(level, phase):
    """Echo the painted braid in the slip under the rim."""
    line = abs(abs(level) - .55 * abs(np.cos(phase)))
    scroll = np.clip((.099 - line) / .051, 0., 1.)
    edge = np.exp(-((line - .132) / .037)**2)
    bead = np.clip((.089 - abs(abs(level) - .97)) / .058, 0., 1.)
    groove = np.exp(-((abs(level) - 1.13) / .066)**2)
    return scroll + bead - .56 * edge - .74 * groove


def _flutes(wash, mottling, pits):
    """Trace the worn diagonal ridges and wheel marks on the clay."""
    y, x = np.indices(wash.shape, dtype='f')
    row = 84 + (y + .5) * 43 / len(y) + .07 * wash + .032 * mottling
    wear = np.clip(.82 + .21 * wash + .19 * mottling - .35 * pits, 0, 1)
    marks = np.zeros_like(row)
    for center, strength in ((86.6, .5), (90.4, 1.), (91.6, .47), (94.6, .55),
                             (112.4, .73), (113.7, .5), (116.3, .95)):
        offset = row - center
        crest = np.exp(-(offset / .29)**2)
        cut = np.exp(-((offset - .47) / .33)**2)
        marks += strength * (crest - .78 * cut)

    # Ten raised twists cross the two panels of a half turn.
    v = row - 103.3
    phase = (x + .5) * 128 / x.shape[1] + .93 * v - 4.9
    phase += .25 * wash + .1 * mottling
    u = (phase / 6.4 + 1.) % 2 - 1.
    v /= 8.45
    u += .13 * np.sin(v * 4.5) * np.cos(u * math.pi / 2)
    radius = np.hypot(u, v)
    roll = np.clip(1. - radius**2, 0., 1.)
    roll -= .32 * np.clip(1.3 - abs(v), 0, 1)
    edge = np.exp(-((radius - .72) / .096)**2)
    edge -= .82 * np.exp(-((radius - .91) / .114)**2)
    edge -= .55 * np.exp(-((radius - .53) / .108)**2)
    return (marks + .86 * roll + .78 * edge) * wear


def _finish_wall(wall, small):
    """Filter the distant green urns and blend the join on both sizes."""
    if small:
        for _ in range(2):
            across = np.roll(wall, 2, axis=1) + np.roll(wall, -2, axis=1)
            down = np.roll(wall, 1, axis=0) + np.roll(wall, -1, axis=0)
            down[0] = wall[0] + wall[1]
            down[-1] = wall[-1] + wall[-2]
            wall[:] = .5 * wall + .125 * (across + down)
    wall[:, [0, -1]] = wall[:, [0, -1]].mean(axis=1, keepdims=True)


def _pottery(mesh, name, image):
    """Leave the painted braid visible through the mineral flecks."""
    trough = name == _TROUGH[2]
    small = name == _URNS[1][2]
    if trough:
        wall = image.crop((1, 101, 127, 127)).resize((704, 160))
        clay = np.asarray(wall, dtype='f')
        y, x = np.mgrid[:160, :704]
        level = (y - 44.) / 26
        phase = 10 * math.pi * x / 704
    else:
        clay = _urn_sheet(image, small)
        y, x = np.mgrid[:640, :512]
        level = (y - 96.) / 47
        phase = 4 * math.pi * (x - 5) / 502
    size = clay.shape[1::-1]
    rng = np.random.default_rng(143)
    w, h = size
    specks = rng.standard_normal((h, w)).astype('f')
    mottling = _noise(rng, size, w // 8, h // 8)
    wash = _noise(rng, size, w // 29, h // 43)
    pits = np.clip(-.72 * specks - .49 * mottling - .27 * wash - 1., 0., 1.)
    throwing = _noise(rng, size, 6, h // 3)
    flecks = .05 * specks + .042 * mottling + .036 * wash - .13 * pits
    band = _border(level, phase) * np.clip(.92 + .16 * wash - .4 * pits, 0, 1)
    tone = 1. + flecks + .031 * throwing
    tint = [1.05, 1.06, 1.] if small else [1.28, 1.15, 1.]
    relief = .049 * specks + .084 * mottling + .084 * throwing - .21 * pits
    relief += .49 * band
    rough = (.72 if trough else .51) + .05 * wash + .16 * pits - .1 * band
    color = clay * tint * tone[..., None]
    if not trough:
        patina = np.clip(1. - abs(level)**6, 0., 1.) * (.32 + .11 * wash)
        color += patina[..., None] * ([57, 97, 91] - color)
        rough[512:] = .92
        body = slice(192, 512)
        flutes = _flutes(wash[body], mottling[body], pits[body])
        grain = 2.5 * throwing[body] + 4.5 * mottling[body]
        color[body] += flutes[..., None] * [51, 44, 34] + grain[..., None]
        relief[body] += .89 * flutes
        rough[body] -= .073 * flutes
        for layer in (color, relief, rough):
            _finish_wall(layer[body], small)
    color += band[..., None] * [82, 74, 54]
    return _material(mesh, name, color, relief, rough)


def _circle(sides):
    angles = math.tau * np.arange(sides) / sides
    return np.outer(np.cos(angles), _X) + np.outer(np.sin(angles), _Z)


def _bowl(mesh, rings, u, v, shades, panels=1):
    """Share normals across the turned body, including the UV folds."""
    along = np.roll(rings, -1, axis=1) - np.roll(rings, 1, axis=1)
    normals = np.cross(np.gradient(rings, axis=0), along)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    count = len(rings[0])
    sides = count // panels
    stride = len(u)
    # A split panel has an extra vertex for the far end of the texture.
    for first in range(0, count, sides):
        for row, ring in enumerate(rings):
            start = len(mesh.verts)
            color = (shades[row],) * 3 + (1.,)
            for i, s in enumerate(u):
                j = (first + i) % count
                uv = (s, v[row])
                mesh.verts.append((ring[j], normals[row, j], color, uv))
                if row and i < sides:
                    a = start + i
                    b = start + (i + 1) % stride
                    mesh.tris.extend(((a - stride, b, a),
                                      (a - stride, b - stride, b)))


def _trim(mesh, rings, uv=_BRASS, shade=1.):
    """Follow the outline from the inner lip around to the underside."""
    for top, bottom in zip(rings, rings[1:]):
        for i in range(len(top)):
            mesh.face([top[i - 1], bottom[i - 1], bottom[i], top[i]], uv,
                      True, shade)


def _turn(mesh, profile, uv=_BRASS, sides=24, center=0., shade=1.):
    axes = _circle(sides)
    rings = [center + y * _DOWN + radius * axes for y, radius in profile]
    _trim(mesh, rings, uv, shade)


def _stud(mesh, center, axis, width, height, depth):
    """A tapered rivet head with a raised center."""
    across = np.cross(_DOWN, axis)
    across /= np.linalg.norm(across)
    down = np.cross(axis, across)
    angles = np.arange(6) * math.tau / 6
    ring = (width * np.outer(np.cos(angles), across) +
            height * np.outer(np.sin(angles), down))
    rim = center + ring
    crown = center + .74 * ring + .63 * depth * axis
    tip = center + depth * axis
    for i in range(6):
        mesh.face([rim[i - 1], rim[i], crown[i], crown[i - 1]], _BRASS, True)
        mesh.face([crown[i - 1], crown[i], tip],
                  [(.63, .075), (.84, .075), (.75, .53)], True,
                  .79 if i % 2 else 1.)


def _staves(mesh):
    """Bevel both edges of each stave into the seam."""
    profile = [(-1.29, .426), (-1.034, .519), (-.646, .573),
               (-.258, .519), (-.004, .426)]
    for i in range(16):
        angles = (i + np.array([0., .048, .952, 1.])) * math.tau / 16
        axes = np.outer(np.cos(angles), _X) + np.outer(np.sin(angles), _Z)
        u = (i % 8 + np.array([.01, .055, .945, .99])) / 8
        bevel = np.array([.01, 0., 0., .01])[:, None]
        panels = [(y * _DOWN + axes * (r - bevel), 1. + y / 1.31)
                  for y, r in profile]
        tone = 1. - .038 * (5 * i % 6)
        for (a, v), (b, w) in zip(panels, panels[1:]):
            for j, light in enumerate((.65, 1., .55)):
                left, right = u[j:j + 2]
                uv = [(left, v), (left, w), (right, w), (right, v)]
                mesh.face([a[j], b[j], b[j + 1], a[j + 1]],
                          uv, True, tone * light)


def _heads(mesh):
    """Cap both ends of the barrels laid on their sides in Lower Jeuno."""
    for sign in (-1, 1):
        y = -.646 + sign * .652
        edge = _circle(16) * .415
        uv = .5 + edge[:, ::2] * [.76, .57]
        mesh.face(y * _DOWN + edge, uv, sign < 0, .92)
        lip = .668 if sign < 0 else .655
        profile = [(.652, .368), (lip, .382), (lip, .409), (.639, .422)]
        points = [(-.646 + sign * depth, r) for depth, r in profile]
        _turn(mesh, points[::-sign], [(.26, .35), (.27, .45),
                                      (.36, .45), (.37, .35)], 16)


def _hoops(mesh):
    def band(sign, profile):
        points = [(-.646 + sign * y, r) for y, r in profile]
        _turn(mesh, points[::sign], _IRON, 16)

    for sign in (-1, 1):
        band(sign, [(.269, .52), (.28, .554), (.356, .539), (.366, .502)])
        band(sign, [(.562, .438), (.57, .471), (.635, .447), (.646, .397)])
        # Seat each rivet on the flat of a hoop, clear of the stave seam.
        for axis in _circle(32)[1::4]:
            center = (-.646 + sign * .318) * _DOWN + .525 * axis
            _stud(mesh, center, axis, .026, .026, .024)


def _trough(mesh, stone):
    """The long trough tapers faster at the tips than at the sides."""
    lip = np.array([[1.909, 0], [1.689, .197], [1.331, .293],
                    [.718, .383], [0., .414]])
    bowl = np.array([[1.71, 0], [1.54, .137], [1.331, .254],
                     [.718, .332], [0., .359]])

    def reflect(section, y):
        section = np.asarray(section)
        half = np.vstack((section, section[-2::-1] * [-1, 1]))
        ring = np.vstack((half, -half[1:-1]))
        return ring[:, :1] * _X + y * _DOWN + ring[:, 1:] * _Z

    def rim(y, offset):
        section = lip + (y + .73) / .296 * (bowl - lip)
        section += offset * np.array([[1, 0], [.41, .91], [.2, .98],
                                      [.09, 1.], [0, 1.]])
        return reflect(section, y)

    walls = [rim(y, r) for y, r in [(-.688, .014), (-.648, .017),
                                    (-.555, .024), (-.445, .015)]]
    walls.append(reflect([[1.612, 0], [1.46, .119], [1.34, .185],
                          [.71, .291], [0., .315]], -.344))
    walls.append(reflect([[1.363, 0], [1.24, .071], [1., .139],
                          [.687, .208], [0., .266]], -.221))
    walls.append(reflect([[.73, 0], [.622, .032], [.43, .073],
                          [.22, .094], [0., .102]], -.178))
    u = [.012, .124, .25, .50, .75, .50, .25, .124]
    _bowl(stone, walls, u * 2,
          [.018, .092, .33, .573, .78, .93, .988],
          [.57, .88, 1., .76, .84, .66, .51])

    _trim(mesh, [rim(y, r) for y, r in [(-.718, -.06), (-.751, -.04),
                                         (-.751, .022), (-.73, .047),
                                         (-.679, .04), (-.661, -.006)]])
    _trim(mesh, [rim(y, r) for y, r in [(-.48, -.01), (-.469, .022),
                                         (-.433, .028), (-.42, -.035)]],
          shade=.84)
    for sign in (-1, 1):
        _turn(mesh, [(-.43, .23), (-.352, .226), (-.318, .148),
                     (-.25, .104), (-.19, .114), (-.145, .177),
                     (-.125, .22), (-.074, .247), (-.056, .224)],
              sides=12, center=1.245 * sign * _X, shade=.78)
        for x, z in [(-1.15, .309), (-.58, .362), (0., .394),
                     (.58, .362), (1.15, .309)]:
            center = x * _X - .575 * _DOWN + sign * z * _Z
            axis = .117 * x * _X - .17 * _DOWN + sign * _Z
            _stud(mesh, center, axis / np.linalg.norm(axis), .107, .084, .059)


def _handles(mesh, small):
    """Sweep round stock along the two original handles."""
    path = np.array([[-.907, .481], [-.937, .555], [-.922, .613],
                     [-.878, .666], [-.815, .684], [-.752, .667],
                     [-.698, .613]])
    if small:
        path *= [.802, .721]
    for sign in (-1, 1):
        points = path[:, :1] * _DOWN + path[:, 1:] * sign * _Z
        across = np.cross(_X, np.gradient(points, axis=0))
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        section = _circle(6) * (.029 if small else .036)
        rings = [p + section[:, :1] * _X + section[:, 2:] * side
                 for p, side in zip(points, across)]
        _trim(mesh, rings)


def _urn(clay, metal, small):
    """Wrap the four painted panels around the curved belly."""
    scale = .802 if small else 1.
    radii = ([.35, .428, .544, .666, .69, .671, .435] if small else
             [.43, .632, .712, .748, .771, .735, .535])
    heights = [-.803, -.65, -.5, -.365, -.241, -.006]
    rows = [.304, .378, .475, .555, .635, .785]
    axes = _circle(32)
    # Each half turn starts 45 degrees from the handle axis.
    start = np.roll(axes, -4, axis=0)
    levels = [scale * y * _DOWN + radius * start
              for y, radius in zip(heights, radii[1:])]
    u = np.linspace(.001, .999, 17)
    _bowl(clay, levels, u, rows, [.91, .99, 1., 1., .91, .62], panels=2)
    _collar(clay, scale, radii[:2], axes)
    soil = _circle(24)
    clay.face(scale * (.354 * soil - 1.104 * _DOWN),
              [.125, .9] + soil[:, ::2] * [.118, .094], True)
    neck = [(-1.108, .346), (-1.151, .372), (-1.151, .442),
            (-1.123, .469), (-1.072, .464), (-1.051, .439),
            (-1.03, .465), (-1.007, .442)]
    _turn(metal, [(y * scale, r * scale) for y, r in neck])
    _handles(metal, small)
    shoulder = radii[1]
    _turn(metal, [(-.86 * scale, shoulder - .08),
                  (-.858 * scale, shoulder - .014),
                  (-.82 * scale, shoulder + .022),
                  (-.792 * scale, shoulder + .026),
                  (-.774 * scale, shoulder - .01)], shade=.9)
    radius = .652 if small else .726
    _turn(metal, [(-.175 * scale, radius - .115),
                  (-.14 * scale, radius - .043),
                  (-.109 * scale, radius - .05),
                  (-.06 * scale, radius - .112),
                  (-.021 * scale, radius - .107),
                  (0., radius - .132)], shade=.86)


def _collar(clay, scale, radii, axes):
    """Frame the painted slip between two beads on the shoulder."""
    t = np.array([0., .2, .24, .27, .31, .69, .73, .76, .8, 1.])
    bead = np.array([0., 0., .01, .01, 0., 0., .01, .01, 0., 0.])
    radius = radii[0] + (radii[1] - radii[0]) * t + scale * bead
    collar = [scale * (-1.05 + .247 * v) * _DOWN + r * axes
              for v, r in zip(t, radius)]
    repeat = abs(np.arange(32) % 8 - 4) / 2 - 1
    u = .5 + .49 * repeat
    _bowl(clay, collar, u, .004 + .292 * t,
          [.79, .91, 1., 1., .95, .95, 1., 1., .91, .79])


def craft(number, objects, models, textures):
    """Build a zone overlay from surveyed fixtures and their own artwork."""
    barrel, key, sheet, crop = _CASKS[number]
    survey = [(barrel, key, sheet), _TROUGH]
    if number != 246:
        survey.extend(_URNS)
    local = {}
    for name, key, sheet in survey:
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and not s['flags'] and
                   s['tex_key'] == ('model', sheet) for s in subs):
            raise ValueError(f'Unexpected container mesh {name} in {number}')
        parts = {'hardware': bastok_arch.Mesh()}
        if name == barrel:
            parts['oak'] = bastok_arch.Mesh()
            _staves(parts['oak'])
            _heads(parts['oak'])
            _hoops(parts['hardware'])
        elif name == _TROUGH[0]:
            parts[sheet] = bastok_arch.Mesh()
            _trough(parts['hardware'], parts[sheet])
        else:
            parts[sheet] = bastok_arch.Mesh()
            _urn(parts[sheet], parts['hardware'], name == _URNS[1][0])
        local[name] = parts
    # Turn the grain on adjacent casks without moving the hoops.
    boards = local[barrel]['oak']
    reversed_oak = bastok_arch.Mesh()
    reversed_oak.verts = [(p, n, c, (1 - u, 1 - v))
                          for p, n, c, (u, v) in boards.verts]
    reversed_oak.tris = boards.tris
    meshes = {}
    for item in objects:
        for mat, part in local.get(item['name'], {}).items():
            dest = meshes.setdefault(mat, bastok_arch.Mesh())
            if mat == 'oak' and item.get('index', 0) % 2:
                part = reversed_oak
            san_arch.place(dest, part, item)
    if not meshes:
        raise ValueError(f'No containers in zone {number}')
    result = []
    for mat, mesh in meshes.items():
        if mat == 'hardware':
            part = _patina(mesh)
        elif mat == 'oak':
            part = _oak(mesh, _image(textures, _CASKS[number][2]), crop)
        else:
            part = _pottery(mesh, mat, _image(textures, mat))
        result.append(part)
    return result
