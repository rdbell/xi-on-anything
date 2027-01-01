"""Plant the grassy slopes of West Sarutabaruta."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import forest_beds

ZONE = 115
_UP = np.array([0., -1., 0.])
# Elongated drifts follow the rise to the gate and the foot of the mesa.
# Each gives x, z, spread, bearing and the tallest grass in game units.
_GATE = (
    (17.1, 202.9, 1.5, .4, .64), (22.6, 202.4, 1.1, -.6, .52),
    (21.9, 204.3, 1.5, .23, .66), (24.8, 204.7, 1.9, .77, .76),
    (16.4, 205.7, 2.1, -.46, .79), (14.5, 206.7, 2.5, -.3, .98),
    (18.1, 208.5, 1.8, -.34, .68), (20.3, 210, 2, -.32, .64),
    (24.1, 208.6, 1.9, .11, .97), (26.8, 209.7, 2.3, .47, .91),
    (28.8, 210.3, 2.3, .4, 1.16), (31.5, 211, 2.1, .45, .91),
    (11.4, 211.7, 3.1, -.2, .99), (8.2, 212.3, 2.7, -.1, 1.3),
    (14.1, 214.1, 2.4, -.35, .93), (17.4, 214.9, 2.7, -.35, .76),
    (26.6, 216, 2.5, .32, .96), (30.3, 216.7, 2.8, .3, 1.14),
    (32, 218, 3.5, .4, 1.16), (5.3, 220, 4., -.3, 1.12),
    (9.8, 220.8, 3.7, -.31, .94), (17.6, 223.4, 3.4, -.5, 1.26),
    (22.3, 225.1, 3.9, -.6, 1.22), (33.6, 226.2, 4., 0, 1.28),
    (-1, 235, 4.3, -.4, 1.45), (13.4, 235.8, 5, -.1, 1.3),
    (24, 241.5, 3, .2, 1.1))
_PLAIN = (
    (118, -124, 3., -.8, 1.5), (116, -122, 2.6, -.5, 1.64),
    (115, -119, 3.3, -.7, 1.45), (114, -116, 3., -.5, 1.24),
    (117, -107, 4., .1, 1.54), (118, -104, 2.4, .56, 1.7),
    (115, -102, 4., -.4, 1.62), (110, -98, 4., .1, 1.37),
    (109, -111, 3.7, -.7, 1.47), (108, -108, 3., -.4, 1.47),
    (109, -126, 4., -.5, 1.64), (105, -129, 4.3, -.6, 1.31),
    (101, -132, 4., .2, 1.72), (101, -121, 4., -.2, 1.34),
    (100, -115, 3.7, .6, 1.5), (99, -103, 4., .5, 1.42),
    (93, -95, 4.5, -.1, 1.56), (87, -83, 4., -.3, 1.7),
    (85, -130, 5., .5, 1.75), (80, -123, 5., .3, 1.61),
    (74, -126, 5., .43, 1.7), (74, -92, 5., -.2, 1.5),
    (61, -119, 4.7, .54, 1.58), (51, -124, 4., .4, 1.55))


def _ground(source, center):
    """Ignore the path, stream, cliffs and blended copies of the floor."""
    objects, models, _, _ = source
    sheets = {('model', k): (forest_beds.GROUND,)
              for k in ('sar_kk1', 'sar_kk2')}
    tiles = {name: dict(subs=[s for s in model['subs'] if not s['flags']])
             for name, model in models.items()
             if name.startswith(('sal_yama', 'iwa_', 'miti_', 'daich_',
                                 'heich_', 'sar_mado'))}
    nearby = [o for o in objects if o['name'] in tiles and
              math.dist(o['pos'][::2], center) < 115]
    return forest_beds.Terrain((nearby, tiles, sheets, None), center, 78)


def _palette():
    """Light the straw tips and leave a dark throat on each flower."""
    colors = [(143, 168, 65), (205, 191, 93), (232, 190, 99),
              (255, 178, 37), (252, 115, 78), (232, 216, 255)]
    t, u = np.mgrid[0:1:64j, -1:1:32j]
    strips = []
    for i, color in enumerate(colors):
        shade = 1.05 - .44 * t + .12 * np.exp(-80 * u**2)
        if i >= 3:
            shade = 1.1 - .51 * t**3 + .05 * np.cos(u * 9)
        strips.append(shade[..., None] * color)
    return Image.fromarray(np.uint8(np.clip(np.hstack(strips), 0, 255)))


def _ribbon(mesh, rows, kind, tone):
    """Soft upward normals keep the two sides close in brightness."""
    base = len(mesh.verts)
    for center, side, t in rows:
        for sign in ((-1, 1) if side is not None else (0,)):
            p = center + sign * side if sign else center
            uv = ((kind + .5 + .43 * sign) / 6, .94 - .88 * t)
            light = tone * (.7 + .3 * t)
            mesh.verts.append((p, _UP, (light, light, light, 1.), uv))
    for i in range(len(mesh.verts) - base - 2):
        a = base + i
        mesh.tris.append((a + i % 2, a + 1 - i % 2, a + 2))


def _radial(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _flower(mesh, root, size, angle, kind):
    side = _radial(angle)
    head = root + size * (.28 * side + .91 * _UP)
    width = size * .014 * _radial(angle + math.pi / 2)
    _ribbon(mesh, [(root, width, 0.), (head, width * .6, .7)], 0, .66)
    axis = _UP * .8 + side * .6
    for i in range(5):
        turn = i * math.tau / 5
        ray = math.cos(turn) * (side * .8 - _UP * .6)
        ray += math.sin(turn) * _radial(angle + math.pi / 2)
        edge = .052 * size * np.cross(axis, ray)
        mid = head + size * (.089 * ray + .038 * axis)
        tip = head + size * (.127 * ray + .032 * axis)
        _ribbon(mesh, [(head, None, .05), (mid, edge, .77),
                       (tip, None, 1.)], kind, .98)


def _tuft(mesh, root, size, rng, bloom):
    phase = rng.uniform(0, math.tau)
    tone = rng.uniform(.54, .79)
    fan = .67 + .13 * math.cos(phase)
    for i in range(13):
        angle = phase + i * 2.4 + rng.uniform(-.28, .28)
        length = size * rng.uniform(.77, 1.14)
        ray = length * _radial(angle)
        side = length * rng.uniform(.018, .045) * _radial(angle + math.pi / 2)
        bend = fan * (1 - .066 * i) + .085 * math.sin(angle * 3)
        start = root + ray * .098
        elbow = start + length * _UP * (.54 - .24 * bend) + .34 * bend * ray
        end = start + length * _UP * (1.05 - bend) + bend * ray
        end[0] += .09 * length
        _ribbon(mesh, [(start, side * .58, 0.), (elbow, side, .56),
                       (end, None, 1.)], int(rng.random() < .4), tone)
    if bloom:
        for i in range(3):
            _flower(mesh, root, size * rng.uniform(.81, 1.19),
                    phase + i * 2.4, bloom)
    elif rng.random() < .52:
        ray = _radial(phase)
        tip = root + size * (1.17 * _UP + .28 * ray)
        side = .012 * size * _radial(phase + math.pi / 2)
        _ribbon(mesh, [(root, side, 0.), (tip - .25 * size * _UP, side, .6),
                       (tip - .13 * size * _UP, 2.8 * side, .84),
                       (tip, None, 1.)], 2, tone)


def _drift(mesh, ground, site, rng):
    x, z, radius, angle, size = site
    along, across = _radial(angle)[::2], _radial(angle + math.pi / 2)[::2]
    offsets = rng.uniform(-1, 1, (12, 2))
    points = (x, z) + radius * (offsets[:, :1] * along +
                                .42 * offsets[:, 1:] * across)
    soil, level = ground.height(*points.T)
    kind = rng.choice([3, 3, 4, 5])
    for i, ((px, pz), y, slope) in enumerate(zip(points, soil, level)):
        if slope < .9:
            continue
        height = size * rng.uniform(.7, 1.16) * (1 - .41 * abs(offsets[i, 0]))
        root = np.array([px, y + .092 * height, pz])
        _tuft(mesh, root, height, rng, kind if i < 2 else None)


def build(source):
    """Return the flower drifts and the trees beside them."""
    grass = bastok_arch.Mesh()
    anchors = []
    groups = [
        ((17, 241), _GATE,
         [(6, 202), (-26, 250), (53, 229), (9, 277), (-2, 274)]),
        ((85, -117), _PLAIN, [(82, -166), (38, -94), (78, -154)])]
    trees = [o for o in source[0] if o['name'] in ('_sal_w01_m', '_sal_w02_m')]
    for center, drifts, trunks in groups:
        ground = _ground(source, center)
        rng = np.random.default_rng(ZONE + center[0])
        for site in drifts:
            _drift(grass, ground, site, rng)
        for point in trunks:
            tree = next(o for o in trees
                        if math.dist(o['pos'][::2], point) < 1.)
            anchors.append((ground, tree))
    leaves = grass.primitive('savanna', _palette(), divisor=1)
    leaves['double_sided'] = True
    return [leaves], anchors
