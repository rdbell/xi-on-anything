"""Plant the ford and high plain in East Sarutabaruta."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import forest_beds
from pbr import jugner_detail
from pbr import valkurm_beds
from pbr import windurst_flora

# pylint: disable=protected-access
_blade = valkurm_beds._blade
_beam, _out = windurst_flora._beam, windurst_flora._out
_flower, _crop = windurst_flora._flower, windurst_flora._crop
_unit = jugner_detail._unit
# pylint: enable=protected-access

ZONE = 116
_DOWN = np.array([0., 1., 0.])
_FLOOR = ('sar_kk1', 'sar_kk2', 'sar_kaw1', 'sar_kaw2', 'sar_ro1', 'sar_w1')

# Each shelter gives the center, reach and number of crowns. Leave breaks
# along the ford and between the sweeps on the high plain.
_FORD = (
    (114.7, 224.4, .86, 9), (115.5, 225.7, .71, 7),
    (113.8, 227.1, 1.23, 12), (111, 228.5, 1.55, 10),
    (116.7, 228.7, .75, 8), (117.9, 229.6, .64, 5),
    (121.6, 229.3, .67, 6), (123.1, 228.7, .94, 10),
    (125.2, 227.7, 1.07, 11), (127.5, 226.6, .89, 10),
    (129.6, 228.2, 1.16, 9), (131.2, 230.7, 1.26, 9),
    (108, 232.7, 1.57, 9), (113.3, 232.9, 1.06, 7),
    (119.3, 236, .96, 7), (126.8, 233.6, 1.22, 10),
    (100.3, 241.7, 1.6, 8), (106.7, 245.4, 1.62, 7),
    (116.25, 224.4, .51, 4), (124.8, 226.7, .62, 5),
)
_PLAIN = (
    (242.1, -301.8, .46, 5), (242.9, -302.8, .74, 9),
    (243.8, -303.6, .95, 10), (244.4, -305.3, .86, 9),
    (245.9, -306.5, .99, 10), (243.1, -306.2, .69, 6),
    (242.3, -307.7, .76, 6), (240.8, -308.8, .54, 5),
    (238.1, -302.3, .47, 5), (236.9, -303.8, .84, 7),
    (235.6, -304.3, .95, 9), (235.2, -305.2, .93, 8),
    (233.3, -306.8, 1.21, 10), (232.1, -307.9, 1.53, 10),
    (236.2, -309.1, .94, 8), (237.8, -309.7, .85, 7),
    (238.6, -310.5, .59, 5), (230.5, -313, 1.56, 9),
    (248.2, -310, 1.49, 10), (250.3, -312, 1.35, 10),
    (246.4, -312.7, 1.26, 10), (244.6, -314, 1.13, 9),
    (242.8, -315.6, 1.33, 10), (240.1, -316.8, 1.09, 7),
    (236, -318.3, 1.34, 8), (229, -319.5, 1.68, 8),
    (251, -324, 1.82, 9), (255.8, -328, 1.68, 8),
    (240.23, -301.62, .25, 4), (239.8, -301.85, .31, 4),
    (241.2, -303.2, .39, 4),
)
_BANK = ((115.5, 223.4), (113.8, 222.6), (126.8, 225.2), (128.4, 226.2),
         (131.7, 228.4), (134.1, 232.2), (134.8, 235.5), (136.3, 238.7))


def _ground(source, center, radius):
    """Project onto solid terrain. Exclude decals, cairns and loose rocks."""
    objects, models, textures, _ = source
    sheets = {key: (forest_beds.GROUND,) for key in textures
              if key[1] in _FLOOR}
    tiles = {}
    for name, model in models.items():
        subs = [s for s in model['subs']
                if not s['flags'] and s['tex_key'] in sheets]
        if subs and not name.startswith(('iwa_p', 'sa_isu', 'sekihi')):
            tiles[name] = dict(subs=subs)
    near = [obj for obj in objects if obj['name'] in tiles and
            max(abs(np.array(obj['pos'][::2]) - center)) < radius + 22]
    return forest_beds.Terrain((near, tiles, sheets, None), center, radius)


def _crown(ground, point, size):
    y, up = ground.height(*point)
    if not np.isfinite(y[0]) or up[0] < .83:
        return None
    return np.array([point[0], y[0] + .065 * size, point[1]])


def _colors(palette, petals=False):
    """Shade each blade from the buried end to a dry tip."""
    t, u = np.mgrid[0:1:64j, -1:1:32j]
    vein = np.exp(-65 * u**2)
    grain = .06 * np.cos(12 * u + t) + .12 * vein
    gain = .64 + .45 * t if petals else 1.08 - .37 * t
    panels = []
    for color in palette:
        panel = (gain + grain)[..., None] * color
        if petals:
            panel[t < .26] = [219, 138, 30]
        panels.append(panel)
    return Image.fromarray(np.uint8(np.clip(np.hstack(panels), 0, 255)))


def _bloom(leaf, flowers, root, turn, size, kind):
    head = root + size * (.23 * _out(turn) - .82 * _DOWN)
    _beam(leaf, root, head, .012 * size, .67, 3)
    start = len(flowers.verts)
    _flower(flowers, head, turn, size * .089)
    for i in range(start, len(flowers.verts)):
        point, normal, color, (u, v) = flowers.verts[i]
        flowers.verts[i] = point, normal, color, ((kind + u) / 4, v)


def _clump(mesh, leaf, flowers, ground, site, rng, *, reeds=False):
    x, z, size, count = site
    phase = rng.uniform(0, math.tau)
    kind = rng.choice([0, 0, 1, 2, 3])
    for i in range(count):
        turn = phase + 2.4 * i + rng.uniform(-.4, .4)
        away = math.sqrt(i) * rng.uniform(.23, .46)
        point = (x, z) + size * away * _unit(turn)
        scale = size * rng.uniform(.78, 1.32) * (1 - .32 * away)
        root = _crown(ground, point, scale)
        if root is None:
            continue
        herb = not reeds and i % 4 == 0
        for j in range(9):
            angle = turn + j * 2.4 + rng.uniform(-.28, .28)
            bend = rng.uniform(.13, .68) if not reeds else rng.uniform(.05, .36)
            width = rng.uniform(.045, .087) if herb else rng.uniform(.017, .037)
            length = scale * rng.uniform(.61, 1.1)
            shade = rng.uniform(.65, .92)
            _blade(mesh.verts, mesh.tris,
                   root + .093 * scale * _out(angle), angle, length, bend,
                   width, shade, int(herb or reeds))
        if herb and i < 5:
            for k in range(1 if i else 2):
                _bloom(leaf, flowers, root, turn + 2.4 * k,
                       scale * rng.uniform(.58, 1.04), kind)
        elif reeds or rng.random() < .31:
            _blade(mesh.verts, mesh.tris, root, turn, scale * 1.06, .08,
                   .022, .67, 3 if reeds else 2)


def _ring(grass, ground, obj):
    large = obj['name'] == '_sal_w01_m'
    rng = np.random.default_rng(obj['index'])
    x, _, z = obj['pos']
    for angle in rng.uniform(0, math.tau, 5 if large else 2):
        dx, dz = (5.35 if large else 1.03) * _unit(angle)
        root = _crown(ground, (x + dx, z + dz), 1.)
        if root is not None:
            for j in range(7):
                _blade(grass.verts, grass.tris, root, angle + 2.4 * j,
                       rng.uniform(.62, 1.1), .16 + .07 * j,
                       .037, .71, 1)


def build(source):
    """Return the ford reeds, grass, flowers and nearby trees."""
    grass, leaf, flowers = (bastok_arch.Mesh() for _ in range(3))
    anchors = []
    for center, beds in (((120, 244), _FORD), ((240, -326), _PLAIN)):
        ground = _ground(source, center, 45)
        rng = np.random.default_rng(center[0])
        for site in beds:
            _clump(grass, leaf, flowers, ground, site, rng)
        if beds is _FORD:
            for x, z in _BANK:
                _clump(grass, leaf, flowers, ground, (x, z, 1.03, 5), rng,
                       reeds=True)
        for obj in source[0]:
            if (obj['name'] in ('_sal_w01_m', '_sal_w02_m') and
                    math.dist(obj['pos'][::2], center) < 30):
                anchors.append((ground, obj))
                _ring(grass, ground, obj)
    blades = _colors([(179, 166, 82), (126, 143, 69),
                      (209, 173, 98), (152, 99, 47)])
    petals = _colors([(251, 180, 52), (245, 120, 89),
                      (253, 233, 182), (208, 181, 231)], petals=True)
    green = _crop(source[2], 'sal_w01c', 0x4ed8620341296de9, (34, 37, 98, 103))
    plants = [dict(grass.primitive('savanna', blades, 1), double_sided=True),
              dict(leaf.primitive('stems', green), double_sided=True),
              flowers.primitive('blooms', petals)]
    return plants, anchors
