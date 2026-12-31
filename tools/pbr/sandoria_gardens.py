"""Plant the raised lawns and the three levels of the château garden."""

import math
import random

import numpy as np

from pbr import san_civic
from pbr import sandoria_fittings as fit

_UP = -fit.DOWN


def _ray(angle):
    return np.array([math.cos(angle), 0, math.sin(angle)])


def _leaf(mesh, root, axis, side, shade):
    mid = root + .51 * axis
    tip = root + axis
    ridge = mid + .27 * np.linalg.norm(side) * _UP
    for sign in (1, -1):
        edge = mid + sign * side
        mesh.face([root, edge, ridge], [(.5, 0), (1, .6), (.5, .49)],
                  sign < 0, shade)
        mesh.face([ridge, edge, tip], [(.5, .49), (1, .6), (.5, 1)],
                  sign < 0, shade)


def _spray(parts, rng, root, color, height):
    phase = rng.random() * math.tau
    stem = height * _UP + .09 * _ray(phase)
    leaves = parts['leaves']
    tip = root + stem
    for axis in (fit.X, fit.Z):
        w = .009 * axis
        leaves.face([root - w, root + w, tip + w, tip - w],
                    [(0, 0), (1, 0), (1, .6), (0, .6)], True, .65)
    for i in range(8):
        ray = _ray(phase + i * 2.4)
        reach = rng.uniform(.14, .24) * (1 - .055 * i)
        _leaf(leaves, root + stem * (.11 * i), reach * (ray + .7 * _UP),
              reach * .37 * np.cross(_UP, ray), rng.uniform(.63, 1.))
    normal = .74 * _UP + .67 * _ray(phase)
    side = np.cross(_UP, _ray(phase))
    radius = rng.uniform(.081, .123)
    rim = []
    for i in range(5):
        angle = i * math.tau / 5
        ray = math.cos(angle) * side + math.sin(angle) * np.cross(normal, side)
        _leaf(parts[color], tip, radius * (ray + .46 * normal),
              radius * .5 * np.cross(normal, ray), rng.uniform(.82, 1.))
        rim.append(tip + radius * .29 * ray)
    for a, b in zip(rim, rim[1:] + rim[:1]):
        parts['gold'].face([tip + .42 * radius * normal, a, b],
                           [(.5, .96), (0, .5), (1, .5)], True)


def _grass(mesh, rng, root):
    phase = rng.random() * math.tau
    for i in range(4):
        ray = _ray(phase + i * 2.4)
        side = np.cross(_UP, ray) * rng.uniform(.012, .024)
        base = root + .027 * ray
        tip = base + rng.uniform(.12, .27) * _UP + rng.uniform(.03, .13) * ray
        normal = .96 * _UP - .28 * ray
        k = len(mesh.verts)
        gain = rng.uniform(.71, 1.)
        for point, uv in ((base - side, (0, 0)), (base + side, (1, 0)),
                          (tip, (.5, 1))):
            mesh.verts.append((point, normal, (gain, gain, gain, 1.), uv))
        mesh.tris.append((k, k + 1, k + 2))


def walk(parts, item):
    """Plant both lawn edges between the stair lanterns and the fountain."""
    rng = random.Random(item['index'])
    for sign in (-1, 1):
        for i in range(270):
            x = 1.4 + i / 42
            z = sign * rng.uniform(2.68, 3.21)
            _grass(parts['leaves'], rng, np.array([x, -1.49, z]))
        for i in range(8):
            root = np.array([rng.uniform(1.55, 7.6), -1.49, sign * 3.04])
            _spray(parts, rng, root, 'rose' if i % 2 else 'lavender',
                   rng.uniform(.29, .48))


def lawn(parts, item):
    """Keep roots inside the grass edge, clear of the paved lamp bases."""
    rng = random.Random(item['index'])
    name = item['name']
    if name == 'san02_chip01':
        paths = [((12, 1), (12, 20), (-1, 0))]
    elif name == 'san02_chip02':
        paths = [((-12, -20), (-12, -6), (1, 0)),
                 ((-12, -6), (-8, -4), (.45, -.89))]
    elif name == 'san02_chip07':
        paths = [((4, 16), (4, 20), (1, 0)),
                 ((4, 16), (16, 4), (.707, .707)),
                 ((-8, 12), (4, 0), (-.707, -.707))]
    else:
        paths = [((4, -20), (4, -16), (1, 0)),
                 ((4, -16), (12, -8), (.707, -.707))]
    for a, b, inward in paths:
        start = np.array([a[0], -.19, a[1]])
        span = np.array([b[0], -.19, b[1]]) - start
        normal = np.array([inward[0], 0, inward[1]])
        length = np.linalg.norm(span)
        edge = start - .055 * normal - .11 * fit.DOWN
        fit.rail(parts['stone'], edge, edge + span, .06, .027, .93, True)
        for i in range(round(length * 16)):
            t = (i + rng.random()) / round(length * 16)
            p = start + t * span + rng.uniform(.17, .74) * normal
            if name == 'san02_chip08' and np.hypot(p[0] - 5.864,
                                                   p[2] + 16.803) < .53:
                continue
            _grass(parts['leaves'], rng, p)
            if i % 28 == 0:
                _spray(parts, rng, p + .2 * normal,
                       'gold' if i % 3 == 0 else 'crimson',
                       rng.uniform(.25, .41))


def planter(parts, item):
    """The stone lip rises 12 cm above the turf."""
    rng = random.Random(item['index'])
    for side in (-1, 1):
        x, z = side * .79, side * 2.39
        fit.rail(parts['stone'], [x, -.5, -2.48], [x, -.5, 2.48],
                 .096, .041, .8, True)
        fit.rail(parts['stone'], [-.7, -.5, z], [.7, -.5, z],
                 .096, .041, .8, True)
        for i in range(14):
            root = np.array([side * rng.uniform(.22, .38), -.37,
                             -2 + .307 * i + rng.uniform(-.06, .06)])
            _spray(parts, rng, root, 'crimson' if i % 4 else 'gold',
                   rng.uniform(.42, .67))


def terraces(parts, item):
    """The mirrored beds share three soil heights under overlapping flowers."""
    rng = random.Random(item['index'])
    palette = ('lavender', 'rose', 'lavender', 'crimson')
    for x, y in ((.65, -3.09), (2, -2.49), (3.35, -1.89)):
        for i in range(34):
            z = 2.94 + i * .29 + rng.uniform(-.09, .09)
            root = np.array([x + rng.uniform(-.23, .23), y, z])
            _spray(parts, rng, root, rng.choice(palette),
                   rng.uniform(.58, 1.23))
            for sign in (-1, 1):
                _grass(parts['leaves'], rng,
                       np.array([x + sign * .39, y, z]))


def ivy(parts, item):
    rng = random.Random(item['index'])
    if item['name'] == 'uwa_hasira22_2':
        origin = (rng.uniform(-.24, .24), 0, -.502)
        height = .87
    else:
        origin = (.51, 0, -3.005)
        height = 1.17
    san_civic.sprig(parts['leaves'], rng, origin, height)
