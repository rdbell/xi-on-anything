"""Fit seasoned timber and forged iron to Port San d'Oria's cargo and quay."""

import numpy as np

from pbr import san_arch
from pbr import sandoria_fittings as fit

# Width, height, front and rear faces, batten half width and depth.
_BOXES = {
    'box01': (.78, 1.567, -.783, .783, .067, .033),
    'box02': (.97, 1.3, -.986, .986, .064, .031),
    'box03': (.54, .365, -.361, .353, .025, .014),
}


def crate(parts, item):
    """Leave the feet and the top surface free for stacked crates."""
    x, h, front, back, w, d = _BOXES[item['name']]
    for sign, face in ((-1, front), (1, back)):
        z = face + sign * d * .48
        top, bottom = -h + 1.62 * w, -1.65 * w - h * .06
        for y in (top, bottom):
            fit.rail(parts['wood'], [-x, y, z], [x, y, z], d, w, .55, True)
            for end in (-.87 * x, .87 * x):
                pos = [end, y, z + sign * d]
                fit.casting(parts['iron'], pos, [(.85 * w, -w), (w, w)],
                            square=True, shade=.77)
        fit.rail(parts['wood'], [-.89 * x, bottom - w, z],
                 [.89 * x, top + w, z], d, .84 * w, .52, True)


def cask(parts, unused_item):
    """Match the twelve stave corners and the change in slope at each hoop."""
    for sign in (-1, 1):
        profile = [(.487, -.054), (.508, -.046), (.529, .039), (.51, .054)]
        if sign > 0:
            profile = [(r, -y) for r, y in reversed(profile)]
        fit.casting(parts['iron'], [0, -.646 + sign * .388, 0],
                    profile, count=12, shade=.82)


def lantern(parts, item):
    if item['name'] == 'lamp01':
        for y, r in ((-.985, .182), (-.678, .144)):
            fit.band(parts['iron'], [0, y, -.538], r, .026)
        return
    for y in (-1.11, -.91):
        fit.band(parts['iron'], [0, y, -.402], .105, .024, square=True)
    fit.scroll(parts['iron'], [[0, -.759, -.018], [0, -.681, -.062],
                               [0, -.676, -.135], [0, -.74, -.19],
                               [0, -.868, -.177], [0, -.958, -.235]],
               fit.X, .016)
    fit.scroll(parts['iron'], [[0, -1., -.02], [0, -1.19, -.04],
                               [0, -1.273, -.109], [0, -1.248, -.205],
                               [0, -1.162, -.225], [0, -1.14, -.286]],
               fit.X, .014)
    for y in (-1.109, -.917):
        fit.band(parts['brass'], [0, y, -.402], .108, .008, square=True)


def booth(parts, unused_item):
    """Follow the two angled ticket windows around the projecting counter."""
    outline = [(10, -2.6), (11.5, -2.6), (13.1, -1.55), (13.1, 1.55),
               (11.5, 2.6), (10, 2.6)]
    points = np.array([[x, -3.1, z] for x, z in outline])
    normals = np.cross(fit.DOWN, np.diff(points, axis=0))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    mid = (normals[1:] + normals[:-1]) / 2
    corners = np.vstack([normals[0], mid / (mid * mid).sum(1)[:, None],
                         normals[-1]])
    for i, outward in enumerate(normals):
        p, q = points[i:i + 2]
        fit.rail(parts['wood'], p, q, .104, .087, .56, True)
        for t in (.16, .84):
            root = p + t * (q - p)
            fit.rail(parts['wood'], root - .045 * outward,
                     root - .23 * fit.DOWN + .29 * outward, .04, .04, .53)
        rings = []
        for t in np.linspace(0, 1, 19):
            root = p + t * (q - p)
            direction = (1 - t) * corners[i] + t * corners[i + 1]
            curl = .038 * np.sin(6 * np.pi * t)
            drop = .072 + .104 * np.sin(3 * np.pi * t)**2
            rings.append([root + d * direction + y * fit.DOWN for d, y in (
                (-.31, -.43), (.376, -.31), (.38 + curl, drop),
                (.35 + curl, drop), (.34, -.27), (-.31, -.38))])
        for k, (left, right) in enumerate(zip(rings, rings[1:])):
            for j, (v, end) in enumerate(zip((.1, .04, .99, .99, .04),
                                             (.04, .99, .99, .04, .1))):
                parts['canvas'].face(
                    [left[j], right[j], right[j + 1], left[j + 1]],
                    [(k / 18, v), ((k + 1) / 18, v),
                     ((k + 1) / 18, end), (k / 18, end)],
                    False, .98 if j == 1 else .78)
    for sign in (-1, 1):
        for x, z in ((11.5, 2.25), (12.75, 1.464)):
            for y in (-1.52, -2.96):
                fit.band(parts['brass'], [x, y, sign * z], .084, .054,
                         square=True)


def fence(parts, item):
    if item['name'] == 'saku03':
        posts, y = (-1.75, 1.735), -1.43
    else:
        posts, y = (-1.806, -.006, 1.806), -.888
    for x in posts:
        fit.casting(parts['iron'], [x, y, 0],
                    [(.006, -.185), (.067, -.087), (.04, -.044),
                     (.071, -.024), (.071, .023)], square=True)


def quay(parts, unused_item):
    for z in (-.1, 4.1, 4.9):
        fit.rail(parts['stone'], [-1.6, -.55, z], [18.7, -.55, z],
                 .089, .032, 1., True)
    for x in (-.8, 4.9, 10.5, 16.3):
        fit.band(parts['iron'], [x, -.558, 4.49], .148, .041)
        fit.loop(parts['iron'], [x, -.693, 4.49], .132 * fit.X,
                 .132 * fit.DOWN, .024)
        fit.loop(parts['iron'], [x, -.611, 4.49], .054 * fit.Z,
                 .052 * fit.DOWN, .021)
    for i, y in enumerate((-.5, -.75, -1., -1.245, -1.495, -1.745, -2.)):
        x = -1.5 - .5 * i if i else -1.6
        san_arch.coping(parts['stone'], np.array([[x, y, 4], [x, y, 0]]),
                        .125, .018)
