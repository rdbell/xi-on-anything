"""Small castings, rails and cloth trim for the San d'Oria city meshes."""

import math

import numpy as np

X, DOWN, Z = np.eye(3)


def rail(mesh, a, b, width, depth, shade=1., bevel=False):
    """Run the grain along the rail. Width and depth are half sizes."""
    axis = np.subtract(b, a, dtype=float)
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, DOWN) if abs(axis[1]) < .99 else X.copy()
    side /= np.linalg.norm(side)
    across = np.cross(side, axis)
    section = []
    for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corner = width * s * side + depth * t * across
        if bevel:
            cut = min(width, depth) * .44
            first, last = s * side, t * across
            if s == t:
                first, last = last, first
            section.extend((corner - cut * first, corner - cut * last))
        else:
            section.append(corner)
    section = np.array(section)
    mesh.loft([a + section, b + section], [.02, .98],
              [.07, .93] * (len(section) // 2), shade)


def casting(mesh, center, profile, count=8, shade=1., square=False):
    """Turn a profile from top to bottom around the vertical axis."""
    angles = np.arange(count) * math.tau / count
    circle = np.column_stack((np.cos(angles), np.zeros(count), np.sin(angles)))
    if square:
        circle = np.array([[1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1]])
    rings = [center + r * circle + y * DOWN for r, y in profile]
    mesh.loft(rings, np.linspace(.01, .99, len(profile)),
              [.1, .9] * (len(circle) // 2), shade)


def band(mesh, center, r, height, **options):
    casting(mesh, center, [(.87 * r, -height), (r, -.52 * height),
                           (r, .52 * height), (.87 * r, height)], **options)


def scroll(mesh, path, axis, width, shade=.85):
    """Bend square stock in the plane perpendicular to the given axis."""
    rings = []
    for p, tangent in zip(path, np.gradient(path, axis=0)):
        normal = np.cross(axis, tangent)
        offset = width * normal / np.linalg.norm(normal)
        side = width * axis
        rings.append([p - side - offset, p + side - offset,
                      p + side + offset, p - side + offset])
    mesh.loft(rings, np.linspace(.02, .98, len(path)), [.1, .9] * 2, shade)


def loop(mesh, center, across, up, thickness):
    """Close a mooring ring or a chain link without overlapping end caps."""
    rings = []
    side = np.cross(across, up)
    side *= thickness / np.linalg.norm(side)
    for a in np.arange(12) * math.tau / 12:
        ray = math.cos(a) * across + math.sin(a) * up
        rim = thickness * ray / np.linalg.norm(ray)
        rings.append([center + ray + s * side + t * rim
                      for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for a, b in zip(rings, rings[1:] + rings[:1]):
        for i in range(4):
            mesh.face([a[i - 1], b[i - 1], b[i], a[i]],
                      [(.1, .1), (.9, .1), (.9, .9), (.1, .9)], False)


def hem(brass, path, width):
    """Bind the two corners to weighted drops below the cloth."""
    scroll(brass, path, Z, width)
    for point in (path[0], path[-1]):
        casting(brass, point, [(width * r, width * h) for r, h in (
            (.8, -.5), (.8, 1.4), (1.7, 2.6), (.9, 4), (1.8, 7.5),
            (.9, 8))], count=6)


def street_lamp(parts, unused_item):
    """The four lanterns share a square post."""
    for y, r in ((-2.15, .16), (-3.76, .127)):
        band(parts['iron'], [0, y, 0], r, .063, square=True)
    for ray in (X, Z, -X, -Z):
        path = [d * ray + y * DOWN for d, y in (
            (.087, -3.53), (.246, -3.62), (.39, -3.81), (.52, -3.87),
            (.632, -3.812), (.635, -3.716), (.557, -3.683), (.52, -3.74))]
        scroll(parts['iron'], path, np.cross(ray, DOWN), .028)
        band(parts['brass'], .49 * ray - 4.19 * DOWN, .149, .032,
             square=True, shade=.75)
        band(parts['iron'], .49 * ray - 4.812 * DOWN, .159, .039,
             square=True)


def wall_lamp(parts, unused_item):
    scroll(parts['iron'], [[0, -.41, -.014], [0, -.855, -.033],
                           [0, -1.01, -.103], [0, -1.04, -.252],
                           [0, -.996, -.323], [0, -.941, -.281],
                           [0, -.972, -.228]], X, .023)
    for i, axis in enumerate((X, Z, X)):
        loop(parts['iron'], [0, -.742 - .094 * i, -.25],
             .036 * axis, .059 * DOWN, .011)
    band(parts['brass'], [0, -.564, -.25], .179, .023, square=True)


def gate(parts, unused_item):
    for y in (-4.11, -2.61):
        rail(parts['wood'], [.01, y, 1.55], [3.31, y, 1.55], .085, .13, .54)
        for x in (.74, 2.045):
            band(parts['iron'], [x, y, 1.669], .227, .126, square=True)


def door(parts, unused_item):
    for y in (-3.884, -2.641, -1.32):
        rail(parts['wood'], [-.532, y, .03], [-.532, y, 1.97],
             .031, .068, .55, True)
        for z in (.17, 1.83):
            rail(parts['iron'], [-.566, y, z - .084], [-.566, y, z + .084],
                 .015, .071)


def stall(parts, unused_item):
    for sign in (-1, 1):
        x = sign * 5.28
        rail(parts['wood'], [x, -4.975, -1.48], [x, -4.975, 1.5],
             .15, .122, .55, True)
        for z in (-1.25, 1.25):
            rail(parts['wood'], [x, -3.92, z], [x - sign, -5., z],
                 .086, .085, .53, True)
            band(parts['iron'], [x, -4., z], .21, .064, square=True)


def banner(parts, item):
    name = item['name']
    if name == '_hata_l01':
        path = [[.617, 12.115, 0], [3.883, 12.115, 0]]
        width = .12
    elif name.startswith('_hata_s'):
        path = [[.359, 3.534, 0], [2.707, 3.534, 0]]
        width = .04
    elif name == 'flagpole_01':
        path = [[-.602, -1.648, -.035], [-.199, -1.25, -.035],
                [.199, -1.25, -.035], [.602, -1.648, -.035]]
        width = .034
    else:
        path = [[.53, 1.2, -.012], [.63, 1.3, -.013], [.93, 1.4, -.014],
                [1.23, 1.3, -.013], [1.33, 1.2, -.012]]
        width = .02
    hem(parts['brass'], path, width)
    if name == 'flagpole_01':
        for sign in (-1, 1):
            braid = []
            for a, b in zip(path, path[1:]):
                for t in np.arange(12) / 12:
                    p = a + t * np.subtract(b, a)
                    braid.append(p + sign * .026 * math.sin(t * math.tau * 2)
                                 * DOWN - .035 * Z)
            scroll(parts['gold'], braid, Z, .009)


def sconce(parts, unused_item):
    for sign in (-1, 1):
        path = [[x * sign, y, .054] for x, y in (
            (0, -.077), (.17, -.11), (.295, -.21), (.362, -.21),
            (.383, -.135), (.34, -.089), (.29, -.123))]
        scroll(parts['iron'], path, Z, .021)
        band(parts['brass'], [sign * .191, -.45, 0], .103, .028)


def lantern(parts, unused_item):
    for y, r, height in ((-2.048, .328, .038), (-1.47, .286, .032)):
        band(parts['marble'], [0, y, 0], r, height, count=6)
    for y, r in ((-1.003, .273), (-.275, .228)):
        band(parts['stone'], [0, y, 0], r, .055, square=True)
    band(parts['brass'], [0, -1.317, 0], .086, .04)


def stairs(parts, item):
    if item['name'] == 'uwa_stair05':
        for i in range(8):
            shift = i * np.array([.5, .25, .5])
            rail(parts['stone'], [-9.5, 0, -5.5] + shift,
                 [2.5, 0, -17.5] + shift, .062, .022, .88, True)
        return
    garden = item['name'] == 'uwa_stair15'
    for i in range(6):
        y, z = -.25 * (i + 1), -1.45 + .5 * i
        left, right = (-1.5, 2.5) if garden else (-2.5, 2.5)
        rail(parts['stone'], [left, y, z], [right, y, z],
             .074, .021, .85, True)


def finial(parts, unused_item):
    for y, z in ((.18, -1.64), (-.977, 1.65)):
        casting(parts['brass'], [-2.75, y, z],
                [(.018, -.32), (.084, -.213), (.06, -.162),
                 (.036, -.105), (.098, -.069), (.098, .05)])


def plinth(parts, unused_item):
    for y, r in ((-2.291, .522), (-.18, .55)):
        band(parts['stone'], [0, y, 0], r, .1, square=True)
    band(parts['brass'], [0, -2.199, 0], .516, .023, square=True)


def weapon(parts, item):
    y = {'halberd': -1.996, 'spear': -2.799, 'sword': -1.398}[item['name']]
    band(parts['brass'], [0, y, 0], .038, .036, count=6, shade=.82)
