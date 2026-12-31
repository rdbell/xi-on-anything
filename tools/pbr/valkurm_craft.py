"""Fit planks, lashings and ironwork to the Valkurm wreck and stockades."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import bastok_life

# The same mirrored placements occur on both gate leaves and fence returns.
_place = bastok_life._place  # pylint: disable=protected-access

_X, _Y, _Z = np.eye(3)
_WOOD, _ROPE, _IRON, _HULL = range(4)
_BANDS = 6


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _sheet():
    """Weather the long grain and wear back the tar on twisted rope."""
    rng = np.random.default_rng(615)
    v, u = np.mgrid[:256, :1024]

    def noise(w, h):
        field = rng.normal(size=(h, w)).astype('f')
        return np.asarray(Image.fromarray(field).resize((1024, 256)))

    salt = noise(68, 49)
    growth = v + 3.8 * np.sin(u * .014 + v * .04) + 1.2 * noise(8, 7)
    grain = .09 * noise(24, 181) + .13 * noise(12, 38)
    grain += .052 * noise(512, 128) + .062 * np.sin(growth * 1.42)
    wash = noise(11, 9)
    wood = (1. + grain + .08 * wash)[..., None] * (166, 132, 98)
    crust = np.clip(salt + .47 * wash - .44, 0, 1)
    wood += crust[..., None] * (64, 80, 97)
    lay = (u / 42 + v / 83) * math.tau
    fibers = .09 * np.sin(lay) + .021 * np.sin(5 * lay)
    bleach = 1. + fibers + grain * .4 + wash * .042
    rope = bleach[..., None] * (177, 150, 112)
    wear = np.exp(-((abs(v - 127) - 87) / 6)**2)
    iron = (1. + .14 * noise(112, 29))[..., None] * (60, 63, 58)
    iron += wear[..., None] * (26, 23, 21)
    iron += np.clip(salt + .18, 0, 1)[..., None] * (58, 24, 9)
    rgb = np.clip(np.vstack((wood, rope, iron)), 0, 255)
    atlas = Image.fromarray(rgb.astype(np.uint8))
    # Iron and cord cover much narrower strips on screen than the boards.
    for top in (256, 512):
        narrow = atlas.crop((0, top, 1024, top + 256))
        low = narrow.resize((64, 16), Image.Resampling.LANCZOS)
        atlas.paste(low.resize(narrow.size), (0, top))

    # Keep the fittings and the three salt-worn planks in separate
    # halves. Filtering across their border would bleed oak into iron.
    sheet = Image.new('RGB', (128, 192))
    sheet.paste(atlas.resize((128, 96), Image.Resampling.LANCZOS))
    for i in range(3):
        brine = .72 * noise(98, 23) + .43 * noise(49, 13)
        brine += .38 * noise(173, 33)
        crust = np.clip(brine + .37 * wash - .26, 0., 1.)
        oak = (1. + .76 * grain + .055 * wash)[..., None] * (176, 144, 117)
        oak += crust[..., None] * (74, 85, 94)
        board = Image.fromarray(np.clip(oak, 0, 255).astype(np.uint8))
        low = board.resize((112, 22), Image.Resampling.LANCZOS)
        sheet.paste(low.resize((128, 32)), (0, 96 + i * 32))
    return sheet


def _beam(mesh, a, b, normal, width, depth, shade, material=_WOOD):
    """Cut a bevel into the two outer edges and seat the back in the wall."""
    a, b = np.asarray(a), np.asarray(b)
    side = _unit(np.cross(normal, b - a))
    sections = []
    for p in (a, b):
        sections.append([p + x * width * side + y * depth * normal
                         for x, y in ((-.5, -.22), (-.5, .55), (-.39, 1),
                                      (.39, 1), (.5, .55), (.5, -.22))])
    tone = np.array([.025, .105, .16, .84, .895, .975])
    start = (.711 * a[0] + .67 * b[1] + .1 * b[2]) % 1.
    span = max(.29, min(1., math.dist(a, b) * .47))
    mesh.loft(sections, [start, start + span], (tone + material) / _BANDS,
              shade)


def _stud(mesh, point, normal, radius):
    side = _unit(np.cross(_Y if abs(normal[1]) < .9 else _X, normal))
    axis = np.cross(normal, side)
    edge = [point + radius * (math.cos(t) * side + math.sin(t) * axis)
            for t in np.arange(6) * math.tau / 6]
    tip = point + radius * .68 * normal
    uv = (.3, (_IRON + .19) / _BANDS)
    for i, p in enumerate(edge):
        mesh.face([edge[i - 1], p, tip], [uv] * 3, True, 1.)


def _tube(mesh, points, radius, shade, material=_ROPE, sides=6):
    """Carry a round cross section along the line without twisting the UVs."""
    path = np.asarray(points)
    steps = _unit(np.diff(path, axis=0))
    axes = _unit(np.vstack([steps[0], steps[:-1] + steps[1:], steps[-1]]))
    t = np.linspace(0, math.tau, sides + 1)
    side = _X if abs(axes[0, 0]) < .8 else _Y
    if np.allclose(path[0], path[-1]):
        axes[0] = axes[-1] = _unit(steps[0] + steps[-1])
        side = _unit(np.cross(steps[0], steps[-1]))
    color = (shade, shade, shade, 1.)
    u = 0.
    for i, axis in enumerate(axes):
        side = _unit(side - (axis @ side) * axis)
        radial = (np.outer(np.cos(t), side) +
                  np.outer(np.sin(t), np.cross(axis, side)))
        if i:
            u += math.dist(path[i - 1], path[i]) / (radius * 37)
        for j, direction in enumerate(radial):
            k = len(mesh.verts)
            p = path[i] + direction * radius
            uv = (u, (material + .015 + .97 * j / sides) / _BANDS)
            mesh.verts.append((p, direction, color, uv))
            if i and j:
                a = k - sides - 2
                mesh.tris.extend(((a, k - 1, k), (a, k, a + 1)))


def _loop(mesh, center, along, across, radius, shade, material=_ROPE):
    path = [center + along * math.cos(t) + across * math.sin(t)
            for t in np.linspace(0., math.tau, 17)]
    _tube(mesh, path, radius, shade, material)


def _strap(mesh, a, b, normal, width=.18):
    _beam(mesh, a, b, normal, width, .043, .88, _IRON)
    for t in (.14, .86):
        p = (1 - t) * a + t * b + .04 * normal
        _stud(mesh, p, normal, width * .27)


def _brace(mesh, start, end, normal, shade):
    a, b = np.asarray(start), np.asarray(end)
    _beam(mesh, a, b, normal, .215, .089, shade)
    for t in (.063, .937):
        c = (1 - t) * a + t * b + .085 * normal
        _stud(mesh, c, normal, .055)


def _strakes(mesh, a, b, normal, rows, height, shade):
    """Fit the strakes between the two sloping ribs of each hull panel."""
    for i in range(rows):
        t = (i + .5) / rows
        p = a[0] + (a[1] - a[0]) * t
        q = b[0] + (b[1] - b[0]) * t
        _beam(mesh, p, q, normal, height * .964, .042, shade[i % len(shade)],
              _HULL + i % 3)
        for u in (.065, .935):
            r = p + u * (q - p) + .037 * normal
            _stud(mesh, r, normal, .029)


def _prow(mesh, sign, end):
    """Fit the outer iron knees to each bend in the sheer line."""
    out = sign * _Z
    toward = end * _X
    # The center seam lies a little aft of the model origin.
    offset = -.055 * _X if end < 0 else np.zeros(3)

    def point(x, y, z):
        return offset + x * toward + y * _Y + z * out

    forward = _unit(.422 * toward + out)
    _strap(mesh, point(3.142, .51, 1.818),
           point(3.142, -.9, 1.818), _unit(.35 * toward + out), .214)
    _strap(mesh, point(3.17, -.956, 1.818),
           point(4.232, -1.41, 1.338), forward, .16)
    _strap(mesh, point(3.09, .6, 1.836),
           point(4.014, -.045, 1.485), forward, .154)
    # The bow planks rise more steeply as they meet the stem.
    for i, (length, y) in enumerate(((4.27, -1.214), (4.42, -1.043),
                                     (4.555, -.883), (4.682, -.735))):
        start = point(3.28, -.765 + .268 * i, 1.716)
        z = 1.29 - (length - 4.227) * .258
        stop = point(length, y, z)
        _beam(mesh, start, stop, forward, .215, .038,
              (.7, .64, .74, .58)[i], _HULL + i % 3)
        _stud(mesh, start * .89 + stop * .11 + .035 * forward, forward, .033)
    hole = point(2.43, -.492, 1.887)
    tangent = toward - .067 * out
    _loop(mesh, hole, .25 * tangent, .25 * _Y, .052, .86, _IRON)
    for t in np.arange(8) * math.tau / 8:
        p = hole + .25 * (math.cos(t) * tangent + math.sin(t) * _Y)
        _stud(mesh, p + .047 * out, out, .024)
    if end == 1 or sign == -1:
        _strap(mesh, point(4.67, -1.604, 1.19),
               point(5.158, -.822, 1.055), _unit(.21 * toward + out), .191)
        _strap(mesh, point(5.042, -1.997, 1.067),
               point(5.335, -1.542, .992), _unit(.21 * toward + out), .124)
    a = np.array([point(1.567, -.17, 1.91), point(1.567, .499, 1.91)])
    b = np.array([point(2.97, -.17, 1.815), point(2.97, .499, 1.815)])
    _strakes(mesh, a, b, _unit(.067 * toward + out), 3, .224,
             (.63, .76, .65))
    _bilge(mesh, point, out)
    return hole


def _bilge(mesh, point, out):
    """Carry each strake past the chine to the rising stem."""
    # The first number at each corner counts plank widths from the
    # rubbing strip. Shared corners keep the grooves aligned at each bend.
    rib = (0, point(1.544, .731, 1.908))
    knee = (3, point(1.544, 1.344, 1.585))
    heel = (6, point(1.544, 1.882, 1.03))
    rail = (0, point(2.986, .731, 1.81))
    bend = (2.87, point(2.986, 1.282, 1.549))
    keel = (5.83, point(2.986, 1.828, 1.024))
    shoulder = (-3, point(4.015, .038, 1.417))
    cheek = (.77, point(3.959, .817, 1.286))
    foot = (4.46, point(3.772, 1.553, 1.024))
    tip = (-6, point(5.044, -.655, 1.024))
    nose = (-1.49, point(4.808, .299, 1.024))
    toe = (2.23, point(4.462, 1.082, 1.024))
    faces = ((rib, knee, bend), (rib, rail, bend), (knee, heel, keel),
             (knee, bend, keel), (rail, bend, cheek), (rail, shoulder, cheek),
             (bend, cheek, foot), (bend, keel, foot), (shoulder, tip, nose),
             (shoulder, nose, cheek), (cheek, nose, toe), (cheek, toe, foot))
    for face in faces:
        _plating(mesh, face, out)

    # Center the rivets on the planks just inside the stem and rib.
    for a, b, c, first in ((tip, nose, shoulder, -5), (nose, toe, cheek, -1),
                           (rib, knee, bend, 0)):
        p, q, r = a[1], b[1], c[1]
        normal = _unit(np.cross(q - p, r - p))
        if normal @ out < 0:
            normal = -normal
        start = .89 * a[0] + .11 * c[0]
        span = .89 * (b[0] - a[0])
        for row in range(first, first + 3):
            t = (row + .5 - start) / span
            center = .89 * (p + t * (q - p)) + .11 * r
            _stud(mesh, center + .017 * out, normal, .029)


def _band(face, low, high):
    """Clip a hull triangle between two plank edges."""
    for (i, p), (j, q) in zip(face, face[1:] + face[:1]):
        if low <= i <= high:
            yield i, p
        cuts = (low, high) if i < j else (high, low)
        for t in cuts:
            if min(i, j) < t < max(i, j):
                yield t, p + (q - p) * ((t - i) / (j - i))


def _plating(mesh, face, out):
    """Cut a shallow groove where neighboring planks meet."""
    x, y, z = (p for _, p in face)
    reverse = np.cross(y - x, z - x) @ out > 0
    rows = [t for t, _ in face]
    profile = ((0., .004), (.108, .02), (.892, .02), (1., .004))
    for row in range(math.floor(min(rows)), math.ceil(max(rows))):
        shade = (.67, .585, .72, .6, .655)[row % 5]
        for (a, d), (b, e) in zip(profile, profile[1:]):
            points, uv = [], []
            for t, point in _band(face, row + a, row + b):
                v = t - row
                depth = d + (e - d) * ((v - a) / (b - a))
                points.append(point + depth * out)
                u = .237 * row + .503 * abs(point[0])
                uv.append((u, (_HULL + row % 3 + .156 + .688 * v) / _BANDS))
            if len(points) >= 3:
                mesh.face(points, uv, reverse, shade)


def _hull(mesh, sign):
    out = sign * _Z
    a = np.array([(-1.31, -.352, 1.912), (-1.31, .498, 1.912)])
    a[:, 2] *= sign
    _strakes(mesh, a, a + 2.565 * _X, out, 4, .215,
           (.61, .74, .65, .8))
    a = np.array([(-1.31, .73, 1.908), (-1.31, 1.344, 1.585)])
    a[:, 2] *= sign
    _strakes(mesh, a, a + 2.565 * _X, _unit(.52 * _Y + out), 3, .229,
             (.69, .63, .6))
    a = np.array([(-1.31, 1.344, 1.585), (-1.31, 1.88, 1.034)])
    a[:, 2] *= sign
    _strakes(mesh, a, a + 2.565 * _X, _unit(_Y + out), 3, .254,
             (.58, .65, .56))
    for x in (-1.46, 1.405):
        p = x * _X + 1.97 * out
        _strap(mesh, p - .482 * _Y, p + .695 * _Y, out)
    aft = _prow(mesh, sign, -1)
    bow = _prow(mesh, sign, 1)
    # Seat the line on the lower lip of each iron eye and drop the
    # ends onto the deck. The beach rises above the keel on the right.
    path = [aft - .366 * out + .76 * _Y, aft - .335 * out + .258 * _Y,
            aft - .214 * out + .159 * _Y, aft + .142 * _Y,
            aft + .131 * out + .16 * _Y]
    for t in np.linspace(.07, .93, 21):
        sag = 4 * t * (1 - t)
        drop = .15 + (.511 if sign == 1 else .942) * sag
        path.append(aft * (1 - t) + bow * t +
                    drop * _Y + (.17 + .07 * sag) * out)
    path.extend([bow + .132 * out + .16 * _Y, bow + .142 * _Y,
                 bow - .214 * out + .16 * _Y, bow - .334 * out + .258 * _Y,
                 bow - .356 * out + .76 * _Y])
    _tube(mesh, path, .061, .73)
    for x in (-1.085, .785):
        for j in range(4):
            c = (x + j * .063) * _X - .456 * _Y + 1.856 * out
            _loop(mesh, c, .126 * _Y, .151 * out, .035, .65)


def _capstan(mesh):
    ring = np.linspace(0, 4 * math.tau, 73)
    path = [(.332 * math.cos(t), -.15 - .069 * t / math.tau, .332 * math.sin(t))
            for t in ring]
    _tube(mesh, path, .036, .78)
    _loop(mesh, -.483 * _Y, .367 * _X, .367 * _Z, .038, .89, _IRON)
    _loop(mesh, -.058 * _Y, .486 * _X, .486 * _Z, .035, .82, _IRON)


def _spar(mesh):
    """Break the spar along the grain above its two riveted bands."""
    heel = np.array([.382, .313, 1.425])
    mast = np.array([.926, -2.423, -.2])
    across = _unit(np.cross(_Z, mast))
    out = _unit(np.cross(mast, across))
    profile = ((-.5, -.5), (-.5, .34), (-.39, .5), (.39, .5),
               (.5, .34), (.5, -.5))
    for i, height in enumerate((.954, .792, 1., .847)):
        offset = (i - 1.5) * .094
        sections = []
        for t, scale in ((0., 1.), (.64, 1.), (height, .113)):
            drift = (1 - scale) * ((i % 2 - .5) * .078 * across +
                                   (.102 - .07 * i) * out)
            center = heel + t * mast + offset * across + drift
            shape = [.096 * x * across + .321 * y * out for x, y in profile]
            sections.append([center + scale * v for v in shape])
        v = np.array([.42, .45, .48, .579, .609, .627]) / _BANDS
        mesh.loft(sections, [.04, .577, .92], v, .643 + .046 * i)
    for t in (.336, .527):
        p = heel + t * mast + .158 * out
        _strap(mesh, p - .196 * across, p + .196 * across, out, .137)
    for t in (.575, .603, .632):
        _loop(mesh, heel + t * mast, .217 * across, .189 * out, .038, .62)


def _wreck(mesh):
    """Bed a snapped spar and loose boards in the low part of the deck."""
    for i in range(9):
        z = (i - 4) * .34
        _beam(mesh, (-3.09, .24, z), (3.02, .24, z),
              -_Y, .333, .035, .61 + .04 * (i % 4))
    _spar(mesh)
    _beam(mesh, (-1.46, .222, -.87), (2.07, -.49, -1.798),
          -_Y, .22, .135, .71)
    _beam(mesh, (-1.73, .22, 1.3), (-2.32, -.64, -1.821),
          -_Y, .235, .151, .85)


def _collar(mesh, p, along, face, h):
    """Line a metal sleeve with the eight flats of a sharpened pile."""
    for i in range(8):
        a, b = i * math.pi / 4, (i + 1) * math.pi / 4
        p0 = p + math.cos(a) * along + math.sin(a) * face
        p1 = p + math.cos(b) * along + math.sin(b) * face
        normal = _unit(np.cross(p1 - p0, -_Y))
        _beam(mesh, p0, p1, normal, h, .036, .91, _IRON)
        if i in (1, 2):
            _stud(mesh, .5 * (p0 + p1) + .033 * normal, normal, .045)


def _gate(mesh):
    runs = ((np.array([3.4, 0., 0.]), _X, (0., 2., 5., 7.)),
            (np.array([10.4, 0., -.1]), _unit(_X - _Z), (0., 2., 5.)),
            (np.array([14., 0., -3.65]), _X, (0., 2., 5., 7., 9., 12.)))
    for j, (base, along, stops) in enumerate(runs):
        face = np.cross(along, _Y)
        for i, (left, right) in enumerate(zip(stops, stops[1:])):
            lo, hi = (-.49, -3.09) if i % 2 else (-3.09, -.49)
            p = base + (left + .16) * along + lo * _Y + .2 * face
            q = base + (right - .16) * along + hi * _Y + .2 * face
            _brace(mesh, p, q, face, .57 + i % 3 * .042)
            for level in (-3.38, -4.62):
                _strap(mesh, p + (level - lo) * _Y + .05 * face,
                       q + (level - hi) * _Y + .05 * face, face, .146)
        for x in stops:
            if (j == 0 and x in (0., 7.)) or (j == 2 and not x):
                continue
            large = (j == 1 and x != 2.) or (j == 2 and x == 7.)
            a, b = (.35, .5) if large else (.28, .4)
            p = base + x * along
            for h in (-4.935, -.735):
                _collar(mesh, p + h * _Y, a * along, b * face, .212)
            for i in range(4):
                _loop(mesh, p - (2.99 + .084 * i) * _Y, a * along,
                      b * face, .046, .74)
    front = 3.4 * _X
    for h in (-6.464, -5.342):
        _collar(mesh, front + h * _Y, .35 * _X, .5 * _Z, .223)
    for h in (-4.375, -3.125, -1.875, -.625):
        _collar(mesh, front + h * _Y, .435 * _X, .621 * _Z, .187)
    p = front - 2.568 * _Y + .537 * _Z
    _strap(mesh, p - .31 * _Y, p + .31 * _Y, _Z, .199)
    _loop(mesh, p + .273 * _Y + .107 * _Z, .19 * _X, .241 * _Y,
          .043, .79, _IRON)
    _loop(mesh, p + .077 * _Z, .092 * _Y, .078 * _Z, .032, .93, _IRON)


def _door(mesh):
    for side in (-1, 1):
        out = side * _Z
        a = np.array([.46, -2.58, 0.]) + .074 * out
        b = np.array([2.46, -4.41, 0.]) + .074 * out
        _brace(mesh, a, b, out, .54)
        for y in (-2.35, -1.4, -4.63):
            p = np.array([.382, y, 0.]) + (.1 if y < -4 else .125) * out
            _strap(mesh, p, p + 1.82 * _X, out)
    for h in (-4.61, -2.21, -.558):
        _collar(mesh, 2.625 * _X + h * _Y, .175 * _X, .25 * _Z, .147)


def _fence(mesh, corner):
    runs = [(2 * _Z, _X, 3), (2 * _X, _Z, 2)] if corner else [(0., _X, 4)]
    for base, along, count in runs:
        for side in (-1, 1):
            face = side * np.cross(along, _Y)
            for i in range(count):
                p = base + .02 * face + 2 * (i - count + 2) * along
                if not corner:
                    p += 2 * along
                a = p - 1.87 * along - 1.94 * _Y
                b = p - .13 * along - .46 * _Y
                if i % 2:
                    a[1], b[1] = b[1], a[1]
                _brace(mesh, a, b, face, .51 + .065 * i)
                if i + 1 < count:
                    q = p - 2.117 * _Y + .022 * face
                    _strap(mesh, q - .33 * along, q + .33 * along, face, .142)


def _house(mesh):
    """Keep the original panes clear behind a timber drip rail and sill."""
    for face, distance, windows in ((-_X, 8., (-3., 3.)), (_X, 8., (-3., 3.)),
                                    (_Z, 6., (-3., 3.)),
                                    (-_Z, 6., (-7., -3., 3., 7.))):
        along = np.cross(_Y, face)
        for x in windows:
            p = distance * face + x * along
            for h, depth in ((3.013, .161), (4.173, .219)):
                center = p - h * _Y
                _beam(mesh, center - along, center + along, face,
                      .126, depth, .585)
            for end in (-1, 1):
                edge = p + end * .926 * along
                _strap(mesh, edge - 4.027 * _Y, edge - 3.177 * _Y,
                       face, .146)
                foot = edge - 2.853 * _Y
                _beam(mesh, foot + .111 * _Y, foot + .129 * face - .11 * _Y,
                      end * along, .107, .081, .615)
        for x in (-4., -2., 2., 4.):
            p = distance * face + x * along
            _strap(mesh, p - 4.38 * _Y, p - 4.025 * _Y, face, .21)


def _coil(mesh, peg, along, face):
    """Hang spare rope from a long peg. Keep one end loose below the wraps."""
    _beam(mesh, peg - .093 * face, peg + .425 * face, -_Y, .117, .11, .68)
    for i in range(5):
        path = []
        for t in np.linspace(0, math.tau, 25):
            drop = (.534 + .032 * i) * (1 - math.cos(t))
            width = .15 + .116 * drop
            path.append(peg + (.086 + .058 * i) * face +
                        width * math.sin(t) * along + (drop - .126) * _Y)
        _tube(mesh, path, .034, .71 + i * .017)
    for i in range(3):
        center = peg + .206 * face + (.086 + .049 * i) * _Y
        _loop(mesh, center, .161 * along, .175 * face, .027, .53)
    points = [peg + d * face + h * _Y + x * along
              for x, h, d in ((.026, .091, .345), (.031, .21, .37),
                              (.086, .451, .394), (.067, .598, .405),
                              (.053, .75, .41), (.075, .855, .417))]
    _tube(mesh, points, .032, .69)
    for i in (-1, 0, 1):
        tip = points[-1] + (.09 - .024 * i) * _Y + i * .028 * along
        _tube(mesh, [points[-1] - .018 * _Y, tip], .012, .66)


def _tower(mesh):
    for side in (_X, -_X, _Z, -_Z):
        along = np.cross(_Y, side)
        for height, edge in ((.69, 1.735), (2.94, 1.52), (5.19, 1.305)):
            p = edge * side - height * _Y + (edge - .15) * along
            q = p - .15 * side
            for face in (side, along):
                center = q + .15 * face
                slope = .023 * face if height < 5. else .011 * face
                _strap(mesh, center - .25 * _Y - slope,
                       center + .25 * _Y + slope, face, .266)
            for i in range(3):
                y = .311 + .069 * i
                inward = .095 * min(y, 5.2 - height)
                c = q - y * _Y - inward * (along + side)
                _loop(mesh, c, .193 * along, .193 * side, .041, .69)
    _coil(mesh, np.array([-1.446, -2.871, .697]), _Z, -_X)


def build(source):
    """Place fittings on the surveyed landmarks without changing collision."""
    recipes = {
        'kobune01': (0x52cd07317279c73e, _hull, 1),
        'kobune08': (0x6b820797a57a9465, _hull, -1),
        'kobune02': (0xba35bb18c216b960, _wreck),
        'kobune06': (0xf45904a6ea0c9c1f, _capstan),
        'guard_house': (0x463968de0a8134f5, _house),
        'guard_wall_c': (0x1647ef0c395ef926, _fence, True),
        'guard_wall_s': (0x7a52f49dc6aa1a80, _fence, False),
        'guard_mihari': (0x92ddc1acfb55dbd5, _tower),
        'ke_kabe': (0xa310640cfc4a2767, _gate),
        'ke_door': (0xf61d0b08feb5ddf7, _door),
    }
    mesh = bastok_arch.Mesh()
    objects, models, _, _ = source
    for obj in objects:
        name = obj['name']
        if name not in recipes:
            continue
        key, bake, *args = recipes[name]
        if models[name]['subs'][0]['mesh_hash'] != key:
            raise ValueError(f'Unexpected Valkurm model for {name}')
        start, first = len(mesh.verts), len(mesh.tris)
        bake(mesh, *args)
        _place(mesh, obj, start, first)
    if not mesh.tris:
        raise ValueError('No Valkurm landmarks found')
    return [mesh.primitive('dune_fittings', _sheet(), divisor=1)]
