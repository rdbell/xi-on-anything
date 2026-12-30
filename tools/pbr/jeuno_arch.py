"""Fit dressed stone arches, piers and sills to Jeuno's three streets."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_X, _DOWN, _Z = np.eye(3)

# The section is clockwise about the course. Its back beds into the wall.
_SECTION = np.array([[-1, -.36], [1, -.36], [1, .52], [.78, 1],
                     [-.78, 1], [-1, .52]])


def _limestone():
    """Blend fine pores with mineral bands larger than the joint bevels."""
    rng = np.random.default_rng(318)
    grain = rng.normal(0, 6, (128, 128))
    for size in (7, 19, 43):
        noise = Image.fromarray(rng.normal(0, 7, (size, size)).astype('f'))
        grain += np.asarray(noise.resize((128, 128), Image.Resampling.BICUBIC))
    color = grain[..., None] + [127, 119, 106]
    return Image.fromarray(np.clip(color, 0, 255).astype(np.uint8))


def _stone_uv(points):
    """Project the grain onto each cut, including the ends of the stone."""
    u = points[1] - points[0]
    u /= np.linalg.norm(u)
    v = points[-1] - points[0]
    v -= u * np.dot(u, v)
    v /= np.linalg.norm(v)
    uv = points @ np.column_stack((u, v))
    span = np.ptp(uv, axis=0)
    center = uv.min(axis=0) + .5 * span
    return .5 + (uv - center) * (.92 / max(.65, span.max()))


def _stone(mesh, first, last, shade):
    for j in range(len(first)):
        quad = np.array([first[j - 1], last[j - 1], last[j], first[j]])
        mesh.face(quad, _stone_uv(quad), True, shade)
    mesh.face(first, _stone_uv(first), True, shade)
    mesh.face(last, _stone_uv(last), False, shade)


def _course(mesh, a, b, face, width, depth, shade=1.):
    axis = b - a
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, face)
    section = _SECTION[:, :1] * side * width + _SECTION[:, 1:] * face * depth
    _stone(mesh, a + section, b + section, shade)


def _arch(mesh, origin, face, radii, width, depth, count, emblem):
    """Cut each wedge on the ellipse. Let the keystone stand proud."""
    side = np.cross(face, _DOWN)
    rx, ry = radii
    step = math.pi / count
    for i in range(count):
        key = i == count // 2
        if key and emblem:
            continue
        rings = []
        for t in (.012, .988):
            theta = step * (i + t)
            x = math.cos(theta) * side
            y = -math.sin(theta) * _DOWN
            base = origin + rx * x + ry * y
            radial = x / rx + y / ry
            radial /= np.linalg.norm(radial)
            w = width * (1.35 if key else 1.)
            d = depth * (1.45 if key else 1.)
            rings.append(base + (1 + _SECTION[:, :1]) * w * radial +
                         _SECTION[:, 1:] * d * face)
        _stone(mesh, rings[0], rings[1], .85 + .05 * (i % 4))


def _surround(mesh, origin, face, radii, foot, width, depth, count,
              emblem=False):
    """Start the curve above two projecting capitals."""
    _arch(mesh, origin, face, radii, width, depth, count, emblem)
    for sign in (-1, 1):
        side = sign * np.cross(face, _DOWN)
        top = origin + (radii[0] + width) * side
        bottom = top + _DOWN * (foot - top[1])
        _course(mesh, top, bottom, face, width, depth, .9)
        _course(mesh, top - 1.4 * width * side, top + 1.4 * width * side,
                face, .48 * width, 1.43 * depth)
        _course(mesh, bottom - 1.35 * width * side,
                bottom + 1.35 * width * side, face, .85 * width, 1.4 * depth)


def _window(mesh, origin, face, wide=False):
    radius = .55 if wide else .5
    foot = 2.9 if wide else 2.3
    rise = .4 if wide else .29
    _surround(mesh, origin, face, (radius, rise), -foot, .092, .16, 9)
    mid = origin + _DOWN * (-foot + .12 - origin[1])
    span = np.cross(face, _DOWN) * (radius + .37)
    _course(mesh, mid - span, mid + span, face, .103, .32)
    _course(mesh, mid - .88 * span + _DOWN * .13,
            mid + .88 * span + _DOWN * .13, face, .062, .19, .78)


def _inn(mesh):
    _window(mesh, np.array([-5.252, -4.3, -7.1]), -_Z)
    _window(mesh, np.array([9.1, -4.3, 0.]), _X)


def _porch(mesh):
    _window(mesh, np.array([5.252, -4.3, -7.1]), -_Z)
    _surround(mesh, np.array([0., -4.1, -6.9]), -_Z, (1.30, .64), -1.25,
              .16, .16, 13)
    for x in (-2.703, 2.703):
        _pier(mesh, np.array([x, -1.05, -7.8]), .4, 4.95)


def _houses(mesh):
    for x in (-4.55, 4.55):
        _window(mesh, np.array([x, -5., -7.2]), -_Z, True)
    _surround(mesh, np.array([0., -4.1, -7.]), -_Z, (1.30, .64), -1.22,
              .16, .16, 13)


def _shops(mesh):
    for sign in (1, -1):
        for x in (-7.5, 0., 7.5):
            _window(mesh, np.array([x, -4.3, sign * 6.5]), sign * _Z)
        _window(mesh, np.array([10.9, -4.3, sign * 4.8]), _X)


def _pier(mesh, base, half, height):
    """Frame the central brick face between two stone shafts."""
    for rise, size, depth in ((.15, .13, .12), (.4, .068, .16),
                              (height - .42, .066, .15),
                              (height - .18, .17, .21)):
        mid = base - _DOWN * rise
        span = _X * (half + .06)
        _course(mesh, mid - span, mid + span, -_Z, size, depth)
    for sign in (-1, 1):
        foot = base + _X * (half - .1) * sign
        _course(mesh, foot - .44 * _DOWN, foot - (height - .45) * _DOWN,
                -_Z, .081, .085, .91)


def _arcade(mesh):
    _pier(mesh, np.array([0., 0., -.7]), .9, 4.)


def _gate(mesh):
    for sign in (1, -1):
        origin = np.array([sign * 1.9, -6.2, 0.])
        _surround(mesh, origin, sign * _X, (4., 3.8), -1.25, .281, .34, 15,
                  emblem=True)
        mid = np.array([sign * 1.9, -12.15, 0.])
        _course(mesh, mid - _Z * 6.2, mid + _Z * 6.2, sign * _X,
                .18, .29)


def _temple_gate(mesh):
    for sign in (1, -1):
        for z in (-5.9, 5.9):
            for y, half, width, depth in ((-.24, 1.8, .2, .14),
                                          (-1.88, 1.8, .115, .13),
                                          (-2.82, 1.6, .155, .17)):
                mid = np.array([0., y, z])
                for face, side in ((sign * _X, _Z), (sign * _Z, _X)):
                    center = mid + face * half
                    span = side * (half + .06)
                    _course(mesh, center - span, center + span,
                            face, width, depth)


def _port(mesh):
    for x in (-8., 8.):
        _surround(mesh, np.array([x, -8.08, 0.]), -_Z, (3.98, 2.37),
                  -.38, .34, .29, 17)


_RECIPES = {
    244: {
        'h_syoku': (0xbdf0f34574c75155, _inn),
        'h_syoku0': (0x322e51f33f621096, _porch),
        'h_minka0': (0x683581764239ac09, _houses),
        'h_shop': (0xbf4378c9e09b5746, _shops),
        'gete_a2': (0x7a273e68bce2f6ad, _temple_gate),
    },
    245: {
        'hasira01': (0x3074941772276d42, _arcade),
        'hasira00': (0xa788a551c08b859b, _arcade),
        'gete01': (0x5cf7e8c2792dda28, _gate),
    },
    246: {
        'wall02': (0x95bfa354d1eed8c5, _port),
    },
}


def architecture(number, objects, models):
    """Reuse local mouldings at each validated placement, including mirrors."""
    pieces = {}
    for name, (key, recipe) in _RECIPES[number].items():
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key for s in subs):
            raise ValueError(f'Unexpected architecture mesh {name} in {number}')
        pieces[name] = bastok_arch.Mesh()
        recipe(pieces[name])
    mesh = bastok_arch.Mesh()
    for item in objects:
        part = pieces.get(item['name'])
        if part:
            san_arch.place(mesh, part, item)
    if not mesh.tris:
        raise ValueError(f'No architectural placements in {number}')
    return [mesh.primitive('jeuno_stone', _limestone(), divisor=1)]
