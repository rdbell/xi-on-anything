"""Fit dressed stone arches, piers and sills to Jeuno's three streets."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import pbr_model_export
from pbr import san_arch

_X, _DOWN, _Z = np.eye(3)

# The section is clockwise about the course. Its back beds into the wall.
_SECTION = np.array([[-1, -.36], [1, -.36], [1, .52], [.78, 1],
                     [-.78, 1], [-1, .52]])


def _png(rgb):
    image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    return pbr_model_export.encode_png_rgba(
        *image.size, image.convert('RGBA').tobytes())


def _limestone(mesh):
    """Use the same mineral beds and pits for the color and relief."""
    rng = np.random.default_rng(318)

    def field(width, height):
        noise = rng.standard_normal((height, width), dtype=np.float32)
        return np.asarray(Image.fromarray(noise).resize(
            (256, 256), Image.Resampling.BICUBIC))

    # Zone meshes sample a single mip level, even at grazing angles.
    bed = field(8, 20)
    clay = field(17, 14)
    grit = field(51, 62)
    sand = field(108, 108)
    pits = np.clip(-grit - .7 * sand - .4 * bed - 1.42, 0, 1)
    grain = 9 * bed + 4 * grit + 2 * sand - 12 * pits
    color = [153, 142, 125] + grain[..., None] + clay[..., None] * [7, 3, -2]
    image = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8))
    part = mesh.primitive('jeuno_stone', image, divisor=1)
    dy, dx = np.gradient(.3 * bed + .08 * grit + .025 * sand - .15 * pits)
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    part['normal_png'] = _png(127.5 * (normal + 1))
    part['orm_png'] = _png(np.dstack((
        255 - 27 * pits, 226 + 9 * grit + 13 * pits, np.zeros_like(dx))))
    return part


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
    scale = .94 / max(1.14, span.max())
    # Shift each cut inside the unused margin to break up repeats.
    phase = points.mean(0) @ [[.62, .21], [.12, .91], [.42, .53]]
    return .5 + (uv - center) * scale + (phase % 1 - .5) * (.96 - span * scale)


def _stone(mesh, first, last, shade):
    """Turn the edges into the joint and shade the recessed ends."""
    cut = min(.09, .017 / np.linalg.norm(last.mean(0) - first.mean(0)))
    a = first + cut * (last - first)
    b = last + cut * (first - last)
    left = first + .12 * (first.mean(0) - first)
    right = last + .12 * (last.mean(0) - last)
    for start, end, tone in ((left, a, .87), (a, b, 1.), (b, right, .87)):
        for j in range(len(first)):
            quad = np.array([start[j - 1], end[j - 1], end[j], start[j]])
            mesh.face(quad, _stone_uv(quad), True, shade * tone)
    mesh.face(left, _stone_uv(left), True, shade * .85)
    mesh.face(right, _stone_uv(right), False, shade * .85)


def _blocks(mesh, first, last, size, shade):
    count = math.ceil(np.linalg.norm(last.mean(0) - first.mean(0)) / size)
    cuts = np.linspace(first, last, count + 1)
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        tone = shade * (1 - .045 * (3 * i % 4))
        gap = (b - a) * .004
        _stone(mesh, a + gap, b - gap, tone)


def _course(mesh, a, b, face, width, depth, shade=1.):
    axis = b - a
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, face)
    section = _SECTION[:, :1] * side * width + _SECTION[:, 1:] * face * depth
    size = .44 + width if axis[1] else 1.08
    _blocks(mesh, a + section, b + section, size, shade)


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
        shade = 1. if key else .84 + .05 * (3 * i % 4)
        _stone(mesh, rings[0], rings[1], shade)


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


def _shaft(mesh, foot, height):
    """Turn the shaft and its collars against the brick face."""
    angles = np.linspace(0, math.pi, 11)
    normals = np.outer(np.cos(angles), _X) - np.outer(np.sin(angles), _Z)
    collar = [(.44, .102), (.5, .102), (.52, .118), (.554, .118),
              (.575, .098), (.625, .081)]
    rings = list(collar)
    for joint in np.linspace(.625, height - .625, round(height / .6))[1:-1]:
        rings.extend([(joint - .012, .081), (joint, .074),
                      (joint + .012, .081)])
    rings.extend((height - y, r) for y, r in reversed(collar))
    # Split the normals at the collar lips, keeping each arc smooth.
    for i, ((y, r), (top, radius)) in enumerate(zip(rings, rings[1:])):
        slope = (radius - r) / (top - y)
        shade = .8 if min(r, radius) < .081 else 1.
        color = (shade, shade, shade, 1.)
        start = len(mesh.verts)
        for j, normal in enumerate(normals):
            n = (normal + slope * _DOWN) / math.hypot(1., slope)
            for rise, width in ((y, r), (top, radius)):
                p = foot + normal * width - rise * _DOWN
                uv = (.08 + .8 * (rise - y), .08 + .21 * (i % 4) + .021 * j)
                mesh.verts.append((p, n, color, uv))
            if j:
                k = start + 2 * j
                mesh.tris.extend([(k - 2, k + 1, k - 1), (k - 2, k, k + 1)])


def _pier(mesh, base, half, height, length=0.):
    """Miter the projecting courses around the exposed arcade corners."""
    for rise, size, depth in ((.15, .13, .12), (.306, .025, .076),
                              (.4, .068, .16), (height - .42, .066, .15),
                              (height - .18, .17, .21)):
        mid = base - _DOWN * rise
        if length:
            y = _SECTION[:, :1] * size * _DOWN
            offset = _SECTION[:, 1:] * depth
            edge = mid + y - offset * _Z
            end = mid + y + length * _Z
            span = (half + offset) * _X
            path = [end - span, edge - span, edge + span, end + span]
            for a, b in zip(path, path[1:]):
                _blocks(mesh, a, b, 1.08, 1.)
        else:
            span = _X * (half + .06)
            _course(mesh, mid - span, mid + span, -_Z, size, depth)
    for sign in (-1, 1):
        foot = base + _X * (half - .1) * sign
        _shaft(mesh, foot, height)


def _arcade(mesh):
    _pier(mesh, np.array([0., 0., -.7]), .9, 4., 1.4)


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
                reach = half + _SECTION[:, 1:] * depth
                for face in (sign * _X, sign * _Z):
                    center = mid + _SECTION[:, :1] * width * _DOWN
                    edge = center + reach * face
                    span = reach * np.cross(face, _DOWN)
                    _blocks(mesh, edge - span, edge + span, 1.08, 1.)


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
    return [_limestone(mesh)]
