"""Fit timber sashes and curved glazing bars to Jeuno's street windows."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_SHEETS = {
    244: ('komono_1', 0x45a5bd990ff636bf, (129, 1, 159, 63)),
    245: ('stone01', 0x881ff7957ae6fb8c, (103, 33, 127, 95)),
}
_FACADES = {
    244: {
        'h_syoku': (0xbdf0f34574c75155, 2),
        'h_syoku0': (0x322e51f33f621096, 1),
        'h_minka0': (0x683581764239ac09, 2),
        'h_minka2': (0x16f9d767ffc7b37a, 1),
        'h_minka3': (0x3fb82e0d5c8aaa54, 1),
        'h_minka4': (0x57fc6c5b529fdf01, 2),
        'h_shop': (0xbf4378c9e09b5746, 8),
        'h_shop0': (0x13b17234ee4567d0, 2),
        'h_kusuri': (0x1daf7463e45dd883, 7),
        'h_kusuri0': (0x2dab13e7620fd100, 1),
    },
    245: {'syoukou': (0xcb50e4127743e442, 9)},
}


def _art(number, textures):
    name, key, crop = _SHEETS[number]
    sheet = textures.get(('model', name))
    if not sheet or sheet[:3] != (key, 256, 256):
        raise ValueError(f'Unexpected window texture {name}')
    image = Image.frombytes('RGBA', (256, 256), sheet[3])
    return np.asarray(image.crop(crop).convert('RGB'))


def _wood(art):
    """Lay the grain along each member, including the curved head."""
    color = np.percentile(art, 17, axis=(0, 1)) * [2.16, 1.85, 1.61]
    rng = np.random.default_rng(394)
    y, x = np.mgrid[:64, :512]
    grain = Image.fromarray(rng.normal(0., .075, (64, 13)).astype('f'))
    wave = y + 1.6 * np.sin(x * .018 + y * .2)
    tone = 1. + .091 * np.sin(wave * 1.3) + np.asarray(grain.resize((512, 64)))
    tone += rng.normal(0., .035, x.shape)
    return Image.fromarray(np.clip(color * tone[..., None], 0, 255).astype('B'))


def _glass(art, upper):
    """Recover the glass gradient under the dark painted bars."""
    tones = np.percentile(art, 92, axis=1)
    ramp = np.array([tones[i:i + 12].mean(axis=0) for i in range(51)])
    y, x = np.mgrid[:512, :256]
    color = ramp[(y * len(ramp)) // 512] * [1.01, 1.06, 1.1]
    u = (x + .5) / 256 - .5
    v = (y + .5) / 512
    if upper:
        rings = np.minimum(abs(v - .305), abs(v - .832))
        roundel = (u / .205)**2 + (rings / .066)**2
        gem = (abs(u) / .278)**1.4 + (abs(v - .569) / .15)**1.4
        color[gem < 1.] *= [.88, 1.04, 1.12]
    else:
        roundel = (u / .209)**2 + ((v - .565) / .094)**2
    color[roundel < 1.] *= [1.23, 1.025, .76]
    rng = np.random.default_rng(877)
    for size, weight in ((8, .08), (37, .032), (94, .021)):
        ripple = Image.fromarray(rng.normal(0., weight, (size * 2, size))
                                 .astype('f'))
        color *= 1. + np.asarray(ripple.resize((256, 512)))[..., None]
    band = v + .21 * u + .013 * np.sin(25 * u + 10 * v)
    color += (17 * np.exp(-((band - .34) / .052)**2))[..., None]
    return Image.fromarray(np.clip(color, 0, 255).astype('B'))


def _pane(radius, spring, foot, width, height, depth):
    """Tuck the pane under the curved rebate on all four sides."""
    mesh = bastok_arch.Mesh()
    t = np.linspace(math.pi, 0., 15)
    arch = np.column_stack((radius * np.cos(t), spring - (spring - width)
                            * np.sin(t)))
    path = np.vstack(([-radius, foot], arch, [radius, foot]))
    uv = path / [2 * (radius + width), height] + [.5, 0.]
    points = np.column_stack((path, np.full(len(path), -depth)))
    mesh.face(points, uv, False)
    return mesh


def _bar(mesh, path, width, depth, shade=1., back=-.004):
    """Miter the bevels down both edges. The back meets the old pane."""
    path = np.array(path)
    edge = np.diff(path, axis=0)
    length = np.linalg.norm(edge, axis=1)
    normal = edge[:, ::-1] * [1, -1] / length[:, None]
    if np.array_equal(path[0], path[-1]):
        normal = np.vstack((normal[-1], normal, normal[0]))
    else:
        normal = np.vstack((normal[0], normal, normal[-1]))
    mid = (normal[:-1] + normal[1:]) * .5
    cut = width * mid / (mid * mid).sum(axis=1, keepdims=True)
    u = np.r_[0., np.cumsum(length)]
    u = .02 + .96 * u / max(u[-1], 1.)
    profile = [(-1, back), (-1, depth * .64), (-.62, depth),
               (.62, depth), (1, depth * .64), (1, back)]
    rings = [np.column_stack((path + s * cut, np.full(len(path), -d)))
             for s, d in profile]
    for j, (a, b) in enumerate(zip(rings, rings[1:])):
        v, w = .05 + j * .18, .23 + j * .18
        value = shade * (.55, 1., .77, 1., .55)[j]
        for i in range(1, len(path)):
            uv = [(u[i-1], v), (u[i], v), (u[i], w), (u[i-1], w)]
            mesh.face([a[i-1], a[i], b[i], b[i-1]], uv, True, value)


def _oval(y, x_radius, y_radius, count=16):
    t = np.linspace(0., 2 * math.pi, count + 1)
    path = np.column_stack((x_radius * np.cos(t), y + y_radius * np.sin(t)))
    path[-1] = path[0]
    return path


def _frame(mesh, radius, spring, foot, width, depth):
    t = np.linspace(math.pi, 0., 15)
    curve = np.column_stack((radius * np.cos(t),
                             spring - (spring - width * 1.5) * np.sin(t)))
    path = np.vstack(([-radius, foot], curve, [radius, foot], [-radius, foot]))
    _bar(mesh, path, width, depth, back=-.104)
    _bar(mesh, [(-radius, foot), (radius, foot)], width * .53, depth * 1.35,
         back=depth * .62)


def _upper(mesh):
    _frame(mesh, .427, .39, 2.191, .052, .073)
    _bar(mesh, [(0., .076), (0., 2.19)], .031, .058)
    for y in (.441, .962, 1.641):
        _bar(mesh, [(-.423, y), (.423, y)], .034, .05)
    for y in (.697, 1.904):
        _bar(mesh, _oval(y, .205, .151), .032, .038, .84)
    for sign in (-1, 1):
        path = [(.017, .973), (.088, 1.019), (.199, 1.155), (.278, 1.302),
                (.199, 1.449), (.088, 1.585), (.017, 1.63)]
        _bar(mesh, np.array(path) * [sign, 1], .021, .034, .84)
        _bar(mesh, [(sign * .278, 1.302), (sign * .423, 1.302)],
             .023, .03, .84)


def _lower(mesh):
    _frame(mesh, .262, .292, 1.237, .037, .051)
    _bar(mesh, _oval(.733, .126, .122), .018, .026)
    _bar(mesh, [(-.26, .306), (.26, .306)], .019, .038)
    for sign in (-1, 1):
        path = [(.184, .122), (.022, .306), (.26, .603),
                (.126, .733), (.26, .881), (.016, 1.211)]
        _bar(mesh, np.array(path) * [sign, 1], .016, .03)
    for start, end in ((.31, .615), (.85, 1.231)):
        _bar(mesh, [(0., start), (0., end)], .02, .034)


def _openings(number, name, models):
    """Only the crown of each window samples the tip of the painted arch."""
    sheet, _, (x, y, end, _) = _SHEETS[number]
    key, expected = _FACADES[number][name]
    subs = models.get(name, {}).get('subs', ())
    sub = next((s for s in subs if s['mesh_hash'] == key and
                s['tex_key'] == ('model', sheet) and not s['flags']), None)
    if not sub:
        raise ValueError(f'Unexpected window mesh {name}')
    count = 0
    for point, normal, _, (u, v) in sub['verts']:
        if abs(v * 256 - y) > .01 or abs(u * 256 - (x + end) / 2) > 1.01:
            continue
        if name == 'h_shop' and point[1] < -7:
            continue
        axis = 0 if abs(normal[0]) > abs(normal[2]) else 2
        face = np.eye(3)[axis] * np.sign(normal[axis])
        yaw = math.atan2(-face[0], -face[2])
        pos = np.array(point) + (.1 if number == 244 else 0.) * face
        scale = (1., 1., 1.)
        if name in ('h_minka0', 'h_kusuri', 'h_kusuri0'):
            scale = (1.1, 2.5 / 2.288, 1.)
        yield dict(pos=pos, rot=(0., yaw, 0.), scale=scale)
        count += 1
    if count != expected:
        raise ValueError(f'Unexpected window count on {name}')


def windows(number, objects, models, textures):
    """Place the two districts' sashes on their original static facades."""
    if number not in _FACADES:
        raise ValueError(f'Unexpected window district {number}')
    art = _art(number, textures)
    sash = bastok_arch.Mesh()
    if number == 244:
        _upper(sash)
    else:
        _lower(sash)
    # Shop lights run as close as .00367 to the original glass.
    upper = number == 244
    pane = (_pane(.41, .39, 2.18, .077, 2.288, .008) if upper else
            _pane(.25, .292, 1.23, .052, 1.298, .005))
    shop = _pane(.41, .39, 2.18, .077, 2.288, .0018)
    mesh = bastok_arch.Mesh()
    panes = bastok_arch.Mesh()
    for obj in objects:
        name = obj['name']
        if name not in _FACADES[number]:
            continue
        local = bastok_arch.Mesh()
        glass = bastok_arch.Mesh()
        panel = shop if name in ('h_shop', 'h_shop0') else pane
        for opening in _openings(number, name, models):
            san_arch.place(local, sash, opening)
            san_arch.place(glass, panel, opening)
        san_arch.place(mesh, local, obj)
        san_arch.place(panes, glass, obj)
    if not mesh.tris:
        raise ValueError(f'No window placements in {number}')
    wood = mesh.primitive('jeuno_sash', _wood(art), divisor=1)
    wood['roughness'] = .69
    glass = panes.primitive('jeuno_glass', _glass(art, upper), divisor=1)
    glass['roughness'] = .31
    return [wood, glass]
