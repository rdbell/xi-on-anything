"""Bind the forked edges of Lower Jeuno's static street banners."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_SOURCE = {
    'door': (0xd0ff8e107ba095c0, 0x85b8dbbec5a66f58),
    'stone01': (0xbff80e96fa84fb00, 0x881ff7957ae6fb8c),
}
# A zone mesh outlives the distant cloth seen through the arch. Keep only
# the three placements with visible fabric in the Lower Jeuno captures.
_PLACEMENTS = {603, 605, 606}
_X, _DOWN, _Z = np.eye(3)


def _weave():
    """Run a herringbone stitch between the two cords of the binding."""
    y, x = np.mgrid[:48, :512]
    v = y / 47
    braid = .5 + .5 * np.cos(math.tau * (x / 6 + abs(v - .5) * 4))
    green = (1 + .16 * braid[..., None]) * [49, 89, 83]
    thread = (.77 + .23 * braid[..., None]) * [231, 205, 148]
    welt = np.exp(-((v - .31) / .16)**2) + .8 * np.exp(-((v - .8) / .1)**2)
    sheet = green + welt[..., None] * (thread - green)
    return Image.fromarray(sheet.astype('uint8'))


def _binding():
    """Turn the hem around both rods and miter the two tails at the notch."""
    # The cloth wraps a pair of rods. Between them it is only .021 thick.
    edge = [(-1.276, .015), (-1.2, .071), (-.994, 0.), (-.38, .008),
            (.37, .002), (1.08, .01), (1.721, 0.), (1.836, .073),
            (1.916, 0.), (2.42, .007), (3.1326, 0.)]
    path = [(y, -2.328, r) for y, r in edge]
    path.append((2.513, -1.6621, 0.))
    path.extend((y, -.9961, r) for y, r in reversed(edge))
    y, z, roll = np.array(path).T
    points = np.column_stack((np.zeros_like(y), y, z))
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    sides = np.cross(_X, segments / lengths[:, None])
    mid = (sides[:-1] + sides[1:]) / 2
    cuts = np.vstack((sides[0], mid / (mid * mid).sum(1)[:, None], sides[-1]))
    profile = np.array([[.016, -.046], [.044, -.03], [.052, -.01],
                        [.048, .024], [.021, .067]])
    section = np.vstack((profile, profile[::-1] * [-1, 1]))
    depth, width = section.T
    rings = []
    for point, cut, radius in zip(points, cuts, roll):
        x = depth + np.sign(depth) * radius
        rings.append(point + x[:, None] * _X + width[:, None] * cut)
    distance = np.r_[0., lengths.cumsum()]
    mesh = bastok_arch.Mesh()
    # Give the rolled seam a strip of its own between the two cloth faces.
    v = (width + .05) / .12
    v[[0, len(profile) - 1]] += [.02, -.02]
    cap = np.column_stack((.5 + depth, (width + .05) / .12))
    mesh.loft(rings, distance / distance[-1], v, cap_uv=cap)
    return mesh


def _bronze():
    y, x = np.mgrid[:64, :64] / 63
    grain = np.random.default_rng(245).normal(0., .045, x.shape)
    wear = .85 + .11 * np.sin(11 * y + 3 * x) + grain
    rim = .38 * np.exp(-((abs(x - .5) - .38) * 16)**2)
    metal = (wear + rim)[..., None] * [171, 128, 77]
    return Image.fromarray(np.clip(metal, 0, 255).astype('uint8'))


def _turn(mesh, origin, axis, profile, shade=1.):
    angle = np.arange(8) * math.tau / 8
    start = _Z if axis[0] else _X
    radial = (np.cos(angle)[:, None] * start +
              np.sin(angle)[:, None] * np.cross(start, axis))
    rings = [origin + axis * t + radius * radial for t, radius in profile]
    cap = .5 + .48 * np.column_stack((np.cos(angle), np.sin(angle)))
    mesh.loft(rings, np.linspace(.02, .98, len(rings)),
              np.linspace(.02, .98, 8), shade, cap_uv=cap)


def _fittings():
    """Seat the collars on the shaft and cap the square counterweights."""
    mesh = bastok_arch.Mesh()
    pole = -1.1987 * _DOWN
    bracket = -1.05 * _DOWN - .202 * _Z
    for side in (-_X, _X):
        _turn(mesh, bracket, side, [(.09, .155), (.122, .179), (.14, .158),
                                    (.146, .102), (.18, .08), (.21, .04)])
    _turn(mesh, pole, -_Z, [(.37, .145), (.42, .17), (.47, .162),
                            (.51, .108), (.6, .078), (.86, .078)], .84)
    ferrule = [(-.065, .072), (-.048, .118), (-.022, .119), (0., .095),
               (.025, .119), (.05, .119), (.07, .072)]
    for z in (-.91, -2.405):
        _turn(mesh, pole + z * _Z, -_Z, ferrule)
    _turn(mesh, pole, -_Z, [(2.46, .117), (2.52, .17), (2.62, .105),
                            (2.68, .133), (2.98, .015)])
    for z in (-.875, -2.458):
        center = 1.875 * _DOWN + z * _Z
        _turn(mesh, center, _DOWN, [(-.155, .086), (-.13, .13), (0., .133),
                                    (.13, .13), (.165, .09), (.225, .03)], .8)
        for side in (-_X, _X):
            _turn(mesh, center, side, [(.106, .08), (.15, .067), (.18, .03)])
        for y in (-.11, .11):
            ring = center + y * _DOWN
            _turn(mesh, ring, _DOWN, [(-.034, .119), (-.019, .146),
                                      (.019, .146), (.034, .119)])
    return mesh


def banners(objects, models, textures):
    """Return the textile and metal fittings in Lower Jeuno coordinates."""
    items = [item for item in objects
             if item['name'] == 'hata' and item['index'] in _PLACEMENTS]
    if not items:
        raise ValueError('No Lower Jeuno banners')
    subs = models.get('hata', {}).get('subs', ())
    if len(subs) != len(_SOURCE):
        raise ValueError('Unexpected banner mesh count')
    for name, (mesh, sheet) in _SOURCE.items():
        key = ('model', name)
        if (key not in textures or textures[key][0] != sheet or
                not any(s['mesh_hash'] == mesh and s['tex_key'] == key and
                        not s['flags'] for s in subs)):
            raise ValueError(f'Unexpected banner source {name}')
    cloth, bronze = bastok_arch.Mesh(), bastok_arch.Mesh()
    binding, fittings = _binding(), _fittings()
    for item in items:
        san_arch.place(cloth, binding, item)
        san_arch.place(bronze, fittings, item)
    trim = cloth.primitive('banner_trim', _weave(), divisor=1)
    metal = bronze.primitive('banner_bronze', _bronze(), divisor=1)
    metal.update(metallic=.42, roughness=.46)
    return [trim, metal]
