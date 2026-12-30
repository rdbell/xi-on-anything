"""Fit bowed staves and cast trim to Jeuno's casks and planters."""

import math

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import san_arch

_X, _DOWN, _Z = np.eye(3)
_CASKS = {
    244: ('talu', 0xd20eff2465c1059b, 'komono_1', (193, 108, 255, 132)),
    245: ('c_talu', 0xb57284e970e3f489, 'cho_01', (193, 225, 215, 254)),
    246: ('talu', 0x5a6ea01e27e318d3, 'e', (193, 20, 255, 45)),
}
_TROUGH = ('_ju_w03_h', 0x1915e1275ee4a67b, 'ju_w03c')
_URNS = [('_ju_w01_h', 0x17414816e16362f7, 'ju_w01c'),
         ('_ju_w02_h', 0x96c59952c8c0a305, 'ju_w02c')]
_IRON = ((.02, .02), (.02, .98), (.48, .98), (.48, .02))
_BRASS = tuple((u + .5, v) for u, v in _IRON)


def _image(textures, name):
    _, width, height, data = textures['model', name]
    return Image.frombytes('RGBA', (width, height), data).convert('RGB')


def _patina():
    y, x = np.mgrid[:64, :64] / 63
    grain = np.random.default_rng(77).standard_normal(x.shape)
    rim = np.exp(-((abs(y - .5) - .42) * 21)**2)
    tone = (.89 + .12 * np.sin(15 * x + 8 * y) +
            .08 * grain + .36 * rim)[..., None]
    metal = np.hstack((tone * [73, 64, 55], tone * [168, 130, 81]))
    return Image.fromarray(np.clip(metal, 0, 255).astype(np.uint8))


def _oak(image, crop):
    """Carry the local oak tone through the full height of a stave."""
    wood = image.crop(crop)
    if wood.width < wood.height:
        wood = wood.transpose(Image.Transpose.ROTATE_90)
    y, x = np.mgrid[:256, :256]
    wave = x + 1.3 * np.sin(.021 * y + .07 * x) + .003 * y
    for u, v in [(42, 37), (136, 109), (217, 201)]:
        knot = ((x - u) / 8)**2 + ((y - v) / 18)**2
        wave += 4. * np.exp(-knot)
    rng = np.random.default_rng(31)
    fibers = Image.fromarray(rng.standard_normal((24, 256)).astype('f'))
    grain = .09 * np.sin(1.52 * wave) + .095 * np.array(fibers.resize(x.shape))
    shade = (1.09 + grain + .049 * rng.standard_normal(x.shape))[..., None]
    oak = np.array(wood.resize(x.shape)) * shade * [1.12, 1., .88]
    return Image.fromarray(np.clip(oak, 0, 255).astype(np.uint8))


def _circle(sides):
    angles = math.tau * np.arange(sides) / sides
    return np.outer(np.cos(angles), _X) + np.outer(np.sin(angles), _Z)


def _trim(mesh, rings, uv=_BRASS, shade=1.):
    """Follow the outline from the inner lip around to the underside."""
    for top, bottom in zip(rings, rings[1:]):
        for i in range(len(top)):
            mesh.face([top[i - 1], bottom[i - 1], bottom[i], top[i]], uv,
                      True, shade)


def _turn(mesh, profile, uv=_BRASS, sides=24, center=0., shade=1.):
    axes = _circle(sides)
    rings = [center + y * _DOWN + radius * axes for y, radius in profile]
    _trim(mesh, rings, uv, shade)


def _stud(mesh, center, axis, width, height, depth):
    """A tapered rivet head with a raised center."""
    across = np.cross(_DOWN, axis)
    angles = np.arange(6) * math.tau / 6
    rim = (center + width * np.outer(np.cos(angles), across) +
           height * np.outer(np.sin(angles), _DOWN))
    tip = center + depth * axis
    for i in range(6):
        mesh.face([rim[i - 1], rim[i], tip], _BRASS[:3], True)


def _staves(mesh):
    """Bevel both edges of each stave into the seam."""
    profile = [(-1.29, .426), (-1.034, .519), (-.646, .573),
               (-.258, .519), (-.004, .426)]
    for i in range(16):
        angles = (i + np.array([0., .076, .924, 1.])) * math.tau / 16
        axes = np.outer(np.cos(angles), _X) + np.outer(np.sin(angles), _Z)
        u = (i % 8 + np.array([.06, .12, .88, .94])) / 8
        bevel = np.array([.013, 0., 0., .013])[:, None]
        panels = [(y * _DOWN + axes * (r - bevel), 1. + y / 1.31)
                  for y, r in profile]
        tone = 1. - .05 * (3 * i % 4)
        for (a, v), (b, w) in zip(panels, panels[1:]):
            for j, light in enumerate((.65, 1., .55)):
                left, right = u[j:j + 2]
                uv = [(left, v), (left, w), (right, w), (right, v)]
                mesh.face([a[j], b[j], b[j + 1], a[j + 1]],
                          uv, True, tone * light)


def _hoops(mesh):
    def band(sign, profile):
        points = [(-.646 + sign * y, r) for y, r in profile]
        _turn(mesh, points[::sign], _IRON, 16)

    for sign in (-1, 1):
        band(sign, [(.269, .52), (.28, .554), (.356, .539), (.366, .502)])
        band(sign, [(.562, .438), (.57, .471), (.635, .447), (.646, .397)])
        # Seat each rivet on the flat of a hoop, clear of the stave seam.
        for axis in _circle(32)[1::4]:
            center = (-.646 + sign * .318) * _DOWN + .525 * axis
            _stud(mesh, center, axis, .026, .026, .024)


def _trough(mesh):
    """The long trough tapers faster at the tips than at the sides."""
    lip = np.array([[1.909, 0], [1.689, .197], [1.331, .293],
                    [.718, .383], [0., .414]])
    bowl = np.array([[1.71, 0], [1.54, .137], [1.331, .254],
                     [.718, .332], [0., .359]])

    def rim(y, offset):
        section = lip + (y + .73) / .296 * (bowl - lip)
        section += offset * np.array([[1, 0], [.41, .91], [.2, .98],
                                      [.09, 1.], [0, 1.]])
        half = np.vstack((section, section[-2::-1] * [-1, 1]))
        ring = np.vstack((half, -half[1:-1]))
        return ring[:, :1] * _X + y * _DOWN + ring[:, 1:] * _Z

    _trim(mesh, [rim(y, r) for y, r in [(-.718, -.06), (-.751, -.04),
                                         (-.751, .022), (-.73, .047),
                                         (-.679, .04), (-.661, -.006)]])
    _trim(mesh, [rim(y, r) for y, r in [(-.48, -.01), (-.469, .022),
                                         (-.433, .028), (-.42, -.035)]],
          shade=.84)
    for sign in (-1, 1):
        _turn(mesh, [(-.43, .23), (-.352, .226), (-.318, .148),
                     (-.25, .104), (-.19, .114), (-.145, .177),
                     (-.125, .22), (-.074, .247), (-.056, .224)],
              sides=12, center=1.245 * sign * _X, shade=.78)
        for x, z in [(-1.15, .265), (-.58, .318), (0., .355),
                     (.58, .318), (1.15, .265)]:
            center = x * _X - .575 * _DOWN + sign * z * _Z
            _stud(mesh, center, sign * _Z, .138, .113, .085)


def _handles(mesh, small):
    """Sweep round stock along the two original handles."""
    path = np.array([[-.907, .481], [-.937, .555], [-.922, .613],
                     [-.878, .666], [-.815, .684], [-.752, .667],
                     [-.698, .613]])
    if small:
        path *= [.802, .721]
    for sign in (-1, 1):
        points = path[:, :1] * _DOWN + path[:, 1:] * sign * _Z
        across = np.cross(_X, np.gradient(points, axis=0))
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        section = _circle(6) * (.029 if small else .036)
        rings = [p + section[:, :1] * _X + section[:, 2:] * side
                 for p, side in zip(points, across)]
        _trim(mesh, rings)


def _urn(clay, metal, small):
    """Wrap the four painted panels around the curved belly."""
    scale = .802 if small else 1.
    radii = ([.35, .428, .544, .666, .69, .671, .435] if small else
             [.43, .632, .712, .748, .771, .735, .535])
    heights = [-1.05, -.803, -.65, -.5, -.365, -.241, -.006]
    rows = [.547, .644, .709, .773, .828, .883, .99]
    widths = [.163, .207, .219, .234, .234, .234, .234]
    axes = _circle(24)
    levels = [scale * y * _DOWN + radius * axes
              for y, radius in zip(heights, radii)]
    for k, (a, b) in enumerate(zip(levels, levels[1:])):
        v, w = rows[k:k + 2]
        for i in range(24):
            # Mirror the clay at panel edges to keep the glaze continuous.
            s = abs(i % 12 - 6) / 3 - 1
            t = abs((i + 1) % 12 - 6) / 3 - 1
            p, q = widths[k:k + 2]
            tex = [(.25 + p * s, v), (.25 + q * s, w),
                   (.25 + q * t, w), (.25 + p * t, v)]
            clay.face([a[i - 1], b[i - 1], b[i], a[i]], tex, True)
    neck = [(-1.108, .346), (-1.151, .372), (-1.151, .442),
            (-1.123, .469), (-1.072, .464), (-1.051, .439),
            (-1.03, .465), (-1.007, .442)]
    _turn(metal, [(y * scale, r * scale) for y, r in neck])
    _handles(metal, small)
    shoulder = radii[1]
    _turn(metal, [(-.86 * scale, shoulder - .08),
                  (-.858 * scale, shoulder - .014),
                  (-.82 * scale, shoulder + .022),
                  (-.792 * scale, shoulder + .026),
                  (-.774 * scale, shoulder - .01)], shade=.9)
    radius = .652 if small else .726
    _turn(metal, [(-.175 * scale, radius - .115),
                  (-.14 * scale, radius - .043),
                  (-.109 * scale, radius - .05),
                  (-.06 * scale, radius - .112),
                  (-.021 * scale, radius - .107),
                  (0., radius - .132)], shade=.86)


def craft(number, objects, models, textures):
    """Build a zone overlay from surveyed fixtures and their own artwork."""
    barrel, key, sheet, crop = _CASKS[number]
    survey = [(barrel, key, sheet), _TROUGH]
    if number != 246:
        survey.extend(_URNS)
    local = {}
    for name, key, sheet in survey:
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and not s['flags'] and
                   s['tex_key'] == ('model', sheet) for s in subs):
            raise ValueError(f'Unexpected container mesh {name} in {number}')
        parts = {'hardware': bastok_arch.Mesh()}
        if name == barrel:
            parts['oak'] = bastok_arch.Mesh()
            _staves(parts['oak'])
            _hoops(parts['hardware'])
        elif name == _TROUGH[0]:
            _trough(parts['hardware'])
        else:
            parts[sheet] = bastok_arch.Mesh()
            _urn(parts[sheet], parts['hardware'], name == _URNS[1][0])
        local[name] = parts
    meshes = {}
    for item in objects:
        for mat, part in local.get(item['name'], {}).items():
            dest = meshes.setdefault(mat, bastok_arch.Mesh())
            san_arch.place(dest, part, item)
    if not meshes:
        raise ValueError(f'No containers in zone {number}')
    result = []
    for mat, mesh in meshes.items():
        if mat == 'hardware':
            part = mesh.primitive(mat, _patina(), divisor=1)
            part.update(metallic=.39, roughness=.47)
        elif mat == 'oak':
            image = _oak(_image(textures, _CASKS[number][2]), crop)
            part = mesh.primitive(mat, image, divisor=1)
        else:
            part = mesh.primitive(mat, _image(textures, mat), divisor=1)
        result.append(part)
    return result
