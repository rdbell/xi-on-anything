"""Set weathered stone, driftwood and stranded kelp on Valkurm's beaches."""

import math
import random

import numpy as np
from PIL import Image

from pbr import pbr_model_export
from pbr import valkurm_beds

# Low remnants of the chalk headlands. Size falls off into the open bays.
_ROCKS = (
    (233.7, -162., 2.24), (241.9, -160.1, .85), (246.7, -162., 1.22),
    (252.5, -156., .43), (270.8, -158., .5), (285., -162.2, 1.34),
    (326.2, -155.3, .82), (347., -159., 1.2), (362., -156.2, 2.3),
    (-244., -118., 2.4), (-229., -121.8, 1.3), (-204., -117., .94),
    (-193., -122., 1.6), (-169., -113.9, .49), (-150., -118., .85),
    (-117., -116., 1.8), (-759.3, 77., 2.1), (-764.3, 88.4, 1.72),
    (-756.9, 116., .86), (-761.5, 131.5, 1.58), (-755.5, 144., .81),
    (-762.9, 148.2, 1.91), (-754., 158.5, .61), (-759., 173., 1.12),
    (-763., 191.6, 1.65), (-757., 204., 2.07),
)

# Wood and lighter debris collect on the landward edge of the wash.
_WRACK = (
    (239.5, -155.1, 0), (251.7, -153.8, 3.3), (256.9, -155., 0),
    (268., -156., 0), (290., -153.7, 2.8), (318., -154., 0),
    (323.7, -153.2, 0), (349., -155.2, 2.25), (361.6, -152.7, 0),
    (-237., -114.3, 0), (-210.3, -115.1, 0), (-201., -113.3, 3.1),
    (-192., -114.3, 0), (-163., -115., 0), (-141., -113.6, 2.1),
    (-119.9, -114.7, 0), (-753.3, 81., 0), (-755.1, 113., 2.7),
    (-754.2, 132., 0), (-755., 148.7, 0), (-753.5, 154.2, 3.3),
    (-754.5, 166., 0), (-753.4, 187.6, 0), (-754.1, 202., 2.4),
)


def _offset(root, angle, x, z=0., rise=0.):
    c, s = math.cos(angle), math.sin(angle)
    return (root[0] + c*x - s*z, root[1] - rise, root[2] + s*x + c*z)


def _anchor(beach, x, z, radius):
    """Keep the footprint on one of the three flat sand shelves."""
    y = beach.height(x, z)
    level = -4. if x < -700 else 4.
    for dx in (-radius, 0., radius):
        for dz in (-radius, 0., radius):
            h = beach.height(x + dx, z + dz) if dx or dz else y
            if h is None or abs(h - level) > .014:
                return None
    return x, y, z


def _tint(color, light):
    return tuple(min(c * light, 1.) for c in color) + (1.,)


class _Mesh:
    """Join profile rings or open strips and blend their face normals."""

    def __init__(self):
        self.vertices = []
        self.tris = []

    def add(self, rows, closed=False):
        last = []
        for row in rows:
            first = len(self.vertices)
            current = list(range(first, first + len(row)))
            self.vertices.extend(row)
            if last:
                # A single point caps a ring with a triangle fan.
                n = max(len(current), len(last))
                a = last * n if len(last) == 1 else last
                b = current * n if len(current) == 1 else current
                for i in range(n if closed else n - 1):
                    j = (i + 1) % n
                    if a[i] != a[j]:
                        self.tris.append((a[i], a[j], b[i]))
                    if b[i] != b[j]:
                        self.tris.append((b[i], a[j], b[j]))
            last = current

    def primitive(self, name, texture, roughness):
        if not self.vertices:
            raise ValueError(f'No sand shelf for {name}')
        positions = np.asarray([v[0] for v in self.vertices])
        a, b, c = positions[self.tris].transpose(1, 0, 2)
        faces = np.cross(b-a, c-a)
        normals = np.zeros_like(positions)
        for indices in np.transpose(self.tris):
            np.add.at(normals, indices, faces)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        verts = [(p, tuple(n), color, uv)
                 for (p, color, uv), n in zip(self.vertices, normals)]
        return dict(verts=verts, tris=self.tris, mat_key=name,
                    node_name=name, mat_name=name, albedo_png=texture[0],
                    normal_png=texture[1],
                    metallic=0., roughness=roughness, double_sided=True)


def _boulder(mesh, root, angle, size, rng):
    large = size > .4
    segments = 16 if large else 7
    width = rng.uniform(.44, .82)
    height = rng.uniform(.32, .69)
    lean = rng.uniform(-.32, .32)
    color = rng.choice(((1., .97, .93), (.81, .84, .86), (.92, .85, .75)))
    tone = rng.uniform(.72, 1.)
    rim = []
    for i in range(segments):
        a = (i + rng.uniform(-.15, .15)) * math.tau / segments
        rim.append((math.cos(a), math.sin(a), rng.uniform(.79, 1.17)))
    rows = []
    # Spread the side faces across the outer part of the texture.
    profile = ((-.27, 1., .49), (.25, .94, .35), (.42, 1., .3),
               (.78, .86, .21), (.95, .61, .13))
    for t, radius, uv_radius in (profile if large else profile[::2]):
        row = []
        for dx, dz, scale in rim:
            r = radius * scale * rng.uniform(.94, 1.06)
            x, z = r * dx - .22*t, r * dz
            h = t * (1. + lean * x) + rng.uniform(-.064, .064)
            p = _offset(root, angle, size*x, size*z*width, size*h*height)
            uv = (.5 + uv_radius*dx, .5 + uv_radius*dz)
            light = tone * min(1., .46 + .45*h + .1*abs(z))
            row.append((p, _tint(color, light), uv))
        rows.append(row)
    peak = _offset(root, angle, -.2*size, rise=size*height)
    mesh.add(rows + [[(peak, _tint(color, tone), (.5, .5))]], True)


def _limb(mesh, root, angle, length, radius, lift, rng):
    """Sweep worn ridges along the limb. Hide the grain seam underneath."""
    arc = rng.uniform(-1.6, 1.6)
    # The same stream places the other debris. Sample a fixed set of
    # ridges and broken ends before choosing the number of profile rings.
    ridges = [[rng.uniform(-1., 1.) for _ in range(9)] for _ in range(9)]
    ends = [[rng.uniform(-1., 1.) for _ in range(9)] for _ in range(2)]
    tint = (1., .98, .94)
    rows = []
    centers = []
    trunk = lift == 0.
    steps = 16 if trunk else 8
    for i in range(steps + 1):
        t = i / steps
        bend = math.sin(t*math.pi)
        x = t * length
        z = radius * (arc * bend + .29 * math.sin(8*t))
        y = lift*t + radius*(.17 + .48*bend)
        center = _offset(root, angle, x, z, y)
        if i % (steps // 8) == 0:
            centers.append(center)
        # Round the root ball past the fork. Sink each branch into its socket.
        base = 1.09 if trunk else 1.38
        width = radius * (base - (base - .34)*t**.81)
        row = []
        for j in range(19):
            u = j / 18
            a = math.tau*(u - .25) + .43*t
            k = (j // 2) % 9
            ridge = ridges[0][k] + .44*ridges[1][(k+j%2) % 9]
            scale = 1. + .11*ridge + .08*ridges[round(8*t)][k]
            r = width * scale
            edge = 0.
            if i == 0:
                edge = -.68*radius if trunk else 0.
                edge += radius * .21 * ends[0][k]
                r *= .65 if trunk else .53
            elif i == steps:
                edge = r * (.68*ends[1][k] + .22*ridge)
                r *= .77
            p = _offset(center, angle, edge, r*math.cos(a), r*math.sin(a))
            shade = .69 + .21*math.sin(a) + .075*ridge
            if i == 0 or i == steps:
                shade *= .81
            row.append((p, _tint(tint, shade), (.03 + .94*u, .05 + .9*t)))
        rows.append(row)
    start = _offset(centers[0], angle, -radius if trunk else -.26*radius)
    end = _offset(centers[-1], angle, -.13*radius)
    mesh.add([[(start, _tint(tint, .48), (.5, .01))]] + rows +
             [[(end, _tint(tint, .37), (.5, .99))]])
    return centers


def _wood(mesh, root, angle, length, rng):
    foot = _offset(root, angle, -.5*length)
    radius = length * .058
    limb = _limb(mesh, foot, angle, length, radius, 0., rng)
    for i, side in ((0, 1), (0, -1), (1, 1), (3, -1), (6, 1), (7, -1)):
        if rng.random() < .23:
            continue
        turn = rng.uniform(.38, 1.27) if i > 2 else rng.uniform(1.83, 2.9)
        lift = rng.uniform(-.21, 1.55) if i else rng.uniform(.55, 1.32)
        _limb(mesh, limb[i], angle + side*turn, length*rng.uniform(.11, .32),
              radius*rng.uniform(.29, .61), radius*lift, rng)


def _kelp(mesh, root, angle, length, rng):
    color = rng.choice(((.79, .83, .75), (1., .72, .65), (.65, .77, .74)))
    for _ in range(rng.randint(8, 12)):
        span = length * rng.uniform(.43, 1.17)
        width = rng.uniform(.035, .079)
        turn = angle + rng.uniform(-1.6, 1.6)
        phase = rng.uniform(0., math.tau)
        rows = []
        for i in range(9):
            t = i / 8
            curl = math.sin(10*t + phase)
            wave = math.sin(7*t + phase)
            half = width*(.17 + .9*math.sin(t*math.pi)**.54)
            row = []
            for side in (1, 0, -1):
                z = half*side + t*.13*wave
                y = (.032 + .023*curl) * math.sin(t*math.pi)
                y += half * (.2*wave*side - .19*abs(side))
                p = _offset(root, turn, t*span, z, y if 0 < i < 8 else -.012)
                light = .48 + .21*t + .26*math.sin(t*math.pi)
                row.append((p, _tint(color, light), (.5 - .45*side, t)))
            rows.append(row)
        mesh.add(rows)


def _shell(mesh, root, angle, size, rng):
    tint = rng.choice(((.94, .81, .74), (1., .97, .92), (.91, .73, .61)))
    width = rng.uniform(.64, 1.13)
    # Vary how the valve settled without moving other debris in the bed.
    lean = .22 * math.sin(3.1*root[0] + 2.7*root[2])
    spread = 1.78 + .41 * math.sin(11.*angle)
    bury = .044 + .031 * math.cos(1.3*root[2])
    rows = []
    for t in (.1, .46, .89, 1.):
        row = []
        for i in range(9):
            u = i / 8
            a = (.5-u)*spread
            radius = size * t * (1. - .07*(i % 2))
            h = .35 * math.sin(math.pi*t) - .23 * abs(a)**2
            h += lean * math.sin(a) * t + .038 * (i % 2) - bury
            y = size * (h if .2 < t < 1. else -.09)
            x = radius * math.cos(a)
            z = radius * math.sin(a) * width
            shade = .44 + .42*math.sin(math.pi*t) + lean*.26
            row.append((_offset(root, angle, x, z, y), _tint(tint, shade),
                        (u, t)))
        rows.append(row)
    mesh.add(rows)


def _textures():
    rng = np.random.default_rng(716)
    u, v = (np.indices((256, 256), dtype='f')[::-1] + .5) / 256

    def noise(nx, ny):
        field = rng.standard_normal((ny, nx)).astype('f')
        return np.asarray(Image.fromarray(field).resize((256, 256)))

    def png(data):
        rgb = np.clip(data, 0, 255).astype('uint8')
        rgba = Image.fromarray(rgb).convert('RGBA')
        return pbr_model_export.encode_png_rgba(256, 256, rgba.tobytes())

    def paint(rgb, grain, depth):
        dy, dx = np.gradient(grain * depth)
        normal = np.stack((-dx, -dy, np.ones_like(dx)), axis=2)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        return png(grain[..., None] * rgb), png(127.5*(1. + normal))

    grit = noise(241, 239)
    band = np.sin(v*41 + noise(6, 4) + noise(26, 36)*.45)
    chip = noise(13, 17)*.13 + noise(69, 50)*.12 + .079*grit
    seam = noise(9, 11) + .27*noise(22, 37) + .15*chip
    crack = np.exp(-seam**2*95)
    stone = paint([164, 161, 158], 1. + .08*band + chip - .4*crack, 2.1)
    grain = u + .012*noise(7, 4) + .003*noise(21, 13)
    wave = np.sin(grain * 221 + noise(13, 5))
    split = np.exp(-((wave + .74)*9)**2) * np.clip(noise(23, 7), 0., 1.)
    bark = .12*noise(22, 6) + .07*noise(119, 14) + .055*grit
    wood = paint([149, 133, 119], 1. + bark + .047*wave - .29*split, .72)
    rib = np.exp(-((u-.5)*19)**2)
    kelp = paint([118, 128, 74], .90 + .09*band + .29*rib + .06*grit, .6)
    ribs = np.cos(u * math.tau * 12)
    shell = paint([239, 227, 211], .92 + .18*ribs + .06*np.sin(47*v), 2.)
    return stone, wood, kelp, shell


def build(source):
    """Return four opaque materials, with no changes to collision."""
    beach = valkurm_beds.Beach(source)
    rocks, wood, kelp, shells = _Mesh(), _Mesh(), _Mesh(), _Mesh()
    for k, (x, z, size) in enumerate(_ROCKS):
        rng = random.Random(152 + k)
        angle = (math.pi/2 if x < -700 else 0.) + rng.uniform(-.66, .66)
        for i in range(rng.randint(11, 19)):
            a = rng.uniform(0., math.tau)
            r = size * rng.uniform(.5, 2.09) if i else 0.
            scale = size * (rng.uniform(.56, .95)/i**.87 if i else 1.)
            px, pz = x + r*math.cos(a), z + r*math.sin(a)
            p = _anchor(beach, px, pz, scale * 1.34)
            if p:
                _boulder(rocks, p, angle + rng.uniform(-.45, .45), scale, rng)
    for k, (x, z, length) in enumerate(_WRACK):
        rng = random.Random(741 + k)
        angle = (math.pi/2 if x < -700 else 0.) + rng.uniform(-.34, .34)
        anchor = _anchor(beach, x, z, max(.2, length*.48))
        if not anchor:
            continue
        if length:
            _wood(wood, anchor, angle, length, rng)
        weeds = rng.randint(2, 4)
        for i in range(rng.randint(17, 27)):
            dx, dz = rng.gauss(0, 1.26), rng.gauss(0., .59)
            px, _, pz = _offset(anchor, angle, dx, dz)
            p = _anchor(beach, px, pz, 1.2 if i < weeds else .26)
            if not p:
                continue
            if i < weeds:
                _kelp(kelp, p, angle, rng.uniform(.78, 1.28), rng)
            elif i % 3:
                _shell(shells, p, rng.uniform(0, math.tau),
                       rng.uniform(.085, .235), rng)
            else:
                _boulder(rocks, p, angle, rng.uniform(.047, .2), rng)
    stone, bark, blades, nacre = _textures()
    return [rocks.primitive('shore_stone', stone, .74),
            wood.primitive('driftwood', bark, .91),
            kelp.primitive('kelp', blades, .61),
            shells.primitive('shells', nacre, .47)]
