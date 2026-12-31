"""Trace broken limestone shelves along Valkurm's painted cliff bands."""

import functools
import math
import random

import numpy as np
from PIL import Image

from pbr import pbr_model_export
from pbr import pbr_zone_export as zone
from pbr import valkurm_beds

# Concentrate the exposed bands at headlands and the ends of ridges.
_FACES = ((225, -150, 29), (188, -92, 30), (99, -63, 16),
          (370, -147, 30), (-254, -113, 32), (-111, -114, 25),
          (-741, 71, 28), (-744, 218, 25))


def _cliffs(source):
    """Only the opaque chalk. The other sheets carry turf and shore marks."""
    objects, models, _, _ = source
    for obj in objects:
        if not obj['name'].startswith(('ke_moa_', 'ke_moacl_')):
            continue
        x, _, z = obj['pos']
        if not any(math.hypot(x-i, z-j) < r + 26 for i, j, r in _FACES):
            continue
        model = models[obj['name']]
        m = zone.make_trs_row(*obj['pos'], *obj['rot'], *obj['scale'])
        world = np.asarray(m).reshape(4, 4)
        for sub in model['subs']:
            if sub['flags'] or not sub['tris']:
                continue
            if sub['tex_key'][1] != 'kin_w01':
                continue
            p, normal, _, uv = map(np.asarray, zip(*sub['verts']))
            p = p @ world[:3, :3] + world[3, :3]
            normal = normal @ np.linalg.inv(world[:3, :3]).T
            indices = np.asarray(sub['tris']).reshape(-1, 3)
            yield np.column_stack((p, normal, uv)), indices


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True),
                               1e-8)


def _divide(vertices, faces):
    """Share edge midpoints within each UV island."""
    a, b, c = faces.T
    endpoints = np.vstack((faces[:, :2], faces[:, 1:], faces[:, ::2]))
    pairs, index = np.unique(np.sort(endpoints), axis=0, return_inverse=True)
    x, y, z = index.reshape(3, -1) + len(vertices)
    children = np.array(((a, x, z), (x, b, y), (z, y, c), (x, y, z)))
    return (np.vstack((vertices, vertices[pairs].mean(1))),
            children.transpose(0, 2, 1).reshape(-1, 3))


def _relief(points, normals):
    x, y, z = points.T
    distance = np.minimum.reduce(
        [np.hypot(x-i, z-j) - r for i, j, r in _FACES])
    cliff = np.clip((normals[:, 1] + .975) * 5.5, 0., 1.)
    exposure = cliff * np.clip(-distance*.16, 0., 1.)
    fold = 1.7*np.sin(.27*x+.38*z) + .65*np.cos(.42*x-.66*z)
    grain = np.sin(5.17*x + 3*z + y) + np.sin(3.73*z - 2.31*x + 1.6*y)
    band = 3.55*y + fold + .19*grain
    terrace = np.tanh(1.4*np.sin(band) + .6*np.sin(2*band))
    split = np.sin(.95*x - 1.63*z + .23*y) + .72*np.cos(.69*x + .54*z)
    cut = np.exp(-15 * (split + .11*grain)**2)
    depth = .42 + .17*terrace - .17*cut + .049*grain
    depth += .16*np.cos(.81*x + .46*z + .52*y)
    return exposure*depth - .086


def _plate(vertices, faces):
    for _ in range(3):
        vertices, faces = _divide(vertices, faces)
    # Shared positions retain their separate paint coordinates.
    p, index = np.unique(vertices[:, :3].round(4), axis=0, return_inverse=True)
    index = index.ravel()
    normals = np.zeros_like(p)
    np.add.at(normals, index, vertices[:, 3:6])
    normals = _unit(normals)
    ids = index[faces]
    edges = np.vstack((ids[:, :2], ids[:, 1:], ids[:, ::2]))
    pairs, count = np.unique(np.sort(edges), axis=0, return_counts=True)
    depth = _relief(p, normals)
    boundary = np.zeros(len(p), bool)
    boundary[pairs[count == 1]] = True
    slope = np.zeros(len(p), bool)
    slope[ids[boundary[ids].any(1)]] = True
    depth[slope] *= .44
    depth[boundary] = -.048
    p += normals * depth[:, None]
    a, b, c = p[ids].transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    area = np.linalg.norm(cross, axis=1)
    flip = (cross * normals[ids].mean(1)).sum(1) < 0
    cross[flip] *= -1
    shade = np.zeros_like(p)
    for indices in ids.T:
        np.add.at(shade, indices, cross)
    shade = _unit(_unit(shade) + .28*normals)
    strength = np.clip(.77 + .24*depth, .68, .97)
    colors = np.column_stack((strength, strength, strength, np.ones(len(p))))
    # Keep the sloping border triangles that intersect the source wall.
    active = (depth[ids].max(1) > 0.) & (area > 1e-6)
    keep, remap = np.unique(faces[active], return_inverse=True)
    rows = index[keep]
    verts = list(zip(map(tuple, p[rows]), map(tuple, shade[rows]),
                     map(tuple, colors[rows]), map(tuple, vertices[keep, 6:])))
    return verts, remap.reshape(-1, 3)


def _png(rgb):
    data = Image.fromarray(np.clip(rgb, 0, 255).astype('uint8')).convert('RGBA')
    return pbr_model_export.encode_png_rgba(*data.size, data.tobytes())


def _limestone(textures):
    _, w, h, data = textures['model', 'kin_w01']
    original = Image.frombytes('RGBA', (w, h), bytes(data)).convert('RGB')
    size = (1024, 1024)
    base = np.asarray(original.resize(size, Image.Resampling.BICUBIC), float)
    rng = np.random.default_rng(114)

    def noise(x, y):
        field = rng.standard_normal((y, x)).astype('f')
        return np.asarray(Image.fromarray(field).resize(size))

    beds = noise(38, 121)
    grain = noise(907, 891)
    flakes = noise(158, 201)
    seam = np.abs(noise(23, 9) + .16*beds + .049*flakes)
    split = np.exp(-seam*seam*187)
    light = .061*beds + .062*flakes + .04*grain - .29*split
    dy, dx = np.gradient(base[..., 1]/135 + light)
    n = np.stack((-dx*2.4, -dy*2.4, np.ones_like(dx)), 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    base += .66*(base - 142.)
    base *= (1.063, 1.018, .909)
    return _png(base*(1. + light[..., None])), _png(127.5*(1. + n))


# Measured sand-side anchors on the slope and along the lower cliff seams.
_FALLS = (
    (187., -80., .78, -1.19), (188., -82., .98, -1.15),
    (189., -84.25, 1.15, -.89), (191.68, -86.54, 1.16, -.73),
    (193.58, -89.61, .76, -1.23), (194.2, -89.2, .54, -1.25),
    (231.1, -152., 1.06, -1.56), (230.6, -149., .87, -1.55),
    (229.6, -146., 1.57, -1.13), (228.4, -144., .68, -.87),
    (221.6, -141.9, 1.3, -.15), (219.5, -141.2, .95, -.19),
    (-249.4, -112.9, 1.43, -1.54), (-250.5, -106.3, .98, -1.22),
    (-258., -101.4, 1.11, -.15), (-112., -110., 1.54, 1.47),
    (-742., 75.6, 1.6, .13), (-749., 75.3, .91, -.13),
    (-748., 209., 1.36, -.04), (365.6, -146.5, 1.36, 1.66),
)

# Keep loose stones on the steep banks at the edge of the chalk.
_BANKS = (
    (145.54, 132.79, .48, -2.93), (145.99, 132.64, .3, -3.12),
    (146.27, 132.87, .27, -3.18), (146.26, 132.38, .105, -2.67),
    (146.42, 132.27, .048, -3.11), (146.48, 132.77, .108, -2.97),
    (147.41, 133.05, .19, -2.86), (147.19, 133.07, .31, -2.94),
    (147.1, 132.73, .074, -3.25), (146.97, 132.78, .048, -2.01),
    (147.27, 132.84, .135, -2.97), (147.51, 132.94, .09, -2.74),
    (147.3, 132.69, .054, -2.84),
    (194.19, -96., .63, -1.13), (194.66, -96.98, .38, -1.23),
    (194.73, -96.31, .21, -.91), (194.93, -96.64, .12, -1.83),
    (194.57, -95.9, .24, -1.66), (195., -96.32, .075, -1.54),
    (195.17, -96.45, .054, -.91), (193.21, -97.98, .64, -1.37),
    (193.4, -98.66, .31, -1.45), (193.26, -99.01, .19, -1.99),
    (193.73, -98.75, .071, -1.79), (193.81, -98.91, .064, -1.85),
    (149.26, 134.89, .26, -2.34), (149.01, 134.37, .19, -2.42),
    (148.83, 134.14, .093, -2.21), (149.29, 134.54, .126, -1.88),
    (149.12, 134.21, .061, -1.98), (149.42, 134.45, .047, -2.29),
)


def _mound(mesh, root, angle, size, rng, height_at, sand):
    """Sink the lower ring into the sand and tilt the broken faces."""
    points, tris = mesh
    count = 14 if size > .5 else 7
    scale = size * (1.21 if sand else rng.uniform(.97, 1.35))
    width = size * rng.uniform(.76, 1.01)
    height = size * (.19 if sand else rng.uniform(.6, .96))
    along = np.array((math.cos(angle), 0., math.sin(angle)))
    across = np.array((-along[2], 0., along[0]))
    rim = []
    for i in range(count):
        a = math.tau * (i + rng.uniform(-.21, .21)) / count
        rim.append((math.cos(a), math.sin(a), rng.uniform(.79, 1.19)))
    profile = ((1., -1.08), (.96, .1), (.74, .71), (.52, .91))
    if sand:
        profile = ((1., -.42), (.76, .16), (.41, .78))
    origin = len(points)
    uv = np.asarray((rng.uniform(.45, .55), rng.uniform(.45, .55)))
    xyz, paint, color = [], [], []
    for j, (radius, rise) in enumerate(profile):
        for i, (x, z, r) in enumerate(rim):
            jitter = rng.uniform(.91, 1.09)
            p = root + (x*scale*along + z*width*across) * r*radius*jitter
            rough = rng.uniform(-.09, .09)
            if sand:
                y = height_at(p[0], p[2])
                if y is None or abs(y - root[1]) > .57:
                    return
                p[1] = y - height * (rise + .46*rough)
            else:
                p[1] -= height * (rise + rough - .2*x)
                if j == 0:
                    y = height_at(p[0], p[2])
                    if y is not None:
                        p[1] = max(p[1], y + .06)
            xyz.append(p)
            paint.append(uv + (.42 - .1*j)*np.asarray((x, z)))
            tone = .77 if sand else .65 + .21*rise
            color.append((tone, tone, tone, 1.))
    xyz.append(root - np.array((0., height, 0.)))
    paint.append(uv)
    color.append((.77, .77, .77, 1.))
    faces = []
    for j in range(len(profile)):
        for i in range(count):
            a = j*count + i
            b = j*count + (i+1) % count
            if j == len(profile)-1:
                faces.append((a, b, len(xyz)-1))
            else:
                faces.extend(((a, b, a+count), (a+count, b, b+count)))
    a, b, c = np.asarray(xyz)[faces].transpose(1, 0, 2)
    crosses = np.cross(b-a, c-a)
    normals = np.zeros_like(xyz)
    for indices in np.transpose(faces):
        np.add.at(normals, indices, crosses)
    points.extend(zip(map(tuple, xyz), map(tuple, _unit(normals)),
                      color, map(tuple, paint)))
    tris.extend(map(tuple, np.asarray(faces) + origin))


def _talus(source, rocks, seam):
    """Rest fallen pieces at the foot and taper the sand against them."""
    beach = valkurm_beds.Beach(source)
    sand = [], []
    for index, (x, z, size, angle) in enumerate(_FALLS):
        rng = random.Random(250 + index)
        for i in range(13):
            side = rng.uniform(.45, 1.72) * size if i else 0.
            dx = rng.uniform(-1.38, 1.38) * size if i else 0.
            px = x + dx*math.cos(angle) - side*math.sin(angle)
            pz = z + dx*math.sin(angle) + side*math.cos(angle)
            y = beach.height(px, pz)
            # A blended decal can hide the contact with the sand.
            # Anchor the largest blocks on the exposed chalk seam.
            if i == 0 and len(seam):
                nearest = np.argmin(np.hypot(seam[:, 0]-x, seam[:, 2]-z))
                corner = seam[nearest]
                if math.hypot(corner[0]-x, corner[2]-z) < .32:
                    px, y, pz = corner
            if y is None or y > (3.87 if px > -700 else -4.13):
                continue
            drift = i == 1
            scale = 1. if i < 2 else rng.uniform(.31, .61)/i**.72
            turn = angle + rng.uniform(-.33, .33)
            _mound(sand if drift else rocks, np.asarray((px, y, pz)), turn,
                   size*scale, rng, beach.height, drift)
    bank = functools.partial(beach.height, min_normal=.74)
    for i, (x, z, size, angle) in enumerate(_BANKS):
        y = bank(x, z)
        if y is not None:
            if beach.height(x, z) is None:
                y += .34 * size
            _mound(rocks, np.asarray((x, y, z)), angle, size,
                   random.Random(570 + i), bank, False)
    return sand


def build(source):
    """Raise chipped limestone bands from the original chalk faces."""
    points, tris, seam = [], [], []
    for vertices, faces in _cliffs(source):
        seam.extend(vertices[vertices[:, 7] == 1., :3])
        verts, indices = _plate(vertices, faces)
        tris.extend(map(tuple, indices + len(points)))
        points.extend(verts)
    if not tris:
        raise ValueError('No exposed Valkurm limestone')
    drifts, dunes = _talus(source, (points, tris), np.asarray(seam))
    color, normal = _limestone(source[2])
    meshes = [dict(verts=points, tris=tris, node_name='limestone',
                   mat_key='limestone', mat_name='limestone',
                   albedo_png=color, normal_png=normal,
                   roughness=.84, metallic=0., double_sided=True)]
    if dunes:
        _, w, h, raw = source[2]['model', 'ken_sn1']
        image = Image.frombytes('RGBA', (w, h), bytes(raw)).convert('RGB')
        rgb = np.asarray(image, float) * [1., .94, .87]
        meshes.append(dict(verts=drifts, tris=dunes, node_name='sand_drifts',
                           mat_key='sand_drifts', mat_name='sand_drifts',
                           albedo_png=_png(rgb), metallic=0., roughness=.93,
                           double_sided=True))
    return meshes
