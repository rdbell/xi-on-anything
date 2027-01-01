"""Grow small sprays on the street planters and cypresses in Jeuno."""

import math
import random

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFilter

from pbr import bastok_arch
from pbr import geometry
from pbr import pbr_model_export
from pbr import san_arch

_UP = np.array([0., -1., 0.])
_CYPRESS = '_ju_w02_h'
_BED = '_ju_w021_h'
_PLANTER = '_ju_w03_h'
_SHAPES = {_CYPRESS: 0xe8a4b6104f80e33f, _BED: 0x8264f9232ba37f82,
           _PLANTER: 0xd8c7924ddc12bcbe}
_SHEETS = {244: (0xd70dbb9c05cebfc1, 0x6a09daf6aa622571),
           245: (0x84b06c3947ef4c60, 0xe0dab32cd1d89963)}


def _anchors(name, models):
    """Each card marks its center or branch tip with a shared UV."""
    pine = name != _PLANTER
    sheet = ('model', 'ju_w02c' if pine else 'ju_w03c')
    for sub in models.get(name, {}).get('subs', ()):
        if (sub['flags'] == 0x2000 and sub['tex_key'] == sheet and
                sub['mesh_hash'] == _SHAPES[name]):
            rows = geometry.triangles(sub)
            loc = .125 if pine else .25
            points = np.unique(rows[rows[:, :, 8] == loc, :3], axis=0)
            if len(points) == (28 if pine else 63):
                return points
    raise ValueError(f'Unexpected foliage on {name}')


def _ink(draw, rng, root, tip, width, color):
    """Paint two facets of a scale on the cypress spray."""
    delta = tip - root
    edge = width * np.array([delta[1], -delta[0]]) / np.linalg.norm(delta)
    mid = root + .55 * delta
    shade = rng.uniform(.77, 1.08)
    for sign in (-1, 1):
        tint = tuple(np.clip(color * shade, 0, 255).astype(int))
        pts = (root, mid + sign * edge, tip, mid)
        draw.polygon([tuple(p) for p in pts], tint)
        shade *= 1.19


def _spray(color):
    """Alternate two cutouts to keep the gaps between twigs open."""
    rng = random.Random(392)
    image = Image.new('RGBA', (512, 512), (*map(int, color), 0))
    draw = ImageDraw.Draw(image)
    for center in (128, 384):
        base = np.array([center, 15])
        _ink(draw, rng, base, base + (0, 475), 17, color * .83)
        for i in range(13):
            t = (i + rng.random() * .73) / 13
            sign = (-1)**i
            root = base + [0, 370 * t]
            tip = root + [sign * (1 - .57 * t) * rng.uniform(60, 88),
                          rng.uniform(72, 112)]
            green = color * (.76 + .56 * t)
            _ink(draw, rng, root, tip, 11, green * .73)
            for j in range(7):
                node = root + (tip - root) * (.133 * j + .07)
                skew = rng.uniform(-12, 9)
                angle = 37 if j % 2 else 2
                height = 28 if j % 2 else 45
                leaf = node + [sign * (angle + skew), height + .65 * skew]
                _ink(draw, rng, node, leaf, 12, green * (.85 + j * .069))
    return _filter_spray(image, color)


def _filter_spray(image, color):
    """Group fine scales so sunlit tips stay steady as the camera moves."""
    # Zone props use a single mip. Thin tips can flash against dark leaves.
    small = image.resize((80, 72), Image.Resampling.LANCZOS)
    alpha = small.getchannel('A')
    coverage = np.asarray(alpha, float)
    nearby = np.asarray(alpha.filter(ImageFilter.GaussianBlur(1.15)), float)
    mask = .62 * coverage + .38 * nearby
    rgb = np.asarray(small.convert('RGB'), float)
    tone = np.clip(rgb / np.maximum(color, 1), .68, 1.22)
    shade = .86 + .14 * np.clip(nearby / 180, 0., 1.)
    shade *= np.clip(.70 + coverage * .30 / 212, .70, 1.)
    rgb = color * (.73 * tone + .27) * (.73 * shade)[..., None]
    rgba = np.dstack((rgb, (mask - 20) * 1.65))
    return Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8))


def _cypress(mesh, rng, points):
    """Follow each branch from the trunk to its pointed end."""
    for tip in points:
        reach = tip * [1, 0, 1]
        out = reach / np.linalg.norm(reach)
        along = np.cross(_UP, out)
        for t in (.21, .43, .64, .84):
            length = (1 - t) * 1.2 + max(0., t - .69)
            base = tip - length * _UP - (1 - t) * reach
            side = along + out * rng.uniform(-.42, .42)
            side *= rng.uniform(.13, .20)
            lean = rng.uniform(-.91, .91)
            end = base + .42 * _UP + out * rng.uniform(.125, .215)
            end += side * lean
            u = rng.choice((0., .5))
            uv = [(u, 0.), (u + .5, 0.), (u + .5, 1.), (u, 1.)]
            mesh.face([base - side, base + side, end + side, end - side],
                      uv, False, rng.uniform(.72, 1.))


def _planter(mesh, rng, points):
    """Keep the crowns clear for roses. Let low leaves trail over the rim."""
    for root in points:
        x, y, z = root
        x -= round(x / 1.02) * 1.02
        if y < -1.17 or rng.random() < .11:
            continue
        out = np.array([x, 0., z]) / math.hypot(x, z)
        along = np.cross(_UP, out)
        droop = y > -.97 and abs(z) > .32
        lift = rng.uniform(-1.1, -.42) if droop else rng.uniform(-.36, .29)
        length = rng.uniform(.135, .222)
        lean = rng.uniform(-.53, .53)
        base = root - .032 * out
        for i in (-1, 0, 1):
            angle = lean + i * .89
            direction = math.cos(angle) * out + math.sin(angle) * along
            axis = length * (direction + (lift + .32 * i) * _UP)
            side = np.cross(_UP, direction)
            side += rng.uniform(-.69, .69) * _UP
            edge = .29 * length * side
            mid = base + .51 * axis + .145 * length * _UP
            shade = rng.uniform(.74, 1.)
            for sign in (-1, 1):
                uv = [(.5, .02), (.5, .98), (.5 + .46 * sign, .5)]
                mesh.face([base, base + axis, mid + sign * edge],
                          uv, sign > 0, shade)


def _green(textures, key, digest, height):
    tex = textures.get(('model', key))
    if not tex or tex[:3] != (digest, 128, 128):
        raise ValueError(f'Unexpected Jeuno foliage {key}')
    patch = np.frombuffer(tex[3], np.uint8).reshape(128, 128, 4)[:height]
    leaves = patch[patch[:, :, 3] > 120, :3]
    if leaves.size == 0:
        raise ValueError(f'Empty Jeuno foliage {key}')
    return np.percentile(leaves, 97, axis=0)


def _leaf(green):
    y, x = np.mgrid[:64, :64] / 63
    vein = np.abs(x - .5)
    tone = .52 + .84 * y - .26 * vein + .22 * np.exp(-38 * vein)
    tone += .07 * np.sin(29 * (y - .59 * vein))
    rgb = tone[..., None] * green * [1.47, 1.56, 1.14]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _plant(number, objects, models):
    names = [_CYPRESS, _PLANTER]
    if number == 245:
        names.append(_BED)
    anchors = {name: _anchors(name, models) for name in names}
    conifers = bastok_arch.Mesh()
    leaves = bastok_arch.Mesh()
    for item in objects:
        name = item['name']
        if name not in anchors:
            continue
        part = bastok_arch.Mesh()
        rng = random.Random(number * 65536 + item['index'])
        if name == _PLANTER:
            _planter(part, rng, anchors[name])
            san_arch.place(leaves, part, item)
        else:
            _cypress(part, rng, anchors[name])
            san_arch.place(conifers, part, item)
    if not conifers.tris or not leaves.tris:
        raise ValueError(f'Missing street plantings in {number}')
    return conifers, leaves


def shrubs(number, objects, models, textures):
    """Fit leaf fans to the street plantings in Upper and Lower Jeuno."""
    if number not in _SHEETS:
        raise ValueError(f'No street plantings for zone {number}')
    pine, rose = _SHEETS[number]
    spray = _spray(_green(textures, 'ju_w02c', pine, 32) * 1.115)
    leaf = _leaf(_green(textures, 'ju_w03c', rose, 64))
    conifers, leaves = _plant(number, objects, models)
    # Mesh.primitive discards alpha. Keep the air between the twigs.
    png = pbr_model_export.encode_png_rgba(*spray.size, spray.tobytes())
    branches = dict(verts=conifers.verts, tris=conifers.tris,
                    mat_name='cypress', mat_key='cypress', node_name='cypress',
                    metallic=0., roughness=.96, albedo_png=png,
                    alpha_test=True, double_sided=True)
    fans = leaves.primitive('shrub', leaf, divisor=1)
    fans['double_sided'] = True
    return [branches, fans]
