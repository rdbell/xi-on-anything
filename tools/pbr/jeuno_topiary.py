"""Grow short sprays from the clipped hedges in Ru'Lude."""

import math
import random

import numpy as np
from PIL import Image

from pbr import bastok_arch
from pbr import geometry
from pbr import san_arch

_UP = np.array([0., -1., 0.])
_SHEET = ('model', 'ju_w05c')
_HEDGES = {
    '_ju_w05_h': 0xf44673d33f3bdcfd,
    '_ju_w05b_h': 0x15d7b91a81ceb266,
    '_ju_w05c_h': 0x6919d534715504df,
    '_ju_w05d_h': 0x6b0b498137273e55,
}


def _sheet(textures):
    source = textures.get(_SHEET)
    if not source or source[:3] != (0xdabd017d6f7913db, 256, 256):
        raise ValueError('Unexpected Ru\'Lude foliage texture')
    pixels = np.frombuffer(source[3], np.uint8).reshape(256, 256, 4)
    bark = np.median(pixels[:128, :128, :3], axis=(0, 1))
    green = np.percentile(pixels[128:, :128, :3], 97, axis=(0, 1))
    y, x = np.mgrid[:64, :64] / 63
    rib = abs(2 * x - 1)
    blade = .53 + .63 * y + .21 * np.exp(-rib * 22)
    blade += .056 * np.sin(39 * (y - .19 * rib)) - .1 * rib
    stem = .72 + .23 * np.sin(x * math.pi)
    rgb = np.hstack((blade[..., None] * green, stem[..., None] * bark))
    return Image.fromarray(np.clip(rgb, 0, 255).astype('uint8'))


def _leaf(mesh, rng, root, axis, shade):
    """Fold both sides around a common vein."""
    width = np.linalg.norm(axis) * rng.uniform(.16, .25)
    side = np.cross(_UP, axis)
    side /= np.linalg.norm(side)
    normal = np.cross(axis, side) / np.linalg.norm(axis)
    roll = rng.uniform(-.83, .83)
    edge = width * (math.cos(roll) * side + math.sin(roll) * normal)
    mid = root + axis * rng.uniform(.44, .62)
    bend = width * rng.uniform(.29, .57) * normal
    for sign in (-1, 1):
        shoulder = mid + sign * edge - bend
        uv = [(.25, .02), (.25, .98), (.25 + sign * .22, .55)]
        mesh.face([root, root + axis, shoulder], uv, sign > 0, shade)


def _hedge(mesh, rng, rows):
    # Straight faces reach the foot. Each beveled corner ends just
    # below the clipped edge. The inner shell never reaches that edge.
    for row in sorted(rows, key=lambda r: r[:, 1].max() < -.5):
        edge = row[row[:, 1] < -.54]
        foot = row[:, 1].max()
        if len(edge) != 2 or -.5 <= foot < -.1:
            continue
        a, b = edge[:, :3]
        length = np.linalg.norm(b - a)
        along = (b - a) / length
        out = np.cross(along, _UP)
        if out @ edge[:, 3:6].mean(0) < 0:
            out = -out
        corner = foot < -.5
        count = 5 if corner else round(length * 10)
        span = (.13, .205) if corner else (.092, .148)
        for i in range(count):
            drop = rng.choice((rng.uniform(.01, .09), rng.uniform(.1, .35)))
            root = a + along * length * (i + rng.random()) / count
            root -= .026 * out + drop * _UP
            lean = rng.uniform(-.75, .75)
            size = rng.uniform(*span)
            for j in range(rng.randint(3, 5)):
                angle = lean + (j - 1.5) * .51
                direction = math.cos(angle) * out + math.sin(angle) * along
                rise = rng.uniform(-.35, .94)
                axis = size * (direction + rise * _UP)
                _leaf(mesh, rng, root, axis, rng.uniform(.7, 1.))


def _plant(name, models):
    for sub in models.get(name, {}).get('subs', ()):
        if sub['flags'] != 0x2000 or sub['tex_key'] != _SHEET:
            continue
        if sub['mesh_hash'] == _HEDGES[name]:
            return geometry.triangles(sub)
    raise ValueError(f'Unexpected garden mesh {name}')


def topiary(objects, models, textures):
    """Fit leaf sprays to the surveyed hedges in zone 243."""
    image = _sheet(textures)
    # Static sprays would float when the client culls the moving trees.
    plants = {name: _plant(name, models) for name in _HEDGES}
    mesh = bastok_arch.Mesh()
    for item in objects:
        name = item['name']
        if name not in plants:
            continue
        part = bastok_arch.Mesh()
        rng = random.Random(item['index'])
        _hedge(part, rng, plants[name])
        if not part.tris:
            raise ValueError(f'No foliage anchors on {name}')
        san_arch.place(mesh, part, item)
    if not mesh.tris:
        raise ValueError('No Ru\'Lude plantings')
    result = mesh.primitive('topiary', image, divisor=1)
    result['double_sided'] = True
    return [result]
