"""Trace the waterline around rocks, mangrove roots and the hull."""

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFilter

from pbr import pbr_zone_export as zone


def _obstacles(source, coast):
    for obj in source[0]:
        parts = source[1].get(obj['name'], {}).get('subs', [])
        for part in parts:
            if part['tex_key'][1] not in ('kin_w06c', 'ken_f2'):
                continue
            mat = zone.make_trs_row(*obj['pos'], *obj['rot'], *obj['scale'])
            points = [zone.row_xform_pt(mat, v[0]) for v in part['verts']]
            if part['tris']:
                yield np.asarray(points)[part['tris']]
    for part in coast:
        points = np.asarray([v[0] for v in part['verts']])
        if part['tris']:
            yield points[part['tris']]


def _contours(triangles):
    """Intersect the triangle edges with each beach's water level."""
    level = np.where(triangles[:, 0, 0] < -700., -4.044, 3.956)
    heights = triangles[:, :, 1] - level[:, None]
    a, b = np.nonzero((heights > 0) != (np.roll(heights, 1, axis=1) > 0))
    start = triangles[a, b]
    end = triangles[a, b - 1]
    t = heights[a, b] / (heights[a, b] - heights[a, b - 1])
    points = start + t[:, None] * (end - start)
    return points[:, (0, 2)].reshape(-1, 2, 2)


def contacts(coast):
    """Project low beach debris onto three strips of sand in the alpha map."""
    mask = Image.new('L', (4096, 1024))
    pen = ImageDraw.Draw(mask)
    for part in coast:
        points = np.asarray([v[0] for v in part['verts']])
        if not part['tris']:
            continue
        x, y, z = points.T
        hidden = x < -700
        along = np.where(hidden, z - 149, np.where(x < 0, x + 181, x - 299))
        reach = np.where(hidden, -758 - x, np.where(x < 0, -118, -158) - z)
        # Reserve the finer alpha grid for the belt of beached debris.
        row = np.where(hidden, 8, np.where(x < 0, 26, 44))
        uv = np.stack((80 + along, row + reach), axis=1)
        uv *= (mask.width / 160, mask.height / 54)
        rise = np.where(hidden, -4, 4) - y
        faces = np.asarray(part['tris'])
        height = rise[faces]
        near = (height.min(1) < .17) & (height.max(1) >= -.01)
        for tri in uv[faces[near]]:
            pen.polygon(tri.ravel().tolist(), fill=255)
    core = mask.filter(ImageFilter.GaussianBlur(.85))
    soft = mask.filter(ImageFilter.GaussianBlur(2.4))
    shade = Image.blend(core, soft, .32)
    shade = shade.point(lambda v: min(255, round(1.32 * v)))
    return shade.resize((2048, 512), Image.Resampling.BOX)


def build(source, coast):
    """Store one beach per channel, eight samples per world unit."""
    masks = [Image.new('L', (2048, 512)) for _ in range(3)]
    pens = [ImageDraw.Draw(mask) for mask in masks]
    for tris in _obstacles(source, coast):
        for ((x, z), (xx, zz)) in _contours(tris):
            if x < -700:
                pen, center, shore = pens[0], 149, 758
                x, z, xx, zz = z, x, zz, xx
            elif x < 0:
                pen, center, shore = pens[1], -181, 118
            else:
                pen, center, shore = pens[2], 299, 158
            pen.line([(1024 + 8*(x - center), 64 - 8*(z + shore)),
                      (1024 + 8*(xx - center), 64 - 8*(zz + shore))],
                     fill=255, width=3)
    image = Image.merge('RGB', masks)
    near = image.filter(ImageFilter.GaussianBlur(1.2))
    outer = image.filter(ImageFilter.GaussianBlur(4.))
    return Image.blend(near, outer, .48)
