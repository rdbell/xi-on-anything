"""Restore the carved stone above Upper Jeuno's paired doors."""

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFilter
from PIL import ImageOps

from pbr import bastok_arch
from pbr import san_arch

# The fan starts at the foot of the crest. The right corner gives its axis.
_PANELS = {
    'h_syoku0': (0xa4e79802d5de6f8f, 80, 119),
    'h_minka0': (0xbc7da9c01052feee, 2, 8),
    'h_shop0': (0x12e2f5ead362f54c, 16, 18),
    'h_kusuri0': (0x2e058094dbbe7151, 2, 8),
}
_SHEET = ('model', 'komono_2')
_SIZE = (608, 176)

# The sheet mirrors a 38 by 22 texel carving about the middle prong.
# Trace one half in texels, measured from the top centre.
_CREST = [
    (0, 7), (.78, 7.1), (.85, 8.6), (.55, 9.15), (.83, 10.85),
    (1.7, 10.85), (2.95, 8.4), (3.8, 8.6), (4.18, 9.15), (3.8, 9.75),
    (3.05, 10.04), (2.76, 11.15), (3.7, 12.55), (4.56, 12.72),
    (5.82, 11.56), (6.45, 11.92), (6.12, 13.25), (4.02, 14.65),
    (1.9, 15.62), (0, 15.96),
]
_SCROLL = [
    (8.3, 11.82), (9.28, 10.67), (10.45, 10.18), (11.76, 10.06),
    (13.29, 10.54), (16.64, 12.61), (17.58, 12.91), (18.61, 12.87),
    (19.52, 12.47), (21.74, 10.98), (21.56, 11.92), (19.65, 13.64),
    (18.56, 14.16), (17.26, 14.16), (15.94, 13.64), (12.61, 11.72),
    (11.64, 11.33), (10.98, 11.64), (11.69, 12.45), (11.09, 13.53),
    (9.42, 13.94), (8.52, 13.41),
]


def _mask():
    image = Image.new('L', _SIZE)
    draw = ImageDraw.Draw(image)
    for sign in (-1, 1):
        for shape in (_CREST, _SCROLL):
            path = [((38 + sign * x) * 8, y * 8) for x, y in shape]
            draw.polygon(path, fill=255)
        for u, v, r in ((0, 7.47, 1.1), (3.4, 9.11, .88), (9.92, 12.46, 1.36)):
            x = (38 + sign * u) * 8
            draw.ellipse((x - 8 * r, (v - r) * 8, x + 8 * r, (v + r) * 8),
                         fill=255)
    return image


def _blur(image, width):
    blurred = image.filter(ImageFilter.GaussianBlur(width))
    return np.asarray(blurred, float) / 255.


def _relief():
    """Cut the scroll eyes and the curved line under the prongs."""
    mask = _mask()
    y, x = np.indices(_SIZE[::-1]) + .5
    x = abs(x / 8 - 38)
    y /= 8
    high = .71 * _blur(mask, 1.72) + .29 * _blur(mask, 4.04)
    high += .37 * np.exp(-((x / 3)**2 + ((y - 12.36) / 2.28)**2)) * high
    line = y - 14.44 + .08 * x**2
    high -= .30 * np.exp(-(line / .28)**2) * high * (x < 5)
    high -= .19 * np.exp(-((x - 1.28) / .31)**2 -
                         ((y - 12.27) / 1.16)**2) * high
    eye = np.hypot(x - 9.85, y - 12.53)
    high -= .18 * np.exp(-((eye - .68) / .2)**2) * high
    high += .38 * np.exp(-((x - 9.85) / .91)**2 - ((y - 12.6) / .94)**2)
    high += .27 * np.exp(-((x - 3.4) / .64)**2 - ((y - 9.1) / .60)**2)
    high += .27 * np.exp(-(x / .79)**2 - ((y - 7.47) / .73)**2)

    curve = np.hypot(x / 31.9, (y - 22.5) / 18.6)
    edge = np.maximum((curve - 1) * 23, y - 19.05)
    high += .56 * np.clip((edge + .54) / 1.12, 0, 1)
    high += .26 * np.exp(-((edge - .75) / .4)**2)
    dy, dx = np.gradient(high)
    shade = np.roll(_blur(mask, 5.75), 5, axis=0) * (1 - _blur(mask, 1.7))
    recess = np.exp(-((edge + .73) / .965)**2)
    return 29 * high + 354 * dy + 100 * dx - 49 * shade - 32 * recess


def _stone(textures):
    sheet = textures.get(_SHEET)
    if not sheet or sheet[:3] != (0x54ab749564b6acb9, 256, 256):
        raise ValueError('Unexpected stone texture for Upper Jeuno lintels')
    source = Image.frombytes('RGBA', (256, 256), sheet[3]).convert('RGB')
    left = source.crop((25, 233, 63, 255))
    carving = Image.new('RGB', (76, 22))
    carving.paste(left)
    carving.paste(ImageOps.mirror(left), (38, 0))

    # The bare stone below the sign carries the grain lost in the carving.
    patch = source.crop((13, 65, 63, 99)).convert('L')
    grain = .43 * (np.asarray(patch.resize(_SIZE), float) - np.mean(patch))
    pores = np.asarray(patch.resize((114, 33)), float)
    fine = Image.fromarray(np.tile(pores, (6, 6)).astype('f'))
    grain += .42 * (np.asarray(fine.resize(_SIZE)) - pores.mean())
    original = np.asarray(carving.resize(_SIZE)).mean(axis=2)
    tone = _relief() + grain + .2 * (original - 95)
    rgb = ([89, 81, 70] + tone[..., None]) * [1, .98, .93]
    stone = Image.fromarray(np.clip(rgb, 0, 255).astype('uint8'))
    # Filter across the scrolls to keep their ridges steady in a sidestep.
    return stone.resize((218, 104), Image.Resampling.LANCZOS)


def _panel(name, subs):
    key, center, right = _PANELS[name]
    sub = next((s for s in subs if s['mesh_hash'] == key and not s['flags']
                and s['tex_key'] == _SHEET), None)
    if not sub:
        raise ValueError(f'Unexpected stone lintel on {name}')
    verts = sub['verts']
    base = np.array(verts[center][0])
    axis = np.subtract(verts[right][0], base)
    axis /= np.linalg.norm(axis)
    plane = np.array([axis, [0, -1, 0]])
    out = np.cross(*plane)
    points = [verts[i][0] for tri in sub['tris'] if center in tri
              for i in tri if i != center]
    # The apothecary has two vertices at the peak of its arch.
    arc = np.unique(np.round((np.array(points) - base) @ plane.T, 4), axis=0)
    if len(arc) != 9:
        raise ValueError(f'Unexpected lintel arch on {name}')
    contour = np.vstack((arc, [0, 0]))
    rim = contour * .997 + [0, .001]
    face = contour * .975 + [0, .008]
    part = bastok_arch.Mesh()

    def facet(path, depth, shade):
        uv = np.asarray(path) / [2.4, -.5859] + [.5, 1.]
        xyz = base + np.asarray(path) @ plane + np.outer(depth, out)
        part.face(xyz, uv, False, shade)

    for a, b in zip(face[:-2], face[1:-1]):
        facet([face[-1], a, b], [.012] * 3, 1.)
    # Bury the back of the bevel in the surveyed stone.
    for i in range(len(rim)):
        facet([rim[i - 1], rim[i], face[i], face[i - 1]],
              [-.003, -.003, .012, .012], .8)
    return part


def lintel(number, objects, models, textures):
    """Fit a low relief to each stationary Upper Jeuno door arch."""
    if number != 244:
        return []
    mesh = bastok_arch.Mesh()
    for name in _PANELS:
        part = _panel(name, models.get(name, {}).get('subs', ()))
        for item in objects:
            if item['name'] == name:
                san_arch.place(mesh, part, item)
    if not mesh.tris:
        raise ValueError('No Upper Jeuno lintel placements')
    return [mesh.primitive('lintel', _stone(textures), divisor=1)]
