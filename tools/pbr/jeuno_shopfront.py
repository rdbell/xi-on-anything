"""Fit carved rims and worn emblems to Lower Jeuno's shop signs."""

import numpy as np
from PIL import Image
from PIL import ImageFilter

from pbr import bastok_arch
from pbr import san_arch


_SHEETS = {
    'ura_02': (0x370c030f4f7da579, 256, 256),
    'kanban': (0x4a4f37392ab371cf, 128, 128),
    'mark_01': (0x3bbb0155ba451d2e, 128, 64),
}
_HOODS = {
    'k_sake': (0x8a716059090e817c, 0xb3a944f6cb54aa59, 65),
    'k_yado': (0x9c6450ff4e3fbdaa, 0x9cfca7ea0b9ca1bf, 1),
}
_SIZE = 192
_WOOD_UV = ((.68, .05), (.986, .05), (.986, .95), (.68, .95))


def _sheet(textures, name):
    source = textures.get(('model', name))
    if not source or source[:3] != _SHEETS[name]:
        raise ValueError(f'Unexpected Lower Jeuno sheet {name}')
    return Image.frombytes('RGBA', source[1:3], source[3])


def _image(pixels):
    return Image.fromarray(np.clip(pixels + .5, 0, 255).astype(np.uint8))


def _emblem(board, marks, left):
    """Keep the grain visible through the original worn paint."""
    mark = marks.crop((left, 1, left + 30, 31))
    timber = board.crop((14, 86, 38, 110))
    size = (_SIZE, _SIZE)
    wood = np.array(timber.convert('RGB').resize(size), float)
    ink = np.array(mark.convert('RGB'), float)
    red = ink[:, :, 0]
    dark = np.median(ink[red <= np.percentile(red, 10)], axis=0)
    light = np.median(ink[red >= np.percentile(red, 90)], axis=0)
    field = mark.getchannel('R').resize(size, Image.Resampling.BILINEAR)
    field = np.array(field.filter(ImageFilter.GaussianBlur(2.6)), float)
    blend = np.clip((field - 118) / 44, 0., 1.)[..., None]
    light = light * [.94, .91, .87]
    paint = dark + blend * (light - dark)
    wear = np.array(mark.getchannel('A').resize(size), float) / 136
    pigments = wear.clip(0., 1.)[..., None]
    return _image(wood + (paint - wood) * pigments)


def _faces(mesh, sub, left, slot):
    """The reverse face has its own UVs. Clear the decal's depth bias."""
    for tri in sub['tris']:
        points, normals, _, uv = map(np.array, zip(
            *(sub['verts'][i] for i in tri)))
        patch = (uv * (128, 64) - (left, 1)) / 30
        if np.any(patch < 0.) or np.any(patch > 1.):
            raise ValueError('Unexpected Lower Jeuno emblem bounds')
        patch = .005 + .99 * patch
        patch[:, 0] = (patch[:, 0] + slot) / 3
        mesh.face(points + .026 * normals, patch, False)


def _bevel(mesh, sub, outline, profile):
    """Miter the rim along the source board, including the raised crest."""
    points = np.array([sub['verts'][i][0] for i in outline])
    normal = np.array(sub['verts'][outline[0]][1])
    edge = np.roll(points, -1, axis=0) - points
    outward = np.cross(normal, edge / np.linalg.norm(edge, axis=1)[:, None])
    half = .5 * (outward + np.roll(outward, 1, axis=0))
    cuts = half / np.sum(half * half, axis=1)[:, None]
    rows = [points + offset * cuts + lift * normal
            for offset, lift, _ in profile]
    for j, (a, b) in enumerate(zip(rows, rows[1:])):
        shade = profile[j][2] / 1.5
        for i in range(len(points)):
            quad = [a[i - 1], a[i], b[i], b[i - 1]]
            mesh.face(quad, _WOOD_UV, True, shade)


def _pins(mesh, sub):
    """Round the two pewter heads painted on each side of the hood."""
    angles = np.arange(8) * np.pi / 4
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    plane = np.column_stack((np.zeros(len(circle)), circle))
    uv = .5 + .44 * circle
    # The two sides map the same painted studs to different heights.
    for index, outer in ((1, .4434), (7, .4323)):
        p, n = sub['verts'][index][:2]
        for y, z in ((outer, -1.6958), (.4156, -.8042)):
            center = np.array([p[0], y, z])
            rim = center + (0., .047, .034) * plane
            tip = center + (0., .034, .025) * plane + .019 * np.array(n)
            for i in range(len(rim)):
                quad = [rim[i - 1], rim[i], tip[i], tip[i - 1]]
                mesh.face(quad, ((0, 0), (1, 0), (1, 1), (0, 1)), n[0] > 0)
            mesh.face(tip, uv, n[0] > 0)


def _draw(models, name, sheet, key, flags=0):
    for sub in models.get(name, {}).get('subs', ()):
        if (sub['mesh_hash'] == key and sub['tex_key'] == ('model', sheet)
                and sub['flags'] == flags):
            return sub
    raise ValueError(f'Unexpected Lower Jeuno sign {name} on {sheet}')


def _lectern(mesh, models, textures):
    """Keep the colored writing on its original tilted face."""
    _sheet(textures, 'ura_02')
    sub = _draw(models, 'bord02', 'ura_02', 0x134593c006d87cb6)
    _bevel(mesh, sub, (5, 4, 239, 67, 68, 232, 2, 0, 1, 3),
           [(-.021, 0., .6), (-.017, .014, 1.4), (-.012, .018, 1.2),
            (-.005, .018, .74), (0., .006, .52), (0., 0., 1.)])


def _hood(mesh, pins, models, name, slot):
    wood, mark, left = _HOODS[name]
    _draw(models, name, 'kanban', wood)
    sub = _draw(models, name, 'mark_01', mark, 32768)
    _faces(mesh, sub, left, slot)
    for outline in ((1, 3, 2, 0), (7, 6, 4, 5)):
        _bevel(mesh, sub, outline,
               [(0., .026, .65), (.004, .037, 1.5), (.014, .046, 1.2),
                (.023, .046, .76), (.033, .033, .6), (.048, .033, 1.25),
                (.054, .039, .9), (.06, 0., 1.)])
    _pins(pins, sub)
    return left


def shopfront(number, objects, models, textures):
    """Fit the original shop marks and lectern rims in Lower Jeuno."""
    if number != 245:
        raise ValueError(f'Unexpected shopfront zone {number}')
    paint = bastok_arch.Mesh()
    studs = bastok_arch.Mesh()
    atlas = Image.new('RGB', (3 * _SIZE, _SIZE))
    board = _sheet(textures, 'kanban')
    grain = board.crop((8, 96, 13, 120)).convert('RGB')
    grain = grain.transpose(Image.Transpose.ROTATE_90)
    grain = _image(1.5 * np.array(grain, float))
    atlas.paste(grain.resize((_SIZE, _SIZE)), (2 * _SIZE, 0))
    for slot, name in enumerate((*_HOODS, 'bord02')):
        items = [item for item in objects if item['name'] == name]
        if not items:
            continue
        face = bastok_arch.Mesh()
        pins = bastok_arch.Mesh()
        if name == 'bord02':
            _lectern(face, models, textures)
        else:
            left = _hood(face, pins, models, name, slot)
            image = _emblem(board, _sheet(textures, 'mark_01'), left)
            atlas.paste(image, (slot * _SIZE, 0))
        for item in items:
            san_arch.place(paint, face, item)
            if pins.tris:
                san_arch.place(studs, pins, item)
    if not paint.tris:
        raise ValueError('No Lower Jeuno shopfront signs')
    parts = [paint.primitive('shop_paint', atlas, divisor=1)]
    if studs.tris:
        metal = studs.primitive('shop_pewter', board.crop((10, 92, 12, 94)), 1)
        metal.update(metallic=.42, roughness=.52)
        parts.append(metal)
    return parts
