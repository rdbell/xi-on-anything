"""Bake the two Sarutabaruta fields with --game GAME --out NEW.

Mount the pack above the world materials to keep their color and alpha.
"""

import argparse
import json
import math
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import cobbles  # pylint: disable=wrong-import-position
from pbr import jugner_detail  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
# pylint: disable=wrong-import-position
from pbr import sarutabaruta_east as east
from pbr import sarutabaruta_west as west
from pbr import starter_fields_mats as fields
# pylint: enable=wrong-import-position

# Zone 70 shares sheets and zone 95 shares meshes. Only these exact pairs
# belong to the two fields. Leave the blended terrain pass alone.
_SHEETS = {
    'sar_kk2': ('173454a1118629d0', (
        '083392c36e3ad14e', '1ab864c850e08246', '239884a18fa9e39d',
        '2d1dfb1fce80fcdf', '44126ed5edd88965', '72f312c868285344',
        '74de797ab40876dd', '7c8e0cc7500f5210', '7f37a5ecae427eda',
        '909500c0e6112abf', 'a6815c5a0407c463', 'a99b04dc1a802bac',
        'b8201941c1e40e1f', 'bb6d3a6e5358bd1b', 'bbc9fd4991b793fd',
        'd3c085c6283d23aa', 'd5eff653407af037')),
    'sar_kk1': ('487cf98166759485', (
        '109fcb4150198b25', '9a7631e4bcb3238f', 'a03d1964c8be0dac',
        'e034466d63432f69')),
    'sar_w1': ('e09edea80f079d9d', (
        '28c05c44e1dd242d', '2d7caeaab1da9a99', '3278551bd0f1d808',
        '5541b78977f6d71e', '5e8366758d1720b7', '76ab2dea673e4182',
        '8a51b660ee634c54', '9a3aebc20d0eb00a', 'ac5eff7304c2f2c5',
        'aca9705771976d56', 'ba6d0426d2bc5108', 'd9fb87da56636f59',
        'f3e822bb4bfe58bb', 'f822ad764e0484a4', 'f927438d7fcda9fe',
        'fd5483c1b45b9444')),
    'sar_ro1': ('83c5c6edb8efc14d', (
        '7f764511838d8731', '8d268207542d6efe')),
    'sar_kaw2': ('aeff79b96f8efa66', (
        '1d0fd4e1acb6b77e', '9961eb94fcb37dc7')),
    'sal_w04c': ('a7a1326aaf3f8bf8', (
        '69291fb5c1a7d126', 'b960dcd0f447dc86')),
    'sal_w01c': ('4ed8620341296de9', (
        '5d922c38b258123b', '9d25ac84f975c391')),
    'sal_w02c': ('e3dbdec7a31e5294', (
        '56cf5cdbfeb35a6e', 'ed24c6de0977c9ed')),
}
_MATTE = """normal_scale=1
roughness_scale=1
metallic_scale=0
spec_boost=0.12
pom_scale=0
wet_zone=0
keep_alpha=1
"""
_PACK = dict(name='Sarutabaruta fields', version=1, priority=238,
             materials_dir='materials')


def _collar(bark, ground, tree, collision):
    """Require the trunk wall at the foot of the visible tree."""
    large = tree['name'] == '_sal_w01_m'
    scale = abs(tree['scale'][0])
    center = np.array(tree['pos'][::2])
    radius = (4.4 if large else .32) * scale
    local = collision - tree['pos']
    distance = np.linalg.norm(local[:, :, ::2], axis=2)
    y = local[:, :, 1] / scale
    walls = ((distance.max(axis=1) < 1.5 * radius) &
             (distance.min(axis=1) > .5 * radius) &
             (y.min(axis=1) < -1.) & (y.max(axis=1) > -.8))
    if np.count_nonzero(walls) < 3:
        return
    rng = np.random.default_rng(tree['index'])
    count = 10 if large else 6
    for i in range(count):
        angle = (i + rng.uniform(-.15, .15)) * math.tau / count
        reach = np.array([.63, .82, .94, 1.02, 1.09]) * radius
        if not large:
            reach += scale * np.linspace(0, .21, 5)
        spine = center + reach[:, None] * [math.cos(angle), math.sin(angle)]
        size = (.95 if large else .33) * scale * rng.uniform(.8, 1.1)
        widths = size * np.array([.31, .46, .41, .27, .04])
        rises = size * np.array([2., 1.16, .62, .24, -.08])
        # The woodland strips follow the soil at both buried edges.
        # pylint: disable-next=protected-access
        jugner_detail._wood(bark, ground, spine, widths, rises, rng)


def plants(region, source):
    """Add only rooted vegetation. The zone supplies all solid objects."""
    prims, anchors = region.build(source)
    _, models, textures, triangles = source
    collision = np.asarray(triangles).reshape(-1, 3, 3)
    bark = jugner_detail.Mesh()
    for ground, tree in anchors:
        name = tree['name']
        large = name == '_sal_w01_m'
        profile = 0x9d25ac84f975c391 if large else 0xed24c6de0977c9ed
        if not any(sub['mesh_hash'] == profile
                   for sub in models[name]['subs']):
            raise ValueError(f'Unknown tree profile for {name}')
        _collar(bark, ground, tree, collision)
    if bark.tris:
        key, w, h, raw = textures['model', 'sal_w01c']
        if key != int(_SHEETS['sal_w01c'][0], 16):
            raise ValueError('Unexpected bark')
        trunk = Image.frombytes('RGBA', (w, h), raw).crop((133, 1, 254, 254))
        # Convert the woodland strips to XI winding and local bark UVs.
        roots = bastok_arch.Mesh()
        roots.tris = [tri[::-1] for tri in bark.tris]
        roots.verts = [(p, n, c, (.5 + (u - .625) * 4, v))
                       for p, n, c, (u, v) in bark.verts]
        prims.append(roots.primitive('roots', trunk, 1))
    return prims


def maps(name, image):
    """Use the grain and dark seams in the original art to guide relief."""
    key = _SHEETS[name][0]
    rng = np.random.default_rng(int(key, 16))
    scale = 2 if name.startswith('sal_') else 4
    size = tuple(v * scale for v in image.size)
    w, h = size
    light = np.asarray(image.convert('L'), np.float32)
    # Use the same wrap and green channel as the other starter fields.
    # pylint: disable=protected-access
    fine = light - cobbles.blur(light, 1.25)
    band = cobbles.blur(light, 1.25) - cobbles.blur(light, 6)
    relief = np.tanh(fine / 24) + .65 * np.tanh(band / 18)
    relief = fields._resize(relief.astype(np.float32), size)
    grit = rng.standard_normal((h, w), dtype=np.float32)
    pores = fields._resize(rng.standard_normal((h // 3, w // 3),
                                                dtype=np.float32), size)
    gaps = np.clip(-relief - .22 * pores - .25, 0, 1)
    height = .52 * relief + .084 * grit + .18 * pores - .21 * gaps
    if name == 'sar_w1':
        # Thin horizontal seams break up along the weathered ledges.
        beds = rng.standard_normal((h // 3, w // 28), dtype=np.float32)
        strata = fields._resize(beds, size)
        fissures = np.clip(-strata - .55 * relief - .77, 0, 1)
        height = .48 * height + .11 * strata - .21 * fissures
        gaps = np.maximum(gaps, fissures)
    if name.startswith('sal_'):
        # The right half is bark. Keep the cutout leaves smooth.
        mask = np.clip((np.arange(w) / w - .52) * 40, 0, 1)
        height *= .55 * mask
        gaps *= mask
    rough = np.clip(.946 - .032 * relief + .03 * gaps, .9, 1.)
    ao = np.clip(.98 + .085 * relief - .26 * gaps, .55, 1.)
    orm = np.dstack((ao, rough, np.zeros_like(ao)))
    return dict(normal=fields._normal(height),
                orm=Image.fromarray(np.uint8(orm * 255 + .5)))
    # pylint: enable=protected-access


def _collect(source, images, bindings):
    _, models, textures, _ = source
    for model in models.values():
        for sub in model['subs']:
            label = sub['tex_key']
            if not label or label[1] not in _SHEETS:
                continue
            name = label[1]
            key, meshes = _SHEETS[name]
            mesh = f"{sub['mesh_hash']:016x}"
            if mesh not in meshes:
                continue
            actual, w, h, raw = textures[label]
            if actual != int(key, 16):
                raise ValueError(f'Unexpected sheet for {name}')
            if name not in images:
                images[name] = Image.frombytes('RGBA', (w, h), raw)
            bindings.add((name, mesh))


def _materials(folder, images, bindings, cooker):
    folder.mkdir()
    for name, (key, meshes) in _SHEETS.items():
        if not all((name, mesh) in bindings for mesh in meshes):
            raise ValueError(f'Missing mesh for {name}')
        foliage = name.startswith('sal_')
        settings = 'foliage=1\n' if foliage else 'fixed_albedo=1\n'
        names = [f'{key}-{mesh}' for mesh in meshes]
        # pylint: disable-next=protected-access
        fields._write(folder, cooker, names, _MATTE + settings,
                      maps(name, images[name]), 0 if foliage else 1)


def build(game, out, cooker):
    """Publish both fields together in a new folder outside the game."""
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new output folder outside the game')
    out.parent.mkdir(parents=True, exist_ok=True)
    images, bindings = {}, set()
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        for region in (west, east):
            path = zone.resolve_zone_dat(str(game), region.ZONE)
            if not path:
                raise ValueError(f'Cannot resolve zone {region.ZONE}')
            source = zone.load_zone_dat(path)
            _collect(source, images, bindings)
            prims = plants(region, source)
            if not prims or any(not p['tris'] for p in prims):
                raise ValueError('Incomplete savanna')
            folder = pack / 'zones' / str(region.ZONE)
            folder.mkdir(parents=True)
            zone.write_zone_glb(folder / 'savanna.glb', prims, 'ffxi')
            cfg = dict(meshes=[dict(file='savanna.glb', space='ffxi')])
            (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
            for prim in prims:
                print(region.ZONE, prim['mat_name'], len(prim['tris']))
        _materials(pack / 'materials', images, bindings, cooker)
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    build(args.game, args.out, cooker)


if __name__ == '__main__':
    main()
