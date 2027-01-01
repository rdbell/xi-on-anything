"""Bake reviewed static meshes for Metal from a local zone DAT.

Run with --game GAME --zone 235 --out DIR and the HD packs in
FFXI_PBR_PACKS. Use --recipe to isolate an experiment. Set
FFXI_PBR_GEOMETRY=DIR alongside the same packs to try it in Studio
or the client. Omit --out to inspect the source without baking.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry_arcade  # pylint: disable=wrong-import-position
from pbr import geometry_arch  # pylint: disable=wrong-import-position
from pbr import geometry_bevel  # pylint: disable=wrong-import-position
from pbr import geometry_arches  # pylint: disable=wrong-import-position
from pbr import geometry_columns  # pylint: disable=wrong-import-position
from pbr import geometry_jeuno_arch  # pylint: disable=wrong-import-position
from pbr import geometry_jeuno_steps  # pylint: disable=wrong-import-position
from pbr import geometry_rails  # pylint: disable=wrong-import-position
from pbr import geometry_roofs  # pylint: disable=wrong-import-position
from pbr import geometry_relief  # pylint: disable=wrong-import-position
from pbr import geometry_sandoria  # pylint: disable=wrong-import-position
from pbr import geometry_trees  # pylint: disable=wrong-import-position
from pbr import geometry_windurst  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

JEUNO = {'jeuno-arch': geometry_jeuno_arch, 'jeuno-steps': geometry_jeuno_steps}
_GROUPS = {
    230: (*geometry_sandoria.GROUPS, *geometry_arcade.GROUPS),
    235: (*geometry_arches.GROUPS, geometry_columns.PAIRS[:2],
          geometry_columns.PAIRS[2:4], geometry_rails.PAIRS[:2]),
    238: geometry_windurst.WATERS_GROUPS,
    239: geometry_windurst.GROUPS,
}
_PADDING = {230: geometry_sandoria.PADDING, 235: geometry_columns.PADDING,
            238: geometry_windurst.PADDING, 239: geometry_windurst.PADDING}
_GENERATORS = {
    'trees': geometry_trees.generate,
    'sandoria': geometry_sandoria.generate,
    **{name: recipe.generate for name, recipe in JEUNO.items()},
    'windurst': geometry_windurst.generate,
    'arches': geometry_arches.arches,
    'columns': geometry_columns.columns,
    'rails': geometry_rails.rails,
    'roofs': geometry_roofs.roofs,
}
_RECIPES = ('bevel', 'architecture', 'relief', *_GENERATORS)

# The same sheet can appear on unrelated props and distant models.
_REVIEWED = {
    230: dict.fromkeys(geometry_sandoria.PAIRS, 'sandoria'),
    238: dict.fromkeys(geometry_windurst.WATERS_PAIRS, 'windurst'),
    239: dict.fromkeys(geometry_windurst.PAIRS, 'windurst'),
    235: {
        **dict.fromkeys(geometry_arches.PAIRS, 'arches'),
        **dict.fromkeys(geometry_columns.PAIRS, 'columns'),
        **dict.fromkeys(geometry_roofs.PAIRS, 'roofs'),
        **dict.fromkeys(geometry_rails.PAIRS, 'rails'),
        (0xc28daed1740a112a, 0xbed05762455b12cc): 'bevel',
        (0x1ffa47c1cee72e70, 0xbed05762455b12cc): 'bevel',
        (0x7786d6bf81be0706, 0x8e29d869093cf0f9): 'bevel',
        (0x3753288e05b05276, 0x02d13744ae384863): 'architecture',
        (0xbd449d8085ba9c9c, 0x62c982ec77f8353d): 'architecture',
        (0x1fb8cb8e8923203d, 0x09ca6508d7149ec2): 'relief',
        (0xd22aad3363f08bd7, 0x047c940b4b39b61a): 'relief',
    }
}
for _zone, _pairs in geometry_trees.PAIRS.items():
    _REVIEWED[_zone].update(dict.fromkeys(_pairs, 'trees'))
for _name, _recipe in JEUNO.items():
    for _zone, _pairs in _recipe.PAIRS.items():
        _REVIEWED.setdefault(_zone, {}).update(dict.fromkeys(_pairs, _name))
        _GROUPS[_zone] = (*_GROUPS.get(_zone, ()), _pairs)
_VERTEX = np.dtype([('vectors', '<6f4'), ('color', '<u4'), ('uv', '<2f4')])


def _area(rows):
    a, b, c = np.moveaxis(rows[..., :3], 1, 0)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) * .5


def triangles(sub):
    """Expand a decoded static strip, dropping zero-area connectors."""
    vertices = np.array([(*p, *n, col, *uv) for p, n, col, uv in sub['verts']],
                        dtype=np.float64)
    rows = vertices[np.asarray(sub['tris'], dtype=int).reshape(-1, 3)]
    if not np.isfinite(rows).all():
        raise ValueError('Nonfinite source vertex')
    return rows[_area(rows) > 1e-8]


def classify(number, key, rows):
    """Only reviewed pairs can bake. Flag other simple profiles."""
    recipe = _REVIEWED.get(number, {}).get(key)
    if recipe:
        return recipe
    if len(rows) == 12 and geometry_bevel.bevel(rows) is not None:
        return 'unreviewed box'
    if geometry_roofs.profile(rows) is not None:
        return 'unreviewed dome'
    if geometry_columns.rim_sides(rows):
        return 'unreviewed rim'
    return 'other'


def _generate(recipe, key, rows, packs):
    mesh, texture = key
    if recipe in _GENERATORS:
        return _GENERATORS[recipe](rows, mesh)
    if recipe == 'bevel':
        return geometry_bevel.bevel(rows)
    if recipe == 'architecture':
        return geometry_arch.architecture(rows, mesh)
    for pack in packs:
        path = pack / 'materials' / f'{texture:016x}_normal.dds'
        if path.is_file():
            return geometry_relief.relief(
                rows, geometry_relief.height_from_normal(path))
    raise ValueError(f'Missing normal map for {texture:016x}')


def encode(source, faces, padding=.021):
    """Check the actual float32 triangles before writing FVF 0x152."""
    if (faces is None or not 0 < len(faces) <= 65536 or
            faces.shape[1:] != (3, 9) or not np.isfinite(faces).all()):
        raise ValueError('Invalid triangle list')
    color = faces[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        raise ValueError('Invalid vertex color')
    norm = np.linalg.norm(faces[..., 3:6], axis=2)
    if norm.min() < .1 or norm.max() > 2:
        raise ValueError('Invalid normal')
    original = source.reshape(-1, 9)[:, [0, 1, 2, 7, 8]]
    result = faces.reshape(-1, 9)[:, [0, 1, 2, 7, 8]]
    epsilon = np.array([padding, .021, padding, 1e-5, 1e-5])
    if (np.any(result.min(0) < original.min(0) - epsilon) or
            np.any(result.max(0) > original.max(0) + epsilon) or
            np.any(abs(result) > [10000, 10000, 10000, 8192, 8192])):
        raise ValueError('Outside position or UV bounds')
    data = np.empty(faces.shape[:2], dtype=_VERTEX)
    data['vectors'] = faces[..., :6]
    data['color'] = color
    data['uv'] = faces[..., 7:]
    areas = _area(data['vectors'].astype(float))
    if areas.min() < 1e-10 or not .9 < areas.sum() / _area(source).sum() < 1.1:
        raise ValueError('Degenerate faces or unexpected surface area')
    return data.tobytes()


def _check_groups(number, entries):
    """A vault, post or rail can span multiple materials or models."""
    for group in _GROUPS.get(number, ()):
        missing = set(group).difference(entries)
        if missing and len(missing) < len(group):
            mesh, texture = min(missing)
            raise ValueError(f'Incomplete assembly, missing {mesh:016x} '
                             f'with texture {texture:016x}')


def write_pack(directory, number, entries):
    """Publish a complete zone file after all selected meshes passed."""
    if not 0 < len(entries) <= 256:
        raise ValueError('Expected 1 to 256 replacements')
    if sum(map(len, entries.values())) > 500000 * 108:
        raise ValueError('Zone triangle budget exceeded')
    _check_groups(number, entries)
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as fp:
        path = Path(fp.name)
        try:
            fp.write(struct.pack('<8sII', b'XIGEO001', number, len(entries)))
            for (mesh, texture), blob in sorted(entries.items()):
                fp.write(struct.pack('<QQI', mesh, texture, len(blob) // 108))
                fp.write(blob)
            fp.close()
            path.replace(directory / f'{number}.xigeo')
        finally:
            path.unlink(missing_ok=True)


def inspect(number, models, textures, recipes, packs):
    """Count source submeshes and bake each selected pair once."""
    counts = Counter()
    entries = {}
    report = []
    padding = _PADDING.get(number, {})
    for name, model in models.items():
        for sub in model['subs']:
            texture = textures.get(sub['tex_key'])
            if not sub['mesh_hash'] or sub['flags'] or not texture:
                counts['excluded'] += 1
                continue
            key = sub['mesh_hash'], texture[0]
            rows = triangles(sub)
            kind = classify(number, key, rows)
            counts[kind] += 1
            if kind == 'other' or key in entries:
                continue
            info = dict(name=name, mesh=f'{key[0]:016x}',
                        texture=f'{key[1]:016x}', recipe=kind, source=len(rows))
            report.append(info)
            if kind in recipes:
                faces = _generate(kind, key, rows, packs)
                pad = padding.get(key[0], .021)
                entries[key] = encode(rows, faces, pad)
                info['output'] = len(faces)
    return dict(zone=number, counts=counts, meshes=report), entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--zone', type=int, default=235)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--recipe', action='append',
                        choices=_RECIPES)
    args = parser.parse_args()
    dat = zone.resolve_zone_dat(args.game, args.zone)
    if not dat:
        parser.error(f'Cannot resolve zone {args.zone}')
    _, models, textures, _ = zone.load_zone_dat(dat)
    packs = [Path(p) for p in os.getenv('FFXI_PBR_PACKS', '').split(os.pathsep)
             if p]
    recipes = args.recipe or _RECIPES
    report, entries = inspect(args.zone, models, textures,
                              recipes if args.out else (), packs)
    if args.out:
        write_pack(args.out, args.zone, entries)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
