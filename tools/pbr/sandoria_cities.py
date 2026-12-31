"""Bake Northern San d'Oria, the port and the château into one local pack.

Run with --game GAME --out NEW and the HD packs in FFXI_PBR_PACKS.
Prepend NEW to that list. All material crops stay inside the zone meshes.
"""

import argparse
import collections
import json
import os
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# pylint: disable=wrong-import-position
from pbr import bastok_arch
from pbr import pbr_zone_export as zone
from pbr import san_arch
from pbr import sandoria_fittings as fit
from pbr import sandoria_gardens as gardens
from pbr import sandoria_port as port
# pylint: enable=wrong-import-position

# Each recipe uses a surveyed mesh and either all its placements or the
# listed ones. The port booth spans both halves of the high detail model.
_RECIPES = {
    231: {
        'san02_chip01': (0x703e24648190f2e3, gardens.lawn, (42, 44)),
        'san02_chip02': (0xc9e4c2b5fcf4f0ba, gardens.lawn, (41, 43)),
        'san02_chip07': (0x493b50394de525ee, gardens.lawn, (33,)),
        'san02_chip08': (0x2cf86c115125328b, gardens.lawn, (32,)),
        'uwa_kadan': (0x51957f327ab46dab, gardens.planter,
                      (616, 666, 668, 1197)),
        'uwa_lamp': (0xc84386558b3a5a48, fit.street_lamp,
                     (314, 395, 662, 1224, 1225, 1226, 1227, 1228, 1230)),
        'uwa_light2': (0x6ef44b4ab6ded681, fit.wall_lamp,
                       (1419, 1420, 1570, 1571, 1575)),
        'uwa_hasira03_m': (0x5301e1cb7e891fdd, gardens.ivy,
                           (434, 1247, 1248, 1273, 1276)),
        'uwa_stair05': (0x89f0f82bb8ce10a7, fit.stairs, None),
        'uwa_gatehouse1': (0x02b3173b97fdeb4e, fit.gate, None),
        'uwa_kigumi': (0xb416b62c9c66a61f, fit.stall, None),
        'uwa_door02': (0x84cb5d03614f1b65, fit.door, None),
        '_hata_l01': (0x07e318157f3cd4d2, fit.banner, None),
        '_hata_s01': (0x6845e35514c9010e, fit.banner, None),
        '_hata_s02': (0xcd1705d70da66888, fit.banner, None),
        '_hata_s03': (0x8307368e981f655a, fit.banner, None),
        '_hata_s04': (0xa3e48f65fc071d49, fit.banner, None),
    },
    232: {
        'box01': (0x43bee76d821e038f, port.crate, None),
        'box02': (0xd0da04b344f44dab, port.crate, None),
        'box03': (0x68c3cfeaff0a2c05, port.crate, None),
        'talu01': (0x90393db65e10acd5, port.cask, None),
        'saku03': (0x98e44757fceed01f, port.fence, None),
        'saku04_m': (0x8398663b11a5011b, port.fence, None),
        'side_l11': (0x2adadc0c0b13d35d, port.quay, None),
        'house_p1_m': (0x39aa59dc59244324, port.booth, (506,)),
        'lamp01': (0x31c5f4acefb282a7, port.lantern,
                   (158, 159, 266, 267, 270, 271)),
        'lamp02': (0xbd5f62ba25abb6f1, port.lantern,
                   (254, 255, 268, 269, 272, 273, 274, 275, 276, 277, 338, 339,
                    340, 341, 342, 343, 344, 472, 473, 474, 475, 504)),
    },
    233: {
        'uwa_gurden03': (0x9fa02b162b104946, gardens.walk, (920,)),
        'gurden': (0x5ad419e623adbd32, gardens.terraces, (160, 207)),
        'uwa_hasira22_2': (0xe1a30d0f0238c711, gardens.ivy,
                           (740, 745, 746, 747, 752, 753, 764)),
        'objct_01': (0x72bbaafceb5a64c4, fit.lantern,
                     (256, 267, 277, 286, 294, 331)),
        'uwa_stair02': (0x8215874287c86909, fit.stairs, None),
        'uwa_stair15': (0x4a41073c05f05d6d, fit.stairs, None),
        'flagpole_01': (0x2357469ccfca5e0b, fit.banner, None),
        'flagpole_02': (0x2bc001fb2fcc492c, fit.banner, None),
        'flagpole_02_2': (0x65e77bccd3b96296, fit.banner, None),
        'lamp_01': (0x1a4fb00b268cdcfd, fit.sconce,
                    (249, 250, 251, 252, 257, 258, 263, 264, 270, 271, 272,
                     273, 281, 282, 285, 287, 288, 333)),
        'rail_01': (0x34d94bc0268445fa, fit.finial, None),
        'rail_01_2': (0xe9ed587ec5800215, fit.finial, None),
        'uwa_hasira26_2': (0x1832d4bb9a94be25, fit.plinth, None),
        'halberd': (0x949ba6881a78a479, fit.weapon, None),
        'spear': (0x8d6a6bd98d826736, fit.weapon, None),
        'sword': (0x01fd6abbfa120b24, fit.weapon, None),
    },
}

_RAMPS = {
    'iron': ((52, 47, 44), (133, 125, 115)),
    'brass': ((106, 63, 22), (216, 170, 90)),
    'leaves': ((34, 56, 23), (138, 173, 77)),
    'crimson': ((118, 14, 26), (242, 65, 78)),
    'gold': ((174, 76, 15), (255, 211, 88)),
    'lavender': ((88, 44, 138), (212, 164, 251)),
    'rose': ((152, 38, 73), (255, 151, 174)),
}
_CROPS = {
    231: ('56925e75923c670f', (0, .65, 1, .716)),
    232: ('965fa34975c9f8d6', (.01, .16, .98, .33)),
    233: ('c11ddbb366046049', (.52, .14, .98, .236)),
    'canvas': ('179e48dfd9d3ce49', (.625, .59, .865, .85)),
    'marble': ('4077d075d455bb47', (.02, .01, .45, .08)),
    'wood': ('300150cd36a4c3b1', (.02, .53, .96, .96)),
}


def _material(number, label, packs):
    if label in _RAMPS:
        strip = np.linspace(*_RAMPS[label], 32, dtype=np.uint8)
        return Image.fromarray(np.repeat(strip[:, None], 8, axis=1))
    key, box = _CROPS[number if label == 'stone' else label]
    for pack in packs:
        path = pack / 'materials' / f'{key}_albedo.dds'
        if path.is_file():
            with Image.open(path) as sheet:
                crop = sheet.crop(tuple(round(f * n)
                                        for f, n in zip(box, sheet.size * 2)))
                if label == 'canvas':
                    return crop.transpose(Image.Transpose.ROTATE_90)
                if number == 232 and label == 'stone':
                    return crop.point(lambda v: v * 1.36)
                if label == 'wood':
                    return crop.point(lambda v: v * 1.63)
                return crop
    raise ValueError(f'Missing HD sheet {key}')


def geometry(number, objects, models):
    """Check source identities before applying the local dimensions."""
    meshes = collections.defaultdict(bastok_arch.Mesh)
    for name, (key, recipe, indices) in _RECIPES[number].items():
        if not any(s['mesh_hash'] == key
                   for s in models.get(name, {}).get('subs', ())):
            raise ValueError(f'Unexpected mesh for {name}')
        items = [i for i in objects if i['name'] == name and
                 (indices is None or i['index'] in indices)]
        if not items or (indices and len(items) != len(indices)):
            raise ValueError(f'Unexpected placements for {name}')
        for item in items:
            local = collections.defaultdict(bastok_arch.Mesh)
            recipe(local, item)
            for label, part in local.items():
                san_arch.place(meshes[label], part, item)
    return meshes


def _district(game, pack, packs, number):
    source = zone.resolve_zone_dat(str(game), number)
    if not source:
        raise ValueError(f'Cannot resolve zone {number}')
    objects, models, _, _ = zone.load_zone_dat(source)
    parts = []
    for label, mesh in geometry(number, objects, models).items():
        image = _material(number, label, packs)
        part = mesh.primitive(label, image)
        if label in ('brass', 'iron'):
            part.update(metallic=.59, roughness=.62)
        elif label in _RAMPS or label == 'canvas':
            part['double_sided'] = True
        parts.append(part)
    count = sum(len(part['tris']) for part in parts)
    print(number, count, 'triangles')
    folder = pack / 'zones' / str(number)
    folder.mkdir(parents=True)
    zone.write_zone_glb(folder / 'detail.glb', parts, 'ffxi')
    config = dict(meshes=[dict(file='detail.glb', space='ffxi')])
    (folder / 'zone.json').write_text(json.dumps(config) + '\n', 'utf-8')


def build(game, out, packs):
    """Publish the three manifests together in a new directory."""
    if (out.exists() or out.is_symlink() or
            any(out.resolve().is_relative_to(p.resolve())
                for p in [game, *packs])):
        raise ValueError('Choose a new output outside the game and input packs')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        for number in _RECIPES:
            _district(game, pack, packs, number)
        info = dict(name="San d'Oria cities", version=1, priority=226)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    packs = [pathlib.Path(p) for p in
             os.getenv('FFXI_PBR_PACKS', '').split(os.pathsep) if p]
    try:
        build(args.game, args.out, packs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
