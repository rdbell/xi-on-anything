"""Builds a temporary pack for the offscreen Metal readback tests."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from tools.pbr import pbr_model_export as models


def mip_texture(solid=None):
    """RGBA8 DDS with blue, red and green mips or one solid color."""
    header = struct.pack('<4s7I44x', b'DDS ', 124, 0x2100f, 256, 256,
                         1024, 0, 3)
    header += struct.pack('<8I', 32, 0x41, 0, 32, 0xff, 0xff00, 0xff0000,
                          0xff000000)
    header += struct.pack('<I16x', 0x401008)
    colors = [(0, 0, 255), (255, 0, 0), (0, 255, 0)]
    return header + b''.join(bytes((solid or rgb) + (255,)) * size**2
                             for rgb, size in zip(colors, (256, 128, 64)))


def write_pack(root):
    """Creates a red material, green prop, blue zone and green skinned mesh."""
    mats = root / 'materials'
    mats.mkdir()
    mip = models.hash_tex(1, 1, 21, struct.pack('<I', 0xff0067ff))
    (mats / f'{mip:016x}_albedo.dds').write_bytes(mip_texture())
    tile = models.hash_tex(2, 2, 21, struct.pack('<I', 0xff0000ff) * 4)
    red = models.encode_png_rgba(1, 1, bytes([255, 0, 0, 255]))
    normal = models.encode_png_rgba(1, 1, bytes([204, 204, 195, 255]))
    (mats / f'{tile:016x}_albedo.png').write_bytes(red)
    (mats / f'{tile:016x}_normal.png').write_bytes(normal)
    (mats / f'{tile:016x}.mat').write_text('fixed_albedo=1\n', encoding='ascii')
    plain = models.hash_tex(1, 1, 21, struct.pack('<I', 0xff0000ff))
    (mats / f'{plain:016x}_albedo.png').write_bytes(red)
    leaf = models.hash_tex(1, 1, 21, struct.pack('<I', 0x200000ff))
    (mats / f'{leaf:016x}_albedo.png').write_bytes(red)
    (mats / f'{leaf:016x}.mat').write_text('foliage=1\nkeep_alpha=1\n',
                                           encoding='ascii')
    pixels = struct.pack('<II', 0x77000001, 0x77000002)
    sheet = models.hash_tex(2, 1, 21, pixels)
    colors = bytes([48, 120, 32, 128, 152, 120, 64, 128])
    (mats / f'{sheet:016x}_albedo.png').write_bytes(
        models.encode_png_rgba(2, 1, colors))
    (mats / f'{sheet:016x}.mat').write_text('foliage=1\nkeep_alpha=1\n',
                                            encoding='ascii')
    bark = models.hash_tex(8, 8, 21, struct.pack('<I', 0x77565656) * 64)
    (mats / f'{bark:016x}.mat').write_text('bark=rough .5 0 1 1\n',
                                           encoding='ascii')
    frond = models.hash_tex(1, 1, 21, struct.pack('<I', 0x7754923a))
    (mats / f'{frond:016x}.mat').write_text(
        'foliage=1\ncanopy=frond 0 0 1 1\n', encoding='ascii')
    cutout = struct.pack('<4I', 0xff307222, 0xff307223, 0, 0)
    moss = models.hash_tex(2, 2, 21, cutout)
    (mats / f'{moss:016x}.mat').write_text(
        'foliage=1\ncanopy=moss 0 0 .5 1\n', encoding='ascii')
    reed = models.hash_tex(1, 1, 21, struct.pack('<I', 0xff0000cd))
    (mats / f'{reed:016x}_albedo.png').write_bytes(red)
    (mats / f'{reed:016x}.mat').write_text(
        'foliage=1\nkeep_alpha=1\nreeds=1\n', encoding='ascii')
    for flag in (0, 1):
        pixels = [((119 if x <= y else 0) << 24) | (1 + flag)
                  for y in range(4) for x in range(4)]
        key = models.hash_tex(4, 4, 21, struct.pack('<16I', *pixels))
        (mats / f'{key:016x}_albedo.png').write_bytes(red)
        (mats / f'{key:016x}.mat').write_text(
            f'foliage={flag}\nkeep_alpha=1\n', encoding='ascii')

    verts = [((x, y, 0.5), (0, 0, -1), (0, 0))
             for x, y in [(-1, -1), (1, -1), (0, 1)]]
    prop = dict(verts=verts, tris=[(0, 1, 2)], double_sided=True,
                base_color=[0, 1, 0, 1])
    folder = root / 'models'
    models.write_prop_glb(folder / 'prop.glb', [prop])
    skin = [v + ((1, 0, 0, 0), (1, 0, 0, 0)) for v in verts]
    models.write_skinned_glb(folder / 'char.glb', [dict(prop, verts=skin)],
                             [models.mat4_id()] * 2)
    entries = [
        dict(kind='prop', file='prop.glb', mesh_hash='0000000000000001',
             fit_bounds=True),
        dict(kind='char', file='char.glb', mesh_hash='0000000000000002'),
    ]
    (folder / 'models.json').write_text(json.dumps({'models': entries}),
                                        encoding='utf-8')
    zone = root / 'zones' / '3'
    models.write_prop_glb(zone / 'zone.glb',
                          [dict(prop, base_color=[0, 0, 1, 1])])
    (zone / 'zone.json').write_text('{"hide_all":true}', encoding='utf-8')
    incomplete = root / 'zones' / '4'
    incomplete.mkdir()
    config = dict(hide_all=True, meshes=[dict(file='missing.glb')])
    (incomplete / 'zone.json').write_text(json.dumps(config), encoding='utf-8')

    for number in (11, 12, 14, 15, 16):
        local = root / 'zones' / str(number)
        local.mkdir()
        slot = 'tree_cutout' if number < 14 else 'solid_albedo'
        key = f'{plain if number == 16 else tile:016x}'
        (local / 'zone.json').write_text(json.dumps({slot: key}),
                                         encoding='ascii')
        if number not in (12, 15):
            (local / f'{key}.dds').write_bytes(mip_texture((0, 255, 0)))

    for number in ('5', '6'):
        pool = root / 'zones' / number
        pool.mkdir()
        (pool / 'zone.json').write_text('{"marsh_y":0.45}', encoding='ascii')
        if number == '5':
            row = bytes([0, 0, 0, 255] * 4 + [255] * 16)
            (pool / 'marsh.png').write_bytes(
                models.encode_png_rgba(8, 8, row * 8))

    for number, key in [('7', 'marsh_y'), ('8', 'terrain_y')]:
        bank = root / 'zones' / number
        bank.mkdir()
        config = {key: 1.0, 'marsh_grass': ['0000000000000001']}
        (bank / 'zone.json').write_text(json.dumps(config), encoding='ascii')
        row = bytes(64) + bytes([0, 2, 0, 255] * 16)
        mask = models.encode_png_rgba(32, 32, row * 32)
        (bank / 'marsh.png').write_bytes(mask)

    for number in ('9', '10', '13'):
        lamp = root / 'zones' / number
        models.write_prop_glb(lamp / 'glass.glb',
                              [dict(prop, base_color=[1, 1, 1, 1])])
        glass = dict(file='glass.glb', space='ffxi', emissive=[.3, 0, 0])
        light = dict(pos=[0, 0, -.5], range=4, color=[0, .3, 0])
        if number != '10':
            glass['day_fade'] = light['day_fade'] = 1 if number == '9' else .5
        config = dict(hide_all=True, meshes=[glass], lights=[light])
        (lamp / 'zone.json').write_text(json.dumps(config), encoding='ascii')


def main():
    """Runs gfx_test with matching materials only."""
    with tempfile.TemporaryDirectory() as folder:
        write_pack(Path(folder))
        env = dict(os.environ, FFXI_PBR_PACKS=folder, FFXI_PBR_SYNC='1',
                   FFXI_PBR_GLOBAL='0')
        subprocess.run([sys.argv[1], '--pbr'], env=env, check=True)


if __name__ == '__main__':
    main()
