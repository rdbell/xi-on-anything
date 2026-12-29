"""Check the Bastok wood overlay without game files or restoration weights."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image
from PIL import ImageStat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

if importlib.util.find_spec('numpy'):
    from pbr import joinery
    from pbr import steps
else:
    joinery = steps = None


def _mesh():
    verts = []
    for u, v in ((61, 51), (8, 51), (63, 53), (6, 53),
                 (8, 52), (56, 52), (6, 53), (59, 54)):
        verts.append(((-u, v, -.5 * v), None, None, (u / 128, v / 128)))
    return dict(verts=verts, tris=[(0, 1, 2), (1, 3, 2),
                                   (4, 5, 6), (5, 7, 6)])


def _blocks(path, width, height, fill):
    """Label blocks with distinct bytes to catch row and mip offset errors."""
    data = bytearray(148)
    data[:4] = b'DDS '
    data[84:88] = b'DX10'
    count = max(width, height).bit_length()
    struct.pack_into('<II', data, 12, height, width)
    struct.pack_into('<I', data, 28, count)
    struct.pack_into('<I', data, 128, 98)
    for _ in range(count):
        for _ in range(((width + 3) // 4) * ((height + 3) // 4)):
            data.extend(bytes([fill]) * 16)
            fill += 1
        width, height = max(1, width // 2), max(1, height // 2)
    path.write_bytes(data)
    return data


@unittest.skipUnless(joinery, 'Requires NumPy')
class JoineryTest(unittest.TestCase):
    """Test preservation of other atlas cells and the door bevel mask."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.base = self.root / 'base'
        self.patch = self.root / 'patch'
        self.out = self.root / 'out'
        self.game = self.root / 'game'

    def test_cropped_patch(self):
        expected = _blocks(self.base, 32, 32, 0)
        fresh = _blocks(self.patch, 8, 16, 128)
        # At 8x8 the rectangle cuts through a block. Stop after two levels.
        for src, dst, count in ((0, 18, 2), (2, 26, 2), (4, 34, 2),
                                (6, 42, 2), (8, 69, 1), (9, 73, 1)):
            pos, start = 148 + dst * 16, 148 + src * 16
            expected[pos:pos + count * 16] = fresh[start:start + count * 16]
        actual = joinery.merge(self.base, self.patch, 32, (8, 8, 16, 24),
                               98, True)
        self.assertEqual(actual, expected)

    def test_full_sheet(self):
        expected = _blocks(self.base, 32, 32, 0)
        fresh = _blocks(self.patch, 32, 32, 128)
        for row in range(7):
            start = 148 + row * 8 * 16
            expected[start:start + 64] = fresh[start:start + 64]
        actual = joinery.merge(self.base, self.patch, 32, (0, 0, 16, 28),
                               98, False)
        self.assertEqual(actual, expected)

    def test_reject_invalid_patch(self):
        _blocks(self.base, 32, 32, 0)
        data = _blocks(self.patch, 8, 16, 128)
        for box in ((-4, 0, 4, 16), (0, 0, 0, 16), (1, 0, 9, 16),
                    (0, 0, 8, 36), (0, 0, 8, 12)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                joinery.merge(self.base, self.patch, 32, box, 98, True)
        valid = (0, 0, 8, 16)
        with self.assertRaisesRegex(ValueError, 'format'):
            joinery.merge(self.base, self.patch, 32, valid, 83, True)
        self.patch.write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, 'length'):
            joinery.merge(self.base, self.patch, 32, valid, 98, True)

    def test_source_pair(self):
        # A solid red DXT3 block makes the BC2 decoding independent of the DAT.
        block = struct.pack('<8sHHI', b'\xff' * 8, 0xf800, 0, 0)
        fourcc = int.from_bytes(b'DXT3', 'little')
        texture = joinery.zone.mdl.hash_tex(4, 4, fourcc, block)
        crate = joinery.Atlas(texture, 1, 4, (1, 0, 3, 4))
        header = bytearray(69)
        struct.pack_into('<ii', header, 21, 4, 4)
        header[57:61] = b'3TXD'
        self.game.write_bytes(b'')
        door = joinery.DOOR
        textures = {'box': (texture, 4, 4, b''),
                    'door': (door.texture, door.side, door.side, b'')}
        sub = dict(mesh_hash=2, tex_key='box', flags=0)
        leaf = dict(mesh_hash=door.mesh, tex_key='door', flags=0)
        models = {'shop': dict(subs=[sub, leaf])}
        path = mock.patch.object(joinery.zone, 'resolve_zone_dat',
                                 return_value=self.game)
        archive = mock.patch.object(joinery.zone, 'load_zone_dat',
                                    return_value=([], models, textures, []))
        chunks = mock.patch.object(joinery.zone.mdl, 'walk_dat_chunks',
                                   return_value=[(0x20, None, header + block)])
        with mock.patch.object(joinery, 'CRATE', crate), path, archive, chunks:
            with self.assertRaisesRegex(ValueError, 'pair'):
                joinery.source(self.game)
            sub['mesh_hash'] = crate.mesh
            image, found = joinery.source(self.game)
            self.assertIs(found, leaf)
            self.assertEqual(image.size, (2, 4))
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 255))
            textures['door'] = (texture, door.side, door.side, b'')
            with self.assertRaisesRegex(ValueError, 'pair'):
                joinery.source(self.game)

    def test_bevel(self):
        data = bytearray(148 + 256**2)
        with self.assertRaisesRegex(ValueError, 'mode 6'):
            joinery.bevel_mask(data, _mesh())
        for index in range(4):
            mesh = _mesh()
            mesh['tris'].pop(index)
            with self.subTest(index=index), self.assertRaisesRegex(
                    ValueError, 'triangles'):
                joinery.bevel_mask(data, mesh)

    def test_refuse_existing_or_nested_output(self):
        self.out.mkdir()
        for path in (self.out, self.game / 'nested', self.base / 'nested'):
            with self.assertRaisesRegex(ValueError, 'new output'):
                joinery.build(self.game, self.base, path, None)

    def test_preserve_original_alpha(self):
        folder = self.base / 'materials'
        folder.mkdir(parents=True)
        mat = folder / f'{joinery.CRATE.texture:016x}.mat'
        for params in ('', 'keep_alpha=0', 'keep_alpha=1\nkeep_alpha=0'):
            mat.write_text(params, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'alpha'):
                joinery.build(self.game, self.base, self.out, None)
            self.assertFalse(self.out.exists())

    def test_overlay(self):
        cooker = self.root / Path(pbr_cook.binary_path()).name
        self.assertTrue(pbr_cook.build_cooker(str(cooker)))
        folder = self.base / 'materials'
        folder.mkdir(parents=True)
        settings = 'keep_alpha=1\nmetallic_scale=1.0\n'
        colors = {'albedo': (90, 80, 70), 'normal': (128, 128, 255),
                  'orm': (255, 190, 0)}
        for atlas in (joinery.CRATE, joinery.DOOR):
            key = f'{atlas.texture:016x}'
            (folder / f'{key}.mat').write_text(settings, encoding='utf-8')
            for kind, color in colors.items():
                image = Image.new('RGB', (atlas.size(), atlas.size()), color)
                skip, _ = joinery.MAPS[kind]
                dest = folder / f'{key}_{kind}.dds'
                steps.encode(cooker, image, kind, dest, skip)
        boards = Image.new('RGBA', (64, 80), (130, 110, 100, 255))
        inputs = (boards, _mesh())
        with mock.patch.object(joinery, 'source', return_value=inputs):
            with mock.patch.object(steps, 'encode', side_effect=OSError):
                with self.assertRaises(OSError):
                    joinery.build(self.game, self.base, self.out, cooker)
                self.assertFalse(self.out.exists())
            joinery.build(self.game, self.base, self.out, cooker)

        manifest = json.loads((self.out / 'pack.json').read_text('utf-8'))
        result = self.out / manifest['materials_dir']
        self.assertEqual(len(list(result.iterdir())), 8)
        crate = f'{joinery.CRATE.texture:016x}-{joinery.CRATE.mesh:016x}'
        door = f'{joinery.DOOR.texture:016x}'
        self.assertEqual((result / f'{crate}.mat').read_text('utf-8'),
                         settings + 'face_normal=0.78\n')
        self.assertEqual((result / f'{door}.mat').read_text('utf-8'),
                         settings + 'door_bevel_mask=1\n')
        for atlas, key in ((joinery.CRATE, crate), (joinery.DOOR, door)):
            for kind, (skip, fmt) in joinery.MAPS.items():
                path = result / f'{key}_{kind}.dds'
                side = atlas.size(skip)
                world_check.check_map(path, (side, side), fmt)
        with Image.open(result / f'{crate}_albedo.dds') as image:
            boards = image.crop(joinery.CRATE.region()).convert('RGB')
            for actual, target in zip(ImageStat.Stat(boards).mean,
                                      colors['albedo']):
                self.assertAlmostEqual(actual, target, delta=2)
        base = {k: folder / f'{door}_{k}.dds' for k in joinery.MAPS}
        neutral = joinery.door_maps(base)
        reference = self.root / 'neutral.dds'
        steps.encode(cooker, neutral['orm'], 'orm', reference, 2)
        target = result / f'{door}_orm.dds'
        plain = joinery.merge(base['orm'], reference, 256,
                              joinery.DOOR.region(2), 98, False)
        actual = target.read_bytes()
        end = 148 + 256**2
        self.assertEqual(actual[end:], plain[end:])
        reference.write_bytes(plain)
        with Image.open(target) as image, Image.open(reference) as other:
            self.assertEqual(image.convert('RGB').tobytes(),
                             other.convert('RGB').tobytes())
            alpha = image.getchannel('A').point(lambda v: 255 if v > 127 else 0)
            expected = Image.new('L', (256, 256), 255)
            expected.paste(0, (8, 96, 128, 112))
            self.assertEqual(alpha.tobytes(), expected.tobytes())
            metal = image.getchannel('B')
            self.assertGreater(metal.getpixel((20, 50)), 25)
            self.assertLessEqual(metal.getpixel((54, 50)), 2)


if __name__ == '__main__':
    unittest.main()
