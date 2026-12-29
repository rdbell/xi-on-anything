"""Check wall relief, masks and mesh-specific material bindings."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import facade
else:
    facade = np = None


@unittest.skipUnless(facade, 'Requires NumPy')
class FacadeTest(unittest.TestCase):

    def setUp(self):
        self.guide = Image.new('RGBA', (256, 256), (108, 92, 77, 255))

    def test_mortar_orientation(self):
        # A pale joint and a dark crack both recede into the wall.
        self.guide.paste((180, 161, 135, 255), (64, 0, 72, 128))
        self.guide.paste((40, 30, 21, 255), (152, 128, 160, 256))
        maps = facade.maps(self.guide, 0x047e588f8750947c)
        normal = np.asarray(maps['normal'])
        for x, y in ((68, 16), (156, 144)):
            band = normal[y:y + 96]
            self.assertLess(band[:, x, 3].mean(), band[:, x + 32, 3].mean())
            self.assertGreater(band[:, x - 6:x, 0].mean(), 140)
            self.assertLess(band[:, x:x + 6, 0].mean(), 115)
        self.assertLess(normal[122:128, :, 1].mean(), 115)
        self.assertGreater(normal[128:134, :, 1].mean(), 140)
        self.assertEqual(maps['orm'].getchannel('B').getextrema(), (0, 0))
        color = np.asarray(maps['albedo'])
        np.testing.assert_array_equal(color[0], color[-1])
        np.testing.assert_array_equal(color[:, 0], color[:, -1])

    def test_plinth_keeps_pale_joint_recessed(self):
        key = 0xd0f66cf7ec7bde34
        self.guide.paste((170, 157, 134, 255), (0, 72, 256, 80))
        with self.assertRaises(ValueError):
            facade.maps(self.guide, key)
        height = Image.new('L', self.guide.size, 205)
        height.paste(45, (0, 72, 256, 80))
        maps = facade.maps(self.guide, key, height)
        depth = np.asarray(maps['normal'].getchannel('A'))
        self.assertLess(depth[72:80].mean(), depth[96:104].mean() - 90)

    def test_masked_stone(self):
        self.guide.paste((151, 127, 101, 0), (35, 42, 164, 140))
        for key in facade.WALLS[235]:
            maps = facade.maps(self.guide, key)
            self.assertEqual(maps['normal'].mode, 'RGB')
            color = maps['albedo']
            self.assertEqual(color.getchannel('A').tobytes(),
                             self.guide.getchannel('A').tobytes())
            raw = np.asarray(self.guide, np.float32)
            shift = (np.asarray(color) - raw).mean((0, 1))
            self.assertLess(np.abs(shift).max(), 2)
            again = facade.maps(self.guide, key)
            for kind, image in maps.items():
                self.assertEqual(image.tobytes(), again[kind].tobytes())

    def test_plaster_keeps_lime_joints_recessed(self):
        self.guide.paste((179, 160, 130, 255), (64, 0, 80, 256))
        self.guide.paste((179, 160, 130, 255), (0, 128, 256, 144))
        self.guide.paste((108, 92, 77, 0), (0, 0, 32, 32))
        for key in facade.WALLS[235]:
            base = facade.maps(self.guide, key)
            maps = facade.maps(self.guide, key, plaster=True)
            normals = np.asarray(maps['normal'])
            self.assertGreater(normals[:100, 60:64, 0].mean(), 160)
            self.assertLess(normals[:100, 80:84, 0].mean(), 95)
            self.assertLess(normals[124:128, 160:, 1].mean(), 95)
            self.assertGreater(normals[144:148, 160:, 1].mean(), 160)
            self.assertEqual(maps['albedo'].getchannel('A').tobytes(),
                             self.guide.getchannel('A').tobytes())
            for kind in ('albedo', 'normal'):
                before = np.asarray(base[kind])[:100, 140:220, 0]
                after = np.asarray(maps[kind])[:100, 140:220, 0]
                self.assertLess(after.std(), before.std() * .6)

    def test_plaster_overlay(self):
        def encode(cooker, image, kind, path, skip):
            self.assertEqual(cooker, 'stub')
            if kind == 'normal':
                self.assertEqual((image.mode, skip), ('RGB', 1))
            path.write_bytes(kind.encode())

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'overlay'
            source = mock.patch.object(facade, '_source',
                                       return_value=(self.guide, None))
            with source, mock.patch.object(facade.steps, 'encode', encode):
                facade.build([], out, 'stub', plaster=True)
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            self.assertGreater(info['priority'], 190)
            folder = out / info['materials_dir']
            names = {f'{t:016x}-{m:016x}'
                     for t, meshes in facade.WALLS[235].items() for m in meshes}
            self.assertEqual({p.stem for p in folder.glob('*.mat')}, names)
            for name in names:
                settings = (folder / f'{name}.mat').read_text('utf-8')
                self.assertIn('keep_alpha=1', settings)
                self.assertIn('pom_scale=0.000', settings)

    def test_bindings(self):
        def encode(cooker, image, kind, path, skip):
            self.assertEqual(cooker, 'stub')
            if path.name.endswith('_normal.dds'):
                if image.mode == 'RGBA':
                    self.assertEqual((kind, skip), ('orm', 0))
                else:
                    self.assertEqual((kind, skip), ('normal', 1))
            else:
                self.assertEqual(skip, 2 if kind == 'orm' else 0)
            path.write_bytes(kind.encode())

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / 'base'
            out = Path(temp) / 'overlay'
            source = mock.patch.object(
                facade, '_source',
                return_value=(self.guide, self.guide.getchannel('A')))
            with source, mock.patch.object(facade.steps, 'encode', encode):
                facade.build([base], out, 'stub')
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            folder = out / info['materials_dir']
            names = {f'{t:016x}-{m:016x}' for walls in facade.WALLS.values()
                     for t, meshes in walls.items() for m in meshes}
            self.assertEqual({p.stem for p in folder.glob('*.mat')}, names)
            for name in names:
                settings = (folder / f'{name}.mat').read_text('utf-8')
                self.assertIn('keep_alpha=1', settings)
                for kind in ('albedo', 'normal', 'orm'):
                    self.assertTrue((folder / f'{name}_{kind}.dds').is_file())
            with self.assertRaises(ValueError):
                facade.build([base], out, 'stub')
            with self.assertRaises(ValueError):
                facade.build([base], base / 'overlay', 'stub')

    def test_invalid_input_leaves_no_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / 'base'
            out = Path(temp) / 'overlay'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            settings = folder / 'a9c1c77f481799dd.mat'
            settings.write_text('keep_alpha=0\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'alpha'):
                facade.build([base], out, 'stub')
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
