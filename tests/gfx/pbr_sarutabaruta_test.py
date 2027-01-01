"""Check Sarutabaruta's surface maps and mesh bindings."""

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import sarutabaruta  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


class FieldsTest(unittest.TestCase):
    """Keep the original colors and restrict overrides to surveyed meshes."""

    def test_matte_maps_repeat_without_albedo(self):
        pixels = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
        image = Image.fromarray(pixels)
        for name in sarutabaruta._SHEETS:
            with self.subTest(name=name):
                maps = sarutabaruta.maps(name, image)
                self.assertEqual(set(maps), {'orm', 'normal'})
                ao, rough, metal = np.asarray(maps['orm']).T
                self.assertGreaterEqual(rough.min(), 229)
                self.assertEqual(metal.max(), 0)
                self.assertGreater(np.ptp(ao), 0)
                self.assertGreater(np.ptp(np.asarray(maps['normal'])[:, :, 0]),
                                   0)
                for key, repeat in sarutabaruta.maps(name, image).items():
                    self.assertEqual(maps[key].tobytes(), repeat.tobytes())

    def test_shared_mesa_mesh_does_not_bind(self):
        label = ('model', 'sar_w1')
        textures = {label: (0xe09edea80f079d9d, 1, 1, bytes(4))}
        subs = [dict(tex_key=label, mesh_hash=mesh)
                for mesh in (0x93767b1b9e306fa7, 0xf3e822bb4bfe58bb, 0)]
        bindings = set()
        source = ([], {'mesa': dict(subs=subs)}, textures, [])
        sarutabaruta._collect(source, {}, bindings)
        self.assertEqual(bindings, {('sar_w1', 'f3e822bb4bfe58bb')})

    def test_materials_always_require_an_exact_pair(self):
        images = dict.fromkeys(sarutabaruta._SHEETS)
        pairs = {(name, mesh)
                 for name, (_, meshes) in sarutabaruta._SHEETS.items()
                 for mesh in meshes}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                sarutabaruta, 'maps', return_value={}):
            folder = pathlib.Path(tmp) / 'materials'
            sarutabaruta._materials(folder, images, pairs, None)
            expected = {f'{sarutabaruta._SHEETS[name][0]}-{mesh}.mat'
                        for name, mesh in pairs}
            self.assertEqual({p.name for p in folder.iterdir()}, expected)
            for path in folder.iterdir():
                settings = path.read_text('utf-8')
                self.assertIn('wet_zone=0\n', settings)
                self.assertIn('metallic_scale=0\n', settings)

    def test_refuses_game_folder_and_existing_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = pathlib.Path(tmp) / 'game'
            game.mkdir()
            for out in (game / 'pack', pathlib.Path(tmp)):
                with self.assertRaisesRegex(ValueError, 'outside the game'):
                    sarutabaruta.build(game, out, None)


if __name__ == '__main__':
    unittest.main()
