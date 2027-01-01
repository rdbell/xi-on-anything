"""Check Bastok paving relief and pack scope without game data."""

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import bastok_paving as paving  # pylint: disable=wrong-import-position


def _street(width=256):
    """Put dark stone centers on both repeat boundaries."""
    y, x = np.indices((256, width))
    light = 100 - 18 * (np.cos(x * np.pi / 8) + np.cos(y * np.pi / 8))
    source = Image.fromarray(np.uint8(light)).convert('RGBA')
    source.putalpha(Image.fromarray(np.uint8(x % 256)))
    return source


def _tile(image):
    """Average repeated stone blocks away from the v=0.5 curb strip."""
    arr = np.asarray(image)
    top = arr[:96].reshape(6, 16, 16, 16, -1)
    bot = arr[160:].reshape(6, 16, 16, 16, -1)
    return np.concatenate((top, bot), axis=0).mean((0, 2))


class PavingTest(unittest.TestCase):
    """Check the channels the world shader reads."""

    @mock.patch.object(paving, '_SCALE', 1)
    def test_stone_rises_above_rough_occluded_lime(self):
        images = paving.maps(paving.STREET, _street())
        normal = _tile(images['normal'])
        self.assertGreater(normal[0, 0, 3], normal[0, 8, 3] + 100)
        # The shader negates green before applying the world UV basis.
        self.assertGreater(normal[0, 7, 0], 160)
        self.assertLess(normal[0, 9, 0], 96)
        self.assertLess(normal[7, 0, 1], 96)
        self.assertGreater(normal[9, 0, 1], 160)
        orm = _tile(images['orm']) / 255
        self.assertGreater(orm[0, 0, 0], orm[0, 8, 0])
        self.assertAlmostEqual(orm[0, 0, 1], .735, delta=.03)
        self.assertAlmostEqual(orm[8, 8, 1], .94, delta=.03)
        self.assertEqual(orm[:, :, 2].max(), 0)

    @mock.patch.object(paving, '_SCALE', 1)
    def test_street_curb_grounds_boardwalk_seam(self):
        images = paving.maps(paving.STREET, _street())
        orm = np.asarray(images['orm'], dtype=np.float32) / 255
        # Recessed plank joint right at v=0.5 has lower AO than curb stone top.
        seam_ao = orm[127:129, :, 0].mean()
        curb_ao = orm[131:134, :, 0].mean()
        self.assertLess(seam_ao, curb_ao - .08)

    @mock.patch.object(paving, '_SCALE', 1)
    def test_hall_does_not_bleed_bright_right_rim_into_left_edge(self):
        base = _street(width=512)
        arr = np.array(base)
        # Simulate e_yuka's bright border on the far right alpha-overlay half.
        arr[:, 508:, :3] = 220
        clean = np.asarray(paving.maps(paving.HALL, base)['albedo'],
                           dtype=np.float32)[:, :, :3]
        rimmed = np.asarray(
            paving.maps(paving.HALL, Image.fromarray(arr))['albedo'],
            dtype=np.float32)[:, :, :3]
        self.assertLess(abs(rimmed[:, 0:8].mean() - clean[:, 0:8].mean()), 1.0)

    @mock.patch.object(paving, '_SCALE', 1)
    def test_repeatable_grain_preserves_source_alpha(self):
        source = _street()
        first = paving.maps(paving.STREET, source)
        second = paving.maps(paving.STREET, source)
        alpha = first['albedo'].getchannel('A')
        self.assertEqual(alpha, source.getchannel('A'))
        for kind in ('albedo', 'normal', 'orm'):
            self.assertEqual(first[kind], second[kind])

    def test_reject_wrong_sheet_size(self):
        with self.assertRaises(ValueError):
            paving.maps(paving.HARBOR, _street())


def _zone(number):
    sheets = {234: [('f2yuka', paving.STREET), ('yuka_h', paving.CANAL)],
              236: [('yuka1', paving.HARBOR), ('fount', paving.CURB)],
              237: [('e_yuka', paving.HALL)]}
    textures = {}
    for name, key in sheets[number]:
        width = 256 if name == 'f2yuka' else 512
        rgba = bytes(width * 256 * 4)
        textures['model', name] = int(key, 16), width, 256, rgba
    return [], {}, textures, None


def _encode(cooker, image, kind, output, skip):
    del cooker
    output.write_text(f'{image.mode} {kind} {skip}', encoding='utf-8')


class PackTest(unittest.TestCase):
    """Check that only the chosen streets and curb meshes get materials."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = pathlib.Path(temp.name)
        self.game = root / 'game'
        self.pack = root / 'pack'

    def test_only_paving_materials(self):
        with mock.patch.object(paving.zone, 'resolve_zone_dat',
                               side_effect=lambda _, number: number), \
             mock.patch.object(paving.zone, 'load_zone_dat',
                               side_effect=_zone), \
             mock.patch.object(paving, '_SCALE', 1), \
             mock.patch.object(paving.steps, 'encode', side_effect=_encode):
            paving.build(self.game, self.pack, None)
        self.assertEqual({p.name for p in self.pack.iterdir()},
                         {'materials', 'pack.json'})
        config = json.loads((self.pack / 'pack.json').read_bytes())
        self.assertEqual(config['priority'], 235)
        folder = self.pack / config['materials_dir']
        meshes = ('cee61d668f032f32', 'b45c19b7b9b80b25', '0f7ecb07b8eddb49')
        names = {paving.STREET, paving.CANAL, paving.HARBOR, paving.HALL}
        names.update(f'{paving.CURB}-{mesh}' for mesh in meshes)
        suffixes = ('.mat', '_normal.dds', '_albedo.dds', '_orm.dds')
        self.assertEqual({p.name for p in folder.iterdir()},
                         {n + s for n in names for s in suffixes})
        for name in names:
            normal = folder / f'{name}_normal.dds'
            self.assertEqual(normal.read_bytes(), b'RGBA orm 0')

    def test_reject_changed_hash_without_partial_output(self):
        source = _zone(234)
        source[2]['model', 'f2yuka'] = (0, 256, 256, b'')
        with mock.patch.object(paving.zone, 'resolve_zone_dat',
                               return_value='local'), \
             mock.patch.object(paving.zone, 'load_zone_dat',
                               return_value=source):
            with self.assertRaisesRegex(ValueError, 'Unexpected f2yuka'):
                paving.build(self.game, self.pack, None)
        self.assertFalse(self.pack.exists())

    def test_reject_game_and_existing_folders(self):
        self.pack.mkdir()
        for out in (self.pack, self.game / 'pack'):
            with self.assertRaises(ValueError):
                paving.build(self.game, out, None)


if __name__ == '__main__':
    unittest.main()
