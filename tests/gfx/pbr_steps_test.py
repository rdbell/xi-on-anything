"""Test the map encoder and step pack without local game data or weights."""

import importlib.util
from pathlib import Path
import subprocess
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
    from pbr import steps
else:
    steps = None


class StepsTest(unittest.TestCase):
    """Use a private cooker so the CLI tests cover the current sources."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.cooker = Path(folder.name) / Path(pbr_cook.binary_path()).name
        if not pbr_cook.build_cooker(str(cls.cooker)):
            raise RuntimeError('Cannot build the map encoder')

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.raw = Image.new('RGBA', (24, 32), (78, 75, 70, 119))
        self.raw.paste((50, 45, 40, 0), (0, 0, 12, 32))
        self.png = self.root / 'art.png'
        self.raw.save(self.png)
        self.out = self.root / 'result'

    def encode(self, kind, *extra, success=True):
        result = subprocess.run(
            [self.cooker, '--encode-dds', kind, self.png, self.out, *extra],
            check=False, capture_output=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)

    def test_rectangular_mips(self):
        for kind, skip, fmt in [('albedo', 0, 98), ('normal', 1, 83),
                                ('orm', 2, 98)]:
            with self.subTest(kind=kind):
                self.out = self.root / f'{kind}.dds'
                self.encode(kind, '--skip-mips', str(skip))
                size = tuple(n >> skip for n in self.raw.size)
                world_check.check_map(self.out, size, fmt)

    def test_reject_invalid(self):
        self.encode('unknown', success=False)
        for value in ('-1', '1x', '3', ''):
            self.encode('orm', '--skip-mips', value, success=False)
        self.encode('albedo', '--skip-mips', success=False)
        self.png.write_bytes(b'invalid')
        self.encode('normal', success=False)
        self.assertFalse(self.out.exists())

    def test_no_overwrite(self):
        self.out.write_bytes(b'original')
        self.encode('albedo', success=False)
        self.assertEqual(self.out.read_bytes(), b'original')

    @unittest.skipUnless(steps, 'Requires NumPy')
    def test_joint_and_mask(self):
        tile = steps.Tile(1, 2, box=(4, 4, 20, 28), pitch=8)
        maps = steps.maps(tile, self.raw, self.raw.convert('RGB'))
        albedo = maps['albedo']
        reference = self.raw.resize(albedo.size, Image.Resampling.NEAREST)
        self.assertEqual(albedo.getchannel('A').tobytes(),
                         reference.getchannel('A').tobytes())
        margin = (0, 0, 32, albedo.height)
        self.assertEqual(albedo.crop(margin).tobytes(),
                         reference.crop(margin).tobytes())
        occlusion = maps['orm'].getchannel('R')
        seam = ImageStat.Stat(occlusion.crop((94, 32, 96, 224))).mean[0]
        face = ImageStat.Stat(occlusion.crop((124, 32, 126, 224))).mean[0]
        self.assertGreater(face - seam, 40)

    @unittest.skipUnless(steps, 'Requires NumPy')
    def test_relief_preserves_joint_and_color(self):
        guide = self.raw.convert('RGB')
        box = (4, 4, 20, 28)
        tile = steps.Tile(1, 2, box=box, pitch=8)
        original = steps.maps(tile, self.raw, guide)
        smooth = steps.Tile(1, 2, box=box, pitch=8, relief=(0, 0, 0))
        result = steps.maps(smooth, self.raw, guide)
        for kind in ('albedo', 'orm'):
            self.assertEqual(original[kind].tobytes(), result[kind].tobytes())
        self.assertNotEqual(original['normal'].tobytes(),
                            result['normal'].tobytes())
        normal_x = result['normal'].getchannel('R')
        low, high = normal_x.crop((84, 68, 108, 80)).getextrema()
        self.assertLess(low, 105)
        self.assertGreater(high, 150)

    @unittest.skipUnless(steps, 'Requires NumPy')
    def test_pair_selection(self):
        game = self.root / 'game'
        tile = steps.Tile(1, 2, other_lod=4, box=(4, 4, 20, 28), pitch=8)
        sub = dict(mesh_hash=3, flags=0, tex_key='atlas')
        models = {'shop': {'subs': [sub]}}
        textures = {'atlas': (1, *self.raw.size, self.raw.tobytes())}
        source = mock.patch.object(steps.zone, 'resolve_zone_dat',
                                   return_value='synthetic')
        archive = mock.patch.object(steps.zone, 'load_zone_dat',
                                    return_value=([], models, textures, []))
        with mock.patch.dict(steps.TILES, {235: tile}), source, archive:
            with self.assertRaisesRegex(ValueError, 'No matching'):
                steps.build(game, self.out, [235], self.cooker)
            self.assertFalse(self.out.exists())
            sub['mesh_hash'] = 2
            with self.assertRaisesRegex(ValueError, 'No matching'):
                steps.source(game, 235, steps.Tile(9, 2))
            steps.build(game, self.out, [235], self.cooker)
        folder = self.out / 'materials'
        key = '0000000000000001-0000000000000002'
        alias = '0000000000000001-0000000000000004'
        self.assertEqual(len(list(folder.iterdir())), 8)
        for suffix in ('.mat', '_normal.dds', '_orm.dds', '_albedo.dds'):
            self.assertEqual((folder / (key + suffix)).read_bytes(),
                             (folder / (alias + suffix)).read_bytes())
        params = (folder / f'{key}.mat').read_text(encoding='utf-8')
        self.assertIn('keep_alpha=1', params)
        self.assertIn('face_normal=0.80', params)
        world_check.check_map(folder / f'{key}_normal.dds', (192, 256), 83)
        world_check.check_map(folder / f'{key}_orm.dds', (96, 128), 98)
        for folder in (self.out, game / 'pack'):
            with self.assertRaisesRegex(ValueError, 'new output'):
                steps.build(game, folder, [235], self.cooker)


if __name__ == '__main__':
    unittest.main()
