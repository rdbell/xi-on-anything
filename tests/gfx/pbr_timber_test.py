"""Check Windurst timber grain, joint direction and protected atlas regions."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import pbr_cook  # pylint: disable=wrong-import-position

if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import timber
else:
    np = timber = None


@unittest.skipUnless(timber, 'Requires NumPy')
class TimberTest(unittest.TestCase):
    """Build synthetic atlases without local game data."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base = root / 'base'
        self.game = root / 'game'
        self.out = root / 'out'
        self.items = (timber.COUNTER, timber.SIGN)

    @staticmethod
    def _maps(panel):
        x, y, right, bottom = panel.region()
        guide = Image.new('RGB', (right - x, bottom - y), (90, 70, 55))
        return timber.surface(guide, panel)

    def test_grain_follows_boards(self):
        for item in self.items:
            for panel in item.panels:
                with self.subTest(box=panel.box):
                    maps = self._maps(panel)
                    rgb = np.asarray(maps['albedo'], float)
                    np.testing.assert_allclose(rgb.mean((0, 1)), [90, 70, 55],
                                               atol=.5)
                    dy, dx = (np.abs(np.diff(rgb, axis=i)).mean()
                              for i in (0, 1))
                    along, across = (dy, dx) if panel.vertical else (dx, dy)
                    self.assertGreater(across, 2 * along)
                    normal = np.asarray(maps['normal']) / 127.5 - 1
                    length = np.linalg.norm(normal, axis=2)
                    np.testing.assert_allclose(length, 1, atol=.008)
                    self.assertEqual(np.asarray(maps['orm'])[:, :, 2].max(), 0)

    def test_overlapping_slats(self):
        maps = self._maps(timber.SHUTTER)
        normal = np.asarray(maps['normal'])
        orm = np.asarray(maps['orm'])
        rgb = np.asarray(maps['albedo'])
        for y in (48, 104, 160, 224, 280, 344, 400, 456, 512, 568):
            with self.subTest(edge=y):
                self.assertLess(normal[y, :, 1].mean(), 100)
                self.assertGreater(rgb[y - 4].mean(), rgb[y + 3].mean())
                self.assertGreater(orm[y - 4, :, 0].mean(),
                                   orm[y + 3, :, 0].mean())

    def test_sign_joints_recede(self):
        maps = self._maps(timber.SIGN.panels[0])
        red = np.asarray(maps['normal'])[:, :, 0]
        for x in (68, 236, 388):
            self.assertGreater(red[:, x - 4].mean(), 128)
            self.assertLess(red[:, x + 4].mean(), 128)

    def test_refuse_unsafe_outputs_and_wrong_size(self):
        self.out.mkdir()
        link = self.out / 'link'
        link.symlink_to(self.out / 'missing')
        for path in (self.out, self.game / 'sub', self.base / 'sub', link):
            with self.assertRaisesRegex(ValueError, 'new output'):
                timber.build(self.game, self.base, path, None)
        with self.assertRaisesRegex(ValueError, 'panel size'):
            timber.surface(Image.new('RGB', (64, 64)), timber.SHUTTER)

    def _build(self, cooker, wrong_pair=False):
        models, textures = {}, {}
        for item in self.items:
            key = item.texture
            sub = dict(mesh_hash=item.mesh, flags=0, tex_key=key)
            models[key] = dict(subs=[sub])
            textures[key] = (key, item.side, item.side, b'')
        if wrong_pair:
            models[timber.SIGN.texture]['subs'][0]['tex_key'] = (
                timber.COUNTER.texture)
        with mock.patch.object(timber.zone, 'resolve_zone_dat',
                               return_value=self.game), mock.patch.object(
                                   timber.zone, 'load_zone_dat',
                                   return_value=([], models, textures, [])):
            timber.build(self.game, self.base, self.out, cooker)

    def test_reject_wrong_pair(self):
        with self.assertRaisesRegex(ValueError, 'texture and mesh'):
            self._build(None, wrong_pair=True)
        self.assertFalse(self.out.exists())

    def test_pack_keeps_notices_and_shared_mips(self):
        cooker = self.base.parent / 'pbr_cook'
        self.assertTrue(pbr_cook.build_cooker(str(cooker)))
        folder = self.base / 'materials'
        folder.mkdir(parents=True)
        for item in self.items:
            key = f'{item.texture:016x}'
            params = folder / f'{key}.mat'
            params.write_text('keep_alpha=1\n', encoding='utf-8')
            side = item.side * 8
            atlas = Image.new('RGB', (side, side), (90, 70, 55))
            for kind, (skip, _) in timber.joinery.MAPS.items():
                path = folder / f'{key}_{kind}.dds'
                timber.steps.encode(cooker, atlas, kind, path, skip)
        self._build(cooker)
        out = self.out / 'materials'
        self.assertEqual(len(list(out.iterdir())), 8)
        for item in self.items:
            key = f'{item.texture:016x}'
            binding = f'{key}-{item.mesh:016x}'
            self.assertEqual((folder / f'{key}.mat').read_bytes(),
                             (out / f'{binding}.mat').read_bytes())
            for kind, (skip, fmt) in timber.joinery.MAPS.items():
                path = out / f'{binding}_{kind}.dds'
                side = item.side * 8 >> skip
                timber.world_check.check_map(path, (side, side), fmt)
                before = (folder / f'{key}_{kind}.dds').read_bytes()
                after = path.read_bytes()
                self.assertNotEqual(after, before)
                self.assertEqual(after[-48:], before[-48:])
                # The notice is at the bottom right of the counter atlas.
                # On the sign this region holds the tied poles.
                start = 148 + side * side * 3 // 4
                for row in range(start, 148 + side * side, side * 4):
                    end = row + side * 4
                    self.assertEqual(after[end - side:end],
                                     before[end - side:end])


if __name__ == '__main__':
    unittest.main()
