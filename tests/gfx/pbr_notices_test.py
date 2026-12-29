"""Check auction notice ink, material bindings and shared sheet protection."""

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
    from pbr import notices
else:
    np = notices = None


@unittest.skipUnless(notices, 'Requires NumPy')
class NoticeTest(unittest.TestCase):
    """Exercise the generator without retail assets."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.game = root / 'game'
        self.base = root / 'base'
        self.out = root / 'out'
        self.notice = notices.NOTICE
        self.size = (672, 416)

    def test_ink_edge_has_no_ringing(self):
        guide = Image.new('L', self.size, 150)
        guide.paste(Image.fromarray(np.arange(256, dtype=np.uint8)[None, :]),
                    (100, 100))
        result = np.asarray(notices.paint(guide).convert('L'))
        ramp = result[100, 100:356].astype(int)
        self.assertTrue((np.diff(ramp) >= 0).all())
        self.assertLess(ramp[66], 66)
        self.assertGreater(ramp[100], 100)
        np.testing.assert_array_equal(ramp[:26], np.arange(26))
        np.testing.assert_array_equal(ramp[124:], np.arange(124, 256))
        self.assertTrue((result[:100] == 150).all())
        self.assertTrue((result[101:] == 150).all())

    def test_paper_and_frame(self):
        guide = Image.new('RGB', self.size, (85, 60, 44))
        result = np.asarray(notices.paint(guide))
        np.testing.assert_array_equal(result[:24], np.asarray(guide)[:24])
        np.testing.assert_array_equal(result[:, :8], np.asarray(guide)[:, :8])
        center = result[50:-50, 50:-50]
        self.assertTrue((center == center[0, 0]).all())
        self.assertTrue((center[0, 0] < [85, 60, 44]).all())
        with self.assertRaisesRegex(ValueError, 'notice size'):
            notices.paint(Image.new('RGB', (64, 64)))

    def test_protect_inputs(self):
        self.out.mkdir()
        link = self.out / 'link'
        link.symlink_to(self.out / 'missing')
        for path in (self.out, self.game / 'trial', self.base / 'trial', link):
            with self.assertRaisesRegex(ValueError, 'new output'):
                notices.build(self.game, self.base, path, None)

    def _build(self, cooker=None, mesh=None, flags=0):
        sub = dict(mesh_hash=mesh or self.notice.mesh, flags=flags, tex_key='a')
        models = {'board': dict(subs=[sub])}
        textures = {'a': (self.notice.texture, 256, 256, b'')}
        with mock.patch.object(notices.zone, 'resolve_zone_dat',
                               return_value=self.game), mock.patch.object(
                                   notices.zone, 'load_zone_dat',
                                   return_value=([], models, textures, [])):
            notices.build(self.game, self.base, self.out, cooker)

    def test_reject_shutter_and_flagged_draws(self):
        with self.assertRaisesRegex(ValueError, 'texture and mesh'):
            self._build(mesh=0xbc91db432854d9f6)
        with self.assertRaisesRegex(ValueError, 'texture and mesh'):
            self._build(flags=1)
        self.assertFalse(self.out.exists())

    def test_reject_changed_alpha(self):
        base = self.base / 'materials'
        base.mkdir(parents=True)
        params = base / f'{self.notice.texture:016x}.mat'
        params.write_text('keep_alpha=0\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'alpha'):
            self._build()
        self.assertFalse(self.out.exists())

    def test_only_notice_albedo_changes(self):
        cooker = self.base.parent / 'pbr_cook'
        self.assertTrue(pbr_cook.build_cooker(str(cooker)))
        base = self.base / 'materials'
        base.mkdir(parents=True)
        key = '0a2f3ac4fd71385d'
        binding = key + '-2e4984c9b693accf'
        (base / f'{key}.mat').write_text('keep_alpha=1\n', encoding='utf-8')
        atlas = Image.new('RGB', (2048, 2048), (85, 60, 44))
        for kind, (skip, _) in notices.joinery.MAPS.items():
            path = base / f'{key}_{kind}.dds'
            notices.steps.encode(cooker, atlas, kind, path, skip)
        self._build(cooker)
        out = self.out / 'materials'
        self.assertEqual(len(list(out.iterdir())), 4)
        for ext in ('.mat', '_normal.dds', '_orm.dds'):
            self.assertEqual((base / (key + ext)).read_bytes(),
                             (out / (binding + ext)).read_bytes())
        before = (base / f'{key}_albedo.dds').read_bytes()
        after = (out / f'{binding}_albedo.dds').read_bytes()
        self.assertEqual(before[:148], after[:148])
        offset = 148
        for level in range(4):
            side = 2048 >> level
            n = side // 4
            blocks = [np.frombuffer(data, 'V16', n * n, offset).reshape(n, n)
                      for data in (before, after)]
            changed = blocks[0] != blocks[1]
            self.assertTrue(changed.any())
            x, y, right, bottom = (v >> level for v in (320, 384, 488, 488))
            changed[y:bottom, x:right] = False
            self.assertFalse(changed.any())
            offset += side * side
        self.assertEqual(before[offset:], after[offset:])


if __name__ == '__main__':
    unittest.main()
