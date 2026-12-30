"""Check Valkurm's plant sheets and zone pack with synthetic artwork."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import valkurm
    from pbr import valkurm_beds
    from pbr import valkurm_leaves
    from pbr import valkurm_palm
else:
    valkurm = valkurm_beds = valkurm_leaves = valkurm_palm = None
    np = pil_image = None


@unittest.skipUnless(valkurm, 'Requires NumPy and Pillow')
class ValkurmPackTest(unittest.TestCase):
    """Check source identity, output boundaries and client bindings."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.game = Path(temp.name) / 'game'
        self.game.mkdir()
        self.out = Path(temp.name) / 'pack'

    def test_output_boundaries(self):
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, 'new output'):
            valkurm.build(self.game, self.out)
        with self.assertRaisesRegex(ValueError, 'outside the game'):
            valkurm.build(self.game, self.game / 'nested')
        self.assertEqual(list(self.game.iterdir()), [])

    def test_missing_or_wrong_source(self):
        with self.assertRaisesRegex(ValueError, 'Cannot find Valkurm'):
            valkurm.build(self.game, self.out)
        source = ([], {}, {('model', 'kin_w02c'): (0, 128, 128, b'')}, [])
        lookup = mock.patch.object(valkurm.zone, 'resolve_zone_dat',
                                   return_value='zone.dat')
        with lookup, mock.patch.object(valkurm.zone, 'load_zone_dat',
                                       return_value=source):
            with self.assertRaisesRegex(ValueError, 'original kin_w02c'):
                valkurm.build(self.game, self.out)
        self.assertFalse(self.out.exists())

    def test_zone_pack(self):
        sheet = pil_image.new('RGBA', (8, 8), (70, 91, 43, 128))
        sheet.paste(0, (0, 0, 4, 8))
        textures = {('model', name): (0, 8, 8, sheet.tobytes())
                    for name in ('kin_w04c', 'kin_w06c', 'kin_w07c')}
        source = ([], {}, textures, [])
        with (mock.patch.object(valkurm, '_source', return_value=source),
              mock.patch.object(valkurm_palm, 'build', return_value=sheet),
              mock.patch.object(valkurm_leaves, 'paint', return_value=sheet),
              mock.patch.object(valkurm_beds, 'build', return_value=[])):
            valkurm.build(self.game, self.out)
        zone = self.out / 'zones' / '103'
        self.assertEqual({p.stem for p in zone.glob('*.dds')}, {
            '0702817f8bb2d53e', 'ef5b1defd050a8a1', '123e6c3ddd305064',
            '67ed6488d4403e49'})
        with pil_image.open(zone / '0702817f8bb2d53e.dds') as palm:
            self.assertEqual(palm.getchannel('A').getextrema(), (0, 128))
        mesh, = json.loads((zone / 'zone.json').read_text('utf-8'))['meshes']
        self.assertEqual(mesh['space'], 'ffxi')
        self.assertTrue((zone / mesh['file']).is_file())


@unittest.skipUnless(valkurm, 'Requires NumPy and Pillow')
class ValkurmSheetTest(unittest.TestCase):
    """Check cutouts and the wrap around the trunk."""

    def test_palm(self):
        image = valkurm_palm.build()
        self.assertEqual(image.mode, 'RGBA')
        self.assertEqual(image.size, (1024, 1024))
        rgba = np.asarray(image)
        frond = rgba[:, :512, 3]
        self.assertTrue((frond[:900, 1] == 128).all())
        # Check the open sky between the fourteen long leaflets.
        mask = (frond[:, 200] > 64).astype(int)
        self.assertGreaterEqual(np.count_nonzero(np.diff(mask) == 1), 12)
        self.assertLess(mask.mean(), .5)
        self.assertFalse(frond[:20, 128:].any())
        bark = rgba[:, 512:]
        self.assertTrue((bark[..., 3] == 128).all())
        self.assertGreater(bark[:, 0, :3].std(axis=0).max(), 5)
        # Both ends include an extra texel of the next wrap.
        np.testing.assert_allclose(bark[:, :16], bark[:, -16:], atol=1)

    def test_palm_mips(self):
        sheet = pil_image.new('RGBA', (64, 64), (67, 113, 38, 128))
        levels = valkurm.mip_chain(sheet, True)
        self.assertEqual(levels[0][0, 0, 3], 128)
        for level in levels[1:-1]:
            self.assertLess(level[0, 0, 3], 128)
            self.assertEqual(level[0, -1, 3], 128)

    def test_plant_cutouts(self):
        for name, height in (('kin_w04c', 128), ('kin_w06c', 256),
                             ('kin_w07c', 128)):
            with self.subTest(name=name):
                sheet = pil_image.new('RGBA', (128, height), (68, 90, 45, 119))
                sheet.paste(0, (70, 0, 128, height))
                sheet.paste((78, 112, 65, 136), (90, 8, 91, height - 8))
                image = valkurm_leaves.paint(name, sheet, scale=2)
                self.assertEqual(image.mode, 'RGBA')
                self.assertEqual(image.size, (256, height * 2))
                alpha = np.asarray(image)[..., 3]
                self.assertEqual(set(np.unique(alpha[:, :64])), {119, 136})
                self.assertFalse(alpha[:, 200:].any())
                self.assertTrue((alpha[32:-32, 180:182] >= 119).all())

    def test_reject_bad_sheet(self):
        sheet = pil_image.new('RGBA', (128, 128))
        for name, scale in (('other', 1), ('kin_w06c', 1), ('kin_w04c', 0)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                valkurm_leaves.paint(name, sheet, scale)


if __name__ == '__main__':
    unittest.main()
