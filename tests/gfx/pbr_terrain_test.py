"""Check ground cover and the water mask on small synthetic zone meshes."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'pbr'))
import marsh  # pylint: disable=wrong-import-position


def _plane(name, y, grade=0):
    points = [(x, y + grade * x, z) for x in (-6, 6) for z in (-6, 6)]
    return {'tex_key': ('model', name), 'verts': [(p,) for p in points],
            'tris': [(0, 1, 2), (2, 1, 3)]}


def _mesh(*surfaces):
    world = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 2, 0, 1]
    return [{'name': 'field', 'world': world}], {'field': {'subs': surfaces}}


@mock.patch.object(marsh, '_SIZE', 32)
class TerrainTest(unittest.TestCase):
    """Check the map sampled by bank_vs at two texels per world unit."""

    def test_profiles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'terrain.csv'
            header = 'zone,terrain_y,materials\n'
            row = '100,-1,field meadow\n'
            path.write_text(header + row, encoding='ascii')
            self.assertEqual(marsh.profiles(path),
                             {100: (-1, ['field', 'meadow'])})
            for bad in (row * 2, '109,0,wet', '120,nan,field', '101,3,'):
                path.write_text(header + bad, encoding='ascii')
                with self.assertRaisesRegex(ValueError, 'Invalid terrain'):
                    marsh.profiles(path)

    def test_height_and_cover(self):
        mesh = _mesh(_plane('lat_wf', 6, .2), _plane('lat_wf', 9),
                     _plane('guard_fl', 0), _plane('lat_wf', -80),
                     _plane('lat_wf', 0, 1))
        profile = (47, ['lat_wf'])
        mask = marsh.terrain(*mesh, 102, profile)
        repeat = marsh.terrain(*mesh, 102, profile)
        self.assertEqual(mask.tobytes(), repeat.tobytes())
        self.assertEqual(mask.getchannel('R').getextrema(), (0, 0))
        _, high, low, _ = mask.getpixel((16, 16))
        # X = .25 at the pixel center. The object adds 2 to Y.
        self.assertEqual(256 * high + low, 38950)
        cover = mask.getchannel('A')
        self.assertGreater(cover.getextrema()[1], 140)
        self.assertEqual(cover.getpixel((4, 16)), 0)
        self.assertGreater(len(cover.getcolors()), 10)

    def test_reject_non_ground(self):
        for plane in (_plane('guard_fl', 0), _plane('jug_wf', -60),
                      _plane('jug_wf', 0, 1)):
            with self.assertRaisesRegex(ValueError, 'No terrain'):
                marsh.terrain(*_mesh(plane), 104, (10, ['jug_wf']))

    def test_marsh(self):
        mesh = _mesh(_plane('or_ft1', 23), _plane('or_da1', 22))
        water = marsh.basin(*mesh)
        mask = marsh.basin(*mesh, grass=True)
        self.assertEqual(water.tobytes(), mask.getchannel('R').tobytes())
        self.assertGreater(water.getpixel((16, 16)), 0)
        self.assertEqual(mask.getpixel((16, 16))[1:], (3, 232, 255))

    def test_dry_pack(self):
        mesh = _mesh(_plane('kusa', 0))
        textures = {('model', 'kusa'): (15,), ('model', 'guard_fl'): (1,)}
        with tempfile.TemporaryDirectory() as root:
            argv = ['marsh', '--out', root, '--game', root, '--zones', '123']
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(
                    marsh.zone, 'load_zone_dat',
                    return_value=(*mesh, textures, [])):
                marsh.main()
            path = Path(root) / 'zones' / '123'
            config = json.loads((path / 'zone.json').read_text())
            self.assertEqual(config, {'terrain_y': 30,
                                      'marsh_grass': ['000000000000000f']})
            with Image.open(path / 'marsh.png') as mask:
                self.assertEqual(mask.mode, 'RGBA')
                self.assertEqual(mask.getchannel('R').getextrema(), (0, 0))


if __name__ == '__main__':
    unittest.main()
