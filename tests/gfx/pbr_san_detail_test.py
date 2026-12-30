"""Check planting clearances, stone joins and zone pack isolation."""

import importlib.util
import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    from pbr import san_detail
else:
    san_detail = None


def _source():
    objects = []
    for x, y in ((-33.29, 2.488), (34.94, 2.569)):
        pos = (x, y, -30.77)
        world = san_detail.zone.make_trs_row(*pos, 0, 0, 0, 1.4, 1, 1.4)
        objects.append(dict(name='obj_kadan01', pos=pos, world=world))
    hashes = {'mid_04': [0x4562375896e53155, 0xa723f19ad741b0bd],
              'mid_01': [0x27ec16d33045329],
              'obj_kadan01': [0xfdf2b57a93037410]}
    models = {name: dict(subs=[dict(mesh_hash=h) for h in group])
              for name, group in hashes.items()}
    textures = {('model', 'grass'): (0x900e96f3b0da628c, 1, 1, b'leaf'),
                ('model', 'stone'): (0xd0f66cf7ec7bde34, 1, 1, b'rock')}
    return objects, models, textures


@unittest.skipUnless(san_detail, 'Requires NumPy')
class SanDetailTest(unittest.TestCase):
    """Exercise the full mesh generator on synthetic zone data."""

    @classmethod
    def setUpClass(cls):
        cls.stone, cls.grass = san_detail.geometry(*_source())

    def test_ground_and_clearance(self):
        counts = [0, 0, 0]
        for i, ((x, y, z), _, _, _) in enumerate(self.grass['verts']):
            if z > -10:
                ground = 2.1
                counts[0] += 1
                self.assertGreater(san_detail.lawn_clearance(x, z), 0)
            else:
                cx, ground = (-33.29, 1.886) if x < 0 else (34.94, 1.967)
                counts[1 if x < 0 else 2] += 1
                radius = math.hypot(x - cx, z + 30.77)
                self.assertGreater(radius, .30)
                self.assertLess(radius, 1.13)
            if i % 5 < 2:
                self.assertAlmostEqual(y, ground + .012)
            else:
                self.assertLess(y, ground)
                self.assertGreater(y, ground - .21)
        self.assertTrue(all(counts))

    def test_bevel_turn(self):
        verts = self.stone['verts']
        for i in range(0, 8, 2):
            self.assertEqual(verts[i + 1][0], verts[i + 8][0])
        self.assertLess(verts[0][0][2], -39.83)
        self.assertGreater(verts[6][0][2], -39.83)
        self.assertLess(verts[0][0][1], 2)
        self.assertGreater(verts[6][0][1], 2)

    def test_reject_unknown_mesh(self):
        objects, models, textures = _source()
        del models['mid_04']
        with self.assertRaises(ValueError):
            san_detail.geometry(objects, models, textures)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            game = pathlib.Path(temp) / 'game'
            pack = pathlib.Path(temp) / 'pack'
            with mock.patch.object(san_detail.zone, 'resolve_zone_dat',
                                   return_value='city') as resolve, \
                    mock.patch.object(san_detail.zone, 'load_zone_dat',
                                      return_value=(*_source(), None)):
                san_detail.build(game, pack)
            resolve.assert_called_once_with(str(game), 230)
            files = {p.relative_to(pack).as_posix() for p in pack.rglob('*')
                     if p.is_file()}
            self.assertEqual(files, {'pack.json', 'zones/230/zone.json',
                                     'zones/230/detail.glb'})
            folder = pack / 'zones' / '230'
            config = json.loads((folder / 'zone.json').read_text('utf-8'))
            self.assertEqual(config, dict(meshes=[dict(file='detail.glb',
                                                       space='ffxi')]))
            self.assertEqual((folder / 'detail.glb').read_bytes()[:4], b'glTF')
            for target in (pack, game / 'pack'):
                with self.assertRaises(ValueError):
                    san_detail.build(game, target)


if __name__ == '__main__':
    unittest.main()
