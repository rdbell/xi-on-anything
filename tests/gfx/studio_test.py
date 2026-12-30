"""Test the scene cache, replay route and comparison metrics without Metal."""

import math
import pathlib
import plistlib
import shlex
import struct
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from studio import capture  # pylint: disable=wrong-import-position
from studio import suite  # pylint: disable=wrong-import-position
from studio import zone  # pylint: disable=wrong-import-position


class StudioTest(unittest.TestCase):
    """Exercise the interchange between the Python tools and the viewer."""

    def test_route(self):
        rows = capture.route(capture.VIEWS, 'sunshine').splitlines()
        self.assertIn('--home', shlex.split(rows[0]))
        self.assertEqual(len(rows), 4)
        for row, (name, spec) in zip(rows[1:], capture.VIEWS.items()):
            args = shlex.split(row)
            self.assertEqual(args[args.index('--label') + 1], name)
            self.assertEqual(args[args.index('--zone') + 1], str(spec[0]))
            self.assertIn('--at=' + spec[1], args)

    def test_market_views(self):
        route = capture.route(capture.MARKETS, 'sunshine')
        rows = route.splitlines()[1:]
        self.assertEqual(len(rows), 5)
        self.assertEqual(capture.MARKETS['market'], capture.VIEWS['bastok'])
        for row, name in zip(rows, capture.MARKETS):
            args = shlex.split(row)
            self.assertEqual(args[args.index('--label') + 1], name)
            self.assertEqual(args[args.index('--zone') + 1], '235')
            self.assertEqual(args[args.index('--hour') + 1],
                             capture.MARKETS[name][2])

    def test_valkurm_views(self):
        rows = capture.route(capture.VALKURM, 'sunshine').splitlines()[1:]
        names = ('gate', 'wreck', 'ridge', 'shallows', 'hull', 'stockade')
        self.assertEqual(len(rows), len(names))
        for row, name in zip(rows, names):
            args = shlex.split(row)
            self.assertEqual(args[args.index('--label') + 1], name)
            self.assertEqual(args[args.index('--zone') + 1], '103')
            self.assertIn('--at=' + capture.VALKURM[name][1], args)
            self.assertEqual(args[args.index('--hour') + 1],
                             capture.VALKURM[name][2])

    def test_palm_views(self):
        rows = capture.route(capture.PALMS, 'sunshine').splitlines()[1:]
        self.assertEqual(len(rows), 7)
        self.assertTrue(all('--zone 103' in row for row in rows[:-1]))
        self.assertIn('--zone 39', rows[-1])
        self.assertEqual(capture.PALMS['grove'][1], capture.PALMS['night'][1])
        self.assertNotEqual(capture.PALMS['grove'][2],
                            capture.PALMS['night'][2])

    def test_materials_and_instances(self):
        vertex = ((1, 2, 3), (0, -1, 0), 0xffffffff, (0, 0))
        mesh = dict(tex_key='leaf', verts=[vertex] * 3,
                    tris=[(0, 1, 2)], mesh_hash=0xffffffffffffffff)
        models = {'tree': {'subs': [dict(mesh, flags=0x8000),
                                    dict(mesh, flags=0x2000)]}}
        textures = {'leaf': (99, 1, 1, bytes([1, 2, 3, 4]))}
        matrix = zone.zones.mdl.mat4_id()
        objects = [dict(name='tree', mode=mode, world=matrix)
                   for mode in (0, 1)]
        with mock.patch.object(zone.zones, 'load_zone_dat',
                               return_value=(objects, models, textures, [])):
            data = zone.cache(104, 'test', '0,0,0,0,0')
        data = plistlib.loads(plistlib.dumps(data, fmt=plistlib.FMT_BINARY))
        self.assertEqual(data['opaque'], 2)
        self.assertEqual(len(data['buffers']), 2)
        self.assertEqual(len(data['textures']), 1)
        self.assertEqual(data['textures'][0]['levels'], [bytes([3, 2, 1, 4])])
        self.assertEqual(len(data['placements']), 128)
        self.assertEqual(len(data['items']), 4 * 88)
        draws = list(struct.iter_unpack('<QQ5I16s4xQ6f', data['items']))
        self.assertEqual([d[6] for d in draws], [2, 10, 1, 9])
        self.assertEqual([d[5] for d in draws], [0, 1, 0, 1])
        self.assertEqual([d[0] for d in draws], [2, 2, 1, 1])
        self.assertEqual(draws[0][8], mesh['mesh_hash'])

    def test_placement_mode(self):
        record = bytearray(132)
        record[4] = 1
        for name, byte, mode in ((b'bar', 1, 0), (b'_leaf', 1, 1),
                                 (b'_fern', 0, 1), (b'rock', 0, 0)):
            with self.subTest(name=name):
                record[32:48] = bytes(c ^ 0x55 for c in name.ljust(16))
                record[32 + 71] = byte
                objects, _ = zone.zones.parse_mzb(record)
                self.assertEqual(objects[0]['mode'], mode)
        self.assertEqual(zone.zones.parse_mzb(record[:-1])[0], [])

    def test_render_placement_keeps_rotation_and_scale(self):
        # Jeuno streets have unrotated matrices in the collision block.
        collision = 32 + 100
        matrix = collision + 32
        record = bytearray(matrix + 192)
        struct.pack_into('<II', record, 4, 1, collision)
        struct.pack_into('<9f', record, 48, 10, 2, 4, 0, math.pi / 2, 0,
                         -2, 1, 3)
        struct.pack_into('<II', record, collision + 20, matrix, 1)
        struct.pack_into('<16f', record, matrix, 1, 0, 0, 0, 0, 1, 0, 0,
                         0, 0, 1, 0, 10, 2, 4, 1)
        objects, _ = zone.zones.parse_mzb(record)
        world = objects[0]['world']
        point = zone.zones.row_xform_pt(world, (1, 1, 1))
        for value, expected in zip(point, (13, 3, 6)):
            self.assertAlmostEqual(value, expected, places=5)
        self.assertAlmostEqual(zone.zones.mat3_det(world), -6)

    def test_compare_counts_pixels_once(self):
        with tempfile.TemporaryDirectory() as root:
            first = pathlib.Path(root) / 'a.png'
            second = pathlib.Path(root) / 'b.png'
            picture = Image.new('RGB', (2, 1))
            picture.save(first)
            picture.putpixel((0, 0), (8, 0, 0))
            picture.putpixel((1, 0), (9, 13, 0))
            picture.save(second)
            self.assertEqual(suite.compare(first, second, None), (5, 50))
            self.assertEqual(suite.compare(first, first, None), (0, 0))
            picture.resize((1, 1)).save(second)
            with self.assertRaises(ValueError):
                suite.compare(first, second, None)


if __name__ == '__main__':
    unittest.main()
