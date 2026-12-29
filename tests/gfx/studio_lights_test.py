"""Check lamp reports against synthetic client captures without Metal."""

import contextlib
import io
import json
import pathlib
import plistlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from studio import lights  # pylint: disable=wrong-import-position


def lamp(x, y=2, z=3, radius=6):
    return struct.pack('<16f', x, y, z, radius, 1, .6, .3, 0, 0, 0, 0, 0,
                       0, 0, .25, 0)


def capture(cluster, width=200):
    """Look down +X with the eye at (10, 2, 3). Clip at 1 and 3 units."""
    view = (0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, 0, 3, 2, 10, 1)
    proj = (1, 0, 0, 0, 0, 2, 0, 0, 0, 0, -1.5, -1, 0, 0, -1.5, 0)
    vp = (0, 0, 1.5, 1, 0, -2, 0, 0, -1, 0, 0, 0, 3, 4, -16.5, -10)
    world = struct.pack('<48f6I2fIf2i', *view, *proj, *vp, 0, 0, width, 100,
                        0, 0x3f800000, .005, .01, 2, 96, 0, 0)
    return dict(version=1, world=world, cluster=cluster, lights=lamp(11),
                lamps=b'', reference=bytes(200 * 100 * 4))


class StudioLightsTest(unittest.TestCase):
    """Check layout, clip planes, shader falloff and client image formats."""

    def test_projection(self):
        scene = capture(lamp(12, 2.5, 2))
        report = lights.inspect(scene)
        self.assertEqual(report['eye'], (10, 2, 3))
        self.assertEqual(len(report['lights']), 1)
        row = report['lights'][0]
        self.assertAlmostEqual(row['center'][0], 150.5)
        self.assertAlmostEqual(row['center'][1], 75.5)
        self.assertEqual(row['radius'], (300, 300))
        self.assertAlmostEqual(row['weight_at_2'], (1 - 1 / 81)**2)

    def test_clip_planes(self):
        cluster = (lamp(9) + lamp(10) + lamp(10.5) + lamp(14) +
                   lamp(12, z=6) + lamp(12, y=4))
        rows = lights.inspect(capture(cluster))['lights']
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row['center'] is None for row in rows))

    def test_filter_preserves_indices(self):
        scene = capture(lamp(13) + lamp(12) + lamp(11, radius=2))
        report = lights.inspect(scene, near=2)
        self.assertEqual(report['counts'], dict(cluster=3, lamps=0, lights=1))
        self.assertEqual([row['index'] for row in report['lights']], [2, 1])
        self.assertEqual(report['lights'][0]['weight_at_2'], 0)
        self.assertFalse(lights.inspect(scene, 'lamps')['lights'])
        rows = lights.inspect(scene, 'lights')['lights']
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['distance'], 1)
        self.assertNotIn('weight_at_2', row)

    def test_mesh_offset(self):
        scene = capture(lamp(12))
        matrix = (0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 12, 2, 3, 1)
        scene['instances'] = bytes(256) + struct.pack('<16f192x', *matrix)
        scene['items'] = struct.pack('<QQ5I16s4xQ6f', 1, 2, 0, 1, 4, 1, 0,
                                     b'', 123, 1, -.5, 0, 1, 1, 1)
        rows = lights.inspect(scene, mesh=123)['lights']
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['mesh']['offset'], (0, -.5, -1))
        self.assertAlmostEqual(row['mesh']['center'][0], 150.5)
        self.assertAlmostEqual(row['mesh']['center'][1], 25.5)
        self.assertNotIn('mesh', lights.inspect(scene, mesh=321)['lights'][0])
        scene['cluster'] = lamp(12, radius=1)
        self.assertNotIn('mesh', lights.inspect(scene, mesh=123)['lights'][0])
        scene['instances'] = bytes(256)
        with self.assertRaises(ValueError):
            lights.inspect(scene, mesh=123)

    def test_invalid_scene(self):
        for scene in (dict(version=1), capture(b'', 8193), capture(b'!'),
                      capture(lamp(12) * 257), capture(lamp(float('nan'))),
                      capture(lamp(12, radius=0))):
            with self.assertRaises(ValueError):
                lights.inspect(scene)

    def test_reference(self):
        bgra = bytes((10, 20, 30, 0))
        half = struct.pack('<4e', -.5, .5, 1.5, 0)
        for raw, rgb in ((bgra, (30, 20, 10)), (half, (0, 128, 255))):
            image = lights.reference(dict(reference=raw), (1, 1))
            self.assertEqual(image.getpixel((0, 0)), rgb)
        with self.assertRaises(ValueError):
            lights.reference(dict(reference=half), (5, 1))

    def test_command(self):
        scene = capture(lamp(12))
        with tempfile.TemporaryDirectory() as root:
            source = pathlib.Path(root) / 'scene.xiscene'
            png = pathlib.Path(root) / 'overlay.png'
            source.write_bytes(plistlib.dumps(scene, fmt=plistlib.FMT_BINARY))
            argv = ['lights.py', str(source), '--json', '--png', str(png)]
            with mock.patch.object(sys, 'argv', argv):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    lights.main()
            report = json.loads(output.getvalue())
            self.assertEqual(report['size'], [200, 100])
            with Image.open(png) as image:
                self.assertEqual(image.size, (200, 100))
                self.assertIsNotNone(image.crop((94, 44, 107, 57)).getbbox())
            with self.assertRaises(FileExistsError):
                lights.overlay(scene, report, png)
            with self.assertRaises(ValueError):
                lights.overlay(scene, report, source)


if __name__ == '__main__':
    unittest.main()
