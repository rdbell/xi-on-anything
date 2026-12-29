"""Verify extraction, filtering and the Metal geometry file layout."""

import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
else:
    geometry = np = None


def _sub():
    return dict(mesh_hash=0x3753288e05b05276, flags=0, tex_key='stone',
                verts=[((x, y, 0), (0, 0, -1), 0xff00ff77, (x, y))
                       for x, y in [(0, 0), (1, 0), (0, 1)]],
                tris=[(0, 1, 2), (2, 2, 1)])


@unittest.skipUnless(geometry, 'Requires NumPy and Pillow')
class GeometryTest(unittest.TestCase):

    def test_filter(self):
        sub = _sub()
        models = {'step': {'subs': [sub, dict(sub, flags=1),
                                    dict(sub, mesh_hash=0)]}}
        textures = {'stone': (0x02d13744ae384863,)}
        report, entries = geometry.inspect(235, models, textures, (), [])
        self.assertEqual(report['counts'], {'architecture': 1, 'excluded': 2})
        self.assertEqual(report['meshes'][0]['source'], 1)
        self.assertFalse(entries)
        for number, texture in [(87, textures), (235, {'stone': (1,)})]:
            report, entries = geometry.inspect(
                number, models, texture, ('architecture',), [])
            self.assertEqual(report['counts']['other'], 1)
            self.assertFalse(entries)

    def test_invalid_mesh(self):
        source = geometry.triangles(_sub())
        for index, value in [(0, np.inf), (0, -.03), (1, 1), (5, 0),
                             (6, -1), (6, .5), (7, 1.1)]:
            rows = source.copy()
            rows[0, 0, index] = value
            with self.subTest(index=index, value=value):
                with self.assertRaises(ValueError):
                    geometry.encode(source, rows)

    def test_incomplete_group(self):
        rows = geometry.triangles(_sub())
        blob = geometry.encode(rows, rows)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            key = geometry.geometry_arches.PAIRS[0]
            with self.assertRaisesRegex(ValueError, 'Incomplete assembly'):
                geometry.write_pack(directory, 235, {key: blob})
            self.assertFalse((directory / '235.xigeo').exists())

    def test_city_groups(self):
        rows = geometry.triangles(_sub())
        blob = geometry.encode(rows, rows)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for number, groups in (
                    (230, geometry.geometry_sandoria.GROUPS),
                    (238, geometry.geometry_windurst.WATERS_GROUPS),
                    (239, geometry.geometry_windurst.GROUPS)):
                for group in groups:
                    entries = dict.fromkeys(group, blob)
                    geometry.write_pack(directory, number, entries)
                    path = directory / f'{number}.xigeo'
                    good = path.read_bytes()
                    entries.pop(group[-1])
                    with self.assertRaisesRegex(ValueError, 'Incomplete'):
                        geometry.write_pack(directory, number, entries)
                    self.assertEqual(path.read_bytes(), good)
                    kind = geometry.classify(number, group[0], rows)
                    self.assertNotEqual(kind, geometry.classify(
                        235, group[0], rows))

    def test_file(self):
        rows = geometry.triangles(_sub())
        blob = geometry.encode(rows, rows)
        self.assertEqual(len(blob), 108)
        self.assertEqual(struct.unpack_from('<6fI2f', blob, 36),
                         tuple(rows[0, 1]))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            geometry.write_pack(directory, 235, {(8, 2): blob, (1, 3): blob})
            data = (directory / '235.xigeo').read_bytes()
            self.assertEqual(struct.unpack_from('<8sII', data),
                             (b'XIGEO001', 235, 2))
            self.assertEqual(struct.unpack_from('<QQI', data, 16), (1, 3, 1))
            self.assertEqual(struct.unpack_from('<QQI', data, 144), (8, 2, 1))
            self.assertEqual(data[164:], blob)
            with self.assertRaises(ValueError):
                geometry.write_pack(directory, 235, {})
            self.assertEqual((directory / '235.xigeo').read_bytes(), data)


if __name__ == '__main__':
    unittest.main()
