"""Check static and morphing MMB layouts without a game installation."""

import pathlib
import struct
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'pbr'))
import pbr_zone_export as zone  # pylint: disable=wrong-import-position


def _model(kind, *groups):
    data = bytearray(96)
    data[4] = kind
    struct.pack_into('<16sI', data, 16, b'branch', 1)
    struct.pack_into('<II', data, 60, 64, len(groups))
    for i, indices in enumerate(groups):
        label = f'leaf{i}'.encode()
        data.extend(struct.pack('<8s8sHH', b'model', label, 4, 0x2000))
        for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
            data.extend(struct.pack('<3f', x, y, 2))
            if kind == 2:
                data.extend(struct.pack('<3f', -3, 4, 5))
            data.extend(struct.pack('<3fI2f', 0, 0, 1, 0x12345678, x, y))
        data.extend(struct.pack(f'<I{len(indices)}H', len(indices), *indices))
        data.extend(bytes(-len(data) % 4))
    return data


class ZoneLayoutTest(unittest.TestCase):
    """Check index order, alignment, hash coverage and manifest selection."""

    def test_static_hash_includes_degenerates(self):
        strip = (0, 1, 2, 3, 3, 2, 1, 0)
        data = _model(1, strip)
        sub, = zone.parse_mmb(data)['subs']
        self.assertEqual(sub['stride'], 36)
        self.assertEqual(sub['tris'],
                         [(0, 1, 2), (1, 3, 2), (3, 2, 1), (2, 0, 1)])
        raw = data[116:]
        expanded = b''.join(raw[i * 36:(i + 1) * 36] for i in strip)
        expected = zone.mdl.fnv1a(struct.pack('<II', 5, 6) + expanded)
        self.assertEqual(sub['mesh_hash'], expected)

    def test_morph_uses_triangle_lists_and_skips_motion(self):
        data = _model(2, (0, 1, 2), (0, 1, 2, 1, 3, 2))
        first, second = zone.parse_mmb(data)['subs']
        self.assertEqual(first['tris'], [(0, 1, 2)])
        self.assertEqual(second['tris'], [(0, 1, 2), (1, 3, 2)])
        self.assertEqual(second['tex_key'], ('model', 'leaf1'))
        self.assertEqual(second['flags'], 0x2000)
        self.assertEqual(second['verts'][2],
                         ((0, 1, 2), (0, 0, 1), 0x12345678, (0, 1)))
        self.assertEqual(second['stride'], 48)
        self.assertEqual(second['mesh_hash'], 0)

    def test_morph_is_standalone_only(self):
        models = {'rock': zone.parse_mmb(_model(1, (0, 1, 2))),
                  'tree': zone.parse_mmb(_model(2, (0, 1, 2)))}
        world = zone.make_trs_row(10, 0, 0, 0, 0, 0, 1, 1, 1)
        objects = [{'index': i, 'name': name, 'world': world}
                   for i, name in enumerate(models)]
        prims, hashes = zone.build_export_prims(objects, models, {}, 0, False)
        self.assertEqual(hashes, [models['rock']['subs'][0]['mesh_hash']])
        self.assertEqual(prims[0]['extras']['mesh_hash'], f'{hashes[0]:016x}')
        self.assertTrue(prims[1]['extras']['rest_pose'])
        self.assertNotIn('mesh_hash', prims[1]['extras'])
        self.assertEqual(prims[1]['verts'][0][0], (10, 0, 2))
        selected = zone.filter_objects(objects, models, None, None,
                                       replacement=True)
        self.assertEqual(selected, [objects[0]])

    def test_incomplete_or_unknown_records(self):
        data = _model(2, (0, 1, 2))
        table = data[:64]
        struct.pack_into('<I', table, 32, 2)
        for bad in (table, data[:-3], _model(9, (0, 1, 2)),
                    _model(1, (0, 1, 4)), _model(2, (0, 1, 2, 3))):
            self.assertEqual(zone.parse_mmb(bad)['subs'], [])


if __name__ == '__main__':
    unittest.main()
