"""Check prop matching and assembly of local trial packs."""

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from studio import cook
    from studio import props
else:
    cook = np = props = None


def _rows():
    points = [(0, 0), (1, 0), (1, 1), (0, 1)]
    corners = np.array([[x, 0, z, 0, -1, 0, 255, x, z] for x, z in points],
                       dtype=float)
    return corners[[[0, 1, 2], [2, 3, 0]]]


@unittest.skipUnless(cook, 'Requires NumPy and Pillow')
class PropTest(unittest.TestCase):

    def test_material_variants(self):
        original = _rows()
        other = np.roll(original[::-1], 1, axis=1)
        other[..., :3] += .000008
        other[..., 6] = 1234
        other[..., 7:] *= .5
        self.assertTrue(props.matches(original, other))
        self.assertFalse(props.matches(original, other[:, ::-1]))
        other[0, 0, 3] += .001
        self.assertFalse(props.matches(original, other))

    def test_reject_duplicate_faces_and_wrong_diagonal(self):
        rows = _rows()
        self.assertFalse(props.matches(rows, rows[[0, 0]]))
        data = rows.copy()
        data[0, 2] = rows[1, 1]
        data[1, 2] = rows[0, 1]
        self.assertFalse(props.matches(rows, data))

    def test_complete_assembly_only(self):
        a = ((1, 2), _rows())
        b = ((3, 4), _rows())
        self.assertIsNone(props.reconstruct('obj_taru', [a, b], [a]))
        broken = (b[0], b[1][:, ::-1])
        self.assertIsNone(props.reconstruct('obj_taru', [a, b], [a, broken]))

    def test_merge_uses_new_directory_and_preserves_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            before, trial = base / 'before', base / 'trial'
            a = {(1, 2): bytes(108)}
            b = {(1, 3): bytes([1]) * 108}
            cook.geometry.write_pack(before, 80, a)
            cook.geometry.write_pack(trial, 80, b)
            path = base / 'profile.json'
            spec = dict(geometry='before', packs=[], settings=dict(SKY=0))
            path.write_text(json.dumps(dict(HD=spec)), encoding='utf-8')
            output = cook.prepare(path, base)
            configs = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(configs['Trial']['settings'], spec['settings'])
            for folder, expect in [(before, a), (trial, b),
                                   (base / 'geometry', {**a, **b})]:
                entries = cook.study.entries(folder / '80.xigeo', 80,
                                             payload=True)
                self.assertEqual(entries, expect)
            with self.assertRaisesRegex(ValueError, 'Duplicate geometry'):
                cook.combine([trial, trial], base / 'duplicate')
            with self.assertRaisesRegex(ValueError, 'new combined'):
                cook.combine([trial], before)

    def test_corrupt_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / '80.xigeo'
            for key, count, payload in [((0, 2), 1, bytes(108)),
                                        ((1, 2), 0, b''),
                                        ((1, 2), 2, bytes(108)),
                                        ((1, 2), 65537, b'')]:
                data = struct.pack('<8sIIQQI', b'XIGEO001', 80, 1, *key, count)
                path.write_bytes(data + payload)
                with self.assertRaises(ValueError):
                    cook.study.entries(path, 80, payload=True)


if __name__ == '__main__':
    unittest.main()
