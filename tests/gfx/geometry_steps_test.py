"""Check the shop step curve and its separate tread and riser UVs."""

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import geometry_arch
    from pbr import geometry_steps
else:
    geometry_arch = geometry_steps = np = None

_SHOP = 0x3753288e05b05276


def _stairs(bend=.032):
    profile = [(0, 0), (-.2, 0), (-.2, 1), (-.4, 1), (-.4, 2)]
    faces = []
    for start in range(-6, 6, 2):
        for chart, (a, b) in enumerate(zip(profile, profile[1:])):
            corners = []
            for x in (start, start + 2):
                for v, (y, z) in enumerate((a, b)):
                    color = 0x80302010 + 0x102030 * v
                    corners.append([x, y, z + bend * x**2, 0, -1, 0,
                                    color, x, chart * 2 + v])
            faces.extend(np.array(corners)[[[0, 1, 2], [2, 1, 3]]])
    return np.array(faces)


def _turns(faces):
    base = faces[faces[..., 1] == 0]
    joints = np.linspace(-6, 6, 25)
    front = np.array([base[base[:, 0] == x, 2].min() for x in joints])
    return np.diff(np.arctan(np.diff(front) / np.diff(joints)))


@unittest.skipUnless(geometry_steps, 'Requires NumPy')
class ShopStepsTest(unittest.TestCase):
    """Keep both curved fronts joined and the doorstep fixed."""

    def test_curve(self):
        rows = _stairs()
        base = geometry_arch.architecture(rows, _SHOP)
        faces = geometry_steps.generate(rows, _SHOP)
        self.assertLess(abs(_turns(faces)).max(), .4 * abs(_turns(base)).max())
        self.assertTrue(np.all(_turns(faces) >= -1e-8))
        np.testing.assert_array_equal(faces[..., :2], base[..., :2])
        self.assertLessEqual(abs(faces[..., 2] - base[..., 2]).max(), .02)
        x, _, z = np.moveaxis(base[..., :3], -1, 0)
        fixed = (abs(x) == 6) | (z - .032 * x**2 >= 2)
        np.testing.assert_array_equal(faces[fixed, :3], base[fixed, :3])
        dot = np.sum(faces[..., 3:6] * base[..., 3:6], axis=2)
        self.assertGreater(dot.min(), .99)
        self.assertLess(dot.min(), .9999)
        np.testing.assert_allclose(np.linalg.norm(faces[..., 3:6], axis=2), 1)

    def test_seams(self):
        rows = _stairs()
        base = geometry_arch.architecture(rows, _SHOP)
        faces = geometry_steps.generate(rows, _SHOP)
        np.testing.assert_array_equal(faces[..., 6:], base[..., 6:])
        before = base[..., :3].reshape(-1, 3).astype(np.float32)
        after = faces[..., :3].reshape(-1, 3).astype(np.float32)
        positions = {}
        for old, new in zip(before, after):
            self.assertEqual(positions.setdefault(tuple(old), tuple(new)),
                             tuple(new))
        self.assertEqual(len(positions), len(set(positions.values())))

    def test_open_tread(self):
        rows = _stairs()
        missing = np.delete(rows, 10, axis=0)
        self.assertIsNone(geometry_steps.generate(missing, _SHOP))
        rows[10, 0, 2] += .001
        self.assertIsNone(geometry_steps.generate(rows, _SHOP))

    def test_decline(self):
        rows = _stairs()
        self.assertIsNone(geometry_steps.generate(rows, 0xbd449d8085ba9c9c))
        self.assertIsNone(geometry_steps.generate(rows[1:], _SHOP))
        self.assertIsNone(geometry_steps.generate(rows[:, :, :8], _SHOP))
        self.assertIsNone(geometry_steps.generate(_stairs(0), _SHOP))
        self.assertIsNone(geometry_steps.generate(_stairs(.1), _SHOP))
        for index, value in ((2, np.nan), (2, .1), (6, -1), (6, 1.5)):
            broken = rows.copy()
            broken[0, 0, index] = value
            self.assertIsNone(geometry_steps.generate(broken, _SHOP))


if __name__ == '__main__':
    unittest.main()
