"""Check San d'Oria arch profiles across UV seams and mirrored gates."""

import collections
import importlib.util
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_arcade
else:
    geometry = geometry_arcade = np = None

_TERRACE = 0x6bdb8ed7d9c2646a
_GATE = 0xe2b1409d9de53249
_RIBS = 0xbbd427f835aae0e1
_VAULT = 0x3a1f6b96284eda46


def _mirror(faces, axis, center=0):
    other = faces[:, ::-1].copy()
    other[..., axis] = 2 * center - other[..., axis]
    other[..., 3 + axis] *= -1
    return np.concatenate((faces, other))


def _vertex(x, y, z, t):
    return [x, y, z, 0, 1, 0, 0xff00ff00 if t else 0xffff0000, t, z]


def _gate():
    points = []
    for x in (-1.2, 0):
        points.extend((_vertex(x, -2.8, 3, 0), _vertex(x, -4.6, 1.5, 1)))
    points.append(_vertex(-1.2, -4.6, 3, 1))
    faces = np.array(points)[[[0, 2, 1], [2, 3, 1], [0, 1, 4]]]
    faces[2, :, 7] += 2
    return _mirror(faces, 2)


def _terrace():
    points = []
    for z, outer in [(19.98, False), (21.37, False), (21.37, True),
                     (19.98, True)]:
        points.extend((_vertex(23.79 if outer else 22.99, -1.8, z, 0),
                       _vertex(21.59 if outer else 21.49,
                               -4.6 if outer else -3.8, z, 1)))
    indices = np.array([[0, 2, 1], [2, 3, 1]])
    faces = np.array(points)[np.concatenate([indices + i for i in (0, 2, 4)])]
    return _mirror(faces, 0, 19.99)


def _band(sections):
    points = []
    for z, inset in sections:
        points.extend((_vertex(3 - inset, -1.802, z, 0),
                       _vertex(1.51, -3.754 + inset, z, 1)))
    indices = np.array([[0, 2, 1], [2, 3, 1]])
    strip = np.concatenate([indices + 2 * i for i in range(len(sections) - 1)])
    return _mirror(np.array(points)[strip], 0)


def _ribs():
    parts = []
    for z in (2, 8, 14, 20, 26):
        rib = _band([(z, 0), (z, .3), (z + 1, .3), (z + 1, 0)])
        crown = np.array([_vertex(x, -3.454, depth, 1)
                          for x in (1.51, -1.51) for depth in (z, z + 1)])
        rib = np.concatenate((rib, crown[[[0, 1, 2], [2, 1, 3]]]))
        if z == 26:
            rib[..., [0, 2]] = rib[..., [2, 0]] * [1, -1]
        parts.append(rib)
    return np.concatenate(parts)


def _boundary(rows):
    points = rows[..., :3].astype(np.float32)
    edges = collections.Counter(
        (tuple(a), tuple(b)) for tri in points
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    reverse = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    return edges - reverse


@unittest.skipUnless(geometry_arcade, 'Requires NumPy and Pillow')
class ArcadeTest(unittest.TestCase):

    def test_mirrored_gate(self):
        source = _gate()
        faces = geometry_arcade.generate(source, _GATE)
        self.assertEqual(_boundary(_mirror(source, 0)),
                         _boundary(_mirror(faces, 0)))
        seam = faces[(faces[..., 0] == -1.2) & (faces[..., 2] > 1.5) &
                     (faces[..., 2] < 3)]
        self.assertGreater(len(seam), 0)
        self.assertTrue((seam[:, 1] < -2.8 - 1.2 * (3 - seam[:, 2])).all())
        self.assertEqual(set(seam[:, 7] // 2), {0, 1})
        middle = seam[seam[:, 7] % 2 == .5]
        self.assertEqual(set(middle[:, 6]), {0xff808000})
        self.assertEqual(len(np.unique(middle[:, :3], axis=0)), 1)

    def test_terrace(self):
        source = _terrace()
        faces = geometry_arcade.generate(source, _TERRACE)
        self.assertGreater(len(faces), len(source))
        self.assertEqual(_boundary(faces), _boundary(source))
        self.assertTrue(set(map(tuple, source.reshape(-1, 9))).issubset(
            set(map(tuple, faces.reshape(-1, 9)))))
        rear = faces[faces[..., 2] < 20]
        self.assertTrue((rear[:, 7] % 1 == 0).all())
        reverse = geometry_arcade.generate(source[::-1], _TERRACE)
        self.assertEqual(set(map(tuple, faces.reshape(-1, 9))),
                         set(map(tuple, reverse.reshape(-1, 9))))

    def test_tunnel(self):
        vault = _band([(4 * i, 0) for i in range(10)])
        ribs = _ribs()
        ceiling = geometry_arcade.generate(vault, _VAULT)
        trim = geometry_arcade.generate(ribs, _RIBS)
        self.assertEqual(_boundary(ceiling), _boundary(vault))
        for rows, faces in ((vault, ceiling), (ribs, trim)):
            self.assertTrue(geometry.encode(rows, faces))
            self.assertTrue(set(map(tuple, rows.reshape(-1, 9))).issubset(
                set(map(tuple, faces.reshape(-1, 9)))))
            middle = faces[faces[..., 7] == .5]
            self.assertGreater(len(middle), 0)
            self.assertTrue((middle[:, 1] < -2.84).all())
        turned = trim[(trim[..., 0] > 25) & (trim[..., 7] == .5)]
        self.assertGreater(len(turned), 0)
        self.assertTrue((abs(turned[:, 2]) > 2.26).all())

    def test_broken_tunnel(self):
        for source, mesh in ((_ribs(), _RIBS),
                             (_band([(4 * i, 0) for i in range(10)]), _VAULT)):
            self.assertIsNone(geometry_arcade.generate(source[1:], mesh))
            source[0, 1, 0] += .1
            self.assertIsNone(geometry_arcade.generate(source, mesh))

    def test_pack_requires_both_tunnel_meshes(self):
        with tempfile.TemporaryDirectory() as temp:
            for key in geometry_arcade.GROUPS[0]:
                with self.assertRaisesRegex(ValueError, 'Incomplete assembly'):
                    geometry.write_pack(pathlib.Path(temp), 230, {key: b''})

    def test_decline(self):
        source = _gate()
        self.assertIsNone(geometry_arcade.generate(source, 0))
        self.assertIsNone(geometry_arcade.generate(source[:-1], _GATE))
        for index, value in [(0, -.9), (1, np.nan), (6, -1), (6, 1.25)]:
            broken = source.copy()
            broken[0, 0, index] = value
            self.assertIsNone(geometry_arcade.generate(broken, _GATE))


if __name__ == '__main__':
    unittest.main()
