"""Check Windurst's earth banks at joints, borders and grass layers."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_banks
else:
    geometry = geometry_banks = np = None

_GRASS = 0x1234


def _sub(points, normals, uvs, faces, mesh, sheet='bank', flags=0):
    verts = [(tuple(p), tuple(n), 0x80808080, tuple(t))
             for p, n, t in zip(points, normals, uvs)]
    return dict(verts=verts, tris=faces, mesh_hash=mesh, flags=flags,
                tex_key=('model', sheet))


def _wall(angles, mesh, shift=0.):
    """Build part of a round tower, three rows high, facing outward."""
    points, normals, uvs = [], [], []
    for i, angle in enumerate(np.radians(angles)):
        out = np.array([np.sin(angle), 0, np.cos(angle)])
        for row in range(4):
            points.append(8 * out + [0, -3 * row, 0])
            normals.append(out)
            uvs.append((i / 4 + shift, 1 - row / 3))
    faces = []
    for i in range(len(angles) - 1):
        for row in range(3):
            a = 4 * i + row
            faces += [(a, a + 4, a + 1), (a + 1, a + 4, a + 5)]
    return _sub(points, normals, uvs, faces, mesh)


def _place(name, angle=0.):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return dict(name=name, world=[c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0,
                                  0, 0, 0, 1])


def _zone():
    left, right = _wall([0, 30, 60, 90], 1), _wall([90, 120, 150], 2, .3)
    # Grass covers one face of the right tile. Ground meets the left foot.
    grass = dict(right, tris=right['tris'][8:9], mesh_hash=3, flags=0x8000,
                 tex_key=('model', 'grass'))
    foot = [left['verts'][i][0] for i in (0, 4, 8, 12)]
    ground = _sub([*foot, (0, 0, 0)], [(0, -1, 0)] * 5, [(0, 0)] * 5,
                  [(i + 1, i, 4) for i in range(3)], 4, 'grass')
    paint = np.zeros((32, 64, 4), np.uint8)
    paint[..., :3] = 90 + 60 * (np.arange(32)[:, None, None] // 6 % 2)
    models = dict(left=dict(subs=[left, ground]),
                  right=dict(subs=[right, grass]))
    textures = {('model', 'bank'): (geometry_banks.TEXTURE, 64, 32,
                                    paint.tobytes()),
                ('model', 'grass'): (_GRASS, 4, 4, bytes(64))}
    return [_place('left'), _place('right')], models, textures


def _generate(zone):
    result = geometry_banks.generate(*zone, geometry.triangles)
    return {key[0]: value for key, value in result.items()}


def _open(faces):
    """List the edges with no partner, rounded across tile joints."""
    points = np.round(faces[..., :3], 5) + 0.
    edges = collections.Counter(
        frozenset((tuple(a), tuple(b))) for tri in points
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    return {edge for edge, count in edges.items() if count != 2}


@unittest.skipUnless(geometry_banks, 'Requires NumPy and Pillow')
class BanksTest(unittest.TestCase):

    def test_joint_and_borders(self):
        result = _generate(_zone())
        self.assertEqual(set(result), {1, 2})
        rows = np.concatenate([result[i][0] for i in (1, 2)])
        faces = np.concatenate([result[i][1] for i in (1, 2)])
        # The joint closes and every outer border keeps its two points.
        self.assertEqual(_open(faces), _open(rows))
        for source, refined in result.values():
            self.assertGreater(len(refined), 5 * len(source))
            data = geometry.encode(source, refined, geometry_banks.PADDING)
            self.assertEqual(len(data), 108 * len(refined))
            for i in (0, 1):
                bound = (np.min, np.max)[i]
                self.assertEqual(bound(refined[..., 1]), bound(source[..., 1]))

    def test_rounds_without_folding(self):
        faces = _generate(_zone())[1][1]
        a, b, c = np.moveaxis(faces[..., :3], 1, 0)
        out = (a + b + c) * [1, 0, 1]
        self.assertTrue(((np.cross(a - b, c - a) * out).sum(1) > 0).all())
        radius = np.linalg.norm(faces[..., [0, 2]], axis=2)
        chord = 8 * np.cos(np.radians(15))
        middle = abs(faces[..., 1] + 4.5) < .8
        self.assertGreater(radius[middle].mean(), chord + .05)
        self.assertLess(radius.max(), 8.2)

    def test_keeps_covered_face(self):
        source, faces = _generate(_zone())[2]
        covered = source[8]
        self.assertTrue((faces[..., :3] == covered[:, :3]).all((1, 2)).any())
        zone = _zone()
        zone[1]['right']['subs'].pop()
        self.assertGreater(len(_generate(zone)[2][1]), len(faces))

    def test_follows_ground_normals(self):
        zone = _zone()
        for sub in zone[1]['left']['subs']:
            for i in range(0, len(sub['verts']), 4):
                p, n, color, uv = sub['verts'][i]
                n = tuple(np.array([n[0], -.4, n[2]]) / np.sqrt(1.16))
                if sub['tex_key'][1] == 'grass':
                    n = zone[1]['left']['subs'][0]['verts'][0][1]
                sub['verts'][i] = p, n, color, uv
        faces = _generate(zone)[1][1].reshape(-1, 9)
        corner = zone[1]['left']['subs'][0]['verts'][0]
        near = np.linalg.norm(faces[:, :3] - corner[0], axis=1) < 1e-6
        self.assertTrue(near.any())
        np.testing.assert_allclose(faces[near, 3:6],
                                   np.tile(corner[1], (near.sum(), 1)),
                                   atol=1e-6)

    def test_repeated_tile_leads(self):
        objects, models, textures = _zone()
        models = dict(left=models['left'], right=dict(
            subs=[_wall([90, 135, 180], 2, .3)]))
        # The second copy meets nothing, so its neighbours cannot agree.
        zone = objects + [_place('right', 180)], models, textures
        result = _generate(zone)
        faces = np.concatenate([result[i][1] for i in (1, 2)])
        rows = np.concatenate([result[i][0] for i in (1, 2)])
        self.assertEqual(_open(faces), _open(rows))

    def test_sharp_corner_stays_straight(self):
        zone = _zone()
        wall = zone[1]['right']['subs'][0]
        roof = _sub([wall['verts'][i][0] for i in (3, 7, 11)] + [(0, -9, 0)],
                    [(0, -1, 0)] * 4, [(0, 0), (.3, 0), (.6, 0), (.3, .5)],
                    [(3, 1, 0), (3, 2, 1)], 5)
        zone[1]['right']['subs'].append(roof)
        _, faces = _generate(zone)[2]
        rim = np.unique(faces[faces[..., 1] == -9][:, :3], axis=0)
        self.assertEqual(len(rim), 3)

    def test_ignores_other_sheets(self):
        objects, models, textures = _zone()
        self.assertEqual(geometry_banks.generate(
            objects, models, textures, geometry.triangles, 0x99), {})

    def test_flat_paint_adds_no_ledges(self):
        paint = np.full((16, 32, 4), 120, np.uint8)
        self.assertFalse(geometry_banks.height(paint).any())


if __name__ == '__main__':
    unittest.main()
