"""Check the Jeuno flower beds, placement transforms and pack isolation."""

import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_gardens as gardens  # pylint: disable=wrong-import-position


def _source(number):
    bindings = {
        '_ju_w03_h': (0xd8c7924ddc12bcbe, 'ju_w03c'),
        '_ju_w01_h': (0xa5adce6d84f944ba, 'ju_w01c'),
        '_ju_w011_h': (0x8c508aa62de8537e, 'ju_w01c'),
        '_ju_w11a_h': (0x0ed558c28deae067, 'ju_w11c'),
        '_ju_w11b_h': (0x881c71a5f35acf1c, 'ju_w11c'),
        '_ju_w05_h': (0xf44673d33f3bdcfd, 'ju_w05c'),
        '_ju_w05c_h': (0x6919d534715504df, 'ju_w05c'),
    }
    names = {243: ['_ju_w05_h', '_ju_w05c_h'],
             244: ['_ju_w03_h', '_ju_w01_h'],
             245: ['_ju_w03_h', '_ju_w01_h', '_ju_w011_h',
                   '_ju_w11a_h', '_ju_w11b_h'],
             246: ['_ju_w03_h']}
    models = {}
    objects = []
    for i, name in enumerate(names[number]):
        key, sheet = bindings[name]
        sub = dict(mesh_hash=key, tex_key=('model', sheet), flags=0x2000)
        models[name] = dict(subs=[sub])
        objects.append(dict(name=name, index=i, pos=(i * 5, 0, 0),
                            rot=(0, 0, 0), scale=(1, 1, 1)))
    return objects, models, {}, []


def _points(mesh):
    return np.array([v[0] for v in mesh.verts], dtype=np.float32)


def _centers(mesh):
    # Both layers of an urn rose share the same center.
    pollen = [p for p, _, _, uv in mesh.verts
              if uv in ((.625, .5), (.875, .5))]
    return np.unique(pollen, axis=0)


class JeunoGardensTest(unittest.TestCase):
    """Use synthetic placements and the production mesh writer."""

    def test_beds_fit_original_shrubs(self):
        for name, half in (('_ju_w05_h', .515), ('_ju_w05c_h', 1.193)):
            hedge = _points(gardens.planting(name, 41))
            self.assertLess(abs(hedge[:, 0]).max(), half + .15)
            self.assertLess(abs(hedge[:, 2]).max(), .45)
            self.assertGreater(hedge[:, 1].min(), -.86)
            self.assertLess(hedge[:, 1].min(), -.553)
        box = _points(gardens.planting('_ju_w03_h', 22))
        self.assertLess(abs(box[:, 0]).max(), 1.8)
        self.assertLess(abs(box[:, 2]).max(), .7)
        self.assertLess(box[:, 1].max(), -.7)
        self.assertGreater(box[:, 1].min(), -1.7)

    def test_blooms_follow_the_crowns(self):
        box = gardens.planting('_ju_w03_h', 25)
        pollen = _centers(box)
        self.assertEqual(len(pollen), 24)
        pollen[:, 0] -= 1.02 * np.rint(pollen[:, 0] / 1.02)
        pollen[:, 1] += .995
        distance = np.linalg.norm(pollen, axis=1)
        self.assertLess(distance.max(), .59)
        self.assertGreater(distance.min(), .35)
        for name in ('_ju_w01_h', '_ju_w011_h'):
            urn = gardens.planting(name, 25)
            self.assertEqual(len(_centers(urn)), 12)
            points = _points(urn)
            self.assertGreater(points[:, 1].min(), -1.79)
            faces = np.array(urn.tris)
            petals = np.array([uv[0] > .5 for _, _, _, uv in urn.verts])
            blooms = points[faces[petals[faces].all(1)]]
            edges = np.roll(blooms, 1, axis=1) - blooms
            self.assertLess(np.linalg.norm(edges, axis=2).max(), .07)

    def test_blooms_meet_tapered_stems(self):
        for name in ('_ju_w01_h', '_ju_w03_h', '_ju_w11a_h', '_ju_w05c_h'):
            with self.subTest(name=name):
                mesh = gardens.planting(name, 25)
                points = [p for p, _, _, uv in mesh.verts if .25 < uv[0] < .5]
                stems = np.reshape(points, (-1, 4, 3))
                centers = _centers(mesh)
                self.assertGreater(len(centers), 0)
                self.assertEqual(len(stems), 2 * len(centers))
                a, b, c, d = stems.transpose(1, 0, 2)
                self.assertTrue((np.linalg.norm(c - d, axis=1) <
                                 np.linalg.norm(b - a, axis=1)).all())
                tips = (c + d) / 2
                distance = np.linalg.norm(tips[:, None] - centers, axis=2)
                self.assertTrue((distance.min(1) < 1e-6).all())
                self.assertTrue(((distance < 1e-6).sum(0) == 2).all())

    def test_petals_rise_and_curl_at_the_rim(self):
        basket = gardens.planting('_ju_w11a_h', 17)
        points, _, _, uv = map(np.array, zip(*basket.verts))
        stems = points[(uv[:, 0] > .25) & (uv[:, 0] < .5)]
        stems = np.reshape(stems, (-1, 4, 3))[::2]
        axes = stems[:, 2:].mean(1) - stems[:, :2].mean(1)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        petals = uv[:, 0] > .5
        centers = np.flatnonzero((uv[petals, 1] == .5) &
                                 np.isin(uv[petals, 0], [.625, .875]))
        groups = np.split(points[petals], centers[1:])
        self.assertEqual(len(groups), 6)
        self.assertEqual(set(uv[petals, 0][centers]), {.625, .875})
        for axis, group in zip(axes, groups):
            offsets = group[1:] - group[0]
            heights = offsets @ axis
            self.assertGreater(heights.min(), 0)
            self.assertGreater(np.ptp(heights), .015)

    def test_baskets_share_window_origin(self):
        left = _points(gardens.planting('_ju_w11a_h', 17))
        right = _points(gardens.planting('_ju_w11b_h', 17))
        np.testing.assert_allclose(right - [2.79, 0, 0], left, atol=1e-6)
        self.assertLess(left[:, 2].max(), -.6)
        self.assertLess(left[:, 1].min(), 0)
        self.assertGreater(left[:, 1].max(), .5)

    def test_mirrored_and_scaled_placement(self):
        objects, models, _, _ = _source(246)
        objects[0].update(pos=(-92, .8, 17), scale=(-.85, 1, 1),
                          rot=(0, math.pi / 2, 0))
        mesh = gardens.garden(246, objects, models)
        self.assertTrue(mesh['double_sided'])
        positions, normals, _, uv = map(np.array, zip(*mesh['verts']))
        self.assertLess(abs(positions[:, 0] + 92).max(), .7)
        self.assertGreater(np.ptp(positions[:, 2]), 2.2)
        self.assertTrue(((uv >= 0) & (uv <= 1)).all())
        faces = np.array(mesh['tris'])
        a, b, c = positions.astype(np.float32)[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        facing = (cross[:, None] * normals[faces]).sum(2)
        self.assertTrue((facing < -1e-6).all())
        tiles = (4 * uv[faces, 0]).astype(int)
        self.assertTrue((np.ptp(tiles, axis=1) == 0).all())

    def test_seeded_layout(self):
        first = _points(gardens.planting('_ju_w01_h', 11))
        repeat = _points(gardens.planting('_ju_w01_h', 11))
        second = _points(gardens.planting('_ju_w01_h', 12))
        np.testing.assert_array_equal(first, repeat)
        self.assertFalse(np.array_equal(first, second))

    def test_reject_changed_or_absent_cutout(self):
        objects, models, _, _ = _source(246)
        with self.assertRaises(ValueError):
            gardens.garden(246, [], models)
        for change in (dict(mesh_hash=0), dict(flags=0),
                       dict(tex_key=('model', 'wall'))):
            _, models, _, _ = _source(246)
            models['_ju_w03_h']['subs'][0].update(change)
            with self.assertRaises(ValueError):
                gardens.garden(246, objects, models)

    def test_missing_port_leaves_no_partial_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            game = pathlib.Path(temp) / 'game'
            pack = pathlib.Path(temp) / 'pack'
            with mock.patch.object(gardens.zone, 'resolve_zone_dat',
                                   side_effect=[243, 244, 245, None]), \
                    mock.patch.object(gardens.zone, 'load_zone_dat',
                                      side_effect=_source):
                with self.assertRaisesRegex(ValueError, '246'):
                    gardens.write_pack(game, pack)
            self.assertFalse(pack.exists())

    def test_isolated_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            game = pathlib.Path(temp) / 'game'
            pack = pathlib.Path(temp) / 'pack'
            with mock.patch.object(gardens.zone, 'resolve_zone_dat',
                                   side_effect=lambda _, n: n), \
                    mock.patch.object(gardens.zone, 'load_zone_dat',
                                      side_effect=_source):
                gardens.write_pack(game, pack)
            zones = pack / 'zones'
            self.assertEqual({p.name for p in zones.iterdir()},
                             {'243', '244', '245', '246'})
            for folder in zones.iterdir():
                config = json.loads((folder / 'zone.json').read_text('utf-8'))
                self.assertEqual(config, dict(meshes=[dict(file='roses.glb',
                                                           space='ffxi')]))
                self.assertEqual((folder / 'roses.glb').read_bytes()[:4],
                                 b'glTF')
            link = pathlib.Path(temp) / 'link'
            link.symlink_to(game / 'missing')
            for dest in (pack, game / 'flowers', link):
                with self.assertRaises(ValueError):
                    gardens.write_pack(game, dest)


if __name__ == '__main__':
    unittest.main()
