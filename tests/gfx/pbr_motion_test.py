"""Exercise the Metal camera sweep with recorded scene data and fake frames."""

import argparse
import csv
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import world_motion as motion  # pylint: disable=wrong-import-position


def trace(folder, positions):
    """Delay each GPU result by one frame and make the readbacks expensive."""
    keys = 'px py pz ex ey ez ax ay az'.split()
    columns = 'serial interval_ms syncs veil sky_hour gpu_frame'.split()
    folder.mkdir()
    with (folder / 'frametrace-test.csv').open('w', newline='') as output:
        output.write('# test trace\n')
        writer = csv.writer(output)
        writer.writerow(keys + columns + ['gpu_ms', 'gpu_dropped'])
        number = 1
        for x, z in positions:
            for i in range(4):
                camera = [x, 2, z, x, 0, z + .5, x, 0, z - 4]
                writer.writerow(camera + [number, 20, int(i == 3), 1, 12,
                                          number - 1, [90, 1, 4, 9][i], 0])
                number += 1


class MotionTest(unittest.TestCase):
    """Drive the replay callback without starting a client or server."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def build(self, name, colors):
        folder = self.root / name
        points = [(4, 10.1)]
        args = argparse.Namespace(out=folder, at='4,2,10,0', count=3,
                                  axis='right', step=.1, settle=20, frames=3,
                                  zone=104, hour='14:54', weather='sunshine',
                                  client='test', game='game', client_args=[],
                                  control_port=56100, template=None)

        def control(cmd, **data):
            if cmd == 'state':
                return {'zone': {'id': 104}}
            if cmd == 'warp':
                points.append((data['x'], data['y']))
            if cmd == 'capture':
                frame = struct.pack('<4sIII', b'XIF1', 8, 8, 21)
                pixel = bytes([colors[len(points) - 1]] * 3 + [255])
                Path(data['path']).write_bytes(frame + pixel * 64)
            return None

        def session(config, autoplay, on_event):
            self.assertEqual(autoplay, 'all')
            home, scene = motion.replay.replayserver.load_suite(
                config.suite, 'Replay')
            self.assertTrue(home.home)
            self.assertEqual(scene.zone, 104)
            self.assertEqual(scene.label, 'sweep')
            on_event(control, 'begin|1|sweep||104', folder)
            on_event(control, 'mark|1|sweep|noon', folder)
            self.assertEqual(points, [(4, 10.1), (4, 10), (4, 9.9)])
            trace(Path(config.data_dir), points)

        with mock.patch.dict(os.environ), mock.patch.object(
                motion.replay, 'session', session):
            motion.capture(args)
        return folder

    def test_sweep(self):
        a = self.build('a', [0, 10, 20])
        b = self.build('b', [0, 10, 90])
        rows = motion.trace_samples(a, 3)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['gpu_median'], 4)
            self.assertEqual(row['fps'], 50)
        self.assertEqual(json.loads(rows[0]['cam'])[2], 10.1)
        out = self.root / 'review'
        motion.compare(a, b, out)
        with (out / 'steps.csv').open() as stream:
            steps = list(csv.DictReader(stream))
        self.assertEqual([float(r['delta']) for r in steps], [0, 70])
        self.assertTrue((out / 'sweep.html').exists())
        self.assertTrue((out / 'index.html').exists())

    def test_fail_closed(self):
        a = self.build('a', [0, 0, 0])
        b = self.build('b', [0, 0, 0])
        (b / 'suite.txt').write_text('another zone')
        with self.assertRaises(ValueError):
            motion.compare(a, b, self.root / 'bad')
        with self.assertRaises(ValueError):
            motion.trace_samples(a, 4)
        trace_path = a / 'data' / 'frametrace-test.csv'
        lines = trace_path.read_text().splitlines()
        lines[2] = '8,' + lines[2].split(',', 1)[1]
        trace_path.write_text('\n'.join(lines))
        with self.assertRaisesRegex(ValueError, 'Unsettled'):
            motion.trace_samples(a, 3)
        next(a.glob('*.png')).unlink()
        with self.assertRaisesRegex(ValueError, 'readbacks'):
            motion.trace_samples(a, 3)

    def test_path(self):
        poses = list(motion.positions('4,2,10,64', 3, .25, 'forward'))
        self.assertEqual([p[2] for p in poses], [10.25, 10, 9.75])
        with self.assertRaises(ValueError):
            list(motion.positions('0,0,0,256', 3, .25, 'forward'))


if __name__ == '__main__':
    unittest.main()
