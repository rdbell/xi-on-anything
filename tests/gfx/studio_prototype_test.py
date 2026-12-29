"""Check first-look comparisons with frozen local inputs."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from studio import prototype  # pylint: disable=wrong-import-position


class PrototypeTest(unittest.TestCase):
    """A trial uses the exact reference views and only explicit overrides."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.refs = self.root / 'reference'
        self.refs.mkdir()
        self.scene = self.root / 'scene'
        self.scene.write_bytes(b'scene')
        self.out = self.root / 'out'
        base = self.root / 'base.json'
        digest = hashlib.sha256(b'scene').hexdigest()
        flags = dict(FFXI_PBR_PACKS='', FFXI_PBR_GEOMETRY='', FFXI_LIGHT='1')
        base.write_text(json.dumps(dict(viewer=str(self.scene), binary=digest,
                                        flags=flags)), encoding='utf-8')
        rows = {}
        for name in ('a', 'b', 'c'):
            png = self.refs / (name + '.png')
            Image.new('RGB', (2, 3)).save(png)
            rows[name] = dict(path=str(self.scene), digest=digest, zone=10,
                              png=hashlib.sha256(png.read_bytes()).hexdigest())
        (self.refs / 'manifest.json').write_text(json.dumps(rows),
                                                 encoding='utf-8')
        self.args = ['--against', str(base), '--out', str(self.out)]

    def test_trial_only(self):
        source = (self.root / 'base.json').read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        (self.refs / 'baseline.sha256').write_text(digest + '\n',
                                                   encoding='ascii')

        def render(cmd, **kwargs):
            self.assertEqual(cmd[-1], '--frames=32')
            self.assertNotIn('FFXI_EXTRA', kwargs['env'])
            self.assertEqual(kwargs['env']['FFXI_LIGHT'], '0')
            Image.new('RGB', (2, 3)).save(cmd[2])
            return subprocess.CompletedProcess(cmd, 0)

        with mock.patch.dict(os.environ, FFXI_EXTRA='1'), mock.patch.object(
                subprocess, 'run', side_effect=render) as calls:
            prototype.main(self.args + ['--switch', 'FFXI_LIGHT=0',
                                        'c', 'a', 'b'])
        self.assertEqual(calls.call_count, 3)
        data = (self.out / 'prototype.json').read_text(encoding='utf-8')
        report = json.loads(data)
        self.assertEqual(report['baseline'], digest)
        views = report['views']
        self.assertEqual([v['name'] for v in views], ['c', 'a', 'b'])
        self.assertTrue(all(v['trial_png'] == v['png'] for v in views))

    def test_wrong_baseline_stops_before_render(self):
        (self.refs / 'baseline.sha256').write_text('0' * 64, encoding='ascii')
        with mock.patch.object(subprocess, 'run') as calls, mock.patch(
                'sys.stderr'):
            with self.assertRaises(SystemExit):
                prototype.main(self.args + ['--reference', str(self.refs),
                                            'a', 'b', 'c'])
        calls.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_invalid_inputs_stop_before_render(self):
        with mock.patch.object(subprocess, 'run') as calls, mock.patch(
                'sys.stderr'):
            for names in (['a', 'a', 'b'], ['a', 'b', 'missing']):
                with self.assertRaises(SystemExit):
                    prototype.main(self.args + names)
            (self.refs / 'c.png').write_bytes(b'wrong')
            with self.assertRaises(SystemExit):
                prototype.main(self.args + ['a', 'b', 'c'])
        calls.assert_not_called()
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
