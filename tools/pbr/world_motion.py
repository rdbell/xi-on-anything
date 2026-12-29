"""Check a Metal material from a row of closely spaced replay cameras.

Run capture twice with different clients or packs, then compare the folders.
Pass host64 flags after --. The default path crosses the grove in Jugner.
Each step settles before the shot. Wind and the sky keep moving.
"""

import argparse
import collections
import csv
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import sys

from PIL import Image
from PIL import ImageChops
from PIL import ImageStat

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from pbr import world_index  # pylint: disable=wrong-import-position
from pbr import world_replay  # pylint: disable=wrong-import-position
from replay import replay  # pylint: disable=wrong-import-position

_CAMERA = 'px py pz ex ey ez ax ay az'.split()


def positions(at, count, step, axis):
    """Move along the ground plane, keeping the original heading."""
    x, y, z, heading = map(float, at.split(','))
    if (not all(map(math.isfinite, [x, y, z])) or not 0 <= heading < 256 or
            not heading.is_integer() or not 2 <= count <= 100 or
            not .02 <= step <= 2):
        raise ValueError('Invalid camera, heading, count or spacing')
    angle = heading * math.tau / 256
    if axis == 'right':
        angle += math.pi / 2
    for i in range(count):
        offset = (i - (count - 1) / 2) * step
        yield (x + offset * math.cos(angle), y, z - offset * math.sin(angle),
               int(heading))


def _measure(path, window, gpu):
    """Match the delayed GPU counters to the frames before the readback."""
    shot = window[-1]
    cam = [float(shot[k]) for k in _CAMERA]
    spread = max(abs(float(row[k]) - v) for row in window
                 for k, v in zip(_CAMERA, cam))
    if (not spread <= .01 or any(r['veil'] != '1' for r in window) or
            not math.hypot(cam[3] - cam[0], cam[5] - cam[2]) < 1.2):
        raise ValueError(f'Unsettled first-person camera at {path.name}')
    samples = window[:-1]
    timings = [gpu[r['serial']] for r in samples if r['serial'] in gpu]
    if len(timings) < len(samples) * .9:
        raise ValueError(f'Missing GPU samples at {path.name}')
    return dict(view=path.stem.split('-', 1)[-1], path=path.name,
                cam=json.dumps(cam), hour=float(shot['sky_hour']),
                spread=round(spread, 5), frames=len(samples),
                fps=round(1000 / statistics.mean(
                    float(r['interval_ms']) for r in samples), 2),
                gpu_frames=len(timings),
                gpu_median=statistics.median(timings),
                readback_serial=shot['serial'])


def trace_samples(folder, frames):
    """Require one blocking Metal readback per numbered capture."""
    trace, = (folder / 'data').glob('frametrace-*.csv')
    images = sorted(folder.glob('[0-9]*-*.png'))
    if frames < 1 or not images:
        raise ValueError('Expected numbered captures and a positive window')
    history = collections.deque(maxlen=frames + 1)
    windows = []
    gpu = {}
    with trace.open(encoding='utf-8') as stream:
        for row in csv.DictReader(s for s in stream if not s.startswith('#')):
            if row['gpu_frame'] and row['gpu_dropped'] == '0' and row['gpu_ms']:
                gpu[row['gpu_frame']] = float(row['gpu_ms'])
            history.append(row)
            if int(row['syncs']):
                if row['syncs'] != '1' or len(history) < frames + 1:
                    raise ValueError('Ambiguous or overlapping readbacks')
                windows.append(list(history))
                history.clear()
    if len(windows) != len(images):
        raise ValueError(f'{len(images)} images but {len(windows)} readbacks')
    return [_measure(p, w, gpu) for p, w in zip(images, windows)]


def _route(args, points):
    scenes = TOOLS / 'replay' / 'scenes'
    pose = ','.join(map(str, points[0]))
    length = 24 + math.ceil(len(points) * (args.settle + args.frames + 8) / 30)
    return (shlex.join([str(scenes / 'home-1.jsonl'), '--home']) + '\n' +
            shlex.join([str(scenes / 'lighting-2.jsonl'), '--label', 'sweep',
                        '--zone', str(args.zone), '--at=' + pose,
                        '--hour', args.hour, '--weather', args.weather,
                        '--length', str(length)]) + '\n')


def _shoot(ctl, args, points):
    if ctl('state')['zone']['id'] != args.zone:
        raise ValueError('Replay did not enter the requested zone')
    ctl('chat_send', line='/names off')
    ctl('wait', frames=30)
    for key in ('scrolllock', 'numpad5'):
        ctl('keys', keys=[key], hold_ms=480)
        ctl('wait', frames=45)
    for i, (x, _, z, _) in enumerate(points):
        # The control port calls the horizontal Z coordinate Y.
        if i:
            ctl('warp', x=x, y=z)
        ctl('wait', frames=args.settle + args.frames)
        path = args.out / f'{i:03d}-pose{i:03d}.raw'
        ctl('capture', path=str(path))
        print('Captured', path.stem, flush=True)


def capture(args):
    """Use the loopback replay server and keep input files untouched."""
    points = list(positions(args.at, args.count, args.step, args.axis))
    if args.settle < 1 or args.frames < 1 or not 1 <= args.zone <= 299:
        raise ValueError('Invalid frame count or zone')
    args.out = args.out.resolve()
    args.client = str(Path(args.client).resolve())
    args.game = str(Path(args.game).resolve())
    if args.template and args.template.resolve() in args.out.parents:
        raise ValueError('Choose an output outside the template')
    args.out.mkdir(parents=True)
    args.data_dir = str(args.out / 'data')
    if args.template:
        shutil.copytree(args.template, args.data_dir,
                        ignore=shutil.ignore_patterns('frametrace-*'))
    args.suite = str(args.out / 'suite.txt')
    Path(args.suite).write_text(_route(args, points), encoding='utf-8')
    args.auth_port, args.data_port, args.view_port, args.zone_port = range(
        args.control_port + 1, args.control_port + 5)
    user = args.out / 'user'
    user.mkdir()
    args.client_args.extend(['--user-dir', str(user)])
    os.environ.update(FFXI_FRAMETRACE='1800', FFXI_FRAMETRACE_GPU='1',
                      FFXI_SKY_EASE='0')

    def event(ctl, message, unused_out):
        if message == 'mark|1|sweep|noon':
            _shoot(ctl, args, points)

    replay.session(args, 'all', on_event=event)
    for raw in args.out.glob('[0-9]*-pose*.raw'):
        if not replay.png(raw, raw.with_suffix('.png')):
            raise ValueError(f'Incomplete capture {raw.name}')
        raw.unlink()
    rows = trace_samples(args.out, args.frames)
    if len(rows) != len(points):
        raise ValueError('Missing poses')
    for row, (x, _, z, _) in zip(rows, points):
        cam = json.loads(row['cam'])
        if math.hypot(x - cam[0], z - cam[2]) > .01:
            raise ValueError('Player left the path at ' + row['view'])
    world_index.write_csv(args.out / 'brief.csv', rows)


def _change(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        diff = ImageChops.difference(a.convert('RGB'), b.convert('RGB'))
        return round(statistics.mean(ImageStat.Stat(diff).mean), 3)


def compare(before, after, out):
    """Report changes between adjacent poses alongside the reference run."""
    if ((before / 'suite.txt').read_bytes() !=
            (after / 'suite.txt').read_bytes()):
        raise ValueError('Different replay scenes')
    a, b = map(world_replay.records, (before, after))
    if len(a) < 2 or list(a) != list(b):
        raise ValueError('Expected the same ordered camera path in both runs')
    world_replay.compare([before, after], out)
    rows = []
    names = list(a)
    for first, second in zip(names, names[1:]):
        left = _change(a[first][0], a[second][0])
        right = _change(b[first][0], b[second][0])
        rows.append(dict(start=first, end=second, before_rgb=left,
                         after_rgb=right, delta=round(right - left, 3)))
    world_index.write_csv(out / 'steps.csv', rows)
    page = """<!doctype html><meta charset="utf-8">
<title>Camera sweep</title>
<style>
body{margin:2%;font:16px system-ui;background:#13181a;color:#eee}
div{display:flex;gap:1%}img{display:block;width:49.5%}
input{width:95%;cursor:ew-resize}a{color:#9de}
</style>
<p>Previous build on the left. Candidate on the right.</p>
<div><img id="a" alt="Before"><img id="b" alt="After"></div>
<p><output></output> · <a href="index.html">Full frames</a>
 · <a href="steps.csv">Step measurements</a></p>
<input type="range" aria-label="Pose" value="0" max="LAST">
<p>Step values show the mean absolute change in RGB levels since the
previous pose. Camera motion, wind and lighting can all affect them.</p>
<script>
const slider = document.querySelector('input'), rows = DATA;
function show(){
  const i = +slider.value, r = rows[i-1];
  document.querySelector('#a').src = i+'-before.png';
  document.querySelector('#b').src = i+'-after.png';
  document.querySelector('output').textContent =
    'Pose '+(i+1)+' / '+(rows.length+1) +
    (i ? ' · step '+r.before_rgb+' → '+r.after_rgb : '');
}
slider.oninput = show;
show();
</script>"""
    values = [dict(before_rgb=r['before_rgb'], after_rgb=r['after_rgb'])
              for r in rows]
    page = page.replace('LAST', str(len(rows))).replace('DATA',
                                                       json.dumps(values))
    (out / 'sweep.html').write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    run = modes.add_parser('capture', help='Capture the local replay')
    run.add_argument('--game', default=os.environ.get('FFXI_GAME'))
    run.add_argument('--huffman', default=os.environ.get('FFXI_HUFFMAN'))
    run.add_argument('--client', default=str(TOOLS.parent / 'build/host64'))
    run.add_argument('--template', type=Path, help='Copy these data settings')
    run.add_argument('--control-port', type=int, default=55300)
    run.add_argument('--zone', type=int, default=104)
    run.add_argument('--at', default='334.542,-3.763,187.452,112',
                     help='Center x,y,z,heading in replay coordinates')
    run.add_argument('--axis', choices=['right', 'forward'], default='right')
    run.add_argument('--step', type=float, default=.1, help='World units')
    run.add_argument('--count', type=int, default=7, help='Number of views')
    run.add_argument('--settle', type=int, default=75, help='Frames to settle')
    run.add_argument('--frames', type=int, default=30, help='Frames to time')
    run.add_argument('--weather', default='sunshine')
    run.add_argument('--hour', default='14:54')
    run.add_argument('--out', required=True, type=Path)
    pair = modes.add_parser('compare', help='Review two matching runs')
    pair.add_argument('before', type=Path)
    pair.add_argument('after', type=Path)
    pair.add_argument('--out', type=Path, required=True)
    argv = sys.argv[1:]
    end = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:end])
    if args.mode == 'compare':
        compare(args.before, args.after, args.out)
    else:
        if not args.game or not args.huffman:
            parser.error('Specify --game and --huffman')
        args.client_args = argv[end + 1:]
        capture(args)


if __name__ == '__main__':
    main()
