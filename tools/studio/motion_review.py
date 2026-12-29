"""Review matched Studio camera or wind steps on a preview or capture.

Use a headerless Studio route with nearby poses. The last pose is repeated
as a stationary control. Each PNG is the last render at that pose. Studio
does not simulate gameplay between poses.
"""

import argparse
import csv
import hashlib
import html
import json
import os
import pathlib
import plistlib
import string
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from studio import compare  # pylint: disable=wrong-import-position
from studio import motion  # pylint: disable=wrong-import-position
from studio import overlays  # pylint: disable=wrong-import-position
from studio import study  # pylint: disable=wrong-import-position
from studio import suite  # pylint: disable=wrong-import-position


def _route(args, scene):
    limit = float(np.finfo(np.float32).max)
    if args.path:
        cameras = motion.poses(scene, args.path)
    else:
        cameras = [tuple(map(float, line.split(',')))
                   for line in args.route.read_text('utf-8').splitlines()
                   if line.strip() and not line.startswith('#')]
    if len(cameras) < 2:
        raise ValueError('Supply at least two camera poses')
    for pose in cameras:
        if (len(pose) != len(cameras[0]) or
                not (len(pose) == 1 and 0 <= pose[0] <= 3600 or
                     len(pose) == 5 and abs(pose[4]) <= 90 and
                     all(abs(v) <= limit for v in pose))):
            raise ValueError(f'Invalid camera or wind sample {pose}')
    if cameras[-1] != cameras[-2]:
        cameras.append(cameras[-1])
    return cameras


def _profiles(args):
    if args.profiles:
        profiles = study.read_profiles(args.profiles)
        if len(profiles) != 2:
            raise ValueError('Choose exactly two Studio profiles')
        return profiles
    env = {k: v for k, v in os.environ.items()
           if k.startswith('FFXI_PBR_') and k != 'FFXI_PBR_DUMP'}
    legacy = env.pop('FFXI_PBR_DIR', '')
    env['FFXI_PBR_PACKS'] = env.get('FFXI_PBR_PACKS') or legacy
    env.setdefault('FFXI_PBR_GEOMETRY', '')
    trial = env.copy()
    if args.add_pack:
        pack = args.add_pack.resolve()
        if not (pack / 'pack.json').is_file():
            raise ValueError(f'Missing trial pack at {pack}')
        roots = env['FFXI_PBR_PACKS']
        overlays.materials([pathlib.Path(p) for p in roots.split(os.pathsep)
                            if p], [pack])
        trial['FFXI_PBR_PACKS'] = str(pack) + (os.pathsep + roots if roots
                                               else '')
    return {'Baseline': env, 'Candidate': trial}


def _render(args, profiles, zone, cameras, debug=0):
    expected = study.expected_counts(profiles, zone, {}, ())
    viewers = (args.viewer, args.candidate_viewer or args.viewer)
    route = args.out / 'route.csv'
    option = 'wind-route' if len(cameras[0]) == 1 else 'route'
    out = args.out / str(debug) if debug else args.out
    if debug:
        out.mkdir()
    runs = {}
    for side, viewer, name in zip('ab', viewers, profiles):
        folder = out / side
        log = out / f'{side}.log'
        command = [viewer.resolve(), args.scene.resolve(), folder,
                   f'--{option}={route}', f'--frames={args.frames}']
        if debug:
            command.append(f'--debug={debug}')
        digest = hashlib.sha256(viewer.read_bytes()).hexdigest()
        # Share Studio's log checks and dump suppression with still reviews.
        sample = compare._render(  # pylint: disable=protected-access
            command, profiles[name], log, 0, expected[name])
        files = {p.name for p in folder.glob('*.png')}
        if files != {f'{i:04d}.png' for i in range(len(cameras))}:
            raise RuntimeError(f'Unexpected route images. See {log}')
        runs[side] = dict(profile=name, viewer=str(command[0]), sha256=digest,
                          environment=profiles[name], packs=sample['packs'],
                          geometry=sample['geometry'], seconds=sample['wall_s'])
    return runs


def _read(path):
    with Image.open(path, formats=['PNG']) as image:
        return np.asarray(image.convert('RGB'), dtype=np.int16)


def _difference(delta, path, prefix):
    absolute = np.abs(delta)
    peak = absolute.max(axis=2)
    Image.fromarray(np.minimum(peak * 5, 255).astype(np.uint8)).save(path)
    return {f'{prefix}_mean': float(absolute.mean()),
            f'{prefix}_peak': int(peak.max()),
            f'{prefix}_pixels': int(np.count_nonzero(peak)),
            f'{prefix}_over_8_percent': float((peak > 8).mean() * 100)}


def _measure(out, cameras, samples):
    previous = None
    rows = []
    for i, pose in enumerate(cameras):
        file = f'{i:04d}.png'
        a = _read(out / 'a' / file)
        b = _read(out / 'b' / file)
        if a.shape != b.shape or (
                previous is not None and previous[0].shape != a.shape):
            raise ValueError(f'Image dimensions differ at {file}')
        row = dict(frame=i, step='start')
        row.update(_difference(b - a, out / 'pair' / file, 'pair'))
        if previous is not None:
            da, db = a - previous[0], b - previous[1]
            # Preserve sign until subtraction. Opposite changes can have
            # identical magnitudes, and the residual can reach 510.
            row.update(step='hold' if pose == cameras[i - 1] else 'move',
                       a_step_mean=float(np.abs(da).mean()),
                       b_step_mean=float(np.abs(db).mean()))
            row.update(_difference(db - da, out / 'step' / file, 'residual'))
        if row['step'] != 'hold':
            for left, right in samples.values():
                left.add(a)
                right.add(b)
        rows.append(row)
        previous = a, b
    return rows


_PAGE = string.Template("""<!doctype html>
<meta charset="utf-8">
<title>Studio route review</title>
<style>
body { background:#151718; color:#eee; font:16px system-ui; margin:1em }
a { color:#9dd7ff }
section { display:grid; grid-template-columns:1fr 1fr; gap:1em }
img { display:block; width:100%; margin-top:.3em }
input { width:40%; vertical-align:middle }
</style>
<h2>Studio route review</h2>
<p>$kind · Zone $zone · $frames renders per pose · $status</p>
<div>$summary</div>
<button id="play">Play</button>
<input id="pose" aria-label="Pose" type="range" min="0" value="0">
<output id="label"></output>
<section>
<a>A · $a</a><a>B · $b</a>
<a>Same pose · |B − A| × 5</a>
<a>Step residual · |ΔB − ΔA| × 5</a>
</section>
<p>Click any image for full size. Maps show the largest channel difference,
clipped at white. Each Δ is the signed RGB change from the previous pose.
Means use absolute RGB levels. The final hold checks drift at a fixed camera.</p>
<p>These steps include cuts, moving edges, occlusion and lighting history.
There is no motion compensation. Inspect the frames for shimmer and popping.
Playback speed is for review only.</p>
<a href="measurements.csv">Measurements</a> ·
<a href="route.csv">Cameras</a> · <a href="results.json">Settings</a> ·
<a href="a.log">A log</a> · <a href="b.log">B log</a>
<script>
const rows = $rows;
const slider = document.querySelector('#pose');
const label = document.querySelector('#label');
const play = document.querySelector('#play');
const links = document.querySelectorAll('section a');
slider.max = rows.length - 1;
let playing = false, request = 0;
function mean(n) { return n && n < .001 ? n.toExponential(2) : n.toFixed(3); }
async function show(i) {
  const token = ++request;
  const file = String(i).padStart(4,'0') + '.png';
  const images = ['a','b','pair','step'].map(dir => {
    const img = new Image();
    if (i || dir !== 'step') img.src = dir + '/' + file;
    return img;
  });
  await Promise.all(images.filter(img => img.src).map(img => img.decode()));
  if (token !== request) return;
  links.forEach((link, j) => {
    link.hidden = !images[j].src;
    link.href = images[j].src;
    link.replaceChildren(link.firstChild, images[j]);
  });
  slider.value = i;
  const row = rows[i];
  label.value = i + ' · ' + row.step + ' · pair ' + mean(row.pair_mean)
    + ' (' + row.pair_pixels + ' pixels, peak ' + row.pair_peak + ')'
    + (i ? ' · ΔA ' + mean(row.a_step_mean) + ' · ΔB ' + mean(row.b_step_mean)
      + ' · residual ' + mean(row.residual_mean) : '');
  if (i === rows.length - 1) pause();
  if (playing) setTimeout(() => {
    if (playing && token === request) show(i + 1);
  }, 150);
}
function pause() { playing = false; play.textContent = 'Play'; }
play.onclick = () => {
  if (playing) return pause();
  playing = true;
  play.textContent = 'Pause';
  show((Number(slider.value) + 1) % rows.length);
};
slider.oninput = () => { pause(); show(Number(slider.value)); };
show(0);
</script>
""")


def _checks(args, profiles, zone, cameras):
    results = {}
    for mode in args.check:
        debug = {'depth': 3, 'albedo': 7}[mode]
        _render(args, profiles, zone, cameras, debug)
        folder = args.out / str(debug)
        changed = []
        for i in range(len(cameras)):
            file = f'{i:04d}.png'
            a, b = (_read(folder / side / file) for side in 'ab')
            if a.shape != b.shape:
                raise ValueError(f'Image dimensions differ at {mode}/{file}')
            if not np.array_equal(a, b):
                changed.append(i)
        results[mode] = changed
    return results


def _summary(results):
    lines = []
    for key, sample in results['regions'].items():
        def pair(metric, row=sample):
            return ' → '.join('—' if row[s][metric] is None else
                              f'{row[s][metric]:.3f}' for s in 'ab')
        lines.append(f"{key} · reversals (%) {pair('reversal_pct')} · "
                     f"contrast {pair('gradient_rms')} · "
                     + ', '.join(sample['alerts']))
    for key, changed in results['checks'].items():
        lines.append(f'{key} · {len(changed)} differing poses')
    if results['hold_drift']:
        lines.append(f"Check stationary drift at {results['hold_drift']}")
    return '<br>'.join(map(html.escape, lines))


def run(args):
    """Render the route once per side. A changed control returns status 1."""
    if not 1 <= args.frames <= 4096:
        raise ValueError('Choose 1 to 4096 frames per pose')
    if len(set(args.check)) != len(args.check):
        raise ValueError('Specify each check once')
    profiles = _profiles(args)
    boxes = motion.regions(args.region)
    source = args.scene.read_bytes()
    data = plistlib.loads(source)
    preview = 'placements' in data
    if not preview and not data.get('world'):
        raise ValueError('Expected a DAT preview or a client capture')
    cameras = _route(args, data)
    kind = 'DAT preview' if preview else 'Client capture'
    if len(cameras[0]) == 1:
        kind += ' · Wind only'
    elif not preview:
        kind += ' · Camera override omits the captured sky and extra draws'
    zone = int(data['zone'])
    results = dict(scene=str(args.scene.resolve()), zone=zone, kind=kind,
                   sha256=hashlib.sha256(source).hexdigest(),
                   frames=args.frames, control=args.control)
    out = args.out
    out.mkdir(parents=True)
    with (out / 'route.csv').open('x', encoding='utf-8', newline='') as stream:
        csv.writer(stream).writerows(cameras)
    results['runs'] = _render(args, profiles, zone, cameras)
    results['checks'] = _checks(args, profiles, zone, cameras)
    (out / 'pair').mkdir()
    (out / 'step').mkdir()
    samples = {k: (motion.Sample(box), motion.Sample(box))
               for k, box in boxes.items()}
    rows = _measure(out, cameras, samples)
    results['regions'] = motion.summarize(samples)
    results['hold_drift'] = [r['frame'] for r in rows if r['step'] == 'hold'
                             and (r['a_step_mean'] or r['b_step_mean'])]
    with (out / 'measurements.csv').open(
            'x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)
    changed = [row['frame'] for row in rows if row['pair_pixels']]
    status = f'{len(changed)} of {len(rows)} poses differ'
    failed = args.control and bool(changed)
    checks_failed = any(results['checks'].values())
    results.update(changed_frames=changed, control_failed=failed)
    (out / 'results.json').write_text(json.dumps(results, indent=2), 'utf-8')
    if failed:
        status = f'control failed · {status} · first at {changed[0]}'
    if checks_failed:
        status = f'diagnostic mismatch · {status}'
    a, b = map(html.escape, profiles)
    page = _PAGE.substitute(rows=json.dumps(rows), status=status, zone=zone,
                            summary=_summary(results), kind=kind,
                            frames=args.frames, a=a, b=b)
    index = out / 'index.html'
    index.write_text(page, 'utf-8')
    print(f'{status} · {index}')
    return int(failed or checks_failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=pathlib.Path)
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument('--route', type=pathlib.Path)
    route.add_argument('--path', choices=('pan', 'strafe', 'wind'),
                       help='Generate a short path around a captured view')
    parser.add_argument('--region', action='append', default=[],
                        help='Compare a crop as name=x,y,right,bottom')
    parser.add_argument('--check', action='append', default=[],
                        choices=('depth', 'albedo'),
                        help='Require matching diagnostic images at every pose')
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--viewer', type=pathlib.Path, default=suite.VIEWER)
    parser.add_argument('--candidate-viewer', type=pathlib.Path,
                        help='Studio binary for the second profile')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--add-pack', type=pathlib.Path,
                      help='Prepend one pack to the inherited trial settings')
    mode.add_argument('--profiles', type=pathlib.Path,
                      help='Two study.py profiles in baseline, trial order')
    parser.add_argument('--frames', type=int, default=32,
                        help='Renders at each pose (default 32)')
    parser.add_argument('--control', action='store_true',
                        help='Return 1 if any matched RGB values differ')
    try:
        args = parser.parse_args(argv)
        if not (args.candidate_viewer or args.profiles or args.add_pack):
            parser.error('Choose a candidate viewer, profiles or a trial pack')
        return run(args)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError,
            struct.error, plistlib.InvalidFileException) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
