"""Compare archived or scouted views with a fixed list of Metal profiles."""

import argparse
from concurrent import futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import struct
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import command  # pylint: disable=wrong-import-position
from studio import compare  # pylint: disable=wrong-import-position
from studio import suite  # pylint: disable=wrong-import-position
from studio import survey  # pylint: disable=wrong-import-position


def read_profiles(path):
    """Resolve paths from the manifest, independent of the caller's packs."""
    specs = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(specs, dict) or len(specs) < 2:
        raise ValueError('Expected a baseline and at least one candidate')
    profiles = {}
    for name, spec in specs.items():
        if (not isinstance(spec, dict) or
                not isinstance(spec.get('packs'), list) or
                not isinstance(spec.get('settings', {}), dict)):
            raise ValueError(f'Invalid profile {name}')
        if set(spec) - {'geometry', 'packs', 'settings'}:
            raise ValueError(f'Unknown settings in profile {name}')
        packs = [(path.parent / p).resolve() for p in spec['packs']]
        for pack in packs:
            if not (pack / 'pack.json').is_file():
                raise ValueError(f'Missing pack at {pack}')
        geometry = ''
        if spec.get('geometry'):
            folder = (path.parent / spec['geometry']).resolve()
            if not folder.is_dir():
                raise ValueError(f'Missing geometry folder at {folder}')
            geometry = str(folder)
        settings = spec.get('settings', {})
        if any(key not in {'CLOUDS', 'SKY', 'LAMPS', 'WATER', 'OCEAN',
                           'DOORS', 'GLOBAL', 'NO_RT'} or value not in (0, 1)
               for key, value in settings.items()):
            raise ValueError(f'Invalid PBR toggle in {name}')
        env = {key: '' for key in os.environ if key.startswith('FFXI_PBR_')
               and key not in ('FFXI_PBR_DIR', 'FFXI_PBR_DUMP')}
        # An unset sky or cloud toggle enables it. Empty strings disable it.
        env.update(FFXI_PBR_SKY='1', FFXI_PBR_CLOUDS='1', FFXI_PBR_DOORS='1',
                   FFXI_PBR_GLOBAL='0', FFXI_PBR_GEOMETRY=geometry,
                   FFXI_PBR_PACKS=os.pathsep.join(map(str, packs)))
        env.update({'FFXI_PBR_' + k: str(int(v)) for k, v in settings.items()})
        profiles[name] = env
    return profiles


def entries(path, number, *, payload=False):
    """Check the pack layout. Metal validates vertex contents on load."""
    found = {}
    previous = (0, 0)
    left = 500000
    with path.open('rb') as stream:
        magic, zone, size = struct.unpack('<8sII', stream.read(16))
        if magic != b'XIGEO001' or zone != number or not 0 < size <= 256:
            raise ValueError(f'Invalid geometry header in {path}')
        for _ in range(size):
            mesh, texture, count = struct.unpack('<QQI', stream.read(20))
            key = mesh, texture
            if (not mesh or not texture or key <= previous or
                    not 0 < count <= min(left, 65536)):
                raise ValueError(f'Invalid geometry entries in {path}')
            previous = key
            left -= count
            if payload:
                found[key] = stream.read(count * 108)
                if len(found[key]) != count * 108:
                    raise ValueError(f'Truncated geometry in {path}')
            else:
                stream.seek(count * 108, os.SEEK_CUR)
                found[key] = None
        if stream.tell() != path.stat().st_size:
            raise ValueError(f'Invalid geometry entries in {path}')
    return found


def expected_counts(profiles, number, view, candidates):
    result = {}
    for name, env in profiles.items():
        packs = env['FFXI_PBR_PACKS']
        folder = env['FFXI_PBR_GEOMETRY']
        path = Path(folder) / f'{number}.xigeo'
        keys = entries(path, number) if folder and path.exists() else {}
        if name in candidates and view.get('geometry'):
            if (int(view['mesh'], 16), int(view['texture'], 16)) not in keys:
                raise ValueError(f'Missing target geometry in {path}')
        result[name] = dict(packs=len(packs.split(os.pathsep)) if packs else 0,
                            geometry=len(keys))
    return result


def survey_mask(scene, view, mapping):
    """Pin the camera and its exact source placement to the pick buffer."""
    if 'frame' not in view:
        return None
    index = view['frame']
    path = scene.parent / 'ids' / f'{index:04d}.png'
    route = (scene.parent / 'route.csv').read_text(encoding='utf-8')
    camera = list(map(float, route.splitlines()[index].split(',')))
    if (camera != view['camera'] or
            hashlib.sha256(path.read_bytes()).hexdigest() != view['id_digest']):
        raise ValueError(f'Stale visibility check for {scene}')
    key = view['placement'], view['mesh'], view['texture']
    with Image.open(path) as image:
        mask = survey.mask_for(image, mapping[key])
    if not mask[mask.shape[0] // 2, mask.shape[1] // 2]:
        raise ValueError(f'Unexpected target at {path}')
    return mask


def client_mask(viewer, scene, view, mapping, out):
    """A client archive may include draws that are completely hidden."""
    ids = mapping.get((None, view['mesh'], view['texture']))
    if not ids:
        raise ValueError(f'Missing target draw in {scene}')
    path = out.with_suffix('.png')
    survey.render_ids(viewer, scene, path, out.with_suffix('.log'))
    with Image.open(path) as image:
        mask = survey.mask_for(image, ids)
    view['coverage'] = round(float(mask.mean()) * 100, 4)
    if view['coverage'] < .5:
        raise ValueError(f'Target covers under 0.5% of {scene}')
    return mask


def measure_target(mask, metrics, folder):
    """Other trees and their shadows can change off the selected mesh."""
    original = None
    for name, row in metrics.items():
        row['target_percent'] = None
        if mask is not None:
            with Image.open(folder / f'{name}.png') as image:
                rgb = np.asarray(image.convert('RGB'))[mask].astype(np.int16)
            if original is None:
                original = rgb
            changed = np.max(abs(original - rgb), axis=1) > 8
            row['target_percent'] = round(float(changed.mean()) * 100, 5)


def flags(args, view, base, row):
    """Review signals never promote a candidate or alter a baseline."""
    notes = []
    if view.get('control') and row['mean_error']:
        notes.append('Control changed')
    if row.get('target_percent') is not None and row['target_percent'] < .1:
        notes.append('Little change on target')
    elif (view.get('mesh') or view.get('texture')) and not row['mean_error']:
        notes.append('Target view unchanged')
    if abs(row['brightness_delta']) > args.brightness:
        notes.append('Brightness shift')
    if max(row['black_delta_pp'], row['clipped_delta_pp']) > args.clipping:
        notes.append('More clipped pixels')
    if args.repeat > 1 and max(row['repeat_error'],
                               base['repeat_error']) > args.noise:
        notes.append('Repeat mismatch')
    if args.benchmark:
        if None in (base['gpu_ms'], row['gpu_ms']):
            notes.append('Missing GPU timing')
        elif row['gpu_ms'] - base['gpu_ms'] > args.gpu:
            notes.append('GPU budget exceeded')
    return notes


def _write(out, results):
    data = json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2)
    (out / 'results.json').write_text(data, encoding='utf-8')
    template = Path(__file__).with_name('study.html').read_text(
        encoding='utf-8')
    page = template.replace('/*RESULTS*/', data.replace('<', '\\u003c'))
    (out / 'index.html').write_text(page, encoding='utf-8')
    with (out / 'measurements.csv').open('w', newline='',
                                           encoding='utf-8') as stream:
        writer = None
        for item in results['views']:
            for name, metrics in item['metrics'].items():
                row = dict(view=item['name'], zone=item['zone'], profile=name,
                           **metrics, alerts=', '.join(item['alerts'][name]))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


def _views(files):
    for path in files:
        views = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(views, list) or not views:
            raise ValueError(f'Expected a list of views in {path}')
        for row in views:
            scene = (path.parent / row['scene']).resolve(strict=True)
            if scene.suffix != '.xiscene' or not row['name']:
                raise ValueError(f'Invalid view in {path}')
            yield scene, row


def _inspect(scene):
    with scene.open('rb') as stream:
        data = plistlib.load(stream)
    with scene.open('rb') as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    mapping = survey.draws(data)
    return int(data['zone']), 'placements' in data, digest, mapping


def run(args):
    start = time.monotonic()
    jobs = args.jobs
    if jobs < 1:
        raise ValueError('Expected a positive job count')
    if jobs > 1 and args.benchmark:
        raise ValueError('Use one job for GPU timing or --benchmark 0')
    profiles = read_profiles(args.profiles)
    base = next(iter(profiles))
    if base in args.reference or set(args.reference) - profiles.keys():
        raise ValueError('A reference must be a non-baseline profile')
    candidates = profiles.keys() - {base, *args.reference}
    if not candidates:
        raise ValueError('Expected at least one candidate')
    views = list(_views(args.views))
    results = dict(profiles=list(profiles), reference=args.reference,
                   frames=args.frames, repeat=args.repeat,
                   benchmark=args.benchmark, views=[])
    cache = {scene: _inspect(scene) for scene in dict.fromkeys(
        path for path, _ in views)}
    args.out.mkdir(parents=True)
    config = dict(profiles=json.loads(args.profiles.read_text(
        encoding='utf-8')), options=vars(args))
    (args.out / 'config.json').write_text(json.dumps(config, default=str,
                                                    indent=2), encoding='utf-8')

    def render(i):
        scene, view = views[i]
        number, preview, digest, mapping = cache[scene]
        if 'frame' in view and digest != view['digest']:
            raise ValueError(f'Surveyed scene changed at {scene}')
        mask = survey_mask(scene, view, mapping)
        if view.get('zone', number) != number:
            raise ValueError(f'Wrong zone for {scene}')
        if view.get('camera') and not preview:
            raise ValueError('Use the original camera for client captures')
        out = args.out / f'{i:03d}'
        expected = expected_counts(profiles, number, view, candidates)
        if not preview and 'mesh' in view and 'texture' in view:
            mask = client_mask(args.viewer, scene, view, mapping,
                               args.out / f'{i:03d}-ids')
        metrics = compare.run(args.viewer, scene, profiles, out, args.frames,
                              args.benchmark, args.repeat, view.get('camera'),
                              expected)
        measure_target(mask, metrics, out)
        alerts = {}
        for name, row in metrics.items():
            alerts[name] = ([] if name == base or name in args.reference else
                            flags(args, view, metrics[base], row))
        item = dict(view, zone=number, preview=preview, digest=digest,
                    folder=out.name, metrics=metrics, alerts=alerts)
        return item

    with futures.ThreadPoolExecutor(min(jobs, len(views))) as pool:
        for i, item in enumerate(pool.map(render, range(len(views))), 1):
            results['views'].append(item)
            count = sum(map(len, item['alerts'].values()))
            print(f"{i}/{len(views)} · {item['name']} · {count} alerts",
                  flush=True)
    results['seconds'] = round(time.monotonic() - start, 2)
    _write(args.out, results)
    command.completed(args.out)
    print(args.out / 'index.html')
    return any(any(v['alerts'].values()) for v in results['views'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer', type=Path, default=suite.VIEWER)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--reference', action='append', default=[])
    parser.add_argument('--views', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1,
                        help='Parallel camera jobs for screenshots only')
    parser.add_argument('--frames', type=int, default=32)
    parser.add_argument('--benchmark', type=int, default=120)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--gpu', type=float, default=.5)
    parser.add_argument('--brightness', type=float, default=3)
    parser.add_argument('--clipping', type=float, default=.5)
    parser.add_argument('--noise', type=float, default=.05)
    args = parser.parse_args(argv)
    for value in (args.gpu, args.brightness, args.clipping, args.noise):
        if not math.isfinite(value) or value < 0:
            parser.error('Expected finite, nonnegative review limits')
    try:
        return int(run(args))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError,
            struct.error, subprocess.CalledProcessError,
            plistlib.InvalidFileException) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
