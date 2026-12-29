"""Verify candidate views against the Metal draw IDs before comparing art."""

import argparse
from concurrent import futures
import csv
import hashlib
import json
import os
from pathlib import Path
import plistlib
import sqlite3
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import scout  # pylint: disable=wrong-import-position
from studio import suite  # pylint: disable=wrong-import-position
from studio import zone  # pylint: disable=wrong-import-position


def draws(data):
    """Client captures group matching draws without DAT placement IDs."""
    result = {}
    indices = data.get('indices')
    for i, item in enumerate(zone.ITEM.iter_unpack(data['items']), 1):
        if not item[1]:
            continue
        texture = data['textures'][item[1] - 1]['hash']
        placement = indices[item[5]] if indices is not None else None
        key = (placement, f'{item[8]:016x}', f'{texture:016x}')
        result.setdefault(key, []).append(i)
    return result


def mask_for(image, ids):
    """Decode the Studio pick buffer. A neighboring copy does not count."""
    pixels = np.asarray(image.convert('RGB'), dtype=np.int32) @ [1, 256, 65536]
    return np.isin(pixels, ids)


def measure(image, ids):
    """Count visible target pixels and check the center ray."""
    mask = mask_for(image, ids)
    h, w = mask.shape
    center = bool(mask[h // 2, w // 2])
    return dict(center=center, coverage=round(100 * mask.mean(), 4))


def select(rows, count):
    """Take a close and a wide view when both pass visibility checks."""
    valid = [r for r in rows if r['center'] and .5 <= r['coverage'] <= 75]
    result = []
    for framing in ('detail', 'context'):
        choices = [r for r in valid if r['framing'] == framing]
        if choices and len(result) < count:
            result.append(choices[0])
    result.extend(r for r in valid if r not in result)
    return result[:count]


def render_ids(viewer, scene, output, log_path, *options):
    """Read IDs in the source draw order, without pack replacements."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('FFXI_PBR_', 'FFXI_STUDIO_', 'FFXI_FRAME_'))}
    with log_path.open('xb') as log:
        subprocess.run([viewer, scene, output, *options, '--draw-ids',
                        '--frames=1'], check=True, env=env, stdout=log,
                       stderr=subprocess.STDOUT)


def _verify(viewer, scene, data, rows, out):
    route = out / 'route.csv'
    with route.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerows(r['camera'] for r in rows)
    folder = out / 'ids'
    render_ids(viewer, scene, folder, out / 'visibility.log',
               f'--route={route}')
    mapping = draws(data)
    for i, row in enumerate(rows):
        key = row['placement'], row['mesh'], row['texture']
        with Image.open(folder / f'{i:04d}.png') as image:
            row.update(measure(image, mapping[key]))
        row['frame'] = i
    _save(out / 'candidates.json', rows)


def _save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def _visit(args, record):
    number = record['zone']
    pairs = [(m.get('mesh'), m.get('texture')) for m in record['meshes']]
    groups, source = scout.routes(args.db, number, pairs, args.game,
                                   args.limit, record.get('digest'))
    folder = args.out / str(number)
    folder.mkdir()
    rows = [row for group in groups for row in group]
    scene = folder / 'zone.xiscene'
    camera = ','.join(map(str, rows[0]['camera']))
    data = zone.from_dat(number, source, camera)
    del source
    with scene.open('xb') as stream:
        plistlib.dump(data, stream, fmt=plistlib.FMT_BINARY)
    fingerprint = hashlib.sha256(scene.read_bytes()).hexdigest()
    _verify(args.viewer, scene, data, rows, folder)
    for group in groups:
        selected = select(group, args.picks)
        print(f"Zone {number} · {group[0]['mesh']} · {len(selected)} "
              f"selected from {len(group)} candidates", flush=True)
        if not selected:
            raise ValueError(f'No verified view. Inspect {folder}')
        for item in selected:
            name = f"{number} · {item['model']} · {item['framing']}"
            png = folder / 'ids' / f"{item['frame']:04d}.png"
            yield dict(item, name=name, scene=f'{number}/zone.xiscene',
                       digest=fingerprint, geometry=bool(args.report),
                       id_digest=hashlib.sha256(png.read_bytes()).hexdigest())


def _collect(args, record):
    return list(_visit(args, record))


def collect(args, records):
    """Preserve input order even when larger zones take longer to finish."""
    if len({r['zone'] for r in records}) != len(records):
        raise ValueError('Combine targets from the same zone in one record')
    if args.jobs == 1 or len(records) == 1:
        return [v for record in records for v in _visit(args, record)]
    with futures.ProcessPoolExecutor(min(args.jobs, len(records))) as pool:
        groups = pool.map(_collect, [args] * len(records), records)
        return [view for group in groups for view in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--viewer', type=Path, default=suite.VIEWER)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--picks', type=int, default=2)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--report', type=Path, help='Expansion report')
    source.add_argument('--zone', type=int)
    parser.add_argument('--mesh')
    parser.add_argument('--texture')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('Expected a positive job count')
    if not 1 <= args.picks <= args.limit <= 128:
        parser.error('Expected 1 <= picks <= limit <= 128')
    if args.out.resolve().is_relative_to(args.game.resolve()):
        parser.error('Choose a folder outside the game')
    try:
        if args.report:
            if args.mesh or args.texture:
                parser.error('Use --zone with individual hashes')
            records = json.loads(args.report.read_text(encoding='utf-8'))[
                'zones']
        else:
            target = dict(mesh=args.mesh, texture=args.texture)
            records = [dict(zone=args.zone, meshes=[target])]
        args.out.mkdir(parents=True)
        if not records or any(not isinstance(r['zone'], int) or not r['meshes']
                              for r in records):
            raise ValueError('Expected zones with mesh targets')
        views = collect(args, records)
        _save(args.out / 'views.json', views)
    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error,
            subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
