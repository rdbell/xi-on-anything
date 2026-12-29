"""Run a local geometry trial from catalog selection to a review gallery."""

import argparse
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import world_index  # pylint: disable=wrong-import-position
from studio import expand  # pylint: disable=wrong-import-position
from studio import study  # pylint: disable=wrong-import-position
from studio import suite  # pylint: disable=wrong-import-position
from studio import survey  # pylint: disable=wrong-import-position


def combine(folders, out):
    """Keep unrelated improvements, including those in the same zone."""
    if out.exists():
        raise ValueError('Choose a new combined geometry folder')
    packs = {}
    for folder in folders:
        if not folder.is_dir():
            raise ValueError(f'Missing geometry folder at {folder}')
        for path in sorted(folder.glob('*.xigeo')):
            number = int(path.stem)
            if path.name != f'{number}.xigeo':
                raise ValueError(f'Unexpected zone filename {path}')
            packs.setdefault(number, []).append(path)
    out.mkdir()
    for number, paths in packs.items():
        merged = {}
        for path in paths:
            data = study.entries(path, number, payload=True)
            if merged.keys() & data.keys():
                raise ValueError(f'Duplicate geometry target in {path}')
            merged.update(data)
        geometry.write_pack(out, number, merged)


def prepare(profiles, out):
    """Derive both profiles from the first entry so only geometry changes."""
    specs = json.loads(profiles.read_text(encoding='utf-8'))
    if not isinstance(specs, dict) or not specs:
        raise ValueError('Expected a baseline profile')
    spec = next(iter(specs.values()))
    root = profiles.parent
    spec['packs'] = [str((root / p).resolve()) for p in spec['packs']]
    folders = []
    if spec.get('geometry'):
        base = (root / spec['geometry']).resolve()
        spec['geometry'] = str(base)
        folders.append(base)
    path = out / 'profiles.json'
    data = dict(Baseline=spec, Trial=dict(spec, geometry='geometry'))
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    combine([*folders, out / 'trial'], out / 'geometry')
    study.read_profiles(path)
    return path


def run(args):
    root = args.out
    if root.resolve().is_relative_to(args.game.resolve()):
        raise ValueError('Choose an output folder outside the game')
    if args.jobs < 1 or args.repeat < 1:
        raise ValueError('Expected positive jobs and repeats')
    start = time.monotonic()
    zones = None
    if args.zones != 'auto':
        zones = world_index.zone_ids(args.zones)
    elif args.recipe == 'trees':
        zones = expand.discover(args.db)
    root.mkdir(parents=True)
    report = expand.build(args.game, args.db, zones, root / 'trial',
                          args.recipe, args.jobs)
    profiles = prepare(args.profiles, root)
    baked = time.monotonic()
    print(f"{report['placements']} placements in {len(report['zones'])} zones",
          flush=True)
    folder = root / 'survey'
    folder.mkdir()
    options = argparse.Namespace(
        db=args.db, game=args.game, viewer=args.viewer, out=folder,
        limit=8, picks=2, jobs=args.jobs, report=root / 'trial/report.json')
    views = survey.collect(options, report['zones'])
    path = folder / 'views.json'
    path.write_text(json.dumps(views, indent=2), encoding='utf-8')
    scouted = time.monotonic()
    code = study.main([
        '--profiles', str(profiles), '--viewer', str(args.viewer),
        '--views', *map(str, args.views), str(path), '--benchmark', '0',
        '--jobs', str(args.jobs), '--repeat', str(args.repeat),
        '--out', str(root / 'review')])
    end = time.monotonic()
    times = dict(bake=baked - start, survey=scouted - baked,
                 review=end - scouted, total=end - start)
    (root / 'seconds.json').write_text(json.dumps(times, indent=2),
                                       encoding='utf-8')
    print(f"Total {times['total']:.2f} s")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('--db', required=True, type=Path)
    parser.add_argument('--profiles', required=True, type=Path,
                        help='Use the first profile as the baseline')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--viewer', type=Path, default=suite.VIEWER)
    parser.add_argument('--views', nargs='+', type=Path, default=[])
    parser.add_argument('--zones', default='auto')
    parser.add_argument('--recipe', choices=['props', 'trees'], required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=2)
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, TypeError, KeyError, sqlite3.Error,
            struct.error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
