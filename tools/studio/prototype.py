"""Render three first looks against a frozen Scene Studio baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import compare  # pylint: disable=wrong-import-position
from studio import study  # pylint: disable=wrong-import-position


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _settings(args, base):
    flags = base.copy()
    for item in args.switch:
        key, sep, value = item.partition('=')
        if (not sep or not re.fullmatch(r'FFXI_[A-Z0-9_]+', key) or
                key in ('FFXI_PBR_PACKS', 'FFXI_PBR_GEOMETRY', 'FFXI_GAME',
                        'FFXI_FRAME_DUMP', 'FFXI_PBR_DUMP', 'FFXI_STUDIO_DIR')):
            raise ValueError(f'Invalid switch {item}')
        flags[key] = value
    packs = []
    for pack in args.pack:
        if not (pack / 'pack.json').is_file():
            raise ValueError(f'Missing pack at {pack}')
        packs.append(str(pack.resolve()))
    if flags['FFXI_PBR_PACKS']:
        packs.extend(flags['FFXI_PBR_PACKS'].split(os.pathsep))
    if len(packs) > 128:
        raise ValueError('Too many packs')
    flags['FFXI_PBR_PACKS'] = os.pathsep.join(packs)
    if args.geometry:
        if not args.geometry.is_dir():
            raise ValueError(f'Missing geometry at {args.geometry}')
        flags['FFXI_PBR_GEOMETRY'] = str(args.geometry.resolve())
    return flags


def _inputs(names, root):
    rows = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if len(set(names)) != 3:
        raise ValueError('Choose three distinct views')
    for name in names:
        if name not in rows or Path(name).name != name:
            raise ValueError(f'Unknown view {name}')
        row = rows[name]
        png = root / (name + '.png')
        if (_digest(png) != row['png'] or
                _digest(Path(row['path'])) != row['digest']):
            raise ValueError(f'Changed inputs for {name}')
        yield dict(name=name, **row), png


def run(args):
    """Reuse verified reference frames. Run the trial once per view."""
    root = args.reference or args.against.parent / 'reference'
    source = args.against.read_bytes()
    base_hash = hashlib.sha256(source).hexdigest()
    pin = root / 'baseline.sha256'
    if pin.exists() and pin.read_text(encoding='ascii').strip() != base_hash:
        raise ValueError('Reference frames belong to a different baseline')
    base = json.loads(source)
    viewer = Path(base['viewer'])
    if _digest(viewer) != base['binary']:
        raise ValueError('Baseline viewer changed')
    trial = (args.viewer or viewer).resolve(strict=True)
    flags = _settings(args, base['flags'])
    inputs = list(_inputs(args.views, root))
    args.out.mkdir(parents=True)
    views = []
    for index, (row, png) in enumerate(inputs):
        folder = args.out / f'{index:03}'
        folder.mkdir()
        baseline = folder / 'HD.png'
        target = folder / 'Trial.png'
        shutil.copyfile(png, baseline)
        counts = study.expected_counts({'Trial': flags}, int(row['zone']),
                                       {}, ())
        command = [trial, row['path'], target, '--frames=32']
        sample = compare._render(  # pylint: disable=protected-access
            command, flags, folder / 'trial.log', 0, counts['Trial'],
            timeout=45, clean=True)
        with Image.open(baseline, formats=['PNG']) as before, Image.open(
                target, formats=['PNG']) as after:
            if after.size != before.size:
                raise ValueError(f'Frame size changed in {folder}')
            after.load()
            before.load()
        views.append(dict(row, folder=folder.name, sample=sample,
                          trial_png=_digest(target)))
        print(row['name'], folder, flush=True)
    report = dict(stage='prototype', against=str(args.against.resolve()),
                  baseline=base_hash, viewer=str(trial),
                  binary=_digest(trial), flags=flags, frames=32, views=views)
    (args.out / 'prototype.json').write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main(argv=None):
    """Render a named prototype outside the full benchmark suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--against', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--viewer', type=Path)
    parser.add_argument('--pack', action='append', type=Path, default=[])
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--switch', action='append', default=[])
    parser.add_argument('views', nargs=3)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, KeyError, ValueError, RuntimeError,
            subprocess.TimeoutExpired) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
