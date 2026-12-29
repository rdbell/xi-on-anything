"""Build one compact texture pack from a local FFXI installation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import pbr_cook
from pbr import world_check
from pbr import world_gallery
from pbr import world_index as index
from pbr import world_replay

SUFFIXES = ('.mat', '_albedo.dds', '_normal.dds', '_orm.dds')
PACK = dict(name="Vana'diel", version=1, priority=40, materials_dir='materials',
            zones_dir='zones', models_dir='models')


def digest(path):
    """Fingerprint content even when file timestamps are preserved."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(slot, key):
    """Every cache entry must contain exactly one complete set of maps."""
    return {s: digest(slot / (key + s)) for s in SUFFIXES}


def verified(slot, key):
    """Treat interrupted writes and changed bytes as misses."""
    try:
        saved = json.loads((slot / 'manifest.json').read_text(encoding='utf-8'))
        return saved == manifest(slot, key)
    except (ValueError, OSError):
        return False


def store(cache, folder, key, slot):
    """Move all four files into the cache together."""
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp) / 'entry'
        stage.mkdir()
        for suffix in SUFFIXES:
            name = key + suffix
            shutil.copyfile(folder / name, stage / name)
        hashes = manifest(stage, key)
        (stage / 'manifest.json').write_text(json.dumps(hashes),
                                             encoding='utf-8')
        if slot.exists():
            slot.rename(Path(tmp) / 'rejected')
        stage.rename(slot)


class Builder:
    """Share one model and verified material cache across all zones."""

    def __init__(self, args, temp):
        self.args = args
        self.temp = temp
        self.cooker = Path(pbr_cook.binary_path())
        if pbr_cook.needs_build(self.cooker):
            if not pbr_cook.build_cooker(str(self.cooker)):
                raise RuntimeError('Could not build the texture cooker')
        self.binary = digest(self.cooker)
        self.cache = args.cache
        self.params = None
        self.model = None
        if args.weights:
            module = Path(__file__).with_name('pbr') / 'world_guide.py'
            self.model = [digest(args.weights), args.device, digest(module)]

    def entry(self, row):
        """Include all inputs that change a native or reconstructed map."""
        key = row['hash']
        guide = None
        if self.args.art_dir and row['color'] != 'source':
            path = self.args.art_dir / (key + '.png')
            if path.is_file():
                guide = path
        if guide:
            color = digest(guide)
        elif self.model and row['color'] != 'source':
            color = self.model
        else:
            color = None
        row['input'] = ('png' if guide else 'model' if color else 'source')
        fields = ('hash', 'finish', 'protect', 'tileable', 'alpha', 'class',
                  'name', 'cat', 'w', 'h')
        spec = [self.binary, color, [row[k] for k in fields]]
        stone = (row['alpha'] == 'opaque' and
                 row['finish'] in ('stone', 'light-mortar', 'dark-mortar'))
        if self.args.reconstruct_stone and (
                stone or row['finish'] == 'masked-mortar'):
            spec.append('reconstruct-stone')
        signature = hashlib.sha256(json.dumps(spec).encode()).hexdigest()
        return row, guide, self.cache / signature

    def prepare(self, row, guide, art):
        """Only supply art for selected hashes in this batch."""
        dest = art / (row['hash'] + '.png')
        if guide:
            shutil.copyfile(guide, dest)
        elif row['input'] == 'model':
            from pbr import world_guide  # pylint: disable=import-outside-toplevel
            if self.params is None:
                self.params = world_guide.load(self.args.weights,
                                               self.args.device)
            raw = index.source(self.temp, row)
            image = world_guide.restore(raw, row, self.params)
            image.save(dest, compress_level=1)

    def cook(self, entries):
        """Limit each call to the first archive containing each texture."""
        with tempfile.TemporaryDirectory(dir=self.temp) as tmp:
            pack = Path(tmp) / 'pack'
            art = Path(tmp) / 'art'
            art.mkdir()
            zones = sorted({r['zone'] for r, _, _ in entries})
            cmd = [self.cooker, '--game', self.args.game, '--zones',
                   ','.join(map(str, zones)), '--out', pack, '--compact',
                   '--art-dir', art, '--jobs', str(self.args.jobs)]
            if self.args.reconstruct_stone:
                cmd.append('--reconstruct-stone')
            for row, guide, _ in entries:
                self.prepare(row, guide, art)
                finish = row['finish']
                if finish.endswith('mortar'):
                    cmd.extend(['--' + finish, row['hash']])
                else:
                    cmd.extend(['--detail', finish, row['hash']])
            subprocess.run(cmd, check=True, stderr=subprocess.PIPE, text=True)
            for row, _, slot in entries:
                store(self.cache, pack / 'materials', row['hash'], slot)

    def build(self, rows, result):
        """Resume from complete entries and exclude flagged maps."""
        self.cache.mkdir(parents=True, exist_ok=True)
        dest = result / 'materials'
        dest.mkdir()
        entries = [self.entry(r) for r in rows if r['finish']]
        misses = [e for e in entries if not verified(e[2], e[0]['hash'])]
        misses.sort(key=lambda e: (e[0]['zone'], e[0]['hash']))
        print(f'Reused {len(entries) - len(misses)} of {len(entries)}')
        for start in range(0, len(misses), 64):
            batch = misses[start:start + 64]
            self.cook(batch)
            print(f'Cooked {start + len(batch)}/{len(misses)}', flush=True)

        def inspect(entry):
            row, _, folder = entry
            key = row['hash']
            raw = index.source(self.temp, row)
            metrics = world_check.check(folder, row, raw)
            row['flags'] = metrics['flags']
            if metrics['flags']:
                row['decision'] = 'flagged'
            else:
                for suffix in SUFFIXES:
                    name = key + suffix
                    shutil.copyfile(folder / name, dest / name)
            return dict(hash=key, **metrics)

        with ThreadPoolExecutor(max_workers=min(self.args.jobs, 6)) as pool:
            checks = list(pool.map(inspect, entries))
        if checks:
            index.write_csv(result / 'checks.csv', checks)
        if any(not c['flags'] for c in checks):
            (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                              encoding='utf-8')
        return len(entries) - len(misses)


def reports(result, rows, zones, empty, reused, scan_only):
    """Separate archive coverage from the QA-approved material count."""
    counts = Counter(row['decision'] for row in rows)
    included = [r for r in rows if not scan_only and r['decision'] in
                ('automatic', 'reviewed')]
    coverage = Counter(z for r in included for z in r['zones'].split())
    totals = Counter(z for r in rows for z in r['zones'].split())
    summary = dict(scanned=len(zones) - len(empty), empty=empty,
                   unique=len(rows), references=sum(totals.values()),
                   decisions=counts, included=len(included), reused=reused,
                   zones_with_maps=len(coverage), uses=sum(coverage.values()))
    (result / 'summary.json').write_text(json.dumps(summary, indent=2),
                                         encoding='utf-8')
    for row in rows:
        row.setdefault('input', '')
        row.setdefault('flags', '')
    index.write_csv(result / 'inventory.csv', rows)
    queue = [r for r in rows if r['decision'] not in
             ('excluded', 'reviewed', 'automatic')]
    index.write_csv(result / 'review.csv', queue, list(rows[0]))
    index.write_csv(result / 'zones.csv', [
        dict(zone=z, textures=totals[str(z)], included=coverage[str(z)])
        for z in zones])
    print(json.dumps(summary, indent=2))


def run(args):
    """Stage all results beside the destination before publishing them."""
    if args.out.exists() or args.out.is_relative_to(args.game):
        raise ValueError('Choose a new output folder outside the game')
    if not args.cache:
        args.cache = (args.out.parent / '.pbr-cache').resolve()
    if args.cache.is_relative_to(args.game):
        raise ValueError('Choose a cache outside the game')
    if args.cache.is_relative_to(args.out):
        raise ValueError('Keep the cache outside the pack')
    zones = index.zone_ids(args.zones)
    rules = index.decisions(args.recipes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp)
        result = temp / 'result'
        result.mkdir()
        if args.compare:
            world_replay.compare(args.compare, result / 'replay')
        builder = Builder(args, temp)
        groups, empty = index.scan(builder.cooker, args.game, zones, temp,
                                   args.jobs)
        rows = index.catalog(groups, rules, temp)
        if args.foliage_only:
            for row in rows:
                if row['finish'] != 'foliage':
                    row.update(finish='', decision='excluded')
        print(f'Found {len(rows)} textures. Empty zones {empty}', flush=True)
        reused = 0 if args.scan_only else builder.build(rows, result)
        reports(result, rows, zones, empty, reused, args.scan_only)
        if not args.no_gallery:
            world_gallery.publish(temp, result, rows, args.jobs)
        result.rename(args.out)


def main():
    """Build from local files only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--zones', default='1-299')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--foliage-only', action='store_true',
                        help='Only build reviewed leaf cutouts')
    parser.add_argument('--reconstruct-stone', action='store_true',
                        help='Separate baked light and roughness on stone')
    parser.add_argument('--no-gallery', action='store_true')
    parser.add_argument('--scan-only', action='store_true')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--recipes', type=Path)
    parser.add_argument('--art-dir', type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--device', default='cpu',
                        choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--compare', nargs=2, type=Path,
                        metavar=('BEFORE', 'AFTER'))
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error('Choose between 1 and 16 jobs')
    for key in ('game', 'out', 'cache', 'art_dir', 'weights', 'recipes'):
        value = getattr(args, key)
        if value:
            setattr(args, key, value.expanduser().resolve())
    if not args.game.is_dir() or (args.art_dir and not args.art_dir.is_dir()):
        parser.error('Check the game and art folders')
    try:
        run(args)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr or str(error))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
