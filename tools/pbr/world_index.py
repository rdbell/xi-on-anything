"""Index local zone textures and choose one finish for each shared hash."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageStat

FINISHES = {'light-mortar', 'dark-mortar', 'wood', 'cloth', 'stone', 'tile',
            'metal', 'trim', 'surface', 'foliage', 'hold', 'masked-mortar'}
SENSITIVE = re.compile(
    r'sign|mark|moji|font|logo|icon|map_|text|kanban|hata|flag|crest|badge|'
    r'light|glow|lamp|fire|lava|flare|water|nami|umi|ef_|door|hyousik|tokei|'
    r'warp|cryst|moya|magic|bg_spec',
    re.I)


def zone_ids(spec):
    """Expand the cooker ranges in a stable order."""
    result = set()
    for part in spec.split(','):
        start, sep, end = part.partition('-')
        low, high = int(start), int(end if sep else start)
        if not 1 <= low <= high <= 299:
            raise ValueError(f'Invalid zone range {part}')
        result.update(range(low, high + 1))
    return sorted(result)


def recipes(path):
    """Read hash overrides, including source-space protection rectangles."""
    overrides = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['hash']
            if not re.fullmatch('[0-9a-f]{16}', key) or key in overrides:
                raise ValueError(f'Invalid or repeated hash {key}')
            if row['finish'] not in FINISHES or row['color'] not in (
                    'guide', 'source', ''):
                raise ValueError(f'Invalid finish or color for {key}')
            if row['protect']:
                box = list(map(int, row['protect'].split()))
                if (len(box) != 4 or not 0 <= box[0] <= box[2] or
                        not 0 <= box[1] <= box[3]):
                    raise ValueError(f'Invalid protection rectangle for {key}')
            overrides[key] = row
    return overrides


def scan(cooker, game, zones, folder, jobs):
    """Collect per-zone references before discarding duplicate source data."""
    def read(zone):
        target = folder / str(zone)
        target.mkdir()
        report = target / 'index.tsv'
        subprocess.run([cooker, '--game', game, '--zones', str(zone),
                        '--dry-run', '--report', report, '--source-dir',
                        target], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, text=True)
        with report.open(encoding='utf-8', errors='replace') as stream:
            return list(csv.DictReader(stream, delimiter='\t',
                                       quoting=csv.QUOTE_NONE))

    groups = defaultdict(list)
    empty = []
    with ThreadPoolExecutor(max_workers=min(8, jobs)) as pool:
        for zone, rows in zip(zones, pool.map(read, zones)):
            if not rows:
                empty.append(zone)
            for row in rows:
                key = row['hash']
                path = folder / str(zone) / (key + '.rgba')
                if path.stat().st_size != 4 * int(row['w']) * int(row['h']):
                    raise ValueError(f'Bad source length for {key}')
                if groups[key]:
                    path.unlink()
                row['zone'] = zone
                groups[key].append(row)
    if not groups:
        raise ValueError('No zone textures found. Check --game and --zones.')
    return groups, empty


def source(folder, row):
    """Read the exact RGBA bytes used by the native cooker."""
    path = folder / str(row['zone']) / (row['hash'] + '.rgba')
    size = int(row['w']), int(row['h'])
    return Image.frombytes('RGBA', size, path.read_bytes())


def choose(group, overrides):
    """Return a finish or the reason this texture stays original."""
    row = group[0]
    if all(r['cat'] != 'model' or r['class'] == 'skip' for r in group):
        return '', 'excluded'
    if len({(r['cat'], r['class'], r['alpha'], r['w'], r['h'], r['tileable'])
            for r in group}) > 1:
        return '', 'conflict'
    rule = overrides.get(row['hash'])
    if rule and rule['finish'] == 'hold':
        return '', 'held'
    if row['alpha'] == 'soft' or max(int(row['w']), int(row['h'])) > 1024:
        return '', 'unsupported'
    if rule:
        if rule['finish'] == 'foliage' and row['alpha'] != 'cutout':
            return '', 'unsupported'
        if rule['finish'] == 'masked-mortar' and (
                row['alpha'] != 'cutout' or row['class'] != 'trim'):
            return '', 'unsupported'
        return rule['finish'], 'reviewed'
    if row['alpha'] != 'opaque' or row['class'] in ('ice', 'foliage'):
        return '', 'mask or special'
    if any(SENSITIVE.search(r['name']) for r in group):
        return '', 'protected'
    return 'surface', 'automatic'


def low_contrast(image):
    """Avoid adding texture to near-black masks and flat fills."""
    sample = image.convert('RGB').resize((32, 32))
    stats = ImageStat.Stat(sample)
    return max(stats.mean) < 12 or max(stats.stddev) < 2


def catalog(groups, overrides, folder):
    """Prioritize widely reused materials for review."""
    rows = []
    for key, group in groups.items():
        row = group[0].copy()
        row['finish'], row['decision'] = choose(group, overrides)
        if row['decision'] == 'automatic' and low_contrast(source(folder, row)):
            row['finish'], row['decision'] = '', 'flat or dark'
        rule = overrides.get(key, {})
        row['protect'] = rule.get('protect', '')
        if row['protect']:
            _, _, right, bottom = map(int, row['protect'].split())
            if right >= int(row['w']) or bottom >= int(row['h']):
                raise ValueError(f'Protection outside source for {key}')
        row['color'] = rule.get('color', 'guide')
        row['uses'] = len(group)
        row['zones'] = ' '.join(str(r['zone']) for r in group)
        row['names'] = ' '.join(sorted({r['name'] for r in group}))
        rows.append(row)
    return sorted(rows, key=lambda r: (-r['uses'], r['hash']))


def write_csv(path, rows, fields=None):
    """Write a table even when all rows were filtered out."""
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def decisions(custom):
    """Local judgments take precedence over the bundled recipes."""
    table = recipes(Path(__file__).with_name('finishes.csv'))
    if custom:
        table.update(recipes(custom))
    return table
