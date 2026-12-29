"""Import Studio measurements and local remaster archives without game data."""

import csv
import hashlib
import json
import re
import statistics

from studio import ledger


def _expansion(zone):
    """Group by area family. Leave special instances unclassified."""
    if zone in (15, 45, 132, 215, 216, 217, 218, 253, 254, 255):
        return 'Abyssea'
    if zone in (129, 136, 137, 138, 155, 156, 164, 171, 175, 182,
                251) or 80 <= zone <= 99:
        return 'WotG'
    if zone in (113, 114, 121, 122, 123, 124, 125, 128, 130, 134, 135,
                153, 154, 159, 160, 163, 168, 173, 174, 176, 177, 178,
                179, 180, 181, 185, 186, 187, 188, 201, 202, 203, 205,
                207, 208, 209, 211, 212, 213, 226, 247, 250, 252):
        return 'RoZ'
    for lo, hi, name in ((1, 44, 'CoP'), (46, 79, 'ToAU'), (256, 284, 'SoA'),
                         (288, 293, 'RoV'), (294, 297, 'Divergence'),
                         (100, 112, 'Classic'), (115, 120, 'Classic'),
                         (126, 127, 'Classic'), (139, 172, 'Classic'),
                         (184, 184, 'Classic'), (190, 198, 'Classic'),
                         (220, 225, 'Classic'), (230, 249, 'Classic')):
        if lo <= zone <= hi:
            return name
    return 'Other'


def catalog(db, path, names=None):
    """Read one catalog snapshot. Keep queue state independent of rebuilds."""
    labels = {r['zone']: r['name'] for r in db.execute('SELECT * FROM zones')}
    labels.update({235: 'Bastok Markets', 230: "Southern San d'Oria",
                   241: 'Windurst Woods', 104: 'Jugner Forest',
                   123: 'Yuhtunga Jungle'})
    if names:
        source = names.read_text(encoding='utf-8')
        labels.update({int(k): v for k, v in
                       re.findall(r'id=(\d+),en="([^"]+)"', source)})
    db.execute('ATTACH DATABASE ? AS atlas',
               (path.resolve(strict=True).as_uri() + '?mode=ro',))
    if db.execute('PRAGMA atlas.user_version').fetchone()[0] != 1:
        raise ValueError('Expected a version 1 Studio catalog')
    db.execute('DELETE FROM zones')
    db.execute('DELETE FROM assets')
    for z, status, digest in db.execute(
            'SELECT zone,status,digest FROM atlas.zones'):
        db.execute('INSERT INTO zones VALUES (?,?,?,?,?,0,0,0)',
                   (z, labels.get(z, f'Zone {z}'), _expansion(z),
                    status, digest))
    db.execute("""
        UPDATE zones AS z SET (textures,included)=(
          SELECT count(DISTINCT texture),
            count(DISTINCT CASE WHEN decision IN ('automatic','reviewed')
                                THEN texture END)
          FROM atlas.textures LEFT JOIN atlas.materials USING(texture)
          WHERE zone=z.zone),
          draws=(SELECT count(*) FROM atlas.instances WHERE zone=z.zone)
    """)
    db.execute("""
        INSERT INTO assets
        SELECT zone,mesh,texture,min(model),material,decision,
               count(DISTINCT placement)
        FROM atlas.instances LEFT JOIN atlas.materials USING(texture,material)
        WHERE mesh != '0000000000000000' GROUP BY zone,mesh,texture
    """)


def recipes(db, path):
    """Use only versions and confidence recorded by the baker."""
    data = json.loads(path.read_text(encoding='utf-8'))
    source = str(path.resolve())
    db.execute('DELETE FROM recipes WHERE path=?', (source,))
    db.execute('DELETE FROM exceptions WHERE path=?', (source,))
    for group in data.get('zones', [data]):
        for row in group['meshes']:
            if not row.get('output'):
                db.execute('INSERT INTO exceptions VALUES(?,?,?,?)',
                           (source, group['zone'], row.get('name'),
                            row.get('recipe', 'No output')))
                continue
            match = {True: 'exact', False: 'shape', None: 'selected'}
            db.execute('INSERT INTO recipes VALUES(?,?,?,?,?,?,?,?,?)',
                       (source, group['zone'], row['mesh'], row['texture'],
                        row.get('recipe') or data['recipe'],
                        data.get('version'), match[row.get('exact')],
                        group.get('digest'), row.get('confidence')))
    for row in data.get('skipped', []):
        db.execute('INSERT INTO exceptions VALUES(?,?,?,?)',
                   (source, row['zone'], row['model'], row['reason']))


def _save(db, path, key, views):
    data = json.dumps(views, allow_nan=False, ensure_ascii=False)
    digest = hashlib.sha256(data.encode()).hexdigest()
    source = str(path.resolve())
    prev = db.execute('SELECT digest,experiment FROM runs WHERE path=?',
                      (source,)).fetchone()
    if prev and tuple(prev) != (digest, key):
        raise ValueError(f'Archived study changed. Use a new folder for {path}')
    db.execute('INSERT OR IGNORE INTO runs VALUES (?,?,?,?)',
               (source, key, digest, data))


def study(db, folder, key=None):
    """Pair candidates only with their own baseline, excluding references."""
    path = folder / 'results.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    base, *others = data['profiles']
    views = []
    for view in data['views']:
        for name in others:
            if name in data.get('reference', []):
                continue
            files = [(folder / view['folder'] / f'{p}.png').resolve()
                     for p in (base, name)]
            if any(not p.is_relative_to(folder.resolve()) for p in files):
                raise ValueError('Image outside study')
            metrics = view['metrics']
            row = metrics[name]
            views.append(dict(
                name=view['name'], zone=view['zone'], candidate=name,
                kind='DAT' if view['preview'] else 'Studio',
                before=str(files[0]), after=str(files[1]),
                gpu=[metrics[base].get('gpu_ms'), row.get('gpu_ms')],
                memory=[metrics[base].get('memory_mb'), row.get('memory_mb')],
                metrics=row, alerts=view['alerts'][name],
                mesh=view.get('mesh'), texture=view.get('texture'),
                control=view.get('control', False),
                frames=data['benchmark'], repeat=data['repeat']))
    if not views:
        raise ValueError('Expected candidate measurements')
    report = folder.parent / 'trial/report.json'
    recipe = None
    if folder.name == 'review' and report.is_file():
        recipes(db, report)
        recipe = json.loads(report.read_text(encoding='utf-8'))['recipe']
    if not key:
        key = str(folder.resolve())
        title = folder.parent.name if folder.name == 'review' else folder.name
        ledger.record(db, key, title, 'Compare against ' + base,
                      recipe or 'Scene Studio', str(folder / 'index.html'))
    _save(db, path, key, views)


# Only final comparisons with known cameras and profiles belong here.
_ARCHIVE = [
    ('geometry', 'geometry-study', 'hd', 'geo',
     {235: 'dusk left threshold market moon'}),
    ('arches', 'silhouettes', 'before', 'refine',
     {235: 'passage cask fountain vault rail arcade viaduct fence pot '
           'shop air4 lanterns street stalls'}),
    ('cities', 'city-detail', 'before', 'pack',
     {230: 'market stack planter garden', 235: 'cask shop fountain lanterns',
      238: 'store cupboard', 239: 'seller jars covered porch'}),
    ('verdure', 'verdure', 'base', 'pack',
     {230: 'terrace alley box square close dusktree',
      238: 'ferns grovebank roots nightbank',
      239: 'fruit jars linden shrub grove-sunrise porch seller',
      196: 'gusgen', 235: 'control', 109: 'marsh'}),
    ('coast', 'remaster-shift/review', 'before', 'after',
     {248: 'selbina', 235: 'shop lanterns threshold crates evening street',
      102: 'meadow', 249: 'port mhaura', 239: 'star', 238: 'stilt waters',
      104: 'jugner jugner-afternoon', 241: 'windurst', 230: 'counter guild',
      87: 'past', 123: 'jungle'}),
    ('cloud', 'cloudlight', 'before', 'after',
     {235: 'street market night portico quay'}),
    ('world', 'vanadiel/pack/replay', 'before', 'after',
     {123: '0', 196: '1', 126: '2', 130: '3', 24: '4', 50: '5'}),
    ('haze', 'metal-haze-zones/review', 'before', 'after',
     {235: 'bastok-markets', 130: 'ru-aun-gardens',
      24: 'lufaise-meadows', 50: 'whitegate'}),
]


def _timings(folder):
    times = {}
    for path in folder.glob('timing*/samples.csv'):
        with path.open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                name = row.get('scene') or row['view']
                ms = float(row.get('gpu_ms') or row['busy_ms'])
                times.setdefault((name, row['mode']), []).append(ms)
    return {k: statistics.median(v) for k, v in times.items()}


def _legacy(db, folder, key, modes, cameras):
    times = _timings(folder)
    views = []
    for zone, shots in cameras.items():
        for shot in shots.split():
            files = [folder / f'{shot}-{mode}.png' for mode in modes]
            if key == 'cloud':
                files = [p.with_suffix('.jpg') for p in files]
            if key == 'haze':
                files = [folder / mode / f'{shot}.png' for mode in modes]
            if not all(p.is_file() for p in files):
                continue
            control = key == 'verdure' and shot in (
                'control', 'gusgen', 'marsh')
            views.append(dict(
                name=shot, zone=zone, control=control,
                kind='Replay' if key in ('world', 'haze') else 'Studio',
                before=str(files[0]), after=str(files[1]), alerts=[],
                gpu=[times.get((shot, m)) for m in modes]))
    if views:
        _save(db, folder, key, views)


def _live(db, folder):
    path = folder / 'timing.csv'
    if not path.is_file():
        return
    with path.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    views = []
    for key, zone, name in [('selbina', 248, 'Selbina'),
                            ('bastok', 235, 'Bastok'),
                            ('meadow', 102, 'La Theine')]:
        group = [r for r in rows if r['Location'].startswith(name)]
        times = [statistics.median(float(r[k]) for r in group) for k in
                 ('Earlier HD ms', 'Current HD ms', 'Change ms')]
        views.append(dict(name=group[0]['Location'], zone=zone, kind='Client',
                          before=str(folder / f'{key}-a1/native/000.png'),
                          after=str(folder / f'{key}-b1/native/000.png'),
                          alerts=[], gpu=times[:2], paired=times[2],
                          repeat=len(group)))
    _save(db, path, 'coast', views)


def backfill(db, build):
    _live(db, build / 'remaster-shift/review/live')
    for key, folder, first, second, cameras in _ARCHIVE:
        if (build / folder).is_dir():
            _legacy(db, build / folder, key, (first, second), cameras)
    for path in sorted((build / 'verdure').glob('[0-9]*.json')):
        recipes(db, path)
    for key, directory in [('trees', 'atlas/final'),
                           ('props', 'throughput/final/review'),
                           ('props', 'throughput/native-report'),
                           ('normals', 'throughput/lighting'),
                           ('combined', 'throughput/combined/review')]:
        folder = build / directory
        if (folder / 'results.json').is_file():
            study(db, folder, key)
