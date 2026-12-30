"""Check Studio material precedence and geometry payloads before rendering."""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile

ZERO = '0' * 16
SLOTS = ('mat', 'albedo', 'normal', 'orm')
KEY = r'([0-9a-f]{16})(?:-([0-9a-f]{16}))?'
MATERIAL = re.compile(KEY + r'(?:\.mat|_(albedo|normal|orm)\.(dds|png))')


@dataclasses.dataclass
class Pack:
    root: Path
    priority: int
    trial: bool
    files: dict
    water: dict

    def select(self, key, slot):
        """An exact file beats the default within one pack."""
        return self.files.get((key, slot)) or self.files.get(
            ((key[0], ZERO), slot))


def _check_water(path, zone):
    """Mirror parse_water so a corrupt trial cannot silently fall back."""
    if not 96 <= path.stat().st_size <= 16 + 32 * 1024 + 16 * 262144:
        raise ValueError(f'Invalid water size in {path}')
    data = path.read_bytes()
    magic, version, number, count = struct.unpack_from('<4sIII', data)
    if ((magic, version, number) != (b'XWTR', 1, zone) or
            not 1 <= count <= 1024 or len(data) < 16 + 32 * count):
        raise ValueError(f'Invalid water header in {path}')
    first = 0
    transform = struct.unpack_from('<I', data, 44)[0]
    for i in range(count):
        key, start, size, near, far, tag, flag = struct.unpack_from(
            '<QIIff4sI', data, 16 + 32 * i)
        if (not key or start != first or size < 3 or
                not 0 <= near < far <= 65536 or flag != transform or
                flag > 1 or not re.fullmatch(rb'[a-z0-9]{4}', tag)):
            raise ValueError(f'Invalid water strip in {path}')
        first += size
    vertices = data[16 + 32 * count:]
    if first > 262144 or len(vertices) != first * 16:
        raise ValueError(f'Invalid water vertices in {path}')
    for x, y, z, alpha in struct.iter_unpack('<4f', vertices):
        if not (abs(x) <= 65536 and abs(y) <= 65536 and
                abs(z) <= 65536 and 0 <= alpha <= 1):
            raise ValueError(f'Invalid water vertex in {path}')


def _water(root, folder, trial):
    if (not isinstance(folder, str) or not folder or
            len(folder.encode()) >= 128 or Path(folder).is_absolute() or
            '..' in Path(folder).parts):
        raise ValueError(f'Invalid zones_dir in {root}')
    result = {}
    for path in (root / folder).glob('*/water.bin'):
        name = path.parent.name
        if (not name.isdecimal() or not 0 < int(name) <= 0xffffffff or
                name != str(int(name)) or not path.is_file()):
            raise ValueError(f'Invalid water path {path}')
        if trial:
            _check_water(path, int(name))
        result[int(name)] = path
    return result


def scan(root, trial):
    """Index one explicit root using the loader's directory and format ranks."""
    if not root.is_dir() or len(os.fsencode(root)) >= 512:
        raise ValueError(f'Invalid pack root {root}')
    manifest = root / 'pack.json'
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    if not isinstance(data, dict):
        raise ValueError(f'Expected a JSON object in {manifest}')
    priority = data.get('priority', 0)
    folder = data.get('materials_dir', 'materials')
    if (not isinstance(priority, int) or isinstance(priority, bool)
            or not -2**31 <= priority < 2**31):
        raise ValueError(f'Invalid priority in {manifest}')
    if not isinstance(folder, str) or not folder or len(folder.encode()) >= 128:
        raise ValueError(f'Invalid materials_dir in {manifest}')
    if Path(folder).is_absolute() or '..' in Path(folder).parts:
        raise ValueError(f'Expected a relative materials_dir in {manifest}')
    files = {}
    for directory in (root, root / folder):
        if not directory.is_dir():
            continue
        # Visit DDS last in each directory. The materials directory wins.
        paths = sorted(directory.iterdir(), key=lambda p: p.suffix == '.dds')
        for path in paths:
            match = MATERIAL.fullmatch(path.name)
            if not match:
                if trial and (path.suffix == '.mat' or
                              re.match(r'[0-9a-fA-F]{16}[-_.]', path.name)):
                    raise ValueError(f'Unrecognized trial material {path}')
                continue
            texture, mesh, slot, _ = match.groups()
            if texture == ZERO or mesh == ZERO or not path.is_file():
                raise ValueError(f'Invalid material {path}')
            files[((texture, mesh or ZERO), slot or 'mat')] = path
    water = _water(root, data.get('zones_dir', 'zones'), trial)
    if trial and not files and not water:
        raise ValueError(f'No material bindings in trial {root}')
    return Pack(root, priority, trial, files, water)


def _cutout(key, ranked):
    """A cutout recipe must own its only map, including inherited slots."""
    owner = next((p for p in ranked if p.select(key, 'mat')), None)
    if not owner or not owner.trial:
        return
    path = owner.select(key, 'mat')
    data = path.read_bytes()
    if b'source_cutout=' not in data:
        return
    settings = dict(line.split('=', 1) for line in data.decode().splitlines()
                    if '=' in line and not line.startswith('#'))
    if float(settings.get('source_cutout', 0)) <= .5:
        return
    if key[1] == ZERO or (key, 'mat') not in owner.files:
        raise ValueError(f'Cutout needs an exact mesh binding at {path}')
    if (settings.keys() - {'source_cutout', 'normal_scale', 'keep_alpha'} or
            float(settings.get('keep_alpha', 1)) <= .5):
        raise ValueError(f'Incompatible cutout settings at {path}')
    maps = [slot for slot in SLOTS[1:] if any(p.select(key, slot)
                                               for p in ranked)]
    if len(maps) != 1 or (key, maps[0]) not in owner.files:
        raise ValueError(f'Cutout needs one exact map at {path}, got {maps}')


def materials(base, trials):
    """Reject competing trial bytes and overrides hidden by a baseline pack."""
    roots = trials + base
    if len(roots) > 128 or len({p.resolve() for p in roots}) != len(roots):
        raise ValueError('Use at most 128 distinct pack roots')
    packs = [scan(p, i < len(trials)) for i, p in enumerate(roots)]
    # The loader favors the last mount on ties.
    ranked = sorted(reversed(packs), key=lambda p: p.priority, reverse=True)
    if ranked[0].priority - ranked[-1].priority >= 2**31:
        raise ValueError('Priority difference exceeds the loader limit')
    keys = {key for pack in packs for key, _ in pack.files}
    checked = 0
    for zone in {z for pack in packs if pack.trial for z in pack.water}:
        owners = [p for p in ranked if zone in p.water]
        if not owners[0].trial:
            raise ValueError(f'Water hidden by {owners[0].water[zone]}')
        if len({p.water[zone].read_bytes() for p in owners if p.trial}) > 1:
            raise ValueError(f'Conflicting water files for zone {zone}')
        checked += 1
    for key in sorted(keys):
        _cutout(key, ranked)
        for slot in SLOTS:
            matches = [(pack.trial, path) for pack in ranked
                       if (path := pack.select(key, slot))]
            claims = [path for trial, path in matches if trial]
            if not claims:
                continue
            if not matches[0][0]:
                raise ValueError(f'{claims[0]} hidden by {matches[0][1]}')
            if len(claims) > 1 and len({
                    hashlib.sha256(p.read_bytes()).digest()
                    for p in claims}) > 1:
                raise ValueError(f'Conflicting {slot} files for {key} {claims}')
            checked += 1
    return dict(packs=len(packs), keys=len(keys), checked_slots=checked)


def _zones(folder):
    zones = set()
    for path in folder.iterdir():
        if path.suffix.lower() != '.xigeo':
            continue
        if (not path.stem.isdecimal() or
                not 0 < int(path.stem) <= 0xffffffff or
                path.name != f'{int(path.stem)}.xigeo' or not path.is_file()):
            raise ValueError(f'Invalid zone file {path}')
        zones.add(int(path.stem))
    if not zones:
        raise ValueError(f'No geometry in {folder}')
    return zones


def _label(zone, key):
    return f'zone {zone} mesh {key[0]:016x} texture {key[1]:016x}'


def _check_payload(blob, label):
    import numpy as np  # pylint: disable=import-outside-toplevel

    # The seventh word is a packed color. All bit patterns are valid.
    vertices = np.frombuffer(blob, dtype='<f4').reshape(-1, 9)
    pos = vertices[:, :3]
    normals = vertices[:, 3:6]
    uv = vertices[:, 7:]
    with np.errstate(over='ignore', invalid='ignore'):
        norm = (normals * normals).sum(axis=1)
        if not (np.all(np.abs(pos) <= 10000) and np.all(np.abs(uv) <= 8192)
                and np.all((norm >= np.float32(.01)) & (norm <= 4))):
            raise ValueError(f'Invalid vertex in {label}')
    a, b, c = pos.astype(float).reshape(-1, 3, 3).transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * .5
    if np.any(area < 1e-10):
        raise ValueError(f'Degenerate triangle in {label}')


def _read(folder, zone):
    from studio import study  # pylint: disable=import-outside-toplevel
    from pbr import geometry  # pylint: disable=import-outside-toplevel

    path = folder / f'{zone}.xigeo'
    try:
        entries = study.entries(path, zone, payload=True)
        # pylint: disable-next=protected-access
        geometry._check_groups(zone, entries)
        for key, blob in entries.items():
            _check_payload(blob, _label(zone, key))
    except (struct.error, ValueError) as error:
        raise ValueError(f'{path} ({error})') from error
    return entries


def meshes(base, trials):
    """Merge complete overlays in scratch space and check the readback."""
    # Dispatch and material checks work without the Studio dependencies.
    from pbr import geometry  # pylint: disable=import-outside-toplevel

    original = _zones(base) if base else set()
    zones = original.union(*(_zones(folder) for folder in trials))
    count = 0
    changed = 0
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        for zone in sorted(zones):
            entries = _read(base, zone) if zone in original else {}
            result = entries.copy()
            owners = {}
            for folder in trials:
                if not (folder / f'{zone}.xigeo').exists():
                    if zone in original:
                        raise ValueError(f'{folder} lacks zone {zone}')
                    continue
                trial = _read(folder, zone)
                missing = entries.keys() - trial.keys()
                if missing:
                    raise ValueError(f'{folder} lacks '
                                     f'{_label(zone, min(missing))}')
                for key, blob in trial.items():
                    if entries.get(key) == blob:
                        continue
                    if key in owners and result[key] != blob:
                        raise ValueError(f'Conflict in {_label(zone, key)} '
                                         f'between {owners[key]} and {folder}')
                    result[key] = blob
                    owners[key] = folder
            geometry.write_pack(stage, zone, result)
            if _read(stage, zone) != result:
                raise ValueError(f'Payload mismatch in zone {zone}')
            changed += len(owners)
            count += len(result)
    return dict(zones=len(zones), meshes=count, changed=changed)
