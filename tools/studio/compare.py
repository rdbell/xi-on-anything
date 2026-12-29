"""Measure matched Scene Studio profiles in alternating order."""

import csv
import math
import os
import re
import statistics
import subprocess
import time

from PIL import Image
from PIL import ImageChops
from PIL import ImageStat

from studio import suite

_FAILURE = re.compile(
    r'gfx: (?!.*pack\[).*?(?:\bfailed\b|invalid geometry|cannot load|'
    r'could not load)|Validation Error:|^Scene error ', re.MULTILINE)


def _integer(number):
    return isinstance(number, int) and not isinstance(number, bool)


def _options(profiles, frames, benchmark, repeat, camera, expected):
    names = set()
    for name in profiles:
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}', name):
            raise ValueError(f'Invalid profile name {name!r}')
        # The output volume may treat names as case insensitive.
        files = {name.lower(), name.lower() + '-diff'}
        if names & files:
            raise ValueError(f'Conflicting profile name {name}')
        names.update(files)
    if len(profiles) < 2:
        raise ValueError('Choose at least two profiles')
    for name, counts in expected.items():
        if name not in profiles or set(counts) - {'packs', 'geometry'}:
            raise ValueError(f'Unknown expectations for {name}')
        if any(not _integer(n) or n < 0 for n in counts.values()):
            raise ValueError(f'Expected nonnegative counts for {name}')
    if (any(not _integer(n) for n in (frames, benchmark, repeat)) or
            not 1 <= frames <= 4096 or not 0 <= benchmark <= 10000 or
            repeat < 1):
        raise ValueError('Invalid frame, benchmark or repeat count')
    options = [f'--frames={frames}']
    if benchmark:
        options.append(f'--benchmark={benchmark}')
    if camera is not None:
        if (len(camera) != 5 or not all(math.isfinite(x) for x in camera) or
                abs(camera[-1]) > 90):
            raise ValueError('Expected x, y, z, heading and pitch')
        options.append('--camera=' + ','.join(map(str, camera)))
    return options


def _environment(overrides):
    env = os.environ.copy()
    for key in ('FFXI_PBR_DUMP', 'FFXI_FRAME_DUMP', 'FFXI_STUDIO_DIR'):
        env.pop(key, None)
    # An empty pack list would otherwise fall back to the legacy directory.
    if 'FFXI_PBR_PACKS' in overrides:
        env.pop('FFXI_PBR_DIR', None)
    elif 'FFXI_PBR_DIR' in overrides:
        env.pop('FFXI_PBR_PACKS', None)
    env.update(overrides)
    return env


def _render(command, overrides, log, benchmark, expected, *, timeout=None,
            clean=False):
    env = _environment(overrides)
    if clean:
        env = {k: v for k, v in env.items()
               if not k.startswith('FFXI_') or k in overrides}
    start = time.monotonic()
    with log.open('xb') as output:
        result = subprocess.run(command, env=env, stdout=output,
                                stderr=subprocess.STDOUT, check=False,
                                timeout=timeout)
    wall = time.monotonic() - start
    message = log.read_text(encoding='utf-8', errors='replace')
    if result.returncode or _FAILURE.search(message):
        raise RuntimeError(f'Render failed. See {log}')
    mounted = re.search(r'PBR mounted (\d+) pack\(s\)', message)
    meshes = re.search(r'Metal zone \d+, (\d+) geometry meshes', message)
    counts = dict(packs=int(mounted[1]) if mounted else 0,
                  geometry=int(meshes[1]) if meshes else 0)
    for key, value in expected.items():
        if counts[key] != value:
            raise RuntimeError(f'Expected {value} {key}, got {counts[key]}. '
                               f'See {log}')
    if not counts['packs'] and (env.get('FFXI_PBR_PACKS') or
                                env.get('FFXI_PBR_DIR')):
        raise RuntimeError(f'No material packs mounted. See {log}')
    frame = re.search(r'Offscreen (\d+\.\d+) ms/frame over (\d+) frames',
                      message)
    gpu = re.search(r'GPU busy (\d+\.\d+) ms/frame', message)
    memory = re.search(r'Metal allocated (\d+\.\d+) MB', message)
    if benchmark and (not frame or int(frame[2]) != benchmark):
        raise RuntimeError(f'Incomplete benchmark. See {log}')
    return dict(wall_s=round(wall, 6), frame_ms=float(frame[1]) if frame
                else None, gpu_ms=float(gpu[1]) if gpu else None,
                memory_mb=float(memory[1]) if memory else None, **counts)


def _exposure(path):
    """Measure luminance, near-black shadows and saturated highlights."""
    with Image.open(path, formats=['PNG']) as source:
        image = source.convert('RGB')
    r, g, b = image.split()
    levels = ImageChops.lighter(r, ImageChops.lighter(g, b)).histogram()
    scale = 100 / sum(levels)
    return (ImageStat.Stat(image.convert('L')).mean[0],
            scale * sum(levels[:4]), scale * sum(levels[252:]))


def _summarize(out, samples):
    first = next(iter(samples))
    base = out / f'{first}.png'
    reference = _exposure(base)
    summary = {}
    for name, runs in samples.items():
        image = out / f'{name}.png'
        row = dict(packs=runs[0]['packs'], geometry=runs[0]['geometry'])
        for field in ('gpu_ms', 'frame_ms', 'wall_s', 'memory_mb'):
            values = [sample[field] for sample in runs]
            row[field] = (statistics.median(values) if None not in values
                          else None)
        row['repeat_error'] = max((r['repeat_error'] for r in runs[1:]),
                                  default=None)
        error, changed = 0., 0.
        exposure = reference
        if name != first:
            diff = out / f'{name}-diff.png'
            error, changed = suite.compare(base, image, diff)
            exposure = _exposure(image)
        row.update(mean_error=error, over_8_percent=changed,
                   brightness_delta=exposure[0] - reference[0],
                   black_delta_pp=exposure[1] - reference[1],
                   clipped_delta_pp=exposure[2] - reference[2])
        summary[name] = row
    return summary


def run(viewer, scene, profiles, out, frames=32, benchmark=120, repeat=2,
        camera=None, expected=None):
    """Render one scene into a new directory and compare to the first profile.

    Profiles map names to environment overrides. Optional expectations map
    names to mounted pack and geometry mesh counts. Use benchmark=0 for
    screenshots only. Missing timings and unmeasured repeat errors are None.
    """
    expected = expected or {}
    options = _options(profiles, frames, benchmark, repeat, camera, expected)
    out.mkdir(parents=True)
    samples = {name: [] for name in profiles}
    with (out / 'samples.csv').open('x', encoding='utf-8', newline='') as f:
        fields = ['profile', 'run', 'frames', 'benchmark', 'wall_s',
                  'frame_ms', 'gpu_ms', 'packs', 'geometry', 'repeat_error',
                  'memory_mb']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(repeat):
            for name in list(profiles)[::(-1)**i]:
                runs = samples[name]
                log = out / f'{name}-{i + 1}.log'
                first = out / f'{name}.png'
                image = out / '.repeat.png' if i else first
                command = [viewer, scene, image, *options]
                counts = expected.get(name, {}) if not i else {
                    key: runs[0][key] for key in ('packs', 'geometry')}
                sample = _render(command, profiles[name], log, benchmark,
                                 counts)
                if not image.is_file():
                    raise RuntimeError(f'Missing screenshot. See {log}')
                if i:
                    error, _ = suite.compare(first, image, None)
                    sample['repeat_error'] = error
                    image.unlink()
                runs.append(sample)
                writer.writerow(dict(profile=name, run=i + 1, frames=frames,
                                     benchmark=benchmark, **sample))
                f.flush()
    return _summarize(out, samples)
