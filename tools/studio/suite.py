"""Compare a directory of Metal captures against the client or another pack."""

import argparse
import csv
import html
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from PIL import Image
from PIL import ImageChops
from PIL import ImageStat

VIEWER = Path(__file__).resolve().parents[2] / 'build/scene-studio'


def compare(first, second, out):
    """Return the mean channel error and fraction of pixels above eight."""
    with Image.open(first) as a, Image.open(second) as b:
        if a.size != b.size:
            raise ValueError('Image dimensions differ')
        diff = ImageChops.difference(a.convert('RGB'), b.convert('RGB'))
    r, g, b = diff.split()
    histogram = ImageChops.lighter(r, ImageChops.lighter(g, b)).histogram()
    if out:
        diff.point(lambda x: min(255, x * 5)).save(out)
    return (statistics.mean(ImageStat.Stat(diff).mean),
            100 * sum(histogram[9:]) / sum(histogram))


def render(args, scene, output, extra, packs=None):
    """Wall time includes loading, a fixed warmup, PNG encoding and exit."""
    cmd = [str(args.viewer), str(scene), str(output),
           f'--frames={args.frames}', f'--benchmark={args.benchmark}'] + extra
    env = os.environ.copy()
    if packs is not None:
        env['FFXI_PBR_PACKS'] = packs
        env.pop('FFXI_PBR_DIR', None)
    start = time.monotonic()
    result = subprocess.run(cmd, env=env, text=True, capture_output=True,
                            check=False)
    wall = time.monotonic() - start
    output.with_suffix('.log').write_text(result.stderr + result.stdout,
                                          encoding='utf-8')
    match = re.search(r'Offscreen ([0-9.]+) ms/frame', result.stdout)
    if result.returncode or not match:
        raise RuntimeError(f"Render failed. See {output.with_suffix('.log')}")
    gpu = re.search(r'GPU busy ([0-9.]+) ms/frame', result.stdout)
    return wall, float(match[1]), float(gpu[1]) if gpu else None


def measure(args, scene, index):
    root = args.out / str(index)
    root.mkdir()
    before = root / 'before.png'
    after = root / 'after.png'
    if args.before is None:
        extra = ['--reference=' + str(before)]
    else:
        render(args, scene, before, [], packs=args.before)
        extra = []
    if args.shader:
        extra.append('--shader=' + str(args.shader))
    times, costs, gpu_times = [], [], []
    variation = 0
    for i in range(args.repeat):
        file = root / f'run{i}.png' if i else after
        wall, cost, gpu = render(args, scene, file, extra)
        times.append(wall)
        costs.append(cost)
        if gpu is not None:
            gpu_times.append(gpu)
        if i:
            variation = max(variation, compare(file, after, None)[0])
            file.unlink()
    error, changed = compare(before, after, root / 'difference.png')
    gpu_ms = (round(statistics.median(gpu_times), 4)
              if len(gpu_times) == args.repeat else '')
    return dict(scene=scene.stem, mean_error=round(error, 5),
                over_8_percent=round(changed, 4),
                repeat_error=round(variation, 6) if args.repeat > 1 else '',
                wall_s=round(statistics.median(times), 4),
                frame_ms=round(statistics.median(costs), 4), gpu_ms=gpu_ms)


def report(args, rows):
    """All files are relative so an entire local report can be moved."""
    with (args.out / 'measurements.csv').open(
            'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    label = 'Client' if args.before is None else 'Baseline pack'
    sections = []
    for i, row in enumerate(rows):
        gpu = f" · {row['gpu_ms']} ms GPU busy" if row['gpu_ms'] != '' else ''
        sections.append(f"""
<section><h2>{html.escape(row['scene'])}</h2>
<p>Mean RGB error {row['mean_error']} / 255 · {row['over_8_percent']}%
of pixels differ by over 8 on any channel · {row['wall_s']} s per run ·
{row['frame_ms']} ms per offscreen frame{gpu}</p>
<div><img src="{i}/before.png" alt="{label}">
<img src="{i}/after.png" alt="Studio"></div>
<input aria-label="Reveal Studio" type="range" value="50"
 oninput="this.previousElementSibling.style.setProperty('--x',value+'%')">
<a href="{i}/before.png">{label}</a> · <a href="{i}/after.png">Studio</a> ·
<a href="{i}/difference.png">Absolute difference ×5</a></section>""")
    page = f"""<!doctype html><meta charset="utf-8"><title>Scene Studio</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{background:#101615;color:#e6ebe3;margin:3% auto;padding:0 3%;
max-width:1500px;font:16px/1.5 system-ui}}h1,h2{{font:32px Georgia}}
div{{position:relative}}img,input{{display:block;width:100%;margin:0}}
input{{margin:10px 0}}img+img{{position:absolute;inset:0;
clip-path:inset(0 0 0 var(--x,50%))}}a{{color:#9fe0cb}}
section{{padding:12px 0 22px;border-top:1px solid #44534d}}</style>
<h1>Scene Studio · Metal</h1><p>{label} on the left. Studio on the right.
Drag the slider to compare. <a href="measurements.csv">Measurements</a></p>
<p>Median of {args.repeat} run(s). Each run includes loading, {args.frames}
rendered frames, saving the image(s) and {args.benchmark} extra frames.
Offscreen frame time measures elapsed time for the extra frames through
GPU completion. It excludes the game simulation, display and PNG writes.
GPU busy time counts overlapping command buffers once and skips idle gaps.
Repeat error is the largest mean difference from the first Studio render.</p>
{''.join(sections)}"""
    (args.out / 'index.html').write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--before', help='Baseline FFXI_PBR_PACKS value')
    parser.add_argument('--shader', type=Path)
    parser.add_argument('--viewer', type=Path, default=VIEWER)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--benchmark', type=int, default=60)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--max-error', type=float)
    args = parser.parse_args()
    files = sorted(args.scenes.glob('*.xiscene'))
    if not files or args.repeat < 1:
        parser.error('Give a folder of .xiscene files and a positive repeat')
    args.out.mkdir(parents=True)
    rows = []
    for i, scene in enumerate(files):
        rows.append(measure(args, scene, i))
        print(rows[-1], flush=True)
    report(args, rows)
    if args.max_error is not None and any(
            row['mean_error'] > args.max_error for row in rows):
        raise SystemExit('Image error exceeds the requested limit')


if __name__ == '__main__':
    main()
