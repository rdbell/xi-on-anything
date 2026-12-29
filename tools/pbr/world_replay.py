"""Verify stationary replay pairs and publish their original PNGs."""

import csv
import html
import json
import math
from pathlib import Path
import shutil

from PIL import Image

from pbr import world_index


def records(folder):
    """Read the camera samples that accompany the captures."""
    views = {}
    with (folder / 'brief.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            name = row['view']
            path = folder / Path(row['path']).name
            camera = list(map(float, json.loads(row['cam'])))
            hour, spread = float(row['hour']), float(row['spread'])
            if (name in views or len(camera) != 9 or not 0 <= hour <= 24 or
                    not 0 <= spread <= 0.01 or path.suffix.lower() != '.png' or
                    not all(map(math.isfinite, camera))):
                raise ValueError(f'Invalid or moving replay view {name}')
            with Image.open(path) as image:
                size = image.size
                image.verify()
            views[name] = (path, camera, hour, size)
    return views


def compare(folders, target):
    """Only show pairs with matching framing, game time and resolution."""
    before, after = map(records, folders)
    if not before or before.keys() != after.keys():
        raise ValueError('Expected the same replay views in both runs')
    target.mkdir()
    checks = []
    panels = []
    for number, (name, first) in enumerate(before.items()):
        second = after[name]
        delta = max(abs(a - b) for a, b in zip(first[1], second[1]))
        hours = abs(first[2] - second[2])
        hours = min(hours, 24 - hours)
        if delta > 0.01 or hours > 0.035 or first[3] != second[3]:
            raise ValueError(f'Unmatched replay view {name}')
        checks.append(dict(view=name, camera_delta=round(delta, 5),
                           hour_delta=round(hours, 4)))
        for tag, item in [('before', first), ('after', second)]:
            shutil.copyfile(item[0], target / f'{number}-{tag}.png')
        title = html.escape(name.replace('-', ' ').title())
        panels.append(f"""
<section><h2>{title}</h2>
<div><img alt="Before" src="{number}-before.png">
<img alt="After" src="{number}-after.png">
<input type="range" aria-label="{title} comparison" value="50"
oninput="this.parentNode.style.setProperty('--cut',this.value+'%')"></div>
<a href="{number}-before.png">Before</a> ·
<a href="{number}-after.png">After</a></section>""")
    world_index.write_csv(target / 'pairs.csv', checks)
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vana’diel · Replay comparison</title>
<style>
body{margin:2rem auto;max-width:1500px;padding:0 3%;background:#13181a;
color:#e1e7e6;font:16px system-ui}a{color:#d4c39c}
h1,h2{font:32px Georgia,serif;margin:32px 0 12px}
div{position:relative;--cut:50%;margin-bottom:10px}img{display:block;width:100%}
img+img{position:absolute;inset:0;clip-path:inset(0 0 0 var(--cut))}
div:after{content:"";position:absolute;left:var(--cut);top:0;
height:100%;border-left:2px solid #fff8;pointer-events:none}
input{margin:0;position:absolute;inset:0;width:100%;height:100%;
opacity:0;cursor:ew-resize}div:focus-within{outline:2px solid #d4c39c}
</style><h1>Vana’diel</h1>
<p>Drag across a frame to compare. Before is on the left, after on the right.
Open either image below the frame for the full resolution.</p>"""
    (target / 'index.html').write_text(page + ''.join(panels) + '</html>',
                                       encoding='utf-8')
