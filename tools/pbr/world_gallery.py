"""Make a searchable, offline contact sheet from the source and actual DDS."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from PIL import Image

from pbr import world_index


def thumbnail(folder, raw, row, cooked):
    """Compare the same center patch at four times the source resolution."""
    key = row['hash']
    image = raw.convert('RGB')
    image.thumbnail((176, 176))
    canvas = Image.new('RGB', (560 if cooked else 176, 176), '#181b1c')
    canvas.paste(image, ((176 - image.width) // 2, (176 - image.height) // 2))
    if cooked:
        x, y = raw.width // 2, raw.height // 2
        radius = min(22, x, y)
        box = (x - radius, y - radius, x + radius, y + radius)
        with Image.open(cooked) as output:
            scale = output.width // raw.width
            crop = output.crop(tuple(v * scale for v in box))
            after = crop.convert('RGB').resize((176, 176))
        before = raw.convert('RGB').crop(box).resize((176, 176))
        canvas.paste(before, (192, 0))
        canvas.paste(after, (384, 0))
    canvas.save(folder / (key + '.jpg'), quality=94, subsampling=0)


def publish(temp, result, rows, jobs):
    """Include held artwork for review and omit non-model textures."""
    folder = result / 'previews'
    folder.mkdir()
    items = [r for r in rows if r['decision'] != 'excluded']

    def render(row):
        path = result / 'materials' / (row['hash'] + '_albedo.dds')
        raw = world_index.source(temp, row)
        thumbnail(folder, raw, row, path if path.is_file() else None)
        fields = ('hash', 'names', 'decision', 'finish', 'zones', 'uses',
                  'alpha', 'class', 'flags')
        return {key: row.get(key, '') for key in fields}

    with ThreadPoolExecutor(max_workers=min(6, jobs)) as pool:
        data = list(pool.map(render, items))
    template = Path(__file__).with_name('world_gallery.html')
    page = template.read_text(encoding='utf-8')
    payload = json.dumps(data).replace('<', r'\u003c')
    (result / 'index.html').write_text(page.replace('/*ROWS*/', payload),
                                       encoding='utf-8')
