"""Bake worn Bastok paving from local zone DATs with --game GAME --out PACK.

The Mines share their streets with both Dynamis versions of Bastok.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import cobbles  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position

STREET = 'e281e679a287f546'
CANAL = 'febc5b036db7ba92'
HARBOR = 'e7e2eb9d2f20f7e7'
CURB = '254a115981c62569'
HALL = '140a6ad6dab60782'
_SHEETS = {234: {'f2yuka': STREET, 'yuka_h': CANAL},
           236: {'yuka1': HARBOR, 'fount': CURB},
           237: {'e_yuka': HALL}}
# The same sheet covers benches, lamps and other fittings.
_CURBS = ('cee61d668f032f32', 'b45c19b7b9b80b25', '0f7ecb07b8eddb49')
_PACK = dict(name='Bastok stone streets', version=1, priority=235,
             materials_dir='materials')
_SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.70
pom_scale=0.000
wet_zone=0.45
antitile=0
keep_alpha=1
"""
_SCALE = 8
# Relative lengths for the dressed stone curb course along Mines boardwalks.
_CURB_WEIGHTS = np.array((132, 168, 116, 154, 140, 112, 162, 124,
                          148, 118, 156, 134, 120, 166, 98), dtype=np.float64)


def _smooth(values):
    t = np.clip(values, 0, 1)
    return t * t * (3 - 2 * t)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _pad_hall_x(values, pad):
    """Wrap the floor half across x=0 while clamping the bright right rim."""
    half = values.shape[1] // 2
    left = values[:, half - pad:half]
    right = np.repeat(values[:, -1:], pad, axis=1)
    return np.concatenate((left, values, right), axis=1)


def _blur(values, sigma, mode='wrap'):
    """Gaussian blur respecting periodic, reflected or hall-sheet edges."""
    if mode == 'wrap':
        return cobbles.blur(values, sigma)
    height, width = values.shape
    if mode == 'hall':
        px = min(width // 2, max(16, int(round(4 * sigma))))
        padded = _pad_hall_x(values.astype(np.float64), px)
        return cobbles.blur(padded, sigma)[:, px:px + width].astype(np.float32)
    py = min(height - 1, max(8, int(round(4 * sigma))))
    padded = np.pad(values.astype(np.float64), ((py, py), (0, 0)),
                    mode='reflect')
    return cobbles.blur(padded, sigma)[py:py + height, :].astype(np.float32)


def _resize(values, size, mode='wrap'):
    """Bicubic upscale without bleeding across sheet boundaries."""
    height, width = values.shape
    arr = values.astype(np.float32)
    if mode == 'wrap':
        arr = np.pad(arr, 2, mode='wrap')
    elif mode == 'hall':
        arr = _pad_hall_x(np.pad(arr, ((2, 2), (0, 0)), mode='wrap'), 2)
    else:
        arr = np.pad(arr, ((2, 2), (0, 0)), mode='reflect')
        arr = np.pad(arr, ((0, 0), (2, 2)), mode='wrap')
    box = (2, 2, width + 2, height + 2)
    return np.asarray(Image.fromarray(arr).resize(
        size, Image.Resampling.BICUBIC, box))


def _normal(height, mode='wrap'):
    """Central-difference normal map. Metal negates green on world surfaces."""
    if mode == 'hall':
        pad = _pad_hall_x(height, 1)
        dx = (pad[:, 2:] - pad[:, :-2]) * .5
        dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * .5
    elif mode == 'reflect_y':
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * .5
        pad = np.pad(height, ((1, 1), (0, 0)), mode='edge')
        dy = (pad[2:, :] - pad[:-2, :]) * .5
    else:
        dy, dx = ((np.roll(height, -1, i) - np.roll(height, 1, i)) * .5
                  for i in (0, 1))
    vector = np.dstack((-dx, dy, np.ones_like(dx)))
    vector /= np.linalg.norm(vector, axis=2, keepdims=True)
    return _image((vector + 1) * 127.5)


def _watershed(work):
    """Grow each stone from its dark core up to the painted lime."""
    core = cobbles.blur(work, 1.55)
    score = cobbles.blur(work, 6) - core
    seeds = score > 1.7
    for y in range(-3, 4):
        for x in range(-3, 4):
            if 0 < x * x + y * y <= 13:
                seeds &= score > np.roll(score, (y, x), (0, 1))
    labels = np.zeros(work.shape, dtype=np.int32)
    labels[seeds] = np.arange(1, seeds.sum() + 1)
    cost = np.where(seeds, 0., np.inf)
    resistance = 1 + 3.5 * _smooth((work - core + 1) / 10)
    for _ in range(16):
        for y, x in ((1, 0), (0, 1), (-1, 0), (0, -1),
                     (1, 1), (1, -1), (-1, 1), (-1, -1)):
            step = np.roll(cost, (y, x), (0, 1)) + np.hypot(y, x) * resistance
            labels = np.where(step < cost, np.roll(labels, (y, x), (0, 1)),
                              labels)
            cost = np.minimum(cost, step)
    cuts = np.zeros_like(work)
    for axis in (0, 1):
        seam = (labels != np.roll(labels, 1, axis)).astype(float)
        cuts += seam + np.roll(seam, -1, axis)
    return np.minimum(cuts, 1.4)


def _courses(soft, mode='wrap'):
    """Segment cobbles without bleeding across non-wrapping borders."""
    if mode == 'wrap':
        return _watershed(soft)
    height, width = soft.shape
    if mode == 'hall':
        px = min(width // 2, 24)
        work = _pad_hall_x(soft.astype(np.float32), px)
        return _watershed(work)[:, px:px + width].astype(np.float32)
    py = min(height - 1, 20)
    work = np.pad(soft.astype(np.float32), ((py, py), (0, 0)), mode='reflect')
    return _watershed(work)[py:py + height, :].astype(np.float32)


def _stones(light, curb, size, mode='wrap'):
    """Round the dark stones inside the pale lime without lifting stains."""
    soft = _blur(light, .8, mode)
    contrast = soft - _blur(soft, 4, mode)
    if curb:
        mask = _smooth((-contrast - 3) / 17)
    else:
        mask = _courses(soft, mode) * (
            .74 + .26 * _smooth((contrast + 4) / 13))
    shoulder = _blur(mask, 1.28, mode)
    edge = _blur(mask, .62, mode)
    face = 1 - _smooth((_resize(edge, size, mode) - .39) / .44)
    crown = 1 - _smooth((_resize(shoulder, size, mode) - .18) / .42)
    return face, crown


def _tone_rgb(color, light, curb, size, mode='wrap', hall=False):
    """Keep the broad stains while taking block noise out of the paint."""
    tone = _blur(light, .68, mode)
    if not curb:
        tone += 1.18 * (_blur(light, 2.1, mode) - _blur(light, .88, mode))
        tone += .87 * (_blur(light, 2.2, mode) - _blur(light, 6, mode))
    if hall:
        # Equalize broad floor blotches where mismatched UV strips meet at z=0.
        broad = _blur(light, 20, mode)
        tone -= .45 * (broad - light[:, :light.shape[1] // 2].mean())
    tint = [_blur(channel - light, 2.6, mode)
            for channel in np.moveaxis(color, 2, 0)]
    return np.dstack([_resize(tone + c, size, mode) for c in tint])


def _grain(key, size, mode='wrap'):
    rng = np.random.default_rng(int(key, 16))
    for pitch in (1, 3, 8):
        shape = (size[1] // pitch, size[0] // pitch)
        yield _resize(rng.standard_normal(shape, dtype=np.float32), size, mode)


def _boardwalk_curb(face, crown, rgb, grain, wear, fine):
    """Place a dressed stone curb along v=0.5, the Mines boardwalk seam."""
    height, width = face.shape
    scale = height / 2048.0
    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    dist = np.abs(yy - (height // 2 - .5))

    edges = np.round(np.cumsum(np.concatenate(([0.0], _CURB_WEIGHTS))) /
                     _CURB_WEIGHTS.sum() * width).astype(np.int32)
    lengths = np.maximum(np.diff(edges), 1)
    xw = (xx + (2.2 * wear + .9 * grain) * scale) % width
    block = np.searchsorted(edges[1:], xw, side='right') % len(lengths)
    start = edges[block].astype(np.float32)
    span = lengths.astype(np.float32)[block]
    edge_u = np.minimum(xw - start, start + span - xw)

    rng = np.random.default_rng(23405)
    b_width = rng.uniform(58., 68., size=len(lengths)).astype(np.float32)[block]
    b_tone = rng.uniform(-6., 6., size=len(lengths)).astype(np.float32)[block]
    b_height = rng.uniform(-.18, .18,
                           size=len(lengths)).astype(np.float32)[block]

    d_px = (dist + (3.2 * wear + 1.2 * grain) * scale) / scale
    u_px = edge_u / scale
    in_curb = 1. - _smooth((d_px - (b_width + 4.)) / 14.)
    curb_y = (_smooth((d_px - 5.5) / 10.5) *
              (1. - _smooth((d_px - (b_width - 6.)) / 10.)))
    curb_x = _smooth((u_px - 2.2) / 6.5)
    curb_face = curb_y * curb_x
    curb_crown = (_smooth((d_px - 3.5) / 16.) *
                  (1. - _smooth((d_px - (b_width - 10.)) / 15.)) *
                  _smooth((u_px - 1.2) / 11.))

    face_out = face * (1. - in_curb) + curb_face * in_curb
    crown_out = crown * (1. - in_curb) + curb_crown * (1. + b_height) * in_curb
    relief = ((2.25 * face + 4.8 * crown) * (1. - in_curb) +
              (2.5 * curb_face + 3.4 * curb_crown * (1. + b_height)) * in_curb)
    normal = _normal(relief + fine, mode='reflect_y')
    normal.putalpha(_image(55 + 90 * face_out + 73 * crown_out + 19 * fine))

    joint = 1. - face_out
    crevice = 1. - _smooth((d_px - 1.5) / 8.5)
    rough = .735 + .205 * joint + .02 * grain - .018 * wear
    rough = np.clip(rough - .04 * (in_curb * curb_face) + .04 * crevice,
                    .5, .98)
    ao = .99 - .22 * joint - .072 * (1. - crown_out) - .09 * _smooth(
        (-.6 * wear - grain - 1.2) / 1.4)
    ao = np.clip(ao - .20 * crevice, .40, 1.0)
    orm = _image(255 * np.dstack((ao, rough, np.zeros_like(ao))))

    rim = 4 * face_out * joint
    shape = 6 * crown_out - 14 * joint + 2 * rim
    y0 = min(height - 1, height // 2 + max(4, int(round(80 * scale))))
    y1 = min(height, height // 2 + max(8, int(round(180 * scale))))
    curb_base = rgb[y0:y1].mean(axis=(0, 1)) * 1.04
    curb_rgb = curb_base[None, None, :] + b_tone[:, :, None]
    mixed = (rgb * (1. - .65 * in_curb[:, :, None]) +
             curb_rgb * (.65 * in_curb[:, :, None]))
    mixed += (shape - shape.mean())[:, :, None]
    mixed *= 1. - .19 * crevice[:, :, None]
    return mixed, normal, orm


def _street_maps(source, size):
    """Process the two f2yuka halves separately across the boardwalk seam."""
    color = np.asarray(source.convert('RGB'), np.float32)
    light = color.mean(2)
    half = source.size[1] // 2
    sub_size = (size[0], size[1] // 2)
    faces, crowns, rgbs = [], [], []
    for y0, y1 in ((0, half), (half, source.size[1])):
        f_sub, c_sub = _stones(light[y0:y1], False, sub_size, mode='reflect_y')
        r_sub = _tone_rgb(color[y0:y1], light[y0:y1], False, sub_size,
                          mode='reflect_y')
        faces.append(f_sub)
        crowns.append(c_sub)
        rgbs.append(r_sub)
    face = np.vstack(faces)
    crown = np.vstack(crowns)
    rgb = np.vstack(rgbs)

    grit, grain, wear = _grain(STREET, size, mode='reflect_y')
    pores = _smooth((-.6 * wear - grain - 1.2) / 1.4)
    fine = .06 * grit + .16 * grain + .30 * wear - .38 * pores
    face = _smooth(face + .068 * wear + .041 * grain)
    mixed, normal, orm = _boardwalk_curb(face, crown, rgb, grain, wear, fine)

    gain = 1 + .058 * grain + .056 * wear + .051 * grit - .17 * pores
    albedo = _image(mixed * gain[:, :, None])
    alpha = source.getchannel('A')
    albedo.putalpha(alpha.resize(size, Image.Resampling.BILINEAR))
    return dict(albedo=albedo, normal=normal, orm=orm)


def maps(key, source):
    """Keep the original wear, tint and alpha over a rounded stone profile."""
    size = (256 if key == STREET else 512, 256)
    if source.size != size or key not in (STREET, CANAL, HARBOR, CURB, HALL):
        raise ValueError('Unexpected Bastok paving sheet')
    size = tuple(dim * _SCALE for dim in size)
    if key == STREET:
        return _street_maps(source, size)

    hall = key == HALL
    mode = 'hall' if hall else 'wrap'
    color = np.asarray(source.convert('RGB'), np.float32)
    light = color.mean(2)
    face, crown = _stones(light, key == CURB, size, mode)

    grit, grain, wear = _grain(key, size, mode='wrap')
    pores = _smooth((-.6 * wear - grain - 1.2) / 1.4)
    fine = .06 * grit + .16 * grain + .30 * wear - .38 * pores
    face = _smooth(face + .068 * wear + .041 * grain)
    relief = (1.9 * face + 4.1 * crown) if hall else (2.25 * face + 4.8 * crown)
    if key == CURB:
        relief *= .42
    normal = _normal(relief + fine, mode)
    normal.putalpha(_image(55 + 90 * face + 73 * crown + 19 * fine))

    joint = 1 - face
    rough = .735 + .205 * joint + .02 * grain - .018 * wear
    if hall:
        ao = .99 - .18 * joint - .06 * (1 - crown) - .08 * pores
    else:
        ao = .99 - .22 * joint - .072 * (1 - crown) - .09 * pores
    orm = _image(255 * np.dstack((ao, rough, np.zeros_like(ao))))

    rgb = _tone_rgb(color, light, key == CURB, size, mode, hall=hall)
    if key != CURB:
        rim = 4 * face * joint
        if hall:
            shape = 5 * crown - 11 * joint + 2 * rim
        else:
            shape = 6 * crown - 14 * joint + 2 * rim
        rgb += (shape - shape.mean())[:, :, None]
    gain = 1 + .058 * grain + .056 * wear + .051 * grit - .17 * pores
    albedo = _image(rgb * gain[:, :, None])
    alpha = source.getchannel('A')
    albedo.putalpha(alpha.resize(size, Image.Resampling.BILINEAR))
    return dict(albedo=albedo, normal=normal, orm=orm)


def _write(folder, cooker, key, images):
    names = [f'{key}-{mesh}' for mesh in _CURBS] if key == CURB else [key]
    for name in names:
        (folder / f'{name}.mat').write_text(_SETTINGS, encoding='utf-8')
    for kind, image in images.items():
        paths = [folder / f'{name}_{kind}.dds' for name in names]
        # BC7 preserves the height channel used by wet paving.
        encoding = 'orm' if kind == 'normal' else kind
        steps.encode(cooker, image, encoding, paths[0], int(kind == 'orm'))
        for path in paths[1:]:
            shutil.copyfile(paths[0], path)


def build(game, out, cooker):
    """Publish a complete pack in a new directory outside the game."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new folder outside the game')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for number, sheets in _SHEETS.items():
            path = zone.resolve_zone_dat(str(game), number)
            if not path:
                raise ValueError(f'Cannot resolve zone {number}')
            _, _, textures, _ = zone.load_zone_dat(path)
            for name, key in sheets.items():
                texture = textures.get(('model', name))
                if not texture or texture[0] != int(key, 16):
                    raise ValueError(f'Unexpected {name} in zone {number}')
                _, width, height, rgba = texture
                image = Image.frombytes('RGBA', (width, height), rgba)
                _write(folder, cooker, key, maps(key, image))
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
