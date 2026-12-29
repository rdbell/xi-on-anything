"""Check matched 1080p Studio captures of Jugner, Grove and Meadow.

Pass the reference, trial and bare image directories. Use the original
cameras and suppress the field tufts and their shadows for the bare pass.
"""

import argparse
import pathlib

from PIL import Image
from PIL import ImageChops


def _read(folder, scene):
    with Image.open(folder / f'{scene}.png') as image:
        if image.size != (1920, 1080):
            raise ValueError(f'Unexpected size for {scene} in {folder}')
        return image.convert('RGB')


def _footprint(image, bare, box):
    """Count visible blade and shadow changes above rounding noise."""
    diff = ImageChops.difference(image.crop(box), bare.crop(box))
    red, green, blue = diff.split()
    peak = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return sum(peak.histogram()[5:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'trial', 'bare'):
        parser.add_argument(name, type=pathlib.Path)
    args = parser.parse_args()
    for scene, slopes, controls in (
            ('grove', [(390, 637, 690, 710), (900, 650, 1280, 766)],
             [(1000, 970, 1400, 1020), (0, 930, 550, 1080)]),
            ('jugner', [(330, 545, 815, 590)], [(0, 860, 1920, 1080)]),
            ('meadow', [], [(0, 0, 1920, 1080)])):
        reference = _read(args.reference, scene)
        trial = _read(args.trial, scene)
        diff = ImageChops.difference(reference, trial)
        for box in controls:
            if diff.crop(box).getbbox():
                raise AssertionError(f'{scene} changed in {box}')
        if slopes:
            bare = _read(args.bare, scene)
            for box in slopes:
                before = _footprint(reference, bare, box)
                after = _footprint(trial, bare, box)
                print(scene, box, before, after)
                if not 0 < before < after:
                    raise AssertionError(f'Check {scene} coverage in {box}')


if __name__ == '__main__':
    main()
