"""Make the garden's leaf atlas from pictures: each leaf or plant cut from its white background and laid into one picture.

    python tools/organics/leaves.py --service http://172.17.0.1:8000

The cells and their order are :data:`openglcontext_towns.heroes.garden_atlas.CELLS`; :data:`PROMPTS` says what each shows. A picture is
kept in ``pictures/leaf_<name>.jpg`` and drawn only when it is missing or named with ``--new``. The atlas is written to
``src/openglcontext_towns/heroes/data/``. ``README.md`` beside this file says what it needs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from make import PICTURES, draw_picture
from OpenGLContext.atomicfiles import staged_file
from PIL import Image
from scipy.ndimage import binary_opening, distance_transform_edt, label
from subjects import Subject

from openglcontext_towns.heroes.garden_atlas import ATLAS_FILE, CELL, CELLS, COLUMNS

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / 'src' / 'openglcontext_towns' / 'heroes' / 'data' / ATLAS_FILE

#: How a picture is lit and laid out, after what it shows.
BOTANICAL = ('Botanical photograph, the whole of it centred in the picture with a little margin, natural muted matte colours, soft even light, '
             'plain pure white background, no shadow, no soil, no pot, no text.')
_UP = 'Upright, the stalk at the bottom of the picture and the tip at the top, seen flat from the front.'

PROMPTS: dict[str, tuple[str, int]] = {
    'leek': ('A single long flat leek leaf, blue-green with a pale midrib, tapering to a point. ' + _UP, 2),
    'chard': ('A single large crinkled swiss chard leaf, dark green with a thick crimson stalk and red veins. ' + _UP, 1),
    'beet': ('A single beetroot leaf, olive green flushed purple, with deep red veins and a thin red stalk. ' + _UP, 3),
    'carrot': ('A single feathery carrot frond, finely divided bright green leaflets on a thin stalk. ' + _UP, 1),
    'sage': ('One whole sage plant seen from the side, a rounded bush of soft grey-green oval leaves.', 1),
    'parsley': ('One whole bunch of curly parsley growing, seen from the side, dense frilled dark green leaves on stems.', 1),
    'chives': ('One clump of flowering chives seen from the side, many thin upright green stems, round pale purple flower heads.', 1),
    'marigold': ('One marigold plant seen from the side, several orange and gold flower heads among fine dark leaves.', 1),
    'daisy': ('One chamomile plant seen from the side, many small white daisy flowers with yellow centres on thin stems, feathery leaves.', 1),
    'geranium': ('One cranesbill geranium plant seen from the side, clusters of deep red and pink flowers over round lobed leaves.', 2),
    'bean': ('A hanging length of runner bean vine, several broad heart-shaped leaves, a few small red flowers and long green pods.', 1),
    'strawberry': ('One strawberry plant seen from the side and slightly above, toothed leaves in threes, a few small red strawberries and white flowers.', 1),
    'potato': ('One potato plant seen from the side, a bushy mound of dull dark green compound leaves on thick stems.', 1),
    'sunflower_head': ('The head of one sunflower seen exactly from the front, ragged yellow petals round a large dark brown seed disc, slightly past its best.', 1),
    'sunflower_leaf': ('A single large rough heart-shaped sunflower leaf, dull green, pale veins. ' + _UP, 1),
    'onion': ('One clump of spring onion leaves, five hollow round pointed leaves rising from one point, grey-green, the tips yellowing and bent.', 1),
}


def cut_out(picture: Image.Image, *, near: int = 14, far: int = 60) -> Image.Image:
    """The subject of ``picture`` with its white background made transparent.

    A pixel is background to the degree that it is close to white: clear within ``near`` of it in every channel, solid from
    ``far``. Specks are dropped, and the clear pixels take the colour of the nearest solid one, so a mipmap blends no white in.
    """
    rgb = np.asarray(picture.convert('RGB'), dtype='f4')
    distance = (255.0 - rgb).max(axis=2)
    alpha = np.clip((distance - near) / (far - near), 0.0, 1.0)
    solid = binary_opening(alpha > 0.5)
    pieces, count = label(solid)
    if count:
        sizes = np.bincount(pieces.ravel())
        solid = solid & (sizes[pieces] > 0.002 * solid.sum())
    alpha = np.where(solid, alpha, 0.0)
    _, (rows, columns) = distance_transform_edt(alpha < 0.95, return_indices=True)
    colour = np.where(alpha[..., None] < 0.95, rgb[rows, columns], rgb)
    return Image.fromarray(np.dstack([colour, alpha * 255.0]).round().astype(np.uint8), 'RGBA')


def framed(leaf: Image.Image, size: int, margin: int = 4) -> Image.Image:
    """``leaf`` trimmed to what shows and stretched into a square of ``size`` pixels, ``margin`` clear ones round it.

    A card then spans its subject exactly, whatever the picture's framing: the card's own width and height set the proportions.
    """
    box = leaf.getchannel('A').point(lambda a: 255 if a > 127 else 0).getbbox()
    if box is None:
        raise ValueError('nothing shows in the picture')
    square = Image.new('RGBA', (size, size), leaf.getpixel((0, 0))[:3] + (0,))
    square.paste(leaf.crop(box).resize((size - 2 * margin, size - 2 * margin), Image.Resampling.LANCZOS), (margin, margin))
    return square


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('--service', default='http://172.17.0.1:8000', help='the image server (default %(default)s)')
    parser.add_argument('--new', nargs='*', default=[], choices=CELLS, help='pictures to draw again')
    args = parser.parse_args(argv)
    rows = (len(CELLS) + COLUMNS - 1) // COLUMNS
    atlas = Image.new('RGBA', (CELL * COLUMNS, CELL * rows), (0, 0, 0, 0))
    for index, name in enumerate(CELLS):
        picture = PICTURES / ('leaf_%s.jpg' % name)
        if name in args.new or not picture.exists():
            prompt, seed = PROMPTS[name]
            draw_picture(args.service.rstrip('/'), Subject(prompt, seed, 0), picture, style=BOTANICAL)
        atlas.paste(framed(cut_out(Image.open(picture)), CELL), ((index % COLUMNS) * CELL, (index // COLUMNS) * CELL))
    with staged_file(str(ATLAS)) as stream:
        atlas.save(stream, format='PNG', optimize=True)
    print(ATLAS)


if __name__ == '__main__':
    main()
