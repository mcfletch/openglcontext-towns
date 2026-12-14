"""Cut-out pictures of foliage for the yard's crops and its apple tree: a spray of apple leaves, one with fruit, a leek's fan, carrot tops, bean vines in flower, sage, chives and mint.

The pictures share one atlas, ``yard_cards_diff.png``, four cards across and two down. A card is a transparent square whose pixels below the
alpha cutoff are not drawn; :func:`card_uv` gives a card's texture coordinates for a quad.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.rng import Stream

__all__ = ['CARDS', 'ATLAS', 'bake_yard_cards', 'card_uv']

#: The cards in atlas order, left to right and top to bottom.
CARDS = ('apple_leaf', 'apple_fruit', 'leek', 'carrot', 'bean', 'sage', 'chive', 'mint')
ATLAS = 'yard_cards'
COLUMNS, ROWS, SIDE, SUPER = 4, 2, 256, 3

Point = tuple[float, float]
Colour = tuple[int, int, int]


def card_uv(name: str) -> list[Point]:
    """The texture coordinates of card ``name`` for a quad whose corners run lower left, lower right, upper right, upper left."""
    index = CARDS.index(name)
    col, row = index % COLUMNS, index // COLUMNS
    u0, u1, v0, v1 = col / COLUMNS, (col + 1) / COLUMNS, row / ROWS, (row + 1) / ROWS
    return [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]


def _shade(colour: Colour, factor: float) -> tuple[int, int, int, int]:
    r, g, b = (int(max(0, min(255, c * factor))) for c in colour)
    return (r, g, b, 255)


def _leaf(draw: ImageDraw.ImageDraw, base: Point, length: float, width: float, angle: float, colour: Colour, *, teeth: bool = False, vein: bool = True,
          bend: float = 0.0) -> Point:
    """A pointed leaf from ``base`` along ``angle`` (radians, 0 along +x, y down), its outline and midrib drawn; returns the tip."""
    ca, sa = math.cos(angle), math.sin(angle)
    left, right = [], []
    steps = 10
    for k in range(steps + 1):
        t = k / steps
        w = width * math.sin(math.pi * t ** 0.8) * (1.0 + (0.08 if teeth and k % 2 else 0.0))
        s = bend * length * t * t
        px, py = t * length, w / 2.0 + s
        qx, qy = t * length, -w / 2.0 + s
        left.append((base[0] + px * ca - py * sa, base[1] + px * sa + py * ca))
        right.append((base[0] + qx * ca - qy * sa, base[1] + qx * sa + qy * ca))
    outline = left + right[::-1]
    draw.polygon(outline, fill=_shade(colour, 1.0), outline=_shade(colour, 0.55))
    tip = ((left[-1][0] + right[-1][0]) / 2.0, (left[-1][1] + right[-1][1]) / 2.0)
    if vein:
        mid = [((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0) for a, b in zip(left, right, strict=True)]
        draw.line(mid, fill=_shade(colour, 1.45), width=max(1, SUPER))
    return tip


def _spray(draw: ImageDraw.ImageDraw, size: int, stream: Stream, *, leaves: int, colour: Colour, fruit: bool) -> None:
    """A twig rising from the bottom of the card with leaves along it, and two apples hanging from it when ``fruit``."""
    base = (size * 0.5, size * 0.97)
    path = [(base[0] + size * 0.12 * math.sin(t * 2.6), base[1] - t * size * 0.9) for t in np.linspace(0.0, 1.0, 14)]
    draw.line(path, fill=(86, 64, 40, 255), width=max(2, SUPER * 2))
    drawn = []
    for k in range(leaves):
        s = stream.child('leaf', k)
        t = 0.12 + 0.86 * (k + 0.5) / leaves
        at = path[min(len(path) - 1, int(t * (len(path) - 1)))]
        side = -1.0 if k % 2 else 1.0
        angle = -math.pi / 2.0 + side * s.uniform(0.7, 1.15)
        length = size * s.uniform(0.2, 0.3) * (1.1 - 0.35 * t)
        shade = s.uniform(0.82, 1.18)
        drawn.append((at, length, angle, shade))
    for at, length, angle, shade in drawn:
        _leaf(draw, at, length, length * 0.5, angle, (int(colour[0] * shade), int(colour[1] * shade), int(colour[2] * shade)), teeth=True, bend=0.12 * (1 if math.cos(angle) > 0 else -1))
    top = path[-1]
    _leaf(draw, top, size * 0.2, size * 0.1, -math.pi / 2.0, colour, teeth=True)
    if fruit:
        for k, (dx, red) in enumerate(((-0.17, True), (0.14, False))):
            hang = (path[5 + 3 * k][0] + dx * size, path[5 + 3 * k][1] + size * 0.04)
            draw.line([path[5 + 3 * k], hang], fill=(70, 54, 34, 255), width=max(1, SUPER))
            r = size * 0.1
            body = (150, 28, 20) if red else (170, 176, 60)
            draw.ellipse([hang[0] - r, hang[1], hang[0] + r, hang[1] + 2.0 * r * 0.95], fill=(*body, 255), outline=_shade(body, 0.5))
            draw.ellipse([hang[0] - r * 0.45, hang[1] + r * 0.25, hang[0] - r * 0.05, hang[1] + r * 0.65], fill=_shade(body, 1.5))
            if red:
                draw.arc([hang[0] - r * 0.9, hang[1] + r * 0.1, hang[0] + r * 0.9, hang[1] + r * 1.8], 20, 160, fill=(214, 168, 44, 255), width=SUPER)


def _leek(draw: ImageDraw.ImageDraw, size: int, stream: Stream) -> None:
    """A fan of blue-green blades over a pale shaft."""
    base = (size * 0.5, size * 0.98)
    draw.polygon([(base[0] - size * 0.045, base[1]), (base[0] + size * 0.045, base[1]), (base[0] + size * 0.03, base[1] - size * 0.34), (base[0] - size * 0.03, base[1] - size * 0.34)],
                 fill=(214, 224, 188, 255), outline=(150, 168, 130, 255))
    for k in range(9):
        s = stream.child('blade', k)
        angle = -math.pi / 2.0 + (k - 4) * 0.16 + s.uniform(-0.05, 0.05)
        at = (base[0] + (k - 4) * size * 0.012, base[1] - size * s.uniform(0.28, 0.36))
        length = size * s.uniform(0.5, 0.62)
        _leaf(draw, at, length, size * 0.075, angle, (int(60 * s.uniform(0.85, 1.2)), int(112 * s.uniform(0.85, 1.15)), int(86 * s.uniform(0.9, 1.1))), bend=0.1 * (k - 4) / 4.0)


def _carrot(draw: ImageDraw.ImageDraw, size: int, stream: Stream) -> None:
    """Feathery fronds rising from the crown."""
    base = (size * 0.5, size * 0.98)
    for k in range(9):
        s = stream.child('frond', k)
        lean = (k - 4) * 0.14 + s.uniform(-0.05, 0.05)
        length = size * s.uniform(0.6, 0.85)
        points = [(base[0] + math.sin(lean * t) * length * 0.7 * t, base[1] - length * t) for t in np.linspace(0.0, 1.0, 12)]
        green = (int(70 * s.uniform(0.9, 1.2)), int(140 * s.uniform(0.9, 1.15)), int(52 * s.uniform(0.9, 1.1)))
        draw.line(points, fill=_shade(green, 0.85), width=max(1, SUPER))
        for j in range(3, 12):
            p = points[j]
            reach = size * 0.07 * (1.0 - j / 14.0)
            for side in (-1, 1):
                tip = (p[0] + side * reach, p[1] - reach * 0.7)
                draw.line([p, tip], fill=_shade(green, 0.9), width=max(1, SUPER))
                draw.ellipse([tip[0] - reach * 0.45, tip[1] - reach * 0.45, tip[0] + reach * 0.45, tip[1] + reach * 0.45], fill=_shade(green, 1.05))


def _bean(draw: ImageDraw.ImageDraw, size: int, stream: Stream) -> None:
    """A dense mass of heart-shaped bean leaves, scarlet flowers and a few long pods."""
    for k in range(34):
        s = stream.child('leaf', k)
        x, y = size * s.uniform(0.1, 0.9), size * s.uniform(0.08, 0.95)
        r = size * s.uniform(0.07, 0.11)
        shade = s.uniform(0.75, 1.2)
        colour = (int(46 * shade), int(112 * shade), int(40 * shade))
        draw.ellipse([x - r, y - r * 0.8, x, y + r * 0.6], fill=_shade(colour, 1.0), outline=_shade(colour, 0.5))
        draw.ellipse([x, y - r * 0.8, x + r, y + r * 0.6], fill=_shade(colour, 1.05), outline=_shade(colour, 0.5))
        draw.polygon([(x - r * 0.95, y + r * 0.1), (x + r * 0.95, y + r * 0.1), (x, y + r * 1.4)], fill=_shade(colour, 1.0), outline=_shade(colour, 0.5))
        draw.line([(x, y - r * 0.6), (x, y + r * 1.2)], fill=_shade(colour, 1.5), width=SUPER)
    for k in range(7):
        s = stream.child('flower', k)
        x, y = size * s.uniform(0.15, 0.85), size * s.uniform(0.15, 0.7)
        r = size * 0.03
        for p in range(4):
            a = p * math.pi / 2.0 + s.uniform(0.0, 0.5)
            draw.ellipse([x + math.cos(a) * r - r, y + math.sin(a) * r - r, x + math.cos(a) * r + r, y + math.sin(a) * r + r], fill=(204, 34, 24, 255))
    for k in range(4):
        s = stream.child('pod', k)
        x, y = size * s.uniform(0.2, 0.8), size * s.uniform(0.25, 0.6)
        draw.line([(x, y), (x + size * s.uniform(-0.03, 0.03), y + size * 0.26)], fill=(96, 154, 52, 255), width=SUPER * 3)


def _sage(draw: ImageDraw.ImageDraw, size: int, stream: Stream) -> None:
    """Grey-green oval leaves in pairs up several woody stems."""
    for stem in range(4):
        s = stream.child('stem', stem)
        x0 = size * (0.2 + 0.2 * stem)
        top = size * s.uniform(0.15, 0.4)
        draw.line([(x0, size * 0.98), (x0 + size * s.uniform(-0.08, 0.08), top)], fill=(96, 84, 62, 255), width=SUPER * 2)
        for k in range(8):
            y = size * 0.95 - (size * 0.95 - top) * (k + 0.5) / 8.0
            for side in (-1, 1):
                a = -math.pi / 2.0 + side * s.child(k, side).uniform(0.9, 1.3)
                shade = s.child('s', k, side).uniform(0.85, 1.15)
                _leaf(draw, (x0, y), size * 0.14, size * 0.09, a, (int(124 * shade), int(142 * shade), int(112 * shade)), vein=True)


def _chive(draw: ImageDraw.ImageDraw, size: int, stream: Stream) -> None:
    """A tuft of thin blades with purple pompom flowers."""
    base = (size * 0.5, size * 0.98)
    for k in range(26):
        s = stream.child('blade', k)
        lean = s.uniform(-0.5, 0.5)
        length = size * s.uniform(0.4, 0.8)
        points = [(base[0] + size * s.uniform(-0.1, 0.1) * (1 - t) + lean * length * t * t, base[1] - length * t) for t in np.linspace(0.0, 1.0, 8)]
        draw.line(points, fill=(int(60 * s.uniform(0.9, 1.3)), int(120 * s.uniform(0.9, 1.2)), 56, 255), width=SUPER * 2)
    for k in range(4):
        s = stream.child('flower', k)
        x, y = size * s.uniform(0.3, 0.7), size * s.uniform(0.12, 0.35)
        draw.line([(x, y), (base[0] + (x - base[0]) * 0.3, base[1])], fill=(80, 130, 60, 255), width=SUPER)
        for p in range(14):
            a = s.child('p', p).uniform(0.0, math.tau)
            r = size * 0.035 * s.child('r', p).uniform(0.4, 1.0)
            draw.ellipse([x + math.cos(a) * r - 6, y + math.sin(a) * r - 6, x + math.cos(a) * r + 6, y + math.sin(a) * r + 6], fill=(168, 96, 196, 255))


def _mint(draw: ImageDraw.ImageDraw, size: int, stream: Stream) -> None:
    """Serrated bright leaves up four upright stems."""
    for stem in range(5):
        s = stream.child('stem', stem)
        x0 = size * (0.12 + 0.19 * stem)
        top = size * s.uniform(0.1, 0.35)
        draw.line([(x0, size * 0.98), (x0 + size * s.uniform(-0.05, 0.05), top)], fill=(96, 112, 56, 255), width=SUPER * 2)
        for k in range(9):
            y = size * 0.95 - (size * 0.95 - top) * (k + 0.5) / 9.0
            for side in (-1, 1):
                a = -math.pi / 2.0 + side * s.child(k, side).uniform(0.7, 1.2)
                shade = s.child('s', k, side).uniform(0.85, 1.2)
                _leaf(draw, (x0, y), size * 0.13, size * 0.085, a, (int(70 * shade), int(142 * shade), int(52 * shade)), teeth=True)


def _render(name: str) -> Image.Image:
    size = SIDE * SUPER
    stream = Stream(11, 'yard-card', name)
    image = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if name == 'apple_leaf':
        _spray(draw, size, stream, leaves=11, colour=(52, 98, 36), fruit=False)
    elif name == 'apple_fruit':
        _spray(draw, size, stream, leaves=9, colour=(56, 104, 38), fruit=True)
    elif name == 'leek':
        _leek(draw, size, stream)
    elif name == 'carrot':
        _carrot(draw, size, stream)
    elif name == 'bean':
        _bean(draw, size, stream)
    elif name == 'sage':
        _sage(draw, size, stream)
    elif name == 'chive':
        _chive(draw, size, stream)
    else:
        _mint(draw, size, stream)
    small = image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    rgba = np.asarray(small, dtype='u1').copy()
    rgba[..., 3] = np.where(rgba[..., 3] > 110, 255, 0).astype('u1')
    return Image.fromarray(rgba, 'RGBA')


def bake_yard_cards(directory: Path) -> None:
    """Write ``yard_cards_diff.png``, every card of :data:`CARDS` in one picture, if it is not there."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (ATLAS + '_diff.png')
    if target.exists():
        return
    atlas = Image.new('RGBA', (SIDE * COLUMNS, SIDE * ROWS), (0, 0, 0, 0))
    for index, name in enumerate(CARDS):
        atlas.paste(_render(name), ((index % COLUMNS) * SIDE, (index // COLUMNS) * SIDE))
    partial = target.with_suffix('.part')
    atlas.save(partial, format='PNG')
    partial.replace(target)
