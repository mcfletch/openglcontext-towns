"""Pictures of foliage for the cards that stand in for clumps of leaves, flowers and ivy.

Each picture is a transparent card with a few dozen leaves drawn on it, shaded from dark underneath to light on top, and for the
flowering ones a scatter of blossoms. A card stands in a window box, on a wall or in a hedge in place of a lump of solid colour.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.rng import Stream

__all__ = ['CLUMPS', 'ATLAS', 'bake_clump_cards', 'card_uv']

#: Each clump's leaf colour, whether its leaves are ivy-shaped, and the blossom colour if it flowers.
CLUMPS: dict[str, tuple[tuple[float, float, float], bool, tuple[float, float, float] | None]] = {
    'leaf': ((0.14, 0.30, 0.08), False, None),
    'leaf_light': ((0.26, 0.42, 0.12), False, None),
    'leaf_dark': ((0.09, 0.22, 0.07), False, None),
    'ivy': ((0.10, 0.26, 0.07), True, None),
    'ivy_light': ((0.20, 0.38, 0.10), True, None),
    'flower_red': ((0.14, 0.30, 0.08), False, (0.80, 0.10, 0.08)),
    'flower_yellow': ((0.16, 0.32, 0.08), False, (0.95, 0.75, 0.12)),
    'flower_white': ((0.14, 0.30, 0.08), False, (0.93, 0.92, 0.85)),
    'flower_pink': ((0.15, 0.31, 0.09), False, (0.88, 0.38, 0.55)),
}
SIZE = 128
SCALE = 3


def _leaf(centre: tuple[float, float], length: float, angle: float, ivy: bool) -> list[tuple[float, float]]:
    """The outline of one leaf pointing along ``angle``: a pointed oval, or an ivy leaf's three lobes."""
    c, s = math.cos(angle), math.sin(angle)
    if ivy:
        half = [(0.0, 0.0), (0.22, 0.12), (0.62, 0.25), (0.38, 0.45), (0.5, 0.68), (0.2, 0.7), (0.0, 1.0)]
        points = half + [(-x, y) for x, y in reversed(half[1:-1])]
    else:
        points = [(0.0, 0.0)] + [(0.5 * math.sin(t * 3.14159), t / 1.0) for t in np.linspace(0.1, 0.9, 6)] + [(0.0, 1.0)]
        points += [(-0.5 * math.sin(t * 3.14159), t) for t in np.linspace(0.9, 0.1, 6)]
    out = []
    for x, y in points:
        px, py = x * length * 0.8, y * length
        out.append((centre[0] + px * -s + py * c, centre[1] + px * c + py * s))
    return out


def _render(name: str) -> Image.Image:
    tint, ivy, blossom = CLUMPS[name]
    stream = Stream(7, 'clump', name)
    size = SIZE * SCALE
    image = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    leaves = []
    for k in range(90):
        s = stream.child('l', k)
        # more leaves low and toward the middle, so the card has a rounded top and a dense heart
        angle = s.uniform(0.0, math.tau)
        radius = (s.uniform() ** 0.6) * 0.42
        x = 0.5 + math.cos(angle) * radius * 1.0
        y = 0.52 - abs(math.sin(angle)) * radius * 0.95 + 0.06
        leaves.append((y, x, s))
    leaves.sort(key=lambda item: -item[0])
    for y, x, s in leaves:
        height = 1.0 - y
        shade = 0.62 + 0.55 * height + s.child('v').uniform(-0.12, 0.12)
        colour = tuple(int(255 * min(1.0, max(0.0, c * shade * (1.0 + s.child('h', i).uniform(-0.1, 0.1))))) for i, c in enumerate(tint))
        length = (0.2 if ivy else 0.22) * s.child('n').uniform(0.8, 1.3) * size
        angle = s.child('a').uniform(0.0, math.tau)
        outline = _leaf((x * size, y * size), length, angle, ivy)
        edge = tuple(int(c * 0.55) for c in colour)
        draw.polygon(outline, fill=colour + (255,), outline=edge + (255,))
        tip = outline[len(outline) // 2 if not ivy else 6]
        base = outline[0]
        draw.line([base, tip], fill=tuple(min(255, int(c * 1.35 + 14)) for c in colour) + (255,), width=max(1, SCALE))
    if blossom is not None:
        for k in range(14):
            s = stream.child('f', k)
            angle = s.uniform(0.0, math.tau)
            radius = (s.uniform() ** 0.7) * 0.36
            x = (0.5 + math.cos(angle) * radius) * size
            y = (0.44 - abs(math.sin(angle)) * radius * 0.9) * size
            r = s.uniform(0.035, 0.055) * size
            colour = tuple(int(255 * c * s.child('b').uniform(0.88, 1.05)) for c in blossom)
            for petal in range(5):
                a = petal * math.tau / 5 + s.uniform(0.0, 1.0)
                px, py = x + math.cos(a) * r * 0.75, y + math.sin(a) * r * 0.75
                draw.ellipse([px - r * 0.6, py - r * 0.6, px + r * 0.6, py + r * 0.6], fill=colour + (255,))
            draw.ellipse([x - r * 0.35, y - r * 0.35, x + r * 0.35, y + r * 0.35], fill=(235, 190, 40, 255))
    small = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    alpha = np.asarray(small.getchannel('A'), dtype='f4')
    rgba = np.asarray(small, dtype='u1').copy()
    rgba[..., 3] = np.where(alpha > 110, 255, 0).astype('u1')
    return Image.fromarray(rgba, 'RGBA')


#: The atlas the cards are laid out in: ``columns`` by as many rows of ``SIZE`` pixel squares, one picture each, so every card is one texture.
COLUMNS = 3
ATLAS = 'clump_atlas'


def card_uv(name: str) -> list[tuple[float, float]]:
    """The texture coordinates of ``name``'s card in the atlas, for a quad whose corners run lower left, lower right, upper right, upper left."""
    index = list(CLUMPS).index(name)
    rows = math.ceil(len(CLUMPS) / COLUMNS)
    col, row = index % COLUMNS, index // COLUMNS
    u0, u1 = col / COLUMNS, (col + 1) / COLUMNS
    v0, v1 = row / rows, (row + 1) / rows
    return [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]


def bake_clump_cards(directory: Path) -> None:
    """Write ``clump_atlas_diff.png``, every card of :data:`CLUMPS` in one picture, if it is not there."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (ATLAS + '_diff.png')
    if target.exists():
        return
    rows = math.ceil(len(CLUMPS) / COLUMNS)
    atlas = Image.new('RGBA', (SIZE * COLUMNS, SIZE * rows), (0, 0, 0, 0))
    for index, name in enumerate(CLUMPS):
        atlas.paste(_render(name), ((index % COLUMNS) * SIZE, (index // COLUMNS) * SIZE))
    partial = target.with_suffix('.part')
    atlas.save(partial, format='PNG')
    partial.replace(target)
