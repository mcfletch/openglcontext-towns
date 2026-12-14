"""Cloth and paper for the living rooms: a patchwork quilt, a braided rug, a rag rug and a hand-drawn map."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, seeded, smoothstep

__all__ = ['quilt_patch', 'rug_braided', 'rug_rag', 'map_parchment', 'MAP_ASPECT']

Array = np.ndarray
MAP_ASPECT = 1.35

_CLOTH = ((150, 62, 52), (196, 150, 70), (70, 98, 120), (96, 110, 70), (205, 190, 160), (110, 70, 90), (60, 52, 48), (172, 112, 78))


def _fibre(size: int, rng: np.random.Generator) -> Array:
    """A fine weave: two sets of threads at right angles with a little noise, tiling."""
    yy, xx = np.mgrid[0:size, 0:size].astype('f4')
    count = size / 4.0
    weave = 0.5 + 0.25 * np.sin(2 * math.pi * xx / size * count) * np.sin(2 * math.pi * yy / size * count)
    return weave + 0.15 * fbm(size, rng, size / 8, size / 2, 0.3)


def quilt_patch(size: int) -> Picture:
    """A patchwork quilt that tiles: a grid of cloth squares, plain, cut in a diamond or in nine, quilted along their seams.

    The squares repeat every five across a picture of six, so the picture meets itself at its edges.
    """
    rng = seeded('quilt_patch')
    cells, period = 6, 5
    cell = size / cells
    patterns = [(tuple(_CLOTH[int(c)] for c in rng.integers(0, len(_CLOTH), 2)), int(rng.integers(0, 3))) for _ in range(period * period)]
    image = Image.new('RGB', (size, size))
    draw = ImageDraw.Draw(image)
    for j in range(cells):
        for i in range(cells):
            (a, b), kind = patterns[(j % period) * period + i % period]
            x0, y0 = i * cell, j * cell
            draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=a)
            if kind == 1:
                draw.polygon([(x0 + cell / 2, y0 + 2), (x0 + cell - 2, y0 + cell / 2), (x0 + cell / 2, y0 + cell - 2), (x0 + 2, y0 + cell / 2)], fill=b)
            elif kind == 2:
                third = cell / 3
                for n in (0, 2, 4, 6, 8):
                    draw.rectangle([x0 + (n % 3) * third, y0 + (n // 3) * third, x0 + (n % 3 + 1) * third, y0 + (n // 3 + 1) * third], fill=b)
    colour = np.asarray(image, dtype='f4') / 255.0
    seam = np.zeros((size, size), dtype='f4')
    for k in range(cells * 3):
        wrapped = [(int(k * cell / 3) + d) % size for d in (-1, 0, 1)]
        seam[:, wrapped] = 1.0
        seam[wrapped, :] = 1.0
    seam = blur(seam, 1.2)
    weave = _fibre(size, rng)
    shade = 0.82 + 0.3 * weave
    colour = np.clip(colour * shade[..., None] * (1.0 - 0.22 * seam[..., None]), 0, 1)
    height = 0.5 * weave - 1.2 * seam
    return Picture(colour, height, strength=0.5, ao=np.clip(1.0 - 0.3 * seam, 0, 1), roughness=0.95)


def _disc_picture(size: int, field: Array, colour: Array, height: Array, roughness: float = 0.95) -> Picture:
    return Picture(np.clip(colour, 0, 1), height, strength=0.6, ao=np.clip(0.85 + 0.15 * field, 0, 1), roughness=roughness, wrap=False)


def rug_braided(size: int) -> Picture:
    """A braided rug seen from above, drawn once on a square: a spiral of plaited rag cord in bands of dyed wool, darker at the rim."""
    rng = seeded('rug_braided')
    yy, xx = np.mgrid[0:size, 0:size].astype('f4')
    x, y = (xx / size - 0.5) * 2.0, (yy / size - 0.5) * 2.0
    radius = np.sqrt(x * x + y * y)
    angle = np.arctan2(y, x)
    cord = 22.0
    turn = radius * cord + angle / (2 * math.pi) * 0.5
    band = np.floor(radius * 5.0).astype(int)
    tones = np.array([(150, 62, 52), (205, 190, 160), (70, 98, 120), (196, 150, 70), (96, 110, 70)], dtype='f4') / 255.0
    base = tones[band % len(tones)]
    plait = 0.5 + 0.5 * np.sin(turn * 2 * math.pi) * np.cos(angle * 90.0 + turn * 6.0)
    colour = base * (0.62 + 0.5 * plait[..., None])
    colour *= (0.9 + 0.1 * fbm(size, rng, 6, 80, 0.8))[..., None]
    edge = smoothstep(0.96, 1.0, radius)
    colour = colour * (1.0 - 0.5 * edge[..., None]) + 0.0
    colour[radius > 1.0] = (0.25, 0.2, 0.15)
    return _disc_picture(size, plait, colour, plait + 0.0)


def rug_rag(size: int) -> Picture:
    """A rag rug drawn once on a square: strips of old cloth woven in rows, with a plain dark border."""
    rng = seeded('rug_rag')
    rows = 40
    row = max(1, size // rows)
    image = np.zeros((size, size, 3), dtype='f4')
    for r in range(rows):
        x = 0
        while x < size:
            width = int(rng.integers(row * 2, row * 9))
            tone = np.asarray(_CLOTH[int(rng.integers(0, len(_CLOTH)))], dtype='f4') / 255.0
            image[r * row:(r + 1) * row, x:x + width] = tone * rng.uniform(0.7, 1.05)
            x += width
    yy, xx = np.mgrid[0:size, 0:size].astype('f4')
    weave = 0.5 + 0.5 * np.sin(yy / row * 2 * math.pi) ** 2
    border = np.minimum(np.minimum(xx, size - xx), np.minimum(yy, size - yy)) / size
    frame = smoothstep(0.05, 0.07, border)
    image = image * (0.7 + 0.3 * weave[..., None]) * (0.4 + 0.6 * frame[..., None])
    return Picture(np.clip(image, 0, 1), weave + 0.2 * fbm(size, rng, 8, 90, 0.5), strength=0.5, ao=0.92, roughness=0.97, wrap=False)


def map_parchment(size: int) -> Picture:
    """A hand-drawn map of the keep's country on parchment: a coast, hills, forest, a river, dotted roads, a tower marked with a wyvern and a compass rose.

    The map is ``MAP_ASPECT`` times as wide as it is high and is squeezed into the square every picture is written as.
    """
    rng = seeded('map_parchment')
    width = round(size * MAP_ASPECT)
    stain = fbm((size, width), rng, 2, 14, 1.0)
    paper = np.stack([0.80 + 0.05 * stain, 0.70 + 0.05 * stain, 0.50 + 0.05 * stain], axis=2)
    edge = np.minimum(np.minimum(*np.meshgrid(np.arange(width), np.arange(size))), np.minimum(*np.meshgrid(width - np.arange(width), size - np.arange(size)))) / size
    paper *= (0.7 + 0.3 * smoothstep(0.0, 0.08, edge))[..., None]
    image = Image.fromarray(np.clip(paper * 255, 0, 255).astype('u1'))
    ink = (60, 40, 28)
    draw = ImageDraw.Draw(image)
    s = size / 100.0
    coast = [(0, 70), (8, 62), (14, 66), (22, 55), (30, 58), (38, 48), (40, 38), (46, 30), (55, 28), (60, 20), (70, 16), (85, 18), (100, 10)]
    draw.line([(x * s, y * s) for x, y in coast], fill=ink, width=max(2, int(s * 0.8)), joint='curve')
    draw.polygon([(x * s, y * s) for x, y in [*coast, (100, 0), (0, 0)]], fill=(172, 150, 118))
    draw.line([(x * s, y * s) for x, y in coast], fill=ink, width=max(2, int(s * 0.8)), joint='curve')
    draw.line([(x * s, y * s) for x, y in [(62, 22), (58, 40), (66, 55), (60, 72), (64, 100)]], fill=(70, 90, 120), width=max(2, int(s * 0.9)), joint='curve')
    for _ in range(34):
        cx, cy = rng.uniform(8, 128) * s, rng.uniform(34, 98) * s
        r = s * rng.uniform(1.6, 2.6)
        if rng.uniform() < 0.5:
            draw.line([(cx - r, cy + r * 0.6), (cx, cy - r), (cx + r, cy + r * 0.6)], fill=ink, width=max(1, int(s * 0.35)))
        else:
            draw.ellipse([cx - r * 0.7, cy - r * 0.7, cx + r * 0.7, cy + r * 0.7], outline=(70, 96, 60), width=max(1, int(s * 0.4)))
    road = [(30, 90), (45, 80), (60, 74), (78, 60), (96, 50), (110, 42)]
    for (ax, ay), (bx, by) in zip(road, road[1:], strict=False):
        for t in np.linspace(0, 1, 9):
            px, py = (ax + (bx - ax) * t) * s, (ay + (by - ay) * t) * s
            draw.ellipse([px - s * 0.3, py - s * 0.3, px + s * 0.3, py + s * 0.3], fill=(130, 50, 40))
    # the tower, a square with a flag, ringed in red; the wyvern's nest on it
    tx, ty = 78 * s, 60 * s
    draw.ellipse([tx - 6 * s, ty - 6 * s, tx + 6 * s, ty + 6 * s], outline=(150, 40, 34), width=max(2, int(s * 0.6)))
    draw.rectangle([tx - 1.6 * s, ty - 2 * s, tx + 1.6 * s, ty + 2 * s], fill=ink)
    draw.polygon([(tx, ty - 2 * s), (tx + 4 * s, ty - 3.4 * s), (tx, ty - 4.6 * s)], fill=(150, 40, 34))
    # compass
    cx, cy, r = 112 * s, 82 * s, 9 * s
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=max(1, int(s * 0.4)))
    for degrees in range(0, 360, 90):
        dx, dy = math.sin(math.radians(degrees)), -math.cos(math.radians(degrees))
        draw.polygon([(cx + dx * r * 1.4, cy + dy * r * 1.4), (cx - dy * r * 0.18, cy + dx * r * 0.18), (cx + dy * r * 0.18, cy - dx * r * 0.18)], fill=ink)
    image = image.resize((size, size), Image.Resampling.LANCZOS)
    colour = np.asarray(image, dtype='f4') / 255.0
    height = 0.2 * fbm(size, rng, 2, 14, 1.0) + 0.6 * (colour.sum(axis=2) < 1.0)
    return Picture(colour, height, strength=0.3, ao=0.95, roughness=0.9, wrap=False)
