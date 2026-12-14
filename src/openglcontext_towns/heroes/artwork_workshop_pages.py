"""Drawn pages and surfaces for the workshop: open-book spreads (runes, anatomy, a star chart, a ledger), a street drawing, loose sheets, a jar label, a clouded mirror and the summoning circle."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    blur,
    fbm,
    rune_strokes,
    seeded,
    smoothstep,
    streaks,
)

__all__ = ['SPREAD_ASPECT', 'SHEET_ASPECT', 'STREET_ASPECT', 'LABEL_ASPECT', 'PAGES', 'ws_mirror_grime', 'ws_circle']

Array = np.ndarray

#: Width over height of an open book's two pages, a single sheet, the drawing of the street and a jar label.
SPREAD_ASPECT = 1.4
SHEET_ASPECT = 0.72
STREET_ASPECT = 0.78
LABEL_ASPECT = 1.25

INK = (40, 26, 18)
RED = (142, 30, 24)
BLUE = (34, 44, 82)


def _paper(width: int, height: int, rng: np.random.Generator, tone: tuple[float, float, float] = (0.80, 0.70, 0.50)) -> Array:
    """Aged paper, ``(height, width, 3)`` in 0 to 1: stained, darker at the edges."""
    stain = fbm((height, width), rng, 2, 12, 1.0)
    fibre = fbm((height, width), rng, 30, min(width, height) / 2, 0.3)
    y, x = np.mgrid[0:height, 0:width].astype('f4')
    edge = np.minimum(np.minimum(x, width - x), np.minimum(y, height - y)) / height
    vignette = 0.6 + 0.4 * smoothstep(0.0, 0.07, edge)
    paper = np.stack([tone[i] + 0.06 * stain + 0.02 * fibre for i in range(3)], axis=2) * vignette[..., None]
    return np.clip(paper, 0, 1)


def _squeeze(image: Image.Image, size: int) -> Array:
    """The picture as a square of ``size`` pixels in 0 to 1: the page is drawn at its own aspect and squeezed, as the map is."""
    return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype='f4') / 255.0


def _pen(base: Array, scale: int = 2) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    height, width = base.shape[:2]
    image = Image.fromarray(np.clip(base * 255, 0, 255).astype('u1')).resize((width * scale, height * scale), Image.Resampling.BICUBIC)
    return image, ImageDraw.Draw(image)


def _scribble(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], rng: np.random.Generator, *, lines: int, ink: tuple[int, int, int] = INK,
              weight: float = 1.0, hand: float = 8.0) -> None:
    """``lines`` lines of handwriting inside ``box``: short wavy dashes with gaps between the words."""
    x0, y0, x1, y1 = box
    pitch = (y1 - y0) / max(lines, 1)
    for k in range(lines):
        y = y0 + pitch * (k + 0.6)
        x = x0
        end = x1 - rng.uniform(0, (x1 - x0) * 0.25) if k == lines - 1 else x1
        while x < end - hand:
            word = min(end - x, rng.uniform(2.0, 7.0) * hand)
            points = []
            t = 0.0
            while t < word:
                points.append((x + t, y + math.sin(t * 0.9 + k) * pitch * 0.14 + rng.uniform(-1, 1) * pitch * 0.07))
                t += hand * 0.45
            if len(points) > 1:
                draw.line(points, fill=ink, width=max(1, round(weight)))
            x += word + hand * 0.9


def _rune(draw: ImageDraw.ImageDraw, index: int, x: float, y: float, w: float, h: float, ink: tuple[int, int, int] = INK, width: int = 4) -> None:
    for stroke in rune_strokes(index):
        draw.line([(x + px * w, y + py * h) for px, py in stroke], fill=ink, width=width)


def _circle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, ink: tuple[int, int, int] = INK, width: int = 4) -> None:
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=width)


def _polygon_points(cx: float, cy: float, r: float, n: int, turn: float = -math.pi / 2) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(turn + 2 * math.pi * k / n), cy + r * math.sin(turn + 2 * math.pi * k / n)) for k in range(n)]


def _ring_runes(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, count: int, size: float, offset: int = 0, ink: tuple[int, int, int] = INK) -> None:
    for k in range(count):
        a = 2 * math.pi * k / count
        px, py = cx + r * math.cos(a), cy + r * math.sin(a)
        _rune(draw, k + offset, px - size / 2, py - size / 2, size, size, ink, 2)


def _gutter(colour: Array) -> Array:
    """Shade the fold in the middle of a spread and curl the outer edges."""
    width = colour.shape[1]
    x = np.linspace(-1.0, 1.0, width)[None, :, None]
    fold = np.exp(-(x / 0.07) ** 2)
    curl = smoothstep(0.78, 1.0, np.abs(x)) * 0.25
    return colour * (1.0 - 0.45 * fold - curl)


def _finish(image: Image.Image, size: int, *, rng: np.random.Generator, spread: bool = False) -> Picture:
    colour = _squeeze(image, size)
    if spread:
        colour = _gutter(colour)
    height = 0.5 * (colour.sum(axis=2) < 1.4) + 0.1 * fbm(size, rng, 3, 20, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=0.3, ao=0.95, roughness=0.9, wrap=False)


def _spread(size: int, name: str, draw_pages: Callable[[ImageDraw.ImageDraw, int, int, np.random.Generator], None]) -> Picture:
    rng = seeded(name)
    height = size
    width = round(size * SPREAD_ASPECT)
    image, draw = _pen(_paper(width, height, rng))
    draw_pages(draw, width * 2, height * 2, rng)
    return _finish(image.resize((width, height), Image.Resampling.LANCZOS), size, rng=rng, spread=True)


def ws_spread_runes(size: int) -> Picture:
    """An open book of rune rows: a red initial in a ruled box and lines of glyphs on the left, glyph columns with some circled in red on the right."""
    def pages(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        box = h * 0.22
        draw.rectangle([w * 0.07, h * 0.09, w * 0.07 + box, h * 0.09 + box], outline=RED, width=4)
        _rune(draw, 3, w * 0.07 + box * 0.2, h * 0.09 + box * 0.15, box * 0.6, box * 0.7, RED, 6)
        for row in range(11):
            y = h * 0.12 + row * h * 0.07
            x = w * 0.07 + (box + h * 0.03 if row < 3 else 0.0)
            while x < w * 0.45:
                _rune(draw, int(rng.integers(0, 12)), x, y, h * 0.035, h * 0.05)
                x += h * 0.045
        for col in range(6):
            for row in range(10):
                x, y = w * 0.56 + col * h * 0.07, h * 0.1 + row * h * 0.08
                index = int(rng.integers(0, 12))
                _rune(draw, index, x, y, h * 0.04, h * 0.055)
                if rng.random() < 0.12:
                    _circle(draw, x + h * 0.02, y + h * 0.027, h * 0.04, RED, 3)
        draw.line([(w * 0.56, h * 0.93), (w * 0.93, h * 0.93)], fill=INK, width=5)
    return _spread(size, 'ws_spread_runes', pages)


def ws_spread_anatomy(size: int) -> Picture:
    """An open book of anatomy: a standing figure with heart, lungs and bowels marked and leaders to notes on the left, a hand and a skull on the right."""
    def pages(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        cx = w * 0.25
        top = h * 0.07
        draw.ellipse([cx - h * 0.05, top, cx + h * 0.05, top + h * 0.12], outline=INK, width=5)
        draw.line([(cx, top + h * 0.12), (cx, top + h * 0.15)], fill=INK, width=5)
        draw.polygon([(cx - h * 0.1, top + h * 0.17), (cx + h * 0.1, top + h * 0.17), (cx + h * 0.07, top + h * 0.5), (cx - h * 0.07, top + h * 0.5)], outline=INK, width=5)
        for s in (-1, 1):
            draw.line([(cx + s * h * 0.1, top + h * 0.17), (cx + s * h * 0.2, top + h * 0.33), (cx + s * h * 0.23, top + h * 0.5)], fill=INK, width=5)
            draw.line([(cx + s * h * 0.04, top + h * 0.5), (cx + s * h * 0.06, top + h * 0.7), (cx + s * h * 0.05, top + h * 0.88)], fill=INK, width=5)
            draw.ellipse([cx + s * h * 0.035 - h * 0.035, top + h * 0.2, cx + s * h * 0.035 + h * 0.035, top + h * 0.34], outline=BLUE, width=5)
        draw.ellipse([cx - h * 0.015, top + h * 0.26, cx + h * 0.035, top + h * 0.32], fill=RED)
        for k in range(4):
            draw.arc([cx - h * 0.05, top + h * (0.36 + k * 0.03), cx + h * 0.05, top + h * (0.42 + k * 0.03)], 20, 160, fill=RED, width=5)
        for k, side in enumerate((-1, 1, -1, 1)):
            y = top + h * (0.15 + 0.09 * k)
            draw.line([(cx + side * h * 0.02, y), (cx + side * h * 0.3, y - h * 0.02)], fill=INK, width=3)
            x0 = cx + side * h * 0.3
            _scribble(draw, (min(x0, x0 + side * h * 0.2), y - h * 0.045, max(x0, x0 + side * h * 0.2), y + h * 0.01), rng, lines=2, hand=h * 0.012)
        for fx in range(5):
            a = -0.8 + 0.4 * fx
            draw.line([(w * 0.62, h * 0.55), (w * 0.62 + math.sin(a) * h * 0.3, h * 0.55 - math.cos(a) * h * 0.3)], fill=INK, width=5)
        draw.ellipse([w * 0.58, h * 0.52, w * 0.66, h * 0.64], outline=INK, width=5)
        sx, sy = w * 0.8, h * 0.28
        draw.ellipse([sx - h * 0.12, sy - h * 0.14, sx + h * 0.12, sy + h * 0.1], outline=INK, width=5)
        for ex in (-1, 1):
            draw.ellipse([sx + ex * h * 0.05 - h * 0.03, sy - h * 0.04, sx + ex * h * 0.05 + h * 0.03, sy + h * 0.03], fill=INK)
        draw.polygon([(sx, sy + h * 0.02), (sx - h * 0.015, sy + h * 0.06), (sx + h * 0.015, sy + h * 0.06)], fill=INK)
        for k in range(6):
            draw.line([(sx - h * 0.09 + k * h * 0.036, sy + h * 0.1), (sx - h * 0.09 + k * h * 0.036, sy + h * 0.15)], fill=INK, width=5)
        _scribble(draw, (w * 0.56, h * 0.7, w * 0.94, h * 0.93), rng, lines=5, hand=h * 0.014)
    return _spread(size, 'ws_spread_anatomy', pages)


def ws_spread_stars(size: int) -> Picture:
    """An open book of a star chart: a ringed disc of constellations with the ecliptic and a moon on the left, a table of phases and lines of figures on the right."""
    def pages(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        cx, cy, r = w * 0.25, h * 0.46, h * 0.38
        for f in (1.0, 0.94, 0.5):
            _circle(draw, cx, cy, r * f, INK, 3)
        draw.ellipse([cx - r * 0.7, cy - r * 0.3, cx + r * 0.7, cy + r * 0.3], outline=RED, width=5)
        for k in range(48):
            a = 2 * math.pi * k / 48
            n = 0.06 if k % 4 == 0 else 0.03
            draw.line([(cx + r * 0.94 * math.cos(a), cy + r * 0.94 * math.sin(a)), (cx + r * (0.94 + n) * math.cos(a), cy + r * (0.94 + n) * math.sin(a))], fill=INK, width=3)
        for _ in range(9):
            pts = []
            a = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(0.1, 0.7)
            x, y = cx + r * d * math.cos(a), cy + r * d * math.sin(a)
            for _k in range(int(rng.integers(3, 6))):
                pts.append((x, y))
                x += rng.uniform(-0.12, 0.12) * r
                y += rng.uniform(-0.12, 0.12) * r
            draw.line(pts, fill=BLUE, width=3)
            for px, py in pts:
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=INK)
        draw.ellipse([cx + r * 0.1, cy - r * 0.15, cx + r * 0.28, cy + r * 0.03], fill=RED)
        for k in range(8):
            mx, my = w * 0.56 + k * h * 0.095, h * 0.12
            draw.ellipse([mx, my, mx + h * 0.07, my + h * 0.07], outline=INK, width=5)
            draw.pieslice([mx, my, mx + h * 0.07, my + h * 0.07], 90 + 45 * k, 270 + 45 * k, fill=INK)
        for row in range(10):
            y = h * 0.28 + row * h * 0.063
            _scribble(draw, (w * 0.56, y, w * 0.7, y + h * 0.05), rng, lines=1, hand=h * 0.014)
            for col in range(3):
                x = w * 0.72 + col * h * 0.09
                for dgt in range(3):
                    draw.line([(x + dgt * 12, y), (x + dgt * 12, y + h * 0.04)], fill=INK if (row + col) % 3 else RED, width=3)
    return _spread(size, 'ws_spread_stars', pages)


def ws_spread_ledger(size: int) -> Picture:
    """An open ledger ruled in two columns of figures: the left in black ink, the right in a dull dark red, against names."""
    def pages(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        for page in (0, 1):
            x0 = w * (0.06 + 0.5 * page)
            x1 = w * (0.44 + 0.5 * page)
            for x in (x0, x0 + (x1 - x0) * 0.5, x0 + (x1 - x0) * 0.75, x1):
                draw.line([(x, h * 0.08), (x, h * 0.94)], fill=INK, width=3)
            for row in range(24):
                y = h * 0.1 + row * h * 0.035
                draw.line([(x0, y), (x1, y)], fill=(120, 100, 76), width=1)
                _scribble(draw, (x0 + 4, y - h * 0.03, x0 + (x1 - x0) * 0.5 - 4, y), rng, lines=1, hand=h * 0.011)
                for col, tone in ((0.5, INK), (0.75, (96, 20, 20))):
                    cx = x0 + (x1 - x0) * col
                    if rng.random() < 0.85:
                        _scribble(draw, (cx + 4, y - h * 0.03, cx + (x1 - x0) * 0.25 - 4, y), rng, lines=1, ink=tone, hand=h * 0.009)
    return _spread(size, 'ws_spread_ledger', pages)


def _sheet(size: int, name: str, aspect: float, draw_sheet: Callable[[ImageDraw.ImageDraw, int, int, np.random.Generator], None], tone: tuple[float, float, float] = (0.80, 0.70, 0.50)) -> Picture:
    rng = seeded(name)
    height = size
    width = round(size * aspect)
    image, draw = _pen(_paper(width, height, rng, tone))
    draw_sheet(draw, width * 2, height * 2, rng)
    return _finish(image.resize((width, height), Image.Resampling.LANCZOS), size, rng=rng)


def ws_sheet_script(size: int) -> Picture:
    """A loose sheet of close handwriting with a margin note in red and a blot."""
    def sheet(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        _scribble(draw, (w * 0.1, h * 0.08, w * 0.9, h * 0.7), rng, lines=17, hand=h * 0.012)
        _scribble(draw, (w * 0.1, h * 0.74, w * 0.6, h * 0.9), rng, lines=4, ink=RED, hand=h * 0.012)
        draw.ellipse([w * 0.7, h * 0.78, w * 0.8, h * 0.85], fill=(30, 28, 50))
    return _sheet(size, 'ws_sheet_script', SHEET_ASPECT, sheet)


def ws_sheet_scrawl(size: int) -> Picture:
    """A loose sheet of a half-worked sum: a circle drawn with compasses, struck through, and columns of numerals."""
    def sheet(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        _circle(draw, w * 0.5, h * 0.3, h * 0.2, INK, 3)
        _circle(draw, w * 0.5, h * 0.3, h * 0.12, INK, 2)
        draw.line([(w * 0.2, h * 0.1), (w * 0.8, h * 0.5)], fill=RED, width=4)
        draw.line([(w * 0.8, h * 0.1), (w * 0.2, h * 0.5)], fill=RED, width=4)
        for col in range(3):
            for row in range(9):
                _scribble(draw, (w * (0.1 + 0.3 * col), h * (0.56 + 0.04 * row), w * (0.3 + 0.3 * col), h * (0.6 + 0.04 * row)), rng, lines=1, hand=h * 0.011)
    return _sheet(size, 'ws_sheet_scrawl', SHEET_ASPECT, sheet, (0.76, 0.68, 0.5))


def ws_sheet_street(size: int) -> Picture:
    """An ink drawing of the shop's own street front: a gabled timber house with a jettied storey, a door and three windows, each window and the door struck with a red cross, a line from them to a ringed rune below."""
    def sheet(draw: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        l, r = w * 0.18, w * 0.82
        draw.rectangle([l, h * 0.46, r, h * 0.74], outline=INK, width=4)
        draw.rectangle([l - w * 0.04, h * 0.28, r + w * 0.04, h * 0.46], outline=INK, width=4)
        draw.polygon([(l - w * 0.1, h * 0.28), ((l + r) / 2, h * 0.08), (r + w * 0.1, h * 0.28)], outline=INK, width=4)
        draw.rectangle([w * 0.44, h * 0.15, w * 0.56, h * 0.25], outline=INK, width=5)
        for x in (0.3, 0.5, 0.7):
            draw.rectangle([w * (x - 0.06), h * 0.32, w * (x + 0.06), h * 0.42], outline=INK, width=5)
            draw.line([(w * (x - 0.06), h * 0.32), (w * (x + 0.06), h * 0.42)], fill=RED, width=5)
            draw.line([(w * (x + 0.06), h * 0.32), (w * (x - 0.06), h * 0.42)], fill=RED, width=5)
        draw.rectangle([w * 0.58, h * 0.52, w * 0.72, h * 0.74], outline=INK, width=5)
        draw.line([(w * 0.58, h * 0.52), (w * 0.72, h * 0.74)], fill=RED, width=5)
        draw.line([(w * 0.72, h * 0.52), (w * 0.58, h * 0.74)], fill=RED, width=5)
        draw.rectangle([w * 0.26, h * 0.54, w * 0.5, h * 0.66], outline=INK, width=5)
        for y in (h * 0.74, h * 0.76):
            draw.line([(w * 0.1, y), (w * 0.9, y)], fill=INK, width=5)
        draw.line([(w * 0.5, h * 0.76), (w * 0.5, h * 0.84)], fill=RED, width=5)
        _circle(draw, w * 0.5, h * 0.88, h * 0.05, RED, 4)
        _rune(draw, 7, w * 0.5 - h * 0.025, h * 0.88 - h * 0.03, h * 0.05, h * 0.06, RED, 4)
        _scribble(draw, (w * 0.12, h * 0.94, w * 0.88, h * 0.99), rng, lines=1, hand=h * 0.01)
    return _sheet(size, 'ws_sheet_street', STREET_ASPECT, sheet, (0.82, 0.74, 0.55))


def ws_label_name(size: int) -> Picture:
    """A jar label in a looping hand: a name and a date, with a rune under them."""
    rng = seeded('ws_label_name')
    height = size
    width = round(size * LABEL_ASPECT)
    image, draw = _pen(_paper(width, height, rng, (0.84, 0.78, 0.62)))
    w, h = width * 2, height * 2
    draw.rectangle([w * 0.04, h * 0.06, w * 0.96, h * 0.94], outline=INK, width=5)
    try:
        font = ImageFont.load_default(size=int(h * 0.17))
        draw.text((w * 0.5, h * 0.34), 'A. THATCHER', font=font, fill=INK, anchor='mm')
        small = ImageFont.load_default(size=int(h * 0.1))
        draw.text((w * 0.5, h * 0.62), 'Mill Lane, 3rd of Frost', font=small, fill=(90, 30, 24), anchor='mm')
    except (OSError, TypeError):
        _scribble(draw, (w * 0.1, h * 0.2, w * 0.9, h * 0.7), rng, lines=3, hand=h * 0.04)
    _rune(draw, 4, w * 0.5 - h * 0.07, h * 0.72, h * 0.14, h * 0.18, RED, 4)
    return _finish(image.resize((width, height), Image.Resampling.LANCZOS), size, rng=rng)


def ws_mirror_grime(size: int) -> Picture:
    """A mirror's silvered face fogged with grime: bright where it has been wiped in a hand's sweep, brown with smoke and speckled at the edges."""
    rng = seeded('ws_mirror_grime')
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    fog = np.clip(0.55 + 0.35 * fbm(size, rng, 2, 10, 1.0), 0, 1)
    wipe = smoothstep(0.35, 0.0, np.hypot((x - 0.45) / 0.3, (y - 0.4) / 0.38) - 0.4)
    clear = np.clip(wipe * 0.9, 0, 1)
    edge = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    spots = smoothstep(0.1, 0.0, edge) * np.clip(0.5 + 0.5 * fbm(size, rng, 10, 60, 0.5), 0, 1)
    silver = np.array([0.62, 0.66, 0.68], dtype='f4')
    brown = np.array([0.22, 0.18, 0.13], dtype='f4')
    amount = np.clip(fog * (1.0 - clear) + 0.6 * spots, 0, 1)
    colour = silver * (1 - amount[..., None]) + brown * amount[..., None]
    colour *= (0.75 + 0.25 * smoothstep(0.0, 0.2, edge))[..., None]
    pits = fbm(size, rng, 20, 90, 0.4)
    return Picture(np.clip(colour, 0, 1), 0.4 * fog + 0.25 * pits * amount, strength=0.5, ao=1.0, roughness=0.12 + 0.7 * amount, metallic=1.0 - 0.7 * amount, wrap=False)


#: The page painters by name.
PAGES: dict[str, Callable[[int], Picture]] = {
    'ws_spread_runes': ws_spread_runes, 'ws_spread_anatomy': ws_spread_anatomy,
    'ws_spread_stars': ws_spread_stars, 'ws_spread_ledger': ws_spread_ledger, 'ws_sheet_script': ws_sheet_script,
    'ws_sheet_scrawl': ws_sheet_scrawl, 'ws_sheet_street': ws_sheet_street, 'ws_label_name': ws_label_name,
}


def ws_circle(size: int) -> Picture:
    """The summoning circle drawn once on a square, a disc inscribed in it of the radius 0.5.

    Scorched planks and the pale scuff of a scrubbing brush, three rings with runes between them, a five-pointed star in a circle, a smaller ring of
    candle marks at the points and a stain that is darker than charcoal and has no sheen. It glows faintly along the chalk and the dark lines.
    """
    rng = seeded('ws_circle')
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    cx = cy = 0.5
    radius = np.hypot(x - cx, y - cy) / 0.5
    board = np.floor(y * 11.0)
    grain = streaks(size, rng, 3.0, size / 4.0, axis='x')
    tone = rng.uniform(0.8, 1.1, 12)[board.astype(int) % 12]
    floor = np.array([0.15, 0.10, 0.065], dtype='f4')[None, None] * (tone * (1.0 + 0.2 * grain))[..., None]
    seams = np.abs(((y * 11.0) % 1.0) - 0.0)
    seams = np.minimum(seams, 1 - seams)
    floor *= (1.0 - 0.7 * smoothstep(0.02, 0.0, seams))[..., None]
    scorch = smoothstep(0.2, 0.9, radius) * (0.5 + 0.5 * fbm(size, rng, 3, 25, 1.0))
    floor *= (1.0 - 0.6 * scorch)[..., None]
    scrub = np.clip(fbm(size, rng, 3, 30, 1.0) * 0.5, 0, 1) * smoothstep(0.9, 0.1, radius)
    floor += scrub[..., None] * 0.04
    image = Image.new('L', (size, size), 0)
    chalk = ImageDraw.Draw(image)
    dark = Image.new('L', (size, size), 0)
    char = ImageDraw.Draw(dark)
    s = size
    px = lambda v: v * s  # noqa: E731 - a unit-to-pixel scale used on the next lines
    width = max(2, round(s * 0.007))
    for r_unit, w_ in ((0.46, 2.0), (0.40, 1.0), (0.31, 1.4), (0.14, 1.0)):
        chalk.ellipse([px(cx - r_unit), px(cy - r_unit), px(cx + r_unit), px(cy + r_unit)], outline=255, width=round(width * w_))
    star = [(cx + 0.31 * math.cos(-math.pi / 2 + 2 * math.pi * k * 2 / 5), cy + 0.31 * math.sin(-math.pi / 2 + 2 * math.pi * k * 2 / 5)) for k in range(6)]
    chalk.line([(px(a), px(b)) for a, b in star], fill=255, width=round(width * 1.5), joint='curve')
    for k in range(24):
        a = 2 * math.pi * k / 24
        rr = 0.355
        gx, gy = cx + rr * math.cos(a), cy + rr * math.sin(a)
        size_ = 0.03
        for stroke in rune_strokes(k * 5):
            pts = [(px(gx + (sx - 0.5) * size_), px(gy + (sy - 0.5) * size_)) for sx, sy in stroke]
            # turn each rune so that it stands radially
            c, sn = math.cos(a + math.pi / 2), math.sin(a + math.pi / 2)
            pts = [(px(gx) + (u - px(gx)) * c - (v - px(gy)) * sn, px(gy) + (u - px(gx)) * sn + (v - px(gy)) * c) for u, v in pts]
            char.line(pts, fill=255, width=max(2, round(width * 0.9)))
    for k in range(5):
        a = -math.pi / 2 + 2 * math.pi * k / 5
        gx, gy = cx + 0.31 * math.cos(a), cy + 0.31 * math.sin(a)
        char.ellipse([px(gx - 0.035), px(gy - 0.035), px(gx + 0.035), px(gy + 0.035)], outline=255, width=width)
    chalk_mask = np.asarray(image.resize((size, size)), dtype='f4') / 255.0
    char_mask = np.asarray(dark, dtype='f4') / 255.0
    chalk_mask = np.clip(blur(chalk_mask, 0.8, False) * (0.7 + 0.3 * fbm(size, rng, 20, 80, 0.4)) * 1.6, 0, 1) * (0.55 + 0.45 * (rng.random((size, size)) > 0.15))
    stain = smoothstep(0.55, 0.45, np.hypot(x - 0.58, y - 0.62) / 0.12 - 0.4 * fbm(size, rng, 3, 14, 1.0)) * 0.85
    drag = np.clip(streaks(size, rng, size / 8.0, size / 2.0, axis='x') * 0.6, 0, 1) * smoothstep(1.0, 0.8, radius) * smoothstep(0.5, 0.9, radius)
    colour = floor * (1 - 0.45 * drag[..., None])
    colour = colour * (1 - char_mask[..., None] * 0.9) + np.array([0.02, 0.012, 0.012], dtype='f4') * char_mask[..., None]
    colour = colour * (1 - chalk_mask[..., None]) + np.array([0.78, 0.76, 0.7], dtype='f4') * chalk_mask[..., None]
    colour = colour * (1 - stain[..., None]) + np.array([0.012, 0.01, 0.016], dtype='f4') * stain[..., None]
    rim = smoothstep(0.93, 1.0, radius)
    colour *= (1.0 - 0.7 * rim)[..., None]
    glow_mask = np.clip(chalk_mask * 0.7 + char_mask * 0.9, 0, 1)
    emissive = glow_mask[..., None] * np.array([0.42, 0.18, 0.7], dtype='f4') + stain[..., None] * np.array([0.0, 0.12, 0.08], dtype='f4')
    height = 0.2 * grain - 1.0 * smoothstep(0.02, 0.0, seams) - 0.3 * char_mask + 0.2 * chalk_mask - 0.4 * stain
    roughness = 0.75 - 0.2 * stain
    return Picture(np.clip(colour, 0, 1), height, strength=0.5, ao=np.clip(1.0 - 0.5 * smoothstep(0.02, 0.0, seams), 0, 1), roughness=roughness,
                   emissive=np.clip(emissive, 0, 1), wrap=False)
