"""The pictures that dress the workshop's books: an atlas of sixteen spines, an atlas of sixteen covers, the striped edge of a block of pages, a plain of old parchment, a slate and a board of pinned notes.

The two atlases are shared by every book: a book's mesh maps its spine and covers into the cell of its binding (:func:`spine_cell`, :func:`cover_cell`), so one texture set of each dresses the family.
Spines carry raised bands, gilt panels and titles in runes with the gilt flaked where hands have taken the book down; covers carry blind tooling, sigils, an eye, scales, plates of iron and cloth.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, mix, rune_strokes, seeded, smoothstep
from openglcontext_towns.heroes.artwork_workshop_pages import _paper, _pen, _scribble

__all__ = ['SPINE_COLUMNS', 'SPINE_ROWS', 'COVER_GRID', 'SPINES', 'COVERS', 'spine_cell', 'cover_cell', 'ws_book_spines', 'ws_book_covers', 'ws_page_edge', 'ws_parchment', 'ws_chalk',
           'ws_board_notes', 'CHALK_ASPECT', 'BOARD_ASPECT']

Array = np.ndarray

#: The spine atlas is ``SPINE_COLUMNS`` by ``SPINE_ROWS`` cells, each a book's spine; the cover atlas is ``COVER_GRID`` cells square.
SPINE_COLUMNS, SPINE_ROWS = 8, 2
COVER_GRID = 4
#: How many bindings each atlas holds.
SPINES = SPINE_COLUMNS * SPINE_ROWS
COVERS = COVER_GRID * COVER_GRID
CHALK_ASPECT = 1.5
BOARD_ASPECT = 1.4
GILT = np.array([0.86, 0.64, 0.2], dtype='f4')
SILVER = np.array([0.62, 0.64, 0.68], dtype='f4')
INKBLACK = np.array([0.05, 0.045, 0.05], dtype='f4')


def spine_cell(index: int, width: float = 1.0, edge: float = 0.0) -> tuple[float, float, float, float]:
    """The ``(u0, v0, u1, v1)`` of spine ``index`` in the atlas, with ``v0`` the head: ``width`` is the share of the cell's width used, cropped about its middle, and ``edge`` insets all four sides."""
    col, row = index % SPINE_COLUMNS, (index // SPINE_COLUMNS) % SPINE_ROWS
    cw, ch = 1.0 / SPINE_COLUMNS, 1.0 / SPINE_ROWS
    inset = cw * (1.0 - width) / 2.0 + edge * cw
    return (col * cw + inset, row * ch + edge * ch, (col + 1) * cw - inset, (row + 1) * ch - edge * ch)


def cover_cell(index: int, edge: float = 0.01) -> tuple[float, float, float, float]:
    """The ``(u0, v0, u1, v1)`` of cover ``index`` in the atlas, inset by ``edge`` of a cell on every side."""
    col, row = index % COVER_GRID, (index // COVER_GRID) % COVER_GRID
    c = 1.0 / COVER_GRID
    return (col * c + edge * c, row * c + edge * c, (col + 1) * c - edge * c, (row + 1) * c - edge * c)


def _stamp(draw: ImageDraw.ImageDraw, index: int, x: float, y: float, w: float, h: float, width: int) -> None:
    """Rune-like mark ``index`` in white in the box ``w`` by ``h`` at ``(x, y)``."""
    for stroke in rune_strokes(index):
        draw.line([(x + px * w, y + py * h) for px, py in stroke], fill=255, width=width)


def _mask(shape: tuple[int, int], paint: Callable[[ImageDraw.ImageDraw, int, int], object]) -> Array:
    """A 0 to 1 field of ``shape`` (height, width) painted by ``paint(draw, width, height)`` in white on black at twice the size."""
    h, w = shape
    image = Image.new('L', (w * 2, h * 2), 0)
    paint(ImageDraw.Draw(image), w * 2, h * 2)
    return np.asarray(image.resize((w, h), Image.Resampling.LANCZOS), dtype='f4') / 255.0


def _leather(shape: tuple[int, int], rng: np.random.Generator, tone: tuple[float, float, float], *, grain: float = 1.0, crack: float = 0.5, worn: float = 0.4) -> tuple[Array, Array]:
    """Leather colour and height over ``shape``: pebbled grain, a mottled dye, cracks along the folds and pale rubbing at the edges."""
    h, w = shape
    base = np.array(tone, dtype='f4')
    mottle = fbm(shape, rng, 2, 9, 1.0)
    pebble = fbm(shape, rng, h / 6.0, h / 2.0, 0.4)
    ridge = fbm(shape, rng, 3, 24, 0.8)
    cracks = (np.abs(ridge) < 0.022 * crack) * smoothstep(0.1, 0.9, 0.5 + 0.5 * fbm(shape, rng, 2, 6, 1.0))
    y, x = (np.mgrid[0:h, 0:w].astype('f4') + 0.5) / np.array([h, w], dtype='f4')[:, None, None]
    rub = smoothstep(0.1, 0.0, np.minimum(np.minimum(x, 1 - x) * 0.6, np.minimum(y, 1 - y))) * (0.6 + 0.4 * fbm(shape, rng, 6, 30, 0.8))
    colour = base * (0.78 + 0.1 * mottle[..., None] + 0.05 * pebble[..., None] * grain)
    colour = mix(colour, base * 1.7 + 0.08, np.clip(rub * worn * 1.6, 0, 0.8)[..., None])
    colour = colour * (1.0 - 0.5 * cracks[..., None])
    return np.clip(colour, 0, 1), 0.3 * pebble * grain + 0.1 * mottle - 0.5 * cracks - 0.15 * rub * worn


def _iron(shape: tuple[int, int], rng: np.random.Generator, tone: tuple[float, float, float]) -> Array:
    """Wrought iron colour over ``shape``: a dull grey in broad slow patches, hammer marks and brown rust where the damp has sat."""
    base = np.array(tone, dtype='f4')
    colour = base * (0.85 + 0.2 * fbm(shape, rng, 2, 8, 0.6)[..., None] + 0.06 * fbm(shape, rng, 20, 60, 0.3)[..., None])
    rust = smoothstep(0.55, 1.1, 0.5 + 0.5 * fbm(shape, rng, 3, 12, 0.7))[..., None]
    return np.clip(mix(colour, np.array([0.3, 0.17, 0.1], dtype='f4'), rust * 0.6), 0, 1)


def _gilt_into(colour: Array, height: Array, rough: Array, metal: Array, mask: Array, rng: np.random.Generator, flake: float = 0.35, tone: Array = GILT) -> None:
    """Lay gilt where ``mask`` is, flaked where noise says so, polished and metallic."""
    shape = mask.shape
    keep = smoothstep(flake - 0.1, flake + 0.1, 0.5 + 0.5 * fbm(shape, rng, 4, 40, 0.5) * 0.9 + 0.45) * mask
    shade = 0.8 + 0.25 * fbm(shape, rng, 8, 60, 0.6)
    colour[:] = mix(colour, np.clip(tone * shade[..., None], 0, 1), keep[..., None])
    rough[:] = mix(rough, 0.3, keep)
    metal[:] = mix(metal, 1.0, keep)
    height[:] = height + 0.3 * keep


def ws_book_spines(size: int) -> Picture:
    """Sixteen spines on a square atlas, 8 across and 2 down, each a cell one eighth as wide as the atlas and half as tall: calf, oxblood, green and black leather with bands and gilt, a labelled brown, plum tooled smooth, vellum, two cloths,
    scales, iron, pale skin, a stitched pamphlet, a grimoire with a gilt eye and a faded blue.
    """
    cell_w, cell_h = size // SPINE_COLUMNS, size // SPINE_ROWS
    k = size / 1024.0
    colour = np.zeros((cell_h * SPINE_ROWS, cell_w * SPINE_COLUMNS, 3), dtype='f4')
    height = np.zeros(colour.shape[:2], dtype='f4')
    rough = np.full(colour.shape[:2], 0.6, dtype='f4')
    metal = np.zeros(colour.shape[:2], dtype='f4')
    designs = (
        ('calf', (0.36, 0.2, 0.09), 5, 'panel_red'), ('oxblood', (0.19, 0.03, 0.035), 5, 'panel_black'), ('green', (0.035, 0.15, 0.06), 4, 'sigil'),
        ('blueblack', (0.03, 0.04, 0.12), 3, 'fade'), ('black', (0.03, 0.028, 0.03), 5, 'silver'), ('brown', (0.2, 0.12, 0.06), 4, 'label'),
        ('plum', (0.13, 0.04, 0.13), 0, 'tooled'), ('vellum', (0.56, 0.5, 0.36), 0, 'ink'), ('cloth', (0.24, 0.19, 0.12), 0, 'stamp'),
        ('redcloth', (0.4, 0.06, 0.05), 0, 'bandtitle'), ('scales', (0.05, 0.22, 0.12), 0, 'none'), ('iron', (0.2, 0.21, 0.23), 0, 'rivets'),
        ('skin', (0.55, 0.42, 0.34), 0, 'stitch'), ('pamphlet', (0.5, 0.46, 0.38), 0, 'holes'), ('grimoire', (0.025, 0.02, 0.03), 3, 'eye'), ('faded', (0.12, 0.18, 0.3), 3, 'peeled'),
    )
    for index, (name, tone, bands, kind) in enumerate(designs):
        rng = seeded('spine_' + name)
        shape = (cell_h, cell_w)
        c, hgt = _leather(shape, rng, tone, worn=0.6, crack=0.8 if name in ('brown', 'faded', 'calf') else 0.35)
        r = np.full(shape, 0.62, dtype='f4')
        m = np.zeros(shape, dtype='f4')
        if name in ('cloth', 'redcloth'):
            weave = (np.sin(np.arange(cell_w) * 1.9)[None, :] * np.sin(np.arange(cell_h) * 1.9)[:, None]) * 0.5
            c = np.clip(c * (0.9 + 0.1 * weave[..., None]), 0, 1)
            hgt = hgt * 0.2 + 0.3 * weave
            r[:] = 0.9
        elif name == 'scales':
            yy, xx = np.mgrid[0:cell_h, 0:cell_w].astype('f4')
            period = 22.0 * k
            row = (yy / period).astype(int)
            sx = (xx + (row % 2) * period / 2) % period - period / 2
            sy = yy % period - period / 2
            d = np.hypot(sx, sy * 0.9) / (period / 2)
            plate = np.clip(1.0 - d, 0, 1)
            c = np.clip(np.array(tone, dtype='f4') * (0.6 + 1.1 * plate[..., None]) * (0.85 + 0.15 * fbm(shape, rng, 3, 10)[..., None]), 0, 1)
            c[..., 1] *= 1.15
            hgt = plate
            r[:] = 0.35
        elif name == 'iron':
            c = _iron(shape, rng, tone)
            hgt = 0.15 * fbm(shape, rng, 4, 60, 0.5)
            r[:] = 0.5
            m[:] = 0.85
        elif name == 'pamphlet':
            c = np.clip(np.array(tone, dtype='f4') * (0.9 + 0.1 * fbm(shape, rng, 3, 60, 0.4)[..., None]), 0, 1)
            hgt = 0.1 * fbm(shape, rng, 3, 60, 0.4)
            r[:] = 0.92

        # raised bands: a rounded ridge across the spine at even steps, lit from above
        band_at = [(k + 1) / (bands + 1) for k in range(bands)] if bands else []
        yv = (np.arange(cell_h, dtype='f4') + 0.5) / cell_h
        for at in band_at:
            profile = np.exp(-(((yv - at) / 0.011) ** 2))
            hgt = hgt + 1.1 * profile[:, None]
            c = np.clip(c * (1.0 + 4.0 * np.gradient(profile)[:, None, None]), 0, 1)

        def paint(draw: ImageDraw.ImageDraw, w: int, h: int, *, bands_at: list[float] = band_at, kind: str = kind, rng: np.random.Generator = rng) -> None:
            pen = max(2, w // 64)
            for at in bands_at:
                for dy in (-0.017, 0.017):
                    draw.line([(w * 0.05, h * (at + dy)), (w * 0.95, h * (at + dy))], fill=255, width=pen)
            draw.line([(w * 0.05, h * 0.012), (w * 0.95, h * 0.012)], fill=255, width=pen)
            draw.line([(w * 0.05, h * 0.988), (w * 0.95, h * 0.988)], fill=255, width=pen)
            slots = [(0.0, bands_at[0])] if bands_at else [(0.0, 0.2)]
            if bands_at:
                slots = [(a, b) for a, b in zip([0.0, *bands_at], [*bands_at, 1.0])]
            title_slot = slots[1] if len(slots) > 2 else slots[0]
            if kind in ('panel_red', 'panel_black', 'bandtitle', 'stamp', 'silver', 'fade', 'label', 'ink', 'peeled'):
                cx = w / 2
                n = int(rng.integers(5, 8))
                top, bottom = h * (title_slot[0] + 0.03), h * (title_slot[1] - 0.03)
                step = (bottom - top) / n
                for k in range(n):
                    _stamp(draw, int(rng.integers(0, 24)), cx - w * 0.2, top + k * step, w * 0.4, step * 0.7, pen)
            if kind in ('sigil', 'eye', 'tooled'):
                a, b = (slots[2] if len(slots) > 3 else slots[0])
                cy, r = h * (a + b) / 2, min(w * 0.36, h * (b - a) * 0.4)
                draw.ellipse([w / 2 - r, cy - r, w / 2 + r, cy + r], outline=255, width=pen)
                if kind == 'eye':
                    draw.ellipse([w / 2 - r * 0.5, cy - r * 0.25, w / 2 + r * 0.5, cy + r * 0.25], outline=255, width=pen)
                    draw.ellipse([w / 2 - r * 0.2, cy - r * 0.2, w / 2 + r * 0.2, cy + r * 0.2], fill=255)
                else:
                    pts = [(w / 2 + r * 0.8 * math.cos(-math.pi / 2 + 4 * math.pi * j / 5), cy + r * 0.8 * math.sin(-math.pi / 2 + 4 * math.pi * j / 5)) for j in range(6)]
                    draw.line(pts, fill=255, width=pen)
                if kind == 'tooled':
                    for k in range(1, 12):
                        draw.ellipse([w / 2 - pen, h * k / 12 - pen, w / 2 + pen, h * k / 12 + pen], fill=255)
            if kind in ('sigil', 'panel_red', 'panel_black', 'silver') and len(slots) > 4:
                for a, b in (slots[0], slots[3], slots[4]):
                    cy = h * (a + b) / 2
                    draw.polygon([(w / 2, cy - h * 0.012), (w / 2 + w * 0.08, cy), (w / 2, cy + h * 0.012), (w / 2 - w * 0.08, cy)], fill=255)
            if kind == 'rivets':
                for k in range(16):
                    for x in (0.2, 0.8):
                        draw.ellipse([w * x - pen * 1.5, h * (k + 0.5) / 16 - pen * 1.5, w * x + pen * 1.5, h * (k + 0.5) / 16 + pen * 1.5], fill=255)

        mask = _mask(shape, paint)
        if kind == 'rivets':
            rivet = mask
            c = mix(c, np.array([0.5, 0.52, 0.55], dtype='f4'), rivet[..., None])
            m = np.maximum(m, rivet)
            hgt = hgt + 0.8 * rivet
        elif kind == 'stitch':
            def stitches(d: ImageDraw.ImageDraw, w: int, h: int) -> None:
                for j in range(24):
                    d.line([(w * 0.5, h * (j / 24.0)), (w * 0.5, h * ((j + 0.6) / 24.0))], fill=255, width=max(2, w // 40))

            seam = _mask(shape, stitches)
            c = mix(c, np.array([0.3, 0.24, 0.18], dtype='f4'), seam[..., None])
            hgt = hgt - 0.5 * seam
        elif kind == 'holes':
            def holes(d: ImageDraw.ImageDraw, w: int, h: int) -> None:
                for j in range(4):
                    d.ellipse([w * 0.5 - w / 20, h * (j + 0.5) / 4 - w / 20, w * 0.5 + w / 20, h * (j + 0.5) / 4 + w / 20], fill=255)

            thread = _mask(shape, holes)
            c = mix(c, np.array([0.12, 0.1, 0.08], dtype='f4'), thread[..., None])
            def tying(d: ImageDraw.ImageDraw, w: int, h: int) -> None:
                d.line([(w * 0.5, h * 0.12), (w * 0.5, h * 0.88)], fill=255, width=max(3, w // 24))

            tie = _mask(shape, tying)
            c = mix(c, np.array([0.72, 0.62, 0.45], dtype='f4'), tie[..., None] * 0.8)
        elif kind in ('panel_red', 'label', 'panel_black'):
            slots = [(a, b) for a, b in zip([0.0, *band_at], [*band_at, 1.0])]
            slot = slots[1] if len(slots) > 2 else slots[0]
            def panel(d: ImageDraw.ImageDraw, w: int, h: int, slot: tuple[float, float] = slot) -> None:
                d.rectangle([w * 0.1, h * (slot[0] + 0.015), w * 0.9, h * (slot[1] - 0.015)], fill=255)

            label = _mask(shape, panel)
            lab = np.array({'panel_red': (0.3, 0.04, 0.05), 'panel_black': (0.02, 0.02, 0.02), 'label': (0.7, 0.62, 0.44)}[kind], dtype='f4')
            c = mix(c, lab * (0.9 + 0.1 * fbm(shape, rng, 3, 20)[..., None]), label[..., None] * 0.95)
        ink_title = kind in ('label', 'ink')
        if ink_title:
            c = mix(c, INKBLACK * 1.4, mask[..., None] * 0.9)
            hgt = hgt + 0.1 * mask
        else:
            tone_gilt = SILVER if kind == 'silver' else (np.array([0.78, 0.7, 0.5], dtype='f4') if name == 'skin' else GILT)
            flake = {'faded': 0.75, 'fade': 0.7, 'peeled': 0.8, 'calf': 0.2}.get(kind if kind in ('fade', 'peeled') else name, 0.3)
            _gilt_into(c, hgt, r, m, mask, rng, flake, tone_gilt)
        if kind == 'peeled':
            gone = smoothstep(0.35, 0.4, fbm(shape, rng, 2, 8, 0.8)) * smoothstep(0.55, 0.9, np.linspace(0, 1, cell_h))[:, None]
            c = mix(c, np.array([0.5, 0.42, 0.3], dtype='f4') * (0.7 + 0.3 * fbm(shape, rng, 6, 40)[..., None]), gone[..., None] * 0.9)
            hgt = hgt - 0.3 * gone
        row, col = index // SPINE_COLUMNS, index % SPINE_COLUMNS
        sl = (slice(row * cell_h, (row + 1) * cell_h), slice(col * cell_w, (col + 1) * cell_w))
        colour[sl], height[sl], rough[sl], metal[sl] = c, hgt, r, m
    return Picture(np.clip(colour, 0, 1), height, strength=1.4, ao=0.95, roughness=rough, metallic=metal, wrap=False)


def ws_book_covers(size: int) -> Picture:
    """Sixteen covers on a square atlas, 4 across and 4 down: plain calf, gilt-framed oxblood, silver stars on black, a green eye, a great gilt eye, iron plates, scales, snake,
    blue cloth, red cloth, vellum, a stitched pamphlet, a notebook with a cord, a black grimoire with a tarnished star, pale skin and velvet with brass corners.
    """
    cell = size // COVER_GRID
    n = COVER_GRID
    colour = np.zeros((cell * n, cell * n, 3), dtype='f4')
    height = np.zeros(colour.shape[:2], dtype='f4')
    rough = np.full(colour.shape[:2], 0.6, dtype='f4')
    metal = np.zeros(colour.shape[:2], dtype='f4')
    designs = (
        ('calf', (0.34, 0.19, 0.09)), ('oxblood', (0.2, 0.03, 0.035)), ('black_stars', (0.03, 0.028, 0.032)), ('green_eye', (0.035, 0.14, 0.06)),
        ('great_eye', (0.045, 0.03, 0.06)), ('plates', (0.2, 0.21, 0.23)), ('scales', (0.05, 0.2, 0.12)), ('snake', (0.3, 0.26, 0.1)),
        ('blue_cloth', (0.05, 0.07, 0.2)), ('red_cloth', (0.38, 0.06, 0.05)), ('vellum', (0.62, 0.55, 0.4)), ('pamphlet', (0.5, 0.47, 0.4)),
        ('notebook', (0.3, 0.2, 0.11)), ('grimoire', (0.025, 0.022, 0.028)), ('skin', (0.56, 0.43, 0.35)), ('velvet', (0.2, 0.04, 0.2)),
    )
    for index, (name, tone) in enumerate(designs):
        rng = seeded('cover_' + name)
        shape = (cell, cell)
        c, hgt = _leather(shape, rng, tone, worn=0.9, crack=0.5)
        r = np.full(shape, 0.62, dtype='f4')
        m = np.zeros(shape, dtype='f4')
        if name in ('blue_cloth', 'red_cloth', 'velvet'):
            weave = np.sin(np.arange(cell) * 1.9)[None, :] * np.sin(np.arange(cell) * 1.9)[:, None] * 0.5
            c = np.clip(c * (0.9 + 0.1 * weave[..., None]), 0, 1)
            hgt = hgt * 0.2 + 0.3 * weave
            r[:] = 0.92
        elif name == 'scales':
            yy, xx = np.mgrid[0:cell, 0:cell].astype('f4')
            period = 20.0 * cell / 256.0
            row = (yy / period).astype(int)
            sx = (xx + (row % 2) * period / 2) % period - period / 2
            d = np.hypot(sx, (yy % period - period / 2) * 0.9) / (period / 2)
            plate = np.clip(1.0 - d, 0, 1)
            c = np.clip(np.array(tone, dtype='f4') * (0.55 + 1.2 * plate[..., None]) * (0.85 + 0.15 * fbm(shape, rng, 3, 10)[..., None]), 0, 1)
            c[..., 1] *= 1.15
            hgt, r[:] = plate, 0.35
        elif name == 'snake':
            yy, xx = np.mgrid[0:cell, 0:cell].astype('f4')
            u, v = (xx + yy) / (26.0 * cell / 256.0), (xx - yy) / (26.0 * cell / 256.0)
            dia = np.abs((u % 1.0) - 0.5) + np.abs((v % 1.0) - 0.5)
            c = np.clip(np.array(tone, dtype='f4') * (0.6 + 0.9 * (dia < 0.5)[..., None] * (1.0 - dia[..., None])) * (0.8 + 0.3 * fbm(shape, rng, 3, 12)[..., None]), 0, 1)
            hgt, r[:] = np.clip(1.0 - dia, 0, 1) * 0.8, 0.4
        elif name == 'plates':
            c = _iron(shape, rng, tone)
            hgt, r[:], m[:] = 0.2 * fbm(shape, rng, 4, 60, 0.5), 0.5, 0.85
        elif name in ('vellum', 'pamphlet', 'notebook', 'skin'):
            c = np.clip(np.array(tone, dtype='f4') * (0.88 + 0.12 * fbm(shape, rng, 3, 30, 0.6)[..., None]), 0, 1)
            r[:] = 0.88

        def paint(draw: ImageDraw.ImageDraw, w: int, h: int, *, name: str = name, rng: np.random.Generator = rng) -> None:
            pen = max(2, w // 80)
            if name in ('oxblood', 'green_eye', 'black_stars', 'great_eye', 'velvet', 'grimoire', 'calf', 'blue_cloth', 'red_cloth'):
                m1 = w * (0.07 if name != 'calf' else 0.1)
                draw.rectangle([m1, m1, w - m1, h - m1], outline=255, width=pen)
                draw.rectangle([m1 * 1.5, m1 * 1.5, w - m1 * 1.5, h - m1 * 1.5], outline=255, width=max(1, pen // 2))
            if name == 'oxblood':
                for ring_r in (0.26, 0.18):
                    draw.ellipse([w / 2 - w * ring_r, h / 2 - w * ring_r, w / 2 + w * ring_r, h / 2 + w * ring_r], outline=255, width=pen)
                for k in range(16):
                    a = 2 * math.pi * k / 16
                    _stamp(draw, k, w / 2 + w * 0.22 * math.cos(a) - w * 0.02, h / 2 + w * 0.22 * math.sin(a) - w * 0.02, w * 0.04, w * 0.04, max(1, pen // 2))
                draw.polygon([(w / 2, h / 2 - w * 0.12), (w / 2 + w * 0.1, h / 2 + w * 0.08), (w / 2 - w * 0.1, h / 2 + w * 0.08)], outline=255, width=pen)
            elif name in ('black_stars', 'grimoire'):
                pts = [(w / 2 + w * 0.3 * math.cos(-math.pi / 2 + 4 * math.pi * j / 5), h / 2 + w * 0.3 * math.sin(-math.pi / 2 + 4 * math.pi * j / 5)) for j in range(6)]
                draw.line(pts, fill=255, width=pen * 2 if name == 'grimoire' else pen)
                draw.ellipse([w / 2 - w * 0.3, h / 2 - w * 0.3, w / 2 + w * 0.3, h / 2 + w * 0.3], outline=255, width=pen)
                if name == 'black_stars':
                    for _ in range(40):
                        x, y = rng.uniform(w * 0.15, w * 0.85), rng.uniform(h * 0.15, h * 0.85)
                        draw.ellipse([x - pen, y - pen, x + pen, y + pen], fill=255)
            elif name == 'green_eye':
                draw.ellipse([w * 0.3, h * 0.42, w * 0.7, h * 0.58], outline=255, width=pen)
                draw.ellipse([w * 0.45, h * 0.44, w * 0.55, h * 0.56], fill=255)
                for k in range(9):
                    a = math.pi * (k + 0.5) / 9 + math.pi
                    draw.line([(w / 2 + w * 0.22 * math.cos(a), h / 2 + h * 0.1 * math.sin(a) - h * 0.05), (w / 2 + w * 0.32 * math.cos(a), h / 2 + h * 0.2 * math.sin(a) - h * 0.1)], fill=255, width=max(1, pen // 2))
            elif name == 'great_eye':
                draw.pieslice([w * 0.12, h * 0.25, w * 0.88, h * 0.95], 180, 360, outline=255, width=pen)
                draw.pieslice([w * 0.12, h * 0.05, w * 0.88, h * 0.75], 0, 180, outline=255, width=pen)
                draw.ellipse([w * 0.34, h * 0.34, w * 0.66, h * 0.66], outline=255, width=pen * 2)
                draw.ellipse([w * 0.44, h * 0.44, w * 0.56, h * 0.56], fill=255)
                for k in range(24):
                    a = 2 * math.pi * k / 24
                    draw.line([(w / 2 + w * 0.36 * math.cos(a), h / 2 + w * 0.36 * math.sin(a) * 0.7), (w / 2 + w * 0.43 * math.cos(a), h / 2 + w * 0.43 * math.sin(a) * 0.7)], fill=255, width=max(1, pen // 2))
            elif name == 'velvet':
                for cx, cy in ((0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
                    draw.polygon([(w * cx, h * cy - h * 0.07), (w * cx + w * 0.07, h * cy), (w * cx, h * cy + h * 0.07), (w * cx - w * 0.07, h * cy)], outline=255, width=pen)
            elif name in ('blue_cloth', 'red_cloth'):
                draw.rectangle([w * 0.22, h * 0.3, w * 0.78, h * 0.5], outline=255, width=pen)
                for k in range(8):
                    _stamp(draw, k + (3 if name == 'red_cloth' else 0), w * 0.27 + k * w * 0.063, h * 0.35, w * 0.045, h * 0.1, max(1, pen // 2))
            elif name == 'calf':
                for k in range(5):
                    draw.line([(w * 0.2, h * (0.3 + 0.1 * k)), (w * 0.8, h * (0.3 + 0.1 * k))], fill=255, width=max(1, pen // 2))

        mask = _mask(shape, paint)
        blind = name in ('calf', 'plates')
        if blind:
            c = c * (1.0 - 0.35 * mask[..., None])
            hgt = hgt - 0.8 * mask
        elif name in ('vellum', 'pamphlet', 'notebook', 'skin'):
            pass
        else:
            tone_gilt = SILVER * 0.85 if name in ('black_stars', 'grimoire') else GILT
            _gilt_into(c, hgt, r, m, mask, rng, 0.3 if name != 'grimoire' else 0.55, tone_gilt)
        if name == 'plates':
            def plate_paint(draw: ImageDraw.ImageDraw, w: int, h: int) -> None:
                for x in (0.34, 0.67):
                    draw.line([(w * x, 0), (w * x, h)], fill=255, width=w // 128)
                draw.line([(0, h * 0.5), (w, h * 0.5)], fill=255, width=w // 128)
                for x in (0.05, 0.3, 0.38, 0.63, 0.71, 0.95):
                    for y in (0.06, 0.44, 0.56, 0.94):
                        draw.ellipse([w * x - w / 70, h * y - w / 70, w * x + w / 70, h * y + w / 70], fill=255)
            seam = _mask(shape, plate_paint)
            c = mix(c, np.array([0.45, 0.46, 0.5], dtype='f4'), np.clip(seam - blur(seam, 2.0) * 0.0, 0, 1)[..., None] * 0.6)
            hgt = hgt - 0.6 * seam
        if name == 'notebook':
            def cording(d: ImageDraw.ImageDraw, w: int, h: int) -> None:
                d.line([(w * 0.04, h * 0.1), (w * 0.04, h * 0.9)], fill=255, width=w // 50)
                for y in (0.2, 0.8):
                    d.ellipse([w * 0.04 - w / 60, h * y - w / 60, w * 0.04 + w / 60, h * y + w / 60], fill=255)

            cord = _mask(shape, cording)
            c = mix(c, np.array([0.7, 0.6, 0.4], dtype='f4'), cord[..., None])
        if name == 'pamphlet':
            label = _mask(shape, lambda d, w, h: d.rectangle([w * 0.2, h * 0.2, w * 0.8, h * 0.45], fill=255))
            c = mix(c, np.array([0.72, 0.66, 0.5], dtype='f4'), label[..., None] * 0.9)
            img = Image.new('RGB', (cell * 2, cell * 2), (0, 0, 0))
            _scribble(ImageDraw.Draw(img), (cell * 0.45, cell * 0.5, cell * 1.55, cell * 0.85), rng, lines=3, ink=(255, 255, 255), hand=cell * 0.06)
            scrawl = np.asarray(img.resize((cell, cell), Image.Resampling.LANCZOS), dtype='f4')[..., 0] / 255.0
            c = mix(c, INKBLACK * 1.5, scrawl[..., None] * 0.8)
        if name == 'vellum':
            img = Image.new('RGB', (cell * 2, cell * 2), (0, 0, 0))
            _scribble(ImageDraw.Draw(img), (cell * 0.5, cell * 0.5, cell * 1.5, cell * 1.0), rng, lines=4, ink=(255, 255, 255), hand=cell * 0.05)
            scrawl = np.asarray(img.resize((cell, cell), Image.Resampling.LANCZOS), dtype='f4')[..., 0] / 255.0
            c = mix(c, np.array([0.3, 0.05, 0.04], dtype='f4'), scrawl[..., None] * 0.8)
        if name == 'velvet':
            for cx, cy in ((0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)):
                def diamond(d: ImageDraw.ImageDraw, w: int, h: int, cx: float = cx, cy: float = cy) -> None:
                    d.polygon([(w * cx, h * cy - h * 0.1), (w * cx + w * 0.1, h * cy), (w * cx, h * cy + h * 0.1), (w * cx - w * 0.1, h * cy)], fill=255)

                corner = _mask(shape, diamond)
                c = mix(c, np.array([0.7, 0.52, 0.2], dtype='f4'), corner[..., None])
                m = np.maximum(m, corner)
        row, col = index // COVER_GRID, index % COVER_GRID
        sl = (slice(row * cell, (row + 1) * cell), slice(col * cell, (col + 1) * cell))
        colour[sl], height[sl], rough[sl], metal[sl] = c, hgt, r, m
    return Picture(np.clip(colour, 0, 1), height, strength=1.3, ao=0.95, roughness=rough, metallic=metal, wrap=False)


def ws_page_edge(size: int) -> Picture:
    """The edge of a block of pages in 4 cm tiles, the leaves running down the picture: fine lines in two yellows, darker where the book has been thumbed and a stain along the foot."""
    rng = seeded('ws_page_edge')
    x = np.arange(size, dtype='f4')[None, :]
    leaf = 0.5 + 0.5 * np.sin(x * (2 * math.pi * 40 / size) + 0.8 * np.cumsum(rng.standard_normal(size))[None, :] * 0.05)
    jitter = rng.random(size).astype('f4')[None, :]
    stain = fbm(size, rng, 2, 6, 1.0)
    base = np.array([0.64, 0.56, 0.38], dtype='f4')
    colour = base * (0.86 + 0.1 * leaf[..., None] + 0.08 * jitter[..., None] + 0.05 * stain[..., None])
    thumb = smoothstep(0.5, 1.0, fbm(size, rng, 2, 5, 0.8))[..., None]
    colour = mix(colour, np.array([0.42, 0.33, 0.2], dtype='f4'), thumb * 0.5)
    height = np.broadcast_to(leaf * 0.8 + 0.3 * jitter + 0.1 * stain, (size, size))
    return Picture(np.clip(colour, 0, 1), height, strength=0.5, ao=0.9, roughness=0.9)


def ws_parchment(size: int) -> Picture:
    """Parchment in 30 cm tiles that repeat: yellowed, mottled, with lines of faint script and a few brown stains."""
    rng = seeded('ws_parchment')
    stain = fbm(size, rng, 2, 8, 1.0)
    fibre = fbm(size, rng, 20, size / 3, 0.3)
    colour = np.array([0.72, 0.62, 0.42], dtype='f4') * (0.9 + 0.1 * stain[..., None] + 0.03 * fibre[..., None])
    image = Image.new('RGB', (size * 2, size * 2), (0, 0, 0))
    _scribble(ImageDraw.Draw(image), (size * 0.1, size * 0.05, size * 1.9, size * 1.95), rng, lines=26, ink=(255, 255, 255), hand=size * 0.05)
    script = np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype='f4')[..., 0] / 255.0
    colour = mix(colour, np.array([0.16, 0.1, 0.06], dtype='f4'), script[..., None] * 0.7)
    return Picture(np.clip(colour, 0, 1), 0.3 * fibre + 0.3 * script, strength=0.4, ao=0.95, roughness=0.9)


_CHALK_LINES = ('x2 + y2 = r2', '3.14159', 'dE/dt = k (T - Tc)', 'F = m a', 'a:b = b:(a+b)', '2.718', 'sin 2x = 2 sin x cos x', 'H2O + 3Hg -> ?', 'phase 7: 0.31 / 0.62', 'n = 12 (not 13)', '1 + 1/2 + 1/4 ...',
                'sulphur 2 : quick 5', 'moon at 41 deg', 'V = 4/3 pi r3', 'why 3 and not 4?', 'dx dy dz', 'sum k = 1..n', 'the door faces N')


def ws_chalk(size: int) -> Picture:
    """A slate of chalk writing, 1.2 m by 0.8 m: lines of equations at slight angles, a triangle with its angles, an orbit with a tangent, boxed sigils, crossed-out sums and the smear of a rubbed patch."""
    rng = seeded('ws_chalk')
    h = size
    w = round(size * CHALK_ASPECT)
    scale = 2
    mask = Image.new('L', (w * scale, h * scale), 0)
    draw = ImageDraw.Draw(mask)
    try:
        fonts = [ImageFont.load_default(size=int(h * scale * s)) for s in (0.026, 0.032, 0.042)]
    except (OSError, TypeError):
        fonts = []
    if fonts:
        y = h * scale * 0.04
        while y < h * scale * 0.94:
            for column in (0.02, 0.35, 0.68):
                if rng.random() < 0.3:
                    continue
                x = w * scale * (column + rng.uniform(0.0, 0.03))
                text = _CHALK_LINES[int(rng.integers(0, len(_CHALK_LINES)))]
                font = fonts[int(rng.integers(0, len(fonts)))]
                angle = rng.uniform(-3, 3) * scale
                for ch in text:
                    draw.text((x, y + angle * (x / (w * scale)) + rng.uniform(-1.5, 1.5) * scale), ch, font=font, fill=int(rng.integers(190, 255)))
                    x += font.getlength(ch) * rng.uniform(0.95, 1.1)
                    if x > w * scale * (column + 0.31):
                        break
            if rng.random() < 0.25:
                draw.line([(w * scale * 0.04, y + h * scale * 0.045), (w * scale * rng.uniform(0.3, 0.95), y + h * scale * 0.045 + rng.uniform(-6, 6))], fill=200, width=2 * scale)
            y += h * scale * rng.uniform(0.05, 0.07)

    def line(points: list[tuple[float, float]], width: float = 2.0) -> None:
        pts = [(px * w * scale, py * h * scale) for px, py in points]
        wobbled = [(px + rng.uniform(-1.5, 1.5) * scale, py + rng.uniform(-1.5, 1.5) * scale) for px, py in pts]
        draw.line(wobbled, fill=int(rng.integers(200, 255)), width=int(width * scale), joint='curve')

    # a triangle with its angles marked and a circle with an inscribed square
    line([(0.62, 0.52), (0.86, 0.52), (0.7, 0.3), (0.62, 0.52)])
    for k in range(3):
        draw.arc([w * scale * (0.64 + 0.01 * k), h * scale * 0.5, w * scale * (0.7 + 0.01 * k), h * scale * 0.56], 280 + 20 * k, 360, fill=220, width=2 * scale)
    cx, cy, r = 0.78, 0.76, 0.1
    line([(cx + r * 0.75 * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 6.4, 40)])
    line([(cx - r * 0.5, cy - r * 0.7), (cx + r * 0.5, cy - r * 0.7), (cx + r * 0.5, cy + r * 0.7), (cx - r * 0.5, cy + r * 0.7), (cx - r * 0.5, cy - r * 0.7)])
    # an orbit with a tangent line and a sun
    line([(0.1 + 0.12 * math.cos(t), 0.76 + 0.1 * math.sin(t)) for t in np.linspace(0, 6.4, 40)])
    line([(0.0, 0.9), (0.4, 0.62)], 1.5)
    draw.ellipse([w * scale * 0.095, h * scale * 0.745, w * scale * 0.115, h * scale * 0.775], fill=255)
    for k in range(9):
        x0, y0 = w * scale * (0.42 + 0.055 * (k % 3)), h * scale * (0.64 + 0.1 * (k // 3))
        draw.rectangle([x0, y0, x0 + w * scale * 0.045, y0 + h * scale * 0.08], outline=210, width=2 * scale)
        for stroke in rune_strokes(int(rng.integers(0, 24))):
            draw.line([(x0 + px * w * scale * 0.035 + w * scale * 0.005, y0 + py * h * scale * 0.06 + h * scale * 0.01) for px, py in stroke], fill=235, width=2 * scale)
    for _ in range(3):
        x0, y0 = w * scale * rng.uniform(0.05, 0.8), h * scale * rng.uniform(0.05, 0.5)
        draw.line([(x0, y0), (x0 + w * scale * 0.2, y0 + h * scale * 0.06)], fill=230, width=3 * scale)
        draw.line([(x0, y0 + h * scale * 0.06), (x0 + w * scale * 0.2, y0)], fill=230, width=3 * scale)
    chalk = np.asarray(mask.resize((w, h), Image.Resampling.LANCZOS), dtype='f4') / 255.0
    grain = (rng.random((h, w)) > 0.28).astype('f4') * 0.45 + 0.55
    erased = smoothstep(0.7, 0.8, blur(fbm((h, w), rng, 2, 6, 1.0), 2.0, wrap=False))
    chalk = np.clip(chalk * grain * (1.0 - 0.8 * erased), 0, 1)
    smear = np.clip(blur(chalk, 14.0, wrap=False) * 1.8, 0, 1) * 0.12 + 0.05 * erased
    slate = np.array([0.15, 0.17, 0.17], dtype='f4') * (0.8 + 0.4 * fbm((h, w), rng, 2, 40, 0.6)[..., None])
    colour = mix(slate, np.array([0.97, 0.97, 0.92], dtype='f4'), np.clip(chalk * 1.0 + smear, 0, 1)[..., None])
    image = Image.fromarray((np.clip(colour, 0, 1) * 255).astype('u1')).resize((size, size), Image.Resampling.LANCZOS)
    flat = np.asarray(image, dtype='f4') / 255.0
    squeezed = np.asarray(Image.fromarray((chalk * 255).astype('u1')).resize((size, size), Image.Resampling.LANCZOS), dtype='f4') / 255.0
    return Picture(flat, 0.4 * squeezed, strength=0.3, ao=0.95, roughness=0.85, wrap=False)


def ws_board_notes(size: int) -> Picture:
    """A board of pinned notes: scraps and cards at angles, each with writing or a drawn mark, a red pin in each and red string looping from pin to pin across the board."""
    rng = seeded('ws_board_notes')
    h = size
    w = round(size * BOARD_ASPECT)
    image, draw = _pen(_paper(w, h, rng, (0.34, 0.25, 0.16)))
    w2, h2 = w * 2, h * 2
    pins = []
    for _ in range(34):
        cx, cy = w2 * rng.uniform(0.06, 0.94), h2 * rng.uniform(0.08, 0.92)
        nw, nh = w2 * rng.uniform(0.07, 0.15), h2 * rng.uniform(0.1, 0.2)
        a = rng.uniform(-0.25, 0.25)
        corners = [(cx + math.cos(a) * px - math.sin(a) * py, cy + math.sin(a) * px + math.cos(a) * py) for px, py in ((-nw / 2, -nh / 2), (nw / 2, -nh / 2), (nw / 2, nh / 2), (-nw / 2, nh / 2))]
        tone = [(196, 176, 130), (210, 194, 150), (178, 160, 120), (216, 210, 190)][int(rng.integers(0, 4))]
        draw.polygon([(x + 3, y + 5) for x, y in corners], fill=(30, 22, 14))
        draw.polygon(corners, fill=tone)
        _scribble(draw, (cx - nw * 0.4, cy - nh * 0.3, cx + nw * 0.4, cy + nh * 0.4), rng, lines=int(rng.integers(2, 5)), hand=h2 * 0.012)
        if rng.random() < 0.3:
            r = nh * 0.2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(142, 30, 24), width=4)
        pins.append((cx, cy - nh * 0.4))
    order = list(rng.permutation(len(pins)))
    for k in range(len(order) - 1):
        a, b = pins[order[k]], pins[order[k + 1]]
        if rng.random() < 0.6:
            sag = rng.uniform(0, 10)
            draw.line([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + sag), b], fill=(150, 20, 20), width=4)
    for x, y in pins:
        draw.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(150, 26, 22))
        draw.ellipse([x - 4, y - 5, x, y - 1], fill=(240, 120, 100))
    small = image.resize((w, h), Image.Resampling.LANCZOS)
    flat = np.asarray(small.resize((size, size), Image.Resampling.LANCZOS), dtype='f4') / 255.0
    return Picture(np.clip(flat, 0, 1), 0.3 * (flat.sum(axis=2) > 1.4) + 0.05 * fbm(size, rng, 3, 30, 1.0), strength=0.5, ao=0.95, roughness=0.9, wrap=False)
