"""The workshop's bookcases: tall oak bays with carved cornices, sagging shelves and books of many bindings, and low cases for under the windows.

A bay is drawn once per width and variant and every bay of that kind is a node sharing the meshes. The origin is the middle of the footprint on the floor and the
front faces +z; a case against a wall is turned so its back meets the wall.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import band, box, massing, obox
from opengl_towns.heroes.furnishings_vessels import bottle, jar
from opengl_towns.heroes.furnishings_workshop_curios import BINDINGS, skull, standing_book, web, witch_candle
from opengl_towns.heroes.furnishings_workshop_shapes import ellipsoid, workshop

__all__ = ['TALL_WIDTHS', 'LOW_WIDTH', 'VARIANTS', 'case_name', 'DEPTH', 'TALL', 'LOW']

DEPTH = 0.4
TALL = 2.3
LOW = 0.85
#: The widths of the tall bays, in centimetres, one for each width the plan's walls take, and the one low width.
TALL_WIDTHS = (47, 77, 89, 104, 122)
LOW_WIDTH = 97
#: The variants of each tall width: as many as the plan's walls have bays of it, to three.
VARIANTS = {47: 'a', 77: 'ab', 89: 'abc', 104: 'abc', 122: 'ab'}
WOOD = 'ws_oak_stained'
TRIM = 'oak_mid'


def case_name(width_cm: int, variant: str, low: bool = False) -> str:
    """The furnishing name of a bay ``width_cm`` wide of the given variant."""
    return 'ws_%s_%d%s' % ('lowcase' if low else 'bookcase', width_cm, variant)


def _shelf(f: Frame, x0: float, x1: float, y: float, rng: np.random.Generator) -> None:
    """A shelf board between ``x0`` and ``x1`` at ``y`` that sags toward the middle: six boxes at falling heights at detail 0, one flat board above."""
    if f.detail > 0:
        box(f, WOOD, (x0, y, -0.18), (x1, y + 0.025, 0.2), grain=0)
        return
    sag = rng.uniform(0.004, 0.011)
    parts = 6
    for k in range(parts):
        a, b = x0 + (x1 - x0) * k / parts, x0 + (x1 - x0) * (k + 1) / parts
        t0, t1 = (2 * k / parts - 1.0), (2 * (k + 1) / parts - 1.0)
        d0, d1 = sag * (1 - t0 * t0), sag * (1 - t1 * t1)
        angle = math.atan2(d0 - d1, b - a)
        c = np.array([(a + b) / 2, y + 0.0125 - (d0 + d1) / 2, 0.01])
        axes = np.array([[math.cos(angle), math.sin(angle), 0.0], [-math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        obox(f, WOOD, c, axes, ((b - a) / 2 + 0.002, 0.0125, 0.19), grain=0)


def _carcass(f: Frame, width: float, height: float, shelves: list[float], rng: np.random.Generator, *, low: bool = False) -> tuple[float, float]:
    """The sides, back, plinth, shelves and cornice of a case; returns the ``x`` range between the sides."""
    hw = width / 2
    side = 0.028
    inner = (-hw + side, hw - side)
    if f.detail >= 2:
        massing(f, (WOOD, (-hw, 0.0, -DEPTH / 2), (hw, height, DEPTH / 2)))
        return inner
    for sign in (-1, 1):
        box(f, WOOD, (min(sign * hw, sign * (hw - side)), 0.0, -DEPTH / 2), (max(sign * hw, sign * (hw - side)), height, DEPTH / 2 - 0.01), bevel=0.006, grain=1)
    box(f, WOOD, (-hw + side, 0.0, -DEPTH / 2), (hw - side, height, -DEPTH / 2 + 0.014), grain=1)
    box(f, TRIM, (-hw - 0.008, 0.0, -DEPTH / 2 + 0.02), (hw + 0.008, 0.11, DEPTH / 2 + 0.01), bevel=0.006, grain=0)
    for y in shelves:
        _shelf(f, -hw + side - 0.002, hw - side + 0.002, y, rng)
    if low:
        box(f, TRIM, (-hw - 0.012, height - 0.04, -DEPTH / 2), (hw + 0.012, height, DEPTH / 2 + 0.03), bevel=0.01, grain=0)
        return inner
    box(f, TRIM, (-hw - 0.008, height - 0.2, -DEPTH / 2 + 0.01), (hw + 0.008, height - 0.06, DEPTH / 2 - 0.005), bevel=0.008, grain=0)
    band(f, -hw + 0.04, hw - 0.04, height - 0.185, height - 0.075, DEPTH / 2 - 0.004)
    box(f, TRIM, (-hw - 0.012, height - 0.06, -DEPTH / 2), (hw + 0.012, height, DEPTH / 2 + 0.03), bevel=0.01, grain=0)
    if f.detail == 0:
        for k in range(int(width / 0.06)):
            x = -hw + 0.04 + k * 0.06
            if x + 0.03 < hw:
                box(f, TRIM, (x, height - 0.075, DEPTH / 2 + 0.002), (x + 0.03, height - 0.058, DEPTH / 2 + 0.014), bevel=0.002)
    return inner


def _books(f: Frame, rng: np.random.Generator, x0: float, x1: float, y: float, room: float, fill: float, *, z: float = 0.165) -> float:
    """A run of books from ``x0`` toward ``x1`` standing on ``y``, ``room`` metres high at the most; returns where the run ends."""
    x = x0 + rng.uniform(0.0, 0.03)
    limit = x0 + (x1 - x0) * fill
    while x < limit - 0.03:
        thick = float(rng.uniform(0.022, 0.058))
        height = float(rng.uniform(0.19, max(0.2, min(room - 0.03, 0.36))))
        if x + thick > limit:
            break
        material = BINDINGS[int(rng.integers(0, len(BINDINGS)))]
        depth = float(rng.uniform(0.16, 0.24))
        if rng.random() < 0.07 and x + thick * 2 < limit:
            lean = float(rng.uniform(0.12, 0.3))
            standing_book(f, material, x + thick / 2 + height * math.sin(lean) / 2, y, z, thick, height, depth, lean=-lean)
            x += thick + height * math.sin(lean) * 0.9
            continue
        standing_book(f, material, x + thick / 2, y, z, thick, height, depth, gilt=bool(rng.random() < 0.6))
        x += thick + 0.001
    return x


def _clock(f: Frame, x: float, y: float) -> None:
    """A small brass bracket clock stopped at a quarter past: a case, a face and two hands."""
    box(f, 'ws_brass_dark', (x - 0.07, y, -0.06), (x + 0.07, y + 0.2, 0.08), bevel=0.006, grain=1)
    if f.detail > 0:
        return
    f.quad('clock_face', (x - 0.055, y + 0.07, 0.0805), (x + 0.055, y + 0.07, 0.0805), (x + 0.055, y + 0.18, 0.0805), (x - 0.055, y + 0.18, 0.0805))
    box(f, 'iron', (x - 0.003, y + 0.125, 0.081), (x + 0.003, y + 0.165, 0.0825))
    box(f, 'iron', (x - 0.003, y + 0.122, 0.081), (x + 0.03, y + 0.128, 0.0825))


def _opening(f: Frame, rng: np.random.Generator, x0: float, x1: float, y: float, room: float, kind: str) -> None:
    """The contents of one opening between two shelves: ``kind`` is ``'books'`` (full), ``'mixed'`` (books then a curio or two), ``'curios'`` or ``'papers'``."""
    if kind == 'books':
        _books(f, rng, x0 + 0.02, x1 - 0.02, y, room, 0.97)
        return
    if kind == 'papers':
        for k in range(3):
            box(f, 'ws_book_pages', (x0 + 0.05 + k * 0.02, y, -0.12), (x1 - 0.06 - k * 0.04, y + 0.004 + 0.006 * k, 0.12))
        _books(f, rng, x0 + 0.02, x0 + 0.25, y + 0.03, room - 0.04, 0.9)
        return
    cut = x0 + (x1 - x0) * float(rng.uniform(0.35, 0.6))
    end = _books(f, rng, x0 + 0.02, cut, y, room, 0.95) if kind == 'mixed' else x0
    px = max(end + 0.07, x0 + 0.08)
    for choice in rng.permutation(['skull', 'jar', 'bottles', 'candle', 'clock']):
        if px > x1 - 0.1:
            break
        if choice == 'skull':
            skull(f, px, y, 0.05, float(rng.uniform(-0.5, 0.5)), 0.9)
            px += 0.14
        elif choice == 'jar':
            jar(f, px, y, 0.05, 'ws_glass_green', radius=0.055, height=min(0.17, room - 0.03))
            if f.detail == 0:
                ellipsoid(f, 'ws_liquid_green', (px, y + 0.06, 0.05), (0.032, 0.03, 0.032), count=8, rows=5)
            px += 0.13
        elif choice == 'bottles':
            bottle(f, px, y, 0.04, 'ws_glass_smoke', length=0.22, radius=0.035)
            bottle(f, px + 0.09, y, 0.0, 'ws_glass_green', length=0.18, radius=0.032)
            px += 0.18
        elif choice == 'candle':
            witch_candle(f, px, y, 0.05, colour='green', height=0.1)
            px += 0.08
        else:
            _clock(f, px, y)
            px += 0.2
    if f.detail == 0 and rng.random() < 0.7:
        web(f, (x1 - 0.01, y + room - 0.02, -0.15), (-0.2, 0.0, 0.0), (0.0, -0.18, 0.25))


_CONTENTS = {'a': ('books', 'mixed', 'books', 'curios', 'books'), 'b': ('mixed', 'books', 'papers', 'books', 'mixed'),
             'c': ('books', 'books', 'curios', 'mixed', 'books')}


def _bay(f: Frame, width: float, height: float, variant: str, seed: int, *, low: bool) -> None:
    """One bay: boards at equal steps from the plinth to the cornice, each opening filled as the variant says."""
    rng = np.random.default_rng(seed)
    base = 0.14
    top = height - (0.04 if low else 0.2)
    openings = 2 if low else 5
    step = (top - base) / openings
    boards = [base + step * k for k in range(openings)]
    x0, x1 = _carcass(f, width, height, boards, rng, low=low)
    if f.detail >= 2:
        return
    kinds = ('books', 'mixed') if low else _CONTENTS[variant]
    for y, kind in zip(boards, kinds, strict=True):
        _opening(f, rng, x0, x1, y + 0.025, step - 0.05, kind)


def _register() -> None:
    for width_cm in TALL_WIDTHS:
        for variant in VARIANTS[width_cm]:
            width = width_cm / 100.0

            def build(f: Frame, width: float = width, variant: str = variant, seed: int = width_cm * 31 + ord(variant)) -> None:
                _bay(f, width, TALL, variant, seed, low=False)

            workshop(case_name(width_cm, variant), (width + 0.024, TALL, DEPTH + 0.04),
                     'an oak bookcase %.2f m wide with a carved cornice, a plinth and five sagging shelves of books, skulls, jars and clocks' % width,
                     kind='bookcase', budget=9000, tags=('bookcase', 'tall'))(build)
    for variant in ('a', 'b'):
        width = LOW_WIDTH / 100.0

        def build_low(f: Frame, width: float = width, variant: str = variant) -> None:
            _bay(f, width, LOW, variant, 9000 + ord(variant), low=True)

        workshop(case_name(LOW_WIDTH, variant, True), (width + 0.024, LOW, DEPTH + 0.04),
                 'a low oak bookcase %.2f m wide with two shelves, to stand under a window' % width, kind='bookcase', budget=4500,
                 tags=('bookcase', 'low'))(build_low)


_register()
