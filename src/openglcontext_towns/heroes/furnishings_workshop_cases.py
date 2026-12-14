"""The workshop's bookcases: tall oak bays with carved cornices and shelves, and low cases for under the windows.

A bay is drawn once per width and variant and every bay of that kind is a node sharing the meshes. The origin is the middle of the footprint on the floor and the
front faces +z; a case against a wall is turned so its back meets the wall. The shelves are bare: :func:`shelf_boards` gives where each stands, and the runs of books,
stacks and curios of :mod:`~openglcontext_towns.heroes.furnishings_workshop_books` are placed on them.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import band, box, massing, obox
from openglcontext_towns.heroes.furnishings_workshop_shapes import workshop

__all__ = ['TALL_WIDTHS', 'LOW_WIDTH', 'VARIANTS', 'case_name', 'DEPTH', 'TALL', 'LOW', 'BOARD', 'OPENINGS', 'LOW_OPENINGS', 'shelf_boards']

DEPTH = 0.4
TALL = 2.3
LOW = 0.85
#: The thickness of a shelf board and the height of the top of the highest opening in a tall bay and in a low one: the first board stands where the openings, boards and this height leave it.
BOARD = 0.025
TALL_OPENING_TOP = 2.1
LOW_OPENING_TOP = 0.81
#: The clear height of each opening of each variant of a tall bay, and of the low bay, bottom to top, in metres. Each is one of the clear heights the runs of books are built for.
OPENINGS = {'a': (0.37, 0.43, 0.31, 0.37, 0.31), 'b': (0.43, 0.31, 0.37, 0.43, 0.31), 'c': (0.31, 0.37, 0.31, 0.43, 0.37)}
LOW_OPENINGS = (0.31, 0.31)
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
    sag = rng.uniform(0.002, 0.005)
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


def shelf_boards(variant: str, low: bool = False) -> list[tuple[float, float, float]]:
    """The shelves of a bay as ``(board y, surface y, clear height)``, bottom to top: the underside of each board, the top of it where books stand, and the room above it to the next board."""
    clears = LOW_OPENINGS if low else OPENINGS[variant]
    base = (LOW_OPENING_TOP - BOARD * len(clears) - sum(clears)) if low else (TALL_OPENING_TOP - BOARD * len(clears) - sum(clears))
    out = []
    y = base
    for clear in clears:
        out.append((y, y + BOARD, clear))
        y += BOARD + clear
    return out


def _bay(f: Frame, width: float, height: float, variant: str, seed: int, *, low: bool) -> None:
    """One bay: the sides, back, plinth, cornice and the shelves at the heights of :func:`shelf_boards`; the books are placed on them as runs."""
    rng = np.random.default_rng(seed)
    _carcass(f, width, height, [board for board, _, _ in shelf_boards(variant, low)], rng, low=low)


def _register() -> None:
    for width_cm in TALL_WIDTHS:
        for variant in VARIANTS[width_cm]:
            width = width_cm / 100.0

            def build(f: Frame, width: float = width, variant: str = variant, seed: int = width_cm * 31 + ord(variant)) -> None:
                _bay(f, width, TALL, variant, seed, low=False)

            workshop(case_name(width_cm, variant), (width + 0.024, TALL, DEPTH + 0.04),
                     'an oak bookcase %.2f m wide with a carved cornice, a plinth and five shelves, to be stocked with runs of books' % width,
                     kind='bookcase', budget=3600, tags=('bookcase', 'tall'))(build)
    for variant in ('a', 'b'):
        width = LOW_WIDTH / 100.0

        def build_low(f: Frame, width: float = width, variant: str = variant) -> None:
            _bay(f, width, LOW, variant, 9000 + ord(variant), low=True)

        workshop(case_name(LOW_WIDTH, variant, True), (width + 0.024, LOW, DEPTH + 0.04),
                 'a low oak bookcase %.2f m wide with two shelves, to stand under a window' % width, kind='bookcase', budget=2800,
                 tags=('bookcase', 'low'))(build_low)


_register()
