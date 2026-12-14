"""What hangs in the workshop: velvet drapes for the windows, drawn and open, and magic lanterns with a glowing core hung from the beams on chains.

A drape is drawn at the pole: its origin is on the floor under the middle of the pole and its front toward +z, the room side, with the wall 0.46 m behind it at ``z = -0.46``. A
lantern's origin is the lowest point of its cage and its chain reaches 0.75 m above that.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import band_ring, bar, box, chain, massing
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    cloth_hang,
    ellipsoid,
    lathe,
    ring,
    rough,
    tube,
    workshop,
)

__all__ = ['DRAPE_POLE', 'DRAPE_WALL', 'DRAPE_HALF', 'LANTERN_COLOURS', 'LANTERN_CHAIN', 'LANTERN_CORE', 'drape_name', 'lantern_name']

#: The height of the pole above the floor, its distance from the wall it is bracketed to, and half the length of the pole.
DRAPE_POLE = 2.3
DRAPE_WALL = 0.46
DRAPE_HALF = 0.9
LANTERN_COLOURS = ('violet', 'teal', 'green', 'amber')
#: The height of a lantern's glowing core above the lowest point of its cage, and how far its chain rises above the core.
LANTERN_CORE = 0.2
LANTERN_CHAIN = 0.51
IRON = 'ws_iron_black'
CLOTHS = {'wine': 'velvet_wine', 'midnight': 'velvet_midnight'}


def drape_name(colour: str, state: str) -> str:
    """The furnishing name of the drape of ``colour`` ('wine' or 'midnight') in ``state`` ('drawn' or 'open')."""
    return 'ws_drape_%s_%s' % (colour, state)


def lantern_name(colour: str) -> str:
    """The furnishing name of the lantern whose core glows ``colour``."""
    return 'ws_lantern_' + colour


def _pole(f: Frame, half: float, rings_at: list[float]) -> None:
    """The iron pole across the top of a window, its finials, the two brackets back to the wall and the rings the cloth hangs from."""
    n = 8 if f.detail == 0 else 5
    tube(f, IRON, [(-half, DRAPE_POLE, 0.0), (0.0, DRAPE_POLE, 0.0), (half, DRAPE_POLE, 0.0)], 0.0125, count=n, ends=False)
    for s in (-1, 1):
        ellipsoid(f, IRON, (s * (half + 0.02), DRAPE_POLE, 0.0), (0.03, 0.03, 0.03), count=8 if f.detail == 0 else 5, rows=6 if f.detail == 0 else 4)
        if f.detail == 0:
            ellipsoid(f, 'ws_brass_dark', (s * (half + 0.065), DRAPE_POLE, 0.0), (0.018, 0.018, 0.018), count=6, rows=4)
        x = s * (half - 0.2)
        bar(f, IRON, (x, DRAPE_POLE, 0.0), (x, DRAPE_POLE + 0.01, -DRAPE_WALL), 0.022, 0.016)
        box(f, IRON, (x - 0.035, DRAPE_POLE - 0.06, -DRAPE_WALL - 0.008), (x + 0.035, DRAPE_POLE + 0.06, -DRAPE_WALL + 0.004))
    if f.detail == 0:
        for x in rings_at:
            ring(f, 'ws_brass_dark', (x, DRAPE_POLE, 0.0), 0.024, 0.0025, axis=(1.0, 0.0, 0.0), count=10, sides=3)


def _cord(f: Frame, x: float, y: float, side: int) -> None:
    """A tie-back cord round a gathered drape at ``(x, y)``, ending in a tassel."""
    if f.detail > 0:
        return
    ring(f, 'ws_gilt', (x, y, 0.025), 0.1, 0.006, axis=(1.0, 0.0, 0.0), count=14, sides=3)
    tube(f, 'ws_gilt', [(x + side * 0.0, y - 0.095, 0.03), (x + side * 0.06, y - 0.2, 0.04)], 0.005, count=4)
    lathe(f, 'ws_gilt', (x + side * 0.06, y - 0.2, 0.04), [(0.0, 0.0), (0.012, -0.012), (0.018, -0.06), (0.0, -0.09)], count=7, axis=(0.0, 1.0, 0.0))


def _drawn(f: Frame, colour: str) -> None:
    material = CLOTHS[colour]
    if f.detail >= 2:
        massing(f, (material, (-0.86, 0.04, -0.03), (0.86, DRAPE_POLE - 0.04, 0.05)))
        return
    xs = [-0.78 + 1.56 * k / 11 for k in range(12)]
    _pole(f, DRAPE_HALF, xs)
    cloth_hang(f, material, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), DRAPE_POLE - 0.03, 0.03, lambda y: (-0.86, 0.86), folds=10.0, amplitude=lambda t: 0.035 + 0.02 * (1 - t), depth=0.045,
               columns=60, rows=8, phase=0.4)


def _open(f: Frame, colour: str) -> None:
    material = CLOTHS[colour]
    if f.detail >= 2:
        for s in (-1, 1):
            massing(f, (material, (min(s * 0.5, s * 0.86), 0.04, -0.03), (max(s * 0.5, s * 0.86), DRAPE_POLE - 0.04, 0.12)))
        return
    _pole(f, DRAPE_HALF, [s * (0.52 + 0.08 * k) for s in (-1, 1) for k in range(5)])
    tie = 1.05
    for s in (-1, 1):
        def edges(y: float, s: int = s) -> tuple[float, float]:
            pinch = max(0.0, 1.0 - abs(y - tie) / 0.35)
            inner = 0.5 + 0.04 * (1 - pinch)
            outer = 0.86 - 0.1 * pinch + 0.04 * (1 - min(1.0, abs(y - tie) / 1.1))
            return (inner, outer) if s > 0 else (-outer, -inner)

        cloth_hang(f, material, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), DRAPE_POLE - 0.03, 0.03, edges, folds=5.0, amplitude=lambda t: 0.06 + 0.03 * (1 - t), depth=0.07, columns=30, rows=12,
                   phase=0.8 * s)
        _cord(f, s * 0.68, tie, s)


def _drape_register() -> None:
    for colour in CLOTHS:
        for state, build in (('drawn', _drawn), ('open', _open)):
            def make(f: Frame, build: Callable[[Frame, str], None] = build, colour: str = colour) -> None:
                build(f, colour)

            workshop(drape_name(colour, state), (2.0, DRAPE_POLE + 0.07, DRAPE_WALL + 0.12),
                     'a pair of floor-length %s velvet drapes on an iron pole and wall brackets, %s' % (
                         colour, 'drawn together across the window in deep pleats' if state == 'drawn' else 'gathered to the sides with gilt tie-back cords and tassels'),
                     kind='drape', budget=3200, tags=('drape', state, colour))(make)


_drape_register()


# --- lanterns ---------------------------------------------------------------------------------------


def _lantern(f: Frame, colour: str) -> None:
    """A hexagonal iron cage with a glass globe round a glowing core, hung on a chain. The cage stands on ``y = 0``."""
    core_y = LANTERN_CORE
    top = LANTERN_CORE + LANTERN_CHAIN
    if f.detail >= 2:
        rough(f, 'ws_glow_' + colour, (0.15, 0.2, 0.15), lift=0.1)
        return
    n = 12 if f.detail == 0 else 7
    lathe(f, IRON, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.09, 0.025), (0.095, 0.045), (0.0, 0.05)], count=6)
    lathe(f, IRON, (0.0, 0.36, 0.0), [(0.095, 0.0), (0.085, 0.03), (0.04, 0.062), (0.015, 0.075), (0.012, 0.09)], count=6)
    for k in range(6):
        a = 2 * math.pi * k / 6
        bar(f, IRON, (0.092 * math.cos(a), 0.04, 0.092 * math.sin(a)), (0.088 * math.cos(a), 0.36, 0.088 * math.sin(a)), 0.011, 0.011)
    lathe(f, 'ws_glass', (0.0, core_y, 0.0), [(0.0, -0.085), (0.05, -0.07), (0.075, -0.03), (0.08, 0.0), (0.075, 0.03), (0.05, 0.07), (0.0, 0.085)], count=n)
    ellipsoid(f, 'ws_glow_' + colour, (0.0, core_y, 0.0), (0.034, 0.04, 0.034), count=n, rows=7 if f.detail == 0 else 4)
    if f.detail == 0:
        ellipsoid(f, 'ws_halo_' + colour, (0.0, core_y, 0.0), (0.06, 0.066, 0.06), count=n, rows=7)
        band_ring(f, (0.0, 0.0, 0.0), 0.096, 0.012, 0.04, count=12)
        ring(f, IRON, (0.0, 0.2, 0.0), 0.088, 0.0035, count=12, sides=3)
    ring(f, IRON, (0.0, 0.4, 0.0), 0.03, 0.005, axis=(0.0, 0.0, 1.0), count=8, sides=3)
    chain(f, np.array([0.0, 0.43, 0.0]), np.array([0.0, top, 0.0]), link=0.045)


def _register_lanterns() -> None:
    for colour in LANTERN_COLOURS:
        def make(f: Frame, colour: str = colour) -> None:
            _lantern(f, colour)

        workshop(lantern_name(colour), (0.2, LANTERN_CORE + LANTERN_CHAIN, 0.2),
                 'a magic lantern: a hexagonal iron cage with runes round its foot, a glass globe round a core glowing %s, hung on a chain 0.5 m long' % colour,
                 kind='lantern', budget=1300, rests='hanging', tags=('lantern', 'glow', colour))(make)


_register_lanterns()
