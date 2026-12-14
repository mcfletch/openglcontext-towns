"""Things a story puts in a town: a barricade across a street and a gibbet.

Each is built in its own frame, ``x`` along the feature's width and ``y`` up, from the stream of the feature's id, so the same plan gives the same
prop and an edit that moves it moves it whole.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import EYE, beam, prism
from openglcontext_towns.props import barrel, crate
from openglcontext_towns.rng import Stream

__all__ = ['barricade', 'gibbet']

UP = np.array([0.0, 1.0, 0.0])
#: A barricade is built from pieces about this wide, metres, and stands this high at its lowest.
PIECE = 1.1
HEIGHT = 1.5


def barricade(frame: Frame, width: float, stream: Stream) -> None:
    """Barrels, crates, planked frames and sharpened stakes in a row ``width`` metres across, centred on the frame's origin: a street shut with
    what came to hand. The tallest pieces stand 1.5 m or more, so a man cannot step over it."""
    count = max(3, round(width / PIECE))
    step = width / count
    for k in range(count):
        s = stream.child('piece', k)
        x = -width / 2.0 + step * (k + 0.5) + s.uniform(-0.12, 0.12)
        z = s.uniform(-0.15, 0.15)
        kind = s.choice(('barrels', 'crates', 'frame', 'stakes'))
        if kind == 'barrels':
            barrel(frame, (x - 0.3, 0.0, z), 0.34, 0.85)
            barrel(frame, (x + 0.3, 0.0, z + 0.1), 0.34, 0.85)
            barrel(frame, (x, 0.85, z + 0.05), 0.32, 0.75)
        elif kind == 'crates':
            crate(frame, (x - 0.45, 0.0, z - 0.3), (0.9, 0.7, 0.6))
            crate(frame, (x - 0.35, 0.7, z - 0.25), (0.7, 0.6, 0.5))
            crate(frame, (x - 0.2, 1.3, z - 0.2), (0.45, 0.4, 0.4))
        elif kind == 'frame':
            for px in (x - 0.5, x + 0.5):
                beam(frame, 'oak_dark', np.array([px, 0.0, z]), np.array([px, HEIGHT + 0.2, z]), 0.14, 0.14, np.array([1.0, 0.0, 0.0]))
            for y in (0.3, 0.75, 1.2):
                frame.box('oak_weathered', np.array([x - 0.6, y, z - 0.07]), EYE, (1.2, 0.2, 0.05), long_axis=0)
        else:
            for j in range(4):
                sx = x - 0.45 + 0.3 * j
                lean = s.child('stake', j).uniform(-0.25, 0.25)
                beam(frame, 'oak_mid', np.array([sx, 0.0, z + 0.3]), np.array([sx + lean * 0.3, HEIGHT + 0.3, z - 0.15 + lean]), 0.1, 0.1,
                     np.array([1.0, 0.0, 0.0]))
    # a timber laid across the tops ties the pieces into one
    frame.box('oak_dark', np.array([-width / 2.0, 1.0, -0.12]), EYE, (width, 0.14, 0.14), long_axis=0)


def gibbet(frame: Frame, stream: Stream) -> None:
    """A stone footing and a post 3.8 m high with an arm and a brace, and an iron cage hung from a chain at the end of the arm."""
    reach = 1.3
    frame.box('stone_blocks', np.array([-0.55, 0.0, -0.55]), EYE, (1.1, 0.3, 1.1), cell=1.0)
    beam(frame, 'oak_dark', np.array([0.0, 0.3, 0.0]), np.array([0.0, 3.8, 0.0]), 0.22, 0.22, np.array([1.0, 0.0, 0.0]))
    beam(frame, 'oak_dark', np.array([0.0, 3.7, 0.0]), np.array([reach, 3.7, 0.0]), 0.18, 0.18, UP)
    beam(frame, 'oak_dark', np.array([0.0, 2.9, 0.0]), np.array([reach * 0.75, 3.65, 0.0]), 0.12, 0.12, np.array([0.0, 0.0, 1.0]))
    beam(frame, 'iron', np.array([reach - 0.1, 3.7, 0.0]), np.array([reach - 0.1, 3.2, 0.0]), 0.03, 0.03, np.array([1.0, 0.0, 0.0]))
    cx, cy, half = reach - 0.1, 2.25, 0.2
    for dx in (-half, half):
        for dz in (-half, half):
            beam(frame, 'iron', np.array([cx + dx, cy, dz]), np.array([cx + dx, cy + 0.95, dz]), 0.03, 0.03, np.array([1.0, 0.0, 0.0]))
    for y in (cy, cy + 0.45, cy + 0.95):
        for angle in (0.0, math.pi / 2):
            frame.box('iron', np.array([cx - half, y, -half]) if angle == 0.0 else np.array([cx - half, y, -half]), EYE,
                      (2 * half, 0.03, 2 * half), faces='yY')
    prism(frame, 'iron', (cx, cy + 0.95, 0.0), half * 1.2, 0.18, sides=4, radius_top=0.02)
    del stream
