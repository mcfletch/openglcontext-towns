"""The edges of the hearth and the bar: a splayed plinth, a cornice under the breast, a moulded mantel on stone corbels, a cased fire opening, a collar
where the stack meets the ceiling, a kerb round the flagged kitchen; and on the counter a nosing, a kick, rails and stiles."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.tavern.hearth import COUNTER, OPENING, _flap, bar_loops
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.heroes.trim import (
    ARCHITRAVE,
    CORNICE,
    CROWN,
    NOSING,
    PLINTH,
    corbel,
    line,
    loop,
    opening,
)
from openglcontext_towns.parts import WallFrame

__all__ = ['trim_hearth', 'trim_bar']

MANTEL = [(0.0, 0.0), (0.14, 0.0), (0.14, 0.05), (0.1, 0.09), (0.04, 0.12), (0.0, 0.12)]
KICK = [(0.0, 0.0), (0.06, 0.0), (0.06, 0.14), (0.03, 0.17), (0.0, 0.17)]
BAR_EDGE = [(0.0, 0.0), (0.12, 0.0), (0.14, -0.02), (0.14, -0.05), (0.1, -0.08), (0.0, -0.08)]
RAIL = [(0.0, 0.0), (0.03, 0.0), (0.03, 0.09), (0.0, 0.09)]


def _rect(hx: float, hz: float) -> list[tuple[float, float]]:
    return [(-hx, hz), (hx, hz), (hx, -hz), (-hx, -hz)]


def trim_hearth(frame: Frame, plan: TavernPlan) -> None:
    """Every moulding of the hearth block, its stack and its flagged floor."""
    hx, hz = plan.hearth_x, plan.hearth_z
    base = 0.12
    loop(frame, 'stone_blocks', _rect(hx, hz), base, PLINTH, outward=True)
    loop(frame, 'stone_warm', _rect(hx, hz), base + 2.28, CORNICE, outward=True)
    loop(frame, 'stone_blocks', _rect(hx + plan.pots, hz + plan.pots), base, NOSING, outward=True)
    octagon = [(1.5 * math.sin(2 * math.pi * k / 8), 1.5 * math.cos(2 * math.pi * k / 8)) for k in range(8)]
    loop(frame, 'oak_dark', octagon, plan.ceiling, CROWN, outward=True)
    loop(frame, 'stone_warm', octagon, 3.5, CORNICE, outward=True)
    for sign in (-1, 1):
        z = sign * hz
        wall = WallFrame((sign * -OPENING, base, z), (sign, 0, 0))
        opening(frame, 'stone_blocks', wall, 0.0, 0.0, 2 * OPENING, 1.22 - base, ARCHITRAVE, sill=False)
        line(frame, 'oak_dark', (-OPENING - 0.35, 1.62, z + sign * 0.24), (OPENING + 0.35, 1.62, z + sign * 0.24), MANTEL, toward=(0, 0, sign))
        if frame.detail == 0:
            for side in (-1, 1):
                corbel(frame, 'stone_warm', (side * (OPENING + 0.25), 1.52, z + sign * 0.02), (0, 0, sign), 0.3, 0.32, 0.26, steps=3,
                       carved=None)


def trim_bar(frame: Frame, plan: TavernPlan) -> None:
    """The counter's nosing, kick, rails and carved stiles."""
    outer, _inner = bar_loops(plan)
    loop(frame, 'oak_dark', outer, COUNTER - 0.001, BAR_EDGE, outward=True, skip=_flap)
    loop(frame, 'oak_dark', outer, 0.0, KICK, outward=True, skip=_flap)
    loop(frame, 'oak_dark', outer, 0.45, RAIL, outward=True, skip=_flap)
    loop(frame, 'oak_dark', outer, 0.93, RAIL, outward=True, skip=_flap)
    if frame.detail >= 1:
        return
    up = np.array([0.0, 1.0, 0.0])
    count = len(outer)
    for i in range(count):
        a, b = np.array([outer[i][0], 0.0, outer[i][1]]), np.array([outer[(i + 1) % count][0], 0.0, outer[(i + 1) % count][1]])
        mid = (a + b) / 2.0
        if _flap(mid[0], mid[2]):
            continue
        length = float(np.linalg.norm(b - a))
        t = (b - a) / length
        out = np.cross(t, up)
        axes = np.stack([t, up, out])
        for k in range(max(1, round(length / 0.85))):
            p = a + t * length * (k + 0.5) / max(1, round(length / 0.85))
            frame.box('oak_mid', p - t * 0.05 + up * 0.17, axes, (0.1, 0.78, 0.034), long_axis=1)
            frame.box('oak_dark', p - t * 0.07 + up * (COUNTER - 0.17), axes, (0.14, 0.07, 0.05))
