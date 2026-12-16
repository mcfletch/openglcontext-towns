"""The double-sided hearth in the middle of the room, the stack above it, and the bar that rings the kitchen.

The hearth is the great hearth of the old watchtower: a stone block with a fire opening on each side, a stepped breast
that narrows to the octagonal stack, and a carved oak mantel. Round it the floor of the kitchen is flagged, and round that
runs the bar, a counter with rounded corners and a flap at each end for the staff.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import loop_wall, rounded_loop
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.parts import EYE, prism
from openglcontext_towns.rng import Stream

__all__ = ['build_hearth', 'build_bar', 'bar_loops', 'COUNTER']

#: The height of the bar's top.
COUNTER = 1.12
OPENING = 0.78


def build_hearth(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The kitchen floor, the hearth block with its two fire openings, the breast and the stack up to the roof."""
    hx, hz = plan.hearth_x, plan.hearth_z
    ox, oz = hx + plan.pots, hz + plan.pots
    base = 0.12
    frame.box('flagstone', np.array([-ox, 0.0, -oz]), EYE, (2 * ox, base, 2 * oz), faces='yXxzZ')
    stone = 'fieldstone'
    # the jambs at each end, the wall between the two fires, and the stone over the openings
    frame.box(stone, np.array([-hx, base, -hz]), EYE, (hx - OPENING, 2.28, 2 * hz), cell=1.0)
    frame.box(stone, np.array([OPENING, base, -hz]), EYE, (hx - OPENING, 2.28, 2 * hz), cell=1.0)
    frame.box(stone, np.array([-OPENING, base, -0.25]), EYE, (2 * OPENING, 2.28, 0.5), cell=1.0)
    for sign in (-1, 1):
        z0 = 0.25 if sign > 0 else -hz
        frame.box(stone, np.array([-OPENING, 1.3, z0]), EYE, (2 * OPENING, 1.1, hz - 0.25), cell=1.0)
        # the lintel: one long stone with the old arms worn to a shadow
        frame.box('stone_warm', np.array([-OPENING - 0.12, 1.22, hz - 0.3 if sign > 0 else -hz - 0.04]), EYE, (2 * OPENING + 0.24, 0.26, 0.34))
        # the inside of the firebox, black with soot
        left, right = (-OPENING, OPENING) if sign > 0 else (OPENING, -OPENING)
        z = sign * 0.25
        frame.quad('plain_dark', np.array([left, base, z]), np.array([right, base, z]), np.array([right, 1.22, z]), np.array([left, 1.22, z]))
        _logs(frame, sign, stream)
        # the carved oak mantel over the lintel
        frame.box('oak_dark', np.array([-OPENING - 0.35, 1.52, hz - 0.02 if sign > 0 else -hz - 0.24]), EYE, (2 * OPENING + 0.7, 0.1, 0.26), long_axis=0)
    # the stepped breast, then the stack
    corbels = ((hx - 0.1, hz - 0.1, 2.4, 3.0), (hx - 0.3, hz - 0.2, 3.0, 3.5))
    for sx, sz, y0, y1 in corbels:
        frame.box('fieldstone_sooted', np.array([-sx, y0, -sz]), EYE, (2 * sx, y1 - y0, 2 * sz), cell=1.0)
    prism(frame, 'fieldstone_sooted', (0.0, 3.5, 0.0), 1.5, plan.eaves + 0.2, sides=8, cap=False)
    # the stack is hollow and wider than the top of the breast, so its foot is closed with stone seen from below
    foot = [np.array([1.5 * math.cos(2 * math.pi * k / 8), 3.5, 1.5 * math.sin(2 * math.pi * k / 8)]) for k in range(8)]
    frame.polygon('fieldstone_sooted', foot, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, 1.0]))
    # a collar of timbers round the stack where the radial timbers meet it
    sides = 8
    for k in range(sides):
        a0, a1 = 2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides
        p0 = np.array([1.62 * math.sin(a0), plan.beams - 0.35, 1.62 * math.cos(a0)])
        p1 = np.array([1.62 * math.sin(a1), plan.beams - 0.35, 1.62 * math.cos(a1)])
        along = p1 - p0
        length = float(np.linalg.norm(along))
        axes = np.stack([along / length, np.array([0.0, 1.0, 0.0]), np.cross(along / length, np.array([0.0, 1.0, 0.0]))])
        frame.box('oak_dark', p0 - axes[2] * 0.2, axes, (length, 0.85, 0.4), long_axis=0)


def _logs(frame: Frame, sign: int, stream: Stream) -> None:
    """A bed of embers on the hearthstone of one firebox and the flames over it; the firedogs and their log are a furnishing."""
    z = sign * 0.62
    frame.box('tavern_ember', np.array([-0.6, 0.12, z - 0.3]), EYE, (1.2, 0.08, 0.6))
    # flames: three crossed cards of the glowing material, tall in the middle
    for k in range(3):
        angle = k * math.pi / 3
        c, s = math.cos(angle), math.sin(angle)
        for height, width, dx in ((0.34, 0.46, 0.0), (0.24, 0.32, 0.32), (0.26, 0.32, -0.3)):
            base = np.array([dx, 0.34, z])
            a, b = base + np.array([-c, 0.0, -s]) * width / 2, base + np.array([c, 0.0, s]) * width / 2
            tip = base + np.array([0.0, height, 0.0])
            frame.polygon('flame', [a, b, tip])
            frame.polygon('flame', [b, a, tip])


def bar_loops(plan: TavernPlan) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The outer and inner outlines of the bar, point for point: the customers' face and the staff's."""
    ox, oz = plan.stadium
    corner = 2.5
    return _marked(rounded_loop(ox, oz, corner)), _marked(rounded_loop(ox - plan.bar, oz - plan.bar, corner - plan.bar))


#: Half the width of the opening at each end of the bar.
FLAP = 0.55


def _marked(loop: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """``loop`` with a point either side of the flap in each of its two straight ends, so that leaving the flap out leaves the rest of the end."""
    out: list[tuple[float, float]] = []
    for a, b in zip(loop, loop[1:] + loop[:1], strict=True):
        out.append(a)
        if abs(a[0] - b[0]) < 1e-6:
            out.extend((a[0], z) for z in sorted((-FLAP, FLAP), reverse=a[1] > b[1]) if min(a[1], b[1]) < z < max(a[1], b[1]))
    return out


def _flap(x: float, z: float) -> bool:
    """Whether a point of the bar's outline is at one of its two ends, where the counter is open for the staff."""
    return abs(z) < FLAP and abs(x) > 3.0


def build_bar(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The counter: carved front, inner face, top and foot rail, open at each end."""
    outer, inner = bar_loops(plan)
    loop_wall(frame, 'oak_dark', outer, 0.0, COUNTER - 0.06, skip=_flap)
    if frame.detail == 0:
        loop_wall(frame, 'relief_band', [(x * 1.002, z * 1.002) for x, z in outer], 0.55, 0.9, skip=_flap)
    loop_wall(frame, 'oak_mid', inner, 0.0, COUNTER - 0.06, outward=False, skip=_flap)
    count = len(outer)
    for k in range(count):
        a_o, b_o = outer[k], outer[(k + 1) % count]
        a_i, b_i = inner[k], inner[(k + 1) % count]
        mid = ((a_o[0] + b_o[0]) / 2, (a_o[1] + b_o[1]) / 2)
        if _flap(*mid):
            continue
        # the top overhangs the customers' side
        reach = 0.1
        norm_a = math.hypot(*a_o)
        norm_b = math.hypot(*b_o)
        a_x, a_z = a_o[0] + (a_o[0] / norm_a) * reach, a_o[1] + (a_o[1] / norm_a) * reach
        b_x, b_z = b_o[0] + (b_o[0] / norm_b) * reach, b_o[1] + (b_o[1] / norm_b) * reach
        y = COUNTER
        frame.quad('bar_top', np.array([a_i[0], y, a_i[1]]), np.array([a_x, y, a_z]), np.array([b_x, y, b_z]), np.array([b_i[0], y, b_i[1]]),
                   u_axis=np.array([b_o[0] - a_o[0], 0.0, b_o[1] - a_o[1]]))
        frame.quad('oak_dark', np.array([a_x, y - 0.06, a_z]), np.array([b_x, y - 0.06, b_z]), np.array([b_x, y, b_z]), np.array([a_x, y, a_z]))
    if frame.detail == 0:
        # the foot rail, a brass strip along the customers' side
        loop_wall(frame, 'brass', [(x * 1.035, z * 1.035) for x, z in outer], 0.14, 0.2, skip=_flap)
