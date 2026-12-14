"""What finishes the common room: skirting, wainscot and cornice, the casings of every opening, the capitals and braces of the columns,
the mouldings of the gallery and the stair, and the hearth's and the bar's own edges.

Every edge in the room has a piece on it and every join has a piece that makes it: the wall meets the floor in a skirting and the ceiling in a
cornice under a carved frieze, a column meets its beam through braces, a beam meets the wall on a corbel, a gallery meets the wall in a
moulding, and a stair meets its landing at a newel post.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import TAU, Gap, polar, ring_face
from openglcontext_towns.heroes.tavern.plan import (
    GALLERY_DEPTH,
    RING_BEAM_DROP,
    RISE,
    TIMBER_DROP,
    TavernPlan,
)
from openglcontext_towns.heroes.trim import (
    ARCHITRAVE,
    BEAD,
    CORNICE,
    CROWN,
    DADO_RAIL,
    RAIL_CAP,
    SKIRTING,
    corbel,
    knee_brace,
    line,
    opening,
    ring,
    sweep,
)
from openglcontext_towns.parts import EYE, WallFrame, prism

__all__ = ['trim_shell', 'FRIEZE', 'wall_arcs', 'inner_wall']

#: A carved board under a cornice: ``along`` runs down from the ceiling.
FRIEZE = [(0.0, 0.0), (0.03, 0.0), (0.03, -0.26), (0.0, -0.26)]
#: A flat board fixed to a wall.
BOARD = [(0.0, 0.0), (0.025, 0.0), (0.025, 0.14), (0.0, 0.14)]
#: The cap of a pilaster or a newel: a small stepped block.
CAP = [(0.0, 0.0), (0.05, 0.0), (0.05, 0.03), (0.035, 0.05), (0.035, 0.1), (0.0, 0.1)]

WAINSCOT = 1.05


def wall_arcs(gaps: list[Gap], below: float) -> list[tuple[float, float]]:
    """The arcs of the circle between the gaps that reach down below ``below`` metres, as (start, end) angles from 0 round to 2 pi."""
    cuts = sorted((g.a0 % TAU, g.a1 % TAU) for g in gaps if g.y0 < below)
    arcs = []
    start = 0.0
    spans = []
    for a0, a1 in cuts:
        if a1 < a0:
            spans.append((a0, TAU))
            spans.append((0.0, a1))
        else:
            spans.append((a0, a1))
    spans.sort()
    for a0, a1 in spans:
        if a0 - start > 0.02:
            arcs.append((start, a0))
        start = max(start, a1)
    if TAU - start > 0.02:
        arcs.append((start, TAU))
    return arcs


def inner_wall(plan: TavernPlan, angle: float, half: float, y0: float) -> WallFrame:
    """A flat wall frame on the chord of the inside face between ``angle`` - ``half`` and ``angle`` + ``half``, facing the room, from height ``y0``."""
    right = polar(plan.r_in, angle - half, 0.0) - polar(plan.r_in, angle + half, 0.0)
    return WallFrame(polar(plan.r_in, angle + half, y0), right)


def trim_shell(frame: Frame, plan: TavernPlan, gaps: list[Gap]) -> None:
    """Every moulding of the common room, at the frame's detail."""
    r = plan.r_in
    fine = frame.detail == 0
    step = math.radians(3.0 if fine else 6.0)
    # the wainscot: oak boards up the wall to chair height, between the openings, with a skirting at the foot and a rail on top
    for a0, a1 in wall_arcs(gaps, WAINSCOT):
        ring_face(frame, 'oak_mid', r - 0.012, r - 0.012, 0.22, WAINSCOT, outward=False, a0=a0, a1=a1, step=step)
        ring(frame, 'oak_dark', r - 0.012, 0.0, SKIRTING, a0=a0, a1=a1, step=step)
        ring(frame, 'oak_dark', r - 0.012, WAINSCOT, DADO_RAIL, a0=a0, a1=a1, step=step)
        if fine:
            ring_face(frame, 'relief_band', r - 0.02, r - 0.02, 0.6, 0.9, outward=False, a0=a0, a1=a1, step=step)
    # the ceiling: a frieze of runes under a cornice all the way round, and a cornice where the gallery's underside meets the wall
    ring(frame, 'relief_band', r, plan.ceiling - 0.2, FRIEZE, step=step)
    ring(frame, 'oak_dark', r, plan.ceiling, CROWN, step=step)
    a0, a1 = plan.stair
    ring(frame, 'oak_dark', r, plan.gallery - 0.26, CORNICE, a0=a1, a1=TAU + a0, step=step)
    ring(frame, 'oak_mid', r, plan.gallery, SKIRTING, a0=a1, a1=TAU + a0, step=step)
    _casings(frame, plan, gaps)
    _columns(frame, plan)
    _beams(frame, plan)
    _gallery(frame, plan)


def _casings(frame: Frame, plan: TavernPlan, gaps: list[Gap]) -> None:
    """A timber casing round each window, doorway and alcove mouth, with a carved head, and pilasters beside the alcoves."""
    r = plan.r_in
    for gap in gaps:
        angle = (gap.a0 + gap.a1) / 2.0
        half = (gap.a1 - gap.a0) / 2.0
        wall = inner_wall(plan, angle, half, 0.0)
        width = 2.0 * r * math.sin(half)
        door = gap.y0 < 0.3 or abs(gap.y0 - plan.gallery) < 0.01
        window = not door and gap.y0 > 2.0 and gap.y0 < plan.gallery + 0.6
        opening(frame, 'oak_dark', wall, 0.0, gap.y0, width, gap.y1, ARCHITRAVE, sill=not door)
        # the lintel board carved with runes, and a cap over it
        sweep(frame, 'relief_band', [wall.at(-0.14, gap.y1 + 0.14), wall.at(width + 0.14, gap.y1 + 0.14)], [wall.normal] * 2, [wall.up] * 2,
              [(0.0, 0.0), (0.045, 0.0), (0.045, 0.16), (0.0, 0.16)])
        line(frame, 'oak_dark', wall.at(-0.2, gap.y1 + 0.3), wall.at(width + 0.2, gap.y1 + 0.3), DADO_RAIL, wall.normal)
        if window and frame.detail == 0:
            line(frame, 'oak_dark', wall.at(-0.12, gap.y0 - 0.2), wall.at(width + 0.12, gap.y0 - 0.2), CAP, wall.normal)
    for alcove in plan.alcoves():
        _pilasters(frame, plan, alcove.angle, alcove.width)


def _pilasters(frame: Frame, plan: TavernPlan, angle: float, width: float) -> None:
    """Two carved posts flanking an alcove, each with a base block and a capital, and a wainscot on the sides inside."""
    radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
    across = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    axes = np.stack([across, np.array([0.0, 1.0, 0.0]), -radial])
    rho = math.sqrt(plan.r_in ** 2 - (width / 2) ** 2)
    for sign in (-1, 1):
        centre = radial * (rho - 0.06) + across * sign * (width / 2 + 0.3)
        base = centre - across * 0.1 - radial * 0.0
        frame.box('oak_dark', base, axes, (0.2, 2.3, 0.14), long_axis=1)
        frame.box('oak_dark', base - across * 0.03 - radial * 0.02, axes, (0.26, 0.14, 0.18))
        frame.box('oak_dark', base + np.array([0.0, 2.3, 0.0]) - across * 0.03 - radial * 0.02, axes, (0.26, 0.12, 0.18))


def _columns(frame: Frame, plan: TavernPlan) -> None:
    """Collars on each column, a capital under its beam and knee braces to the gallery and to the ring beam."""
    fine = frame.detail == 0
    for angle in plan.column_angles:
        radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
        tangent = np.array([math.cos(angle), 0.0, -math.sin(angle)])
        p = polar(plan.column_ring, angle, 0.0)
        top = plan.beams - RING_BEAM_DROP
        if fine:
            for y in (0.9, plan.gallery - 0.55, top - 0.7):
                prism(frame, 'oak_dark', (p[0], y, p[2]), 0.29, 0.07, sides=10, radius_top=0.27)
            axes = np.stack([tangent, np.array([0.0, 1.0, 0.0]), radial])
            frame.box('oak_dark', p - tangent * 0.34 - radial * 0.34 + np.array([0.0, top - 0.22, 0.0]), axes, (0.68, 0.22, 0.68))
            frame.box('relief_band', p - tangent * 0.345 - radial * 0.345 + np.array([0.0, top - 0.15, 0.0]), axes, (0.69, 0.09, 0.69), faces='xXzZ')
    for brace in column_braces(plan):
        if fine or not brace.fine_only:
            knee_brace(frame, 'oak_dark', brace.foot, brace.head, brace.width, brace.depth, brace.up)


@dataclass(frozen=True)
class Brace:
    """A knee brace of a column: where it leaves the column, where it meets the timber it carries, its section, and the axis it is turned about."""

    foot: np.ndarray
    head: np.ndarray
    width: float
    depth: float
    up: np.ndarray
    fine_only: bool = False


def column_braces(plan: TavernPlan) -> list[Brace]:
    """The braces of every column: two up to the ring beam either side, one inward to the radial timber over the column, and one under the gallery."""
    out = []
    for angle in plan.column_angles:
        radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
        tangent = np.array([math.cos(angle), 0.0, -math.sin(angle)])
        p = polar(plan.column_ring, angle, 0.0)
        top = plan.beams - RING_BEAM_DROP
        low = p + np.array([0.0, top - 0.7, 0.0])
        for sign in (-1, 1):
            out.append(Brace(low + tangent * sign * 0.28, p + np.array([0.0, top, 0.0]) + tangent * sign * 1.0, 0.16, 0.18, radial))
        out.append(Brace(low - radial * 0.28, p + np.array([0.0, plan.beams - TIMBER_DROP, 0.0]) - radial * 1.0, 0.18, 0.2, tangent))
        # over the stair the gallery's floor is open, and there is nothing under it to brace
        if not plan.stair[0] - 0.05 < angle < plan.stair[1] + 0.05:
            under = plan.gallery - GALLERY_DEPTH
            out.append(Brace(p + np.array([0.0, under - 0.49, 0.0]) - radial * 0.28, p + np.array([0.0, under, 0.0]) - radial * 0.8,
                             0.14, 0.16, tangent, fine_only=True))
    return out


def _beams(frame: Frame, plan: TavernPlan) -> None:
    """A carved corbel under the end of each radial timber where it enters the wall, and a moulding along the ring beam."""
    for k in range(16):
        angle = TAU * k / 16 + math.radians(11.25)
        radial = polar(1.0, angle, 0.0)
        corbel(frame, 'oak_dark', polar(plan.r_in - 0.02, angle, plan.beams - 0.0) + np.array([0.0, 0.0, 0.0]), -radial, 0.4, 0.55, 0.45, steps=3,
               carved='relief_band' if frame.detail == 0 else None)
    ring(frame, 'oak_dark', plan.column_ring - 0.22, plan.beams - 0.4, BEAD, step=math.radians(6.0), inward=False)
    ring(frame, 'oak_dark', plan.column_ring + 0.22, plan.beams - 0.4, BEAD, step=math.radians(6.0), inward=True)


def _gallery(frame: Frame, plan: TavernPlan) -> None:
    """The rail's cap, a carved face on the edge beam, beads along its edges and the stair's handrail and newel posts."""
    a0, a1 = plan.stair
    start, end = a1 + 0.04, TAU + a0 - 0.04
    top = plan.gallery + plan.rail
    ring(frame, 'oak_mid', plan.gallery_in, top - 0.065, RAIL_CAP, a0=start, a1=end, step=math.radians(4.0), inward=True)
    ring_face(frame, 'relief_band', plan.gallery_in - 0.065, plan.gallery_in - 0.065, plan.gallery - 0.4, plan.gallery - 0.1, outward=False, a0=start, a1=end,
              step=math.radians(5.0))
    ring(frame, 'oak_dark', plan.gallery_in - 0.06, plan.gallery - 0.45, BEAD, a0=start, a1=end, step=math.radians(5.0), inward=True)
    ring(frame, 'oak_dark', plan.gallery_in - 0.06, plan.gallery - 0.0, BEAD, a0=start, a1=end, step=math.radians(5.0), inward=True)
    # the stair's rail: a handrail climbing with the treads between a newel post at the foot and one at the head
    r_rail = plan.column_ring - 0.2
    count = int(round(plan.gallery / RISE))
    pts = [polar(r_rail, a0 + (a1 - a0) * k / count, RISE * k + 0.98) for k in range(count + 1)]
    normals = [polar(1.0, a0 + (a1 - a0) * k / count, 0.0) for k in range(count + 1)]
    sweep(frame, 'oak_mid', pts, normals, [np.array([0.0, 1.0, 0.0])] * len(pts), RAIL_CAP)
    for angle, y in ((a0, 0.0), (a1, plan.gallery)):
        p = polar(r_rail, angle, y)
        frame.box('oak_dark', p - np.array([0.08, 0.0, 0.08]), EYE, (0.16, 1.15, 0.16), long_axis=1)
        frame.box('oak_dark', p - np.array([0.1, -1.15, 0.1]), EYE, (0.2, 0.06, 0.2))
        prism(frame, 'oak_dark', (p[0], y + 1.21, p[2]), 0.07, 0.14, sides=8, radius_top=0.02)
    if frame.detail == 0:
        for k in range(1, count, 2):
            p = polar(r_rail, a0 + (a1 - a0) * k / count, RISE * k)
            frame.box('oak_dark', p - np.array([0.025, 0.0, 0.025]), EYE, (0.05, 0.98, 0.05), long_axis=1)

