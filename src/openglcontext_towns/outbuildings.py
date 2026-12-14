"""Yard buildings: a stable, a shed, galleries and outside stairs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import (
    EYE,
    Opening,
    WallFrame,
    beam,
    dormer,
    gable_infill,
    gable_roof,
    wall_panel,
)
from openglcontext_towns.rng import Stream

__all__ = ['StableSpec', 'build_stable', 'ShedSpec', 'build_shed', 'gallery', 'outside_stair']


def _plank_wall(frame: Frame, wall: WallFrame, width: float, height: float, openings: list[Opening], *,
                boards: str = 'oak_weathered', battens: str = 'oak_dark', reveal: float = 0.12) -> None:
    """A wall of vertical boards with horizontal ledges and corner posts."""
    wall_panel(frame, boards, wall, width, height, openings, reveal=reveal, door_reveal=reveal)
    n = wall.normal
    for t in (0.35, height * 0.55, height - 0.2):
        pieces = [(0.0, width)]
        for o in openings:
            if o.t0 - 0.1 < t < o.t1 + 0.1:
                pieces = [q for a, b in pieces for q in (((a, min(b, o.s0)), (max(a, o.s1), b))) if q[1] - q[0] > 0.05]
        for a, b in pieces:
            beam(frame, battens, wall.at(a, t, 0.04), wall.at(b, t, 0.04), 0.12, 0.05, n)
    spacing = 1.6
    for k in range(int(width / spacing) + 1):
        s = min(k * spacing + 0.05, width - 0.07)
        if any(o.s0 - 0.1 < s < o.s1 + 0.1 for o in openings):
            continue
        beam(frame, battens, wall.at(s, 0.0, 0.03), wall.at(s, height, 0.03), 0.1, 0.06, n)
    for s in (0.09, width - 0.09):
        beam(frame, battens, wall.at(s, 0.0, 0.04), wall.at(s, height + 0.1, 0.04), 0.18, 0.18, n)


def _stable_door(frame: Frame, wall: WallFrame, o: Opening) -> None:
    """A divided door: the lower leaf shut and the upper half open on a dark stall."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    w, h = o.s1 - o.s0, o.t1 - o.t0
    back = -0.1
    frame.quad('plain_dark', wall.at(o.s0, o.t0, back - 0.1), wall.at(o.s1, o.t0, back - 0.1),
               wall.at(o.s1, o.t1, back - 0.1), wall.at(o.s0, o.t1, back - 0.1), cell=4.0)
    n = max(5, round(w / 0.16))
    pw = w / n
    for k in range(n):
        frame.box('door_oak', wall.at(o.s0 + k * pw + 0.004, 0.03, back), axes, (pw - 0.008, h * 0.5, 0.05), long_axis=1)
    for t in (0.18, h * 0.5 - 0.2):
        frame.box('oak_dark', wall.at(o.s0, t, back + 0.05), axes, (w, 0.12, 0.03), long_axis=0)
        frame.box('iron', wall.at(o.s0, t + 0.02, back + 0.08), axes, (w * 0.7, 0.07, 0.012), long_axis=0)
    frame.box('oak_dark', wall.at(o.s0 - 0.1, h * 0.5, back - 0.02), axes, (w + 0.2, 0.1, 0.12), long_axis=0)
    frame.box('iron', wall.at(o.s1 - 0.18, h * 0.5 - 0.3, back + 0.08), axes, (0.05, 0.16, 0.03))
    frame.box('oak_dark', wall.at(o.s0 - 0.12, 0.0, -0.12), axes, (0.12, h + 0.15, 0.2), long_axis=1)
    frame.box('oak_dark', wall.at(o.s1, 0.0, -0.12), axes, (0.12, h + 0.15, 0.2), long_axis=1)
    frame.box('oak_dark', wall.at(o.s0 - 0.14, h, -0.12), axes, (w + 0.28, 0.16, 0.22), long_axis=0)
    frame.box('stone_step', wall.at(o.s0 - 0.1, -0.1, 0.0), axes, (w + 0.2, 0.14, 0.4))


@dataclass
class StableSpec:
    length: float = 13.0
    depth: float = 5.2
    wall: float = 2.6
    pitch: float = 40.0
    roof: str = 'roof_tile_brown'
    stalls: int = 4
    loft: bool = True


def build_stable(frame: Frame, spec: StableSpec, stream: Stream) -> None:
    """A stable: board walls, divided stall doors, a hay-loft door with a hoist, and a tiled roof."""
    L, D, H = spec.length, spec.depth, spec.wall
    front = WallFrame((0, 0, 0), (1, 0, 0))
    doors = []
    for k in range(spec.stalls):
        c = L * (k + 0.5) / spec.stalls
        doors.append(Opening(c - 0.62, 0.0, c + 0.62, 2.15, 'door'))
    windows = [Opening(L * k / spec.stalls - 0.3, 1.3, L * k / spec.stalls + 0.3, 1.9) for k in range(1, spec.stalls)]
    _plank_wall(frame, front, L, H, doors + windows)
    for o in doors:
        _stable_door(frame, front, o)
    for o in windows:
        frame.quad('plain_dark', front.at(o.s0, o.t0, -0.14), front.at(o.s1, o.t0, -0.14), front.at(o.s1, o.t1, -0.14),
                   front.at(o.s0, o.t1, -0.14), cell=3.0)
        frame.box('oak_dark', front.at(o.s0 - 0.04, o.t0 - 0.04, -0.02), np.stack([front.right, front.up, front.normal]),
                  (o.s1 - o.s0 + 0.08, 0.04, 0.1), long_axis=0)
    back = WallFrame((L, 0, -D), (-1, 0, 0))
    _plank_wall(frame, back, L, H, [])
    right = WallFrame((L, 0, 0), (0, 0, -1))
    _plank_wall(frame, right, D, H, [Opening(D / 2 - 0.9, 0.0, D / 2 + 0.9, 2.3, 'door')])
    _stable_door(frame, right, Opening(D / 2 - 0.9, 0.0, D / 2 + 0.9, 2.3, 'door'))
    left = WallFrame((0, 0, -D), (0, 0, 1))
    _plank_wall(frame, left, D, H, [])
    roof = gable_roof(frame, tile=spec.roof, edge='oak_dark', x0=0.0, x1=L, z_back=-D, z_front=0.0, y_eave=H,
                      ridge_axis='x', pitch=spec.pitch, eave_over=0.65, gable_over=0.4, thick=0.12,
                      ridge_cap=spec.roof + '_ridge', cell=0.5)
    for fr in (True, False):
        gable_infill(frame, plaster='oak_weathered', timber='oak_dark', x0=0.0, x1=L, z_back=-D, z_front=0.0, y_eave=H,
                     ridge_axis='x', pitch=spec.pitch, front=fr, stream=stream.child('g', int(fr)), framed=False)
    weathering = frame.weathering
    if weathering is not None:
        weathering.set_roof(0.08, H, H + roof['ridge'], (0.0, L), 0)
    if spec.loft:
        # a loft door in the roof with a hoist beam above it
        dx = L * 0.5
        dormer(frame, x=dx, width=1.3, base_y=H + 0.35, wall_h=1.25, z_front_wall=-0.2, y_eave=H, z_eave_front=0.0,
               main_pitch=spec.pitch, plaster='oak_weathered', timber='oak_dark', tile=spec.roof, edge='oak_dark',
               frame_mat='oak_dark', glass='plain_dark', stream=stream.child('loft'))
        top = H + 0.35 + 1.25 + 0.7
        beam(frame, 'oak_dark', np.array([dx, top, -0.4]), np.array([dx, top, 0.95]), 0.14, 0.14, np.array([1.0, 0, 0]))
        beam(frame, 'iron', np.array([dx, top - 0.05, 0.9]), np.array([dx, top - 0.9, 0.9]), 0.02, 0.02, np.array([1.0, 0, 0]))
        frame.box('iron', np.array([dx - 0.1, top - 1.05, 0.82]), EYE, (0.2, 0.18, 0.16))
    # a deep eave shelters a mounting block and hay at the front
    frame.box('stone_step', np.array([0.4, 0.0, 0.2]), EYE, (0.7, 0.4, 0.5))


@dataclass
class ShedSpec:
    width: float = 4.6
    depth: float = 3.4
    back: float = 2.7
    front: float = 2.0
    roof: str = 'roof_planks'


def build_shed(frame: Frame, spec: ShedSpec, stream: Stream) -> None:
    """An open-fronted shed: board back and sides, a single-slope roof on two posts."""
    W, D, hb, hf = spec.width, spec.depth, spec.back, spec.front
    back = WallFrame((W, 0, -D), (-1, 0, 0))
    _plank_wall(frame, back, W, hb, [])
    # side walls are trapezoids: the roof falls toward the front
    frame.quad('oak_weathered', (0, 0, -D), (0, 0, 0), (0, hf, 0), (0, hb, -D), cell=0.8)
    frame.quad('oak_weathered', (W, 0, 0), (W, 0, -D), (W, hb, -D), (W, hf, 0), cell=0.8)
    for x in (0.0, W):
        beam(frame, 'oak_dark', np.array([x, 0.0, -D]), np.array([x, hb, -D]), 0.16, 0.16, np.array([0, 0, 1.0]))
        beam(frame, 'oak_dark', np.array([x, 0.0, 0.0]), np.array([x, hf, 0.0]), 0.18, 0.18, np.array([0, 0, 1.0]))
        beam(frame, 'oak_dark', np.array([x, hb, -D]), np.array([x, hf, 0.0]), 0.1, 0.12, np.array([1.0, 0, 0]))
    over = 0.35
    slope = (hb - hf) / D
    yb, yf = hb + over * slope, hf - over * slope
    frame.quad(spec.roof, (-over, yf, over), (W + over, yf, over), (W + over, yb, -D - over), (-over, yb, -D - over), cell=0.5)
    frame.quad('oak_dark', (-over, yf - 0.1, over), (W + over, yf - 0.1, over), (W + over, yf, over), (-over, yf, over), cell=0.5)
    beam(frame, 'oak_dark', np.array([0.0, hf - 0.1, 0.02]), np.array([W, hf - 0.1, 0.02]), 0.2, 0.2, np.array([0, 0, 1.0]))
    frame.quad('oak_dark', (-over, yb - 0.1, -D - over), (-over, yb, -D - over), (W + over, yb, -D - over),
               (W + over, yb - 0.1, -D - over), cell=0.5) if False else None


def gallery(frame: Frame, x0: float, x1: float, y: float, z: float, depth: float, *, up_to: float = 1.0) -> None:
    """A first-floor gallery along a wall: deck, posts, rail and balusters, on the +z side of the wall at ``z``."""
    frame.box('oak_dark', np.array([x0, y - 0.18, z]), EYE, (x1 - x0, 0.18, depth), long_axis=0)
    for k in range(int((x1 - x0) / 0.5) + 1):
        x = x0 + 0.5 * k
        frame.box('oak_mid', np.array([x, y - 0.3, z]), EYE, (0.1, 0.12, depth), long_axis=2, faces='yzZxX')
    count = max(2, round((x1 - x0) / 2.4))
    for k in range(count + 1):
        x = x0 + (x1 - x0) * k / count
        beam(frame, 'oak_dark', np.array([x, 0.0, z + depth - 0.1]), np.array([x, y + up_to + 0.2, z + depth - 0.1]),
             0.16, 0.16, np.array([0, 0, 1.0]))
    beam(frame, 'oak_dark', np.array([x0, y + up_to, z + depth - 0.1]), np.array([x1, y + up_to, z + depth - 0.1]),
         0.1, 0.14, np.array([0, 1.0, 0]))
    for k in range(int((x1 - x0) / 0.22) + 1):
        x = x0 + 0.22 * k
        beam(frame, 'oak_mid', np.array([x, y, z + depth - 0.1]), np.array([x, y + up_to, z + depth - 0.1]), 0.05, 0.05,
             np.array([0, 0, 1.0]))
    beam(frame, 'oak_dark', np.array([x0, y - 0.05, z + depth - 0.1]), np.array([x1, y - 0.05, z + depth - 0.1]),
         0.1, 0.14, np.array([0, 1.0, 0]))
    for x in (x0 + 0.15, x1 - 0.15):
        beam(frame, 'oak_dark', np.array([x, y - 0.6, z + depth - 0.1]), np.array([x, y - 0.18, z + 0.1]), 0.1, 0.12,
             np.array([1.0, 0, 0]))


def outside_stair(frame: Frame, x: float, z: float, y_top: float, run: float = 3.4, width: float = 1.1) -> None:
    """A timber stair from ground at ``z + run`` rising toward ``z``, where it meets a deck at ``y_top``."""
    steps = max(4, round(y_top / 0.19))
    rise, tread = y_top / steps, run / steps
    for k in range(steps):
        frame.box('oak_mid', np.array([x, k * rise, z + (steps - 1 - k) * tread]), EYE, (width, rise, tread + 0.02),
                  long_axis=0)
    for side in (0.0, width - 0.07):
        beam(frame, 'oak_dark', np.array([x + side + 0.035, 0.0, z + run]), np.array([x + side + 0.035, y_top, z]), 0.07,
             0.28, np.array([1.0, 0, 0]))
        beam(frame, 'oak_dark', np.array([x + side + 0.035, 0.9, z + run]), np.array([x + side + 0.035, y_top + 0.9, z]),
             0.06, 0.08, np.array([1.0, 0, 0]))
