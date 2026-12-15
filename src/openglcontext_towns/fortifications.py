"""The town wall with its towers and gatehouses, a keep, and a town hall."""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.gothic import arch_opening, arch_rect, vault
from openglcontext_towns.parts import (
    EYE,
    Opening,
    WallFrame,
    beam,
    gable_infill,
    gable_roof,
    prism,
    wall_panel,
)
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['CLOCK_GATE_HALF', 'GATEHOUSE_HALF', 'PALISADE_GATE_HALF', 'PALISADE_HEIGHT', 'wall_run', 'wall_tower', 'gatehouse',
           'clock_gate', 'keep', 'town_hall', 'palisade_run', 'palisade_tower', 'palisade_gate', 'palisade_pieces']

UP = np.array([0.0, 1.0, 0.0])
#: Half the width of each kind of gatehouse, metres: the wall runs up to it.
CLOCK_GATE_HALF = 4.2
GATEHOUSE_HALF = 6.2
STONE = 'stone_warm'
DRESSED = 'stone_blocks'


#: How high the curtain wall stands above the ground at its foot, metres.
WALL_HEIGHT = 7.0


def wall_run(frame: Frame, a: np.ndarray, b: np.ndarray, base_a: float, base_b: float, *, height: float = WALL_HEIGHT,
             thickness: float = 2.2) -> None:
    """A length of curtain wall from ``a`` to ``b`` (x, z), its foot following the ground at each end.

    The wall is built as a box rising to a walkway, a parapet with merlons along the outer edge and a
    plinth, and stands on stone down to the lower foot so it does not float on a slope.
    """
    along = np.array([b[0] - a[0], 0.0, b[1] - a[1]])
    length = float(np.linalg.norm(along))
    if length < 0.5:
        return
    u = along / length
    out = cross(UP, u)           # the wall's outer side, for a ring wound counter-clockwise in (x, z)
    axes = np.stack([u, UP, -out])  # right-handed, so a box built from the outer face runs inward
    foot = min(base_a, base_b) - 0.3
    top = max(base_a, base_b) + height
    origin = np.array([a[0], foot, a[1]]) + out * thickness / 2
    frame.box(STONE, origin, axes, (length, top - foot, thickness), cell=3.0)
    merlons = max(2, round(length / 1.4))
    pitch = length / merlons
    for k in range(merlons):
        o = np.array([a[0], top, a[1]]) + u * (k * pitch + pitch * 0.12) + out * (thickness / 2)
        frame.box(DRESSED, o, axes, (pitch * 0.55, 1.1, 0.5))
    frame.box(DRESSED, np.array([a[0], top - 0.12, a[1]]) + out * (thickness / 2 + 0.06), axes, (length, 0.2, thickness + 0.12))


def wall_tower(frame: Frame, x: float, z: float, base: float, *, radius: float = 3.6, height: float = 11.0,
               roof: str = 'roof_slate') -> None:
    """A round-plan tower with a battlemented top and a conical roof."""
    prism(frame, STONE, (x, base - 0.5, z), radius, height + 0.5, sides=12, cap=False)
    prism(frame, DRESSED, (x, base + height - 0.4, z), radius + 0.35, 0.4, sides=12)
    for k in range(12):
        a0 = 2 * math.pi * k / 12
        frame.box(DRESSED, np.array([x + (radius + 0.1) * math.cos(a0) - 0.3, base + height, z + (radius + 0.1) * math.sin(a0) - 0.3]),
                  EYE, (0.6, 0.9, 0.6))
    prism(frame, roof, (x, base + height + 0.2, z), radius * 0.92, 4.6, sides=12, radius_top=0.04)
    for k in range(3):
        a0 = 2 * math.pi * (k * 0.31 + 0.1)
        frame.box('plain_dark', np.array([x + (radius - 0.05) * math.cos(a0) - 0.06, base + 3.0 + 3.0 * k, z + (radius - 0.05) * math.sin(a0) - 0.06]),
                  EYE, (0.12, 0.7, 0.12))


def gatehouse(frame: Frame, x: float, z: float, base: float, direction: np.ndarray, stream: Stream, *,
              width: float = 5.2, depth: float = 8.0, height: float = 10.5) -> None:
    """A gate in the wall: two flanking towers, a pointed arch through, and a portcullis groove above.

    ``direction`` is the way the road runs through it (in x, z).
    """
    d = np.asarray(direction, dtype='f8')
    d = d / np.linalg.norm(d)
    yaw = math.atan2(-d[0], -d[1])
    g = Frame(frame.mesh, (x, base, z), yaw, frame.weathering, detail=frame.detail)
    with g.active() if g.weathering is not None else _null():
        # the front face faces +z in the local frame; the road runs along local -z
        total = width + 7.2
        front = WallFrame((-total / 2, 0.0, depth / 2), (1, 0, 0))
        door = arch_rect(total / 2 - width / 2, total / 2 + width / 2, 0.0, 3.6, 1.1)
        wall_panel(g, STONE, front, total, height, [door], reveal=0.5)
        arch_opening(g, front, door.s0, door.s1, 0.0, 3.6, stone=DRESSED, sharp=1.1, reveal=0.6, glass=None, mouldings=3, hood=True)
        # the passage: two side walls, a vault of timber, a cobbled way
        for o, right in (((-width / 2, 0.0, depth / 2), (0, 0, -1)), ((width / 2, 0.0, -depth / 2), (0, 0, 1))):
            wall_panel(g, STONE, WallFrame(o, right), depth, 3.6, [], reveal=0.1)                  # each facing into the passage
        vault(g, front, door.s0, door.s1, 3.6, depth, material=STONE, sharp=1.1)
        back = WallFrame((total / 2, 0.0, -depth / 2), (-1, 0, 0))
        wall_panel(g, STONE, back, total, height, [arch_rect(total / 2 - width / 2, total / 2 + width / 2, 0.0, 3.6, 1.1)], reveal=0.5)
        arch_opening(g, back, total / 2 - width / 2, total / 2 + width / 2, 0.0, 3.6, stone=DRESSED, sharp=1.1, reveal=0.6, glass=None,
                     mouldings=2)
        for s in (-1, 1):
            end_wall = WallFrame((s * total / 2 if s > 0 else -total / 2, 0.0, depth / 2 if s > 0 else -depth / 2),
                                 (0, 0, -1 if s > 0 else 1))
            wall_panel(g, STONE, end_wall, depth, height, [], reveal=0.1)
        # battlements, and a roof of two cones over the flanking blocks
        for cx in (-(width / 2 + 1.8), width / 2 + 1.8):
            g.box(DRESSED, np.array([cx - 1.8, height - 0.3, -depth / 2 - 0.2]), EYE, (3.6, 0.35, depth + 0.4))
            for k in range(5):
                g.box(DRESSED, np.array([cx - 1.7 + k * 0.75, height + 0.05, depth / 2 - 0.1]), EYE, (0.45, 0.9, 0.5))
            prism(g, 'roof_slate', (cx, height + 0.1, 0.0), 2.9, 3.6, sides=8, radius_top=0.05)
        g.box(DRESSED, np.array([-width / 2 - 0.2, height - 0.3, -depth / 2 - 0.2]), EYE, (width + 0.4, 0.35, depth + 0.4))
        for k in range(4):
            g.box(DRESSED, np.array([-width / 2 + 0.2 + k * 1.2, height + 0.05, depth / 2 - 0.1]), EYE, (0.55, 0.9, 0.5))
        # the gates themselves, standing open against the passage walls
        for s in (-1, 1):
            g.box('door_oak', np.array([s * (width / 2 - 0.1) - 0.05, 0.0, depth / 2 - 0.9]), EYE, (0.1, 3.3, 1.8), long_axis=1)


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def clock_gate(frame: Frame, x: float, z: float, base: float, direction: np.ndarray, stream: Stream, *,
               width: float = 4.6, size: float = 8.4, stone_height: float = 11.0, height: float = 19.0) -> None:
    """A gate under a square tower: a stone storey pierced by a pointed arch, a plastered storey with windows and
    a clock on each face, and a steep tiled hip roof with a small turret at each corner.

    ``direction`` is the way the road runs through it (in x, z).
    """
    d = np.asarray(direction, dtype='f8')
    d = d / np.linalg.norm(d)
    g = Frame(frame.mesh, (x, base, z), math.atan2(-d[0], -d[1]), frame.weathering, detail=frame.detail)
    half = size / 2
    with g.active() if g.weathering is not None else _null():
        arch = arch_rect(half - width / 2, half + width / 2, 0.0, 3.8, 1.1)
        # four walls: the two the road passes through have the arch, the others are plain
        for k, (origin, right) in enumerate((((-half, 0.0, half), (1, 0, 0)), ((half, 0.0, half), (0, 0, -1)),
                                              ((half, 0.0, -half), (-1, 0, 0)), ((-half, 0.0, -half), (0, 0, 1)))):
            lower = WallFrame(origin, right)
            wall_panel(g, STONE, lower, size, stone_height, [arch] if k in (0, 2) else [], reveal=0.5)
            if k in (0, 2):
                arch_opening(g, lower, arch.s0, arch.s1, 0.0, 3.8, stone=DRESSED, sharp=1.1, reveal=0.6, glass=None, mouldings=3,
                             hood=k == 0)
            upper = WallFrame((origin[0], origin[1] + stone_height, origin[2]), right)
            stage = height - stone_height
            slit = [Opening(size / 2 - 0.6, stage * 0.25, size / 2 + 0.6, stage * 0.25 + 1.5)] if k in (1, 3) else []
            wall_panel(g, 'plaster_cream', upper, size, stage, slit, reveal=0.25)
            c = size / 2
            if k in (0, 2):
                pts = [upper.at(c + 1.1 * math.cos(2 * math.pi * j / 28), stage * 0.55 + 1.1 * math.sin(2 * math.pi * j / 28), 0.05)
                       for j in range(28)]
                g.polygon('clock_face', [tuple(p) for p in pts], u_axis=upper.right, v_up=upper.up)
                for j in range(28):
                    a0, a1 = 2 * math.pi * j / 28, 2 * math.pi * (j + 1) / 28
                    beam(g, 'gold', upper.at(c + 1.1 * math.cos(a0), stage * 0.55 + 1.1 * math.sin(a0), 0.06),
                         upper.at(c + 1.1 * math.cos(a1), stage * 0.55 + 1.1 * math.sin(a1), 0.06), 0.1, 0.07, upper.normal)
        # a string course of dressed stone where the stages meet, and a vaulted passage with a cobbled floor
        g.box(DRESSED, np.array([-half - 0.15, stone_height - 0.15, -half - 0.15]), EYE, (size + 0.3, 0.3, size + 0.3))
        for o, right in (((-width / 2, 0.0, half), (0, 0, -1)), ((width / 2, 0.0, -half), (0, 0, 1))):
            wall_panel(g, STONE, WallFrame(o, right), size, 3.8, [], reveal=0.1)                    # each facing into the passage
        vault(g, WallFrame((-half, 0.0, half), (1, 0, 0)), arch.s0, arch.s1, 3.8, size, material=STONE, sharp=1.1)
        roof = gable_roof(g, tile='roof_tile_red', edge='oak_dark', x0=-half, x1=half, z_back=-half, z_front=half, y_eave=height,
                          ridge_axis='x', pitch=62, eave_over=0.7, gable_over=0.7, thick=0.14, ridge_cap=None, cell=1.2, hip=True)
        for sx in (-1, 1):
            for sz in (-1, 1):
                prism(g, 'roof_tile_red', (sx * (half + 0.2), height - 3.2, sz * (half + 0.2)), 0.9, 4.2, sides=6, radius_top=0.05)
    del roof, stream


def keep(frame: Frame, stream: Stream, *, size: float = 13.0, height: float = 22.0) -> None:
    """A square keep with corner turrets, a forebuilding stair and a battlemented top."""
    half = size / 2
    walls = {
        'F': WallFrame((-half, 0, half), (1, 0, 0)),
        'R': WallFrame((half, 0, half), (0, 0, -1)),
        'B': WallFrame((half, 0, -half), (-1, 0, 0)),
        'L': WallFrame((-half, 0, -half), (0, 0, 1)),
    }
    for tag, w in walls.items():
        ops = [arch_rect(half - 0.7, half + 0.7, 5.5, 7.0, 1.3)] if tag == 'F' else []
        ops += [arch_rect(size * f - 0.35, size * f + 0.35, 11.0, 12.4, 1.5) for f in (0.28, 0.72)]
        ops += [arch_rect(size * f - 0.35, size * f + 0.35, 16.5, 17.8, 1.5) for f in (0.28, 0.72)]
        wall_panel(frame, STONE, w, size, height, ops, reveal=0.8)
        for o in ops:
            arch_opening(frame, w, o.s0, o.s1, o.t0, o.t0 + (o.t1 - o.t0) * 0.55, stone=DRESSED, sharp=1.5, reveal=0.8, glass='plain_dark', mouldings=1, mullion=False)
    if True:
        # forebuilding stair to the first-floor door
        for k in range(18):
            frame.box(DRESSED, np.array([-half + 0.6 + k * 0.22 - 4.0 * 0, k * 0.3, half + 0.1]) + np.array([0.0, 0.0, 0.0]), EYE,
                      (1.4, 0.3, 4.0 - k * 0.2))
    for sx in (-1, 1):
        for sz in (-1, 1):
            prism(frame, STONE, (sx * half, 0.0, sz * half), 1.9, height + 3.4, sides=8, cap=False)
            prism(frame, 'roof_slate', (sx * half, height + 3.4, sz * half), 2.2, 3.4, sides=8, radius_top=0.05)
    for k in range(int(size / 1.4)):
        for w in walls.values():
            frame.box(DRESSED, w.at(0.3 + k * 1.4, height - 0.05, -0.2), np.stack([w.right, w.up, w.normal]), (0.8, 1.0, 0.5))
    frame.box(DRESSED, np.array([-half - 0.2, height - 0.5, -half - 0.2]), EYE, (size + 0.4, 0.5, size + 0.4))


def town_hall(frame: Frame, stream: Stream, *, width: float = 17.0, depth: float = 10.0) -> None:
    """A town hall: an open arcade of pointed arches below, a timber-framed hall above, a bell turret."""
    from openglcontext_towns.parts import timber_frame
    arcade_h, hall_h = 3.8, 4.4
    bays = 5
    pitch = width / bays
    front = WallFrame((0, 0, 0), (1, 0, 0))
    ops = [arch_rect(pitch * (k + 0.5) - 1.0, pitch * (k + 0.5) + 1.0, 0.0, 2.4, 1.1) for k in range(bays)]
    wall_panel(frame, DRESSED, front, width, arcade_h, ops, reveal=0.5)
    for o in ops:
        arch_opening(frame, front, o.s0, o.s1, 0.0, 2.4, stone=DRESSED, sharp=1.1, reveal=0.5, glass=None, mouldings=2)
        frame.quad('plain_dark', front.at(o.s0, 0.0, -depth + 0.5), front.at(o.s1, 0.0, -depth + 0.5), front.at(o.s1, 3.4, -depth + 0.5),
                   front.at(o.s0, 3.4, -depth + 0.5), cell=4.0)
    for tag, o_pt, right in (('B', (width, 0, -depth), (-1, 0, 0)), ('R', (width, 0, 0), (0, 0, -1)), ('L', (0, 0, -depth), (0, 0, 1))):
        w = WallFrame(o_pt, right)
        wall_panel(frame, DRESSED, w, width if tag == 'B' else depth, arcade_h, [], reveal=0.2)
    frame.quad('oak_dark', (0, arcade_h, 0), (width, arcade_h, 0), (width, arcade_h, -depth), (0, arcade_h, -depth), cell=3.0)
    # upper hall, jettied
    j = 0.55
    top = arcade_h + hall_h
    wins = [Opening(pitch * (k + 0.5) - 0.55, 1.2, pitch * (k + 0.5) + 0.55, 3.1) for k in range(bays)]
    fw = WallFrame((0, arcade_h, j), (1, 0, 0))
    timber_frame(frame, fw, width, hall_h, wins, stream.child('hall'), timber='oak_dark', plaster='plaster_cream', style='close')
    from openglcontext_towns.parts import window
    for o in wins:
        window(frame, fw, o, stream.child('w', int(o.s0)), frame_mat='oak_dark', glass='glass', shutter_mat='shutter_blue', shutters='open')
    sides: list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]] = [
        ('B', (width, arcade_h, -depth), (-1, 0, 0), width), ('R', (width, arcade_h, j), (0, 0, -1), depth + j),
        ('L', (0, arcade_h, -depth), (0, 0, 1), depth + j)]
    for tag, side_origin, side_right, length in sides:
        side_wall = WallFrame(side_origin, side_right)
        timber_frame(frame, side_wall, length, hall_h, [], stream.child(tag), timber='oak_dark', plaster='plaster_cream', style='panel')
    roof = gable_roof(frame, tile='roof_tile_brown', edge='roof_edge', x0=0.0, x1=width, z_back=-depth, z_front=j, y_eave=top,
                      ridge_axis='x', pitch=45, eave_over=0.7, gable_over=0.4, ridge_cap='roof_tile_brown_ridge', cell=0.6)
    for facing in (True, False):
        gable_infill(frame, plaster='plaster_cream', timber='oak_dark', x0=0.0, x1=width, z_back=-depth, z_front=j, y_eave=top,
                     ridge_axis='x', pitch=45, front=facing, stream=stream.child('hall-gable', int(facing)), framed=True)
    # bell turret on the ridge
    cx, cz = width / 2, -depth / 2 + j / 2
    ridge = top + roof['ridge']
    for sx in (-1, 1):
        for sz in (-1, 1):
            beam(frame, 'oak_dark', np.array([cx + sx * 0.8, ridge - 0.3, cz + sz * 0.8]), np.array([cx + sx * 0.8, ridge + 2.2, cz + sz * 0.8]), 0.18, 0.18, np.array([1.0, 0, 0]))
    prism(frame, 'gold', (cx, ridge + 0.9, cz), 0.5, 0.8, sides=8, radius_top=0.38)
    prism(frame, 'roof_slate', (cx, ridge + 2.2, cz), 1.25, 2.4, sides=8, radius_top=0.04)


#: A step's rise and tread, metres, and the width of a wall stair between its parapet and the wall.
STEP_RISE = 0.19
STEP_TREAD = 0.3
STAIR_WIDTH = 1.3
#: How deep the landing at the road's end is, metres, and the parapet's height above the treads and its thickness.
LANDING_DEPTH = 5.0
PARAPET_HEIGHT = 0.9
PARAPET_THICKNESS = 0.3


def _facing_quad(frame: Frame, material: str, points: list[np.ndarray], toward: np.ndarray, cell: float = 2.0,
                 u_axis: np.ndarray | None = None) -> None:
    """A quad wound so that its front is toward ``toward``; with ``u_axis`` its texture runs along that horizontal direction and up the wall."""
    if float(np.dot(cross(points[1] - points[0], points[3] - points[0]), toward)) < 0.0:
        points = [points[0], points[3], points[2], points[1]]
    extra = {} if u_axis is None else {'u_axis': tuple(float(v) for v in u_axis), 'v_up': (0.0, 1.0, 0.0)}
    frame.quad(material, *[tuple(float(v) for v in p) for p in points], cell=cell, **extra)


def wall_stair(frame: Frame, tip: np.ndarray, heading: np.ndarray, *, base: float, top: float, side: int = 1, clear: float = 2.0,
               thickness: float = 2.2, width: float = STAIR_WIDTH) -> None:
    """Steps up the inner face of the wall from where a road ends at it to the wall walk.

    ``tip`` is the point (x, z) on the wall's line the road was heading for and ``heading`` its unit direction toward the wall, so that
    the inner face stands ``thickness / 2`` back along ``-heading``. A landing of flagstones, ``clear`` metres either side of the road's
    line and one step above the ground, fills the road's end; a flight climbs along the face from beside the landing, ``side`` (1 or -1)
    choosing which way, from ``base`` at the foot to ``top``, the wall walk. Under each tread is a block of stone down to below the foot,
    and a parapet follows the flight's open side.
    """
    inward = -np.array([heading[0], 0.0, heading[1]])
    along = np.array([heading[1], 0.0, -heading[0]]) * side
    face = np.array([tip[0], 0.0, tip[1]]) + inward * (thickness / 2)
    steps = max(1, round((top - base) / STEP_RISE))
    rise = (top - base) / steps
    foot = base - 0.4
    start = face + along * clear
    depth_axis = cross(along, UP)
    # a box takes its axes right-handed: its depth runs inward when that axis does, and outward from the open side otherwise
    spans_inward = float(np.dot(depth_axis, inward)) > 0.0
    axes = np.stack([along, UP, depth_axis])
    for k in range(steps):
        y = base + rise * (k + 1)
        at = start + along * (k * STEP_TREAD)
        origin = at + (inward * 0.0 if spans_inward else inward * width) + UP * foot
        frame.box('stone_blocks', origin, axes, (STEP_TREAD, y - foot - 0.02, width), cell=3.0)
        a, b = at + UP * y, at + along * STEP_TREAD + UP * y
        _facing_quad(frame, 'stone_step', [a, b, b + inward * width, a + inward * width], UP, cell=1.2)
    # the landing, from the face to the road's end and across it
    lift = UP * (base + 0.12)
    _facing_quad(frame, 'flagstone', [face - along * clear + lift, face + along * clear + lift,
                                       face + along * clear + inward * LANDING_DEPTH + lift, face - along * clear + inward * LANDING_DEPTH + lift], UP)
    # the parapet along the flight's open side, as high above the treads as a hand rail, on the line of the open edge
    length = steps * STEP_TREAD
    outer = start + inward * width

    def point(s: float, thick: float, y: float) -> np.ndarray:
        return outer + along * s + inward * thick + UP * y

    def crest(s: float) -> float:
        return base + (top - base) * s / length + rise + PARAPET_HEIGHT

    ends = (0.0, length)
    t = PARAPET_THICKNESS
    _facing_quad(frame, 'stone_blocks', [point(ends[0], 0.0, foot), point(ends[1], 0.0, foot), point(ends[1], 0.0, crest(ends[1])),
                                         point(ends[0], 0.0, crest(ends[0]))], -inward, u_axis=along)
    _facing_quad(frame, 'stone_blocks', [point(ends[0], t, foot), point(ends[1], t, foot), point(ends[1], t, crest(ends[1])),
                                         point(ends[0], t, crest(ends[0]))], inward, u_axis=along)
    _facing_quad(frame, 'stone_blocks', [point(ends[0], 0.0, crest(ends[0])), point(ends[1], 0.0, crest(ends[1])),
                                         point(ends[1], t, crest(ends[1])), point(ends[0], t, crest(ends[0]))], UP, cell=1.0, u_axis=along)
    _facing_quad(frame, 'stone_blocks', [point(ends[0], 0.0, foot), point(ends[0], t, foot), point(ends[0], t, crest(ends[0])),
                                         point(ends[0], 0.0, crest(ends[0]))], -along)


# --- the timber palisade -----------------------------------------------------------------------------

#: How high the stakes of a palisade stand above the ground, metres.
PALISADE_HEIGHT = 3.8
#: Half the width of a palisade gate-house along the wall, metres: palisade runs stop at this distance from the gate's centre line.
PALISADE_GATE_HALF = 5.6
PASSAGE_WIDTH = 4.2                     # the gate-house passage between the towers
PASSAGE_CLEAR = 3.6                     # clear height of the passage up to the lintel and the bridge beams
GATE_TOWER = PALISADE_GATE_HALF - PASSAGE_WIDTH / 2    # the square plan of each gate tower, metres on a side
GATE_DECK = 4.8                         # the gate tower platforms
GATE_BRIDGE = 4.2                       # the wall-walk over the passage
GATE_EAVE = 7.1
WATCH_SIDE = 3.2                        # the plan of a watch tower, metres on a side
WATCH_DECK = 4.6
WALK_HEIGHT = 2.4                       # the wall-walk above the ground
WALK_WIDTH = 0.9
WALK_CLEARANCE = 2.0                     # the least height of anything under the wall-walk where a walker passes, a capsule 1.8 m tall and a margin
STAKE_SUNK = 0.4                        # how far each stake's foot goes into the ground
LOG = 'oak_weathered'
TIMBER = 'oak_dark'


def _box(frame: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, *,
         long_axis: int | None = None, faces: str = 'xXyYzZ') -> None:
    """An axis-aligned box over the local ranges ``x0..x1``, ``y0..y1``, ``z0..z1``."""
    frame.box(material, np.array([x0, y0, z0]), EYE, (x1 - x0, y1 - y0, z1 - z0), long_axis=long_axis, faces=faces)


def _slab(frame: Frame, material: str, origin: np.ndarray, u: np.ndarray, s: tuple[float, float], y: tuple[float, float],
          o: tuple[float, float], *, long_axis: int | None = 0, faces: str = 'xXyYzZ') -> None:
    """A box beside the line through ``origin`` along ``u``: ``s`` is the span along it, ``y`` the absolute heights and ``o`` the
    span to the right of the line (``cross(u, UP)``)."""
    right = cross(u, UP)
    corner = np.array([origin[0], y[0], origin[2]]) + u * s[0] + right * o[0]
    frame.box(material, corner, np.stack([u, UP, right]), (s[1] - s[0], y[1] - y[0], o[1] - o[0]), long_axis=long_axis, faces=faces)


def _stake(f: Frame, material: str, length: float, radius: float, lean: float, sides: int, tip: float, phase: float) -> None:
    """A log standing on the origin: ``sides`` flat faces tapering to 0.9 of ``radius``, ending in a point ``tip`` tall (or flat when
    ``tip`` is 0) and leaning ``lean`` metres toward +x at the top."""
    body = length - tip
    shift = lean * body / length
    top_radius = radius * 0.9
    angles = [phase + 2 * math.pi * k / sides for k in range(sides)]
    bottom = [(radius * math.cos(a), 0.0, radius * math.sin(a)) for a in angles]
    top = [(top_radius * math.cos(a) + shift, body, top_radius * math.sin(a)) for a in angles]
    apex = (lean, length, 0.0)
    for k in range(sides):
        j = (k + 1) % sides
        f.quad(material, bottom[j], bottom[k], top[k], top[j], cell=10.0)
        if tip > 0.0:
            f.polygon(material, [top[j], top[k], apex])
    if tip <= 0.0:
        f.polygon(material, top[::-1], u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))


def palisade_run(frame: Frame, a: np.ndarray, b: np.ndarray, base_a: float, base_b: float, *, height: float = PALISADE_HEIGHT,
                 walkway: bool = True, stream: Stream | None = None) -> None:
    """A straight run of palisade from ``a`` to ``b`` (x, z), standing on ground at ``base_a`` and ``base_b``.

    The ground is taken to rise linearly from one end to the other. The stakes are peeled logs 0.2 to 0.28 m across, set 0.25 m apart
    with their tops sharpened, ``height`` metres above the ground at the stake (varied by up to 0.25 m from ``stream``) and sunk 0.4 m
    into it. Two rails are lashed along the inside. With ``walkway`` a wall-walk 0.9 m wide runs 2.4 m above the ground on posts, with
    a plank rail at its inner edge.

    The inside is the left of ``a`` to ``b`` seen from above with +y up (the side ``cross(UP, b - a)`` points to), so a ring wound
    counter-clockwise seen from above has its village on the inside of every run.

    The wall-walk stands 2.4 m up and its posts and rail reach 3.45 m, so ``walkway`` is meant for ``height`` of 3.4 m or more.

    At detail 2 the stakes are plain tapered boxes 0.5 m wide, and the wall-walk has no posts.
    """
    along = np.array([b[0] - a[0], 0.0, b[1] - a[1]])
    length = float(np.linalg.norm(along))
    if length < 0.5:
        return
    if stream is None:
        stream = Stream('palisade', round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2), round(float(b[1]), 2))
    u = along / length
    inside = cross(UP, u)
    start = np.array([a[0], 0.0, a[1]])
    slope = (base_b - base_a) / length
    low = frame.detail >= 2

    def ground(s: float) -> float:
        return base_a + slope * s

    pitch = 0.5 if low else 0.25
    count = max(1, round(length / pitch))
    step = length / count
    yaw_along = math.atan2(-u[2], u[0])
    for k in range(count):
        s = (k + 0.5) * step
        stake_height = height + stream.uniform(-0.25, 0.25)
        radius = stream.choice((0.10, 0.14))
        lean = stream.choice((0.0, 0.05))
        material = stream.choice((LOG, 'oak_mid'), (3, 1))
        yaw = stream.uniform(0.0, 2 * math.pi)
        sway = stream.uniform(-0.03, 0.03)
        position = start + u * s + inside * sway
        position[1] = ground(s) - STAKE_SUNK
        key_length = round(stake_height + STAKE_SUNK, 1)
        if low:
            build = partial(_stake, material=material, length=key_length, radius=0.34, lean=0.0, sides=4, tip=0.0, phase=math.pi / 4)
            frame.part(('palisade-stake', frame.detail, material, key_length), build, position, yaw_along)
        else:
            sides = 8 if frame.detail == 0 else 6
            build = partial(_stake, material=material, length=key_length, radius=radius, lean=lean, sides=sides, tip=0.4, phase=0.0)
            frame.part(('palisade-stake', frame.detail, material, key_length, radius, lean), build, position, yaw)
    end = start + along
    for rail_height in (0.75, 1.9):
        beam(frame, TIMBER, start + inside * 0.2 + UP * (base_a + rail_height), end + inside * 0.2 + UP * (base_b + rail_height),
             0.13, 0.12, inside)
    if not walkway:
        return
    centre = 0.73
    beam(frame, LOG, start + inside * centre + UP * (base_a + WALK_HEIGHT - 0.05), end + inside * centre + UP * (base_b + WALK_HEIGHT - 0.05),
         WALK_WIDTH, 0.1, UP, both_sides=True)
    post_at = 1.2
    rail_x = post_at + 0.08 + 0.025
    for height_above, tall in ((0.45, 0.18), (0.95, 0.2)):
        beam(frame, LOG, start + inside * rail_x + UP * (base_a + WALK_HEIGHT + height_above),
             end + inside * rail_x + UP * (base_b + WALK_HEIGHT + height_above), tall, 0.05, inside, extend=0.08)
    if low:
        return
    stations = max(1, round(length / 3.0))
    for j in range(stations + 1):
        s = length * j / stations
        floor = ground(s)
        _slab(frame, TIMBER, start, u, (s - 0.08, s + 0.08), (floor - 0.3, floor + WALK_HEIGHT + 1.05), (-post_at - 0.08, -post_at + 0.08),
              long_axis=1)
        bearer = start + u * s + UP * (floor + WALK_HEIGHT - 0.2)
        beam(frame, TIMBER, bearer + inside * 0.2, bearer + inside * (post_at + 0.08), 0.12, 0.14, UP)
        if frame.detail == 0:
            # a knee under the bearer: all of it above WALK_CLEARANCE, so a walker passes under the wall-walk beside the posts
            beam(frame, TIMBER, start + u * s + inside * (post_at - 0.08) + UP * (floor + WALK_CLEARANCE + 0.04),
                 start + u * s + inside * 0.55 + UP * (floor + WALK_CLEARANCE + 0.24), 0.08, 0.08, u)


def _plank_rail(frame: Frame, p0: tuple[float, float], p1: tuple[float, float], y: float, gap: tuple[float, float] | None) -> None:
    """Two plank rails over the floor level ``y`` along the line from ``p0`` to ``p1`` (x, z), leaving out the distances in ``gap``."""
    along = np.array([p1[0] - p0[0], 0.0, p1[1] - p0[1]])
    length = float(np.linalg.norm(along))
    if length < 0.05:
        return
    u = along / length
    origin = np.array([p0[0], 0.0, p0[1]])
    spans = [(0.0, length)]
    if gap is not None:
        spans = [(lo, hi) for lo, hi in ((0.0, min(gap[0], length)), (max(gap[1], 0.0), length)) if hi - lo > 0.02]
    for lo, hi in spans:
        for rise, tall in ((0.45, 0.18), (0.92, 0.2)):
            _slab(frame, LOG, origin, u, (lo, hi), (y + rise, y + rise + tall), (-0.03, 0.03))


def _square_rails(frame: Frame, x0: float, x1: float, z0: float, z1: float, y: float,
                  gaps: dict[str, tuple[float, float]] | None = None) -> None:
    """Plank rails round the platform ``x0..x1``, ``z0..z1`` at floor level ``y``, inset 0.15 m.

    ``gaps`` names a side (``'zmin'``, ``'zmax'``, ``'xmin'``, ``'xmax'``) and the coordinate range along it left open.
    """
    gaps = gaps or {}
    i = 0.15
    sides = (('zmin', (x0 + i, z0 + i), (x1 - i, z0 + i), 0), ('xmax', (x1 - i, z0 + i), (x1 - i, z1 - i), 1),
             ('zmax', (x1 - i, z1 - i), (x0 + i, z1 - i), 0), ('xmin', (x0 + i, z1 - i), (x0 + i, z0 + i), 1))
    for name, p0, p1, axis in sides:
        gap = None
        if name in gaps:
            sign = 1.0 if p1[axis] > p0[axis] else -1.0
            d = sorted(((gaps[name][0] - p0[axis]) * sign, (gaps[name][1] - p0[axis]) * sign))
            gap = (d[0], d[1])
        _plank_rail(frame, p0, p1, y, gap)


def _ladder(frame: Frame, cx: float, z_face: float, outward: float, top: float) -> None:
    """A ladder up the face of a tower at ``z_face``, centred on ``cx``, standing out toward ``outward`` (+1 or -1 along z)."""
    near, far = sorted((z_face + outward * 0.1, z_face + outward * 0.18))
    for side in (-1.0, 1.0):
        _box(frame, TIMBER, cx + side * 0.24 - 0.03, cx + side * 0.24 + 0.03, -0.1, top, near, far, long_axis=1)
    if frame.detail >= 2:
        return
    mid = z_face + outward * 0.14
    for k in range(int((top - 0.4) / 0.3) + 1):
        y = 0.3 + 0.3 * k
        _box(frame, LOG, cx - 0.24, cx + 0.24, y - 0.025, y + 0.025, mid - 0.025, mid + 0.025, long_axis=0)


def palisade_tower(frame: Frame, x: float, z: float, base: float, *, stream: Stream | None = None, height: float = 6.0,
                   yaw: float = 0.0) -> None:
    """A square timber watch tower 3.2 m on a side, centred on ``x``, ``z`` with its foot at ``base``, turned ``yaw`` radians.

    Four corner posts rise to the roof eaves at ``height`` (at least 6.0 m is needed for headroom under it). Plank walls 1.2 m high
    close the foot and diagonal braces carry an open platform at 4.6 m with a plank rail. A hipped plank roof stands on the posts, a
    ladder climbs the +z side, and a lantern hangs from an iron arm. ``stream`` chooses between a signal brazier and a bundle of
    pikes on the platform.

    At detail 2 the tower keeps its posts, walls, platform, rail, roof and ladder rails.
    """
    if stream is None:
        stream = Stream('palisade-tower', round(float(x), 2), round(float(z), 2))
    g = Frame(frame.mesh, frame.point((x, base, z)), frame.yaw + yaw, frame.weathering, detail=frame.detail)
    half = WATCH_SIDE / 2
    eave = max(height, WATCH_DECK + 1.4)
    brazier = stream.chance(0.5)
    with g.active() if g.weathering is not None else _null():
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                _box(g, TIMBER, sx * (half - 0.15) - 0.15, sx * (half - 0.15) + 0.15, -STAKE_SUNK, eave,
                     sz * (half - 0.15) - 0.15, sz * (half - 0.15) + 0.15, long_axis=1)
        for sign in (-1.0, 1.0):
            near, far = sorted((sign * half, sign * (half - 0.1)))
            if g.detail == 0:
                for k in range(8):
                    lo = -half + 0.25 + k * (2 * half - 0.5) / 8
                    hi = lo + (2 * half - 0.5) / 8 - 0.015
                    _box(g, LOG, lo, hi, 0.0, 1.2, near, far, long_axis=1)
                    _box(g, LOG, near, far, 0.0, 1.2, lo, hi, long_axis=1)
            else:
                _box(g, LOG, -half + 0.25, half - 0.25, 0.0, 1.2, near, far, long_axis=1)
                _box(g, LOG, near, far, 0.0, 1.2, -half + 0.25, half - 0.25, long_axis=1)
        _box(g, LOG, -half, half, WATCH_DECK - 0.15, WATCH_DECK, -half, half, long_axis=0)
        _square_rails(g, -half, half, -half, half, WATCH_DECK, {'zmax': (-0.4, 0.4)})
        for sign in (-1.0, 1.0):
            _box(g, TIMBER, -half, half, WATCH_DECK - 0.35, WATCH_DECK - 0.15, sign * (half - 0.2) - 0.1, sign * (half - 0.2) + 0.1, long_axis=0)
            _box(g, TIMBER, -half, half, eave - 0.28, eave - 0.14, sign * (half - 0.15) - 0.07, sign * (half - 0.15) + 0.07, long_axis=0)
            _box(g, TIMBER, sign * (half - 0.15) - 0.07, sign * (half - 0.15) + 0.07, eave - 0.28, eave - 0.14, -half, half, long_axis=2)
        if g.detail < 2:
            for sign in (1.0, -1.0):
                outer = sign * (half + 0.05)
                beam(g, TIMBER, np.array([-1.3 * sign, 1.25, outer]), np.array([1.3 * sign, WATCH_DECK - 0.25, outer]), 0.14, 0.1,
                     np.array([0.0, 0.0, sign]))
                beam(g, TIMBER, np.array([outer, 1.25, 1.3 * sign]), np.array([outer, WATCH_DECK - 0.25, -1.3 * sign]), 0.14, 0.1,
                     np.array([sign, 0.0, 0.0]))
        gable_roof(g, tile='roof_planks', edge=TIMBER, x0=-half, x1=half, z_back=-half, z_front=half, y_eave=eave, ridge_axis='x',
                   pitch=40, eave_over=0.55, gable_over=0.55, thick=0.08, ridge_cap=None, cell=1.2, hip=True)
        _ladder(g, 0.0, half, 1.0, WATCH_DECK + 1.0)
        if g.detail >= 2:
            return
        # a lantern on an iron arm under the roof, hung clear of the rail
        arm = eave - 0.32
        _box(g, 'iron', -0.02, 0.02, arm, arm + 0.04, -half + 0.15, -1.0, long_axis=2)
        _box(g, 'iron', -0.01, 0.01, arm - 0.4, arm, -1.03, -1.0 + 0.01, long_axis=1)
        top = arm - 0.4
        _box(g, 'iron', -0.12, 0.12, top - 0.03, top, -1.12, -0.88)
        _box(g, 'lamp', -0.09, 0.09, top - 0.31, top - 0.03, -1.09, -0.91, long_axis=1)
        _box(g, 'iron', -0.12, 0.12, top - 0.34, top - 0.31, -1.12, -0.88)
        if brazier:
            for lx in (-0.16, 0.16):
                for lz in (-0.16, 0.16):
                    _box(g, 'iron', 1.0 + lx - 0.02, 1.0 + lx + 0.02, WATCH_DECK, WATCH_DECK + 0.42, -1.0 + lz - 0.02, -1.0 + lz + 0.02,
                         long_axis=1)
            prism(g, 'iron', (1.0, WATCH_DECK + 0.4, -1.0), 0.2, 0.2, sides=8, radius_top=0.3, cap=False)
            g.polygon('lamp', [(1.0 + 0.25 * math.cos(2 * math.pi * k / 8), WATCH_DECK + 0.56, -1.0 + 0.25 * math.sin(2 * math.pi * k / 8))
                               for k in range(8)][::-1], u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
        else:
            for k in range(4):
                px = -half + 0.35 + 0.12 * k
                _box(g, 'oak_mid', px - 0.02, px + 0.02, WATCH_DECK + 0.02, WATCH_DECK + 0.06, -1.0, 1.2 - 0.02 * k, long_axis=2)
                _box(g, 'iron', px - 0.025, px + 0.025, WATCH_DECK + 0.015, WATCH_DECK + 0.065, 1.2 - 0.02 * k, 1.42 - 0.02 * k)


def _gate_leaf(f: Frame, hand: float, width: float, height: float) -> None:
    """One gate leaf hinged at the origin of ``f`` and reaching along ``hand`` times +x: vertical planks, with iron straps, hinge
    eyes and a diagonal brace on the -z (village) face."""
    planks = 7 if f.detail < 2 else 1
    plank = width / planks
    for k in range(planks):
        lo, hi = sorted((hand * k * plank, hand * (k + 1) * plank))
        _box(f, 'door_oak', lo, hi, 0.05, height, -0.06, 0.06 if k % 2 == 0 else 0.045, long_axis=1)
    if f.detail >= 2:
        return
    reach = 0.9 * width
    for y in (0.45, 1.7, 2.95):
        lo, hi = sorted((0.0, hand * reach))
        _box(f, 'iron', lo, hi, y, y + 0.14, -0.1, -0.06, long_axis=0)
        _box(f, 'iron', -0.08, 0.08, y - 0.03, y + 0.17, -0.12, 0.0)
    beam(f, TIMBER, np.array([hand * 0.15, 0.6, -0.1]), np.array([hand * (width - 0.15), height - 0.5, -0.1]), 0.14, 0.05,
         np.array([0.0, 0.0, -1.0]))


def palisade_gate(frame: Frame, x: float, z: float, base: float, direction: np.ndarray, stream: Stream, *,
                  open_leaves: float = 0.0) -> None:
    """A timber gate-house in the gap of a palisade, centred on ``x``, ``z`` with its foot at ``base``.

    ``direction`` is the unit (x, z) vector from the gate toward the village centre. The wall runs across it, and the gate-house
    spans ``PALISADE_GATE_HALF`` metres each side of the centre line along the wall. Two log towers 3.5 m on a side with platforms at
    4.8 m and plank roofs flank a passage 4.2 m wide and 3.6 m clear, a wall-walk with a plank rail bridges the passage at 4.2 m, and
    a ladder climbs the village face of each tower. Two leaves of vertical planks close the passage on the line of the stakes, with
    iron straps and hinge eyes on the village face; ``open_leaves`` swings each leaf that many radians toward the village (0 is
    shut, up to a quarter turn). A drop bar leans against the right-hand tower inside the wall.

    At detail 2 the leaves are single planks with no ironwork, and the ladders have no rungs.
    """
    d = np.asarray(direction, dtype='f8')
    d = d / np.linalg.norm(d)
    g = Frame(frame.mesh, frame.point((x, base, z)), frame.yaw + math.atan2(-d[0], -d[1]), frame.weathering, detail=frame.detail)
    swing = min(max(float(open_leaves), 0.0), math.pi / 2)
    passage = PASSAGE_WIDTH / 2
    depth = GATE_TOWER / 2
    with g.active() if g.weathering is not None else _null():
        for sign in (-1.0, 1.0):
            x0, x1 = sorted((sign * passage, sign * PALISADE_GATE_HALF))
            for k in range(15):
                broad = 0.06 if k % 2 else 0.0
                material = stream.choice((TIMBER, LOG), (3, 1))
                _box(g, material, x0, x1, -STAKE_SUNK if k == 0 else k * 0.32, (k + 1) * 0.32, -depth - broad, depth + broad, long_axis=0)
            for cx in (x0 + 0.15, x1 - 0.15):
                for cz in (-depth + 0.15, depth - 0.15):
                    _box(g, TIMBER, cx - 0.15, cx + 0.15, GATE_DECK, GATE_EAVE, cz - 0.15, cz + 0.15, long_axis=1)
            bridge_side = 'xmin' if sign > 0 else 'xmax'
            ladder_x = sign * (passage + PALISADE_GATE_HALF) / 2
            _square_rails(g, x0, x1, -depth, depth, GATE_DECK,
                          {bridge_side: (-1.25, -0.15), 'zmin': (ladder_x - 0.4, ladder_x + 0.4)})
            for tie in (-depth, depth):
                _box(g, TIMBER, x0, x1, GATE_EAVE - 0.28, GATE_EAVE - 0.14, tie - 0.07, tie + 0.07, long_axis=0)
            gable_roof(g, tile='roof_planks', edge=TIMBER, x0=x0, x1=x1, z_back=-depth, z_front=depth, y_eave=GATE_EAVE,
                       ridge_axis='x', pitch=36, eave_over=0.5, gable_over=0.5, thick=0.1, ridge_cap=None, cell=1.2, hip=True)
            _ladder(g, ladder_x, -depth, -1.0, GATE_DECK + 1.0)
        # the walk over the passage, its rail, and the lintel the leaves close under
        deck = (-passage, passage)
        _box(g, LOG, deck[0], deck[1], GATE_BRIDGE - 0.2, GATE_BRIDGE, -1.2, -0.2, long_axis=0, faces='yYzZ')
        for z0 in (-1.15, -0.45):
            _box(g, TIMBER, deck[0], deck[1], PASSAGE_CLEAR + 0.1, GATE_BRIDGE - 0.2, z0 - 0.1, z0 + 0.1, long_axis=0, faces='yYzZ')
        _box(g, TIMBER, -passage - 0.05, passage + 0.05, PASSAGE_CLEAR, GATE_BRIDGE - 0.2, -0.15, 0.15, long_axis=0)
        _box(g, LOG, deck[0], deck[1], GATE_BRIDGE, GATE_BRIDGE + 1.0, -0.2, -0.12, long_axis=0, faces='yYzZ')
        for px in (-passage + 0.06, 0.0, passage - 0.06):
            _box(g, TIMBER, px - 0.06, px + 0.06, GATE_BRIDGE, GATE_BRIDGE + 1.1, -1.26, -1.14, long_axis=1)
        for rise, tall in ((0.45, 0.18), (0.92, 0.2)):
            _box(g, LOG, deck[0], deck[1], GATE_BRIDGE + rise, GATE_BRIDGE + rise + tall, -1.32, -1.26, long_axis=0, faces='yYzZ')
        for sign in (-1.0, 1.0):
            near, far = sorted((sign * passage, sign * (passage - 0.8)))
            _box(g, TIMBER, near, far, GATE_BRIDGE, GATE_BRIDGE + 0.3, -1.2, -0.2, long_axis=2)
        for sign, hand in ((-1.0, 1.0), (1.0, -1.0)):
            leaf = Frame(g.mesh, g.point((sign * passage, 0.0, 0.0)), g.yaw + hand * swing, None, detail=g.detail)
            _gate_leaf(leaf, hand, passage - 0.01, PASSAGE_CLEAR - 0.1)
        beam(g, TIMBER, np.array([passage + 0.4, 0.0, -depth - 0.5]), np.array([passage + 0.4, 3.2, -depth - 0.12]), 0.14, 0.14,
             np.array([1.0, 0.0, 0.0]))


def palisade_pieces(ring: np.ndarray, gate_index: int, gate_half: float, *, tower_every: float = 36.0,
                    piece: float = 8.0) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    """The palisade of a closed polygon ``ring`` (n, 2) of (x, z) with a gap for one gate: ``(pieces, towers)``.

    The gate stands at the midpoint of edge ``gate_index`` (from ``ring[gate_index]`` to the next vertex), and the wall is cut away
    ``gate_half`` metres along the ring on each side of it. ``pieces`` lists the straight ``(a, b)`` runs of at most ``piece`` metres
    in order from the end of the gap round to its start, each starting where the one before ended and no piece spanning a vertex.
    ``towers`` lists the (x, z) positions of watch towers: each vertex where the ring turns more than 30 degrees, and enough
    evenly spaced points between them that no two towers (or a tower and the gap) are more than ``tower_every`` metres apart along
    the ring. No tower stands within ``gate_half + 6`` metres of the gate.
    """
    pts = np.asarray(ring, dtype='f8')
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError('a ring is an (n, 2) array of at least three points, got %r' % (pts.shape,))
    count = len(pts)
    if not 0 <= gate_index < count:
        raise ValueError('gate_index %d is not an edge of a ring of %d points' % (gate_index, count))
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    perimeter = float(lengths.sum())
    if not (gate_half > 0.0 and 2 * gate_half < perimeter):
        raise ValueError('a gate of half-width %r does not fit a ring of perimeter %r' % (gate_half, perimeter))
    arcs = np.concatenate([[0.0], np.cumsum(lengths)])

    def point_at(s: float) -> np.ndarray:
        s = s % perimeter
        i = min(int(np.searchsorted(arcs, s, side='right')) - 1, count - 1)
        return pts[i] + edges[i] * ((s - arcs[i]) / lengths[i] if lengths[i] > 0.0 else 0.0)

    def vertex_arcs(lo: float, hi: float) -> list[tuple[float, int]]:
        found = [(float(arcs[i]) + lap * perimeter, i) for lap in range(3) for i in range(count)]
        return sorted((s, i) for s, i in found if lo + 1e-9 < s < hi - 1e-9)

    gate_arc = float(arcs[gate_index] + lengths[gate_index] / 2)
    gate_point = point_at(gate_arc)
    first, last = gate_arc + gate_half, gate_arc - gate_half + perimeter
    breaks = [first] + [s for s, _ in vertex_arcs(first, last)] + [last]
    marks: list[float] = [first]
    for s0, s1 in zip(breaks, breaks[1:]):
        parts = max(1, math.ceil((s1 - s0) / piece - 1e-9))
        marks.extend(s0 + (s1 - s0) * j / parts for j in range(1, parts + 1))
    points = [point_at(s) for s in marks]
    pieces = [(points[k], points[k + 1]) for k in range(len(points) - 1)]
    # towers: corners that turn more than 30 degrees, then evenly spaced ones between them
    zone = gate_half + 6.0
    lo, hi = gate_arc + zone, gate_arc - zone + perimeter
    anchors: list[tuple[float, bool]] = [(lo, False), (hi, False)]
    for s, i in vertex_arcs(lo, hi):
        before, after = edges[i - 1], edges[i]
        turn = math.degrees(math.atan2(before[0] * after[1] - before[1] * after[0], float(np.dot(before, after))))
        if abs(turn) > 30.0 + 1e-6:
            anchors.append((s, True))
    anchors.sort()
    candidates: list[float] = []
    for (s0, _), (s1, corner) in zip(anchors, anchors[1:]):
        extra = max(0, math.ceil((s1 - s0) / tower_every - 1e-9) - 1)
        candidates.extend(s0 + (s1 - s0) * j / (extra + 1) for j in range(1, extra + 1))
        if corner:
            candidates.append(s1)
    towers = [p for p in (point_at(s) for s in sorted(candidates)) if float(np.linalg.norm(p - gate_point)) >= zone] if hi > lo else []
    return pieces, towers
