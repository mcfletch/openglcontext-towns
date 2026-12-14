"""The town wall with its towers and gatehouses, a keep, and a town hall."""
from __future__ import annotations

import math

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

__all__ = ['CLOCK_GATE_HALF', 'GATEHOUSE_HALF', 'wall_run', 'wall_tower', 'gatehouse', 'clock_gate', 'keep', 'town_hall']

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
