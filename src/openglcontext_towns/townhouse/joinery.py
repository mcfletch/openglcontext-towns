"""The built inside of one room: its floor, ceiling and beams, its timber-framed walls and windows, partition and fireplace.

Every function draws in the building's own coordinates (see :mod:`openglcontext_towns.townhouse.shell`) from a floor plan.
:func:`build_room` draws only what faces into its room, so each room is a mesh of its own that its own lights reach.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar
from openglcontext_towns.heroes.tavern.framing import RELIEF, timbered_face
from openglcontext_towns.heroes.trim import CORNICE, SKIRTING, corbel, line
from openglcontext_towns.parts import Opening, WallFrame, wall_panel
from openglcontext_towns.rng import Stream
from openglcontext_towns.townhouse.floorplan import DOORWAY, PARTITION, TRIM, FloorPlan, Partition, Room
from openglcontext_towns.townhouse.newel import Newel
from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.shell import WALL, Aperture, Storey
from openglcontext_towns.townhouse.stairs import FLOOR, REACH

__all__ = ['build_room', 'room_extent', 'floor_pieces', 'lips_of', 'inner_wall', 'DOOR_HEIGHT', 'GROUND_FLAGS']

#: The material of a ground floor, which the caller's library holds: flagstones larger than those of a yard.
GROUND_FLAGS = 'townhouse_flags'

#: The height of the doorway in a partition.
DOOR_HEIGHT = 1.98
#: How much larger than the outside's opening the inside's is cut, so the two linings do not lie in one plane.
EASE = 0.015
#: How far a doorway's plaster reveal reaches back from the room's face of the wall, which is short of its outer face.
DOOR_LINING = 0.14
#: The summer beam: its width, and its depth below the ceiling boards.
SUMMER = (0.22, 0.2)
#: A joist: its width and depth.
JOIST = (0.1, 0.12)
#: How far the trimmer round a stairwell hangs below the ceiling, and the least a walker on the first steps needs under it.
TRIMMER = 0.14
UNDER_TRIMMER = 1.9

UP = np.array([0.0, 1.0, 0.0])


def room_extent(plan: FloorPlan, room: Room) -> Rect:
    """The room's floor to the faces of the outside walls and the middle of its partition."""
    r = room.rect
    x0, z0, x1, z1 = r.x0, r.z0, r.x1, r.z1
    for p, side in plan.walls_of(room):
        if side == 'L':
            x0 = p.at
        elif side == 'R':
            x1 = p.at
        elif side == 'B':
            z0 = p.at
        else:
            z1 = p.at
    return Rect(x0, z0, x1, z1)


def _flat(frame: Frame, material: str, rect: Rect, y: float, up: bool = True, cell: float = 1.0) -> None:
    """A level face over ``rect`` at ``y``, looking up or down."""
    corners = [(rect.x0, y, rect.z1), (rect.x1, y, rect.z1), (rect.x1, y, rect.z0), (rect.x0, y, rect.z0)]
    if not up:
        corners.reverse()
    frame.quad(material, *corners, cell=cell)


def _box(frame: Frame, material: str, rect: Rect, y0: float, y1: float, long_axis: int = 0) -> None:
    """A box standing over ``rect`` from ``y0`` to ``y1``."""
    frame.box(material, (rect.x0, y0, rect.z0), np.eye(3), (rect.width, y1 - y0, rect.depth), long_axis=long_axis)


def _on_wall(frame: Frame, material: str, wall: WallFrame, s: tuple[float, float], t: tuple[float, float], d: tuple[float, float],
             long_axis: int = 0) -> None:
    """A box on a wall: from ``s[0]`` to ``s[1]`` along it, ``t`` up it and ``d`` out from it."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    frame.box(material, wall.at(s[0], t[0], d[0]), axes, (s[1] - s[0], t[1] - t[0], d[1] - d[0]), long_axis=long_axis)


def lips_of(plan: FloorPlan, storey: int) -> list[Rect]:
    """The strips of a storey's floor that reach into the stairwell."""
    stair = plan.stair
    if stair is None or storey == 0:
        return []
    floors = [s.floor for s in plan.shell.storeys]
    above = floors[storey + 1] - floors[storey] if storey + 1 < len(floors) else None
    return stair.lips(floors[storey] - floors[storey - 1], above)


def floor_pieces(plan: FloorPlan, room: Room) -> list[Rect]:
    """The floor of a room, with the stairwell cut out of an upper one."""
    extent = room_extent(plan, room)
    stair = plan.stair
    if stair is None or room.storey == 0:
        return [extent]
    lips = [clipped for lip in lips_of(plan, room.storey) if (clipped := lip.clipped(extent)) is not None]
    return extent.without(stair.rect) + lips


def inner_wall(storey: Storey, extent: Rect, side: str) -> tuple[WallFrame, float]:
    """The room's face of the outside wall ``side`` along ``extent``, facing into the room, and its length."""
    y, inner = storey.floor, storey.inner
    if side == 'F':
        return WallFrame((extent.x1, y, inner.z1), (-1, 0, 0)), extent.width
    if side == 'B':
        return WallFrame((extent.x0, y, inner.z0), (1, 0, 0)), extent.width
    if side == 'L':
        return WallFrame((inner.x0, y, extent.z1), (0, 0, -1)), extent.depth
    return WallFrame((inner.x1, y, extent.z0), (0, 0, 1)), extent.depth


def _along(storey: Storey, extent: Rect, side: str, a: Aperture) -> tuple[float, float]:
    """Where along :func:`inner_wall` an aperture lies."""
    if side == 'F':
        return extent.x1 - a.hi, extent.x1 - a.lo
    if side == 'B':
        return a.lo - extent.x0, a.hi - extent.x0
    if side == 'L':
        return extent.z1 - a.hi, extent.z1 - a.lo
    return a.lo - extent.z0, a.hi - extent.z0


def _outside_walls(storey: Storey, room: Room) -> str:
    inner, r = storey.inner, room.rect
    gaps = {'F': inner.z1 - r.z1, 'B': r.z0 - inner.z0, 'L': r.x0 - inner.x0, 'R': inner.x1 - r.x1}
    return ''.join(side for side in 'FBLR' if gaps[side] < 0.05)


def _walls(frame: Frame, plan: FloorPlan, spec: BuildingSpec, room: Room, stream: Stream, plaster: str) -> None:
    """The framed faces of the room's outside walls, each pierced where the outside is, with sills and leaded lights."""
    storey = plan.shell.storeys[room.storey]
    extent = room_extent(plan, room)
    height = storey.ceiling - storey.floor
    lift = storey.floor - storey.base
    for side in _outside_walls(storey, room):
        wall, length = inner_wall(storey, extent, side)
        found: list[tuple[Opening, Aperture, float, float]] = []
        for a in storey.on(side):
            if a.kind == 'oriel':
                continue
            s0, s1 = _along(storey, extent, side, a)
            if s0 < 0.0 or s1 > length:
                continue
            door = a.kind in ('door', 'arch_way', 'wing_door')
            # a doorway is cut a little below the floor, which leaves its foot to the outside's stone threshold
            t0 = -EASE if door else a.sill - lift - EASE
            t1 = min(a.head - lift + EASE, height - 0.02)
            found.append((Opening(s0 - EASE, t0, s1 + EASE, t1, 'door' if door else 'window'), a, s0, s1))
        openings = [o for o, _, _, _ in found]
        timbered_face(frame, wall, length, height, openings, stream.child(side), plaster=plaster, dado=None,
                      cornice=False, skirting=False, damage=False, door_reveal=DOOR_LINING)
        stairway = _beside_stair(plan, storey, extent, side)
        for start, end in _without(_clear_runs(length, openings), stairway):
            line(frame, 'oak_dark', wall.at(start, 0.0, RELIEF), wall.at(end, 0.0, RELIEF), SKIRTING, wall.normal)
        if all(o.t1 < height - 0.34 for o in openings):
            for start, end in _without([(0.0, length)], stairway):
                line(frame, 'oak_dark', wall.at(start, height, RELIEF), wall.at(end, height, RELIEF), CORNICE, wall.normal)
        for o, a, s0, s1 in found:
            if o.kind == 'window':
                flat = side == 'F' and (spec.house.facade != 'timber' or storey.index < spec.house.stone_storeys)
                _window(frame, wall, o, (s0, a.sill - lift, s1, a.head - lift), 0.15 if flat else 0.09)
            elif a.kind == 'door' and a != plan.shell.front_door:
                _closed_door(frame, wall, o)


def _closed_door(frame: Frame, wall: WallFrame, o: Opening) -> None:
    """The inner face of a door that stays shut: planks filling the opening, ledged and braced, with a latch."""
    left, right, top = o.s0 - 0.01, o.s1 + 0.01, o.t1 + 0.01
    planks = 5
    for k in range(planks):
        a, b = left + (right - left) * k / planks, left + (right - left) * (k + 1) / planks
        # proud of the wall's inner face, where the back of the outside's leaf lies
        _on_wall(frame, 'door_oak', wall, (a, b), (0.0, top), (-0.02, 0.012 - 0.004 * (k % 2)), 1)
    ledges = (0.24, top * 0.52, top - 0.3)
    for t in ledges:
        _on_wall(frame, 'oak_mid', wall, (left + 0.05, right - 0.05), (t, t + 0.11), (0.006, 0.034))
    for low, high in zip(ledges, ledges[1:]):
        bar(frame, 'oak_mid', wall.at(left + 0.1, low + 0.1, 0.02), wall.at(right - 0.1, high + 0.01, 0.02), 0.09, 0.022,
            up=wall.normal)
    _on_wall(frame, 'iron', wall, (right - 0.2, right - 0.06), (1.02, 1.07), (0.012, 0.05))


def _beside_stair(plan: FloorPlan, storey: Storey, extent: Rect, side: str) -> tuple[float, float] | None:
    """The stretch of a wall the stair runs against, along :func:`inner_wall`.

    Mouldings stand far enough into the room to catch a walker's shoulder on the way up, so none is run along it.
    """
    stair = plan.stair
    if stair is None:
        return None
    r, inner = stair.rect, storey.inner
    gap = {'F': inner.z1 - r.z1, 'B': r.z0 - inner.z0, 'L': r.x0 - inner.x0, 'R': inner.x1 - r.x1}[side]
    if gap > 0.45 or not r.overlaps(extent):
        return None
    lo, hi = (r.x0, r.x1) if side in 'FB' else (r.z0, r.z1)
    s0, s1 = _along(storey, extent, side, Aperture(side, lo, hi, 0.0, 0.0, 'door'))
    return s0 - 0.1, s1 + 0.1


def _clear_runs(length: float, openings: Sequence[Opening]) -> list[tuple[float, float]]:
    """The stretches of the foot of a wall that no doorway crosses."""
    runs, start = [], 0.0
    for o in sorted(openings, key=lambda o: o.s0):
        if o.t0 < 0.05:
            runs.append((start, o.s0 - 0.14))
            start = o.s1 + 0.14
    runs.append((start, length))
    return [(a, b) for a, b in runs if b - a > 0.05]


def _without(runs: Sequence[tuple[float, float]], gap: tuple[float, float] | None) -> list[tuple[float, float]]:
    """``runs`` with ``gap`` cut out of them."""
    if gap is None:
        return list(runs)
    cut = [piece for a, b in runs for piece in ((a, min(b, gap[0])), (max(a, gap[1]), b))]
    return [(a, b) for a, b in cut if b - a > 0.05]


def _window(frame: Frame, wall: WallFrame, o: Opening, glass: tuple[float, float, float, float], glazing: float) -> None:
    """A deep oak sill, and lead cames over the glass, which stands ``glazing`` inside the outer face of the wall."""
    _on_wall(frame, 'oak_mid', wall, (o.s0 - 0.07, o.s1 + 0.07), (o.t0 - 0.045, o.t0 + 0.004), (-0.17, TRIM))
    s0, t0, s1, t1 = glass
    d = glazing - WALL + 0.012
    pitch = 0.15
    # two families of diagonals, each cut off where it meets the frame
    for slope in (1.0, -1.0):
        span = (s1 - s0) + (t1 - t0)
        for k in range(1, int(span / pitch) + 1):
            c = k * pitch
            ends = []
            for s in (0.0, s1 - s0):
                t = c - s if slope > 0 else c - (s1 - s0 - s)
                if -1e-9 <= t <= t1 - t0 + 1e-9:
                    ends.append((s, t))
            for t in (0.0, t1 - t0):
                s = c - t if slope > 0 else (s1 - s0) - (c - t)
                if 1e-9 < s < s1 - s0 - 1e-9:
                    ends.append((s, t))
            if len(ends) == 2:
                a = wall.at(s0 + ends[0][0], t0 + ends[0][1], d)
                b = wall.at(s0 + ends[1][0], t0 + ends[1][1], d)
                bar(frame, 'lead', a, b, 0.011, 0.006, up=wall.normal)


def _partition_face(frame: Frame, plan: FloorPlan, room: Room, p: Partition, stream: Stream, plaster: str) -> None:
    """The room's side of the partition: plaster between timbers, the doorway framed, and the door where it swings in here."""
    storey = plan.shell.storeys[room.storey]
    height = storey.ceiling - storey.floor
    lesser = (room.rect.x1 < p.at) if p.axis == 'x' else (room.rect.z1 < p.at)
    side = -1 if lesser else 1
    y = storey.floor
    span = p.door or (p.lo, p.lo)
    if p.axis == 'x':
        wall = WallFrame((p.at, y, p.hi), (0, 0, -1)) if side > 0 else WallFrame((p.at, y, p.lo), (0, 0, 1))
        door = (p.hi - span[1], p.hi - span[0]) if side > 0 else (span[0] - p.lo, span[1] - p.lo)
    else:
        wall = WallFrame((p.lo, y, p.at), (1, 0, 0)) if side > 0 else WallFrame((p.hi, y, p.at), (-1, 0, 0))
        door = (span[0] - p.lo, span[1] - p.lo) if side > 0 else (p.hi - span[1], p.hi - span[0])
    length = p.hi - p.lo
    head = min(DOOR_HEIGHT, height - 0.16)
    skin, face = 0.04, PARTITION / 2
    doors = [Opening(door[0], 0.0, door[1], head, 'door')] if p.door is not None else []
    wall_panel(frame, plaster, wall, length, height, doors, inset=-skin, reveal=skin, door_reveal=skin)

    def timber(s: tuple[float, float], t: tuple[float, float], proud: float = face, long_axis: int = 0) -> None:
        _on_wall(frame, 'oak_dark', wall, s, t, (0.0, proud), long_axis)

    timber((0.0, length), (height - 0.13, height))
    for a, b in ((0.0, door[0]), (door[1], length)):
        if b - a < 0.05:
            continue
        timber((a, b), (0.0, 0.13))
        if b - a > 0.3:
            timber((a, b), (1.02, 1.12))
        count = int((b - a) / 0.95)
        for k in range(1, count + 1):
            s = a + (b - a) * k / (count + 1) + stream.child('stud', k, int(a * 10)).uniform(-0.05, 0.05)
            timber((s - 0.055, s + 0.055), (0.13, height - 0.13), face - 0.006, 1)
        if b - a > 1.0:
            rise = (1.02, 0.13) if stream.child('brace', int(a * 10)).chance(0.5) else (0.13, 1.02)
            bar(frame, 'oak_dark', wall.at(a + 0.1, rise[0], face - 0.03), wall.at(a + 0.8, rise[1], face - 0.03), 0.09, 0.035,
                up=wall.normal)
    timber((0.0, 0.11), (0.0, height), face + 0.004, 1)
    timber((length - 0.11, length), (0.0, height), face + 0.004, 1)
    if p.door is None:
        return
    # the jambs and lintel stand a little into the opening, so their faces cover the plaster's cut edge
    for jamb in ((door[0] - 0.12, door[0] + 0.008), (door[1] - 0.008, door[1] + 0.12)):
        timber(jamb, (0.0, height), face + 0.012, 1)
    timber((door[0] - 0.12, door[1] + 0.12), (head - 0.008, head + 0.15), face + 0.016)
    # a threshold board, over the plaster of the opening's foot
    _on_wall(frame, 'oak_mid', wall, (door[0], door[1]), (-0.012, 0.008), (0.0, face + 0.012))
    if side == p.swing:
        _door_leaf(frame, p, y, head)


def _door_leaf(frame: Frame, p: Partition, floor: float, head: float) -> None:
    """A plank door standing open, square to its wall, with iron straps and a ring."""
    leaf = p.leaf()
    along = (leaf.x0 + leaf.x1) / 2 if p.axis == 'z' else (leaf.z0 + leaf.z1) / 2
    start = p.at + p.swing * (PARTITION / 2 + 0.02)
    width = DOORWAY - 0.1
    end = start + p.swing * width
    lo, hi = sorted((start, end))

    def slab(material: str, u: tuple[float, float], t: tuple[float, float], half: float) -> None:
        rect = Rect(along - half, u[0], along + half, u[1]) if p.axis == 'z' else Rect(u[0], along - half, u[1], along + half)
        _box(frame, material, rect, floor + t[0], floor + t[1], 1)

    planks = 5
    for k in range(planks):
        a = lo + (hi - lo) * k / planks
        slab('oak_weathered' if k % 2 else 'oak_mid', (a, a + (hi - lo) / planks), (0.015, head - 0.02), 0.02 + 0.004 * (k % 2))
    for t in (0.22, head * 0.52, head - 0.28):
        slab('iron', (lo + 0.02, hi - 0.05) if p.swing > 0 else (lo + 0.05, hi - 0.02), (t, t + 0.055), 0.03)
    near_end = (hi - 0.14, hi - 0.09) if p.swing > 0 else (lo + 0.09, lo + 0.14)
    slab('iron', near_end, (1.0, 1.1), 0.042)


def _joist_well(plan: FloorPlan, storey: int) -> Rect:
    """The part of a ceiling that no joist or trimmer crosses.

    That is the stairwell, and, where the first steps of the stair are so high under the ceiling that a walker on them would
    meet a timber behind, the floor before it as far as the walker reaches back.
    """
    stair = plan.stair
    assert stair is not None
    if isinstance(stair, Newel):
        return stair.rect
    below = plan.shell.storeys[storey]
    flights = stair.flights(plan.shell.storeys[storey + 1].floor - below.floor)
    first = max((t.top for t in flights.up if t.u0 < REACH), default=0.0)
    if below.ceiling - below.floor - TRIMMER - first >= UNDER_TRIMMER:
        return stair.rect
    return stair.rect_of(-REACH, stair.length, 0.0, stair.shape.width)


def _ceiling(frame: Frame, plan: FloorPlan, room: Room, stream: Stream) -> None:
    """Boards, joists, one great beam across the room on corbels, a trimmer round the stairwell and the underside of
    the floor that reaches into it from above."""
    storey = plan.shell.storeys[room.storey]
    extent = room_extent(plan, room)
    y = storey.ceiling
    stair = plan.stair
    hole = stair.rect if stair is not None and room.storey + 1 < len(plan.shell.storeys) else None
    well = _joist_well(plan, room.storey) if hole is not None else None
    for piece in extent.without(hole) if hole is not None else [extent]:
        _flat(frame, 'oak_weathered', piece, y, up=False)
    # the great beam spans the shorter way and the joists rest on it
    spans_z = extent.width >= extent.depth
    lo, hi = (extent.x0, extent.x1) if spans_z else (extent.z0, extent.z1)
    across = (extent.z0, extent.z1) if spans_z else (extent.x0, extent.x1)
    beam_at = None
    for share in (0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74, 0.18, 0.82):
        c = lo + (hi - lo) * share
        strip = Rect(c - 0.2, across[0], c + 0.2, across[1]) if spans_z else Rect(across[0], c - 0.2, across[1], c + 0.2)
        if stair is not None and strip.overlaps((well or stair.rect).grown(0.1)):
            continue
        beam_at = c
        break
    bottom = y - SUMMER[1]
    if beam_at is not None and hi - lo > 2.2:
        half = SUMMER[0] / 2
        beam = Rect(beam_at - half, across[0], beam_at + half, across[1]) if spans_z else \
            Rect(across[0], beam_at - half, across[1], beam_at + half)
        _box(frame, 'oak_dark', beam, bottom, y, 2 if spans_z else 0)
        for end, way in ((across[0], 1.0), (across[1], -1.0)):
            if spans_z:
                at, toward, wall_side = (beam_at, bottom, end + way * 0.06), (0.0, 0.0, way), 'B' if way > 0 else 'F'
            else:
                at, toward, wall_side = (end + way * 0.06, bottom, beam_at), (way, 0.0, 0.0), 'L' if way > 0 else 'R'
            if any(a.lo - 0.2 < beam_at < a.hi + 0.2 and a.head - (storey.floor - storey.base) > bottom - storey.floor - 0.34
                   for a in storey.on(wall_side)):
                continue
            corbel(frame, 'oak_dark', at, toward, 0.18, 0.3, 0.26)
    count = max(2, int(round((across[1] - across[0]) / 0.5)))
    width, deep = JOIST
    for k in range(count + 1):
        c = across[0] + 0.08 + (across[1] - across[0] - 0.16) * k / count
        run = Rect(lo, c - width / 2, hi, c + width / 2) if spans_z else Rect(c - width / 2, lo, c + width / 2, hi)
        for piece in run.without(well) if well is not None else [run]:
            if piece.width > 0.05 and piece.depth > 0.05:
                _box(frame, 'oak_mid', piece, y - deep, y, 0 if spans_z else 2)
    if hole is not None and well is not None:
        # a trimmer round the stairwell, outside the hole, closing the thickness of the floor and carrying the joists
        over = plan.shell.storeys[room.storey + 1].floor - 0.01
        rim = 0.07
        for edge in (Rect(well.x0 - rim, well.z0 - rim, well.x0, well.z1 + rim), Rect(well.x1, well.z0 - rim, well.x1 + rim, well.z1 + rim),
                     Rect(well.x0, well.z0 - rim, well.x1, well.z0), Rect(well.x0, well.z1, well.x1, well.z1 + rim)):
            if (trimmer := edge.clipped(extent)) is not None:
                _box(frame, 'oak_dark', trimmer, y - TRIMMER, over, 0 if edge.width > edge.depth else 2)
        floor = over + 0.01
        for lip in lips_of(plan, room.storey + 1):
            if (soffit := lip.clipped(extent)) is not None:
                _box(frame, 'oak_weathered', soffit, floor - FLOOR, floor - 0.008, 0 if spans_z else 2)


def _floor(frame: Frame, plan: FloorPlan, room: Room, material: str | None) -> None:
    """The boards or flags of a room, to the walls' inner faces: a doorway's threshold is the stone of the outside.

    ``material`` is the floor's own material where it is not the usual flags of a ground floor or boards of an upper one.
    """
    storey = plan.shell.storeys[room.storey]
    material = material or (GROUND_FLAGS if room.storey == 0 else 'floor_worn')
    for piece in floor_pieces(plan, room):
        _flat(frame, material, piece, storey.floor)


def _fireplace(frame: Frame, plan: FloorPlan, room: Room, stream: Stream, plaster: str) -> None:
    """The hearth on the ground floor with its hood, or the chimney breast passing up through a room above."""
    hearth = plan.hearth
    if hearth is None or not hearth.rect.overlaps(room.rect):
        return
    storey = plan.shell.storeys[room.storey]
    inner = storey.inner
    height = storey.ceiling - storey.floor
    width = hearth.width
    if hearth.side == 'L':
        wall = WallFrame((inner.x0, storey.floor, hearth.z + width / 2), (0, 0, -1))
    else:
        wall = WallFrame((inner.x1, storey.floor, hearth.z - width / 2), (0, 0, 1))
    breast = (width * 0.13, width * 0.87)
    if room.storey > 0:
        _on_wall(frame, plaster, wall, breast, (0.0, height), (0.0, 0.38), 1)
        for s in (breast[0], breast[1] - 0.12):
            _on_wall(frame, 'oak_dark', wall, (s - 0.008, s + 0.128), (0.0, height), (0.28, 0.4), 1)
        _on_wall(frame, 'oak_dark', wall, (breast[0] - 0.03, breast[1] + 0.03), (1.25, 1.33), (0.3, 0.46))
        _on_wall(frame, 'oak_dark', wall, (breast[0], breast[1]), (0.0, 0.14), (0.36, 0.41))
        return
    deep = hearth.depth
    _on_wall(frame, 'stone_step', wall, (-0.05, width + 0.05), (-0.02, 0.07), (0.0, deep + 0.14))
    _on_wall(frame, 'fieldstone_sooted', wall, (0.2, width - 0.2), (0.07, 1.32), (0.0, 0.085))
    for jamb in ((0.0, 0.22), (width - 0.22, width)):
        _on_wall(frame, 'stone_blocks', wall, jamb, (0.07, 1.32), (0.0, deep), 1)
        _on_wall(frame, 'stone_step', wall, (jamb[0] - 0.03, jamb[1] + 0.03), (0.07, 0.24), (0.0, deep + 0.03))
        _on_wall(frame, 'stone_step', wall, (jamb[0] - 0.03, jamb[1] + 0.03), (1.2, 1.32), (0.0, deep + 0.03))
    _on_wall(frame, 'oak_dark', wall, (-0.07, width + 0.07), (1.32, 1.54), (0.0, deep + 0.05))
    _on_wall(frame, 'oak_mid', wall, (-0.11, width + 0.11), (1.54, 1.59), (0.0, deep + 0.11))
    # the hood: narrowing from the mantel to the breast at the ceiling
    low, high = 1.59, height
    lower = [(0.06, low, 0.0), (0.06, low, deep - 0.05), (width - 0.06, low, deep - 0.05), (width - 0.06, low, 0.0)]
    upper = [(breast[0], high, 0.0), (breast[0], high, 0.38), (breast[1], high, 0.38), (breast[1], high, 0.0)]
    for k in range(3):
        quad = [wall.at(*lower[k]), wall.at(*lower[k + 1]), wall.at(*upper[k + 1]), wall.at(*upper[k])]
        outward = [-wall.right, wall.normal, wall.right][k]
        if float(np.dot(np.cross(quad[1] - quad[0], quad[3] - quad[0]), outward)) < 0:
            quad.reverse()
        frame.quad(plaster, *quad, cell=0.6)
    for s0, s1 in ((0.06, breast[0]), (width - 0.06, breast[1])):
        bar(frame, 'oak_dark', wall.at(s0, low, deep - 0.05), wall.at(s1, high, 0.38), 0.07, 0.05, up=wall.normal)
    # the fire: logs across the dogs, embers under them and flames between
    mid = width / 2
    for k, (d, t, tilt) in enumerate(((0.3, 0.3, 0.03), (0.44, 0.3, -0.04), (0.37, 0.4, 0.07))):
        half = 0.3 - 0.03 * k
        bar(frame, 'oak_dark', wall.at(mid - half, t - tilt, d), wall.at(mid + half, t + tilt, d), 0.1, 0.1, bevel=0.025)
    _on_wall(frame, 'tavern_ember', wall, (mid - 0.3, mid + 0.3), (0.07, 0.1), (0.2, 0.54))
    flames = stream.child('flames')
    for k in range(9):
        one = flames.child(k)
        _flame(frame, wall.at(mid + one.uniform(-0.24, 0.24), 0.2 + one.uniform(0.0, 0.18), 0.37 + one.uniform(-0.1, 0.1)),
               one.uniform(0.025, 0.05), one.uniform(0.13, 0.3), one.uniform(0.0, math.pi))


def _flame(frame: Frame, foot: np.ndarray, radius: float, height: float, turn: float) -> None:
    """A tongue of flame: a thin leaning cone of the glowing material."""
    tip = foot + np.array([math.cos(turn) * radius * 0.8, height, math.sin(turn) * radius * 0.8])
    sides = 5
    ring = [foot + np.array([math.cos(turn + 2 * math.pi * k / sides) * radius, 0.0, math.sin(turn + 2 * math.pi * k / sides) * radius])
            for k in range(sides)]
    belly = [p + np.array([(p[0] - foot[0]) * 0.35, height * 0.3, (p[2] - foot[2]) * 0.35]) for p in ring]
    for k in range(sides):
        j = (k + 1) % sides
        frame.quad('flame', ring[j], ring[k], belly[k], belly[j])
        frame.polygon('flame', [belly[j], belly[k], tip])


def build_room(frame: Frame, plan: FloorPlan, spec: BuildingSpec, room: Room, stream: Stream, plaster: str, *,
               floor: str | None = None, fireplace: bool = True) -> None:
    """Draw everything of ``room`` that is part of the building.

    ``floor`` is a material for its floor in place of the usual one; ``fireplace`` False leaves the ground floor's fireplace
    undrawn, where a forge or an oven stands in its place.
    """
    s = stream.child(room.id)
    # a carriage passage is cobbled, level with the floors either side of it, and has its ceiling from the outside; the walls beside
    # it are partitions
    if room.kind == 'passage':
        _floor(frame, plan, room, 'cobble_warm')
    else:
        _floor(frame, plan, room, floor)
        _ceiling(frame, plan, room, s.child('ceiling'))
        _walls(frame, plan, spec, room, s.child('walls'), plaster)
    for k, (p, _) in enumerate(plan.walls_of(room)):
        _partition_face(frame, plan, room, p, s.child('partition', k), plaster)
    if room.kind != 'passage' and (fireplace or room.storey > 0):
        _fireplace(frame, plan, room, s.child('fire'), plaster)
