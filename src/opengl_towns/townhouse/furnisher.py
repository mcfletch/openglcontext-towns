"""The moves of the furnisher: placing the library's furnishings on a floor plan without breaking its rules.

Everything is placed by one of a few moves: against a wall, in the open, hung on a wall, set on top of another piece, or
laid as a rug. A piece that stands on the floor is only placed where it

* lies inside its room and on no other piece,
* keeps off the doorways, the stair, the floor before the hearth and the swing of every door,
* leaves each window clear when it is taller than the sill,
* leaves a way from where a walker comes onto the storey to the stair, every doorway and the hearth, and
* can itself be walked up to.

A piece that cannot be placed is left out. The rules for each kind of room are in :mod:`~opengl_towns.townhouse.furnish`,
:mod:`~opengl_towns.townhouse.traderooms` and :mod:`~opengl_towns.townhouse.taverns`.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from opengl_towns.biography import BuildingSpec
from opengl_towns.rng import Stream
from opengl_towns.townhouse.floorplan import FloorPlan, Room, door_landing, door_zone, front_door_leaf
from opengl_towns.townhouse.footprints import footprint, size_of
from opengl_towns.townhouse.rect import Rect

__all__ = ['Placement', 'Light', 'Furnished', 'Floor', 'Furnisher', 'FIRE', 'CANDLE', 'DAYLIGHT', 'GAP', 'HUNG', 'INWARD']

FIRE = (1.0, 0.56, 0.26)
CANDLE = (1.0, 0.72, 0.42)
DAYLIGHT = (0.78, 0.85, 1.0)

#: How far a piece stands off the face of a wall: past the skirting.
GAP = 0.11
#: How far a thing hung on a wall stands off it: past the timbers.
HUNG = 0.075

#: The way into the room from each of its sides, and the turn that faces a piece that way.
INWARD = {'B': (0.0, 1.0, 0.0), 'F': (0.0, -1.0, math.pi), 'L': (1.0, 0.0, math.pi / 2), 'R': (-1.0, 0.0, -math.pi / 2)}


@dataclass(frozen=True)
class Placement:
    """A furnishing of the library, where it is put and in which room.

    ``how`` is ``floor`` for what a walker goes round, ``hung`` on a wall, ``top`` set on another piece, ``rug`` laid
    flat, and ``hearth`` in the fireplace.
    """

    name: str
    x: float
    y: float
    z: float
    yaw: float
    room: str
    scale: float = 1.0
    how: str = 'floor'

    @property
    def solid(self) -> bool:
        return self.how == 'floor'


@dataclass(frozen=True)
class Light:
    """A point light: where it is, its colour, its intensity in candela and how far it reaches."""

    x: float
    y: float
    z: float
    color: tuple[float, float, float]
    intensity: float
    range: float
    room: str


@dataclass(frozen=True)
class Furnished:
    """Everything the furnisher put in a house."""

    placements: tuple[Placement, ...]
    lights: tuple[Light, ...]


class Floor:
    """One storey as it fills up: what is taken, what must stay clear and what must stay reachable."""

    def __init__(self, plan: FloorPlan, index: int) -> None:
        self.plan = plan
        self.storey = plan.shell.storeys[index]
        self.grid = plan.grid(index)
        self.start = plan.entry(index)
        self.taken: list[Rect] = []
        stair, partition, hearth = plan.stair, plan.partition_on(index), plan.hearth
        keep = [door_zone(self.storey, a) for a in self.storey.apertures if a.kind != 'window' and a.kind != 'oriel']
        targets = [door_landing(self.storey, a) for a in self.storey.apertures if a.kind != 'window' and a.kind != 'oriel']
        if index == 0:
            leaf = front_door_leaf(plan.shell)
            if leaf is not None:
                keep.append(leaf)
        if stair is not None:
            keep += [stair.railed, stair.approach]
            targets += [stair.entry('up'), stair.entry('down')]
        if partition is not None:
            keep += [partition.doorway(0.6), partition.leaf()]
            middle = (partition.door[0] + partition.door[1]) / 2
            for side in (-0.55, 0.55):
                at = partition.at + side
                targets.append((at, middle) if partition.axis == 'x' else (middle, at))
        if hearth is not None:
            r = hearth.rect
            keep.append(r)
            if index == 0:
                keep.append(hearth.front)
                targets.append(hearth.front.centre)
        self.keep = keep
        reach = self.grid.reach(self.start)
        self.targets = [t for t in targets if reach.has(*t, within=0.15)]
        self.rooms = plan.rooms_on(index)

    @property
    def headroom(self) -> float:
        return self.storey.headroom


class Furnisher:
    """The moves, and what has been placed so far."""

    def __init__(self, plan: FloorPlan, spec: BuildingSpec, seed: int) -> None:
        self.plan = plan
        self.spec = spec
        self.stream = Stream(seed, 'townhouse-furnish', spec.id)
        self.floors = [Floor(plan, s.index) for s in plan.shell.storeys]
        self.placements: list[Placement] = []
        self.lights: list[Light] = []
        #: What hangs on each wall of each room: ``(room, side) -> [(lo, hi, bottom, top)]``.
        self.hangings: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}

    # -- the rules ----------------------------------------------------------------------------

    def _outside(self, room: Room, side: str) -> bool:
        """Whether the side of a room is an outside wall."""
        inner = self.plan.shell.storeys[room.storey].inner
        r = room.rect
        gap = {'F': inner.z1 - r.z1, 'B': r.z0 - inner.z0, 'L': r.x0 - inner.x0, 'R': inner.x1 - r.x1}[side]
        return gap < 0.05

    def _openings(self, room: Room, side: str) -> list[tuple[float, float, float, float]]:
        """The windows and doors of a side of a room as ``(lo, hi, bottom, top)``, heights above the floor."""
        floor = self.floors[room.storey]
        storey = floor.storey
        up = storey.floor - storey.base
        if self._outside(room, side):
            return [(a.lo, a.hi, a.sill - up, a.head - up) for a in storey.on(side)]
        p = self.plan.partition_on(room.storey)
        if p is not None and (p.axis == 'x') == (side in 'LR'):
            return [(p.door[0] - 0.12, p.door[1] + 0.12, 0.0, 9.0)]
        return []

    @staticmethod
    def _gap_to(room: Room, rect: Rect, side: str) -> float:
        r = room.rect
        return {'F': r.z1 - rect.z1, 'B': rect.z0 - r.z0, 'L': rect.x0 - r.x0, 'R': r.x1 - rect.x1}[side]

    @staticmethod
    def _along(rect: Rect, side: str) -> tuple[float, float]:
        return (rect.x0, rect.x1) if side in 'FB' else (rect.z0, rect.z1)

    def _fits(self, room: Room, rect: Rect, top: float, sill_slack: float = 0.1) -> bool:
        floor = self.floors[room.storey]
        if not room.rect.grown(-0.07).holds(rect) or top > floor.headroom - 0.02:
            return False
        if any(rect.overlaps(t, margin=0.03) for t in floor.taken) or any(rect.overlaps(k) for k in floor.keep):
            return False
        for side in 'FBLR':
            if self._gap_to(room, rect, side) > 0.3:
                continue
            lo, hi = self._along(rect, side)
            for a, b, bottom, _ in self._openings(room, side):
                if lo < b + 0.04 and hi > a - 0.04 and top > bottom + sill_slack:
                    return False
        grid = floor.grid.copy()
        grid.block(rect)
        reach = grid.reach(floor.start)
        if not all(reach.has(*t, within=0.15) for t in floor.targets):
            return False
        if any(reach.area(r.rect) < 0.8 for r in floor.rooms):
            return False
        return top < 0.3 or reach.area(rect.grown(0.55)) > 0.04

    # -- the moves ----------------------------------------------------------------------------

    def at(self, room: Room, name: str, x: float, z: float, yaw: float, scale: float = 1.0) -> Placement | None:
        """Stand a piece on the floor at exactly this place, if the rules allow it."""
        rect = footprint(name, x, z, yaw, scale)
        top = size_of(name, scale)[4]
        if not self._fits(room, rect, top):
            return None
        floor = self.floors[room.storey]
        floor.taken.append(rect)
        floor.grid.block(rect)
        return self.add(Placement(name, x, floor.storey.floor, z, yaw, room.id, scale))

    def add(self, p: Placement) -> Placement:
        self.placements.append(p)
        return p

    def sides(self, room: Room, key: str) -> list[str]:
        """The sides of a room, the ones with the least in the way of a tall piece first."""
        s = self.stream.child(room.id, key)
        return sorted('FBLR', key=lambda side: len(self._openings(room, side)) + s.child(side).uniform(0.0, 0.9))

    def against(self, room: Room, name: str, sides: Sequence[str] | None = None, *, where: str = 'corner',
                scale: float = 1.0) -> Placement | None:
        """Stand a piece with its back to a wall: ``where`` is ``corner`` for as near an end of the wall as it goes, ``middle``."""
        x0, x1, z0, _, _ = size_of(name, scale)
        r = room.rect
        for side in sides or self.sides(room, name):
            nx, nz, yaw = INWARD[side]
            lo, hi = (r.x0, r.x1) if side in 'FB' else (r.z0, r.z1)
            wide = x1 - x0
            count = int((hi - lo - wide - 2 * 0.08) / 0.12)
            if count < 0:
                continue
            spots = [lo + 0.08 + wide / 2 + (hi - lo - wide - 0.16) * k / max(count, 1) for k in range(count + 1)]
            mid = (lo + hi) / 2
            spots.sort(key=lambda s: abs(s - mid), reverse=where == 'corner')
            off = GAP - z0
            for s in spots:
                if side in 'FB':
                    x, z = s - (x0 + x1) / 2 * math.cos(yaw), (r.z0 if side == 'B' else r.z1) + nz * off
                else:
                    x, z = (r.x0 if side == 'L' else r.x1) + nx * off, s + (x0 + x1) / 2 * math.sin(yaw)
                found = self.at(room, name, x, z, yaw, scale)
                if found is not None:
                    return found
        return None

    def open(self, room: Room, name: str, near: tuple[float, float], yaws: Sequence[float] = (0.0,), *,
             around: float = 0.0, scale: float = 1.0) -> Placement | None:
        """Stand a piece in the open as near ``near`` as it goes, with ``around`` metres of floor about it for seats."""
        r = room.rect
        spots = [(r.x0 + 0.15 * i, r.z0 + 0.15 * k) for i in range(1, int(r.width / 0.15)) for k in range(1, int(r.depth / 0.15))]
        spots.sort(key=lambda p: math.dist(p, near))
        floor = self.floors[room.storey]
        for x, z in spots:
            for yaw in yaws:
                if around:
                    wide = footprint(name, x, z, yaw, scale).grown(around)
                    if not room.rect.holds(wide) or any(wide.overlaps(k) for k in floor.keep if k.area > 0.3) or \
                            any(wide.overlaps(t) for t in floor.taken):
                        continue
                found = self.at(room, name, x, z, yaw, scale)
                if found is not None:
                    return found
        return None

    def beside(self, base: Placement, room: Room, name: str, dx: float, dz: float, turn: float = 0.0,
               scale: float = 1.0) -> Placement | None:
        """Stand a piece ``(dx, dz)`` from ``base`` in the base's own frame, turned ``turn`` from it."""
        c, s = math.cos(base.yaw), math.sin(base.yaw)
        return self.at(room, name, base.x + dx * c + dz * s, base.z - dx * s + dz * c, base.yaw + turn, scale)

    def top(self, base: Placement, name: str, dx: float, dz: float, height: float, turn: float = 0.0) -> Placement:
        """Set a thing ``height`` above the floor on top of ``base``."""
        c, s = math.cos(base.yaw), math.sin(base.yaw)
        return self.add(Placement(name, base.x + dx * c + dz * s, base.y + height * base.scale, base.z - dx * s + dz * c,
                                   base.yaw + turn, base.room, how='top'))

    def hung(self, room: Room, name: str, bottom: float, sides: Sequence[str] | None = None, *,
             scale: float = 1.0) -> tuple[Placement, str] | None:
        """Hang a thing on a wall with its lowest point ``bottom`` above the floor; gives it and the side it is on."""
        x0, x1, z0, _, top = size_of(name, scale)
        low = size_of(name, scale)[4] * (0.232 if name.startswith('tapestry') else 0.0)
        floor = self.floors[room.storey]
        y = floor.storey.floor + bottom - low
        head = bottom - low + top
        if head > floor.storey.ceiling - floor.storey.floor - 0.1:
            return None
        r = room.rect
        wide = x1 - x0
        hearth, stair = self.plan.hearth, self.plan.stair
        for side in sides or self.sides(room, name + 'hung'):
            nx, nz, yaw = INWARD[side]
            lo, hi = (r.x0, r.x1) if side in 'FB' else (r.z0, r.z1)
            count = int((hi - lo - wide - 0.4) / 0.12)
            if count < 0:
                continue
            spots = [lo + 0.2 + wide / 2 + (hi - lo - wide - 0.4) * k / max(count, 1) for k in range(count + 1)]
            want = lo + (hi - lo) * self.stream.child(room.id, name, side).uniform(0.25, 0.75)
            spots.sort(key=lambda s: abs(s - want))
            blocked = [(a - 0.12, b + 0.12) for a, b, w0, w1 in self._openings(room, side) if w0 < head + 0.08 and w1 > bottom - 0.08]
            blocked += [(a - 0.08, b + 0.08) for a, b, w0, w1 in self.hangings.get((room.id, side), []) if w0 < head and w1 > bottom]
            for p in self.placements:
                if p.room == room.id and p.solid:
                    rect = footprint(p.name, p.x, p.z, p.yaw, p.scale)
                    if self._gap_to(room, rect, side) < 0.4 and size_of(p.name, p.scale)[4] > bottom - 0.08:
                        a, b = self._along(rect, side)
                        blocked.append((a - 0.06, b + 0.06))
            for solid, gap in ((hearth.rect if hearth is not None else None, 0.25), (stair.railed if stair is not None else None, 0.1)):
                if solid is not None and solid.overlaps(room.rect) and self._gap_to(room, solid, side) < 0.45:
                    a, b = self._along(solid, side)
                    blocked.append((a - gap, b + gap))
            for s in spots:
                a, b = s - wide / 2, s + wide / 2
                if any(a < q and b > p for p, q in blocked):
                    continue
                off = HUNG - z0
                if side in 'FB':
                    x, z = s, (r.z0 if side == 'B' else r.z1) + nz * off
                else:
                    x, z = (r.x0 if side == 'L' else r.x1) + nx * off, s
                self.hangings.setdefault((room.id, side), []).append((a, b, bottom, head))
                return self.add(Placement(name, x, y, z, yaw, room.id, scale, 'hung')), side
        return None

    def rug(self, room: Room, name: str, x: float, z: float, yaw: float = 0.0) -> Placement | None:
        """Lay a rug about ``(x, z)``, moved and shrunk to lie flat inside the room and clear of the stair and the fire."""
        floor = self.floors[room.storey]
        solid = [r for r in (self.plan.stair.railed if self.plan.stair else None, self.plan.hearth.rect if self.plan.hearth else None)
                 if r is not None]
        inside = room.rect.grown(-0.12)
        for scale in (1.0, 0.8, 0.62):
            rect = footprint(name, x, z, yaw, scale)
            if rect.width > inside.width or rect.depth > inside.depth:
                continue
            px = min(max(x, inside.x0 + rect.width / 2), inside.x1 - rect.width / 2)
            pz = min(max(z, inside.z0 + rect.depth / 2), inside.z1 - rect.depth / 2)
            rect = footprint(name, px, pz, yaw, scale)
            if any(rect.overlaps(s) for s in solid):
                continue
            return self.add(Placement(name, px, floor.storey.floor + 0.004, pz, yaw, room.id, scale, 'rug'))
        return None

    # -- lights -------------------------------------------------------------------------------

    def light(self, room: Room, x: float, y: float, z: float, color: tuple[float, float, float], intensity: float, reach: float) -> None:
        self.lights.append(Light(x, y, z, color, intensity, reach, room.id))

    def candle_on(self, base: Placement, room: Room, dx: float, dz: float, height: float) -> None:
        """A candle in its dish on top of ``base``, alight."""
        dish = self.top(base, 'candle_dish', dx, dz, height)
        self.light(room, dish.x, dish.y + 0.22, dish.z, CANDLE, 2.2, 4.0)

    def wall_candle(self, room: Room, sides: Sequence[str] | None = None) -> None:
        found = self.hung(room, 'candle_arm', 1.25, sides)
        if found is not None:
            p, side = found
            nx, nz, _ = INWARD[side]
            self.light(room, p.x + nx * 0.36, p.y + 0.5, p.z + nz * 0.36, CANDLE, 3.2, 5.0)

    def daylight(self, room: Room) -> None:
        """A cool light just inside the windows of the walls that have them."""
        floor = self.floors[room.storey]
        found: list[tuple[float, float, float, float]] = []
        for side in 'FBLR':
            if not self._outside(room, side):
                continue
            lo, hi = (room.rect.x0, room.rect.x1) if side in 'FB' else (room.rect.z0, room.rect.z1)
            here = [o for o in self._openings(room, side) if o[2] > 0.3 and lo < (o[0] + o[1]) / 2 < hi]
            if not here:
                continue
            s = sum((a + b) / 2 for a, b, _, _ in here) / len(here)
            height = (here[0][2] + here[0][3]) / 2
            nx, nz, _ = INWARD[side]
            r = room.rect
            x = s if side in 'FB' else (r.x0 if side == 'L' else r.x1) + nx * 0.45
            z = s if side in 'LR' else (r.z0 if side == 'B' else r.z1) + nz * 0.45
            found.append((float(len(here)), x, floor.storey.floor + height, z))
        for count, x, y, z in sorted(found, reverse=True)[:2]:
            self.light(room, x, y, z, DAYLIGHT, 3.0 + 1.5 * min(count, 3.0), 5.0)
