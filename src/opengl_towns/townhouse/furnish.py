"""The furnisher: rules for each kind of room, placing the library's furnishings on a floor plan.

Everything is placed by one of a few moves: against a wall, in the open, hung on a wall, set on top of another piece, or
laid as a rug. A piece that stands on the floor is only placed where it

* lies inside its room and on no other piece,
* keeps off the doorways, the stair, the floor before the hearth and the swing of every door,
* leaves each window clear when it is taller than the sill,
* leaves a way from where a walker comes onto the storey to the stair, every doorway and the hearth, and
* can itself be walked up to.

A piece that cannot be placed is left out. :func:`furnish` gives the same house the same furniture every time.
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
from opengl_towns.townhouse.walkgrid import WalkGrid

__all__ = ['Placement', 'Light', 'Furnished', 'furnish', 'furnished_grid', 'FIRE', 'CANDLE', 'DAYLIGHT']

FIRE = (1.0, 0.56, 0.26)
CANDLE = (1.0, 0.72, 0.42)
DAYLIGHT = (0.78, 0.85, 1.0)

#: How far a piece stands off the face of a wall: past the skirting.
GAP = 0.11
#: How far a thing hung on a wall stands off it: past the timbers.
HUNG = 0.075

#: The way into the room from each of its sides, and the turn that faces a piece that way.
_INWARD = {'B': (0.0, 1.0, 0.0), 'F': (0.0, -1.0, math.pi), 'L': (1.0, 0.0, math.pi / 2), 'R': (-1.0, 0.0, -math.pi / 2)}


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


class _Floor:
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


class _Furnisher:
    """The moves, and what has been placed so far."""

    def __init__(self, plan: FloorPlan, spec: BuildingSpec, seed: int) -> None:
        self.plan = plan
        self.spec = spec
        self.stream = Stream(seed, 'townhouse-furnish', spec.id)
        self.floors = [_Floor(plan, s.index) for s in plan.shell.storeys]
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
        return self._add(Placement(name, x, floor.storey.floor, z, yaw, room.id, scale))

    def _add(self, p: Placement) -> Placement:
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
            nx, nz, yaw = _INWARD[side]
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
        return self._add(Placement(name, base.x + dx * c + dz * s, base.y + height * base.scale, base.z - dx * s + dz * c,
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
            nx, nz, yaw = _INWARD[side]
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
                return self._add(Placement(name, x, y, z, yaw, room.id, scale, 'hung')), side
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
            return self._add(Placement(name, px, floor.storey.floor + 0.004, pz, yaw, room.id, scale, 'rug'))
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
            nx, nz, _ = _INWARD[side]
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
            nx, nz, _ = _INWARD[side]
            r = room.rect
            x = s if side in 'FB' else (r.x0 if side == 'L' else r.x1) + nx * 0.45
            z = s if side in 'LR' else (r.z0 if side == 'B' else r.z1) + nz * 0.45
            found.append((float(len(here)), x, floor.storey.floor + height, z))
        for count, x, y, z in sorted(found, reverse=True)[:2]:
            self.light(room, x, y, z, DAYLIGHT, 3.0 + 1.5 * min(count, 3.0), 5.0)


def _centre(room: Room, dx: float = 0.0, dz: float = 0.0) -> tuple[float, float]:
    x, z = room.rect.centre
    return x + dx, z + dz


# -- the rooms --------------------------------------------------------------------------------


def _hearth_gear(f: _Furnisher, room: Room) -> None:
    """The iron in the fireplace, the fire's light, and what stands beside it."""
    hearth = f.plan.hearth
    if hearth is None or not hearth.rect.overlaps(room.rect):
        return
    floor = f.floors[room.storey].storey.floor
    nx, _, yaw = _INWARD[hearth.side]
    wall = hearth.rect.x0 if hearth.side == 'L' else hearth.rect.x1
    if room.storey == 0:
        back = min(0.7, (hearth.width - 0.55) / 1.5)
        f._add(Placement('fireback', wall + nx * 0.092, floor + 0.07, hearth.z, yaw, room.id, back, 'hearth'))
        dogs = min(0.66, (hearth.width - 0.6) / 1.3)
        f._add(Placement('firedogs', wall + nx * (0.16 + 0.29 * dogs), floor + 0.07, hearth.z, yaw, room.id, dogs, 'hearth'))
        f.light(room, wall + nx * (hearth.depth - 0.12), floor + 0.55, hearth.z, FIRE, 11.0, 6.5)
    beside = (hearth.side,)
    if room.storey == 0:
        f.against(room, 'log_stack', beside, where='middle')
        f.against(room, 'fire_irons', beside, where='middle')


def _table(f: _Furnisher, room: Room, near: tuple[float, float], *, long: bool) -> Placement | None:
    """A table with its seats: a trestle and benches where there is room, a round table and stools where there is less."""
    wide = room.rect.width >= room.rect.depth
    turns = (0.0, math.pi / 2) if wide else (math.pi / 2, 0.0)
    if long:
        table = f.open(room, 'trestle_table', near, turns, around=0.45)
        if table is not None:
            for side in (-1, 1):
                f.beside(table, room, 'bench', 0.0, side * 0.62, 0.0, 0.9)
            return table
    table = f.open(room, 'round_table', near, around=0.35) or f.open(room, 'round_table', near)
    if table is not None:
        for angle in (0.3, 2.5, 4.4):
            f.at(room, 'stool', table.x + math.cos(angle) * 0.72, table.z + math.sin(angle) * 0.72, angle)
    return table


def _lay(f: _Furnisher, room: Room, table: Placement) -> None:
    """Bread, plates and drink on a table, and a candle."""
    if table.name == 'trestle_table':
        f.top(table, 'bread_board', -0.55, 0.02, 0.785, 0.2)
        f.top(table, 'trenchers', 0.2, 0.12, 0.785)
        f.top(table, 'tankards', 0.75, -0.05, 0.785, -0.4)
        f.candle_on(table, room, -0.1, -0.18, 0.785)
    else:
        f.top(table, 'tankards', 0.14, 0.1, 0.742, 0.8)
        f.candle_on(table, room, -0.18, -0.12, 0.742)


def _kitchen(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    f.against(room, 'dish_dresser', where='corner')
    table = _table(f, room, _centre(room, -0.4, 0.1), long=room.rect.area >= 15.0)
    if table is not None:
        _lay(f, room, table)
    work = f.against(room, 'prep_table', where='middle')
    if work is not None:
        f.top(work, 'bread_basket', 0.35, 0.0, 0.9)
    hearth = f.plan.hearth
    if hearth is not None and hearth.rect.overlaps(room.rect) and room.storey == 0:
        nx, _, _ = _INWARD[hearth.side]
        front = hearth.rect.x1 if hearth.side == 'L' else hearth.rect.x0
        for dz in (hearth.width / 2 + 0.35, -hearth.width / 2 - 0.35):
            x, z = front + nx * 0.55, hearth.z + dz
            # turned toward the fire
            if f.at(room, 'armchair', x, z, math.atan2(hearth.rect.centre[0] - x, hearth.z - z)) is not None:
                break
        f.rug(room, 'rug_rag', front + nx * 0.75, hearth.z, math.pi / 2)
    f.against(room, 'barrel_big')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)
    f.wall_candle(room)


def _hall(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    f.rug(room, 'rug_woven', *_centre(room))
    table = _table(f, room, _centre(room), long=room.rect.area >= 13.0)
    if table is not None:
        _lay(f, room, table)
    f.against(room, 'settle', where='middle')
    f.against(room, 'chest', where='middle')
    f.against(room, 'dish_dresser')
    f.hung(room, 'tapestry_hunt', 0.7, scale=0.65)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)
    f.wall_candle(room)


def _store(f: _Furnisher, room: Room) -> None:
    f.against(room, 'cask_rack', where='middle')
    for _ in range(3):
        f.against(room, 'barrel_big')
    f.against(room, 'bottle_rack', where='middle')
    chest = f.against(room, 'chest', where='middle')
    if chest is not None:
        f.candle_on(chest, room, 0.3, 0.0, 0.57)
    f.against(room, 'keg_on_cradle')
    f.against(room, 'log_stack')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _workroom(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    bench = f.against(room, 'prep_table', where='middle')
    if bench is not None:
        f.candle_on(bench, room, 0.55, -0.1, 0.9)
        f.beside(bench, room, 'stool', -0.2, 0.75)
    f.against(room, 'washing_trough', where='middle')
    f.against(room, 'chest', where='middle')
    f.against(room, 'barrel_big')
    f.against(room, 'barrel_big')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _shop(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    # a counter across the room, goods on it, and shelves of stock behind
    counter = f.open(room, 'trestle_table', _centre(room, 0.0, -0.2), (0.0, math.pi / 2), around=0.2) \
        or f.open(room, 'prep_table', _centre(room), (0.0, math.pi / 2))
    if counter is not None:
        height = 0.785 if counter.name == 'trestle_table' else 0.9
        f.top(counter, 'bread_basket', -0.6, 0.0, height)
        f.top(counter, 'bread_basket', -0.1, 0.05, height, 0.7)
        f.candle_on(counter, room, 0.6, 0.0, height)
        f.beside(counter, room, 'stool', 0.2, -0.75)
    f.against(room, 'dish_dresser', where='middle')
    f.against(room, 'bookcase_curios', where='middle', scale=0.9)
    f.against(room, 'bottle_rack')
    f.against(room, 'barrel_big')
    f.against(room, 'barrel_big')
    f.against(room, 'chest')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)
    f.wall_candle(room)


def _solar(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    x, z = _centre(room, -0.2, 0.3)
    f.rug(room, 'rug_woven', x, z, 0.0 if room.rect.width >= room.rect.depth else math.pi / 2)
    table = f.open(room, 'round_table', (x, z), around=0.4) or f.open(room, 'round_table', (x, z))
    if table is not None:
        f.candle_on(table, room, 0.0, 0.0, 0.742)
        f.top(table, 'tankards', 0.2, 0.15, 0.742, 1.9)
        for angle in (math.pi, 0.0):
            cx, cz = table.x + math.cos(angle) * 0.9, table.z + math.sin(angle) * 0.9
            f.at(room, 'armchair', cx, cz, math.atan2(table.x - cx, table.z - cz))
    f.against(room, 'bookcase_curios', where='middle', scale=0.9)
    f.against(room, 'settle', where='middle')
    f.against(room, 'chest')
    stand = f.against(room, 'candle_stand')
    if stand is not None:
        f.light(room, stand.x, stand.y + 1.62, stand.z, CANDLE, 5.0, 6.0)
    if f.spec.kind == 'merchant':
        f.against(room, 'map_table', where='middle')
    else:
        f.against(room, 'dish_dresser')
    for name in ('tapestry_hunt', 'tapestry_arms'):
        f.hung(room, name, 0.7, scale=0.62)
    f.wall_candle(room)
    f.wall_candle(room)
    f.wall_candle(room)


def _bedchamber(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    rich = f.spec.kind in ('merchant', 'inn', 'civic')
    bed = None
    for name in (('bed_fine',) if rich else ()) + ('bed_double', 'bed_plain', 'trundle_bed', 'pallet_straw'):
        bed = f.against(room, name)
        if bed is not None:
            break
    if bed is not None:
        x0, x1, _, z1, _ = size_of(bed.name)
        chest = f.beside(bed, room, 'chest', 0.0, z1 + 0.36) or f.against(room, 'chest', where='middle')
        if chest is not None:
            f.candle_on(chest, room, 0.3, 0.0, 0.57)
        for side in (x1 + 0.6, x0 - 0.6):
            c, s = math.cos(bed.yaw), math.sin(bed.yaw)
            if f.rug(room, 'rug_rag', bed.x + side * c + 0.2 * s, bed.z - side * s + 0.2 * c, bed.yaw + math.pi / 2):
                break
        f.beside(bed, room, 'boots_pair', x1 + 0.2, 0.55) or f.beside(bed, room, 'boots_pair', x0 - 0.2, 0.55)
    f.against(room, 'washstand', where='middle')
    if room.rect.area > 12.0:
        f.against(room, 'bed_plain') or f.against(room, 'trundle_bed')
        f.against(room, 'dressing_table', where='middle')
    else:
        f.against(room, 'footlocker')
    f.against(room, 'stool')
    f.hung(room, 'tapestry_meadow', 0.75, scale=0.55)
    f.hung(room, 'tapestry_arms', 0.75, scale=0.55)
    f.wall_candle(room)
    f.wall_candle(room)


def _garret(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    bed = f.against(room, 'trundle_bed') or f.against(room, 'pallet_straw')
    f.against(room, 'pallet_straw')
    locker = f.against(room, 'footlocker', where='middle')
    if locker is not None:
        f.candle_on(locker, room, 0.25, 0.0, 0.575)
    if bed is not None:
        f.rug(room, 'rug_rag', *_centre(room))
    f.against(room, 'chest', where='middle')
    f.against(room, 'barrel_big')
    f.against(room, 'barrel_big')
    f.against(room, 'stool')
    f.against(room, 'bucket')
    f.against(room, 'cask_rack', where='middle')
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _landing(f: _Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    chest = f.against(room, 'chest', where='middle')
    if chest is not None:
        f.candle_on(chest, room, 0.25, 0.0, 0.57)
    f.against(room, 'bench', where='middle', scale=0.8)
    f.against(room, 'barrel_big')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'tapestry_arms', 0.75, scale=0.55)
    f.wall_candle(room)


_ROOMS = {'kitchen': _kitchen, 'hall': _hall, 'store': _store, 'workroom': _workroom, 'shop': _shop, 'solar': _solar,
          'bedchamber': _bedchamber, 'garret': _garret, 'landing': _landing}


def furnished_grid(plan: FloorPlan, furnished: Furnished, storey: int) -> WalkGrid:
    """A storey's floor with the plan and the furniture blocked."""
    grid = plan.grid(storey)
    ids = {r.id for r in plan.rooms_on(storey)}
    for p in furnished.placements:
        if p.solid and p.room in ids:
            grid.block(footprint(p.name, p.x, p.z, p.yaw, p.scale))
    return grid


def furnish(spec: BuildingSpec, plan: FloorPlan, seed: int) -> Furnished:
    """The furniture and lights of every room of ``plan``."""
    f = _Furnisher(plan, spec, seed)
    for room in plan.rooms:
        _ROOMS[room.kind](f, room)
        f.daylight(room)
        if not any(light.room == room.id for light in f.lights):
            x, z = room.rect.centre
            storey = plan.shell.storeys[room.storey]
            f.light(room, x, storey.floor + 1.8, z, CANDLE, 3.0, 5.0)
    return Furnished(tuple(f.placements), tuple(f.lights))
