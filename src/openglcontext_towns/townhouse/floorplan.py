"""The floor plan of a house: where its hearth and stair stand, how each storey divides into rooms and what each room is for.

:func:`plan_floors` takes a house's :class:`~openglcontext_towns.townhouse.shell.Shell` and works from rules alone:

1. the hearth stands on the chimney's side wall, clear of that wall's windows and of the floor inside each door;
2. the stair takes the place against a wall that covers the fewest windows, clear of every doorway and, where the plan
   allows, the hearth, with headroom over every step. It is 1.8 m wide or, in a small house, 1.6 m; a short flight takes
   deeper steps where that keeps the floor above off the steps below;
3. a storey wide enough for two rooms is divided by one partition with a door in it, clear of every window;
4. each room is given a use by the storey it is on and what stands in it.

A plan is only returned when a body can walk from the front door into every room, to the floor inside every other door and to
the stair on every storey. A house with a cross wing is planned as its main block, which stands behind the wing.
:func:`plan_house` builds the shell as well, and where a house too narrow for a stair and a door in each of its front and back
walls has no plan, builds it again without the back door.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.townhouse.newel import NEWEL_SIZE, Newel
from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.shell import OPEN_SILLS, Aperture, Shell, Storey, shell_of
from openglcontext_towns.townhouse.stairs import COMPACT, STANDARD, Stair, headroom, run_for
from openglcontext_towns.townhouse.walkgrid import BODY, WalkGrid

__all__ = ['Hearth', 'Partition', 'Room', 'FloorPlan', 'PlanError', 'TooTight', 'plan_floors', 'plan_house', 'TRIM', 'PARTITION', 'DOORWAY', 'door_zone', 'door_landing',
           'front_door_leaf']

#: How far the timbers and mouldings of a wall stand into the room from its face.
TRIM = 0.07
#: How far inside the front wall's inner face a walker stands on coming in through the front door.
DOORSTEP = 0.49
#: The thickness of a partition, timbers included.
PARTITION = 0.14
#: How far the mantel over a ground floor fireplace reaches past the hearth it stands on, at the height of a head.
MANTEL = 0.07
#: What a way along a wall has to spare beyond the walker, so that it is one a person steers down without catching.
SLACK = 0.04
#: The width of the doorway in a partition.
DOORWAY = 0.95
#: The least floor to the ceiling a storey needs for a walker.
LEAST_CEILING = 1.98
#: The least clear height :func:`~openglcontext_towns.townhouse.stairs.headroom` finds over a stair. The model puts the walker's feet on the
#: highest step under them, so it reads lower than a 1.8 m walker has. Of the stairs the engine's character controller walks, the
#: least reads 1.75; two stairs of four storeys that read under 1.76 stop it with its head against the steps overhead, and every
#: stair that reads 1.762 or more has been walked.
LEAST_HEADROOM = 1.78
#: How far the middle of the front door is from the side of a cross wing at least: a walker 0.6 m across passes between the wing and the doorway.
WING_CLEAR = 0.45
#: How far a stair deepens the treads of its shorter flights to keep the floor above off the steps below, the least first.
SPREADS = (0.0, 0.5, 1.0)

#: The stairs a plan may have.
Staircase = Stair | Newel
Generator = Callable[[Shell, 'Hearth | None', tuple[float, float]], Iterator[tuple[float, Staircase]]]

FLOOR_NAMES = ('ground', 'first', 'second', 'third', 'fourth', 'fifth')


class PlanError(Exception):
    """A house the rules find no plan for; the message says which rule."""


class TooTight(PlanError):
    """A house whose floor is too small for its stair, its doors and its fireplace to leave a way through."""


#: How far the floor before a fireplace, where a cook stands, reaches into the room, in metres.
COOK_REACH = 0.7


@dataclass(frozen=True)
class Hearth:
    """The fireplace: on the side wall ``side``, its middle at ``z``."""

    side: str
    z: float
    width: float
    depth: float
    #: The floor it stands on.
    rect: Rect
    #: How far the floor before it, where a cook stands, reaches into the room.
    reach: float = COOK_REACH

    @property
    def front(self) -> Rect:
        """The floor before it, where a cook stands."""
        r = self.rect
        return Rect(r.x1, r.z0, r.x1 + self.reach, r.z1) if self.side == 'L' else Rect(r.x0 - self.reach, r.z0, r.x0, r.z1)


@dataclass(frozen=True)
class Partition:
    """A wall dividing a storey: the plane ``x = at`` (``axis`` ``'x'``) or ``z = at``, from ``lo`` to ``hi`` along it."""

    storey: int
    axis: str
    at: float
    lo: float
    hi: float
    #: Where along the wall the doorway is; None for a wall with no door.
    door: tuple[float, float] | None = None
    #: The side the door leaf swings to: +1 the side of greater ``x`` or ``z``.
    swing: int = 1
    #: Whether the leaf hangs on the end of the doorway nearer ``lo``.
    hinge_low: bool = True

    def _rect(self, lo: float, hi: float, a: float, b: float) -> Rect:
        """The floor from ``lo`` to ``hi`` along the wall and ``a`` to ``b`` across it."""
        return Rect(a, lo, b, hi) if self.axis == 'x' else Rect(lo, a, hi, b)

    def segments(self) -> list[Rect]:
        """The solid wall each side of the doorway."""
        half = PARTITION / 2
        spans = ((self.lo, self.hi),) if self.door is None else ((self.lo, self.door[0]), (self.door[1], self.hi))
        return [self._rect(lo, hi, self.at - half, self.at + half) for lo, hi in spans if hi - lo > 0.02]

    def footprint(self) -> Rect:
        return self._rect(self.lo, self.hi, self.at - PARTITION / 2, self.at + PARTITION / 2)

    def doorway(self, deep: float = 0.75) -> Rect:
        """The floor a walker passes over: the doorway and ``deep`` metres each side of it."""
        assert self.door is not None
        return self._rect(self.door[0], self.door[1], self.at - PARTITION / 2 - deep, self.at + PARTITION / 2 + deep)

    def leaf(self) -> Rect:
        """The floor the open door leaf stands over, square to the wall."""
        assert self.door is not None
        hinge = self.door[0] if self.hinge_low else self.door[1]
        inward = 1 if self.hinge_low else -1
        a = self.at + self.swing * PARTITION / 2
        b = a + self.swing * (DOORWAY - 0.05)
        lo, hi = sorted((hinge - inward * 0.04, hinge + inward * 0.04))
        return self._rect(lo, hi, min(a, b), max(a, b))

    def ends(self) -> tuple[str, str]:
        """The outside walls it meets."""
        return ('B', 'F') if self.axis == 'x' else ('L', 'R')


@dataclass(frozen=True)
class Room:
    """One room: its storey, its use and the floor between its walls' faces."""

    id: str
    storey: int
    kind: str
    rect: Rect


@dataclass(frozen=True)
class FloorPlan:
    """Where everything built into a house goes."""

    shell: Shell
    stair: Staircase | None
    hearth: Hearth | None
    partitions: tuple[Partition, ...]
    rooms: tuple[Room, ...]
    #: The plan of the inside of a cross wing, in the wing's own coordinates (:class:`~openglcontext_towns.townhouse.shell.Wing`); None for a
    #: house without one.
    wing: FloorPlan | None = None

    def rooms_on(self, storey: int) -> list[Room]:
        return [r for r in self.rooms if r.storey == storey]

    def partitions_on(self, storey: int) -> list[Partition]:
        return [p for p in self.partitions if p.storey == storey]

    def walls_of(self, room: Room) -> list[tuple[Partition, str]]:
        """The partitions that make the sides of ``room``, each with the side of the room it is on: ``F``, ``B``, ``L`` or ``R``."""
        r, half = room.rect, PARTITION / 2
        found = []
        for p in self.partitions_on(room.storey):
            lo, hi = (r.z0, r.z1) if p.axis == 'x' else (r.x0, r.x1)
            if min(hi, p.hi) - max(lo, p.lo) < 0.05:
                continue
            edges = {'L': r.x0, 'R': r.x1} if p.axis == 'x' else {'B': r.z0, 'F': r.z1}
            side = next((k for k, edge in edges.items() if abs(edge - (p.at + (half if k in 'LB' else -half))) < 0.02), None)
            if side is not None:
                found.append((p, side))
        return found

    def door_zone(self, storey: Storey, a: Aperture) -> Rect:
        """The floor inside an outside door that stays clear."""
        return door_zone(storey, a)

    def entry(self, storey: int) -> tuple[float, float]:
        """Where a walker comes onto a storey: inside the front door, or at the head of the stair."""
        return _start(self.shell, storey, self.stair)

    def grid(self, storey: int) -> WalkGrid:
        """The floor of a storey with everything built into it blocked."""
        return _grid(self.shell, storey, self.stair, self.hearth, self.partitions_on(storey))


def door_zone(storey: Storey, a: Aperture, depth: float = 1.0, margin: float = 0.05) -> Rect:
    """The floor inside an outside door that stays clear: ``depth`` times the usual reach into the room and ``margin`` either side."""
    inner = storey.inner
    deep = (1.15 if a.side == 'F' else 0.85) * depth
    lo, hi = a.lo - margin, a.hi + margin
    if a.side == 'F':
        return Rect(lo, inner.z1 - deep, hi, inner.z1)
    if a.side == 'B':
        return Rect(lo, inner.z0, hi, inner.z0 + deep)
    if a.side == 'L':
        return Rect(inner.x0, lo, inner.x0 + deep, hi)
    return Rect(inner.x1 - deep, lo, inner.x1, hi)


def door_landing(storey: Storey, a: Aperture) -> tuple[float, float]:
    """The place just inside an outside door where a walker stands to use it."""
    inner = storey.inner
    deep = 0.6
    if a.side == 'F':
        return a.centre, inner.z1 - deep
    if a.side == 'B':
        return a.centre, inner.z0 + deep
    if a.side == 'L':
        return inner.x0 + deep, a.centre
    return inner.x1 - deep, a.centre


def _start(shell: Shell, index: int, stair: Staircase | None) -> tuple[float, float]:
    """Where a walker comes onto storey ``index``: inside the front door, at the head of the stair, or inside the door of a storey that has no stair."""
    door = shell.front_door
    if index == 0 and door is not None:
        return door.centre + 0.03, shell.storeys[0].inner.z1 - DOORSTEP
    if stair is None:
        way = next(a for a in shell.storeys[index].on('F') if a.kind == 'door')
        return way.centre + 0.03, shell.storeys[index].inner.z1 - DOORSTEP
    return stair.entry('down')


def front_door_leaf(shell: Shell) -> Rect | None:
    """The floor the open front door stands over."""
    door = shell.front_door
    if door is None or shell.leafless:
        return None
    front = shell.storeys[0].front
    return Rect(door.lo - 0.28, front - 1.12, door.lo + 0.07, front)


def _grid(shell: Shell, index: int, stair: Staircase | None, hearth: Hearth | None, partitions: Sequence[Partition]) -> WalkGrid:
    storey = shell.storeys[index]
    grid = WalkGrid(storey.inner, edge=BODY + TRIM + SLACK)
    if stair is not None:
        grid.block(stair.railed)
        if index > 0:
            for rail in stair.near_rails(index == len(shell.storeys) - 1):
                grid.block(rail)
    if hearth is not None:
        grid.block(hearth.rect.grown(MANTEL) if index == 0 else _breast(hearth))
    for partition in partitions:
        for part in (*partition.segments(), *([partition.leaf()] if partition.door is not None else [])):
            grid.block(part)
    leaf = front_door_leaf(shell)
    if index == 0 and leaf is not None:
        grid.block(leaf)
    return grid


def _breast(hearth: Hearth) -> Rect:
    """The floor the chimney takes on an upper storey."""
    r = hearth.rect
    half, deep = hearth.width * 0.37, 0.4
    if hearth.side == 'L':
        return Rect(r.x0, hearth.z - half, r.x0 + deep, hearth.z + half)
    return Rect(r.x1 - deep, hearth.z - half, r.x1, hearth.z + half)


#: How far into the room a trade's hearth piece and the way round it reach from the chimney wall, in metres, from the most to the
#: least: the oven or the forge that takes the fireplace's place. The planner keeps that floor clear of the stair as far as the house
#: has room to.
HEARTH_REACH = {'bakery': (2.5, 1.7), 'smithy': (1.8, 1.3)}


def _hearth(shell: Shell) -> Hearth | None:
    """The fireplace on the chimney's side, clear of that wall's openings on every storey and of the floor inside each door."""
    side = shell.chimney_side
    if side is None:
        return None
    ground = shell.storeys[0]
    inner = ground.inner
    doors = [door_zone(ground, a) for a in ground.apertures if a.kind in ('door', 'wing_door')]
    for width, depth in ((1.7, 0.68), (1.4, 0.62), (1.15, 0.55)):
        for offset in (0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.8, -0.8, 1.0, -1.0, 1.3, -1.3):
            z = shell.chimney_z + offset
            if z - width / 2 < inner.z0 + 0.1 or z + width / 2 > inner.z1 - 0.4:
                continue
            blocked = any(a.lo < z + half + 0.08 and a.hi > z - half - 0.08
                          for storey in shell.storeys for a in storey.on(side)
                          for half in [width / 2 if storey.index == 0 else width * 0.37])
            if blocked:
                continue
            x = (inner.x0, inner.x0 + depth) if side == 'L' else (inner.x1 - depth, inner.x1)
            rect = Rect(x[0], z - width / 2, x[1], z + width / 2)
            if any(rect.overlaps(zone) for zone in doors):
                continue
            return Hearth(side, z, width, depth, rect)
    return None


def _covered(shell: Shell, rect: Rect) -> int:
    """How many windows something standing on ``rect`` to the ceiling would cover."""
    count = 0
    for storey in shell.storeys:
        inner = storey.inner
        for a in storey.apertures:
            near = {'F': inner.z1 - rect.z1, 'B': rect.z0 - inner.z0, 'L': rect.x0 - inner.x0, 'R': inner.x1 - rect.x1}[a.side]
            lo, hi = (rect.x0, rect.x1) if a.side in 'FB' else (rect.z0, rect.z1)
            if near < 0.45 and min(hi, a.hi) - max(lo, a.lo) > 0.02:
                count += 1
    return count


def _steps(lo: float, hi: float, step: float) -> list[float]:
    """``lo`` to ``hi`` by ``step``, both ends included."""
    if hi < lo - 1e-9:
        return []
    count = max(1, int((hi - lo) / step))
    return sorted({round(lo + (hi - lo) * k / count, 4) for k in range(count + 1)})


#: The reason given when no stair stands anywhere.
NO_PLACE = ('no place for a stair',)
#: How many distinct stairs are tried at one tier before the next.
TRIES = 12
#: How much floor a stair keeps off the doors of a house, from the most to the least: the depth of a door's zone as a part of the usual
#: and its margin either side. A tight plan takes a stair into the lobby before a door, so long as a walker can still stand inside
#: every door. The floor the open front door's leaf sweeps stays clear at every tier.
TIERS: tuple[tuple[float, float], ...] = ((1.0, 0.05), (0.6, 0.0))


def _stairs(shell: Shell, hearth: Hearth | None, tier: tuple[float, float] = TIERS[0]) -> Iterator[tuple[float, Stair]]:
    """Every place a stair could stand, with its cost; the lower the better."""
    ground = shell.storeys[0].inner
    area = ground.grown(-(TRIM + 0.01))
    rises = [b.floor - a.floor for a, b in zip(shell.storeys, shell.storeys[1:])]
    top = shell.storeys[-1]
    depth, margin = tier
    doors = [door_zone(s, a, depth, margin) for s in shell.storeys for a in s.apertures if a.kind not in OPEN_SILLS]
    leaf = front_door_leaf(shell)
    keep_clear = doors + ([leaf] if leaf is not None else [])
    if hearth is not None:
        keep_clear += [hearth.rect.grown(0.1), hearth.front]
    for shape in (STANDARD, COMPACT):
        run = run_for(rises, shape)
        length, width = run + shape.landing, shape.width
        for wall in 'BLRF':
            across = wall in 'BF'
            w, d = (length, width) if across else (width, length)
            if w > area.width + 1e-6 or d > area.depth + 1e-6:
                continue
            xs = _steps(area.x0, area.x1 - w, 0.1) if across else [area.x0 if wall == 'L' else area.x1 - w]
            zs = [area.z0 if wall == 'B' else area.z1 - d] if across else _steps(area.z0, area.z1 - d, 0.1)
            for x in xs:
                for z in zs:
                    rect = Rect(x, z, x + w, z + d)
                    if any(rect.overlaps(k) for k in keep_clear):
                        continue
                    for heading in ('+x', '-x') if across else ('+z', '-z'):
                        stair = Stair(rect, heading, False, shape, run)
                        # the flight a walker climbs first goes against the wall
                        up = stair.rect_of(0.0, length, *stair.lane('up'))
                        wall_gap = {'F': area.z1 - up.z1, 'B': up.z0 - area.z0, 'L': up.x0 - area.x0, 'R': area.x1 - up.x1}[wall]
                        if wall_gap > 0.05:
                            stair = replace(stair, mirrored=True)
                        approach = stair.approach
                        if leaf is not None and stair.railed.overlaps(leaf):
                            continue
                        if not ground.grown(-0.02).holds(approach):
                            continue
                        if hearth is not None and approach.overlaps(hearth.rect, margin=0.05):
                            continue
                        if hearth is not None and hearth.reach > COOK_REACH and approach.overlaps(hearth.front):
                            continue
                        for spread in SPREADS:
                            deeper = replace(stair, spread=spread)
                            if headroom(deeper, rises, top.ceiling - top.floor) >= LEAST_HEADROOM:
                                stair = deeper
                                break
                        else:
                            continue
                        corners = sum((rect.x0 - area.x0 < 0.05, area.x1 - rect.x1 < 0.05,
                                       rect.z0 - area.z0 < 0.05, area.z1 - rect.z1 < 0.05))
                        cost = 3.0 * _covered(shell, rect) - 1.5 * min(corners, 2)
                        cost += {STANDARD: 0.0, COMPACT: 5.0}[shape] + stair.spread
                        cost += {'B': 0.0, 'L': 0.2, 'R': 0.2, 'F': 3.0}[wall]
                        if hearth is not None and wall == hearth.side:
                            cost += 1.5
                        yield cost, stair


def _newels(shell: Shell, hearth: Hearth | None, tier: tuple[float, float] = TIERS[0]) -> Iterator[tuple[float, Newel]]:
    """Every place a newel stair could stand, with its cost; the lower the better.

    The well stands against a wall and, as the half-turn stair does, keeps off the floor inside the doors, the open front door's
    leaf and the hearth, with headroom over every step.
    """
    ground = shell.storeys[0].inner
    area = ground.grown(-(TRIM + 0.01))
    rises = [b.floor - a.floor for a, b in zip(shell.storeys, shell.storeys[1:])]
    top = shell.storeys[-1]
    depth, margin = tier
    doors = [door_zone(s, a, depth, margin) for s in shell.storeys for a in s.apertures if a.kind not in OPEN_SILLS]
    leaf = front_door_leaf(shell)
    keep_clear = doors + ([leaf] if leaf is not None else [])
    if hearth is not None:
        keep_clear += [hearth.rect.grown(0.1), hearth.front]
    for x in _steps(area.x0, area.x1 - NEWEL_SIZE, 0.1):
        for z in _steps(area.z0, area.z1 - NEWEL_SIZE, 0.1):
            rect = Rect(x, z, x + NEWEL_SIZE, z + NEWEL_SIZE)
            corners = sum((rect.x0 - area.x0 < 0.05, area.x1 - rect.x1 < 0.05, rect.z0 - area.z0 < 0.05, area.z1 - rect.z1 < 0.05))
            if corners == 0 or any(rect.overlaps(k) for k in keep_clear):
                continue
            for side in 'FBLR':
                for sense in (1, -1):
                    stair = Newel(rect, side, sense)
                    approach = stair.approach
                    if not ground.grown(-0.02).holds(approach):
                        continue
                    if leaf is not None and stair.railed.overlaps(leaf):
                        continue
                    if hearth is not None and approach.overlaps(hearth.rect, margin=0.05):
                        continue
                    if hearth is not None and hearth.reach > COOK_REACH and approach.overlaps(hearth.front):
                        continue
                    if stair.headroom(rises, top.ceiling - top.floor) < LEAST_HEADROOM:
                        continue
                    cost = 3.0 * _covered(shell, rect) - 1.5 * min(corners, 2)
                    cost += {'B': 0.0, 'L': 0.2, 'R': 0.2, 'F': 0.5}[side]
                    if hearth is not None and (rect.x0 - area.x0 < 0.05 if hearth.side == 'L' else area.x1 - rect.x1 < 0.05):
                        cost += 1.5
                    yield cost, stair


def _walkable(shell: Shell, index: int, stair: Staircase | None, hearth: Hearth | None, partitions: Sequence[Partition],
              rooms: Sequence[Rect]) -> bool:
    """Whether a body coming onto the storey reaches every room and both sides of the stair."""
    grid = _grid(shell, index, stair, hearth, partitions)
    reach = grid.reach(_start(shell, index, stair))
    if stair is not None and not all(reach.has(*stair.entry(lane), within=0.15) for lane in ('up', 'down')):
        return False
    doors = (door_landing(shell.storeys[index], a) for a in shell.storeys[index].apertures if a.kind not in OPEN_SILLS)
    if not all(reach.has(*landing, within=0.15) for landing in doors):
        return False
    return all(reach.area(room) >= 0.8 for room in rooms)


def _sides(storey: Storey, p: Partition) -> tuple[Rect, Rect]:
    """The two rooms a partition makes: the side of lesser ``x`` or ``z`` first."""
    inner = storey.inner
    a, b = p.at - PARTITION / 2, p.at + PARTITION / 2
    if p.axis == 'x':
        return Rect(inner.x0, inner.z0, a, inner.z1), Rect(b, inner.z0, inner.x1, inner.z1)
    return Rect(inner.x0, inner.z0, inner.x1, a), Rect(inner.x0, b, inner.x1, inner.z1)


def _partitions(shell: Shell, storey: Storey, stair: Staircase | None, hearth: Hearth | None) -> Iterator[tuple[float, Partition]]:
    """Every way to divide a storey with one wall and a door, with its cost."""
    inner = storey.inner
    door = shell.front_door if storey.index == 0 else None
    solid: list[Rect] = []
    if stair is not None:
        solid += [stair.railed.grown(0.02), stair.approach]
    if hearth is not None:
        solid.append((hearth.rect if storey.index == 0 else _breast(hearth)).grown(0.1))
    leaf = front_door_leaf(shell) if storey.index == 0 else None
    wing = [door_zone(storey, a, 1.0, 0.1) for a in storey.apertures if a.kind == 'wing_door']
    solid += wing
    for axis in 'xz':
        lo, hi = (inner.x0, inner.x1) if axis == 'x' else (inner.z0, inner.z1)
        along_lo, along_hi = (inner.z0, inner.z1) if axis == 'x' else (inner.x0, inner.x1)
        ends = ('B', 'F') if axis == 'x' else ('L', 'R')
        for at in _steps(lo + 2.15, hi - 2.15, 0.12):
            if any(a.lo - 0.16 < at < a.hi + 0.16 for side in ends for a in storey.on(side)):
                continue
            if door is not None and axis == 'x' and door.lo - 0.75 < at < door.hi + 0.4:
                continue
            wall = Rect(at - PARTITION / 2, along_lo, at + PARTITION / 2, along_hi) if axis == 'x' else \
                Rect(along_lo, at - PARTITION / 2, along_hi, at + PARTITION / 2)
            if stair is not None and (wall.overlaps(stair.railed, margin=0.02) or wall.overlaps(stair.approach)):
                continue
            if hearth is not None and wall.overlaps(hearth.rect if storey.index == 0 else _breast(hearth), margin=0.12):
                continue
            if leaf is not None and wall.overlaps(leaf, margin=0.2):
                continue
            if any(wall.overlaps(zone) for zone in wing):
                continue
            for start in _steps(along_lo + 0.18, along_hi - 0.18 - DOORWAY, 0.3):
                for swing in (1, -1):
                    for hinge_low in (True, False):
                        p = Partition(storey.index, axis, at, along_lo, along_hi, (start, start + DOORWAY), swing, hinge_low)
                        passage = p.doorway()
                        if stair is not None and passage.overlaps(stair.railed):
                            continue
                        if hearth is not None and passage.overlaps(hearth.rect if storey.index == 0 else _breast(hearth)):
                            continue
                        if leaf is not None and (passage.overlaps(leaf) or p.leaf().overlaps(leaf, margin=0.5)):
                            continue
                        if any(passage.overlaps(zone) for zone in wing):
                            continue
                        if any(p.leaf().overlaps(s) for s in solid) or not inner.holds(p.leaf()):
                            continue
                        low, high = _sides(storey, p)
                        small, large = sorted((low.area, high.area))
                        if small < 6.0 or large < 9.0:
                            continue
                        # rooms near square and of unlike size; the door near a corner with its leaf laid toward it
                        cost = sum(max(r.width, r.depth) / min(r.width, r.depth) for r in (low, high))
                        cost += abs(small / (small + large) - 0.38) * 4.0
                        corner = min(start - along_lo, along_hi - (start + DOORWAY))
                        cost += corner * 0.5
                        cost += 0.0 if hinge_low == (start - along_lo < along_hi - start - DOORWAY) else 0.6
                        yield cost, p


def _entry_side(shell: Shell, storey: Storey, stair: Staircase | None, p: Partition) -> int:
    """Which of the two rooms a walker comes onto the storey in: 0 the lesser side."""
    door = shell.front_door
    if storey.index == 0 and door is not None:
        x, z = door.centre, -0.75
    else:
        assert stair is not None
        x, z = stair.entry('down')
    return 0 if (x if p.axis == 'x' else z) < p.at else 1


def _divide(shell: Shell, storey: Storey, stair: Staircase | None, hearth: Hearth | None) -> tuple[Partition | None, list[Rect]]:
    """The storey's partition, if it takes one, and the floor of its rooms with the one a walker arrives in first.

    The door of a partition swings into the room beyond the one a walker arrives in.
    """
    if storey.inner.area >= 17.0:
        tries = 0
        for _, p in sorted(_partitions(shell, storey, stair, hearth), key=lambda found: found[0]):
            side = _entry_side(shell, storey, stair, p)
            if p.swing != (1 if side == 0 else -1):
                continue
            rooms = list(_sides(storey, p))
            if side == 1:
                rooms.reverse()
            if _walkable(shell, storey.index, stair, hearth, [p], rooms):
                return p, rooms
            tries += 1
            if tries >= 25:
                break
    if not _walkable(shell, storey.index, stair, hearth, [], [storey.inner]):
        raise TooTight(f'the {FLOOR_NAMES[min(storey.index, 5)]} floor cannot be walked round its stair')
    return None, [storey.inner]


def _uses(spec: BuildingSpec, storey: int, storeys: int, rooms: Sequence[Rect], hearth: Hearth | None) -> list[str]:
    """What each room of a storey is for, the one a walker arrives in first."""
    if storey == 0:
        fire = [hearth is not None and room.overlaps(hearth.rect) for room in rooms]
        if spec.house.shop or spec.kind == 'shop':
            return ['shop'] if len(rooms) == 1 else ['shop', 'kitchen' if fire[1] else 'workroom']
        if len(rooms) == 1:
            return ['kitchen']
        if fire[1]:
            return ['hall', 'kitchen']
        return ['kitchen', 'workroom' if rooms[1].area > 10.0 else 'store']
    top = storey == storeys - 1
    living = storey == 1 and storeys >= 3
    if len(rooms) == 1:
        return ['solar' if living else 'bedchamber']
    if living:
        return ['solar', 'bedchamber']
    if top and storeys >= 3:
        # the better bed goes where there is room for it
        return ['bedchamber', 'garret'] if rooms[0].area >= rooms[1].area else ['garret', 'bedchamber']
    return ['solar' if rooms[0].area > 11.0 else 'landing', 'bedchamber']


def plan_floors(spec: BuildingSpec, shell: Shell) -> FloorPlan:
    """The plan of the house ``spec``, whose walls and openings are ``shell``; raises :class:`PlanError` where there is none.

    A house whose shell has the inside of a cross wing has the plan of that too, as :attr:`FloorPlan.wing`.
    """
    plan = _plan_main(spec, shell)
    if shell.annex is None:
        return plan
    return replace(plan, wing=plan_annex(spec, shell.annex.shell))


#: The least width and depth of the floor of a cross wing that is given rooms.
LEAST_WING = (1.7, 1.45)


def _wing_uses(spec: BuildingSpec, storeys: int) -> list[str]:
    """The kind of room the wing has on each storey: a hall, or a store where the house has a trade; bedchambers above, and a store in the roof of a tall one."""
    ground = 'store' if spec.house.trade else 'hall'
    return [ground, *('store' if i == storeys - 1 and storeys >= 3 else 'bedchamber' for i in range(1, storeys))]


def plan_annex(spec: BuildingSpec, shell: Shell) -> FloorPlan:
    """The plan of the inside of a cross wing, whose ``shell`` is the wing's turned to face the main block: one room on each storey, entered through the doorway."""
    rooms = []
    for storey, use in zip(shell.storeys, _wing_uses(spec, len(shell.storeys))):
        if storey.inner.width < LEAST_WING[0] or storey.inner.depth < LEAST_WING[1]:
            raise TooTight('the wing is too small to have a room')
        if not _walkable(shell, storey.index, None, None, [], [storey.inner]):
            raise TooTight('the wing cannot be walked')
        rooms.append(Room(f'{FLOOR_NAMES[min(storey.index, 5)]}-{use}', storey.index, use, storey.inner))
    return FloorPlan(shell, None, None, (), tuple(rooms))


def _plan_main(spec: BuildingSpec, shell: Shell) -> FloorPlan:
    house = spec.house
    if house.state:
        raise PlanError('the house is a ruin')
    if house.arch is not None:
        # the inn's plan is built on the passage the arch opens, which this module's rules do not have
        from openglcontext_towns.townhouse.inns import plan_inn
        return plan_inn(spec, shell)
    if shell.front_door is None:
        raise PlanError('no front door')
    if shell.wing is not None and shell.wing[0] - WING_CLEAR < shell.front_door.centre < shell.wing[1] + WING_CLEAR:
        raise PlanError('the front door stands behind the cross wing')
    if any(s.ceiling - s.floor < LEAST_CEILING for s in shell.storeys):
        raise PlanError('a storey is too low to stand in')
    hearth = _hearth(shell)
    if len(shell.storeys) == 1:
        return _plan_single(spec, shell, hearth)
    failure: PlanError = TooTight(*NO_PLACE)
    # a house keeps its fireplace and its doors' room for as long as a stair can be had without giving them up, and its half-turn
    # stair for as long as one fits: the newel stair is for the plan too tight for it
    generators: tuple[Generator, ...] = (_stairs, _newels)
    for candidates in generators:
        for fire in _fires(spec, hearth):
            for tier in TIERS:
                tried: list[Staircase] = []
                for _, stair in sorted(candidates(shell, fire, tier), key=lambda found: found[0]):
                    if any(_alike(stair, t) for t in tried) or not _open(shell, stair, fire):
                        continue
                    tried.append(stair)
                    try:
                        storeys = [_divide(shell, storey, stair, fire) for storey in shell.storeys]
                    except PlanError as err:
                        if failure.args == NO_PLACE:
                            failure = err
                        if len(tried) >= TRIES:
                            break
                        continue
                    return _finish(spec, shell, stair, fire, storeys)
    raise failure


def _fires(spec: BuildingSpec, hearth: Hearth | None) -> tuple[Hearth | None, ...]:
    """The hearths a house is planned with, the one that asks the most of the floor first and none last."""
    if hearth is None:
        return (None,)
    reaches = HEARTH_REACH.get(spec.house.trade, ())
    return (*(replace(hearth, reach=reach) for reach in reaches if reach > hearth.reach), hearth, None)


def plan_house(spec: BuildingSpec, seed: int, library: MaterialLibrary) -> FloorPlan:
    """The plan of the house ``spec`` and the shell it is planned in; raises :class:`PlanError` where there is none.

    A house with no plan is built again without the doorway into its cross wing, which leaves the floor that doorway's way took,
    and then with no door in its back wall, which leaves its stair the floor that door's way took.
    """
    shell = shell_of(spec, seed, library)
    variants: list[dict[str, bool]] = [{}]
    if shell.annex is not None:
        variants.append({'wing': False})
    if any(a.side == 'B' and a.kind not in OPEN_SILLS for a in shell.storeys[0].apertures):
        variants += [{**v, 'back_door': False} for v in variants]
    failure: TooTight | None = None
    for variant in variants:
        try:
            plan = plan_floors(spec, shell if not variant else shell_of(spec, seed, library, **variant))
        except TooTight as err:
            failure = failure or err
            continue
        return _unless_the_wing_costs_the_trade(spec, seed, library, plan, variant)
    assert failure is not None
    raise failure


def _unless_the_wing_costs_the_trade(spec: BuildingSpec, seed: int, library: MaterialLibrary, plan: FloorPlan, variant: dict[str, bool]) -> FloorPlan:
    """``plan``, or where the doorway into its cross wing takes floor that a trade's shop has a piece on without it, the plan with no such doorway."""
    if plan.wing is None:
        return plan
    from openglcontext_towns.townhouse.furnish import furnish
    from openglcontext_towns.townhouse.taverns import tavern_recipe
    from openglcontext_towns.townhouse.traderooms import recipe_for
    if recipe_for(spec) is None and tavern_recipe(spec) is None:
        return plan
    try:
        shut = plan_floors(spec, shell_of(spec, seed, library, **{**variant, 'wing': False}))
    except PlanError:
        return plan
    return shut if len(furnish(spec, shut, seed).tags) > len(furnish(spec, plan, seed).tags) else plan


def _plan_single(spec: BuildingSpec, shell: Shell, hearth: Hearth | None) -> FloorPlan:
    """The plan of a house of one storey: it keeps its fireplace for as long as the front door can be reached round it."""
    try:
        partition, floors = _divide(shell, shell.storeys[0], None, hearth)
    except PlanError:
        if hearth is None:
            raise
        partition, floors = _divide(shell, shell.storeys[0], None, None)
        hearth = None
    return _finish(spec, shell, None, hearth, [(partition, floors)])


def _open(shell: Shell, stair: Staircase, hearth: Hearth | None) -> bool:
    """Whether a body reaches every doorway, both sides of the stair and every part of each undivided storey: a partition only
    takes floor away, so a stair that fails here fails with any."""
    return all(_walkable(shell, i, stair, hearth, [], [storey.inner]) for i, storey in enumerate(shell.storeys))


def _alike(a: Staircase, b: Staircase) -> bool:
    """Whether two stairs of one kind stand so nearly alike that one is tried for both."""
    near = abs(a.rect.x0 - b.rect.x0) + abs(a.rect.z0 - b.rect.z0) < 0.4
    if isinstance(a, Stair) and isinstance(b, Stair):
        return a.heading == b.heading and near
    if isinstance(a, Newel) and isinstance(b, Newel):
        return a.side == b.side and a.sense == b.sense and near
    return False


def _finish(spec: BuildingSpec, shell: Shell, stair: Staircase | None, hearth: Hearth | None,
            storeys: Sequence[tuple[Partition | None, list[Rect]]]) -> FloorPlan:
    rooms: list[Room] = []
    names: set[str] = set()
    for i, (_, floors) in enumerate(storeys):
        for use, rect in zip(_uses(spec, i, len(storeys), floors, hearth), floors):
            name = f'{FLOOR_NAMES[min(i, 5)]}-{use}'
            if name in names:
                name += '-2'
            names.add(name)
            rooms.append(Room(name, i, use, rect))
    return FloorPlan(shell, stair, hearth, tuple(p for p, _ in storeys if p is not None), tuple(rooms))
