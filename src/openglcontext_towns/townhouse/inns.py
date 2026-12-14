"""The plan of an inn: a carriage passage through the ground floor with a room each side of it, and guest rooms above.

The passage runs from the arch in the front wall to the arch in the back wall and stays clear. The rooms each side of it have a door
into it: the taproom, where the front door is, on one side and on the other a kitchen, where the hearth is, or the landlord's room. The
newel stair stands in either of them.
Every upper floor has a gallery along the wall the stair arrives at and a row of guest rooms behind a wall with a door for each; the
top floor of a house of three storeys is one dormitory. Every walker finds a way from the street to every room, and from the street
through the passage to the yard.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.townhouse.floorplan import (
    DOORWAY,
    PARTITION,
    TRIM,
    FloorPlan,
    Hearth,
    Partition,
    PlanError,
    Room,
    TooTight,
    _breast,
    _covered,
    _hearth,
    _steps,
    _walkable,
    door_zone,
    front_door_leaf,
)
from openglcontext_towns.townhouse.newel import NEWEL_SIZE, Newel
from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.shell import OPEN_SILLS, Aperture, Shell

__all__ = ['plan_inn', 'GUEST_WIDTH', 'GUEST_DEPTH']

#: The width a guest room is made, and the least depth one has.
GUEST_WIDTH, GUEST_DEPTH = 2.7, 1.75
#: The narrowest room a side of the passage has to be to hold a stair.
LEAST_SIDE = 1.5
#: How many stairs are tried before the inn is given up.
TRIES = 40
#: How far, either way, a wall between guest rooms may move from an even division to meet the outer wall between two windows.
SHIFTS = tuple(sorted((k * 0.1 for k in range(-10, 11)), key=abs))
#: The floor kept clear between the stair's approach and the wall of the gallery.
GALLERY_GAP = 0.15


def _passage(shell: Shell) -> Aperture:
    """The arch in the front wall, which has a match in the back wall for the passage to run through."""
    ground = shell.storeys[0]
    front = next((a for a in ground.on('F') if a.kind == 'arch_way'), None)
    back = next((a for a in ground.on('B') if a.kind == 'arch_way'), None)
    if front is None or back is None or abs(front.lo - back.lo) > 0.05 or abs(front.hi - back.hi) > 0.05:
        raise PlanError('the carriage arch does not run through the house')
    return front


def _doorway(index: int, axis: str, at: float, lo: float, hi: float, swing: int, room: Rect, avoid: Sequence[Rect]) -> Partition | None:
    """A partition along ``lo`` to ``hi`` with a door as near its middle as it goes, its leaf in ``room`` and everything of ``avoid`` clear of it."""
    middle = (lo + hi) / 2.0
    for start in sorted(_steps(lo + 0.18, hi - 0.18 - DOORWAY, 0.1), key=lambda s: abs(s + DOORWAY / 2.0 - middle)):
        for hinge_low in (True, False):
            p = Partition(index, axis, at, lo, hi, (start, start + DOORWAY), swing, hinge_low)
            leaf = p.leaf()
            if room.holds(leaf) and not any(p.doorway().overlaps(r) or leaf.overlaps(r) for r in avoid):
                return p
    return None


def _clearances(shell: Shell, stair: Newel, hearth: Hearth | None, index: int) -> list[Rect]:
    """The floor of a storey that a door or a wall may not take: the stair and its approach, the hearth, the front door's floor."""
    storey = shell.storeys[index]
    found = [stair.railed, stair.approach]
    if hearth is not None:
        found.append(hearth.rect.grown(0.1) if index == 0 else _breast(hearth).grown(0.1))
        if index == 0:
            found.append(hearth.front)
    if index == 0:
        found += [door_zone(storey, a) for a in storey.apertures if a.kind not in (*OPEN_SILLS, 'arch_way')]
        leaf = front_door_leaf(shell)
        if leaf is not None:
            found.append(leaf)
    return found


def _candidates(shell: Shell, sides: Sequence[Rect], hearth: Hearth | None) -> Iterator[tuple[float, Newel]]:
    """Every place a newel stair could stand in a room beside the passage, with its cost; the lower the better."""
    ground = shell.storeys[0]
    rises = [b.floor - a.floor for a, b in zip(shell.storeys, shell.storeys[1:])]
    top = shell.storeys[-1]
    keep = [door_zone(ground, a) for a in ground.apertures if a.kind not in OPEN_SILLS]
    leaf = front_door_leaf(shell)
    if leaf is not None:
        keep.append(leaf)
    if hearth is not None:
        keep += [hearth.rect.grown(0.1), hearth.front]
    for order, room in enumerate(sides):
        area = room.grown(-TRIM)
        for x in (area.x0, area.x1 - NEWEL_SIZE):
            for z in (area.z0, area.z1 - NEWEL_SIZE):
                rect = Rect(x, z, x + NEWEL_SIZE, z + NEWEL_SIZE)
                if not area.holds(rect) or any(rect.overlaps(k) for k in keep):
                    continue
                for side in 'FBLR':
                    for sense in (1, -1):
                        stair = Newel(rect, side, sense)
                        if not room.holds(stair.approach) or any(stair.approach.overlaps(k) for k in keep):
                            continue
                        if stair.headroom(rises, top.ceiling - top.floor) < 1.78:
                            continue
                        cost = 3.0 * _covered(shell, rect) + 4.0 * order + (0.0 if side in 'FB' else 1.5)
                        cost += 0.0 if z == area.z0 else 0.6
                        yield cost, stair


def plan_inn(spec: BuildingSpec, shell: Shell) -> FloorPlan:
    """The plan of the inn ``spec`` whose walls and openings are ``shell``; raises :class:`~openglcontext_towns.townhouse.floorplan.PlanError` where there is none."""
    if spec.house.state:
        raise PlanError('the house is a ruin')
    arch = _passage(shell)
    door = shell.front_door
    if door is None:
        raise PlanError('no front door')
    if shell.wing is not None and shell.wing[0] - 0.45 < door.centre < shell.wing[1] + 0.45:
        raise PlanError('the front door stands behind the cross wing')
    ground = shell.storeys[0]
    inner = ground.inner
    low = Rect(inner.x0, inner.z0, arch.lo - PARTITION, inner.z1)
    high = Rect(arch.hi + PARTITION, inner.z0, inner.x1, inner.z1)
    sides = [r for r in (low, high) if r.width >= LEAST_SIDE]
    entry = low if door.centre < arch.lo else high
    if entry not in sides:
        raise PlanError('the room the front door opens into is too narrow')
    # the taproom is the room the front door is in; the stair stands in the other side where it fits
    others = sorted(sides, key=lambda r: r is entry)
    hearth = _hearth(shell)
    failure: PlanError = TooTight('no place for a stair beside the passage')
    for fire in ((hearth, None) if hearth is not None else (None,)):
        found = sorted(_candidates(shell, others, fire), key=lambda c: c[0])
        for _, stair in found[:TRIES]:
            try:
                return _plan(shell, arch, entry, low, high, stair, fire)
            except PlanError as err:
                failure = err
    raise failure


def _plan(shell: Shell, arch: Aperture, entry: Rect, low: Rect, high: Rect, stair: Newel, hearth: Hearth | None) -> FloorPlan:
    inner = shell.storeys[0].inner
    partitions: list[Partition] = []
    rooms: list[Room] = []
    walls = ((low, arch.lo - PARTITION / 2.0, -1), (high, arch.hi + PARTITION / 2.0, 1))
    avoid = _clearances(shell, stair, hearth, 0)
    passage = Rect(arch.lo, inner.z0, arch.hi, inner.z1)
    for room, at, swing in walls:
        if room.width < LEAST_SIDE:
            partitions.append(Partition(0, 'x', at, inner.z0, inner.z1))
            continue
        p = _doorway(0, 'x', at, inner.z0, inner.z1, swing, room, avoid) or _doorway(0, 'x', at, inner.z0, inner.z1, -swing, passage, avoid)
        if p is None:
            raise TooTight('no place for the door from the passage into a room')
        partitions.append(p)
    named = {}
    for room, _, _ in walls:
        if room.width < LEAST_SIDE:
            continue
        fire = hearth is not None and hearth.rect.overlaps(room)
        named[room] = 'taproom' if room is entry else 'kitchen' if fire else 'landlord'
    ordered = sorted(named, key=lambda r: r is not entry)
    ground = [(named[r], r) for r in ordered] + [('passage', passage)]
    if not _walkable(shell, 0, stair, hearth, partitions, [r for _, r in ground]):
        raise TooTight('the ground floor cannot be walked round its stair')
    storeys: list[list[tuple[str, Rect]]] = [ground]
    count = len(shell.storeys)
    for index in range(1, count):
        floor = _upper(shell, index, stair, hearth, dormitory=index == count - 1 and count >= 3)
        if not _walkable(shell, index, stair, hearth, floor[0], [r for _, r in floor[1]]):
            raise TooTight(f'the floor {index} cannot be walked round its stair')
        partitions += floor[0]
        storeys.append(floor[1])
    names: set[str] = set()
    for index, found in enumerate(storeys):
        for kind, rect in found:
            name = f'{("ground", "first", "second", "third", "fourth", "fifth")[min(index, 5)]}-{kind}'
            while name in names:
                name += '-2'
            names.add(name)
            rooms.append(Room(name, index, kind, rect))
    return FloorPlan(shell, stair, hearth, tuple(partitions), tuple(rooms))


def _upper(shell: Shell, index: int, stair: Newel, hearth: Hearth | None, *, dormitory: bool) -> tuple[list[Partition], list[tuple[str, Rect]]]:
    """The partitions and the rooms of an upper floor: a gallery where the stair comes up and the guest rooms along it, or one dormitory."""
    inner = shell.storeys[index].inner
    if dormitory:
        return [], [('garret', inner)]
    avoid = _clearances(shell, stair, hearth, index)
    for axis in ('z', 'x') if stair.side in 'FB' else ('x', 'z'):
        found = _gallery(shell, index, stair, hearth, axis, avoid)
        if found is not None:
            return found
    raise TooTight('no gallery and guest rooms on the floor above the passage')


class _Wall:
    """A storey seen from a gallery wall that runs along one axis: ``u`` is the coordinate along the wall and ``v`` across it."""

    def __init__(self, axis: str, inner: Rect) -> None:
        self.axis = axis
        self.along = (inner.x0, inner.x1) if axis == 'z' else (inner.z0, inner.z1)
        self.across = (inner.z0, inner.z1) if axis == 'z' else (inner.x0, inner.x1)

    def rect(self, u0: float, v0: float, u1: float, v1: float) -> Rect:
        return Rect(u0, v0, u1, v1) if self.axis == 'z' else Rect(v0, u0, v1, u1)

    def span(self, r: Rect) -> tuple[float, float]:
        """The extent of ``r`` across the wall."""
        return (r.z0, r.z1) if self.axis == 'z' else (r.x0, r.x1)

    @property
    def divider(self) -> str:
        return 'x' if self.axis == 'z' else 'z'


def _gallery(shell: Shell, index: int, stair: Newel, hearth: Hearth | None, axis: str, avoid: Sequence[Rect]) -> tuple[list[Partition], list[tuple[str, Rect]]] | None:
    """The gallery on the stair's side of a wall along ``axis`` with the guest rooms beyond it, or None where they do not fit."""
    storey = shell.storeys[index]
    w = _Wall(axis, storey.inner)
    half = PARTITION / 2.0
    lo, hi = w.across
    s_lo, s_hi = (min(w.span(stair.railed)[0], w.span(stair.approach)[0]), max(w.span(stair.railed)[1], w.span(stair.approach)[1]))
    near_low = (s_lo - lo) < (hi - s_hi)
    far = {('z', True): 'F', ('z', False): 'B', ('x', True): 'R', ('x', False): 'L'}[axis, near_low]
    for extra in (0.0, 0.2, 0.4, 0.6):
        if near_low:
            edge = s_hi + GALLERY_GAP + extra + half
            gallery = w.rect(w.along[0], lo, w.along[1], edge - half)
            guests = w.rect(w.along[0], edge + half, w.along[1], hi)
        else:
            edge = s_lo - GALLERY_GAP - extra - half
            gallery = w.rect(w.along[0], edge + half, w.along[1], hi)
            guests = w.rect(w.along[0], lo, w.along[1], edge - half)
        depth = (hi - (edge + half)) if near_low else ((edge - half) - lo)
        if depth < GUEST_DEPTH:
            break
        wall = w.rect(w.along[0], edge - half, w.along[1], edge + half)
        if hearth is not None and wall.overlaps(_breast(hearth), margin=0.12):
            continue
        found = _row(shell, index, w, edge, 1 if near_low else -1, far, gallery, guests, hearth, avoid)
        if found is not None:
            return found
    return None


def _row(shell: Shell, index: int, w: _Wall, edge: float, swing: int, far: str, gallery: Rect, guests: Rect, hearth: Hearth | None,
         avoid: Sequence[Rect]) -> tuple[list[Partition], list[tuple[str, Rect]]] | None:
    """The guest rooms along the gallery's wall at ``edge``: as many of about 2.7 m as the wall's far end lets walls be set."""
    half = PARTITION / 2.0
    storey = shell.storeys[index]
    u0, u1 = w.along
    span = w.span(guests)
    across = (edge - half, span[1]) if swing > 0 else (span[0], edge + half)
    breast = _breast(hearth) if hearth is not None else None
    for count in range(max(1, round((u1 - u0) / GUEST_WIDTH)), 0, -1):
        cuts: list[float] = []
        for k in range(1, count):
            x = u0 + (u1 - u0) * k / count
            for shift in SHIFTS:
                wall = w.rect(x + shift - half, across[0], x + shift + half, across[1])
                if breast is not None and wall.overlaps(breast, margin=0.12):
                    continue
                if not any(a.lo - 0.2 < x + shift < a.hi + 0.2 for a in storey.on(far)):
                    cuts.append(x + shift)
                    break
            else:
                break
        if len(cuts) != count - 1:
            continue
        bounds = [u0, *cuts, u1]
        partitions: list[Partition] = []
        rooms: list[tuple[str, Rect]] = [('gallery', gallery)]
        for k in range(count):
            a = bounds[k] + (half if k else 0.0)
            b = bounds[k + 1] - (half if k < count - 1 else 0.0)
            room = w.rect(a, span[0], b, span[1])
            if b - a < 1.9:
                break
            p = _doorway(index, w.axis, edge, a, b, swing, room, avoid)
            if p is None:
                break
            partitions.append(p)
            rooms.append(('guest', room))
            if k < count - 1:
                partitions.append(Partition(index, w.divider, bounds[k + 1], across[0], across[1]))
        else:
            return partitions, rooms
    return None
