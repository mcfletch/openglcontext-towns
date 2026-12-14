"""The village inside the palisade: the plot of every building and animal pen, packed along the lanes, as plain data.

The lanes are ``network.lane_network``. Buildings stand along them close together, each on a rectangle (a :class:`Slot`) that faces the
lane within a few degrees either way, set back by a different amount from its neighbours, with a gap of two to four metres to the next.
Wealth falls with distance from the hill, so the nicest houses are the ones nearest the tavern. Nothing here builds a mesh or draws a
building: ``derive_building`` turns a slot into a house.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.network import (
    HALF_WIDTH,
    HILL_CLEAR,
    PLAZA_RADIUS,
    WELL,
    Lane,
    hill_clearance,
)
from openglcontext_towns.herotown.site import PALISADE_CLEAR, Site
from openglcontext_towns.rng import Stream

__all__ = ['Lane', 'Slot', 'Pen', 'Yard', 'Run', 'RUNS', 'village_lanes', 'place_slots', 'place_yards', 'assign_roles', 'pens_of', 'wealth_at',
           'ring_of', 'HALF_WIDTH', 'HILL_CLEAR', 'GAP', 'YARD_KINDS', 'polygon_gap', 'open_ground']

Array = np.ndarray

#: The gap between a plot and the next along a lane, metres, and the closest a plot comes to anything else.
GAP = (1.8, 3.6)
#: How far the front of a plot stands from the lane's edge, metres, and how far a plot's facing may turn from the lane's normal, degrees.
SETBACK = (0.8, 2.6)
TURN = 12.0


@dataclass(frozen=True)
class Slot:
    """The ground of one building: ``(x, z)`` is the middle of its frontage, ``out`` the unit vector from the frontage toward the lane.

    The plot is ``width`` metres along the lane and ``depth`` metres back from the frontage. ``role`` is ``house``, ``smithy``, ``bakery``
    or ``barn``; ``wealth`` is 0 to 1 and ``age`` 0 (oldest) to 1.
    """

    id: str
    role: str
    x: float
    z: float
    out: tuple[float, float]
    width: float
    depth: float
    wealth: float
    age: float
    lane: str
    plot_kind: str = 'lane'

    @property
    def inward(self) -> Array:
        return -np.array(self.out)

    @property
    def along(self) -> Array:
        """The unit vector along the frontage, in the order the generator walks it (the plot is to its left)."""
        inward = self.inward
        return np.array([inward[1], -inward[0]])

    @property
    def polygon(self) -> Array:
        a = self.along
        o = self.inward
        front = np.array([self.x, self.z])
        p0, p1 = front - a * self.width / 2.0, front + a * self.width / 2.0
        return np.array([p0, p1, p1 + o * self.depth, p0 + o * self.depth])


@dataclass(frozen=True)
class Pen:
    """An animal pen: ``kind`` (``pigs``, ``sheep``, ``cattle`` or ``hens``), its outline (n, 2) and the side its gate is on (an angle)."""

    id: str
    kind: str
    polygon: Array
    gate: float


def village_lanes(site: Site) -> list[Lane]:
    """The lanes of the village: the gate lane, the two streets round the hill's foot, the branches and the spurs."""
    return list(site.lanes)


def _causeway_distance(site: Site, x: Array, z: Array) -> Array:
    path = np.asarray(site.hill.causeway.points, dtype='f8')
    shape = np.broadcast(x, z).shape
    pts = np.stack([np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()], axis=1)
    return distance_to_polyline(pts, path).reshape(shape)


def wealth_at(site: Site, x: Array, z: Array) -> Array:
    """How well off the ground at (x, z) is: 0.94 at 14 m from the hill's platform, falling 0.0095 for each metre further out to 0.06."""
    return np.clip(0.94 - 0.0095 * (site.hill_distance(x, z) - 14.0), 0.06, 0.94)


def ring_of(wealth: float) -> str:
    """The ring a plot belongs to: ``near`` the hill, ``middle`` or ``edge`` of the village."""
    return 'near' if wealth >= 0.62 else 'middle' if wealth >= 0.3 else 'edge'


def polygon_gap(a: Array, b: Array) -> float:
    """The distance between two convex polygons (n, 2): zero where they touch or overlap."""
    def inside(p: Array, poly: Array) -> bool:
        edges = np.roll(poly, -1, axis=0) - poly
        side = edges[:, 0] * (p - poly)[:, 1] - edges[:, 1] * (p - poly)[:, 0]
        return bool((side >= 0.0).all() or (side <= 0.0).all())

    if any(inside(p, b) for p in a) or any(inside(p, a) for p in b):
        return 0.0
    best = math.inf
    for p, q in ((a, b), (b, a)):
        for k in range(len(q)):
            line = np.array([q[k], q[(k + 1) % len(q)]])
            best = min(best, float(distance_to_polyline(p, line).min()))
    return best


class _Ground:
    """What a plot may not cover: the hill's band, the palisade, the plaza, the causeway, every lane and every plot already placed."""

    def __init__(self, site: Site, lanes: Sequence[Lane], wall: float = PALISADE_CLEAR) -> None:
        self.site = site
        self.lanes = lanes
        self.wall = wall
        self.clear = hill_clearance(site.hill)
        self.ring = np.vstack([site.ring, site.ring[:1]])
        self.placed: list[Array] = []

    def free(self, polygon: Array, own: str, gap: float) -> bool:
        """Whether ``polygon`` is clear of everything (see :meth:`blocked_by`)."""
        return self.blocked_by(polygon, own, gap) is None

    def blocked_by(self, polygon: Array, own: str, gap: float) -> str | None:
        """The name of what ``polygon`` runs into (``palisade``, ``hill``, ``plaza``, ``causeway``, ``lane:<id>`` or ``plot``), or None where it is clear."""
        site = self.site
        mid = polygon.mean(axis=0)
        probes = np.vstack([polygon, mid[None, :], (polygon + np.roll(polygon, -1, axis=0)) / 2.0])
        if not points_in_polygon(probes, site.ring).all() or (distance_to_polyline(probes, self.ring) < self.wall).any():
            return 'palisade'
        if (site.hill_distance(probes[:, 0], probes[:, 1]) < self.clear).any():
            return 'hill'
        if (np.hypot(probes[:, 0] - WELL[0], probes[:, 1] - WELL[1]) < PLAZA_RADIUS + 3.5).any():
            return 'plaza'
        if (_causeway_distance(site, probes[:, 0], probes[:, 1]) < 12.0).any() and mid[1] < WELL[1] - PLAZA_RADIUS:
            return 'causeway'
        for lane in self.lanes:
            reach = HALF_WIDTH[lane.kind] + (0.5 if lane.id == own else 1.0)
            if (distance_to_polyline(probes, lane.points) < reach).any():
                return 'lane:' + lane.id
        for other in self.placed:
            if polygon_gap(polygon, other) < gap:
                return 'plot'
        return None


def _frame(points: Array, s: float) -> tuple[Array, Array]:
    """The point at arclength ``s`` along a polyline and the unit tangent there."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    x = float(np.interp(s, along, points[:, 0]))
    z = float(np.interp(s, along, points[:, 1]))
    k = int(np.clip(np.searchsorted(along, s) - 1, 0, len(points) - 2))
    t = points[k + 1] - points[k]
    return np.array([x, z]), t / max(float(np.linalg.norm(t)), 1e-9)


def _turned(v: Array, angle: float) -> Array:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


@dataclass(frozen=True)
class Run:
    """A run of plots along one side of a lane, from ``start`` to ``stop`` (fractions of its length): ``side`` is ``left`` or ``right``
    of the way the lane runs, ``outer`` (away from the hill) or ``both``; ``role`` is ``house`` or ``pen``, and at most ``limit`` plots are placed on each side.
    """

    lane: str
    side: str = 'both'
    start: float = 0.0
    stop: float = 1.0
    role: str = 'house'
    limit: int = 99


#: The runs of the village in the order they are packed: the streets round the hill first, so the nearest ground is taken by the nicest
#: houses, then the gate lane, then the branches and spurs, and the pens at the ends of the lanes.
RUNS = (Run('south-west', 'left', 0.72, 1.0, 'pen', 1), Run('south-east', 'right', 0.74, 1.0, 'pen', 1),
        Run('spur-east', 'left', 0.55, 1.0, 'pen', 1), Run('spur-north-west', 'right', 0.6, 1.0, 'pen', 1),
        Run('west', 'both', 0.12, 0.96, limit=4), Run('east', 'both', 0.16, 0.96, limit=3), Run('gate', 'both', 0.05, 0.97, limit=3),
        Run('south-west', 'both', 0.0, 1.0, limit=2), Run('south-east', 'both', 0.0, 1.0, limit=2), Run('link-west', 'both', 0.1, 0.9, limit=2),
        Run('spur-north-west', 'both', 0.15, 1.0, limit=2), Run('spur-east', 'both', 0.15, 1.0, limit=1),
        Run('back-south-east', 'both', 0.15, 1.0, limit=1))


def _sides(lane: Lane, run: Run, site: Site) -> list[int]:
    """The sides of ``lane`` a run uses: +1 for the left of travel (the normal ``(-tz, tx)``) and -1 for the right."""
    if run.side == 'left':
        return [1]
    if run.side == 'right':
        return [-1]
    if run.side == 'both':
        return [1, -1]
    centre = np.array(site.hill.platform.centre)
    pts = lane.points
    t = np.gradient(pts, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    away = float(((pts - centre) * n).sum(axis=1).mean())
    return [1 if away > 0 else -1]


def place_slots(site: Site, lanes: Sequence[Lane], seed: int, runs: Sequence[Run] = RUNS) -> list[Slot]:
    """The ground of every building and pen: each run walks its lane and sets plots one after the next, each facing the lane within ``TURN``
    degrees, standing back from it by its own distance and a gap of ``GAP`` metres from its neighbour.

    A plot is as wide as its wealth allows, 4.6 m for the poorest ground to 10.5 m for the richest, and as deep as the ground lets it be
    up to 14.5 m. A plot that does not fit slides on along the lane. :func:`assign_roles` gives the smithy, the bakery and the barns.
    """
    by_id = {lane.id: lane for lane in lanes}
    ground = _Ground(site, lanes)
    slots: list[Slot] = []
    for run in runs:
        lane = by_id[run.lane]
        length = lane.length
        for side in _sides(lane, run, site):
            placed_here = 0
            stream = Stream(seed, 'slots', lane.id, side, run.role, run.start)
            s = run.start * length + 1.0
            end = run.stop * length
            n = 0
            while s < end - 3.0 and placed_here < run.limit:
                n += 1
                row = stream.child('plot', n)
                here = _frame(lane.points, s)[0]
                w0 = float(wealth_at(site, here[0:1], here[1:2])[0])
                width = (4.6 + 5.9 * w0 ** 1.2) * row.uniform(0.9, 1.15)
                depth_wish = (8.5 + 5.5 * w0) * row.uniform(0.9, 1.1)
                if run.role == 'pen':
                    width, depth_wish = row.uniform(9.0, 12.0), row.uniform(7.5, 10.0)
                found = None
                mid, t = _frame(lane.points, min(s + width / 2.0, length))
                normal = np.array([-t[1], t[0]]) * side
                turn = math.radians(row.uniform(-TURN, TURN))
                for extra in (0.0, 1.0, 2.2):
                    facing = _turned(normal, turn)
                    setback = row.uniform(*SETBACK) + extra
                    front = mid + normal * (HALF_WIDTH[lane.kind] + setback)
                    for shrink in (1.0, 0.82, 0.66):
                        depth = max(7.5 if run.role == 'pen' else 8.5, depth_wish * shrink)
                        slot = Slot('s%02d-%s%+d-%d' % (len(slots), lane.id, side, n), run.role, float(front[0]), float(front[1]),
                                    (float(-facing[0]), float(-facing[1])), width, depth, w0, 0.0, lane.id,
                                    'street' if lane.kind in ('main', 'street') else 'lane')
                        if ground.free(slot.polygon, lane.id, GAP[0]):
                            found = slot
                            break
                    if found is not None:
                        break
                if found is None:
                    s += 2.0
                    continue
                c = found.polygon.mean(axis=0)
                wealth = float(wealth_at(site, c[0:1], c[1:2])[0])
                age = float(np.clip(0.2 + 0.7 * (1.0 - wealth) + row.uniform(-0.1, 0.1), 0.0, 1.0))
                slots.append(Slot(found.id, found.role, found.x, found.z, found.out, found.width, found.depth, wealth, age, found.lane, found.plot_kind))
                ground.placed.append(found.polygon)
                placed_here += 1
                s += width + row.uniform(*GAP) + 0.4
    return slots


def assign_roles(slots: Sequence[Slot], site: Site, seed: int, *, barns: int = 3) -> list[Slot]:
    """``slots`` with the bakery and the smithy on the gate lane and the poorest large plots as barns.

    Exactly one slot is the bakery and one the smithy: the plots on the gate lane's east side nearest the well and half way along its
    west side.
    """
    out = list(slots)
    gate = [i for i, s in enumerate(out) if s.lane == 'gate' and s.role == 'house']

    def pick(candidates: list[int], anchor: tuple[float, float]) -> int | None:
        return min(candidates, key=lambda i: math.hypot(out[i].x - anchor[0], out[i].z - anchor[1])) if candidates else None

    east = [i for i in gate if out[i].x > 0]
    west = [i for i in gate if out[i].x < 0]
    bakery = pick(east, (6.0, 128.0))
    smithy = pick([i for i in west if i != bakery], (-6.0, 138.0))
    for index, role in ((bakery, 'bakery'), (smithy, 'smithy')):
        if index is not None:
            s = out[index]
            out[index] = Slot(s.id, role, s.x, s.z, s.out, s.width, s.depth, max(s.wealth, 0.45), s.age, s.lane, 'street')
    # barns: the widest plots of the poorest ground, away from the trades
    edge = sorted((i for i, s in enumerate(out) if s.role == 'house' and s.lane not in ('gate', 'west', 'east') and s.wealth < 0.3),
                  key=lambda i: -out[i].width * out[i].depth)
    for index in edge[:barns]:
        s = out[index]
        out[index] = Slot(s.id, 'barn', s.x, s.z, s.out, s.width, s.depth, s.wealth, s.age, s.lane, s.plot_kind)
    return out


def pens_of(slots: Sequence[Slot], seed: int) -> list[Pen]:
    """The pens: one for each ``pen`` slot, with its gate toward the lane.

    The kinds run from the largest pen to the smallest as cattle, sheep, pigs and hens and then round again, so a big pen holds the big
    animals; pens of equal area are ordered by ``seed``.
    """
    kinds = ('cattle', 'sheep', 'pigs', 'hens')
    pens = [s for s in slots if s.role == 'pen']
    ranked = sorted(pens, key=lambda s: (-s.width * s.depth, Stream(seed, 'pen', s.id).uniform()))
    kind = {slot.id: kinds[k % len(kinds)] for k, slot in enumerate(ranked)}
    return [Pen(slot.id, kind[slot.id], slot.polygon, math.atan2(slot.out[0], slot.out[1])) for slot in pens]


@dataclass(frozen=True)
class Yard:
    """A small structure behind a building: the wayside piece ``kind`` at (x, z) turned ``yaw`` radians, belonging to the slot ``owner``."""

    kind: str
    x: float
    z: float
    yaw: float
    owner: str
    half: float = 1.5

    @property
    def outline(self) -> Array:
        """The square (4, 2) of ``half`` metres each side the structure takes up, turned as it is."""
        o = np.array([math.sin(self.yaw), math.cos(self.yaw)]) * self.half
        a = np.array([math.cos(self.yaw), -math.sin(self.yaw)]) * self.half
        c = np.array([self.x, self.z])
        return np.array([c - a - o, c + a - o, c + a + o, c - a + o])


#: What a yard keeps, from the poorest ground to the richest, and the half side of the square each takes up, metres.
YARD_KINDS: dict[str, tuple[tuple[str, float], ...]] = {
    'edge': (('hen_house', 2.0), ('dung_heap', 1.7), ('lean_to', 1.8), ('woodshed', 1.9), ('wood_stack', 1.5), ('privy', 0.9)),
    'middle': (('woodshed', 1.9), ('garden_bed', 2.3), ('washing_line', 2.4), ('beehive_row', 2.2), ('privy', 0.9), ('lean_to', 1.8), ('hen_house', 2.0)),
    'near': (('garden_bed', 2.3), ('beehive_row', 2.2), ('washing_line', 2.4), ('privy', 0.9), ('wood_stack', 1.5)),
}


def place_yards(site: Site, lanes: Sequence[Lane], slots: Sequence[Slot], seed: int) -> list[Yard]:
    """The sheds, gardens and coops behind the buildings: each house or barn gets one or two, set on free ground behind its plot.

    The kind comes from the ring the plot is in (:data:`YARD_KINDS`), the kinds used least so far first and ``seed`` choosing among them, so neighbours differ; there are at most three privies. A
    structure goes behind the middle of the plot first, then to either side of that; it stays clear of every plot, lane, other
    structure, the hill and the plaza, and 1.5 m inside the palisade.
    """
    ground = _Ground(site, lanes, wall=1.5)
    ground.placed = [s.polygon for s in slots]
    out: list[Yard] = []
    used: Counter[str] = Counter()
    for slot in slots:
        if slot.role not in ('house', 'barn'):
            continue
        stream = Stream(seed, 'yard', slot.id)
        kinds = list(YARD_KINDS[ring_of(slot.wealth)])
        order = sorted(range(len(kinds)), key=lambda k: used[kinds[k][0]] + 1.5 * stream.child('order', k).uniform())
        want = 2 if stream.child('two').chance(0.35) and slot.width > 6.0 else 1
        got = 0
        for k in order:
            kind, half = kinds[k]
            if used[kind] >= (3 if kind == 'privy' else 99):
                continue
            for lateral in (0.0, 0.3, -0.3, 0.55, -0.55):
                centre = (np.array([slot.x, slot.z]) + slot.inward * (slot.depth + half + 1.1 + 2.0 * got)
                          + slot.along * lateral * slot.width + slot.along * stream.child('jitter', k).uniform(-0.6, 0.6))
                a, o = slot.along * half, slot.inward * half
                square = np.array([centre - a - o, centre + a - o, centre + a + o, centre - a + o])
                if ground.free(square, '', 0.8):
                    ground.placed.append(square)
                    used[kind] += 1
                    out.append(Yard(kind, float(centre[0]), float(centre[1]), math.atan2(slot.out[0], slot.out[1]), slot.id, half))
                    got += 1
                    break
            if got >= want:
                break
    return out


def open_ground(site: Site, lanes: Sequence[Lane], taken: Sequence[Array], near: tuple[float, float], half: float, *,
                reach: float = 45.0) -> tuple[float, float] | None:
    """The free square of ``half`` metres each side nearest ``near``, within ``reach`` metres of it, or None.

    Free means clear of every outline in ``taken``, every lane, the plaza, the causeway and the hill, and 1.5 m inside the palisade.
    """
    ground = _Ground(site, lanes, wall=1.5)
    ground.placed = list(taken)
    for radius in np.arange(0.0, reach + 0.1, 2.5):
        for k in range(1 if radius == 0.0 else max(6, int(radius * 0.9))):
            a = 2.0 * math.pi * k / max(1, int(radius * 0.9)) if radius > 0.0 else 0.0
            x, z = near[0] + radius * math.cos(a), near[1] + radius * math.sin(a)
            square = np.array([[x - half, z - half], [x + half, z - half], [x + half, z + half], [x - half, z + half]])
            if ground.free(square, '', 1.0):
                return float(x), float(z)
    return None
