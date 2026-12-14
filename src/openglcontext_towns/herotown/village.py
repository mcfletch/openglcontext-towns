"""The village inside the palisade: lanes, the plot of every building, and the animal pens, as plain data.

The lanes run from the gate to the well, round the hill and out to the back lanes. Buildings stand along them, each on a rectangle
(a :class:`Slot`) whose wealth falls with its distance from the hill and its causeway, so the nicest houses are the ones nearest the
tavern. Nothing here builds a mesh or draws a building: ``derive_building`` turns a slot into a house.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import area, chaikin, clip_convex, distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.site import PLAZA_RADIUS, WELL, Site
from openglcontext_towns.rng import Stream

__all__ = ['Lane', 'Slot', 'Pen', 'Row', 'ROWS', 'village_lanes', 'place_slots', 'assign_roles', 'pens_of', 'wealth_at', 'ring_of', 'HALF_WIDTH', 'HILL_CLEAR']

Array = np.ndarray

#: Half the paved width of each kind of lane, metres: the gate lane and the ring lane are carts' ways, the rest are footpaths and tracks.
HALF_WIDTH = {'main': 3.7, 'street': 2.5, 'lane': 1.3}
#: How far from the platform's edge buildings stand at the nearest: the cliff's talus ends about 14 m out.
HILL_CLEAR = 14.5
#: How far inside the palisade a plot stands.
PALISADE_CLEAR = 4.5
#: The gap between a plot and the next along a lane, metres.
GAP = (0.8, 2.4)


@dataclass(frozen=True)
class Lane:
    """A way of the village: its kind (``main``, ``street`` or ``lane``) and its centre line (n, 2)."""

    id: str
    kind: str
    points: Array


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


def _smooth(points: Sequence[tuple[float, float]], rounds: int = 2) -> Array:
    return chaikin(np.array(points, dtype='f8'), rounds)


def village_lanes(site: Site) -> list[Lane]:
    """The lanes of the village. The ring lane goes round the hill at about 28 m from its edge; the back lanes lie outside it."""
    gate = site.gate
    def out(points: Sequence[tuple[float, float]], kx: float, kz: float) -> list[tuple[float, float]]:
        """``points`` moved away from the platform's middle by ``kx`` across and ``kz`` along, so lanes keep their shape as the hill's size changes."""
        return [(x * kx, (z + 11.0) * kz - 11.0) for x, z in points]

    ring = _smooth(out([(-9, 104), (-30, 103), (-47, 91), (-54, 62), (-55, 28), (-53, -14), (-50, -52), (-37, -76), (-12, -85),
                        (12, -85), (37, -76), (50, -52), (53, -14), (55, 28), (54, 62), (47, 91), (30, 103), (9, 104)], 1.1, 1.0))
    gate_lane = np.array([(gate[0], gate[1]), (0.0, 146.0), (0.0, 130.0), (0.0, 116.5)])
    back_w = _smooth(out([(-52, 100), (-72, 98), (-84, 66), (-88, 14), (-84, -36), (-70, -64)], 1.13, 1.0))
    back_e = _smooth(out([(52, 100), (72, 98), (84, 66), (88, 14), (84, -36), (70, -64)], 1.13, 1.0))
    south = _smooth([(0, 134), (-24, 133), (-46, 128), (-66, 116)])
    south_e = _smooth([(0, 134), (24, 133), (46, 128), (66, 116)])
    link_w = _smooth(out([(-55, 36), (-70, 40), (-84, 40)], 1.1, 1.0), 1)
    link_e = _smooth(out([(55, 36), (70, 40), (84, 40)], 1.1, 1.0), 1)
    link_nw = _smooth(out([(-50, -52), (-62, -56), (-70, -64)], 1.1, 1.0), 1)
    link_ne = _smooth(out([(50, -52), (62, -56), (70, -64)], 1.1, 1.0), 1)
    link_sw = _smooth(out([(-47, 91), (-62, 96), (-72, 98)], 1.1, 1.0), 1)
    link_se = _smooth(out([(47, 91), (62, 96), (72, 98)], 1.1, 1.0), 1)
    return [Lane('gate', 'main', gate_lane), Lane('ring', 'street', ring), Lane('south-w', 'street', south), Lane('south-e', 'street', south_e),
            Lane('back-w', 'lane', back_w), Lane('back-e', 'lane', back_e), Lane('link-w', 'lane', link_w), Lane('link-e', 'lane', link_e),
            Lane('link-nw', 'lane', link_nw), Lane('link-ne', 'lane', link_ne), Lane('link-sw', 'lane', link_sw), Lane('link-se', 'lane', link_se)]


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


class _Ground:
    """What a plot may not cover: the hill's band, the palisade, the plaza, the causeway, every lane and every plot already placed."""

    def __init__(self, site: Site, lanes: Sequence[Lane]) -> None:
        self.site = site
        self.lanes = lanes
        # a plot stays inside a ring shrunk toward the palisade's middle by about PALISADE_CLEAR
        centre = np.array(site.ring.mean(axis=0))
        scale = 1.0 - PALISADE_CLEAR / 112.0
        self.inner = centre + (site.ring - centre) * scale
        self.placed: list[Array] = []

    def free(self, polygon: Array, own: str, gap: float = 0.7) -> bool:
        """Whether ``polygon`` is clear of everything (see :meth:`blocked_by`)."""
        return self.blocked_by(polygon, own, gap) is None

    def blocked_by(self, polygon: Array, own: str, gap: float = 0.7) -> str | None:
        """The name of what ``polygon`` runs into (``palisade``, ``hill``, ``plaza``, ``causeway``, ``lane:<id>`` or ``plot``), or None where it is clear."""
        site = self.site
        mid = polygon.mean(axis=0)
        probes = np.vstack([polygon, mid[None, :], (polygon + np.roll(polygon, -1, axis=0)) / 2.0])
        if not points_in_polygon(probes, self.inner).all():
            return 'palisade'
        if (site.hill_distance(probes[:, 0], probes[:, 1]) < HILL_CLEAR).any():
            return 'hill'
        if (np.hypot(probes[:, 0] - WELL[0], probes[:, 1] - WELL[1]) < PLAZA_RADIUS + 3.5).any():
            return 'plaza'
        if (_causeway_distance(site, probes[:, 0], probes[:, 1]) < 12.0).any() and mid[1] < WELL[1] - PLAZA_RADIUS:
            return 'causeway'
        for lane in self.lanes:
            reach = HALF_WIDTH[lane.kind] + (0.3 if lane.id == own else 0.9)
            if (distance_to_polyline(probes, lane.points) < reach).any():
                return 'lane:' + lane.id
        grown = _grow(polygon, gap)
        for other in self.placed:
            shared = clip_convex(grown, other)
            if len(shared) >= 3 and area(shared) > 0.3:
                return 'plot'
        return None


def _grow(polygon: Array, by: float) -> Array:
    centre = polygon.mean(axis=0)
    v = polygon - centre
    n = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return centre + v + v / n * by


def _frame(points: Array, s: float, side: float) -> tuple[Array, Array, Array]:
    """The point at arclength ``s`` along a polyline, the unit tangent there, and the unit normal on ``side`` (+1 left of travel, -1 right)."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    x = float(np.interp(s, along, points[:, 0]))
    z = float(np.interp(s, along, points[:, 1]))
    k = int(np.clip(np.searchsorted(along, s) - 1, 0, len(points) - 2))
    t = points[k + 1] - points[k]
    t = t / max(float(np.linalg.norm(t)), 1e-9)
    return np.array([x, z]), t, np.array([-t[1], t[0]]) * side


@dataclass(frozen=True)
class Row:
    """A run of plots along one side of a lane: ``count`` plots spread evenly over its length, each of ``role`` (``house`` or ``pen``)."""

    lane: str
    side: int
    count: int
    role: str = 'house'


#: The rows of the village: the inner side of the ring lane crowds the hill, the outer side and the gate lane follow, the back lanes and the
#: south streets hold what is left, pens among them.
ROWS = (Row('ring', 1, 12), Row('ring', -1, 8), Row('gate', 1, 3), Row('gate', -1, 3), Row('south-w', 1, 4), Row('south-e', -1, 4),
        Row('back-w', 1, 5), Row('back-e', -1, 5), Row('back-w', -1, 2, 'pen'), Row('back-e', 1, 2, 'pen'), Row('south-w', -1, 1, 'pen'),
        Row('south-e', 1, 1, 'pen'), Row('link-w', 1, 2), Row('link-w', -1, 2), Row('link-e', 1, 2), Row('link-e', -1, 2))


def place_slots(site: Site, lanes: Sequence[Lane], seed: int, rows: Sequence[Row] = ROWS) -> list[Slot]:
    """The ground of every building and pen: for each row, ``count`` plots spread over the lane's length, each moved along until one fits.

    A plot is as wide as its wealth allows, 4.6 m for the poorest ground to 10.5 m for the richest, and as deep as the ground lets it be up
    to 24 m. :func:`assign_roles` gives the smithy, the bakery and the barns.
    """
    by_id = {lane.id: lane for lane in lanes}
    ground = _Ground(site, lanes)
    slots: list[Slot] = []
    for row in rows:
        lane = by_id[row.lane]
        length = float(np.linalg.norm(np.diff(lane.points, axis=0), axis=1).sum())
        stream = Stream(seed, 'slots', lane.id, row.side, row.role)
        pitch = length / row.count
        for n in range(row.count):
            anchor = (n + 0.5) * pitch + stream.child('j', n).uniform(-0.12, 0.12) * pitch
            for shift in (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 12.0, -12.0):
                s = anchor + shift
                if not 2.0 < s < length - 2.0:
                    continue
                centre, tangent, normal = _frame(lane.points, s, row.side)
                w0 = float(wealth_at(site, centre[0:1], centre[1:2])[0])
                width = (4.6 + 5.9 * w0 ** 1.2) * stream.child('w', n).uniform(0.9, 1.15)
                depth_wish = (10.0 + 14.0 * w0) * stream.child('d', n).uniform(0.85, 1.1)
                if row.role == 'pen':
                    width, depth_wish = stream.child('pw', n).uniform(9.0, 12.0), stream.child('pd', n).uniform(7.5, 10.0)
                found = None
                for shrink in (1.0, 0.82, 0.66):
                    depth = max(7.5 if row.role == 'pen' else 9.0, depth_wish * shrink)
                    mid, t, nrm = _frame(lane.points, s, row.side)
                    front = mid + nrm * (HALF_WIDTH[lane.kind] + 0.8)
                    slot = Slot('s%02d-%s%+d-%d' % (len(slots), lane.id, row.side, n), row.role, float(front[0]), float(front[1]),
                                (float(-nrm[0]), float(-nrm[1])), width, depth, w0, 0.0, lane.id, 'street' if lane.kind in ('main', 'street') else 'lane')
                    if ground.free(slot.polygon, lane.id):
                        found = slot
                        break
                if found is not None:
                    c = found.polygon.mean(axis=0)
                    wealth = float(wealth_at(site, c[0:1], c[1:2])[0])
                    age = float(np.clip(0.2 + 0.7 * (1.0 - wealth) + stream.child('a', n).uniform(-0.1, 0.1), 0.0, 1.0))
                    slots.append(Slot(found.id, found.role, found.x, found.z, found.out, found.width, found.depth, wealth, age, found.lane, found.plot_kind))
                    ground.placed.append(found.polygon)
                    break
    return slots


def assign_roles(slots: Sequence[Slot], site: Site, seed: int, *, barns: int = 3) -> list[Slot]:
    """``slots`` with the bakery beside the well, the smithy on the gate lane and the poorest large plots as barns.

    Exactly one slot is the bakery and one the smithy: the plots nearest the well on the gate lane's east side and half way along its west side.
    """
    out = list(slots)
    gate = [i for i, s in enumerate(out) if s.lane == 'gate']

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
    edge = sorted((i for i, s in enumerate(out) if s.role == 'house' and s.lane in ('back-w', 'back-e', 'south-w', 'south-e') and s.wealth < 0.3),
                  key=lambda i: -out[i].width * out[i].depth)
    for index in edge[:barns]:
        s = out[index]
        out[index] = Slot(s.id, 'barn', s.x, s.z, s.out, s.width, s.depth, s.wealth, s.age, s.lane, s.plot_kind)
    return out


def pens_of(slots: Sequence[Slot], seed: int) -> list[Pen]:
    """The pens: one for each ``pen`` slot, its kind drawn from the slot's place, with its gate toward the lane."""
    kinds = ('pigs', 'sheep', 'cattle', 'hens')
    out: list[Pen] = []
    for slot in (s for s in slots if s.role == 'pen'):
        gate = math.atan2(slot.out[0], slot.out[1])
        out.append(Pen(slot.id, Stream(seed, 'pen', slot.id).choice(kinds), slot.polygon, gate))
    return out
