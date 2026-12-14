"""The lanes of the hero town's village: a gate lane to the well, lanes that leave the plaza and skirt the hill's foot, and the branches and
spurs that run off them.

The network is data and depends on the hill alone: every lane is placed relative to the hill's contour or to a lane it branches from, so a
hill of another size moves the lanes with it. The palisade is drawn round the network (``site.palisade_ring``) and the houses are packed
along it (``village.place_slots``).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.cliffs import CliffHill
from openglcontext_towns.geometry import chaikin
from openglcontext_towns.rng import Stream

__all__ = ['Lane', 'lane_network', 'hill_clearance', 'rim_point', 'junctions', 'branch_point', 'HALF_WIDTH', 'WELL', 'PLAZA_RADIUS', 'GATE',
           'ROAD_Z', 'HILL_CLEAR', 'plaza_radius', 'plaza_entries']

Array = np.ndarray

#: The well and the open ground round it.
WELL = (0.0, 108.0)
PLAZA_RADIUS = 8.5
#: The gate: the middle of the palisade's south edge. The road runs east and west at ROAD_Z, 13 m outside it.
GATE = (0.0, 155.8)
ROAD_Z = GATE[1] + 13.0
#: Half the paved width of each kind of lane, metres: the gate lane is a carts' way, the streets are wide enough for one cart, the rest are
#: footpaths and tracks.
HALF_WIDTH = {'main': 3.2, 'street': 2.3, 'lane': 1.4}
#: How far from the platform's edge a building stands at the nearest, at the least: the cliffs' talus ends about 14 m out.
HILL_CLEAR = 14.5


@dataclass(frozen=True)
class Lane:
    """A way of the village: its kind (``main``, ``street`` or ``lane``), its centre line (n, 2) and how far plots reach from it each side."""

    id: str
    kind: str
    points: Array
    reach: float = 20.0

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


def rim_point(hill: CliffHill, bearing: float, offset: float) -> Array:
    """The point ``offset`` metres outside the platform's edge along ``bearing`` degrees from the platform's middle (0 south, 90 east, 180 north)."""
    platform = hill.platform
    centre = np.array(platform.centre, dtype='f8')
    direction = np.array([math.sin(math.radians(bearing)), math.cos(math.radians(bearing))])
    lo, hi = 0.0, 400.0
    for _ in range(36):
        mid = (lo + hi) / 2.0
        p = centre + direction * mid
        if float(platform.signed_distance(np.array([p[0]]), np.array([p[1]]))[0]) < offset:
            lo = mid
        else:
            hi = mid
    return centre + direction * hi


def hill_clearance(hill: CliffHill) -> float:
    """How far from the platform's edge the hill's faces and their talus reach at the most, plus a margin, metres; never under ``HILL_CLEAR``."""
    points, normals = hill.platform.contour(3.0)
    q = points + normals
    _d, reach = hill.band(q[:, 0], q[:, 1])
    return float(max(HILL_CLEAR, float(reach.max()) + 1.5))


def branch_point(lane: Lane, fraction: float) -> Array:
    """The point a ``fraction`` of the way along ``lane`` (0 at its first point, 1 at its last)."""
    seg = np.linalg.norm(np.diff(lane.points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    s = float(np.clip(fraction, 0.0, 1.0)) * along[-1]
    return np.array([np.interp(s, along, lane.points[:, 0]), np.interp(s, along, lane.points[:, 1])])


def _wander(points: Sequence[Array | tuple[float, float]], stream: Stream, amount: float, rounds: int = 3) -> Array:
    """A smooth line through ``points`` with the interior ones moved by up to ``amount`` metres, the ends kept."""
    pts = np.array(points, dtype='f8')
    for k in range(1, len(pts) - 1):
        pts[k] += (stream.uniform(-amount, amount), stream.uniform(-amount, amount))
    return chaikin(pts, rounds)


def _plaza_edge(angle: float, extra: float = 0.0) -> Array:
    """The point on the plaza's rim at ``angle`` degrees (0 east, 90 south, 180 west), ``extra`` metres beyond it."""
    a = math.radians(angle)
    r = PLAZA_RADIUS + extra
    return np.array([WELL[0] + r * math.cos(a), WELL[1] + r * math.sin(a)])


def lane_network(hill: CliffHill, seed: int) -> list[Lane]:
    """The lanes: the gate lane, two streets from the plaza round the hill's foot, and the branches off them.

    The west street climbs the causeway's west side and follows the hill's foot to the north-west, where it ends in a yard; the east street
    leaves the plaza on the other side, runs shorter and ends in a farmyard on the east flank. Branches run out from the gate lane
    to the south-west and the south-east, a link joins the west branch to the west street, and spurs end in yards.
    """
    s = Stream(seed, 'lanes')
    foot = hill_clearance(hill) + 6.5
    causeway = np.asarray(hill.causeway.points, dtype='f8')
    foot_of_causeway = causeway[-1]

    def rim(bearing: float, offset: float) -> Array:
        return rim_point(hill, bearing, offset)

    # the gate lane: out of the gate at right angles to the wall, a gentle bend, into the plaza's south side
    bend = s.child('gate').uniform(-2.0, 2.0)
    gate_lane = chaikin(np.array([GATE, (GATE[0], GATE[1] - 6.0), (GATE[0] + bend, 144.0), (GATE[0] - bend * 0.6, 132.0),
                                  (GATE[0] + bend * 0.3, 124.0), (WELL[0], WELL[1] + PLAZA_RADIUS)]), 3)
    lanes: list[Lane] = [Lane('gate', 'main', gate_lane, 18.0)]

    # the west street: from the plaza's west side up beside the causeway, then along the foot of the hill to the north-west
    wob = s.child('w')
    west = _wander([_plaza_edge(176), _plaza_edge(176, 9.0) + (-4.0, -6.0), (foot_of_causeway[0] - 20.0, foot_of_causeway[1] - 4.0),
                    *[rim(b, foot + wob.uniform(-1.0, 6.0) + (10.0 if b > -45.0 else 0.0)) for b in range(-36, -131, -13)]], wob, 1.6)
    lanes.append(Lane('west', 'street', west, 19.0))

    # the east street: from the plaza's east side, further out than the west one, to a farmyard on the east flank
    wob = s.child('e')
    east = _wander([_plaza_edge(8), _plaza_edge(8, 10.0) + (4.0, -10.0), (foot_of_causeway[0] + 26.0, foot_of_causeway[1] - 8.0),
                    *[rim(b, foot + wob.uniform(-1.0, 7.0) + (12.0 if b < 45.0 else 0.0)) for b in range(34, 85, 12)]], wob, 1.6)
    lanes.append(Lane('east', 'street', east, 19.0))

    # the south-west branch: off the gate lane, out and round toward the west, ending in a farmyard
    wob = s.child('sw')
    start = branch_point(lanes[0], 0.28)
    sw = _wander([start, start + (-14.0, -4.0), (-40.0, 128.0), (-62.0, 118.0), (-72.0, 100.0), (-70.0, 84.0)], wob, 2.4)
    lanes.append(Lane('south-west', 'lane', sw, 16.0))

    # the south-east branch: off the gate lane nearer the plaza, running east and a little north
    wob = s.child('se')
    start = branch_point(lanes[0], 0.52)
    se = _wander([start, start + (15.0, 2.0), (38.0, 125.0), (60.0, 118.0), (76.0, 106.0), (82.0, 90.0)], wob, 2.4)
    lanes.append(Lane('south-east', 'lane', se, 16.0))

    # a link from the south-west branch up to the west street
    wob = s.child('link-w')
    link_w = _wander([branch_point(lanes[3], 0.72), (-62.0, 96.0), (-56.0, 70.0), branch_point(lanes[1], 0.34)], wob, 2.0)
    lanes.append(Lane('link-west', 'lane', link_w, 16.0))

    # spurs: a yard off the west street at the north-west, a farm lane off the east street, a back lane off the south-east branch
    wob = s.child('spur-nw')
    anchor = branch_point(lanes[1], 0.74)
    out_n = rim(-112.0, foot + 28.0)
    spur_nw = _wander([anchor, (anchor + out_n) / 2.0 + (-4.0, 2.0), out_n], wob, 2.0, 2)
    lanes.append(Lane('spur-north-west', 'lane', spur_nw, 16.0))

    wob = s.child('spur-e')
    anchor = branch_point(lanes[2], 0.62)
    far_e = anchor + (30.0, -8.0)
    spur_e = _wander([anchor, anchor + (14.0, -2.0), far_e], wob, 2.0, 2)
    lanes.append(Lane('spur-east', 'lane', spur_e, 16.0))

    wob = s.child('back-se')
    anchor = branch_point(lanes[4], 0.45)
    back = _wander([anchor, anchor + (-4.0, -16.0), anchor + (2.0, -28.0)], wob, 1.5, 2)
    lanes.append(Lane('back-south-east', 'lane', back, 15.0))
    return lanes


def junctions(lanes: Sequence[Lane], tolerance: float = 1.2) -> list[tuple[str, str, Array]]:
    """The places where the end of one lane meets another lane or the plaza: ``(lane, other, point)``, ``other`` being ``'plaza'`` for the plaza."""
    from openglcontext_towns.geometry import distance_to_polyline
    found: list[tuple[str, str, Array]] = []
    for lane in lanes:
        for end in (lane.points[0], lane.points[-1]):
            e = end[None, :]
            if abs(math.hypot(end[0] - WELL[0], end[1] - WELL[1]) - PLAZA_RADIUS) < tolerance + 0.3:
                found.append((lane.id, 'plaza', end))
                continue
            for other in lanes:
                if other.id != lane.id and float(distance_to_polyline(e, other.points)[0]) < tolerance:
                    found.append((lane.id, other.id, end))
                    break
    return found


def plaza_entries(lanes: Sequence[Lane], hill: CliffHill) -> list[float]:
    """The angles (radians, ``atan2(z, x)`` about the well) at which a lane or the causeway meets the plaza."""
    ends = [end for _lane, other, end in junctions(lanes) if other == 'plaza']
    ends.append(np.asarray(hill.causeway.points, dtype='f8')[-1])
    return [math.atan2(float(e[1]) - WELL[1], float(e[0]) - WELL[0]) for e in ends]


def plaza_radius(angle: Array | float, entries: Sequence[float], seed: int = 0) -> Array:
    """The radius of the paving at ``angle`` about the well: about 90 % of ``PLAZA_RADIUS`` with a slow swell, reaching all of it where a way enters."""
    a = np.asarray(angle, dtype='f8')
    s = Stream(seed, 'plaza')
    base = 0.9 + 0.05 * np.sin(3.0 * a + s.uniform(0.0, math.tau)) + 0.035 * np.sin(5.0 * a + s.uniform(0.0, math.tau))
    reach = np.zeros_like(a)
    for entry in entries:
        d = (a - entry + math.pi) % math.tau - math.pi
        reach = np.maximum(reach, np.exp(-0.5 * (d / 0.3) ** 2))
    return PLAZA_RADIUS * (base + (1.0 - base) * reach)
