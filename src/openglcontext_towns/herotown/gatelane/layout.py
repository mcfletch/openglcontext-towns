"""Where everything in the gate lane stands.

Metres, x east and z south, as the hero town is. The gate is at :data:`GATE_Z`; the lane runs north from it, between the two house
fronts :data:`WEST_LINE` and :data:`EAST_LINE`, opens into the well yard and narrows again toward the causeway up the hill. Houses
stand edge to edge along both lines (row 0); more stand behind them, filling the ground out to the palisade. Upper floors jetty out
over the lane, so the sky is a slot. All of it is plain numbers, derived from a seed: nothing here draws.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from openglcontext_towns.cliffs import CliffHill
from openglcontext_towns.herotown.site import TOP_RISE
from openglcontext_towns.house import front_door_span
from openglcontext_towns.rng import Stream

__all__ = ['House', 'Item', 'Gatelane', 'plan_gatelane', 'footprint', 'rects_overlap', 'inside', 'open_width', 'centre_x', 'overhang',
           'blocking_houses', 'wall_mount', 'lane_torches', 'ground_material', 'ground_rise', 'old_road_x', 'village_polygon', 'open_polygon',
           'door_span', 'in_street', 'street_height', 'ground_height',
           'GATE_Z', 'GATE_HALF', 'WELL', 'LINES', 'WEST_LINE', 'EAST_LINE', 'WALL_LINE', 'PAVED', 'TOWER_SEEN', 'YARD_VIEW', 'walk_route',
           'SLICE_GROUND', 'RING_WAY', 'RING_HALF', 'SECTORS', 'TOWERS', 'ring_distance',
           'PASSAGE_WIDTH', 'DOOR_OUT', 'STREET_MARGIN']

Array = np.ndarray

#: Where the gate stands, on the lane's axis: the palisade's gate leaves are on this line.
GATE_Z = 156.0
#: Half the width of the gate-house along the wall.
GATE_HALF = 5.6
#: The well, off the lane's axis so that it does not stand in the view up the lane.
WELL = (2.6, 108.0)
#: The finial of the tavern's tower, in metres above the village's ground, which every view up the lane ends on.
TOWER_SEEN = (0.4, TOP_RISE + 22.7, 5.0)
#: Where in the well yard the tower is looked at from, (x, z).
YARD_VIEW = (-3.5, 113.5)

#: The middle of the way up: the causeway's own line, from the well yard to under the stronghold's gate.
APPROACH: Array = np.array([(-2.0, 101.0), (-4.0, 96.0), (0.0, 89.0), (8.0, 80.0), (10.0, 68.0), (5.0, 56.0), (-1.6, 45.6)])
#: How far each front stands from the middle of the way up: the causeway and a gutter's width beside it.
VERGE = 3.2
#: The width of the carriage way through a house.
PASSAGE_WIDTH = 1.9
#: How far in front of a door the ground its sill matches is read, metres.
DOOR_OUT = 0.3
#: How far behind a front line the street stays level: more than a paving cell's diagonal, so each corner of a cell at a door is level.
STREET_MARGIN = 0.6


def _verge(line: Array, offset: float) -> Array:
    """``line``, heading north, moved ``offset`` metres to its west (east if negative), its corners kept sharp."""
    steps = np.diff(line, axis=0)
    steps = steps / np.linalg.norm(steps, axis=1)[:, None]
    west = np.stack([steps[:, 1], -steps[:, 0]], axis=1)
    before, after = np.concatenate([west[:1], west]), np.concatenate([west, west[-1:]])
    middle = before + after
    middle /= np.linalg.norm(middle, axis=1)[:, None]
    return line + middle * (offset / np.sum(middle * before, axis=1))[:, None]


#: The house fronts along the west and the east of the open ground, from the gate northwards (z falling).
WEST_LINE: Array = np.concatenate([np.array([(-3.8, 154.8), (-3.3, 151.0), (-2.3, 147.6), (-1.7, 144.0), (-2.1, 137.5), (-1.7, 131.0),
                                             (-1.6, 124.0), (-1.7, 118.6), (-1.9, 115.6), (-6.6, 114.2), (-7.5, 108.0), (-6.8, 102.6)]),
                                   _verge(APPROACH, VERGE)])
EAST_LINE: Array = np.concatenate([np.array([(3.9, 154.8), (2.9, 151.0), (2.2, 147.6), (1.6, 144.0), (1.1, 137.5), (1.5, 131.0),
                                             (1.6, 124.0), (1.4, 118.6), (1.7, 115.6), (6.5, 114.4), (7.7, 108.0), (6.9, 102.0)]),
                                   _verge(APPROACH, -VERGE)])
LINES = {'west': WEST_LINE, 'east': EAST_LINE}

#: The ground the gate lane's own houses stand in: from the hill's foot west of the causeway, round the gate, to its foot east of it.
SLICE_GROUND: Array = np.array([(-17.0, 37.0), (-22.0, 52.0), (-22.0, 70.0), (-28.0, 86.0), (-29.0, 112.0), (-27.0, 137.0), (-19.0, 151.0),
                                (-10.0, GATE_Z), (-GATE_HALF, GATE_Z), (GATE_HALF, GATE_Z), (10.0, GATE_Z), (20.0, 150.0), (28.0, 137.0),
                                (30.0, 112.0), (29.0, 90.0), (25.0, 68.0), (21.0, 52.0), (17.0, 37.0)])
#: The middle of the lane that goes round the hill's foot, from beside the causeway on the east, north about, to beside it on the west.
RING_WAY: Array = np.array([(31.0, 45.0), (39.5, 31.0), (43.0, 18.0), (42.3, 10.0), (40.5, 1.6), (39.4, -5.9), (40.6, -13.8), (42.3, -22.7),
                            (43.4, -32.6), (43.0, -43.3), (34.5, -61.8), (12.7, -69.0), (0.8, -67.3), (-14.5, -68.0), (-30.1, -65.3),
                            (-43.0, -55.0), (-48.5, -38.7), (-45.0, -21.1), (-41.7, -5.6), (-40.6, 10.4), (-41.0, 16.4), (-38.5, 29.0), (-33.0, 43.0)])
#: Half the width of the ring lane.
RING_HALF = 1.7
#: The quarters the ring is divided into, each a tile of its own.
SECTORS = ('ring-east', 'ring-north', 'ring-west')
#: The palisade beyond the ring, from the slice's wall on the east, north about the hill, to the slice's wall on the west.
_ROUND: Array = np.array([(29.0, 90.0), (44.0, 61.0), (52.0, 34.0), (56.0, 17.0), (55.0, 0.0), (58.0, -21.0), (58.0, -47.0), (45.0, -73.0),
                          (11.0, -85.0), (-15.0, -84.0), (-35.0, -80.0), (-55.0, -63.0), (-63.0, -36.0), (-60.0, -18.0), (-57.0, -4.0), (-56.0, 13.0),
                          (-52.0, 34.0), (-44.0, 61.0), (-28.0, 86.0)])
#: The palisade, closed: round the gate and round the hill.
WALL_LINE: Array = np.concatenate([SLICE_GROUND[3:15], _ROUND, SLICE_GROUND[3:4]])
#: Where the palisade's watch towers stand.
TOWERS = ((-29.0, 112.0), (20.0, 150.0), (44.0, 61.0), (45.0, -73.0), (-35.0, -80.0), (-63.0, -36.0), (-44.0, 61.0))

#: The materials a way or a yard is paved or trodden with; nothing else lies on the ground inside the wall.
PAVED = frozenset({'cobble_wet', 'cobble_grey', 'flagstone', 'mud', 'stone_dark', 'yard_mud', 'dirt_dark'})

#: The plasters and roofs of common people's houses, each with its weight: the poorer lower by the gate, a few tiles up by the hill.
_PLASTER = (('plaster_worn', 3.0), ('plaster_grey', 2.0), ('plaster_ochre', 2.0), ('plaster_cream', 1.5), ('plaster_terracotta', 0.8),
            ('plaster_damaged', 0.8))
_POOR_ROOFS = (('thatch_grey', 3.0), ('thatch_gold', 1.5), ('roof_planks', 2.5), ('roof_tile_brown', 1.0))
_BETTER_ROOFS = (('roof_tile_brown', 2.0), ('roof_tile_red', 1.0), ('roof_slate', 1.0), ('thatch_grey', 1.0), ('roof_planks', 1.0))
_TIMBERS = (('oak_weathered', 2.0), ('oak_dark', 2.0), ('oak_mid', 1.0))
_SHUTTERS = (('shutter_brown', 3.0), ('shutter_green', 1.5), ('shutter_red', 0.7), ('shutter_blue', 0.5))


@dataclass(frozen=True)
class House:
    """One house: its front edge from ``start`` (the end nearer the gate) to ``end``, the way ``out`` of its front, and how it is made."""

    id: str
    side: str
    row: int
    start: Array
    end: Array
    out: Array
    depth: float
    storeys: tuple[float, ...]
    jetty: tuple[float, ...]
    wealth: float
    ridge: str
    pitch: float
    roof: str
    plaster: str
    timber: str
    shutters: str
    door: float
    stone_storeys: int = 0
    passage: float | None = None
    lit: float = 0.6
    facade: str = 'timber'
    centre: Array = field(init=False)
    width: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'centre', (self.start + self.end) / 2.0 - self.out * self.depth / 2.0)
        object.__setattr__(self, 'width', math.hypot(*(self.end - self.start)))

    @property
    def yaw(self) -> float:
        return math.atan2(self.out[0], self.out[1])

    @property
    def along(self) -> Array:
        """The unit direction of the house's local x, left to right as seen from the street."""
        return np.array([self.out[1], -self.out[0]])

    @property
    def origin(self) -> Array:
        """The left end of the front seen from the street, the origin of the house's own frame."""
        return self.start if np.dot(self.end - self.start, self.along) > 0 else self.end

    def front_point(self, s: float, out: float = 0.0) -> Array:
        """The point ``s`` metres along the front from its origin and ``out`` metres in front of it."""
        return self.origin + self.along * s + self.out * out

    def height(self) -> float:
        """How high the roof's ridge stands over the ground floor, about."""
        span = self.depth if self.ridge == 'x' else self.width
        return sum(self.storeys) + min(3.9, math.tan(math.radians(self.pitch)) * span / 2.0)


@dataclass(frozen=True)
class Item:
    """A thing standing or hanging by a house front: its kind, where (``y`` is above the ground), how it is turned and how far it reaches from its centre."""

    kind: str
    x: float
    z: float
    y: float
    yaw: float
    reach: float
    house: str


@dataclass(frozen=True)
class Gatelane:
    seed: int
    houses: tuple[House, ...]
    clutter: tuple[Item, ...]


# -- the ground between the fronts ----------------------------------------------------------------

def _x_at(line: Array, z: float) -> float | None:
    z_values = line[::-1, 1]
    if not z_values[0] <= z <= z_values[-1]:
        return None
    return float(np.interp(z, z_values, line[::-1, 0]))


def open_width(z: float) -> float:
    """Metres between the west and the east fronts at ``z``."""
    west, east = _x_at(WEST_LINE, z), _x_at(EAST_LINE, z)
    return 0.0 if west is None or east is None else east - west


def centre_x(z: float) -> float | None:
    """The middle of the open ground at ``z``, or None beyond its ends."""
    west, east = _x_at(WEST_LINE, z), _x_at(EAST_LINE, z)
    return None if west is None or east is None else (west + east) / 2.0


def open_polygon() -> Array:
    """The outline of the lane and the yard."""
    return np.concatenate([WEST_LINE, EAST_LINE[::-1]])


def village_polygon() -> Array:
    """The ground inside the wall."""
    return WALL_LINE


def ring_distance(x: Array, z: Array) -> Array:
    """Metres from each (x, z) to the middle of the ring lane."""
    points = np.stack(np.broadcast_arrays(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')), axis=-1)[..., None, :]
    a, b = RING_WAY[:-1], RING_WAY[1:]
    seg = b - a
    t = np.clip(np.sum((points - a) * seg, axis=-1) / np.sum(seg * seg, axis=1), 0.0, 1.0)
    return np.min(np.linalg.norm(a + seg * t[..., None] - points, axis=-1), axis=-1)  # type: ignore[no-any-return]


def door_span(house: House) -> tuple[float, float]:
    """The two sides of the house's front door, metres along its front from its origin."""
    arch = None
    if house.passage is not None:
        left = max(0.4, min(house.width - PASSAGE_WIDTH - 0.4, house.passage * house.width - PASSAGE_WIDTH / 2.0))
        arch = (left, left + PASSAGE_WIDTH)
    return front_door_span(house.width, house.door, arch)


# -- the level of the street ------------------------------------------------------------------------

def in_street(x: float, z: float) -> bool:
    """Whether (x, z) is on the way up, between the house fronts or just behind them."""
    if z >= APPROACH[0, 1]:
        return False
    point = np.array((float(x), float(z)))
    return inside(open_polygon(), point) or min(_distance_to_line(WEST_LINE, point), _distance_to_line(EAST_LINE, point)) < STREET_MARGIN


def _street_mask(x: Array, z: Array) -> Array:
    return np.vectorize(in_street, otypes=[bool])(x, z)


def street_height(hill: CliffHill, x: Array, z: Array) -> Array:
    """The land the paving is laid on at each (x, z).

    Up the hill the street is level from front to front at the causeway's level, so that no door stands below the road; elsewhere it
    is the hill's own bed.
    """
    x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
    level = np.maximum(hill.terrain_height(x, z), hill.road_level(x, z))
    return np.where(_street_mask(x, z), level, hill.bed_height(x, z))  # type: ignore[no-any-return]


def ground_height(hill: CliffHill, x: float, z: float) -> float:
    """The height of what is stood on at (x, z): the level street up the hill, and the hill's surface elsewhere."""
    if in_street(x, z):
        return float(max(float(hill.terrain_height(x, z)), float(hill.road_level(x, z))))
    return float(hill.height(x, z))


def inside(polygon: Array, point: Sequence[float] | Array) -> bool:
    """Whether ``point`` lies inside ``polygon`` (even-odd rule)."""
    x, z = float(point[0]), float(point[1])
    a, b = polygon, np.roll(polygon, -1, axis=0)
    crosses = (a[:, 1] > z) != (b[:, 1] > z)
    with np.errstate(divide='ignore', invalid='ignore'):
        at = a[:, 0] + (z - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(crosses & (x < at)) % 2)


def _distance_to_line(line: Array, point: Array) -> float:
    a, b = line[:-1], line[1:]
    seg = b - a
    t = np.clip(np.sum((point - a) * seg, axis=1) / np.maximum(np.sum(seg * seg, axis=1), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + seg * t[:, None] - point, axis=1)))


def wall_mount(plan: Gatelane, x: float, z: float, reach: float = 3.5) -> tuple[Array, Array] | None:
    """Where a bracket wanted near ``(x, z)`` is fixed: the point on the nearest house's ground-floor front, and the way out from it.

    ``reach`` is the farthest a front may be from ``(x, z)``; None where no house front is that near.
    """
    here = np.array([x, z], dtype='f8')
    best: tuple[float, Array, Array] | None = None
    for house in plan.houses:
        edge = house.end - house.start
        t = float(np.clip(np.dot(here - house.start, edge) / max(float(np.dot(edge, edge)), 1e-12), 0.1, 0.9))
        point = house.start + edge * t
        away = float(np.linalg.norm(point - here))
        if away <= reach and (best is None or away < best[0]):
            best = (away, point, house.out)
    return None if best is None else (best[1], best[2])


#: Where along the lane a torch is wanted, from the gate up to the yard.
TORCH_WANTS = ((-2.0, 137.8), (1.4, 130.5), (-1.5, 122.8), (1.7, 116.0), (-3.1, 100.0), (-3.2, 151.2))


def lane_torches(plan: Gatelane) -> list[tuple[Array, Array]]:
    """The ``(point, out)`` of each torch of the lane, fixed on a house front (:func:`wall_mount`); a wanted place with no front near has none."""
    mounts = (wall_mount(plan, x, z) for x, z in TORCH_WANTS)
    return [mount for mount in mounts if mount is not None]


# -- houses ---------------------------------------------------------------------------------------

def footprint(house: House, shrink: float = 0.0, jetty: bool = False) -> Array:
    """The corners (4, 2) of the ground the house stands on, each drawn ``shrink`` metres toward its middle; with ``jetty``, of its widest floor."""
    reach = sum(house.jetty) if jetty else 0.0
    front = np.array([house.start + house.out * reach, house.end + house.out * reach])
    back = np.array([house.end - house.out * house.depth, house.start - house.out * house.depth])
    corners = np.concatenate([front, back])
    if shrink:
        middle = corners.mean(axis=0)
        offsets = corners - middle
        length = np.linalg.norm(offsets, axis=1, keepdims=True)
        corners = middle + offsets * np.maximum(length - shrink, 0.0) / np.maximum(length, 1e-9)
    return corners


def rects_overlap(a: Array, b: Array) -> bool:
    """Whether two convex quadrilaterals overlap (the separating axis test)."""
    for quad in (a, b):
        for i in range(4):
            edge = quad[(i + 1) % 4] - quad[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def overhang(plan: Gatelane, side: str, z: float) -> float:
    """How far the ``side``'s upper floors reach over the lane at ``z``."""
    reach = 0.0
    for house in plan.houses:
        if house.row or house.side != side or abs(house.out[0]) < 0.7:
            continue
        low, high = sorted((float(house.start[1]), float(house.end[1])))
        if low <= z <= high:
            reach = max(reach, sum(house.jetty))
    return reach


def _pieces(line: Array) -> list[Array]:
    """The runs of ``line`` that are near straight: it is broken where it turns more than 25 degrees."""
    out, start = [], 0
    for i in range(1, len(line) - 1):
        before, after = line[i] - line[i - 1], line[i + 1] - line[i]
        turn = math.acos(float(np.clip(np.dot(before, after) / (np.linalg.norm(before) * np.linalg.norm(after)), -1.0, 1.0)))
        if turn > math.radians(25.0):
            out.append(line[start:i + 1])
            start = i
    out.append(line[start:])
    return out


def _cuts(piece: Array, stream: Stream) -> list[Array]:
    """The points that cut ``piece`` into house fronts 3.3 to 5.6 m wide."""
    seg = np.linalg.norm(np.diff(piece, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(along[-1])
    count = max(1, round(length / 4.4))
    marks = [0.0]
    for k in range(1, count):
        marks.append(length * (k + stream.child('cut', k).uniform(-0.18, 0.18)) / count)
    marks.append(length)
    return [np.array([np.interp(s, along, piece[:, 0]), np.interp(s, along, piece[:, 1])]) for s in marks]


def _make(stream: Stream, ident: str, side: str, row: int, start: Array, end: Array, out: Array, depth: float) -> House:
    """A house on the front ``start`` to ``end``: its heights, materials and where its door is."""
    z = float((start[1] + end[1]) / 2.0)
    wealth = float(np.clip((150.0 - z) / 70.0 + stream.child('w').uniform(-0.15, 0.15), 0.05, 0.8))
    near_gate = z > 140.0
    in_view = z < 101.0 and row == 0            # the houses on the way up stay low, so the tower is seen over them
    if in_view:
        # the way bends west below the yard, and the fronts on its inner side stand in the line to the tower
        levels = 2 if side == 'east' and z > 88.0 else 2 + int(stream.child('n').chance(0.6))
    elif row >= 4:
        levels = 2
    elif near_gate:
        levels = 2 + int(stream.child('n').chance(0.5))
    else:
        levels = 3 if stream.child('n').chance(0.75) else (4 if row == 0 and stream.child('n4').chance(0.5) else 2)
    storeys = (stream.child('g').uniform(2.5, 2.8),) + tuple(stream.child('h', k).uniform(2.2, 2.45) for k in range(1, levels))
    steps = [stream.child('j', k).uniform(0.6, 1.4) for k in range(1, levels)]
    reach = stream.child('jt').uniform(0.55, 0.95) if row == 0 else stream.child('jt').uniform(0.2, 0.5)
    jetty = (0.0,) + tuple(reach * s / sum(steps) for s in steps)
    width = float(np.linalg.norm(end - start))
    ridge = 'z' if width < 5.0 and stream.child('r').chance(0.55) else 'x'
    roofs = _BETTER_ROOFS if wealth > 0.55 else _POOR_ROOFS
    roof = stream.child('roof').choice([n for n, _ in roofs], [w for _, w in roofs])
    pitch = stream.child('pitch').uniform(48.0, 55.0) if roof.startswith('thatch') else stream.child('pitch').uniform(44.0, 54.0)
    return House(ident, side, row, start, end, out, depth, storeys, jetty, wealth, ridge, pitch, roof,
                 stream.child('pl').choice([n for n, _ in _PLASTER], [w for _, w in _PLASTER]),
                 stream.child('tb').choice([n for n, _ in _TIMBERS], [w for _, w in _TIMBERS]),
                 stream.child('sh').choice([n for n, _ in _SHUTTERS], [w for _, w in _SHUTTERS]),
                 door=stream.child('door').uniform(0.08, 0.6), stone_storeys=int(wealth > 0.45 and stream.child('st').chance(0.6)),
                 lit=stream.child('lit').uniform(0.35, 0.65) if row == 0 else stream.child('lit').uniform(0.2, 0.45),
                 facade=stream.child('facade').choice(('timber', 'plaster'), (4.0, 1.0)))


def _frontage(seed: int, side: str) -> list[House]:
    line = LINES[side]
    stream = Stream(seed, 'gatelane', side)
    houses: list[House] = []
    for p, piece in enumerate(_pieces(line)):
        cuts = _cuts(piece, stream.child('piece', p))
        for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
            s = stream.child('house', p, k)
            along = (b - a) / np.linalg.norm(b - a)
            out = np.array([-along[1], along[0]]) if side == 'west' else np.array([along[1], -along[0]])
            setback = s.child('set').uniform(0.0, 0.16)
            a2 = a - along * 0.06 - out * setback
            b2 = b + along * 0.06 - out * setback
            houses.append(_make(s, '%s-%d' % (side, len(houses)), side, 0, a2, b2, out, s.child('d').uniform(4.8, 6.6)))
    return houses


def _passage(houses: list[House]) -> list[House]:
    """Give one house on the lane's east side a carriage way through to the court behind it."""
    for i, house in enumerate(houses):
        if house.side == 'east' and 122.0 < house.centre[1] < 136.0 and house.width >= 3.6:
            houses[i] = replace(house, passage=0.5)
            break
    return houses


def _free(candidate: House, placed: list[House], open_ground: Array, ground: Array, edge: Array) -> bool:
    """Whether ``candidate`` stands inside ``ground``, clear of its ``edge``, of ``open_ground`` and of the houses ``placed``."""
    corners = footprint(candidate, jetty=True)
    wider = footprint(candidate, shrink=-0.15)
    if not all(inside(ground, p) for p in corners):
        return False
    if any(_distance_to_line(edge, p) < 1.6 for p in corners):
        return False
    probes = np.concatenate([corners, (corners + np.roll(corners, -1, axis=0)) / 2.0, corners.mean(axis=0)[None]])
    if any(inside(open_ground, p) for p in probes):
        return False
    reach = math.hypot(candidate.width, candidate.depth)
    x, z = candidate.centre.tolist()
    return not any(math.dist((x, z), other.centre.tolist()) < (reach + math.hypot(other.width, other.depth)) / 2.0 + 2.0
                   and rects_overlap(wider, footprint(other)) for other in placed)


#: The sizes of the houses that fill a piece of ground: width, depth (least and most of each) and how many places are tried.
_FILL = ((3.6, 5.2, 3.6, 5.2, 4000), (2.4, 3.4, 2.4, 3.4, 4000))


def _behind(stream: Stream, prefix: str, front: list[House], ground: Array, edge: Array, open_ground: Array, taken: Sequence[House] = (),
            fill: Sequence[tuple[float, float, float, float, int]] = _FILL) -> list[House]:
    """The houses behind a frontage: one tucked behind each house of ``front``, then whatever else ``ground`` will take, ``1.6`` m
    clear of its ``edge``, out of ``open_ground`` and off the houses of ``front`` and ``taken``."""
    placed = [*taken, *front]
    back: list[House] = []

    def put(s: Stream, middle: Array, out: Array, width: float, depth: float, row: int) -> None:
        heart = middle - out * depth / 2.0
        at = heart.tolist()
        if not inside(ground, heart) or inside(open_ground, heart) or any(
                math.dist(at, other.centre.tolist()) < 0.5 * min(other.width, other.depth) for other in placed):
            return   # no room: found before the house is made
        along = np.array([out[1], -out[0]])
        a, b = middle - along * width / 2.0, middle + along * width / 2.0
        house = _make(s, '%s-%d' % (prefix, len(back)), prefix, row, a, b, out, depth)
        if _free(house, placed, open_ground, ground, edge):
            placed.append(house)
            back.append(house)

    parents = list(front)
    for row in (1, 2):
        start = len(back)
        for n, parent in enumerate(parents):
            s = stream.child('row', row, n)
            gap, depth = s.child('gap').uniform(0.5, 1.4), s.child('d').uniform(3.8, 5.6)
            middle = (parent.start + parent.end) / 2.0 - parent.out * (parent.depth + gap) + parent.along * s.child('x').uniform(-1.2, 1.2)
            put(s, middle, parent.out, s.child('wd').uniform(3.6, 5.4), depth, row)
        parents = back[start:]
    low, high = ground.min(axis=0), ground.max(axis=0)
    # whole houses first, then the sheds and one-room dwellings that take what is left between them
    for size, (narrow, wide, shallow, deep, attempts) in enumerate(fill):
        for n in range(attempts):
            s = stream.child('fill', size, n)
            middle = np.array([s.child('x').uniform(low[0], high[0]), s.child('z').uniform(low[1], high[1])])
            cardinal = s.child('o').choice(((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)))
            turn = s.child('t').uniform(-0.18, 0.18)
            out = np.array([cardinal[0] * math.cos(turn) - cardinal[1] * math.sin(turn), cardinal[0] * math.sin(turn) + cardinal[1] * math.cos(turn)])
            depth = s.child('d').uniform(shallow, deep)
            put(s, middle + out * depth / 2.0, out, s.child('wd').uniform(narrow, wide), depth, 3 + size)
    return back


# -- the ring round the hill ------------------------------------------------------------------------

def _ring_front(stream: Stream, line: Array, hillward: bool, taken: list[House], depths: tuple[float, float]) -> list[House]:
    """The houses edge to edge along one side of the ring lane, facing it; a place with no room for a house is left open."""
    houses: list[House] = []
    for p, piece in enumerate(_pieces(line)):
        cuts = _cuts(piece, stream.child('piece', p))
        for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
            s = stream.child('house', p, k)
            along = (b - a) / np.linalg.norm(b - a)
            out = np.array([-along[1], along[0]]) if hillward else np.array([along[1], -along[0]])
            depth = s.child('d').uniform(*depths)
            for d in (depth, depth * 0.65):
                house = _make(s, 'ring-%d' % len(houses), 'ring', 0, a - along * 0.05, b + along * 0.05, out, d)
                corners = footprint(house, shrink=0.45)
                if all(inside(WALL_LINE, c) for c in corners) and not any(rects_overlap(corners, footprint(other)) for other in taken + houses):
                    houses.append(house)
                    break
    return houses


def _sector(house: House) -> str:
    x, z = house.centre
    return 'ring-north' if z < -42.0 else 'ring-west' if x < 0 else 'ring-east'


def _ring(seed: int, taken: list[House]) -> list[House]:
    """The houses round the hill: a row against the rock and a row across the ring lane from it, the ground out to the palisade
    filled behind that, and the ground between the gate lane's quarter and the palisade filled too."""
    stream = Stream(seed, 'gatelane', 'ring')
    inner, outer = _verge(RING_WAY, RING_HALF), _verge(RING_WAY, -RING_HALF)
    lane = np.concatenate([inner, outer[::-1]])
    first = _ring_front(stream.child('rock'), inner, True, taken, (4.2, 5.0))
    second = _ring_front(stream.child('out'), outer, False, taken + first, (4.6, 6.0))
    placed = taken + first + [replace(h, id='out-' + h.id) for h in second]
    round_ground = np.concatenate([outer, _ROUND[1:-1][::-1]])
    behind = _behind(stream.child('behind'), 'behind', second, round_ground, _ROUND, lane, taken=placed)
    placed += behind
    sides: list[House] = []
    east = np.concatenate([SLICE_GROUND[:-5:-1], _ROUND[:3], RING_WAY[:2]])
    west = np.concatenate([SLICE_GROUND[:4], _ROUND[-3:], RING_WAY[-2:]])
    for name, ground in (('east', east), ('west', west)):
        found = _behind(stream.child(name), name, [], ground, WALL_LINE, lane, taken=placed + sides)
        sides += found
    every = first + second + behind + sides
    return [replace(h, id='%s-%d' % (_sector(h), n), side=_sector(h)) for n, h in enumerate(every)]


# -- the things standing about --------------------------------------------------------------------

#: What stands against a house front, with its reach from the point it is placed at.
_STANDING = (('barrel', 0.26), ('crates', 0.26), ('woodpile', 0.24), ('bench', 0.2), ('sacks', 0.25), ('pots', 0.2), ('butt', 0.26),
             ('ladder', 0.18), ('logs', 0.24), ('broom', 0.12), ('basket', 0.2))
_HANGING = ('herbs', 'string_of_onions', 'pot_hanging', 'lantern_unlit', 'cloth')


def _clutter(seed: int, houses: Sequence[House]) -> list[Item]:
    stream = Stream(seed, 'gatelane', 'clutter')
    items: list[Item] = []
    for house in houses:
        if house.row:
            continue
        s = stream.child(house.id)
        width = house.width
        door = min(max(house.door * width, 0.35), width - 1.35)
        taken = [(door - 0.15, door + 1.15)]
        if house.passage is not None:
            taken.append((house.passage * width - 1.2, house.passage * width + 1.2))
        at, k = 0.4, 0
        while at < width - 0.25:
            if not any(lo <= at <= hi for lo, hi in taken):
                kind, reach = s.child('kind', k).choice(_STANDING)
                point = house.front_point(at, 0.24)
                middle = centre_x(float(point[1]))
                if middle is None or 101.0 < point[1] < 115.0 or abs(point[0] - middle) - reach >= 0.75:
                    items.append(Item(kind, float(point[0]), float(point[1]), 0.0, house.yaw, reach, house.id))
            at += s.child('step', k).uniform(0.7, 1.0)
            k += 1
        for k in range(max(1, int(width // 1.5))):
            point = house.front_point((k + 0.5) * width / max(1, int(width // 1.5)), 0.18)
            items.append(Item(s.child('hang', k).choice(_HANGING), float(point[0]), float(point[1]),
                              s.child('hy', k).uniform(2.1, 2.45), house.yaw, 0.15, house.id))
    return items


def plan_gatelane(seed: int = 7) -> Gatelane:
    """The gate lane for ``seed``: the same seed gives the same houses and the same clutter."""
    front = _passage(_frontage(seed, 'west') + _frontage(seed, 'east'))
    back = _behind(Stream(seed, 'gatelane', 'behind'), 'back', front, SLICE_GROUND, SLICE_GROUND, open_polygon())
    houses = _below_the_tower(seed, front + back)
    houses += _ring(seed, houses)
    return Gatelane(seed, tuple(houses), tuple(_clutter(seed, houses)))


def _below_the_tower(seed: int, houses: list[House]) -> list[House]:
    """``houses`` with those standing between the well yard and the tower's finial cut to two storeys."""
    eye = (YARD_VIEW[0], 1.65, YARD_VIEW[1])
    tall = set(blocking_houses(Gatelane(seed, tuple(houses), ()), eye, TOWER_SEEN))
    return [replace(house, storeys=house.storeys[:2], jetty=house.jetty[:2]) if house.id in tall else house for house in houses]


def walk_route() -> list[tuple[float, float]]:
    """The (x, z) points of the walk from inside the gate, up the lane, past the well and up the way to the stronghold."""
    route = [(centre_x(float(z)), float(z)) for z in (153.5, 150.0, 147.0, 143.0, 137.5, 131.0, 124.0, 118.5, 115.0)]
    route += [(-2.0, 111.0), (-2.6, 106.0), (-2.0, 101.0)]
    route += [(float(x), float(z)) for x, z in APPROACH[1:-1]]
    route.append((centre_x(48.0), 48.0))
    return [(float(x), z) for x, z in route if x is not None]


def blocking_houses(plan: Gatelane, eye: Sequence[float], target: Sequence[float]) -> list[str]:
    """The houses that stand in the line from ``eye`` (x, height above the ground, z) to ``target``."""
    a, b = np.asarray(eye, dtype='f8'), np.asarray(target, dtype='f8')
    samples = a + (b - a) * np.linspace(0.02, 1.0, 600)[:, None]
    out = []
    for house in plan.houses:
        corners = footprint(house, jetty=True)
        low, high = corners.min(axis=0), corners.max(axis=0)
        near = samples[(samples[:, 0] >= low[0]) & (samples[:, 0] <= high[0]) & (samples[:, 2] >= low[1]) & (samples[:, 2] <= high[1])]
        top = house.height()
        if any(p[1] < top and inside(corners, (p[0], p[2])) for p in near):
            out.append(house.id)
    return out


# -- the paving -----------------------------------------------------------------------------------

def _noise(x: float, z: float) -> float:
    return math.sin(x * 1.7 + z * 0.9) * math.sin(x * 0.6 - z * 1.3) + 0.5 * math.sin(x * 3.1 + z * 2.7)


def old_road_x(z: float) -> float:
    """The middle of the old paved road, which runs straight and at a slant under the lane."""
    return (z - 124.0) * 0.06


def ground_material(x: float, z: float) -> str:
    """What the ground at (x, z) is paved or trodden with."""
    point = np.array((float(x), float(z)))
    edge = min(_distance_to_line(WEST_LINE, point), _distance_to_line(EAST_LINE, point))
    if inside(open_polygon(), point):
        if edge < 0.3:
            return 'mud'
        if 101.0 < z < 115.0:
            if math.hypot(x - WELL[0], z - WELL[1]) < 3.0:
                return 'flagstone'
            return 'cobble_grey' if _noise(x, z) < 0.45 else 'flagstone'
        if edge < 0.68:
            return 'stone_dark'
        return 'cobble_wet'
    if float(ring_distance(x, z)) < RING_HALF + 0.4:
        return 'cobble_wet'
    value = _noise(x * 0.5, z * 0.5)
    return 'cobble_grey' if value > 0.35 else 'yard_mud' if value > -0.25 else 'dirt_dark'


def ground_rise(x: float, z: float) -> float:
    """How far the paving at (x, z) stands above the land: the lane is crowned and has a gutter down each side."""
    point = np.array((float(x), float(z)))
    if not inside(open_polygon(), point) or 101.0 < z < 115.0:
        return 0.0
    edge = min(_distance_to_line(WEST_LINE, point), _distance_to_line(EAST_LINE, point))
    if edge < 0.3:
        return 0.03
    if edge < 0.68:
        return -0.06
    return min(0.06, (edge - 0.68) * 0.1)
