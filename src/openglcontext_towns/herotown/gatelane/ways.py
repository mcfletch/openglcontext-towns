"""The ways of the gate lane as plain data: the main road, the side streets and the openings between them.

The layout reserves each way before it places anything: nothing that stands comes within its :attr:`Way.reach` of the way's middle,
and nothing at walking height within its :attr:`Way.half`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon

__all__ = ['Way', 'Opening', 'OPENINGS', 'SIDE_STREETS', 'ROAD_HALF', 'ROAD_REACH', 'STREET_HALF', 'STREET_REACH', 'OPENING_HALF',
           'OPENING_REACH', 'OPENING_GAP', 'intrudes', 'distance']

Array = np.ndarray

#: Half the clear width of the main road at walking height, and how near its middle a house that does not front it may stand.
ROAD_HALF, ROAD_REACH = 1.25, 3.0
#: The same for a side street.
STREET_HALF, STREET_REACH = 1.0, 1.5
#: The same for an opening from the road to a side street, which is an arched passage.
OPENING_HALF, OPENING_REACH = 0.6, 1.15
#: The break in a row of fronts that an opening passes through, metres.
OPENING_GAP = 3.0


@dataclass(frozen=True)
class Way:
    """A way that is kept clear: its middle (n, 2), half its clear width at walking height and its reach, which no house crosses."""

    id: str
    kind: str
    points: Array
    half: float
    reach: float


@dataclass(frozen=True)
class Opening:
    """A passage off the main road: through the row of fronts on ``side`` at the point of the row nearest ``mark``, to
    ``junction`` on that side's street."""

    id: str
    side: str
    mark: tuple[float, float]
    junction: tuple[float, float]


#: The openings, from the gate up: in the lane, at the well yard and on the way up the hill, on both sides.
OPENINGS: tuple[Opening, ...] = (
    Opening('east-lane', 'east', (1.3, 135.0), (12.0, 134.8)),
    Opening('west-lane', 'west', (-1.7, 128.0), (-12.0, 128.0)),
    Opening('east-yard', 'east', (7.1, 111.4), (16.5, 112.0)),
    Opening('west-yard', 'west', (-7.5, 108.2), (-16.0, 108.0)),
    Opening('west-climb', 'west', (-4.8, 91.0), (-15.0, 85.0)),
    Opening('east-climb', 'east', (12.1, 75.0), (25.5, 76.5)),
)

#: The side streets behind the fronts, each from an end of the lane round the hill (``ring`` first) down to the last opening.
SIDE_STREETS: dict[str, Array] = {
    'east-street': np.array([(31.0, 45.0), (27.0, 56.0), (26.0, 66.0), (25.5, 76.5), (20.0, 90.0), (17.0, 100.0), (16.5, 112.0),
                             (15.0, 121.0), (12.0, 134.8)]),
    'west-street': np.array([(-33.0, 43.0), (-27.0, 56.0), (-22.0, 68.0), (-18.0, 78.0), (-15.0, 85.0), (-16.0, 96.0), (-16.0, 108.0),
                             (-14.0, 118.0), (-12.0, 128.0)]),
}


def _samples(line: Array, spacing: float = 0.25) -> Array:
    """Points every ``spacing`` metres or less along ``line`` (n, 2), its corners among them."""
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        count = max(1, int(np.ceil(float(np.linalg.norm(b - a)) / spacing)))
        out.append(a + (b - a) * np.linspace(0.0, 1.0, count + 1)[1:, None])
    return np.concatenate(out)


def intrudes(polygon: Array, way: Way, reach: float) -> bool:
    """Whether ``polygon`` (n, 2) comes within ``reach`` metres of the middle of ``way``."""
    low, high = polygon.min(axis=0) - reach, polygon.max(axis=0) + reach
    points = _samples(way.points)
    near = points[np.all((points >= low) & (points <= high), axis=1)]
    if not len(near):
        return False
    closed = np.concatenate([polygon, polygon[:1]])
    return bool(points_in_polygon(near, polygon).any() or distance_to_polyline(near, closed).min() < reach)


def distance(way: Way, x: float, z: float) -> float:
    """Metres from (x, z) to the middle of ``way``."""
    return float(distance_to_polyline(np.array([(x, z)]), way.points)[0])
