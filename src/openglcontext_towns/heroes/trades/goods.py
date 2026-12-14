"""The goods a shop sells and a stall displays: a registry of small models by category, and the placing of them on a counter or a shelf.

A good is a small furnishing, registered with :func:`good` under a name and a category. Its model stands on y = 0 and is centred on
its footprint, so setting it at a height puts its base on that surface. It is also in :data:`~openglcontext_towns.heroes.furnishings_base.FURNISHINGS`
as ``good_<name>``, so it builds, levels and instances like every other furnishing.

:func:`scatter_goods` fills a rectangle (a counter top, a shelf board, a stall table) with the goods of one category, from a seeded
stream: the same stream gives the same goods in the same places, no two overlap, none hangs over an edge, and every one rests on the
surface or on another good that bears it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import FURNISHINGS, furnishing
from openglcontext_towns.rng import Stream

__all__ = ['CATEGORIES', 'GOODS', 'Good', 'GoodPlacement', 'good', 'goods_in', 'scatter_goods']

#: The categories of goods: what a stall or shop of each trade sells.
CATEGORIES = ('bakery', 'butcher', 'chandler', 'potter', 'draper', 'smithy', 'produce', 'fish', 'dairy', 'general')


@dataclass(frozen=True)
class Good:
    """A good: its name, category, size (width, height, depth in metres) and how it is set out.

    ``weight`` is how often a scatter picks it among the goods of its category. ``aligned`` goods stand square to the front edge
    (a board, a crate) and the rest are turned at random. ``circular`` goods have a circular footprint of the size's larger
    horizontal dimension and may sit closer together. ``stack`` is how many of it can stand one on another. ``triangles`` is the
    most its finest level may hold.
    """

    name: str
    category: str
    size: tuple[float, float, float]
    notes: str
    weight: float = 1.0
    aligned: bool = False
    circular: bool = False
    stack: int = 1
    triangles: int = 1200

    @property
    def furnishing(self) -> str:
        """The name of its entry in the furnishing registry."""
        return 'good_' + self.name

    @property
    def radius(self) -> float:
        """The radius of the circle that holds its footprint."""
        return max(self.size[0], self.size[2]) / 2.0 if self.circular else math.hypot(self.size[0], self.size[2]) / 2.0


#: Every good by name.
GOODS: dict[str, Good] = {}


def good(name: str, category: str, size: tuple[float, float, float], notes: str = '', *, weight: float = 1.0, aligned: bool = False,
         circular: bool = False, stack: int = 1, triangles: int = 1200) -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the good ``name`` of ``category``, and as the furnishing ``good_<name>``."""
    if category not in CATEGORIES:
        raise ValueError('no category %r: use one of %s' % (category, ', '.join(CATEGORIES)))

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        if name in GOODS:
            raise ValueError('good %r is registered twice' % name)
        furnishing('good_' + name, size, notes)(build)
        GOODS[name] = Good(name, category, size, notes, weight, aligned, circular, stack, triangles)
        return build

    return register


def goods_in(category: str) -> list[Good]:
    """The goods of ``category``, in the order they were registered."""
    return [g for g in GOODS.values() if g.category == category]


@dataclass(frozen=True)
class GoodPlacement:
    """A good set on a surface: its name, where its base centre is (``x`` and ``z`` in the rectangle's frame, ``y`` above the surface) and its turn."""

    name: str
    x: float
    y: float
    z: float
    yaw: float

    @property
    def furnishing(self) -> str:
        return GOODS[self.name].furnishing


@dataclass(frozen=True)
class _Spot:
    """What a placed good occupies on the surface: a circle or a turned rectangle, and what stands on it."""

    good: Good
    x: float
    z: float
    yaw: float
    base: float = 0.0


def _half(g: Good, yaw: float) -> tuple[float, float]:
    """The half-extent along x and z of ``g`` turned ``yaw``."""
    w, d = g.size[0] / 2, g.size[2] / 2
    if g.circular:
        r = max(w, d)
        return r, r
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    return w * c + d * s, w * s + d * c


def _corners(spot: _Spot) -> list[tuple[float, float]]:
    w, d = spot.good.size[0] / 2, spot.good.size[2] / 2
    c, s = math.cos(spot.yaw), math.sin(spot.yaw)
    return [(spot.x + c * x + s * z, spot.z - s * x + c * z) for x, z in ((-w, -d), (w, -d), (w, d), (-w, d))]


def _overlap(a: _Spot, b: _Spot, gap: float) -> bool:
    """Whether the footprints of two goods, each grown by half of ``gap``, meet."""
    if a.good.circular and b.good.circular:
        return math.hypot(a.x - b.x, a.z - b.z) < a.good.radius + b.good.radius + gap
    if a.good.circular or b.good.circular:
        circle, box = (a, b) if a.good.circular else (b, a)
        c, s = math.cos(box.yaw), math.sin(box.yaw)
        dx, dz = circle.x - box.x, circle.z - box.z
        local_x, local_z = c * dx - s * dz, s * dx + c * dz
        nx = max(abs(local_x) - box.good.size[0] / 2, 0.0)
        nz = max(abs(local_z) - box.good.size[2] / 2, 0.0)
        return math.hypot(nx, nz) < circle.good.radius + gap
    for spot in (a, b):
        c, s = math.cos(spot.yaw), math.sin(spot.yaw)
        for axis in ((c, -s), (s, c)):
            pa = [x * axis[0] + z * axis[1] for x, z in _corners(a)]
            pb = [x * axis[0] + z * axis[1] for x, z in _corners(b)]
            if max(pa) + gap <= min(pb) or max(pb) + gap <= min(pa):
                return False
    return True


def scatter_goods(category: str, rect: tuple[float, float, float, float], stream: Stream, density: float = 0.5, *, names: Sequence[str] | None = None,
                  arrangement: str = 'scatter', gap: float = 0.015, maximum: int = 200) -> list[GoodPlacement]:
    """Goods of ``category`` laid on the rectangle ``(x0, z0, x1, z1)`` of a surface, covering about ``density`` of its area.

    ``x`` runs along the surface and ``z`` toward the front, where a customer stands; the front edge is ``z1``. ``names`` limits the
    goods to those named. ``arrangement`` is ``scatter`` (goods at random places, as on a stall) or ``rows`` (runs of one good in
    lines along the front edge, as on a shelf). ``gap`` is the space kept between goods and from the edges, in metres.

    Each placement's ``x`` and ``z`` are the centre of the good's base and ``y`` is its height over the surface: 0, or the height of
    the good it stands on. The same stream makes the same placements, no footprint overlaps another or crosses the rectangle's
    edge, and a good that stands on another is wholly within the footprint beneath it. A good that does not fit is left out, so a
    surface too small for anything returns an empty list.
    """
    if arrangement not in ('scatter', 'rows'):
        raise ValueError("arrangement is 'scatter' or 'rows', not %r" % (arrangement,))
    x0, z0, x1, z1 = rect
    candidates = [g for g in goods_in(category) if names is None or g.name in names]
    candidates = [g for g in candidates if min(_half(g, 0.0)[0], _half(g, math.pi / 2)[0]) * 2 + 2 * gap <= x1 - x0
                  and min(_half(g, 0.0)[1], _half(g, math.pi / 2)[1]) * 2 + 2 * gap <= z1 - z0]
    if not candidates or density <= 0.0:
        return []
    spots = _rows(candidates, rect, stream, density, gap, maximum) if arrangement == 'rows' else _scatter(candidates, rect, stream, density, gap, maximum)
    return [GoodPlacement(s.good.name, s.x, s.base, s.z, s.yaw) for s in spots]


def _pick(candidates: list[Good], stream: Stream) -> Good:
    return stream.choice(candidates, [g.weight for g in candidates])


def _turn(g: Good, stream: Stream) -> float:
    return stream.uniform(-0.12, 0.12) if g.aligned else stream.uniform(0.0, 2 * math.pi)


def _fits(spot: _Spot, rect: tuple[float, float, float, float], gap: float) -> bool:
    hx, hz = _half(spot.good, spot.yaw)
    return spot.x - hx >= rect[0] + gap and spot.x + hx <= rect[2] - gap and spot.z - hz >= rect[1] + gap and spot.z + hz <= rect[3] - gap


def _scatter(candidates: list[Good], rect: tuple[float, float, float, float], stream: Stream, density: float, gap: float, maximum: int) -> list[_Spot]:
    x0, z0, x1, z1 = rect
    target = density * (x1 - x0) * (z1 - z0)
    columns: list[list[_Spot]] = []
    count = 0
    covered = 0.0
    misses = 0
    while covered < target and count < maximum and misses < 60:
        g = _pick(candidates, stream)
        open_columns = [c for c in columns if c[0].good.name == g.name and len(c) < g.stack]
        if open_columns and stream.chance(0.5):
            column = open_columns[stream.integer(0, len(open_columns) - 1)]
            column.append(_Spot(g, column[0].x, column[0].z, column[0].yaw, base=g.size[1] * len(column)))
            count += 1
            continue
        yaw = _turn(g, stream)
        hx, hz = _half(g, yaw)
        spot = _Spot(g, stream.uniform(x0 + gap + hx, x1 - gap - hx), stream.uniform(z0 + gap + hz, z1 - gap - hz), yaw)
        if not _fits(spot, rect, gap) or any(_overlap(spot, c[0], gap) for c in columns):
            misses += 1
            continue
        columns.append([spot])
        count += 1
        covered += _area(g)
        misses = 0
    return [s for column in columns for s in column]


def _area(g: Good) -> float:
    return math.pi * g.radius ** 2 if g.circular else g.size[0] * g.size[2]


#: How many goods in a row that do not fit the space left end the row.
_ROW_MISSES = 6


def _row_spot(g: Good, x: float, front: float, yaw: float, rect: tuple[float, float, float, float], gap: float) -> _Spot | None:
    """The spot for ``g`` turned ``yaw`` with its left edge at ``x`` and its front at ``front``, or None when it does not fit the rectangle."""
    hx, hz = _half(g, yaw)
    spot = _Spot(g, x + hx, front - hz, yaw)
    return spot if _fits(spot, rect, gap) else None


def _rows(candidates: list[Good], rect: tuple[float, float, float, float], stream: Stream, density: float, gap: float, maximum: int) -> list[_Spot]:
    x0, z0, x1, z1 = rect
    target = density * (x1 - x0) * (z1 - z0)
    spots: list[_Spot] = []
    covered = 0.0
    front = z1 - gap
    while front - gap > z0 and covered < target and len(spots) < maximum:
        x = x0 + gap
        row_depth = 0.0
        placed_in_row = 0
        misses = 0
        while x < x1 - gap and covered < target and len(spots) < maximum and misses < _ROW_MISSES:
            g = _pick(candidates, stream)
            placed_here = 0
            for _ in range(stream.integer(1, 4)):
                yaw = stream.uniform(0.0, 2 * math.pi) if g.circular else _turn(g, stream) if g.aligned else stream.uniform(-0.5, 0.5)
                spot = _row_spot(g, x, front, yaw, rect, gap) or _row_spot(g, x, front, 0.0, rect, gap)
                if spot is None:
                    break
                hx, hz = _half(g, spot.yaw)
                spots.append(spot)
                x += 2 * hx + gap
                row_depth = max(row_depth, 2 * hz)
                covered += _area(g)
                placed_here += 1
            placed_in_row += placed_here
            misses = 0 if placed_here else misses + 1
        if not placed_in_row:
            break
        front -= row_depth + gap
    return spots


def registered(name: str) -> bool:
    """Whether ``name`` is in the furnishing registry as a good's model."""
    return 'good_' + name in FURNISHINGS
