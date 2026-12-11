"""A half-turn stair as plain data: two flights side by side with a landing between them.

A walker goes in at one end of the footprint, up one flight to the half landing, turns round and comes back up the other,
arriving a storey higher at the same end. Stairs of several storeys stand one above another in one footprint. The flights of
a lower storey have fewer steps and stop short of the entry, on strips of floor that reach into the footprint.

A stair is described in its own ``(u, v)``: ``u`` from the entry end into the footprint and ``v`` across it, the flight going
up on the walker's left unless ``mirrored``. :class:`Stair` maps that to the building's ``x`` and ``z``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from opengl_towns.townhouse.rect import Rect

__all__ = ['StairShape', 'STANDARD', 'COMPACT', 'Tread', 'Flights', 'Stair', 'run_for', 'headroom', 'THICKNESS', 'FLOOR', 'REACH']

#: How far under a step's top its own underside is: the tread, the carriage and the boards beneath.
THICKNESS = 0.2
#: How far under a floor's boards its underside is.
FLOOR = 0.1
#: How far past the edge of a floor overhead a walker's head is still under it: a body on a step reaches back its own radius
#: and the depth of the step it is climbing onto.
REACH = 0.45


@dataclass(frozen=True)
class StairShape:
    """The sizes a stair is built to, metres."""

    #: The width of one flight.
    flight: float
    #: The depth of a tread.
    going: float
    #: The highest a step may be.
    max_rise: float
    #: The depth of the half landing.
    landing: float
    #: The floor kept clear before the entry.
    approach: float
    #: The space between the two flights, which the handrails stand in.
    gap: float = 0.1

    @property
    def width(self) -> float:
        return 2 * self.flight + self.gap


#: A comfortable stair, 1.8 m wide.
STANDARD = StairShape(flight=0.85, going=0.25, max_rise=0.2, landing=0.9, approach=0.9)
#: A steeper, narrower one for a small house, 1.6 m wide.
COMPACT = StairShape(flight=0.75, going=0.22, max_rise=0.215, landing=0.8, approach=0.8)


def _risers(rise: float, shape: StairShape) -> tuple[int, int]:
    """How many steps each of the two flights takes to climb ``rise``."""
    count = max(4, math.ceil(rise / shape.max_rise - 1e-9))
    return count // 2, count - count // 2


def run_for(rises: Sequence[float], shape: StairShape) -> float:
    """The length of the flights of a footprint that holds stairs of each of ``rises``."""
    return max((max(_risers(rise, shape)) - 1) * shape.going for rise in rises)


@dataclass(frozen=True)
class Tread:
    """One level surface of a stair, in the stair's ``(u, v)``, ``top`` metres above the floor it starts from."""

    u0: float
    u1: float
    v0: float
    v1: float
    top: float

    def rect(self, stair: Stair) -> Rect:
        return stair.rect_of(self.u0, self.u1, self.v0, self.v1)


@dataclass(frozen=True)
class Flights:
    """The steps of one storey's stair: up the first flight, the half landing, up the second."""

    up: tuple[Tread, ...]
    landing: Tread
    down: tuple[Tread, ...]
    #: The height of one step.
    step: float
    #: Where along ``u`` the first flight starts and the second arrives.
    start: float
    arrival: float


@dataclass(frozen=True)
class Stair:
    """A stair's footprint in the building: ``heading`` is the way a walker faces going in (``+x``, ``-x``, ``+z``, ``-z``)."""

    rect: Rect
    heading: str
    mirrored: bool
    shape: StairShape
    #: The length of the flights, the same for every storey's stair in this footprint.
    run: float

    @property
    def length(self) -> float:
        return self.run + self.shape.landing

    def point(self, u: float, v: float) -> tuple[float, float]:
        """The building's ``(x, z)`` of the stair's ``(u, v)``."""
        r = self.rect
        if self.heading == '+x':
            return r.x0 + u, r.z0 + v
        if self.heading == '-x':
            return r.x1 - u, r.z1 - v
        if self.heading == '+z':
            return r.x1 - v, r.z0 + u
        return r.x0 + v, r.z1 - u

    def rect_of(self, u0: float, u1: float, v0: float, v1: float) -> Rect:
        (xa, za), (xb, zb) = self.point(u0, v0), self.point(u1, v1)
        return Rect(min(xa, xb), min(za, zb), max(xa, xb), max(za, zb))

    def lane(self, which: str) -> tuple[float, float]:
        """The ``v`` extent of a flight: ``'up'`` the one a walker climbs first, ``'down'`` the one that arrives above."""
        left = (0.0, self.shape.flight)
        right = (self.shape.width - self.shape.flight, self.shape.width)
        first, second = (right, left) if self.mirrored else (left, right)
        return first if which == 'up' else second

    def middle(self, which: str) -> float:
        lo, hi = self.lane(which)
        return (lo + hi) / 2.0

    @property
    def approach(self) -> Rect:
        """The floor before the entry."""
        return self.rect_of(-self.shape.approach, 0.0, 0.0, self.shape.width)

    def entry(self, which: str) -> tuple[float, float]:
        """Where a walker stands before the flight ``which``."""
        return self.point(-self.shape.approach / 2.0, self.middle(which))

    def flights(self, rise: float) -> Flights:
        """The steps that climb ``rise`` metres."""
        first, second = _risers(rise, self.shape)
        step, going = rise / (first + second), self.shape.going
        up_lane, down_lane = self.lane('up'), self.lane('down')
        start = self.run - (first - 1) * going
        up = tuple(Tread(start + k * going, start + (k + 1) * going, *up_lane, (k + 1) * step) for k in range(first - 1))
        landing = Tread(self.run, self.length, 0.0, self.shape.width, first * step)
        down = tuple(Tread(self.run - (k + 1) * going, self.run - k * going, *down_lane, (first + k + 1) * step) for k in range(second - 1))
        return Flights(up, landing, down, step, start, self.run - (second - 1) * going)

    def way_up(self, rise: float) -> list[tuple[float, float, float]]:
        """The path a walker takes up one storey, as ``(x, z, height)``."""
        f = self.flights(rise)
        up, down = self.middle('up'), self.middle('down')
        before = -self.shape.approach / 2.0
        turn = self.run + self.shape.landing / 2.0
        path = [(before, up, 0.0), (max(f.start - 0.35, before), up, 0.0), (turn, up, f.landing.top), (turn, down, f.landing.top),
                (f.arrival - 0.15, down, rise), (before, down, rise)]
        return [(*self.point(u, v), h) for u, v, h in path]

    def lips(self, below: float, above: float | None) -> list[Rect]:
        """The strips of floor that reach into the footprint of a storey: where the stair from below (``below`` metres) arrives,
        and where the stair above (``above`` metres, None for the top storey) begins."""
        out = []
        arrival = self.flights(below).arrival
        if arrival > 1e-6:
            out.append(self.rect_of(0.0, arrival, *self.lane('down')))
        if above is not None:
            start = self.flights(above).start
            if start > 1e-6:
                out.append(self.rect_of(0.0, start, *self.lane('up')))
        return out


def headroom(stair: Stair, rises: Sequence[float], ceiling_above_top: float) -> float:
    """The least clear height over any step of stairs climbing ``rises``, one above another.

    ``ceiling_above_top`` is the height of the ceiling over the floor the last stair arrives at.
    """
    least = math.inf
    for k, rise in enumerate(rises):
        f = stair.flights(rise)
        over = stair.flights(rises[k + 1]) if k + 1 < len(rises) else None
        for tread in (*f.up, f.landing, *f.down):
            if over is None:
                least = min(least, rise + ceiling_above_top - tread.top)
                continue
            # the floor the next stair starts from runs from the entry to its first step, over the first flight
            if over.start > 1e-6 and tread in f.up and tread.u0 < over.start + REACH:
                least = min(least, rise - FLOOR - tread.top)
            for above in (*over.up, over.landing, *over.down):
                if above.u0 < tread.u1 - 1e-6 and tread.u0 < above.u1 - 1e-6 and above.v0 < tread.v1 - 1e-6 and tread.v0 < above.v1 - 1e-6:
                    least = min(least, rise + above.top - THICKNESS - tread.top)
    return least
