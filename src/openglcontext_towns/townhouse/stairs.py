"""A half-turn stair as plain data: two flights side by side with a landing between them.

A walker goes in at one end of the footprint, up one flight to the half landing, turns round and comes back up the other,
arriving a storey higher at the same end. Stairs of several storeys stand one above another in one footprint. The flights of
a lower storey have fewer steps and, unless their steps are deepened (:attr:`Stair.spread`), stop short of the entry, on strips of
floor that reach into the footprint.

A stair is described in its own ``(u, v)``: ``u`` from the entry end into the footprint and ``v`` across it, the flight going
up on the walker's left unless ``mirrored``. :class:`Stair` maps that to the building's ``x`` and ``z``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from openglcontext_towns.townhouse.rect import Rect

__all__ = ['StairShape', 'STANDARD', 'COMPACT', 'Tread', 'Flights', 'Stair', 'run_for', 'headroom', 'THICKNESS', 'FLOOR', 'REACH', 'MAX_GOING', 'BODY_RADIUS', 'SAMPLE', 'RAILING']

#: How far under a step's top its own underside is: the tread, the carriage and the boards beneath.
THICKNESS = 0.2
#: How far under a floor's boards its underside is.
FLOOR = 0.1
#: How far past the edge of a floor overhead a walker's head is still under it: a body on a step reaches back its own radius
#: and the depth of the step it is climbing onto.
REACH = 0.45
#: The radius of a walker, which a head reaches over the step beside the one its feet are on.
BODY_RADIUS = 0.3
#: How far apart the places a walker is taken along a flight to find the headroom are.
SAMPLE = 0.05
#: The deepest tread.
MAX_GOING = 0.36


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


#: How far the rails along a stair's sides stand outside its steps, post included.
RAILING = 0.1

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
    #: How far the treads of a storey whose stair has fewer steps than the longest are deepened toward filling the run: 0 keeps the
    #: shape's going, 1 spreads them over all of it. Deeper treads keep the floor above from reaching out over the flight below.
    spread: float = 0.0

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
    def railed(self) -> Rect:
        """The floor the stair takes with the rails along its sides and across its far end."""
        return self.rect_of(0.0, self.length + RAILING, -RAILING, self.shape.width + RAILING)

    def near_rails(self, top: bool) -> list[Rect]:
        """The floor the rails take across the near end of the stairwell on an upper floor: the post at the corner beside the
        flight that arrives and, on the top floor, the rail across the half beside the flight that climbs."""
        width = self.shape.width
        up_low = self.lane('up')[0] < self.lane('down')[0]
        arriving = (width, width + RAILING) if up_low else (-RAILING, 0.0)
        found = [self.rect_of(-RAILING, 0.0, *arriving)]
        if top:
            found.append(self.rect_of(-RAILING, 0.0, *((-RAILING, width / 2) if up_low else (width / 2, width + RAILING))))
        return found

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
        step = rise / (first + second)
        up_going, down_going = self._going(first), self._going(second)
        up_lane, down_lane = self.lane('up'), self.lane('down')
        start = self.run - (first - 1) * up_going
        up = tuple(Tread(start + k * up_going, start + (k + 1) * up_going, *up_lane, (k + 1) * step) for k in range(first - 1))
        landing = Tread(self.run, self.length, 0.0, self.shape.width, first * step)
        down = tuple(Tread(self.run - (k + 1) * down_going, self.run - k * down_going, *down_lane, (first + k + 1) * step)
                     for k in range(second - 1))
        return Flights(up, landing, down, step, start, self.run - (second - 1) * down_going)

    def _going(self, risers: int) -> float:
        """The depth of a tread of a flight of ``risers`` steps: the shape's, deepened by :attr:`spread` toward filling the run."""
        if risers <= 1:
            return self.shape.going
        full = min(max(self.run / (risers - 1), self.shape.going), MAX_GOING)
        return self.shape.going + self.spread * (full - self.shape.going)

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


def _feet(treads: Sequence[Tread], landing: Tread, u: float) -> float:
    """The height a walker whose middle is at ``u`` on a flight stands at: the highest step or landing under its feet."""
    return max((t.top for t in (*treads, landing) if t.u0 < u + BODY_RADIUS and u - BODY_RADIUS < t.u1), default=0.0)


def headroom(stair: Stair, rises: Sequence[float], ceiling_above_top: float) -> float:
    """The least clear height over a walker on stairs climbing ``rises``, one above another.

    ``ceiling_above_top`` is the height of the ceiling over the floor the last stair arrives at. A walker is taken along both
    flights of every stair in steps of :data:`SAMPLE`, standing on the highest step within :data:`BODY_RADIUS` of its middle. What is
    overhead is the steps of the stair above, the floor that reaches over the first steps and the ceiling; the head is a hemisphere,
    so a slab at horizontal distance ``d`` from the walker's middle leaves less room only within :data:`BODY_RADIUS`.
    """
    least = math.inf
    for k, rise in enumerate(rises):
        f = stair.flights(rise)
        over = stair.flights(rises[k + 1]) if k + 1 < len(rises) else None
        for lane, treads in ((stair.lane('up'), f.up), (stair.lane('down'), f.down)):
            middle = (lane[0] + lane[1]) / 2.0
            reach = (middle - BODY_RADIUS, middle + BODY_RADIUS)
            first, last = (f.start, stair.run) if treads is f.up else (f.arrival, stair.run)
            for i in range(int(math.floor((last - first) / SAMPLE)) + 1):
                u = first + i * SAMPLE
                feet = _feet(treads, f.landing, u)
                if over is None:
                    least = min(least, rise + ceiling_above_top - feet)
                    continue
                # the floor the next stair starts from runs from the entry to its first step, over the first flight
                if over.start > 1e-6 and treads is f.up and u - BODY_RADIUS < over.start:
                    least = min(least, rise - FLOOR - feet)
                for above in (*over.up, over.landing, *over.down):
                    if above.v0 >= reach[1] or above.v1 <= reach[0]:
                        continue
                    d = max(above.u0 - u, u - above.u1, 0.0)
                    if d >= BODY_RADIUS:
                        continue
                    cap = BODY_RADIUS - math.sqrt(BODY_RADIUS ** 2 - d * d)
                    least = min(least, rise + above.top - THICKNESS - feet + cap)
    return least
