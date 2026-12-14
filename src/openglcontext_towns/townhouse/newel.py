"""A newel stair as plain data: treads wound once round a post in a square well, a storey for every turn.

A walker comes onto the stair from one side of the square, climbs one turn round the post and steps off at the same side a storey
higher. Stairs of several storeys stand one above another in one footprint, and the post runs up through all of them. The
well is the whole square on every upper floor: the climber passes under the flight above, whose treads hang more than 2 m over
his head, and steps off the last tread onto a board level with the floor, beside the first tread of the flight that goes on up.

Angles are measured from the line from the post to the side the walker comes from, turning the way the stair climbs (``sense``).
A storey of rise ``r`` has ``n`` steps, each ``2 pi / n`` of the turn: treads 1 to ``n - 1`` and, level with the floor above, the
landing board ``n``.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from openglcontext_towns.townhouse.rect import Rect

__all__ = ['Newel', 'NEWEL_SIZE', 'POST', 'TREAD_THICKNESS', 'MAX_RISE', 'NewelTread', 'newel_risers']

#: The side of the square a newel stair is 1.6 m across.
NEWEL_SIZE = 1.6
#: How far the post's faces stand from the middle of the well.
POST = 0.07
#: How far from the post the inner edge of a tread is.
HUB = 0.09
#: The thickness of a tread: its board and nothing under it.
TREAD_THICKNESS = 0.06
#: The highest a step may be.
MAX_RISE = 0.2
#: The fewest steps in a turn.
LEAST_STEPS = 8
#: The depth of the floor kept clear where a walker comes onto the stair.
APPROACH = 0.8
#: How far the rails round the well stand outside it, so that the whole width of the treads is the walker's.
RAIL_OUT = 0.09
#: How far the rails round the well, posts included, take floor outside it.
RAILING = 0.1
#: How far inside the edge of the well a walker's middle is kept: the body's radius and 0.085 m between the body and the trimmers and
#: the floor's edge, which the head passes on its way up through the floor.
CLEAR = 0.385
#: The head's radius, which reaches over steps beside the one the feet are on.
BODY_RADIUS = 0.3
#: How far apart the places a walker is taken round the stair to find the headroom are, as an angle.
SAMPLE = 0.03

#: The unit vector from the post toward the side a walker comes from.
_TOWARD = {'F': (0.0, 1.0), 'B': (0.0, -1.0), 'L': (-1.0, 0.0), 'R': (1.0, 0.0)}


def newel_risers(rise: float) -> int:
    """How many steps climb ``rise``."""
    return max(LEAST_STEPS, math.ceil(rise / MAX_RISE - 1e-9))


@dataclass(frozen=True)
class NewelTread:
    """One step: the angles it covers and the height of its top above the floor the flight starts from."""

    t0: float
    t1: float
    top: float


@dataclass(frozen=True)
class Newel:
    """A newel stair's footprint: ``rect`` is the square, ``side`` (``F``, ``B``, ``L`` or ``R``) the side of it the walker comes from, and
    ``sense`` (``+1`` or ``-1``) the way the treads turn, which :meth:`direction` gives as the building's ``x`` and ``z``."""

    rect: Rect
    side: str
    sense: int

    @property
    def size(self) -> float:
        return self.rect.width

    @property
    def centre(self) -> tuple[float, float]:
        return self.rect.centre

    @property
    def radius(self) -> float:
        """How far from the post the middle of a walker goes."""
        return self.size / 2.0 - CLEAR

    @property
    def railed(self) -> Rect:
        """The floor the stair takes with the rails round its well."""
        return self.rect.grown(RAILING)

    @property
    def approach(self) -> Rect:
        """The floor before the side the walker comes from."""
        r = self.rect
        return {'F': Rect(r.x0, r.z1, r.x1, r.z1 + APPROACH), 'B': Rect(r.x0, r.z0 - APPROACH, r.x1, r.z0),
                'L': Rect(r.x0 - APPROACH, r.z0, r.x0, r.z1), 'R': Rect(r.x1, r.z0, r.x1 + APPROACH, r.z1)}[self.side]

    def near_rails(self, top: bool) -> list[Rect]:
        """The floor the rails take beyond those round the well on an upper floor; there is none."""
        return []

    def lips(self, below: float, above: float | None) -> list[Rect]:
        """The strips of floor that reach into the well; there are none."""
        return []

    def direction(self, t: float) -> tuple[float, float]:
        """The unit vector from the post at angle ``t``."""
        ax, az = _TOWARD[self.side]
        bx, bz = -az, ax
        c, s = math.cos(t), self.sense * math.sin(t)
        return ax * c + bx * s, az * c + bz * s

    def at(self, t: float, radius: float) -> tuple[float, float]:
        """The building's ``(x, z)`` at angle ``t`` and distance ``radius`` from the post."""
        cx, cz = self.centre
        dx, dz = self.direction(t)
        return cx + dx * radius, cz + dz * radius

    def on_square(self, t: float, half: float) -> tuple[float, float]:
        """Where the ray at angle ``t`` meets the square of half-side ``half`` about the post."""
        dx, dz = self.direction(t)
        return self.at(t, half / max(abs(dx), abs(dz)))

    def corners(self, t0: float, t1: float) -> list[float]:
        """The angles strictly between ``t0`` and ``t1`` at which the ray from the post runs into a corner of the square."""
        ax, az = _TOWARD[self.side]
        bx, bz = -az, ax
        found = []
        for dx, dz in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
            t = math.atan2(self.sense * (dx * bx + dz * bz), dx * ax + dz * az) % (2 * math.pi)
            for turn in (-1, 0, 1):
                if t0 + 1e-9 < t + turn * 2 * math.pi < t1 - 1e-9:
                    found.append(t + turn * 2 * math.pi)
        return sorted(found)

    def entry(self, which: str) -> tuple[float, float]:
        """Where a walker stands before the stair and where he steps off it: the same place, in the middle of the approach."""
        return self.at(0.0, self.size / 2.0 + APPROACH / 2.0)

    def steps(self, rise: float) -> tuple[int, float]:
        """The number of steps climbing ``rise`` and the height of one."""
        count = newel_risers(rise)
        return count, rise / count

    def treads(self, rise: float) -> list[NewelTread]:
        """The treads of the stair from ``rise`` up: ``n - 1`` of them and the landing board at the top."""
        count, step = self.steps(rise)
        turn = 2 * math.pi / count
        return [NewelTread(k * turn, (k + 1) * turn, (k + 1) * step) for k in range(count)]

    def outline(self, t0: float, t1: float) -> list[tuple[float, float]]:
        """The floor of the tread between angles ``t0`` and ``t1``: from the hub out to the square and back along the radii."""
        cx, cz = self.centre
        half = self.size / 2.0
        points = [self.at(t0, HUB)]
        points += [self.on_square(t, half) for t in (t0, *self.corners(t0, t1), t1)]
        points.append(self.at(t1, HUB))
        return points

    def way_up(self, rise: float) -> list[tuple[float, float, float]]:
        """The path a walker takes up one storey, as ``(x, z, height)``: the foot of the stair, the middle of each tread and the landing board,
        and the place he steps off."""
        count, step = self.steps(rise)
        turn = 2 * math.pi / count
        foot = self.entry('up')
        path = [(*foot, 0.0)]
        path += [(*self.at((k + 0.5) * turn, self.radius), (k + 1) * step) for k in range(count)]
        path.append((*self.entry('down'), rise))
        return path

    def headroom(self, rises: Sequence[float], ceiling_above_top: float) -> float:
        """The least clear height over a walker on stairs climbing ``rises``, one above another.

        A walker is taken round every flight in small angles, standing on the highest step within :data:`BODY_RADIUS` that is not the
        landing board. What is overhead is the flight above, whose treads and risers start at the level of the floor above, and, over
        the last, the ceiling. A tread of the flight above that is no higher than a body is beside the walker, not over him.
        """
        least = math.inf
        reach = BODY_RADIUS / self.radius
        for k, rise in enumerate(rises):
            count, step = self.steps(rise)
            treads = self.treads(rise)[:-1]
            over = [(t, self.steps(rises[k + 1])[1]) for t in self.treads(rises[k + 1])] if k + 1 < len(rises) else None
            for t in _angles(0.0, treads[-1].t1, SAMPLE):
                here = next(tr.top for tr in treads if tr.t0 <= t <= tr.t1 + 1e-9)
                feet = max(tr.top for tr in treads if tr.t0 - reach < t < tr.t1 + reach)
                if over is None:
                    least = min(least, rise + ceiling_above_top - feet)
                    continue
                for above, rise_of_step in over:
                    low = above.top - max(rise_of_step, TREAD_THICKNESS)
                    aside = self.radius * _gap(above, t)
                    if rise + low > here + 1.0 and aside < BODY_RADIUS:
                        # the head is a hemisphere, so what stands to one side of it leaves more room than what is over it
                        cap = BODY_RADIUS - math.sqrt(BODY_RADIUS ** 2 - aside * aside)
                        least = min(least, rise + low - feet + cap)
        return least


def _angles(lo: float, hi: float, step: float) -> Iterator[float]:
    for i in range(int((hi - lo) / step) + 1):
        yield lo + i * step


def _gap(tread: NewelTread, t: float) -> float:
    """The angle between ``t`` and the tread, where the turn closes on itself; 0 where ``t`` is over it."""
    return min(max(tread.t0 - (t + turn), (t + turn) - tread.t1, 0.0) for turn in (-2 * math.pi, 0.0, 2 * math.pi))
