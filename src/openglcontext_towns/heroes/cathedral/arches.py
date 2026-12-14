"""Arch curves and the ribbed vault over a bay, as arithmetic.

An arch here is parabolic and loosely Gothic: ``y = rise * sqrt(1 - |u| ** sharp)`` for ``u = 2 * (x - centre) / span``. The jambs leave the
springing line vertically and the head is a blunt point; ``sharp`` of 1 is the lancet, 2 the semi-ellipse. A vault is the union of two
barrels, one over the nave's width and one over the bay's length, so its surface at a point is the higher of the two arches there and its
groins are where they are equal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ['Arch', 'Vault', 'half_circle_angles', 'SHARP']

#: The pointedness of the building's arches: between the lancet (1) and the semi-ellipse (2).
SHARP = 1.5


@dataclass(frozen=True)
class Arch:
    """An arch over ``span`` metres springing at height ``spring`` and rising ``rise`` metres to its crown above ``centre``."""

    centre: float
    span: float
    spring: float
    rise: float
    sharp: float = SHARP

    @property
    def left(self) -> float:
        """The coordinate of the left springing."""
        return self.centre - self.span / 2.0

    @property
    def right(self) -> float:
        """The coordinate of the right springing."""
        return self.centre + self.span / 2.0

    @property
    def crown(self) -> float:
        """The height of the underside at the top."""
        return self.spring + self.rise

    def height(self, x: float) -> float:
        """The height of the underside at ``x``; the springing height outside the span."""
        u = abs(2.0 * (x - self.centre) / self.span)
        if u >= 1.0:
            return self.spring
        return self.spring + self.rise * math.sqrt(1.0 - u ** self.sharp)

    def half_width(self, y: float) -> float:
        """Half the width of the opening at height ``y``: the full half-span at or below the springing, zero at the crown."""
        if y <= self.spring:
            return self.span / 2.0
        if y >= self.crown:
            return 0.0
        t = (y - self.spring) / self.rise
        return self.span / 2.0 * (1.0 - t * t) ** (1.0 / self.sharp)

    def points(self, count: int = 14) -> list[tuple[float, float]]:
        """The underside from the left springing to the right, ``2 * count + 1`` points dense where the curve is steep.

        Points are spaced by height from the springing to the crown, so the vertical jambs get a point near the springing and the head is
        sampled evenly across.
        """
        left = []
        for k in range(count + 1):
            t = math.sin(math.pi / 2.0 * k / count)
            y = self.spring + self.rise * t
            left.append((self.centre - self.half_width(y), y))
        right = [(2.0 * self.centre - x, y) for x, y in reversed(left[:-1])]
        return left + right

    def offset(self, grow: float) -> Arch:
        """The arch ``grow`` metres larger on every side: the curve of a moulding that surrounds this one."""
        return Arch(self.centre, self.span + 2.0 * grow, self.spring, self.rise + grow * self.rise / (self.span / 2.0), self.sharp)

    def aspect(self) -> float:
        """The rise over the half-span, 1 for the round arch and 2 and more for a lancet."""
        return self.rise / (self.span / 2.0)


@dataclass(frozen=True)
class Vault:
    """The vault over one bay of a nave: ``width`` across and ``length`` along, springing at ``spring`` and crowning ``rise`` higher."""

    width: float
    length: float
    spring: float
    rise: float
    sharp: float = SHARP

    @property
    def transverse(self) -> Arch:
        """The arch across the nave at each pier."""
        return Arch(0.0, self.width, self.spring, self.rise, self.sharp)

    @property
    def wall(self) -> Arch:
        """The arch along each side wall, over the bay's length."""
        return Arch(0.0, self.length, self.spring, self.rise, self.sharp)

    @property
    def crown(self) -> float:
        """The height of the boss at the middle of the bay."""
        return self.spring + self.rise

    def height(self, x: float, z: float) -> float:
        """The height of the webs at ``x`` across the nave and ``z`` along the bay, both from the bay's centre."""
        return max(self.transverse.height(x), self.wall.height(z))

    def groin(self, count: int = 12) -> list[tuple[float, float, float]]:
        """The diagonal rib from a corner of the bay to the boss: ``(x, y, z)`` for ``x`` and ``z`` from the centre, in the +x, +z quadrant.

        The rib runs from the springing at the corner of the bay to the crown at the centre, where the two arches are equally high.
        """
        arch, wall = self.transverse, self.wall
        points = []
        for k in range(count + 1):
            y = self.spring + self.rise * math.sin(math.pi / 2.0 * (1.0 - k / count))
            points.append((arch.half_width(y), y, wall.half_width(y)))
        return points


def half_circle_angles(count: int) -> list[tuple[float, float]]:
    """The ``count`` equal angular ranges that fill a half circle: ``(start, end)`` in radians from 0 to pi, counted from one end."""
    step = math.pi / count
    return [(k * step, (k + 1) * step) for k in range(count)]
