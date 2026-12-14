"""The timbers of a beamed ceiling and the places they bear on stone, as data.

A ceiling is a row of joists across the room (along x) and a summer beam down it (along z), each hung under the boards. Where a stack
of masonry rises through the ceiling against a party wall the joists are trimmed round it: a doubled trimmer beside each side of the
stack and a header across its front, with the joists between the trimmers shortened to bear on the header. Each joist rests on an oak
wall plate along the party wall, and the plate on stone corbels.

Lengths are metres in the building's frame. ``(x, z)`` pairs are the ends of a timber's axis; the timber hangs from the ceiling plane
by ``drop`` to its axis.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ['Timber', 'Plate', 'ceiling_timbers', 'wall_plates', 'JOIST', 'TRIMMER', 'HEADER', 'PLATE', 'PLATE_TOP', 'COLLAR']

#: ``(width across, depth down)`` of a joist, of one member of a doubled trimmer and of the header, and of the wall plate.
JOIST = (0.26, 0.22)
TRIMMER = (0.13, 0.22)
HEADER = (0.22, 0.22)
PLATE = (0.14, 0.12)
#: How far the stone collar at the top of a stack stands out from its sides.
COLLAR = 0.075

#: How far the axis of a timber hangs below the ceiling plane.
DROP = 0.1
#: How far the top of a wall plate, which is the underside of a joist, hangs below the ceiling plane.
PLATE_TOP = DROP + JOIST[1] / 2.0


@dataclass(frozen=True)
class Timber:
    """One timber: its ``kind`` (``'joist'``, ``'tail'``, ``'trimmer'``, ``'header'`` or ``'summer'``), the ends of its axis and its section."""

    kind: str
    a: tuple[float, float]
    b: tuple[float, float]
    width: float
    depth: float
    drop: float = DROP

    @property
    def footprint(self) -> tuple[float, float, float, float]:
        """``(x0, x1, z0, z1)`` the timber covers seen from above."""
        xs, zs = sorted((self.a[0], self.b[0])), sorted((self.a[1], self.b[1]))
        along_x = abs(self.b[0] - self.a[0]) >= abs(self.b[1] - self.a[1])
        half = self.width / 2.0
        return (xs[0], xs[1], zs[0] - half, zs[1] + half) if along_x else (xs[0] - half, xs[1] + half, zs[0], zs[1])


@dataclass(frozen=True)
class Plate:
    """An oak wall plate along a party wall: ``(x0, x1, z0, z1)`` of its footprint and the ``drop`` of its top face below the ceiling plane."""

    x0: float
    x1: float
    z0: float
    z1: float
    drop: float


def ceiling_timbers(x0: float, x1: float, z0: float, z1: float, *, spacing: float = 1.1, hole: tuple[float, float, float, float] | None = None,
                    stack: tuple[float, float, float, float] | None = None, summer: bool = True) -> list[Timber]:
    """The timbers of the ceiling of a room ``x0..x1`` by ``z0..z1``: joists about ``spacing`` apart, trimmed round ``stack`` and stopped short at ``hole``.

    ``stack`` is ``(x0, x1, z0, z1)`` of masonry against the ``x0`` wall. A joist that would touch the stack or its trimmers is left out when it
    would cross a trimmer and starts at the header when it lies between the trimmers. A ``hole`` is a rectangle in the ceiling boards (a stair well or a hatch): a joist
    crossing one that reaches the ``x1`` wall stops at its edge. A hole clear of that wall is framed by a header down each side, and every
    timber crossing it is cut to bear on the two headers. The summer beam runs along z at 0.9 m left of the room's middle.
    """
    out: list[Timber] = []
    count = max(2, int((z1 - z0) / spacing))
    sx0, sx1, sz0, sz1 = stack if stack is not None else (0.0, 0.0, 0.0, 0.0)
    trim_lo = (sz0 - COLLAR - 2 * TRIMMER[0], sz0 - COLLAR)
    trim_hi = (sz1 + COLLAR, sz1 + COLLAR + 2 * TRIMMER[0])
    header_x = (sx1 + COLLAR, sx1 + COLLAR + HEADER[0])
    against_wall = hole is not None and hole[1] > x1 - HEADER[0]
    for k in range(count + 1):
        z = z0 + (z1 - z0) * (k + 0.5) / (count + 1)
        half = JOIST[0] / 2.0
        start, end, kind = x0, x1, 'joist'
        if hole is not None and against_wall and hole[2] - 0.15 < z < hole[3] + 0.15:
            end = hole[0]
        if stack is not None:
            if z + half > trim_lo[0] and z - half < trim_lo[1] or z + half > trim_hi[0] and z - half < trim_hi[1]:
                continue
            if trim_lo[1] <= z - half and z + half <= trim_hi[0]:
                start, kind = header_x[1], 'tail'
        out.append(Timber(kind, (start, z), (end, z), *JOIST))
    if stack is not None:
        for lo, _hi in (trim_lo, trim_hi):
            for member in range(2):
                z = lo + TRIMMER[0] * (member + 0.5)
                out.append(Timber('trimmer', (x0, z), (x1, z), *TRIMMER))
        out.append(Timber('header', ((header_x[0] + header_x[1]) / 2.0, trim_lo[1]), ((header_x[0] + header_x[1]) / 2.0, trim_hi[0]), *HEADER))
    if hole is not None and not against_wall:
        out = _framed(out, hole, z0, z1)
    if summer:
        xs = (x0 + x1) / 2.0 - 0.9
        out.append(Timber('summer', (xs, z1), (xs, z0), 0.34, 0.32, 0.2))
    return out


def _framed(timbers: list[Timber], hole: tuple[float, float, float, float], z0: float, z1: float) -> list[Timber]:
    """``timbers`` with those crossing ``hole`` cut short, and a header down each side of it from the whole timber before it to the one after."""
    hx0, hx1, hz0, hz1 = hole
    low, high = z0, z1
    cut: list[Timber] = []
    crossing: list[Timber] = []
    for t in timbers:
        _, _, tz0, tz1 = t.footprint
        along_x = t.a[1] == t.b[1]
        if along_x and tz0 < hz1 and hz0 < tz1:
            crossing.append(t)
            continue
        cut.append(t)
        if along_x and tz1 <= hz0:
            low = max(low, tz1)
        elif along_x and tz0 >= hz1:
            high = min(high, tz0)
    for t in crossing:
        z = t.a[1]
        for start, end in ((t.a[0], hx0 - HEADER[0]), (hx1 + HEADER[0], t.b[0])):
            if end - start > 0.05:
                cut.append(Timber(t.kind, (start, z), (end, z), t.width, t.depth, t.drop))
    for x in (hx0 - HEADER[0] / 2.0, hx1 + HEADER[0] / 2.0):
        cut.append(Timber('header', (x, low), (x, high), *HEADER))
    return cut


def wall_plates(x0: float, x1: float, z0: float, z1: float, *, stack: tuple[float, float, float, float] | None = None) -> list[Plate]:
    """The wall plates along the two party walls ``x = x0`` and ``x = x1``, under the joists' ends, the left one stopping at the stack's collar, the trimmers lying on it."""
    top = PLATE_TOP
    right = Plate(x1 - PLATE[0], x1, z0, z1, top)
    if stack is None:
        return [Plate(x0, x0 + PLATE[0], z0, z1, top), right]
    sz0, sz1 = stack[2] - COLLAR, stack[3] + COLLAR
    return [Plate(x0, x0 + PLATE[0], z0, sz0, top), Plate(x0, x0 + PLATE[0], sz1, z1, top), right]
