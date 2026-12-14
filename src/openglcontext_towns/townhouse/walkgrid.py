"""A storey's floor as a grid of the places a body's middle can be: what is reachable, and the way there.

The grid is what the floor planner and the furnisher ask as they place things. :mod:`openglcontext_towns.townhouse.walkcheck`
walks the finished building with the engine's character controller.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from openglcontext_towns.townhouse.rect import Rect

__all__ = ['WalkGrid', 'Reach', 'CELL', 'BODY']

#: The side of a cell, metres.
CELL = 0.1
#: The clear distance a body keeps from anything solid: the walker's radius of 0.3 m and the room to steer by.
BODY = 0.35

Point = tuple[float, float]


class WalkGrid:
    """The floor inside ``bounds``, a body kept ``BODY`` from its edges and from everything blocked."""

    def __init__(self, bounds: Rect, edge: float = BODY) -> None:
        self.origin = (bounds.x0, bounds.z0)
        nx, nz = max(1, int(math.ceil(bounds.width / CELL))), max(1, int(math.ceil(bounds.depth / CELL)))
        self._x = bounds.x0 + (np.arange(nx) + 0.5) * CELL
        self._z = bounds.z0 + (np.arange(nz) + 0.5) * CELL
        inside = bounds.grown(-edge)
        self.open = np.outer((self._x >= inside.x0) & (self._x <= inside.x1), (self._z >= inside.z0) & (self._z <= inside.z1))

    def copy(self) -> WalkGrid:
        other = WalkGrid.__new__(WalkGrid)
        other.origin, other._x, other._z, other.open = self.origin, self._x, self._z, self.open.copy()
        return other

    def _span(self, lo: float, hi: float, axis: int) -> slice:
        """The cells whose middles lie strictly between ``lo`` and ``hi``."""
        middles = self._x if axis == 0 else self._z
        return slice(int(np.searchsorted(middles, lo, 'right')), int(np.searchsorted(middles, hi, 'left')))

    def block(self, rect: Rect, clearance: float = BODY) -> None:
        """Something solid stands on ``rect``."""
        r = rect.grown(clearance)
        self.open[self._span(r.x0, r.x1, 0), self._span(r.z0, r.z1, 1)] = False

    def cell(self, x: float, z: float) -> tuple[int, int] | None:
        i, j = int((x - self.origin[0]) / CELL), int((z - self.origin[1]) / CELL)
        return (i, j) if 0 <= i < self.open.shape[0] and 0 <= j < self.open.shape[1] else None

    def at(self, cell: tuple[int, int]) -> Point:
        return float(self._x[cell[0]]), float(self._z[cell[1]])

    def free(self, x: float, z: float) -> bool:
        """Whether a body fits at ``(x, z)``."""
        found = self.cell(x, z)
        return found is not None and bool(self.open[found])

    def nearest(self, x: float, z: float, within: float = 0.35) -> tuple[int, int] | None:
        """The open cell closest to ``(x, z)``, no farther than ``within``."""
        cells = np.argwhere(self.open[self._span(x - within, x + within, 0), self._span(z - within, z + within, 1)])
        if not len(cells):
            return None
        cells += (self._span(x - within, x + within, 0).start, self._span(z - within, z + within, 1).start)
        away = np.hypot(self._x[cells[:, 0]] - x, self._z[cells[:, 1]] - z)
        best = int(np.argmin(away))
        return (int(cells[best, 0]), int(cells[best, 1])) if away[best] <= within else None

    def reach(self, start: Point) -> Reach:
        """Everywhere a body starting at ``start`` can walk to."""
        first = self.nearest(*start)
        came: dict[tuple[int, int], tuple[int, int] | None] = {}
        if first is not None:
            came[first] = None
            wave = deque([first])
            grid = self.open.tolist()
            nx, nz = self.open.shape
            while wave:
                i, j = here = wave.popleft()
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < nx and 0 <= b < nz and grid[a][b] and (a, b) not in came:
                        came[(a, b)] = here
                        wave.append((a, b))
        return Reach(self, came)


class Reach:
    """The cells a walk from one place gets to."""

    def __init__(self, grid: WalkGrid, came: dict[tuple[int, int], tuple[int, int] | None]) -> None:
        self.grid = grid
        self._came = came
        self.cells = np.zeros(grid.open.shape, dtype=bool)
        for cell in came:
            self.cells[cell] = True

    def near(self, x: float, z: float, within: float = 0.25) -> tuple[int, int] | None:
        """The reached cell closest to ``(x, z)``, no farther than ``within``."""
        grid = WalkGrid.__new__(WalkGrid)
        grid.origin, grid._x, grid._z, grid.open = self.grid.origin, self.grid._x, self.grid._z, self.cells
        return grid.nearest(x, z, within)

    def has(self, x: float, z: float, within: float = 0.25) -> bool:
        """Whether the walk comes within ``within`` of ``(x, z)``."""
        return self.near(x, z, within) is not None

    def area(self, rect: Rect) -> float:
        """The square metres of ``rect`` the walk covers."""
        return float(self.cells[self.grid._span(rect.x0, rect.x1, 0), self.grid._span(rect.z0, rect.z1, 1)].sum()) * CELL ** 2

    def points(self, rect: Rect) -> list[Point]:
        """The reached places inside ``rect``."""
        sx, sz = self.grid._span(rect.x0, rect.x1, 0), self.grid._span(rect.z0, rect.z1, 1)
        return [self.grid.at((int(i) + sx.start, int(j) + sz.start)) for i, j in np.argwhere(self.cells[sx, sz])]

    def _clear(self, a: Point, b: Point) -> bool:
        """Whether the straight line from ``a`` to ``b`` stays on reached floor."""
        steps = max(1, int(math.dist(a, b) / (CELL / 2)))
        for k in range(1, steps):
            t = k / steps
            found = self.grid.cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if found is None or not self.cells[found]:
                return False
        return True

    def way_to(self, x: float, z: float) -> list[Point] | None:
        """The way from the start to ``(x, z)`` as the corners to walk to in turn, or None where there is none."""
        cell = self.near(x, z)
        if cell is None:
            return None
        path = []
        step: tuple[int, int] | None = cell
        while step is not None:
            path.append(self.grid.at(step))
            step = self._came[step]
        path.reverse()
        path.append((x, z))
        corners, i = [], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._clear(path[i], path[j]):
                j -= 1
            corners.append(path[j])
            i = j
        return corners
