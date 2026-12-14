"""Where a walker can go on the church's main floor: a grid of the floor with the piers, the stair's foot, the font, the stands and the rest grown by the walker's radius.

The plan's piers and the layout's solid pieces are the only input. A walker is a disc of ``walker / 2`` metres. The arcade's openings are the spans between piers.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray

from openglcontext_towns.heroes.cathedral.layout import church_layout, footprint
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan

__all__ = ['Floor', 'main_floor', 'STEP']

STEP = 0.05
#: Pieces a walker passes under or through: they hang high or are carried over the floor.
HIGH = 5.0


class Floor:
    """The cells of the floor a walker's centre can stand on, on a grid of ``STEP`` metres."""

    def __init__(self, x0: float, z0: float, free: NDArray[np.bool_]) -> None:
        self.x0, self.z0, self.free = x0, z0, free

    def cell(self, x: float, z: float) -> tuple[int, int]:
        """The ``(row, column)`` containing ``(x, z)``; rows run toward -z."""
        return (int(round((self.z0 - z) / STEP)), int(round((x - self.x0) / STEP)))

    def is_free(self, x: float, z: float) -> bool:
        """Whether a walker's centre can stand at ``(x, z)``."""
        r, c = self.cell(x, z)
        return 0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1] and bool(self.free[r, c])

    def reach(self, x: float, z: float) -> NDArray[np.bool_]:
        """The cells connected to ``(x, z)`` by free cells, 8-connected."""
        seen = np.zeros_like(self.free)
        r0, c0 = self.cell(x, z)
        if not (0 <= r0 < self.free.shape[0] and 0 <= c0 < self.free.shape[1] and self.free[r0, c0]):
            return seen
        seen[r0, c0] = True
        queue = deque([(r0, c0)])
        rows, cols = self.free.shape
        while queue:
            r, c = queue.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols and self.free[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        queue.append((rr, cc))
        return seen

    def can_reach(self, start: tuple[float, float], goal: tuple[float, float]) -> bool:
        """Whether a walker at ``start`` can get to ``goal``."""
        seen = self.reach(*start)
        r, c = self.cell(*goal)
        return bool(0 <= r < seen.shape[0] and 0 <= c < seen.shape[1] and seen[r, c])


def main_floor(plan: CathedralPlan) -> Floor:
    """The main floor from the west wall to the end of the aisles, between the aisle walls, with every pier and solid piece grown by the walker's radius."""
    x0, x1 = -plan.aisle_x, plan.aisle_x
    z0, z1 = -plan.west_wall, plan.aisle_end
    cols, rows = int(round((x1 - x0) / STEP)) + 1, int(round((z0 - z1) / STEP)) + 1
    xs = x0 + np.arange(cols) * STEP
    zs = z0 - np.arange(rows) * STEP
    free = np.ones((rows, cols), dtype=bool)
    radius = plan.walker / 2.0
    X, Z = np.meshgrid(xs, zs)
    blocks = list(plan.pier_blocks())
    for p in church_layout(plan):
        if p.solid and p.y < HIGH and p.room not in ('portal', 'tower'):
            blocks.append(footprint(p))
    # the stair fills its strip of each aisle, and the sanctuary's steps are walkable
    for sign in (-1.0, 1.0):
        s = plan.stair
        a, b = sorted((sign * s.x0, sign * s.x1))
        blocks.append((a, b, s.z_top, s.z0))
    for bx0, bx1, bz0, bz1 in blocks:
        near = (bx0 - radius < X) & (bx1 + radius > X) & (bz0 - radius < Z) & (bz1 + radius > Z)
        free &= ~near
    return Floor(x0, z0, free)
