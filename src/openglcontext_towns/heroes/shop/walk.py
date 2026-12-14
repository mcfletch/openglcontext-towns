"""Where a walker can go in the shop: a grid of the floor of a level with the fixed things and the walls grown by the walker's radius, and the cells one can reach from a point.

The plan's rooms, doors and blocks are the only input. A walker is a disc of ``plan.walker / 2`` metres; a door is passable
where its width leaves that disc room.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray

from openglcontext_towns.heroes.shop.plan import Block, ShopPlan

__all__ = ['Floor', 'floor']

STEP = 0.05


class Floor:
    """The cells of one level a walker's centre can stand on, on a grid of ``STEP`` metres."""

    def __init__(self, x0: float, z0: float, free: NDArray[np.bool_]) -> None:
        self.x0, self.z0, self.free = x0, z0, free

    def cell(self, x: float, z: float) -> tuple[int, int]:
        """The ``(row, column)`` containing ``(x, z)``: rows run along z."""
        return (int(round((z - self.z0) / STEP)), int(round((x - self.x0) / STEP)))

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
        """Whether a walker at ``start`` can get to ``goal`` (both are centres of the walker)."""
        seen = self.reach(*start)
        r, c = self.cell(*goal)
        return bool(0 <= r < seen.shape[0] and 0 <= c < seen.shape[1] and seen[r, c])


def _rect(x: NDArray[np.float64], z: NDArray[np.float64], x0: float, x1: float, z0: float, z1: float) -> NDArray[np.bool_]:
    return (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)


def _grown(x: NDArray[np.float64], z: NDArray[np.float64], block: Block, radius: float) -> NDArray[np.bool_]:
    dx = np.maximum(np.maximum(block.x0 - x, x - block.x1), 0.0)
    dz = np.maximum(np.maximum(block.z0 - z, z - block.z1), 0.0)
    return np.hypot(dx, dz) < radius - 1e-9


def _below(plan: ShopPlan, x: NDArray[np.float64], z: NDArray[np.float64], r: float, eps: float) -> NDArray[np.bool_]:
    """The cells a walker's centre can stand on below the ground: the cellar's hall, the passage through its front wall and the sewer's ledge."""
    cellar = plan.cellar
    rooms = cellar.rooms()
    hall, sewer = rooms['cellar'], rooms['sewer']
    free = _rect(x, z, hall.x0 + r, hall.x1 - r, hall.z0 + r, hall.z1 - r)
    door = cellar.sewer_door
    free |= _rect(x, z, door.x0 + r, door.x1 - r, hall.z1 - r - eps, sewer.z0 + r + eps)
    ledge = cellar.ledge
    free |= _rect(x, z, sewer.x0 + r, sewer.x1 - r, ledge[0] + r, ledge[1] - r)
    return free


def floor(plan: ShopPlan, level: int) -> Floor:
    """The floor of ``level`` (-1 for the cellar and the sewer's ledge): rooms and the doors between them, shrunk by the walker's radius, less every fixed block grown by it."""
    r = plan.walker / 2.0
    rooms = plan.rooms()
    xs = np.arange(plan.x_left - 1.5, plan.x_right + 1.5 + STEP / 2.0, STEP)
    zs = np.arange(plan.z_rear - 0.5, plan.street + 0.5 + STEP / 2.0, STEP)
    x, z = np.meshgrid(xs, zs)
    free = np.zeros(x.shape, dtype=bool)
    eps = STEP
    if level == -1:
        free |= _below(plan, x, z, r, eps)
    elif level == 0:
        for name in ('shop', 'storeroom'):
            room = rooms[name]
            free |= _rect(x, z, room.x0 + r, room.x1 - r, room.z0 + r, room.z1 - r)
        street = rooms['street']
        free |= _rect(x, z, street.x0 + r, street.x1 - r, street.z0 + r, street.z1 - r)
        door = plan.opening('storeroom-door')
        free |= _rect(x, z, door.x0 + r, door.x1 - r, plan.partition_z[1] - r - eps, plan.partition_z[0] + r + eps)
        front = plan.opening('front-door')
        free |= _rect(x, z, front.x0 + r, front.x1 - r, plan.front_inner(0) - r - eps, r + eps)
    else:
        room = rooms['workshop' if level == 1 else 'attic']
        free |= _rect(x, z, room.x0 + r, room.x1 - r, room.z0 + r, room.z1 - r)
    for block in plan.cellar.walk_blocks() if level == -1 else plan.blocks(level):
        free &= ~_grown(x, z, block, r)
    return Floor(float(xs[0]), float(zs[0]), free)
