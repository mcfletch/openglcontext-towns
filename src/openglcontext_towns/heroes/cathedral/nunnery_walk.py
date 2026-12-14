"""Where a walker can go in the nunnery: a grid of one floor with the walls and the fixed things grown by the walker's radius, and the doorways cut through the walls.

The plan's rooms, openings and blocks are the only input; :func:`floor` takes more blocks (the footprints of the furnishings) when a layout is
being checked. A walker is a disc of ``plan.walker / 2`` metres, and an opening a walker can pass is a door whose width leaves that disc room.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, NunneryPlan
from openglcontext_towns.heroes.shop.plan import Block
from openglcontext_towns.heroes.shop.walk import STEP, Floor

__all__ = ['floor', 'STEP', 'Floor', 'passable']


def _rect(x: NDArray[np.float64], z: NDArray[np.float64], x0: float, x1: float, z0: float, z1: float) -> NDArray[np.bool_]:
    return (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)


def _grown(x: NDArray[np.float64], z: NDArray[np.float64], block: Block, radius: float) -> NDArray[np.bool_]:
    dx = np.maximum(np.maximum(block.x0 - x, x - block.x1), 0.0)
    dz = np.maximum(np.maximum(block.z0 - z, z - block.z1), 0.0)
    return np.hypot(dx, dz) < radius - 1e-9


def passable(plan: NunneryPlan, width: float) -> bool:
    """Whether a walker passes through an opening ``width`` metres wide."""
    return width >= plan.walker + 0.2


def floor(plan: NunneryPlan, level: int, extra: tuple[Block, ...] = ()) -> Floor:
    """The cells of ``level`` a walker's centre can stand on: each room shrunk by the walker's radius, the doors between them, less every fixed block and every block of ``extra`` grown by it."""
    r = plan.walker / 2.0
    xs = np.arange(-plan.x_out - 2.5, plan.x_out + 2.5 + STEP / 2.0, STEP)
    zs = np.arange(-plan.z_out - 2.5, plan.z_out + 2.5 + STEP / 2.0, STEP)
    x, z = np.meshgrid(xs, zs)
    free = np.zeros(x.shape, dtype=bool)
    for room in plan.level_rooms(level):
        free |= _rect(x, z, room.x0 + r, room.x1 - r, room.z0 + r, room.z1 - r)
    rooms = plan.rooms()
    for a, b in plan.open_pairs():
        ra, rb = rooms[a], rooms[b]
        if ra.level == level:
            free |= _rect(x, z, max(ra.x0, rb.x0) + r, min(ra.x1, rb.x1) - r, min(ra.z0, rb.z0) - r, max(ra.z1, rb.z1) + r) & (_rect(x, z, -9.0, 9.0, min(ra.z1, rb.z1) - 2 * r, max(ra.z0, rb.z0) + 2 * r))
    eps = STEP
    for o in plan.openings(level):
        if o.kind != 'door' or not passable(plan, o.width):
            continue
        wall = plan.wall_named(o.wall)
        wx0, wx1, wz0, wz1 = wall.rect()
        if wall.axis == 'x':
            free |= _rect(x, z, o.lo + r, o.hi - r, wz0 - r - eps, wz1 + r + eps)
        else:
            free |= _rect(x, z, wx0 - r - eps, wx1 + r + eps, o.lo + r, o.hi - r)
    if level == GROUND:
        # the doors to the world: a strip of ground outside each, so a route may begin on the threshold
        for o in plan.openings(GROUND):
            if o.kind == 'door' and o.wall in ('north', 'west', 'east'):
                wall = plan.wall_named(o.wall)
                wx0, wx1, wz0, wz1 = wall.rect()
                if wall.axis == 'x':
                    free |= _rect(x, z, o.lo + r, o.hi - r, wz1, wz1 + 0.6)
                elif wall.pos < 0:
                    free |= _rect(x, z, wx0 - 0.6, wx0, o.lo + r, o.hi - r)
                else:
                    free |= _rect(x, z, wx1, wx1 + 0.6, o.lo + r, o.hi - r)
    for block in (*plan.blocks(level), *extra):
        free &= ~_grown(x, z, block, r)
    return Floor(float(xs[0]), float(zs[0]), free)
