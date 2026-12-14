"""Lanes behind the rows of houses: straight down a block, in the middle, and more of them where the town is dense."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.blocks import Block, subdivide
from openglcontext_towns.fields import Fields
from openglcontext_towns.plan import TownPlan, World, Zone


def rectangle(width: float, depth: float, centre=(0.0, 0.0)) -> Block:
    x, z = centre
    polygon = np.array([[x - width / 2, z - depth / 2], [x + width / 2, z - depth / 2], [x + width / 2, z + depth / 2], [x - width / 2, z + depth / 2]])
    return Block(polygon, ['street'] * 4)


def plan(*zones: Zone) -> TownPlan:
    town = TownPlan(world=World(seed=4, radius=140.0))
    for zone in zones:
        town = town.with_zone(zone)
    return town


def lane_angles(leaves: list[Block]) -> list[float]:
    """How far, degrees, each lane chord is from the nearest axis of the block."""
    seen: dict[tuple, float] = {}
    for leaf in leaves:
        for a, b in leaf.lanes:
            d = b - a
            seen[(round(float(a[0]), 3), round(float(a[1]), 3), round(float(b[0]), 3), round(float(b[1]), 3))] = abs(math.degrees(math.atan2(d[1], d[0]))) % 180.0
    return [min(angle % 90.0, 90.0 - angle % 90.0) for angle in seen.values()]


def test_every_lane_is_laid_along_or_across_the_block_not_at_an_angle() -> None:
    block = rectangle(120.0, 60.0)
    leaves = subdivide(block, Fields(plan()), seed=4)
    assert len(leaves) >= 2
    assert all(angle < 4.0 for angle in lane_angles(leaves)), lane_angles(leaves)


def test_the_lane_runs_down_the_middle_so_each_row_of_houses_has_the_same_depth() -> None:
    leaves = subdivide(rectangle(120.0, 60.0), Fields(plan()), seed=4)
    lane_z = sorted({round(float(a[1]), 1) for leaf in leaves for a, _b in leaf.lanes if abs(a[1] - _b[1]) < 1.0})
    assert lane_z and all(abs(z) < 0.1 * 60.0 for z in lane_z)


def test_a_thieves_quarter_is_cut_by_more_lanes_than_the_same_block_elsewhere() -> None:
    block = rectangle(44.0, 30.0)
    ring = tuple((40.0 * math.cos(a), 40.0 * math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False))
    elsewhere = subdivide(block, Fields(plan()), seed=4)
    thieves = subdivide(block, Fields(plan(Zone('t', 'thieves', ring))), seed=4)
    assert len(thieves) > len(elsewhere)
