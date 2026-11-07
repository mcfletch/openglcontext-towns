"""A town on a hillside: the steepest ground plots are built on is a setting of the world."""
from __future__ import annotations

import numpy as np

from opengl_towns.plan import World
from opengl_towns.terrain import RollingTerrain, slope
from opengl_towns.town import Town

from .test_town import small_plan


def hill(max_slope: float | None, tilt: float = 0.6) -> Town:
    world = {} if max_slope is None else {'max_slope': max_slope}
    return Town(small_plan(**world), RollingTerrain(3, relief=2.0, tilt=(0.0, tilt)))


def test_the_default_limit_is_a_slope_of_0_45_and_is_held_to_a_sensible_range() -> None:
    assert World().max_slope == 0.45
    assert World(max_slope=5.0).slope_limit == 1.5 and World(max_slope=0.0).slope_limit == 0.1


def test_ground_steeper_than_the_limit_is_left_unbuilt() -> None:
    assert len(hill(None).buildings) == 0                     # a slope of 0.6 is over the default limit


def test_a_hillside_town_builds_where_its_world_allows_the_slope() -> None:
    town = hill(0.9)
    assert len(town.buildings) > 40
    centres = np.array([p.centre for p in town.plots])
    assert float(slope(town.terrain, centres[:, 0], centres[:, 1], step=3.0).max()) <= 0.9 + 1e-9
