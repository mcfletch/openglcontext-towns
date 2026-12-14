"""A town on a hillside: the steepest ground plots are built on is a setting of the world."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.plan import World
from openglcontext_towns.terrain import RollingTerrain, slope
from openglcontext_towns.town import Town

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


def test_no_hedge_floats_over_the_ground_on_a_hillside(library, monkeypatch) -> None:
    """Street hedges are built at the height of the ground under them, once; a frame already lifted to the ground put them a ground's height too high."""
    from openglcontext_towns import yards
    from openglcontext_towns.tiles import Levels, TownGeometry
    monkeypatch.setattr(yards, 'HEDGES', True)
    town = Town(small_plan(max_slope=1.0), RollingTerrain(3, relief=2.0, tilt=(0.0, 0.5)))
    geometry = TownGeometry(town, library)
    mesh = geometry.region((-50.0, -50.0, 50.0, 50.0), [(0.0, 0.0)], Levels(60.0, 120.0))
    cores = [p.positions for p in mesh.primitives if p.extras['material'] == 'hedge_core']
    assert cores, 'the town has no hedges to test'
    points = np.concatenate(cores)
    above = points[:, 1] - geometry.height(points[:, 0], points[:, 2])
    assert float(above.max()) < 1.8 and float(above.min()) > -1.0


def test_a_town_has_no_hedges_while_they_are_off(library) -> None:
    """Hedges are switched off (``yards.HEDGES``); a boundary the draw made a hedge is a fence, so none of the hedge materials is built."""
    from openglcontext_towns.tiles import Levels, TownGeometry
    town = Town(small_plan(max_slope=1.0), RollingTerrain(3, relief=2.0, tilt=(0.0, 0.5)))
    mesh = TownGeometry(town, library).region((-50.0, -50.0, 50.0, 50.0), [(0.0, 0.0)], Levels(60.0, 120.0))
    assert not [p for p in mesh.primitives if p.extras['material'] == 'hedge_core']
