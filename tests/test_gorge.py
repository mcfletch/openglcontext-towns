"""A gorge: a plateau with a river in a deep cut, the town on both lips."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.town import Town

from .test_town import small_plan

RIVER = np.array([[-200.0, 0.0], [200.0, 0.0]])


def gorge(depth: float = 25.0, width: float = 40.0) -> RollingTerrain:
    return RollingTerrain(3, relief=2.0, river=RIVER, river_width=width, gorge=depth)


def test_the_land_is_a_plateau_at_the_lips_and_the_river_runs_in_the_bottom() -> None:
    terrain = gorge()
    across = np.linspace(-60.0, 60.0, 241)
    heights = terrain.height(np.zeros_like(across), across)
    wet = terrain.water(np.zeros_like(across), across)
    assert heights[0] > 20.0 and heights[-1] > 20.0 and abs(heights[0] - heights[-1]) < 6.0
    assert heights[120] < -4.0 and wet[120] and not wet[0] and not wet[-1]
    assert heights.max() - heights.min() > 25.0
    assert wet.sum() * 0.5 < 20.0                                   # the water is the narrow foot of the gorge, not its whole width


def test_the_walls_fall_steeply_from_the_rim() -> None:
    terrain = gorge()
    across = np.linspace(0.0, 30.0, 301)
    heights = terrain.height(np.zeros_like(across), across)
    assert float(np.abs(np.diff(heights) / 0.1).max()) > 1.0        # steeper than 45 degrees somewhere on the wall


def test_a_town_stands_on_the_lips_and_none_in_the_gorge() -> None:
    town = Town(small_plan(), gorge())
    assert len(town.buildings) > 20
    for spec in town.buildings:
        assert abs(spec.origin[1]) > 10.0                            # clear of the channel
    on_the_lips = {spec.origin[1] > 0 for spec in town.buildings}
    assert on_the_lips == {True, False}                              # on both sides
    heights = town.terrain.height(np.array([s.origin[0] for s in town.buildings]), np.array([s.origin[1] for s in town.buildings]))
    assert float(heights.min()) > 15.0                               # all up on the plateau


def test_a_gorge_of_no_depth_is_the_ordinary_river() -> None:
    plain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=40.0)
    assert plain.gorge == 0.0 and abs(float(plain.height(np.array([0.0]), np.array([100.0]))[0])) < 6.0
