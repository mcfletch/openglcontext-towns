"""A town on a coast: the sea lies to one side, and the wall stops at the water."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.bin.town import sea_course
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


def coast(shore: float = -15.0) -> RollingTerrain:
    river, width, depth = sea_course(shore)
    return RollingTerrain(3, relief=2.0, river=river, river_width=width, river_depth=depth)


def test_the_water_begins_within_a_few_metres_of_the_shore() -> None:
    terrain = coast(40.0)
    zs = np.arange(0.0, 120.0, 1.0)
    first = float(zs[int(np.argmax(terrain.water(np.zeros_like(zs), zs)))])
    assert 40.0 <= first <= 52.0
    assert float(terrain.height(np.array([0.0]), np.array([400.0]))[0]) < -8.0               # and the sea is deep out in the middle


def test_no_building_stands_in_the_sea() -> None:
    town = Town(small_plan(), coast())
    assert len(town.buildings) > 20
    origins = np.array([s.origin for s in town.buildings])
    assert not town.terrain.water(origins[:, 0], origins[:, 1]).any()


def test_the_wall_does_not_run_out_over_open_water(library) -> None:
    town = Town(small_plan(), coast())
    geometry = TownGeometry(town, library)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=2.0)
    geometry.wall(mesh, (-400.0, -400.0, 400.0, 400.0), 1)
    points = np.concatenate([p.positions for p in mesh.mesh().primitives])
    assert len(points) > 100                                                  # there is a wall, on the land
    depth = town.terrain.water_level - town.terrain.height(points[:, 0], points[:, 2])
    assert float(depth.max()) < 3.0                                           # nothing stands out in the sea beyond the water's edge
