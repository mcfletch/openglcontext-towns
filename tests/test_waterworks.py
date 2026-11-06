from __future__ import annotations

import numpy as np

from opengl_towns.frame import Frame, Weathering
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.plan import Feature, TownPlan, World
from opengl_towns.rng import Stream
from opengl_towns.terrain import RollingTerrain
from opengl_towns.town import Town
from opengl_towns.waterworks import boat, bridge, crane, wharf

RIVER = np.array([[-300.0, 60.0], [-100.0, 30.0], [100.0, 50.0], [300.0, 20.0]])


def builder(library) -> MeshBuilder:
    return MeshBuilder({n: library[n] for n in library._materials}, cell=1.5)


def test_bridge_builds_walls_arches_and_a_deck(library) -> None:
    mesh = builder(library)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    bridge(frame, np.array([0.0, 0.0]), np.array([22.0, 5.0]), 0.5, 0.5, 6.0, -0.4, Stream(1, 'b'))
    assert mesh.triangle_count() > 200
    assert {'stone_warm', 'cobble_warm', 'stone_blocks'} <= set(mesh.chunks)


def test_wharf_boat_and_crane_build(library) -> None:
    mesh = builder(library)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    wharf(frame, np.array([10.0, 10.0]), np.array([0.0, 1.0]), 0.6, -0.4, Stream(2, 'w'))
    boat(frame, 12.0, -0.2, 16.0, 0.4, Stream(3, 'boat'))
    crane(frame, 0.0, 0.0, 0.0, 0.0)
    positions = np.concatenate([c.arrays()['positions'] for c in mesh.chunks.values()])
    assert np.isfinite(positions).all()
    assert mesh.triangle_count() > 400


def test_a_river_gives_bridges_and_no_plots_in_the_water() -> None:
    terrain = RollingTerrain(6, relief=2.0, river=RIVER, river_width=18.0)
    plan = TownPlan(world=World(seed=4, radius=150.0)).with_feature(Feature('m', 'market', (0.0, 0.0), size=(24.0, 18.0)))
    town = Town(plan, terrain)
    assert town.streets.bridges, 'no road crossed the river'
    for start, end, width in town.streets.bridges:
        assert terrain.water(np.array([(start[0] + end[0]) / 2]), np.array([(start[1] + end[1]) / 2]))[0] or np.linalg.norm(end - start) > 4
        assert width > 2.0
    centres = np.array([p.centre for p in town.plots])
    assert not terrain.water(centres[:, 0], centres[:, 1]).any()


def test_terrain_without_a_river_has_no_water() -> None:
    terrain = RollingTerrain(3, relief=20.0)
    xs = np.linspace(-400, 400, 80)
    assert not terrain.water(xs, xs[::-1]).any()
