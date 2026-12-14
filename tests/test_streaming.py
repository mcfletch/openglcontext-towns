"""The streamed town: which tiles are named near a point, and what a tile holds."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.plan import Feature, TownPlan, World
from openglcontext_towns.streaming import MARGIN, TownTiles
from openglcontext_towns.terrain import FlatTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town


@pytest.fixture(scope='module')
def tiles(library) -> TownTiles:
    plan = TownPlan(world=World(seed=4, radius=140.0)).with_feature(Feature('m', 'market', (0.0, 0.0), size=(30.0, 22.0)))
    town = Town(plan, FlatTerrain())
    return TownTiles(TownGeometry(town, library), library, cell=40.0, near=45.0, mid=90.0)


def test_keys_near_name_the_apron_and_each_cell_once(tiles: TownTiles) -> None:
    keys = list(tiles.keys_near(np.array([0.0, 2.0, 0.0]), 100.0))
    assert tiles.APRON in keys
    cells = [(k[0], k[1]) for k in keys if k != tiles.APRON]
    assert len(cells) == len(set(cells))
    assert (0, 0) in cells and (-1, -1) in cells


def test_a_tile_is_finer_the_nearer_it_is(tiles: TownTiles) -> None:
    keys = {(k[0], k[1]): k[2] for k in tiles.keys_near(np.array([20.0, 2.0, 20.0]), 200.0) if k != tiles.APRON}
    assert keys[(0, 0)] == 0
    assert keys[(3, 3)] > keys[(0, 0)]


def test_a_tile_keeps_its_band_within_the_margin(library) -> None:
    plan = TownPlan(world=World(seed=4, radius=140.0))
    tiles = TownTiles(TownGeometry(Town(plan, FlatTerrain()), library), library, cell=40.0, near=45.0, mid=90.0)
    assert tiles._band_of(2, 0, 40.0) == 0
    assert tiles._band_of(2, 0, 45.0 + MARGIN / 2) == 0
    assert tiles._band_of(2, 0, 45.0 + MARGIN * 2) == 1


def test_bounds_hold_the_tile(tiles: TownTiles) -> None:
    box = tiles.bounds((1, -2, 0))
    assert np.allclose(box.center, [60.0, 0.0, -60.0])
    assert box.radius > 40.0 * 0.7


def test_generate_makes_drawable_shapes_without_gl(tiles: TownTiles) -> None:
    scene, nbytes = tiles.generate((0, 0, 0))
    assert nbytes > 10_000
    assert len(scene.group.children) > 3
    assert scene.radius > 10.0
