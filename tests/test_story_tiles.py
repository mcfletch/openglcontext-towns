"""A story edit has the tiles it touches made again and no others."""
from __future__ import annotations

import math

import pytest

from openglcontext_towns.story import Edit, TownState, tell
from openglcontext_towns.streaming import TownTiles
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


@pytest.fixture(scope='module')
def tiles(library) -> TownTiles:
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    return TownTiles(TownGeometry(town, library), library)


def triangles(tiles: TownTiles, key) -> int:
    mesh, _cloths = tiles.build(key)
    return sum(len(p.indices) // 3 for p in mesh.primitives)


def cell_of(tiles: TownTiles, spec) -> tuple[int, int]:
    return math.floor(spec.origin[0] / tiles.cell), math.floor(spec.origin[1] / tiles.cell)


class Node:
    """What the engine's ``GeneratedTiles`` gives a caller: ``invalidate`` takes the function that says which keys are out of date."""

    def __init__(self) -> None:
        self.matches: list = []

    def invalidate(self, match) -> int:
        self.matches.append(match)
        return 0


def test_burning_a_building_changes_its_tile_and_the_rest_are_left_as_they_were(tiles: TownTiles) -> None:
    spec = tiles.geometry.town.buildings[0]
    ix, iz = cell_of(tiles, spec)
    far = next(s for s in tiles.geometry.town.buildings if abs(cell_of(tiles, s)[0] - ix) > 1 or abs(cell_of(tiles, s)[1] - iz) > 1)
    fx, fz = cell_of(tiles, far)
    before_near, before_far = triangles(tiles, (ix, iz, 0)), triangles(tiles, (fx, fz, 0))
    node = Node()
    state = tell(TownState(tiles.geometry.town.plan), Edit('burn', spec.id, {}), tiles, node)
    assert state.plan.override_for(spec.id)['state'] == 'burnt'
    match = node.matches[-1]
    assert match((ix, iz, 0)) and match((ix, iz, 2))                                   # its tile, at every band
    assert not match((fx, fz, 0)) and not match(TownTiles.APRON)                       # a tile away from it, and the grass beyond the town
    assert triangles(tiles, (ix, iz, 0)) != before_near
    assert triangles(tiles, (fx, fz, 0)) == before_far


def test_an_edit_to_the_whole_world_has_every_tile_made_again(tiles: TownTiles) -> None:
    node = Node()
    tell(TownState(tiles.geometry.town.plan), Edit('set_world', 'world', {'mood': 'dusk'}), tiles, node)
    match = node.matches[-1]
    assert match((0, 0, 0)) and match((5, -3, 2)) and match(TownTiles.APRON)
    assert tiles.geometry.town.plan.world.mood == 'dusk'


def test_without_a_node_the_tiles_are_changed_and_nothing_else(tiles: TownTiles) -> None:
    state = tell(TownState(tiles.geometry.town.plan), Edit('rename', 'c', {'name': 'St Aldric'}), tiles)
    assert state.plan.feature('c').name == 'St Aldric'
