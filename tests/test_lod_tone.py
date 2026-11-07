"""A building drawn from afar is as dark as the same building drawn close, so a tile that refines does not change a house's tone."""
from __future__ import annotations

import numpy as np
import pytest

from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.terrain import RollingTerrain
from opengl_towns.tiles import TownGeometry
from opengl_towns.town import Town

from .test_town import small_plan


@pytest.fixture(scope='module')
def geometry(library) -> TownGeometry:
    return TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)


#: The materials of a building's walls and roof. Its footpath, yard, hedges and fences are laid in place with no weathering at any detail.
WALLS = ('plaster', 'facade', 'wall_', 'roof', 'thatch', 'door_oak', 'stone_warm')


def tone(geometry: TownGeometry, library, spec, detail: int) -> float:
    """The mean vertex colour (0 black, 1 white) of the building's walls and roof built at ``detail``."""
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    geometry.building(mesh, spec, detail)
    colours = np.concatenate([chunk.arrays()['colors'][:, :3] for name, chunk in mesh.chunks.items() if name.startswith(WALLS)])
    return float(colours.mean())


@pytest.mark.parametrize('detail', [1, 2])
def test_a_coarse_building_has_the_tone_of_the_full_one(geometry, library, detail: int) -> None:
    specs = [b for b in geometry.town.buildings if b.house.width > 4.0][:6]
    assert specs
    for spec in specs:
        assert abs(tone(geometry, library, spec, detail) - tone(geometry, library, spec, 0)) < 0.15
