"""A building drawn from afar is as dark as the same building drawn close, so a tile that refines does not change a house's tone."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


@pytest.fixture(scope='module')
def geometry(library) -> TownGeometry:
    return TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)


#: The materials of a building's walls and roof. Its footpath, yard, hedges and fences are laid in place with no weathering at any detail.
WALLS = ('plaster', 'facade', 'front_', 'wall_', 'roof', 'thatch', 'door_oak', 'stone_warm')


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


def test_a_coarse_building_keeps_its_turret(library) -> None:
    """The corner turret is part of a house's outline: the far build has it at the same place and height as the full one."""
    from dataclasses import replace

    from openglcontext_towns.frame import Frame
    from openglcontext_towns.house import HouseSpec, build_house, build_massing
    from openglcontext_towns.rng import Stream
    base = HouseSpec(width=7.0, depth=8.0, storeys=(2.8, 2.5, 2.4), jetty=(0.0, 0.0, 0.0), chimney='none', door_x=0.7, ext_stair=False, wing=0.0,
                     ivy=0.0, pots=0.0, dormers=0, pitch=42.0, ridge_axis='x', turret=1)

    def top_and_reach(spec, build) -> tuple[float, float]:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
        build(frame, spec, Stream(1, 'h'))
        points = np.concatenate([p.positions for p in mesh.mesh().primitives])
        return float(points[:, 1].max()), float(points[:, 0].max())

    with_turret, wide = top_and_reach(base, build_massing)
    without, narrow = top_and_reach(replace(base, turret=0), build_massing)
    full_top, full_reach = top_and_reach(base, build_house)
    assert wide > narrow + 0.5                              # it stands out past the right-hand wall
    assert abs(wide - full_reach) < 0.5
    assert with_turret >= without and abs(with_turret - full_top) < 1.0


def test_a_stone_house_is_stone_in_the_coarse_build(library) -> None:
    """Massing walls a stone building in its stone, where it had painted every wall that was not timber in the plaster colour."""
    from openglcontext_towns.frame import Frame
    from openglcontext_towns.house import HouseSpec, build_massing
    from openglcontext_towns.rng import Stream
    spec = HouseSpec(width=9.0, depth=8.0, storeys=(3.0, 2.8, 2.6), jetty=(0.0, 0.0, 0.0), facade='stone', stone='stone_rubble', plaster='plaster_ochre',
                     chimney='none', door_x=0.7, ext_stair=False, wing=0.0, ivy=0.0, pots=0.0, dormers=0, ridge_axis='x')
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    build_massing(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1), spec, Stream(1, 'h'))
    names = {p.extras['material'] for p in mesh.mesh().primitives}
    assert 'stone_rubble' in names and 'plaster_ochre' not in names


def test_a_carriage_arch_and_an_arcade_show_as_openings_in_the_coarse_build(library) -> None:
    """At full detail the ground floor is open there; the coarse build paints each opening dark rather than closing the wall."""
    from dataclasses import replace

    from openglcontext_towns.frame import Frame
    from openglcontext_towns.house import HouseSpec, build_massing
    from openglcontext_towns.rng import Stream
    base = HouseSpec(width=9.0, depth=8.0, storeys=(3.5, 2.8, 2.6), jetty=(0.0, 0.0, 0.0), plaster='plaster_cream', chimney='none', door_x=0.7,
                     ext_stair=False, wing=0.0, ivy=0.0, pots=0.0, dormers=0, ridge_axis='x')

    def dark_area(spec) -> float:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
        build_massing(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1), spec, Stream(1, 'h'))
        total = 0.0
        for p in mesh.mesh().primitives:
            if p.extras['material'] == 'opening_dark':
                for tri in p.positions[p.indices.reshape(-1, 3)]:
                    total += 0.5 * float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))
        return total

    assert dark_area(base) == 0.0
    assert dark_area(replace(base, arch=0.5)) > 3.0                 # a 3.2 m by 3.1 m archway
    assert dark_area(replace(base, arcade=True, jetty=(-2.4, 2.4, 0.0))) > 6.0
