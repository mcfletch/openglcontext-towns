"""No two surfaces of a building lie in one plane where both can be seen: a depth buffer shows them as a flicker."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.compose import build_building
from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

from .test_town import small_plan
from .zfight import coplanar_overlaps


def triangles(mesh: MeshBuilder) -> list[tuple[str, np.ndarray]]:
    return [(p.extras['material'], p.positions[p.indices.reshape(-1, 3)]) for p in mesh.mesh().primitives]


def built(library, spec: HouseSpec) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    build_building(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), spec, Stream(3, 'zfight'))
    return mesh


def test_the_detector_finds_two_boxes_that_share_a_face_plane(library) -> None:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    mesh.box('oak_mid', np.array([0.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 0.1))
    mesh.box('stone_blocks', np.array([0.2, 0.2, 0.0]), np.eye(3), (0.5, 0.5, 0.1))
    found = coplanar_overlaps(triangles(mesh))
    assert found and {m for a, b, _g, _a in found for m in (a, b)} == {'oak_mid', 'stone_blocks'}


def test_the_detector_leaves_two_surfaces_a_centimetre_apart_alone(library) -> None:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    mesh.box('oak_mid', np.array([0.0, 0.0, 0.0]), np.eye(3), (1.0, 1.0, 0.1))
    mesh.box('stone_blocks', np.array([0.2, 0.2, 0.02]), np.eye(3), (0.5, 0.5, 0.09))
    assert coplanar_overlaps(triangles(mesh)) == []


def test_a_shutter_beside_a_corner_stone_does_not_lie_in_its_plane(library) -> None:
    """A narrow plastered front over stone: the window by the corner has its shutter where the quoins stand."""
    spec = HouseSpec(width=4.0, depth=7.0, storeys=(2.9, 2.6), jetty=(0.0, 0.0), chimney='none', stone_storeys=1, ground='stone',
                     facade='plaster', shutters='shutter_green', door_x=0.55, ext_stair=False, wing=0.0, ivy=0.0, pots=0.0, dormers=0)
    found = coplanar_overlaps(triangles(built(library, spec)))
    assert [f for f in found if 'shutter_green' in f[:2]] == []


def town_overlaps(library, count: int) -> dict[tuple[str, str], int]:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    geometry = TownGeometry(town, library)
    totals: dict[tuple[str, str], int] = {}
    for spec in town.buildings[:count]:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
        geometry.building(mesh, spec, 0)
        for a, b, _gap, _area in coplanar_overlaps(triangles(mesh), ignore=[frozenset(pair) for pair in YARD]):
            key = tuple(sorted((a, b)))
            totals[(key[0], key[1])] = totals.get((key[0], key[1]), 0) + 1
    return totals


#: Material pairs that yards and props lay over one another (hedges, fences, ground cover), which are not a building's facade.
YARD = [('hedge_core', 'stone_granite'), ('hedge_core', 'stone_rubble'), ('clump_ivy', 'clump_ivy_light')]


@pytest.fixture(scope='module')
def overlaps(library) -> dict[tuple[str, str], int]:
    return town_overlaps(library, 120)


@pytest.mark.parametrize('kind', ['shutter', 'door_oak', 'glass'])
def test_no_building_of_a_town_fights_over_its_facade(overlaps: dict[tuple[str, str], int], kind: str) -> None:
    assert {pair: n for pair, n in overlaps.items() if any(kind in material for material in pair)} == {}


def test_a_cross_wing_leaves_no_pane_of_the_main_block_in_the_plane_of_its_own_walls(library) -> None:
    """The main block's windows on the wall a wing stands against and across its back wall were inside the wing: panes in its wall's plane, or showing through its windows."""
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    house = Town(small_plan(), RollingTerrain(3, relief=4.0)).building('p959b403990b5').house            # a chandler's with a cross wing
    assert house.cross_wing > 0.0
    found = coplanar_overlaps(triangles(built(library, house)))
    assert [f for f in found if 'glass' in f[:2]] == []
