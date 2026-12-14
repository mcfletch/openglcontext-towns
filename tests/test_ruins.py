"""A building's ``state``: burnt out, or fallen in."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.compose import build_building
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.story import EDITS, Edit, TownState

from .test_town import small_plan


def build(library, spec: HouseSpec, detail: int = 0) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
    stream = Stream(1, 'ruin')
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, Weathering(stream.child('age'), age=0.5, height=8.0, size=(5, 8)), detail=detail)
    with frame.active():
        build_building(frame, spec, stream, massing=detail >= 2)
    return mesh


def triangles(mesh: MeshBuilder, material: str) -> int:
    chunk = mesh.chunks.get(material)
    return 0 if chunk is None else len(chunk.arrays()['positions'])


def top_of(mesh: MeshBuilder) -> float:
    return max(float(chunk.arrays()['positions'][:, 1].max()) for chunk in mesh.chunks.values() if len(chunk.arrays()['positions']))


def brightness(mesh: MeshBuilder) -> float:
    colours = [chunk.arrays()['colors'][:, :3] for chunk in mesh.chunks.values() if len(chunk.arrays()['colors'])]
    return float(np.concatenate(colours).mean())


@pytest.mark.parametrize('detail', [0, 2])
def test_a_burnt_building_has_its_walls_and_no_roof(library, detail) -> None:
    whole = build(library, HouseSpec(chimney='none', dormers=0), detail)
    burnt = build(library, HouseSpec(chimney='none', dormers=0, state='burnt'), detail)
    assert triangles(whole, 'roof_tile_red') > 0 and triangles(burnt, 'roof_tile_red') == 0
    assert top_of(burnt) > 7.0 and triangles(burnt, 'oak_dark') > 0      # the gable walls and the rafters stand


@pytest.mark.parametrize('detail', [0, 2])
def test_a_burnt_building_is_blackened(library, detail) -> None:
    assert brightness(build(library, HouseSpec(state='burnt'), detail)) < 0.7 * brightness(build(library, HouseSpec(), detail))


def test_a_fallen_building_is_one_low_storey_of_wall_and_rubble(library) -> None:
    whole = build(library, HouseSpec())
    fallen = build(library, HouseSpec(state='ruin'))
    assert top_of(fallen) < 0.4 * top_of(whole)
    assert triangles(fallen, 'stone_rubble') > 0


def test_burn_collapse_and_restore_are_edits_that_set_the_state_of_one_building() -> None:
    assert {'burn', 'collapse', 'restore'} <= set(EDITS)
    state = TownState(small_plan(), locate=lambda id: (0.0, 0.0, 10.0, 10.0))
    burnt = state.apply(Edit('burn', 'pabc', {}))
    assert burnt.plan.override_for('pabc')['state'] == 'burnt'
    assert burnt.apply(Edit('collapse', 'pabc', {})).plan.override_for('pabc')['state'] == 'ruin'
    assert burnt.apply(Edit('restore', 'pabc', {})).plan.override_for('pabc')['state'] == ''
    assert burnt.cells(Edit('burn', 'pabc', {}), 48.0) == {(0, 0)}


def test_a_town_locates_a_building_for_the_edits_that_change_one() -> None:
    from openglcontext_towns.story import building_locator, call_tool
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    spec = town.buildings[0]
    x0, z0, x1, z1 = building_locator(town)(spec.id)
    assert x0 < spec.origin[0] < x1 and z0 < spec.origin[1] < z1 and building_locator(town)('ghost') is None
    state, said = call_tool(TownState(town.plan), town, 'burn', {'target': spec.id, 'params': {}})
    assert state.plan.override_for(spec.id)['state'] == 'burnt' and 'x ' in said
