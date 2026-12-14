"""Yard structures, roof-line details and rear wings."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec, build_house, build_massing
from openglcontext_towns.lived import TRADES, colonnade, kitchen, ladder, wall_gate, washing_line, workshop
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

from .test_town import small_plan


def frame_for(library, detail: int = 0) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)


def extent(mesh: MeshBuilder) -> np.ndarray:
    return np.concatenate([p.positions for p in mesh.mesh().primitives])


def test_colonnade_runs_along_its_length_and_back_by_its_depth(library) -> None:
    mesh, frame = frame_for(library)
    colonnade(frame, 8.0, 2.4, Stream(1, 'c'))
    pos = extent(mesh)
    assert pos[:, 0].min() > -0.6 and pos[:, 0].max() < 8.6
    assert pos[:, 2].min() > -2.9 and pos[:, 2].max() < 0.6
    assert 2.5 < pos[:, 1].max() < 4.5


def test_kitchen_has_an_oven_chimney_and_a_roof(library) -> None:
    mesh, frame = frame_for(library)
    kitchen(frame, Stream(2, 'k'))
    pos = extent(mesh)
    assert pos[:, 1].max() > 3.9
    assert {'roof_planks', 'iron', 'stone_rubble'} <= {p.extras['material'] for p in mesh.mesh().primitives}


@pytest.mark.parametrize('trade', TRADES)
def test_every_trade_builds_a_workshop_within_its_bay(library, trade: str) -> None:
    mesh, frame = frame_for(library)
    workshop(frame, trade, Stream(3, trade))
    pos = extent(mesh)
    assert len(pos) > 200
    assert pos[:, 2].min() > -3.5 and pos[:, 2].max() < 1.5


def test_washing_line_hangs_cloths_below_the_line(library) -> None:
    mesh, frame = frame_for(library)
    washing_line(frame, 5.0, Stream(4, 'w'), height=1.9)
    pos = extent(mesh)
    assert pos[:, 1].max() < 2.1 and pos[:, 1].min() >= 0.0
    assert len({p.extras['material'] for p in mesh.mesh().primitives}) >= 2


def test_ladder_leans_against_the_wall_behind_it(library) -> None:
    mesh, frame = frame_for(library)
    ladder(frame, height=3.0, lean=0.9)
    pos = extent(mesh)
    assert pos[:, 1].max() == pytest.approx(3.0, abs=0.1)
    assert pos[:, 2].max() > 0.8 and pos[:, 2].min() < 0.1


def test_wall_gate_is_a_door_between_piers(library) -> None:
    mesh, frame = frame_for(library)
    wall_gate(frame)
    assert 'door_oak' in {p.extras['material'] for p in mesh.mesh().primitives}


def test_houses_have_gutters_and_a_downpipe(library) -> None:
    mesh, frame = frame_for(library)
    build_house(frame, HouseSpec(), Stream(1, 'h'))
    iron = [p for p in mesh.mesh().primitives if p.extras['material'] == 'iron']
    assert iron and sum(len(p.positions) for p in iron) > 100


def test_a_wing_extends_the_house_back_and_is_lower(library) -> None:
    plain = HouseSpec(width=7.0, depth=7.0, storeys=(2.7, 2.4))
    winged = replace(plain, wing=0.5, wing_side=1, wing_depth=4.0, wing_storeys=1, back_door=False)
    mesh_a, frame_a = frame_for(library)
    mesh_b, frame_b = frame_for(library)
    build_house(frame_a, plain, Stream(1, 'h'))
    build_house(frame_b, winged, Stream(1, 'h'))
    a, b = extent(mesh_a), extent(mesh_b)
    assert b[:, 2].min() < a[:, 2].min() - 3.0
    assert b[:, 1].max() <= a[:, 1].max() + 0.6
    far_a, far_b = frame_for(library, 2)[0], frame_for(library, 2)[0]
    build_massing(Frame(far_b, (0.0, 0.0, 0.0), 0.0, None, detail=2), winged, Stream(1, 'm'))
    build_massing(Frame(far_a, (0.0, 0.0, 0.0), 0.0, None, detail=2), plain, Stream(1, 'm'))
    assert extent(far_b)[:, 2].min() < extent(far_a)[:, 2].min() - 3.0


def test_some_town_buildings_have_wings_that_fit_their_plots() -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    winged = [b for b in town.buildings if b.house.wing > 0.0]
    assert len(winged) > 5
    for b in winged[:20]:
        assert b.house.wing_depth > 1.5 and b.house.depth + b.house.wing_depth <= b.plot.depth + 0.5


def test_yard_kind_is_repeatable_and_covers_the_new_yards() -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    from openglcontext_towns.yards import yard_kind
    town = Town(small_plan(), RollingTerrain(3, relief=4.0))
    kinds = {yard_kind(b, town.seed) for b in town.buildings}
    assert {'kitchen', 'garden'} <= kinds and kinds & {'works', 'colonnade'}
    assert [yard_kind(b, town.seed) for b in town.buildings[:30]] == [yard_kind(b, town.seed) for b in town.buildings[:30]]


def test_ground_has_no_holes_at_a_river_and_ways_keep_off_the_water(library) -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    river = np.array([[-300.0, 40.0], [300.0, 40.0]])
    terrain = RollingTerrain(7, relief=3.0, river=river, river_width=40.0)
    town = Town(small_plan(), terrain)
    geometry = TownGeometry(town, library)
    bounds = (-40.0, 0.0, 40.0, 80.0)
    ground = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    geometry.ground(ground, bounds)
    cells = sum(len(p.indices) // 6 for p in ground.mesh().primitives)
    assert cells >= (80 // 4) * (80 // 4)  # one quad for every four-metre cell, wet or dry
    ways = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    geometry.ways(ways, bounds)
    pos = extent(ways)
    if len(pos):
        centres = pos[:, [0, 2]]
        assert not terrain.water(centres[:, 0], centres[:, 1]).any()


@pytest.mark.parametrize('axis', ['x', 'z'])
def test_massing_closes_the_gable_ends(library, axis: str) -> None:
    spec = HouseSpec(width=6.0, depth=8.0, storeys=(2.7, 2.4), ridge_axis=axis, hip=False)
    closed = frame_for(library, 2)[0]
    build_massing(Frame(closed, (0.0, 0.0, 0.0), 0.0, None, detail=2), spec, Stream(1, 'm'))
    top = 2.7 + 2.4
    # wall material reaches above the eaves, up into the gable triangles
    walls = [p for p in closed.mesh().primitives if p.extras['material'].startswith('plaster_')]
    assert walls and max(float(p.positions[:, 1].max()) for p in walls) > top + 1.0


def test_features_in_the_river_are_moved_to_dry_ground() -> None:
    from openglcontext_towns.plan import Feature, TownPlan, World
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import _footprint_points, on_land
    river = np.array([[-300.0, 0.0], [300.0, 0.0]])
    terrain = RollingTerrain(7, relief=2.0, river=river, river_width=60.0)
    plan = TownPlan(world=World(seed=1, radius=140.0)).with_feature(Feature('church', 'church', (10.0, 0.0), size=(14.0, 34.0)))
    assert terrain.water(*_footprint_points(plan.features[0], 0.0).T).any()
    moved = on_land(plan, terrain)
    assert not terrain.water(*_footprint_points(moved.features[0], 0.0).T).any()
    assert moved.features[0].position != plan.features[0].position


def test_dusk_lights_some_windows_and_day_lights_none(library) -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    dusk = Town(small_plan().with_world(mood='dusk'), RollingTerrain(3, relief=4.0))
    day = Town(small_plan(), RollingTerrain(3, relief=4.0))
    assert all(b.house.lit == 0.0 for b in day.buildings)
    assert all(b.house.lit > 0.0 for b in dusk.buildings)
    mesh, frame = frame_for(library)
    build_house(frame, HouseSpec(lit=1.0), Stream(1, 'h'))
    assert 'glass_lit' in {p.extras['material'] for p in mesh.mesh().primitives}
    assert library['glass_lit'].emissive != (0.0, 0.0, 0.0)


def test_irregularity_scales_lean_and_wobble() -> None:
    from openglcontext_towns.frame import Weathering
    square = Weathering(Stream(1, 'w'), age=0.5, height=8.0, size=(5, 8), irregularity=1.0)
    crooked = Weathering(Stream(1, 'w'), age=0.5, height=8.0, size=(5, 8), irregularity=2.5)
    assert crooked.amplitude == pytest.approx(2.5 * square.amplitude)
    assert abs(crooked.lean[0]) == pytest.approx(2.5 * abs(square.lean[0]))


def test_front_gable_bay_stands_proud_of_the_front_and_rises_through_the_roof(library) -> None:
    base = HouseSpec(width=8.0, depth=8.0, storeys=(2.7, 2.4, 2.2), pitch=56.0, jetty=(0.0, 0.0, 0.0))
    plain, bayed = frame_for(library)[0], frame_for(library)[0]
    build_house(Frame(plain, (0.0, 0.0, 0.0), 0.0, None, detail=0), base, Stream(1, 'h'))
    build_house(Frame(bayed, (0.0, 0.0, 0.0), 0.0, None, detail=0), replace(base, front_gable=0.45, front_gable_at=0.3), Stream(1, 'h'))
    a, b = extent(plain), extent(bayed)
    assert len(b) > len(a) + 500  # a bay with its own walls, windows and roof
    assert b[:, 1].max() >= a[:, 1].max() - 0.5
    front = b[(b[:, 2] > 0.4) & (b[:, 1] > 5.2)]  # wall and roof above the second floor, out at the front
    assert len(front) > 50


def test_turret_rises_above_the_eaves_at_a_front_corner(library) -> None:
    base = HouseSpec(width=8.0, depth=8.0, storeys=(2.7, 2.4, 2.2))
    plain, turreted = frame_for(library)[0], frame_for(library)[0]
    build_house(Frame(plain, (0.0, 0.0, 0.0), 0.0, None, detail=0), base, Stream(1, 'h'))
    build_house(Frame(turreted, (0.0, 0.0, 0.0), 0.0, None, detail=0), replace(base, turret=1), Stream(1, 'h'))
    a, b = extent(plain), extent(turreted)
    assert b[:, 0].max() > a[:, 0].max() + 0.5
    assert 'gold' in {p.extras['material'] for p in turreted.mesh().primitives}
