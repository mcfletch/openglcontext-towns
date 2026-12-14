"""Buildings composed of several volumes, and the kinds and trades that give streets their variety."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from openglcontext_towns.biography import BuildingSpec, footprints
from openglcontext_towns.compose import build_building
from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def frame_for(library, detail: int = 1) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)


def corner_house(**changes) -> HouseSpec:
    base = HouseSpec(width=9.0, depth=9.0, storeys=(2.8, 2.4), jetty=(0.0, 0.0), cross_wing=0.4, cross_wing_side=1, cross_wing_proj=2.0)
    return replace(base, **changes)


def test_a_cross_wing_makes_the_plan_an_l_with_the_wing_at_the_frontage(library) -> None:
    spec = BuildingSpec('x', 'house', corner_house(), (0.0, 0.0), 0.0, 40.0, 0.3)
    shapes = footprints(spec)
    assert len(shapes) == 2
    main, wing = shapes
    # the plan faces +z at yaw 0 with x_axis (1, 0): the main block is set back and the wing stands at the front line
    assert abs(float(main[:, 1].max()) - 0.0) < 1e-6 or abs(float(main[:, 1].max()) - -2.0) < 1e-6
    assert float(wing[:, 1].max()) > float(main[:, 1].max()) + 1.5
    assert float(wing[:, 0].max()) >= float(main[:, 0].max()) - 0.1


def test_the_main_block_stands_back_beside_a_wing_that_reaches_the_front(library) -> None:
    mesh, frame = frame_for(library)
    build_building(frame, corner_house(), Stream(1, 'b'), massing=True)
    pts = np.concatenate([p.positions for p in mesh.mesh().primitives])
    wing_width = 9.0 * 0.4
    reaching = pts[pts[:, 2] > -0.3]
    assert reaching[:, 0].min() > 9.0 - wing_width - 0.6
    set_back = pts[(pts[:, 2] > -2.5) & (pts[:, 2] < -1.5)]
    assert set_back[:, 0].min() < 1.0


def test_a_cross_wing_adds_a_volume_with_a_roof_of_its_own(library) -> None:
    from openglcontext_towns.compose import main_block_spec
    alone_mesh, alone_frame = frame_for(library, 2)
    alone = build_building(alone_frame, main_block_spec(corner_house()), Stream(1, 'b'), massing=True)
    mesh, frame = frame_for(library, 2)
    composed = build_building(frame, corner_house(), Stream(1, 'b'), massing=True)
    assert mesh.triangle_count() > alone_mesh.triangle_count() + 20
    assert composed['ridge'] >= alone['ridge'] - 0.01


def test_towns_have_cross_wing_houses_that_stay_inside_their_plots() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy'), RollingTerrain(104, relief=8.0))
    crossed = [b for b in town.buildings if b.house.cross_wing > 0.0]
    assert len(crossed) >= 10
    for b in crossed:
        assert b.house.cross_wing_proj >= 1.0 and b.house.depth - b.house.cross_wing_proj >= 4.0


def names(mesh: MeshBuilder) -> set[str]:
    return {p.extras['material'] for p in mesh.mesh().primitives}


def stone_house(**changes) -> HouseSpec:
    return corner_house(cross_wing=0.0, cross_wing_proj=0.0, **changes)


def test_an_arcade_stands_on_columns_across_the_front_with_the_upper_floors_over_it(library) -> None:
    mesh, frame = frame_for(library)
    spec = stone_house(width=11.0, depth=10.0, storeys=(3.6, 3.0), jetty=(-2.4, 2.4), arcade=True)
    build_building(frame, spec, Stream(1, 'a'))
    pts = np.concatenate([p.positions for p in mesh.mesh().primitives if p.extras['material'] == 'stone_blocks'])
    near_front = pts[(pts[:, 2] > -0.9) & (pts[:, 2] < 0.2) & (pts[:, 1] < 1.0)]
    clusters = np.unique(np.round(near_front[:, 0] / 0.9))
    assert len(clusters) >= 4
    assert pts[:, 1].max() > 3.0


def test_a_civic_hall_has_steps_before_its_door_and_a_clock_when_it_has_one(library) -> None:
    plain = stone_house(width=12.0, depth=10.0, storeys=(3.6, 3.2), jetty=(0.0, 0.0), civic=True, facade='stone', hip=True, door_x=0.46, clock=False)
    clocked = replace(plain, clock=True)
    a_mesh, a_frame = frame_for(library)
    build_building(a_frame, plain, Stream(1, 'c'))
    b_mesh, b_frame = frame_for(library)
    build_building(b_frame, clocked, Stream(1, 'c'))
    assert 'clock_face' not in names(a_mesh) and 'clock_face' in names(b_mesh)
    steps = np.concatenate([p.positions for p in a_mesh.mesh().primitives if p.extras['material'] == 'stone_blocks'])
    assert float(steps[:, 2].max()) > 0.9


def test_each_trade_leaves_its_mark_on_the_front(library) -> None:
    marks = {'bakery': 'loaf', 'smithy': 'forge_glow', 'butcher': 'meat', 'chandler': 'trim_white', 'potter': 'clay_pot'}
    for trade, material in marks.items():
        mesh, frame = frame_for(library)
        build_building(frame, stone_house(width=6.0, depth=8.0, storeys=(2.9, 2.5), jetty=(0.0, 0.4), shop=True, trade=trade, door_x=0.15), Stream(1, trade))
        assert material in names(mesh), trade
    cloth_mesh, cloth_frame = frame_for(library)
    build_building(cloth_frame, stone_house(width=6.0, depth=8.0, storeys=(2.9, 2.5), jetty=(0.0, 0.4), shop=True, trade='draper', door_x=0.15), Stream(1, 'draper'))
    assert names(cloth_mesh) & {'awning_red', 'awning_blue', 'awning_green', 'curtain'}
    plain_mesh, plain_frame = frame_for(library)
    build_building(plain_frame, stone_house(width=6.0, depth=8.0, storeys=(2.9, 2.5), jetty=(0.0, 0.4), shop=True, door_x=0.15), Stream(1, 'none'))
    assert 'loaf' not in names(plain_mesh) and 'forge_glow' not in names(plain_mesh)


def test_a_porch_adds_posts_and_a_roof_over_the_door(library) -> None:
    base = stone_house(width=6.4, depth=8.0, storeys=(2.9, 2.5), jetty=(0.0, 0.4), door_x=0.4)
    plain_mesh, plain_frame = frame_for(library)
    build_building(plain_frame, base, Stream(1, 'p'))
    mesh, frame = frame_for(library)
    build_building(frame, replace(base, porch=True), Stream(1, 'p'))
    assert mesh.triangle_count() > plain_mesh.triangle_count() + 20


def test_towns_have_arcades_civic_halls_porches_and_several_trades() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy'), RollingTerrain(104, relief=8.0))
    houses = [b.house for b in town.buildings]
    assert sum(h.arcade for h in houses) >= 2
    assert sum(h.civic for h in houses) >= 1
    assert sum(h.porch for h in houses) >= 3
    assert len({h.trade for h in houses if h.trade}) >= 4
    assert any(b.kind == 'merchant' for b in town.buildings)


def test_civic_halls_stand_apart_and_arcades_are_on_the_main_streets_and_round_the_square() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=3.0))
    halls = [np.array(b.origin) for b in town.buildings if b.kind == 'civic']
    for i, a in enumerate(halls):
        for b in halls[i + 1:]:
            assert float(np.linalg.norm(a - b)) >= 45.0
    assert all(b.plot is not None and (b.plot.kind == 'main' or (b.plot.kind == 'street' and b.plot.centrality > 0.5))
               for b in town.buildings if b.house.arcade)


def test_the_town_offers_a_view_of_each_special_kind_of_building_it_has() -> None:
    from openglcontext_towns.bin.town import sample_plan, views_for
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=3.0))
    names = {v.name for v in views_for(town, 105.0)}
    assert {'market', 'street'} <= names
    assert names & {'civic', 'arcade', 'smithy', 'bakery', 'tavern', 'crosswing', 'porch'}


def test_every_style_of_town_has_a_civic_hall_near_its_middle() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    for style in ('english', 'fantasy', 'german', 'breton', 'italian'):
        town = Town(sample_plan(4, 230.0, 1300, style), RollingTerrain(104, relief=5.0))
        halls = [b for b in town.buildings if b.kind == 'civic']
        assert halls, style
        assert min(float(np.hypot(*b.origin)) for b in halls) < 130.0, style
        assert all(b.house.civic and b.house.facade == 'stone' for b in halls)


def test_inns_take_several_shapes() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    inns = [b for b in Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=5.0)).buildings if b.kind == 'inn']
    shapes = {('coaching' if b.house.wing > 0.0 and b.house.wing_side == 0 else 'gallery' if b.house.balcony is not None
               else 'turret' if b.house.turret else 'plain') for b in inns}
    assert len(inns) >= 4 and 'coaching' in shapes and len(shapes) >= 3, shapes


def test_a_coaching_inn_has_a_wing_along_each_side_of_its_yard() -> None:
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=5.0))
    coaching = [b for b in town.buildings if b.kind == 'inn' and b.house.wing > 0.0 and b.house.wing_side == 0]
    assert coaching
    for inn in coaching:
        main, *wings = footprints(inn)
        assert len(wings) == 2                                                    # one at each end of the back of the block
        centres = [float(np.mean(w, axis=0)[0]) for w in wings]
        assert abs(centres[0] - centres[1]) > inn.house.width * 0.4 or abs(float(np.mean(wings[0], axis=0)[1]) - float(np.mean(wings[1], axis=0)[1])) > 1.0
        assert all(inn.house.wing_depth > 2.5 for _ in wings) and inn.house.arch is not None


ARCADE_HOUSE = {'width': 11.0, 'depth': 10.0, 'storeys': (3.6, 3.0), 'jetty': (-2.4, 2.4), 'arcade': True}


def test_an_arcade_is_closed_at_each_end_by_a_pier_that_runs_back_to_the_wall(library) -> None:
    mesh, frame = frame_for(library)
    build_building(frame, stone_house(**ARCADE_HOUSE), Stream(1, 'a'))
    arrays = [p for p in mesh.mesh().primitives if p.extras['material'] == 'stone_blocks']
    positions = np.concatenate([p.positions for p in arrays])
    triangles = np.concatenate([p.positions[p.indices.reshape(-1, 3)] for p in arrays])
    for x, facing in ((0.0, -1.0), (11.0, 1.0)):
        end = triangles[(np.abs(triangles[:, :, 0] - x) < 1e-6).all(axis=1)]
        normals = np.cross(end[:, 1] - end[:, 0], end[:, 2] - end[:, 0])
        wall = end[(normals[:, 0] * facing > 0) & (end[:, :, 2].min(axis=1) > -2.5) & (end[:, :, 2].max(axis=1) < 0.01) & (end[:, :, 1].max(axis=1) > 2.0)]
        assert len(wall) >= 2, x
        assert wall[:, :, 2].min() < -2.3 and wall[:, :, 2].max() > -0.1, x      # the whole depth of the walk
    assert positions[:, 0].min() >= -0.2 and positions[:, 0].max() <= 11.2          # and inside the building's width


def test_the_ground_floor_behind_an_arcade_has_one_opening_in_the_middle_of_each_bay(library) -> None:
    from openglcontext_towns.arcade import arcade_bays
    mesh, frame = frame_for(library)
    frame.openings = []
    build_building(frame, stone_house(**ARCADE_HOUSE), Stream(1, 'a'))
    front = next(o for wall, storey, o in frame.openings if wall == 'F' and storey == 0)
    centres = arcade_bays(11.0)
    assert len(front) == len(centres)
    assert sorted(round((o.s0 + o.s1) / 2, 3) for o in front) == [round(c, 3) for c in centres]
    assert sum(o.kind == 'door' for o in front) == 1


def _built_rise(library, **changes) -> float:
    mesh, frame = frame_for(library, 2)
    spec = stone_house(**{'width': 8.0, 'depth': 6.0, 'storeys': (2.8, 2.5), 'jetty': (0.0, 0.0), 'ridge_axis': 'x', 'hip': False, 'chimney': 'none', 'dormers': 0, **changes})
    build_building(frame, spec, Stream(1, 'r'), massing=True)
    return float(max(p.positions[:, 1].max() for p in mesh.mesh().primitives)) - sum(spec.storeys)


import pytest  # noqa: E402 - beside the tests that use it


@pytest.mark.parametrize('kind', ['gable', 'half_hip', 'gambrel'])
@pytest.mark.parametrize('pitch', [30.0, 45.0, 60.0])
def test_roof_rise_is_the_height_the_roof_is_built_to(library, kind: str, pitch: float) -> None:
    from openglcontext_towns.roofs import roof_rise
    built = _built_rise(library, roof_kind=kind, pitch=pitch)
    assert built == pytest.approx(roof_rise(kind, 6.0, 0.5, pitch), abs=0.15)


@pytest.mark.parametrize('kind', ['gable', 'half_hip', 'gambrel'])
@pytest.mark.parametrize('depth', [4.0, 6.0, 9.0, 12.0])
def test_a_capped_roof_is_not_built_higher_than_the_limit(library, kind: str, depth: float) -> None:
    from openglcontext_towns.biography import MAX_ROOF_RISE, _capped_pitch
    spec = stone_house(width=9.0, depth=depth, roof_kind=kind, pitch=62.0, ridge_axis='x', hip=False)
    capped = _capped_pitch(spec)
    assert _built_rise(library, roof_kind=kind, pitch=capped, depth=depth, width=9.0) <= MAX_ROOF_RISE + 0.15


@pytest.mark.parametrize('kind', ['gable', 'half_hip', 'gambrel'])
@pytest.mark.parametrize('massing', [False, True])
def test_a_roof_has_a_wall_facing_outward_in_each_gable_end(library, kind: str, massing: bool) -> None:
    from openglcontext_towns.roofs import roof_rise
    mesh, frame = frame_for(library, 2 if massing else 0)
    spec = stone_house(**{'width': 8.0, 'depth': 6.0, 'storeys': (2.8, 2.5), 'jetty': (0.0, 0.0), 'ridge_axis': 'x', 'hip': False,
                          'chimney': 'none', 'dormers': 0, 'roof_kind': kind, 'pitch': 42.0})
    build_building(frame, spec, Stream(1, 'g'), massing=massing)
    eave = sum(spec.storeys)
    expected = 6.0 * roof_rise(kind, 6.0, spec.eave_overhang, spec.pitch) / 2 * (0.6 if kind == 'gambrel' else 1.0)
    walls = [c for name, c in mesh.chunks.items() if not name.startswith(('roof', 'thatch'))]
    triangles = np.concatenate([w.arrays()['positions'][w.arrays()['indices'].reshape(-1, 3)] for w in walls]).astype('f8')
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1) / 2
    for end, outward in ((0.0, -1.0), (8.0, 1.0)):
        near = (np.abs(triangles[:, :, 0] - end) < 0.5).all(axis=1) & (triangles[:, :, 1].min(axis=1) >= eave - 0.1)
        facing = normals[:, 0] * outward > 0.9 * np.linalg.norm(normals, axis=1)
        assert float(areas[near & facing].sum()) >= 0.6 * expected, (end, float(areas[near & facing].sum()), expected)


@pytest.mark.parametrize('width', [6.0, 8.5, 11.0, 14.0])
@pytest.mark.parametrize('storey', [2.8, 3.5, 3.8])
def test_a_window_behind_an_arcade_has_its_shutters_inside_the_arch_it_stands_behind(library, width: float, storey: float) -> None:
    from openglcontext_towns.arcade import arcade_bays, bay_arch
    mesh, frame = frame_for(library)
    frame.openings = []
    spec = stone_house(**{**ARCADE_HOUSE, 'width': width, 'storeys': (storey, 2.6), 'shutters': 'shutter_blue'})
    build_building(frame, spec, Stream(1, 'a'))
    front = next(o for wall, floor, o in frame.openings if wall == 'F' and floor == 0)
    radius, spring = bay_arch(width, storey)
    windows = [o for o in front if o.kind != 'door']
    assert windows
    for o in windows:
        middle = (o.s0 + o.s1) / 2
        leaf = (o.s1 - o.s0) / 2 * 0.98                                   # an open shutter is this wide, each side of the window
        assert middle - o.s0 + 0.03 + leaf <= radius - 0.1 + 1e-9 and o.s1 - middle + 0.03 + leaf <= radius - 0.1 + 1e-9
        assert o.t1 <= spring and o.t1 - o.t0 >= 0.7
    assert len(arcade_bays(width)) >= len(windows)


def test_a_window_box_is_not_hung_over_the_board_of_a_trade(library, monkeypatch) -> None:
    from openglcontext_towns import house as house_module
    from openglcontext_towns.trades import shop_centre
    drawn = []
    real = house_module.window

    def spy(frame, wall, o, *args, **kwargs):
        drawn.append((o, kwargs.get('flower_box'), round(float(wall.at(0.0, 0.0, 0.0)[1]), 2)))
        return real(frame, wall, o, *args, **kwargs)
    monkeypatch.setattr(house_module, 'window', spy)
    spec = stone_house(width=9.0, depth=7.0, storeys=(3.0, 2.6, 2.4), jetty=(0.0, 0.0, 0.0), trade='bakery', shop=True, balcony=None, window_boxes=1.0, flowers=True, shutters='shutter_blue')
    mesh, frame = frame_for(library)
    frame.openings = []
    build_building(frame, spec, Stream(1, 'b'))
    upper = [o for wall, floor, openings in frame.openings if wall == 'F' and floor == 1 for o in openings]
    door = next(o for wall, floor, openings in frame.openings if wall == 'F' and floor == 0 for o in openings if o.kind == 'door')
    centre = shop_centre(9.0, door.s0)
    board = (centre - min(1.6, 9.0 - 0.8) / 2 - 0.05, centre + min(1.6, 9.0 - 0.8) / 2 + 0.05)
    under = [o for o in upper if o.kind == 'window' and o.s0 < board[1] and o.s1 > board[0]]
    assert under, 'the board is not under a window of this house'
    first_upper = {(o.s0, o.s1): box for o, box, base in drawn if base == 3.0}      # the first upper storey stands on the ground floor's 3.0 m
    assert any(first_upper.values()) and not any(first_upper[(o.s0, o.s1)] for o in under)


def _front_door_of_the_main_block(library, spec: HouseSpec) -> tuple[float, float, float]:
    """The front door's two sides and the wing's left edge of ``spec``, from the openings its main block is built with."""
    from openglcontext_towns.compose import wing_layout
    from openglcontext_towns.house import build_house
    main, wing, x0 = wing_layout(spec)
    _, frame = frame_for(library)
    frame.openings = []
    build_house(frame, main, Stream(1, 'main'))
    door = next(o for wall, storey, found in frame.openings if wall == 'F' and storey == 0 for o in found if o.kind == 'door')
    return door.s0, door.s1, x0


def test_the_front_door_of_a_house_with_a_cross_wing_is_not_behind_the_wing(library) -> None:
    from openglcontext_towns.compose import wing_layout
    for side in (-1, 1):
        for door_x in (0.08, 0.2, 0.35, 0.5, 0.7):
            spec = corner_house(cross_wing_side=side, door_x=door_x)
            lo, hi, x0 = _front_door_of_the_main_block(library, spec)
            wing = wing_layout(spec)[1]
            assert hi <= x0 - 0.3 + 1e-6 or lo >= x0 + wing.width + 0.3 - 1e-6, (side, door_x, lo, hi, x0)


def test_a_door_clear_of_the_wing_stays_where_it_was(library) -> None:
    spec = corner_house(cross_wing_side=-1, door_x=0.7)
    unmoved = replace(spec, cross_wing=0.0, cross_wing_proj=0.0)
    _, frame = frame_for(library)
    frame.openings = []
    from openglcontext_towns.house import build_house
    build_house(frame, unmoved, Stream(1, 'main'))
    door = next(o for wall, storey, found in frame.openings if wall == 'F' and storey == 0 for o in found if o.kind == 'door')
    lo, hi, _ = _front_door_of_the_main_block(library, spec)
    assert (lo, hi) == (door.s0, door.s1)


def test_the_front_door_of_an_arcaded_house_with_a_cross_wing_is_not_behind_the_wing(library) -> None:
    from openglcontext_towns.compose import wing_layout
    for side in (-1, 1):
        for door_x in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
            spec = corner_house(cross_wing_side=side, door_x=door_x, width=9.14, cross_wing=0.4546, cross_wing_proj=1.94, arcade=True,
                                storeys=(3.4, 2.5, 2.5), jetty=(0.0, 0.0, 0.0))
            lo, hi, x0 = _front_door_of_the_main_block(library, spec)
            wing = wing_layout(spec)[1]
            assert hi <= x0 - 0.3 + 1e-6 or lo >= x0 + wing.width + 0.3 - 1e-6, (side, door_x, lo, hi, x0)
