"""The edit log of a town: a story changes the environment, deterministically, and each change says which part of the world it touches."""
from __future__ import annotations

import json

import pytest

from openglcontext_towns.story import Edit, EditError, TownState, describe_building, find_buildings
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.town import Town

from .test_town import small_plan


@pytest.fixture(scope='module')
def town() -> Town:
    return Town(small_plan(), RollingTerrain(3, relief=4.0))


def test_a_state_is_a_plan_and_a_log_and_editing_it_returns_a_new_state() -> None:
    state = TownState(small_plan())
    edited = state.apply(Edit('rename', 'c', {'name': 'St Aldric'}))
    assert state.log == () and len(edited.log) == 1
    assert edited.plan.feature('c').name == 'St Aldric' and state.plan.feature('c').name != 'St Aldric'


def test_the_edits_place_remove_rename_set_the_world_add_a_zone_and_repaint_a_building() -> None:
    state = TownState(small_plan())
    state = state.apply(Edit('place', 'gibbet', {'kind': 'gibbet', 'position': [12.0, -8.0], 'size': [3.0, 3.0], 'angle': 0.5}))
    assert state.plan.feature('gibbet').position == (12.0, -8.0)
    state = state.apply(Edit('remove', 'gibbet', {}))
    assert state.plan.feature('gibbet') is None
    state = state.apply(Edit('set_world', 'world', {'mood': 'night', 'darkness': 0.8}))
    assert state.plan.world.mood == 'night' and state.plan.world.darkness == 0.8
    state = state.apply(Edit('add_zone', 'plague', {'kind': 'slum', 'polygon': [[0, 0], [30, 0], [30, 30], [0, 30]], 'strength': 0.9}))
    assert any(z.id == 'plague' and z.kind == 'slum' for z in state.plan.zones)
    state = state.apply(Edit('repaint', 'pabc', {'plaster': 'plaster_pink'}))
    assert state.plan.override_for('pabc')['plaster'] == 'plaster_pink'


def test_the_same_log_on_the_same_plan_gives_the_same_plan_and_a_log_round_trips_through_json() -> None:
    log = (Edit('rename', 'c', {'name': 'A'}), Edit('set_world', 'world', {'mood': 'dusk'}), Edit('rename', 'c', {'name': 'B'}))
    one = TownState(small_plan()).apply_all(log)
    two = TownState(small_plan()).apply_all(log)
    assert one.plan == two.plan and one.plan.feature('c').name == 'B'
    again = TownState.from_json(small_plan(), json.dumps(one.log_json()))
    assert again.plan == one.plan and again.log == one.log


def test_a_bad_edit_says_what_was_wrong_in_words_a_caller_can_act_on() -> None:
    state = TownState(small_plan())
    with pytest.raises(EditError, match="no edit 'explode'; the edits are"):
        state.apply(Edit('explode', 'c', {}))
    with pytest.raises(EditError, match="no feature 'ghost'"):
        state.apply(Edit('rename', 'ghost', {'name': 'x'}))
    with pytest.raises(EditError, match='position'):
        state.apply(Edit('place', 'x', {'kind': 'gibbet'}))
    with pytest.raises(EditError, match="the world has no setting 'weather'"):
        state.apply(Edit('set_world', 'world', {'weather': 'rain'}))


def test_each_edit_names_the_bounds_it_changes_so_only_those_tiles_are_built_again() -> None:
    state = TownState(small_plan())
    x0, z0, x1, z1 = state.touched(Edit('place', 'g', {'kind': 'gibbet', 'position': [10.0, 20.0], 'size': [4.0, 6.0]}))
    assert x0 <= 8.0 and x1 >= 12.0 and z0 <= 17.0 and z1 >= 23.0           # it holds the feature
    assert x1 - x0 < 20.0 and z1 - z0 < 20.0                                 # and is local to it
    assert state.touched(Edit('rename', 'c', {'name': 'x'})) is not None
    assert state.touched(Edit('set_world', 'world', {'mood': 'night'})) is None              # the whole world
    x0, z0, x1, z1 = state.touched(Edit('add_zone', 'z', {'kind': 'slum', 'polygon': [[0, 0], [30, 0], [30, 20], [0, 20]]}))
    assert (x0, z0, x1, z1) == (0.0, 0.0, 30.0, 20.0)


def test_the_cells_a_change_touches_are_the_cells_that_overlap_its_bounds() -> None:
    state = TownState(small_plan())
    cells = state.cells(Edit('add_zone', 'z', {'kind': 'slum', 'polygon': [[0, 0], [30, 0], [30, 20], [0, 20]]}), cell=24.0)
    assert cells == {(0, 0), (1, 0)}
    assert state.cells(Edit('set_world', 'world', {'mood': 'night'}), cell=24.0) is None


def test_the_queries_find_buildings_by_kind_and_nearness_and_describe_one(town: Town) -> None:
    houses = find_buildings(town, kind='house')
    assert houses and all(b['kind'] == 'house' for b in houses)
    near = find_buildings(town, near=(0.0, 0.0), radius=40.0)
    assert near == sorted(near, key=lambda b: b['distance']) and all(b['distance'] <= 40.0 for b in near)
    spec = town.buildings[0]
    said = describe_building(town, spec.id)
    assert said['id'] == spec.id and said['storeys'] == len(spec.house.storeys) and 'doors' in said and said['width'] > 2.0
    with pytest.raises(EditError, match='no building'):
        describe_building(town, 'nope')


def test_there_is_a_tool_definition_for_each_edit_and_each_query_with_a_json_schema() -> None:
    from openglcontext_towns.story import EDITS, tool_definitions
    tools = {t['name']: t for t in tool_definitions()}
    assert set(EDITS) | {'find_buildings', 'describe_building', 'path'} <= set(tools)
    for tool in tools.values():
        assert tool['description'] and tool['input_schema']['type'] == 'object' and 'properties' in tool['input_schema']
    assert 'position' in tools['place']['input_schema']['required'] or 'position' in tools['place']['input_schema']['properties']['params']['required']
    json.dumps(list(tools.values()))                                         # the definitions are plain JSON


def test_a_tool_call_applies_an_edit_and_answers_a_query(town: Town) -> None:
    from openglcontext_towns.story import call_tool
    state = TownState(small_plan())
    state, said = call_tool(state, town, 'rename', {'target': 'c', 'params': {'name': 'St Aldric'}})
    assert state.plan.feature('c').name == 'St Aldric' and 'St Aldric' in said
    state, found = call_tool(state, town, 'find_buildings', {'kind': 'house'})
    assert isinstance(found, list) and found
    state, error = call_tool(state, town, 'rename', {'target': 'ghost', 'params': {'name': 'x'}})
    assert isinstance(error, str) and 'no feature' in error and len(state.log) == 1             # a bad call changes nothing


def test_a_path_follows_the_roads_between_two_places(town: Town) -> None:
    import math

    from openglcontext_towns.story import find_path
    a, b = town.buildings[0].origin, town.buildings[len(town.buildings) // 2].origin
    way = find_path(town, a, b)
    assert way['length'] >= math.hypot(a[0] - b[0], a[1] - b[1]) - 1.0
    assert way['points'][0] == pytest.approx(list(a), abs=25.0) and len(way['points']) >= 2
    assert all(len(p) == 2 for p in way['points'])
    assert find_path(town, a, a)['length'] < 25.0


def test_a_barricade_across_the_way_makes_a_path_go_round_or_fail(town: Town) -> None:
    import math

    from openglcontext_towns.plan import Feature
    from openglcontext_towns.story import find_path
    a, b = town.buildings[0].origin, town.buildings[len(town.buildings) // 2].origin
    way = find_path(town, a, b)
    points = way['points']
    assert len(points) >= 4
    k = len(points) // 2
    mid = ((points[k][0] + points[k + 1][0]) / 2, (points[k][1] + points[k + 1][1]) / 2)
    dx, dz = points[k + 1][0] - points[k][0], points[k + 1][1] - points[k][1]
    angle = math.atan2(-dx, -dz)                                           # local x, the barricade's width, runs across the road
    blocked = Town(town.plan.with_feature(Feature('wall-of-carts', 'barricade', mid, (30.0, 1.5), angle)), town.terrain)
    try:
        round_it = find_path(blocked, a, b)
    except EditError as error:
        assert 'barricade' in str(error)
        return
    assert round_it['length'] > way['length'] + 1.0


def test_opening_and_closing_a_door_set_how_far_a_building_door_is_open() -> None:
    state = TownState(small_plan(), locate=lambda _id: (0.0, 0.0, 10.0, 10.0))
    opened = state.apply(Edit('open', 'pabc', {}))
    assert opened.plan.override_for('pabc')['door_ajar'] == 1.0
    assert state.apply(Edit('open', 'pabc', {'amount': 0.4})).plan.override_for('pabc')['door_ajar'] == 0.4
    assert opened.apply(Edit('close', 'pabc', {})).plan.override_for('pabc')['door_ajar'] == 0.0
    assert opened.cells(Edit('open', 'pabc', {}), 48.0) == {(0, 0)}
    with pytest.raises(EditError, match='from 0'):
        state.apply(Edit('open', 'pabc', {'amount': 2.0}))
