"""The gate lane: the hero town's crowded quarter from the gate, past the well yard, up toward the tavern."""
import numpy as np
import pytest

from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.layout import build_layout


@pytest.fixture(scope='module')
def plan():
    return gl.plan_gatelane(7)


def _row(plan, side):
    return [h for h in plan.houses if h.row == 0 and h.side == side]


def test_the_lane_is_narrow_from_the_gate_court_to_the_yard():
    for z in np.arange(117.0, 147.0, 0.5):
        assert 2.5 <= gl.open_width(z) <= 4.8, z


def test_the_well_yard_opens_wider_than_the_lane():
    assert gl.open_width(gl.WELL[1]) >= 11.0


@pytest.mark.parametrize('side', ['west', 'east'])
def test_the_frontage_has_no_gap(plan, side):
    row = _row(plan, side)
    for first, second in zip(row, row[1:]):
        gap = np.linalg.norm(second.start - first.end)
        assert gap <= 0.45, (first.id, second.id, gap)
    line = gl.LINES[side]
    assert np.linalg.norm(row[0].start - line[0]) <= 0.45
    assert np.linalg.norm(row[-1].end - line[-1]) <= 0.45


def test_every_house_stands_two_to_four_storeys(plan):
    assert {len(h.storeys) for h in plan.houses} <= {2, 3, 4}
    assert sum(len(h.storeys) >= 3 for h in _row(plan, 'west') + _row(plan, 'east')) >= len(_row(plan, 'west'))


def test_upper_floors_jetty_over_the_lane_and_leave_a_slot_of_sky(plan):
    lane = [h for h in plan.houses if h.row == 0 and 117.0 < h.centre[1] < 147.0]
    assert lane and all(sum(h.jetty) >= 0.3 for h in lane)
    for z in np.arange(118.0, 146.0, 0.5):
        slot = gl.open_width(z) - gl.overhang(plan, 'west', z) - gl.overhang(plan, 'east', z)
        assert 0.9 <= slot <= 3.2, (z, slot)


def test_no_two_houses_stand_in_each_other(plan):
    prints = [gl.footprint(h, shrink=0.2) for h in plan.houses]
    for i, a in enumerate(prints):
        for j in range(i + 1, len(prints)):
            if plan.houses[i].row == plan.houses[j].row == 0 and plan.houses[i].side == plan.houses[j].side:
                continue  # neighbours of one frontage share a party wall
            assert not gl.rects_overlap(a, prints[j]), (plan.houses[i].id, plan.houses[j].id)


def test_houses_stand_inside_the_wall_and_out_of_the_open_ground(plan):
    wall, open_ground = gl.village_polygon(), gl.open_polygon()
    for house in plan.houses:
        corners = gl.footprint(house, shrink=0.5)
        assert all(gl.inside(wall, p) for p in corners), house.id
        if house.row > 0:
            assert not any(gl.inside(open_ground, p) for p in corners), house.id


def test_houses_crowd_behind_the_frontage(plan):
    assert sum(h.row > 0 for h in plan.houses) >= 0.8 * sum(h.row == 0 for h in plan.houses)


def test_no_ground_inside_the_wall_is_unpaved():
    wall = gl.village_polygon()
    low, high = wall.min(axis=0), wall.max(axis=0)
    for x in np.arange(low[0], high[0], 0.7):
        for z in np.arange(low[1], high[1], 0.7):
            if gl.inside(wall, (x, z)):
                assert gl.ground_material(x, z) in gl.PAVED, (x, z, gl.ground_material(x, z))


def test_clutter_leaves_the_walk_clear_and_stands_at_every_front(plan):
    for item in plan.clutter:
        if item.y > 2.0:
            continue
        centre = gl.centre_x(item.z)
        if centre is not None and 101.0 < item.z < 115.0:
            continue  # the yard is wide
        if centre is not None:
            assert abs(item.x - centre) - item.reach >= 0.7, (item.kind, item.x, item.z)
    for house in plan.houses:
        if house.row:
            continue
        near = [i for i in plan.clutter if i.house == house.id]
        assert len(near) >= int(house.width // 1.8), (house.id, house.width, len(near))


def test_the_tower_is_seen_from_the_lane_over_every_roof(plan):
    eye = (gl.centre_x(136.0), 1.65, 136.0)
    assert gl.blocking_houses(plan, eye, gl.TOWER_SEEN) == []


def test_the_same_seed_gives_the_same_lane(plan):
    again = gl.plan_gatelane(7)
    assert [(h.id, round(h.width, 4), h.storeys) for h in again.houses] == [(h.id, round(h.width, 4), h.storeys) for h in plan.houses]


def test_the_way_up_to_the_stronghold_is_lined_with_houses_along_the_causeway(plan):
    road = np.array(build_layout(7).site.hill.causeway.points)  # top to foot, z rising
    for z in np.arange(48.0, 98.0, 2.0):
        assert abs(gl.centre_x(z) - np.interp(z, road[:, 1], road[:, 0])) <= 1.0, z
        assert 5.6 <= gl.open_width(z) <= 9.0, z
    for side in ('west', 'east'):
        assert _row(plan, side)[-1].end[1] <= 48.0


def test_the_wall_closes_round_the_town_and_the_hill():
    assert np.array_equal(gl.WALL_LINE[0], gl.WALL_LINE[-1])
    platform = build_layout(7).site.hill.platform
    rim, _normals = platform.contour(4.0)
    assert all(gl.inside(gl.village_polygon(), p) for p in rim)


@pytest.mark.parametrize('sector', gl.SECTORS)
def test_houses_crowd_round_every_side_of_the_hill(plan, sector):
    hillward, outer = [], []
    for house in plan.houses:
        if house.side == sector and house.row == 0:
            (hillward if np.dot(house.out, house.centre - (0.0, -11.0)) > 0 else outer).append(house)
    assert len(hillward) >= 8 and len(outer) >= 8
    assert sum(1 for house in plan.houses if house.side == sector and house.row) >= 10


def test_the_houses_against_the_rock_are_not_buried_in_it(plan):
    hill = build_layout(7).site.hill
    for house in plan.houses:
        if house.side in gl.SECTORS:
            door = hill.height(*house.front_point(house.width / 2.0, gl.DOOR_OUT))
            corners = gl.footprint(house)
            assert float(np.max(hill.height(corners[:, 0], corners[:, 1]))) - float(door) <= 2.5, house.id


def test_the_ring_lane_is_clear_of_houses(plan):
    steps = np.concatenate([a + (b - a) * np.linspace(0.0, 1.0, 40)[:, None] for a, b in zip(gl.RING_WAY, gl.RING_WAY[1:])])
    for house in plan.houses:
        corners = gl.footprint(house, shrink=0.4)
        assert not any(gl.inside(corners, p) for p in steps), house.id


def test_the_tower_stands_over_the_roofs_as_seen_from_the_well_yard(plan):
    x, z = gl.YARD_VIEW
    assert gl.inside(gl.open_polygon(), (x, z))
    assert gl.blocking_houses(plan, (x, 1.65, z), gl.TOWER_SEEN) == []


def test_the_walking_route_goes_from_the_gate_by_the_well_to_the_stronghold_clear_of_everything(plan):
    route = np.array(gl.walk_route())
    assert route[0][1] > 150.0 and route[-1][1] < 49.0
    assert np.linalg.norm(route - gl.WELL, axis=1).min() < 6.0
    steps = np.concatenate([a + (b - a) * np.linspace(0.0, 1.0, 40)[:, None] for a, b in zip(route, route[1:])])
    assert all(gl.inside(gl.open_polygon(), p) for p in steps)
    assert np.linalg.norm(steps - gl.WELL, axis=1).min() > 2.4
    for item in plan.clutter:
        if item.y < 1.8:
            assert np.linalg.norm(steps - (item.x, item.z), axis=1).min() > item.reach + 0.3, item
