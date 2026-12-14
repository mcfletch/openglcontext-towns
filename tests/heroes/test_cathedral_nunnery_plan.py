"""The nunnery as arithmetic: the rooms fit the range, the openings sit in their walls, the stair is climbable and every room can be walked to."""
import math

import pytest

from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, KINDS, LIGHT_BUDGET, UPPER, NunneryPlan
from openglcontext_towns.heroes.cathedral.nunnery_walk import floor, passable


@pytest.fixture(scope='module')
def plan():
    return NunneryPlan()


class TestTheFootprint:
    def test_the_range_is_the_sites_range(self, plan):
        assert plan.width == pytest.approx(plan.site.range.width) and plan.length == pytest.approx(plan.site.range.depth)

    def test_a_point_of_the_range_frame_is_a_point_of_the_close(self, plan):
        cx, cz = plan.site.range.centre
        assert plan.to_site(0.0, 0.0) == pytest.approx((cx, cz))
        x, z = plan.to_site(plan.x_out, plan.z_out)
        assert (x, z) == pytest.approx((plan.site.range.x1, plan.site.range.z0))

    def test_the_door_is_where_the_path_from_the_gate_ends(self, plan):
        door = plan.opening('north-door')
        assert plan.to_site(door.centre, plan.z_out)[0] == pytest.approx(plan.site.door_x)

    def test_there_are_two_storeys_under_a_roof_that_rises_to_the_ridge(self, plan):
        assert plan.floor_up == pytest.approx(plan.ground_clear + plan.floor_depth)
        assert plan.plate == pytest.approx(plan.floor_up + plan.upper_clear)
        assert plan.ridge == pytest.approx(plan.plate + plan.width / 2.0 * math.tan(math.radians(plan.pitch)))
        assert 3.2 <= plan.ground_clear <= 3.4 and 3.4 <= plan.upper_clear <= 3.8 and plan.ridge < plan.site.church.eaves + 0.5


class TestTheRooms:
    def test_the_ground_floor_runs_hall_study_library_refectory_kitchen_larder_from_the_north_door(self, plan):
        rooms = list(plan.level_rooms(GROUND))
        names = [r.name for r in sorted(rooms, key=lambda r: -r.z1)]
        assert names == ['hall', 'study-hall', 'library', 'refectory', 'kitchen', 'larder']

    def test_the_rooms_fill_the_inside_of_the_walls_and_do_not_overlap(self, plan):
        for level in (GROUND, UPPER):
            rooms = sorted(plan.level_rooms(level), key=lambda r: (r.x0, -r.z1))
            for room in rooms:
                assert -plan.x_in - 1e-9 <= room.x0 < room.x1 <= plan.x_in + 1e-9
                assert -plan.z_in - 1e-9 <= room.z0 < room.z1 <= plan.z_in + 1e-9
            for i, a in enumerate(rooms):
                for b in rooms[i + 1:]:
                    gap = max(b.x0 - a.x1, a.x0 - b.x1, b.z0 - a.z1, a.z0 - b.z1)
                    assert gap >= -1e-9, (a.name, b.name)

    def test_the_ground_floor_rooms_take_the_whole_length_between_their_partitions(self, plan):
        rooms = sorted(plan.level_rooms(GROUND), key=lambda r: -r.z1)
        assert rooms[0].z1 == pytest.approx(plan.z_in) and rooms[-1].z0 == pytest.approx(-plan.z_in)
        for a, b in zip(rooms, rooms[1:]):
            assert a.z0 - b.z1 == pytest.approx(plan.partition)

    def test_the_library_is_larger_than_the_study_hall_and_the_kitchen_is_small(self, plan):
        rooms = plan.rooms()
        area = {n: r.width * r.depth for n, r in rooms.items()}
        assert area['library'] > 1.3 * area['study-hall'] and area['kitchen'] < 0.55 * area['library'] and area['kitchen'] < area['refectory']

    def test_the_dormitory_has_eight_cells_each_big_enough_for_a_cot_and_a_stool(self, plan):
        cells = [r for n, r in plan.rooms().items() if n.startswith('cell-')]
        assert len(cells) == 8
        for cell in cells:
            assert cell.width >= 2.8 and cell.depth >= 2.6 and cell.width * cell.depth >= 7.0

    def test_the_upper_floor_has_the_abbess_the_washroom_the_oratory_and_a_landing_at_the_stair(self, plan):
        names = set(plan.rooms())
        assert {'abbess', 'washroom', 'oratory', 'landing', 'corridor', 'sick-room', 'linen-store'} <= names

    def test_the_cells_stand_off_a_corridor_wide_enough_for_two_to_pass(self, plan):
        corridor = plan.rooms()['corridor']
        assert corridor.width >= 2 * plan.walker + 0.3

    def test_every_room_is_at_least_a_walkers_width_in_both_directions_with_room_to_turn(self, plan):
        for room in plan.rooms().values():
            assert min(room.width, room.depth) >= 1.5, room.name

    def test_each_floor_stands_at_its_height_with_its_clear_height(self, plan):
        for room in plan.rooms().values():
            assert room.floor == pytest.approx(plan.floor_height(room.level)) and room.height == pytest.approx(plan.clear(room.level))


class TestTheWalls:
    def test_the_outer_walls_are_thick_and_the_partitions_thinner(self, plan):
        for wall in plan.walls(GROUND):
            if wall.level == -1:
                assert wall.thickness == pytest.approx(plan.wall)
            else:
                assert wall.thickness == pytest.approx(plan.partition)
        assert all(w.thickness == pytest.approx(plan.light_wall) for w in plan.walls(UPPER) if w.level == UPPER)

    def test_the_ground_partitions_stand_between_the_rooms_they_name(self, plan):
        rooms = sorted(plan.level_rooms(GROUND), key=lambda r: -r.z1)
        for wall, a, b in zip((w for w in plan.walls(GROUND) if w.level == GROUND), rooms, rooms[1:]):
            x0, x1, z0, z1 = wall.rect()
            assert z1 == pytest.approx(a.z0) and z0 == pytest.approx(b.z1)

    def test_no_wall_cuts_a_room(self, plan):
        for level in (GROUND, UPPER):
            for wall in plan.walls(level):
                if wall.level == -1:
                    continue
                x0, x1, z0, z1 = wall.rect()
                for room in plan.level_rooms(level):
                    inside = x0 < room.x1 - 1e-6 and room.x0 + 1e-6 < x1 and z0 < room.z1 - 1e-6 and room.z0 + 1e-6 < z1
                    assert not inside, (wall.name, room.name)

    def test_every_wall_name_is_unique(self, plan):
        names = [w.name for level in (GROUND, UPPER) for w in plan.walls(level) if w.level != -1] + ['north', 'south', 'west', 'east']
        assert len(names) == len(set(names))


class TestTheOpenings:
    def test_every_opening_is_of_a_known_kind_in_a_wall_of_its_level(self, plan):
        for o in plan.openings():
            assert o.kind in KINDS
            wall = plan.wall_named(o.wall)
            assert wall.level in (-1, o.level), o.name

    def test_every_opening_is_inside_its_wall_with_a_margin_to_the_corner(self, plan):
        for o in plan.openings():
            wall = plan.wall_named(o.wall)
            margin = 0.2 if wall.level == -1 else 0.05
            assert wall.a + margin <= o.lo and o.hi <= wall.b - margin, o.name

    def test_every_opening_is_inside_its_floor_between_the_floor_and_the_beams(self, plan):
        for o in plan.openings():
            low = plan.floor_height(o.level)
            assert low - 1e-9 <= o.sill and o.head <= low + plan.clear(o.level) - 0.1, o.name
            assert o.height > 0.2

    def test_no_two_openings_in_a_wall_on_one_floor_overlap_or_touch(self, plan):
        for wall in {o.wall for o in plan.openings()}:
            for level in (GROUND, UPPER):
                row = sorted(plan.openings_in(wall, level), key=lambda o: o.lo)
                for a, b in zip(row, row[1:]):
                    assert b.lo - a.hi >= 0.25, (a.name, b.name)

    def test_the_openings_of_an_outer_wall_keep_clear_of_the_partitions_that_end_at_it(self, plan):
        for o in plan.openings():
            if o.wall not in ('west', 'east'):
                continue
            for other in plan.walls(o.level):
                if other.level == -1 or other.axis != 'x':
                    continue
                x0, x1, z0, z1 = other.rect()
                if (o.wall == 'east' and x1 >= plan.x_in - 1e-6) or (o.wall == 'west' and x0 <= -plan.x_in + 1e-6):
                    assert o.hi <= z0 - 0.1 or o.lo >= z1 + 0.1, (o.name, other.name)

    def test_the_doors_a_walker_uses_are_wide_enough_and_high_enough(self, plan):
        for o in plan.openings():
            if o.kind == 'door':
                assert passable(plan, o.width) and o.height >= plan.head + 0.1, o.name

    def test_the_main_door_is_on_the_north_face_in_the_middle_and_wider_than_the_rest(self, plan):
        door = plan.opening('north-door')
        assert door.wall == 'north' and door.centre == 0.0
        assert door.width == max(o.width for o in plan.openings() if o.kind == 'door')

    def test_the_windows_are_small_and_set_above_the_sill_of_a_walker_reach(self, plan):
        for o in plan.openings():
            if o.kind in ('window', 'slit'):
                assert o.width <= 1.0 and o.height <= 1.7 and o.sill - plan.floor_height(o.level) >= 0.9, o.name

    def test_every_room_has_a_door_and_the_cells_have_a_window_apiece(self, plan):
        for room in plan.rooms().values():
            if room.name in ('corridor', 'landing'):
                continue
            doors = [o for o in plan.openings(room.level) if o.kind == 'door' and _touches(plan, o, room)]
            assert doors, room.name
        for k in range(1, 5):
            assert plan.opening('cell-w%d-window' % k) and plan.opening('cell-e%d-window' % k)

    def test_each_hearth_is_under_a_stack_that_rises_clear_of_the_eaves(self, plan):
        for h in plan.hearths():
            o = plan.opening('hearth-%s' % h.room)
            assert o.wall == 'east' and o.width == pytest.approx(h.width)
            assert h.top > plan.plate + 1.0 and h.stack_wide >= h.width + 0.4

    def test_the_serving_hatch_is_in_the_wall_between_the_refectory_and_the_kitchen(self, plan):
        hatch = plan.opening('serving-hatch')
        rooms = plan.rooms()
        wall = plan.wall_named(hatch.wall)
        x0, x1, z0, z1 = wall.rect()
        assert z1 == pytest.approx(rooms['refectory'].z0) and z0 == pytest.approx(rooms['kitchen'].z1)
        assert hatch.kind == 'hatch' and 0.9 <= hatch.sill <= 1.1


def _touches(plan, o, room, slack=0.2):
    wall = plan.wall_named(o.wall)
    x0, x1, z0, z1 = wall.rect()
    if wall.axis == 'x':
        a, b = o.lo, o.hi
        return room.x0 - 1e-6 <= a and b <= room.x1 + 1e-6 and (abs(room.z1 - z0) < slack or abs(room.z0 - z1) < slack or (z0 - slack <= room.z1 and room.z0 <= z1 + slack))
    a, b = o.lo, o.hi
    return room.z0 - 1e-6 <= a and b <= room.z1 + 1e-6 and (x0 - slack <= room.x1 and room.x0 <= x1 + slack)


class TestTheStair:
    def test_the_stair_climbs_the_height_between_the_floors_in_equal_risers(self, plan):
        stair = plan.stair
        assert stair.total_rise == pytest.approx(plan.floor_up) and stair.rise * stair.risers == pytest.approx(plan.floor_up)

    def test_the_riser_and_the_going_are_comfortable(self, plan):
        stair = plan.stair
        assert 0.15 <= stair.rise <= 0.2 and 0.25 <= stair.going <= 0.3
        assert 0.6 <= 2 * stair.rise + stair.going <= 0.68

    def test_the_stair_is_wide_enough_for_a_person_with_a_hand_on_the_rail(self, plan):
        assert plan.stair.width >= 1.1

    def test_the_stair_stands_in_the_hall_against_the_east_wall(self, plan):
        stair = plan.stair
        hall = plan.rooms()['hall']
        assert stair.x1 == pytest.approx(hall.x1)
        assert hall.z0 - 0.05 <= stair.top <= hall.z0 + 0.1 and stair.foot <= hall.z1 - 0.9

    def test_the_foot_of_the_stair_is_beside_the_door_and_not_in_front_of_it(self, plan):
        door = plan.opening('north-door')
        assert plan.stair.x0 > door.hi + 0.5

    def test_there_is_headroom_over_every_tread(self, plan):
        for n in range(1, plan.stair.treads + 1):
            assert plan.stair_headroom(n) >= plan.head, n

    def test_the_stairwell_is_over_the_upper_treads_and_inside_the_landing(self, plan):
        x0, x1, z0, z1 = plan.stairwell
        landing = plan.rooms()['landing']
        assert landing.x0 <= x0 < x1 <= landing.x1 + 1e-9 and landing.z0 <= z0 < z1 <= landing.z1
        assert z0 == pytest.approx(plan.stair.top)
        assert z1 < plan.stair.foot

    def test_the_floor_above_the_first_tread_is_solid(self, plan):
        z1 = plan.stairwell[3]
        assert plan.stair.tread_z(1)[1] > z1

    def test_the_upper_floor_is_reached_at_the_top_of_the_stair(self, plan):
        stair = plan.stair
        assert stair.height_at(stair.top - 0.01) == pytest.approx(plan.floor_up)
        assert stair.height_at(stair.foot + 0.01) == 0.0


class TestTheRoutes:
    def test_every_ground_room_can_be_walked_to_from_the_north_door(self, plan):
        grid = floor(plan, GROUND)
        start = (0.0, plan.z_out + 0.3)
        assert grid.is_free(*start)
        for room in plan.level_rooms(GROUND):
            cx, cz = room.centre
            assert grid.can_reach(start, (-2.4, cz)), room.name

    def test_the_foot_of_the_stair_can_be_walked_to_from_the_north_door(self, plan):
        stair = plan.stair
        grid = floor(plan, GROUND)
        assert grid.can_reach((0.0, plan.z_out + 0.3), ((stair.x0 + stair.x1) / 2.0, stair.foot + 0.4))

    def test_every_upper_room_can_be_walked_to_from_the_top_of_the_stair(self, plan):
        stair = plan.stair
        grid = floor(plan, UPPER)
        start = ((stair.x0 + stair.x1) / 2.0, stair.top - 0.4)
        assert grid.is_free(*start)
        for room in plan.level_rooms(UPPER):
            cx, cz = room.centre
            assert grid.can_reach(start, (cx, cz)), room.name

    def test_each_lane_is_walkable_the_whole_way(self, plan):
        for level in (GROUND, UPPER):
            grid = floor(plan, level)
            for lane in plan.lanes(level):
                for (ax, az), (bx, bz) in lane.segments():
                    steps = max(2, int(math.hypot(bx - ax, bz - az) / 0.1))
                    for k in range(steps + 1):
                        t = k / steps
                        assert grid.is_free(ax + (bx - ax) * t, az + (bz - az) * t), (lane.name, ax + (bx - ax) * t, az + (bz - az) * t)

    def test_no_fixed_block_stands_in_a_lane(self, plan):
        for level in (GROUND, UPPER):
            for lane in plan.lanes(level):
                for block in plan.blocks(level):
                    if block.name == 'stair' and lane.name in ('stair-foot',):
                        continue
                    assert not lane.touches(block), (lane.name, block.name)


class TestTheLights:
    def test_the_range_holds_no_more_lights_than_its_budget(self, plan):
        assert len(plan.lanterns()) <= LIGHT_BUDGET

    def test_every_light_is_inside_a_room_or_at_the_door(self, plan):
        rooms = plan.rooms()
        for lamp in plan.lanterns():
            if lamp.name == 'door-lantern':
                assert lamp.z > plan.z_out
                continue
            assert any(r.level == lamp.level and r.x0 <= lamp.x <= r.x1 and r.z0 <= lamp.z <= r.z1 for r in rooms.values()), lamp.name
            floor_y = plan.floor_height(lamp.level)
            assert floor_y < lamp.y < floor_y + plan.clear(lamp.level)

    def test_each_floor_room_with_people_in_it_has_a_light(self, plan):
        lit = {lamp.name.split('-')[0] for lamp in plan.lanterns()}
        assert {'hall', 'study', 'library', 'refectory', 'kitchen', 'landing', 'dormitory', 'abbess', 'oratory'} <= lit


class TestTheCoveredWalk:
    def test_the_posts_run_the_length_of_the_range_in_equal_bays(self, plan):
        posts = plan.walk_posts
        assert posts[0] == pytest.approx(plan.z_out) and posts[-1] == pytest.approx(-plan.z_out)
        gaps = [a - b for a, b in zip(posts, posts[1:])]
        assert all(3.0 <= g <= 4.0 for g in gaps) and max(gaps) - min(gaps) < 1e-9

    def test_the_lean_to_slopes_down_away_from_the_wall_and_clears_the_upper_windows(self, plan):
        assert plan.walk_roof > plan.walk_eave >= 2.8
        sills = [o.sill for o in plan.openings(UPPER) if o.wall == 'west']
        assert plan.walk_roof + 0.3 < min(sills)

    def test_the_walk_is_the_width_of_the_sites_walk(self, plan):
        assert plan.walk_width == pytest.approx(plan.site.walk.width)
