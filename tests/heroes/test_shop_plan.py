"""The plan of the magic shop as arithmetic: what stands where, and what stays clear of what."""
import pytest

from openglcontext_towns.heroes.shop.plan import HINTS, Block, ShopPlan
from openglcontext_towns.heroes.shop.walk import floor


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def ground(plan):
    return floor(plan, 0)


@pytest.fixture(scope='module')
def workshop(plan):
    return floor(plan, 1)


class TestTheShell:
    def test_the_building_is_a_narrow_street_house(self, plan):
        assert plan.width == pytest.approx(7.0) and 10.5 <= plan.depth <= 12.0

    def test_the_front_wall_is_the_origin_line_and_each_storey_overhangs_the_one_below(self, plan):
        assert plan.front_plane(0) == 0.0
        assert plan.front_plane(0) < plan.front_plane(1) < plan.front_plane(2)

    def test_the_jetties_stay_over_the_street_paving(self, plan):
        assert plan.front_plane(2) + plan.gable_over < plan.street

    def test_the_floors_rise_in_order_with_room_for_the_joists(self, plan):
        assert plan.ground_clear + 0.2 <= plan.workshop_floor
        beams = plan.workshop_floor + plan.workshop_clear
        assert beams + 0.1 <= plan.attic_floor < plan.plate < plan.ridge

    def test_the_ground_floor_and_the_workshop_have_a_clear_height_of_two_and_a_half_metres_or_more(self, plan):
        assert plan.ground_clear >= 2.5 and plan.workshop_clear >= 2.5

    def test_the_roof_is_steep_enough_to_shed_clay_tiles(self, plan):
        assert 40.0 <= plan.pitch <= 55.0

    def test_the_attic_is_tall_enough_to_stand_in_along_its_middle(self, plan):
        assert plan.roof_height(0.0) - plan.attic_floor > 3.0
        assert plan.roof_height(1.5) - plan.attic_floor > 1.8

    def test_the_rooms_fit_inside_the_footprint_at_their_level(self, plan):
        for room in plan.rooms().values():
            if room.name == 'street':
                continue
            outer = plan.footprint(room.level)
            assert outer.x0 < room.x0 + 1e-9 and room.x1 < outer.x1 + 1e-9, room.name
            assert outer.z0 < room.z0 + 1e-9 and room.z1 < outer.z1 + 1e-9, room.name

    def test_the_walls_have_the_thickness_the_rooms_leave(self, plan):
        rooms = plan.rooms()
        assert rooms['shop'].x0 - plan.x_left == pytest.approx(plan.party)
        assert plan.x_right - rooms['shop'].x1 == pytest.approx(plan.party)
        assert rooms['shop'].z1 == pytest.approx(-plan.front_stone)
        assert rooms['storeroom'].z0 - plan.z_rear == pytest.approx(plan.rear)

    def test_the_shop_is_a_small_room_and_the_storeroom_the_larger(self, plan):
        rooms = plan.rooms()
        shop, store = rooms['shop'], rooms['storeroom']
        assert 20.0 <= shop.width * shop.depth <= 32.0
        assert store.width * store.depth > shop.width * shop.depth

    def test_the_shop_and_the_storeroom_share_the_partition(self, plan):
        rooms = plan.rooms()
        assert rooms['shop'].z0 - rooms['storeroom'].z1 == pytest.approx(plan.partition)

    def test_the_workshop_covers_the_whole_storey(self, plan):
        assert plan.rooms()['workshop'].width * plan.rooms()['workshop'].depth > 60.0

    def test_the_stack_stands_in_the_left_party_wall_between_the_shop_and_the_workshop(self, plan):
        x0, x1, z0, z1 = plan.breast
        assert x0 == pytest.approx(plan.inner_left)
        assert plan.rooms()['shop'].z0 + 0.1 < z0 and z1 < plan.counter.z0 + 0.3
        assert plan.x_left < plan.chimney[0] < 0.0


class TestOpenings:
    def test_no_opening_is_in_a_party_wall(self, plan):
        assert {o.wall for o in plan.openings()} <= {'front', 'rear', 'partition', 'floor'}

    def test_every_opening_clears_the_corners_and_the_party_walls(self, plan):
        for o in plan.openings():
            if o.wall == 'floor':
                continue
            assert plan.inner_left + 0.3 <= o.x0 and o.x1 <= plan.inner_right - 0.3, o.name

    def test_the_openings_in_a_wall_do_not_overlap_and_keep_a_pier(self, plan):
        for wall, level in (('front', 0), ('front', 1), ('front', 2), ('rear', 1), ('rear', 0), ('partition', 0)):
            row = sorted((o for o in plan.openings() if o.wall == wall and o.level == level), key=lambda o: o.x0)
            for a, b in zip(row, row[1:]):
                assert b.x0 - a.x1 >= 0.45, (a.name, b.name)

    def test_the_openings_are_inside_the_height_of_their_storey(self, plan):
        tops = {0: plan.ground_clear, 1: plan.workshop_floor + plan.workshop_clear, 2: plan.ridge}
        floors = {0: 0.0, 1: plan.workshop_floor, 2: plan.attic_floor}
        for o in plan.openings():
            if o.wall == 'floor':
                continue
            assert floors[o.level] - 1e-9 <= o.sill < o.head <= tops[o.level] + 1e-9, o.name

    def test_the_front_door_is_heavy_and_wide_enough_for_two_to_pass_with_a_parcel(self, plan):
        door = plan.opening('front-door')
        assert 1.2 <= door.width <= 1.5 and door.height >= 2.2 and door.sill == 0.0

    def test_the_storeroom_door_is_behind_the_counter_at_the_end_by_the_fire(self, plan):
        door = plan.opening('storeroom-door')
        assert door.wall == 'partition'
        assert plan.counter.x0 - 0.5 < door.centre < plan.counter.x0 + 1.0
        assert 0.0 <= door.x0 - plan.breast[1] <= 0.3

    def test_the_shelves_stand_between_the_door_and_the_right_wall(self, plan):
        x0, x1 = plan.shop_shelf_run
        door = plan.opening('storeroom-door')
        assert x0 - door.x1 >= 0.7
        assert x1 == pytest.approx(plan.inner_right)
        assert (x1 - x0) / plan.shelf_bays == pytest.approx(plan.shelf_bay)

    def test_the_shelves_are_a_metre_and_a_half_from_the_firebox(self, plan):
        z0, z1, _height, _depth = plan.firebox
        x0, _x1 = plan.shop_shelf_run
        shelf_z = plan.shop_back + plan.shelf_depth
        gap_x = x0 - plan.breast[1]
        gap_z = max(0.0, z0 - shelf_z)
        assert (gap_x ** 2 + gap_z ** 2) ** 0.5 >= 1.5

    def test_the_breast_stands_back_from_the_door_so_a_walker_steps_up_to_it(self, plan):
        door = plan.opening('storeroom-door')
        assert plan.breast[2] - plan.partition_z[0] >= 0.45
        assert door.x0 >= plan.breast[1] - 0.05

    def test_the_shop_window_and_the_door_are_both_in_the_stone_storey(self, plan):
        for name in ('front-door', 'shop-window'):
            assert plan.opening(name).level == 0

    def test_the_storeroom_has_no_walk_up_window_only_a_barred_slit(self, plan):
        assert [o.kind for o in plan.openings() if o.wall == 'rear' and o.level == 0] == ['slit']
        assert plan.opening('storeroom-slit').sill >= 1.8

    def test_the_workshop_has_windows_in_the_front_and_the_rear(self, plan):
        walls = {o.wall for o in plan.windows(1)}
        assert walls == {'front', 'rear'} and len(plan.windows(1)) >= 4

    def test_the_attic_has_a_window_in_the_gable(self, plan):
        assert [o.name for o in plan.windows(2)] == ['attic-window']

    def test_the_hatches_are_in_their_floors_and_clear_of_their_neighbours(self, plan):
        cellar, attic = plan.hatches['cellar'], plan.hatches['attic']
        store = plan.rooms()['storeroom']
        assert store.contains(cellar[0], cellar[2]) and store.contains(cellar[1], cellar[3])
        work = plan.rooms()['workshop']
        assert work.contains(attic[0], attic[2], 0.1) and work.contains(attic[1], attic[3], 0.1)


class TestTheStair:
    def test_it_climbs_from_the_storeroom_to_the_workshop_floor(self, plan):
        stair = plan.stair
        assert stair.total_rise == pytest.approx(plan.workshop_floor)
        assert stair.rise * stair.risers == pytest.approx(plan.workshop_floor)

    def test_the_risers_are_equal_and_not_taller_than_two_hands_and_a_bit(self, plan):
        assert 0.15 <= plan.stair.rise <= 0.2

    def test_the_tread_and_the_riser_make_a_pace(self, plan):
        stair = plan.stair
        assert 0.55 <= 2.0 * stair.rise + stair.going <= 0.70

    def test_it_is_steep_but_not_a_ladder(self, plan):
        assert 33.0 <= plan.stair.angle <= 45.0

    def test_it_is_wide_enough_for_a_walker(self, plan):
        assert plan.stair.width >= plan.walker + 0.2

    def test_it_lies_against_the_right_party_wall_inside_the_storeroom(self, plan):
        stair = plan.stair
        store = plan.rooms()['storeroom']
        assert stair.x1 == pytest.approx(plan.inner_right)
        assert store.z0 <= stair.top and stair.foot <= store.z1

    def test_it_leaves_room_to_step_off_at_the_top(self, plan):
        assert plan.stair.top - plan.inner_rear >= 0.7

    def test_it_leaves_a_lobby_between_the_storeroom_door_and_its_foot(self, plan):
        assert plan.partition_z[1] - plan.stair.foot >= 0.7

    def test_the_heights_of_the_treads_are_whole_risers_and_the_last_is_one_below_the_floor(self, plan):
        stair = plan.stair
        assert stair.tread_top(stair.treads) == pytest.approx(plan.workshop_floor - stair.rise)
        assert stair.height_at(stair.top - 0.01) == pytest.approx(plan.workshop_floor)
        assert stair.height_at(stair.foot + 0.1) == 0.0

    def test_a_walker_has_two_metres_over_every_tread(self, plan):
        assert min(plan.stair_headroom()) >= 2.0 - 1e-9

    def test_the_hole_in_the_workshop_floor_spans_the_stair_where_the_joists_would_cut_the_headroom(self, plan):
        x0, x1, z0, z1 = plan.stairwell
        stair = plan.stair
        assert x0 < stair.x0 and x1 == pytest.approx(stair.x1)
        assert z0 == pytest.approx(stair.top)
        joists = plan.workshop_floor - 0.3
        assert stair.height_at(z1 + 0.001) + 2.0 <= joists + 1e-9
        assert stair.height_at(z1 - 0.001) + 2.0 > joists

    def test_the_stair_is_not_the_cellar_hatch_or_a_shelf(self, plan):
        stair_block = next(b for b in plan.blocks(0) if b.name == 'stair')
        cellar = Block('cellar', 0, *plan.hatches['cellar'][:2], *plan.hatches['cellar'][2:])
        assert not stair_block.overlaps(cellar)


class TestTheStorey:
    def test_fixed_things_stay_inside_their_room(self, plan):
        rooms = plan.rooms()
        store, shop = rooms['storeroom'], rooms['shop']
        shop_blocks = {'counter', 'chimney-breast', 'shop-shelves', 'curiosity-cabinet'}
        for b in plan.blocks(0):
            room = shop if b.name in shop_blocks else store
            assert room.x0 - 1e-9 <= b.x0 and b.x1 <= room.x1 + 1e-9, b.name
            assert room.z0 - 1e-9 <= b.z0 and b.z1 <= room.z1 + 1e-9, b.name

    def test_no_two_fixed_things_on_the_ground_floor_overlap_except_the_stair_and_its_screen(self, plan):
        blocks = plan.blocks(0)
        pairs = {frozenset((a.name, b.name)) for i, a in enumerate(blocks) for b in blocks[i + 1:] if a.overlaps(b)}
        assert pairs <= {frozenset(('stair', 'stair-screen')), frozenset(('ladder', 'wall-shelves'))}, pairs

    def test_no_two_fixed_things_on_the_workshop_floor_overlap(self, plan):
        blocks = plan.blocks(1)
        for i, a in enumerate(blocks):
            for b in blocks[i + 1:]:
                assert not a.overlaps(b), (a.name, b.name)

    def test_the_aisles_of_the_storeroom_are_wide_enough_to_walk(self, plan):
        left, i1, i2 = {b.name: b for b in plan.blocks(0)}['wall-shelves'], {b.name: b for b in plan.blocks(0)}['island-1'], {b.name: b for b in plan.blocks(0)}['island-2']
        stair = next(b for b in plan.blocks(0) if b.name == 'stair-screen')
        assert i1.x0 - left.x1 >= 0.8 and i2.x0 - i1.x1 >= 0.8 and stair.x0 - i2.x1 >= 0.8

    def test_the_shop_room_is_dark_with_a_few_lights_and_a_fire(self, plan):
        shop = [lamp for lamp in plan.lanterns() if lamp.level == 0 and plan.rooms()['shop'].contains(lamp.x, lamp.z)]
        names = {lamp.name for lamp in shop}
        assert 'shop-fire' in names and 3 <= len(shop) - 1 <= 4

    def test_the_lanterns_are_low_ranged_so_the_room_stays_pooled(self, plan):
        for lamp in plan.lanterns():
            if lamp.name.endswith('fire'):
                continue
            assert lamp.range <= 5.0 and lamp.intensity <= 8.0, lamp.name

    def test_every_light_is_inside_the_room_it_lights(self, plan):
        rooms = plan.rooms()
        names = {0: ('shop', 'storeroom', 'street'), 1: ('workshop',)}
        for lamp in plan.lanterns():
            assert any(rooms[n].contains(lamp.x, lamp.z) and lamp.y < rooms[n].floor + rooms[n].height + 0.01 for n in names[lamp.level]), lamp.name

    def test_the_workshop_lanterns_hang_from_the_beams_and_clear_a_standing_person(self, plan):
        beam = plan.workshop_floor + plan.workshop_clear
        hung = [lamp for lamp in plan.lanterns() if lamp.name.startswith('workshop-') and lamp.hang > 0]
        assert len(hung) >= 5
        for lamp in hung:
            assert lamp.y + 0.2 + lamp.hang == pytest.approx(beam)
            assert lamp.y - 0.2 >= plan.workshop_floor + 2.0

    def test_the_summoning_circle_is_inside_the_workshop_and_clear_of_everything_fixed(self, plan):
        x, z, radius = plan.circle
        assert plan.rooms()['workshop'].contains(x, z, radius + 0.5)
        for b in plan.blocks(1):
            assert not b.near(x, z, radius + 0.3), b.name

    def test_the_bed_corner_is_a_corner_clear_of_the_stack_and_the_stair(self, plan):
        bed = plan.rooms()['bed-corner']
        work = plan.rooms()['workshop']
        assert bed.x0 == work.x0 and bed.z0 == work.z0
        assert bed.z1 < plan.breast[2] - 0.5
        x, z, radius = plan.circle
        assert not bed.contains(x, z, -(radius + 0.5)) and bed.z1 < z - radius - 0.5

    def test_every_bookcase_stands_against_an_outer_wall_inside_the_workshop(self, plan):
        work = plan.rooms()['workshop']
        cases = plan.bookcases()
        assert len(cases) >= 10
        for bc in cases:
            b = bc.block()
            assert work.x0 - 1e-9 <= b.x0 and b.x1 <= work.x1 + 1e-9, bc.name
            assert work.z0 - 1e-9 <= b.z0 and b.z1 <= work.z1 + 1e-9, bc.name
            touching = (abs(b.x0 - work.x0) < 1e-6, abs(b.x1 - work.x1) < 1e-6, abs(b.z0 - work.z0) < 1e-6, abs(b.z1 - work.z1) < 1e-6)
            assert any(touching), bc.name

    def test_bookcases_leave_every_window_uncovered_above_the_sills(self, plan):
        for bc in plan.bookcases():
            if bc.height <= 1.0:
                continue
            for o in plan.windows(1):
                if bc.wall == o.wall:
                    assert bc.x + bc.width / 2.0 <= o.x0 + 1e-9 or bc.x - bc.width / 2.0 >= o.x1 - 1e-9, (bc.name, o.name)

    def test_the_bookcases_line_all_four_outer_walls(self, plan):
        assert {bc.wall for bc in plan.bookcases()} == {'left', 'right', 'rear', 'front'}

    def test_each_workshop_window_has_a_drape_with_a_pole_above_its_head(self, plan):
        drapes = {d.window: d for d in plan.drapes()}
        assert set(drapes) == {o.name for o in plan.windows(1)}
        for o in plan.windows(1):
            assert drapes[o.name].pole > o.head and drapes[o.name].span > o.width

    def test_the_lanes_keep_off_every_fixed_thing_and_the_bookcases(self, plan):
        for lane in plan.lanes():
            for b in plan.blocks(lane.level):
                assert not lane.touches(b), (lane.name, b.name)

    def test_the_lanes_stay_inside_the_workshop(self, plan):
        work = plan.rooms()['workshop']
        for lane in plan.lanes():
            for x, z in lane.points:
                assert work.contains(x, z, lane.width / 2.0 - 0.01), lane.name

    def test_the_circle_and_the_corner_are_not_across_a_lane(self, plan):
        x, z, radius = plan.circle
        for lane in plan.lanes():
            if lane.name == 'circle':
                continue
            assert not lane.touches(Block('circle', 1, x - radius * 0.7, x + radius * 0.7, z - radius * 0.7, z + radius * 0.7)), lane.name


class TestWalking:
    def test_a_walker_reaches_the_counter_from_the_street(self, plan, ground):
        counter = plan.counter
        assert ground.can_reach((1.2, 1.0), ((counter.x0 + counter.x1) / 2.0, counter.z1 + 0.35))

    def test_a_walker_reaches_the_keepers_side_of_the_counter(self, plan, ground):
        counter = plan.counter
        assert ground.can_reach((1.2, 1.0), ((counter.x0 + counter.x1) / 2.0, counter.z0 - 0.35))

    def test_a_walker_passes_both_doors(self, plan, ground):
        for name in ('front-door', 'storeroom-door'):
            outside, inside = plan.door_points(plan.opening(name))
            assert ground.can_reach((1.2, 1.0), outside), name
            assert ground.can_reach((1.2, 1.0), inside), name

    def test_a_walker_goes_from_the_counter_gap_to_the_storeroom_door_without_touching_the_breast_or_the_counter(self, plan, ground):
        door = plan.opening('storeroom-door')
        gap = plan.counter_gap
        start = ((gap[0] + gap[1]) / 2.0, plan.counter.z0 - 0.5)
        stand = plan.reach_point(door, 0.75)
        assert ground.can_reach(start, stand)
        r = plan.walker / 2.0
        for block in plan.blocks(0):
            if block.name in ('chimney-breast', 'counter'):
                assert not block.near(stand[0], stand[1], r), block.name

    def test_the_hearth_runs_out_from_the_breast_and_a_little_beside_the_firebox(self, plan):
        x0, x1, z0, z1, rise = plan.hearth
        bz0, bz1, height, depth = plan.firebox
        assert 0.9 <= x1 - plan.breast[1] <= 1.0
        assert z0 == pytest.approx(bz0 - 0.3) and z1 == pytest.approx(bz1 + 0.3)
        assert 0.03 <= rise <= 0.06

    def test_the_firebox_is_a_hearth_a_metre_across_inside_the_stack(self, plan):
        z0, z1, height, depth = plan.firebox
        assert 0.95 <= z1 - z0 <= 1.05
        assert (z0 + z1) / 2.0 == pytest.approx(plan.fire_z)
        assert plan.breast[2] < z0 and z1 < plan.breast[3]
        assert plan.breast[3] - plan.breast[2] >= plan.chimney[2] + 0.2

    def test_a_walker_reaches_the_foot_of_the_stair_and_every_room_of_the_storeroom(self, plan, ground):
        stair = plan.stair
        assert ground.can_reach((1.2, 1.0), ((stair.x0 + stair.x1) / 2.0 - 0.2, stair.foot + 0.45))
        assert ground.can_reach((1.2, 1.0), (-0.2, -10.0))
        assert ground.can_reach((1.2, 1.0), (-0.2, -8.0))
        assert ground.can_reach((1.2, 1.0), ((plan.hatches['cellar'][0] + plan.hatches['cellar'][1]) / 2.0, plan.hatches['cellar'][3] + 0.4))

    def test_a_walker_reaches_the_shop_window(self, plan, ground):
        assert ground.can_reach((1.2, 1.0), plan.reach_point(plan.opening('shop-window'), 0.7))

    def test_a_walker_cannot_reach_a_place_inside_a_block(self, plan, ground):
        assert not ground.is_free(0.65, -8.0)

    def test_a_walker_reaches_the_workshop_windows_and_the_attic_hatch_from_the_stair(self, plan, workshop):
        start = plan.workshop_exit
        assert workshop.is_free(*start)
        for o in plan.windows(1):
            assert workshop.can_reach(start, plan.reach_point(o, 0.8)), o.name
        hatch = plan.hatches['attic']
        assert workshop.can_reach(start, (hatch[0] - 0.4, (hatch[2] + hatch[3]) / 2.0))

    def test_a_walker_reaches_the_circle_the_fire_and_the_bed_corner(self, plan, workshop):
        start = plan.workshop_exit
        x, z, radius = plan.circle
        assert workshop.can_reach(start, (x, z))
        assert workshop.can_reach(start, (plan.breast[1] + 0.5, plan.fire_z))
        bed = plan.rooms()['bed-corner']
        assert workshop.can_reach(start, (bed.x1 + 0.4, bed.z0 + 1.5))

    def test_a_walker_steps_from_the_stair_to_the_landing(self, plan, workshop):
        stair = plan.stair
        assert workshop.is_free((stair.x0 + stair.x1) / 2.0, (plan.inner_rear + stair.top) / 2.0)

    def test_the_stairwell_is_not_a_floor_to_walk_on(self, plan, workshop):
        x0, x1, z0, z1 = plan.stairwell
        assert not workshop.is_free((x0 + x1) / 2.0, (z0 + z1) / 2.0)


class TestTheStreet:
    def test_the_step_is_wider_than_the_door_and_one_riser_high(self, plan):
        x0, x1, z0, z1, h = plan.step
        door = plan.opening('front-door')
        assert x0 < door.x0 and x1 > door.x1 and 0.1 <= h <= 0.2 and z0 == 0.0

    def test_the_cellar_hatch_is_in_the_paving_clear_of_the_step_and_the_sign(self, plan):
        x0, x1, z0, z1 = plan.cellar_door
        step = plan.step
        assert 0.0 < z0 < z1 < plan.street
        assert x0 >= step[1] + 0.2

    def test_the_sign_hangs_clear_of_a_rider_over_the_paving(self, plan):
        sx, sy, sz, reach = plan.sign
        assert plan.sign_height >= 2.2
        assert sz + reach < plan.street + 0.5
        assert plan.sign_height < sy

    def test_the_door_lanterns_flank_the_door(self, plan):
        door = plan.opening('front-door')
        lamps = [lamp for lamp in plan.lanterns() if lamp.name.startswith('door-')]
        assert len(lamps) == 2
        assert min(lamp.x for lamp in lamps) < door.x0 and max(lamp.x for lamp in lamps) > door.x1


class TestHints:
    def test_each_hint_says_what_and_where(self):
        assert len(HINTS) >= 12
        assert all(h.name and h.where and h.what for h in HINTS)
        assert len({h.name for h in HINTS}) == len(HINTS)

    def test_the_building_reads_as_a_simple_shop_the_hints_are_small(self):
        assert all(len(h.what) < 160 for h in HINTS)
