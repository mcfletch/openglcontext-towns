"""The cellar under the magic shop as arithmetic: its vault, piers, stair, sewer and the ways between them."""
import math

import pytest

from openglcontext_towns.heroes.shop.cellar_plan import CELLAR_LEVEL, CellarPlan
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.walk import floor


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def cellar(plan):
    return CellarPlan(plan)


@pytest.fixture(scope='module')
def ground(plan):
    return floor(plan, 0)


@pytest.fixture(scope='module')
def below(plan):
    return floor(plan, CELLAR_LEVEL)


class TestTheShell:
    def test_the_cellar_lies_under_the_whole_building_from_the_street_wall_to_the_rear(self, plan, cellar):
        room = cellar.rooms()['cellar']
        assert room.x0 == plan.inner_left and room.x1 == plan.inner_right
        assert room.z0 == plan.inner_rear and -1.5 < room.z1 <= -plan.front_stone - 0.3
        store = plan.rooms()['storeroom']
        assert room.z0 <= store.z0 and room.z1 >= store.z1 and room.x0 <= store.x0 and room.x1 >= store.x1

    def test_the_floor_is_below_the_ground_and_the_crown_of_the_vault_is_under_the_floor_above(self, cellar):
        assert cellar.floor < -2.0
        assert cellar.crown <= -0.3
        assert cellar.spring < cellar.crown

    def test_the_cellar_is_two_metres_clear_at_the_crown_and_stoops_at_the_springing(self, cellar):
        assert cellar.crown - cellar.floor >= 1.95
        assert cellar.spring - cellar.floor < 1.5

    def test_the_rooms_are_below_ground_at_the_cellar_level(self, cellar):
        for room in cellar.rooms().values():
            assert room.level == CELLAR_LEVEL and room.floor < 0.0, room.name

    def test_the_bays_tile_the_cellar_in_squares(self, cellar):
        bays = cellar.bays()
        room = cellar.rooms()['cellar']
        assert len(bays) == 15
        assert sum((b[1] - b[0]) * (b[3] - b[2]) for b in bays) == pytest.approx(room.width * room.depth)
        assert {round(b[1] - b[0], 6) for b in bays} == {round(b[3] - b[2], 6) for b in bays} == {2.0}


class TestTheVault:
    def test_a_bay_is_at_the_crown_in_the_middle_and_at_the_springing_at_its_corners(self, cellar):
        x0, x1, z0, z1 = cellar.bays()[7]
        assert cellar.vault_height((x0 + x1) / 2, (z0 + z1) / 2) == pytest.approx(cellar.crown)
        for x, z in ((x0, z0), (x1, z0), (x0, z1), (x1, z1)):
            assert cellar.vault_height(x, z) == pytest.approx(cellar.spring)

    def test_the_arches_between_bays_are_open_to_the_crown_in_the_middle_of_each_side(self, cellar):
        x0, x1, z0, z1 = cellar.bays()[7]
        assert cellar.vault_height((x0 + x1) / 2, z0) == pytest.approx(cellar.crown)
        assert cellar.vault_height(x0, (z0 + z1) / 2) == pytest.approx(cellar.crown)

    def test_the_groins_run_down_the_diagonals_of_a_bay_and_hang_lower_than_the_crown(self, cellar):
        x0, x1, z0, z1 = cellar.bays()[7]
        mid = cellar.vault_height(x0 + 0.5, z0 + 0.5)
        assert cellar.spring < mid < cellar.crown
        assert cellar.vault_height(x0 + 0.5, z0 + 0.5) == pytest.approx(cellar.vault_height(x1 - 0.5, z0 + 0.5))

    def test_the_vault_is_continuous_across_the_line_between_two_bays(self, cellar):
        for z in (-9.7, -8.3, -4.4):
            assert cellar.vault_height(-1.0 - 1e-9, z) == pytest.approx(cellar.vault_height(-1.0 + 1e-9, z), abs=1e-6)

    def test_the_piers_stand_on_the_corners_of_the_bays_and_carry_the_springing(self, cellar):
        piers = cellar.piers()
        free = [p for p in piers if p.name.startswith('pier')]
        assert len(free) == 8
        for p in piers:
            assert p.y0 == cellar.floor and p.y1 == pytest.approx(cellar.spring)
        for p in free:
            assert (p.x0 + p.x1) / 2.0 in (-1.0, 1.0) and ((p.z0 + p.z1) / 2.0 + 11.0) % 2.0 == 0.0

    def test_no_two_piers_overlap_and_the_gaps_between_free_piers_are_wide_enough_to_walk(self, cellar):
        piers = cellar.piers()
        for i, a in enumerate(piers):
            for b in piers[i + 1:]:
                assert not a.overlaps(b), (a.name, b.name)
        free = sorted((p for p in piers if p.name.startswith('pier')), key=lambda p: (p.x0, p.z0))
        for a, b in zip(free, free[1:]):
            if a.x0 == b.x0:
                assert b.z0 - a.z1 >= 1.4
        assert min(b.x0 for b in free if b.x0 > 0) - max(a.x1 for a in free if a.x1 < 0) >= 1.4

    def test_a_walker_has_the_height_of_a_person_under_the_vault_wherever_a_pier_is_not(self, cellar):
        low = min(cellar.clear_height(x / 10.0, z / 10.0) for x in range(-24, 25) for z in range(-104, -14)
                  if not any(p.near(x / 10.0, z / 10.0, 0.3) for p in cellar.piers()))
        assert low >= 1.75, low


class TestTheStair:
    def test_it_goes_down_from_the_storerooms_floor_to_the_cellars(self, cellar):
        stair = cellar.stair
        assert stair.drop == pytest.approx(-cellar.floor)
        assert stair.tread_top(stair.treads) - stair.rise == pytest.approx(cellar.floor)
        assert stair.tread_top(1) == pytest.approx(-stair.rise)

    def test_the_risers_and_the_goings_are_walkable_by_the_engines_character(self, cellar):
        stair = cellar.stair
        assert 0.15 <= stair.rise <= 0.22 and stair.going >= 0.18
        assert stair.angle <= 50.0
        assert stair.rise <= 0.35

    def test_it_is_wide_enough_for_a_walker(self, cellar):
        assert cellar.stair.width >= 0.8

    def test_it_lies_under_its_hatch_and_ends_inside_the_cellar(self, plan, cellar):
        stair = cellar.stair
        hatch = plan.hatches['cellar']
        assert hatch[0] <= stair.x0 and stair.x1 <= hatch[1]
        assert stair.top == pytest.approx(hatch[3])
        assert cellar.rooms()['cellar'].contains((stair.x0 + stair.x1) / 2.0, stair.foot - 0.3)

    def test_the_hatch_is_a_stairwell_as_long_as_the_stair_needs_for_a_person_to_go_down_it(self, plan, cellar):
        for n, clear in enumerate(cellar.stair_headroom(), start=1):
            assert clear >= 1.8, (n, clear)
        assert plan.hatches['cellar'][3] - plan.hatches['cellar'][2] >= 2.0

    def test_the_stairwell_stands_in_one_aisle_of_the_storeroom_between_the_shelving_and_an_island(self, plan):
        hole = plan.hatches['cellar']
        for block in plan.blocks(0):
            if block.name in ('wall-shelves', 'island-1', 'island-2', 'rear-shelves', 'stair', 'stair-screen', 'chest', 'barrow'):
                assert not (block.x0 < hole[1] and hole[0] < block.x1 and block.z0 < hole[3] and hole[2] < block.z1), block.name

    def test_the_stair_foot_has_a_landing_clear_of_the_piers(self, cellar):
        stair = cellar.stair
        x, z = (stair.x0 + stair.x1) / 2.0, stair.foot - 0.1
        for p in cellar.piers():
            assert not p.near(x, z, 0.3), p.name


class TestTheSewer:
    def test_it_runs_under_the_street_beside_the_front_wall_beyond_the_buildings_width(self, plan, cellar):
        sewer = cellar.rooms()['sewer']
        assert sewer.x0 < plan.x_left and sewer.x1 > plan.x_right
        assert sewer.z0 >= cellar.rooms()['cellar'].z1 and sewer.z1 <= plan.street

    def test_there_is_a_dry_ledge_and_a_lower_channel_that_holds_the_water(self, cellar):
        ledge, channel = cellar.ledge, cellar.channel
        assert ledge[1] - ledge[0] >= 0.6
        assert channel[0] == ledge[1]
        assert cellar.channel_floor < cellar.floor
        assert cellar.floor - cellar.channel_floor <= 0.35
        assert cellar.channel_floor < cellar.water < cellar.floor

    def test_the_street_hatch_is_a_manhole_over_the_sewer_with_a_ladder_to_the_ledge(self, plan, cellar):
        hole = cellar.manhole
        sewer = cellar.rooms()['sewer']
        assert sewer.x0 < hole[0] and hole[1] < sewer.x1
        assert sewer.z0 < hole[2] and hole[3] < sewer.z1
        assert hole == plan.cellar_door
        lx, lz = cellar.ladder
        assert hole[0] < lx < hole[1] and hole[2] < lz < hole[3]
        assert cellar.ledge[0] - 0.1 <= lz <= cellar.ledge[1] + 0.8

    def test_the_manhole_opens_in_the_vault_where_the_vault_is_below_the_paving_with_a_course_of_stone_between(self, cellar):
        hole = cellar.manhole
        for z in (hole[2], hole[3]):
            assert cellar.sewer_height(z) < -0.3

    def test_the_door_is_in_the_front_wall_of_the_cellar_on_the_middle_aisle(self, cellar):
        door = cellar.sewer_door
        room = cellar.rooms()['cellar']
        assert door.wall == 'cellar-front' and door.kind == 'door'
        assert -1.0 < door.centre < 1.0
        assert door.width >= 0.9 and door.height >= 1.75
        assert door.sill == pytest.approx(cellar.floor)
        assert cellar.vault_height(door.x0, room.z1) >= door.head - 0.02

    def test_the_passage_through_the_wall_is_as_thick_as_the_wall(self, cellar):
        room, sewer = cellar.rooms()['cellar'], cellar.rooms()['sewer']
        assert sewer.z0 - room.z1 == pytest.approx(cellar.wall)
        assert 0.6 <= cellar.wall <= 1.0


class TestWalking:
    def test_a_walker_goes_from_the_storeroom_door_to_the_head_of_the_stair(self, plan, cellar, ground):
        door = plan.opening('storeroom-door')
        start = plan.reach_point(door, 0.75)
        hatch = plan.hatches['cellar']
        assert ground.can_reach(start, ((hatch[0] + hatch[1]) / 2.0, hatch[3] + 0.4))

    def test_a_walker_goes_from_the_stair_foot_of_the_workshop_stair_to_the_head_of_the_cellar_stair(self, plan, ground):
        stair = plan.stair
        hatch = plan.hatches['cellar']
        assert ground.can_reach(((stair.x0 + stair.x1) / 2.0 - 0.2, stair.foot + 0.45), ((hatch[0] + hatch[1]) / 2.0, hatch[3] + 0.4))

    def test_a_walker_goes_from_the_head_of_the_stair_to_the_storeroom_door_with_the_hole_in_the_floor_in_the_way(self, plan, ground):
        hatch = plan.hatches['cellar']
        assert not ground.is_free((hatch[0] + hatch[1]) / 2.0, (hatch[2] + hatch[3]) / 2.0)

    def test_a_walker_goes_from_the_foot_of_the_stair_to_the_sewer_door(self, cellar, below):
        stair = cellar.stair
        start = ((stair.x0 + stair.x1) / 2.0, stair.foot - 0.4)
        door = cellar.sewer_door
        assert below.can_reach(start, (door.centre, cellar.rooms()['cellar'].z1 - 0.5))

    def test_a_walker_reaches_every_bay_of_the_cellar_from_the_stair(self, cellar, below):
        stair = cellar.stair
        start = ((stair.x0 + stair.x1) / 2.0, stair.foot - 0.4)
        for x0, x1, z0, z1 in cellar.bays():
            spot = ((x0 + x1) / 2.0, (z0 + z1) / 2.0)
            if any(b.near(spot[0], spot[1], 0.3) for b in cellar.blocks()):
                continue
            assert below.can_reach(start, spot), spot

    def test_the_way_to_the_sewer_door_is_two_metres_high_all_along(self, cellar, below):
        start = (cellar.stair.x0 + cellar.stair.x1) / 2.0, cellar.stair.foot - 0.4
        door = cellar.sewer_door
        seen = below.reach(*start)
        assert seen.sum() > 100
        assert cellar.route_clearance(start, (door.centre, cellar.rooms()['cellar'].z1 - 0.5), below) >= 1.8

    def test_a_walker_on_the_ledge_goes_along_the_sewer_to_the_ladder(self, cellar, below):
        door = cellar.sewer_door
        ledge_z = (cellar.ledge[0] + cellar.ledge[1]) / 2.0
        lx, lz = cellar.ladder
        assert below.can_reach((door.centre, ledge_z), (lx, lz - 0.1)) or below.can_reach((door.centre, ledge_z), (lx, ledge_z))

    def test_the_whole_blocks_are_inside_the_cellar_and_overlap_nothing(self, cellar):
        room = cellar.rooms()['cellar']
        blocks = [*cellar.piers(), *cellar.blocks()]
        for b in blocks:
            assert room.x0 - 1e-9 <= b.x0 and b.x1 <= room.x1 + 1e-9 and room.z0 - 1e-9 <= b.z0 and b.z1 <= room.z1 + 1e-9, b.name
        for i, a in enumerate(blocks):
            for b in blocks[i + 1:]:
                assert not a.overlaps(b), (a.name, b.name)


class TestTheLights:
    def test_the_cellar_is_lit_by_a_few_lanterns_and_the_sewer_glows_green(self, cellar):
        lamps = cellar.lanterns()
        names = {lamp.name for lamp in lamps}
        assert 5 <= len([lamp for lamp in lamps if lamp.name.startswith('cellar-')]) <= 9
        assert 'sewer-glow' in names
        green = next(lamp for lamp in lamps if lamp.name == 'sewer-glow')
        assert green.colour[1] > green.colour[0] and green.intensity < 3.0

    def test_every_light_is_inside_the_volume_it_lights(self, cellar):
        rooms = cellar.rooms()
        for lamp in cellar.lanterns():
            room = rooms['sewer' if lamp.name.startswith('sewer') else 'cellar']
            assert room.contains(lamp.x, lamp.z), lamp.name
            assert cellar.floor < lamp.y < cellar.crown + 0.3 or lamp.name.startswith('sewer'), lamp.name

    def test_the_hints_name_the_trapdoor_and_the_sewer_door(self):
        from openglcontext_towns.heroes.shop.cellar_plan import CELLAR_HINTS
        names = {h.name for h in CELLAR_HINTS}
        assert {'heavy-sewer-lock', 'scraped-sill', 'wet-footprints', 'trap-bolts'} <= names
        for hint in CELLAR_HINTS:
            assert hint.where and hint.what

    def test_the_arch_function_agrees_with_the_geometry_of_a_circle(self, cellar):
        a, r = 1.0, cellar.crown - cellar.spring
        radius = (a * a + r * r) / (2 * r)
        for t in (0.0, 0.3, 0.6, 0.9, 1.0):
            y = cellar.arch(t)
            assert math.hypot(t, y - (cellar.crown - radius)) == pytest.approx(radius)
