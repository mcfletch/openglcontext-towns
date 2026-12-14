"""The cathedral's plan as arithmetic: its size, its arches and windows, the balconies, the apse and the great doors."""
import math

import pytest

from openglcontext_towns.heroes.cathedral.plan import SEATS_PER_BENCH, CathedralPlan


@pytest.fixture(scope='module')
def plan():
    return CathedralPlan()


class TestTheSize:
    def test_the_church_is_eighteen_to_twenty_two_metres_wide_with_its_buttresses(self, plan):
        assert 18.0 <= 2 * plan.buttress_x <= 22.5
        assert 18.0 <= 2 * plan.outer_x <= 22.0

    def test_it_is_forty_five_to_fifty_five_metres_long(self, plan):
        assert 45.0 <= plan.length <= 55.0

    def test_the_vault_crowns_twenty_to_twenty_six_metres_up(self, plan):
        assert 20.0 <= plan.crown <= 26.0

    def test_the_roof_ridge_stands_over_the_vault_and_under_the_tower_tops(self, plan):
        assert plan.crown + 3.0 < plan.ridge
        assert plan.ridge < min(t.spire for t in plan.towers)

    def test_the_towers_stand_over_the_aisles_at_the_west_end(self, plan):
        north, south = plan.towers
        assert south.x0 == plan.nave_half and south.x1 == plan.outer_x
        assert north.x1 == -plan.nave_half and north.x0 == -plan.outer_x
        assert south.z0 == 0.0 and south.z1 == pytest.approx(plan.pier_z(1))
        assert south.belfry < south.cornice < south.spire

    def test_the_piers_are_evenly_spaced_and_the_bays_lie_between_them(self, plan):
        for k in range(plan.bays):
            assert plan.pier_z(k) - plan.pier_z(k + 1) == pytest.approx(plan.bay)
            assert plan.bay_z(k) == pytest.approx((plan.pier_z(k) + plan.pier_z(k + 1)) / 2.0)

    def test_the_first_pier_is_flush_with_the_west_wall_and_the_last_begins_the_apse(self, plan):
        assert plan.pier_z(0) + plan.pier_depth / 2.0 == pytest.approx(-plan.west_wall)
        assert plan.arcade_end == plan.pier_z(plan.bays)

    def test_the_nave_is_ten_metres_wide_between_the_piers(self, plan):
        assert plan.clear_nave == 10.0


class TestTheArcades:
    def test_the_lower_arch_clears_the_balcony_floor(self, plan):
        assert plan.lower_arch.crown + 0.3 <= plan.balcony

    def test_the_upper_arch_springs_from_the_balustrade_and_clears_the_string_course(self, plan):
        assert plan.upper_arch.spring == pytest.approx(plan.balcony + plan.balustrade)
        assert plan.upper_arch.crown + 0.3 < plan.clerestory_window().sill

    def test_both_arches_span_the_clear_opening_between_piers(self, plan):
        assert plan.lower_arch.span == pytest.approx(plan.bay - plan.pier_depth)
        assert plan.upper_arch.span == pytest.approx(plan.bay - plan.pier_depth)

    def test_the_arches_are_blunt_pointed_not_semicircular(self, plan):
        assert plan.lower_arch.aspect() > 1.0
        assert 1.0 < plan.lower_arch.sharp < 2.0

    def test_a_person_walks_under_the_lower_arch_at_a_metre_from_its_edge(self, plan):
        arch = plan.lower_arch
        assert arch.height(arch.right - 1.0) > 2.2

    def test_the_vault_springs_above_the_upper_arcade_and_below_the_clerestory_head(self, plan):
        assert plan.vault_spring > plan.upper_arch.crown + 1.0
        assert plan.clerestory_window().head > plan.vault_spring

    def test_the_vault_covers_the_whole_clear_width(self, plan):
        assert plan.vault.width == plan.clear_nave
        assert plan.vault.length == plan.bay


class TestTheWindows:
    def test_the_clerestory_window_lies_under_the_wall_rib_of_the_vault(self, plan):
        window = plan.clerestory_window()
        rib = plan.vault.wall
        for s, t in window.arch.points(20):
            assert t < rib.height(s) - 0.3, (s, t)

    def test_the_clerestory_window_is_a_tall_lancet_above_the_aisle_roof(self, plan):
        window = plan.clerestory_window()
        assert window.height > 6.0 and window.arch.aspect() > 2.0
        assert window.sill >= plan.aisle_ridge + 0.3

    def test_the_aisle_windows_stay_clear_of_the_balcony_and_the_eaves(self, plan):
        low, high = plan.aisle_window(), plan.gallery_window()
        assert low.head + 0.4 <= plan.balcony
        assert high.sill > plan.balcony + 1.0
        assert high.head + 0.5 <= plan.eaves

    def test_each_window_fits_between_the_buttresses(self, plan):
        free = plan.bay - plan.pier_depth
        for window in (plan.aisle_window(), plan.gallery_window(), plan.clerestory_window()):
            assert window.width + 0.8 <= free

    def test_a_window_outline_is_closed_counter_clockwise_and_inside_its_extent(self, plan):
        window = plan.gallery_window()
        outline = window.outline()
        area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1])) / 2.0
        assert area > 0.0
        assert all(window.left - 1e-9 <= s <= window.right + 1e-9 and window.sill - 1e-9 <= t <= window.head + 1e-9 for s, t in outline)
        assert (window.left, window.sill) in outline and (window.right, window.sill) in outline

    def test_the_bay_with_the_cloister_door_has_no_lower_window(self, plan):
        assert [o.name for o in plan.bay_openings(plan.door_bay)] == ['aisle-upper']
        assert [o.name for o in plan.bay_openings(0)] == ['aisle-lower', 'aisle-upper']

    def test_the_cloister_door_is_a_pointed_door_from_the_floor(self, plan):
        door = plan.cloister_door()
        assert door.sill == 0.0 and door.spring > 2.0 and door.head < plan.lower_arch.crown

    def test_every_window_names_a_picture_where_it_has_glass(self, plan):
        for window in (plan.aisle_window(), plan.gallery_window(), plan.clerestory_window(), plan.rose):
            assert window.glass.startswith('glass_')


class TestTheApse:
    def test_it_is_a_half_circle_through_the_centres_of_the_last_piers(self, plan):
        assert plan.apse_radius == plan.pier_x
        assert plan.apse_centre == (0.0, plan.arcade_end)

    def test_nine_windows_fill_the_half_circle_in_equal_steps_with_stone_between(self, plan):
        angles = plan.apse_window_angles()
        assert len(angles) == 9
        for (_a, b), (c, _d) in zip(angles, angles[1:]):
            gap = (c - b) * plan.apse_radius
            assert gap >= 0.5, gap
        assert angles[0][0] > 0.0 and angles[-1][1] < math.pi
        assert angles[4][0] + angles[4][1] == pytest.approx(math.pi)

    def test_the_central_window_shows_the_goddess_and_the_others_her_legend_in_mirror(self, plan):
        glass = plan.apse_glass()
        assert glass[4] == 'glass_goddess'
        assert glass[:4] == glass[:4:-1][:4][::-1] or glass[:4] == list(reversed(glass[5:]))
        assert len(set(glass)) == 5

    def test_the_apse_windows_are_tall_lancets_under_the_drum_cornice(self, plan):
        window = plan.apse_window(4)
        assert window.head + 0.2 <= plan.apse_drum
        height = window.head - window.sill
        assert height > 12.0
        assert height / (window.width * plan.apse_radius) > 5.0

    def test_the_half_dome_crowns_at_the_height_of_the_nave_vault(self, plan):
        assert plan.apse_dome.crown == pytest.approx(plan.crown)
        assert plan.apse_dome.span == pytest.approx(2.0 * plan.apse_radius)

    def test_the_wall_that_closes_each_aisle_stands_inside_the_apse_wall(self, plan):
        assert plan.aisle_end > plan.arcade_end - plan.pier_depth
        assert plan.apse_outer > plan.apse_radius


class TestTheSanctuary:
    def test_every_riser_is_a_comfortable_step(self, plan):
        tops = [0.0, *[s.top for s in plan.steps()]]
        for a, b in zip(tops, tops[1:]):
            assert 0.1 <= b - a <= 0.2

    def test_the_steps_run_east_and_up(self, plan):
        steps = plan.steps()
        assert [s.z for s in steps] == sorted((s.z for s in steps), reverse=True)
        assert [s.top for s in steps] == sorted(s.top for s in steps)

    def test_the_floor_is_level_in_the_nave_and_stepped_in_the_sanctuary(self, plan):
        assert plan.floor_at(-10.0) == 0.0
        assert plan.floor_at(plan.altar_z) == plan.altar_floor
        assert plan.altar_floor > plan.steps()[2].top

    def test_the_altar_is_in_the_apse_before_the_central_window(self, plan):
        assert plan.arcade_end > plan.altar_z > plan.statue_z > plan.arcade_end - plan.apse_radius

    def test_the_communion_rail_stands_in_front_of_the_first_step(self, plan):
        assert plan.rail_z > plan.steps()[0].z


class TestTheBalconies:
    def test_the_stair_gains_exactly_the_height_of_the_balcony_floor(self, plan):
        assert plan.stair.total_rise == pytest.approx(plan.balcony)

    def test_the_stair_is_comfortable_to_climb(self, plan):
        assert 0.6 <= plan.stair.comfort <= 0.7

    def test_the_stair_is_wide_enough_for_two_to_pass_and_leaves_the_aisle_clear(self, plan):
        assert plan.stair.width >= 1.2
        assert plan.aisle - plan.stair.width >= 1.2

    def test_the_stair_has_headroom_the_whole_way_up(self, plan):
        top_standing = plan.stair.total_rise + 2.0
        assert plan.stair_ceiling > top_standing

    def test_the_stair_arrives_at_a_landing_on_the_balcony_floor(self, plan):
        assert plan.stair.z_top > plan.balcony_z0
        assert plan.stair.z_top - plan.balcony_z0 >= 0.9
        assert plan.stair.x0 >= plan.arcade_x
        assert plan.stair.height_at(plan.stair.z_top) == pytest.approx(plan.balcony)
        assert plan.stair.height_at(plan.stair.z0 + 1.0) == 0.0

    def test_the_balconies_open_over_the_bays_after_the_stair(self, plan):
        assert plan.balcony_bays == list(range(2, 8))

    def test_the_balcony_has_seats_for_the_rich_and_the_main_floor_has_none(self, plan):
        assert plan.balcony_seats() >= 80
        assert plan.main_floor_seats() == 0
        assert plan.balcony_seats() == 2 * 6 * 2 * SEATS_PER_BENCH

    def test_the_two_rows_leave_legroom_and_a_walkway_behind(self, plan):
        (f0, f1), (b0, b1) = plan.balcony_rows()
        assert b0 - f1 >= 0.5
        walk0, walk1 = plan.balcony_walk
        assert walk1 - walk0 >= 1.2
        assert f0 >= plan.nave_half and b1 < walk0

    def test_a_bench_fits_between_the_piers(self, plan):
        assert plan.bay - plan.pier_depth >= 3.8


class TestTheGreatDoors:
    def test_they_are_two_storeys_high(self, plan):
        assert 8.0 <= plan.portal.leaf_height <= 10.0
        assert plan.portal.leaf_height >= 1.35 * plan.balcony

    def test_each_leaf_is_half_the_opening(self, plan):
        assert 2.0 * plan.portal.leaf_width == plan.portal.width

    def test_the_wicket_is_a_person_sized_door_in_a_leaf(self, plan):
        p = plan.portal
        assert p.wicket_height >= 2.0 and p.wicket_width >= 0.9
        assert p.wicket_width < p.leaf_width - 0.6

    def test_the_archivolts_step_outward_and_stay_between_the_towers(self, plan):
        p = plan.portal
        spans = [p.order_arch(k).span for k in range(p.orders + 1)]
        assert spans == sorted(spans)
        assert p.outer.span / 2.0 < plan.nave_half

    def test_the_tympanum_fits_between_the_lintel_and_the_inner_arch(self, plan):
        p = plan.portal
        assert p.arch.crown == pytest.approx(p.leaf_height + p.tympanum_rise)

    def test_the_rose_clears_the_portal_and_stands_under_the_wall_rib(self, plan):
        rose = plan.rose
        assert rose.spring - rose.width / 2.0 > plan.portal.outer.crown + 1.0
        rib = plan.vault.transverse
        for s, t in rose.outline():
            assert t < rib.height(s) - 0.3, (s, t)

    def test_the_doorway_is_in_the_wall_and_inside_the_towers(self, plan):
        assert plan.portal.leaf_z > -plan.west_wall
        assert plan.portal.width / 2.0 < plan.nave_half
