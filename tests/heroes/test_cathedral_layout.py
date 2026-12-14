"""Where the church's furnishings stand: no seats on the main floor, benches on the balconies, the processional clear and every light within the budget."""
import math

import pytest

from openglcontext_towns.heroes.cathedral.layout import (
    LIGHT_BUDGET,
    RUNNER_CLEAR,
    balcony_benches,
    church_lamps,
    church_layout,
    footprint,
    window_markers,
)
from openglcontext_towns.heroes.cathedral.pieces import CATHEDRAL_PIECES, register_pieces
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan

register_pieces()


@pytest.fixture(scope='module')
def plan():
    return CathedralPlan()


@pytest.fixture(scope='module')
def placements(plan):
    return church_layout(plan)


def extras(placement):
    return dict(placement.extras)


class TestSeats:
    def test_every_seat_is_on_a_balcony(self, placements, plan):
        seats = [p for p in placements if extras(p).get('seat')]
        assert seats and all(p.y == plan.balcony for p in seats)

    def test_no_seat_stands_on_the_main_floor(self, placements, plan):
        assert [p.node for p in placements if p.y < plan.balcony - 1.0 and ('bench' in p.name or 'seat' in p.name or 'stool' in p.name or 'pew' in p.name or extras(p).get('seat'))] == []
        assert plan.main_floor_seats() == 0

    def test_the_benches_seat_what_the_plan_counts(self, plan):
        benches = balcony_benches(plan)
        assert sum(extras(b)['seats'] for b in benches) == plan.balcony_seats()
        assert len(benches) == 2 * len(plan.balcony_bays) * len(plan.balcony_rows())

    def test_every_bench_is_reserved_and_faces_the_nave(self, plan):
        for b in balcony_benches(plan):
            assert extras(b)['reserved'] is True and extras(b)['seat'] is True
            toward = math.sin(b.yaw)
            assert toward * b.x < 0.0, b.node

    def test_the_benches_sit_inside_the_balcony_and_between_the_piers(self, plan):
        low, high = plan.nave_half, plan.aisle_x
        for b in balcony_benches(plan):
            x0, x1, z0, z1 = footprint(b)
            assert low - 1e-6 <= abs(b.x) - 0.31 and abs(b.x) + 0.31 <= high
            bay = plan.bay_z(next(k for k in range(plan.bays) if plan.pier_z(k + 1) < b.z < plan.pier_z(k)))
            assert abs(b.z - bay) < 1e-9
            assert z1 - z0 <= plan.bay - plan.pier_depth + 1e-6

    def test_two_benches_of_a_bay_leave_legroom_and_a_walk_behind(self, plan):
        rows = plan.balcony_rows()
        centres = [(a + b) / 2.0 for a, b in rows]
        depth = CATHEDRAL_PIECES['cath_bench_gallery'].size[2]
        gap = (centres[1] - depth / 2.0) - (centres[0] + depth / 2.0)
        assert gap >= 0.4
        assert plan.aisle_x - (centres[1] + depth / 2.0) >= 1.2


class TestTheProcessional:
    def test_nothing_solid_stands_in_the_runner_between_the_doors_and_the_altar(self, placements, plan):
        for p in placements:
            if not p.solid or p.name == 'cath_altar' or p.y > 8.0:
                continue
            x0, x1, z0, z1 = footprint(p)
            if z1 > plan.altar_z - 0.2 and z0 < -plan.west_wall:
                assert x0 >= RUNNER_CLEAR - 1e-6 or x1 <= -RUNNER_CLEAR + 1e-6 or p.name in ('cath_statue_goddess_high',), (p.node, x0, x1)

    def test_the_communion_rail_leaves_a_gap_for_the_runner(self, placements):
        rails = sorted(footprint(p) for p in placements if p.name == 'cath_rail')
        inner = [r for r in rails if r[0] > -RUNNER_CLEAR - 0.5 and r[1] < RUNNER_CLEAR + 0.5]
        assert all(abs(r[0]) >= RUNNER_CLEAR - 1e-6 for r in inner)
        assert len(rails) == 4

    def test_the_altar_is_before_the_statue_and_on_the_altar_floor(self, placements, plan):
        altar = next(p for p in placements if p.name == 'cath_altar')
        statue = next(p for p in placements if p.name == 'cath_statue_goddess_high')
        assert altar.y == statue.y == plan.altar_floor
        assert altar.z > statue.z

    def test_the_aisle_keeps_a_walk_beside_the_votive_stands(self, placements, plan):
        for p in placements:
            if p.name == 'cath_votive_stand':
                x0, x1, _z0, _z1 = footprint(p)
                assert plan.aisle_x - max(abs(x0), abs(x1)) >= 0.0
                assert min(abs(x0), abs(x1)) - plan.arcade_x >= 1.2


class TestTheStatues:
    def test_each_pier_but_the_end_ones_carries_a_statue_and_the_portal_six(self, placements):
        piers = [p for p in placements if p.node.startswith('statue-pier')]
        assert len(piers) == 2 * 7
        assert len([p for p in placements if p.node.startswith('statue-portal')]) == 6

    def test_the_great_statue_stands_before_the_central_window(self, placements, plan):
        statue = next(p for p in placements if p.node == 'statue-goddess-high')
        assert statue.x == 0.0 and plan.arcade_end - plan.apse_radius < statue.z < plan.arcade_end
        assert extras(statue)['deity'] == 'Silver Huntress'

    def test_every_piece_placed_is_a_registered_piece(self, placements):
        assert [p.name for p in placements if p.name not in CATHEDRAL_PIECES] == []

    def test_node_names_are_unique(self, placements):
        names = [p.node for p in placements]
        assert len(names) == len(set(names))

    def test_everything_a_game_reads_names_what_it_is(self, placements):
        assert all(extras(p).get('prop') for p in placements)


class TestTheHangings:
    def test_the_chandeliers_hang_from_the_bosses_over_the_nave(self, placements, plan):
        for p in placements:
            if p.name == 'cath_chandelier':
                assert p.x == 0.0 and p.y == pytest.approx(plan.crown - 0.15) and not p.solid

    def test_the_chandelier_wheels_clear_every_head_and_the_gallery_floor(self, placements, plan):
        height = CATHEDRAL_PIECES['cath_chandelier'].size[1]
        for p in placements:
            if p.name == 'cath_chandelier':
                assert p.y - height > 8.0

    def test_the_bell_hangs_in_the_belfry(self, placements, plan):
        bell = next(p for p in placements if p.name == 'cath_bell')
        tower = plan.towers[1]
        assert tower.x0 < bell.x < tower.x1 and 27.0 < bell.y < tower.cornice


class TestTheLights:
    def test_the_lights_stay_within_the_budget(self, plan):
        assert len(church_lamps(plan)) <= LIGHT_BUDGET

    def test_the_apse_glass_sheds_five_colours(self, plan):
        glass = [lamp.colour for lamp in church_lamps(plan) if lamp.name.startswith('glass')]
        assert len(set(glass)) == len(glass) == 5

    def test_every_lamp_is_inside_the_church(self, plan):
        for lamp in church_lamps(plan):
            assert -plan.aisle_x < lamp.x < plan.aisle_x and plan.arcade_end - plan.apse_radius - 1.0 < lamp.z < 0.0 and 0.0 < lamp.y < plan.crown


class TestTheWindowMarkers:
    def test_each_apse_window_and_the_rose_says_what_it_shows(self, plan):
        markers = window_markers(plan)
        assert len(markers) == plan.apse_windows + 1
        centre = next(m for m in markers if m.name == 'window-apse-4')
        assert dict(centre.extras)['subject'] == 'the Silver Huntress' and dict(centre.extras)['deity'] is True
