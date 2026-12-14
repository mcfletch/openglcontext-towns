"""A walker can go where a visitor needs to: down the processional to the rail, along the aisles, to the foot of each stair and past the font and the stands."""
import pytest

from openglcontext_towns.heroes.cathedral.church_walk import main_floor
from openglcontext_towns.heroes.cathedral.layout import church_layout, footprint
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan


@pytest.fixture(scope='module')
def plan():
    return CathedralPlan()


@pytest.fixture(scope='module')
def floor(plan):
    return main_floor(plan)


class TestWalkingTheChurch:
    def test_the_threshold_is_open_to_a_walker(self, floor, plan):
        assert floor.is_free(0.0, -plan.west_wall - 0.4)

    def test_the_processional_runs_from_the_doors_to_the_communion_rail(self, floor, plan):
        assert floor.can_reach((0.0, -plan.west_wall - 0.4), (0.0, plan.rail_z + 0.8))

    def test_it_continues_to_the_altar_steps_through_the_gap_in_the_rail(self, floor, plan):
        assert floor.can_reach((0.0, -plan.west_wall - 0.4), (0.0, plan.steps()[2].z - 0.6))

    def test_each_aisle_is_reached_from_the_nave_between_the_piers(self, floor, plan):
        door = (0.0, -plan.west_wall - 0.4)
        for sign in (-1.0, 1.0):
            assert floor.can_reach(door, (sign * 7.0, plan.bay_z(3)))
            assert floor.can_reach(door, (sign * 7.0, plan.bay_z(6)))

    def test_the_foot_of_each_stair_is_reached_from_the_doors(self, floor, plan):
        door = (0.0, -plan.west_wall - 0.4)
        for sign in (-1.0, 1.0):
            assert floor.can_reach(door, (sign * (plan.stair.x0 - 0.5), plan.stair.z0 - 0.3))

    def test_the_aisle_beside_the_stair_stays_wide_enough_to_walk(self, floor, plan):
        z = plan.stair.z0 - 2.0
        for sign in (-1.0, 1.0):
            cells = [x / 100.0 for x in range(int(plan.arcade_x * 100), int(plan.stair.x0 * 100)) if floor.is_free(sign * x / 100.0, z)]
            assert cells and (max(cells) - min(cells)) >= 0.5

    def test_every_votive_stand_and_the_font_can_be_walked_up_to(self, floor, plan):
        door = (0.0, -plan.west_wall - 0.4)
        for p in church_layout(plan):
            if p.name in ('cath_votive_stand', 'cath_font'):
                x0, x1, _z0, _z1 = footprint(p)
                nave_side = x1 + 0.6 if p.x < 0 else x0 - 0.6
                assert floor.can_reach(door, (nave_side, p.z)), p.node

    def test_the_main_floor_has_no_seat_to_walk_into(self, plan):
        assert plan.main_floor_seats() == 0
