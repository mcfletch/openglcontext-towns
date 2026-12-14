"""The plan of the Wyvern's Nest as arithmetic: what stands where, and what stays clear of what."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.furnishings_fixtures import CHANDELIER_CHAIN_TOP
from openglcontext_towns.heroes.furnishings_kitchen import POT_RACK_CHAIN_TOP
from openglcontext_towns.heroes.tavern.layout import lamps, layout, tapestry_angles
from openglcontext_towns.heroes.tavern.plan import RISE, TavernPlan, separation, wrap


@pytest.fixture(scope='module')
def plan():
    return TavernPlan()


def angle_of(x, z):
    return math.atan2(x, z)


class TestTheRings:
    def test_the_rings_fit_between_the_hearth_and_the_wall(self, plan):
        sx, sz = plan.stadium
        assert max(sx, sz) + 2.0 < plan.column_ring < plan.r_in

    def test_the_gap_round_the_hearth_is_one_and_a_half_metres(self, plan):
        assert plan.pots == pytest.approx(1.5)

    def test_the_gallery_is_three_metres_wide(self, plan):
        assert plan.r_in - plan.gallery_in == pytest.approx(3.0)

    def test_the_columns_stand_one_and_a_half_metres_from_the_wall(self, plan):
        assert plan.r_in - plan.column_ring == pytest.approx(1.5)

    def test_the_ceiling_is_over_five_metres_and_the_tower_goes_on_above_it(self, plan):
        assert plan.ceiling >= 5.0 and plan.eaves > plan.ceiling + 4.0

    def test_the_wall_is_thick_and_leans_in(self, plan):
        assert plan.wall >= 2.4 and plan.outer_radius(5.0) < plan.outer_radius(0.0)

    def test_no_column_stands_in_the_doorway(self, plan):
        assert all(separation(a, 0.0) > math.radians(8.0) for a in plan.column_angles)


class TestTheMezzanine:
    def test_a_walker_passes_well_under_the_beam_on_the_columns(self, plan):
        beam_foot = plan.beams - 0.4
        assert beam_foot - plan.gallery >= 3.3

    def test_the_upper_rooms_lie_over_the_ceiling_and_under_the_top_of_the_stone(self, plan):
        assert plan.ceiling < plan.upper_floor < plan.stone_top < plan.eaves

    def test_the_stair_in_the_wall_has_steps_a_walker_can_climb(self, plan):
        start, end = plan.mural_stair
        run = (end - start - 2.0 * math.asin(0.575 / plan.r_in)) * (plan.r_in + 0.9)
        assert (plan.upper_floor - plan.gallery) / plan.mural_steps <= 0.2
        assert run / plan.mural_steps >= 0.25

    @pytest.mark.parametrize('name, chain_top', [('chandelier_wheel', CHANDELIER_CHAIN_TOP), ('pot_rack', POT_RACK_CHAIN_TOP)])
    def test_what_hangs_from_the_ceiling_reaches_the_timbers(self, plan, name, chain_top):
        hung = [item for item in layout(plan) if item.name == name]
        assert hung and all(item.y + chain_top == pytest.approx(plan.beams, abs=0.1) for item in hung)


class TestTheWall:
    def test_there_are_alcoves_and_none_in_the_way(self, plan):
        keep = [0.0, plan.passage, plan.stable_door, plan.mural_stair[0], *plan.stair]
        alcoves = plan.alcoves()
        assert len(alcoves) >= 6
        assert all(separation(a.angle, k) > math.radians(10.0) for a in alcoves for k in keep)

    def test_each_alcove_is_curtained_in_velvet(self, plan):
        assert {a.curtain for a in plan.alcoves()} <= {'velvet_red', 'velvet_green', 'velvet_blue'}

    def test_each_beast_has_a_window_and_no_two_share_one(self, plan):
        glass = [w.glass for w in plan.windows()]
        assert sorted(glass) == sorted('glass_' + b for b in ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin'))
        angles = [w.angle for w in plan.windows()]
        assert min(separation(a, b) for i, a in enumerate(angles) for b in angles[i + 1:]) > math.radians(11.0)

    def test_the_windows_are_on_the_mezzanine_above_the_gallery_floor(self, plan):
        assert all(w.sill >= plan.gallery and w.head < plan.beams for w in plan.windows())

    def test_the_windows_keep_clear_of_the_doors_stairs_and_hidden_shafts(self, plan):
        keep = [0.0, plan.passage, plan.stable_door, plan.mural_stair[0], *plan.stair, *[r.shaft for r in plan.secret_routes]]
        assert all(separation(w.angle, k) > math.radians(10.0) for w in plan.windows() for k in keep)

    def test_the_lowest_level_has_no_windows_only_an_arrow_slit_behind_each_alcove(self, plan):
        assert plan.arrow_slits() == [a.angle for a in plan.alcoves()]

    def test_the_stair_climbs_to_the_gallery_in_whole_steps(self, plan):
        assert abs(plan.gallery / round(plan.gallery / RISE) - RISE) < 0.01


class TestTheTables:
    def test_there_are_a_dozen_or_so_and_none_in_the_doorway(self, plan):
        tables = plan.tables()
        assert len(tables) >= 8
        assert all(separation(angle_of(t.x, t.z), 0.0) > math.radians(10.0) for t in tables)

    def test_each_table_with_its_benches_lies_between_the_bar_and_the_columns(self, plan):
        for t in plan.tables():
            radius = math.hypot(t.x, t.z)
            assert radius - 0.85 > plan.bar_reach(angle_of(t.x, t.z)) - 0.05
            assert radius + 0.85 < plan.column_ring + 0.05

    def test_tables_do_not_overlap_each_other(self, plan):
        tables = plan.tables()
        for i, a in enumerate(tables):
            for b in tables[i + 1:]:
                assert math.hypot(a.x - b.x, a.z - b.z) > 2.4

    def test_the_bar_reaches_further_across_the_corners_than_along_the_axes(self, plan):
        assert plan.bar_reach(math.radians(45.0)) > plan.bar_reach(0.0)


class TestTheLayout:
    def test_every_piece_stands_inside_the_building_or_its_annex(self, plan):
        for item in (i for i in layout(plan) if i.room != 'outside'):
            reach = plan.r_in + (max(a.depth for a in plan.alcoves()) if item.room == 'alcove' else 0.1)
            assert math.hypot(item.x, item.z) < reach or item.room == 'annex', item

    def test_every_alcove_has_a_settle_and_a_curtain(self, plan):
        placed = layout(plan)
        settles = [p for p in placed if p.room == 'alcove' and p.name == 'settle']
        curtains = [p for p in placed if p.room == 'alcove' and p.name.startswith('curtain')]
        assert len(settles) == len(curtains) == len(plan.alcoves())

    def test_a_settle_faces_the_middle_of_the_room(self, plan):
        for p in (q for q in layout(plan) if q.room == 'alcove' and q.name == 'settle'):
            front = (math.sin(p.yaw), math.cos(p.yaw))
            toward_centre = (-p.x, -p.z)
            assert front[0] * toward_centre[0] + front[1] * toward_centre[1] > 0

    def test_the_kegs_stand_on_the_bar_with_their_taps_toward_the_customers(self, plan):
        kegs = [p for p in layout(plan) if p.name == 'keg_on_cradle' and p.z > 0]
        assert kegs and all(p.yaw == 0.0 and p.y > 1.0 for p in kegs)

    def test_the_jobs_board_is_beside_the_bar(self, plan):
        board = next(p for p in layout(plan) if p.name == 'jobs_board')
        assert plan.stadium[0] < math.hypot(board.x, board.z) < plan.stadium[0] + 2.0

    def test_tapestries_hang_clear_of_every_opening(self, plan):
        from openglcontext_towns.heroes.tavern.inside import wall_gaps
        gaps = wall_gaps(plan)
        for angle in tapestry_angles(plan):
            assert not any(g.a0 - 0.05 < angle < g.a1 + 0.05 for g in gaps)

    def test_a_light_for_each_fire_and_for_each_room_above(self, plan):
        names = {lamp.name for lamp in lamps(plan)}
        assert {'hearth-south', 'hearth-north'} <= names
        assert sum(n.startswith('room-') for n in names) == 5

    def test_wrap_keeps_angles_in_a_half_turn(self):
        assert wrap(3 * math.pi / 2) == pytest.approx(-math.pi / 2)


class TestIron:
    def test_torches_burn_on_the_columns_and_beside_every_door(self, plan):
        torches = [p for p in layout(plan) if p.name == 'wall_torch' and p.room == 'torch']
        assert len(torches) >= 10

    def test_each_firebox_has_a_fireback_and_firedogs(self, plan):
        placed = layout(plan)
        for name in ('fireback', 'firedogs'):
            assert sorted(p.z > 0 for p in placed if p.name == name) == [False, True]

    def test_fire_baskets_flank_the_porch_and_light_it(self, plan):
        baskets = [p for p in layout(plan) if p.name == 'fire_basket']
        assert len(baskets) == 2 and baskets[0].x == -baskets[1].x and all(p.z > plan.r_out for p in baskets)
        assert sum(lamp.name.startswith('basket-') for lamp in lamps(plan)) == 2


class TestTheAlcoveCurtains:
    def test_the_cloth_hangs_clear_in_front_of_the_lintel_the_posts_and_the_wall(self, plan, hero_lib):
        curtains = [item for item in layout(plan) if item.name.startswith('curtain_')]
        assert len(curtains) == len(plan.alcoves())
        for alcove, item in zip(plan.alcoves(), curtains, strict=True):
            model = furnishing_model(hero_lib, item.name)
            cloth = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives if p.extras['material'].startswith('velvet_')])
            # the model's +z faces the middle of the room, so a point stands this far from the axis along the alcove's own direction
            reach = math.hypot(item.x, item.z) - cloth[:, 2].min()
            assert reach <= plan.alcove_face(alcove) + 0.005, item.name
