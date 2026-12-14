"""The butcher's props: the shapes that make each one what it is, measured on the built models."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import butcher
from openglcontext_towns.heroes.trades.butcher import BLOCK_TOP, RAIL_HOOKS, RAIL_Y

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def points(model, materials, level=0, *, up_only=False):
    """The vertices of the primitives drawn in any of ``materials`` at ``level``; ``up_only`` keeps those whose normal faces up."""
    found = []
    for primitive in model.levels[level].primitives:
        if primitive.extras['material'] in materials:
            position = np.asarray(primitive.positions)
            if up_only:
                position = position[np.asarray(primitive.attributes['NORMAL'])[:, 1] > 0.9]
            found.append(position)
    return np.concatenate(found) if found else np.zeros((0, 3))


class TestRegistry:
    def test_the_module_lists_nine_props_all_named_for_the_butcher(self):
        assert len(butcher.PIECES) == 9 and all(name.startswith('butcher_') for name in butcher.PIECES)

    def test_the_names_the_brief_asks_for_are_there(self):
        wanted = {'chopping_block', 'hook_rail', 'slab_counter', 'scales', 'tub', 'knife_rack'}
        assert wanted <= {name.removeprefix('butcher_') for name in butcher.PIECES}


class TestChoppingBlock:
    def test_its_face_is_dished_below_a_rim_at_the_working_height(self, hero_lib):
        top = points(built(hero_lib, 'butcher_chopping_block'), {'oak_mid', 'oak_weathered'}, up_only=True)
        top = top[top[:, 1] > BLOCK_TOP - 0.03]
        assert top[:, 1].max() == pytest.approx(BLOCK_TOP, abs=0.004)
        assert BLOCK_TOP - 0.013 < top[:, 1].min() < BLOCK_TOP - 0.008

    def test_the_cleaver_is_stuck_in_the_wood_with_its_handle_above_it(self, hero_lib):
        steel = points(built(hero_lib, 'butcher_chopping_block'), {'steel_bright'})
        assert steel[:, 1].min() < BLOCK_TOP - 0.02 and steel[:, 1].max() > BLOCK_TOP + 0.05

    def test_it_is_iron_bound(self, hero_lib):
        bands = points(built(hero_lib, 'butcher_chopping_block'), {'iron_forged'})
        assert len(bands) > 50 and bands[:, 1].min() < 0.7 < bands[:, 1].max()

    def test_it_stands_on_flaring_roots_wider_than_the_block(self, hero_lib):
        model = built(hero_lib, 'butcher_chopping_block')
        low = points(model, {'oak_dark'})
        low = low[low[:, 1] < 0.05]
        assert np.ptp(low[:, 0]) > 0.6


class TestHookRail:
    def test_it_is_a_free_standing_frame_1_8_wide_and_2_2_high(self, hero_lib):
        frame = points(built(hero_lib, 'butcher_hook_rail'), {'oak_dark', 'oak_mid'})
        assert np.ptp(frame[:, 0]) == pytest.approx(1.8, abs=0.02) and frame[:, 1].max() == pytest.approx(2.2, abs=0.01) and frame[:, 1].min() == pytest.approx(0.0, abs=0.005)

    def test_it_has_a_hook_for_each_entry_in_its_list(self, hero_lib):
        iron = points(built(hero_lib, 'butcher_hook_rail'), {'iron_forged'})
        assert len(RAIL_HOOKS) >= 8
        for x, z, _load in RAIL_HOOKS:
            near = iron[(np.abs(iron[:, 0] - x) < 0.03) & (np.abs(iron[:, 2] - z) < 0.07) & (iron[:, 1] < RAIL_Y - 0.1) & (iron[:, 1] > RAIL_Y - 0.4)]
            assert len(near) > 8, (x, z)

    def test_every_hook_hangs_from_a_pole_under_the_beam(self, hero_lib):
        poles = points(built(hero_lib, 'butcher_hook_rail'), {'oak_weathered'})
        assert poles[:, 1].max() == pytest.approx(RAIL_Y + 0.03, abs=0.005) and poles[:, 1].max() < 2.1
        assert {z for _x, z, _l in RAIL_HOOKS} == {-0.1, 0.1}

    def test_the_loads_are_a_butchers_stock(self):
        assert {load for _x, _z, load in RAIL_HOOKS} >= {'pig_carcass', 'sheep_carcass', 'ham', 'hare'}

    def test_sausages_hang_on_the_rail_in_two_strings(self, hero_lib):
        sausage = points(built(hero_lib, 'butcher_hook_rail'), {'sausage'})
        assert sausage[:, 1].max() < RAIL_Y and sausage[:, 1].min() > RAIL_Y - 0.45
        assert sausage[:, 0].min() < -0.4 and sausage[:, 0].max() > 0.4

    def test_the_coarsest_level_is_a_few_boxes_inside_the_frame(self, hero_lib):
        model = built(hero_lib, 'butcher_hook_rail')
        far = np.concatenate([np.asarray(p.positions) for p in model.levels[2].primitives])
        assert model.triangles(2) < 100 and far[:, 1].max() == pytest.approx(2.2, abs=0.01) and np.ptp(far[:, 0]) <= 1.81


class TestSlabCounter:
    def test_the_stone_field_is_at_0_91_with_a_rim_above_it(self, hero_lib):
        model = built(hero_lib, 'butcher_slab_counter')
        field = points(model, {'stone_warm'}, up_only=True)
        rim = points(model, {'stone_grey'})
        assert field[:, 1].max() == pytest.approx(0.912, abs=0.001) and rim[:, 1].max() == pytest.approx(0.935, abs=0.001)

    def test_a_groove_runs_below_the_field_to_the_front_edge(self, hero_lib):
        groove = points(built(hero_lib, 'butcher_slab_counter'), {'stone_dark'}, up_only=True)
        assert groove[:, 1].max() < 0.9 and groove[:, 2].max() > 0.4 and np.ptp(groove[:, 0]) > 1.5

    def test_a_shelf_stands_under_the_top(self, hero_lib):
        shelf = points(built(hero_lib, 'butcher_slab_counter'), {'oak_mid'}, up_only=True)
        shelf = shelf[shelf[:, 1] < 0.4]
        assert 0.28 < shelf[:, 1].max() < 0.3 and np.ptp(shelf[:, 0]) > 1.6


class TestScales:
    def test_it_is_small_enough_for_a_counter(self, hero_lib):
        low, high = built(hero_lib, 'butcher_scales').bounds()
        assert high[0] - low[0] < 0.55 and high[1] < 0.45

    def test_the_pan_with_the_joint_hangs_lower_than_the_one_with_weights(self, hero_lib):
        brass = points(built(hero_lib, 'butcher_scales'), {'brass'})
        pans = brass[(brass[:, 1] < 0.2) & (np.abs(brass[:, 0]) > 0.1)]
        left, right = pans[pans[:, 0] < 0], pans[pans[:, 0] > 0]
        assert left[:, 1].min() < right[:, 1].min() - 0.02

    def test_the_joint_lies_in_the_lower_pan(self, hero_lib):
        meat = points(built(hero_lib, 'butcher_scales'), {'meat_raw'})
        assert meat[:, 0].mean() < -0.1 and meat[:, 1].max() < 0.25

    def test_the_weights_are_in_the_higher_pan(self, hero_lib):
        brass = points(built(hero_lib, 'butcher_scales'), {'brass'})
        stack = brass[(brass[:, 0] > 0.1) & (brass[:, 1] > 0.17) & (brass[:, 1] < 0.25)]
        assert len(stack) > 40


class TestTub:
    def test_its_lid_leans_on_the_rim_standing_on_the_floor(self, hero_lib):
        lid = points(built(hero_lib, 'butcher_tub'), {'oak_weathered', 'oak_dark'})
        lid = lid[lid[:, 2] > 0.22]
        assert lid[:, 1].min() == pytest.approx(0.0, abs=0.005) and lid[:, 1].max() > 0.4
        # the lid tilts toward the tub: its upper part is nearer the tub than its foot
        assert lid[lid[:, 1] > 0.3][:, 2].mean() < lid[lid[:, 1] < 0.1][:, 2].mean() - 0.08

    def test_the_brine_stands_below_the_rim(self, hero_lib):
        brine = points(built(hero_lib, 'butcher_tub'), {'stew'}, up_only=True)
        assert 0.35 < brine[:, 1].mean() < 0.42

    def test_it_has_two_ears_and_two_hoops(self, hero_lib):
        model = built(hero_lib, 'butcher_tub')
        iron = points(model, {'iron_forged'})
        wood = points(model, {'oak_mid'})
        assert len({round(float(y), 2) for y in iron[:, 1] if y < 0.45}) >= 4
        ears = wood[wood[:, 1] > 0.47]
        assert abs(ears[:, 0].min()) > 0.27 and ears[:, 0].max() > 0.27


class TestKnifeRack:
    def test_the_wall_is_behind_it_and_the_tools_hang_in_front(self, hero_lib):
        model = built(hero_lib, 'butcher_knife_rack')
        wood = points(model, {'oak_weathered'})
        steel = points(model, {'steel_bright'})
        assert wood[:, 2].min() == pytest.approx(-0.06, abs=0.005) and steel[:, 2].min() > -0.0

    def test_it_holds_knives_cleavers_a_saw_a_steel_and_a_mallet(self, hero_lib):
        model = built(hero_lib, 'butcher_knife_rack')
        steel = points(model, {'steel_bright'})
        blued = points(model, {'steel_blued'})
        # blades hang below the peg rail at 0.52 and the saw lies low
        assert steel[:, 1].min() < 0.14 and steel[:, 1].max() < 0.5
        assert blued[:, 1].min() < 0.14 and blued[:, 1].max() > 0.4
        assert len(points(model, {'oak_mid'})) > 40

    def test_there_are_pegs_for_each_hanging_tool(self, hero_lib):
        iron = points(built(hero_lib, 'butcher_knife_rack'), {'iron_forged'})
        heads = iron[iron[:, 2] > 0.04]
        assert len({round(float(x), 2) for x in heads[:, 0] if abs(heads[heads[:, 0] == x][:, 1].mean() - 0.522) < 0.01}) >= 7


class TestBench:
    def test_the_top_is_planked_at_0_88(self, hero_lib):
        top = points(built(hero_lib, 'butcher_bench'), {'oak_mid', 'oak_red'}, up_only=True)
        top = top[top[:, 1] > 0.8]
        assert top[:, 1].max() == pytest.approx(0.88, abs=0.003) and np.ptp(top[:, 0]) > 1.4

    def test_a_steelyard_hangs_over_the_bench_from_the_post(self, hero_lib):
        model = built(hero_lib, 'butcher_bench')
        iron = points(model, {'iron_forged'})
        high = iron[iron[:, 1] > 1.2]
        assert len(high) > 60 and high[:, 0].min() < 0.3 and high[:, 0].max() > 0.6
        assert points(model, {'brass'})[:, 1].max() < 1.4

    def test_the_arm_reaches_over_the_bench_top(self, hero_lib):
        arm = points(built(hero_lib, 'butcher_bench'), {'oak_dark'})
        arm = arm[arm[:, 1] > 1.4]
        assert arm[:, 2].max() > 0.1 and arm[:, 2].min() < -0.3


class TestSaltingTrough:
    def test_the_salt_lies_below_the_rim_and_above_the_floor(self, hero_lib):
        salt = points(built(hero_lib, 'butcher_salting_trough'), {'flour'}, up_only=True)
        assert 0.7 < salt[:, 1].mean() < 0.74 and np.ptp(salt[:, 0]) > 1.1

    def test_the_meat_lies_in_the_salt_under_a_weight(self, hero_lib):
        model = built(hero_lib, 'butcher_salting_trough')
        assert len(points(model, {'meat_raw'})) > 100 and points(model, {'stone_granite'})[:, 1].min() > 0.78

    def test_a_spout_leaves_the_left_end(self, hero_lib):
        wood = points(built(hero_lib, 'butcher_salting_trough'), {'oak_dark'})
        assert wood[:, 0].min() == pytest.approx(-0.75, abs=0.005)


class TestJointRack:
    def test_the_lowest_joint_hangs_at_the_origin(self, hero_lib):
        low, _high = built(hero_lib, 'butcher_joint_rack').bounds()
        assert low[1] == pytest.approx(0.0, abs=0.04)

    def test_four_hooks_hang_from_one_pole_in_front_of_the_boards(self, hero_lib):
        iron = points(built(hero_lib, 'butcher_joint_rack'), {'iron_forged'})
        hooks = iron[(iron[:, 1] < 0.62) & (iron[:, 1] > 0.3)]
        columns = sorted({round(float(x), 1) for x in hooks[:, 0] if abs(x) < 0.55})
        assert len(columns) >= 4
        boards = points(built(hero_lib, 'butcher_joint_rack'), {'oak_weathered'})
        assert boards[:, 2].max() < hooks[:, 2].max()

    def test_a_flitch_of_bacon_hangs_with_a_fat_edge_and_a_rind_back(self, hero_lib):
        model = built(hero_lib, 'butcher_joint_rack')
        rind, fat = points(model, {'rind'}), points(model, {'fat'})
        assert len(rind) > 100 and fat[:, 2].mean() > rind[:, 2].mean() - 0.001 and math.isclose(rind[:, 0].mean(), fat[:, 0].mean(), abs_tol=0.01)
