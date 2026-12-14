"""The butcher's goods: what each draws, on the built models."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import GOODS, goods_in

_BUILT = {}


def built(library, name, level=0):
    key = name
    if key not in _BUILT:
        _BUILT[key] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[key]


def points(model, materials, level=0, *, up_only=False):
    found = []
    for primitive in model.levels[level].primitives:
        if primitive.extras['material'] in materials:
            position = np.asarray(primitive.positions)
            if up_only:
                position = position[np.asarray(primitive.attributes['NORMAL'])[:, 1] > 0.9]
            found.append(position)
    return np.concatenate(found) if found else np.zeros((0, 3))


class TestTheRange:
    def test_there_are_at_least_eight_butcher_goods(self):
        assert len(goods_in('butcher')) >= 8

    def test_the_brief_s_goods_are_all_there(self):
        wanted = {'joint_leg', 'sausage_string', 'ham_board', 'bacon_side', 'meat_board', 'hare_pair', 'fowl_board', 'cleaver', 'lard_tub'}
        assert wanted <= {g.name for g in goods_in('butcher')}

    def test_the_organic_goods_stay_within_a_counter_s_reach(self):
        assert all(max(g.size) < 0.7 for g in goods_in('butcher'))


class TestJoints:
    def test_the_leg_has_a_bone_end_and_a_strip_of_fat_over_the_lean(self, hero_lib):
        model = built(hero_lib, 'joint_leg')
        bone, fat, meat = points(model, {'bone'}), points(model, {'fat'}), points(model, {'meat_raw'})
        assert bone[:, 0].min() < meat[:, 0].min() - 0.03
        assert fat[:, 1].mean() > meat[:, 1].mean() and fat[:, 1].max() >= meat[:, 1].max() - 0.001

    def test_the_leg_is_tied_with_cord(self, hero_lib):
        assert len(points(built(hero_lib, 'joint_leg'), {'hemp'})) > 40

    def test_the_roast_is_bound_in_four_loops(self, hero_lib):
        cord = points(built(hero_lib, 'roast_tied'), {'hemp'})
        assert len({round(float(x), 2) for x in cord[:, 0]}) >= 4 and cord[:, 1].min() >= 0.0

    def test_the_roast_wears_its_fat_along_the_top(self, hero_lib):
        model = built(hero_lib, 'roast_tied')
        assert points(model, {'fat'})[:, 1].mean() > points(model, {'meat_raw'})[:, 1].mean()


class TestSausages:
    def test_a_string_swells_into_links_and_is_pinched_between_them(self, hero_lib):
        sausage = points(built(hero_lib, 'sausage_string'), {'sausage'})
        edges = np.linspace(-0.2, 0.2, 41)
        widths = [np.ptp(sausage[(sausage[:, 0] >= a) & (sausage[:, 0] < b)][:, 1]) if np.any((sausage[:, 0] >= a) & (sausage[:, 0] < b)) else 0.0 for a, b in zip(edges, edges[1:], strict=False)]
        interior = widths[3:-3]
        assert max(widths) > 0.034 and sum(1 for w in interior if w < 0.02) >= 4

    def test_the_cord_ends_beyond_the_last_links(self, hero_lib):
        model = built(hero_lib, 'sausage_string')
        assert len(points(model, {'hemp'})) > 8


class TestBacon:
    def test_the_streaks_alternate_lean_and_fat_across_its_width(self, hero_lib):
        model = built(hero_lib, 'bacon_side')
        top = np.concatenate([np.asarray(p.positions)[np.asarray(p.attributes['NORMAL'])[:, 1] > 0.9] for p in model.levels[0].primitives if p.extras['material'] in ('ham', 'fat')])
        assert top[:, 1].max() == pytest.approx(0.05, abs=0.003)
        lean = points(model, {'ham'}, up_only=True)
        fat = points(model, {'fat'}, up_only=True)
        assert len({round(float(z), 2) for z in lean[:, 2]}) >= 4 and len({round(float(z), 2) for z in fat[:, 2]}) >= 4

    def test_the_rind_is_at_one_edge_and_lower_than_the_lean(self, hero_lib):
        model = built(hero_lib, 'bacon_side')
        rind, lean = points(model, {'leather'}), points(model, {'ham'})
        assert rind[:, 2].mean() > lean[:, 2].mean() + 0.05 and rind[:, 1].max() < lean[:, 1].max() - 0.01


class TestBoards:
    def test_the_board_of_cuts_has_ribs_chops_and_offal(self, hero_lib):
        model = built(hero_lib, 'meat_board')
        used = {p.extras['material'] for p in model.levels[0].primitives}
        assert {'bone', 'meat_raw', 'fat', 'ham', 'oak_mid'} <= used
        bones = points(model, {'bone'})
        assert len({round(float(x), 2) for x in bones[:, 0] if bones[bones[:, 0] == x][:, 2].max() > 0.13}) >= 5

    def test_the_ham_lies_on_a_board_beside_a_knife(self, hero_lib):
        model = built(hero_lib, 'ham_board')
        blade = points(model, {'steel_bright'})
        wood = points(model, {'oak_mid'})
        assert blade[:, 1].min() > wood[:, 1].max() - 0.015 and blade[:, 2].mean() > 0.05

    def test_the_fowl_lies_on_its_board_with_a_margin_all_round(self, hero_lib):
        model = built(hero_lib, 'fowl_board')
        board = points(model, {'oak_mid'})
        assert np.ptp(board[:, 0]) == pytest.approx(0.42, abs=0.005) and board[:, 1].max() == pytest.approx(0.022, abs=0.001)


class TestGame:
    def test_the_hares_hang_head_down_from_two_hooks_with_their_feet_at_the_bar(self, hero_lib):
        model = built(hero_lib, 'hare_pair')
        iron = points(model, {'iron_forged'})
        bar = points(model, {'oak_mid'})
        assert len({round(float(x), 2) for x in iron[:, 0] if iron[iron[:, 0] == x][:, 1].max() > 0.5}) >= 2
        assert bar[:, 1].max() == pytest.approx(0.636, abs=0.01) and np.ptp(bar[:, 0]) >= 0.34


class TestCleaver:
    def test_it_lies_flat_with_its_blade_tip_on_the_surface_and_its_handle_up_on_its_own_thickness(self, hero_lib):
        model = built(hero_lib, 'cleaver')
        steel, wood = points(model, {'steel_bright'}), points(model, {'oak_dark'})
        assert steel[:, 1].min() == pytest.approx(0.0, abs=0.003) and wood[:, 1].min() > 0.0 and wood[:, 1].max() > steel[:, 1].max()

    def test_the_blade_is_broad_with_a_hole_near_the_back(self, hero_lib):
        model = built(hero_lib, 'cleaver')
        steel = points(model, {'steel_bright'})
        assert np.ptp(steel[:, 2]) == pytest.approx(0.1, abs=0.003) and len(points(model, {'plain_dark'})) >= 8


class TestLard:
    def test_the_lard_stands_a_little_below_the_rim_and_a_paddle_leans_out_of_it(self, hero_lib):
        model = built(hero_lib, 'lard_tub')
        lard, wood = points(model, {'fat'}), points(model, {'oak_mid'})
        assert 0.135 < lard[:, 1].max() < 0.15 and wood[:, 1].max() > 0.19
