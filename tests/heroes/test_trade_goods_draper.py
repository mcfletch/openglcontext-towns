"""The draper's goods: bolts and folded cloth in many dyes, thread, yarn, shears, a fleece basket, a rug and a hat."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import GOODS, goods_in
from openglcontext_towns.heroes.trades.goods import scatter_goods
from openglcontext_towns.rng import Stream

BOLTS = ['bolt_madder', 'bolt_woad', 'bolt_lincoln_green', 'bolt_weld', 'bolt_undyed_wool', 'bolt_stripe', 'bolt_check']
STACKS = ['cloth_stack_woad', 'cloth_stack_russet', 'cloth_stack_linen', 'cloth_stack_green']
_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


def points(model, material=None, level=0):
    """The vertices of a model's level, all of them or those drawn in ``material``."""
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


def used(model):
    return {p.extras['material'] for p in model.levels[0].primitives}


class TestRegistry:
    def test_the_draper_sells_at_least_eight_goods(self):
        assert len(goods_in('draper')) >= 8

    def test_the_draper_sells_cloth_thread_and_tools(self):
        names = {g.name for g in goods_in('draper')}
        assert set(BOLTS) | set(STACKS) | {'thread_tray', 'shears', 'yarn_ball_woad', 'rug_roll', 'hat_wool'} <= names


class TestBolts:
    def test_each_bolt_is_a_different_cloth(self, hero_lib):
        cloths = [{m for m in used(built(hero_lib, n)) if m.startswith('cloth_')} for n in BOLTS]
        assert all(len(c) == 1 for c in cloths) and len(set.union(*cloths)) == len(BOLTS)

    def test_a_bolt_is_wound_on_a_board_with_a_tie_and_a_lead_seal(self, hero_lib):
        assert {'oak_mid', 'hemp', 'lead'} <= used(built(hero_lib, 'bolt_woad'))

    @pytest.mark.parametrize('name', BOLTS)
    def test_a_bolt_lies_on_its_side_longer_than_it_is_deep(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        assert (high - low)[0] > 2 * (high - low)[1] and (high - low)[0] > (high - low)[2]

    @pytest.mark.parametrize('name', BOLTS)
    def test_two_bolts_stand_one_on_the_other(self, name):
        assert GOODS[name].stack == 2


class TestFoldedCloth:
    @pytest.mark.parametrize('name', STACKS)
    def test_a_stack_is_three_to_a_pile(self, hero_lib, name):
        assert GOODS[name].stack == 3 and points(built(hero_lib, name))[:, 1].max() == pytest.approx(0.09, abs=0.003)

    @pytest.mark.parametrize('name', STACKS)
    def test_a_stack_is_one_cloth_with_a_scalloped_front(self, hero_lib, name):
        cloud = points(built(hero_lib, name))
        front = cloud[cloud[:, 2] > cloud[:, 2].max() - 0.03]
        assert len(used(built(hero_lib, name))) == 1 and np.ptp(front[:, 1]) > 0.05 and len(np.unique(np.round(front[:, 1], 3))) >= 4

    def test_the_patterned_folds_use_the_patterned_cloths(self, hero_lib):
        assert used(built(hero_lib, 'cloth_fold_check')) == {'cloth_check_blue'}
        assert used(built(hero_lib, 'cloth_fold_stripe')) == {'cloth_stripe_ochre'}


class TestThreadAndYarn:
    def test_the_tray_holds_four_spools_of_different_threads(self, hero_lib):
        threads = {m for m in used(built(hero_lib, 'thread_tray')) if m.startswith('cloth_fine_')}
        assert len(threads) == 4

    def test_the_spools_stand_up_out_of_the_tray(self, hero_lib):
        model = built(hero_lib, 'thread_tray')
        tray = points(model, 'oak_dark')[:, 1].max()
        assert points(model, 'cloth_fine_madder')[:, 1].max() > tray + 0.02

    @pytest.mark.parametrize('name', ['wool_skein_madder', 'wool_skein_woad'])
    def test_a_skein_is_twisted_and_tied_in_hemp(self, hero_lib, name):
        model = built(hero_lib, name)
        assert 'hemp' in used(model) and points(model, 'hemp')[:, 1].max() < 0.05

    @pytest.mark.parametrize('name', ['yarn_ball_woad', 'yarn_ball_madder', 'yarn_ball_wool'])
    def test_a_yarn_ball_is_round_and_circular_in_plan(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        assert GOODS[name].circular and (high - low)[1] > 0.09 and (high - low)[1] < 0.11

    def test_the_ribbon_rolls_are_five_colours_on_a_board(self, hero_lib):
        rolls = {m for m in used(built(hero_lib, 'ribbon_rolls')) if m.startswith('cloth_fine_')}
        assert len(rolls) == 5 and 'oak_mid' in used(built(hero_lib, 'ribbon_rolls'))


class TestTools:
    def test_the_shears_are_steel_with_brass_and_lie_flat(self, hero_lib):
        model = built(hero_lib, 'shears')
        low, high = model.bounds()
        assert {'steel_blued', 'steel_bright', 'brass'} == used(model) and (high - low)[1] < 0.02 and (high - low)[0] == pytest.approx(0.244, abs=0.01)

    def test_the_shears_are_two_blades_crossing_at_a_pivot(self, hero_lib):
        steel = points(built(hero_lib, 'shears'), 'steel_blued')
        assert steel[:, 2].min() < -0.02 and steel[:, 2].max() > 0.02


class TestOtherGoods:
    def test_the_fleece_basket_is_wicker_with_fleece_heaped_above_the_rim(self, hero_lib):
        model = built(hero_lib, 'fleece_basket')
        assert used(model) == {'wicker', 'linen'} and points(model, 'linen')[:, 1].max() > 0.3

    def test_the_rug_is_rolled_and_tied_with_its_spiral_showing_at_the_ends(self, hero_lib):
        model = built(hero_lib, 'rug_roll')
        low, high = model.bounds()
        assert 'hemp' in used(model) and (high - low)[0] > 2.5 * (high - low)[1]

    def test_the_hat_has_a_brim_and_a_brass_buckle(self, hero_lib):
        model = built(hero_lib, 'hat_wool')
        assert {'cloth_russet', 'brass', 'leather'} <= used(model)

    def test_the_belt_is_a_flat_coil_of_leather(self, hero_lib):
        low, high = built(hero_lib, 'belt_coil').bounds()
        assert (high - low)[1] < 0.06 and (high - low)[0] > 0.2

    def test_the_flax_hank_is_a_bundle_of_strands_tied_either_side_of_the_middle(self, hero_lib):
        model = built(hero_lib, 'flax_hank')
        ties = points(model, 'hemp')[:, 0]
        assert used(model) == {'hay', 'hemp'} and (ties < -0.05).any() and (ties > 0.05).any() and not (np.abs(ties) < 0.05).any()
        assert np.ptp(points(model, 'hay')[:, 0]) > 0.3


class TestScatter:
    def test_a_counter_of_cloth_is_laid_within_its_rectangle(self):
        rect = (0.0, 0.0, 1.6, 0.7)
        placed = scatter_goods('draper', rect, Stream('draper', 3), 0.5)
        assert len(placed) >= 3
        for p in placed:
            assert rect[0] <= p.x <= rect[2] and rect[1] <= p.z <= rect[3] and p.name in GOODS and GOODS[p.name].category == 'draper'

    def test_the_same_stream_lays_the_same_goods(self):
        rect = (0.0, 0.0, 1.6, 0.7)
        assert scatter_goods('draper', rect, Stream('draper', 3), 0.5) == scatter_goods('draper', rect, Stream('draper', 3), 0.5)
