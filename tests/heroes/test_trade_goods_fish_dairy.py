"""Fish and dairy goods: what each draws and how the stacking ones stack."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import GOODS, goods_in

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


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
    def test_fish_has_at_least_four_goods(self):
        assert len(goods_in('fish')) >= 4

    def test_dairy_has_at_least_five_goods(self):
        assert len(goods_in('dairy')) >= 5

    def test_the_named_goods_are_there(self):
        names = {g.name for g in goods_in('fish')} | {g.name for g in goods_in('dairy')}
        assert {'herring_board', 'trout_basket', 'pike_board', 'smoked_fish_string', 'herring_barrel', 'cheese_wheel', 'cheese_cut', 'cheese_wedge', 'egg_basket', 'butter_board',
                'butter_crock', 'milk_jug', 'milk_pail', 'cheese_cloth'} <= names


class TestFish:
    def test_the_pike_is_longer_than_a_board_s_half(self):
        assert GOODS['pike_board'].size[0] >= 0.8

    def test_the_trout_lie_in_straw_in_a_shallow_basket(self, hero_lib):
        model = built(hero_lib, 'trout_basket')
        used = {p.extras['material'] for p in model.levels[0].primitives}
        assert {'wicker', 'hay'} <= used
        wicker = points(model, {'wicker'})
        assert wicker[:, 1].max() <= 0.09

    def test_the_smoked_fish_hang_in_three_pairs_from_iron_hooks(self, hero_lib):
        model = built(hero_lib, 'smoked_fish_string')
        gold = points(model, {'rind'})
        iron = points(model, {'iron_forged'})
        columns = sorted({round(float(x), 2) for x in gold[:, 0] if abs(gold[gold[:, 0] == x][:, 1].max() - gold[:, 1].max()) < 1.0})
        assert len({round(float(x), 1) for x in iron[:, 0] if iron[iron[:, 0] == x][:, 1].max() > 0.35}) >= 3
        assert gold[:, 0].min() < -0.12 and gold[:, 0].max() > 0.12 and len(columns) >= 6

    def test_the_barrel_is_full_to_a_little_below_the_rim_with_fish_laid_in_rings(self, hero_lib):
        model = built(hero_lib, 'herring_barrel')
        fish = points(model, {'fish_silver', 'fish_dark'}, up_only=True)
        assert 0.54 < fish[:, 1].mean() < 0.6
        assert np.hypot(fish[:, 0], fish[:, 2]).max() > 0.2 and len({round(float(np.arctan2(z, x)), 1) for x, z in zip(fish[:, 0], fish[:, 2], strict=True)}) >= 8


class TestCheese:
    def test_a_wheel_stands_as_high_as_it_is_declared_so_that_wheels_stack(self, hero_lib):
        low, high = built(hero_lib, 'cheese_wheel').bounds()
        assert GOODS['cheese_wheel'].stack == 3 and GOODS['cheese_wheel'].circular
        assert high[1] - low[1] == pytest.approx(GOODS['cheese_wheel'].size[1], abs=0.001)

    def test_a_wheel_is_round_with_a_flat_top(self, hero_lib):
        model = built(hero_lib, 'cheese_wheel')
        top = points(model, {'cheese_rind'}, up_only=True)
        top = top[top[:, 1] > 0.09]
        assert np.ptp(top[:, 1]) < 0.001 and np.hypot(top[:, 0], top[:, 2]).max() > 0.13

    def test_the_cut_wheel_shows_paste_in_the_cut_and_has_its_rind_elsewhere(self, hero_lib):
        model = built(hero_lib, 'cheese_cut')
        paste, rind = points(model, {'cheese_paste'}), points(model, {'cheese_rind'})
        assert len(paste) >= 8 and paste[:, 2].min() > 0.0
        assert rind[:, 2].min() < -0.14 and rind[:, 2].max() > 0.1

    def test_the_cut_leaves_a_wedge_missing_at_the_front(self, hero_lib):
        rind = points(built(hero_lib, 'cheese_cut'), {'cheese_rind'})
        front = rind[(rind[:, 2] > 0.1) & (np.abs(rind[:, 0]) < 0.05)]
        assert len(front) == 0

    def test_the_wedge_has_two_cut_faces_meeting_at_a_point(self, hero_lib):
        paste = points(built(hero_lib, 'cheese_wedge'), {'cheese_paste'})
        assert len(paste) >= 8 and np.ptp(paste[:, 0]) > 0.13 and np.ptp(paste[:, 2]) > 0.1

    def test_the_cloth_is_gathered_to_a_neck_tied_with_cord(self, hero_lib):
        model = built(hero_lib, 'cheese_cloth')
        cloth, cord = points(model, {'cloth_linen'}), points(model, {'hemp'})
        neck = np.hypot(cloth[:, 0], cloth[:, 2])[(cloth[:, 1] > 0.088) & (cloth[:, 1] < 0.096)]
        assert neck.max() < 0.03 and np.hypot(cloth[:, 0], cloth[:, 2]).max() > 0.07 and len(cord) > 20


class TestEggsButterMilk:
    def test_the_eggs_are_brown_and_cream_and_lie_below_the_handle(self, hero_lib):
        model = built(hero_lib, 'egg_basket')
        brown, cream = points(model, {'egg_brown'}), points(model, {'egg_cream'})
        assert len(brown) > 50 and len(cream) > 100 and max(brown[:, 1].max(), cream[:, 1].max()) < 0.12

    def test_the_basket_has_a_bow_handle_over_the_eggs(self, hero_lib):
        wicker = points(built(hero_lib, 'egg_basket'), {'wicker'})
        assert wicker[:, 1].max() > 0.2

    def test_three_pats_of_butter_carry_a_stamp(self, hero_lib):
        model = built(hero_lib, 'butter_board')
        butter, stamp = points(model, {'tallow'}), points(model, {'beeswax'})
        assert len({round(float(x), 1) for x in butter[:, 0]}) >= 3 and len(stamp) >= 30

    def test_the_crock_s_lid_leans_on_it_and_the_butter_is_below_the_rim(self, hero_lib):
        model = built(hero_lib, 'butter_crock')
        crock, butter, lid = points(model, {'glaze_brown'}), points(model, {'tallow'}), points(model, {'oak_mid', 'oak_dark'})
        assert butter[:, 1].max() < crock[:, 1].max() and lid[:, 2].mean() > crock[:, 2].mean() and lid[:, 1].min() == pytest.approx(0.0, abs=0.003)

    def test_the_jug_has_a_handle_on_one_side_only(self, hero_lib):
        glaze = points(built(hero_lib, 'milk_jug'), {'glaze_green'})
        body_edge = 0.075 - 0.02
        assert glaze[:, 0].max() > body_edge + 0.03 and glaze[:, 0].min() == pytest.approx(-0.095, abs=0.003)

    def test_the_pail_is_full_of_milk_with_a_bail_over_it(self, hero_lib):
        model = built(hero_lib, 'milk_pail')
        milk, iron = points(model, {'glaze_white'}), points(model, {'iron_forged'})
        assert 0.15 < milk[:, 1].mean() < 0.17 and iron[:, 1].max() > 0.3 and np.ptp(iron[:, 0]) > 0.2
