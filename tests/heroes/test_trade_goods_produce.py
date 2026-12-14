"""The produce goods: each fruit or vegetable is drawn in its own material, piles heap above their containers and the roots lie where they are put."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import GOODS, goods_in

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


def points(model, *materials, level=0):
    """The vertices of ``model`` at ``level`` drawn in ``materials`` (all of them when none are named)."""
    found = [np.asarray(p.positions) for p in model.levels[level].primitives if not materials or p.extras['material'] in materials]
    return np.concatenate(found) if found else np.zeros((0, 3))


def clusters(vertices, radius):
    """How many groups of vertices lie more than ``radius`` from each other in x and z."""
    centres = []
    for x, z in vertices[:, [0, 2]]:
        if all(np.hypot(x - cx, z - cz) > radius for cx, cz in centres):
            centres.append((x, z))
    return len(centres)


def materials_of(model):
    return {p.extras['material'] for p in model.levels[0].primitives}


class TestRange:
    def test_the_stall_sells_at_least_ten_produce_goods(self):
        assert len(goods_in('produce')) >= 10

    def test_the_goods_the_stall_is_asked_for_are_there(self):
        names = {g.name for g in goods_in('produce')}
        assert {'basket_apples_red', 'basket_apples_green', 'crate_onions', 'sack_onions', 'onion_plait', 'crate_cabbages', 'cabbage_heap', 'basket_roots',
                'basket_veg_mixed', 'crate_pears'} <= names


class TestApples:
    def test_the_red_basket_is_red_and_the_green_one_green(self, hero_lib):
        red, green = materials_of(built(hero_lib, 'basket_apples_red')), materials_of(built(hero_lib, 'basket_apples_green'))
        assert 'apple_red' in red and 'apple_green' not in red and 'apple_green' in green and 'apple_red' not in green

    def test_the_apples_have_stalks_and_stand_proud_of_the_rim(self, hero_lib):
        model = built(hero_lib, 'basket_apples_red')
        apples, stalks = points(model, 'apple_red'), points(model, 'oak_dark')
        assert apples[:, 1].max() > 0.17 and stalks[:, 1].max() > apples[:, 1].max() - 0.01

    def test_the_bow_handle_rises_over_the_apples(self, hero_lib):
        model = built(hero_lib, 'basket_apples_green')
        wicker = points(model, 'wicker')
        assert wicker[:, 1].max() > points(model, 'apple_green')[:, 1].max() + 0.05

    def test_nine_apples_show_on_top(self, hero_lib):
        stalks = points(built(hero_lib, 'basket_apples_red'), 'oak_dark')
        assert clusters(stalks, 0.025) == 9


class TestCrates:
    @pytest.mark.parametrize(('name', 'produce'), [('crate_onions', 'onion_skin'), ('crate_cabbages', 'cabbage'), ('crate_pears', 'pear')])
    def test_the_produce_heaps_above_the_rim_of_the_crate(self, hero_lib, name, produce):
        model = built(hero_lib, name)
        assert points(model, produce)[:, 1].max() > 0.2 + 0.02 and points(model, 'oak_weathered')[:, 1].max() <= 0.2 + 0.005

    def test_the_onions_are_brown_with_a_few_red(self, hero_lib):
        used = materials_of(built(hero_lib, 'crate_onions'))
        assert {'onion_skin', 'onion_red'} <= used

    def test_the_pears_are_set_with_stalks_up(self, hero_lib):
        model = built(hero_lib, 'crate_pears')
        posts_end = 0.2
        stalks = points(model, 'oak_dark')
        stalks = stalks[stalks[:, 1] > posts_end + 0.005]
        pears = points(model, 'pear')
        assert len(stalks) and stalks[:, 1].max() > pears[:, 1].max() and stalks[:, 1].min() > 0.2

    def test_the_cabbage_crate_holds_five_heads(self, hero_lib):
        heads = points(built(hero_lib, 'crate_cabbages'), 'cabbage')
        top = heads[heads[:, 1] > 0.24]
        assert len({(round(float(x), 1), round(float(z), 1)) for x, z in top[:, [0, 2]]}) >= 5


class TestCabbageHeap:
    def test_two_cabbages_ride_on_five(self, hero_lib):
        heads = points(built(hero_lib, 'cabbage_heap'), 'cabbage')
        assert heads[:, 1].max() > 0.26 and heads[heads[:, 1] < 0.1].shape[0] > 0
        top = heads[heads[:, 1] > 0.2]
        assert np.hypot(top[:, 0], top[:, 2]).max() < 0.15

    def test_it_stands_on_no_container(self, hero_lib):
        assert materials_of(built(hero_lib, 'cabbage_heap')) == {'cabbage'}


class TestRoots:
    def test_the_basket_holds_purple_and_white_turnips_and_carrots(self, hero_lib):
        used = materials_of(built(hero_lib, 'basket_roots'))
        assert {'turnip_white', 'turnip_purple', 'carrot', 'greens'} <= used

    def test_the_carrots_lie_across_the_turnips_and_reach_the_rim(self, hero_lib):
        model = built(hero_lib, 'basket_roots')
        carrots = points(model, 'carrot')
        assert np.hypot(carrots[:, 0], carrots[:, 2]).max() > 0.1 and carrots[:, 1].min() > 0.08

    def test_the_mixed_basket_has_every_kind_of_vegetable(self, hero_lib):
        used = materials_of(built(hero_lib, 'basket_veg_mixed'))
        assert {'cabbage', 'turnip_purple', 'turnip_white', 'onion_skin', 'onion_red', 'carrot', 'greens'} <= used


class TestOnions:
    def test_the_sack_has_onions_heaped_above_its_mouth(self, hero_lib):
        model = built(hero_lib, 'sack_onions')
        assert points(model, 'onion_skin')[:, 1].max() > 0.3 and points(model, 'burlap_fine')[:, 1].max() < 0.32

    def test_the_plait_winds_its_onions_round_a_rope(self, hero_lib):
        model = built(hero_lib, 'onion_plait')
        bulbs = points(model, 'onion_skin', 'onion_red')
        angle = np.arctan2(bulbs[:, 2], bulbs[:, 0])
        assert len(np.unique(np.floor((angle + np.pi) / (np.pi / 4)))) >= 7
        assert points(model, 'hemp')[:, 1].max() > 0.44 and bulbs[:, 1].max() < points(model, 'hemp')[:, 1].max()

    def test_the_plait_is_hung_with_bulbs_from_the_foot_to_the_head(self, hero_lib):
        bulbs = points(built(hero_lib, 'onion_plait'), 'onion_skin', 'onion_red')
        assert bulbs[:, 1].min() == pytest.approx(0.0, abs=0.005) and bulbs[:, 1].max() > 0.33
