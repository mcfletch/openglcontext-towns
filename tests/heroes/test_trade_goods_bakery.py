"""The bakery's goods: the shapes that make each one what it is, the cloth over the rolls, and what can stand on what."""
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


NEW = ['loaf_cob', 'loaf_rye', 'pretzel', 'bun_tray', 'pie', 'honey_cake', 'flour_sack', 'wheat_sheaf']


class TestRange:
    def test_the_bakery_sells_at_least_thirteen_goods(self):
        assert len(goods_in('bakery')) >= 13 and set(NEW) <= {g.name for g in goods_in('bakery')}

    def test_the_original_five_remain(self):
        assert {'loaf_round', 'loaf_long', 'loaf_plait', 'loaf_flat', 'rolls_basket'} <= set(GOODS)


class TestLoaves:
    def test_the_cob_wears_a_cap_of_flour_over_its_crown(self, hero_lib):
        model = built(hero_lib, 'loaf_cob')
        flour = points(model, 'dust')
        crust = points(model, 'bread_crust')
        assert flour[:, 1].min() > crust[:, 1].max() * 0.5 and flour[:, 1].max() >= crust[:, 1].max() - 0.001
        assert np.ptp(flour[:, 0]) < np.ptp(crust[:, 0]) * 0.9

    def test_the_rye_loaf_is_darker_crust_with_three_slashes(self, hero_lib):
        model = built(hero_lib, 'loaf_rye')
        slashes = points(model, 'crumb')
        assert len(points(model, 'crust_dark')) and 'bread_crust' not in {p.extras['material'] for p in model.levels[0].primitives}
        assert len(np.unique(np.round(slashes[:, 0], 2))) >= 6 and np.ptp(slashes[:, 0]) > 0.08

    def test_the_pretzel_crosses_itself_so_it_is_higher_than_one_rope(self, hero_lib):
        model = built(hero_lib, 'pretzel')
        rope = points(model, 'bread_crust')
        assert rope[:, 1].max() > 2.5 * 0.0125 and rope[:, 1].min() >= 0.0

    def test_the_pretzel_is_salted(self, hero_lib):
        salt = points(built(hero_lib, 'pretzel'), 'flour')
        assert len(salt) > 50


class TestTrayAndCake:
    def test_the_tray_holds_twelve_buns_in_a_grid(self, hero_lib):
        buns = points(built(hero_lib, 'bun_tray'), 'bread_crust')
        assert clusters(buns[buns[:, 1] > 0.05], 0.03) == 12

    def test_the_tray_has_a_raised_rim_all_round(self, hero_lib):
        wood = points(built(hero_lib, 'bun_tray'), 'oak_dark')
        assert wood[:, 1].max() == pytest.approx(0.034, abs=0.002)
        assert wood[:, 0].min() < -0.19 and wood[:, 0].max() > 0.19 and wood[:, 2].min() < -0.14 and wood[:, 2].max() > 0.14

    def test_the_honey_cake_is_glazed_on_top_with_almonds(self, hero_lib):
        model = built(hero_lib, 'honey_cake')
        assert points(model, 'honey')[:, 1].min() > 0.03
        almonds = points(model, 'bone')
        assert clusters(almonds, 0.01) >= 8 and almonds[:, 1].min() > 0.045

    def test_the_honey_cakes_can_be_stacked_three_high_within_a_hand(self):
        assert GOODS['honey_cake'].stack == 3 and 3 * GOODS['honey_cake'].size[1] < 0.25


class TestPieAndFlour:
    def test_the_dish_rim_stands_out_beyond_the_crimped_lid(self, hero_lib):
        model = built(hero_lib, 'pie')
        dish = points(model, 'terracotta')
        lid = points(model, 'bread_crust')
        assert np.hypot(dish[:, 0], dish[:, 2]).max() > np.hypot(lid[:, 0], lid[:, 2]).max() + 0.005

    def test_the_lid_has_a_steam_hole_at_the_crown(self, hero_lib):
        hole = points(built(hero_lib, 'pie'), 'soot')
        assert len(hole) and np.hypot(hole[:, 0], hole[:, 2]).max() < 0.02 and hole[:, 1].min() > 0.07

    def test_the_flour_sack_is_heaped_and_has_a_scoop_in_it(self, hero_lib):
        model = built(hero_lib, 'flour_sack')
        flour, scoop = points(model, 'dust'), points(model, 'oak_mid')
        assert len(flour) and scoop[:, 1].min() >= flour[:, 1].max() - 0.03 and scoop[:, 1].min() > 0.28

    def test_the_sack_mouth_is_rolled_into_a_cuff(self, hero_lib):
        cuff = points(built(hero_lib, 'flour_sack'), 'burlap_fine')
        assert cuff[:, 1].max() > 0.3


class TestWheatSheaf:
    def test_the_sheaf_is_tied_a_third_of_the_way_up(self, hero_lib):
        band = points(built(hero_lib, 'wheat_sheaf'), 'hemp')
        assert band[:, 1].min() > 0.13 and band[:, 1].max() < 0.17
        assert np.hypot(band[:, 0], band[:, 2]).max() < 0.04

    def test_the_ears_fan_out_far_beyond_the_tie(self, hero_lib):
        wheat = points(built(hero_lib, 'wheat_sheaf'), 'wheat')
        head = wheat[wheat[:, 1] > 0.3]
        assert np.hypot(head[:, 0], head[:, 2]).max() > 3 * 0.0255 and head[:, 1].max() > 0.38

    def test_the_stalks_stand_on_the_surface(self, hero_lib):
        assert points(built(hero_lib, 'wheat_sheaf'), 'wheat')[:, 1].min() == pytest.approx(0.0, abs=0.005)


class TestRollsBasket:
    def test_the_cloth_is_not_a_flat_triangle(self, hero_lib):
        cloth = points(built(hero_lib, 'rolls_basket'), 'cloth_fine_linen')
        assert len(np.unique(np.round(cloth[:, 1], 3))) > 20 and len(cloth) > 100

    def test_the_cloth_lies_over_the_rolls_and_the_rim_and_hangs_outside(self, hero_lib):
        cloth = points(built(hero_lib, 'rolls_basket'), 'cloth_fine_linen')
        radius = np.hypot(cloth[:, 0], cloth[:, 2])
        assert cloth[:, 1].max() > 0.11 and cloth[:, 1].min() < 0.07
        assert radius[cloth[:, 1] < 0.07].min() > 0.14

    def test_the_cloth_covers_only_one_side_and_the_other_rolls_show(self, hero_lib):
        model = built(hero_lib, 'rolls_basket')
        cloth, rolls = points(model, 'cloth_fine_linen'), points(model, 'bread_crust')
        assert cloth[:, 2].min() > -0.1 and rolls[:, 2].min() < -0.05 and clusters(rolls[rolls[:, 1] > 0.08], 0.03) >= 4

    def test_the_cloth_rests_above_the_rolls_it_covers(self, hero_lib):
        cloth = points(built(hero_lib, 'rolls_basket'), 'cloth_fine_linen')
        inside = cloth[np.hypot(cloth[:, 0], cloth[:, 2]) < 0.1]
        assert inside[:, 1].min() > 0.08
