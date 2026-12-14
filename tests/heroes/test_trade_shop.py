"""The props every shop shares: counters, display shelves, a sign bracket, a till, stock and a shutter counter."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import shop

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def points(model, material=None, level=0):
    """The vertices of a model's level, all of them or those drawn in ``material``."""
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


class TestRegistry:
    def test_there_are_at_least_seven_props_named_for_the_shop(self):
        assert len(shop.PIECES) >= 7 and all(name.startswith('shop_') and name in FURNISHINGS for name in shop.PIECES)

    @pytest.mark.parametrize('name', shop.PIECES)
    def test_the_coarser_levels_are_at_most_two_thirds_then_under_a_hundred(self, hero_lib, name):
        model = built(hero_lib, name)
        assert model.triangles(1) <= 0.65 * model.triangles(0) and model.triangles(2) < 100, [model.triangles(k) for k in range(3)]

    def test_nothing_in_the_shop_hangs_clear_of_the_floor(self):
        assert shop.HANGING == {}


class TestCounters:
    @pytest.mark.parametrize('name', ['shop_counter', 'shop_counter_long'])
    def test_the_top_is_level_at_a_serving_height(self, hero_lib, name):
        top = points(built(hero_lib, name), 'oak_mid')
        assert top[:, 1].max() == pytest.approx(0.95, abs=0.003)

    def test_the_long_counter_is_longer_by_more_than_a_metre(self, hero_lib):
        short, long = (np.ptp(points(built(hero_lib, n))[:, 0]) for n in ('shop_counter', 'shop_counter_long'))
        assert long - short > 1.0

    def test_the_counter_has_a_hatch_seam_across_its_top(self, hero_lib):
        top = points(built(hero_lib, 'shop_counter'), 'oak_mid')
        top = top[np.abs(top[:, 1] - 0.95) < 0.002]
        assert (top[:, 0] < 0.18).any() and (top[:, 0] > 0.2).any() and not ((top[:, 0] > 0.178) & (top[:, 0] < 0.202)).any()

    def test_the_hatch_hangs_on_forged_iron_hinges(self, hero_lib):
        hinges = points(built(hero_lib, 'shop_counter'), 'iron_forged')
        assert hinges[:, 0].min() > 0.2 and hinges[:, 1].min() > 0.9

    def test_the_long_counter_top_is_one_slab(self, hero_lib):
        top = points(built(hero_lib, 'shop_counter_long'), 'oak_mid')
        top = top[np.abs(top[:, 1] - 0.95) < 0.002]
        assert not (np.abs(top[:, 0]) < 1.2).any()


class TestDisplayShelves:
    @pytest.mark.parametrize(('name', 'count'), [('shop_shelves_3', 3), ('shop_shelves_4', 4)])
    def test_there_is_a_bare_shelf_for_each_board(self, name, count):
        assert len(shop.SHELVES[name]) == count

    @pytest.mark.parametrize('name', ['shop_shelves_3', 'shop_shelves_4'])
    def test_each_shelf_is_a_board_with_nothing_on_it(self, hero_lib, name):
        cloud = points(built(hero_lib, name))
        for y, x0, z0, x1, z1 in shop.SHELVES[name]:
            inside = (cloud[:, 0] > x0) & (cloud[:, 0] < x1) & (cloud[:, 2] > z0) & (cloud[:, 2] < z1)
            beside = (cloud[:, 0] > x0 - 0.05) & (cloud[:, 0] < x1 + 0.05) & (cloud[:, 2] > z0 - 0.05) & (cloud[:, 2] < z1 + 0.05)
            on_board = cloud[beside & (np.abs(cloud[:, 1] - y) < 0.003)]
            assert len(on_board) >= 4 and on_board[:, 0].min() <= x0 and on_board[:, 0].max() >= x1, (name, y)
            assert not (inside & (cloud[:, 1] > y + 0.01) & (cloud[:, 1] < y + 0.3)).any(), (name, y)

    @pytest.mark.parametrize('name', ['shop_shelves_3', 'shop_shelves_4'])
    def test_the_boards_are_one_goods_height_apart_at_least(self, name):
        ys = [r[0] for r in shop.SHELVES[name]]
        assert min(b - a for a, b in zip(ys, ys[1:], strict=False)) >= 0.4

    @pytest.mark.parametrize('name', ['shop_shelves_3', 'shop_shelves_4'])
    def test_the_boards_lie_inside_the_unit_and_in_front_of_its_back(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        for _y, x0, z0, x1, z1 in shop.SHELVES[name]:
            assert low[0] <= x0 and x1 <= high[0] and low[2] < z0 and z1 <= high[2]

    def test_the_four_board_unit_is_taller(self, hero_lib):
        three, four = (built(hero_lib, n).bounds()[1][1] for n in ('shop_shelves_3', 'shop_shelves_4'))
        assert four - three > 0.4


class TestSignBracket:
    def test_it_stands_a_person_and_a_half_with_its_arm_above_the_door(self, hero_lib):
        model = built(hero_lib, 'shop_sign_bracket')
        low, high = model.bounds()
        assert low[1] == pytest.approx(0.0, abs=0.003) and high[1] == pytest.approx(2.6, abs=0.01)
        assert points(model, 'iron_forged')[:, 1].max() > 2.4

    def test_the_board_hangs_from_the_arm_clear_of_the_ground(self, hero_lib):
        board = points(built(hero_lib, 'shop_sign_bracket'), 'oak_weathered')
        assert board[:, 1].min() >= 1.85 and board[:, 1].max() < 2.42 and board[:, 2].min() > -0.03


class TestTill:
    def test_it_is_a_small_strongbox_with_coins_in_it(self, hero_lib):
        model = built(hero_lib, 'shop_till')
        low, high = model.bounds()
        assert np.ptp([low[0], high[0]]) < 0.6 and high[1] < 0.4
        assert {'iron_forged', 'brass', 'gold', 'pewter'} <= {p.extras['material'] for p in model.levels[0].primitives}


class TestStock:
    def test_there_is_a_keg_lying_on_a_crate_stack(self, hero_lib):
        model = built(hero_lib, 'shop_stock')
        assert points(model, 'iron')[:, 1].max() > 0.95 and points(model, 'oak_weathered')[:, 1].max() == pytest.approx(0.82, abs=0.02)

    def test_a_sack_stands_on_the_floor_beside_the_barrels(self, hero_lib):
        sack = points(built(hero_lib, 'shop_stock'), 'cloth_fine_undyed_wool')
        assert sack[:, 1].min() == pytest.approx(0.0, abs=0.003) and sack[:, 2].min() > 0.1


class TestShutterCounter:
    def test_the_lower_flap_lies_level_at_a_counter_height(self, hero_lib):
        flap = points(built(hero_lib, 'shop_shutter_counter'), 'oak_mid')
        flap = flap[flap[:, 1] < 1.1]
        assert flap[:, 1].min() == pytest.approx(0.97, abs=0.01) and np.ptp(flap[:, 0]) == pytest.approx(1.5, abs=0.02)

    def test_the_awning_is_the_highest_part_and_leans_out_over_the_street(self, hero_lib):
        awning = points(built(hero_lib, 'shop_shutter_counter'), 'oak_mid')
        awning = awning[awning[:, 1] > 2.3]
        assert awning[:, 1].max() > 2.4 and awning[:, 2].max() > 0.4

    def test_the_opening_between_the_jambs_is_clear(self, hero_lib):
        model = built(hero_lib, 'shop_shutter_counter')
        wall = points(model, 'oak_weathered')
        assert wall[:, 1].max() == pytest.approx(0.9, abs=0.003) and wall[:, 2].max() <= -0.17
        opening = points(model)
        opening = opening[(np.abs(opening[:, 0]) < 0.6) & (opening[:, 1] > 1.2) & (opening[:, 1] < 2.0) & (opening[:, 2] < -0.18)]
        assert len(opening) == 0
