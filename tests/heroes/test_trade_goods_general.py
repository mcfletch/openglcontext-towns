"""The general goods any shop might stock: casks, crates, sacks, baskets, rope, a chest, crockery and a lantern."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import GOODS, goods_in
from openglcontext_towns.heroes.trades.goods import scatter_goods
from openglcontext_towns.heroes.trades.goods_general import arched_lid
from openglcontext_towns.rng import Stream

NAMES = ['barrel_small', 'keg_lying', 'crate', 'crates_stacked', 'sack_grain', 'sack_tied', 'basket_empty', 'bucket_stave', 'rope_hemp_coil',
         'chest_small', 'salt_crock', 'faggot_bundle', 'lantern', 'water_jug']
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
    def test_there_are_at_least_eight_general_goods(self):
        assert len([g for g in goods_in('general') if g.name in NAMES]) == len(NAMES) >= 8


class TestCasks:
    def test_the_barrel_stands_upright_with_iron_hoops_round_its_staves(self, hero_lib):
        model = built(hero_lib, 'barrel_small')
        low, high = model.bounds()
        assert {'iron', 'oak_mid'} <= used(model) and (high - low)[1] == pytest.approx(0.52, abs=0.01)
        hoops = points(model, 'iron')
        assert hoops[:, 1].min() > 0.02 and hoops[:, 1].max() < 0.5 and np.hypot(hoops[:, 0], hoops[:, 2]).max() > 0.2

    def test_the_keg_lies_on_its_side(self, hero_lib):
        low, high = built(hero_lib, 'keg_lying').bounds()
        assert (high - low)[0] > (high - low)[1] > 0.3

    def test_the_barrel_bulges_at_the_middle(self, hero_lib):
        cloud = points(built(hero_lib, 'barrel_small'), 'oak_mid')
        radius = np.hypot(cloud[:, 0], cloud[:, 2])
        assert radius[np.abs(cloud[:, 1] - 0.26) < 0.05].max() > radius[cloud[:, 1] < 0.04].max() + 0.015


class TestCrates:
    def test_three_crates_stack(self):
        assert GOODS['crate'].stack == 3

    def test_the_stacked_crates_are_two_crates_high_with_the_upper_one_turned(self, hero_lib):
        low, high = built(hero_lib, 'crates_stacked').bounds()
        assert (high - low)[1] == pytest.approx(2 * 0.3 + 0.06, abs=0.02)

    def test_a_crate_is_slatted_with_gaps_between_the_slats(self, hero_lib):
        side = points(built(hero_lib, 'crate'), 'oak_weathered')
        assert len(np.unique(np.round(side[:, 1], 3))) >= 6


class TestSacksAndBaskets:
    @pytest.mark.parametrize('name', ['sack_grain', 'sack_tied'])
    def test_a_sack_stands_half_a_metre_tall_in_undyed_wool(self, hero_lib, name):
        model = built(hero_lib, name)
        assert points(model)[:, 1].max() == pytest.approx(0.52, abs=0.02) and 'cloth_fine_undyed_wool' in used(model)

    def test_the_tied_sack_has_a_hemp_tie_at_the_neck(self, hero_lib):
        tie = points(built(hero_lib, 'sack_tied'), 'hemp')
        assert tie[:, 1].min() > 0.3

    def test_the_basket_is_open_wicker(self, hero_lib):
        model = built(hero_lib, 'basket_empty')
        cloud = points(model)
        walls = cloud[(cloud[:, 1] > 0.15) & (cloud[:, 1] < 0.3)]
        assert used(model) == {'wicker'} and np.hypot(walls[:, 0], walls[:, 2]).min() > 0.12


class TestRopeAndWood:
    def test_the_rope_coil_lies_flat(self, hero_lib):
        low, high = built(hero_lib, 'rope_hemp_coil').bounds()
        assert (high - low)[1] <= 0.04 and (high - low)[0] > 0.3

    def test_the_rope_does_not_take_the_chandlers_name(self):
        assert 'rope_coil' not in NAMES and 'rope_hemp_coil' in GOODS

    def test_the_bucket_has_staves_a_bail_and_iron_hoops(self, hero_lib):
        model = built(hero_lib, 'bucket_stave')
        assert {'iron', 'hemp'} <= used(model) and points(model, 'hemp')[:, 1].max() > 0.3

    def test_the_faggots_are_bound_sticks_lying_along_x(self, hero_lib):
        low, high = built(hero_lib, 'faggot_bundle').bounds()
        assert (high - low)[0] > 3 * (high - low)[1]


class TestChestAndCrockery:
    def test_the_chest_lid_is_a_dome_over_the_box(self, hero_lib):
        model = built(hero_lib, 'chest_small')
        top = points(model)[:, 1].max()
        assert top > 0.33 and points(model, 'oak_dark')[:, 1].max() == pytest.approx(0.2, abs=0.003)

    def test_the_chest_has_two_iron_bands_over_the_lid(self, hero_lib):
        bands = points(built(hero_lib, 'chest_small'), 'iron_forged')
        xs = bands[bands[:, 1] > 0.3][:, 0]
        assert (xs < -0.1).any() and (xs > 0.1).any() and not (np.abs(xs) < 0.05).any()

    def test_the_arched_lid_reaches_its_rise_over_the_base(self, hero_lib):
        model = built(hero_lib, 'chest_small')
        lid = points(model, 'oak_mid')
        assert lid[:, 1].max() == pytest.approx(0.2 + 0.14, abs=0.01)

    def test_the_salt_crock_is_glazed_stone_with_a_wooden_lid(self, hero_lib):
        assert used(built(hero_lib, 'salt_crock')) == {'stone_warm', 'oak_mid'}

    def test_the_jug_is_green_glaze(self, hero_lib):
        assert used(built(hero_lib, 'water_jug')) == {'glaze_green'}

    def test_the_lantern_has_four_panes_and_an_unlit_candle_flame_inside(self, hero_lib):
        model = built(hero_lib, 'lantern')
        assert {'iron', 'parchment', 'candle'} <= used(model)
        assert np.ptp(points(model, 'parchment')[:, 0]) > 0.08


class TestArchedLid:
    def test_it_is_exported_for_other_trades(self):
        assert callable(arched_lid)


class TestScatter:
    def test_general_goods_are_laid_within_their_rectangle(self):
        rect = (0.0, 0.0, 1.6, 0.7)
        placed = scatter_goods('general', rect, Stream('general', 5), 0.5, names=NAMES)
        assert len(placed) >= 3
        assert all(rect[0] <= p.x <= rect[2] and rect[1] <= p.z <= rect[3] and p.name in NAMES for p in placed)
