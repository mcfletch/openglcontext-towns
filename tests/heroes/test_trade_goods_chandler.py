"""The chandler's goods: candles with wicks, joined and tied candles, holders, lights, rope and soap."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.trades import GOODS, goods_in
from openglcontext_towns.heroes.trades.chandler_parts import (
    candle_radius_at,
    candle_wax,
    dip,
    hanging_dips,
    rope_coil,
    soap_pile,
)

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


def points(model, material=None, level=0):
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


class TestRegistry:
    def test_the_chandler_sells_at_least_eight_goods(self):
        assert len(goods_in('chandler')) >= 8

    def test_the_candles_are_unlit(self, hero_lib):
        for good in goods_in('chandler'):
            used = {p.extras['material'] for level in built(hero_lib, good.name).levels for p in level.primitives}
            assert 'flame' not in used, good.name


class TestCandles:
    def test_a_tallow_candle_has_a_wick_standing_above_the_wax(self, hero_lib):
        model = built(hero_lib, 'candle_tallow')
        wax_top, wick_top = points(model, 'tallow')[:, 1].max(), points(model, 'wick')[:, 1].max()
        assert wick_top > wax_top + 0.01 and wax_top == pytest.approx(0.2, abs=0.003)

    def test_a_tallow_candle_has_drips_on_its_side(self, hero_lib):
        model = built(hero_lib, 'candle_tallow')
        wax = points(model, 'tallow')
        radial = np.hypot(wax[:, 0], wax[:, 2])
        assert radial.max() > 0.0125 + 0.0005 and model.triangles(1) < model.triangles(0)

    def test_a_beeswax_candle_is_yellow_and_tapers(self, hero_lib):
        wax = points(built(hero_lib, 'candle_beeswax'), 'beeswax')
        low = np.hypot(wax[wax[:, 1] < 0.02][:, 0], wax[wax[:, 1] < 0.02][:, 2]).max()
        high = np.hypot(wax[wax[:, 1] > 0.25][:, 0], wax[wax[:, 1] > 0.25][:, 2]).max()
        assert high < 0.7 * low

    def test_a_pair_is_joined_by_a_wick_between_the_two_candles(self, hero_lib):
        model = built(hero_lib, 'candles_pair')
        wick = points(model, 'wick')
        wax = points(model, 'tallow')
        assert wick[:, 0].min() < -0.02 and wick[:, 0].max() > 0.02 and wick[:, 1].min() > wax[:, 1].max() - 0.01 - 0.005

    def test_a_dozen_stand_in_a_bundle_tied_in_two_places(self, hero_lib):
        model = built(hero_lib, 'candles_dozen')
        ties = points(model, 'hemp')
        wax = np.concatenate([points(model, 'tallow'), points(model, 'candle')])
        heights = np.unique(np.round(ties[:, 1], 2))
        assert any(abs(h - 0.055) < 0.01 for h in heights) and any(abs(h - 0.135) < 0.01 for h in heights)
        assert np.hypot(wax[:, 0], wax[:, 2]).max() < 0.06 and wax[:, 1].max() > 0.17

    def test_a_dozen_holds_twelve_candle_bodies(self, hero_lib):
        model = built(hero_lib, 'candles_dozen')
        wax = np.concatenate([points(model, 'tallow'), points(model, 'candle')])
        # each candle's top ends in one pole vertex 3.5 mm below its top, 4 mm lower for every third candle
        poles = set()
        for drop in (0.0, 0.004, 0.008):
            level = wax[np.abs(wax[:, 1] - (0.19 - drop - 0.0035)) < 0.00005]
            poles.update((round(float(x), 4), round(float(z), 4)) for x, _y, z in level if np.hypot(x, z) < 0.05)
        assert len(poles) == 12


class TestHolders:
    def test_the_pricket_candle_stands_on_the_iron_foot(self, hero_lib):
        model = built(hero_lib, 'candle_pricket')
        assert points(model, 'tallow')[:, 1].min() == pytest.approx(0.022, abs=0.002)  # on the dish of the foot, 2 mm above its centre
        assert points(model, 'iron')[:, 1].max() > points(model, 'tallow')[:, 1].min() + 0.02  # the spike is inside the candle
        assert points(model, 'iron')[:, 1].min() == pytest.approx(0.0, abs=0.002)

    def test_the_rushlight_rush_slants_up_in_the_iron_pincers(self, hero_lib):
        model = built(hero_lib, 'rushlight')
        rush = points(model, 'hemp')
        left, right = rush[rush[:, 0] < 0.0], rush[rush[:, 0] > 0.04]
        assert right[:, 1].mean() > left[:, 1].mean() + 0.02 and points(model, 'iron')[:, 1].max() > 0.15

    def test_the_lantern_has_glass_on_four_sides_in_an_iron_frame(self, hero_lib):
        model = built(hero_lib, 'lantern_horn')
        glass = points(model, 'glass_clear')
        assert glass[:, 0].min() == pytest.approx(-0.056, abs=0.003) and glass[:, 0].max() == pytest.approx(0.056, abs=0.003)
        assert glass[:, 2].min() == pytest.approx(-0.056, abs=0.003) and points(model, 'iron')[:, 1].max() > glass[:, 1].max() + 0.05
        assert points(model, 'tallow')[:, 1].max() < glass[:, 1].max()

    def test_the_oil_lamp_has_a_spout_with_a_wick_at_its_end(self, hero_lib):
        model = built(hero_lib, 'lamp_oil_clay')
        clay, wick = points(model, 'terracotta'), points(model, 'wick')
        assert wick[:, 0].mean() > 0.04 and clay[:, 0].max() >= wick[:, 0].min() and clay[:, 1].max() < 0.06


class TestStock:
    def test_the_soap_stack_is_three_layers_of_bars(self, hero_lib):
        soap = points(built(hero_lib, 'soap_stack'), 'soap')
        assert soap[:, 1].max() == pytest.approx(3 * 0.028 + 2 * 0.0005, abs=0.003) and soap[:, 1].min() == pytest.approx(0.0, abs=0.002)

    def test_the_rope_coil_lies_flat_with_a_free_end(self, hero_lib):
        rope = points(built(hero_lib, 'rope_coil_small'), 'hemp')
        assert rope[:, 1].max() < 0.04 and np.ptp(rope[:, 0]) > 0.2

    def test_the_wax_pot_holds_wax_below_its_rim(self, hero_lib):
        model = built(hero_lib, 'wax_pot')
        wax = points(model, 'beeswax')
        pot = np.concatenate([points(model, 'terracotta'), points(model, 'glaze_brown')])
        surface = wax[np.hypot(wax[:, 0], wax[:, 2]) < 0.052]
        assert surface[:, 1].max() < pot[:, 1].max() - 0.005 and len(surface) > 8


class TestParts:
    def test_the_radius_of_a_tapered_candle_narrows_by_the_taper_over_its_height(self):
        assert candle_radius_at(0.01, 0.2, 0.2, 0.2) == pytest.approx(0.008) and candle_radius_at(0.01, 0.2, 0.2, 0.0) == pytest.approx(0.01)

    def test_a_candle_without_a_wick_is_no_taller_than_its_wax(self, hero_lib):
        model = build_model(hero_lib, 'c', lambda f: candle_wax(f, (0.0, 0.0, 0.0), 0.15, 0.01, wick=0.0), levels=(0,))
        assert model.bounds()[1][1] == pytest.approx(0.15, abs=0.001)

    def test_a_dip_hangs_below_the_point_it_is_hung_from(self, hero_lib):
        model = build_model(hero_lib, 'd', lambda f: dip(f, (0.0, 1.0, 0.0), 0.3, 0.012), levels=(0,))
        low, high = model.bounds()
        assert high[1] == pytest.approx(1.0, abs=0.001) and low[1] == pytest.approx(0.7, abs=0.001)

    def test_a_string_of_dips_spreads_along_the_peg(self, hero_lib):
        model = build_model(hero_lib, 'h', lambda f: hanging_dips(f, (0.0, 1.0, 0.0), 4, 0.3, 0.012, spread=0.05), levels=(0,))
        low, high = model.bounds()
        assert high[0] - low[0] == pytest.approx(3 * 0.05 + 0.024, abs=0.004)

    def test_a_rope_coil_spans_its_outer_radius(self, hero_lib):
        model = build_model(hero_lib, 'r', lambda f: rope_coil(f, (0.0, 0.0, 0.0), 0.1, 0.04, 3.0, 0.01), levels=(0,))
        low, high = model.bounds()
        assert high[0] - low[0] == pytest.approx(0.22, abs=0.02) and low[1] == pytest.approx(0.0, abs=0.001)

    def test_a_pile_of_soap_grows_by_a_bar_for_each_layer(self, hero_lib):
        heights = []
        for layers in (1, 2, 3):
            model = build_model(hero_lib, 's', lambda f, n=layers: soap_pile(f, (0.0, 0.0, 0.0), n), levels=(0,))
            heights.append(float(model.bounds()[1][1]))
        assert np.diff(heights) == pytest.approx([0.0285, 0.0285], abs=0.001)
