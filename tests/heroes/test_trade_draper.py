"""The draper's props: cloth on shelving, rail and table, the ell-rule, the thread cabinet, the scales, and the shelf boards the furnisher fills."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import draper
from openglcontext_towns.heroes.trades.draper_tools import ELL

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def points(model, material=None, level=0):
    """The vertices of a model's level, all of them or those drawn in ``material``."""
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


def materials(model):
    return {p.extras['material'] for p in model.levels[0].primitives}


class TestRegistry:
    def test_there_are_at_least_eight_props(self):
        assert len(draper.PIECES) >= 8 and all(name in FURNISHINGS for name in draper.PIECES)

    @pytest.mark.parametrize('name', draper.PIECES)
    def test_the_coarser_levels_are_at_most_two_thirds_then_under_a_hundred(self, hero_lib, name):
        model = built(hero_lib, name)
        assert model.triangles(1) <= 0.65 * model.triangles(0) and model.triangles(2) < 100, [model.triangles(k) for k in range(3)]


class TestShelving:
    def test_the_bare_shelves_lie_inside_the_unit(self, hero_lib):
        low, high = built(hero_lib, 'draper_shelving').bounds()
        assert draper.SHELVES['draper_shelving']
        for _y, x0, z0, x1, z1 in draper.SHELVES['draper_shelving']:
            assert x1 > x0 and z1 > z0 and low[0] <= x0 and x1 <= high[0] and low[2] <= z0 and z1 <= high[2]

    def test_each_bare_shelf_is_a_board_with_nothing_standing_on_it(self, hero_lib):
        cloud = points(built(hero_lib, 'draper_shelving'))
        for y, x0, z0, x1, z1 in draper.SHELVES['draper_shelving']:
            inside = (cloud[:, 0] > x0) & (cloud[:, 0] < x1) & (cloud[:, 2] > z0) & (cloud[:, 2] < z1)
            beside = (cloud[:, 2] > z0 - 0.05) & (cloud[:, 2] < z1 + 0.05)
            on_board = cloud[beside & (np.abs(cloud[:, 1] - y) < 0.003)]
            above = cloud[inside & (cloud[:, 1] > y + 0.01) & (cloud[:, 1] < y + 0.38)]
            assert len(on_board) >= 4 and on_board[:, 0].min() <= x0 + 0.01 and on_board[:, 0].max() >= x1 - 0.01, (y, x0, len(on_board))
            assert on_board[:, 2].min() <= z0 + 0.01 and on_board[:, 2].max() >= z1 - 0.01, (y, z0, z1)
            assert len(above) == 0, (y, x0, len(above))

    def test_the_filled_shelves_hold_more_than_a_dozen_cloths(self, hero_lib):
        cloths = {m for m in materials(built(hero_lib, 'draper_shelving')) if m.startswith('cloth_')}
        assert len(cloths) >= 12

    def test_the_cubby_labels_are_parchment_on_the_front(self, hero_lib):
        label = points(built(hero_lib, 'draper_shelving'), 'parchment')
        assert len(label) >= 20 and label[:, 2].min() > 0.2


class TestCuttingTable:
    def test_the_top_is_level_at_the_height_of_a_hand(self, hero_lib):
        top = points(built(hero_lib, 'draper_table'), 'oak_mid')
        assert top[:, 1].max() == pytest.approx(0.9, abs=0.003)

    def test_the_brass_rule_is_an_ell_long_along_the_front_edge(self, hero_lib):
        rule = points(built(hero_lib, 'draper_table'), 'brass')
        rule = rule[rule[:, 2] > 0.3]
        assert np.ptp(rule[:, 0]) == pytest.approx(ELL, abs=0.01) and rule[:, 2].max() == pytest.approx(0.385, abs=0.01)

    def test_an_ell_is_forty_five_inches(self):
        assert pytest.approx(45 * 0.0254, abs=0.001) == ELL

    def test_shears_lie_on_the_top_in_steel(self, hero_lib):
        model = built(hero_lib, 'draper_table')
        steel = np.concatenate([points(model, 'steel_blued'), points(model, 'steel_bright')])
        assert steel[:, 1].min() >= 0.9 and steel[:, 1].max() < 0.93 and np.ptp(steel[:, 0]) > 0.2

    def test_cut_cloth_hangs_over_the_front_edge(self, hero_lib):
        hanging = points(built(hero_lib, 'draper_table'), 'cloth_madder')
        assert hanging[:, 2].max() > 0.41 and hanging[:, 1].min() < 0.5


class TestCloth:
    def test_the_rail_carries_five_different_cloths_over_a_pole(self, hero_lib):
        model = built(hero_lib, 'draper_rail')
        cloths = {m for m in materials(model) if m.startswith('cloth_')}
        assert len(cloths) == 5 and any(m.startswith('cloth_stripe') for m in cloths) and any(m.startswith('cloth_check') for m in cloths)
        for m in cloths:
            cloud = points(model, m)
            assert cloud[:, 1].max() == pytest.approx(1.886, abs=0.01) and cloud[:, 1].min() > 0.5

    def test_the_hanging_cloths_do_not_touch_each_other(self, hero_lib):
        model = built(hero_lib, 'draper_rail')
        spans = sorted((points(model, m)[:, 0].min(), points(model, m)[:, 0].max()) for m in materials(model) if m.startswith('cloth_'))
        assert all(b0 > a1 for (_a0, a1), (b0, _b1) in zip(spans, spans[1:], strict=False))

    def test_the_display_stands_in_three_tiers(self, hero_lib):
        cloud = points(built(hero_lib, 'draper_display'), 'oak_mid')
        for y in (0.45, 0.7, 0.95):
            assert len(cloud[np.abs(cloud[:, 1] - y) < 0.004]) >= 4, y


class TestCabinet:
    def test_each_closed_drawer_has_a_parchment_label(self, hero_lib):
        label = points(built(hero_lib, 'draper_cabinet'), 'parchment')
        assert len(label) == 100

    def test_three_drawers_stand_open_with_thread_in_them(self, hero_lib):
        model = built(hero_lib, 'draper_cabinet')
        threads = {m for m in materials(model) if m.startswith('cloth_fine_')}
        assert len(threads) >= 6 and points(model, 'oak_mid')[:, 2].max() > 0.38


class TestScales:
    def test_the_beam_balance_is_symmetric_about_its_post(self, hero_lib):
        brass = points(built(hero_lib, 'draper_scales'), 'brass')
        assert brass[:, 0].min() == pytest.approx(-brass[:, 0].max(), abs=0.003)

    def test_the_pans_clear_the_base(self, hero_lib):
        iron = points(built(hero_lib, 'draper_scales'), 'iron')
        assert iron[:, 1].min() > 0.12

    def test_a_weight_sits_in_one_pan_and_not_the_other(self, hero_lib):
        wax = points(built(hero_lib, 'draper_scales'), 'beeswax')
        assert wax[:, 0].min() > 0.1


class TestStool:
    def test_the_seat_is_a_cushion_at_sitting_height(self, hero_lib):
        model = built(hero_lib, 'draper_stool')
        assert points(model, 'oak_dark')[:, 1].max() == pytest.approx(0.56, abs=0.003)
        assert points(model, 'cloth_madder')[:, 1].max() == pytest.approx(0.6, abs=0.02)


class TestMeasuringCounter:
    def test_the_rule_runs_along_the_top_and_the_pin_stands_above_it(self, hero_lib):
        model = built(hero_lib, 'draper_counter')
        brass = points(model, 'brass')
        rule = brass[brass[:, 1] > 0.93]
        assert np.ptp(rule[:, 0]) == pytest.approx(1.6, abs=0.02)
        assert points(model, 'iron')[:, 1].max() > 1.3
