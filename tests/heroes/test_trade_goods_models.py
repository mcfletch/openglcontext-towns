"""Every good builds at three levels within its budget, stands on y = 0 within its size and sells under its category."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import CATEGORIES, GOODS, goods_in

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


@pytest.mark.parametrize('name', sorted(GOODS))
class TestEachGood:
    def test_it_is_registered_as_a_furnishing_of_its_size(self, name):
        assert FURNISHINGS[GOODS[name].furnishing].size == GOODS[name].size and GOODS[name].notes

    def test_its_levels_get_smaller_within_the_budget(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert counts[0] <= GOODS[name].triangles and counts[1] <= 0.65 * counts[0] and counts[2] <= min(60, 0.5 * counts[1]) and counts[2] > 0, counts

    def test_it_stands_on_the_surface_it_is_set_on(self, hero_lib, name):
        low, _high = built(hero_lib, name).bounds()
        assert low[1] == pytest.approx(0.0, abs=0.003)

    def test_it_fills_its_footprint_and_no_more(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        size = np.asarray(GOODS[name].size)
        assert np.all(np.abs((high - low) - size) <= 0.1 * size + 0.004), (high - low, size)
        assert abs((low[0] + high[0]) / 2) <= 0.12 * size[0] + 0.005 and abs((low[2] + high[2]) / 2) <= 0.12 * size[2] + 0.005

    def test_every_level_stays_within_the_same_box(self, hero_lib, name):
        model = built(hero_lib, name)
        low, high = model.bounds()
        for level in (1, 2):
            points = np.concatenate([np.asarray(p.positions) for p in model.levels[level].primitives])
            assert np.all(points.min(axis=0) >= low - 0.02) and np.all(points.max(axis=0) <= high + 0.02)

    def test_it_is_drawn_in_materials_the_library_has(self, hero_lib, name):
        used = {p.extras['material'] for level in built(hero_lib, name).levels for p in level.primitives}
        assert [m for m in used if m not in hero_lib] == []

    def test_it_is_not_one_flat_colour(self, hero_lib, name):
        used = {p.extras['material'] for p in built(hero_lib, name).levels[0].primitives}
        assert used - {'plain_dark'}


class TestCategories:
    @pytest.mark.parametrize('category', CATEGORIES)
    def test_every_category_has_goods_to_sell(self, category):
        assert len(goods_in(category)) >= 3, category

    def test_a_good_has_a_positive_weight_and_budget(self):
        assert all(g.weight > 0 and g.triangles >= 50 for g in GOODS.values())
