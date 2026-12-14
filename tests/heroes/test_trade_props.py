"""The trades' props: every name a trade module lists is registered, and the pieces keep to the kit's rules for size and detail."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import (
    TRADE_PIECES,
    bakery,
    butcher,
    chandler,
    draper,
    potter,
    shop,
    smithy,
)

MODULES = {'smithy': smithy, 'bakery': bakery, 'butcher': butcher, 'chandler': chandler, 'potter': potter, 'draper': draper, 'shop': shop}
_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


class TestRegistry:
    def test_each_listed_piece_is_registered_once(self):
        assert len(set(TRADE_PIECES)) == len(TRADE_PIECES) and all(name in FURNISHINGS for name in TRADE_PIECES)

    @pytest.mark.parametrize('trade', sorted(MODULES))
    def test_each_trade_has_props(self, trade):
        assert len(MODULES[trade].PIECES) >= 6, trade

    @pytest.mark.parametrize('trade', sorted(MODULES))
    def test_a_trades_pieces_are_named_for_it(self, trade):
        prefix = {'shop': 'shop_'}.get(trade, trade + '_')
        assert all(name.startswith(prefix) for name in MODULES[trade].PIECES)


@pytest.mark.parametrize('name', sorted(TRADE_PIECES))
class TestEachProp:
    def test_it_is_at_home_on_the_floor_with_its_back_to_a_wall_or_free(self, hero_lib, name):
        low, _high = built(hero_lib, name).bounds()
        assert low[1] >= -0.005

    def test_it_is_within_its_footprint_at_every_level(self, hero_lib, name):
        model = built(hero_lib, name)
        size = np.asarray(FURNISHINGS[name].size)
        for level in range(3):
            points = np.concatenate([np.asarray(p.positions) for p in model.levels[level].primitives])
            assert np.all(np.ptp(points, axis=0) <= size * 1.18 + 0.02), (level, np.ptp(points, axis=0), size)

    def test_it_has_something_to_say(self, name):
        assert len(FURNISHINGS[name].notes) > 12

    def test_it_uses_more_than_one_material(self, hero_lib, name):
        used = {p.extras['material'] for p in built(hero_lib, name).levels[0].primitives}
        assert len(used) >= 2
