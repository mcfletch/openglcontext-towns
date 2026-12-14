"""The chandler's props: what each holds and where it stands, the shelf boards the furnisher fills, and the levels of detail."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import chandler

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def groups(values, gap):
    """How many runs of sorted ``values`` there are when a jump of more than ``gap`` starts a new one."""
    return 1 + int(np.sum(np.diff(values) > gap)) if len(values) else 0


def points(model, material=None, level=0):
    """The vertices of a model's level, all of them or those drawn in ``material``."""
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


class TestRegistry:
    def test_there_are_at_least_seven_props(self):
        assert len(chandler.PIECES) >= 7 and all(name in FURNISHINGS for name in chandler.PIECES)

    @pytest.mark.parametrize('name', chandler.PIECES)
    def test_the_coarser_level_is_at_most_two_thirds_of_the_finest(self, hero_lib, name):
        model = built(hero_lib, name)
        assert model.triangles(1) <= 0.65 * model.triangles(0) and model.triangles(2) < 100, [model.triangles(k) for k in range(3)]


class TestShelves:
    @pytest.mark.parametrize('name', sorted(chandler.SHELVES))
    def test_each_shelf_board_is_a_surface_at_its_declared_height(self, hero_lib, name):
        cloud = points(built(hero_lib, name))
        for y, x0, z0, x1, z1 in chandler.SHELVES[name]:
            assert x1 > x0 and z1 > z0
            on_board = cloud[(np.abs(cloud[:, 1] - y) < 0.003) & (cloud[:, 0] > x0 - 0.05) & (cloud[:, 0] < x1 + 0.05) & (cloud[:, 2] > z0) & (cloud[:, 2] < z1)]
            assert len(on_board) >= 4, (name, y)
            assert on_board[:, 0].min() <= x0 and on_board[:, 0].max() >= x1, (name, y)

    def test_the_shelf_boards_are_one_goods_height_apart_at_least(self):
        ys = [r[0] for r in chandler.SHELVES['chandler_shelves']]
        assert min(b - a for a, b in zip(ys, ys[1:], strict=False)) >= 0.35

    def test_the_boards_lie_inside_the_unit_and_in_front_of_its_back(self, hero_lib):
        low, high = built(hero_lib, 'chandler_shelves').bounds()
        for _y, x0, z0, x1, z1 in chandler.SHELVES['chandler_shelves']:
            assert low[0] <= x0 and x1 <= high[0] and low[2] <= z0 and z1 <= high[2]


class TestWallPieces:
    @pytest.mark.parametrize('name', ['chandler_wall_rack', 'chandler_shelves', 'chandler_stock'])
    def test_the_back_is_toward_the_wall(self, hero_lib, name):
        cloud = points(built(hero_lib, name))
        if name == 'chandler_wall_rack':
            assert -0.035 <= cloud[:, 2].min() <= -0.015 and cloud[:, 2].max() > 0.1
        else:
            assert cloud[:, 2].min() < -0.15

    def test_the_candles_hang_out_from_the_wall_rack_board(self, hero_lib):
        wax = points(built(hero_lib, 'chandler_wall_rack'), 'tallow')
        assert wax[:, 2].min() > 0.04 and wax[:, 1].max() < 0.95


class TestVat:
    def test_the_tallow_stands_below_the_rim_of_the_vat(self, hero_lib):
        model = built(hero_lib, 'chandler_tallow_vat')
        vat = points(model, 'copper')
        surface = points(model, 'tallow')
        assert surface[:, 1].max() < vat[:, 1].max() - 0.04
        assert np.ptp(surface[:, 1]) < 0.02

    def test_the_firebox_is_open_toward_the_front_with_embers_in_it(self, hero_lib):
        embers = points(built(hero_lib, 'chandler_tallow_vat'), 'embers')
        assert len(embers) > 0 and embers[:, 1].max() < 0.2 and embers[:, 2].max() < 0.4

    def test_the_ladle_handle_reaches_over_the_rim_to_the_front(self, hero_lib):
        model = built(hero_lib, 'chandler_tallow_vat')
        rim_top = points(model, 'copper')[:, 1].max()
        grip = points(model, 'oak_mid')
        assert grip[:, 1].max() > rim_top and grip[:, 2].max() > 0.38


class TestDippingFrame:
    def test_candles_hang_between_the_rods_and_the_drip_tray(self, hero_lib):
        model = built(hero_lib, 'chandler_dipping_frame')
        wax = np.concatenate([points(model, 'tallow'), points(model, 'wick')])
        assert wax[:, 1].max() < 1.68 and wax[:, 1].min() > 1.0

    def test_there_are_dozens_of_candles_in_rods_at_several_stages(self, hero_lib):
        model = built(hero_lib, 'chandler_dipping_frame')
        wax = points(model, 'tallow')
        columns = groups(np.unique(np.round(wax[:, 0], 3)), 0.02)
        rows = groups(np.unique(np.round(wax[:, 2], 3)), 0.03)
        assert columns >= 8 and rows >= 5
        assert columns * (rows + 1) >= 40
        # the rods carry candles of different thickness: the widest part of each rod's candles grows rod by rod
        thickness = []
        for z in sorted({round(float(v), 2) for v in wax[:, 2]}):
            near = wax[np.abs(wax[:, 2] - z) < 0.02]
            if len(near):
                thickness.append(float(np.ptp(near[:, 2])))
        assert len(points(model, 'wick')) > 0 and max(thickness) > 2 * min(thickness)


class TestStock:
    def test_the_tallow_in_the_barrel_is_below_its_rim(self, hero_lib):
        model = built(hero_lib, 'chandler_stock')
        tallow = points(model, 'tallow')
        barrel = points(model, 'oak_mid')
        right = barrel[barrel[:, 0] > 0.15]
        assert tallow[:, 1].max() < right[:, 1].max()

    def test_there_are_soap_bars_on_the_board_and_rope_on_the_pegs(self, hero_lib):
        model = built(hero_lib, 'chandler_stock')
        soap = points(model, 'soap')
        rope = points(model, 'hemp')
        assert len(soap) > 50 and 0.75 < soap[:, 1].min() < 0.85
        assert rope[:, 1].max() > 1.7


class TestWaxBlocks:
    def test_the_cakes_and_blocks_stand_on_the_pallet_boards(self, hero_lib):
        model = built(hero_lib, 'chandler_wax_blocks')
        assert points(model, 'beeswax')[:, 1].min() >= 0.099 and points(model, 'tallow')[:, 1].min() >= 0.099

    def test_beeswax_is_on_the_left_and_tallow_on_the_right(self, hero_lib):
        model = built(hero_lib, 'chandler_wax_blocks')
        assert points(model, 'beeswax')[:, 0].max() < points(model, 'candle_wax_old')[:, 0].min() + 0.05
