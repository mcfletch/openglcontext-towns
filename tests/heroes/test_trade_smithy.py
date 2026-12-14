"""The smithy's props: the forge and bellows, the anvil, trough and grindstone, the tool racks and the benches and bins."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import smithy
from openglcontext_towns.heroes.trades.smithy_floor import FACE_HEIGHT

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def points(model, material=None, level=0):
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


class TestRegistry:
    def test_the_smithy_lists_at_least_ten_registered_props(self):
        assert len(smithy.PIECES) >= 10 and all(name in FURNISHINGS for name in smithy.PIECES)

    def test_no_prop_is_listed_twice(self):
        assert len(set(smithy.PIECES)) == len(smithy.PIECES)

    @pytest.mark.parametrize('name', smithy.PIECES)
    def test_the_coarser_levels_are_lighter(self, hero_lib, name):
        model = built(hero_lib, name)
        assert model.triangles(1) <= 0.65 * model.triangles(0) and model.triangles(2) < 100, [model.triangles(k) for k in range(3)]


class TestForge:
    def test_the_chimney_breast_reaches_the_declared_height(self, hero_lib):
        low, high = built(hero_lib, 'smithy_forge').bounds()
        assert high[1] == pytest.approx(2.6, abs=0.01) and low[1] == pytest.approx(0.0, abs=0.005)

    def test_the_hearth_top_holds_the_fire_at_0_9(self, hero_lib):
        model = built(hero_lib, 'smithy_forge')
        for material in ('embers', 'iron_hot', 'iron_cherry'):
            cloud = points(model, material)
            assert cloud[:, 1].min() > 0.85 and cloud[:, 1].max() < 0.96, material

    def test_the_billet_is_hot_at_one_end_and_cooler_along_it(self, hero_lib):
        model = built(hero_lib, 'smithy_forge')
        assert points(model, 'iron_hot')[:, 2].mean() < points(model, 'iron_cherry')[:, 2].mean()

    def test_the_hood_is_above_the_fire_and_the_lintel_is_wider_than_the_fire(self, hero_lib):
        model = built(hero_lib, 'smithy_forge')
        lintel = points(model, 'oak_dark')
        assert lintel[:, 1].min() > points(model, 'embers')[:, 1].max() + 0.5
        assert np.ptp(lintel[:, 0]) > np.ptp(points(model, 'coal')[:, 0]) * 2

    def test_the_fire_sits_toward_the_open_front(self, hero_lib):
        model = built(hero_lib, 'smithy_forge')
        assert points(model, 'embers')[:, 2].mean() < 0.0 < points(model, 'brick_chimney')[:, 2].max()


class TestBellows:
    def test_the_nozzle_points_toward_minus_z(self, hero_lib):
        iron = points(built(hero_lib, 'smithy_bellows'), 'iron_forged')
        assert iron[:, 2].min() < -0.85 and iron[:, 2].min() < iron[:, 2].max() - 1.4

    def test_the_leather_lies_between_the_boards(self, hero_lib):
        model = built(hero_lib, 'smithy_bellows')
        leather, boards = points(model, 'leather'), points(model, 'oak_mid')
        assert boards[:, 1].min() < leather[:, 1].min() + 0.03 and boards[:, 1].max() > leather[:, 1].max()

    def test_the_frame_stands_on_the_floor(self, hero_lib):
        assert points(built(hero_lib, 'smithy_bellows'), 'oak_dark')[:, 1].min() == pytest.approx(0.0, abs=0.005)


class TestAnvil:
    def test_the_face_is_level_at_the_working_height(self, hero_lib):
        face = points(built(hero_lib, 'smithy_anvil'), 'steel_blued')
        assert face[:, 1].max() == pytest.approx(FACE_HEIGHT, abs=0.005)
        assert np.sum(face[:, 1] > FACE_HEIGHT - 0.003) >= 16

    def test_the_horn_reaches_past_the_stump(self, hero_lib):
        model = built(hero_lib, 'smithy_anvil')
        assert points(model, 'iron_forged')[:, 0].max() > points(model, 'oak_weathered')[:, 0].max() - 0.05
        assert points(model, 'iron_forged')[:, 0].max() == pytest.approx(0.34, abs=0.01)

    def test_the_stump_stands_on_the_floor_under_the_iron(self, hero_lib):
        model = built(hero_lib, 'smithy_anvil')
        assert points(model, 'oak_weathered')[:, 1].min() == pytest.approx(0.0, abs=0.005)
        assert points(model, 'iron_forged')[:, 1].min() > 0.4


class TestTrough:
    def test_the_water_is_a_level_surface_at_0_42(self, hero_lib):
        water = points(built(hero_lib, 'smithy_trough'), 'water')
        assert np.allclose(water[:, 1], 0.42)

    def test_the_water_is_below_the_rim_and_inside_the_walls(self, hero_lib):
        model = built(hero_lib, 'smithy_trough')
        water, walls = points(model, 'water'), points(model, 'oak_mid')
        assert water[:, 1].max() < walls[:, 1].max() - 0.05
        assert water[:, 0].min() > walls[:, 0].min() and water[:, 2].max() < walls[:, 2].max()


class TestGrindstone:
    def test_the_wheel_is_a_disc_0_6_across_about_the_axle(self, hero_lib):
        wheel = points(built(hero_lib, 'smithy_grindstone'), 'stone_granite')
        assert np.ptp(wheel[:, 1]) == pytest.approx(0.6, abs=0.01) and np.ptp(wheel[:, 2]) == pytest.approx(0.6, abs=0.01)
        assert np.ptp(wheel[:, 0]) == pytest.approx(0.1, abs=0.005)

    def test_the_wheel_dips_into_the_water(self, hero_lib):
        model = built(hero_lib, 'smithy_grindstone')
        assert points(model, 'stone_granite')[:, 1].min() < points(model, 'water')[:, 1].max()

    def test_the_crank_is_on_the_plus_x_side(self, hero_lib):
        assert points(built(hero_lib, 'smithy_grindstone'), 'iron_forged')[:, 0].max() > 0.45


class TestRacks:
    def test_the_tool_rack_hangs_its_tools_above_a_metre(self, hero_lib):
        model = built(hero_lib, 'smithy_tool_rack')
        tools = points(model, 'iron_forged')
        assert tools[:, 1].min() > 0.6 and tools[:, 1].max() < 1.9
        assert np.ptp(points(model, 'steel_bright')[:, 0]) > 1.0

    def test_the_hung_goods_hang_clear_of_the_floor_from_the_frame(self, hero_lib):
        model = built(hero_lib, 'smithy_hung_goods')
        assert points(model, 'iron_forged')[:, 1].min() > 0.4
        assert points(model, 'oak_dark')[:, 1].min() == pytest.approx(0.0, abs=0.005)

    def test_the_hung_goods_include_pots_blackened_inside(self, hero_lib):
        assert len(points(built(hero_lib, 'smithy_hung_goods'), 'soot')) > 0

    def test_the_bar_rack_leans_its_bars_back(self, hero_lib):
        bars = points(built(hero_lib, 'smithy_bar_rack'), 'iron_forged')
        assert bars[:, 2].min() < -0.15 and bars[:, 1].max() > 1.3


class TestBenchBinsAndCasks:
    def test_the_bench_top_is_planked_at_a_working_height(self, hero_lib):
        top = points(built(hero_lib, 'smithy_bench'), 'oak_mid')
        assert top[:, 1].max() == pytest.approx(0.884, abs=0.01) and np.ptp(top[:, 0]) > 1.6

    def test_the_bench_vice_stands_at_a_leg(self, hero_lib):
        vice = points(built(hero_lib, 'smithy_bench'), 'steel_blued')
        assert vice[:, 0].max() < -0.6 and vice[:, 2].min() > 0.3

    def test_the_coal_heap_stays_inside_the_bin(self, hero_lib):
        model = built(hero_lib, 'smithy_coal_bin')
        coal, boards = points(model, 'coal'), points(model, 'oak_dark')
        assert coal[:, 0].max() < boards[:, 0].max() and coal[:, 1].max() < boards[:, 1].max()

    def test_the_shovel_stands_in_the_coal(self, hero_lib):
        assert points(built(hero_lib, 'smithy_coal_bin'), 'ash_pale')[:, 1].max() > 1.0

    def test_the_barrel_is_round_and_holds_nails_and_shoes(self, hero_lib):
        model = built(hero_lib, 'smithy_nail_barrel')
        staves = points(model, 'oak_dark')
        assert np.ptp(staves[:, 0]) == pytest.approx(np.ptp(staves[:, 2]), abs=0.04)
        assert points(model, 'iron_forged')[:, 1].max() > staves[:, 1].max()

    def test_the_chest_lid_is_vaulted_above_the_body(self, hero_lib):
        model = built(hero_lib, 'smithy_chest')
        assert points(model, 'brass')[:, 2].max() > points(model, 'oak_dark')[:, 2].max()
        assert points(model, 'iron_forged')[:, 1].max() == pytest.approx(0.625, abs=0.01)
