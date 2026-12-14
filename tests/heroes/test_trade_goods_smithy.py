"""The smith's goods: forged tools, ironmongery and small hardware, small and light."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.trades import GOODS, goods_in

_BUILT = {}
SMITHY = sorted(good.name for good in goods_in('smithy'))


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


def points(model, material=None, level=0):
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


class TestRange:
    def test_the_smith_sells_at_least_eight_goods(self):
        assert len(SMITHY) >= 8

    def test_each_good_is_small_and_light_enough_to_carry(self):
        for name in SMITHY:
            assert max(GOODS[name].size) <= 0.45, name

    def test_iron_bars_stack_four_high(self):
        assert GOODS['iron_bars'].stack == 4

    def test_the_round_goods_are_marked_circular(self):
        assert GOODS['kettle'].circular and GOODS['nail_keg'].circular and not GOODS['hammer'].circular

    @pytest.mark.parametrize('name', SMITHY)
    def test_the_levels_stay_within_budget(self, hero_lib, name):
        model = built(hero_lib, name)
        assert model.triangles(0) <= GOODS[name].triangles
        assert model.triangles(1) <= 0.65 * model.triangles(0)
        assert model.triangles(2) <= 60 and model.triangles(2) <= model.triangles(1) / 2


class TestForgedShapes:
    def test_a_horseshoe_lies_flat_and_is_open_at_the_heel_and_closed_at_the_toe(self, hero_lib):
        cloud = points(built(hero_lib, 'horseshoe'))
        assert np.ptp(cloud[:, 1]) < 0.02 and np.ptp(cloud[:, 0]) > 0.12
        assert not np.any(np.abs(cloud[cloud[:, 2] < -0.04][:, 0]) < 0.02)
        assert np.any(np.abs(cloud[cloud[:, 2] > 0.05][:, 0]) < 0.02)

    def test_a_horseshoe_has_nail_holes_in_soot(self, hero_lib):
        assert len(points(built(hero_lib, 'horseshoe'), 'soot')) >= 32

    def test_tongs_are_long_and_flat_with_the_reins_spread_and_the_jaws_closed(self, hero_lib):
        cloud = points(built(hero_lib, 'tongs'))
        assert np.ptp(cloud[:, 2]) > 0.35 and np.ptp(cloud[:, 1]) < 0.04
        assert np.ptp(cloud[cloud[:, 2] < -0.17][:, 0]) > 0.1 and np.ptp(cloud[cloud[:, 2] > 0.15][:, 0]) < 0.05

    def test_a_hammer_has_a_steel_face_on_an_ash_haft(self, hero_lib):
        model = built(hero_lib, 'hammer')
        assert len(points(model, 'steel_bright')) > 0 and np.ptp(points(model, 'ash_pale')[:, 2]) > 0.3

    def test_a_hinge_has_a_rolled_eye_and_rivets(self, hero_lib):
        cloud = points(built(hero_lib, 'hinge'))
        assert np.ptp(cloud[:, 0]) > 0.29 and len(points(built(hero_lib, 'hinge'), 'steel_bright')) > 0

    def test_a_knife_has_a_bright_blade_and_a_wooden_handle(self, hero_lib):
        model = built(hero_lib, 'knife')
        assert points(model, 'steel_bright')[:, 2].max() < points(model, 'ash_pale')[:, 2].min() + 0.01

    def test_the_billhook_blade_is_wider_than_its_handle(self, hero_lib):
        model = built(hero_lib, 'billhook')
        assert np.ptp(points(model, 'steel_bright')[:, 0]) > np.ptp(points(model, 'ash_pale')[:, 0])

    def test_the_sickle_blade_curves_round_to_a_point(self, hero_lib):
        blade = points(built(hero_lib, 'sickle'), 'steel_bright')
        assert np.ptp(blade[:, 0]) > 0.2 and np.ptp(blade[:, 2]) > 0.18

    def test_the_hand_axe_head_is_iron_with_a_steel_bit(self, hero_lib):
        model = built(hero_lib, 'hand_axe')
        assert points(model, 'steel_bright')[:, 2].min() < points(model, 'iron_forged')[:, 2].min()

    def test_a_kettle_is_blackened_inside(self, hero_lib):
        model = built(hero_lib, 'kettle')
        assert len(points(model, 'soot')) > 0 and points(model, 'soot')[:, 1].max() < points(model, 'iron_forged')[:, 1].max()

    def test_a_padlock_has_a_brass_barrel_in_iron_caps(self, hero_lib):
        model = built(hero_lib, 'padlock')
        assert len(points(model, 'brass')) > 0 and len(points(model, 'iron_forged')) > len(points(model, 'brass'))

    def test_the_nail_keg_is_heaped_with_nails_above_the_staves(self, hero_lib):
        model = built(hero_lib, 'nail_keg')
        assert points(model, 'iron_forged')[:, 1].max() > points(model, 'oak_dark')[:, 1].max()

    def test_iron_bars_lie_together_as_one_bundle(self, hero_lib):
        cloud = points(built(hero_lib, 'iron_bars'))
        assert np.ptp(cloud[:, 0]) > 0.4 and np.ptp(cloud[:, 2]) > 0.07
