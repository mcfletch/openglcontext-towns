"""The potter's props: the wheel, the kiln, the shelves and racks, the clay bin, the wedging table and the glaze tub."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.trades import potter
from openglcontext_towns.heroes.trades.potter_props_parts import GREENWARE_KINDS, draped_cloth, greenware

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def points(model, material=None, level=0):
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


def radial(cloud, cx=0.0, cz=0.0):
    return np.hypot(cloud[:, 0] - cx, cloud[:, 2] - cz)


class TestRegistry:
    def test_there_are_at_least_seven_props(self):
        assert len(potter.PIECES) >= 7 and all(name in FURNISHINGS for name in potter.PIECES)

    @pytest.mark.parametrize('name', potter.PIECES)
    def test_the_coarser_level_is_at_most_two_thirds_of_the_finest(self, hero_lib, name):
        model = built(hero_lib, name)
        assert model.triangles(1) <= 0.65 * model.triangles(0) and model.triangles(2) < 100, [model.triangles(k) for k in range(3)]


class TestShelves:
    @pytest.mark.parametrize('name', sorted(potter.SHELVES))
    def test_each_board_is_a_surface_at_its_declared_height(self, hero_lib, name):
        cloud = points(built(hero_lib, name))
        for y, x0, z0, x1, z1 in potter.SHELVES[name]:
            assert x1 > x0 and z1 > z0
            near = cloud[(np.abs(cloud[:, 1] - y) < 0.003) & (cloud[:, 0] > x0 - 0.05) & (cloud[:, 0] < x1 + 0.05) & (cloud[:, 2] > z0 - 0.01) & (cloud[:, 2] < z1 + 0.01)]
            assert len(near) >= 4, (name, y)
            assert near[:, 0].min() <= x0 and near[:, 0].max() >= x1 and near[:, 2].min() <= z0 + 0.01 and near[:, 2].max() >= z1 - 0.01, (name, y)

    @pytest.mark.parametrize('name', sorted(potter.SHELVES))
    def test_the_boards_are_far_enough_apart_for_ware(self, name):
        ys = [r[0] for r in potter.SHELVES[name]]
        assert len(ys) >= 4 and min(b - a for a, b in zip(ys, ys[1:], strict=False)) >= 0.35

    def test_the_wall_shelves_have_their_back_to_the_wall_and_the_rack_stands_free(self, hero_lib):
        assert points(built(hero_lib, 'potter_shelves'))[:, 2].min() == pytest.approx(-0.2, abs=0.01)
        rack = points(built(hero_lib, 'potter_drying_rack'))
        assert rack[:, 2].min() < -0.28 and rack[:, 2].max() > 0.28

    def test_the_drying_rack_is_open_on_both_long_sides(self, hero_lib):
        cloud = points(built(hero_lib, 'potter_drying_rack'))
        sides = cloud[(cloud[:, 1] > 0.4) & (cloud[:, 1] < 0.6) & (np.abs(cloud[:, 0]) < 0.5)]
        assert len(sides) == 0 or np.abs(sides[:, 2]).max() < 0.3


class TestKickWheel:
    def test_the_flywheel_is_stone_and_lies_low_under_the_deck(self, hero_lib):
        stone = points(built(hero_lib, 'potter_kick_wheel'), 'stone_warm')
        assert stone[:, 1].max() < 0.25 and radial(stone, 0.0, -0.1).max() == pytest.approx(0.37, abs=0.01)

    def test_the_wheel_head_is_above_the_pan_floor_and_the_pot_sits_on_it(self, hero_lib):
        model = built(hero_lib, 'potter_kick_wheel')
        head = points(model, 'terracotta')
        clay = points(model, 'clay_wet')
        assert head[:, 1].max() == pytest.approx(0.832, abs=0.003) and clay[:, 1].min() == pytest.approx(0.832, abs=0.01)
        assert radial(clay, 0.0, -0.1).max() < 0.1 and clay[:, 1].max() > 1.0

    def test_the_seat_is_on_the_front_side_at_sitting_height(self, hero_lib):
        wood = points(built(hero_lib, 'potter_kick_wheel'), 'oak_mid')
        seat = wood[(wood[:, 1] > 0.44) & (wood[:, 1] < 0.52) & (wood[:, 2] > 0.3)]
        assert len(seat) >= 8 and seat[:, 2].max() > 0.55

    def test_the_splash_pan_rises_round_the_head(self, hero_lib):
        pan = points(built(hero_lib, 'potter_kick_wheel'), 'oak_weathered')
        rim = pan[pan[:, 1] > 0.8]
        assert radial(rim, 0.0, -0.1).max() == pytest.approx(0.31, abs=0.01) and rim[:, 1].max() > 0.83


class TestKiln:
    def test_the_flue_stands_above_the_dome(self, hero_lib):
        model = built(hero_lib, 'potter_kiln')
        dome, stack = points(model, 'brick_oven'), points(model, 'brick_sooted')
        assert stack[:, 1].max() > dome[:, 1].max() + 0.3 and radial(stack[stack[:, 1] > 1.5], 0.0, -0.1).max() < 0.2

    def test_the_stoking_mouth_has_embers_at_ground_level_inside_the_porch(self, hero_lib):
        embers = points(built(hero_lib, 'potter_kiln'), 'embers')
        assert len(embers) > 0 and embers[:, 1].max() < 0.12 and np.abs(embers[:, 0]).max() < 0.2 and embers[:, 2].min() > 0.55

    def test_pots_stand_in_the_loading_door_above_the_mouth(self, hero_lib):
        pots = points(built(hero_lib, 'potter_kiln'), 'terracotta')
        assert pots[:, 1].min() >= 0.57 and pots[:, 1].max() < 1.0 and np.abs(pots[:, 0]).max() < 0.28

    def test_the_spy_hole_is_a_dark_eye_on_the_dome(self, hero_lib):
        eye = points(built(hero_lib, 'potter_kiln'), 'soot')
        spy = eye[eye[:, 0] > 0.55]
        assert len(spy) > 0 and 0.9 < spy[:, 1].mean() < 1.3

    def test_the_dome_is_banded_with_iron(self, hero_lib):
        iron = points(built(hero_lib, 'potter_kiln'), 'iron_forged')
        assert len(np.unique(np.round(iron[:, 1], 1))) >= 2 and radial(iron, 0.0, -0.1).max() > 0.86


class TestBoardsAndRack:
    def test_the_trolley_has_five_tiers_each_carrying_greenware(self, hero_lib):
        model = built(hero_lib, 'potter_drying_boards')
        ware = points(model, 'clay_green')
        tiers = {round(float(y), 2) for y in ware[:, 1] if min(abs(y - t) for t in (0.34, 0.6, 0.86, 1.12, 1.38)) < 0.002}
        assert len(tiers) == 5

    def test_the_trolley_stands_on_four_wheels(self, hero_lib):
        iron = points(built(hero_lib, 'potter_drying_boards'), 'iron_forged')
        low = iron[iron[:, 1] < 0.01]
        corners = {(int(np.sign(x)), int(np.sign(z))) for x, _y, z in low if abs(x) > 0.5 and abs(z) > 0.1}
        assert len(corners) == 4


class TestClayAndGlaze:
    def test_the_clay_is_heaped_above_the_bin_rim(self, hero_lib):
        model = built(hero_lib, 'potter_clay_bin')
        assert points(model, 'clay_wet')[:, 1].max() > points(model, 'oak_dark')[:, 1].max() - 0.02

    def test_the_cloth_lies_over_the_left_half_and_hangs_over_the_front(self, hero_lib):
        cloth = points(built(hero_lib, 'potter_clay_bin'), 'burlap')
        assert cloth[:, 0].max() < 0.0 and cloth[:, 2].max() > 0.2

    def test_the_wedging_table_top_is_stone_at_working_height(self, hero_lib):
        model = built(hero_lib, 'potter_wedging_table')
        stone = points(model, 'stone_grey')
        assert stone[:, 1].max() == pytest.approx(0.84, abs=0.002) and np.ptp(stone[:, 0]) == pytest.approx(1.2, abs=0.01)
        assert points(model, 'clay_wet')[:, 1].min() >= 0.836

    def test_the_glaze_barrels_hold_their_glaze_below_the_rim(self, hero_lib):
        model = built(hero_lib, 'potter_glaze_tub')
        for glaze in ('glaze_white', 'glaze_green'):
            surface = points(model, glaze)
            surface = surface[surface[:, 1] > 0.3]
            assert len(surface) > 0 and surface[:, 1].max() < 0.6

    def test_the_ladle_lies_on_the_plank_across_the_white_barrel(self, hero_lib):
        copper = points(built(hero_lib, 'potter_glaze_tub'), 'copper')
        assert copper[:, 1].min() == pytest.approx(0.64, abs=0.005) and copper[:, 0].max() < 0.0


class TestParts:
    @pytest.mark.parametrize('kind', sorted(GREENWARE_KINDS))
    def test_a_piece_of_greenware_stands_on_its_base_and_is_as_tall_as_its_kind(self, hero_lib, kind):
        model = build_model(hero_lib, 'g', lambda f: greenware(f, (0.0, 0.5, 0.0), kind), levels=(0,))
        low, high = model.bounds()
        assert low[1] == pytest.approx(0.5, abs=0.001) and high[1] - 0.5 == pytest.approx(GREENWARE_KINDS[kind][1], abs=0.002)

    def test_greenware_scales_in_every_direction(self, hero_lib):
        small = build_model(hero_lib, 'g', lambda f: greenware(f, (0.0, 0.0, 0.0), 'jar', scale=0.5), levels=(0,)).bounds()
        big = build_model(hero_lib, 'g', lambda f: greenware(f, (0.0, 0.0, 0.0), 'jar'), levels=(0,)).bounds()
        assert (small[1][1] - small[0][1]) == pytest.approx(0.5 * (big[1][1] - big[0][1]), rel=0.02)

    def test_a_cloth_covers_the_top_of_its_box_and_hangs_over_the_front(self, hero_lib):
        model = build_model(hero_lib, 'c', lambda f: draped_cloth(f, 'burlap', (0.0, 0.5, 0.0), (0.4, 0.6, 0.3), fall=0.1), levels=(0,))
        low, high = model.bounds()
        assert low[0] == pytest.approx(0.0, abs=0.02) and high[0] == pytest.approx(0.4, abs=0.02) and high[2] > 0.3 and low[1] == pytest.approx(0.5, abs=0.001)
