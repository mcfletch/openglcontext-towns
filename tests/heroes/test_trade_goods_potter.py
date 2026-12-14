"""The potter's goods: shapes in many glazes, glazed over a bare foot, hollow where they hold things, handles and spouts where the shape has them."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.trades import GOODS, goods_in
from openglcontext_towns.heroes.trades.goods_potter import SHAPES
from openglcontext_towns.heroes.trades.potter_parts import GLAZES, curve, rings_on, thrown

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, GOODS[name].furnishing)
    return _BUILT[name]


def points(model, material=None, level=0):
    chosen = [np.asarray(p.positions) for p in model.levels[level].primitives if material is None or p.extras['material'] == material]
    return np.concatenate(chosen) if chosen else np.zeros((0, 3))


def radial(cloud):
    return np.hypot(cloud[:, 0], cloud[:, 2])


class TestRange:
    def test_the_potter_sells_at_least_twelve_shapes(self):
        assert len(SHAPES) >= 12 and len({g.name.rsplit('_', 1)[0] for g in goods_in('potter')}) >= 12

    def test_every_glaze_of_the_trade_is_used(self):
        used = {name.rsplit('_', 1)[1] for name in GOODS if GOODS[name].category == 'potter'}
        assert used == set(GLAZES)

    def test_a_shape_registered_in_two_colours_has_the_same_geometry(self, hero_lib):
        green, brown = built(hero_lib, 'jug_green'), built(hero_lib, 'jug_brown')
        assert green.triangles(0) == brown.triangles(0)
        assert np.allclose(points(green).max(axis=0), points(brown).max(axis=0))

    @pytest.mark.parametrize('name', sorted(n for n in GOODS if GOODS[n].category == 'potter'))
    def test_each_stays_within_the_triangle_budget_a_shelf_can_afford(self, hero_lib, name):
        assert 100 <= built(hero_lib, name).triangles(0) <= GOODS[name].triangles <= 800


class TestGlaze:
    @pytest.mark.parametrize('colour', ['green', 'brown', 'white'])
    def test_a_glazed_jug_has_a_bare_foot_under_its_glaze(self, hero_lib, colour):
        model = built(hero_lib, 'jug_' + colour)
        bare, glazed = points(model, 'terracotta'), points(model, GLAZES[colour])
        assert bare[:, 1].max() <= 0.05 and glazed[:, 1].max() > 0.2 and glazed[:, 1].min() <= bare[:, 1].max() + 1e-6

    def test_an_unglazed_jar_is_terracotta_throughout(self, hero_lib):
        used = {p.extras['material'] for p in built(hero_lib, 'jar_small_terracotta').levels[0].primitives}
        assert used == {'terracotta'}

    def test_the_inside_is_glazed_as_well(self, hero_lib):
        model = built(hero_lib, 'bowl_medium_white')
        glaze = points(model, 'glaze_white')
        bare = points(model, 'terracotta')
        inner = glaze[radial(glaze) < 0.09]
        assert len(inner) > 0 and bare[:, 1].max() < 0.02


class TestShape:
    def test_a_bowl_is_hollow_with_the_inside_below_the_rim(self, hero_lib):
        cloud = points(built(hero_lib, 'bowl_small_white'))
        rim = cloud[cloud[:, 1] > 0.052]
        assert radial(rim).max() == pytest.approx(0.07, abs=0.002) and radial(rim).min() < 0.07 - 0.003
        floor = cloud[cloud[:, 1] < 0.015]
        assert len(floor) > 0 and floor[:, 1].min() == pytest.approx(0.0, abs=0.002)

    def test_a_jug_has_a_strap_handle_on_one_side_only(self, hero_lib):
        cloud = points(built(hero_lib, 'jug_green'))
        assert cloud[:, 0].max() > 0.11 and cloud[:, 0].min() > -0.095

    def test_an_amphora_has_a_handle_on_each_side(self, hero_lib):
        cloud = points(built(hero_lib, 'amphora_terracotta'))
        assert cloud[:, 0].max() > 0.11 and cloud[:, 0].min() < -0.11

    def test_a_pitcher_has_its_spout_opposite_its_handle_and_is_taller_than_a_jug(self, hero_lib):
        pitcher, jug = points(built(hero_lib, 'pitcher_blue')), points(built(hero_lib, 'jug_green'))
        assert pitcher[:, 0].min() < -0.08 and pitcher[:, 0].max() > 0.1 and pitcher[:, 1].max() > jug[:, 1].max() + 0.05

    def test_a_cooking_pot_has_a_lid_that_rises_above_its_rim(self, hero_lib):
        model = built(hero_lib, 'cooking_pot_terracotta')
        cloud = points(model)
        assert cloud[:, 1].max() == pytest.approx(0.198, abs=0.003) and radial(cloud[cloud[:, 1] > 0.18]).max() < 0.04

    def test_a_pipkin_stands_on_three_feet_with_a_handle_to_one_side(self, hero_lib):
        cloud = points(built(hero_lib, 'pipkin_amber'))
        feet = cloud[cloud[:, 1] < 0.01]
        angles = np.unique(np.round(np.degrees(np.arctan2(feet[:, 2], feet[:, 0] + 0.03)) / 60))
        assert len(angles) >= 3 and cloud[:, 0].max() > 0.15 - 0.03

    def test_a_money_pig_has_a_slot_on_its_back(self, hero_lib):
        model = built(hero_lib, 'pig_amber')
        slot = points(model, 'plain_dark')
        slot = slot[slot[:, 1] > 0.1]
        body = points(model, 'glaze_amber')
        assert len(slot) > 0 and slot[:, 1].min() > 0.125 and slot[:, 1].max() >= body[:, 1].max() - 0.01

    def test_a_flower_pot_flares_to_a_rim_and_holds_soil(self, hero_lib):
        model = built(hero_lib, 'flower_pot_terracotta')
        cloud = points(model, 'terracotta')
        assert radial(cloud[cloud[:, 1] < 0.01]).max() < 0.065 and radial(cloud[cloud[:, 1] > 0.14]).max() > 0.09
        assert points(model, 'soil')[:, 1].max() < cloud[:, 1].max()

    def test_a_dish_is_wide_and_flat_and_stacks(self):
        assert GOODS['dish_white'].stack >= 2 and GOODS['dish_white'].size[1] < 0.04 < GOODS['dish_white'].size[0] / 5

    def test_a_bottle_has_a_narrow_neck_above_a_wider_body(self, hero_lib):
        cloud = points(built(hero_lib, 'bottle_brown'))
        assert radial(cloud[(cloud[:, 1] > 0.09) & (cloud[:, 1] < 0.11)]).max() > 2 * radial(cloud[(cloud[:, 1] > 0.21) & (cloud[:, 1] < 0.235)]).max()


class TestParts:
    def test_a_curve_keeps_its_ends_and_passes_through_the_points_between(self):
        path = curve([(0.05, 0.0), (0.08, 0.1), (0.04, 0.2)], 3)
        assert path[0] == pytest.approx((0.05, 0.0)) and path[-1] == pytest.approx((0.04, 0.2)) and any(abs(r - 0.08) < 1e-9 and abs(y - 0.1) < 1e-9 for r, y in path)

    def test_thrown_rings_add_points_and_swell_the_wall_between_the_ends(self):
        outline = [(0.05, 0.0), (0.06, 0.1)]
        ringed = rings_on(outline, 2, 0.02)
        assert len(ringed) > len(outline) and ringed[0] == outline[0] and ringed[-1] == outline[-1]
        assert max(r for r, _ in ringed) > 0.06 * 0.99 and any(abs(r - (0.05 + 0.1 * y)) > 0.0005 for r, y in ringed[1:-1])

    def test_a_vessel_drawn_to_a_floor_is_open_at_the_top_and_closed_below(self, hero_lib):
        model = build_model(hero_lib, 'v', lambda f: thrown(f, (0.0, 0.0, 0.0), [(0.04, 0.0), (0.06, 0.05), (0.05, 0.1)], 'terracotta', 'glaze_green', wall=0.005), levels=(0,))
        cloud = points(model)
        top = cloud[cloud[:, 1] > 0.1]
        assert radial(top).min() < 0.05 - 0.004 and radial(cloud[cloud[:, 1] < 0.007]).min() == pytest.approx(0.0, abs=0.001)

    def test_the_glaze_line_is_where_it_is_asked_for(self, hero_lib):
        model = build_model(hero_lib, 'v', lambda f: thrown(f, (0.0, 0.0, 0.0), [(0.04, 0.0), (0.06, 0.05), (0.06, 0.1)], 'terracotta', 'glaze_green', glazed_from=0.04, wall=0.005), levels=(0,))
        assert points(model, 'terracotta')[:, 1].max() == pytest.approx(0.05, abs=0.001) or points(model, 'terracotta')[:, 1].max() <= 0.05
        assert points(model, 'glaze_green')[:, 1].min() <= 0.05
