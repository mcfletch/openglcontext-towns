"""The shop's bottles: lathe-turned glass with a liquid and a closure, in sizes from 4 to 14 cm, none a faceted prism."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes import furnishings_shop_hearth, furnishings_shop_pieces  # noqa: F401 - importing registers the pieces
from openglcontext_towns.heroes.furnishings_shop import SHOP_PIECES, shop_model
from openglcontext_towns.heroes.furnishings_shop_glass import SHAPES, Vessel, vessel
from openglcontext_towns.heroes.model import build_model

VESSELS = ('eye_jar', 'jar_odd', 'newt_jar', 'toad_jar', 'bottled_light', 'vial_teal', 'vial_violet', 'vial_amber', 'vial_green')


@pytest.fixture(scope='module')
def models(hero_lib):
    return {name: shop_model(hero_lib, name) for name in VESSELS}


def materials(model, level=0):
    return {p.extras['material'] for p in model.levels[level].primitives}


def shell(model, glass):
    return next(p for p in model.levels[0].primitives if p.extras['material'] == glass)


class TestEachVessel:
    @pytest.mark.parametrize('name', VESSELS)
    def test_it_is_between_four_and_fourteen_centimetres_tall(self, models, name):
        low, high = models[name].bounds()
        assert 0.04 <= high[1] - low[1] <= 0.14

    @pytest.mark.parametrize('name', VESSELS)
    def test_it_has_a_glass_wall_a_cork_and_a_glint(self, models, name):
        used = materials(models[name])
        assert any(m.startswith('vessel_glass_') for m in used) and 'cork' in used and 'glass_glint' in used

    @pytest.mark.parametrize('name', VESSELS)
    def test_the_glass_is_round_with_at_least_sixteen_sides_and_shaded_smoothly(self, models, name):
        glass = next(m for m in materials(models[name]) if m.startswith('vessel_glass_'))
        prim = shell(models[name], glass)
        pos = np.asarray(prim.positions)
        centre = pos[:, [0, 2]].mean(axis=0)
        widest = pos[np.argmax(np.hypot(*(pos[:, [0, 2]] - centre).T))]
        ring = pos[np.abs(pos[:, 1] - widest[1]) < 1e-5]
        angles = {round(math.atan2(p[2] - centre[1], p[0] - centre[0]), 3) for p in ring}
        assert len(angles) >= 16
        normals = np.asarray(prim.attributes['NORMAL'])
        assert len({tuple(np.round(n, 3)) for n in normals}) > 0.5 * len(normals)

    @pytest.mark.parametrize('name', VESSELS)
    def test_the_finest_level_spends_more_triangles_than_a_prism_would(self, models, name):
        assert models[name].triangles(0) >= 1400 and models[name].triangles(1) <= 0.45 * models[name].triangles(0)

    @pytest.mark.parametrize('name', ('vial_teal', 'vial_violet', 'vial_amber', 'vial_green'))
    def test_a_shimmering_phial_is_lit_by_its_own_liquid_map(self, hero_lib, models, name):
        liquid = next(m for m in materials(models[name]) if m.startswith('potion_'))
        assert hero_lib[liquid].texture == liquid
        assert (hero_lib.textures / ('%s_emi.png' % liquid)).exists()

    @pytest.mark.parametrize('name', ('eye_jar', 'newt_jar', 'toad_jar'))
    def test_an_ordinary_jar_holds_a_murky_liquid_that_does_not_glow(self, hero_lib, models, name):
        liquid = next(m for m in materials(models[name]) if m.startswith('murk_'))
        assert hero_lib[liquid].emissive == (0.0, 0.0, 0.0) and not (hero_lib.textures / 'liquid_murk_emi.png').exists()

    def test_the_bottled_light_glows_inside_its_flask(self, models):
        used = materials(models['bottled_light'])
        assert {'light_orb', 'ws_halo_amber'} <= used
        low, high = models['bottled_light'].bounds()
        orb = shell(models['bottled_light'], 'light_orb')
        assert np.asarray(orb.positions)[:, 1].max() < high[1] - 0.04

    def test_the_jars_carry_a_paper_label_and_the_odd_one_is_in_another_hand(self, models):
        assert 'label_neat' in materials(models['eye_jar']) and 'label_spiky' in materials(models['jar_odd'])


@pytest.fixture(scope='module')
def drawn(hero_lib):
    out = []

    def build(f):
        out.append(vessel(f, 0.0, 0.0, 0.0, shape='round', radius=0.04, height=0.1, glass='vessel_glass_clear', liquid='murk_green', fill=0.7))

    build_model(hero_lib, 'v', build, levels=(0,))
    return out[0]


class TestTheVesselFunction:
    def test_it_says_where_the_liquid_stands(self, drawn):
        assert isinstance(drawn, Vessel) and drawn.fill_y == pytest.approx(0.07)

    def test_the_inside_is_narrower_than_the_outside_by_the_wall_and_closed_above_the_lip(self, drawn):
        assert 0.03 < drawn.inner_radius(0.034) < 0.04
        assert drawn.inner_radius(0.2) == 0.0 and drawn.inner_radius(-0.01) == 0.0

    @pytest.mark.parametrize('shape', sorted(SHAPES))
    def test_every_shape_rises_from_the_base_to_its_lip_after_its_pushed_in_base_without_turning_back(self, shape):
        controls, neck = SHAPES[shape]
        heights = [y for _, y in controls][1:]
        assert controls[0][0] == 0.0 and controls[0][1] > controls[1][1], 'the base is pushed in at its centre'
        assert heights == sorted(heights) and heights[-1] == 1.0 and 0.0 < neck < 1.0
        assert max(r for r, _ in controls) == pytest.approx(1.0, abs=0.01)


def test_every_registered_vessel_is_a_piece_of_the_shop():
    assert set(VESSELS) <= set(SHOP_PIECES)
