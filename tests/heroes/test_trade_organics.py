"""The trades' organic models: stored meshes where there are any and stand-ins where there are not."""
import numpy as np
import pytest

from opengl_towns.heroes.model import build_model
from opengl_towns.heroes.trades import organics
from opengl_towns.heroes.trades.organics import ORGANICS, pending, place_organic, stored


def model_of(library, name, **size):
    return build_model(library, 'test', lambda f: place_organic(f, name, (0.0, 0.0, 0.0), **size))


def test_every_organic_is_stored_or_pending():
    assert set(stored()) | set(pending()) >= set(ORGANICS) and not set(stored()) & set(pending())


@pytest.mark.parametrize('name', sorted(ORGANICS))
class TestEachOrganic:
    def test_it_stands_at_the_height_it_is_given(self, hero_lib, name):
        low, high = model_of(hero_lib, name, height=0.6).bounds()
        assert low[1] == pytest.approx(0.0, abs=1e-4) and high[1] - low[1] == pytest.approx(0.6, rel=0.02)

    def test_it_is_centred_on_its_place(self, hero_lib, name):
        low, high = model_of(hero_lib, name, length=0.5).bounds()
        assert abs((low[0] + high[0]) / 2) < 0.02 and abs((low[2] + high[2]) / 2) < 0.02

    def test_it_hangs_from_a_point_when_anchored_at_its_top(self, hero_lib, name):
        model = build_model(hero_lib, 'hung', lambda f: place_organic(f, name, (0.0, 1.5, 0.0), height=0.5, anchor='top'))
        assert model.bounds()[1][1] == pytest.approx(1.5, abs=1e-4)

    def test_it_builds_three_levels_that_get_smaller(self, hero_lib, name):
        counts = [model_of(hero_lib, name, height=0.5).triangles(k) for k in range(3)]
        assert counts[0] >= counts[1] >= counts[2] > 0

    def test_it_turns(self, hero_lib, name):
        straight = model_of(hero_lib, name, length=0.5).bounds()
        turned = build_model(hero_lib, 't', lambda f: place_organic(f, name, (0.0, 0.0, 0.0), length=0.5, yaw=np.pi / 2)).bounds()
        assert np.ptp([straight[0][0], straight[1][0]]) == pytest.approx(np.ptp([turned[0][2], turned[1][2]]), rel=0.05)


def test_one_size_is_needed(hero_lib):
    with pytest.raises(ValueError, match='one size'):
        model_of(hero_lib, 'ham')
    with pytest.raises(ValueError, match='one size'):
        model_of(hero_lib, 'ham', height=0.3, width=0.3)


def test_an_anchor_is_one_of_three(hero_lib):
    with pytest.raises(ValueError, match='anchor'):
        build_model(hero_lib, 'x', lambda f: place_organic(f, 'ham', (0.0, 0.0, 0.0), height=0.3, anchor='side'))


def test_a_stored_skin_is_installed_where_materials_read_it(tmp_path):
    organics.install_organics(tmp_path)
    assert all((tmp_path / ('organic_%s_diff.jpg' % name)).exists() for name in stored())


def test_a_stand_in_is_drawn_in_a_plain_material(hero_lib):
    pending_names = pending()
    if not pending_names:
        pytest.skip('every model is stored')
    model = model_of(hero_lib, pending_names[0], height=0.5)
    assert {p.extras['material'] for p in model.levels[0].primitives} == {ORGANICS[pending_names[0]].material}


