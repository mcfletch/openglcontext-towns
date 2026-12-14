"""The trades' organic models: stored meshes where there are any and stand-ins where there are not."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.heroes import organics
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.organics import ORGANICS, load_organic, pending, place_organic, stored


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


#: The stored models whose height is the largest dimension, those that hang and the statue that stands; every other model lies, its length along z.
HANGING = {'pig_carcass', 'sheep_carcass', 'beef_side', 'ham', 'hare', 'eagle_finial'}


@pytest.mark.parametrize('name', sorted(set(stored()) & set(ORGANICS)))
class TestEachStoredModel:
    def test_its_levels_shrink(self, name):
        counts = [len(level.triangles) for level in load_organic(name).levels]
        assert counts[0] > counts[1] > counts[2] > 0

    def test_its_coarsest_level_is_at_most_sixty_triangles(self, name):
        assert len(load_organic(name).levels[2].triangles) <= 60

    def test_its_finest_level_wears_a_skin_and_the_others_vertex_colours(self, name):
        fine, middle, coarse = load_organic(name).levels
        assert fine.uvs is not None and fine.colours is None
        assert middle.colours is not None and coarse.colours is not None and middle.uvs is None and coarse.uvs is None

    def test_its_skin_is_a_square_of_the_size_a_material_reads(self, name):
        skin = Image.open(BytesIO(load_organic(name).skin))
        assert skin.width == skin.height and skin.width in (512, 1024)

    def test_its_texture_coordinates_lie_in_the_skin(self, name):
        uvs = load_organic(name).levels[0].uvs
        assert uvs.min() >= 0.0 and uvs.max() <= 1.0

    def test_it_stands_on_y_zero_in_every_level(self, name):
        floors = [level.positions[:, 1].min() for level in load_organic(name).levels]
        assert floors == pytest.approx([0.0, 0.0, 0.0], abs=1e-5)

    def test_every_level_spans_the_box_of_the_finest(self, name):
        levels = load_organic(name).levels
        for level in levels[1:]:
            assert level.positions.min(axis=0) == pytest.approx(levels[0].positions.min(axis=0), abs=1e-5)
            assert level.positions.max(axis=0) == pytest.approx(levels[0].positions.max(axis=0), abs=1e-5)

    def test_its_stand_in_has_the_proportions_of_the_model(self, name):
        assert load_organic(name).extent == pytest.approx(ORGANICS[name].extent, abs=0.01)

    def test_it_is_centred_on_x_and_z(self, name):
        low, high = (load_organic(name).levels[0].positions.min(axis=0), load_organic(name).levels[0].positions.max(axis=0))
        assert (low[0] + high[0]) / 2 == pytest.approx(0.0, abs=1e-4) and (low[2] + high[2]) / 2 == pytest.approx(0.0, abs=1e-4)

    def test_its_largest_dimension_is_one(self, name):
        assert load_organic(name).extent.max() == pytest.approx(1.0, abs=1e-4)

    def test_it_is_tallest_when_it_hangs_and_longest_along_z_when_it_lies(self, name):
        extent = load_organic(name).extent
        assert (extent[1] if name in HANGING else extent[2]) == pytest.approx(1.0, abs=1e-4)

    def test_its_triangles_index_its_vertices_and_its_normals_are_unit(self, name):
        for level in load_organic(name).levels:
            assert level.triangles.max() < len(level.positions) == len(level.normals)
            assert np.allclose(np.linalg.norm(level.normals, axis=1), 1.0, atol=1e-3)
