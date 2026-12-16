"""The outbuildings and grounds of the Wyvern's Nest: every model builds at three levels, within its size, from the hero materials."""
from __future__ import annotations

from importlib.resources import files

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.garden_atlas import ATLAS_FILE, CELLS, MATERIAL, cell_uv
from openglcontext_towns.heroes.grounds import (
    BEDS,
    DEPTH,
    GROUNDS,
    HALF_WIDTH,
    Furnishing,
    Stamps,
    _rows,
    cylinder_solid,
    grounds_model,
    sphere_solid,
)
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.rng import Stream

#: How far a model's measured extent may differ from the size it states.
TOLERANCE = 0.15


@pytest.fixture(scope='module')
def models(hero_lib):
    return {name: grounds_model(hero_lib, name) for name in GROUNDS}


class TestRegistry:
    def test_the_required_models_are_registered(self):
        assert {'stable', 'woodpile', 'chopping_block', 'garden'} <= set(GROUNDS)

    def test_each_entry_is_a_furnishing_named_for_its_key(self):
        for key, furnishing in GROUNDS.items():
            assert isinstance(furnishing, Furnishing) and furnishing.name == key and furnishing.notes
            assert len(furnishing.size) == 3 and all(v > 0 for v in furnishing.size)


class TestLevels:
    def test_every_model_has_three_levels(self, models):
        assert all(len(model.levels) == 3 for model in models.values())

    def test_triangles_fall_with_each_level(self, models):
        for name, model in models.items():
            counts = [model.triangles(level) for level in range(3)]
            assert counts[0] > counts[1] > counts[2] > 0, (name, counts)

    def test_the_massing_is_under_five_percent_of_the_full_model(self, models):
        for name, model in models.items():
            assert model.triangles(2) < 0.05 * model.triangles(0), name

    def test_the_medium_level_keeps_roughly_two_fifths_of_the_stable_and_the_woodpile(self, models):
        for name in ('stable', 'woodpile'):
            share = models[name].triangles(1) / models[name].triangles(0)
            assert 0.25 < share < 0.55, (name, share)

    def test_the_garden_meets_its_triangle_budgets(self, models):
        garden = models['garden']
        assert garden.triangles(0) < 260_000
        assert garden.triangles(1) < 35_000
        assert garden.triangles(2) < 600

    def test_the_garden_is_dense_enough_to_be_a_hero(self, models):
        assert models['garden'].triangles(0) > 60_000


class TestSize:
    @pytest.mark.parametrize('name', sorted(GROUNDS))
    def test_the_bounds_are_the_stated_size_to_within_fifteen_percent(self, models, name):
        low, high = models[name].bounds()
        for measured, stated in zip(high - low, GROUNDS[name].size):
            assert abs(measured - stated) <= TOLERANCE * stated, (name, high - low, GROUNDS[name].size)

    @pytest.mark.parametrize('name', sorted(GROUNDS))
    def test_nothing_is_below_the_ground(self, models, name):
        assert models[name].bounds()[0][1] >= -0.05

    @pytest.mark.parametrize('name', sorted(set(GROUNDS) - {'garden'}))
    def test_a_model_is_centred_on_its_footprint(self, models, name):
        low, high = models[name].bounds()
        centre = (low + high) / 2
        size = np.asarray(GROUNDS[name].size)
        assert abs(centre[0]) <= 0.15 * size[0] and abs(centre[2]) <= 0.2 * size[2]

    def test_the_garden_has_its_gate_at_the_origin_on_the_front_edge(self, models):
        low, high = models['garden'].bounds()
        assert abs((low[0] + high[0]) / 2) < 0.5
        assert -0.05 <= high[2] <= 0.3 and low[2] < -25.0


class TestMaterials:
    def test_every_material_is_in_the_hero_library(self, models, hero_lib):
        for name, model in models.items():
            for level in model.levels:
                for primitive in level.primitives:
                    assert primitive.extras['material'] in hero_lib, (name, primitive.extras['material'])

    def test_a_card_material_is_the_masked_double_sided_atlas(self, hero_lib):
        for name in ('clump_leaf', 'clump_leaf_light', 'clump_flower_red'):
            assert hero_lib[name].mask and hero_lib[name].double_sided

    def test_the_full_garden_draws_leaf_cards(self, models):
        used = {p.extras['material'] for p in models['garden'].levels[0].primitives}
        assert {'clump_leaf', 'clump_leaf_light', MATERIAL} <= used

    def test_the_garden_s_heads_and_figure_are_stored_models(self, models):
        used = {p.extras['material'] for p in models['garden'].levels[0].primitives}
        assert {'org_cabbage', 'org_cabbage_white', 'org_lettuce', 'org_pumpkin', 'org_squash', 'org_onion_bulb', 'org_scarecrow'} <= used

    def test_every_cell_of_the_leaf_atlas_is_drawn_from_a_picture(self):
        atlas = np.asarray(Image.open(files('openglcontext_towns.heroes') / 'data' / ATLAS_FILE))
        for name in CELLS:
            left, top, right, bottom = cell_uv(name)
            cell = atlas[int(top * len(atlas)):int(bottom * len(atlas)), int(left * atlas.shape[1]):int(right * atlas.shape[1]), 3]
            assert 0.08 < (cell > 127).mean() < 0.9, name


class TestDeterminism:
    @pytest.mark.parametrize('name', ['woodpile', 'chopping_block', 'stable'])
    def test_a_model_builds_the_same_each_time(self, hero_lib, models, name):
        again = grounds_model(hero_lib, name)
        for first, second in zip(models[name].levels, again.levels):
            assert [p.extras['material'] for p in first.primitives] == [p.extras['material'] for p in second.primitives]
            for a, b in zip(first.primitives, second.primitives):
                assert np.array_equal(a.positions, b.positions)

    def test_the_garden_builds_the_same_each_time(self, hero_lib, models):
        again = grounds_model(hero_lib, 'garden')
        for a, b in zip(models['garden'].levels[1].primitives, again.levels[1].primitives):
            assert np.array_equal(a.positions, b.positions)

    def test_the_plants_of_two_streams_stand_in_different_places(self):
        """A bed planted from another stream is planted in other places, so two cabbage beds do not repeat each other."""
        bed = next(b for b in BEDS if b.crop == 'cabbage')
        first = [(round(x, 3), round(z, 3)) for x, z, _row, _s in _rows(bed, 0.6, 0.6, Stream(1, 'a'))]
        second = [(round(x, 3), round(z, 3)) for x, z, _row, _s in _rows(bed, 0.6, 0.6, Stream(1, 'b'))]
        assert first and first != second


class TestGardenBeds:
    def test_there_are_ten_to_fourteen_beds(self):
        assert 10 <= len(BEDS) <= 14

    def test_every_bed_lies_inside_the_fence(self):
        for bed in BEDS:
            assert -HALF_WIDTH + 0.5 < bed.x0 < bed.x1 < HALF_WIDTH - 0.5, bed
            assert -DEPTH + 0.5 < bed.z1 < bed.z0 < -0.5, bed

    def test_beds_do_not_overlap(self):
        for k, a in enumerate(BEDS):
            for b in BEDS[k + 1:]:
                assert a.x1 <= b.x0 or b.x1 <= a.x0 or a.z1 >= b.z0 or b.z1 >= a.z0, (a.name, b.name)

    def test_the_main_path_is_clear_of_the_beds(self):
        assert all(bed.x1 < -0.6 or bed.x0 > 0.6 for bed in BEDS)

    def test_no_vertex_of_the_garden_lies_outside_the_fence(self, models):
        low, high = models['garden'].bounds()
        assert low[0] >= -HALF_WIDTH - 0.3 and high[0] <= HALF_WIDTH + 0.3
        assert low[2] >= -DEPTH - 0.3 and high[2] <= 0.3

    def test_every_level_of_the_garden_stays_inside_the_fence(self, models):
        for level in models['garden'].levels:
            points = np.concatenate([p.positions for p in level.primitives])
            assert points[:, 0].min() >= -HALF_WIDTH - 0.3 and points[:, 0].max() <= HALF_WIDTH + 0.3
            assert points[:, 2].min() >= -DEPTH - 0.3 and points[:, 2].max() <= 0.3

    def test_the_garden_keeps_a_gate_opening_a_walker_can_pass(self, models):
        """Nothing taller than 0.3 m stands in the path 0.6 m either side of the origin until the first cross path."""
        level = models['garden'].levels[0]
        for primitive in level.primitives:
            if primitive.extras['material'].startswith(('clump_', 'leaf', 'flower_', 'soil')):
                p = primitive.positions
                inside = (np.abs(p[:, 0]) < 0.5) & (p[:, 2] > -7.0) & (p[:, 1] > 0.35)
                assert not inside.any(), primitive.extras['material']


class TestTemplates:
    def test_the_triangles_of_a_template_face_the_way_its_normals_point(self):
        for solid in (cylinder_solid(10, 1.0, 'both', True), cylinder_solid(6, 0.5, 'top', False), sphere_solid(8, 5)):
            tri = solid.indices.reshape(-1, 3)
            face = np.cross(solid.positions[tri[:, 1]] - solid.positions[tri[:, 0]], solid.positions[tri[:, 2]] - solid.positions[tri[:, 0]])
            assert (np.einsum('ij,ij->i', face, solid.normals[tri].sum(axis=1)) >= 0).all()

    def test_stamping_a_template_moves_it_to_the_position_and_scale(self, hero_lib):
        def build(frame: Frame) -> None:
            with Stamps(frame) as stamps:
                stamps.add('hay', sphere_solid(8, 5), (1.0, 2.0, 3.0), scale=(0.5, 1.0, 0.25))
        low, high = build_model(hero_lib, 'ball', build, levels=(0,)).bounds()
        assert np.allclose((low + high) / 2, (1.0, 2.0, 3.0), atol=0.02)
        assert np.allclose(high - low, (1.0, 2.0, 0.5), atol=0.08)

    def test_a_rod_runs_from_its_start_to_its_end(self, hero_lib):
        def build(frame: Frame) -> None:
            with Stamps(frame) as stamps:
                stamps.rod('oak_dark', (0.0, 0.0, 0.0), (0.0, 2.0, 0.0), 0.05, sides=8)
        low, high = build_model(hero_lib, 'rod', build, levels=(0,)).bounds()
        assert np.allclose((low[1], high[1]), (0.0, 2.0), atol=1e-4) and high[0] <= 0.06

    def test_a_leaf_card_is_drawn_from_both_sides(self, hero_lib):
        """The engine flips the shading normal of a back face, so a card is two quads wound opposite ways."""
        def build(frame: Frame) -> None:
            with Stamps(frame) as stamps:
                stamps.card('leaf', (0.0, 0.5, 0.0), 1.0, 1.0)
        model = build_model(hero_lib, 'card', build, levels=(0,))
        assert model.triangles(0) == 4
