"""The workshop's models: each builds at three levels of detail within its triangle budget, to its measured size, from the hero library's materials."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from opengl_towns.heroes.furnishings_workshop import WORKSHOP, WORKSHOP_PIECES, workshop_model
from opengl_towns.heroes.furnishings_workshop_bounds import BOUNDS
from opengl_towns.heroes.furnishings_workshop_cases import LOW_WIDTH, TALL_WIDTHS, case_name
from opengl_towns.heroes.furnishings_workshop_hangings import (
    DRAPE_POLE,
    LANTERN_CHAIN,
    LANTERN_CORE,
    drape_name,
    lantern_name,
)
from opengl_towns.heroes.model import Model

_BUILT: dict[str, Model] = {}

#: Models whose origin is not the middle of the footprint: they hang from a wall or are cut off at the pole.
OFF_CENTRE = {'drape', 'mirror'}
#: What gives light: the materials that glow.
GLOWING = ('ws_glow_', 'ws_gem_', 'ws_liquid_', 'ws_flame_', 'ws_eye_', 'ws_jelly', 'ws_circle')
#: Models whose creature has no eye of its own that glows: the eyeball is the eye, the jelly glows all over, and the tank's thing is under water.
NO_EYE = {'ws_cage_eyeball', 'ws_jar_jelly', 'ws_tank_tentacle'}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = workshop_model(library, name)
    return _BUILT[name]


def used(model: Model, level: int = 0) -> set[str]:
    return {p.extras['material'] for p in model.levels[level].primitives}


class TestRegistry:
    def test_every_model_has_a_kind_a_budget_and_notes(self):
        for name, record in WORKSHOP.items():
            assert record.kind and record.budget > 0 and WORKSHOP_PIECES[name].notes, name

    def test_the_registries_agree(self):
        assert set(WORKSHOP) == set(WORKSHOP_PIECES) == set(BOUNDS)

    def test_the_workshop_has_the_pieces_the_room_is_made_of(self):
        kinds = Counter(record.kind for record in WORKSHOP.values())
        for kind in ('bookcase', 'table', 'bed', 'bed-corner', 'dresser', 'apparatus', 'book', 'paper', 'dish', 'cage', 'drape', 'lantern', 'circle', 'ritual', 'mirror', 'chair'):
            assert kinds[kind] >= 1, kind
        assert kinds['bookcase'] >= 10 and kinds['dish'] >= 8 and kinds['apparatus'] >= 8 and kinds['cage'] >= 8 and kinds['drape'] == 4 and kinds['lantern'] == 4

    def test_there_is_a_bookcase_bay_for_every_width_the_plan_takes(self):
        for width in TALL_WIDTHS:
            assert case_name(width, 'a') in WORKSHOP
        assert case_name(LOW_WIDTH, 'a', True) in WORKSHOP and case_name(LOW_WIDTH, 'b', True) in WORKSHOP

    def test_each_window_colour_has_a_drawn_and_an_open_drape(self):
        for colour in ('wine', 'midnight'):
            assert drape_name(colour, 'drawn') in WORKSHOP and drape_name(colour, 'open') in WORKSHOP

    def test_a_lantern_glows_each_of_the_four_colours_of_the_plan(self):
        assert {name for name in WORKSHOP if name.startswith('ws_lantern_')} == {lantern_name(c) for c in ('violet', 'teal', 'green', 'amber')}

    def test_a_model_registered_twice_is_refused(self):
        from opengl_towns.heroes.furnishings_workshop_shapes import workshop

        with pytest.raises(ValueError, match='registered twice'):
            workshop('ws_bed', (1.0, 1.0, 1.0), 'again', kind='bed')(lambda f: None)


@pytest.mark.parametrize('name', sorted(WORKSHOP))
class TestEachModel:
    def test_it_builds_at_three_levels_that_get_smaller(self, hero_lib, name):
        model = built(hero_lib, name)
        counts = [model.triangles(level) for level in range(3)]
        assert len(model.levels) == 3 and counts[0] > counts[1] > counts[2] > 0, counts

    def test_the_levels_meet_their_budgets(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert counts[0] <= WORKSHOP[name].budget and counts[1] <= 0.72 * counts[0] and counts[2] <= 120, counts

    def test_it_stands_within_its_size(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        size = np.asarray(WORKSHOP_PIECES[name].size)
        assert np.all(np.abs((high - low) - size) <= 0.15 * size + 0.01), ((high - low), size)

    def test_its_measured_bounds_are_those_the_layout_reads(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        assert np.allclose(np.concatenate([low, high]), BOUNDS[name], atol=0.011), (np.round(np.concatenate([low, high]), 3), BOUNDS[name])

    def test_it_rests_on_the_floor_or_hangs_from_its_highest_point(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        assert low[1] >= -0.01, low[1]
        if WORKSHOP[name].rests == 'hanging':
            assert high[1] == pytest.approx(WORKSHOP_PIECES[name].size[1], abs=0.1)

    def test_it_is_centred_on_its_footprint_unless_it_hangs_from_a_wall(self, hero_lib, name):
        if WORKSHOP[name].kind in OFF_CENTRE:
            pytest.skip('hangs from a wall')
        low, high = built(hero_lib, name).bounds()
        centre = (low + high) / 2
        w, _, d = WORKSHOP_PIECES[name].size
        assert abs(centre[0]) <= 0.2 * max(1.0, w) and abs(centre[2]) <= 0.2 * max(1.0, d) + 0.05, centre

    def test_every_material_is_in_the_hero_library(self, hero_lib, name):
        model = built(hero_lib, name)
        assert [m for level in range(3) for m in used(model, level) if m not in hero_lib] == []

    def test_two_builds_are_identical(self, hero_lib, name):
        first, second = built(hero_lib, name), workshop_model(hero_lib, name)
        for a, b in zip(first.levels, second.levels, strict=True):
            for p, q in zip(a.primitives, b.primitives, strict=True):
                assert np.array_equal(np.asarray(p.positions), np.asarray(q.positions)) and np.array_equal(np.asarray(p.indices), np.asarray(q.indices))

    def test_its_normals_are_unit_length_and_its_texture_coordinates_finite(self, hero_lib, name):
        for primitive in built(hero_lib, name).levels[0].primitives:
            normals = np.asarray(primitive.normals)
            assert np.all(np.isfinite(np.asarray(primitive.positions))) and np.all(np.isfinite(np.asarray(primitive.texcoords)))
            assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3), primitive.extras

    def test_a_glowing_model_draws_with_a_glowing_material(self, hero_lib, name):
        if 'glow' not in WORKSHOP[name].tags:
            pytest.skip('does not glow')
        assert any(m.startswith(GLOWING) for m in used(built(hero_lib, name))), used(built(hero_lib, name))

    def test_a_creature_in_a_cage_has_a_glowing_eye(self, hero_lib, name):
        if 'creature' not in WORKSHOP[name].tags or name in NO_EYE:
            pytest.skip('no eye to glow')
        assert any(m.startswith('ws_eye_') for m in used(built(hero_lib, name))), used(built(hero_lib, name))


class TestShapes:
    def test_a_table_top_is_level(self, hero_lib):
        from opengl_towns.heroes.shop.workshop_layout import TABLE_TOPS

        for name, top in TABLE_TOPS.items():
            model = built(hero_lib, name)
            heights = []
            for primitive in model.levels[0].primitives:
                position, normal = np.asarray(primitive.positions), np.asarray(primitive.normals)
                up = (normal[:, 1] > 0.95) & (position[:, 1] > top - 0.004) & (position[:, 1] < top + 0.004)
                heights.extend(position[up, 1])
            assert len(heights) >= 4 and max(heights) - min(heights) <= 0.004, (name, min(heights, default=0), max(heights, default=0))

    def test_the_drape_pole_is_at_the_height_the_plan_gives(self, hero_lib):
        for state in ('drawn', 'open'):
            _, high = built(hero_lib, drape_name('wine', state)).bounds()
            assert DRAPE_POLE <= high[1] <= DRAPE_POLE + 0.1

    def test_a_drawn_drape_covers_the_width_of_a_window_and_stays_in_the_room_depth(self, hero_lib):
        low, high = built(hero_lib, drape_name('wine', 'drawn')).bounds()
        assert high[0] - low[0] >= 1.7 and low[2] >= -0.5 and high[2] <= 0.15

    def test_an_open_drape_leaves_the_window_clear(self, hero_lib):
        model = built(hero_lib, drape_name('wine', 'open'))
        cloth = [p for p in model.levels[0].primitives if p.extras['material'] == 'velvet_wine']
        assert cloth
        x = np.concatenate([np.asarray(p.positions)[:, 0] for p in cloth])
        assert not np.any(np.abs(x) < 0.45)

    def test_a_lantern_hangs_from_a_chain_on_the_ceiling_above_its_core(self, hero_lib):
        low, high = built(hero_lib, lantern_name('teal')).bounds()
        assert low[1] == pytest.approx(0.0, abs=0.01) and high[1] == pytest.approx(LANTERN_CORE + LANTERN_CHAIN, abs=0.03)

    def test_the_circle_decal_is_a_disc_of_the_plans_radius(self, hero_lib):
        low, high = built(hero_lib, 'ws_circle').bounds()
        assert (high[0] - low[0]) / 2 == pytest.approx(1.5, abs=0.01) and high[1] - low[1] < 0.01
        assert 'ws_circle' in used(built(hero_lib, 'ws_circle'))

    def test_a_book_stands_on_its_tail_and_a_bay_holds_many(self, hero_lib):
        tall = built(hero_lib, case_name(104, 'a'))
        assert tall.triangles(0) >= 3000 and 'ws_gilt' in used(tall)
        assert len({m for m in used(tall) if m.startswith('ws_book_')}) >= 4

    def test_the_bookcases_leave_a_gap_between_neighbours_of_the_plans_spacing(self, hero_lib):
        for width in TALL_WIDTHS:
            low, high = built(hero_lib, case_name(width, 'a')).bounds()
            assert high[0] - low[0] <= width / 100.0 + 0.03

    def test_two_variants_of_a_bay_hold_different_books(self, hero_lib):
        a, b = built(hero_lib, case_name(104, 'a')), built(hero_lib, case_name(104, 'b'))
        assert a.triangles(0) != b.triangles(0)
