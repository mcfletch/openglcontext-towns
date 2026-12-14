"""The workshop's models: each builds at three levels of detail within its triangle budget, to its measured size, from the hero library's materials."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings_workshop import WORKSHOP, WORKSHOP_PIECES, workshop_model
from openglcontext_towns.heroes.furnishings_workshop_books import (
    FORMS,
    SHELF_CLEARS,
    flat_name,
    form_name,
    random_spec,
    shelf_name,
)
from openglcontext_towns.heroes.furnishings_workshop_bounds import BOUNDS
from openglcontext_towns.heroes.furnishings_workshop_cases import (
    LOW_WIDTH,
    TALL_WIDTHS,
    case_name,
    shelf_boards,
)
from openglcontext_towns.heroes.furnishings_workshop_hangings import (
    DRAPE_POLE,
    LANTERN_CHAIN,
    LANTERN_CORE,
    drape_name,
    lantern_name,
)
from openglcontext_towns.heroes.model import Model

_BUILT: dict[str, Model] = {}

#: Models whose origin is not the middle of the footprint: they hang from a wall or are cut off at the pole.
OFF_CENTRE = {'drape', 'mirror'}
#: What gives light: the materials that glow.
GLOWING = ('ws_glow_', 'ws_gem_', 'ws_liquid_', 'ws_flame_', 'ws_eye_', 'ws_jelly', 'ws_circle', 'ws_runestone')
#: Models whose creature has neither: the eyeball is the eye, the jelly glows all over, and the tank's thing is under water.
NO_EYE = {'ws_cage_eyeball', 'ws_jar_jelly', 'ws_tank_tentacle'}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = workshop_model(library, name)
    return _BUILT[name]


def used(model: Model, level: int = 0) -> set[str]:
    return {p.extras['material'] for part in (model, *model.parts.values()) for p in part.levels[level].primitives}


class TestRegistry:
    def test_every_model_has_a_kind_a_budget_and_notes(self):
        for name, record in WORKSHOP.items():
            assert record.kind and record.budget > 0 and WORKSHOP_PIECES[name].notes, name

    def test_the_registries_agree(self):
        assert set(WORKSHOP) == set(WORKSHOP_PIECES) == set(BOUNDS)

    def test_the_workshop_has_the_pieces_the_room_is_made_of(self):
        kinds = Counter(record.kind for record in WORKSHOP.values())
        for kind in ('bookcase', 'table', 'bed', 'bed-corner', 'dresser', 'apparatus', 'book', 'paper', 'dish', 'cage', 'drape', 'lantern', 'circle', 'ritual', 'mirror', 'chair', 'shelf', 'chart', 'board', 'slate',
                     'notes', 'hose', 'wire', 'dried', 'skeleton', 'creature'):
            assert kinds[kind] >= 1, kind
        assert kinds['bookcase'] >= 10 and kinds['dish'] >= 8 and kinds['apparatus'] >= 23 and kinds['cage'] >= 8 and kinds['drape'] == 4 and kinds['lantern'] == 4
        assert kinds['book'] >= 24 and kinds['shelf'] >= 20 and kinds['chart'] >= 14 and kinds['paper'] >= 15 and kinds['dried'] == 3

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
        from openglcontext_towns.heroes.furnishings_workshop_shapes import workshop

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
        got = high - low
        if WORKSHOP[name].kind == 'shelf':
            # a run of books fills most of its opening's width and height and stays inside the shelf's depth
            assert got[0] <= size[0] + 0.04 and got[0] >= 0.8 * size[0] and got[1] <= size[1] + 0.02 and got[1] >= 0.65 * size[1] and got[2] <= 0.40, (got, size)
            return
        assert np.all(np.abs(got - size) <= 0.15 * size + 0.01), (got, size)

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

    def test_a_creature_has_a_painted_skin_or_a_glowing_eye(self, hero_lib, name):
        if 'creature' not in WORKSHOP[name].tags or name in NO_EYE:
            pytest.skip('no creature to look at')
        assert any(m.startswith(('org_', 'ws_eye_')) for m in used(built(hero_lib, name))), used(built(hero_lib, name))


class TestShapes:
    def test_a_table_top_is_level(self, hero_lib):
        from openglcontext_towns.heroes.shop.workshop_layout import TABLE_TOPS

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

    def test_a_run_of_books_holds_many_books_dressed_from_the_shared_atlases(self, hero_lib):
        run = built(hero_lib, shelf_name(98, 37, 'a'))
        assert run.triangles(0) >= 1200 and {'ws_book_spines', 'ws_book_covers', 'ws_page_edge'} <= used(run)
        spines = [p for p in run.levels[0].primitives if p.extras['material'] == 'ws_book_spines']
        assert sum(len(np.asarray(p.positions)) for p in spines) // 10 >= 12

    def test_the_bookcases_leave_a_gap_between_neighbours_of_the_plans_spacing(self, hero_lib):
        for width in TALL_WIDTHS:
            low, high = built(hero_lib, case_name(width, 'a')).bounds()
            assert high[0] - low[0] <= width / 100.0 + 0.03

    def test_the_variants_of_a_bay_set_their_shelves_at_different_heights(self):
        boards = {v: [round(b, 3) for b, _, _ in shelf_boards(v)] for v in 'abc'}
        assert len({tuple(b) for b in boards.values()}) == 3
        for variant in 'abc':
            assert shelf_boards(variant)[-1][1] + shelf_boards(variant)[-1][2] == pytest.approx(2.1, abs=0.005)
            assert shelf_boards(variant)[0][0] >= 0.11
        assert shelf_boards('a', True)[-1][1] + shelf_boards('a', True)[-1][2] == pytest.approx(0.81, abs=0.005)

    def test_every_clear_height_a_bay_gives_is_one_a_run_is_built_for(self):
        clears = {round(c * 100) for v in 'abc' for _, _, c in shelf_boards(v)} | {round(c * 100) for _, _, c in shelf_boards('a', True)}
        assert clears <= set(SHELF_CLEARS)


class TestTheBooks:
    def test_there_are_twelve_forms_each_standing_and_lying(self):
        assert len(FORMS) == 12
        for form in FORMS:
            assert form_name(form.name) in WORKSHOP and flat_name(form.name) in WORKSHOP

    def test_a_book_is_between_fourteen_and_thirty_eight_centimetres_tall_and_one_and_nine_thick(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            spec = random_spec(rng, 0.38)
            assert 0.14 <= spec.height <= 0.38 and 0.008 <= spec.thick <= 0.09 and spec.depth <= 0.27

    def test_the_forms_carry_what_they_are_named_for(self, hero_lib):
        grimoire = used(built(hero_lib, form_name('grimoire')))
        assert 'ws_brass_dark' in grimoire and 'ws_iron_black' in used(built(hero_lib, form_name('iron')))
        assert 'ws_ribbon' in used(built(hero_lib, form_name('calf'))) and 'ws_eye_amber' in used(built(hero_lib, form_name('eye')))
        assert 'ws_sheet_script' in used(built(hero_lib, form_name('notebook')))

    def test_a_swollen_book_is_wider_across_its_pages_than_its_covers_are_apart_at_the_spine(self, hero_lib):
        swollen, calf = built(hero_lib, form_name('swollen')), built(hero_lib, form_name('calf'))
        low, high = swollen.bounds()
        assert high[0] - low[0] >= 0.06 and 'ws_page_edge' in used(swollen) and calf.triangles(0) < swollen.triangles(0) * 2

    def test_the_fore_edge_of_a_book_shows_its_leaves_not_a_flat_block(self, hero_lib):
        edge = [p for p in built(hero_lib, form_name('oxblood')).levels[0].primitives if p.extras['material'] == 'ws_page_edge']
        assert edge
        uv = np.concatenate([np.asarray(p.texcoords) for p in edge])
        assert uv.max() > 1.0

    def test_the_two_atlases_are_each_one_material_shared_by_every_form(self, hero_lib):
        for form in FORMS:
            materials = used(built(hero_lib, form_name(form.name)))
            assert {'ws_book_spines', 'ws_book_covers', 'ws_page_edge'} <= materials, form.name
