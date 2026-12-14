"""The shop's furnishings and stock: each builds at three levels, within its triangle budget and size, from the hero library's materials."""
import numpy as np
import pytest

from openglcontext_towns.heroes import (  # noqa: F401 - importing registers the pieces
    furnishings_cellar,
    furnishings_shop_hearth,
    furnishings_shop_pieces,
    furnishings_shop_store,
    furnishings_store_boxes,
    furnishings_store_cases,
    furnishings_store_crates,
    furnishings_store_racks,
)
from openglcontext_towns.heroes.furnishings_shop import SHOP_ITEMS, SHOP_PIECES, shop_model
from openglcontext_towns.heroes.model import Model

#: Triangle budgets at level 0: a piece of the room's fittings and a small item.
BUDGET_PIECE, BUDGET_ITEM = 1500, 800
#: The blown-glass items are lathe-turned with a thick lip, a liquid and a closure, the horn is a swept tube: a small item may spend 2500 triangles at level 0.
BUDGET_TURNED = 2500
#: The fire is the thing a visitor stands and looks at: its crooked logs and loose coals have this much.
BUDGET_FIRE = 2500
#: An item that is a generated creature on a stand has its model's triangles and the stand's.
BUDGET_CREATURE = 2600
CREATURE_ITEMS = {'stuffed_raven'}
_BUILT: dict[str, Model] = {}
TURNED_ITEMS = {'horn_cup', 'feather_cup', 'eye_jar', 'jar_odd', 'newt_jar', 'toad_jar', 'bottled_light', 'vial_teal', 'vial_violet', 'vial_amber', 'vial_green', 'spider_bundle'}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = shop_model(library, name)
    return _BUILT[name]


class TestRegistry:
    def test_every_item_is_a_piece_and_carries_a_kind_a_price_and_tags(self):
        assert set(SHOP_ITEMS) <= set(SHOP_PIECES)
        for name, item in SHOP_ITEMS.items():
            assert item.kind == name and item.name and item.price > 0 and item.tags, name

    def test_there_are_a_few_dozen_item_kinds(self):
        assert 35 <= len(SHOP_ITEMS) <= 60

    def test_each_piece_carries_its_name_a_size_and_notes(self):
        for name, piece in SHOP_PIECES.items():
            assert piece.name == name and len(piece.size) == 3 and min(piece.size) > 0 and piece.notes

    def test_the_shop_registry_shares_no_name_with_the_taverns(self):
        from openglcontext_towns.heroes.furnishings import FURNISHINGS
        assert not set(SHOP_PIECES) & set(FURNISHINGS)


@pytest.mark.parametrize('name', sorted(SHOP_PIECES))
class TestEachPiece:
    def test_it_builds_at_three_levels_that_get_smaller(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert len(built(hero_lib, name).levels) == 3 and counts[0] > counts[1] > counts[2] > 0, counts

    def test_the_levels_meet_their_budgets(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        if name == 'shop_fire':
            budget = BUDGET_FIRE
        elif name in CREATURE_ITEMS:
            budget = BUDGET_CREATURE
        elif name in TURNED_ITEMS or name.startswith('comp_'):
            budget = BUDGET_TURNED
        else:
            budget = BUDGET_ITEM if name in SHOP_ITEMS else BUDGET_PIECE
        assert counts[0] <= budget and counts[1] <= 0.85 * counts[0] and counts[2] < 100, counts

    def test_it_stands_within_its_size(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        size = np.asarray(SHOP_PIECES[name].size)
        assert np.all(np.abs((high - low) - size) <= 0.15 * size + 0.01), (high - low, size)

    def test_it_rests_on_the_floor(self, hero_lib, name):
        low, _high = built(hero_lib, name).bounds()
        assert low[1] >= -0.02, low[1]

    def test_it_is_centred_on_its_footprint(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        centre = (low + high) / 2
        size = SHOP_PIECES[name].size
        assert abs(centre[0]) < 0.15 * max(1.0, size[0]) + 0.02 and abs(centre[2]) < 0.15 * max(1.0, size[2]) + 0.05

    def test_every_material_is_in_the_hero_library(self, hero_lib, name):
        model = built(hero_lib, name)
        used = {p.extras['material'] for level in model.levels for p in level.primitives}
        assert [m for m in used if m not in hero_lib] == []

    def test_two_builds_are_identical(self, hero_lib, name):
        first, second = built(hero_lib, name), shop_model(hero_lib, name)
        for a, b in zip(first.levels, second.levels, strict=True):
            for p, q in zip(a.primitives, b.primitives, strict=True):
                assert np.array_equal(np.asarray(p.positions), np.asarray(q.positions)) and np.array_equal(np.asarray(p.indices), np.asarray(q.indices))


class TestShapes:
    def test_the_counter_top_is_level_and_a_metre_up(self, hero_lib):
        model = built(hero_lib, 'shop_counter_carved')
        heights = []
        for primitive in model.levels[0].primitives:
            position, normal = np.asarray(primitive.positions), np.asarray(primitive.attributes['NORMAL'])
            up = (normal[:, 1] > 0.95) & (position[:, 1] > 1.04) & (position[:, 1] < 1.06)
            heights.extend(position[up, 1])
        assert len(heights) > 4 and max(heights) - min(heights) < 0.006 and min(heights) == pytest.approx(1.05, abs=0.003)

    def test_the_shelf_bay_has_six_boards_at_the_plans_heights(self, hero_lib):
        from openglcontext_towns.heroes.shop.plan import ShopPlan
        model = built(hero_lib, 'shop_shelf_bay')
        tops = set()
        for primitive in model.levels[0].primitives:
            position, normal = np.asarray(primitive.positions), np.asarray(primitive.attributes['NORMAL'])
            up = normal[:, 1] > 0.95
            tops.update(round(float(y), 3) for y in position[up, 1])
        for h in ShopPlan().shop_shelf_heights():
            assert any(abs(t - (h + 0.015)) < 0.002 for t in tops), h

    def test_a_lantern_glows_in_its_own_colour(self, hero_lib):
        for colour in ('teal', 'violet', 'amber', 'green'):
            used = {p.extras['material'] for p in built(hero_lib, 'lantern_' + colour).levels[0].primitives}
            assert 'glint_' + colour in used

    def test_a_shimmering_vial_holds_its_own_liquid(self, hero_lib):
        for colour in ('teal', 'violet', 'amber', 'green'):
            used = {p.extras['material'] for p in built(hero_lib, 'vial_' + colour).levels[0].primitives}
            assert 'potion_' + colour in used

    def test_the_odd_book_is_bound_in_pale_hide(self, hero_lib):
        used = {p.extras['material'] for p in built(hero_lib, 'tome_skin').levels[0].primitives}
        assert 'skin_pale' in used and 'velvet_blue' not in used


class TestCounterShelves:
    def test_each_bay_inside_the_counter_clears_the_tallest_thing_standing_in_it(self):
        from openglcontext_towns.heroes.furnishings_shop_pieces import COUNTER_HEIGHT, COUNTER_SHELVES
        floors = (0.08, *(y + 0.025 for y in COUNTER_SHELVES))
        tallest = 0.2
        gaps = [upper - lower for lower, upper in zip(floors, (*COUNTER_SHELVES, COUNTER_HEIGHT - 0.02), strict=True)]
        assert all(gap >= tallest + 0.02 for gap in gaps), gaps

    def test_the_stock_has_a_row_for_every_board_of_every_section(self):
        from openglcontext_towns.heroes.furnishings_shop_pieces import COUNTER_SHELVES, COUNTER_STOCK
        assert len(COUNTER_STOCK) == 3 * (len(COUNTER_SHELVES) + 1)
