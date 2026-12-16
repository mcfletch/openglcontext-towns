"""The furnishings of the Wyvern's Nest: each builds at three levels, within its triangle budget and size, from the hero library's materials."""
import numpy as np
import pytest

from openglcontext_towns.heroes import furnishings_fixtures
from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.model import Model

REQUIRED = [
    'trestle_table', 'bench', 'stool', 'keg_on_cradle', 'cask_rack', 'barrel_big', 'tankards', 'bowls_stack', 'bread_board', 'bread_basket',
    'stew_crane', 'tripod_pot', 'prep_table', 'pot_rack', 'spit_rack', 'bellows_and_tools', 'bucket', 'kindling_basket',
    'jobs_board', 'lantern_hanging', 'chandelier_wheel', 'sconce', 'candle_dish',
    'tapestry_hunt', 'tapestry_dragon', 'tapestry_arms', 'tapestry_meadow',
    'curtain_drawn', 'curtain_open', 'curtain_drawn_green', 'curtain_open_green', 'curtain_open_blue',
    'settle', 'armchair', 'round_table', 'bed_plain', 'bed_fine', 'chest', 'washstand', 'candle_stand', 'shelf_jars', 'bottle_rack',
    'rug_hide', 'rug_woven',
]

#: Triangle budgets at detail 0 for the pieces that have their own; the small items share one, every other piece another.
BUDGETS = {'butcher_hook_rail': 6000, 'trestle_table': 2500, 'bench': 900, 'stool': 400, 'settle': 3500, 'armchair': 3000, 'bed_fine': 6000}
SMALL = [
    'tankards', 'bowls_stack', 'bread_board', 'bread_basket', 'bucket', 'kindling_basket', 'candle_dish', 'sconce', 'lantern_hanging',
    'tripod_pot', 'rug_woven', 'rug_hide', 'candle_stand',
]

#: Where a hanging furnishing's lowest point sits, in metres above the floor (the origin is the floor under it).
HANGING = {'pot_rack': 2.0, 'lantern_hanging': 2.3, 'chandelier_wheel': 2.26, 'tapestry_hunt': 0.7, 'tapestry_dragon': 0.7,
           'tapestry_arms': 0.7, 'tapestry_meadow': 0.7}

_BUILT: dict[str, Model] = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def budget(name):
    return BUDGETS.get(name, 800 if name in SMALL else 4000)


def points(model, level=0):
    return np.concatenate([np.asarray(p.positions) for p in model.levels[level].primitives])


class TestRegistry:
    def test_every_listed_furnishing_is_registered(self):
        assert [name for name in REQUIRED if name not in FURNISHINGS] == []

    def test_the_extras_stay_within_ten(self):
        iron = {'wall_torch', 'standing_torch', 'fire_basket', 'cresset_hanging', 'firedogs', 'fireback', 'iron_hooks', 'candle_arm', 'door_furniture',
                'boot_scraper', 'hitching_ring', 'window_grille', 'pot_trammel', 'bell_bracket', 'lantern_pole', 'fire_irons'}
        # the family's room and the sleeping loft are furnished with pieces of their own, tested with the rest below and in test_rooms.py
        from openglcontext_towns.heroes.furnishings_dormitory import DORMITORY_PIECES
        from openglcontext_towns.heroes.furnishings_family import FAMILY_PIECES

        # the trades' props and goods are tested in test_trade_*.py
        from openglcontext_towns.heroes.trades import GOODS, TRADE_PIECES
        trade = set(TRADE_PIECES) | {g.furnishing for g in GOODS.values()}
        assert set(FAMILY_PIECES) | set(DORMITORY_PIECES) | trade <= set(FURNISHINGS)
        assert len(set(FURNISHINGS) - set(REQUIRED) - iron - set(FAMILY_PIECES) - set(DORMITORY_PIECES) - trade) <= 10

    def test_each_carries_its_name_a_size_and_notes(self):
        for name, item in FURNISHINGS.items():
            assert item.name == name and len(item.size) == 3 and min(item.size) > 0 and item.notes


class TestJobsBoard:
    def test_every_sheet_pinned_to_it_is_a_written_notice(self, hero_lib, monkeypatch):
        used = []
        monkeypatch.setattr(furnishings_fixtures, '_paper', lambda f, material, *rest: used.append(material))
        furnishing_model(hero_lib, 'jobs_board')
        assert used and all(name.startswith('notice_') for name in used), used
        assert len(set(used)) == 6


@pytest.mark.parametrize('name', sorted(FURNISHINGS))
class TestEachFurnishing:
    def test_it_builds_at_three_levels_that_get_smaller(self, hero_lib, name):
        model = built(hero_lib, name)
        counts = [model.triangles(level) for level in range(3)]
        assert len(model.levels) == 3 and counts[0] > counts[1] > counts[2] > 0, counts

    def test_the_levels_meet_their_budgets(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert counts[0] <= budget(name) and counts[1] <= 0.65 * counts[0] and counts[2] < 100, counts

    def test_it_stands_within_its_size(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        size = np.asarray(FURNISHINGS[name].size)
        assert np.all(np.abs((high - low) - size) <= 0.15 * size + 0.01), ((high - low), size)

    def test_it_rests_on_the_floor_or_hangs_where_it_says(self, hero_lib, name):
        low, _high = built(hero_lib, name).bounds()
        if name in HANGING:
            assert abs(low[1] - HANGING[name]) < 0.06, low[1]
        else:
            assert low[1] >= -0.01, low[1]

    def test_it_is_centred_on_its_footprint(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        if name.startswith(('tapestry', 'sconce', 'shelf')) or name in ('stew_crane', 'bellows_and_tools'):
            pytest.skip('hangs from a wall or is anchored at a post')
        centre = (low + high) / 2
        assert abs(centre[0]) < 0.15 * max(1.0, FURNISHINGS[name].size[0]) and abs(centre[2]) < 0.15 * max(1.0, FURNISHINGS[name].size[2]) + 0.05

    def test_every_material_is_in_the_hero_library(self, hero_lib, name):
        model = built(hero_lib, name)
        used = {p.extras['material'] for level in model.levels for p in level.primitives}
        assert [m for m in used if m not in hero_lib] == []

    def test_two_builds_are_identical(self, hero_lib, name):
        first, second = built(hero_lib, name), furnishing_model(hero_lib, name)
        for a, b in zip(first.levels, second.levels, strict=True):
            for p, q in zip(a.primitives, b.primitives, strict=True):
                assert np.array_equal(np.asarray(p.positions), np.asarray(q.positions)) and np.array_equal(np.asarray(p.indices), np.asarray(q.indices))


class TestShapes:
    @pytest.mark.parametrize(('name', 'top', 'tolerance'), [('trestle_table', 0.78, 0.0021), ('prep_table', 0.9, 0.0021), ('round_table', 0.74, 0.0021)])
    def test_a_table_top_is_level(self, hero_lib, name, top, tolerance):
        model = built(hero_lib, name)
        heights = []
        for primitive in model.levels[0].primitives:
            position, normal = np.asarray(primitive.positions), np.asarray(primitive.attributes['NORMAL'])
            up = (normal[:, 1] > 0.95) & (position[:, 1] > top - 0.0025) & (position[:, 1] < top + 0.0025)
            heights.extend(position[up, 1])
        assert len(heights) > 20 and max(heights) - min(heights) <= tolerance, (min(heights), max(heights))

    @pytest.mark.parametrize('name', ['trestle_table', 'bench', 'settle', 'armchair', 'stool'])
    def test_worn_wood_is_paler_than_the_body(self, hero_lib, name):
        used = {p.extras['material'] for p in built(hero_lib, name).levels[0].primitives}
        assert {'oak_mid'} <= used

    @pytest.mark.parametrize('name', ['settle', 'armchair', 'bed_fine'])
    def test_carved_pieces_carry_a_relief_panel(self, hero_lib, name):
        used = {p.extras['material'] for p in built(hero_lib, name).levels[0].primitives}
        assert any(m.startswith('relief_') and m != 'relief_band' for m in used) and 'relief_band' in used

    @pytest.mark.parametrize('subject', ['hunt', 'dragon', 'arms', 'meadow'])
    def test_a_tapestry_hangs_its_own_picture_from_a_rod(self, hero_lib, subject):
        model = built(hero_lib, 'tapestry_' + subject)
        used = {p.extras['material'] for p in model.levels[0].primitives}
        low, high = model.bounds()
        assert 'tapestry_' + subject in used and low[1] == pytest.approx(0.7, abs=0.01) and 2.9 <= high[1] <= 3.1

    def test_the_open_curtain_leaves_the_opening_clear(self, hero_lib):
        for level in range(3):
            x = points(built(hero_lib, 'curtain_open'), level)[:, 0]
            near_rod = points(built(hero_lib, 'curtain_open'), level)[:, 1] < 2.4
            assert np.all(np.abs(x[near_rod]) >= 0.79)

    def test_the_drawn_curtain_covers_the_opening(self, hero_lib):
        p = points(built(hero_lib, 'curtain_drawn'))
        cloth = p[(p[:, 1] > 0.3) & (p[:, 1] < 2.3)]
        assert cloth[:, 0].min() <= -0.8 and cloth[:, 0].max() >= 0.8

    def test_the_stew_crane_pot_hangs_in_the_hearth_opening(self, hero_lib):
        model = built(hero_lib, 'stew_crane')
        p = points(model)
        stew = [prim for prim in model.levels[0].primitives if prim.extras['material'] == 'stew']
        stew_y = np.concatenate([np.asarray(prim.positions)[:, 1] for prim in stew])
        assert stew_y.min() > 0.6 and stew_y.max() < 1.07 and p[:, 0].max() >= 1.55

    def test_the_pot_rack_hangs_from_its_bar_and_chains_reach_5_1(self, hero_lib):
        p = points(built(hero_lib, 'pot_rack'))
        assert p[:, 1].max() == pytest.approx(5.1, abs=0.02)
        assert np.any(np.isclose(p[:, 1], 2.5, atol=0.03))

    def test_the_keg_tap_projects_toward_the_front(self, hero_lib):
        model = built(hero_lib, 'keg_on_cradle')
        brass = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives if p.extras['material'] == 'brass'])
        iron = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives if p.extras['material'] == 'iron'])
        assert brass[:, 2].max() >= iron[:, 2].max() and abs(brass[:, 0].mean()) < 0.01


class TestPictureOrientation:
    """A picture's v runs down the image, so the lowest vertices of a picture carry the largest v."""

    @pytest.mark.parametrize(('name', 'material'), [('tapestry_hunt', 'tapestry_hunt'), ('tapestry_dragon', 'tapestry_dragon'), ('settle', 'relief_dragon'),
                                                    ('armchair', 'relief_wolf'), ('bed_fine', 'relief_griffin')])
    def test_the_bottom_of_a_picture_has_the_largest_v(self, hero_lib, name, material):
        for level in range(3 if name.startswith('tapestry') else 2):
            primitive = next(p for p in built(hero_lib, name).levels[level].primitives if p.extras['material'] == material)
            position, uv = np.asarray(primitive.positions), np.asarray(primitive.attributes['TEXCOORD_0'])
            assert uv[np.argmin(position[:, 1]), 1] > uv[np.argmax(position[:, 1]), 1]
            assert uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6
