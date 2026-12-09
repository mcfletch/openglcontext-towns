"""The iron fixtures and torches of the Sleeping Wyrm: levels, budgets, sizes, materials and flames."""
import numpy as np
import pytest

from opengl_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from opengl_towns.heroes.model import Model

NAMES = [
    'wall_torch', 'standing_torch', 'fire_basket', 'cresset_hanging', 'firedogs', 'fireback', 'iron_hooks', 'candle_arm',
    'door_furniture', 'boot_scraper', 'hitching_ring', 'window_grille', 'pot_trammel', 'bell_bracket', 'lantern_pole', 'fire_irons',
]

#: Triangle budgets at detail 0; the rest share 2500.
BUDGETS = {'wall_torch': 1500, 'standing_torch': 2200, 'fire_basket': 2500}

#: The height of the top of the cresset a torch stands in, in metres above the origin.
CRESSET_TOP = {'wall_torch': 0.42, 'standing_torch': 1.62}

#: Furnishings that hang from above: their lowest point, in metres above the floor under them.
HANGING = {'cresset_hanging': 2.2, 'pot_trammel': 0.9}

_BUILT: dict[str, Model] = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def material_points(model, material, level=0):
    parts = [np.asarray(p.positions) for p in model.levels[level].primitives if p.extras['material'] == material]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


class TestRegistry:
    def test_every_iron_furnishing_is_registered_with_notes(self):
        assert [n for n in NAMES if n not in FURNISHINGS] == []
        assert all(FURNISHINGS[n].notes for n in NAMES)


@pytest.mark.parametrize('name', NAMES)
class TestEachFurnishing:
    def test_it_builds_at_three_levels_that_get_smaller(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert counts[0] > counts[1] > counts[2] > 0, counts

    def test_the_levels_meet_their_budgets(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert counts[0] <= BUDGETS.get(name, 2500), counts
        assert counts[1] <= 0.55 * counts[0], counts
        assert counts[2] < 100, counts

    def test_it_is_within_fifteen_percent_of_its_size(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        size = np.asarray(FURNISHINGS[name].size)
        assert np.all(np.abs((high - low) - size) <= 0.15 * size + 0.005), ((high - low), size)

    def test_it_rests_on_the_floor_or_hangs_where_it_says(self, hero_lib, name):
        low, _high = built(hero_lib, name).bounds()
        if name in HANGING:
            assert abs(low[1] - HANGING[name]) < 0.06, low[1]
        else:
            assert low[1] >= -0.01, low[1]

    def test_every_material_is_in_the_hero_library(self, hero_lib, name):
        model = built(hero_lib, name)
        used = {p.extras['material'] for level in model.levels for p in level.primitives}
        assert [m for m in used if m not in hero_lib] == []

    def test_two_builds_are_identical(self, hero_lib, name):
        first, second = built(hero_lib, name), furnishing_model(hero_lib, name)
        for a, b in zip(first.levels, second.levels, strict=True):
            for p, q in zip(a.primitives, b.primitives, strict=True):
                assert np.array_equal(np.asarray(p.positions), np.asarray(q.positions))
                assert np.array_equal(np.asarray(p.indices), np.asarray(q.indices))

    def test_it_is_iron_work(self, hero_lib, name):
        used = {p.extras['material'] for p in built(hero_lib, name).levels[0].primitives}
        assert 'iron' in used


class TestFlames:
    @pytest.mark.parametrize('name', ['wall_torch', 'standing_torch'])
    def test_a_torch_flame_is_emissive_and_above_the_cresset(self, hero_lib, name):
        model = built(hero_lib, name)
        for level in range(3):
            flame = material_points(model, 'flame', level)
            assert len(flame) > 0, level
            assert flame[:, 1].min() > CRESSET_TOP[name], (level, flame[:, 1].min())
        assert hero_lib['flame'].emissive is not None

    @pytest.mark.parametrize('name', ['wall_torch', 'standing_torch', 'fire_basket', 'cresset_hanging'])
    def test_a_fire_has_flame_cards_at_every_level(self, hero_lib, name):
        for level in range(3):
            assert len(material_points(built(hero_lib, name), 'flame', level)) > 0, level

    def test_a_flame_card_is_seen_from_both_sides(self, hero_lib):
        model = built(hero_lib, 'wall_torch')
        primitive = next(p for p in model.levels[0].primitives if p.extras['material'] == 'flame')
        position = np.asarray(primitive.positions)
        normal = np.asarray(primitive.attributes['NORMAL'])
        index = np.asarray(primitive.indices).reshape(-1, 3)
        pairs = {(tuple(np.round(position[i], 5)), tuple(np.round(normal[i], 3))) for tri in index for i in tri}
        faced = {tuple(np.round(-np.asarray(n), 3)) for _, n in pairs}
        assert faced <= {n for _, n in pairs}

    def test_the_basket_coals_glow(self, hero_lib):
        assert len(material_points(built(hero_lib, 'fire_basket'), 'tavern_ember')) > 0


class TestTorch:
    def test_the_wall_torch_leans_out_twenty_degrees(self, hero_lib):
        model = built(hero_lib, 'wall_torch')
        head = material_points(model, 'plain_dark')
        head = head[head[:, 1] > 0.3]
        shaft = material_points(model, 'oak_dark')
        axis = head.mean(axis=0) - shaft[shaft[:, 1] < 0.2].mean(axis=0)
        lean = np.degrees(np.arctan2(axis[2], axis[1]))
        assert 15.0 <= lean <= 25.0, lean

    def test_the_wall_torch_has_a_soot_streak_above_it(self, hero_lib):
        model = built(hero_lib, 'wall_torch')
        flame = material_points(model, 'flame')
        # the soot is the dark quad lying on the wall, up past the flame
        soot = [np.asarray(p.positions) for p in model.levels[0].primitives if p.extras['material'] == 'plain_dark']
        wall = np.concatenate([s[s[:, 2] < 0.01] for s in soot])
        assert len(wall) >= 4 and wall[:, 1].max() > flame[:, 1].max() - 0.05


class TestFixtures:
    def test_the_fireback_stands_on_the_floor(self, hero_lib):
        low, high = built(hero_lib, 'fireback').bounds()
        assert abs(low[1]) <= 0.01 and abs(low[0] + high[0]) < 0.02

    def test_the_fireback_carries_a_raised_wyrm_in_front_of_the_plate(self, hero_lib):
        model = built(hero_lib, 'fireback')
        z = material_points(model, 'iron')[:, 2]
        assert z.max() - z.min() >= 0.06

    def test_the_hanging_cresset_hangs_on_three_chains_to_3_4(self, hero_lib):
        model = built(hero_lib, 'cresset_hanging')
        iron = material_points(model, 'iron')
        assert iron[:, 1].max() == pytest.approx(3.4, abs=0.03)
        assert iron[:, 1].min() == pytest.approx(2.2, abs=0.04)

    def test_the_firedogs_lie_along_x_with_a_log_across_them(self, hero_lib):
        model = built(hero_lib, 'firedogs')
        low, high = model.bounds()
        log = material_points(model, 'oak_dark')
        assert (high - low)[0] > (high - low)[2] * 1.8
        assert log[:, 0].max() - log[:, 0].min() > 1.0

    def test_wall_pieces_start_at_the_wall(self, hero_lib):
        for name in ('wall_torch', 'iron_hooks', 'candle_arm', 'window_grille', 'door_furniture'):
            low, _high = built(hero_lib, name).bounds()
            assert low[2] >= -0.06, (name, low[2])

    def test_the_door_furniture_spans_a_leaf(self, hero_lib):
        low, high = built(hero_lib, 'door_furniture').bounds()
        assert low[0] < -0.7 and high[0] > 0.7 and high[1] > 2.1
