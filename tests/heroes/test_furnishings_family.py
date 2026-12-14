"""The family's room and the sleeping loft: what each piece is made of and where its parts stand, beyond the size, level and budget checks every furnishing gets."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.furnishings_dormitory import DORMITORY_PIECES
from openglcontext_towns.heroes.furnishings_family import FAMILY_PIECES
from openglcontext_towns.heroes.tavern.secret import build_bookcase_leaf

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def materials(model, level=0):
    return {p.extras['material'] for p in model.levels[level].primitives}


def points(model, material, level=0):
    return np.concatenate([np.asarray(p.positions) for p in model.levels[level].primitives if p.extras['material'] == material])


class TestTheRegistry:
    def test_every_piece_of_the_family_s_room_and_the_loft_is_registered_and_described(self):
        assert [n for n in (*FAMILY_PIECES, *DORMITORY_PIECES) if n not in FURNISHINGS] == []
        assert all(len(FURNISHINGS[n].notes) > 20 for n in (*FAMILY_PIECES, *DORMITORY_PIECES))


class TestTheBeds:
    def test_the_double_bed_has_a_patchwork_quilt_a_carved_headboard_and_pillows(self, hero_lib):
        used = materials(built(hero_lib, 'bed_double'))
        assert {'quilt_patch', 'relief_wyvern', 'linen', 'wool_grey'} <= used

    def test_the_headboard_is_the_highest_part_and_the_footboard_stays_low(self, hero_lib):
        p = points(built(hero_lib, 'bed_double'), 'oak_mid')
        assert p[p[:, 2] < -0.9][:, 1].max() > 1.1 and p[p[:, 2] > 0.9][:, 1].max() < 0.9

    def test_the_boy_s_bed_is_small_and_has_a_toy_beast_on_it(self, hero_lib):
        model = built(hero_lib, 'trundle_bed')
        low, high = model.bounds()
        assert (high - low)[2] < 1.7 and 'wool_red' in materials(model)

    def test_the_straw_pallet_lies_under_a_blanket_on_a_low_frame(self, hero_lib):
        model = built(hero_lib, 'pallet_straw')
        assert {'hay', 'wool_grey'} <= materials(model) and model.bounds()[1][1] < 0.4


class TestTheRugs:
    @pytest.mark.parametrize(('name', 'picture'), [('rug_braided', 'rug_braided'), ('rug_rag', 'rug_rag')])
    def test_a_rug_lies_flat_and_carries_its_own_picture(self, hero_lib, name, picture):
        model = built(hero_lib, name)
        assert picture in materials(model) and model.bounds()[1][1] <= 0.03

    def test_the_braided_rug_is_round(self, hero_lib):
        p = points(built(hero_lib, 'rug_braided'), 'rug_braided')
        radius = np.hypot(p[:, 0], p[:, 2])
        assert radius.max() == pytest.approx(0.85, abs=0.02) and np.all(p[:, 1] >= 0.02)


class TestTheThingsOfAnAdventurer:
    def test_the_map_table_carries_a_map_on_its_sloped_top_and_another_on_a_board(self, hero_lib):
        p = points(built(hero_lib, 'map_table'), 'map_parchment')
        assert p[:, 1].max() > 1.2 and p[:, 1].min() < 0.8 and np.ptp(p[:, 2]) > 0.5

    def test_the_weapon_stand_has_a_shield_with_a_green_scale_and_a_bow(self, hero_lib):
        used = materials(built(hero_lib, 'weapon_stand'))
        assert {'velvet_green', 'iron', 'oak_red', 'oak_weathered'} <= used

    def test_the_bookcase_is_the_twin_of_the_hidden_door_without_its_latch(self, hero_lib):
        from openglcontext_towns.heroes.model import build_model
        twin = built(hero_lib, 'bookcase_curios')
        leaf = build_model(hero_lib, 'leaf', build_bookcase_leaf, levels=(0,))
        assert twin.triangles(0) < leaf.triangles(0)
        assert 'brass' in materials(leaf) and 'brass' not in materials(twin)

    def test_the_bookcase_holds_ledgers_and_curios(self, hero_lib):
        used = materials(built(hero_lib, 'bookcase_curios'))
        assert {'leather', 'candle', 'leather_black', 'clay_pot'} <= used


class TestTheThingsOfAThief:
    def test_the_rogue_s_corner_has_daggers_picks_a_roll_a_cloak_and_boots(self, hero_lib):
        used = materials(built(hero_lib, 'rogue_corner'))
        assert {'steel_bright', 'steel_blued', 'leather_stitched', 'wool_grey', 'leather'} <= used

    def test_the_dressing_table_has_a_mirror_of_polished_steel_above_the_top(self, hero_lib):
        p = points(built(hero_lib, 'dressing_table'), 'steel_bright')
        assert p[:, 1].min() > 0.85


class TestTheHearthCorner:
    def test_the_stove_s_pipe_rises_and_turns_back_toward_the_stack(self, hero_lib):
        p = points(built(hero_lib, 'stove_small'), 'iron')
        assert p[:, 1].max() > 1.6 and p[:, 2].min() < -0.3

    def test_the_stove_door_glows(self, hero_lib):
        assert 'tavern_ember' in materials(built(hero_lib, 'stove_small'))


class TestTheHomeliness:
    def test_the_cat_basket_holds_a_cat(self, hero_lib):
        assert {'oak_weathered', 'wool_red', 'wool_grey'} <= materials(built(hero_lib, 'cat_basket'))

    def test_the_laundry_hangs_from_a_rope_between_two_posts(self, hero_lib):
        model = built(hero_lib, 'laundry_line')
        assert {'rope_silk', 'linen', 'wool_red'} <= materials(model)
        assert points(model, 'rope_silk')[:, 1].max() < 1.75

    def test_the_herb_stand_hangs_bunches_from_two_hoops(self, hero_lib):
        assert {'rope_silk', 'leaf_dark'} <= materials(built(hero_lib, 'herb_stand'))

    def test_the_dresser_shows_plates_and_cups_on_its_shelves(self, hero_lib):
        used = materials(built(hero_lib, 'dish_dresser'))
        assert {'pewter', 'clay_pot'} <= used

    def test_the_toys_are_a_wyvern_a_sword_a_top_and_a_doll(self, hero_lib):
        assert {'oak_red', 'oak_weathered', 'wool_red', 'linen'} <= materials(built(hero_lib, 'toys_heap'))


class TestTheLoftsPieces:
    def test_the_trough_has_water_in_it_and_a_towel_rail(self, hero_lib):
        model = built(hero_lib, 'washing_trough')
        assert {'water', 'linen', 'pewter'} <= materials(model)

    def test_the_peg_board_hangs_a_cloak_a_pack_and_a_hat(self, hero_lib):
        assert {'wool_grey', 'leather_stitched', 'wool_red'} <= materials(built(hero_lib, 'peg_board'))

    def test_the_boots_stand_on_the_floor_and_one_has_fallen(self, hero_lib):
        model = built(hero_lib, 'boots_pair')
        low, high = model.bounds()
        assert low[1] >= -0.01 and high[1] > 0.25
