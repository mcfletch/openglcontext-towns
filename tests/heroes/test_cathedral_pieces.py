"""The cathedral site's furnishings and props: each builds at three levels of detail within its triangle budget, to its size, from the hero library's materials."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral.pieces import (
    CATHEDRAL_PIECES,
    PIECE_INFO,
    piece_model,
    register_pieces,
)
from openglcontext_towns.heroes.model import Model

register_pieces()
_BUILT: dict[str, Model] = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = piece_model(library, name)
    return _BUILT[name]


class TestRegistry:
    def test_each_piece_carries_its_name_a_size_a_kind_a_budget_and_notes(self):
        assert set(CATHEDRAL_PIECES) == set(PIECE_INFO)
        for name, record in CATHEDRAL_PIECES.items():
            info = PIECE_INFO[name]
            assert record.name == name and len(record.size) == 3 and min(record.size) > 0 and record.notes
            assert info.kind and info.budget > 0 and info.rests in ('floor', 'hanging')

    def test_the_registry_shares_no_name_with_the_other_buildings(self):
        from openglcontext_towns.heroes.furnishings import FURNISHINGS
        from openglcontext_towns.heroes.furnishings_shop import SHOP_PIECES
        from openglcontext_towns.heroes.furnishings_workshop_shapes import WORKSHOP_PIECES
        assert not set(CATHEDRAL_PIECES) & (set(FURNISHINGS) | set(SHOP_PIECES) | set(WORKSHOP_PIECES))

    def test_a_piece_registered_twice_is_refused(self):
        from openglcontext_towns.heroes.cathedral.pieces import piece
        name = next(iter(CATHEDRAL_PIECES), None)
        if name is None:
            pytest.skip('no pieces registered')
        with pytest.raises(ValueError, match='registered twice'):
            piece(name, (1.0, 1.0, 1.0), 'again', kind='x')(lambda f: None)


class TestTheGalleryBench:
    def test_the_carved_leaves_stand_proud_of_the_wood_of_each_end(self, hero_lib):
        """In one plane with the wood, which of the two is drawn varies from pixel to pixel."""
        primitives = {p.extras['material']: np.asarray(p.positions) for p in built(hero_lib, 'cath_bench_gallery').levels[0].primitives}
        wood = np.abs(primitives['oak_dark'][:, 0]).max()
        leaves = np.abs(primitives['relief_leaves'][:, 0])
        assert leaves.min() > wood + 0.001


class TestTheNunsCot:
    @pytest.mark.parametrize('level', [0, 1])
    def test_the_blanket_hangs_proud_of_the_foot_rail(self, hero_lib, level):
        primitives = {p.extras['material']: np.asarray(p.positions) for p in built(hero_lib, 'nun_cot').levels[level].primitives}
        assert primitives['ws_wool_grey'][:, 2].max() > primitives['oak_dark'][:, 2].max() + 0.001


@pytest.mark.parametrize('name', sorted(CATHEDRAL_PIECES))
class TestEachPiece:
    def test_it_builds_at_three_levels_that_get_smaller(self, hero_lib, name):
        model = built(hero_lib, name)
        counts = [model.triangles(level) for level in range(3)]
        assert len(model.levels) == 3 and counts[0] > counts[1] > counts[2] > 0, counts

    def test_the_levels_meet_their_budgets(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        assert counts[0] <= PIECE_INFO[name].budget and counts[1] <= 0.85 * counts[0] and counts[2] <= max(120, 0.3 * counts[0]), counts

    def test_it_stands_within_its_size(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        size = np.asarray(CATHEDRAL_PIECES[name].size)
        assert np.all(np.abs((high - low) - size) <= 0.15 * size + 0.01), (high - low, size)

    def test_it_rests_on_the_floor_or_hangs_from_its_top(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        if PIECE_INFO[name].rests == 'hanging':
            assert abs(high[1]) < 0.02, high[1]
        else:
            assert -0.02 <= low[1] <= 0.02, low[1]

    def test_it_is_centred_on_its_footprint(self, hero_lib, name):
        low, high = built(hero_lib, name).bounds()
        centre = (low + high) / 2
        size = CATHEDRAL_PIECES[name].size
        assert abs(centre[0]) < 0.15 * max(1.0, size[0]) + 0.02 and abs(centre[2]) < 0.15 * max(1.0, size[2]) + 0.05

    def test_every_material_is_in_the_hero_library(self, hero_lib, name):
        model = built(hero_lib, name)
        used = {p.extras['material'] for level in model.levels for p in level.primitives}
        assert [m for m in used if m not in hero_lib] == []

    def test_two_builds_are_identical(self, hero_lib, name):
        first, second = built(hero_lib, name), piece_model(hero_lib, name)
        for a, b in zip(first.levels, second.levels, strict=True):
            for p, q in zip(a.primitives, b.primitives, strict=True):
                assert np.array_equal(np.asarray(p.positions), np.asarray(q.positions)) and np.array_equal(np.asarray(p.indices), np.asarray(q.indices))
