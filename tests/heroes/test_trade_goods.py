"""The goods registry and the placing of goods on a surface."""
import math

import pytest

from openglcontext_towns.heroes.furnishings_base import FURNISHINGS
from openglcontext_towns.heroes.trades import goods as registry
from openglcontext_towns.heroes.trades.goods import (
    CATEGORIES,
    GOODS,
    Good,
    GoodPlacement,
    goods_in,
    scatter_goods,
)
from openglcontext_towns.rng import Stream


@pytest.fixture
def toys(monkeypatch):
    """Four goods of the category ``general``: a round one, a square-on box, a tall stackable crate and a plain one."""
    toys = {
        'toy_pot': Good('toy_pot', 'general', (0.12, 0.1, 0.12), 'a pot', circular=True),
        'toy_box': Good('toy_box', 'general', (0.3, 0.1, 0.2), 'a box', aligned=True),
        'toy_crate': Good('toy_crate', 'general', (0.2, 0.15, 0.2), 'a crate', aligned=True, stack=3),
        'toy_loaf': Good('toy_loaf', 'general', (0.25, 0.08, 0.1), 'a loaf'),
    }
    for name, g in toys.items():
        monkeypatch.setitem(GOODS, name, g)
    monkeypatch.setattr(registry, 'GOODS', GOODS)
    return toys


def footprint(p: GoodPlacement, g: Good) -> list[tuple[float, float]]:
    w, d = g.size[0] / 2, g.size[2] / 2
    if g.circular:
        return [(p.x + x, p.z + z) for x, z in ((-w, -d), (w, -d), (w, d), (-w, d))]
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    return [(p.x + c * x + s * z, p.z - s * x + c * z) for x, z in ((-w, -d), (w, -d), (w, d), (-w, d))]


def polygon(p: GoodPlacement, g: Good) -> list[tuple[float, float]]:
    """The footprint as a convex polygon: a circular good as a 32-gon."""
    if g.circular:
        r = max(g.size[0], g.size[2]) / 2
        return [(p.x + r * math.cos(2 * math.pi * k / 32), p.z + r * math.sin(2 * math.pi * k / 32)) for k in range(32)]
    return footprint(p, g)


def apart(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    """Whether a line along an edge of either convex polygon has the two on its sides, found by the separating-axis test."""
    for poly in (a, b):
        for i in range(len(poly)):
            (x0, z0), (x1, z1) = poly[i], poly[(i + 1) % len(poly)]
            axis = (z0 - z1, x1 - x0)
            pa = [x * axis[0] + z * axis[1] for x, z in a]
            pb = [x * axis[0] + z * axis[1] for x, z in b]
            if max(pa) <= min(pb) + 1e-12 or max(pb) <= min(pa) + 1e-12:
                return True
    return False


class TestRegistry:
    def test_categories_are_the_ten_a_shop_or_stall_sells(self):
        assert set(CATEGORIES) == {'bakery', 'butcher', 'chandler', 'potter', 'draper', 'smithy', 'produce', 'fish', 'dairy', 'general'}

    def test_a_good_is_also_a_furnishing(self):
        import openglcontext_towns.heroes.trades  # noqa: F401 registers
        for name, g in GOODS.items():
            assert g.furnishing == 'good_' + name and g.furnishing in FURNISHINGS and FURNISHINGS[g.furnishing].size == g.size

    def test_an_unknown_category_is_refused(self):
        with pytest.raises(ValueError, match='no category'):
            registry.good('x', 'armoury', (0.1, 0.1, 0.1))

    def test_a_name_is_registered_once(self, toys):
        with pytest.raises(ValueError, match='registered twice'):
            registry.good('toy_pot', 'general', (0.1, 0.1, 0.1))(lambda f: None)

    def test_goods_in_lists_a_category(self, toys):
        assert {g.name for g in goods_in('general')} >= set(toys)


class TestScatter:
    RECT = (0.0, 0.0, 1.2, 0.6)

    def test_the_same_stream_places_the_same_goods(self, toys):
        a = scatter_goods('general', self.RECT, Stream('t', 1), 0.5)
        b = scatter_goods('general', self.RECT, Stream('t', 1), 0.5)
        assert a == b and a

    def test_another_stream_places_them_differently(self, toys):
        assert scatter_goods('general', self.RECT, Stream('t', 1), 0.5) != scatter_goods('general', self.RECT, Stream('t', 2), 0.5)

    @pytest.mark.parametrize('arrangement', ['scatter', 'rows'])
    @pytest.mark.parametrize('seed', range(8))
    def test_every_good_lies_within_the_rectangle(self, toys, arrangement, seed):
        for p in scatter_goods('general', self.RECT, Stream('t', seed), 0.6, arrangement=arrangement):
            for x, z in footprint(p, GOODS[p.name]):
                assert self.RECT[0] - 1e-9 <= x <= self.RECT[2] + 1e-9 and self.RECT[1] - 1e-9 <= z <= self.RECT[3] + 1e-9

    @pytest.mark.parametrize('arrangement', ['scatter', 'rows'])
    @pytest.mark.parametrize('seed', range(8))
    def test_no_two_goods_on_the_surface_overlap(self, toys, arrangement, seed):
        placed = [p for p in scatter_goods('general', self.RECT, Stream('t', seed), 0.7, arrangement=arrangement) if p.y == 0.0]
        for i, a in enumerate(placed):
            for b in placed[i + 1:]:
                ga, gb = GOODS[a.name], GOODS[b.name]
                assert apart(polygon(a, ga), polygon(b, gb)), (a, b)

    @pytest.mark.parametrize('seed', range(12))
    def test_a_good_is_on_the_surface_or_stands_on_its_own_kind(self, toys, seed):
        placed = scatter_goods('general', self.RECT, Stream('t', seed), 0.9, names=['toy_crate'])
        for p in placed:
            assert p.y == pytest.approx(round(p.y / 0.15) * 0.15)
            if p.y > 0.0:
                below = [q for q in placed if q.name == p.name and (q.x, q.z, q.yaw) == (p.x, p.z, p.yaw) and q.y == pytest.approx(p.y - 0.15)]
                assert below, p
            assert p.y <= 0.15 * 2 + 1e-9

    def test_a_denser_surface_holds_more(self, toys):
        counts = [len(scatter_goods('general', self.RECT, Stream('t', 3), d)) for d in (0.1, 0.3, 0.6)]
        assert counts[0] < counts[1] < counts[2]

    def test_the_covered_share_is_near_the_density(self, toys):
        placed = [p for p in scatter_goods('general', (0.0, 0.0, 2.0, 1.0), Stream('t', 5), 0.4) if p.y == 0.0]
        area = sum(GOODS[p.name].size[0] * GOODS[p.name].size[2] for p in placed)
        assert 0.3 * 2.0 <= area <= 0.55 * 2.0

    def test_aligned_goods_stand_square_to_the_front(self, toys):
        for p in scatter_goods('general', self.RECT, Stream('t', 4), 0.6, names=['toy_box', 'toy_crate']):
            assert abs(p.yaw) <= 0.12 + 1e-9

    def test_rows_run_along_the_front_edge(self, toys):
        placed = scatter_goods('general', self.RECT, Stream('t', 2), 0.3, arrangement='rows')
        front = max(p.z + GOODS[p.name].size[2] / 2 for p in placed)
        assert front == pytest.approx(self.RECT[3] - 0.015, abs=0.1)

    def test_a_row_is_laid_when_the_first_turn_of_a_good_does_not_fit(self, toys):
        shallow = (0.0, 0.0, 1.0, 0.14)
        for seed in range(8):
            placed = scatter_goods('general', shallow, Stream('t', 'shallow', seed), 0.5, names=['toy_loaf'], arrangement='rows')
            assert placed, seed

    def test_names_limit_the_goods(self, toys):
        assert {p.name for p in scatter_goods('general', self.RECT, Stream('t', 1), 0.5, names=['toy_loaf'])} == {'toy_loaf'}

    def test_a_surface_too_small_for_anything_is_left_bare(self, toys):
        assert scatter_goods('general', (0.0, 0.0, 0.05, 0.05), Stream('t', 1), 1.0) == []

    def test_no_density_places_nothing(self, toys):
        assert scatter_goods('general', self.RECT, Stream('t', 1), 0.0) == []

    def test_an_unknown_arrangement_is_refused(self, toys):
        with pytest.raises(ValueError, match='arrangement'):
            scatter_goods('general', self.RECT, Stream('t', 1), 0.5, arrangement='heap')

    def test_an_empty_category_places_nothing(self):
        assert scatter_goods('fish', self.RECT, Stream('t', 1), 0.5, names=['no_such_good']) == []
