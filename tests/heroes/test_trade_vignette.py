"""The trade kit's roles and the rooms the vignette lays out from it."""
import itertools
import math

import pytest

from openglcontext_towns.heroes.furnishings_base import FURNISHINGS
from openglcontext_towns.heroes.trades import CATEGORIES, TRADE_PIECES
from openglcontext_towns.heroes.trades.kit import TOPS, TRADES, shelf_rectangles, surfaces
from openglcontext_towns.heroes.trades.vignette import DEPTH, ROOMS, WIDTH, room_items


def footprint(name: str, x: float, z: float, yaw: float) -> tuple[float, float, float, float]:
    """The box ``(x0, z0, x1, z1)`` that a furnishing's footprint turned by ``yaw`` fits in."""
    w, _, d = FURNISHINGS[name].size
    hx = abs(math.cos(yaw)) * w / 2 + abs(math.sin(yaw)) * d / 2
    hz = abs(math.sin(yaw)) * w / 2 + abs(math.cos(yaw)) * d / 2
    return x - hx, z - hz, x + hx, z + hz


class TestKit:
    def test_there_is_a_kit_for_each_trade_module(self):
        assert set(TRADES) == {'smithy', 'bakery', 'butcher', 'chandler', 'potter', 'draper', 'shop'}

    @pytest.mark.parametrize('trade', sorted(TRADES))
    def test_every_piece_named_is_registered_and_belongs_to_the_trade(self, trade):
        kit = TRADES[trade]
        for name in (*kit.wall, *kit.floor, *kit.counters, *kit.shelving):
            assert name in FURNISHINGS, name
            assert name in TRADE_PIECES or name in kit.counters, name

    @pytest.mark.parametrize('trade', sorted(TRADES))
    def test_it_sells_known_categories(self, trade):
        assert TRADES[trade].sells and set(TRADES[trade].sells) <= set(CATEGORIES)

    @pytest.mark.parametrize('trade', sorted(TRADES))
    def test_shelving_has_boards_and_counters_have_a_top(self, trade):
        for name in TRADES[trade].shelving:
            assert shelf_rectangles(name), name
        for name in TRADES[trade].counters:
            (top,) = surfaces(name)
            assert 0.7 < top.y <= FURNISHINGS[name].size[1], name

    def test_a_top_is_inside_its_pieces_footprint_and_below_its_height(self):
        for name, y in TOPS.items():
            width, height, depth = FURNISHINGS[name].size
            (top,) = surfaces(name)
            assert y < height and top.y == y
            assert -width / 2 <= top.rect[0] < top.rect[2] <= width / 2 and -depth / 2 <= top.rect[1] < top.rect[3] <= depth / 2

    def test_each_shelf_rectangle_is_inside_the_footprint(self):
        for trade in TRADES.values():
            for name in trade.shelving:
                width, height, depth = FURNISHINGS[name].size
                for y, x0, z0, x1, z1 in shelf_rectangles(name):
                    assert 0.0 < y < height and -width / 2 - 0.01 <= x0 < x1 <= width / 2 + 0.01 and -depth / 2 - 0.01 <= z0 < z1 <= depth / 2 + 0.01, (name, y)


class TestRooms:
    def test_there_is_a_room_for_each_trade(self):
        assert [r.trade for r in ROOMS] == ['smithy', 'bakery', 'butcher', 'chandler', 'potter', 'draper', 'shop']

    @pytest.mark.parametrize('room', ROOMS, ids=lambda r: r.trade)
    def test_the_props_are_inside_the_walls(self, room):
        for item in room.items:
            x0, z0, x1, z1 = footprint(item.piece, item.x, item.z, item.yaw)
            assert x0 >= -WIDTH / 2 and x1 <= WIDTH / 2 and z0 >= -DEPTH / 2 and z1 <= DEPTH / 2 + 0.3, item.piece

    @pytest.mark.parametrize('room', ROOMS, ids=lambda r: r.trade)
    def test_no_two_props_on_the_floor_overlap(self, room):
        floor = [i for i in room.items if i.y == 0.0]
        for a, b in itertools.combinations(floor, 2):
            ax0, az0, ax1, az1 = footprint(a.piece, a.x, a.z, a.yaw)
            bx0, bz0, bx1, bz1 = footprint(b.piece, b.x, b.z, b.yaw)
            overlap_x, overlap_z = min(ax1, bx1) - max(ax0, bx0), min(az1, bz1) - max(az0, bz0)
            assert overlap_x <= 0.05 or overlap_z <= 0.05, (a.piece, b.piece, overlap_x, overlap_z)

    @pytest.mark.parametrize('room', ROOMS, ids=lambda r: r.trade)
    def test_a_room_has_its_trades_props_and_goods(self, room):
        names = {p[0] for p in room_items(room, 7)}
        pieces = {i.piece for i in room.items}
        assert len(pieces) >= 6
        assert any(n.startswith('good_') for n in names)
        assert any(p.startswith(room.trade + '_') for p in pieces)

    @pytest.mark.parametrize('room', ROOMS, ids=lambda r: r.trade)
    def test_every_good_stands_over_a_top_of_the_prop_that_carries_it(self, room):
        """A good laid on a prop is within one of the prop's tops, in the prop's own frame, at that top's height or above it."""
        carriers = [i for i in room.items if i.sells]
        for name, x, y, z, _ in room_items(room, 7):
            if not name.startswith('good_'):
                continue
            hits = []
            for item in carriers:
                dx, dz = x - item.x, z - item.z
                lx, lz = dx * math.cos(item.yaw) - dz * math.sin(item.yaw), dx * math.sin(item.yaw) + dz * math.cos(item.yaw)
                hits += [(item.y + s.y, s) for s in surfaces(item.piece) if s.rect[0] <= lx <= s.rect[2] and s.rect[1] <= lz <= s.rect[3]]
            assert any(y >= height - 1e-6 for height, _ in hits), (name, x, y, z)

    def test_the_same_seed_lays_the_same_goods(self):
        assert room_items(ROOMS[1], 7) == room_items(ROOMS[1], 7)
        assert room_items(ROOMS[1], 7) != room_items(ROOMS[1], 8)
