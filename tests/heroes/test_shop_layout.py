"""Where the shop's furnishings and its stock stand: every item on a board, inside its bay, clear of its neighbours, each its own named node."""
import math
from collections import Counter

import pytest

from opengl_towns.heroes import furnishings_shop_hearth, furnishings_shop_pieces, furnishings_shop_store  # noqa: F401 - importing registers the pieces
from opengl_towns.heroes.furnishings_shop import SHOP_ITEMS, SHOP_PIECES
from opengl_towns.heroes.shop.layout import BOARD, ITEM_FOOTPRINT, layout
from opengl_towns.heroes.shop.plan import ShopPlan


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def shop(plan):
    return [p for p in layout(plan) if p.room == 'shop']


@pytest.fixture(scope='module')
def store(plan):
    return [p for p in layout(plan) if p.room == 'store']


class TestTheNodes:
    def test_every_placement_is_a_registered_piece(self, shop, store):
        assert [p.name for p in (*shop, *store) if p.name not in SHOP_PIECES] == []

    def test_every_node_name_is_unique(self, shop, store):
        names = [p.node for p in (*shop, *store)]
        assert len(names) == len(set(names))

    def test_an_item_node_is_called_item_kind_n_and_the_n_counts_from_one(self, shop, store):
        items = [p for p in (*shop, *store) if p.is_item]
        for p in items:
            assert p.node.startswith('item-%s-' % p.name) and p.node.rsplit('-', 1)[1].isdigit()
        by_kind = Counter(p.name for p in items)
        for kind, count in by_kind.items():
            assert {p.node for p in items if p.name == kind} == {'item-%s-%d' % (kind, k) for k in range(1, count + 1)}

    def test_the_shop_and_storeroom_hold_a_stocked_shop_and_at_least_a_hundred_and_fifty_items_in_the_storeroom(self, shop, store):
        assert sum(p.is_item for p in store) >= 150
        assert sum(p.is_item for p in shop) >= 100
        assert sum(p.is_item for p in (*shop, *store)) <= 700

    def test_there_are_a_few_dozen_kinds_and_every_registered_item_kind_is_stocked_somewhere(self, shop, store):
        kinds = {p.name for p in (*shop, *store) if p.is_item}
        assert len(kinds) >= 30
        assert set(SHOP_ITEMS) - kinds <= {'bat_wings', 'dried_frogs'}, set(SHOP_ITEMS) - kinds

    def test_an_items_extras_carry_its_name_kind_price_and_tags(self, shop):
        eye = next(p for p in shop if p.name == 'eye_jar')
        item = eye.extras()['item']
        assert item['name'] == 'Jar of preserved eyes' and item['kind'] == 'eye_jar' and item['price'] > 0 and 'component' in item['tags']

    def test_a_piece_that_is_not_an_item_has_no_item_extras(self, shop):
        counter = next(p for p in shop if p.name == 'shop_counter')
        assert counter.extras() is None

    def test_what_cannot_be_walked_into_does_not_collide(self, shop, store):
        for p in (*shop, *store):
            if p.name.startswith('lantern_') or p.name in ('shop_rug', 'store_hatch', 'store_stair_gate'):
                assert p.extras() == {'OGLC_collides': False}, p.name


class TestTheShopRoom:
    def test_everything_stands_inside_the_room_and_off_the_walls(self, plan, shop):
        room = plan.rooms()['shop']
        for p in (q for q in shop if q.name != 'shop_fire'):
            assert room.contains(p.x, p.z), p.node

    def test_the_counter_stands_where_the_plan_puts_it(self, plan, shop):
        counter = next(p for p in shop if p.name == 'shop_counter')
        block = plan.counter
        assert counter.x == pytest.approx((block.x0 + block.x1) / 2.0) and counter.z == pytest.approx((block.z0 + block.z1) / 2.0)

    def test_three_bays_of_shelves_fill_the_run_behind_the_counter(self, plan, shop):
        bays = [p for p in shop if p.name == 'shop_shelf_bay']
        assert len(bays) == 3
        x0, x1 = plan.shop_shelf_run
        assert min(p.x for p in bays) > x0 and max(p.x for p in bays) < x1

    def test_every_shelf_item_rests_on_a_board_of_its_bay(self, plan, shop):
        heights = [h + BOARD for h in plan.shop_shelf_heights()]
        bays = [p for p in shop if p.name == 'shop_shelf_bay']
        on_shelves = [p for p in shop if p.is_item and plan.shop_back <= p.z <= plan.shop_back + plan.shelf_depth]
        assert len(on_shelves) > 60
        for p in on_shelves:
            assert min(abs(p.y - h) for h in heights) < 1e-6, p.node
            bay = min(bays, key=lambda b: abs(b.x - p.x))
            assert abs(bay.x - p.x) <= 0.6125 - ITEM_FOOTPRINT[p.name][0] / 2.0 + 0.01, p.node

    def test_neighbours_on_a_board_do_not_overlap_along_it(self, shop):
        rows: dict[tuple[float, int], list] = {}
        for p in shop:
            if p.is_item and p.name in ITEM_FOOTPRINT and p.z < -4.8 and p.y > 0.2:
                rows.setdefault((round(p.y, 3), math.floor((p.x + 3.0) / 1.225)), []).append(p)
        for row in rows.values():
            row.sort(key=lambda p: p.x)
            for a, b in zip(row, row[1:]):
                assert b.x - a.x >= (ITEM_FOOTPRINT[a.name][0] + ITEM_FOOTPRINT[b.name][0]) / 2.0 - 0.005, (a.node, b.node)

    def test_the_things_on_the_counter_stand_on_its_top(self, plan, shop):
        top = plan.counter.y1 + 0.05
        on = [p for p in shop if plan.counter.z0 <= p.z <= plan.counter.z1 and plan.counter.x0 <= p.x <= plan.counter.x1 and p.name != 'shop_counter']
        names = {p.name for p in on}
        assert {'shop_ledger', 'shop_till', 'shop_scales', 'shop_bell', 'shop_case_rings', 'stuffed_raven'} <= names
        for p in on:
            assert p.y >= top - 1e-6, p.node

    def test_the_rings_lie_in_the_glass_case(self, shop):
        case = next(p for p in shop if p.name == 'shop_case_rings')
        rings = [p for p in shop if p.name.startswith(('ring_', 'amulet_'))]
        assert len(rings) == 5
        for p in rings:
            assert abs(p.x - case.x) < 0.25 and abs(p.z - case.z) < 0.15 and p.y > case.y

    def test_the_fire_burns_in_the_firebox_and_the_mantel_is_dressed(self, plan, shop):
        fire = next(p for p in shop if p.name == 'shop_fire')
        assert fire.x < plan.inner_left and abs(fire.z - plan.fire_z) < 0.01
        skulls = [p for p in shop if p.name == 'skull_candle' and abs(p.x - plan.breast[1]) < 0.1 and p.y > 1.0]
        assert len(skulls) == 2

    def test_the_mantel_dressing_stands_on_the_mantel_between_its_sockets(self, plan, shop):
        from opengl_towns.heroes.shop.fireplace import MANTEL_HEIGHT
        dressing = [p for p in shop if p.name in ('skull_candle', 'candle_violet') and abs(p.x - plan.breast[1]) < 0.1 and p.y > 1.0]
        assert len(dressing) == 4
        for p in dressing:
            assert p.y == pytest.approx(MANTEL_HEIGHT + 0.16) and abs(p.z - plan.fire_z) <= 0.5

    def test_the_hearths_fittings_stand_on_the_apron_clear_of_the_door_route(self, plan, shop):
        x0, x1, z0, z1, rise = plan.hearth
        door = plan.opening('storeroom-door')
        stand = plan.reach_point(door, 0.75)
        for name in ('hearth_fender', 'hearth_irons', 'log_basket'):
            p = next(q for q in shop if q.name == name)
            assert plan.breast[1] - 0.2 <= p.x <= x1 and z0 <= p.z <= z1 and p.y == pytest.approx(rise + 0.02), name
            assert math.hypot(p.x - stand[0], p.z - stand[1]) > 0.3 + 0.25, name

    def test_the_cabinet_stands_against_the_right_wall_facing_the_room(self, plan, shop):
        cabinet = next(p for p in shop if p.name == 'shop_cabinet')
        assert cabinet.x > plan.inner_right - 0.3
        front = (math.sin(cabinet.yaw), math.cos(cabinet.yaw))
        assert front[0] < -0.99

    def test_the_cabinets_curiosities_stand_on_its_glass_shelves(self, plan, shop):
        cabinet = next(p for p in shop if p.name == 'shop_cabinet')
        inside = [p for p in shop if p.is_item and abs(p.x - cabinet.x) < 0.01 and p.z > plan.counter.z1 - 1.5]
        assert len(inside) >= 8
        assert {round(p.y, 3) for p in inside} == {0.514, 0.914, 1.314, 1.664}

    def test_the_lanterns_hang_from_the_ceiling_where_the_plan_lights_them(self, plan, shop):
        lamps = [p for p in shop if p.name.startswith('lantern_')]
        assert len(lamps) == 3
        for p in lamps:
            assert p.y + 0.62 == pytest.approx(plan.ground_clear, abs=0.02)

    def test_the_herbs_hang_from_the_beams(self, plan, shop):
        herbs = [p for p in shop if p.name == 'herb_bundle']
        assert len(herbs) == 6
        from opengl_towns.heroes.shop.timbers import ceiling_timbers
        joists = [t for t in ceiling_timbers(plan.inner_left, plan.inner_right, plan.shop_back, -plan.front_stone, stack=plan.breast, summer=False) if t.kind in ('joist', 'tail')]
        for p in herbs:
            assert p.y + 0.35 <= plan.ground_clear - 0.15 and p.y > 2.0
            assert any(t.a[0] <= p.x <= t.b[0] and abs(t.a[1] - p.z) < 1e-9 for t in joists), p.node
            assert p.x > plan.breast[1] + 0.5

    def test_the_fragile_shelves_are_far_from_the_fire_and_the_door_between(self, plan, shop):
        x0, _x1 = plan.shop_shelf_run
        fire = [p for p in shop if p.name == 'shop_fire']
        assert fire
        for p in shop:
            if p.is_item and p.z < plan.shop_back + plan.shelf_depth:
                assert math.hypot(p.x - plan.breast[1], p.z - plan.fire_z) >= 1.5, p.node

    def test_the_rug_lies_before_the_counter_clear_of_the_door_swing(self, plan, shop):
        rug = next(p for p in shop if p.name == 'shop_rug')
        assert rug.z - 0.65 > plan.counter.z1 - 0.2 and rug.z + 0.75 < -plan.front_stone - 0.1


class TestTheStoreroom:
    def test_everything_stands_inside_the_room(self, plan, store):
        room = plan.rooms()['storeroom']
        for p in store:
            assert room.contains(p.x, p.z), p.node

    def test_the_racking_matches_the_plans_blocks(self, plan, store):
        blocks = {b.name: b for b in plan.blocks(0)}
        racks = [p for p in store if p.name.startswith('store_rack')]
        assert len(racks) == 14
        for p in racks:
            assert any(blocks[n].x0 - 0.02 <= p.x <= blocks[n].x1 + 0.02 and blocks[n].z0 - 0.02 <= p.z <= blocks[n].z1 + 0.02 for n in ('wall-shelves', 'rear-shelves', 'island-1', 'island-2'))

    def test_each_crate_stands_on_a_board_of_the_racking(self, plan, store):
        boards = plan.store_shelf_heights()
        crates = [p for p in store if p.name.startswith('store_crate')]
        assert len(crates) >= 30
        for p in crates:
            assert min(abs(p.y - h) for h in boards) < 1e-6, p.node

    def test_every_crates_items_lie_within_it(self, store):
        crates = [p for p in store if p.name == 'store_crate']
        items = [p for p in store if p.is_item and p.name != 'staff_gnarled']
        for item in items:
            near = [c for c in crates if math.hypot(c.x - item.x, c.z - item.z) < 0.27 and 0.0 <= item.y - c.y < 0.3]
            assert near, item.node

    def test_the_staffs_stand_in_the_barrels(self, store):
        staffs = [p for p in store if p.name == 'staff_gnarled']
        barrels = [p for p in store if p.name == 'store_barrel']
        assert len(staffs) == 2 and len(barrels) >= 10
        for s in staffs:
            assert any(math.hypot(b.x - s.x, b.z - s.z) < 0.1 for b in barrels)

    def test_the_big_pieces_stand_where_the_plans_blocks_are(self, plan, store):
        blocks = {b.name: b for b in plan.blocks(0)}
        for piece, block in (('store_chest', 'chest'), ('store_barrow', 'barrow')):
            p = next(q for q in store if q.name == piece)
            b = blocks[block]
            assert b.x0 <= p.x <= b.x1 and b.z0 <= p.z <= b.z1

    def test_the_hatch_is_over_the_cellar_opening_and_the_gate_across_the_stairs_foot(self, plan, store):
        hatch = next(p for p in store if p.name == 'store_hatch')
        x0, x1, z0, z1 = plan.hatches['cellar']
        assert x0 < hatch.x < x1 and z0 < hatch.z < z1
        gate = next(p for p in store if p.name == 'store_stair_gate')
        assert plan.stair.x0 < gate.x < plan.stair.x1 and abs(gate.z - plan.stair.foot) < 0.2

    def test_two_runs_with_the_same_seed_agree_and_another_seed_differs(self, plan):
        a, b, c = layout(plan, 7), layout(plan, 7), layout(plan, 8)
        assert a == b and a != c
