"""The storeroom's stock as data: a group on every board, treasure boxes rather than barrels, sigil crates, glass cases with one item each and racks of dozens of bottles."""
import math
from collections import Counter

import pytest

from openglcontext_towns.heroes import (  # noqa: F401 - importing registers the pieces
    furnishings_cellar,
    furnishings_shop_pieces,
    furnishings_shop_store,
    furnishings_store_boxes,
    furnishings_store_cases,
    furnishings_store_crates,
    furnishings_store_racks,
)
from openglcontext_towns.heroes.furnishings_shop import SHOP_ITEMS, SHOP_PIECES
from openglcontext_towns.heroes.furnishings_store_boxes import CHEST_SIZES, CONTAINERS
from openglcontext_towns.heroes.furnishings_store_cases import CASE_BED, CASE_HOLDS, CASE_SIZES
from openglcontext_towns.heroes.furnishings_store_crates import CRATE_SIGILS, crate_name
from openglcontext_towns.heroes.furnishings_store_racks import BOTTLES, RACK_SIZES, slots
from openglcontext_towns.heroes.shop.layout import layout
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.store_layout import CRATE_THEMES, TIERS, store_layout
from openglcontext_towns.heroes.shop.walk import floor

CHESTS = set(CHEST_SIZES)
SIGIL_CRATES = {crate_name(s) for s in CRATE_SIGILS}
CASES = {n for n in CASE_SIZES if n != 'store_vitrine'}
RACKS = set(RACK_SIZES)
BOTTLE_NAMES = {b.name for b in BOTTLES}
#: The pieces that stand on a board and hold or carry others.
BOARD_PIECES = CHESTS | SIGIL_CRATES | CASES | RACKS | {'store_crate'}


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def store(plan):
    return store_layout(plan)


def footprint(p):
    """The axis-aligned rectangle of a piece turned by its yaw: ``(x0, x1, z0, z1)``."""
    w, _h, d = SHOP_PIECES[p.name].size
    c, s = abs(math.cos(p.yaw)), abs(math.sin(p.yaw))
    hx, hz = (w * c + d * s) / 2.0, (w * s + d * c) / 2.0
    return (p.x - hx, p.x + hx, p.z - hz, p.z + hz)


class TestTheBoards:
    def test_every_tier_has_a_group_for_every_board_of_its_height(self, plan):
        boards = 3 + 4 + 12
        assert len(TIERS) == len(plan.store_shelf_heights())
        for tier in TIERS:
            assert sum(tier.values()) == boards

    def test_each_piece_on_a_board_rests_on_a_board_or_on_another_piece_of_its_stack(self, plan, store):
        boards = plan.store_shelf_heights()
        for p in store:
            if p.name not in BOARD_PIECES:
                continue
            below = [h for h in boards if h <= p.y + 1e-6]
            assert below, p.node
            lift = p.y - max(below)
            stacked = {0.0, 0.3, *(size[1] for size in CHEST_SIZES.values())}
            assert any(abs(lift - h) < 1e-6 for h in stacked), (p.node, lift)

    def test_a_stack_fits_under_the_board_above(self, plan, store):
        boards = plan.store_shelf_heights()
        for p in store:
            if p.name not in BOARD_PIECES or p.y > 2.3:
                continue
            above = min((h for h in boards if h > p.y + 0.01), default=None)
            if above is not None:
                assert p.y + SHOP_PIECES[p.name].size[1] <= above - 0.04 + 1e-6, p.node

    def test_every_piece_stands_inside_its_bays_width_and_depth(self, plan, store):
        bays = {b.name: b for b in plan.blocks(0)}
        rects = [bays[n] for n in ('wall-shelves', 'rear-shelves', 'island-1', 'island-2')]
        for p in store:
            if p.name not in BOARD_PIECES:
                continue
            x0, x1, z0, z1 = footprint(p)
            assert any(r.x0 - 0.03 <= x0 and x1 <= r.x1 + 0.03 and r.z0 - 0.03 <= z0 and z1 <= r.z1 + 0.03 for r in rects), p.node

    def test_no_two_pieces_overlap_where_they_share_a_height(self, store):
        pieces = [p for p in store if p.name in BOARD_PIECES]
        for i, a in enumerate(pieces):
            ax0, ax1, az0, az1 = footprint(a)
            ah = SHOP_PIECES[a.name].size[1]
            for b in pieces[i + 1:]:
                bh = SHOP_PIECES[b.name].size[1]
                if a.y + ah <= b.y + 0.01 or b.y + bh <= a.y + 0.01:
                    continue
                bx0, bx1, bz0, bz1 = footprint(b)
                overlap_x, overlap_z = min(ax1, bx1) - max(ax0, bx0), min(az1, bz1) - max(az0, bz0)
                assert overlap_x < 0.04 or overlap_z < 0.04, (a.node, b.node)

    def test_a_stack_has_a_crate_on_a_crate_of_another_sigil(self, store):
        crates = [p for p in store if p.name in SIGIL_CRATES]
        tops = [p for p in crates if any(q is not p and abs(q.x - p.x) < 0.12 and abs(q.z - p.z) < 0.12 and abs(p.y - q.y - 0.3) < 1e-6 for q in crates)]
        assert len(tops) >= 5


class TestTheMix:
    def test_barrels_are_a_few_and_the_stock_is_boxes_cases_and_bottles(self, store):
        barrels = [p for p in store if p.name in ('store_barrel', 'cellar_barrel_salt')]
        boxes = [p for p in store if p.name in CHESTS | SIGIL_CRATES]
        assert 2 <= len(barrels) <= 3
        assert len(boxes) >= 12 * len(barrels)

    def test_chests_come_in_five_makes_and_stand_a_couple_dozen_strong(self, store):
        counts = Counter(p.name for p in store if p.name in CHESTS)
        assert set(counts) == CHESTS and sum(counts.values()) >= 25
        assert counts['store_chest_flat'] >= 3 and counts['store_chest_leather'] >= 3

    def test_every_chest_is_locked_and_says_what_it_holds(self, store):
        for p in store:
            if p.name not in CHESTS:
                continue
            container = p.extras()['container']
            assert container['locked'] is True and container['lock'] == 'escutcheon' and container['kind'] == CONTAINERS[p.name].kind
            assert all(kind in SHOP_ITEMS for kind in container['holds']), p.node

    def test_there_are_four_sigils_on_crates_and_each_is_on_at_least_five(self, store):
        counts = Counter(p.name for p in store if p.name in SIGIL_CRATES)
        assert set(counts) == SIGIL_CRATES and min(counts.values()) >= 5 and sum(counts.values()) >= 40

    def test_a_sigil_crate_holds_what_its_sigil_stands_for(self, store):
        for p in store:
            if p.name not in SIGIL_CRATES:
                continue
            container = p.extras()['container']
            assert container['sigil'] == p.name[-1]
            assert set(container['holds']) <= set(CRATE_THEMES[container['sigil']]), p.node

    def test_the_glass_cases_hold_one_item_each_standing_on_the_velvet(self, store):
        cases = [p for p in store if p.name in CASES]
        assert len(cases) >= 12 and {p.name for p in cases} >= CASES
        items = [p for p in store if p.is_item and p.name in {k for names in CASE_HOLDS.values() for k in names}]
        for case in cases:
            x0, x1, z0, z1 = footprint(case)
            inside = [i for i in items if x0 < i.x < x1 and z0 < i.z < z1 and abs(i.y - (case.y + CASE_BED[case.name])) < 1e-6]
            assert len(inside) == 1 and inside[0].name in CASE_HOLDS[case.name], case.node

    def test_the_vitrine_stands_in_a_corner_with_a_crystal_ball_or_orb_in_it(self, plan, store):
        vitrine = next(p for p in store if p.name == 'store_vitrine')
        inside = [p for p in store if p.name in CASE_HOLDS['store_vitrine'] and abs(p.x - vitrine.x) < 0.01 and abs(p.z - vitrine.z) < 0.01]
        assert len(inside) == 1 and inside[0].y == pytest.approx(CASE_BED['store_vitrine'])
        assert vitrine.x > plan.inner_right - 0.7

    def test_the_racks_hold_dozens_of_bottles_each_standing_on_a_step_inside_it(self, store):
        racks = [p for p in store if p.name in RACKS]
        assert len(racks) >= 8
        bottles = [p for p in store if p.name in BOTTLE_NAMES]
        assert len(bottles) >= 200
        for rack in racks:
            positions = slots(rack.name)
            assert 24 <= len(positions) <= 48
            c, s = math.cos(rack.yaw), math.sin(rack.yaw)
            expected = {(round(rack.x + c * x + s * z, 3), round(rack.y + y, 3), round(rack.z - s * x + c * z, 3)) for x, y, z in positions}
            mine = {(round(b.x, 3), round(b.y, 3), round(b.z, 3)) for b in bottles if abs(b.x - rack.x) < 0.7 and abs(b.z - rack.z) < 0.7 and abs(b.y - rack.y) < 0.4}
            assert expected <= mine, rack.node

    def test_the_bottles_are_eight_kinds_that_share_their_meshes_and_are_all_items(self, store):
        kinds = Counter(p.name for p in store if p.name in BOTTLE_NAMES)
        assert set(kinds) == BOTTLE_NAMES and min(kinds.values()) >= 15
        for kind in kinds:
            assert kind in SHOP_ITEMS and 'component' in SHOP_ITEMS[kind].tags

    def test_the_storeroom_holds_between_three_and_six_hundred_items(self, store):
        assert 300 <= sum(p.is_item for p in store) <= 600


class TestTheFloor:
    def test_the_ladder_the_chest_the_barrow_the_vitrine_and_the_salt_barrel_stand_in_their_blocks(self, plan, store):
        blocks = {b.name: b for b in plan.blocks(0)}
        for piece, block in (('store_ladder', 'ladder'), ('store_chest', 'chest'), ('store_barrow', 'barrow'), ('store_vitrine', 'vitrine'), ('cellar_barrel_salt', 'salt-barrel'), ('store_barrel', 'staff-barrel')):
            p = next(q for q in store if q.name == piece)
            b = blocks[block]
            assert b.x0 - 0.05 <= p.x <= b.x1 + 0.05 and b.z0 - 0.05 <= p.z <= b.z1 + 0.05, piece

    def test_the_hoist_hangs_from_a_beam_over_the_middle_of_the_stairwell(self, plan, store):
        hoist = next(p for p in store if p.name == 'store_hoist')
        x0, x1, z0, z1 = plan.hatches['cellar']
        assert x0 < hoist.x < x1 and z0 < hoist.z < z1
        assert hoist.y + SHOP_PIECES['store_hoist'].size[1] == pytest.approx(plan.ground_clear - 0.21)
        assert hoist.extras() == {'OGLC_collides': False}

    def test_the_door_to_the_stair_and_the_stairwell_are_not_blocked_by_anything_on_the_floor(self, plan):
        ground = floor(plan, 0)
        door = plan.opening('storeroom-door')
        stand = plan.reach_point(door, 0.75)
        stair = plan.stair
        hatch = plan.hatches['cellar']
        assert ground.can_reach(stand, ((stair.x0 + stair.x1) / 2.0 - 0.2, stair.foot + 0.45))
        assert ground.can_reach(stand, ((hatch[0] + hatch[1]) / 2.0, hatch[3] + 0.4))
        assert ground.can_reach(((stair.x0 + stair.x1) / 2.0 - 0.2, stair.foot + 0.45), ((hatch[0] + hatch[1]) / 2.0, hatch[3] + 0.4))

    def test_nothing_on_the_floor_stands_in_the_way_of_the_door_stair_and_hatch_routes(self, plan, store):
        ground = floor(plan, 0)
        floor_pieces = [p for p in store if p.y < 0.01 and p.name not in BOARD_PIECES and not p.name.startswith(('store_rack', 'lantern')) and p.solid and not p.is_item]
        assert floor_pieces
        for p in floor_pieces:
            assert not ground.is_free(p.x, p.z), p.node

    def test_the_stock_is_the_same_on_every_run_and_changes_with_the_seed(self, plan):
        assert store_layout(plan, 3) == store_layout(plan, 3)
        assert store_layout(plan, 3) != store_layout(plan, 4)

    def test_the_whole_layout_names_every_node_once(self, plan):
        names = [p.node for p in layout(plan)]
        assert len(names) == len(set(names))
