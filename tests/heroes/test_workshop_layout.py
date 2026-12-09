"""The workshop's layout as arithmetic: everything inside the room, nothing overlapping, the stair, the hatch, the breast, the drapes and the lanes kept clear, and a walker 0.6 m wide able to reach every part."""
from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
import pytest

from opengl_towns.heroes.furnishings_workshop import WORKSHOP
from opengl_towns.heroes.furnishings_workshop_bounds import BOUNDS
from opengl_towns.heroes.furnishings_workshop_cases import LOW_WIDTH, TALL_WIDTHS
from opengl_towns.heroes.furnishings_workshop_hangings import LANTERN_CORE
from opengl_towns.heroes.shop.plan import Block, ShopPlan
from opengl_towns.heroes.shop.walk import STEP, Floor
from opengl_towns.heroes.shop.workshop_layout import (
    SHELF_TOP,
    TABLE_TOPS,
    WORKSHOP_HINTS,
    Placement,
    drape_blocks,
    footprint,
    footprint_block,
    workshop_lamps,
    workshop_layout,
)

#: What is flat on the floor and walked over, and what is placed on the circle.
FLAT = ('rug', 'circle')
ON_CIRCLE = ('ws_ritual_bowl', 'ws_candle_ritual', 'ws_ritual_knife', 'ws_jar_sealed')
#: The usable top of each table as half-extents along its own x and z; the round one is a disc.
TOPS = {'ws_table_long': (1.2, 0.45), 'ws_table_mid': (0.6, 0.3), 'ws_table_side': (0.65, 0.25), 'ws_table_round': (0.475, 0.475)}


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def placed(plan):
    return workshop_layout(plan)


@pytest.fixture(scope='module')
def room(plan):
    return plan.rooms()['workshop']


def on_floor(p: Placement) -> bool:
    """Whether the piece stands on the floor and has a footprint that something else may not share."""
    kind = WORKSHOP[p.name].kind
    if p.support or kind in FLAT or kind in ('drape', 'lantern'):
        return False
    return WORKSHOP[p.name].rests != 'hanging' and not (kind == 'mirror' and p.name == 'ws_mirror_wall')


def overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    """Whether two convex quadrilaterals overlap (the separating axes of their edges)."""
    pa_, pb_ = [np.array(p) for p in a], [np.array(p) for p in b]
    for poly in (pa_, pb_):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            u = [float(axis @ p) for p in pa_]
            v = [float(axis @ p) for p in pb_]
            if max(u) <= min(v) + 1e-9 or max(v) <= min(u) + 1e-9:
                return False
    return True


def table_point(table: Placement, x: float, z: float) -> tuple[float, float]:
    """The ``(u, v)`` of the world point ``(x, z)`` in ``table``'s own frame."""
    dx, dz = x - table.x, z - table.z
    c, s = math.cos(table.yaw), math.sin(table.yaw)
    return dx * c - dz * s, dx * s + dz * c


class TestWhatIsPlaced:
    def test_every_piece_is_a_registered_model_with_measured_bounds(self, placed):
        assert [p.name for p in placed if p.name not in WORKSHOP or p.name not in BOUNDS] == []

    def test_the_nodes_have_distinct_names(self, placed):
        names = [p.node for p in placed]
        assert len(names) == len(set(names)) and '' not in names

    def test_every_piece_is_in_the_workshop(self, placed):
        assert {p.room for p in placed} == {'workshop'}

    def test_each_node_carries_its_name_kind_and_tags_for_a_game_to_read(self, placed):
        for p in placed:
            prop = p.extras()['prop']
            assert prop['name'] and prop['kind'] and isinstance(prop['tags'], list), p.node

    def test_what_is_walked_through_does_not_collide(self, placed):
        for p in placed:
            if p.support or WORKSHOP[p.name].kind in FLAT or WORKSHOP[p.name].kind in ('drape', 'lantern'):
                assert p.extras().get('OGLC_collides') is False, p.node

    def test_the_furniture_that_blocks_a_walker_collides(self, placed):
        for p in placed:
            if WORKSHOP[p.name].kind in ('table', 'bed', 'bookcase', 'dresser', 'chair'):
                assert 'OGLC_collides' not in p.extras(), p.node

    def test_the_workshop_holds_a_hundred_pieces_or_more_in_a_dozen_kinds(self, placed):
        kinds = {WORKSHOP[p.name].kind for p in placed}
        assert len(placed) >= 100 and len(kinds) >= 12, (len(placed), sorted(kinds))

    def test_items_of_one_kind_share_one_model(self, placed):
        counts = Counter(p.name for p in placed)
        repeated = {name: n for name, n in counts.items() if n >= 2}
        assert len(repeated) >= 8 and sum(repeated.values()) >= 30, repeated


class TestInTheRoom:
    def test_every_piece_stands_inside_the_room(self, placed, room):
        for p in placed:
            if WORKSHOP[p.name].kind == 'drape':
                continue
            for x, z in footprint(p):
                assert room.x0 - 0.02 <= x <= room.x1 + 0.02 and room.z0 - 0.02 <= z <= room.z1 + 0.02, (p.node, x, z)

    def test_every_drape_stays_within_the_walls_but_for_the_brackets(self, placed, room):
        for p in placed:
            if WORKSHOP[p.name].kind != 'drape':
                continue
            for x, z in footprint(p):
                assert room.x0 <= x <= room.x1 and room.z0 - 0.03 <= z <= room.z1 + 0.03, (p.node, x, z)

    def test_the_pieces_on_the_floor_do_not_overlap(self, placed):
        floor = [p for p in placed if on_floor(p) and p.name not in ON_CIRCLE]
        assert len(floor) > 30
        bad = [(a.node, b.node) for a, b in itertools.combinations(floor, 2) if overlap(footprint(a), footprint(b))]
        assert bad == []

    def test_a_piece_on_a_table_stands_on_its_top_and_inside_it(self, placed):
        by_node = {p.node: p for p in placed}
        count = 0
        for p in placed:
            table = by_node.get(p.support)
            if table is None or table.name not in TOPS:
                continue
            count += 1
            under = p.y == pytest.approx(table.y + SHELF_TOP, abs=1e-6)
            assert under or p.y == pytest.approx(table.y + TABLE_TOPS[table.name], abs=1e-6), p.node
            hu, hv = TOPS[table.name]
            if under:
                hu, hv = hu - 0.1, hv - 0.08
            lo_x, _, lo_z, hi_x, _, hi_z = BOUNDS[p.name]
            c, s = math.cos(p.yaw - table.yaw), math.sin(p.yaw - table.yaw)
            u0, v0 = table_point(table, p.x, p.z)
            for lx, lz in ((lo_x, lo_z), (hi_x, lo_z), (hi_x, hi_z), (lo_x, hi_z)):
                u, v = u0 + lx * c + lz * s, v0 - lx * s + lz * c
                if table.name == 'ws_table_round':
                    assert math.hypot(u, v) <= hu + 0.01, (p.node, u, v)
                else:
                    assert abs(u) <= hu + 0.01 and abs(v) <= hv + 0.01, (p.node, u, v)
        assert count >= 24

    def test_the_pieces_on_one_table_do_not_overlap(self, placed):
        groups: dict[tuple[str, float], list[Placement]] = {}
        for p in placed:
            if p.support:
                groups.setdefault((p.support, round(p.y, 3)), []).append(p)
        assert len(groups) >= 7
        bad = []
        for support, items in groups.items():
            for a, b in itertools.combinations(items, 2):
                if overlap(footprint(a), footprint(b)):
                    bad.append((support, a.node, b.node))
        assert bad == []

    def test_a_piece_on_a_low_case_stands_on_its_top(self, placed):
        by_node = {p.node: p for p in placed}
        found = 0
        for p in placed:
            case = by_node.get(p.support)
            if case is None or WORKSHOP[case.name].kind != 'bookcase':
                continue
            found += 1
            assert p.y == pytest.approx(case.y + 0.85, abs=1e-6)
            lo_x, _, _, hi_x, _, _ = BOUNDS[case.name]
            assert abs(p.x - case.x) + max(abs(BOUNDS[p.name][0]), abs(BOUNDS[p.name][3])) <= (hi_x - lo_x) / 2 + 0.01, p.node
        assert found >= 4

    def test_everything_on_the_circle_lies_within_its_radius_and_apart(self, plan, placed):
        cx, cz, radius = plan.circle
        items = [p for p in placed if p.name in ON_CIRCLE]
        assert len(items) >= 14
        for p in items:
            assert math.hypot(p.x - cx, p.z - cz) + 0.05 <= radius, p.node
        bad = [(a.node, b.node) for a, b in itertools.combinations(items, 2) if overlap(footprint(a), footprint(b))]
        assert bad == []

    def test_the_circle_decal_is_the_plans_circle(self, plan, placed):
        decal = next(p for p in placed if p.name == 'ws_circle')
        cx, cz, radius = plan.circle
        lo_x, _, lo_z, hi_x, _, hi_z = BOUNDS['ws_circle']
        assert (decal.x, decal.z) == (cx, cz) and decal.y == plan.workshop_floor
        assert (hi_x - lo_x) / 2 == pytest.approx(radius, abs=0.01) and (hi_z - lo_z) / 2 == pytest.approx(radius, abs=0.01)

    def test_no_piece_stands_on_the_circle_but_what_belongs_there(self, plan, placed):
        cx, cz, radius = plan.circle
        for p in placed:
            if p.name in ON_CIRCLE or p.name == 'ws_circle' or p.support or not on_floor(p):
                continue
            for x, z in footprint(p):
                assert math.hypot(x - cx, z - cz) > radius - 0.05 or WORKSHOP[p.name].kind in ('bookcase',) and False, (p.node, x, z)


class TestClearOfTheBuilding:
    def test_the_stairwell_the_hatch_and_the_chimney_breast_are_clear(self, plan, placed):
        blocks = {b.name: b for b in plan.blocks(1)}
        hx0, hx1, hz0, hz1 = plan.hatches['attic']
        hatch = Block('hatch', 1, hx0, hx1, hz0, hz1)
        for p in placed:
            if not on_floor(p):
                continue
            fb = footprint_block(p)
            assert not fb.overlaps(blocks['stairwell']), p.node
            assert not fb.overlaps(blocks['chimney-breast']), p.node
            assert not fb.overlaps(hatch), p.node

    def test_the_ways_the_plan_keeps_clear_are_clear(self, plan, placed):
        for p in placed:
            if not on_floor(p) or p.name in ON_CIRCLE:
                continue
            fb = footprint_block(p)
            for lane in plan.lanes():
                assert not lane.touches(fb), (p.node, lane.name)

    def test_nothing_on_the_floor_stands_where_a_drape_hangs(self, plan, placed):
        slabs = drape_blocks(plan)
        for p in placed:
            if not on_floor(p) or WORKSHOP[p.name].kind == 'bookcase':
                continue
            fb = footprint_block(p)
            for slab in slabs:
                assert not fb.overlaps(slab), (p.node, slab.name)

    def test_the_bookcases_are_those_of_the_plan_each_with_a_bay_of_its_width(self, plan, placed):
        by_node = {p.node: p for p in placed}
        for case in plan.bookcases():
            p = by_node['bookcase-' + case.name]
            assert (p.x, p.z, p.yaw) == (case.x, case.z, case.yaw)
            widths = [LOW_WIDTH] if case.height < 1.5 else list(TALL_WIDTHS)
            assert min(abs(w / 100.0 - case.width) for w in widths) <= 0.02, case.name
            lo_x, _, _, hi_x, _, _ = BOUNDS[p.name]
            assert hi_x - lo_x <= case.width + 0.035, case.name

    def test_hanging_pieces_hang_clear_of_a_head_and_from_the_beams(self, plan, placed):
        ceiling = plan.workshop_floor + plan.workshop_clear
        hanging = [p for p in placed if WORKSHOP[p.name].rests == 'hanging']
        assert len([p for p in hanging if WORKSHOP[p.name].kind == 'cage']) >= 3
        for p in hanging:
            assert p.y + BOUNDS[p.name][4] == pytest.approx(ceiling, abs=0.02), p.node
            if WORKSHOP[p.name].kind == 'cage':
                assert p.y - plan.workshop_floor >= 1.75, p.node


def walking_floor(plan: ShopPlan, placed: list[Placement]) -> Floor:
    """The cells a walker's centre can stand on: the room shrunk by the walker's radius less the plan's blocks (but the bed corner) and every solid piece grown by it."""
    r = plan.walker / 2.0
    room = plan.rooms()['workshop']
    xs = np.arange(room.x0 - 0.5, room.x1 + 0.5 + STEP / 2.0, STEP)
    zs = np.arange(room.z0 - 0.5, room.z1 + 0.5 + STEP / 2.0, STEP)
    x, z = np.meshgrid(xs, zs)
    free = (x >= room.x0 + r) & (x <= room.x1 - r) & (z >= room.z0 + r) & (z <= room.z1 - r)
    blocks = [b for b in plan.blocks(1) if b.name != 'bed-corner']
    blocks += [footprint_block(p) for p in placed if on_floor(p) and p.extras().get('OGLC_collides', True) and WORKSHOP[p.name].kind != 'bookcase']
    for b in blocks:
        dx = np.maximum(np.maximum(b.x0 - x, x - b.x1), 0.0)
        dz = np.maximum(np.maximum(b.z0 - z, z - b.z1), 0.0)
        free &= ~(np.hypot(dx, dz) < r - 1e-9)
    return Floor(float(xs[0]), float(zs[0]), free)


class TestReach:
    @pytest.fixture(scope='class')
    def floor(self, plan, placed):
        return walking_floor(plan, placed)

    def reachable(self, floor, plan, x, z):
        return floor.can_reach(plan.workshop_exit, (x, z))

    def test_the_walker_gets_off_the_stair_into_the_room(self, plan, floor):
        assert floor.is_free(*plan.workshop_exit)
        assert floor.reach(*plan.workshop_exit).sum() > 2000

    def test_every_table_has_a_side_a_walker_can_stand_at(self, plan, placed, floor):
        tables = [p for p in placed if WORKSHOP[p.name].kind == 'table']
        assert len(tables) == 5
        for t in tables:
            hu, hv = TOPS[t.name]
            c, s = math.cos(t.yaw), math.sin(t.yaw)
            sides = [(t.x + (hu + 0.36) * sx * c + 0.0 * s, t.z - (hu + 0.36) * sx * s) for sx in (-1, 1)] + \
                    [(t.x + (hv + 0.36) * sz * s, t.z + (hv + 0.36) * sz * c) for sz in (-1, 1)]
            assert any(self.reachable(floor, plan, x, z) for x, z in sides), t.node

    def test_both_long_sides_of_the_long_bench_are_reachable(self, plan, placed, floor):
        t = next(p for p in placed if p.name == 'ws_table_long')
        lo_z, hi_z = BOUNDS['ws_table_long'][2], BOUNDS['ws_table_long'][5]
        assert self.reachable(floor, plan, t.x, t.z + hi_z + 0.35) and self.reachable(floor, plan, t.x, t.z + lo_z - 0.35)

    def test_the_walker_reaches_the_circle_and_stands_at_its_middle(self, plan, floor):
        cx, cz, radius = plan.circle
        assert self.reachable(floor, plan, cx, cz)
        edge = [(cx + (radius + 0.35) * math.cos(a), cz + (radius + 0.35) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        assert sum(self.reachable(floor, plan, x, z) for x, z in edge) >= 4

    def test_the_walker_reaches_the_bed_the_washstand_and_the_dresser(self, plan, placed, floor):
        bed = next(p for p in placed if p.name == 'ws_bed')
        hi_x = bed.x + BOUNDS['ws_bed'][3]
        assert self.reachable(floor, plan, hi_x + 0.35, bed.z + 0.4)
        wash = next(p for p in placed if p.name == 'ws_washstand')
        assert self.reachable(floor, plan, wash.x + 0.8, wash.z)
        dresser = next(p for p in placed if p.name == 'ws_dresser')
        assert self.reachable(floor, plan, dresser.x, dresser.z + BOUNDS['ws_dresser'][5] + 0.35)

    def test_the_walker_reaches_every_window_and_the_attic_hatch(self, plan, floor):
        for o in plan.windows(1):
            x, z = plan.reach_point(o, 0.8)
            assert self.reachable(floor, plan, x, z), o.name
        hx0, hx1, hz0, hz1 = plan.hatches['attic']
        assert self.reachable(floor, plan, hx0 - 0.35, (hz0 + hz1) / 2)

    def test_the_walker_reaches_the_turned_mirror_and_the_chair(self, plan, placed, floor):
        chair = next(p for p in placed if p.name == 'ws_chair_strapped')
        assert self.reachable(floor, plan, chair.x + 0.8 * math.sin(chair.yaw), chair.z + 0.8 * math.cos(chair.yaw))
        mirror = next(p for p in placed if p.name == 'ws_mirror_tall')
        assert self.reachable(floor, plan, mirror.x - 0.7, mirror.z)


class TestDrapes:
    def test_each_window_has_a_drawn_and_an_open_drape_and_one_is_shown(self, plan, placed):
        for window in plan.windows(1):
            pair = [p for p in placed if p.window == window.name]
            assert sorted(p.state for p in pair) == ['drawn', 'open'], window.name
            assert sorted(p.node for p in pair) == ['drape-%s-drawn' % window.name, 'drape-%s-open' % window.name]
            assert sum(p.shown for p in pair) == 1

    def test_a_drape_hangs_over_its_window_at_the_height_of_the_plans_pole(self, plan, placed):
        for d in plan.drapes():
            for p in (p for p in placed if p.window == d.window):
                assert p.x == pytest.approx(d.x) and p.y == plan.workshop_floor
                assert p.y + BOUNDS[p.name][4] >= d.pole - 0.01

    def test_the_drapes_face_into_the_room_and_hang_off_the_wall_clear_of_the_bookcases(self, plan, placed):
        for window in plan.windows(1):
            front = window.wall == 'front'
            for p in (p for p in placed if p.window == window.name):
                wall = plan.front_inner(1) if front else plan.inner_rear
                assert abs(p.z - wall) == pytest.approx(0.46, abs=0.005) and abs(p.z - wall) > 0.4
                assert math.cos(p.yaw) == pytest.approx(-1.0 if front else 1.0)


class TestLights:
    def test_the_lamps_are_the_plans_workshop_lights(self, plan):
        lamps = workshop_lamps(plan)
        assert {lamp.name for lamp in lamps} == {l.name for l in plan.lanterns() if l.level == 1}
        for lamp in lamps:
            ref = next(l for l in plan.lanterns() if l.name == lamp.name)
            assert (lamp.x, lamp.y, lamp.z, lamp.color, lamp.intensity, lamp.range) == (ref.x, ref.y, ref.z, ref.colour, ref.intensity, ref.range)

    def test_each_hung_lantern_has_its_glowing_core_at_its_lamp(self, plan, placed):
        by_node = {p.node: p for p in placed}
        for lamp in workshop_lamps(plan):
            if not lamp.name.startswith('workshop-') or lamp.name.endswith('fire'):
                continue
            p = by_node['lantern-' + lamp.name]
            assert (p.x, p.z) == (lamp.x, lamp.z) and p.y + LANTERN_CORE == pytest.approx(lamp.y)

    def test_a_lantern_glows_the_colour_of_its_light(self, plan, placed):
        from opengl_towns.heroes.library_workshop import GLOW_COLOURS
        by_node = {p.node: p for p in placed}
        for lamp in workshop_lamps(plan):
            if lamp.name.startswith('workshop-') and not lamp.name.endswith('fire'):
                colour = by_node['lantern-' + lamp.name].name.removeprefix('ws_lantern_')
                assert GLOW_COLOURS[colour] == lamp.color, lamp.name

    def test_the_lights_are_few_and_their_ranges_limited_so_the_room_stays_pooled(self, plan):
        lamps = workshop_lamps(plan)
        assert len(lamps) <= 9 and all(lamp.range <= 6.0 for lamp in lamps)


class TestWhatTheRoomHides:
    def test_every_hint_is_shown_by_a_piece_that_is_placed(self, placed):
        names = {p.name for p in placed}
        assert len(WORKSHOP_HINTS) >= 8
        for hint in WORKSHOP_HINTS:
            assert hint.piece in names, hint.name

    def test_hints_are_named_apart(self):
        assert len({h.name for h in WORKSHOP_HINTS}) == len(WORKSHOP_HINTS)
