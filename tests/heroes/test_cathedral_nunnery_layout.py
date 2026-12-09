"""The nunnery's furniture as arithmetic: everything stands in its room, rests on something, overlaps nothing and leaves every route open."""
import math

import pytest

from opengl_towns.heroes.cathedral.nunnery_layout import (
    HANGING_PIECES,
    MISSING,
    RECESS_PIECES,
    SURFACE_HEIGHT,
    WALL_PIECES,
    footprint,
    nunnery_layout,
    piece_size,
    solid_blocks,
)
from opengl_towns.heroes.cathedral.nunnery_plan import GROUND, HANGING_LAMPS, UPPER, NunneryPlan
from opengl_towns.heroes.cathedral.nunnery_walk import floor
from opengl_towns.heroes.cathedral.pieces import known_piece


@pytest.fixture(scope='module')
def plan():
    return NunneryPlan()


@pytest.fixture(scope='module')
def placements(plan):
    return nunnery_layout(plan)


def level_of(plan, p):
    return plan.rooms()[p.room].level


def floor_pieces(plan, placements):
    return [p for p in placements if p.name not in WALL_PIECES and p.name not in HANGING_PIECES and p.name not in MISSING and p.name not in RECESS_PIECES
            and abs(p.y - plan.floor_height(level_of(plan, p))) < 0.02]


#: The pieces that have a back and stand with it to a wall.
BACKED = frozenset({'nun_cot', 'nun_abbess_bed', 'nun_abbess_desk', 'chest', 'footlocker', 'nun_library_case', 'nun_linen_shelves', 'nun_larder_shelves', 'nun_altar', 'nun_lectern',
                    'nun_wash_trough', 'nun_bread_oven', 'dish_dresser', 'peg_board', 'washstand', 'nun_bucket_rack', 'bench'})


class TestWhatIsPlaced:
    def test_every_piece_has_a_model_but_the_statue_the_lead_provides(self, placements):
        unknown = {p.name for p in placements if not known_piece(p.name)}
        assert unknown == set(MISSING)

    def test_node_names_are_unique(self, placements):
        names = [p.node for p in placements]
        assert len(names) == len(set(names))

    def test_every_piece_names_its_room_and_its_prop_for_a_game(self, plan, placements):
        for p in placements:
            assert p.room in plan.rooms()
            extras = dict(p.extras)
            assert extras['room'] == p.room and extras['prop'] and p.node.startswith(extras['prop'] + '-')

    def test_each_cell_holds_a_cot_a_chest_a_stool_a_shelf_and_a_candle_and_nothing_else(self, plan, placements):
        for name in (n for n in plan.rooms() if n.startswith('cell-')):
            props = sorted(dict(p.extras)['prop'] for p in placements if p.room == name)
            assert props == ['candlestick', 'cell_shelf', 'chest', 'cot', 'peg_rail', 'prayer_stool'], name

    def test_there_are_eight_cots_in_the_cells_and_two_in_the_sick_room(self, placements):
        assert sum(1 for p in placements if p.name == 'nun_cot' and p.room.startswith('cell-')) == 8
        assert sum(1 for p in placements if p.name == 'nun_cot' and p.room == 'sick-room') == 2

    def test_the_abbess_has_more_than_a_cell_has_but_not_much(self, placements):
        cell = [p for p in placements if p.room == 'cell-w1' and p.solid]
        abbess = [p for p in placements if p.room == 'abbess']
        assert len(abbess) > len(cell) and {p.name for p in abbess} >= {'nun_abbess_bed', 'nun_abbess_desk', 'rug_woven', 'nun_cell_shelf', 'nun_candlestick'}

    def test_the_library_holds_more_books_than_the_study_hall(self, placements):
        library = sum(1 for p in placements if p.room == 'library' and p.name == 'nun_library_case')
        study = sum(1 for p in placements if p.room == 'study-hall' and p.name == 'nun_library_case')
        assert library >= 2 * study and library == 8

    def test_the_library_has_a_globe_a_map_table_a_ladder_and_reading_desks(self, placements):
        names = {p.name for p in placements if p.room == 'library'}
        assert {'nun_globe', 'map_table', 'nun_library_ladder', 'nun_reading_desk'} <= names

    def test_the_refectory_has_long_tables_benches_and_a_lectern(self, placements):
        names = [p.name for p in placements if p.room == 'refectory']
        assert names.count('nun_long_table') == 4 and names.count('nun_long_bench') == 8 and 'nun_lectern' in names

    def test_the_kitchen_has_a_hearth_a_bread_oven_a_work_table_and_a_water_barrel(self, placements):
        names = {p.name for p in placements if p.room == 'kitchen'}
        assert {'nun_hearth_fire', 'nun_bread_oven', 'prep_table', 'nun_water_barrel', 'nun_hanging_herbs'} <= names

    def test_the_oratory_has_a_plain_altar_a_kneeler_a_bench_a_candle_stand_and_a_figure_in_the_niche(self, placements):
        names = {p.name for p in placements if p.room == 'oratory'}
        assert {'nun_altar', 'nun_kneeler', 'bench', 'candle_stand', 'nun_niche', 'statue_goddess_small'} <= names

    def test_no_chair_or_seat_stands_in_the_main_nave_style_rooms_without_a_reason(self, placements):
        assert not [p for p in placements if p.room == 'cell-w1' and p.name in ('bench', 'settle')]

    def test_the_hearths_fires_stand_on_the_hearths_floor_in_their_recess(self, plan, placements):
        fires = [p for p in placements if p.name == 'nun_hearth_fire']
        assert sorted(p.room for p in fires) == ['kitchen', 'study-hall']
        for p, h in zip(sorted(fires, key=lambda p: -p.z), sorted(plan.hearths(), key=lambda h: -h.z), strict=True):
            assert p.y == pytest.approx(h.floor) and p.z == pytest.approx(h.z) and plan.x_in < p.x < plan.x_in + h.stack_out + plan.wall

    def test_every_hanging_lamp_hangs_where_the_plan_has_a_light(self, plan, placements):
        lamps = [p for p in placements if p.name == 'nun_hanging_lamp']
        lights = [lamp for lamp in plan.lanterns() if lamp.name in HANGING_LAMPS]
        assert len(lamps) == len(lights)
        for p, lamp in zip(lamps, lights, strict=True):
            assert (p.x, p.z) == (lamp.x, lamp.z) and p.y - 0.67 == pytest.approx(lamp.y)


class TestWhereItStands:
    def test_every_floor_piece_is_inside_its_room(self, plan, placements):
        for p in floor_pieces(plan, placements):
            room = plan.rooms()[p.room]
            x0, x1, z0, z1 = footprint(p)
            assert room.x0 - 0.01 <= x0 and x1 <= room.x1 + 0.01 and room.z0 - 0.01 <= z0 and z1 <= room.z1 + 0.01, (p.node, (x0, x1, z0, z1))

    def test_hanging_and_wall_pieces_are_inside_the_room_too(self, plan, placements):
        for p in placements:
            if p.name in RECESS_PIECES:
                continue
            room = plan.rooms()[p.room]
            assert room.x0 - 0.12 <= p.x <= room.x1 + 0.12 and room.z0 - 0.12 <= p.z <= room.z1 + 0.12, p.node

    def test_the_solid_floor_pieces_overlap_nothing(self, plan, placements):
        for level in (GROUND, UPPER):
            blocks = solid_blocks(placements, level, plan)
            for i, a in enumerate(blocks):
                for b in blocks[i + 1:]:
                    assert not a.overlaps(b, gap=-0.005), (a.name, b.name)

    def test_the_solid_pieces_leave_the_fixed_blocks_alone(self, plan, placements):
        for level in (GROUND, UPPER):
            for block in solid_blocks(placements, level, plan):
                for fixed in plan.blocks(level):
                    assert not block.overlaps(fixed, gap=0.0), (block.name, fixed.name)

    def test_nothing_floats_what_is_off_the_floor_rests_on_something_or_hangs_or_is_on_a_wall(self, plan, placements):
        tops = {p.node: p for p in placements}
        for p in placements:
            low = plan.floor_height(level_of(plan, p))
            if abs(p.y - low) < 0.02 or p.name in HANGING_PIECES or p.name in WALL_PIECES or p.name in MISSING or p.name in RECESS_PIECES:
                continue
            supports = [q for q in tops.values() if q.name in SURFACE_HEIGHT and q.node != p.node and abs(q.y + SURFACE_HEIGHT[q.name] - p.y) < 0.02
                        and footprint(q)[0] - 0.02 <= p.x <= footprint(q)[1] + 0.02 and footprint(q)[2] - 0.02 <= p.z <= footprint(q)[3] + 0.02]
            assert supports, (p.node, p.y)

    def test_a_hanging_piece_hangs_from_the_beams_and_clears_a_walker(self, plan, placements):
        for p in placements:
            if p.name not in HANGING_PIECES:
                continue
            level = level_of(plan, p)
            ceiling = plan.floor_height(level) + plan.clear(level)
            assert p.y <= ceiling and p.y - piece_size(p.name)[1] >= plan.floor_height(level) + plan.head + 0.2, p.node

    def test_a_wall_piece_has_its_back_against_a_wall_of_its_room(self, plan, placements):
        for p in placements:
            if p.name not in WALL_PIECES or p.name in MISSING:
                continue
            room = plan.rooms()[p.room]
            depth = piece_size(p.name)[2]
            x0, x1, z0, z1 = footprint(p)
            touching = min(abs(x0 - room.x0), abs(x1 - room.x1), abs(z0 - room.z0), abs(z1 - room.z1))
            assert touching < max(0.12, depth), p.node
            assert plan.floor_height(level_of(plan, p)) + 0.7 <= p.y <= plan.floor_height(level_of(plan, p)) + 2.5 or p.name == 'nun_niche', p.node

    def test_a_piece_against_a_wall_has_its_back_to_it(self, plan, placements):
        """A turn of 0 faces north (+z), pi/2 east, pi south and -pi/2 west: the back is the opposite side."""
        for p in floor_pieces(plan, placements):
            if p.name not in BACKED:
                continue
            room = plan.rooms()[p.room]
            x0, x1, z0, z1 = footprint(p)
            near = {'north': room.z1 - z1, 'south': z0 - room.z0, 'east': room.x1 - x1, 'west': x0 - room.x0}
            wall = min(near, key=near.get)
            if near[wall] < 0.06:
                faces = {'north': (0.0, 1.0), 'south': (0.0, -1.0), 'east': (1.0, 0.0), 'west': (-1.0, 0.0)}[wall]
                front = (math.sin(p.yaw), math.cos(p.yaw))
                assert front[0] * faces[0] + front[1] * faces[1] < 0.1, (p.node, wall)


class TestTheRoutes:
    def test_every_ground_room_can_still_be_walked_to_from_the_north_door(self, plan, placements):
        grid = floor(plan, GROUND, solid_blocks(placements, GROUND, plan))
        start = (0.0, plan.z_out + 0.3)
        for room in plan.level_rooms(GROUND):
            assert grid.can_reach(start, (-2.4, room.centre[1])), room.name

    def test_every_upper_room_can_still_be_walked_to_from_the_stair(self, plan, placements):
        grid = floor(plan, UPPER, solid_blocks(placements, UPPER, plan))
        stair = plan.stair
        start = ((stair.x0 + stair.x1) / 2.0, stair.top - 0.4)
        for room in plan.level_rooms(UPPER):
            assert grid.can_reach(start, room.centre), room.name

    def test_no_piece_stands_in_a_route(self, plan, placements):
        for level in (GROUND, UPPER):
            blocks = solid_blocks(placements, level, plan)
            for lane in plan.lanes(level):
                for block in blocks:
                    assert not lane.touches(block), (lane.name, block.name)
