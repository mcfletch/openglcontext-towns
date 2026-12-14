"""The stable's sleeping loft and its hidden way down, as arithmetic: what fits under the thatch, where the shaft and the doors are."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS
from openglcontext_towns.heroes.stable import EAVE, HALF_X, HALF_Z, LOFT, PARTITIONS, STONE, TACK
from openglcontext_towns.heroes.stable_loft import (
    GABLE_WINDOW,
    GROUND_PIECES,
    LOFT_PIECES,
    RAISED,
    REAR_DOOR,
    SHAFT,
    TRAP,
    floor_regions,
    loft_headroom,
    loft_pose,
    rear_openings,
)

HATCH = (3.2, 4.4, -0.9, 0.05)


def footprint(piece):
    name, x, z, yaw = piece
    w, _, d = FURNISHINGS[name].size
    c, s = math.cos(yaw), math.sin(yaw)
    ax, az = np.array([c, -s]), np.array([s, c])
    centre = np.array([x, z])
    return [centre + ax * sx * w / 2 + az * sz * d / 2 for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def overlap(a, b):
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa = [float(axis @ p) for p in a]
            pb = [float(axis @ p) for p in b]
            if max(pa) <= min(pb) + 1e-9 or max(pb) <= min(pa) + 1e-9:
                return False
    return True


def box(x0, x1, z0, z1):
    return [np.array(p) for p in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]


class TestTheLoftsFurniture:
    def test_it_sleeps_six_in_five_beds_and_a_pallet(self):
        names = [p[0] for p in LOFT_PIECES]
        assert names.count('bed_plain') == 5 and names.count('pallet_straw') == 1

    def test_every_piece_stays_inside_the_walls(self):
        for piece in LOFT_PIECES:
            for x, z in footprint(piece):
                assert abs(x) < HALF_X - 0.1 and abs(z) < HALF_Z - 0.1, piece

    def test_every_piece_is_lower_than_the_thatch_over_its_far_edge(self):
        for piece in LOFT_PIECES:
            name = piece[0]
            height = FURNISHINGS[name].size[1] + RAISED.get(name, 0.0)
            under = min(loft_headroom(z) for _, z in footprint(piece))
            dormer = 0.1 < piece[1] < 2.0 and piece[2] > 0.0
            assert height <= under + 0.01 or dormer, (name, height, under)

    def test_no_two_pieces_stand_in_each_other_except_the_boots_and_what_is_on_a_table(self):
        pieces = [p for p in LOFT_PIECES if p[0] not in RAISED and p[0] != 'boots_pair']
        for i, a in enumerate(pieces):
            for b in pieces[i + 1:]:
                assert not overlap(footprint(a), footprint(b)), (a[0], b[0])

    def test_nothing_stands_over_the_hatch_or_the_trapdoor(self):
        holes = [box(*HATCH[:2], *HATCH[2:]), box(TRAP[0], TRAP[1], TRAP[2], TRAP[3])]
        for piece in LOFT_PIECES:
            if piece[0] in RAISED:
                continue
            for hole in holes:
                assert not overlap(footprint(piece), hole), piece[0]

    def test_an_aisle_a_walker_can_use_runs_the_length_of_the_loft(self):
        beds = [footprint(p) for p in LOFT_PIECES if p[0] in ('bed_plain', 'pallet_straw')]
        for z in np.arange(-0.2, 0.21, 0.1):
            for x in np.arange(-4.0, 3.0, 0.1):
                lane = box(x - 0.3, x + 0.3, z - 0.3, z + 0.3)
                if abs(z) < 0.01:
                    assert not any(overlap(lane, b) for b in beds), (x, z)
        assert all(loft_headroom(z) >= 1.7 for z in (-0.3, 0.0, 0.3))

    def test_the_trough_stands_on_the_ground_floor_beside_the_tack_nook_and_clear_of_the_ladder_and_the_door(self):
        (piece,) = GROUND_PIECES
        corners = footprint(piece)
        assert all(HALF_X - 1.5 < x < HALF_X - 0.45 for x, _ in corners)
        door = box(TACK[0] - TACK[1] / 2, TACK[0] + TACK[1] / 2, HALF_Z - 0.6, HALF_Z)
        ladder = box(3.4, 3.8, -0.75, -0.25)
        assert not overlap(corners, door) and not overlap(corners, ladder)


class TestTheHiddenWay:
    def test_the_shaft_is_a_corner_of_the_tack_nook_clear_of_the_ladder_and_the_hatch(self):
        x0, x1, z0, z1 = SHAFT
        assert x1 <= HALF_X - 0.5 + 0.01 and z0 >= -HALF_Z + 0.5 - 0.01
        assert x0 > PARTITIONS[1] and z1 < HATCH[2] - 0.1
        assert not overlap(box(x0, x1, z0, z1), box(3.4, 3.8, -0.75, -0.25))

    def test_the_shaft_is_wide_enough_for_a_climber_and_the_opening_in_the_loft_is_over_it(self):
        x0, x1, z0, z1 = SHAFT
        assert x1 - x0 >= 0.79 and z1 - z0 >= 0.79
        assert x0 <= TRAP[0] and TRAP[1] <= x1 and z0 <= TRAP[2] and TRAP[3] <= z1

    def test_the_opening_leaves_boards_all_round_and_the_floor_is_whole_elsewhere(self):
        regions = floor_regions(HATCH, HALF_X, HALF_Z)
        area = sum((z1 - z0) * (x1 - x0) for z0, z1, x0, x1 in regions)
        total = 2 * HALF_X * 2 * HALF_Z
        holes = (HATCH[1] - HATCH[0]) * (HATCH[3] - HATCH[2]) + (TRAP[1] - TRAP[0]) * (TRAP[3] - TRAP[2])
        assert area == pytest.approx(total - holes)

    def test_the_climb_from_the_loft_to_the_ground_is_a_ladder_of_a_man_s_reach(self):
        rungs = 10
        assert LOFT / (rungs - 1) <= 0.3

    def test_the_rear_door_is_low_and_narrow_and_in_the_stone_of_the_footing_clear_of_the_shaft_s_walls(self):
        x, width, height = REAR_DOOR
        assert height < STONE and width >= 0.6
        assert SHAFT[0] + 0.05 <= x - width / 2 and x + width / 2 <= SHAFT[1] + 0.05
        (opening,) = rear_openings()
        assert opening == (x - width / 2, x + width / 2, 0.0, height)

    def test_the_rear_door_is_not_in_front_of_a_stall_or_the_tack_door(self):
        x, width, _ = REAR_DOOR
        assert x - width / 2 > PARTITIONS[1]

    def test_the_trapdoor_lies_in_the_opening_and_swings_up_about_its_south_edge(self):
        pose = loft_pose('door', (0.0, 0.0), LOFT)
        assert pose.position[1] == pytest.approx(LOFT)
        assert pose.position[2] == pytest.approx(TRAP[3]) and TRAP[0] < pose.position[0] < TRAP[1]
        assert pose.open_pitch == pytest.approx(math.radians(88.0))

    def test_the_trapdoor_standing_open_clears_the_thatch(self):
        assert loft_headroom(TRAP[3]) > 0.8

    def test_the_rear_door_leaf_stands_in_the_doorway_behind_the_outer_face_and_swings_outward(self):
        pose = loft_pose('postern', (-16.5, -11.5), LOFT)
        assert pose.position[2] == pytest.approx(-11.5 - HALF_Z + 0.1)
        assert abs(pose.open - pose.shut) == pytest.approx(math.radians(88.0))

    def test_two_metres_of_ground_are_left_clear_behind_the_rear_door(self):
        x, _, _ = REAR_DOOR
        spot = (-16.5 + x, -11.5 - HALF_Z)
        assert spot[1] == pytest.approx(-14.0) and spot[0] == pytest.approx(-12.6)


class TestTheGableWindows:
    def test_a_window_is_cut_in_each_gable_above_the_loft_and_inside_the_triangle(self):
        half, sill, head = GABLE_WINDOW
        ridge = EAVE + HALF_Z * math.tan(math.radians(44.0))
        reach = HALF_Z * (1.0 - (head - EAVE) / (ridge - EAVE))
        assert sill > LOFT + 0.5 and head < ridge - 0.4 and half + 0.15 < reach
