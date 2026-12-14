"""The upper rooms as arithmetic: every piece stands inside its room, none overlaps another, and a walker 0.6 m wide can reach the doors, the beds and the hidden ways."""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS
from openglcontext_towns.heroes.tavern.layout import layout
from openglcontext_towns.heroes.tavern.plan import ROOM_ROLES, TavernPlan, separation
from openglcontext_towns.heroes.tavern.rooms import partition_offset, room_span
from openglcontext_towns.heroes.tavern.secret import LEAF_WIDTH, leaf_pose

WALKER = 0.3
CELL = 0.1


@pytest.fixture(scope='module')
def plan():
    return TavernPlan()


@pytest.fixture(scope='module')
def placed(plan):
    return [p for p in layout(plan) if p.room == 'upstairs']


FLOOR = TavernPlan().upper_floor
SLIT_SILL = TavernPlan().upper_slit[0]


def footprint(item):
    """The four corners of ``item``'s footprint as ``(x, z)``."""
    w, _, d = FURNISHINGS[item.name].size
    c, s = math.cos(item.yaw), math.sin(item.yaw)
    ax, az = np.array([c, -s]), np.array([s, c])
    centre = np.array([item.x, item.z])
    return [centre + ax * sx * w / 2 + az * sz * d / 2 for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def on_floor(item):
    """Whether the piece stands on the floor and not on a surface, and is more than a rug."""
    size = FURNISHINGS[item.name].size
    return item.y - FLOOR < 0.3 and size[1] > 0.1


def room_of(plan, item):
    angle = math.atan2(item.x, item.z) % (2 * math.pi)
    for k in range(len(ROOM_ROLES)):
        start, end = (v % (2 * math.pi) for v in room_span(plan, k))
        if (start <= angle < end) if start < end else (angle >= start or angle < end):
            return k
    raise AssertionError(item)


def overlap(a, b):
    """Whether two convex quadrilaterals overlap (the separating axes of their edges)."""
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa = [float(axis @ p) for p in a]
            pb = [float(axis @ p) for p in b]
            if max(pa) <= min(pb) + 1e-9 or max(pb) <= min(pa) + 1e-9:
                return False
    return True


def inflated(item, by):
    w, _, d = FURNISHINGS[item.name].size
    c, s = math.cos(item.yaw), math.sin(item.yaw)
    ax, az = np.array([c, -s]), np.array([s, c])
    centre = np.array([item.x, item.z])
    return [centre + ax * sx * (w / 2 + by) + az * sz * (d / 2 + by) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def inside_polygon(points, polygon):
    """Whether each ``(x, z)`` row of ``points`` is inside the convex ``polygon``."""
    signs = []
    for i in range(4):
        a, b = polygon[i], polygon[(i + 1) % 4]
        signs.append((b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (points[:, 0] - a[0]))
    signs = np.array(signs)
    return np.all(signs >= 0, axis=0) | np.all(signs <= 0, axis=0)


class TestEachPieceStandsInItsRoom:
    def test_every_piece_is_inside_the_outer_wall_and_clear_of_the_stack(self, plan, placed):
        for item in placed:
            for x, z in footprint(item):
                radius = math.hypot(x, z)
                assert 1.5 < radius < plan.r_in + 0.02, (item.name, radius)

    def test_no_piece_passes_through_a_partition(self, plan, placed):
        for item in placed:
            k = room_of(plan, item)
            start, end = room_span(plan, k)
            for x, z in footprint(item):
                angle = math.atan2(x, z) % (2 * math.pi)
                rel0 = (angle - start) % (2 * math.pi)
                rel1 = (end - angle) % (2 * math.pi)
                radius = math.hypot(x, z)
                assert radius * math.sin(rel0) > partition_offset - 0.03 and radius * math.sin(rel1) > partition_offset - 0.03, (item.name, k)

    def test_nothing_stands_on_another_piece_on_the_floor(self, plan, placed):
        floor = [p for p in placed if on_floor(p)]
        for i, a in enumerate(floor):
            for b in floor[i + 1:]:
                assert not overlap(footprint(a), footprint(b)), (a.name, b.name)

    def test_what_stands_on_a_surface_stands_over_a_piece_that_has_one(self, plan, placed):
        for item in placed:
            if item.y - FLOOR > 0.3:
                assert any(overlap(footprint(item), footprint(other)) for other in placed if other is not item and on_floor(other)), item

    def test_the_family_has_a_cluttered_room(self, plan, placed):
        family = [p for p in placed if room_of(plan, p) == 0]
        assert len(family) >= 16
        assert {'bed_double', 'trundle_bed', 'toys_heap', 'stove_small', 'bookcase_curios', 'map_table', 'rogue_corner', 'herb_stand', 'laundry_line',
                'cat_basket'} <= {p.name for p in family}

    def test_the_rugs_lie_over_one_another(self, plan, placed):
        rugs = sorted((p for p in placed if p.name.startswith('rug_')), key=lambda p: p.y)
        stacked = [(a.name, b.name) for a in rugs for b in rugs if a is not b and a.y < b.y and overlap(footprint(a), footprint(b))]
        assert stacked

    def test_the_guest_rooms_and_the_staff_room_keep_their_furniture(self, plan, placed):
        counts = [sum(room_of(plan, p) == k for p in placed) for k in range(5)]
        assert all(c >= 5 for c in counts[1:]) and counts[0] > counts[1]
        assert sum(p.name == 'bed_fine' for p in placed) == 3
        assert sum(p.name == 'bed_plain' for p in placed if room_of(plan, p) == 4) == 2


class TestNothingTallHidesASlit:
    def test_no_piece_over_a_metre_and_a_half_stands_in_front_of_an_upper_slit(self, plan, placed):
        splay = math.radians(3.6)
        for item in placed:
            if FURNISHINGS[item.name].size[1] + (item.y - FLOOR) < SLIT_SILL - FLOOR:
                continue
            for x, z in footprint(item):
                if math.hypot(x, z) < plan.r_in - 1.2:
                    continue
                angle = math.atan2(x, z)
                assert all(separation(angle, slit) > splay for slit in plan.upper_slits()), (item.name, math.degrees(angle))


def walkable(plan, placed, k):
    """A grid over the room: True where a walker's centre may stand."""
    size = int(22.0 / CELL)
    xs = (np.arange(size) - size / 2 + 0.5) * CELL
    grid_x, grid_z = np.meshgrid(xs, xs, indexing='ij')
    points = np.stack([grid_x.ravel(), grid_z.ravel()], axis=1)
    start, end = room_span(plan, k)
    angle = np.arctan2(points[:, 0], points[:, 1]) % (2 * math.pi)
    radius = np.hypot(points[:, 0], points[:, 1])
    rel0 = (angle - start) % (2 * math.pi)
    rel1 = (end - angle) % (2 * math.pi)
    free = (rel0 < math.pi) & (rel1 < math.pi) & (radius * np.sin(rel0) > partition_offset + WALKER) & (radius * np.sin(rel1) > partition_offset + WALKER)
    free &= (radius > 1.5 + WALKER) & (radius < plan.r_in - WALKER)
    for item in placed:
        if room_of(plan, item) == k and on_floor(item):
            free &= ~inside_polygon(points, inflated(item, WALKER))
    return free.reshape(size, size), xs


def reach(free, xs, source):
    size = len(xs)
    i = int(round(source[0] / CELL + size / 2 - 0.5))
    j = int(round(source[1] / CELL + size / 2 - 0.5))
    seen = np.zeros_like(free)
    if not free[i, j]:
        return seen
    seen[i, j] = True
    queue = deque([(i, j)])
    while queue:
        a, b = queue.popleft()
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            na, nb = a + da, b + db
            if 0 <= na < size and 0 <= nb < size and free[na, nb] and not seen[na, nb]:
                seen[na, nb] = True
                queue.append((na, nb))
    return seen


def near(seen, xs, item, by):
    """Whether a reachable cell lies within ``by`` metres of ``item``'s footprint."""
    grid_x, grid_z = np.meshgrid(xs, xs, indexing='ij')
    points = np.stack([grid_x[seen], grid_z[seen]], axis=1)
    if not len(points):
        return False
    return bool(inside_polygon(points, inflated(item, by)).any())


def door_point(plan, which, k):
    """A point where the walker stands just inside the room's ``which`` (0 first, 1 second) partition door."""
    start, end = room_span(plan, k)
    p = (start, end)[which]
    direction = 1.0 if which == 0 else -1.0
    across = np.array([math.cos(p) * direction, -math.sin(p) * direction])
    radial = np.array([math.sin(p), math.cos(p)])
    centre = 2.7 * radial + (partition_offset + WALKER + 0.15) * across
    return float(centre[0]), float(centre[1])


class TestAWalkerGetsAbout:
    @pytest.mark.parametrize('k', range(5))
    def test_the_two_doors_of_each_room_are_joined_by_a_path(self, plan, placed, k):
        free, xs = walkable(plan, placed, k)
        seen = reach(free, xs, door_point(plan, 0, k))
        a, b = door_point(plan, 1, k)
        assert seen[int(round(a / CELL + len(xs) / 2 - 0.5)), int(round(b / CELL + len(xs) / 2 - 0.5))], k

    @pytest.mark.parametrize('k', range(5))
    def test_every_bed_chest_and_table_can_be_reached(self, plan, placed, k):
        free, xs = walkable(plan, placed, k)
        seen = reach(free, xs, door_point(plan, 0, k))
        for item in placed:
            if room_of(plan, item) == k and on_floor(item) and item.name in ('bed_fine', 'bed_plain', 'bed_double', 'trundle_bed', 'chest', 'footlocker', 'map_table',
                                                                         'dressing_table', 'dish_dresser', 'rogue_corner', 'bookcase_curios', 'washstand', 'stove_small',
                                                                         'weapon_stand', 'herb_stand', 'armchair'):
                assert near(seen, xs, item, 0.75), (item.name, k)

    def test_the_family_s_hidden_door_can_be_walked_up_to_and_swung_open(self, plan, placed):
        route = plan.secret_routes[0]
        free, xs = walkable(plan, placed, route.room)
        seen = reach(free, xs, door_point(plan, 0, route.room))
        pose = leaf_pose(plan, route, 'door')
        hinge = np.array([pose.position[0], pose.position[2]])
        front = np.array([math.sin(route.door), math.cos(route.door)]) * (plan.r_in - WALKER - 0.2)
        assert seen[int(round(front[0] / CELL + len(xs) / 2 - 0.5)), int(round(front[1] / CELL + len(xs) / 2 - 0.5))]
        slide = np.array([-math.cos(route.door), math.sin(route.door)])
        inward = np.array([-math.sin(route.door), -math.cos(route.door)])
        for item in placed:
            if on_floor(item) and room_of(plan, item) == route.room:
                for corner in footprint(item):
                    along, into = float((corner - hinge) @ slide), float((corner - hinge) @ inward)
                    assert not (along > -0.35 and into > -0.05 and float(np.linalg.norm(corner - hinge)) < LEAF_WIDTH + 0.05), item.name

    def test_the_door_of_the_stair_in_the_wall_has_a_metre_and_a_half_clear_before_it(self, plan, placed):
        door = plan.mural_stair[1]
        for item in placed:
            if on_floor(item):
                for corner in footprint(item):
                    radius = math.hypot(*corner)
                    assert not (radius > plan.r_in - 2.0 and separation(math.atan2(corner[0], corner[1]), door) < math.radians(7.0)), item.name
