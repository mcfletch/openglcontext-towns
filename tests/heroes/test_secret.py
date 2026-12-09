"""The two hidden ways out of the upper floor as arithmetic: where each door, stair and postern stands and what each stays clear of."""
from __future__ import annotations

import math

import numpy as np
import pytest

from opengl_towns.heroes.tavern.plan import (
    HEADROOM,
    ROOM_ROLES,
    SHAFT_RADIUS,
    STEP_COUNT,
    TavernPlan,
    separation,
    wrap,
)
from opengl_towns.heroes.tavern.upstairs import room_angles


@pytest.fixture(scope='module')
def plan():
    return TavernPlan()


@pytest.fixture(scope='module')
def routes(plan):
    return plan.secret_routes


def segment_distance(point, a, b):
    ab = b - a
    t = float(np.clip(np.dot(point - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def inside(point, polygon):
    """Whether ``point`` is inside the convex ``polygon`` (counter-clockwise or clockwise)."""
    signs = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        signs.append((b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]))
    return all(s >= 0 for s in signs) or all(s <= 0 for s in signs)


def distance_to(point, polygon):
    """How far ``point`` is from the convex ``polygon``; 0 inside it."""
    if inside(point, polygon):
        return 0.0
    return min(segment_distance(np.asarray(point), np.asarray(a), np.asarray(b)) for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True))


def at(radius, angle):
    return (radius * math.sin(angle), radius * math.cos(angle))


def sector(r0, r1, a0, a1):
    return [at(r0, a0), at(r1, a0), at(r1, a1), at(r0, a1)]


def voids(plan):
    """The openings in the thickness of the wall that a stair must keep out of, as (name, polygon, lowest, highest): the alcoves (the arrow slits of the lowest level are in their backs), the doors and the stair in the wall."""
    out = []
    for k, a in enumerate(plan.alcoves()):
        radial = np.array([math.sin(a.angle), math.cos(a.angle)])
        across = np.array([math.cos(a.angle), -math.sin(a.angle)])
        near, far = math.sqrt(plan.r_in ** 2 - (a.width / 2) ** 2), math.sqrt(plan.r_in ** 2 - (a.width / 2) ** 2) + a.depth
        out.append(('alcove %d' % k, [tuple(radial * near + across * s) for s in (-a.width / 2, a.width / 2)]
                    + [tuple(radial * far + across * s) for s in (a.width / 2, -a.width / 2)], 0.0, 2.25))
    for name, angle, width, height in (('door', 0.0, plan.door_width, plan.door_height), ('passage', plan.passage, 1.5, 2.3),
                                       ('yard door', plan.stable_door, 1.3, 2.25)):
        radial = np.array([math.sin(angle), math.cos(angle)])
        across = np.array([math.cos(angle), -math.sin(angle)])
        out.append((name, [tuple(radial * plan.r_in + across * s) for s in (-width / 2, width / 2)]
                    + [tuple(radial * plan.r_out + across * s) for s in (width / 2, -width / 2)], 0.0, height))
    first, last = plan.mural_stair
    out.append(('stair in the wall', sector(plan.r_in + 0.3, plan.r_in + 1.5, first - math.asin(0.575 / plan.r_in), last), plan.gallery, plan.upper_floor + 2.0))
    return out


class TestTheRoomsAndTheirRoles:
    def test_the_five_rooms_have_roles_the_family_first_and_the_stair_landing_last(self):
        assert ROOM_ROLES == ('family', 'guest', 'guest', 'guest', 'landing')

    def test_the_tower_has_one_hidden_route_from_the_family_room(self, routes):
        assert [(r.name, r.room) for r in routes] == [('family', 0)]


class TestTheDoorsInTheRooms:
    def test_each_door_is_in_the_stone_wall_of_its_own_room(self, plan, routes):
        ordered = sorted(room_angles(plan))
        for route in routes:
            start, end = ordered[route.room], ordered[(route.room + 1) % len(ordered)]
            assert start < route.door < end or (end < start and (route.door > start or route.door < end))
            arc = next(a for a in plan.survivors if a[0] <= route.door <= a[1])
            assert arc[1] - arc[0] > math.radians(20.0)

    def test_the_opening_clears_the_partitions_and_the_ends_of_the_stone_by_a_hand(self, plan, routes):
        post = math.radians(3.5)
        for route in routes:
            half = math.asin(route.door_width / 2 / plan.r_in)
            for a0, a1 in plan.survivors:
                if a0 <= route.door <= a1:
                    assert route.door - half - a0 > post and a1 - route.door - half > post
            for partition in room_angles(plan):
                assert separation(route.door, partition) > half + math.radians(1.5)

    def test_the_family_door_is_in_the_arc_that_leaves_the_stone_at_minus_112_to_minus_86(self, routes):
        family = routes[0]
        assert math.radians(-112) < family.door < math.radians(-86)

    def test_the_opening_is_wide_enough_for_a_walker_and_a_man_with_a_pack(self, routes):
        assert all(r.door_width >= 0.85 and r.door_height >= 2.0 for r in routes)


class TestThePosterns:
    def test_the_family_postern_is_at_the_rear_left_near_minus_110(self, routes):
        assert separation(routes[0].postern, math.radians(-110)) < math.radians(4.0)

    def test_a_postern_is_low_and_narrow_beside_the_front_door(self, plan, routes):
        assert all(r.postern_height < plan.door_height and r.postern_width < plan.door_width for r in routes)

    def test_the_postern_and_the_yard_door_leave_a_metre_of_wall_between_them(self, plan, routes):
        for route in routes:
            gap = separation(route.postern, plan.stable_door) * plan.r_out - 0.65 - route.postern_width / 2
            assert gap > 1.0 or separation(route.postern, plan.stable_door) > math.radians(60.0)


class TestTheStair:
    def test_it_descends_the_whole_height_in_thirty_two_steps_of_the_usual_rise(self, plan, routes):
        for route in routes:
            treads = route.treads()
            assert len(treads) == STEP_COUNT == 32
            assert treads[-1].top == pytest.approx(plan.upper_floor)
            assert route.rise == pytest.approx(plan.upper_floor / STEP_COUNT)
            assert abs(route.rise - 0.17) < 0.01

    def test_each_tread_is_one_rise_above_the_last(self, routes):
        for route in routes:
            tops = [t.top for t in route.treads()]
            assert np.allclose(np.diff(tops), route.rise)

    def test_the_head_room_is_two_metres_or_more_under_the_step_above(self, routes):
        assert all(route.headroom >= HEADROOM == 2.0 for route in routes)

    def test_the_head_room_is_what_the_next_turn_leaves(self, routes):
        for route in routes:
            whole_turns = math.floor(2.0 * math.pi / route.step_angle)
            assert route.headroom == pytest.approx(whole_turns * route.rise - route.rise)

    def test_the_clear_width_of_a_tread_is_enough_for_a_walker_0_6_wide(self, routes):
        assert all(route.tread_width >= 0.7 for route in routes)

    def test_the_going_at_the_walking_line_is_a_comfortable_tread(self, routes):
        for route in routes:
            assert 0.22 <= route.going <= 0.34

    def test_the_winding_treads_turn_through_the_same_angle_and_the_last_step_is_the_landing(self, routes):
        for route in routes:
            treads = route.treads()
            for tread in treads[:-1]:
                assert route.turn * (tread.end - tread.start) == pytest.approx(route.step_angle)
            landing = treads[-1]
            assert route.turn * (landing.end - landing.start) == pytest.approx(route.landing[1] - route.landing[0])
            assert route.turn * (treads[1].start - treads[0].start) == pytest.approx(route.step_angle)

    def test_the_stair_makes_two_turns_and_a_part_between_the_postern_and_the_landing(self, routes):
        for route in routes:
            first, last = route.treads()[0], route.treads()[-1]
            assert route.turn * (last.start - first.start) == pytest.approx(route.landing[0] - route.foot_half_angle + 4 * math.pi)
            assert wrap(last.start - route.turn * route.landing[0]) == pytest.approx(0.0, abs=1e-9)

    def test_the_first_tread_begins_where_the_postern_opening_ends(self, routes):
        for route in routes:
            assert route.treads()[0].start == pytest.approx(route.turn * route.foot_half_angle)
            assert route.foot_half_angle * SHAFT_RADIUS * 2 >= route.postern_width - 1e-6

    def test_the_corridor_enters_the_shaft_from_the_side_toward_the_door(self, routes):
        for route in routes:
            low, high = route.landing
            assert math.radians(40.0) < low < high < math.radians(140.0)
            assert (route.turn > 0) == (wrap(route.door - route.shaft) > 0)

    def test_the_walking_line_runs_from_the_door_to_the_postern_and_never_climbs(self, plan, routes):
        for route in routes:
            line = route.walking_line()
            assert np.allclose(line[0][[0, 2]], [plan.r_in * math.sin(route.door), plan.r_in * math.cos(route.door)], atol=0.05)
            assert line[0][1] == pytest.approx(plan.upper_floor)
            assert line[-1][1] == pytest.approx(0.0)
            assert np.all(np.diff([p[1] for p in line]) <= 1e-9)
            end = line[-1]
            assert separation(math.atan2(end[0], end[2]), route.postern) < math.radians(1.0)
            assert math.hypot(end[0], end[2]) > plan.outer_radius(0.0) - 0.1

    def test_the_walking_line_stays_in_the_thickness_of_the_wall(self, plan, routes):
        for route in routes:
            for x, y, z in route.walking_line()[1:-1]:
                radius = math.hypot(x, z)
                assert plan.r_in + 0.2 < radius < plan.outer_radius(y) - 0.2, (route.name, x, y, z, radius)

    def test_the_whole_shaft_with_its_wall_stays_inside_the_wall_at_every_height(self, plan, routes):
        for route in routes:
            reach = route.axis_radius + SHAFT_RADIUS + 0.15
            assert route.axis_radius - SHAFT_RADIUS - 0.15 > plan.r_in
            assert reach < plan.outer_radius(plan.upper_floor + 2.2)

    @pytest.mark.parametrize('index', [0])
    def test_the_shaft_the_landing_and_the_doorway_keep_clear_of_every_opening_in_the_wall(self, plan, routes, index):
        route = routes[index]
        circle = [(route.axis[0] + (SHAFT_RADIUS + 0.2) * math.cos(t), route.axis[1] + (SHAFT_RADIUS + 0.2) * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
        for name, polygon, low, high in voids(plan):
            if high < 0.0 or low > plan.upper_floor + 2.4:
                continue
            assert min(distance_to(p, polygon) for p in circle) > 0.0 and not any(inside(p, polygon) for p in circle), (route.name, name)
            assert distance_to(route.axis, polygon) > SHAFT_RADIUS + 0.2, (route.name, name)

    @pytest.mark.parametrize('index', [0])
    def test_the_landing_and_the_corridor_keep_clear_of_the_openings_that_reach_their_height(self, plan, routes, index):
        route = routes[index]
        low, high = plan.upper_floor, plan.upper_floor + 2.3
        for name, polygon, lo, hi in voids(plan):
            if hi < low or lo > high:
                continue
            for point in route.lead_points(0.05):
                assert not inside(point, polygon), (route.name, name)
                assert distance_to(point, polygon) > 0.15, (route.name, name)



class TestTheUpperSlits:
    def test_each_arc_of_old_stone_that_can_hold_one_has_one_or_two(self, plan):
        slits = plan.upper_slits()
        assert 5 <= len(slits) <= 8
        for a0, a1 in plan.survivors:
            held = [a for a in slits if a0 < a < a1]
            assert len(held) <= (2 if a1 - a0 > math.radians(45.0) else 1)

    def test_every_slit_is_in_the_old_stone(self, plan):
        assert all(any(a0 < a < a1 for a0, a1 in plan.survivors) for a in plan.upper_slits())

    def test_every_slit_is_clear_of_the_partitions_the_doors_and_the_stair_in_the_wall(self, plan):
        keep = [*room_angles(plan), plan.mural_stair[1], *[r.door for r in plan.secret_routes]]
        assert all(separation(a, k) > math.radians(8.0) for a in plan.upper_slits() for k in keep)

    def test_every_slit_is_clear_of_the_ends_of_its_arc(self, plan):
        for a in plan.upper_slits():
            a0, a1 = next(arc for arc in plan.survivors if arc[0] < a < arc[1])
            assert min(a - a0, a1 - a) >= math.radians(6.0)

    def test_the_wall_stands_above_every_slit(self, plan):
        from opengl_towns.heroes.tavern.plan import UPPER_SLIT
        from opengl_towns.heroes.tavern.tower import broken_top
        for a in plan.upper_slits():
            assert min(broken_top(plan, a + d) for d in (-0.035, 0.0, 0.035)) >= UPPER_SLIT[1] + 0.3

    def test_slits_stand_apart(self, plan):
        angles = plan.upper_slits()
        assert min(separation(a, b) for i, a in enumerate(angles) for b in angles[i + 1:]) > math.radians(14.0)

    def test_the_slit_is_narrow_outside_and_splayed_inside_at_a_height_above_the_furniture(self):
        from opengl_towns.heroes.tavern.plan import (
            UPPER_SLIT,
            UPPER_SLIT_WIDTH,
            UPPER_SPLAY,
            UPPER_SPLAY_WIDTH,
        )
        assert UPPER_SLIT_WIDTH < UPPER_SPLAY_WIDTH and UPPER_SPLAY[0] < UPPER_SLIT[0] and UPPER_SPLAY[1] > UPPER_SLIT[1]
        assert UPPER_SLIT[0] - 5.35 >= 1.6
