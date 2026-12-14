"""The nunnery's wall faces, holes, linings, doors and covered walk as arithmetic: an opening is the same hole from both sides, a door's leaf lies where it should and the walk's posts leave the garth walk's opening clear."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral import nunnery_cloister, nunnery_door
from openglcontext_towns.heroes.cathedral.nunnery_inside import cut_rect
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, UPPER, NunneryPlan
from openglcontext_towns.heroes.cathedral.nunnery_walls import lining, outer_face, partition_faces, plane


class Recorder:
    """A frame that keeps the quads drawn into it."""

    def __init__(self):
        self.quads = []

    def quad(self, material, p0, p1, p2, p3, **keywords):
        self.quads.append((material, [np.asarray(p, dtype='f8') for p in (p0, p1, p2, p3)]))


def area(points):
    p0, p1, p2, p3 = points
    return float(np.linalg.norm(np.cross(p1 - p0, p3 - p0)))


def normal(points):
    n = np.cross(points[1] - points[0], points[3] - points[0])
    return n / np.linalg.norm(n)


@pytest.fixture(scope='module')
def plan():
    return NunneryPlan()


class TestAnOpeningIsTheSameHoleFromBothSides:
    @pytest.mark.parametrize('wall', ['north', 'south', 'west', 'east'])
    def test_its_ends_and_heights_are_the_same_in_the_range_frame(self, plan, wall):
        outside, inside = outer_face(plan, wall, inside=False), outer_face(plan, wall, inside=True)
        axis = outside.axis
        for o in plan.openings_in(wall):
            a, b = outside.opening(o), inside.opening(o)
            ends_out = sorted(outside.wall.at(s, 0.0)[axis] for s in (a.s0, a.s1))
            ends_in = sorted(inside.wall.at(s, 0.0)[axis] for s in (b.s0, b.s1))
            assert ends_out == pytest.approx(ends_in, abs=1e-5), o.name
            assert ends_out == pytest.approx([o.lo, o.hi], abs=1e-5), o.name
            assert (a.t0, a.t1) == (b.t0, b.t1) == (o.sill, o.head)

    @pytest.mark.parametrize('wall', ['north', 'south', 'west', 'east'])
    def test_the_two_faces_look_opposite_ways_and_stand_a_wall_apart(self, plan, wall):
        outside, inside = outer_face(plan, wall, inside=False), outer_face(plan, wall, inside=True)
        assert np.allclose(outside.wall.normal, -inside.wall.normal)
        gap = abs(float(np.dot(outside.wall.origin - inside.wall.origin, outside.wall.normal)))
        assert gap == pytest.approx(plan.wall)

    def test_a_partitions_two_faces_look_opposite_ways_and_stand_its_thickness_apart(self, plan):
        for wall in (w for w in plan.walls(GROUND) if w.level == GROUND):
            a, b = partition_faces(wall)
            assert np.allclose(a.wall.normal, -b.wall.normal)
            assert abs(float(np.dot(a.wall.origin - b.wall.origin, a.wall.normal))) == pytest.approx(wall.thickness)
            assert a.length == pytest.approx(wall.length)

    def test_a_partition_opening_is_the_same_hole_on_both_faces(self, plan):
        for wall in (w for w in plan.walls(UPPER) if w.level == UPPER):
            a, b = partition_faces(wall)
            for o in plan.openings_in(wall.name):
                ends_a = sorted(a.wall.at(s, 0.0)[a.axis] for s in (a.opening(o).s0, a.opening(o).s1))
                ends_b = sorted(b.wall.at(s, 0.0)[b.axis] for s in (b.opening(o).s0, b.opening(o).s1))
                assert ends_a == pytest.approx(ends_b, abs=1e-5), o.name
                assert ends_a == pytest.approx([o.lo, o.hi], abs=1e-5), o.name


class TestTheHolesAndLinings:
    def test_a_plane_covers_the_wall_less_its_holes(self, plan):
        face = outer_face(plan, 'west', inside=False)
        openings = face.openings(plan.openings_in('west'))
        frame = Recorder()
        plane(frame, 'm', face, 0.0, plan.plate, openings)
        holes = sum((o.s1 - o.s0) * (o.t1 - o.t0) for o in openings)
        assert sum(area(q) for _, q in frame.quads) == pytest.approx(face.length * plan.plate - holes)

    def test_a_plane_faces_out_from_its_wall(self, plan):
        face = outer_face(plan, 'north', inside=False)
        frame = Recorder()
        plane(frame, 'm', face, 0.0, 3.0, face.openings(plan.openings_in('north', GROUND)))
        assert all(np.allclose(normal(q), face.wall.normal) for _, q in frame.quads)

    def test_a_band_of_a_plane_is_cut_from_its_own_heights_only(self, plan):
        face = outer_face(plan, 'north', inside=False)
        frame = Recorder()
        plane(frame, 'm', face, 0.0, plan.plinth, face.openings(plan.openings_in('north')))
        assert sum(area(q) for _, q in frame.quads) == pytest.approx(face.length * plan.plinth - plan.opening('north-door').width * plan.plinth)

    def test_a_lining_runs_the_thickness_of_the_wall_and_faces_into_the_opening(self, plan):
        face = outer_face(plan, 'west', inside=False)
        o = face.opening(plan.opening('west-window-library-1'))
        frame = Recorder()
        lining(frame, 'm', face, o, plan.wall)
        assert len(frame.quads) == 4
        centre = face.wall.at((o.s0 + o.s1) / 2.0, (o.t0 + o.t1) / 2.0, -plan.wall / 2.0)
        for _, q in frame.quads:
            middle = sum(q) / 4.0
            assert float(np.dot(normal(q), centre - middle)) > 0.0
            assert max(abs(float(np.dot(p - face.wall.origin, face.wall.normal))) for p in q) == pytest.approx(plan.wall)

    def test_a_doorway_lining_has_no_sill(self, plan):
        face = outer_face(plan, 'north', inside=False)
        frame = Recorder()
        lining(frame, 'm', face, face.opening(plan.opening('north-door')), plan.wall, sill=False)
        assert len(frame.quads) == 3


class TestCutRect:
    def test_the_rest_of_a_rectangle_after_a_hole_is_its_area_less_the_hole(self):
        pieces = cut_rect(0.0, 4.0, 0.0, 3.0, [(1.0, 2.0, 1.0, 2.0)])
        assert sum((b - a) * (d - c) for a, b, c, d in pieces) == pytest.approx(11.0)

    def test_a_hole_at_a_corner_or_an_edge_leaves_whole_rectangles(self):
        pieces = cut_rect(0.0, 4.0, 0.0, 3.0, [(3.0, 4.0, 0.0, 1.0)])
        assert sum((b - a) * (d - c) for a, b, c, d in pieces) == pytest.approx(11.0)

    def test_a_hole_outside_changes_nothing(self):
        assert cut_rect(0.0, 4.0, 0.0, 3.0, [(5.0, 6.0, 0.0, 1.0)]) == [(0.0, 4.0, 0.0, 3.0)]


class TestTheDoorLeaves:
    def test_the_porters_leaves_hang_at_the_two_jambs_in_the_thickness_of_the_wall(self, plan):
        left, right = nunnery_door.porter_leaves(plan)
        door = plan.opening('north-door')
        assert left.hinge[0] == pytest.approx(door.lo) and right.hinge[0] == pytest.approx(door.hi)
        assert plan.z_out - plan.wall < left.hinge[2] < plan.z_out
        assert left.width + right.width == pytest.approx(door.width) and left.height < door.height

    def test_the_porters_leaves_swing_inward_to_lie_along_the_wall_beside_the_jambs(self, plan):
        left, right = nunnery_door.porter_leaves(plan)
        for leaf, sign in ((left, 1.0), (right, -1.0)):
            direction = (sign * math.cos(leaf.opened), -sign * math.sin(leaf.opened))
            assert direction[0] == pytest.approx(0.0, abs=1e-9) and direction[1] == pytest.approx(-1.0)

    def test_every_other_door_has_a_leaf_standing_open_against_the_outside_of_its_wall(self, plan):
        leaves = nunnery_door.standing_leaves(plan)
        doors = [o for o in plan.openings(GROUND) if o.kind == 'door' and o.wall in ('west', 'east')]
        assert sorted(leaf.name for leaf in leaves) == sorted(o.name for o in doors)
        for leaf in leaves:
            o = plan.opening(leaf.name)
            assert abs(abs(leaf.hinge[0]) - plan.x_out) < 0.06
            assert (leaf.hinge[0] < 0) == (o.wall == 'west')

    def test_a_standing_leaf_lies_clear_of_every_window_on_its_wall(self, plan):
        for leaf in nunnery_door.standing_leaves(plan):
            o = plan.opening(leaf.name)
            toward = 1.0 if o.wall == 'west' else -1.0
            z0, z1 = sorted((leaf.hinge[2], leaf.hinge[2] + toward * leaf.width))
            for other in plan.openings_in(o.wall, GROUND):
                if other.kind in ('window', 'slit') and other.sill < 2.0:
                    assert other.hi <= z0 + 0.01 or other.lo >= z1 - 0.01, (leaf.name, other.name)

    def test_a_standing_leaf_turns_its_planks_away_from_the_wall(self, plan):
        for leaf in nunnery_door.standing_leaves(plan):
            front = (math.sin(leaf.opened), math.cos(leaf.opened))
            assert (front[0] < 0) == (leaf.hinge[0] < 0) and abs(front[1]) < 1e-9

    def test_leaves_of_one_size_share_a_model(self, plan):
        keys = {nunnery_door.leaf_dimensions(leaf) for leaf in nunnery_door.standing_leaves(plan)}
        assert len(keys) == 1


class TestTheCoveredWalk:
    def gap(self, plan):
        z = plan.site.cross_walk.centre[1] - plan.site.range.centre[1]
        return (z - plan.site.cross_walk_width / 2.0, z + plan.site.cross_walk_width / 2.0)

    def test_the_posts_leave_the_opening_of_the_garth_walk_clear_and_stand_at_its_sides(self, plan):
        lo, hi = self.gap(plan)
        posts = nunnery_cloister.walk_posts(plan, (lo, hi))
        assert not [z for z in posts if lo < z < hi]
        assert hi + 0.1 < max(z for z in posts if z < hi + 1.0) and min(z for z in posts if z > lo - 1.0) < lo - 0.1

    def test_no_span_between_posts_is_longer_than_a_plate_can_carry(self, plan):
        posts = nunnery_cloister.walk_posts(plan, self.gap(plan))
        spans = [a - b for a, b in zip(posts, posts[1:])]
        assert max(spans) <= 7.5 and min(spans) >= 0.3

    def test_without_an_opening_the_posts_are_the_plans(self, plan):
        assert nunnery_cloister.walk_posts(plan) == plan.walk_posts

    def test_the_garth_walk_opening_lies_along_the_range(self, plan):
        lo, hi = self.gap(plan)
        assert -plan.z_out < lo < hi < plan.z_out
