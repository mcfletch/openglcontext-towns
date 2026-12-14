"""Walls with arched and round openings cut from them, as geometry."""
import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral.plan import CathedralPlan, Opening
from openglcontext_towns.heroes.cathedral.walls import (
    mirrored,
    outline_area,
    region_quads,
    ring_quads,
    wall_quads,
)


def quad_area(quad):
    return abs(outline_area(list(quad)))


def inside(point, polygon):
    """Whether ``point`` is inside a convex-across-rows polygon, by crossing count."""
    s, t = point
    hits = 0
    for (s0, t0), (s1, t1) in zip(polygon, [*polygon[1:], polygon[0]]):
        if (t0 > t) != (t1 > t):
            if s < s0 + (t - t0) * (s1 - s0) / (t1 - t0):
                hits += 1
    return hits % 2 == 1


@pytest.fixture(scope='module')
def plan():
    return CathedralPlan()


class TestTheQuadsCoverTheWallLessTheHoles:
    def test_a_solid_wall_is_one_quad(self):
        quads = wall_quads((0.0, 5.0), (0.0, 3.0))
        assert len(quads) == 1 and quad_area(quads[0]) == pytest.approx(15.0)

    def test_a_rectangular_hole_leaves_the_area_around_it(self):
        hole = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]
        quads = wall_quads((0.0, 5.0), (0.0, 3.0), [hole])
        assert sum(quad_area(q) for q in quads) == pytest.approx(15.0 - 1.0)

    def test_an_arched_window_leaves_the_area_around_its_outline(self, plan):
        window = plan.clerestory_window()
        outline = window.outline(14)
        quads = wall_quads((-2.7, 2.7), (0.0, 24.0), [outline])
        assert sum(quad_area(q) for q in quads) == pytest.approx(5.4 * 24.0 - outline_area(outline), rel=1e-9)

    def test_a_round_window_and_two_arches_together(self, plan):
        holes = [plan.rose.outline(), Opening('a', -3.0, 1.4, 1.9, 3.6, 2.0).outline(), Opening('b', 3.0, 2.0, 7.6, 10.2, 2.1).outline()]
        quads = wall_quads((-5.0, 5.0), (0.0, 24.0), holes)
        assert sum(quad_area(q) for q in quads) == pytest.approx(10.0 * 24.0 - sum(outline_area(h) for h in holes), rel=1e-9)

    def test_no_point_of_a_hole_is_covered_and_every_other_point_is(self, plan):
        hole = plan.gallery_window().outline(14)
        quads = wall_quads((-3.0, 3.0), (0.0, 14.0), [hole])
        rng = np.random.default_rng(3)
        for _ in range(600):
            point = (float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.0, 14.0)))
            covered = sum(inside(point, list(q)) for q in quads)
            assert covered == (0 if inside(point, hole) else 1), point

    def test_the_quads_wind_counter_clockwise_so_they_face_the_viewer(self, plan):
        for quad in wall_quads((-3.0, 3.0), (0.0, 14.0), [plan.gallery_window().outline(14)]):
            assert outline_area(list(quad)) > 0.0

    def test_a_hole_touching_the_top_of_the_wall_still_covers_the_rest(self):
        hole = [(1.0, 1.0), (2.0, 1.0), (2.0, 3.0), (1.0, 3.0)]
        quads = wall_quads((0.0, 4.0), (0.0, 3.0), [hole])
        assert sum(quad_area(q) for q in quads) == pytest.approx(12.0 - 2.0)


class TestSeenFromTheOtherSide:
    def test_a_mirrored_outline_is_the_same_area_and_still_counter_clockwise(self, plan):
        outline = plan.gallery_window().outline()
        flipped = mirrored(outline, 5.4)
        assert outline_area(flipped) == pytest.approx(outline_area(outline))
        assert outline_area(flipped) > 0.0

    def test_mirroring_twice_returns_the_outline(self, plan):
        outline = plan.aisle_window().outline()
        again = mirrored(mirrored(outline, 5.4), 5.4)
        assert np.allclose(sorted(again), sorted(outline))


class TestTheStepsOfAStackedOpening:
    def test_the_ring_between_two_arches_is_the_difference_of_their_areas(self, plan):
        outer, inner = plan.portal.order_arch(2), plan.portal.order_arch(1)
        a = Opening('a', 0.0, outer.span, 0.0, outer.spring, outer.rise).outline(14)
        b = Opening('b', 0.0, inner.span, 0.0, inner.spring, inner.rise).outline(14)
        assert sum(quad_area(q) for q in ring_quads(a, b)) == pytest.approx(outline_area(a) - outline_area(b), rel=1e-9)

    def test_no_point_of_the_inner_arch_is_covered(self, plan):
        outer, inner = plan.portal.order_arch(3), plan.portal.order_arch(1)
        a = Opening('a', 0.0, outer.span, 0.0, outer.spring, outer.rise).outline(14)
        b = Opening('b', 0.0, inner.span, 0.0, inner.spring, inner.rise).outline(14)
        quads = ring_quads(a, b)
        rng = np.random.default_rng(5)
        for _ in range(500):
            point = (float(rng.uniform(-5.0, 5.0)), float(rng.uniform(0.0, 14.0)))
            covered = sum(inside(point, list(q)) for q in quads)
            expected = 1 if inside(point, a) and not inside(point, b) else 0
            assert covered == expected, point


class TestAWallWithAnArchedTop:
    def lunette(self, plan):
        rib = plan.vault.wall
        half = plan.bay / 2.0
        return [(0.0, 0.0), (plan.bay, 0.0), (plan.bay, plan.vault_spring), *[(half + s, t) for s, t in reversed(rib.points(14))][1:-1], (0.0, plan.vault_spring)]

    def test_the_area_is_the_region_less_the_holes(self, plan):
        region = self.lunette(plan)
        window = [(s + plan.bay / 2.0, t) for s, t in plan.clerestory_window().outline(14)]
        lower = [(s + plan.bay / 2.0, t) for s, t in plan.lower_arch.__class__(0.0, plan.bay - plan.pier_depth, plan.lower_spring, plan.lower_rise).points(14)]
        lower_hole = [(plan.bay / 2.0 - 2.1, 0.0), (plan.bay / 2.0 + 2.1, 0.0), *reversed(lower)]
        quads = region_quads(region, [window, lower_hole])
        total = sum(quad_area(q) for q in quads)
        assert total == pytest.approx(outline_area(region) - outline_area(window) - outline_area(lower_hole), rel=1e-9)

    def test_no_point_above_the_rib_is_covered(self, plan):
        region = self.lunette(plan)
        quads = region_quads(region, [])
        rng = np.random.default_rng(8)
        for _ in range(500):
            point = (float(rng.uniform(0.0, plan.bay)), float(rng.uniform(0.0, 24.0)))
            covered = sum(inside(point, list(q)) for q in quads)
            assert covered == (1 if inside(point, region) else 0), point
