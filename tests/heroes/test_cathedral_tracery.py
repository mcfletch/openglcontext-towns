"""The tracery of the elvish church: strokes that stay inside their openings, mirror about the middle, thin out with distance and extrude into stone bars."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral import tracery
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import wall_frame
from openglcontext_towns.heroes.model import build_model

PLAN = CathedralPlan(style='elvish')
ARCH = PLAN.lower_arch
SLACK = 0.03


def points(strokes):
    return np.concatenate([s.points for s in strokes])


def inside(arch, p, slack=SLACK):
    return all(abs(s - arch.centre) <= arch.half_width(min(t, arch.crown - 1e-3)) + slack and t <= arch.crown + slack for s, t in p)


class TestTheHeadOfAnArch:
    def test_it_stays_within_the_arch_and_above_where_it_starts(self):
        strokes = tracery.head_lace(ARCH, ARCH.spring)
        p = points(strokes)
        assert inside(ARCH, p)
        assert p[:, 1].min() >= ARCH.spring - tracery.PENDANT - SLACK

    def test_it_reaches_the_crown_and_both_sides(self):
        p = points(tracery.head_lace(ARCH, ARCH.spring))
        assert p[:, 1].max() > ARCH.crown - 0.3
        assert p[:, 0].min() < ARCH.left + 0.3 and p[:, 0].max() > ARCH.right - 0.3

    def test_it_mirrors_about_the_middle(self):
        p = points(tracery.head_lace(ARCH, ARCH.spring))
        mirrored = p * [-1.0, 1.0] + [2.0 * ARCH.centre, 0.0]
        for q in mirrored[::7]:
            assert np.linalg.norm(p - q, axis=1).min() < 0.08, q

    def test_it_is_intricate_close_to_and_plain_further_off(self):
        strokes = tracery.head_lace(ARCH, ARCH.spring)
        counts = [sum(len(s.points) - 1 for s in tracery.of_rank(strokes, rank)) for rank in (2, 1, 0)]
        assert counts[0] > 250 and counts[0] > 1.7 * counts[1] > 1.7 * counts[2] > 0, counts


class TestAWindow:
    def test_its_mullions_reach_the_sill(self):
        window = PLAN.clerestory_window()
        strokes = tracery.window_lace(window.arch, window.sill)
        p = points(strokes)
        assert p[:, 1].min() == pytest.approx(window.sill, abs=0.05) and inside(window.arch, p)


class TestTheOtherFigures:
    def test_the_wheel_stays_in_its_circle(self):
        p = points(tracery.wheel_lace((1.0, 20.0), 3.0))
        assert np.linalg.norm(p - [1.0, 20.0], axis=1).max() <= 3.0 + SLACK

    def test_the_parapet_stays_in_its_panel_and_leaves_no_wide_gap(self):
        p = points(tracery.parapet_lace(0.0, 3.6, 6.0, 7.1))
        assert p[:, 0].min() >= -SLACK and p[:, 0].max() <= 3.6 + SLACK and p[:, 1].min() >= 6.0 - SLACK and p[:, 1].max() <= 7.1 + SLACK
        middle = p[np.abs(p[:, 1] - 6.55) < 0.25, 0]
        assert np.diff(np.sort(middle)).max() < 0.35

    def test_the_tree_stays_on_its_door(self):
        p = points(tracery.tree_lace(0.0, 2.0, 0.0, 7.0))
        assert p[:, 0].min() >= -SLACK and p[:, 0].max() <= 2.0 + SLACK and p[:, 1].min() >= -SLACK and p[:, 1].max() <= 7.0 + SLACK
        assert p[:, 1].max() > 5.5

    def test_the_portal_s_orders_stand_outside_the_door_s_arch(self):
        arch = ARCH
        p = points(tracery.portal_lace(arch, 0.0, 1.2))
        above = p[p[:, 1] > arch.spring + 0.1]
        assert all(abs(s - arch.centre) >= arch.half_width(t) - SLACK for s, t in above)


class TestTheRibbons:
    def _model(self, hero_lib, strokes, **options):
        wall = wall_frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        return build_model(hero_lib, 'bars', lambda f: tracery.ribbons(f, wall, strokes, 0.0, **options), levels=(0,), cell=50.0)

    def test_a_straight_bar_is_a_box_of_its_width_and_thickness_without_ends(self, hero_lib):
        model = self._model(hero_lib, [tracery.Stroke(np.array([[0.0, 0.0], [0.0, 2.0]]), 0.1)], thickness=0.06)
        low, high = model.bounds()
        assert model.triangles(0) == 8
        assert np.allclose(low, [-0.05, 0.0, -0.03], atol=1e-5) and np.allclose(high, [0.05, 2.0, 0.03], atol=1e-5)

    def test_every_face_points_out_of_the_bar(self, hero_lib):
        model = self._model(hero_lib, [tracery.Stroke(np.array([[0.0, 0.0], [0.0, 2.0]]), 0.1)], thickness=0.06)
        primitive = model.levels[0].primitives[0]
        positions, indices = np.asarray(primitive.positions), np.asarray(primitive.indices).reshape(-1, 3)
        corners = positions[indices]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        outward = corners.mean(1) - [0.0, 1.0, 0.0]
        outward[:, 1] = 0.0
        assert np.all((normal * outward).sum(1) > 0)

    def test_a_coarser_level_draws_fewer_bars_in_fewer_pieces(self, hero_lib):
        strokes = tracery.head_lace(ARCH, ARCH.spring)
        fine = self._model(hero_lib, strokes).triangles(0)
        coarse = self._model(hero_lib, strokes, rank=1, every=2).triangles(0)
        assert 0 < coarse < 0.45 * fine


class TestCuttingStrokes:
    def test_a_stroke_is_cut_where_it_leaves_the_range(self):
        stroke = tracery.Stroke(np.array([[0.0, 0.0], [4.0, 4.0]]), 0.1, 1)
        (piece,) = tracery.between([stroke], 1.0, 3.0)
        assert np.allclose(piece.points, [[1.0, 1.0], [3.0, 3.0]]) and (piece.width, piece.rank) == (0.1, 1)

    def test_a_stroke_that_goes_out_and_comes_back_is_two(self):
        stroke = tracery.Stroke(np.array([[0.0, 0.0], [2.0, 1.0], [0.0, 2.0]]), 0.1)
        pieces = tracery.between([stroke], 0.0, 1.0)
        assert len(pieces) == 2 and all(p.points[:, 0].max() <= 1.0 + 1e-9 for p in pieces)

    def test_a_hole_is_cut_out_of_the_strokes(self):
        strokes = tracery.tree_lace(0.0, 2.0, 0.0, 7.0)
        pieces = tracery.outside(strokes, 0.4, 1.4, 0.0, 2.4)
        for piece in pieces:
            for s, t in (piece.points[:-1] + piece.points[1:]) / 2.0:
                assert not (0.45 < s < 1.35 and t < 2.35)
        assert sum(len(p.points) for p in pieces) > 0.6 * sum(len(s.points) for s in strokes)

    def test_strokes_move_together(self):
        moved = tracery.shifted([tracery.Stroke(np.array([[0.0, 0.0], [1.0, 1.0]]), 0.1)], 2.0, 3.0)
        assert np.allclose(moved[0].points, [[2.0, 3.0], [3.0, 4.0]])


class TestDetail:
    def _count(self, hero_lib, detail, **options):
        wall = wall_frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        strokes = tracery.head_lace(ARCH, ARCH.spring)
        model = build_model(hero_lib, 'bars', lambda f: tracery.dress(f, wall, strokes, 0.0, **options), levels=(detail,), cell=50.0)
        return model.triangles(0) if model.levels[0].primitives else 0

    def test_the_bars_thin_out_and_then_go(self, hero_lib):
        near, middle, far = (self._count(hero_lib, d) for d in (0, 1, 2))
        assert near > 2 * middle > 0 and far == 0

    def test_bars_before_glass_have_no_back(self, hero_lib):
        assert self._count(hero_lib, 0, back=False) == pytest.approx(0.75 * self._count(hero_lib, 0), rel=0.01)

    def test_bars_seen_only_from_afar_are_drawn_in_longer_pieces(self, hero_lib):
        near, outside = self._count(hero_lib, 0), self._count(hero_lib, 0, afar=True)
        assert 0.4 * near < outside < 0.6 * near
        assert 0 < self._count(hero_lib, 1, afar=True) < 0.5 * self._count(hero_lib, 1)
