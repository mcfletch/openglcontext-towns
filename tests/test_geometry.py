from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns import geometry as g

SQUARE = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])


def test_area_and_orientation() -> None:
    assert g.area(SQUARE) == 100.0
    assert g.area(SQUARE[::-1]) == -100.0
    assert g.area(g.ensure_ccw(SQUARE[::-1])) == 100.0
    assert np.allclose(g.centroid(SQUARE), [5, 5])


def test_point_in_polygon_concave() -> None:
    l_shape = np.array([[0.0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]])
    pts = np.array([[2.0, 2], [8, 2], [2, 8], [8, 8], [5, 5]])
    assert g.points_in_polygon(pts, l_shape).tolist() == [True, True, True, False, False]


def test_clip_convex() -> None:
    clip = np.array([[5.0, 5], [15, 5], [15, 15], [5, 15]])
    out = g.clip_convex(SQUARE, clip)
    assert g.area(out) == pytest.approx(25.0)


def test_clip_disjoint_is_empty() -> None:
    far = np.array([[20.0, 20], [30, 20], [30, 30], [20, 30]])
    assert len(g.clip_convex(SQUARE, far)) == 0


def test_split_square_in_halves() -> None:
    result = g.split_polygon(SQUARE, np.array([5.0, 5.0]), np.array([0.0, 1.0]))
    assert result is not None
    left, right, chord = result
    assert g.area(left) == pytest.approx(50.0)
    assert g.area(right) == pytest.approx(50.0)
    assert np.linalg.norm(chord[0] - chord[1]) == pytest.approx(10.0)


def test_split_concave_uses_longest_chord() -> None:
    l_shape = np.array([[0.0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]])
    result = g.split_polygon(l_shape, np.array([0.0, 2.0]), np.array([1.0, 0.0]))
    assert result is not None
    a, b, _ = result
    assert g.area(a) + g.area(b) == pytest.approx(g.area(l_shape))


def test_split_misses_returns_none() -> None:
    assert g.split_polygon(SQUARE, np.array([50.0, 0.0]), np.array([0.0, 1.0])) is None


def test_inset_square() -> None:
    inset = g.inset_polygon(SQUARE, 1.0)
    assert inset is not None
    assert g.area(inset) == pytest.approx(64.0)


def test_inset_per_edge_distances() -> None:
    inset = g.inset_polygon(SQUARE, np.array([0.0, 2.0, 0.0, 2.0]))
    assert inset is not None
    assert g.area(inset) == pytest.approx(60.0)


def test_inset_collapse_is_none() -> None:
    assert g.inset_polygon(SQUARE, 6.0) is None


def test_oriented_box_of_rotated_rectangle() -> None:
    rect = np.array([[0.0, 0], [20, 0], [20, 6], [0, 6]])
    rotated = g.rotate(rect, 0.6)
    centre, axes, size = g.oriented_box(rotated)
    assert size[0] == pytest.approx(20.0)
    assert size[1] == pytest.approx(6.0)
    assert abs(np.dot(axes[0], axes[1])) < 1e-9


def test_resample_and_length() -> None:
    line = np.array([[0.0, 0], [10, 0], [10, 10]])
    assert g.polyline_length(line) == 20.0
    out = g.resample_polyline(line, 5.0)
    assert len(out) == 5
    assert np.allclose(out[-1], [10, 10])


def test_chaikin_keeps_ends() -> None:
    line = np.array([[0.0, 0], [10, 0], [10, 10]])
    out = g.chaikin(line, 2)
    assert np.allclose(out[0], line[0]) and np.allclose(out[-1], line[-1])
    assert len(out) > 3


def test_simplify_removes_collinear() -> None:
    line = np.array([[0.0, 0], [1, 0.001], [2, 0], [3, 0]])
    assert len(g.simplify_polyline(line, 0.01)) == 2


def test_distance_to_polyline() -> None:
    line = np.array([[0.0, 0], [10, 0]])
    d = g.distance_to_polyline(np.array([[5.0, 3], [-4, 3]]), line)
    assert d.tolist() == pytest.approx([3.0, 5.0])


def test_offset_polyline_moves_left() -> None:
    line = np.array([[0.0, 0], [10, 0]])
    assert np.allclose(g.offset_polyline(line, 2.0), [[0, 2], [10, 2]])


def test_segment_intersection() -> None:
    hit = g.segment_intersection(np.array([0.0, 0]), np.array([10.0, 10]), np.array([0.0, 10]), np.array([10.0, 0]))
    assert hit == pytest.approx((0.5, 0.5))
    assert g.segment_intersection(np.array([0.0, 0]), np.array([1.0, 0]), np.array([0.0, 1]), np.array([1.0, 1])) is None


def test_convex_hull_is_counter_clockwise_and_holds_every_point() -> None:
    rng = np.random.default_rng(1)
    pts = np.vstack([SQUARE, rng.uniform(1.0, 9.0, (30, 2))])
    hull = g.convex_hull(pts)
    assert np.allclose(sorted(map(tuple, hull)), sorted(map(tuple, SQUARE)))
    assert g.area(hull) == pytest.approx(100.0)
    assert g.points_in_polygon(pts[4:], hull).all()
