"""Road surfaces from centrelines: each way offset by its half width, trimmed where the offsets of neighbouring ways meet."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.geometry import area
from openglcontext_towns.roadnet import build_surface

H = {'main': 3.7, 'street': 2.5}


def surface(points, edges):
    return build_surface([tuple(p) for p in points], edges, H)


def total_area(result) -> float:
    return sum(abs(area(np.asarray(p))) for p in [*(way.polygon for way in result.ways.values()), *result.junctions.values()] if len(p) >= 3)


def test_a_node_inside_a_way_does_not_split_it() -> None:
    result = surface([(-20, 0), (0, 0), (20, 0)], {(0, 1): 'main', (1, 2): 'main'})
    assert list(result.ways) == [(0, 1, 2)] and not result.junctions
    way = result.ways[(0, 1, 2)]
    assert np.allclose(way.left[:, 1], 3.7) and np.allclose(way.right[:, 1], -3.7) and len(way.left) == 3
    assert total_area(result) == pytest.approx(40 * 7.4)


def test_a_street_meeting_a_main_way_ends_on_its_edge_and_the_borders_are_one_line() -> None:
    result = surface([(0, 0), (-20, 0), (20, 0), (0, 20)], {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street'})
    street = {tuple(p) for p in np.round(result.ways[(0, 3)].polygon, 3).tolist()}
    assert (2.5, 3.7) in street and (-2.5, 3.7) in street                  # on the main way's north edge, a street's width apart
    corners = {tuple(p) for p in np.round(np.concatenate(list(result.junctions.values())), 3).tolist()}
    assert {(2.5, 3.7), (-2.5, 3.7), (0.0, -3.7)} <= corners
    assert total_area(result) == pytest.approx(40 * 7.4 + 16.3 * 5.0)       # no overlap and no gap


def test_a_crossing_is_the_two_ways_added_less_where_they_overlap() -> None:
    result = surface([(0, 0), (-20, 0), (20, 0), (0, -20), (0, 20)], {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street', (0, 4): 'street'})
    assert total_area(result) == pytest.approx(40 * 7.4 + 40 * 5.0 - 7.4 * 5.0)


def test_the_borders_of_a_crossing_are_the_ways_own_edges_with_square_corners() -> None:
    result = surface([(0, 0), (-20, 0), (20, 0), (0, -20), (0, 20)], {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street', (0, 4): 'street'})
    kerb_points = {tuple(p) for segment in result.kerbs for p in np.round(np.asarray(segment.points), 3).tolist()}
    assert {(2.5, 3.7), (-2.5, 3.7), (2.5, -3.7), (-2.5, -3.7)} <= kerb_points
    assert all(segment.kind in ('main', 'street') for segment in result.kerbs)


def test_a_dead_end_is_closed_square_across_the_way() -> None:
    result = surface([(0, 0), (20, 0)], {(0, 1): 'street'})
    assert result.ends == [0, 1]
    assert total_area(result) == pytest.approx(20 * 5.0)
    assert any(segment.end for segment in result.kerbs)


@pytest.mark.parametrize('degrees', [30, 60, 90, 120, 170])
def test_a_bend_keeps_one_border_and_does_not_spike(degrees: float) -> None:
    a = math.radians(degrees)
    result = surface([(-20, 0), (0, 0), (20 * math.cos(math.pi - a), 20 * math.sin(math.pi - a))], {(0, 1): 'street', (1, 2): 'street'})
    reach = max(float(np.linalg.norm(p)) for polygon in [*(way.polygon for way in result.ways.values()), *result.junctions.values()] for p in np.asarray(polygon))
    assert reach < 30.0                                                    # a sharp bend is not run out to a long mitre tip
    assert all(len(way.polygon) >= 4 for way in result.ways.values())
    assert total_area(result) > 0.9 * 5.0 * 40.0 * (1.0 if degrees > 100 else 0.7)


def test_a_bend_in_a_way_is_offset_with_a_mitre_on_each_side() -> None:
    result = surface([(-20, 0), (0, 0), (0, 20)], {(0, 1): 'street', (1, 2): 'street'})
    way = result.ways[(0, 1, 2)]
    assert np.allclose(way.left[1], (-2.5, 2.5)) and np.allclose(way.right[1], (2.5, -2.5))     # a right-angle bend, the outer and inner corners
    assert len(way.left) == len(way.right) == 3


def test_a_way_between_two_junctions_stops_a_street_width_short_on_the_side_a_street_joins() -> None:
    points = [(0, 0), (30, 0), (-10, 0), (40, 0), (0, 15), (30, -15)]
    result = surface(points, {(0, 1): 'street', (0, 2): 'street', (1, 3): 'street', (0, 4): 'street', (1, 5): 'street'})
    way = result.ways[(0, 1)]
    assert np.allclose(way.left[:, 0], [2.5, 30.0])                          # north: a street joins at the first node, the way goes on at the second
    assert np.allclose(way.right[:, 0], [0.0, 27.5])                         # south: the other way round


def test_a_ring_of_ways_with_no_junction_is_still_surfaced() -> None:
    ring = [(10 * math.cos(a), 10 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
    result = surface(ring, {(k, (k + 1) % 8): 'street' for k in range(8)})
    assert total_area(result) > 0.0


def test_junctions_closer_than_their_widths_are_one_junction() -> None:
    """Two streets that meet a main way 3 m apart cross it as one junction, as a crossroads does, not as two with a sliver between."""
    points = [(-30, 0), (30, 0), (-1.5, 0), (1.5, 0), (-1.5, 20), (1.5, -20)]
    edges = {(0, 2): 'main', (2, 3): 'main', (3, 1): 'main', (2, 4): 'street', (3, 5): 'street'}
    result = surface(points, edges)
    assert len(result.junctions) == 1
    assert all(_signed(way.polygon) > 0 for way in result.ways.values())


def _signed(polygon: np.ndarray) -> float:
    return 0.5 * float(np.dot(polygon[:, 0], np.roll(polygon[:, 1], -1)) - np.dot(polygon[:, 1], np.roll(polygon[:, 0], -1)))


def test_a_way_shorter_than_the_corners_at_its_ends_is_marked_inverted() -> None:
    """A stub a metre long beside a crossing: the corners of the crossing take more of it than it has, and its junctions cover the ground."""
    points = [(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (1.0, 1.2)]
    edges = {(0, 1): 'street', (0, 2): 'street', (0, 3): 'street', (0, 4): 'street', (0, 5): 'street'}
    result = surface(points, edges)
    assert result.ways[(0, 5)].inverted
    assert not result.ways[(0, 1)].inverted


def test_a_junction_is_of_its_widest_way() -> None:
    result = surface([(0, 0), (-20, 0), (20, 0), (0, 20)], {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street'})
    assert result.junction_kinds == {0: 'main'}


def test_each_kerb_says_which_side_of_its_direction_faces_away_from_the_road() -> None:
    result = surface([(0, 0), (20, 0)], {(0, 1): 'street'})
    sides = {tuple(np.round(k.points[0], 1).tolist()): k.side for k in result.kerbs if not k.end}
    assert sides[(0.0, -2.5)] == -1 and sides[(0.0, 2.5)] == 1                 # the right edge faces right of travel, the left edge left
    end = next(k for k in result.kerbs if k.end)
    outward = np.array([-(end.points[1] - end.points[0])[1], (end.points[1] - end.points[0])[0]]) * end.side
    assert outward[0] < 0                                                    # the end at x = 0 faces away from the way, toward -x


def test_a_way_that_is_inverted_has_no_kerb_of_its_own() -> None:
    """Its surface is skipped, so the kerbs along its two edges would be a pair of stripes on the junctions that cover it."""
    points = [(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (1.0, 1.2)]
    edges = {(0, 1): 'street', (0, 2): 'street', (0, 3): 'street', (0, 4): 'street', (0, 5): 'street'}
    result = surface(points, edges)
    stub = result.ways[(0, 5)]
    assert stub.inverted
    for kerb in result.kerbs:
        assert not (np.array_equal(kerb.points, stub.left) or np.array_equal(kerb.points, stub.right))
    assert any(np.array_equal(kerb.points, result.ways[(0, 1)].left) for kerb in result.kerbs)


def test_a_way_does_not_double_back_where_a_corner_is_trimmed_beyond_its_first_bend() -> None:
    """A street leaving a main way at a sharp angle takes the corner further along the main way than its first vertex: that vertex is inside the junction."""
    points = [(0, 0), (0, 4), (0, 8), (0, 12), (0, 40), (40, 30), (-40, 0)]
    edges = {(0, 1): 'main', (1, 2): 'main', (2, 3): 'main', (3, 4): 'main', (0, 5): 'street', (0, 6): 'street'}
    # the street leaves at about 37 degrees from the main way: the corner is some 8 m along it, past the vertices at 4 m and 8 m
    points[5] = (24, 18)
    result = surface(points, edges)
    main = next(way for way in result.ways.values() if way.kind == 'main')
    direction = np.array([0.0, 1.0])
    for side in (main.left, main.right):
        along = np.diff(side, axis=0) @ direction
        assert (along > -1e-9).all(), along
    assert len(main.left) == len(main.right)
