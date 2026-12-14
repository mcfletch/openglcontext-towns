"""A route through a town follows its ways, covers new ground first and stays where there are tiles."""
import json

import numpy as np
import pytest

from openglcontext_towns.graph import RoadGraph
from openglcontext_towns.walkroute import (
    EYE_HEIGHT,
    SPACING,
    gallery_route,
    route_through,
    walk_nodes,
    write_route,
)


def _grid(size=3, step=30.0):
    """A square grid of streets, `size` blocks a side, centred on the origin"""
    n = size + 1
    graph = RoadGraph()
    for i in range(n):
        for j in range(n):
            graph.points.append(((i - size / 2) * step, (j - size / 2) * step))
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                graph.edges[(i * n + j, (i + 1) * n + j)] = 'street'
            if j + 1 < n:
                graph.edges[(i * n + j, i * n + j + 1)] = 'street'
    return graph


def _flat(x, z):
    return np.full(np.broadcast(x, z).shape, 2.0)


def test_a_route_is_eye_height_above_the_ground():
    route = route_through(_grid(), _flat, extent=100.0, length=300.0)
    assert np.allclose(route[:, 1], 2.0 + EYE_HEIGHT)


def test_a_route_is_walked_at_the_spacing_asked():
    route = route_through(_grid(), _flat, extent=100.0, length=300.0)
    gaps = np.hypot(*np.diff(route[:, [0, 2]], axis=0).T)
    assert gaps.max() <= SPACING + 1e-6
    assert gaps.mean() > SPACING * 0.8


def test_a_route_is_about_as_long_as_it_was_asked_to_be():
    route = route_through(_grid(), _flat, extent=100.0, length=300.0)
    length = float(np.hypot(*np.diff(route[:, [0, 2]], axis=0).T).sum())
    assert 270.0 <= length <= 400.0


def test_a_route_stays_within_the_extent():
    route = route_through(_grid(size=6), _flat, extent=50.0, length=600.0)
    assert np.abs(route[:, [0, 2]]).max() <= 50.0 + 1e-6


def test_a_walk_takes_new_ways_before_old_ones():
    graph = _grid()
    nodes = walk_nodes(graph, 100.0, 4 * 30.0)
    ways = [tuple(sorted(pair)) for pair in zip(nodes, nodes[1:])]
    assert len(set(ways)) == len(ways)


def test_a_walk_turns_back_only_at_a_dead_end():
    graph = RoadGraph(points=[(0.0, 0.0), (30.0, 0.0), (60.0, 0.0)], edges={(0, 1): 'street', (1, 2): 'street'})
    nodes = walk_nodes(graph, 100.0, 120.0)
    assert nodes[:4] == [0, 1, 2, 1]


def test_a_town_with_no_ways_has_no_route():
    assert len(route_through(RoadGraph(), _flat, extent=100.0)) == 0


def test_the_route_file_is_what_the_viewer_reads(tmp_path):
    route = route_through(_grid(), _flat, extent=100.0, length=120.0)
    write_route(tmp_path / 'walk.json', route, speed=2.5)
    data = json.loads((tmp_path / 'walk.json').read_text())
    assert data['speed'] == 2.5
    assert len(data['points']) == len(route)
    assert all(len(p) == 3 for p in data['points'])


def test_a_gallery_route_walks_each_row_the_other_way():
    eyes = [(x, 3.0, z) for z in (30.0, -30.0) for x in (0.0, 60.0, 120.0)]
    route = gallery_route(eyes, length=10000.0, spacing=10.0)
    assert route[0, 0] == 0.0 and route[0, 2] == -30.0
    assert abs(route[:, 0].max() - 120.0) < 1e-6
    turn = int(np.argmax(np.abs(np.diff(route[:, 2])) > 0.1))
    assert route[turn, 0] == pytest.approx(120.0, abs=10.0)


def test_a_gallery_route_stops_at_the_row_that_passes_the_length():
    eyes = [(x, 3.0, z) for z in (0.0, 60.0, 120.0) for x in (0.0, 60.0, 120.0)]
    route = gallery_route(eyes, length=100.0, spacing=10.0)
    assert route[:, 2].max() <= 60.0 + 1e-6


def test_a_gallery_of_one_eye_has_no_route():
    assert len(gallery_route([(0.0, 3.0, 0.0)])) == 0
