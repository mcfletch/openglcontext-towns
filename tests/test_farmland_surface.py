"""The surface of a field: a parcel's convex pieces, and how a piece meets a lattice of cells."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.farmland_surface import cover_cells, fan_triangles, parcel_pieces
from openglcontext_towns.geometry import area, distance_to_polyline, is_convex, points_in_polygon

PENTAGON = np.array([[0.0, 0.0], [90.0, 12.0], [120.0, 70.0], [60.0, 118.0], [-10.0, 80.0]])


def pieces_of(polygon: np.ndarray, headland: float = 3.0, width: float = 11.0, angle: float = 0.4) -> list:
    across = np.array([-math.sin(angle), math.cos(angle)])
    values = polygon @ across
    count = int(math.ceil((values.max() - values.min()) / width))
    return parcel_pieces(polygon, headland=headland, across=across, origin=float(values.min()), width=width, count=count)


def test_the_pieces_of_a_parcel_fill_it_and_share_no_area() -> None:
    pieces = pieces_of(PENTAGON)
    assert math.isclose(sum(abs(area(p.polygon)) for p in pieces), abs(area(PENTAGON)), rel_tol=1e-9)
    assert all(is_convex(p.polygon) and area(p.polygon) > 0.0 for p in pieces)
    rng = np.random.default_rng(1)
    points = rng.uniform([-10.0, 0.0], [120.0, 118.0], (3000, 2))
    inside = points_in_polygon(points, PENTAGON)
    hits = sum(points_in_polygon(points, p.polygon).astype(int) for p in pieces)
    assert (hits[inside] == 1).all()
    assert (hits[~inside] == 0).all()


def test_the_headland_is_the_ground_within_its_width_of_an_edge_and_the_strips_are_inside_it() -> None:
    ring = np.vstack([PENTAGON, PENTAGON[:1]])
    pieces = pieces_of(PENTAGON)
    rng = np.random.default_rng(2)
    for piece in pieces:
        poly = piece.polygon
        points = rng.uniform(poly.min(axis=0), poly.max(axis=0), (400, 2))
        points = points[points_in_polygon(points, poly)]
        distance = distance_to_polyline(points, ring)
        if piece.strip is None:
            assert (distance <= 3.0 + 1e-6).all()
        else:
            assert (distance >= 3.0 - 1e-6).all()


def test_strips_lie_side_by_side_across_the_rows() -> None:
    angle = 0.4
    across = np.array([-math.sin(angle), math.cos(angle)])
    strips = sorted((p for p in pieces_of(PENTAGON, angle=angle) if p.strip is not None), key=lambda p: p.strip)
    assert [p.strip for p in strips] == list(range(len(strips))) and len(strips) >= 8
    for a, b in zip(strips, strips[1:]):
        assert (a.polygon @ across).max() <= (b.polygon @ across).max() + 1e-9
    interior = strips[3].polygon @ across
    assert math.isclose(float(interior.max() - interior.min()), 11.0, abs_tol=1e-6)


def test_a_parcel_thinner_than_two_headlands_is_all_headland() -> None:
    thin = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 4.0], [0.0, 4.0]])
    pieces = pieces_of(thin)
    assert pieces and all(p.strip is None for p in pieces)
    assert math.isclose(sum(abs(area(p.polygon)) for p in pieces), 240.0, rel_tol=1e-9)


def test_cells_whole_and_cut_add_up_to_the_polygon() -> None:
    xs = np.arange(-16.0, 136.0, 8.0)
    zs = np.arange(-16.0, 136.0, 8.0)
    whole, cut = cover_cells(PENTAGON, xs, zs)
    total = float(whole.sum()) * 64.0 + sum(abs(area(c)) for c in cut)
    assert math.isclose(total, abs(area(PENTAGON)), rel_tol=1e-9)
    assert whole.sum() > 40 and 20 < len(cut) < 80
    # a whole cell has its four corners inside, and the cut ones are cut
    j, i = np.nonzero(whole)
    for jj, ii in list(zip(j, i))[:30]:
        corners = np.array([[xs[ii], zs[jj]], [xs[ii + 1], zs[jj]], [xs[ii + 1], zs[jj + 1]], [xs[ii], zs[jj + 1]]])
        assert points_in_polygon(corners, PENTAGON).all()
    assert all(abs(area(c)) < 64.0 - 1e-6 for c in cut)


def test_a_piece_narrower_than_a_cell_is_cut_out_of_the_cells_it_crosses() -> None:
    sliver = np.array([[0.5, 0.0], [100.0, 40.0], [100.0, 42.5], [0.5, 2.5]])
    xs = np.arange(0.0, 112.0, 8.0)
    zs = np.arange(0.0, 56.0, 8.0)
    whole, cut = cover_cells(sliver, xs, zs)
    assert not whole.any()
    assert math.isclose(sum(abs(area(c)) for c in cut), abs(area(sliver)), rel_tol=1e-9)


def test_a_polygon_off_the_lattice_touches_no_cell() -> None:
    xs = np.arange(0.0, 40.0, 8.0)
    whole, cut = cover_cells(np.array([[100.0, 100.0], [110.0, 100.0], [105.0, 110.0]]), xs, xs)
    assert not whole.any() and cut == []


def test_fan_triangles_face_up_and_share_the_polygons_area() -> None:
    polygons = [np.array([[0.0, 0.0], [4.0, 0.0], [5.0, 3.0], [1.0, 4.0]]), np.array([[10.0, 0.0], [12.0, 0.0], [11.0, 2.0]])]
    corner, triangles = fan_triangles(polygons)
    assert triangles.shape == (3, 3) and len(corner) == 7
    p = np.stack([corner[:, 0], np.zeros(len(corner)), corner[:, 1]], axis=1)[triangles]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (normals[:, 1] > 0.0).all()
    assert math.isclose(float(normals[:, 1].sum() / 2.0), sum(abs(area(q)) for q in polygons), rel_tol=1e-9)
    assert fan_triangles([])[1].shape == (0, 3)
