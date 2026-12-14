from __future__ import annotations

import numpy as np

from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder

MATERIALS = {'m': Material('m', texture='t', scale=2.0)}


def triangles(builder: MeshBuilder) -> tuple[np.ndarray, np.ndarray]:
    arrays = builder.chunks['m'].arrays()
    return arrays['positions'], arrays['indices'].reshape(-1, 3)


def test_box_faces_point_outward() -> None:
    builder = MeshBuilder(MATERIALS)
    builder.box('m', np.array([1.0, 2.0, 3.0]), np.eye(3), (2.0, 1.0, 4.0))
    positions, indices = triangles(builder)
    centre = np.array([2.0, 2.5, 5.0])
    assert len(indices) == 12
    for tri in indices:
        a, b, c = positions[tri]
        normal = np.cross(b - a, c - a)
        assert np.dot(normal, (a + b + c) / 3 - centre) > 0


def test_rotated_box_faces_point_outward() -> None:
    builder = MeshBuilder(MATERIALS)
    angle = 0.7
    axes = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    builder.box('m', np.zeros(3), axes, (1.0, 2.0, 3.0), long_axis=0)
    positions, indices = triangles(builder)
    centre = positions.mean(axis=0)
    for tri in indices:
        a, b, c = positions[tri]
        assert np.dot(np.cross(b - a, c - a), (a + b + c) / 3 - centre) > 0


def test_vertex_normals_match_winding() -> None:
    builder = MeshBuilder(MATERIALS)
    builder.quad('m', np.array([0.0, 0, 0]), np.array([4.0, 0, 0]), np.array([4.0, 3, 0]), np.array([0.0, 3, 0]))
    arrays = builder.chunks['m'].arrays()
    assert np.allclose(arrays['normals'], [0, 0, 1])


def test_texture_coordinates_are_in_metres() -> None:
    builder = MeshBuilder(MATERIALS)
    builder.quad('m', np.array([0.0, 0, 0]), np.array([4.0, 0, 0]), np.array([4.0, 2, 0]), np.array([0.0, 2, 0]))
    uvs = builder.chunks['m'].arrays()['uvs']
    assert np.isclose(uvs[:, 0].max() - uvs[:, 0].min(), 2.0)  # 4 m at 2 m per tile
    assert np.isclose(uvs[:, 1].max() - uvs[:, 1].min(), 1.0)


def test_adjacent_quads_continue_the_texture() -> None:
    builder = MeshBuilder(MATERIALS)
    z = np.array([0.0, 0, 0])
    builder.quad('m', z, np.array([1.0, 0, 0]), np.array([1.0, 1, 0]), np.array([0.0, 1, 0]))
    builder.quad('m', np.array([1.0, 0, 0]), np.array([3.0, 0, 0]), np.array([3.0, 1, 0]), np.array([1.0, 1, 0]))
    uvs = builder.chunks['m'].arrays()['uvs']
    assert np.isclose(uvs[2, 0], uvs[4, 0])  # the shared edge has one u


def test_warp_cuts_large_quads_into_cells() -> None:
    builder = MeshBuilder(MATERIALS, warp=lambda p: p + np.array([0.0, 0.1, 0.0]), cell=0.5)
    builder.quad('m', np.zeros(3), np.array([4.0, 0, 0]), np.array([4.0, 2, 0]), np.array([0.0, 2, 0]))
    positions, indices = triangles(builder)
    assert len(indices) == 2 * 8 * 4
    assert np.isclose(positions[:, 1].min(), 0.1)


def test_tangent_is_perpendicular_to_normal() -> None:
    builder = MeshBuilder(MATERIALS)
    builder.quad('m', np.zeros(3), np.array([2.0, 0, 0]), np.array([2.0, 0, -2]), np.array([0.0, 0, -2]))
    arrays = builder.chunks['m'].arrays()
    dots = np.sum(arrays['normals'] * arrays['tangents'][:, :3], axis=1)
    assert np.allclose(dots, 0.0, atol=1e-6)
    assert set(np.abs(arrays['tangents'][:, 3])) == {1.0}


def cone_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A cone's lateral surface as a grid whose first row is the apex: 8 columns round, 2 rows up."""
    angles = np.linspace(0.0, 2 * np.pi, 9)
    points = np.zeros((9, 3, 3))
    for j, radius in enumerate((0.0, 0.5, 1.0)):
        points[:, j] = np.stack([radius * np.cos(angles), np.full(9, 1.0 - j * 0.5), radius * np.sin(angles)], axis=1)
    return points, np.tile((0.0, 1.0, 0.0), (9, 3, 1)), np.zeros((9, 3, 2))


def test_a_surface_keeps_the_empty_triangles_at_a_pole_unless_told_to_skip_them() -> None:
    points, normals, uvs = cone_grid()
    kept, skipped = MeshBuilder(MATERIALS), MeshBuilder(MATERIALS)
    kept.surface('m', points, normals, uvs)
    skipped.surface('m', points, normals, uvs, skip_empty=True)
    assert len(triangles(kept)[1]) == 8 * 2 * 2 and len(triangles(skipped)[1]) == 8 * 2 * 2 - 8


def test_a_surface_that_skips_empty_triangles_has_none_without_area() -> None:
    points, normals, uvs = cone_grid()
    builder = MeshBuilder(MATERIALS)
    builder.surface('m', points, normals, uvs, skip_empty=True)
    positions, indices = triangles(builder)
    area = np.linalg.norm(np.cross(positions[indices[:, 1]] - positions[indices[:, 0]], positions[indices[:, 2]] - positions[indices[:, 0]]), axis=1)
    assert np.all(area > 1e-9)


def test_given_triangles_keep_their_indices_and_get_tangents_along_u() -> None:
    builder = MeshBuilder(MATERIALS)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0], [2.0, 0.0, 2.0], [9.0, 9.0, 9.0]])
    normals = np.tile([0.0, 1.0, 0.0], (5, 1))
    uvs = positions[:, [0, 2]] / 2.0
    builder.triangles('m', positions, normals, uvs, np.array([[0, 1, 3], [0, 3, 2]]))
    arrays = builder.chunks['m'].arrays()
    assert len(arrays['positions']) == 4
    assert len(arrays['indices']) == 6
    np.testing.assert_allclose(arrays['tangents'][:, :3], np.tile([1.0, 0.0, 0.0], (4, 1)), atol=1e-6)


def test_given_triangles_take_the_builders_colour_function() -> None:
    builder = MeshBuilder(MATERIALS)
    builder.color = lambda points, material: np.tile([0.5, 0.25, 1.0], (len(points), 1))
    corner = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    builder.triangles('m', corner, np.tile([0.0, 1.0, 0.0], (3, 1)), corner[:, [0, 2]], np.array([[0, 2, 1]]))
    np.testing.assert_allclose(builder.chunks['m'].arrays()['colors'][0], [0.5, 0.25, 1.0, 1.0])
