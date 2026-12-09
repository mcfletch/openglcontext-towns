"""The shapes armour and its mounts are made from: smooth sections, lathe surfaces, dents, skins with surface-following texture coordinates, plates and blades."""
from __future__ import annotations

import math

import numpy as np
import pytest

from opengl_towns.frame import Frame
from opengl_towns.heroes.armour_parts import (
    Dent,
    _ear_clip,
    bevelled_plate,
    blade_grid,
    cardinal,
    dent,
    lathe,
    plate,
    res,
    section_grid,
    skin,
    stud,
    surface_point,
    torso_section,
    without_arc,
)
from opengl_towns.meshbuilder import MeshBuilder

AXES = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))


@pytest.fixture
def frame(hero_lib):
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=1.0)
    return Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)


def triangles(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle's three corners, and its normal from the winding, over the mesh built so far."""
    out = frame.mesh.mesh('t')
    corners, normals = [], []
    for primitive in out.primitives:
        position = np.asarray(primitive.positions, dtype='f8')
        index = np.asarray(primitive.indices).reshape(-1, 3)
        tri = position[index]
        corners.append(tri)
        normals.append(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    return np.concatenate(corners), np.concatenate(normals)


def covered(outline: np.ndarray, tris: list[tuple[int, int, int]]) -> float:
    """The area the triangles ``tris`` of the polygon ``outline`` cover together."""
    total = 0.0
    for i, j, k in tris:
        a, b = outline[j] - outline[i], outline[k] - outline[i]
        total += abs(a[0] * b[1] - a[1] * b[0]) / 2.0
    return total


class TestCurves:
    def test_the_curve_passes_through_its_points_and_is_smooth_between(self):
        xs, ys = [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.5, 2.0, 1.0]
        assert np.allclose(cardinal(xs, ys, np.array(xs)), ys)
        q = np.linspace(0.0, 4.0, 400)
        v = cardinal(xs, ys, q)
        assert np.abs(np.diff(v, 2)).max() < 0.2

    def test_it_holds_its_end_values_beyond_the_ends(self):
        assert cardinal([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], np.array([-5.0, 9.0])).tolist() == [1.0, 3.0]

    def test_the_levels_halve_the_resolution_down_to_a_floor(self, frame):
        assert res(frame, 20) == 20
        frame.detail = 1
        assert res(frame, 20) == 10 and res(frame, 4, floor=3) == 3


class TestSurfaces:
    def test_a_lathe_has_the_radius_at_each_height_about_its_axis(self):
        grid = lathe((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), [(0.5, 0.0), (0.25, 1.0)], 12)
        assert grid.shape == (2, 12, 3)
        for row, (r, h) in enumerate([(0.5, 0.0), (0.25, 1.0)]):
            assert np.allclose(np.hypot(grid[row, :, 0] - 1.0, grid[row, :, 2] - 3.0), r) and np.allclose(grid[row, :, 1], 2.0 + h)

    def test_a_lathe_can_be_oval_and_on_a_slanted_axis(self):
        grid = lathe((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), [(0.1, 0.0), (0.1, 1.0)], 16, across=(1.0, 2.0))
        radii = np.hypot(grid[0, :, 1], grid[0, :, 2])
        assert radii.max() == pytest.approx(0.2) and radii.min() == pytest.approx(0.1)
        slanted = lathe((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), [(0.1, 1.0)], 8)
        assert np.allclose(np.dot(slanted[0], np.array([1.0, 1.0, 0.0]) / math.sqrt(2)), 1.0)

    def test_a_section_grid_is_a_rounded_box_with_a_ridge_down_the_front(self):
        section = torso_section([(0.0, 0.2, 0.1, 0.08), (1.0, 0.2, 0.1, 0.08)], z=0.5, ridge=0.02, ridge_at=0.5, exponent=2.6)
        grid = section_grid([0.0, 0.5, 1.0], 64, section)
        assert grid[1, :, 0].max() == pytest.approx(0.2, abs=1e-6) and grid[1, :, 0].min() == pytest.approx(-0.2, abs=1e-6)
        assert grid[1, :, 2].max() == pytest.approx(0.5 + 0.1 + 0.02, abs=2e-3) and grid[1, :, 2].min() == pytest.approx(0.5 - 0.08, abs=1e-6)
        assert grid[0, :, 2].max() < grid[1, :, 2].max()

    def test_an_arc_is_an_open_strip_and_x0_moves_it_sideways(self):
        section = torso_section([(0.0, 0.2, 0.1, 0.08), (1.0, 0.2, 0.1, 0.08)], z=0.0)
        grid = section_grid([0.0, 1.0], 5, section, arc=(math.radians(60.0), math.radians(120.0)), x0=2.0)
        assert grid.shape == (2, 5, 3) and np.all(grid[:, :, 2] > 0.0) and grid[0, :, 0].mean() == pytest.approx(2.0, abs=1e-6)

    def test_a_point_on_the_front_is_on_the_section_the_grid_makes(self):
        section = torso_section([(0.0, 0.2, 0.1, 0.08), (1.0, 0.2, 0.1, 0.08)], z=0.3, exponent=2.6)
        p = surface_point(section, 0.1, 0.5, 0.0, x0=1.0)
        a, front, _back, zc, e, _ridge = section(0.5)
        assert p[0] == pytest.approx(1.1) and ((0.1 / a) ** e + ((p[2] - zc) / front) ** e) == pytest.approx(1.0, abs=1e-9)

    def test_without_arc_drops_the_columns_in_the_gap_and_keeps_the_rest_in_order(self):
        grid = lathe((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), [(1.0, 0.0), (1.0, 1.0)], 24)
        kept = without_arc(grid, 24, math.radians(60.0), math.radians(120.0))
        assert kept.shape[1] == 24 - 3
        angles = np.round(np.degrees(np.arctan2(-kept[0, :, 2], kept[0, :, 0])), 6) % 360.0
        assert np.all(np.diff(np.round((angles - 120.0) % 360.0, 6)) > 0)


class TestDents:
    def test_a_dent_is_deepest_at_its_centre_and_follows_the_normal(self):
        xs, zs = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21), indexing='ij')
        grid = np.stack([xs, zs, np.zeros_like(xs)], axis=2)
        # rows run along y and columns along x: a flat sheet whose outward side is +z
        pushed = dent(grid, [Dent((0.0, 0.0, 0.0), 0.3, 0.05)], closed=False, centres=np.tile([0.0, 0.0, -1.0], (21, 1)))
        assert pushed[10, 10, 2] == pytest.approx(-0.05, abs=1e-9)
        assert np.allclose(pushed[:, :, :2], grid[:, :, :2])
        assert abs(pushed[0, 0, 2]) < 1e-6

    def test_no_dents_leave_the_grid_alone(self):
        grid = lathe((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), [(1.0, 0.0), (1.0, 1.0)], 8)
        assert dent(grid, []) is grid

    def test_a_dent_on_a_cylinder_pushes_toward_its_axis(self):
        grid = lathe((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), [(1.0, k / 10.0) for k in range(11)], 24)
        target = grid[5, 3]
        pushed = dent(grid, [Dent(tuple(target), 0.2, 0.05)])
        assert np.hypot(pushed[5, 3, 0], pushed[5, 3, 2]) == pytest.approx(0.95, abs=1e-6)


class TestSkin:
    def test_a_cylinders_quads_face_outward_with_texture_that_follows_the_surface(self, frame):
        grid = lathe((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), [(0.5, 0.0), (0.5, 1.0)], 16)
        skin(frame, 'plate_steel', grid, scale=0.5)
        corners, normals = triangles(frame)
        centre = corners.mean(axis=1)
        outward = np.stack([centre[:, 0], np.zeros(len(centre)), centre[:, 2]], axis=1)
        assert len(corners) == 32 and np.all(np.einsum('ij,ij->i', normals, outward) > 0.0)
        primitive = frame.mesh.mesh('t').primitives[0]
        uv = np.asarray(primitive.attributes['TEXCOORD_0'])
        assert uv[:, 0].max() == pytest.approx(2 * math.pi * 0.5 / 0.5, rel=0.02) and uv[:, 1].max() - uv[:, 1].min() == pytest.approx(1.0 / 0.5)

    def test_an_open_strip_leaves_the_seam_unclosed(self, frame):
        grid = lathe((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), [(0.5, 0.0), (0.5, 1.0)], 8)
        skin(frame, 'plate_steel', grid, closed=False)
        assert len(triangles(frame)[0]) == 14

    def test_a_stud_is_ten_triangles_and_only_at_detail_zero(self, frame):
        stud(frame, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert len(triangles(frame)[0]) == 10
        frame.detail = 1
        stud(frame, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        assert len(triangles(frame)[0]) == 10


class TestPlates:
    def test_ear_clipping_covers_a_concave_polygon_exactly(self):
        outline = np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (2.0, 1.0), (0.0, 3.0)])
        tris = _ear_clip(outline)
        assert len(tris) == 3 and covered(outline, tris) == pytest.approx(8.0)

    def test_either_winding_gives_the_same_cover(self):
        outline = np.array([(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (2.0, 1.0), (0.0, 3.0)])
        assert covered(outline[::-1], _ear_clip(outline[::-1])) == pytest.approx(8.0)

    def test_a_plate_faces_out_on_both_sides_and_is_as_thick_as_asked(self, frame):
        outline = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        plate(frame, 'plate_steel', outline, AXES, (0.0, 0.0, 0.0), 0.04)
        corners, normals = triangles(frame)
        assert corners[:, :, 2].max() == pytest.approx(0.02) and corners[:, :, 2].min() == pytest.approx(-0.02)
        centre = corners.mean(axis=1) - np.array([0.5, 0.5, 0.0])
        assert np.all(np.einsum('ij,ij->i', normals, centre) > 0.0)

    def test_a_bevelled_plate_has_its_full_thickness_only_inside_the_bevel(self, frame):
        outline = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        bevelled_plate(frame, 'plate_steel', 'steel_bright', outline, AXES, (0.0, 0.0, 0.0), 0.04, 0.1)
        corners, normals = triangles(frame)
        points = corners.reshape(-1, 3)
        assert points[:, 2].max() == pytest.approx(0.02)
        assert points[np.abs(points[:, 2]) < 1e-9][:, 0].min() == pytest.approx(0.0)
        flat = points[np.isclose(points[:, 2], 0.02)]
        assert flat[:, 0].min() == pytest.approx(0.1, abs=1e-6) and flat[:, 0].max() == pytest.approx(0.9, abs=1e-6)
        centre = corners.mean(axis=1) - np.array([0.5, 0.5, 0.0])
        assert np.all(np.einsum('ij,ij->i', normals, centre) > 0.0)


class TestBlades:
    def test_a_blade_narrows_to_its_point_and_is_thin(self):
        grid = blade_grid(lambda s: (s * 0.3, 0.0, 0.0), lambda s: 0.01 * (1.0 - s) + 0.001, lambda s: 0.003, 8)
        assert grid.shape == (8, 6, 3)
        width = grid[:, :, 1].max(axis=1) - grid[:, :, 1].min(axis=1)
        assert width[0] == pytest.approx(0.022) and width[-1] == pytest.approx(0.002) and np.all(np.diff(width) < 0)
        assert np.ptp(grid[0, :, 2]) == pytest.approx(0.006)

    def test_the_directions_may_follow_a_curve(self):
        def spine(s: float) -> tuple[float, float, float]:
            return (math.sin(s), 1.0 - math.cos(s), 0.0)

        def normal(s: float) -> tuple[float, float, float]:
            return (-math.sin(s), math.cos(s), 0.0)

        grid = blade_grid(spine, lambda s: 0.02, lambda s: 0.002, 5, flat=normal)
        edge = grid[:, 3] - grid[:, 0]
        for row in range(5):
            tangent = np.array([math.cos(row / 4), math.sin(row / 4), 0.0])
            assert abs(float(np.dot(edge[row], tangent))) < 1e-9
