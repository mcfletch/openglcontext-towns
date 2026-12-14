"""The shape helpers of the trades' props: faces wind outward and shapes land where they are put."""
import numpy as np
import pytest

from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.trades.shapes import (
    arc,
    blob,
    frames_along,
    parametric,
    ring,
    smooth_path,
    tube,
)
from openglcontext_towns.rng import Stream


def triangles(model, level=0):
    """The corners of every triangle of a model (n, 3, 3), wound as the index buffer says, and the normals the vertices carry."""
    corners, normals = [], []
    for primitive in model.levels[level].primitives:
        p = np.asarray(primitive.positions)
        n = np.asarray(primitive.attributes['NORMAL'])
        i = np.asarray(primitive.indices).reshape(-1, 3)
        corners.append(p[i])
        normals.append(n[i].mean(axis=1))
    return np.concatenate(corners), np.concatenate(normals)


def faces_out_of(model, centre_of):
    """Whether every triangle's geometric normal points away from the point ``centre_of(corners)`` gives for it."""
    corners, _ = triangles(model)
    geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return np.einsum('ij,ij->i', geometric, corners.mean(axis=1) - centre_of(corners)) > 0.0


class TestBlob:
    def test_every_face_looks_away_from_the_middle(self, hero_lib):
        model = build_model(hero_lib, 'b', lambda f: blob(f, 'loaf', (0.0, 0.1, 0.0), (0.12, 0.08, 0.2), stream=Stream('b'), lump=0.1, columns=12, rows=8))
        assert faces_out_of(model, lambda c: np.array([0.0, 0.1, 0.0])).all()

    def test_it_fills_its_radii(self, hero_lib):
        model = build_model(hero_lib, 'b', lambda f: blob(f, 'loaf', (0.0, 0.1, 0.0), (0.12, 0.08, 0.2), columns=16, rows=10))
        low, high = model.bounds()
        assert np.allclose(high - low, (0.24, 0.16, 0.4), atol=0.01) and low[1] == pytest.approx(0.02, abs=1e-3)

    def test_a_flat_base_sits_on_its_surface(self, hero_lib):
        model = build_model(hero_lib, 'b', lambda f: blob(f, 'loaf', (0.0, 0.05, 0.0), (0.1, 0.05, 0.1), flat=0.3))
        corners, _ = triangles(model)
        assert corners[..., 1].min() >= 0.0 + 0.05 - 0.05 * 0.6 - 1e-6

    def test_the_same_stream_gives_the_same_lumps(self, hero_lib):
        def make():
            return build_model(hero_lib, 'b', lambda f: blob(f, 'loaf', (0, 0, 0), (0.1, 0.1, 0.1), stream=Stream('b', 4), lump=0.2)).levels[0].primitives[0].positions

        assert np.array_equal(np.asarray(make()), np.asarray(make()))

    def test_a_lumpy_blob_differs_from_a_smooth_one(self, hero_lib):
        smooth = build_model(hero_lib, 'b', lambda f: blob(f, 'loaf', (0, 0, 0), (0.1, 0.1, 0.1))).levels[0].primitives[0].positions
        lumpy = build_model(hero_lib, 'b', lambda f: blob(f, 'loaf', (0, 0, 0), (0.1, 0.1, 0.1), stream=Stream('b'), lump=0.2)).levels[0].primitives[0].positions
        assert not np.allclose(np.asarray(smooth), np.asarray(lumpy))


class TestParametric:
    def test_a_pole_makes_triangles_not_degenerate_quads(self, hero_lib):
        def cone(f):
            parametric(f, 'loaf', lambda u, v: np.array([np.cos(2 * np.pi * u) * 0.1 * (1 - v), v * 0.2, np.sin(2 * np.pi * u) * 0.1 * (1 - v)]), 8, 2, centre=(0, 0.1, 0))

        corners, _ = triangles(build_model(hero_lib, 'c', cone))
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        assert (area > 1e-9).all()

    def test_an_open_surface_faces_the_way_wanted(self, hero_lib):
        def sheet(f):
            parametric(f, 'loaf', lambda u, v: np.array([u, 0.0, v]), 3, 3, closed=False, want=lambda centroid, normal: np.array([0.0, 1.0, 0.0]))

        corners, _ = triangles(build_model(hero_lib, 's', sheet))
        geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert (geometric[:, 1] > 0).all()


class TestTube:
    PATH = [(0.0, 0.0, 0.0), (0.0, 0.2, 0.0), (0.1, 0.3, 0.0), (0.2, 0.3, 0.0)]

    def test_every_face_looks_away_from_the_axis(self, hero_lib):
        model = build_model(hero_lib, 't', lambda f: tube(f, 'iron', self.PATH, 0.02, 8, caps=False))
        corners, _ = triangles(model)
        geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        path = np.asarray(self.PATH)
        nearest = np.array([path[np.argmin(np.linalg.norm(path - c, axis=1))] for c in corners.mean(axis=1)])
        assert (np.einsum('ij,ij->i', geometric, corners.mean(axis=1) - nearest) > 0).all()

    def test_it_is_as_thick_as_its_radius(self, hero_lib):
        low, high = build_model(hero_lib, 't', lambda f: tube(f, 'iron', [(0, 0, 0), (0, 0.5, 0)], 0.03, 8)).bounds()
        assert high[0] - low[0] == pytest.approx(0.06, abs=0.002)

    def test_capped_ends_close_it(self, hero_lib):
        open_ends = build_model(hero_lib, 't', lambda f: tube(f, 'iron', self.PATH, 0.02, 6, caps=False)).triangles()
        closed = build_model(hero_lib, 't', lambda f: tube(f, 'iron', self.PATH, 0.02, 6, caps=True)).triangles()
        assert closed == open_ends + 8

    def test_a_radius_for_each_point_tapers_it(self, hero_lib):
        low, high = build_model(hero_lib, 't', lambda f: tube(f, 'iron', [(0, 0, 0), (0, 0.2, 0), (0, 0.4, 0)], [0.04, 0.02, 0.005], 8)).bounds()
        assert high[0] - low[0] == pytest.approx(0.08, abs=0.003)

    def test_a_closed_tube_has_no_ends(self, hero_lib):
        model = build_model(hero_lib, 'r', lambda f: ring(f, 'iron', (0.0, 0.2, 0.0), 0.1, 0.01, axis='z', sides=6, segments=12))
        low, high = model.bounds()
        assert model.triangles() == 12 * 6 * 2 and high[0] - low[0] == pytest.approx(0.22, abs=0.01) and high[2] - low[2] == pytest.approx(0.0173, abs=0.001)


def test_frames_are_perpendicular_unit_vectors():
    for t, side, normal in frames_along([(0, 0, 0), (0, 1, 0), (1, 2, 0), (2, 2, 1), (2, 2, 2)]):
        assert np.allclose([np.linalg.norm(v) for v in (t, side, normal)], 1.0)
        assert abs(np.dot(t, side)) < 1e-9 and abs(np.dot(t, normal)) < 1e-9 and abs(np.dot(side, normal)) < 1e-9


def test_a_frame_survives_a_path_along_the_up_direction():
    frames = frames_along([(0, 0, 0), (0, 1, 0), (0, 2, 0)])
    assert all(np.isfinite(v).all() for frame in frames for v in frame)


def test_a_smooth_path_passes_through_its_points():
    points = [(0, 0, 0), (1, 0.5, 0), (2, 0, 0), (3, 1, 0)]
    out = smooth_path(points, 5)
    for p in points:
        assert min(np.linalg.norm(o - np.asarray(p)) for o in out) < 1e-9
    assert len(out) == 5 * 3 + 1


@pytest.mark.parametrize(('plane', 'axis'), [('xy', 2), ('xz', 1), ('yz', 0)])
def test_an_arc_stays_in_its_plane(plane, axis):
    points = np.asarray(arc((1.0, 2.0, 3.0), 0.5, 0.0, np.pi, 6, plane=plane, depth=0.25))
    assert np.allclose(points[:, axis], (1.0, 2.0, 3.0)[axis] + 0.25) and np.allclose(np.linalg.norm(np.delete(points - (1.0, 2.0, 3.0), axis, 1), axis=1), 0.5, atol=0.3)


class TestLathe:
    POT = [(0.0, 0.0), (0.06, 0.0), (0.09, 0.08), (0.06, 0.16), (0.05, 0.16), (0.05, 0.14), (0.0, 0.14)]

    def test_every_face_looks_away_from_the_surface_it_bounds(self, hero_lib):
        from openglcontext_towns.heroes.trades.shapes import lathe
        model = build_model(hero_lib, 'p', lambda f: lathe(f, 'iron', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.09, 0.08), (0.06, 0.16), (0.0, 0.16)], 12))
        corners, _ = triangles(model)
        geometric = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert (np.einsum('ij,ij->i', geometric, corners.mean(axis=1) - np.array([0.0, 0.08, 0.0])) > 0).all()

    def test_it_is_as_wide_and_tall_as_its_profile(self, hero_lib):
        from openglcontext_towns.heroes.trades.shapes import lathe
        low, high = build_model(hero_lib, 'p', lambda f: lathe(f, 'iron', (0.0, 0.0, 0.0), self.POT, 16)).bounds()
        assert high[1] == pytest.approx(0.16, abs=1e-6) and low[1] == pytest.approx(0.0, abs=1e-6) and high[0] - low[0] == pytest.approx(0.18, abs=0.01)

    def test_a_rim_keeps_its_edge_and_a_belly_is_smooth(self, hero_lib):
        from openglcontext_towns.heroes.trades.shapes import lathe
        model = build_model(hero_lib, 'p', lambda f: lathe(f, 'iron', (0.0, 0.0, 0.0), self.POT, 16))
        normals = np.concatenate([np.asarray(p.attributes['NORMAL']) for p in model.levels[0].primitives])
        positions = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives])
        # on the lip, at the top of the wall, the normals of the outer wall and the rim's top face are both present
        lip = np.isclose(positions[:, 1], 0.16, atol=1e-4) & np.isclose(np.hypot(positions[:, 0], positions[:, 2]), 0.06, atol=1e-4)
        assert lip.sum() >= 32 and normals[lip][:, 1].max() > 0.9 and normals[lip][:, 1].min() < 0.6

    def test_materials_change_where_the_profile_says(self, hero_lib):
        from openglcontext_towns.heroes.trades.shapes import lathe
        model = build_model(hero_lib, 'p', lambda f: lathe(f, 'iron', (0.0, 0.0, 0.0), [(0.05, 0.0), (0.05, 0.1), (0.04, 0.1)], 8, materials=['oak_mid', 'iron']))
        assert {p.extras['material'] for p in model.levels[0].primitives} == {'oak_mid', 'iron'}

    def test_a_profile_arc_is_a_dome(self):
        from openglcontext_towns.heroes.trades.shapes import profile_arc
        arc_points = profile_arc(0.5, 0.3, 0.0, np.pi / 2, 6, y0=0.1)
        assert arc_points[0] == pytest.approx((0.5, 0.1)) and arc_points[-1] == pytest.approx((0.0, 0.4), abs=1e-9)
