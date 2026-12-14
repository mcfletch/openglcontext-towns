"""A mesh cut by planes, so that each area of a building has its own share of what one builder drew."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.meshsplit import clipped, wedges
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import EYE, prism


@pytest.fixture
def built(hero_lib):
    """A wide floor round the axis, a box off to one side and an eight-sided stack up the middle."""
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=2.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0))
    frame.quad('floor_worn', (-5.0, 0.0, 5.0), (5.0, 0.0, 5.0), (5.0, 0.0, -5.0), (-5.0, 0.0, -5.0))
    frame.box('oak_dark', np.array([2.0, 0.0, 2.0]), EYE, (1.0, 1.0, 1.0))
    prism(frame, 'stone_blocks', (0.0, 0.0, 0.0), 1.0, 12.0, sides=8, cap=False)
    return mesh.mesh('built')


def area(mesh):
    total = 0.0
    for p in mesh.primitives:
        corners = p.positions[p.triangles]
        total += float(np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()) / 2.0
    return total


def points(mesh):
    return np.concatenate([p.positions for p in mesh.primitives])


class TestAPlaneCut:
    def test_the_two_sides_hold_all_the_surface_between_them(self, built):
        above = clipped(built, [((0.0, 1.0, 0.0), 7.0)])
        below = clipped(built, [((0.0, -1.0, 0.0), -7.0)])
        assert area(above) + area(below) == pytest.approx(area(built), rel=1e-5)

    def test_nothing_is_left_on_the_far_side(self, built):
        assert points(clipped(built, [((0.0, 1.0, 0.0), 7.0)]))[:, 1].min() >= 7.0 - 1e-5
        assert points(clipped(built, [((0.0, -1.0, 0.0), -7.0)]))[:, 1].max() <= 7.0 + 1e-5

    def test_a_primitive_with_nothing_on_that_side_is_left_out_and_the_rest_keep_their_materials(self, built):
        above = clipped(built, [((0.0, 1.0, 0.0), 7.0)])
        assert [p.extras['material'] for p in above.primitives] == ['stone_blocks']
        assert above.materials[above.primitives[0].material]['name'] == 'stone_blocks'

    def test_the_picture_and_the_colour_run_on_across_the_cut(self, built):
        floor = clipped(built, [((1.0, 0.0, 0.0), 0.3)]).primitives[0]
        whole = built.primitives[0]
        # the floor's texture coordinates and colours are linear in its position, so a vertex made at the cut obeys the same rule
        for semantic in ('TEXCOORD_0', 'COLOR_0'):
            basis = np.c_[whole.positions[:, [0, 2]], np.ones(len(whole.positions))]
            rule = np.linalg.lstsq(basis, whole.attributes[semantic], rcond=None)[0]
            assert np.allclose(np.c_[floor.positions[:, [0, 2]], np.ones(len(floor.positions))] @ rule, floor.attributes[semantic], atol=1e-5)

    def test_a_cut_triangle_still_faces_the_way_it_did(self, built):
        for p in clipped(built, [((1.0, 0.0, 0.0), 0.3)]).primitives:
            corners = p.positions[p.triangles]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            stated = p.normals[p.triangles].mean(axis=1)
            assert np.all(np.einsum('ij,ij->i', normals, stated) >= -1e-9)

    def test_no_index_points_past_the_vertices_and_no_vertex_goes_unused(self, built):
        for p in clipped(built, [((1.0, 0.0, 0.0), 0.3)]).primitives:
            assert np.array_equal(np.unique(p.indices), np.arange(p.vertex_count))


class TestWedges:
    ANGLES = tuple(math.radians(a) for a in (-105.0, -35.0, 40.0, 112.0, 176.0))

    def test_the_wedges_hold_all_the_surface_between_them(self, built):
        parts = wedges(built, self.ANGLES)
        assert len(parts) == len(self.ANGLES)
        assert sum(area(part) for part in parts) == pytest.approx(area(built), rel=1e-5)

    def test_each_wedge_lies_between_its_own_pair_of_angles(self, built):
        ordered = sorted(self.ANGLES)
        for k, part in enumerate(wedges(built, self.ANGLES)):
            start = ordered[k]
            span = (ordered[(k + 1) % len(ordered)] - start) % (2.0 * math.pi)
            for p in part.primitives:
                middle = p.positions[p.triangles].mean(axis=1)
                away = np.hypot(middle[:, 0], middle[:, 2]) > 1e-3
                turned = (np.arctan2(middle[away, 0], middle[away, 2]) - start) % (2.0 * math.pi)
                assert np.all((turned <= span + 1e-4) | (turned >= 2.0 * math.pi - 1e-4))

    def test_a_wedge_of_half_a_turn_or_more_is_refused(self, built):
        with pytest.raises(ValueError, match='half a turn'):
            wedges(built, (0.0, math.radians(200.0)))
