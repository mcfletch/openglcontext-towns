"""Round walls, their gaps, reveals, stairs and niches: the faces have the area and the facing they should."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import (
    Gap,
    arc_gap,
    loop_wall,
    niche,
    polar,
    reveal,
    revolve,
    ring_face,
    ring_floor,
    rounded_loop,
    stair_arc,
)
from openglcontext_towns.meshbuilder import MeshBuilder


@pytest.fixture
def frame(hero_lib):
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0)
    return Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)


def triangles(frame, material):
    """The corner positions and the face normals of every triangle of ``material``, from the winding."""
    batch = frame.mesh.chunks[material]
    positions = np.concatenate(batch.positions)
    indices = np.concatenate(batch.indices).reshape(-1, 3)
    corners = positions[indices]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return corners, normals


def area(frame, material):
    _corners, normals = triangles(frame, material)
    return float(np.linalg.norm(normals, axis=1).sum() / 2.0)


class TestRingFace:
    def test_a_whole_face_has_the_area_of_the_cylinder(self, frame):
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, step=math.radians(1.0))
        assert area(frame, 'fieldstone') == pytest.approx(2 * math.pi * 5.0 * 4.0, rel=0.01)

    def test_a_gap_takes_its_area_out(self, frame):
        gap = Gap(math.radians(10), math.radians(30), 1.0, 3.0)
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, [gap], step=math.radians(1.0))
        expected = 2 * math.pi * 5.0 * 4.0 - math.radians(20) * 5.0 * 2.0
        assert area(frame, 'fieldstone') == pytest.approx(expected, rel=0.01)

    def test_a_gap_across_the_angle_zero_takes_out_both_halves(self, frame):
        gap = Gap(-math.radians(10), math.radians(10), 1.0, 3.0)
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, [gap], step=math.radians(1.0))
        expected = 2 * math.pi * 5.0 * 4.0 - math.radians(20) * 5.0 * 2.0
        assert area(frame, 'fieldstone') == pytest.approx(expected, rel=0.01)

    def test_a_gap_reaching_past_a_full_turn_takes_out_the_start_of_the_ring(self, frame):
        gap = Gap(math.tau - math.radians(5), math.tau + math.radians(15), 1.0, 3.0)
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, [gap], step=math.radians(1.0))
        expected = 2 * math.pi * 5.0 * 4.0 - math.radians(20) * 5.0 * 2.0
        assert area(frame, 'fieldstone') == pytest.approx(expected, rel=0.01)

    def test_an_outside_face_looks_away_from_the_axis(self, frame):
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, step=math.radians(10))
        corners, normals = triangles(frame, 'fieldstone')
        centres = corners.mean(axis=1)
        assert np.all(np.einsum('ij,ij->i', normals, centres * np.array([1, 0, 1])) > 0)

    def test_an_inside_face_looks_toward_the_axis(self, frame):
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, outward=False, step=math.radians(10))
        corners, normals = triangles(frame, 'fieldstone')
        centres = corners.mean(axis=1)
        assert np.all(np.einsum('ij,ij->i', normals, centres * np.array([1, 0, 1])) < 0)

    def test_a_broken_top_follows_the_function(self, frame):
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 4.0, a0=0.0, a1=math.radians(40), step=math.radians(2), top=lambda a: 2.0 + a)
        corners, _ = triangles(frame, 'fieldstone')
        assert corners[..., 1].max() == pytest.approx(2.0 + math.radians(40), abs=0.02)

    def test_the_face_leans_in_where_the_radius_falls(self, frame):
        ring_face(frame, 'fieldstone', 6.0, 5.0, 0.0, 4.0, step=math.radians(10))
        corners, _ = triangles(frame, 'fieldstone')
        radius = np.hypot(corners[..., 0], corners[..., 2])
        assert radius[corners[..., 1] < 0.01].min() == pytest.approx(6.0, abs=0.05)
        assert radius[corners[..., 1] > 3.99].max() == pytest.approx(5.0, abs=0.05)

    def test_an_arc_gap_has_the_chord_asked_for(self):
        gap = arc_gap(0.0, 1.7, 10.0, 0.0, 2.0)
        chord = 2 * 10.0 * math.sin((gap.a1 - gap.a0) / 2)
        assert chord == pytest.approx(1.7)


class TestReveal:
    def test_the_faces_look_into_the_opening(self, frame):
        outer, inner = arc_gap(0.0, 1.0, 10.0, 0.0, 2.0), arc_gap(0.0, 1.0, 8.0, 0.0, 2.0)
        reveal(frame, 'stone_warm', outer, 10.0, inner, 8.0)
        corners, normals = triangles(frame, 'stone_warm')
        centre = np.array([0.0, 1.0, 9.0])
        inward = centre - corners.mean(axis=1)
        inward[:, 2] = 0.0
        facing = np.einsum('ij,ij->i', normals, inward)
        assert np.all(facing >= -1e-9) and np.any(facing > 0)


class TestStairs:
    def test_the_last_tread_is_at_the_height_asked_for(self, frame):
        stair_arc(frame, 'floor_worn', 'oak_mid', 'oak_dark', 7.0, 8.5, 0.0, math.radians(40), 0.0, 2.9, 17, solid_from=0.0)
        corners, normals = triangles(frame, 'floor_worn')
        up = normals[:, 1] > 0
        assert corners[up][..., 1].max() == pytest.approx(2.9, abs=1e-6)

    def test_every_tread_faces_up_and_every_riser_faces_the_way_down(self, frame):
        stair_arc(frame, 'floor_worn', 'oak_mid', 'oak_dark', 7.0, 8.5, 0.0, math.radians(40), 0.0, 2.9, 17)
        _c, treads = triangles(frame, 'floor_worn')
        assert np.all(treads[:, 1] > 0)
        corners, risers = triangles(frame, 'oak_mid')
        assert np.all(np.abs(risers[:, 1]) < 1e-9)
        # a riser looks back along the way down: toward decreasing angle
        centres = corners.mean(axis=1)
        around = np.stack([np.cos(np.arctan2(centres[:, 0], centres[:, 2])), np.zeros(len(centres)), -np.sin(np.arctan2(centres[:, 0], centres[:, 2]))], axis=1)
        assert np.all(np.einsum('ij,ij->i', risers, around) < 0)


class TestFloorsAndLoops:
    def test_a_floor_ring_has_the_area_of_the_ring_and_faces_up(self, frame):
        ring_floor(frame, 'floor_worn', 2.0, 5.0, 1.0, step=math.radians(2))
        corners, normals = triangles(frame, 'floor_worn')
        assert np.all(normals[:, 1] > 0)
        assert area(frame, 'floor_worn') == pytest.approx(math.pi * (25 - 4), rel=0.01)

    def test_a_floor_ring_facing_down_looks_down(self, frame):
        ring_floor(frame, 'floor_worn', 2.0, 5.0, 1.0, up=False)
        _c, normals = triangles(frame, 'floor_worn')
        assert np.all(normals[:, 1] < 0)

    def test_a_rounded_loop_is_a_closed_outline_within_its_box(self):
        loop = rounded_loop(5.0, 4.0, 2.0)
        assert max(x for x, _ in loop) == pytest.approx(5.0) and max(z for _, z in loop) == pytest.approx(4.0)

    def test_a_loop_wall_faces_away_from_the_inside_of_the_loop(self, frame):
        loop_wall(frame, 'oak_dark', rounded_loop(5.0, 4.0, 2.0), 0.0, 1.0)
        corners, normals = triangles(frame, 'oak_dark')
        centres = corners.mean(axis=1) * np.array([1, 0, 1])
        assert np.all(np.einsum('ij,ij->i', normals, centres) > 0)

    def test_a_loop_wall_leaves_out_what_skip_says(self, frame):
        loop = rounded_loop(5.0, 4.0, 2.0)
        loop_wall(frame, 'oak_dark', loop, 0.0, 1.0, skip=lambda x, z: x > 0)
        corners, _ = triangles(frame, 'oak_dark')
        assert corners[..., 0].max() < 5.0


class TestNicheAndRevolve:
    def test_a_niche_looks_into_itself(self, frame):
        niche(frame, 0.0, 9.0, 2.0, 1.7, 0.0, 2.2, side='fieldstone', back='fieldstone', floor='floor_worn', ceiling='oak_dark')
        corners, normals = triangles(frame, 'fieldstone')
        inside = np.array([0.0, 1.1, 9.85])
        toward = inside - corners.mean(axis=1)
        assert np.all(np.einsum('ij,ij->i', normals, toward) > 0)
        _c, floor = triangles(frame, 'floor_worn')
        assert np.all(floor[:, 1] > 0)
        _c, ceiling = triangles(frame, 'oak_dark')
        assert np.all(ceiling[:, 1] < 0)

    def test_a_cone_faces_up_and_out(self, frame):
        revolve(frame, 'roof_slate', [(10.0, 0.0), (1.0, 8.0)], step=math.radians(10))
        corners, normals = triangles(frame, 'roof_slate')
        radial = corners.mean(axis=1) * np.array([1, 0, 1])
        assert np.all(normals[:, 1] > 0) and np.all(np.einsum('ij,ij->i', normals, radial) > 0)

    def test_polar_puts_angle_zero_on_plus_z_and_a_quarter_turn_on_plus_x(self):
        assert np.allclose(polar(3.0, 0.0, 1.0), (0.0, 1.0, 3.0))
        assert np.allclose(polar(3.0, math.pi / 2, 0.0), (3.0, 0.0, 0.0), atol=1e-9)
