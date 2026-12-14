"""Walls built in relief: the stones stand out of the face and the joints sink into it, where the texture shows them."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import arc_gap, niche, reveal, ring_face
from openglcontext_towns.heroes.relief import Relief, relief_wall
from openglcontext_towns.heroes.stonework import stone_relief
from openglcontext_towns.meshbuilder import MeshBuilder


@pytest.fixture
def frame(hero_lib):
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0)
    return Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)


def vertices(frame, material='fieldstone'):
    batch = frame.mesh.chunks[material]
    return np.concatenate(batch.positions), np.concatenate(batch.uvs), np.concatenate(batch.normals)


def corners(frame, material='fieldstone'):
    positions, _uvs, _normals = vertices(frame, material)
    indices = np.concatenate(frame.mesh.chunks[material].indices).reshape(-1, 3)
    return positions[indices]


def face_normals(frame, material='fieldstone'):
    c = corners(frame, material)
    return np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])


def wall(frame, relief=None, **named):
    """A wall 2 m wide and 2 m high in the plane z = 0, facing +z."""
    relief_wall(frame, 'fieldstone', relief or stone_relief(), (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), **named)


class TestAFlatWall:
    def test_the_picture_lies_on_it_as_on_a_wall_without_relief(self, frame):
        wall(frame)
        positions, uvs, _n = vertices(frame)
        tile = frame.mesh.materials['fieldstone'].scale
        assert np.allclose(uvs[:, 0], positions[:, 0] / tile) and np.allclose(uvs[:, 1], -positions[:, 1] / tile)

    def test_stones_stand_out_and_joints_sink(self, frame):
        relief = stone_relief()
        wall(frame)
        z = vertices(frame)[0][:, 2]
        assert z.max() <= relief.proud + 1e-9 and z.min() >= relief.proud - relief.depth - 1e-9
        assert z.max() > 0.005 and z.min() < -0.025 and z.std() > 0.008

    def test_the_edges_stay_in_the_wall_s_plane(self, frame):
        wall(frame)
        p = vertices(frame)[0]
        rim = (np.minimum(p[:, 0], 2.0 - p[:, 0]) < 1e-9) | (np.minimum(p[:, 1], 2.0 - p[:, 1]) < 1e-9)
        assert rim.sum() > 50 and np.allclose(p[rim, 2], 0.0)

    def test_a_joint_is_sunk_where_the_picture_has_it(self, frame):
        heights = np.ones((64, 64))
        heights[:, :32] = 0.0
        relief = Relief(heights)
        wall(frame, relief)
        p = vertices(frame)[0]
        left = (p[:, 0] > 0.3) & (p[:, 0] < 0.7) & (np.abs(p[:, 1] - 1.0) < 0.6)
        right = (p[:, 0] > 1.3) & (p[:, 0] < 1.7) & (np.abs(p[:, 1] - 1.0) < 0.6)
        assert np.allclose(p[left, 2], relief.proud - relief.depth) and np.allclose(p[right, 2], relief.proud)

    def test_it_faces_the_front_and_is_shaded_by_its_normal_map(self, frame):
        wall(frame)
        assert np.all(face_normals(frame)[:, 2] > 0)
        assert np.allclose(vertices(frame)[2], (0.0, 0.0, 1.0))

    def test_a_hole_is_left_open_with_a_flat_rim(self, frame):
        wall(frame, holes=[(0.8, 0.5, 1.2, 1.5)])
        middles = corners(frame).mean(axis=1)
        inside = (middles[:, 0] > 0.8) & (middles[:, 0] < 1.2) & (middles[:, 1] > 0.5) & (middles[:, 1] < 1.5)
        assert not inside.any()
        p = vertices(frame)[0]
        rim = (np.abs(p[:, 0] - 0.8) < 1e-9) & (p[:, 1] >= 0.5) & (p[:, 1] <= 1.5)
        assert rim.sum() > 5 and np.allclose(p[rim, 2], 0.0)

    def test_a_square_metre_costs_under_five_hundred_triangles(self, frame):
        wall(frame)
        assert 250 * 4 < len(corners(frame)) < 500 * 4


class TestARoundWall:
    def build(self, frame, gaps=()):
        ring_face(frame, 'fieldstone', 5.0, 5.0, 0.0, 3.0, gaps, outward=False, a0=0.0, a1=1.0, step=math.radians(3.0), relief=stone_relief())
        p = vertices(frame)[0]
        return p, np.hypot(p[:, 0], p[:, 2]), np.arctan2(p[:, 0], p[:, 2])

    def test_the_stones_stand_into_the_room(self, frame):
        relief = stone_relief()
        _p, radius, _a = self.build(frame)
        assert radius.min() >= 5.0 - relief.proud - 1e-9 and radius.max() <= 5.0 + relief.depth - relief.proud + 1e-9
        assert radius.std() > 0.008

    def test_its_four_edges_stay_on_the_circle(self, frame):
        p, radius, angle = self.build(frame)
        rim = (p[:, 1] < 1e-9) | (p[:, 1] > 3.0 - 1e-9) | (angle < 1e-9) | (angle > 1.0 - 1e-9)
        assert rim.sum() > 100 and np.allclose(radius[rim], 5.0)

    def test_the_rim_of_a_gap_stays_on_the_circle(self, frame):
        gap = arc_gap(0.5, 1.0, 5.0, 1.0, 2.0)
        p, radius, angle = self.build(frame, [gap])
        jamb = (np.abs(angle - gap.a0) < 1e-9) & (p[:, 1] >= 1.0 - 1e-9) & (p[:, 1] <= 2.0 + 1e-9)
        head = (np.abs(p[:, 1] - 2.0) < 1e-9) & (angle >= gap.a0 - 1e-9) & (angle <= gap.a1 + 1e-9)
        assert jamb.sum() > 5 and head.sum() > 5
        assert np.allclose(radius[jamb], 5.0) and np.allclose(radius[head], 5.0)

    def test_it_has_no_cracks_between_its_columns(self, frame):
        p, _radius, angle = self.build(frame)
        # vertices that share an angle and a height are one point, whichever column drew them
        keys = np.round(np.stack([angle, p[:, 1]], axis=1), 6)
        _unique, group = np.unique(keys, axis=0, return_inverse=True)
        for column in range(3):
            low = np.full(group.max() + 1, np.inf)
            high = np.full(group.max() + 1, -np.inf)
            np.minimum.at(low, group, p[:, column])
            np.maximum.at(high, group, p[:, column])
            assert np.max(high - low) < 1e-6

    def test_the_picture_follows_the_arc(self, frame):
        p, _radius, angle = self.build(frame)
        uvs = vertices(frame)[1]
        tile = frame.mesh.materials['fieldstone'].scale
        assert np.allclose(uvs[:, 0], -angle * 5.0 / tile) and np.allclose(uvs[:, 1], -p[:, 1] / tile)


class TestAPassage:
    def test_its_cheeks_are_in_relief_and_still_face_into_it(self, frame):
        reveal(frame, 'fieldstone', arc_gap(0.0, 1.5, 12.0, 0.0, 2.3), 12.0, arc_gap(0.0, 1.5, 9.5, 0.0, 2.3), 9.5, relief=stone_relief())
        middles = corners(frame).mean(axis=1)
        cheek = np.abs(np.abs(middles[:, 0]) - 0.75) < 0.1
        assert cheek.sum() > 1000 and np.std(np.abs(middles[cheek, 0])) > 0.008
        toward = np.array([0.0, 1.15, 10.75]) - middles
        assert np.mean(np.einsum('ij,ij->i', face_normals(frame), toward) > 0) > 0.98


class TestANiche:
    def test_the_sides_and_back_are_in_relief_and_the_floor_is_flat(self, frame):
        niche(frame, 0.0, 9.0, 2.0, 1.7, 0.0, 2.2, side='fieldstone', back='fieldstone', floor='floor_worn', ceiling='oak_dark',
              slit=(0.6, 0.8, 2.0), relief=stone_relief())
        p = vertices(frame)[0]
        left = np.abs(p[:, 0] + 1.0) < 0.08
        assert p[left, 0].std() > 0.008
        back = p[:, 2] > 10.6
        assert p[back, 2].std() > 0.005
        assert len(corners(frame, 'floor_worn')) == 2
        # every face looks into the recess
        toward = np.array([0.0, 1.1, 9.85]) - corners(frame).mean(axis=1)
        assert np.mean(np.einsum('ij,ij->i', face_normals(frame), toward) > 0) > 0.98

    def test_the_slit_through_the_back_stays_open(self, frame):
        niche(frame, 0.0, 9.0, 2.0, 1.7, 0.0, 2.2, side='fieldstone', back='fieldstone', floor='floor_worn', ceiling='oak_dark',
              slit=(0.6, 0.8, 2.0), relief=stone_relief())
        middles = corners(frame).mean(axis=1)
        through = (np.abs(middles[:, 0]) < 0.29) & (middles[:, 1] > 0.81) & (middles[:, 1] < 1.99) & (middles[:, 2] > 10.5)
        assert not through.any()
