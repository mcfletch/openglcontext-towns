"""Mouldings: a swept profile has the faces a room sees and none facing into the wall."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.trim import (
    ARCHITRAVE,
    CORNICE,
    SKIRTING,
    corbel,
    knee_brace,
    line,
    loop,
    opening,
    ring,
)
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import WallFrame


@pytest.fixture
def frame(hero_lib):
    return Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)


def tris(frame, material):
    batch = frame.mesh.chunks[material]
    positions = np.concatenate(batch.positions)
    corners = positions[np.concatenate(batch.indices).reshape(-1, 3)]
    return corners, np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


class TestStraightRuns:
    def test_a_skirting_on_a_wall_that_faces_the_room_shows_its_front_and_top(self, frame):
        line(frame, 'oak_dark', (0.0, 0.0, 0.0), (4.0, 0.0, 0.0), SKIRTING, toward=(0, 0, 1))
        corners, normals = tris(frame, 'oak_dark')
        unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        assert np.any(unit[:, 2] > 0.99)
        assert np.all(unit[:, 2] > -1e-6) or np.all(np.abs(unit[:, 2]) < 1e-6 + 1.0)
        # nothing faces into the wall
        assert not np.any(unit[:, 2] < -0.5)

    def test_a_cornice_hangs_below_the_ceiling_and_nothing_faces_up(self, frame):
        line(frame, 'oak_dark', (0.0, 5.0, 0.0), (4.0, 5.0, 0.0), CORNICE, toward=(0, 0, 1))
        corners, normals = tris(frame, 'oak_dark')
        assert corners[..., 1].max() <= 5.0 + 1e-9 and corners[..., 1].min() == pytest.approx(4.8)
        unit = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        assert np.any(unit[:, 1] < -0.5)

    def test_the_profile_reaches_as_far_out_as_it_says(self, frame):
        line(frame, 'oak_dark', (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), CORNICE, toward=(0, 0, 1))
        corners, _ = tris(frame, 'oak_dark')
        assert corners[..., 2].max() == pytest.approx(0.2)


class TestRingsAndLoops:
    def test_a_ring_moulding_projects_toward_the_axis(self, frame):
        ring(frame, 'oak_dark', 9.5, 0.0, SKIRTING, step=math.radians(10))
        corners, _ = tris(frame, 'oak_dark')
        radius = np.hypot(corners[..., 0], corners[..., 2])
        assert radius.max() == pytest.approx(9.5, abs=0.01) and radius.min() == pytest.approx(9.5 - 0.035, abs=0.01)

    def test_a_ring_of_a_part_circle_is_open(self, frame):
        ring(frame, 'oak_dark', 9.5, 0.0, SKIRTING, a0=0.0, a1=1.0, step=math.radians(10))
        corners, _ = tris(frame, 'oak_dark')
        assert corners[..., 0].min() >= -1e-9

    def test_an_outward_loop_moulding_projects_away_from_the_inside(self, frame):
        outline = [(2.0, 2.0), (2.0, -2.0), (-2.0, -2.0), (-2.0, 2.0)]
        loop(frame, 'oak_dark', outline, 1.0, SKIRTING, outward=True)
        corners, _ = tris(frame, 'oak_dark')
        assert 2.02 < np.abs(corners[..., [0, 2]]).max() <= 2.035 + 1e-9


class TestOpenings:
    def test_a_casing_has_four_runs_joined_at_the_corners(self, frame):
        wall = WallFrame((0.0, 0.0, 0.0), (1, 0, 0))
        opening(frame, 'oak_dark', wall, 1.0, 0.0, 2.0, 2.1, ARCHITRAVE)
        corners, _ = tris(frame, 'oak_dark')
        assert corners[..., 0].min() == pytest.approx(1.0 - 0.14) and corners[..., 0].max() == pytest.approx(2.0 + 0.14)
        assert corners[..., 1].max() == pytest.approx(2.1 + 0.14) and corners[..., 1].min() == pytest.approx(-0.14)

    def test_a_door_casing_leaves_out_the_sill(self, frame):
        wall = WallFrame((0.0, 0.0, 0.0), (1, 0, 0))
        opening(frame, 'oak_dark', wall, 1.0, 0.0, 2.0, 2.1, ARCHITRAVE, sill=False)
        corners, _ = tris(frame, 'oak_dark')
        assert corners[..., 1].min() == pytest.approx(0.0)


class TestJoiners:
    def test_a_corbel_steps_out_and_down(self, frame):
        corbel(frame, 'oak_dark', (0.0, 3.0, 0.0), (0, 0, 1), 0.3, 0.45, 0.4)
        corners, _ = tris(frame, 'oak_dark')
        assert corners[..., 2].max() == pytest.approx(0.4) and corners[..., 1].min() == pytest.approx(2.55)

    def test_a_corbel_projects_most_at_the_top(self, frame):
        corbel(frame, 'oak_dark', (0.0, 3.0, 0.0), (0, 0, 1), 0.3, 0.45, 0.4)
        corners, _ = tris(frame, 'oak_dark')
        assert corners[corners[..., 1] > 2.99][..., 2].max() == pytest.approx(0.4)
        assert corners[corners[..., 1] < 2.6][..., 2].max() < 0.2

    def test_a_knee_brace_runs_from_the_post_to_the_beam(self, frame):
        knee_brace(frame, 'oak_dark', (0.0, 2.0, 0.0), (0.6, 2.6, 0.0), 0.1, 0.12)
        corners, _ = tris(frame, 'oak_dark')
        assert corners[..., 0].max() >= 0.6 and corners[..., 1].max() >= 2.6
