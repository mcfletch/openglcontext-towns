"""Roofs grown from outlines: each face is where one edge's plane is lowest."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.roofs import EdgePlane, build_roof, gable_profile, rectangle_roof


def frame_for(library) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)


RECT = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 6.0], [0.0, 6.0]])


def test_a_hip_roof_over_a_rectangle_has_four_faces_and_the_ridge_a_half_span_up(library) -> None:
    mesh, frame = frame_for(library)
    tanp = math.tan(math.radians(45.0))
    roof = build_roof(frame, RECT, [EdgePlane(tanp)] * 4, 3.0, tile='roof_tile_red', edge_material='oak_dark')
    assert len(roof.faces) == 4
    assert roof.ridge == pytest.approx(3.0 * tanp, abs=1e-6)
    for _edge, pts in roof.faces:
        assert float(np.cross(pts[1] - pts[0], pts[2] - pts[1])[1]) > 0  # every face looks up


def test_a_gable_roof_has_two_faces_and_meets_its_walls_along_the_profile(library) -> None:
    mesh, frame = frame_for(library)
    planes = [EdgePlane(1.0), None, EdgePlane(1.0), None]
    roof = build_roof(frame, RECT, planes, 0.0, tile='roof_tile_red', edge_material='oak_dark')
    assert len(roof.faces) == 2
    points, heights = gable_profile(RECT, planes, 1)
    assert heights.max() == pytest.approx(3.0, abs=0.01)
    assert heights[0] == pytest.approx(0.0, abs=1e-6) and heights[-1] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(heights[: len(heights) // 2 + 1]) >= -1e-9)  # rising to the middle


def test_faces_cover_the_outline_once(library) -> None:
    mesh, frame = frame_for(library)
    roof = build_roof(frame, RECT, [EdgePlane(1.0)] * 4, 0.0, tile='roof_tile_red', edge_material='oak_dark')
    area = 0.0
    for _e, pts in roof.faces:
        xz = pts[:, [0, 2]]
        area += 0.5 * abs(float(np.sum(xz[:, 0] * np.roll(xz[:, 1], -1) - np.roll(xz[:, 0], -1) * xz[:, 1])))
    assert area == pytest.approx(60.0, abs=1e-6)


def test_an_irregular_outline_gets_a_roof_no_higher_than_its_inscribed_half_width(library) -> None:
    mesh, frame = frame_for(library)
    trapezoid = np.array([[0.0, 0.0], [12.0, 0.0], [10.0, 7.0], [1.0, 6.0]])
    roof = build_roof(frame, trapezoid, [EdgePlane(1.0)] * 4, 0.0, tile='roof_tile_red', edge_material='oak_dark')
    assert 2.0 < roof.ridge < 3.6
    assert len(roof.faces) >= 3


@pytest.mark.parametrize('kind', ['half_hip', 'gambrel'])
def test_rectangle_roofs_close_with_gable_walls_and_stay_over_the_house(library, kind: str) -> None:
    mesh, frame = frame_for(library)
    roof = rectangle_roof(frame, x0=0.0, x1=9.0, z_back=-6.0, z_front=0.0, y_plate=5.0, over=0.45, gable_over=0.3, pitch=45.0,
                          kind=kind, tile='roof_tile_red', edge_material='oak_dark', wall_material='plaster_cream')
    positions = np.concatenate([p.positions for p in mesh.mesh().primitives])
    assert 5.0 < positions[:, 1].max() < 5.0 + 6.0
    assert positions[:, 0].min() >= -0.31 and positions[:, 0].max() <= 9.31
    assert 'plaster_cream' in {p.extras['material'] for p in mesh.mesh().primitives}
    assert roof.ridge > 2.0


def test_a_half_hip_has_no_fascia_where_the_roof_is_not(library) -> None:
    """The little gable of a half-hip ends in the knee of the roof; along the rest of the end wall the hip slopes away below it, and a board
    at the knee's height there would stand clear of the roof for the whole depth of the house."""
    mesh, frame = frame_for(library)
    rectangle_roof(frame, x0=0.0, x1=9.0, z_back=-6.0, z_front=0.0, y_plate=5.0, over=0.45, gable_over=0.3, pitch=45.0, kind='half_hip',
                   tile='roof_tile_red', edge_material='oak_dark', wall_material='plaster_cream')
    board = np.concatenate([p.positions for p in mesh.mesh().primitives if p.extras['material'] == 'oak_dark'])
    high = board[board[:, 1] > 5.0 + 1.0]
    assert len(high) > 0
    assert float(high[:, 2].max() - high[:, 2].min()) < 0.5 * 6.9


def test_a_gambrel_is_steep_below_and_shallow_above(library) -> None:
    mesh, frame = frame_for(library)
    planes = [EdgePlane(2.7), None, EdgePlane(2.7), None]
    points, heights = gable_profile(RECT, planes, 1, knee=(1.2, 0.4))
    mid = len(heights) // 2
    steep = (heights[2] - heights[1]) / (np.linalg.norm(points[2] - points[1]))
    shallow = (heights[mid] - heights[mid - 1]) / (np.linalg.norm(points[mid] - points[mid - 1]))
    assert steep > 2.0 and shallow < 0.6


@pytest.mark.parametrize('ridge_axis', ['x', 'z'])
def test_every_face_of_a_hip_roof_faces_up_and_out(library, ridge_axis: str) -> None:
    from openglcontext_towns.frame import Frame
    from openglcontext_towns.meshbuilder import MeshBuilder
    from openglcontext_towns.parts import gable_roof
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    gable_roof(frame, tile='roof_tile_red', edge='roof_edge', x0=0.0, x1=8.0, z_back=-5.0, z_front=0.0, y_eave=3.0,
               ridge_axis=ridge_axis, pitch=30.0, hip=True)
    arrays = mesh.chunks['roof_tile_red'].arrays()
    triangles = arrays['positions'][arrays['indices'].reshape(-1, 3)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert (normals[:, 1] >= 0).all() and (normals[:, 1] > 1e-9).sum() >= 4
    # the slopes together cover the plan of the roof, less its overhang
    assert 0.5 * normals[:, 1].sum() >= 8.0 * 5.0


@pytest.mark.parametrize('span', [1.4, 5.0])
def test_a_ridge_cap_lies_close_over_the_tiles_whatever_the_span(library, span: float) -> None:
    from openglcontext_towns.parts import gable_roof
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    over, pitch = 0.3, 30.0
    gable_roof(frame, tile='roof_tile_red', edge='roof_edge', x0=0.0, x1=8.0, z_back=-span, z_front=0.0, y_eave=3.0, ridge_axis='x',
               pitch=pitch, eave_over=over, ridge_cap='roof_tile_red_ridge')
    cap = mesh.chunks['roof_tile_red_ridge'].arrays()['positions']
    half = span / 2
    tan = math.tan(math.radians(pitch))
    dz = np.abs(cap[:, 2] + half)
    surface = 3.0 + half * tan - dz * tan                  # the tile plane, rising to the ridge at dz = 0
    gap = cap[:, 1] - surface
    assert gap.min() >= -1e-6 and gap.max() <= 0.06
