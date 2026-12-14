"""The church stands inside the footprint the plan reserves for it."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.church import build_church, church_origin
from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


@pytest.mark.parametrize('angle', [0.0, 1.57, 3.0, -2.2])
def test_church_footprint_is_centred_on_the_feature(library, angle: float) -> None:
    position = (40.0, -25.0)
    mesh = MeshBuilder(library)
    ox, oz = church_origin(position, angle)
    frame = Frame(mesh, (ox, 0.0, oz), angle, None, detail=1)
    with frame.active():
        build_church(frame, Stream(1, 'church'))
    pos = np.concatenate([p.positions for p in mesh.mesh().primitives])[:, [0, 2]]
    centre = (pos.min(axis=0) + pos.max(axis=0)) / 2
    # the footprint is 14 x 34 m about the position, with the porch and buttresses a few metres either side
    assert math.dist(centre, position) < 3.5
    assert np.abs(pos - np.array(position)).max() < 21.5


def _church(library):
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    with frame.active():
        build_church(frame, Stream(1, 'church'), nave_l=17.0)
    return mesh


def _normals(mesh, material):
    arrays = mesh.chunks[material].arrays()
    triangles = arrays['positions'][arrays['indices'].reshape(-1, 3)]
    return triangles, np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def test_every_wall_of_a_church_is_faced_inside_as_well_as_out(library) -> None:
    triangles, normals = _normals(_church(library), 'plaster_white')
    centres = triangles.mean(axis=1)
    towards_middle = (-normals[:, 0] * centres[:, 0] + -normals[:, 2] * (centres[:, 2] + 10.0))
    assert len(triangles) > 100 and (towards_middle > 0).mean() > 0.6        # the plaster faces the inside of the church


def test_the_east_end_of_the_nave_and_aisles_is_closed_and_the_aisle_roofs_have_soffits(library) -> None:
    mesh = _church(library)
    z_east = -3.2 - 17.0
    triangles, normals = _normals(mesh, 'stone_warm')
    on_wall = np.isclose(triangles[:, :, 2], z_east).all(axis=1) & (normals[:, 2] < 0)
    covered = triangles[on_wall][:, :, [0, 1]]
    assert covered[:, :, 0].min() < -5.5 and covered[:, :, 0].max() > 5.5       # across the nave and both aisles
    assert covered[:, :, 1].max() > 8.0                                          # up to the nave's eaves
    _, soffit = _normals(mesh, 'oak_dark')
    assert (soffit[:, 1] < -1e-9).sum() > 4                                      # roofs are seen from below as well


def test_a_church_stands_on_a_paved_walk(library) -> None:
    mesh = _church(library)
    triangles, normals = _normals(mesh, 'flagstone')
    top = triangles[(normals[:, 1] > 0) & np.isclose(triangles[:, :, 1], 0.1).all(axis=1)]
    assert len(top) >= 2
    assert top[:, :, 0].min() <= -8.4 and top[:, :, 0].max() >= 8.4              # the aisles and 2.4 m beyond them
