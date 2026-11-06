"""The church stands inside the footprint the plan reserves for it."""
from __future__ import annotations

import math

import numpy as np
import pytest

from opengl_towns.church import build_church, church_origin
from opengl_towns.frame import Frame
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream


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
    assert np.abs(pos - np.array(position)).max() < 19.0
