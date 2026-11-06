"""Street furniture, ruins, rocks, plank walks and canal banks."""
from __future__ import annotations

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream
from opengl_towns.scenery import embankment, fountain, lamp_post, plank_walk, planter, rock_cluster, ruin


def frame_for(library) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)


def extent(mesh: MeshBuilder) -> np.ndarray:
    return np.concatenate([p.positions for p in mesh.mesh().primitives])


def test_lamp_post_stands_at_its_height_on_its_spot(library) -> None:
    mesh, frame = frame_for(library)
    lamp_post(frame, 10.0, 2.0, -5.0, 0.0, Stream(1, 'lamp'), height=3.3)
    pos = extent(mesh)
    assert abs(pos[:, 1].min() - 2.0) < 0.1
    assert 5.0 < pos[:, 1].max() < 6.0
    assert np.all(np.abs(pos[:, 0] - 10.0) < 1.2) and np.all(np.abs(pos[:, 2] + 5.0) < 1.2)


def test_planter_is_low_and_as_long_as_asked(library) -> None:
    mesh, frame = frame_for(library)
    planter(frame, 0.0, 0.0, 0.0, 0.0, Stream(2, 'p'), length=1.2)
    pos = extent(mesh)
    assert pos[:, 1].max() < 1.4
    assert 1.1 < np.ptp(pos[:, 0]) < 1.6


def test_fountain_fits_in_its_radius(library) -> None:
    mesh, frame = frame_for(library)
    fountain(frame, 0.0, 0.0, 0.0, Stream(3, 'f'), radius=1.7)
    pos = extent(mesh)
    assert np.hypot(pos[:, 0], pos[:, 2]).max() < 2.0
    assert pos[:, 1].max() > 1.0


def test_ruin_is_ragged_and_inside_its_footprint(library) -> None:
    mesh, frame = frame_for(library)
    ruin(frame, 0.0, 0.0, 0.0, 0.0, Stream(4, 'r'), width=6.0, depth=5.0)
    pos = extent(mesh)
    assert pos[:, 1].max() < 4.0
    assert np.ptp(pos[:, 1]) > 0.8
    assert np.ptp(pos[:, 0]) < 7.5 and np.ptp(pos[:, 2]) < 6.5


def test_rock_cluster_is_the_same_for_the_same_stream(library) -> None:
    a, fa = frame_for(library)
    b, fb = frame_for(library)
    rock_cluster(fa, 0.0, 0.0, 0.0, 2.0, Stream(5, 'k'), 4)
    rock_cluster(fb, 0.0, 0.0, 0.0, 2.0, Stream(5, 'k'), 4)
    assert np.array_equal(extent(a), extent(b))


def test_plank_walk_spans_the_gap_at_its_height(library) -> None:
    mesh, frame = frame_for(library)
    plank_walk(frame, np.array([0.0, 0.0]), np.array([5.0, 0.0]), 3.0, Stream(6, 'w'))
    pos = extent(mesh)
    assert pos[:, 0].min() < 0.2 and pos[:, 0].max() > 4.8
    assert pos[:, 1].min() > 2.7 and 3.9 < pos[:, 1].max() < 4.2


def test_embankment_runs_from_low_to_top(library) -> None:
    mesh, frame = frame_for(library)
    embankment(frame, np.array([0.0, 0.0]), np.array([6.0, 0.0]), -0.5, 1.2)
    pos = extent(mesh)
    assert abs(pos[:, 1].min() + 0.5) < 0.05 and 1.2 <= pos[:, 1].max() < 1.5
    assert pos[:, 0].min() > -0.7 and pos[:, 0].max() < 6.7
