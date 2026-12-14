"""A door left open: its leaf swings in on its hinges and the doorway behind it is dark."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import Opening, WallFrame, door

OPENING = Opening(1.0, 0.0, 2.0, 2.1, 'door')                         # a metre wide, between x = 1 and x = 2, on the wall z = 0


def doorway(library, ajar: float | None) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    extra = {} if ajar is None else {'ajar': ajar}
    door(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None), WallFrame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), OPENING,
         door_mat='door_oak', iron='iron', frame_mat='oak_dark', stone='stone_step', **extra)
    return mesh


def leaf(mesh: MeshBuilder) -> np.ndarray:
    return mesh.chunks['door_oak'].arrays()['positions']


def test_a_closed_door_is_what_a_door_with_no_setting_is(library) -> None:
    a, b = doorway(library, None), doorway(library, 0.0)
    for name in a.chunks:
        assert np.array_equal(a.chunks[name].arrays()['positions'], b.chunks[name].arrays()['positions'])


def test_a_door_ajar_swings_its_leaf_in_on_the_hinge_side(library) -> None:
    closed, open_ = leaf(doorway(library, 0.0)), leaf(doorway(library, 1.0))
    assert closed[:, 2].min() > -0.4                                          # a closed leaf stands in the thickness of the wall
    assert open_[:, 2].min() < -0.7                                           # an open one reaches most of its width into the room
    assert abs(open_[:, 0].min() - 1.13) < 0.1                                # and stays on its hinges, by the jamb at x = 1
    assert float(np.ptp(open_[:, 0])) < float(np.ptp(closed[:, 0])) - 0.5     # it is seen edge-on, so it covers less of the doorway


@pytest.mark.parametrize('ajar', [0.25, 0.5, 1.0])
def test_a_door_ajar_is_the_same_door_turned(library, ajar: float) -> None:
    closed, turned = leaf(doorway(library, 0.0)), leaf(doorway(library, ajar))
    assert len(closed) == len(turned)                                          # nothing is added or lost
    # lengths along the leaf are kept: the far corner of the leaf is as far from the hinge as it was
    hinge = np.array([1.13, 0.0, closed[:, 2].min()])
    reach = lambda points: float(np.hypot(points[:, 0] - hinge[0], points[:, 2] - hinge[2]).max())   # noqa: E731 a one-line measure
    assert reach(turned) == pytest.approx(reach(closed), abs=0.35)


def test_the_doorway_behind_an_open_door_is_dark(library) -> None:
    assert 'opening_dark' not in doorway(library, 0.0).chunks
    assert 'opening_dark' in doorway(library, 0.6).chunks
