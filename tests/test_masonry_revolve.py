"""The texture of a surface of revolution is the same size all the way round."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openglcontext_towns.heroes.masonry import revolve


class Quads:
    """A frame that keeps the quads drawn into it."""

    def __init__(self) -> None:
        self.mesh = SimpleNamespace(materials={'slate': SimpleNamespace(scale=2.0)})
        self.quads = []

    def quad(self, material, *corners, uv):
        self.quads.append((np.array(corners), np.array(uv) * 2.0))


@pytest.mark.parametrize('outward', [True, False])
def test_a_cone_is_covered_without_stretch_all_the_way_round(outward):
    frame = Quads()
    # the tavern's roof: from a wide eave to a narrow top
    revolve(frame, 'slate', [(12.8, 0.0), (11.0, 1.6), (2.0, 9.0)], step=math.radians(7.5), outward=outward)
    worst = 0.0
    for corners, uv in frame.quads:
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)):
            true = np.linalg.norm(corners[i] - corners[j])
            drawn = np.linalg.norm(uv[i] - uv[j])
            worst = max(worst, abs(drawn - true) / max(true, 0.5))
    assert worst < 0.2, 'the texture is stretched %.0f%% somewhere' % (worst * 100)


def test_a_drum_keeps_its_courses_running_unbroken():
    frame = Quads()
    revolve(frame, 'slate', [(10.0, 0.0), (10.0, 3.0)], step=math.radians(7.5))
    for (_, first), (_, second) in zip(frame.quads, frame.quads[1:]):
        np.testing.assert_allclose(first[1], second[0], atol=1e-9)
