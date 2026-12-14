"""The slits through the tower's lower wall, which leans in as it rises."""

import numpy as np
import pytest

from openglcontext_towns.heroes.masonry import arc_gap, polar
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.tavern import tower
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.rng import Stream
from tests.heroes.test_walkways import crossed

PLAN = TavernPlan()
MEAN = (PLAN.outer_radius(0.0) + PLAN.outer_radius(PLAN.stone_top)) / 2.0

#: Every slit as ``(angle, width in the face, sill, head)``.
SLITS = ([(angle, tower.ARROW_WIDTH, *tower.ARROW) for angle in PLAN.arrow_slits()]
         + [(window.angle, tower.SLIT, window.sill, window.head) for window in PLAN.windows()])


@pytest.fixture(scope='module')
def wall(hero_lib):
    model = build_model(hero_lib, 'stage', lambda frame: tower.stone_stage(frame, PLAN, Stream(7, 'ext')), levels=(0,))
    return np.concatenate([p.positions[p.triangles] for p in model.levels[0].primitives])


def between(y):
    """A radius between the face at height ``y`` and the face half way up the wall."""
    return (PLAN.outer_radius(y) + MEAN) / 2.0


@pytest.mark.parametrize('angle, width, sill, head', SLITS)
def test_the_sides_of_a_slit_reach_the_face_of_the_wall(wall, angle, width, sill, head):
    """No gap is left round a slit between its sides and the face, to see into the wall and the room through."""
    gap = arc_gap(angle, width, MEAN, sill, head)
    open_at = []
    for y in (sill + 0.08, (sill + head) / 2.0, head - 0.08):
        for edge, out in ((gap.a0, -1.0), (gap.a1, 1.0)):
            start, end = polar(between(y), edge - out * 0.002, y), polar(between(y), edge + out * 0.002, y)
            if not len(crossed(wall, start, end)):
                open_at.append(('side', round(y, 2), out))
    for y, out in ((sill, -1.0), (head, 1.0)):
        start, end = polar(between(y), angle, y - out * 0.025), polar(between(y), angle, y + out * 0.025)
        if not len(crossed(wall, start, end)):
            open_at.append(('end', round(y, 2), out))
    assert not open_at
