"""The cameras the plan names stand in open ground with something to look at."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.bin.town import sample_plan, views_for
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.town import Town


@pytest.fixture(scope='module')
def town() -> Town:
    return Town(sample_plan(4, 230.0, 1300, 'english'), RollingTerrain(104, relief=6.0))


def test_the_church_camera_sees_the_tower_over_open_ground(town: Town) -> None:
    from openglcontext_towns.bin.town import _sees
    view = next(v for v in views_for(town, 105.0) if v.name == 'church')
    eye = np.array([view.eye[0], view.eye[2]])
    target = np.array([view.target[0], view.target[2]])
    assert town.building_at(eye[0], eye[1]) is None
    assert _sees(town, eye, target)


def test_every_named_camera_is_above_the_ground(town: Town) -> None:
    for view in views_for(town, 105.0):
        ground = float(town.terrain.height(np.array(view.eye[0]), np.array(view.eye[2])))
        assert view.eye[1] > ground + 1.0, view.name


def test_a_shot_names_a_camera_above_the_ground(town: Town) -> None:
    from openglcontext_towns.bin.town import _shot
    view = _shot(town, 'pano=10,25,30/0,5,-40')
    ground = float(town.terrain.height(np.array(10.0), np.array(30.0)))
    assert view.name == 'pano' and abs(view.eye[1] - ground - 25.0) < 1e-6 and view.target[2] == -40.0


def test_a_walker_starts_on_the_street_camera_else_the_market(town: Town) -> None:
    from openglcontext_towns.views import View, starting_view
    views = {name: View(name, (1.0, 2.0, 3.0), (4.0, 5.0, 6.0)) for name in ('aerial', 'market', 'street')}
    assert starting_view(list(views.values())).name == 'street'
    assert starting_view([views['aerial'], views['market']]).name == 'market'
    assert starting_view([views['aerial']]).name == 'aerial'
    assert starting_view([]) is None
    assert starting_view(views_for(town, 105.0)).name in ('street', 'market')
