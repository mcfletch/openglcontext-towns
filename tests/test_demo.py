"""The walk demo and the cameras a town offers."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent.parent / 'demos' / 'walk_town.py'


def test_the_walk_demo_takes_the_size_density_and_thieves_quarter_of_a_town() -> None:
    done = subprocess.run([sys.executable, str(SCRIPT), '--help'], capture_output=True, text=True, check=True)  # noqa: S603 the project's own script
    for option in ('--radius', '--density', '--thieves', '--parishes', '--squalor', '--darkness', '--tilt', '--max-slope', '--story', '--gorge', '--coast', '--story-every'):
        assert option in done.stdout


def test_a_thieves_quarter_lies_inside_the_wall_whatever_the_size_of_the_town() -> None:
    from openglcontext_towns.bin.town import thieves_quarter
    for radius in (90.0, 230.0, 420.0):
        zone = thieves_quarter(radius)
        ring = np.array(zone.polygon)
        assert zone.kind == 'thieves' and float(np.linalg.norm(ring, axis=1).max()) < 0.9 * radius
        assert float(np.ptp(ring[:, 0])) / 2 == __import__('pytest').approx(55.0 * radius / 230.0, rel=0.1)
    assert math.isclose(float(np.mean(np.array(thieves_quarter(230.0).polygon)[:, 0])), -230.0 * 0.38, abs_tol=1.0)


def test_a_town_offers_a_camera_at_a_bow_window_and_a_recessed_door() -> None:
    from openglcontext_towns.bin.town import sample_plan, views_for
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=6.0))
    names = {v.name for v in views_for(town, 105.0)}
    assert {'bay', 'recess'} <= names


def test_a_town_offers_a_camera_behind_a_house_with_an_annex_and_one_at_the_steps_up_the_wall() -> None:
    from openglcontext_towns.bin.town import sample_plan, views_for
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(sample_plan(4, 230.0, 1300, 'fantasy', 2), RollingTerrain(104, relief=6.0))
    views = {v.name: v for v in views_for(town, 105.0)}
    assert {'annex', 'wallsteps'} <= set(views)
    tip, heading = town.streets.wall_ends[0]
    eye = np.array(views['wallsteps'].eye)
    assert float(np.hypot(eye[0] - tip[0], eye[2] - tip[1])) < 20.0 and float(np.dot(np.array([eye[0], eye[2]]) - tip, heading)) < 0.0     # inside the wall
    annexed = [b for b in town.buildings if b.house.annex_depth > 0.0]
    target = np.array(views['annex'].target)
    assert min(float(np.hypot(target[0] - b.origin[0], target[2] - b.origin[1])) for b in annexed) < 15.0

