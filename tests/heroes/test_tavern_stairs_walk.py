"""The tavern's stairs, climbed from the bottom step to the top by the engine's character controller, as walk mode does."""
import math

import pytest
from OpenGLContext.loaders.gltf.loader import load_gltf
from OpenGLContext.loaders.gltf.writer import write_glb

from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern.build import build_tavern
from openglcontext_towns.heroes.tavern.inside import MURAL_DOOR, MURAL_HEADROOM, arc_gap
from openglcontext_towns.heroes.tavern.plan import RISE, TavernPlan
from openglcontext_towns.townhouse.walkcheck import _Avatar, _Walker


@pytest.fixture(scope='module')
def plan():
    return TavernPlan()


@pytest.fixture(scope='module')
def walker(hero_lib, tmp_path_factory):
    """The built tavern as the physics world's scenery."""
    path = tmp_path_factory.mktemp('tavern') / 'tavern.glb'
    write_glb([build_tavern(hero_lib, ground=False, door_open=True).root], path=str(path))
    world = _Walker(load_gltf(str(path)).group)
    yield world
    world.physics.close()


def _at(radius, angle):
    point = polar(radius, angle)
    return float(point[0]), float(point[2])


def test_the_roof_of_the_stair_in_the_wall_clears_the_capsule_on_its_slope():
    """A vertical capsule of height H and radius r between floor and roof parallel at 1/cos(slope) needs 2r/cos(slope) + H - 2r of height over the pitch line."""
    plan = TavernPlan()
    rise = (plan.upper_floor - plan.gallery) / plan.mural_steps
    low, high = (arc_gap(angle, 1.15, plan.r_in, 0.0, MURAL_DOOR) for angle in plan.mural_stair)
    going = (plan.r_in + 0.9) * (high.a0 - low.a1) / plan.mural_steps
    cos_slope = going / math.hypot(going, rise)
    needed = (1.8 - 2 * 0.3) + 2 * 0.3 / cos_slope
    assert MURAL_HEADROOM - rise >= needed


def test_the_stair_in_the_wall_is_climbed_from_the_gallery_to_the_upper_floor(walker, plan):
    low, high = (arc_gap(angle, 1.15, plan.r_in, 0.0, MURAL_DOOR) for angle in plan.mural_stair)
    x, z = _at(plan.r_in - 0.8, (low.a0 + low.a1) / 2)
    avatar = _Avatar(walker, (x, plan.gallery + 0.05, z))
    assert avatar.toward(*_at(plan.r_in + 0.9, (low.a0 + low.a1) / 2), 0.2)
    count = plan.mural_steps
    for k in range(count + 1):
        assert avatar.toward(*_at(plan.r_in + 0.9, low.a1 + (high.a0 - low.a1) * k / count), 0.15), 'stopped at step %d, %s' % (k, avatar.position)
    assert avatar.position[1] == pytest.approx(plan.upper_floor, abs=0.1)


def test_the_stair_along_the_wall_is_climbed_from_the_floor_to_the_gallery(walker, plan):
    first, last = plan.stair
    middle = (plan.column_ring - 0.2 + plan.r_in) / 2
    x, z = _at(middle, first - 0.12)
    avatar = _Avatar(walker, (x, 0.05, z))
    count = int(round(plan.gallery / RISE))
    for k in range(count + 1):
        assert avatar.toward(*_at(middle, first + (last - first) * k / count), 0.15), 'stopped at step %d, %s' % (k, avatar.position)
    assert avatar.position[1] == pytest.approx(plan.gallery, abs=0.1)
