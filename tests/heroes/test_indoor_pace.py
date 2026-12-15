"""A walker keeps an indoor pace inside the tavern."""
import pytest
from OpenGLContext.loaders.gltf.loader import load_gltf
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.move.walkpace import walk_pace_at
from OpenGLContext.physics.zones import scene_zones

from openglcontext_towns.heroes.tavern.build import build_tavern
from openglcontext_towns.herotown.gatelane.bake import _visibility_zones_only
from openglcontext_towns.pace import INDOOR_PACE


@pytest.fixture(scope='module')
def zones(hero_lib, tmp_path_factory):
    tavern = build_tavern(hero_lib, ground=False, door_open=True)
    _visibility_zones_only(tavern.root)
    path = tmp_path_factory.mktemp('pace') / 'tavern.glb'
    write_glb([tavern.root], path=str(path))
    return scene_zones(load_gltf(str(path)).group)


def test_the_common_room_and_the_gallery_are_walked_at_the_indoor_pace(zones):
    for point in ((0.0, 1.0, 6.0), (4.0, 4.0, -5.0), (-6.0, 1.0, 0.0)):
        assert walk_pace_at(zones, point) == pytest.approx(INDOOR_PACE)


def test_the_yard_in_front_of_the_door_is_walked_at_the_outdoor_pace(zones):
    assert walk_pace_at(zones, (0.0, 1.0, 20.0)) == pytest.approx(1.0)


def test_the_indoor_pace_is_a_little_over_half(zones):
    assert 0.5 <= INDOOR_PACE <= 0.6
