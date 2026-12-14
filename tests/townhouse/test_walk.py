"""The written house walked with the engine's character controller, as oglc-view's walk mode drives it."""
import numpy as np
import pytest

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.model import placed

pytest.importorskip('pyjoltphysics')

from openglcontext_towns.townhouse.assemble import build_townhouse  # noqa: E402 after the engine's physics is known to be there
from openglcontext_towns.townhouse.walkcheck import walk_house  # noqa: E402


@pytest.fixture(scope='module')
def house(town, spec, hero_lib):
    return build_townhouse(spec, hero_lib, town.seed)


def test_every_room_is_walked_to_from_the_street_and_back(house, tmp_path):
    path = tmp_path / 'house.glb'
    house.write(path)
    walk = walk_house(path, house.plan, house.furnished)
    assert walk.ok, walk.report()
    arrived = {leg.name for leg in walk.legs}
    assert {room.id for room in house.plan.rooms} <= arrived
    assert 'out into the street' in arrived


def test_a_piece_left_across_the_door_stops_the_walk(house, hero_lib, tmp_path):
    x, z = house.plan.entry(0)
    blocked = placed(furnishing_model(hero_lib, 'cask_rack'), MaterialCache(hero_lib), (x, 0.08, z), 0.0)
    nodes = house.nodes
    house.nodes = [*nodes, blocked]
    try:
        path = tmp_path / 'blocked.glb'
        house.write(path)
    finally:
        house.nodes = nodes
    walk = walk_house(path, house.plan, house.furnished)
    assert not walk.ok
    assert walk.legs[-1].name == 'through the front door', walk.report()


def test_the_street_camera_stands_over_the_ground(house):
    """Walk mode starts the avatar under the first camera only where that camera is within the scene."""
    ground = next(n for n in house.nodes if n.name == 'ground')
    points = np.concatenate([np.asarray(p.positions) for p in ground.mesh])
    eye = next(v for v in house.views if v.name == 'street').eye
    for axis in (0, 2):
        assert points[:, axis].min() + 0.5 < eye[axis] < points[:, axis].max() - 0.5


@pytest.mark.parametrize('building, once_in_the_way', [
    ('pc57199c9a98a', 'the eave of a low house'),
    ('pb45ca997c6ba', 'a brace under a balcony'),
    ('pe23f6e8d3621', 'a narrow tenement of two storeys'),
    ('pac5cac71975c', 'the steps up to a civic door'),
    ('p9ba3dc2fbfaf', "a front gable's floor"),
    ('pb316631ad2e2', 'a candle bracket'),
    ('pe31a0be0fdf0', 'the mantel of a fireplace'),
    ('pab8677fe1ea3', 'a window sill in a narrow way past the stair'),
    ('p42ac1a49c056', "the stain under a jettied window"),
    ('p1377b672c38b', 'the trimmer over the foot of a stair'),
    ('pb30360e0e02f', 'the trimmer over the foot of a stair, turned'),
    ('p68bd64d7b218', 'a newel stair against a wall'),
    ('p4ffcc21153c6', 'a newel stair in a tenement'),
    ('p52605bb82b09', 'two newel stairs one above the other'),
    ('p02a7d8ce061e', 'two newel stairs one above the other, the first of a 3 m storey'),
    ('p3e09aa4d76ef', 'a newel stair in a house with no back door'),
    ('p0d15453b92b4', 'a house with no back door'),
    ('p44a213c3264c', 'a ground floor behind an arcade'),
    ('p22074deaf4b7', 'a ground floor behind an arcade, with a cross wing'),
    ('p756452690c9f', 'a hovel without its fireplace'),
])
def test_other_houses_of_the_town_are_walked_too(town, hero_lib, tmp_path, building, once_in_the_way):
    house = build_townhouse(town.building(building), hero_lib, town.seed)
    path = tmp_path / 'house.glb'
    house.write(path)
    walk = walk_house(path, house.plan, house.furnished)
    assert walk.ok, f'{once_in_the_way}\n{walk.report()}'
