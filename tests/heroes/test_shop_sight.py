"""Which parts of the magic shop are drawn for a camera, by where it stands and whether the storeroom's door is open."""
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.passes import zonelayers
from OpenGLContext.physics.zones import scene_zones
from OpenGLContext.scenegraph.zone import Zone

from openglcontext_towns.heroes.shop.build import build_shop
from openglcontext_towns.heroes.shop.plan import ShopPlan

PLAN = ShopPlan()
#: The scene graph's name for each part.
PARTS = {'shop': 'interior_shop', 'storeroom': 'interior_storeroom', 'workshop': 'workshop', 'cellar': 'cellar'}
ROOMS = {'shop', 'storeroom'}

SHOP = [(-0.6, 1.62, -3.9), (2.8, 1.6, -1.0), (-2.8, 1.6, -5.2), (2.8, 2.6, -5.2), (0.4, 0.5, -2.1)]
STOREROOM = [(0.1, 1.65, -5.95), (-0.5, 1.6, -10.0), (-2.8, 2.6, -7.0), (1.4, 1.6, -6.2), (1.0, 0.5, -10.5)]
STREET = [(-1.55, 1.6, 3.0), (1.2, 1.6, 3.6), (1.2, 1.6, -0.3), (-2.8, 2.5, 5.5), (3.4, 1.6, 0.5)]
WORKSHOP = [(1.2, 4.95, -9.6), (0.0, 4.9, -3.0), (-2.0, 4.0, -1.0)]
DOORWAY = (PLAN.opening('storeroom-door').centre, 1.6, sum(PLAN.partition_z) / 2.0)
UNDER_THE_TRAP = (-2.05, (PLAN.cellar.crown + PLAN.cellar.floor) / 2.0, -8.3)
IN_THE_CELLAR = (1.0, (PLAN.cellar.crown + PLAN.cellar.floor) / 2.0, -3.0)


def under(node):
    """``node`` and everything below it."""
    yield node
    for child in getattr(node, 'children', None) or ():
        yield from under(child)


def viewer(hero_lib, **doors):
    """A function from a camera's position to the parts drawn there."""
    shop = build_shop(hero_lib, ground=False, motion=False, **doors)
    scene = loader.load_gltf(write_glb([shop.root]), base_url='http://example/shop.glb')
    shut = [zone for node in under(scene.sceneGraph) if not getattr(node, 'visible', True)
            for zone in under(node) if isinstance(zone, Zone)]
    zones = [placed for placed in scene_zones(scene.sceneGraph) if placed.zone not in shut]
    table = zonelayers.ZoneTable(zones)

    def at(place):
        hidden = {node.DEF for node in zonelayers.hidden_nodes(zones, lambda: zonelayers.point_weights(table, place))}
        return {part for part, name in PARTS.items() if name not in hidden}

    return at


@pytest.fixture(scope='module')
def opened(hero_lib):
    """Every door and the trapdoor open."""
    return viewer(hero_lib, door_open=True, store_door_open=True, cellar_open=True, sewer_door_open=True)


@pytest.fixture(scope='module')
def shut(hero_lib):
    """The storeroom's door shut; the front door and the trapdoor open."""
    return viewer(hero_lib, door_open=True, cellar_open=True)


class TestWithTheStoreroomsDoorShut:
    @pytest.mark.parametrize('place', SHOP + STREET)
    def test_the_shop_and_the_street_draw_no_storeroom(self, shut, place):
        assert shut(place) & ROOMS == {'shop'}

    @pytest.mark.parametrize('place', STOREROOM)
    def test_the_storeroom_draws_no_shop(self, shut, place):
        assert shut(place) & ROOMS == {'storeroom'}

    @pytest.mark.parametrize('place', SHOP)
    def test_the_shop_draws_nothing_down_the_trap(self, shut, place):
        assert 'cellar' not in shut(place)

    def test_in_the_recess_of_the_window_outside_the_glass_the_shop_is_drawn(self, shut):
        window = PLAN.opening('shop-window')
        for z in (-0.35, -0.2):
            assert 'shop' in shut((window.centre - 0.3, 1.5, z)), z

    def test_under_the_open_trap_the_storeroom_is_drawn_and_not_the_shop(self, shut):
        assert shut(UNDER_THE_TRAP) == {'cellar', 'storeroom'}


class TestWithTheStoreroomsDoorOpen:
    @pytest.mark.parametrize('place', SHOP + STOREROOM + STREET + [DOORWAY])
    def test_both_rooms_are_in_sight_through_it(self, opened, place):
        assert opened(place) >= ROOMS

    @pytest.mark.parametrize('place', SHOP + STOREROOM + [DOORWAY])
    def test_the_cellar_is_drawn_wherever_the_open_trap_can_be_seen(self, opened, place):
        assert 'cellar' in opened(place)

    def test_under_the_open_trap_all_of_the_ground_floor_is_in_sight(self, opened):
        assert opened(UNDER_THE_TRAP) == {'cellar'} | ROOMS


class TestFromTheOtherFloors:
    @pytest.mark.parametrize('place', WORKSHOP)
    @pytest.mark.parametrize('state', ['opened', 'shut'])
    def test_the_workshop_draws_the_storeroom_below_its_stair_and_not_the_shop(self, request, state, place):
        assert request.getfixturevalue(state)(place) == {'workshop', 'storeroom'}

    @pytest.mark.parametrize('state', ['opened', 'shut'])
    def test_the_attic_draws_the_workshop_alone(self, request, state):
        assert request.getfixturevalue(state)((0.0, PLAN.attic_floor + 2.0, -5.0)) == {'workshop'}

    @pytest.mark.parametrize('state', ['opened', 'shut'])
    def test_the_cellar_draws_the_cellar_alone(self, request, state):
        assert request.getfixturevalue(state)(IN_THE_CELLAR) == {'cellar'}

    @pytest.mark.parametrize('state', ['opened', 'shut'])
    def test_the_street_draws_neither_workshop_nor_cellar(self, request, state):
        assert not request.getfixturevalue(state)((1.2, 1.6, 3.6)) & {'workshop', 'cellar'}
