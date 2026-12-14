"""What of the outdoors a camera in the Wyvern's Nest is drawn, by where it stands."""
import math

import numpy as np
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.passes import zonelayers
from OpenGLContext.physics.zones import scene_zones

from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern.build import build_tavern
from openglcontext_towns.heroes.tavern.outlook import _meshes, seen_through
from openglcontext_towns.heroes.tavern.plan import TavernPlan

PLAN = TavernPlan()
ROUTE = PLAN.secret_routes[0]
POSTERN = 'postern-' + ROUTE.name

#: Things out of doors, by the name of their node: behind the tower, to its sides, and before the front door.
BEHIND = ('stable', 'garden', 'rear_gate', 'kennel', 'washing_line')
AHEAD = ('street_gate', 'ground')
#: Cameras in the common room, on the gallery and in the front doorway.
HALL = [(0.0, 1.6, 7.0), (-3.0, 1.65, 6.5), (0.0, 1.7, 11.0), tuple(polar(7.0, math.radians(-100.0), 4.5)),
        tuple(polar(10.5, math.radians(-90.0), 1.6))]
OUTDOORS = [(0.0, 1.7, 30.0), (0.0, 1.7, 13.0), (-12.0, 1.7, -3.0), (36.0, 28.0, 44.0), (0.0, 1.7, -30.0), (26.0, 1.7, 2.0),
            tuple(polar(13.0, ROUTE.postern, 1.5))]


def _footprint(x, z, half=1.0):
    return (x - half, 0.0, z - half), (x + half, 2.0, z + half)


class TestWhereEachOpeningLooks:
    @pytest.mark.parametrize('x, z, through', [(0.0, 30.0, True), (0.0, 14.0, True), (25.0, 60.0, True), (8.0, 14.0, False),
                                               (-30.0, 20.0, False), (0.0, -30.0, False), (16.0, 0.0, False)])
    def test_the_front_door_looks_ahead_and_wider_with_distance(self, x, z, through):
        assert ('door' in seen_through(*_footprint(x, z), PLAN)) is through

    @pytest.mark.parametrize('x, z, through', [(0.0, 20.0, True), (16.0, 9.0, True), (30.0, -20.0, True), (0.0, -20.0, False), (-16.0, -11.0, False)])
    def test_the_north_room_looks_north_and_east(self, x, z, through):
        assert ('north' in seen_through(*_footprint(x, z), PLAN)) is through

    @pytest.mark.parametrize('distance, turned, through', [(20.0, 0.0, True), (20.0, 45.0, True), (20.0, 180.0, False), (20.0, 120.0, False)])
    def test_the_postern_looks_out_from_its_side_of_the_tower(self, distance, turned, through):
        x, _, z = polar(distance, ROUTE.postern + math.radians(turned), 0.0)
        assert (POSTERN in seen_through(*_footprint(float(x), float(z)), PLAN)) is through

    def test_what_stretches_into_the_view_is_seen(self):
        assert 'door' in seen_through((-50.0, -0.1, -60.0), (50.0, 0.0, 60.0), PLAN)


def _prune(node):
    """Take out of a loaded scene what is hidden when it is read, zones and all."""
    children = getattr(node, 'children', None)
    if not children:
        return
    shown = [child for child in children if getattr(child, 'visible', True)]
    if len(shown) != len(children):
        node.children = shown
    for child in shown:
        _prune(child)


def _names(node, hidden):
    if node in hidden:
        return
    if getattr(node, 'DEF', None):
        yield node.DEF
    for child in getattr(node, 'children', None) or ():
        yield from _names(child, hidden)


def _viewer(tavern):
    """A function from a camera's position to the names of the nodes it is drawn there."""
    scene = loader.load_gltf(write_glb([tavern.root]), base_url='http://example/tavern.glb')
    root = scene.sceneGraph
    _prune(root)
    zones = scene_zones(root)
    table = zonelayers.ZoneTable(zones)

    def at(place):
        place = tuple(float(v) for v in place)
        return set(_names(root, zonelayers.hidden_nodes(zones, lambda: zonelayers.point_weights(table, place))))

    return at


@pytest.fixture(scope='module')
def opened(hero_lib):
    """The tavern with its front door and the family's postern open."""
    tavern = build_tavern(hero_lib, door_open=True, secret_open=('family-postern',))
    return tavern, _viewer(tavern)


@pytest.fixture(scope='module')
def shut(hero_lib):
    """The tavern with every door shut."""
    tavern = build_tavern(hero_lib)
    return tavern, _viewer(tavern)


class TestFromTheHall:
    @pytest.mark.parametrize('place', HALL)
    def test_through_the_open_door_what_is_ahead_of_it_is_drawn_and_nothing_behind_the_tower(self, opened, place):
        seen = opened[1](place)
        assert set(AHEAD) <= seen
        assert not seen & set(BEHIND)

    @pytest.mark.parametrize('place', HALL)
    def test_with_the_door_shut_nothing_out_of_doors_is_drawn(self, shut, place):
        assert not shut[1](place) & {*BEHIND, *AHEAD, 'outlook_porch'}

    @pytest.mark.parametrize('place', HALL)
    def test_the_shell_gives_way_to_the_parts_of_it_that_face_indoors_and_a_shadow(self, opened, shut, place):
        for house in (opened, shut):
            seen = house[1](place)
            assert 'exterior' not in seen
            assert {'outlook_linings', 'outlook_shell_shadow'} <= seen

    def test_with_the_door_open_the_porch_and_the_shadows_of_what_is_hidden_are_there(self, opened):
        seen = opened[1](HALL[0])
        assert {'outlook_porch', 'outlook_shadow_hall'} <= seen
        assert 'outlook_shadow_hall_shut' not in seen

    def test_with_the_door_shut_what_was_ahead_of_it_casts_its_shadow_too(self, shut):
        assert {'outlook_shadow_hall', 'outlook_shadow_hall_shut'} <= shut[1](HALL[0])


class TestFromTheNorthRoom:
    PLACE = (14.0, 1.6, 3.0)

    def test_what_lies_north_is_drawn_with_the_shell_and_not_what_lies_south(self, opened, shut):
        for house in (opened, shut):
            seen = house[1](self.PLACE)
            assert {'exterior', 'street_gate', 'ground'} <= seen
            assert not seen & {'stable', 'garden', 'kennel', 'washing_line', 'rear_gate'}
            assert 'outlook_shadow_north_room' in seen


class TestFromTheHiddenStair:
    @staticmethod
    def place():
        x, y, z = min(ROUTE.walking_line(), key=lambda point: point[1])
        return (x, y + 1.5, z)

    def test_through_the_open_postern_what_is_on_its_side_is_drawn(self, opened):
        seen = opened[1](self.place())
        assert {'stable', 'ground'} <= seen
        assert 'street_gate' not in seen and 'exterior' not in seen
        assert 'outlook_linings' in seen

    def test_with_the_postern_shut_nothing_out_of_doors_is_drawn(self, shut):
        assert not shut[1](self.place()) & {*BEHIND, *AHEAD, 'exterior'}


class TestWhereEverythingIsDrawn:
    @pytest.mark.parametrize('place', [
        tuple(polar(6.0, 0.0, 9.0)),                                      # upstairs
        tuple(polar(10.4, sum(PLAN.mural_stair) / 2.0, 6.8)),             # the stair in the wall
        (16.0, 1.6, 0.0),                                                  # the annex's corridor
        (16.0, 1.6, -3.0),                                                 # its south room
        (16.0, 4.0, 0.0),                                                  # the store over it
    ])
    def test_places_indoors_that_look_out_many_ways(self, opened, place):
        seen = opened[1](place)
        assert {*BEHIND, *AHEAD, 'exterior'} <= seen

    @pytest.mark.parametrize('place', OUTDOORS)
    def test_out_of_doors_everything_is_drawn_and_nothing_that_stands_in_for_it(self, opened, shut, place):
        for house in (opened, shut):
            seen = house[1](place)
            assert {*BEHIND, *AHEAD, 'exterior'} <= seen
            assert not [name for name in seen if name.startswith('outlook_') and not name.endswith(('_hide', '_show', '_shut'))]


def _all(node):
    yield node
    for child in node.children:
        yield from _all(child)


class TestWhatStandsIn:
    def test_none_of_it_collides_and_the_shadows_are_never_drawn(self, opened):
        stand_ins = [node for node in _all(opened[0].root) if (node.name or '').startswith('outlook-') and node.mesh]
        assert {node.name for node in stand_ins} >= {'outlook-linings', 'outlook-porch', 'outlook-shell-shadow', 'outlook-shadow-hall'}
        for node in stand_ins:
            assert node.extras['OGLC_collides'] is False, node.name
            assert bool(node.extras.get('OGLC_shadowOnly')) is ('shadow' in node.name), node.name

    def test_the_linings_are_a_small_part_of_the_shell(self, opened):
        models = opened[0].models
        assert models['outlook-linings'].triangles() < models['exterior'].triangles() / 3

    def test_the_glass_of_every_window_on_the_gallery_is_among_them(self, opened):
        points = np.concatenate([np.asarray(p.positions) for p in opened[0].models['outlook-linings'].levels[0].primitives])
        for window in PLAN.windows():
            height = (window.sill + window.head) / 2.0
            pane = polar(PLAN.outer_radius(height) - 0.35, window.angle, height)
            assert np.linalg.norm(points - pane, axis=1).min() < 1.0


def _triangles(root, name):
    """How many triangles the mesh of the node called ``name`` holds."""
    (node,) = [node for node in _all(root) if node.name == name]
    return sum(np.asarray(mesh.indices).size for mesh in node.mesh) // 3


class TestTheShadowsOfWhatIsHidden:
    def test_all_of_the_shell_that_is_not_drawn_casts_at_its_finest(self, opened):
        tavern = opened[0]
        drawn = tavern.models['outlook-linings'].triangles() + tavern.models['outlook-porch'].triangles()
        assert _triangles(tavern.root, 'outlook-shell-shadow') == tavern.models['exterior'].triangles() - drawn

    def test_every_thing_out_of_doors_casts_low_or_tall_and_so_does_the_porch_behind_a_shut_door(self, opened):
        tavern = opened[0]
        groups = [node for node in _all(tavern.root) if (node.name or '').startswith('outdoors-')]
        casting = sum(len(triangles) for group in groups for _, triangles in _meshes(group, np.eye(4), coarse=True, casting=True))
        held = _triangles(tavern.root, 'outlook-shadow-hall') + _triangles(tavern.root, 'outlook-shadow-hall-shut')
        assert held == casting + tavern.models['outlook-porch'].triangles()
