"""The Wyvern's Nest as a document: the levels, the zones that show the interior, the door that opens, the lights."""
import json
import math
import struct

import numpy as np
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.passes import zonelayers
from OpenGLContext.physics.zones import scene_zones
from OpenGLContext.scenegraph.zone import LIGHTS, VISIBILITY, Zone

from openglcontext_towns.heroes.tavern.areas import AREAS
from openglcontext_towns.heroes.tavern.build import build_tavern, coverage
from openglcontext_towns.heroes.tavern.door import LEAF_DEPTH, LEAF_WIDTH
from openglcontext_towns.heroes.tavern.layout import lamps
from openglcontext_towns.heroes.tavern.outlook import NORTH, places
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.heroes.tavern.sight import indoor_sights


@pytest.fixture(scope='module')
def tavern(hero_lib):
    return build_tavern(hero_lib, ground=False)


def document_of(root_tavern):
    data = write_glb([root_tavern.root])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length]), data


@pytest.fixture(scope='module')
def written(tavern):
    return document_of(tavern)


def by_name(document, name):
    return next(node for node in document['nodes'] if node.get('name') == name)


def index_of(document, name):
    return next(i for i, node in enumerate(document['nodes']) if node.get('name') == name)


class TestWhatIsBuilt:
    def test_every_furnishing_of_the_layout_has_a_model(self, tavern):
        assert tavern.missing == []

    def test_the_exterior_has_three_levels_that_get_simpler(self, tavern):
        counts = [tavern.triangles('exterior', k) for k in range(3)]
        assert counts[0] > counts[1] > counts[2]
        assert counts[2] < 0.35 * counts[0]

    def test_each_part_of_the_interior_has_two_levels(self, tavern):
        shells = [model for name, model in tavern.models.items() if name.startswith('interior-')]
        assert shells and all(len(model.levels) == 2 for model in shells)
        assert sum(model.triangles(1) for model in shells) < sum(model.triangles(0) for model in shells)

    def test_the_stand_in_room_is_a_few_hundred_triangles(self, tavern):
        assert 100 < tavern.triangles('standin') < 1500

    def test_a_furnishing_is_built_once_however_often_it_is_placed(self, tavern, written):
        document, _ = written
        tables = [n for n in document['nodes'] if n.get('name') == 'trestle_table']
        assert len(tables) >= 8
        assert len({n['mesh'] for n in tables}) == 1

    def test_the_yard_is_there(self, tavern):
        assert {'stable', 'woodpile', 'chopping_block', 'garden', 'hen_coop', 'kennel', 'washing_line'} <= set(tavern.nodes)


class TestLevelsOfDetail:
    def test_the_exterior_switches_by_screen_coverage(self, written):
        document, _ = written
        node = by_name(document, 'exterior')
        assert len(node['extensions']['MSFT_lod']['ids']) == 2
        figures = node['extras']['MSFT_screencoverage']
        assert figures[0] > figures[1] > figures[2] == 0.0

    def test_far_from_a_furnishing_the_coarse_level_is_drawn(self, written):
        document, _ = written
        figures = by_name(document, 'trestle_table')['extras']['MSFT_screencoverage']
        assert figures == [0.12, 0.04, 0.0]

    def test_coverage_figures_fall_with_distance_and_grow_with_size(self):
        small, large = coverage(2.0, 20.0, 50.0), coverage(8.0, 20.0, 50.0)
        assert small[0] > small[1] and large[0] >= small[0] and large[1] > small[1]


def shown_by(document, name):
    """The names of the nodes the zone of node ``name`` shows or hides."""
    block = by_name(document, name)['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
    return {document['nodes'][i]['name'] for i in block['nodes']}


def visibility_zones(document):
    for node in document['nodes']:
        block = node.get('extensions', {}).get('OGLC_zone', {}).get('extensions', {}).get('KHR_node_visibility')
        if block is not None:
            yield node['name'], block


class TestTheInteriorIsShownByZones:
    def zone(self, document, name):
        return by_name(document, name)['extensions']['OGLC_zone']

    def test_the_interior_is_one_node_for_each_area(self, written):
        document, _ = written
        held = [document['nodes'][i]['name'] for i in by_name(document, 'interior')['children']]
        assert held == ['interior-' + area for area in AREAS]

    def test_zones_show_areas_one_by_one_and_every_area(self, written):
        document, _ = written
        shown = set()
        for name, block in visibility_zones(document):
            assert index_of(document, 'interior') not in block['nodes'], name
            if block['visible'] and not name.startswith('outlook-'):
                shown |= shown_by(document, name)
        assert shown == {'interior-' + area for area in AREAS} | {'standin'}

    def test_a_camera_inside_the_tower_does_not_see_the_stand_ins(self, written):
        document, _ = written
        assert self.zone(document, 'inside-hide')['extensions']['KHR_node_visibility']['visible'] is False
        assert shown_by(document, 'inside-hide') == {'standin', 'upper-standin'}

    def test_the_door_zones_show_the_hall_near_and_the_stand_in_far(self, written):
        document, _ = written
        assert 'interior-hall' in shown_by(document, 'door-near')
        assert shown_by(document, 'door-far') == {'standin'}

    def test_the_door_zones_are_under_the_open_door_which_starts_hidden(self, written):
        document, _ = written
        opened = by_name(document, 'door-open')
        assert opened['extensions']['KHR_node_visibility'] == {'visible': False}
        assert {index_of(document, n) for n in ('door-near', 'door-windows', 'door-near-hide', 'door-far')} <= set(opened['children'])
        assert 'extensions' not in by_name(document, 'door-closed')

    def test_the_near_zone_reaches_from_the_doorway_into_the_street(self, written):
        document, _ = written
        node = by_name(document, 'door-near')
        shape = document['extensions']['KHR_implicit_shapes']['shapes'][node['extensions']['OGLC_zone']['shape']]
        z0 = node['translation'][2] - shape['box']['size'][2] / 2
        z1 = node['translation'][2] + shape['box']['size'][2] / 2
        door = by_name(document, 'door-closed-leaf')['translation'][2]
        assert z0 < door + 0.5 and z1 >= door + 17.99

    def test_the_far_zone_begins_where_the_near_zone_ends(self, written):
        document, _ = written
        near, far = by_name(document, 'door-near'), by_name(document, 'door-far')
        size = document['extensions']['KHR_implicit_shapes']['shapes']
        near_end = near['translation'][2] + size[near['extensions']['OGLC_zone']['shape']]['box']['size'][2] / 2
        far_start = far['translation'][2] - size[far['extensions']['OGLC_zone']['shape']]['box']['size'][2] / 2
        assert far_start < near_end

    def test_where_they_overlap_the_near_zone_hides_the_stand_in(self, written):
        document, _ = written
        hide = self.zone(document, 'door-near-hide')['extensions']['KHR_node_visibility']
        assert hide == {'nodes': [index_of(document, 'standin')], 'visible': False}
        assert self.zone(document, 'door-near-hide')['priority'] > self.zone(document, 'door-far')['priority']



def placed_at(node, points):
    """``points`` of a model as the node, turned about +y and moved, places them."""
    y, w = node.get('rotation', [0.0, 0.0, 0.0, 1.0])[1::2]
    yaw = 2.0 * math.atan2(y, w)
    turn = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
    return points @ turn.T + np.array(node['translation'])


class TestTheDoor:
    def test_it_starts_shut_or_open_as_asked(self, hero_lib):
        for opened in (False, True):
            document, _ = document_of(build_tavern(hero_lib, ground=False, door_open=opened))
            assert ('extensions' in by_name(document, 'door-closed')) is opened
            assert ('extensions' in by_name(document, 'door-open')) is not opened

    def test_two_leaves_hang_at_the_jambs_and_together_fill_the_doorway(self, written):
        document, _ = written
        plan = TavernPlan()
        left, right = by_name(document, 'door-closed-leaf'), by_name(document, 'door-closed-leaf-right')
        assert left['translation'][0] == pytest.approx(-plan.door_width / 2) and right['translation'][0] == pytest.approx(plan.door_width / 2)
        assert pytest.approx(plan.door_width, abs=0.05) == LEAF_WIDTH * 2

    def test_each_swung_leaf_turns_into_the_passage_about_its_own_hinge(self, written):
        document, _ = written
        left, right = by_name(document, 'door-open-leaf'), by_name(document, 'door-open-leaf-right')
        assert left['rotation'][1] > 0.0 > right['rotation'][1]
        assert left['translation'][0] == pytest.approx(-right['translation'][0])

    def test_a_leaf_swings_about_the_hinge_on_its_inside_face(self, written):
        document, _ = written
        for suffix in ('', '-right'):
            poses = [by_name(document, name + suffix) for name in ('door-closed-leaf', 'door-open-leaf')]
            shut, swung = [placed_at(pose, np.array([[0.0, 0.0, -LEAF_DEPTH]]))[0] for pose in poses]
            assert np.allclose(shut, swung, atol=1e-6)

    @pytest.mark.parametrize('suffix, model', [('', 'door-leaf'), ('-right', 'door-leaf-right')])
    def test_a_swung_leaf_stands_clear_of_the_stone_of_the_passage(self, hero_lib, suffix, model):
        tavern = build_tavern(hero_lib, ground=False, door_open=True)
        document, _ = document_of(tavern)
        points = np.concatenate([np.asarray(p.positions) for p in tavern.models[model].levels[0].primitives])
        swung = placed_at(by_name(document, 'door-open-leaf' + suffix), points)
        assert np.abs(swung[:, 0]).max() <= TavernPlan().door_width / 2 + 0.005


class TestTheLights:
    def test_every_lamp_is_a_punctual_light(self, written):
        document, _ = written
        kinds = {(lamp.color, lamp.intensity, lamp.range) for lamp in lamps(TavernPlan())}
        assert len(document['extensions']['KHR_lights_punctual']['lights']) >= len(kinds)

    def test_the_lights_light_what_is_inside(self, written):
        document, _ = written
        block = by_name(document, 'inside-lights')['extensions']['OGLC_zone']
        assert len(block['extensions']['KHR_lights_punctual']['nodes']) == len([l for l in lamps(TavernPlan()) if l.room != 'outside'])


def under(node):
    """``node`` and everything below it."""
    yield node
    for child in getattr(node, 'children', None) or ():
        yield from under(child)


@pytest.fixture(scope='module')
def zones_in_force(written):
    """The zones of the tavern as the engine places them, the front door shut."""
    _document, data = written
    scene = loader.load_gltf(data, base_url='http://example/tavern.glb')
    unseen = [zone for node in under(scene.sceneGraph) if not getattr(node, 'visible', True)
              for zone in under(node) if isinstance(zone, Zone)]
    return [placed for placed in scene_zones(scene.sceneGraph) if placed.zone not in unseen]


class TestWhatACameraIndoorsIsShown:
    @pytest.mark.parametrize('place', [
        (0.0, 1.6, 7.0),      # the common room
        (10.2, 1.6, 0.0),     # the passage through the wall to the annex
        (14.0, 1.6, 0.0),     # the annex's corridor
        (16.0, 1.6, 3.0),     # a private room
        (0.0, 1.6, 10.5),     # the front doorway, behind the shut door
        (0.0, 1.6, -10.5),    # the doorway to the yard
        (6.7, 8.9, 8.0),      # upstairs, in a window bay
    ])
    def test_it_is_shown_neither_stand_in(self, zones_in_force, place):
        table = zonelayers.ZoneTable(zones_in_force)
        hidden = {node.DEF for node in zonelayers.hidden_nodes(zones_in_force, lambda: zonelayers.point_weights(table, place))}
        assert {'standin', 'upper_standin'} <= hidden


class TestTheEngineReadsIt:
    def test_the_loader_makes_the_zones_and_their_settings(self, written):
        _document, data = written
        scene = loader.load_gltf(data, base_url='http://example/tavern.glb')
        sights = len(indoor_sights(TavernPlan()))
        # each region of a place that looks out one way hides and shows, and one that looks through a door hides more while it is shut
        outlooks = sum(len(place.regions) * (2 + (place.opening != NORTH)) for place in places(TavernPlan()))
        # thirteen of the building's own: the views, the doors, the lamps and the indoor walk pace
        assert len(scene.zones) == 13 + sights + outlooks
        assert sum(zone.setting(VISIBILITY) is not None for zone in scene.zones) == 8 + sights + outlooks
        assert sum(zone.setting(LIGHTS) is not None for zone in scene.zones) == 1


class TestCollision:
    def test_what_only_stands_in_for_something_does_not_collide(self, written):
        document, _ = written
        for name in ('standin', 'upper-standin'):
            assert by_name(document, name)['extras']['OGLC_collides'] is False

    def test_only_the_leaf_of_the_door_that_starts_shown_collides(self, hero_lib):
        for opened in (False, True):
            document, _ = document_of(build_tavern(hero_lib, ground=False, door_open=opened))
            shut, swung = by_name(document, 'door-closed-leaf'), by_name(document, 'door-open-leaf')
            assert shut.get('extras', {}).get('OGLC_collides', True) is (not opened)
            assert swung.get('extras', {}).get('OGLC_collides', True) is opened


DOORS = ('family-door', 'family-postern', 'dormitory-door', 'dormitory-postern')


class TestTheHiddenWays:
    def test_each_hidden_door_is_a_pair_of_nodes_one_shut_and_one_open(self, written):
        document, _ = written
        for door in DOORS:
            shut, opened = by_name(document, 'secret-%s-closed' % door), by_name(document, 'secret-%s-open' % door)
            assert 'extensions' not in shut and opened['extensions']['KHR_node_visibility'] == {'visible': False}

    def test_the_family_postern_shows_its_stair_to_a_camera_in_front_of_it_once_open(self, written):
        document, _ = written
        assert 'interior-secret' in shown_by(document, 'secret-family-postern-near')
        assert index_of(document, 'secret-family-postern-near') in by_name(document, 'secret-family-postern-open')['children']

    def test_a_camera_in_the_wall_stair_has_indoor_light_and_is_not_shown_the_stand_ins(self, written):
        document, _ = written
        assert by_name(document, 'secret-family-view')['extensions']['OGLC_zone']['environment']['intensity'] > 0.0
        hide = by_name(document, 'secret-family-view-hide')['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
        assert hide['visible'] is False and shown_by(document, 'secret-family-view-hide') == {'standin', 'upper-standin'}

    def test_every_hidden_door_leaf_is_built_once_per_pose_from_its_own_model(self, written):
        document, _ = written
        for door in DOORS:
            shut = by_name(document, 'secret-%s-closed-leaf' % door)
            swung = by_name(document, 'secret-%s-open-leaf' % door)
            assert shut['mesh'] == swung['mesh']

    @pytest.mark.parametrize('door', DOORS)
    def test_only_the_leaf_of_a_door_that_starts_shown_collides(self, hero_lib, door):
        for started in (False, True):
            document, _ = document_of(build_tavern(hero_lib, ground=False, secret_open=(door,) if started else ()))
            shut, swung = by_name(document, 'secret-%s-closed-leaf' % door), by_name(document, 'secret-%s-open-leaf' % door)
            assert shut.get('extras', {}).get('OGLC_collides', True) is (not started)
            assert swung.get('extras', {}).get('OGLC_collides', True) is started

    def test_a_door_written_open_starts_with_its_open_node_shown(self, hero_lib):
        document, _ = document_of(build_tavern(hero_lib, ground=False, secret_open=('family-door',)))
        assert 'extensions' not in by_name(document, 'secret-family-door-open')
        assert by_name(document, 'secret-family-door-closed')['extensions']['KHR_node_visibility'] == {'visible': False}

    def test_the_stable_in_the_yard_stands_where_the_loft_expects_it(self):
        from openglcontext_towns.heroes.stable_loft import STABLE_AT
        from openglcontext_towns.heroes.tavern.build import YARD
        assert next((x, z) for name, x, z, _ in YARD if name == 'stable') == STABLE_AT

    def test_the_loft_is_furnished_with_six_sleepers(self, tavern):
        from openglcontext_towns.heroes.tavern.layout import layout
        placed = layout(TavernPlan())
        loft = [p for p in placed if p.room == 'outside' and p.y > 2.0 and p.z < -9.0 and p.x < -11.0]
        assert sum(p.name in ('bed_plain', 'pallet_straw') for p in loft) == 6


def test_the_tavern_seen_from_outside_has_no_inside(hero_lib, tavern):
    from openglcontext_towns.heroes.tavern.build import build_tavern_outside
    shell = build_tavern_outside(hero_lib)
    names = {node.name for node in shell.root.children}
    assert {'exterior', 'standin', 'upper-standin', 'door-closed'} <= names and 'interior' not in names

    def triangles(node):
        meshes = node.mesh if isinstance(node.mesh, list) else [node.mesh] if node.mesh is not None else []
        return sum(len(m.indices) // 3 for m in meshes) + sum(triangles(child) for child in node.children or [])

    assert triangles(shell.root) < 0.6 * triangles(tavern.root)
    assert any(node.light is not None for node in shell.root.children)
