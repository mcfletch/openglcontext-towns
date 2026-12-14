"""The cathedral as a document: levels of detail, the interior shown by zones, the doors that open, the furnishings as nodes and the lights."""
import json
import re
import struct

import pytest
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.scenegraph.zone import LIGHTS, VISIBILITY

from openglcontext_towns.heroes.cathedral.build import DOOR_NAMES, VIEWS, build_cathedral
from openglcontext_towns.heroes.cathedral.church_build import INDOOR_SKY, NEAR
from openglcontext_towns.heroes.cathedral.layout import LIGHT_BUDGET
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan


@pytest.fixture(scope='module')
def site(hero_lib):
    return build_cathedral(hero_lib, style='gothic')


def document_of(root):
    data = write_glb([root])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


@pytest.fixture(scope='module')
def document(site):
    return document_of(site.root)


@pytest.fixture(scope='module')
def plan():
    return CathedralPlan()


def by_name(document, name):
    return next(node for node in document['nodes'] if node.get('name') == name)


def names_under(document, name):
    """The names of the nodes below the node ``name`` (all depths)."""
    out = []
    todo = list(by_name(document, name).get('children', []))
    while todo:
        node = document['nodes'][todo.pop()]
        out.append(node.get('name'))
        todo += node.get('children', [])
    return out


def visible(node):
    return node.get('extensions', {}).get('KHR_node_visibility', {}).get('visible', True)


class TestWhatIsBuilt:
    def test_every_piece_the_layouts_ask_for_has_a_model(self, site):
        assert site.missing == []

    def test_the_exterior_parts_have_three_levels_that_get_simpler(self, site):
        for name in ('exterior-bay', 'west-front', 'tower-south', 'apse-exterior', 'buttress'):
            counts = [site.triangles(name, k) for k in range(3)]
            assert counts[0] > counts[1] > counts[2] > 0, (name, counts)
            assert counts[2] < 0.35 * counts[0], (name, counts)

    def test_the_interior_shells_have_two_levels(self, site):
        for name in ('bay-in', 'vault-bay', 'west-in', 'apse-in', 'floor', 'pier-in'):
            assert len(site.church.models[name].levels) == 2
            assert site.triangles(name, 1) <= site.triangles(name, 0)

    def test_the_stand_in_is_a_few_dozen_quads(self, site):
        assert 8 <= site.triangles('church-standin') < 400

    def test_a_bay_is_one_model_shared_by_every_node_that_places_it(self, document):
        meshes = {by_name(document, 'bay-%s-%d' % (side, k))['mesh'] for side in ('south', 'north') for k in (1, 2, 3, 4, 6, 7)}
        assert len(meshes) == 1
        assert len({by_name(document, 'arcade-%s-%d' % (side, k))['mesh'] for side in ('south', 'north') for k in (2, 3, 4, 6, 7)}) == 1

    def test_the_whole_church_stays_in_its_footprint(self, site, plan):
        wf = site.church.models['west-front']
        low, high = wf.bounds()
        assert low[0] >= -plan.nave_half - 0.3 and high[0] <= plan.nave_half + 0.3
        assert high[1] <= 40.0


class TestTheDoors:
    def test_every_door_is_a_pair_of_nodes_one_shown(self, document):
        for door in DOOR_NAMES:
            closed, opened = by_name(document, door + '-closed'), by_name(document, door + '-open')
            assert visible(closed) != visible(opened), door

    def test_the_great_doors_start_shut_and_their_open_pair_carries_the_zones(self, document):
        assert visible(by_name(document, 'great-door-closed')) and not visible(by_name(document, 'great-door-open'))
        below = names_under(document, 'great-door-open')
        assert {'great-door-near', 'great-door-far'} <= set(below)

    def test_the_wicket_exists_only_while_the_great_doors_are_shut(self, document):
        assert {'wicket-closed', 'wicket-open'} <= set(names_under(document, 'great-door-closed'))
        assert 'wicket-closed' not in names_under(document, 'great-door-open')

    def test_the_wicket_has_its_own_zone_in_its_open_node(self, document):
        assert 'wicket-near' in names_under(document, 'wicket-open')

    def test_the_hidden_leaf_does_not_collide_and_the_shown_one_does(self, document):
        for name in ('great-door-closed-right', 'great-door-closed-left'):
            assert by_name(document, name).get('extras', {}).get('OGLC_collides', True) is True
        for name in ('great-door-open-right', 'great-door-open-left'):
            assert by_name(document, name)['extras']['OGLC_collides'] is False

    def test_opening_the_doors_swaps_the_collision(self, hero_lib):
        built = build_cathedral(hero_lib, style='gothic', door_open=True, wicket_open=True, cloister_open=True)
        document = document_of(built.root)
        assert visible(by_name(document, 'great-door-open')) and not visible(by_name(document, 'great-door-closed'))
        assert by_name(document, 'great-door-closed-right')['extras']['OGLC_collides'] is False
        assert by_name(document, 'cloister-door-open-leaf').get('extras', {}).get('OGLC_collides', True) is True

    def test_the_cloister_door_is_in_the_south_aisle_wall(self, document, plan):
        node = by_name(document, 'cloister-door-closed-leaf')
        x, _y, z = node['translation']
        assert plan.aisle_x < x < plan.outer_x and abs(z - plan.door_bay_z()) <= 0.9


class TestTheZones:
    def block(self, document, name):
        return by_name(document, name)['extensions']['OGLC_zone']['extensions']

    def test_the_church_shows_its_interior_to_a_camera_inside_and_lights_it(self, document):
        block = self.block(document, 'church-inside')
        assert VISIBILITY in block and LIGHTS in block
        assert by_name(document, 'church-inside')['extensions']['OGLC_zone']['environment']['intensity'] == INDOOR_SKY

    def test_the_interior_is_hidden_from_outside_and_shown_by_the_zones(self, document):
        interior = next(i for i, n in enumerate(document['nodes']) if n.get('name') == 'church-interior')
        for name in ('church-inside', 'great-door-near', 'wicket-near', 'cloister-door-near'):
            assert self.block(document, name)[VISIBILITY] == {'nodes': [interior], 'visible': True}, name

    def test_the_stand_in_is_shown_far_from_an_open_door_and_hidden_near_it(self, document):
        standin = next(i for i, n in enumerate(document['nodes']) if n.get('name') == 'church-standin')
        assert self.block(document, 'great-door-far')[VISIBILITY] == {'nodes': [standin], 'visible': True}
        assert self.block(document, 'great-door-near-hide')[VISIBILITY] == {'nodes': [standin], 'visible': False}
        assert by_name(document, 'church-standin')['extras']['OGLC_collides'] is False
        assert NEAR < 20.0


class TestTheFurnishings:
    def test_the_main_floor_has_no_seat_and_every_balcony_bench_is_reserved(self, document, plan):
        benches = [n for n in document['nodes'] if re.fullmatch(r'bench-(south|north)-\d-\d', str(n.get('name', '')))]
        assert len(benches) == 2 * len(plan.balcony_bays) * len(plan.balcony_rows())
        for node in benches:
            assert node['translation'][1] == pytest.approx(plan.balcony)
            assert node['extras']['seat'] is True and node['extras']['reserved'] is True
        reserved = [n for n in document['nodes'] if n.get('extras', {}).get('reserved')]
        assert len(reserved) == len(benches) and all(n['translation'][1] >= plan.balcony - 1e-6 for n in reserved)

    def test_the_altar_the_font_the_lectern_and_the_statue_say_what_they_are(self, document):
        for node, prop in (('altar', 'altar'), ('font', 'font'), ('lectern', 'lectern'), ('statue-goddess-high', 'statue')):
            assert by_name(document, node)['extras']['prop'] == prop
        assert by_name(document, 'statue-goddess-high')['extras']['deity'] == 'Silver Huntress'

    def test_the_windows_say_what_their_glass_shows(self, document):
        centre = by_name(document, 'window-apse-4')
        assert centre['extras']['window'] == 'apse-4' and centre['extras']['subject'] == 'the Silver Huntress'
        assert by_name(document, 'window-rose')['extras']['subject'].startswith('her emblem')

    def test_the_bell_hangs_in_the_south_tower_as_a_prop(self, document):
        assert by_name(document, 'bell')['extras']['prop'] == 'bell'


def self_block(document):
    return by_name(document, 'church-inside')['extensions']['OGLC_zone']['extensions']


class TestTheLights:
    def test_the_church_lights_stay_within_the_budget(self, document):
        lights = [n for n in document['nodes'] if str(n.get('name', '')).startswith('light-') and not n['name'].startswith('light-nun')]
        church = [n for n in lights if n['name'].split('-', 1)[1] in ('chandelier-1', 'chandelier-3', 'chandelier-5', 'chandelier-7', 'altar', 'sanctuary-lamp', 'glass-1', 'glass-3', 'glass-5', 'glass-7', 'glass-goddess', 'rose')]
        assert len(church) <= LIGHT_BUDGET
        assert len(self_block(document)[LIGHTS]['nodes']) == len(church)


class TestTheCameras:
    def test_the_views_name_the_church_the_nunnery_and_the_close(self):
        names = [v.name for v in VIEWS]
        assert len(names) == len(set(names))
        assert {'church-west', 'church-nave', 'church-balcony', 'church-altar', 'church-apse-glass'} <= set(names)
        assert any(n.startswith('nunnery') for n in names) and any(n.startswith('yard') for n in names)
