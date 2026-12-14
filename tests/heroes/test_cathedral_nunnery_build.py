"""The nunnery as nodes of the site's document: the levels, the zones that show its rooms, the porter's door that opens, the furniture as separate nodes and the lights."""
import json
import struct

import pytest
from OpenGLContext.loaders.gltf.writer import write_glb

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.cathedral.nunnery_build import FAR, NEAR, VIEWS, build_nunnery
from openglcontext_towns.heroes.cathedral.nunnery_plan import (
    EXTERIOR_TRIANGLES,
    LIGHT_BUDGET,
    NODE_BUDGET,
    SHELL_TRIANGLES,
    UPPER,
    NunneryPlan,
)
from openglcontext_towns.heroes.cathedral.site import SitePlan


@pytest.fixture(scope='module')
def site():
    return SitePlan()


@pytest.fixture(scope='module')
def plan(site):
    return NunneryPlan(site=site)


@pytest.fixture(scope='module')
def part(hero_lib, site):
    return build_nunnery(hero_lib, MaterialCache(hero_lib), site)


@pytest.fixture(scope='module')
def part_open(hero_lib, site):
    return build_nunnery(hero_lib, MaterialCache(hero_lib), site, door_open=True)


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node.children)
        yield from walk(getattr(node, 'lod', None) or [])


def by_name(part, name):
    return next(node for node in walk(part.nodes) if node.name == name)


def document_of(part):
    from OpenGLContext.loaders.gltf.writer import SceneNode
    data = write_glb([SceneNode(name='close', children=part.nodes)])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


@pytest.fixture(scope='module')
def document(part):
    return document_of(part)


def index_of(document, name):
    return next(i for i, node in enumerate(document['nodes']) if node.get('name') == name)


def zone_of(document, name):
    return next(node for node in document['nodes'] if node.get('name') == name)


class TestWhatIsBuilt:
    def test_every_piece_of_the_layout_has_a_model_the_goddess_in_the_oratory_among_them(self, part):
        assert part.missing == []
        assert any(p.name == 'statue_goddess_small' for p in part.placements)

    def test_the_exterior_has_three_levels_each_at_least_a_third_simpler(self, part):
        counts = [part.models['nunnery-exterior'].triangles(k) for k in range(3)]
        assert counts[1] <= 2 / 3 * counts[0] and counts[2] <= 2 / 3 * counts[1] and counts[2] > 0
        assert all(a <= b for a, b in zip(counts, EXTERIOR_TRIANGLES, strict=True)), counts

    def test_each_floors_shell_has_two_levels_the_second_at_least_a_third_simpler(self, part):
        for name in ('nunnery-ground-shell', 'nunnery-upper-shell'):
            model = part.models[name]
            counts = [model.triangles(k) for k in range(2)]
            assert len(model.levels) == 2 and counts[1] <= 2 / 3 * counts[0], (name, counts)
            assert all(a <= b for a, b in zip(counts, SHELL_TRIANGLES, strict=True)), counts

    def test_the_stand_in_is_a_panel_for_each_opening(self, part, plan):
        openings = [o for o in plan.openings() if o.kind != 'hearth' and o.wall in ('north', 'south', 'west', 'east')]
        assert part.models['nunnery-standin'].triangles(0) == 2 * len(openings)

    def test_the_walks_have_three_levels_that_get_simpler(self, part):
        for name in ('nunnery-walk', 'nunnery-crosswalk'):
            counts = [part.models[name].triangles(k) for k in range(3)]
            assert counts[0] > counts[1] > counts[2] > 0, name

    def test_the_node_count_stays_inside_its_budget(self, part):
        assert sum(1 for _ in walk(part.nodes)) <= NODE_BUDGET

    def test_every_node_that_is_not_a_zone_or_a_light_has_a_name(self, part):
        assert all(node.name for node in walk(part.nodes))


class TestTheFurniture:
    def test_every_placement_is_a_node_of_its_own_with_its_prop_and_room_for_a_game(self, part):
        placed = [p for p in part.placements if p.name not in part.missing]
        for p in placed:
            node = by_name(part, p.node)
            assert node.extras['prop'] and node.extras['room'] == p.room, p.node

    def test_a_piece_a_walker_passes_through_says_so(self, part):
        for p in part.placements:
            if p.name in part.missing:
                continue
            extras = by_name(part, p.node).extras
            assert (extras.get('OGLC_collides') is False) == (not p.solid), p.node

    def test_identical_pieces_share_one_model(self, part):
        placed = [p for p in part.placements if p.name not in part.missing]
        assert len(placed) > 3 * len({p.name for p in placed})
        assert set(part.models) >= {p.name for p in placed}

    def test_each_piece_is_in_the_group_of_its_floor(self, part, plan):
        ground, upper = {n.name for n in part.named['nunnery-ground'].children}, {n.name for n in part.named['nunnery-upper'].children}
        for p in part.placements:
            if p.name in part.missing:
                continue
            assert p.node in (upper if plan.rooms()[p.room].level == UPPER else ground), p.node


class TestTheDoor:
    def test_it_is_a_pair_of_nodes_one_of_which_is_shown(self, part, part_open):
        assert part.named['nunnery-door-closed'].visible and not part.named['nunnery-door-open'].visible
        assert not part_open.named['nunnery-door-closed'].visible and part_open.named['nunnery-door-open'].visible

    def test_the_leaves_of_the_hidden_state_do_not_collide(self, part, part_open):
        for built, hidden in ((part, 'nunnery-door-open'), (part_open, 'nunnery-door-closed')):
            leaves = built.named[hidden].children
            assert [leaf for leaf in leaves if leaf.mesh is not None]
            assert all(leaf.extras['OGLC_collides'] is False for leaf in leaves if leaf.mesh is not None)
        shown = [leaf for leaf in part.named['nunnery-door-closed'].children if leaf.mesh is not None]
        assert all(leaf.extras.get('OGLC_collides', True) is not False for leaf in shown)

    def test_the_zones_that_show_the_hall_before_the_open_door_are_its_children(self, part):
        names = {c.name for c in part.named['nunnery-door-open'].children}
        assert {'nunnery-door-near', 'nunnery-door-near-hide'} <= names

    def test_the_other_doors_have_a_leaf_standing_open_that_does_not_collide(self, part):
        leaves = [n for n in part.nodes if n.name and n.name.endswith('-leaf')]
        assert len(leaves) == 6 and all(n.extras['OGLC_collides'] is False for n in leaves)

    def test_the_door_lamp_hangs_at_the_porters_door(self, part, plan):
        lamp = plan.lanterns()[0]
        node = part.named['nunnery-door-lantern']
        assert lamp.name == 'door-lantern' and node.translation[1] == pytest.approx(lamp.y + 0.67)


class TestTheZones:
    def test_the_rooms_and_the_stand_in_start_hidden_until_a_zone_shows_them(self, document):
        shown = set()
        for node in document['nodes']:
            block = node.get('extensions', {}).get('OGLC_zone', {}).get('extensions', {}).get('KHR_node_visibility')
            if block and block['visible']:
                shown |= set(block['nodes'])
        assert {index_of(document, n) for n in ('nunnery-ground', 'nunnery-upper', 'nunnery-standin')} <= shown

    def test_a_camera_on_each_floor_sees_that_floor_and_not_the_stand_in(self, document):
        ground = zone_of(document, 'nunnery-ground-view')['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
        assert ground == {'nodes': [index_of(document, 'nunnery-ground')], 'visible': True}
        upper = zone_of(document, 'nunnery-upper-view')['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
        assert upper == {'nodes': [index_of(document, 'nunnery-upper')], 'visible': True}
        for name, other in (('nunnery-ground-hide', 'nunnery-upper'), ('nunnery-upper-hide', 'nunnery-ground')):
            hide = zone_of(document, name)['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
            assert hide == {'nodes': [index_of(document, 'nunnery-standin'), index_of(document, other)], 'visible': False}

    def test_the_hall_and_the_landing_show_both_floors_so_the_stair_can_be_seen_up_and_down(self, document):
        for name in ('nunnery-hall-view', 'nunnery-landing-view'):
            shown = zone_of(document, name)['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
            assert set(shown['nodes']) == {index_of(document, 'nunnery-ground'), index_of(document, 'nunnery-upper')}

    def test_a_zone_that_hides_the_stand_in_outranks_the_one_that_shows_it(self, document):
        far = zone_of(document, 'nunnery-far')['extensions']['OGLC_zone']['priority']
        near = zone_of(document, 'nunnery-near-hide')['extensions']['OGLC_zone']['priority']
        shows = zone_of(document, 'nunnery-near')['extensions']['OGLC_zone']['priority']
        assert near > shows > far

    def test_the_near_and_far_zones_reach_the_distances_they_say(self, document, plan):
        shapes = document['extensions']['KHR_implicit_shapes']['shapes']

        def size(name):
            return shapes[zone_of(document, name)['extensions']['OGLC_zone']['shape']]['box']['size']

        assert size('nunnery-near')[0] == pytest.approx(plan.width + 2 * NEAR) and size('nunnery-far')[2] == pytest.approx(plan.length + 2 * FAR)

    def test_the_floors_zones_sit_in_their_floors(self, document, plan, site):
        ox, oz = site.range.centre
        shapes = document['extensions']['KHR_implicit_shapes']['shapes']

        def extent(name):
            node = zone_of(document, name)
            box = shapes[node['extensions']['OGLC_zone']['shape']]['box']['size']
            t = node['translation']
            return [(t[i] - box[i] / 2, t[i] + box[i] / 2) for i in range(3)]

        (x0, x1), (y0, y1), (z0, z1) = extent('nunnery-ground-view')
        assert x0 <= ox - plan.x_in and x1 >= ox + plan.x_in and z0 <= oz - plan.z_in and z1 >= oz + plan.z_in
        assert y0 <= 0.01 and plan.ground_clear < y1 <= plan.floor_up + 0.01
        (_a, _b), (y0, y1), _c = extent('nunnery-upper-view')
        assert y0 <= plan.floor_up + 0.01 and y1 >= plan.plate

    def test_the_stair_zone_covers_the_halls_stair(self, document, plan, site):
        ox, oz = site.range.centre
        shapes = document['extensions']['KHR_implicit_shapes']['shapes']
        node = zone_of(document, 'nunnery-hall-view')
        box = shapes[node['extensions']['OGLC_zone']['shape']]['box']['size']
        z0, z1 = node['translation'][2] - box[2] / 2, node['translation'][2] + box[2] / 2
        assert z0 <= oz + plan.stair.top and z1 >= oz + plan.stair.foot


class TestTheLights:
    def test_there_are_no_more_lights_than_the_budget(self, part):
        lights = [n for n in walk(part.nodes) if n.light is not None]
        assert len(lights) == len(NunneryPlan().lanterns()) <= LIGHT_BUDGET

    def test_every_light_is_lit_by_the_one_zone_that_covers_the_range(self, document, plan):
        zone = zone_of(document, 'nunnery-lights')['extensions']['OGLC_zone']
        lit = zone['extensions']['KHR_lights_punctual']['nodes']
        names = {document['nodes'][i]['name'] for i in lit}
        assert len(names) == len(plan.lanterns()) and all(n.startswith('light-nunnery-') for n in names)

    def test_each_light_is_at_its_place_in_the_close(self, part, plan, site):
        ox, oz = site.range.centre
        for lamp in plan.lanterns():
            node = by_name(part, 'light-nunnery-' + lamp.name)
            assert node.translation == pytest.approx((ox + lamp.x, lamp.y, oz + lamp.z))


class TestTheViews:
    def test_there_is_a_camera_for_each_part_the_brief_names(self):
        names = {v.name for v in VIEWS}
        assert {'nunnery-plaza', 'nunnery-garth', 'nunnery-walk', 'nunnery-cell', 'nunnery-library', 'nunnery-study-hall', 'nunnery-kitchen', 'nunnery-refectory', 'nunnery-abbess',
                'nunnery-oratory', 'nunnery-stair'} <= names

    def test_a_camera_in_a_room_stands_inside_that_room(self, plan, site):
        ox, oz = site.range.centre
        rooms = {'nunnery-cell': 'cell-w1', 'nunnery-library': 'library', 'nunnery-study-hall': 'study-hall', 'nunnery-kitchen': 'kitchen', 'nunnery-refectory': 'refectory',
                 'nunnery-abbess': 'abbess', 'nunnery-oratory': 'oratory', 'nunnery-stair': 'hall', 'nunnery-washroom': 'washroom', 'nunnery-corridor': 'corridor'}
        for view in VIEWS:
            if view.name not in rooms:
                continue
            room = plan.rooms()[rooms[view.name]]
            x, y, z = view.eye
            assert room.x0 <= x - ox <= room.x1 and room.z0 <= z - oz <= room.z1, view.name
            assert room.floor + 1.2 <= y <= room.floor + room.height - 0.3, view.name

    def test_the_cameras_outside_stand_outside_the_walls(self, plan, site):
        ox, oz = site.range.centre
        for name in ('nunnery-plaza', 'nunnery-garth'):
            view = next(v for v in VIEWS if v.name == name)
            x, _, z = view.eye
            assert abs(x - ox) > plan.x_out or abs(z - oz) > plan.z_out
