"""The magic shop as a document: the levels, the zones that show its rooms, the doors that open, the stock as separate nodes and the lights."""
import json
import math
import re
import struct

import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.scenegraph.zone import LIGHTS, VISIBILITY

from openglcontext_towns.heroes.shop.build import INDOOR_SKY, VIEWS, build_shop, coverage, write_shop
from openglcontext_towns.heroes.shop.motion import pivot_name
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.workshop_layout import workshop_lamps

#: The name of a node that places an item, not one of its coarser levels.
ITEM_NODE = re.compile(r'item-[a-z_]+-\d+')


@pytest.fixture(scope='module')
def shop(hero_lib):
    return build_shop(hero_lib, ground=False)


def document_of(built):
    data = write_glb([built.root])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length]), data


@pytest.fixture(scope='module')
def written(shop):
    return document_of(shop)


def by_name(document, name):
    return next(node for node in document['nodes'] if node.get('name') == name)


def index_of(document, name):
    return next(i for i, node in enumerate(document['nodes']) if node.get('name') == name)


class TestWhatIsBuilt:
    def test_every_piece_of_the_layout_has_a_model(self, shop):
        assert shop.missing == []

    def test_the_exterior_has_three_levels_that_get_simpler(self, shop):
        counts = [shop.triangles('exterior', k) for k in range(3)]
        assert counts[0] > counts[1] > counts[2] > 0
        assert counts[2] < 0.35 * counts[0]

    def test_the_shells_have_two_levels_each(self, shop):
        for name in ('shop-room-shell', 'storeroom-shell', 'workshop-shell'):
            assert len(shop.models[name].levels) == 2
            assert shop.triangles(name, 1) < shop.triangles(name, 0)

    def test_the_stand_in_room_is_a_few_hundred_triangles(self, shop):
        assert 20 < shop.triangles('standin') < 600

    def test_the_whole_building_stands_inside_its_footprint_and_the_overhangs(self, shop):
        plan = ShopPlan()
        low, high = shop.models['exterior'].bounds()
        assert low[0] > plan.x_left - 1.0 and high[0] < plan.x_right + 1.0
        assert low[2] > plan.z_rear - 1.0 and high[2] < plan.front_plane(2) + plan.gable_over + 0.8
        assert -0.2 < low[1] < 0.3 and plan.ridge < high[1] < plan.ridge + 2.5

    def test_the_interior_shells_stay_inside_the_building(self, shop):
        plan = ShopPlan()
        for name in ('shop-room-shell', 'storeroom-shell', 'workshop-shell'):
            low, high = shop.models[name].bounds()
            assert low[0] > plan.x_left - 0.05 and high[0] < plan.x_right + 0.15, name
            assert low[2] > plan.z_rear - 0.05 and high[2] < plan.front_plane(1) + 0.15, name

    def test_every_item_is_a_node_of_its_own_with_its_extras(self, shop, written):
        document, _ = written
        nodes = {n['name']: n for n in document['nodes'] if 'name' in n}
        items = shop.items()
        assert len(items) >= 150
        for p in items:
            extras = nodes[p.node]['extras']['item']
            assert set(extras) == {'name', 'kind', 'price', 'tags'} and extras['kind'] == p.name

    def test_items_of_one_kind_share_one_mesh_and_one_set_of_levels(self, written):
        document, _ = written
        jars = [n for n in document['nodes'] if ITEM_NODE.fullmatch(n.get('name', '')) and n['name'].startswith('item-eye_jar-')]
        assert len(jars) >= 3
        assert len({n['mesh'] for n in jars}) == 1
        assert len({tuple(document['nodes'][i]['mesh'] for i in n['extensions']['MSFT_lod']['ids']) for n in jars}) == 1

    def test_the_item_nodes_are_not_baked_together(self, shop, written):
        document, _ = written
        item_nodes = [n for n in document['nodes'] if ITEM_NODE.fullmatch(n.get('name', ''))]
        assert len(item_nodes) == len(shop.items())
        meshes = {n['mesh'] for n in item_nodes}
        assert len(meshes) < len(item_nodes) / 4


class TestLevelsOfDetail:
    def test_the_exterior_switches_by_screen_coverage(self, written):
        document, _ = written
        node = by_name(document, 'exterior')
        assert len(node['extensions']['MSFT_lod']['ids']) == 2
        figures = node['extras']['MSFT_screencoverage']
        assert figures[0] > figures[1] > figures[2] == 0.0

    def test_a_small_item_changes_level_sooner_than_a_fitting(self, written):
        document, _ = written
        item = by_name(document, 'item-eye_jar-1')['extras']['MSFT_screencoverage']
        counter = by_name(document, 'shop_counter_carved-1')['extras']['MSFT_screencoverage']
        assert item[0] < counter[0] and item[2] == counter[2] == 0.0

    def test_coverage_figures_fall_with_distance_and_grow_with_size(self):
        small, large = coverage(1.0, 10.0, 40.0), coverage(4.0, 10.0, 40.0)
        assert small[0] > small[1] > small[2] == 0.0 and large[0] > small[0]


class TestTheRoomsAreShownByZones:
    def zone(self, document, name):
        return by_name(document, name)['extensions']['OGLC_zone']

    def test_each_ground_floor_room_has_a_zone_that_shows_it(self, written):
        document, _ = written
        for zone, room in (('shop-view', 'interior-shop'), ('storeroom-view', 'interior-storeroom')):
            assert self.zone(document, zone)['extensions']['KHR_node_visibility'] == {'nodes': [index_of(document, room)], 'visible': True}

    def test_a_camera_on_the_ground_floor_has_the_light_of_indoors_and_no_stand_in(self, written):
        document, _ = written
        indoors = self.zone(document, 'inside-view')
        assert indoors['environment'] == {'intensity': INDOOR_SKY} and 'KHR_node_visibility' not in indoors.get('extensions', {})
        hide = self.zone(document, 'inside-hide')['extensions']['KHR_node_visibility']
        assert hide == {'nodes': [index_of(document, 'standin')], 'visible': False}

    def test_a_camera_in_the_workshop_sees_it_and_the_storeroom_below(self, written):
        document, _ = written
        shown = self.zone(document, 'workshop-view')['extensions']['KHR_node_visibility']
        assert set(shown['nodes']) == {index_of(document, 'workshop'), index_of(document, 'interior-storeroom')} and shown['visible'] is True

    def test_a_camera_in_the_attic_and_one_by_the_stair_see_the_workshop(self, written):
        document, _ = written
        for name in ('attic-view', 'stair-view'):
            assert self.zone(document, name)['extensions']['KHR_node_visibility']['nodes'] == [index_of(document, 'workshop')]

    def test_the_zones_sit_in_the_rooms_they_name(self, written):
        document, _ = written
        plan = ShopPlan()
        shapes = document['extensions']['KHR_implicit_shapes']['shapes']

        def extent(name):
            node = by_name(document, name)
            size = shapes[node['extensions']['OGLC_zone']['shape']]['box']['size']
            t = node['translation']
            return [(t[i] - size[i] / 2, t[i] + size[i] / 2) for i in range(3)]

        (x0, x1), (y0, y1), _z = extent('inside-view')
        assert x0 <= plan.inner_left and x1 >= plan.inner_right and y0 <= 0.2 and plan.ground_clear < y1 <= plan.workshop_floor + 0.2
        (_x0, _x1), (y0, y1), _z = extent('workshop-view')
        assert y0 <= plan.workshop_floor + 0.5 and y1 >= plan.workshop_floor + plan.workshop_clear
        (sx0, sx1), (sy0, sy1), (sz0, sz1) = extent('stair-view')
        stair = plan.stair
        assert sx0 <= stair.x0 - 1.0 and sx1 >= stair.x1 and sz0 <= stair.top and sz1 >= stair.foot and sy0 <= 0.1 and sy1 >= plan.workshop_floor - 0.1

    def test_the_door_zones_show_the_shop_near_and_the_stand_in_far(self, written):
        document, _ = written
        near = self.zone(document, 'door-near')['extensions']['KHR_node_visibility']
        far = self.zone(document, 'door-far')['extensions']['KHR_node_visibility']
        assert near['nodes'] == [index_of(document, 'interior-shop')] and far['nodes'] == [index_of(document, 'standin')]

    def test_the_window_zones_do_the_same_through_the_glass(self, written):
        document, _ = written
        near = self.zone(document, 'window-near')['extensions']['KHR_node_visibility']
        far = self.zone(document, 'window-far')['extensions']['KHR_node_visibility']
        assert near['nodes'] == [index_of(document, 'interior-shop')] and far['nodes'] == [index_of(document, 'standin')]
        hide = self.zone(document, 'window-near-hide')
        assert hide['extensions']['KHR_node_visibility'] == {'nodes': [index_of(document, 'standin')], 'visible': False}
        assert hide['priority'] > self.zone(document, 'window-far')['priority']

    def test_the_door_zones_are_under_the_open_door_which_starts_hidden(self, written):
        document, _ = written
        opened = by_name(document, 'door-open')
        assert opened['extensions']['KHR_node_visibility'] == {'visible': False}
        assert {index_of(document, n) for n in ('door-near', 'door-near-hide', 'door-far')} <= set(opened['children'])

    def test_the_zones_that_look_through_the_storeroom_door_are_under_the_open_door(self, written):
        document, _ = written
        opened = by_name(document, 'store-door-open')
        names = ('store-door-from-shop', 'store-door-from-storeroom', 'store-door-from-street', 'store-door-from-trap')
        assert {index_of(document, n) for n in names} <= set(opened['children'])

    def test_the_door_zones_overlap_so_that_no_camera_is_in_neither(self, written):
        document, _ = written
        shapes = document['extensions']['KHR_implicit_shapes']['shapes']
        near, far = by_name(document, 'door-near'), by_name(document, 'door-far')
        near_end = near['translation'][2] + shapes[near['extensions']['OGLC_zone']['shape']]['box']['size'][2] / 2
        far_start = far['translation'][2] - shapes[far['extensions']['OGLC_zone']['shape']]['box']['size'][2] / 2
        assert far_start < near_end


class TestTheDoors:
    @pytest.mark.parametrize(('pair', 'flag'), [('door', 'door_open'), ('store-door', 'store_door_open')])
    def test_each_starts_shut_or_open_as_asked(self, hero_lib, pair, flag):
        for opened in (False, True):
            document, _ = document_of(build_shop(hero_lib, ground=False, **{flag: opened}))
            assert ('extensions' in by_name(document, pair + '-closed')) is opened
            assert ('extensions' in by_name(document, pair + '-open')) is not opened

    def test_only_the_leaf_of_a_door_that_starts_shown_collides(self, hero_lib):
        for pair, flag in (('door', 'door_open'), ('store-door', 'store_door_open')):
            for opened in (False, True):
                document, _ = document_of(build_shop(hero_lib, ground=False, **{flag: opened}))
                shut, swung = by_name(document, pair + '-closed-leaf'), by_name(document, pair + '-open-leaf')
                assert shut.get('extras', {}).get('OGLC_collides', True) is (not opened)
                assert swung.get('extras', {}).get('OGLC_collides', True) is opened

    def test_the_front_leaf_hangs_at_the_right_jamb_and_fills_the_doorway(self, written):
        document, _ = written
        plan = ShopPlan()
        door = plan.opening('front-door')
        leaf = by_name(document, 'door-closed-leaf')
        from openglcontext_towns.heroes.shop.door import FRONT_LEAF
        assert leaf['translation'][0] == pytest.approx(door.x1, abs=0.05)
        assert FRONT_LEAF[0] == pytest.approx(door.width, abs=0.1)

    def test_the_swung_leaf_stands_at_the_hinge_of_the_shut_one_and_turns_into_the_room(self, written):
        document, _ = written
        for pair in ('door', 'store-door'):
            shut, swung = by_name(document, pair + '-closed-leaf'), by_name(document, pair + '-open-leaf')
            assert shut['translation'] == swung['translation'] and shut['rotation'] != swung['rotation']
        assert by_name(document, 'door-open-leaf')['rotation'][1] < 0.0 < by_name(document, 'store-door-open-leaf')['rotation'][1]

    def test_the_storeroom_door_is_in_the_partition_where_the_plan_cuts_it(self, written):
        document, _ = written
        plan = ShopPlan()
        leaf = by_name(document, 'store-door-closed-leaf')
        z0, z1 = plan.partition_z
        assert z1 < leaf['translation'][2] < z0
        assert leaf['translation'][0] == pytest.approx(plan.opening('storeroom-door').x0, abs=0.05)


class TestTheLights:
    def test_every_lantern_and_fire_of_the_plan_is_a_punctual_light(self, written):
        document, _ = written
        plan = ShopPlan()
        glows = len(workshop_lamps(plan)) - sum(lamp.level == 1 for lamp in plan.lanterns())
        assert glows == 3
        assert len(document['extensions']['KHR_lights_punctual']['lights']) == len(plan.lanterns()) + len(plan.cellar.lanterns()) + glows

    def test_the_lights_inside_are_in_the_zone_and_the_door_lights_are_outside_it(self, written):
        document, _ = written
        plan = ShopPlan()
        inside = [lamp for lamp in plan.lanterns() if not lamp.name.startswith('door-')]
        glows = len(workshop_lamps(plan)) - sum(lamp.level == 1 for lamp in plan.lanterns())
        block = by_name(document, 'inside-lights')['extensions']['OGLC_zone']
        assert len(block['extensions']['KHR_lights_punctual']['nodes']) == len(inside) + glows

    def test_the_rooms_are_pooled_light_in_the_dark(self):
        plan = ShopPlan()
        shop_lamps = [lamp for lamp in plan.lanterns() if lamp.level == 0 and plan.rooms()['shop'].contains(lamp.x, lamp.z)]
        room = plan.rooms()['shop']
        corners = [(x, z) for x in (room.x0 + 0.3, room.x1 - 0.3) for z in (room.z0 + 0.3, room.z1 - 0.3)]
        assert max(lamp.range for lamp in shop_lamps) <= 4.0
        assert any(all(math.hypot(x - lamp.x, z - lamp.z) > lamp.range for lamp in shop_lamps) for x, z in corners)


class TestTheCamerasAndTheFile:
    def test_the_views_are_the_ones_the_brief_names(self):
        assert {v.name for v in VIEWS} == {'street', 'door', 'shop', 'shelves', 'storeroom', 'stairs', 'workshop', 'trapdoor', 'cellar', 'sewer', 'aerial'}

    def test_each_view_stands_in_the_room_it_is_named_for(self):
        plan = ShopPlan()
        eyes = {v.name: v.eye for v in VIEWS}
        rooms = plan.rooms()
        assert rooms['shop'].contains(eyes['shop'][0], eyes['shop'][2]) and rooms['shop'].contains(eyes['shelves'][0], eyes['shelves'][2])
        assert rooms['storeroom'].contains(eyes['storeroom'][0], eyes['storeroom'][2]) and rooms['storeroom'].contains(eyes['stairs'][0], eyes['stairs'][2])
        assert rooms['workshop'].contains(eyes['workshop'][0], eyes['workshop'][2]) and eyes['workshop'][1] > plan.workshop_floor + 1.4
        assert eyes['street'][2] > 3.0 and eyes['aerial'][1] > plan.ridge
        cellar = plan.cellar.rooms()
        assert cellar['cellar'].contains(eyes['cellar'][0], eyes['cellar'][2]) and cellar['cellar'].floor + 1.5 < eyes['cellar'][1] < plan.cellar.crown
        assert cellar['sewer'].contains(eyes['sewer'][0], eyes['sewer'][2]) and rooms['storeroom'].contains(eyes['trapdoor'][0], eyes['trapdoor'][2])

    def test_the_loader_makes_the_zones_and_their_settings(self, written):
        _document, data = written
        scene = loader.load_gltf(data, base_url='http://example/shop.glb')
        assert len(scene.zones) == 22
        assert sum(zone.setting(VISIBILITY) is not None for zone in scene.zones) == 20
        assert sum(zone.setting(LIGHTS) is not None for zone in scene.zones) == 4

    def test_the_file_is_written_with_its_cameras_and_a_title(self, hero_lib, tmp_path):
        path = tmp_path / 'shop.glb'
        write_shop(path, hero_lib, ground=False)
        data = path.read_bytes()
        length = struct.unpack('<I', data[12:16])[0]
        document = json.loads(data[20:20 + length])
        assert {c['name'] for c in document['cameras']} >= {v.name for v in VIEWS} or sum(1 for n in document['nodes'] if 'camera' in n) == len(VIEWS)
        assert by_name(document, 'hand-and-eye')['extras']['title'] == 'The Hand and Eye'

    def test_the_ground_is_left_out_on_request(self, hero_lib):
        without = build_shop(hero_lib, ground=False)
        assert 'ground' not in without.models
        with_ground = build_shop(hero_lib, ground=True)
        assert with_ground.models['ground'].triangles(0) > 0


class TestTheWorkshopsFurnishing:
    def test_every_workshop_piece_has_a_model_and_a_node_under_the_workshop(self, shop, written):
        document, _ = written
        assert shop.missing == []
        workshop = by_name(document, 'workshop')
        under = set(workshop['children'])
        for p in shop.workshop_placements:
            if p.window:
                continue
            hung = any(n.get('name') == pivot_name(p.node) for n in document['nodes'])
            assert index_of(document, pivot_name(p.node) if hung else p.node) in under, p.node

    def test_each_window_has_a_drawn_and_an_open_wrapper_one_of_them_shown(self, shop, written):
        document, _ = written
        windows = {p.window for p in shop.workshop_placements if p.window}
        assert windows == {o.name for o in ShopPlan().windows(1)}
        for window in windows:
            drawn, opened = by_name(document, 'drape-%s-drawn' % window), by_name(document, 'drape-%s-open' % window)
            assert ('extensions' in drawn) is not ('extensions' in opened)
            assert 'extensions' in drawn and drawn['extensions']['KHR_node_visibility'] == {'visible': False}
            assert len(drawn['children']) == 1 and len(opened['children']) == 1

    def test_the_drapes_can_start_drawn(self, hero_lib):
        document, _ = document_of(build_shop(hero_lib, ground=False, drapes='drawn'))
        assert 'extensions' not in by_name(document, 'drape-workshop-window-1-drawn')
        assert by_name(document, 'drape-workshop-window-1-open')['extensions']['KHR_node_visibility'] == {'visible': False}

    def test_the_workshops_lamps_are_lights_in_the_building(self, written):
        document, _ = written
        names = {n.get('name') for n in document['nodes']}
        assert {'light-workshop-%d' % k for k in range(1, 7)} <= names and 'light-workshop-fire' in names

    def test_the_engine_finds_a_control_for_every_window(self, written):
        from openglcontext_towns.heroes.shop.drapecontrol import drape_controls
        _document, data = written
        scene = loader.load_gltf(data, base_url='http://example/shop.glb')
        controls = drape_controls(scene)
        assert set(controls) == {o.name for o in ShopPlan().windows(1)}
        control = controls['workshop-window-2']
        before = control.is_drawn
        control.toggle()
        assert control.is_drawn is not before

    def test_the_storeroom_is_stocked(self, shop):
        store = [p for p in shop.placements if p.is_item and p.room == 'store']
        crates = [p for p in shop.placements if p.name == 'store_crate' or p.name.startswith('store_crate_sigil_')]
        assert len(store) >= 300 and len(crates) >= 50
