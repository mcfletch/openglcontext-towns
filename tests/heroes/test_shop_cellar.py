"""The cellar as a document: its models, the trapdoor and the sewer door as pairs of states, the zones that show it, its lights and the pieces that furnish it."""
import json
import math
import struct

import numpy as np
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.writer import write_glb

from openglcontext_towns.heroes.doorcontrol import DoorControl
from openglcontext_towns.heroes.furnishings_cellar import CELLAR_PROPS
from openglcontext_towns.heroes.furnishings_shop import SHOP_PIECES
from openglcontext_towns.heroes.shop import cellar_door
from openglcontext_towns.heroes.shop.build import build_shop
from openglcontext_towns.heroes.shop.cellar_layout import STASH, cellar_layout
from openglcontext_towns.heroes.shop.cellar_plan import LANTERN_CENTRE
from openglcontext_towns.heroes.shop.plan import ShopPlan


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def shop(hero_lib):
    return build_shop(hero_lib, ground=False)


@pytest.fixture(scope='module')
def written(shop):
    data = write_glb([shop.root])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length]), data


def by_name(document, name):
    return next(node for node in document['nodes'] if node.get('name') == name)


def index_of(document, name):
    return next(i for i, node in enumerate(document['nodes']) if node.get('name') == name)


class TestTheModels:
    def test_the_shell_has_two_levels_that_get_simpler_and_stays_inside_the_cellar_and_the_sewer(self, shop, plan):
        model = shop.models['cellar-shell']
        assert len(model.levels) == 2 and 1500 < model.triangles(1) < model.triangles(0) < 40000
        low, high = model.bounds()
        rooms = plan.cellar.rooms()
        assert low[0] >= rooms['sewer'].x0 - 0.3 and high[0] <= rooms['sewer'].x1 + 0.3
        assert low[2] >= rooms['cellar'].z0 - 0.3 and high[2] <= rooms['sewer'].z1 + 0.1
        assert low[1] >= plan.cellar.channel_floor - 0.05 and high[1] <= 1.2  # the stair's handrail stands up out of the stairwell

    def test_the_trap_leaves_the_coaming_and_the_sewer_door_build_at_three_levels(self, shop):
        for name in ('cellar-trap-west', 'cellar-trap-east', 'cellar-trap-coaming', 'cellar-sewer-leaf'):
            counts = [shop.models[name].triangles(level) for level in range(3)]
            assert counts[0] > counts[1] >= counts[2] > 0 and counts[0] <= 2500, (name, counts)

    def test_the_east_leaf_carries_the_hasp_and_a_new_padlock_the_west_only_the_staple(self, shop):
        east = {p.extras['material'] for p in shop.models['cellar-trap-east'].levels[0].primitives}
        west = {p.extras['material'] for p in shop.models['cellar-trap-west'].levels[0].primitives}
        assert 'steel_bright' in east and 'steel_bright' not in west and 'cellar_rust' in east

    def test_the_sewer_door_has_a_lock_box_with_a_keyhole_bolts_a_peephole_and_a_padlock(self, shop):
        used = {p.extras['material'] for p in shop.models['cellar-sewer-leaf'].levels[0].primitives}
        assert {'door_oak', 'iron', 'cellar_iron_black', 'brass', 'steel_blued', 'plain_dark', 'cellar_rust'} <= used

    def test_every_cellar_piece_has_a_model_and_a_prop_that_says_what_it_is(self, shop):
        assert shop.missing == []
        for name, prop in CELLAR_PROPS.items():
            assert name in SHOP_PIECES and prop.kind and prop.name == name

    def test_the_sewer_water_and_the_vault_brick_are_drawn_materials(self, shop):
        used = {p.extras['material'] for p in shop.models['cellar-shell'].levels[0].primitives}
        assert {'sewer_water', 'cellar_brick', 'cellar_flags', 'cellar_chalk', 'cellar_ashlar', 'cellar_brick_dark'} <= used


class TestTheLayout:
    def test_the_pieces_stand_in_the_cellar_on_its_floor_and_clear_of_the_piers(self, plan):
        cellar = plan.cellar
        room = cellar.rooms()['cellar']
        piers = cellar.piers()
        for p in cellar_layout(plan):
            assert room.contains(p.x, p.z, -0.2) and cellar.floor - 1e-6 <= p.y <= 0.0, p.node
            if p.solid and p.name not in ('cellar_loose_stone', 'cellar_wall_shackles', 'cellar_door_bar'):
                assert not any(b.x0 + 0.05 < p.x < b.x1 - 0.05 and b.z0 + 0.05 < p.z < b.z1 - 0.05 for b in piers), p.node

    def test_the_node_names_are_unique_and_differ_from_the_storerooms(self, plan, shop):
        names = [p.node for p in cellar_layout(plan)]
        assert len(names) == len(set(names))
        assert not set(names) & {p.node for p in shop.placements}

    def test_the_altar_stands_at_the_rear_wall_with_candles_on_it_and_a_chalk_ring_before_it(self, plan):
        placements = cellar_layout(plan)
        altar = next(p for p in placements if p.name == 'cellar_altar')
        assert altar.z < plan.cellar.rooms()['cellar'].z0 + 1.0
        candles = [p for p in placements if p.name == 'cellar_candles']
        assert len(candles) == 3
        for c in candles:
            assert abs(c.x - altar.x) < 0.7 and c.y == pytest.approx(altar.y + 0.95)

    def test_a_crate_says_what_it_holds_and_the_trunk_is_locked(self, plan):
        placements = cellar_layout(plan)
        crates = [p for p in placements if p.name.startswith('store_crate_sigil_')]
        assert len(crates) >= 12
        for crate in crates:
            assert crate.extras()['container']['holds']
        trunk = next(p for p in placements if p.name == 'cellar_trunk')
        assert trunk.extras()['container']['locked'] is True

    def test_the_loose_stone_in_the_right_wall_names_what_is_behind_it(self, plan):
        placements = cellar_layout(plan)
        stone = next(p for p in placements if p.name == 'cellar_loose_stone')
        assert stone.x > plan.cellar.rooms()['cellar'].x1
        stash = stone.extras()['stash']
        assert stash == STASH and stash['hidden'] is True and len(stash['contents']) >= 3
        assert stone.extras()['prop']['kind'] == 'stash'

    def test_a_lantern_hangs_on_each_bracket_facing_the_hall(self, plan):
        placements = [p for p in cellar_layout(plan) if p.name == 'cellar_wall_lantern']
        brackets = plan.cellar.brackets()
        assert len(placements) == len(brackets)
        for p, b in zip(placements, brackets):
            assert p.yaw == pytest.approx(b.yaw)
            assert p.y + LANTERN_CENTRE == pytest.approx(b.flame[1])

    def test_each_bracket_stands_on_the_face_of_a_pier_or_a_wall(self, plan):
        cellar = plan.cellar
        hall = cellar.rooms()['cellar']
        for b in cellar.brackets():
            on_wall = b.x in (hall.x0, hall.x1) or b.z in (hall.z0, hall.z1)
            on_pier = any(abs(b.x - p.x0) < 1e-9 or abs(b.x - p.x1) < 1e-9 for p in cellar.piers() if p.z0 < b.z < p.z1) or any(abs(b.z - p.z0) < 1e-9 or abs(b.z - p.z1) < 1e-9 for p in cellar.piers() if p.x0 < b.x < p.x1)
            assert on_wall or on_pier, b.name
            fx, _fy, fz = b.flame
            assert hall.contains(fx, fz) and not any(p.x0 < fx < p.x1 and p.z0 < fz < p.z1 for p in cellar.piers())


class TestTheDoors:
    def test_the_trapdoor_is_two_leaves_hinged_on_the_long_edges_of_the_stairwell(self, plan):
        x0, x1, z0, z1 = plan.hatches['cellar']
        west, east = cellar_door.trap_pose(plan, 'west'), cellar_door.trap_pose(plan, 'east')
        assert west.position == (x0, 0.02, pytest.approx((z0 + z1) / 2.0)) and east.position == (x1, 0.02, pytest.approx((z0 + z1) / 2.0))
        assert cellar_door.trap_length(plan) < z1 - z0 and 2 * cellar_door.trap_depth(plan) < x1 - x0
        assert west.open_pitch == east.open_pitch == cellar_door.TRAP_SWING

    def test_a_leaf_of_the_trap_runs_across_the_hole_shut_and_stands_beside_it_open(self, plan):
        for which, sign in (('west', 1.0), ('east', -1.0)):
            pose = cellar_door.trap_pose(plan, which)
            depth = cellar_door.trap_depth(plan)
            run = np.array([-math.sin(pose.shut), -math.cos(pose.shut)])
            free_edge_x = pose.position[0] + run[0] * depth
            assert sign * (free_edge_x - pose.position[0]) == pytest.approx(depth)
            lifted = depth * math.sin(pose.open_pitch)
            assert lifted > 0.4 and lifted < depth + 1e-9

    def test_the_sewer_door_fills_its_doorway_shut_and_swings_into_the_hall(self, plan):
        door = plan.cellar.sewer_door
        pose = cellar_door.sewer_pose(plan)
        w = cellar_door.SEWER_LEAF[0]
        shut_end = pose.position[0] + math.cos(pose.shut) * w
        assert pose.position[0] == pytest.approx(door.x1 - 0.01) and shut_end == pytest.approx(door.x0 + 0.01, abs=0.03)
        end_z = pose.position[2] - math.sin(pose.open) * w
        assert end_z < plan.cellar.rooms()['cellar'].z1 - 0.8

    def test_the_sewer_door_leaf_is_a_heavy_one(self):
        w, h, t = cellar_door.SEWER_LEAF
        assert t >= 0.09 and h >= 1.75 and 0.9 <= w <= 1.0


class TestTheDocument:
    def test_the_trap_starts_shut_with_its_two_states_as_a_pair_of_nodes(self, written):
        document, _ = written
        closed, opened = by_name(document, 'cellar-trap-closed'), by_name(document, 'cellar-trap-open')
        assert closed['extensions']['KHR_node_visibility']['visible'] if 'extensions' in closed else True
        assert opened['extensions']['KHR_node_visibility']['visible'] is False
        # two leaves each way; the open pair carries the three zones that look down the trap or up it
        assert len(closed['children']) == 2 and len(opened['children']) == 5
        assert index_of(document, 'cellar-trap-room') in opened['children']

    def test_the_trap_can_start_open_and_so_can_the_sewer_door(self, hero_lib):
        shop = build_shop(hero_lib, ground=False, cellar_open=True, sewer_door_open=True)
        assert shop.nodes['cellar-trap-open'].visible and not shop.nodes['cellar-trap-closed'].visible
        assert shop.nodes['sewer-door-open'].visible and not shop.nodes['sewer-door-closed'].visible

    def test_neither_trap_leaf_collides_in_either_state(self, written):
        document, _ = written
        for which in ('west', 'east'):
            for state in ('closed', 'open'):
                assert by_name(document, 'cellar-trap-%s-%s-leaf' % (which, state))['extras']['OGLC_collides'] is False

    def test_only_the_sewer_door_leaf_that_is_shown_collides(self, hero_lib, written):
        document, _ = written
        assert 'OGLC_collides' not in (by_name(document, 'sewer-door-closed-leaf').get('extras') or {})
        assert by_name(document, 'sewer-door-open-leaf')['extras']['OGLC_collides'] is False
        shop = build_shop(hero_lib, ground=False, sewer_door_open=True)
        data = write_glb([shop.root])
        length = struct.unpack('<I', data[12:16])[0]
        opened = json.loads(data[20:20 + length])
        assert by_name(opened, 'sewer-door-closed-leaf')['extras']['OGLC_collides'] is False
        assert 'OGLC_collides' not in (by_name(opened, 'sewer-door-open-leaf').get('extras') or {})

    def test_the_cellar_group_holds_the_shell_and_every_piece_and_is_shown_by_zones(self, written, shop):
        document, _ = written
        group = by_name(document, 'cellar')
        assert len(group['children']) == 1 + len(shop.cellar_placements)
        names = {document['nodes'][i]['name'] for i in group['children']}
        assert 'cellar-shell' in names and {p.node for p in shop.cellar_placements} <= names
        shown = by_name(document, 'cellar-view')['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
        assert shown == {'nodes': [index_of(document, 'cellar')], 'visible': True}

    def test_the_zone_over_the_open_trap_shows_the_cellar_and_the_zone_below_it_shows_the_storeroom_too(self, written):
        document, _ = written
        near = by_name(document, 'cellar-trap-near')['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
        below = by_name(document, 'cellar-trap-below')['extensions']['OGLC_zone']['extensions']['KHR_node_visibility']
        assert near['nodes'] == [index_of(document, 'cellar')]
        assert set(below['nodes']) == {index_of(document, 'cellar'), index_of(document, 'interior-storeroom')}
        opened = by_name(document, 'cellar-trap-open')
        assert index_of(document, 'cellar-trap-near') in opened['children'] and index_of(document, 'cellar-trap-below') in opened['children']

    def test_the_zones_sit_where_they_say(self, written, plan):
        document, _ = written
        shapes = document['extensions']['KHR_implicit_shapes']['shapes']

        def extent(name):
            node = by_name(document, name)
            size = shapes[node['extensions']['OGLC_zone']['shape']]['box']['size']
            t = node['translation']
            return [(t[i] - size[i] / 2, t[i] + size[i] / 2) for i in range(3)]

        (x0, x1), (y0, y1), (z0, z1) = extent('cellar-view')
        rooms = plan.cellar.rooms()
        assert x0 <= rooms['sewer'].x0 and x1 >= rooms['sewer'].x1 and z0 <= rooms['cellar'].z0 and z1 >= rooms['sewer'].z1
        assert y0 < plan.cellar.channel_floor and plan.cellar.floor + 1.6 < y1 <= 0.0
        (x0, x1), (y0, y1), (z0, z1) = extent('cellar-trap-near')
        hole = plan.hatches['cellar']
        assert x0 < hole[0] and x1 > hole[1] and z0 < hole[2] and z1 > hole[3] and y0 < 0.5 and y1 > 1.7

    def test_the_cellars_lights_are_punctual_lights_in_their_own_zones(self, written, plan):
        document, _ = written
        lamps = plan.cellar.lanterns()
        light_nodes = [n for n in document['nodes'] if n.get('name', '').startswith('light-') and n['name'][6:] in {lamp.name for lamp in lamps}]
        assert len(light_nodes) == len(lamps)
        view = by_name(document, 'cellar-view')['extensions']['OGLC_zone']['extensions']['KHR_lights_punctual']
        assert len(view['nodes']) == len(lamps)
        inside = by_name(document, 'inside-lights')['extensions']['OGLC_zone']['extensions']['KHR_lights_punctual']['nodes']
        assert not set(view['nodes']) & set(inside)

    def test_the_document_stays_under_a_hundred_megabytes(self, written):
        _, data = written
        assert len(data) < 100 * 1024 * 1024

    def test_the_engine_finds_a_control_for_the_trap_and_for_the_sewer_door(self, written):
        _, data = written
        scene = loader.load_gltf(data, base_url='http://example/shop.glb')
        for base in ('cellar-trap', 'sewer-door'):
            control = DoorControl.named(scene, base)
            before = control.is_open
            assert control.toggle() is not before


def surfaces(model, x, z):
    """The heights at which a vertical line through ``(x, z)`` crosses the triangles of ``model``'s finest level, lowest first."""
    hits = []
    for primitive in model.levels[0].primitives:
        p = np.asarray(primitive.positions, dtype='f8')
        tri = p[np.asarray(primitive.indices).reshape(-1, 3)]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        d = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
        ok = np.abs(d) > 1e-12
        d = np.where(ok, d, 1.0)
        u = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / d
        v = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / d
        inside = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
        hits.extend((u[inside] * a[inside, 1] + v[inside] * b[inside, 1] + (1 - u[inside] - v[inside]) * c[inside, 1]).tolist())
    return sorted(hits)


class TestTheMeshIsWalkable:
    def test_the_treads_of_the_stair_are_where_the_plan_says_and_a_person_has_headroom_over_each(self, shop, plan):
        model = shop.models['cellar-shell']
        stair = plan.cellar.stair
        x = (stair.x0 + stair.x1) / 2.0
        for n in range(1, stair.treads + 1):
            za, zb = stair.tread_z(n)
            z = (za + zb) / 2.0
            walk = stair.tread_top(n)
            hits = surfaces(model, x, z)
            under = [h for h in hits if abs(h - walk) < 0.06]
            assert under, (n, hits)
            above = [h for h in hits if h > walk + 1.0]
            if above:
                assert min(above) - walk >= 1.7, (n, min(above) - walk)

    def test_the_floor_from_the_stair_to_the_sewer_door_is_flat_and_the_vault_is_over_a_person(self, shop, plan):
        model = shop.models['cellar-shell']
        cellar = plan.cellar
        door = cellar.sewer_door
        for z in np.arange(cellar.stair.foot - 0.4, cellar.rooms()['cellar'].z1 - 0.2, 0.25):
            for x in (door.centre,):
                hits = surfaces(model, x, float(z))
                floor_hits = [h for h in hits if abs(h - cellar.floor) < 0.06]
                assert floor_hits, (z, hits)
                ceiling = [h for h in hits if h > cellar.floor + 1.0]
                assert min(ceiling) - cellar.floor >= 1.9, (z, min(ceiling))

    def test_the_ledge_the_channel_and_the_water_are_at_their_heights(self, shop, plan):
        model = shop.models['cellar-shell']
        cellar = plan.cellar
        ledge_z = (cellar.ledge[0] + cellar.ledge[1]) / 2.0
        channel_z = (cellar.channel[0] + cellar.channel[1]) / 2.0
        assert any(abs(h - cellar.floor) < 0.06 for h in surfaces(model, -2.5, ledge_z))
        hits = surfaces(model, -3.5, channel_z)
        assert any(abs(h - cellar.channel_floor) < 0.06 for h in hits) and any(abs(h - cellar.water) < 0.04 for h in hits)

    def test_the_stairwell_is_open_through_the_vault_and_closed_by_the_floor_around_it(self, shop, plan):
        model = shop.models['cellar-shell']
        x0, x1, z0, z1 = plan.hatches['cellar']
        centre = surfaces(model, (x0 + x1) / 2.0, (z0 + z1) / 2.0 + 0.05)
        assert not [h for h in centre if h > -0.9]
        beside = surfaces(model, x1 + 0.2, (z0 + z1) / 2.0)
        assert [h for h in beside if h > -0.9]
