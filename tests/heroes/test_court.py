"""The court of the Wyvern's Nest: the wall closes, the gates admit a cart, the hidden doors have clear ground, every model has three levels."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.heroes.court import (
    ANNEX_BACK,
    ANNEX_FRONT,
    BAY,
    EAST_X,
    EMBRASURE,
    FRONT_Z,
    GATE_CLEAR,
    GATE_REACH,
    HEIGHT,
    MERLON,
    PIER_ALONG,
    PINS,
    REAR_Z,
    SILL,
    STABLE_BACK,
    STABLE_FRONT,
    STABLE_STRIPS,
    STAIR,
    THICKNESS,
    WALK,
    WALK_WIDTH,
    WEST_X,
    court_spots,
    footprint,
    inside_holding,
    keep_clear,
    run_pieces,
    wall_pieces,
)
from openglcontext_towns.heroes.court_models import COLLIDER_PATTERNS, COURT, collider_for, model_size
from openglcontext_towns.heroes.court_models import court_model as build_court_model
from openglcontext_towns.heroes.tavern.annex import Annex
from openglcontext_towns.heroes.tavern.plan import TavernPlan

_BUILT: dict[str, object] = {}


def court_model(library, name):
    """The model ``name``, built once for the whole module."""
    if name not in _BUILT:
        _BUILT[name] = build_court_model(library, name)
    return _BUILT[name]


#: Models that are fixed to a wall: their origin is at the wall and they stand out of it, so their footprint is not centred.
#: Models that stand outside the wall.
OUTSIDE = {'post_sign'}
ATTACHED = {'hay_rack', 'hitching_ring', 'hanging_sign', 'wyvern_skull', 'wall_stair'}


def sides_of(piece):
    """The sides of the holding a piece stands on, by its place: a corner pier is on two."""
    found = []
    for side, on in (('front', abs(piece.z - FRONT_Z) < 0.01), ('rear', abs(piece.z - REAR_Z) < 0.01),
                     ('east', abs(piece.x - EAST_X) < 0.01), ('west', abs(piece.x - WEST_X) < 0.01)):
        if on:
            found.append(side)
    return found


def coverage_of(side):
    """The intervals along one side that the wall's pieces and the buildings it joins cover, as sorted (low, high) pairs."""
    spans = []
    for piece in wall_pieces():
        if side not in sides_of(piece):
            continue
        along = piece.x if side in ('front', 'rear') else piece.z
        if piece.name.startswith('wall_bay'):
            half = piece.stretch * BAY / 2
        elif piece.name == 'wall_pier':
            half = PIER_ALONG / 2
        else:
            half = GATE_REACH[piece.name]
        spans.append((along - half, along + half))
    if side == 'east':
        spans.append((Annex.z0, Annex.z1))
    if side == 'west':
        spans.append((-14.27, -8.16))
    return sorted(spans)


class TestWall:
    @pytest.mark.parametrize('side,low,high', [('front', WEST_X - PIER_ALONG / 2, EAST_X + PIER_ALONG / 2), ('rear', WEST_X - PIER_ALONG / 2, EAST_X + PIER_ALONG / 2),
                                               ('east', REAR_Z - PIER_ALONG / 2, FRONT_Z + PIER_ALONG / 2), ('west', REAR_Z - PIER_ALONG / 2, FRONT_Z + PIER_ALONG / 2)])
    def test_every_side_is_closed_from_corner_to_corner(self, side, low, high):
        spans = coverage_of(side)
        assert spans[0][0] <= low + 1e-6 and spans[-1][1] >= high - 1e-6, (side, spans[0], spans[-1])
        reach = spans[0][1]
        for a, b in spans[1:]:
            assert a <= reach + 1e-6, (side, 'gap before', a, 'from', reach)
            reach = max(reach, b)

    def test_a_run_of_bays_meets_both_its_ends(self):
        bays = [p for p in run_pieces((0.0, 0.0), (18.3, 0.0), 0.0) if p.name.startswith('wall_bay')]
        edges = sorted((p.x - p.stretch * BAY / 2, p.x + p.stretch * BAY / 2) for p in bays)
        assert edges[0][0] == pytest.approx(0.0) and edges[-1][1] == pytest.approx(18.3)
        assert all(b[0] == pytest.approx(a[1]) for a, b in zip(edges, edges[1:]))

    def test_no_bay_is_stretched_more_than_fifteen_percent(self):
        stretches = [p.stretch for p in wall_pieces() if p.name.startswith('wall_bay')]
        assert stretches and min(stretches) >= 0.85 and max(stretches) <= 1.15

    def test_a_pier_stands_on_every_second_joint_and_none_on_the_next(self):
        piers = [p for p in run_pieces((0.0, 0.0), (32.0, 0.0), 0.0) if p.name == 'wall_pier']
        assert [round(p.x) for p in piers] == [8, 16, 24]

    def test_the_bays_use_more_than_one_model(self):
        assert len({p.name for p in wall_pieces() if p.name.startswith('wall_bay')}) >= 4

    def test_the_wall_stands_clear_of_the_tower(self):
        plan = TavernPlan()
        for piece in wall_pieces():
            assert math.hypot(piece.x, piece.z) > plan.outer_radius(0.0) + THICKNESS, piece

    def test_the_east_side_stops_at_the_annex_and_the_west_side_at_the_stable(self):
        east = [p.z for p in wall_pieces() if 'east' in sides_of(p)]
        west = [p.z for p in wall_pieces() if 'west' in sides_of(p)]
        assert not any(ANNEX_BACK < z < ANNEX_FRONT for z in east)
        assert not any(STABLE_BACK < z < STABLE_FRONT for z in west)

    def test_the_wall_is_the_same_each_time(self):
        assert wall_pieces() == wall_pieces()

    def test_there_are_two_gates_and_a_postern(self):
        names = [p.name for p in wall_pieces()]
        assert names.count('street_gate') == names.count('rear_gate') == names.count('wall_postern') == 1


class TestGates:
    def test_the_street_gate_passes_a_cart(self):
        assert GATE_CLEAR >= 3.5

    def test_the_street_gate_is_in_the_street_front_in_line_with_the_door(self):
        gate = next(p for p in wall_pieces() if p.name == 'street_gate')
        assert gate.x == 0.0 and gate.z == FRONT_Z

    def test_the_rear_gate_is_at_the_end_of_the_gardens_board_path(self):
        gate = next(p for p in wall_pieces() if p.name == 'rear_gate')
        assert gate.x == 0.0 and gate.z == REAR_Z

    @pytest.mark.parametrize('name,width', [('street_gate', 3.5), ('rear_gate', 2.0), ('wall_postern', 0.8)])
    def test_nothing_that_blocks_a_walker_stands_in_the_opening(self, hero_lib, name, width):
        """No triangle between knee and head height lies within the clear width of the opening, in any level that collides."""
        model = court_model(hero_lib, name)
        for primitive in model.levels[0].primitives:
            p = np.asarray(primitive.positions)
            tri = np.asarray(primitive.indices).reshape(-1, 3)
            centre = p[tri].mean(axis=1)
            blocking = (np.abs(centre[:, 0]) < width / 2) & (centre[:, 1] > 0.3) & (centre[:, 1] < 1.9) & (np.abs(centre[:, 2]) < 0.45)
            assert not blocking.any(), (name, primitive.extras['material'])


class TestKeepClear:
    def test_there_is_a_patch_at_the_hidden_door_three_metres_square(self):
        patches = keep_clear()
        assert [round(math.degrees(p.yaw)) for p in patches] == [-110]
        assert all(p.half == 1.5 for p in patches)

    def test_each_patch_touches_the_foot_of_the_tower(self):
        plan = TavernPlan()
        for patch in keep_clear():
            nearest = math.hypot(patch.x, patch.z) - patch.half
            assert plan.outer_radius(0.0) - 0.01 <= nearest <= plan.outer_radius(0.0) + 0.6

    def test_the_centre_of_each_patch_is_on_its_angle_within_ten_degrees(self):
        for patch in keep_clear():
            angle = math.atan2(patch.x, patch.z)
            assert abs((angle - patch.yaw + math.pi) % (2 * math.pi) - math.pi) < math.radians(10.0)

    def test_nothing_of_the_court_stands_on_a_patch(self):
        boxes = [(spot.name, footprint(spot, model_size(spot.name))) for spot in court_spots() if spot.name not in ATTACHED]
        for patch in keep_clear():
            c, s = math.cos(patch.yaw), math.sin(patch.yaw)
            for u in np.linspace(-patch.half, patch.half, 9):
                for v in np.linspace(-patch.half, patch.half, 9):
                    x, z = patch.x + u * c + v * s, patch.z - u * s + v * c
                    for name, (x0, z0, x1, z1) in boxes:
                        assert not (x0 < x < x1 and z0 < z < z1), (name, patch.name, (round(x, 2), round(z, 2)))
            for piece in wall_pieces():
                assert math.hypot(piece.x - patch.x, piece.z - patch.z) > 6.0, (piece, patch.name)


class TestStableStrips:
    def test_the_strips_before_and_behind_the_stable_are_two_metres_deep(self):
        assert [round(z1 - z0, 1) for _x0, z0, _x1, z1 in STABLE_STRIPS] == [2.1, 2.2]

    def test_nothing_of_the_court_stands_in_them(self):
        for spot in court_spots():
            x0, z0, x1, z1 = footprint(spot, model_size(spot.name))
            for sx0, sz0, sx1, sz1 in STABLE_STRIPS:
                assert not (x0 < sx1 and x1 > sx0 and z0 < sz1 and z1 > sz0), spot.name

    def test_the_wall_does_not_cross_them(self):
        for piece in wall_pieces():
            for sx0, sz0, sx1, sz1 in STABLE_STRIPS:
                assert not (sx0 < piece.x < sx1 and sz0 < piece.z < sz1), piece


class TestSpots:
    def test_the_post_sign_stands_in_the_street_beside_the_gate(self):
        sign = next(s for s in court_spots() if s.name == 'post_sign')
        assert FRONT_Z < sign.z < FRONT_Z + 3.0 and 3.8 < abs(sign.x) < 8.0

    def test_every_spot_has_a_model(self, hero_lib):
        for spot in court_spots():
            assert model_size(spot.name), spot.name

    def test_every_spot_is_inside_the_wall(self):
        for spot in court_spots():
            if spot.name in ATTACHED | OUTSIDE:
                continue
            x0, z0, x1, z1 = footprint(spot, model_size(spot.name))
            assert inside_holding(x0, z0) and inside_holding(x1, z1), (spot.name, (x0, z0, x1, z1))

    def test_nothing_stands_in_the_tower_the_annex_or_the_stable(self):
        plan = TavernPlan()
        stable = (-21.49, -14.27, -11.33, -8.16)
        for spot in court_spots():
            if spot.name in ATTACHED:
                continue
            x0, z0, x1, z1 = footprint(spot, model_size(spot.name))
            nearest = math.hypot(min(max(0.0, x0), x1) if x0 > 0 else (x1 if x1 < 0 else 0.0), min(max(0.0, z0), z1) if z0 > 0 else (z1 if z1 < 0 else 0.0))
            assert nearest > plan.outer_radius(0.0) + 0.3, (spot.name, nearest)
            assert not (x0 < Annex.x1 + 0.1 and x1 > Annex.x0 - 0.1 and z0 < Annex.z1 + 0.1 and z1 > Annex.z0 - 0.1), spot.name
            assert not (x0 < stable[2] - 0.1 and x1 > stable[0] + 0.1 and z0 < stable[3] - 0.1 and z1 > stable[1] + 0.1), spot.name

    def test_the_gate_way_is_clear_for_a_cart(self):
        """A straight way 3.5 m wide runs from the street gate to the porch's step with no spot on it."""
        for spot in court_spots():
            if spot.name in ATTACHED:
                continue
            x0, z0, x1, z1 = footprint(spot, model_size(spot.name))
            assert not (x0 < GATE_CLEAR / 2 - 0.3 and x1 > -GATE_CLEAR / 2 + 0.3 and z1 > 11.0 and z0 < FRONT_Z), spot.name

    def test_spots_do_not_overlap_one_another(self):
        spots = [s for s in court_spots() if s.name not in ATTACHED and s.name != 'horse_litter']
        boxes = [(s.name, footprint(s, model_size(s.name))) for s in spots]
        for k, (a_name, a) in enumerate(boxes):
            for b_name, b in boxes[k + 1:]:
                overlap = min(a[2], b[2]) - max(a[0], b[0]) > 0.05 and min(a[3], b[3]) - max(a[1], b[1]) > 0.05
                assert not overlap, (a_name, b_name)

    def test_there_are_places_to_tie_a_horse_at_the_porch_the_gate_and_the_stable(self):
        rails = [s for s in court_spots() if s.name == 'hitching_rail']
        assert any(10.0 < s.z < 20.0 for s in rails)
        assert any(s.z > 20.0 for s in rails)
        assert any(s.z < 0.0 for s in rails)

    def test_the_woodpile_stands_against_the_stables_east_end(self):
        pile = next(s for s in court_spots() if s.name == 'woodpile')
        x0, _z0, _x1, _z1 = footprint(pile, model_size('woodpile'))
        assert abs(x0 - (-11.33)) < 0.2


class TestModels:
    @pytest.mark.parametrize('name', sorted(COURT))
    def test_every_model_has_three_levels_that_fall(self, hero_lib, name):
        model = court_model(hero_lib, name)
        counts = [model.triangles(k) for k in range(3)]
        assert len(model.levels) == 3 and counts[0] > counts[1] > counts[2] > 0, (name, counts)

    @pytest.mark.parametrize('name', sorted(COURT))
    def test_the_massing_is_a_small_share_of_the_full_model(self, hero_lib, name):
        model = court_model(hero_lib, name)
        assert model.triangles(2) < 0.12 * model.triangles(0), name

    @pytest.mark.parametrize('name', sorted(COURT))
    def test_the_bounds_are_the_stated_size_to_within_fifteen_percent(self, hero_lib, name):
        low, high = court_model(hero_lib, name).bounds()
        for measured, stated in zip(high - low, COURT[name].size):
            assert abs(measured - stated) <= 0.15 * stated + 0.02, (name, high - low, COURT[name].size)

    @pytest.mark.parametrize('name', sorted(COURT))
    def test_nothing_is_below_the_ground_and_every_material_exists(self, hero_lib, name):
        model = court_model(hero_lib, name)
        assert model.bounds()[0][1] >= -0.05
        for level in model.levels:
            for primitive in level.primitives:
                assert primitive.extras['material'] in hero_lib, (name, primitive.extras['material'])

    @pytest.mark.parametrize('name', sorted(n for n in COURT if n.startswith('wall_bay')))
    def test_a_bay_is_four_metres_long_and_stands_on_its_centre(self, hero_lib, name):
        low, high = court_model(hero_lib, name).bounds()
        assert abs(high[0] - 2.0) < 0.15 and abs(low[0] + 2.0) < 0.15
        assert abs(high[2] + low[2]) < 0.25 and 5.0 < high[1] < 5.5

    def test_a_bay_is_cheap_to_draw_far_away(self, hero_lib):
        model = court_model(hero_lib, 'wall_bay_a')
        assert model.triangles(1) < 400 and model.triangles(2) <= 40 and model.triangles(0) < 4_500

    def test_a_model_builds_the_same_each_time(self, hero_lib):
        a, b = court_model(hero_lib, 'wall_bay_ivy'), court_model(hero_lib, 'wall_bay_ivy')
        for first, second in zip(a.levels[0].primitives, b.levels[0].primitives):
            assert np.array_equal(first.positions, second.positions)

    def test_the_wall_as_a_whole_stays_within_a_triangle_budget(self, hero_lib):
        """Every bay, pier and gate of the holding drawn at the finest level (as if all were near) and at the middle one."""
        pieces = wall_pieces()
        for level, budget in ((0, 260_000), (1, 9_000)):
            total = sum(court_model(hero_lib, p.name).triangles(level) for p in pieces)
            assert total < budget, (level, total)


@pytest.fixture(scope='module')
def document(hero_lib):
    """The tavern written as a document."""
    import json
    import struct

    from OpenGLContext.loaders.gltf.writer import write_glb

    from openglcontext_towns.heroes.tavern.build import build_tavern
    data = write_glb([build_tavern(hero_lib, ground=False).root])
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length])


class TestInTheDocument:
    """The court as nodes of the written building."""

    @staticmethod
    def bays(document):
        """The nodes that place a bay, not the alternative levels the engine switches to."""
        return [n for n in document['nodes'] if str(n.get('name', '')).startswith('wall_bay') and '-L' not in n['name']]

    @staticmethod
    def colliders(document):
        """The nodes that stand in for a bay: one box for each, found by the name of its pattern."""
        return [n for n in document['nodes'] if str(n.get('name', '')).startswith('wall_collider')]

    def named(self, document, name):
        return [n for n in document['nodes'] if n.get('name') == name]

    def test_every_piece_of_the_wall_is_a_node(self, document):
        pieces = wall_pieces()
        for name in {p.name for p in pieces}:
            assert len(self.named(document, name)) == sum(p.name == name for p in pieces), name

    def test_a_bay_does_not_collide_and_has_a_box_of_its_own_that_does(self, document):
        bays = self.bays(document)
        colliders = self.colliders(document)
        assert bays and len(colliders) == len(bays)
        assert all(n['extras']['OGLC_collides'] is False for n in bays)
        assert all(n.get('extras', {}).get('OGLC_collides', True) for n in colliders)
        assert len({n['mesh'] for n in colliders}) == len(COLLIDER_PATTERNS)

    def test_a_stretched_bay_and_its_collider_are_stretched_alike(self, document):
        def placing(nodes):
            return sorted((n['translation'], n.get('scale') or []) for n in nodes)

        assert placing(self.bays(document)) == placing(self.colliders(document))

    def test_the_gate_piers_carry_lanterns(self, document):
        names = {n.get('name') for n in document['nodes']}
        assert {'light-gate--1', 'light-gate-1'} <= names

    def test_the_bays_switch_level_by_coverage(self, document):
        bay = self.named(document, 'wall_bay_a')[0]
        figures = bay['extras']['MSFT_screencoverage']
        assert figures[0] > figures[1] > figures[2] == 0.0

    def test_the_building_still_has_every_furnishing_it_names(self, hero_lib):
        from openglcontext_towns.heroes.tavern.build import build_tavern
        assert build_tavern(hero_lib, ground=False).missing == []


class TestFortress:
    """The wall as a fortress curtain: wall-walk, parapet, merlons, stairs, the gate's portcullis, sockets and raised floor."""

    def test_three_merlons_and_three_embrasures_make_a_bay(self):
        assert pytest.approx(BAY) == 3 * (MERLON + EMBRASURE)
        assert pytest.approx(0.85) == MERLON and pytest.approx(0.48, abs=0.01) == EMBRASURE

    def test_the_walk_is_at_four_metres_and_the_merlons_reach_five(self):
        assert WALK == 4.0 and 5.0 <= HEIGHT <= 5.2 and WALK < SILL < HEIGHT

    def test_the_walk_is_wide_enough_for_a_man_with_a_spear(self):
        assert WALK_WIDTH >= 0.9 and WALK_WIDTH + 0.45 <= THICKNESS

    def test_a_bay_has_flagging_at_the_walk_and_merlons_to_the_top(self, hero_lib):
        model = court_model(hero_lib, 'wall_bay_a')
        heights = np.concatenate([np.asarray(p.positions)[:, 1] for p in model.levels[0].primitives])
        assert (np.abs(heights - WALK) < 0.002).sum() > 4 and heights.max() > HEIGHT - 0.15

    def test_the_broken_bays_have_stumps_and_gaps_the_plain_ones_have_none(self):
        from openglcontext_towns.heroes.court_wall import VARIANTS
        assert all(set(VARIANTS[v].merlons) == {'f'} for v in ('a', 'b', 'ivy', 'mended', 'loops', 'scar'))
        assert {'s', 'm'} <= set(VARIANTS['broken_a'].merlons) and 'm' in VARIANTS['broken_b'].merlons and 's' in VARIANTS['blocked'].merlons

    def test_the_collider_of_a_broken_bay_has_less_in_it_than_that_of_a_whole_one(self, hero_lib):
        from openglcontext_towns.heroes.model import build_model

        def triangles(name):
            solid, build = collider_for(name)
            return build_model(hero_lib, solid, build, levels=(0,)).triangles(0)
        assert triangles('wall_bay_broken_a') < triangles('wall_bay_a')

    def test_there_are_broken_bays_loops_a_blocked_loop_and_the_scar_of_a_stair_in_the_wall(self):
        names = {p.name for p in wall_pieces()}
        assert {'wall_bay_broken_a', 'wall_bay_broken_b', 'wall_bay_loops', 'wall_bay_blocked', 'wall_bay_scar'} <= names
        assert len(PINS) >= 8

    def test_each_whole_pattern_of_merlons_has_a_collider_that_reaches_the_walk(self, hero_lib):
        from openglcontext_towns.heroes.model import build_model
        for pattern in COLLIDER_PATTERNS:
            name, build = collider_for('wall_bay_a') if pattern == 'fff' else next(collider_for('wall_bay_' + v) for v in ('c', 'broken_a', 'broken_b', 'blocked')
                                                                                  if collider_for('wall_bay_' + v)[0].endswith(pattern))
            model = build_model(hero_lib, name, build, levels=(0,))
            heights = np.concatenate([np.asarray(p.positions)[:, 1] for p in model.levels[0].primitives])
            assert (np.abs(heights - WALK) < 0.01).any() and heights.max() <= HEIGHT, pattern
            assert model.triangles(0) < 80

    def test_a_walker_can_pass_every_gate_on_the_walk_without_a_step_over_a_foot(self):
        from openglcontext_towns.heroes.court_gate import PLATFORM
        assert 0.0 <= PLATFORM - WALK <= 0.1


class TestStairs:
    def test_the_flight_rises_to_the_walk_in_even_steps(self):
        steps, riser, going = STAIR
        assert steps * riser == pytest.approx(WALK)
        assert 0.15 <= riser <= 0.22 and going >= 0.28

    def test_the_slope_a_walker_climbs_is_gentler_than_forty_degrees(self):
        _steps, riser, going = STAIR
        assert math.degrees(math.atan2(riser, going)) < 40.0

    def test_the_surface_rises_from_the_foot_to_the_walk_and_stays_there(self):
        from openglcontext_towns.heroes.court_stair import LENGTH, slope_height
        heights = [slope_height(x) for x in np.linspace(LENGTH / 2, -LENGTH / 2, 30)]
        assert heights[0] == 0.0 and heights[-1] == pytest.approx(WALK)
        assert all(b >= a for a, b in zip(heights, heights[1:]))

    def test_the_collider_is_a_slope_whose_top_is_the_walk(self, hero_lib):
        from openglcontext_towns.heroes.court_stair import build_stair_collider
        from openglcontext_towns.heroes.model import build_model
        model = build_model(hero_lib, 'stair_collider', build_stair_collider, levels=(0,))
        low, high = model.bounds()
        assert high[1] == pytest.approx(WALK, abs=0.01) and model.triangles(0) < 30

    def test_one_stair_stands_beside_the_street_gate_and_one_beside_the_rear_gate(self):
        stairs = [s for s in court_spots() if s.name == 'wall_stair']
        assert len(stairs) == 2
        front = next(s for s in stairs if s.z > 0)
        rear = next(s for s in stairs if s.z < 0)
        # the flight's top is the end at local x = -3.4, toward its gate: within two metres of the gate's pier
        for spot, reach in ((front, GATE_REACH['street_gate']), (rear, GATE_REACH['rear_gate'])):
            top_x = spot.x - 3.4 * math.cos(spot.yaw)
            assert abs(abs(top_x) - reach) < 2.0, spot

    def test_each_stair_stands_against_the_inner_face_of_its_wall(self):
        from openglcontext_towns.heroes.court import STAIR_WIDTH
        for spot in (s for s in court_spots() if s.name == 'wall_stair'):
            inner = FRONT_Z - THICKNESS / 2 if spot.z > 0 else REAR_Z + THICKNESS / 2
            back = spot.z + STAIR_WIDTH / 2 if spot.z > 0 else spot.z - STAIR_WIDTH / 2
            assert abs(back - inner) < 0.05, spot

    def test_the_stair_is_a_node_that_does_not_collide_with_a_slope_beside_it(self, document):
        stairs = [n for n in document['nodes'] if n.get('name') == 'wall_stair']
        solids = [n for n in document['nodes'] if n.get('name') == 'stair_collider']
        assert len(stairs) == len(solids) == 2
        assert all(n['extras']['OGLC_collides'] is False for n in stairs)


class TestPortcullis:
    def test_the_groove_is_a_quarter_of_a_metre_wide_and_three_tenths_deep(self):
        from openglcontext_towns.heroes.court_gate import SLOT, SLOT_DEPTH
        assert SLOT[1] - SLOT[0] == pytest.approx(0.25) and pytest.approx(0.3) == SLOT_DEPTH

    def test_the_floor_is_raised_fifteen_centimetres(self):
        from openglcontext_towns.heroes.court_gate import FLOOR
        assert pytest.approx(0.15) == FLOOR

    def test_ten_plugs_in_a_row_fill_the_sockets_across_the_clear_width(self):
        from openglcontext_towns.heroes.court_gate import PLUG_SIZE, PLUG_X
        assert len(PLUG_X) == 10
        assert all(abs(x) + PLUG_SIZE / 2 < GATE_CLEAR / 2 for x in PLUG_X)
        assert all(b - a >= 0.4 for a, b in zip(PLUG_X, PLUG_X[1:]))

    def test_the_arch_is_a_segment_the_clear_width_across_and_a_cart_high(self):
        from openglcontext_towns.heroes.court_gate import RISE, SPRING, arch_radius
        assert SPRING + RISE >= 3.6
        assert arch_radius() == pytest.approx((2.2 ** 2 + RISE ** 2) / (2 * RISE))

    @staticmethod
    def centres(model, level=0):
        points = []
        for primitive in model.levels[level].primitives:
            p = np.asarray(primitive.positions)
            tri = np.asarray(primitive.indices).reshape(-1, 3)
            points.append((primitive.extras['material'], p[tri].mean(axis=1)))
        return points

    def test_nothing_of_the_pier_is_in_the_groove(self, hero_lib):
        from openglcontext_towns.heroes.court_gate import SLOT, SLOT_DEPTH, SPRING
        model = court_model(hero_lib, 'street_gate')
        for material, c in self.centres(model):
            if material not in ('stone_blocks', 'stone_warm'):
                continue
            inside = (np.abs(c[:, 0]) > 2.2) & (np.abs(c[:, 0]) < 2.2 + SLOT_DEPTH - 0.005) & (c[:, 2] > SLOT[0] + 0.005) & (c[:, 2] < SLOT[1] - 0.005) & (c[:, 1] < SPRING - 0.1)
            assert not inside.any(), material

    def test_the_vault_and_the_boards_over_it_are_open_across_the_slot(self, hero_lib):
        from openglcontext_towns.heroes.court_gate import PLATFORM, SLOT
        model = court_model(hero_lib, 'street_gate')
        for material, c in self.centres(model):
            if material not in ('stone_blocks', 'stone_warm', 'oak_weathered'):
                continue
            inside = (np.abs(c[:, 0]) < 2.2) & (c[:, 2] > SLOT[0] + 0.005) & (c[:, 2] < SLOT[1] - 0.005) & (c[:, 1] > 2.9) & (c[:, 1] < PLATFORM + 0.02)
            assert not inside.any(), material

    def test_the_arch_floor_is_slabs_at_the_raised_height_with_a_step_each_side(self, hero_lib):
        from openglcontext_towns.heroes.court_gate import DEPTH, FLOOR
        model = court_model(hero_lib, 'street_gate')
        tops = [c for m, c in self.centres(model) if m == 'stone_step']
        c = np.concatenate(tops)
        floor = c[(np.abs(c[:, 0]) < 2.2) & (np.abs(c[:, 2]) < DEPTH / 2) & (c[:, 1] > FLOOR - 0.06) & (c[:, 1] < FLOOR + 0.001)]
        assert len(floor) > 20
        steps = c[(c[:, 1] > 0.05) & (c[:, 1] < 0.11) & (np.abs(c[:, 2]) > DEPTH / 2)]
        assert (steps[:, 2] > 0).any() and (steps[:, 2] < 0).any()

    def test_the_plugs_are_newer_mortar_not_the_slab(self, hero_lib):
        model = court_model(hero_lib, 'street_gate')
        plaster = [c for m, c in self.centres(model) if m == 'plaster_grey']
        assert plaster and sum(len(c) for c in plaster) >= 10 * 10

    def test_the_gate_chamber_floor_is_level_with_the_walk(self, hero_lib):
        from openglcontext_towns.heroes.court_gate import PLATFORM
        model = court_model(hero_lib, 'street_gate')
        boards = [c for m, c in self.centres(model) if m == 'oak_weathered']
        top = np.concatenate(boards)[:, 1].max()
        assert top == pytest.approx(PLATFORM, abs=0.01)

    def test_the_gate_is_a_node_that_collides_as_it_is(self, document):
        gate = [n for n in document['nodes'] if n.get('name') == 'street_gate'][0]
        assert gate.get('extras', {}).get('OGLC_collides', True)


class TestFortressMarks:
    def test_there_is_a_well_and_barrels_in_the_forecourt(self):
        names = [s.name for s in court_spots()]
        assert 'court_well' in names and names.count('barrel_big') >= 2

    def test_the_old_wall_marks_are_drawn(self, hero_lib):
        from openglcontext_towns.heroes.court_wall import VARIANTS
        assert VARIANTS['loops'].loops and VARIANTS['blocked'].blocked is not None and VARIANTS['scar'].scar
        assert VARIANTS['broken_a'].soot and VARIANTS['broken_a'].rubble > 0
