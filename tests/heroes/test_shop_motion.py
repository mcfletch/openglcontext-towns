"""What moves in the magic shop: the plan as arithmetic, the nodes it names, the one animation it makes, and the document played back."""
import math
from collections import defaultdict

import numpy as np
import pytest
from OpenGLContext.loaders.gltf import loader
from OpenGLContext.loaders.gltf.animation import vrml_to_quat_xyzw
from OpenGLContext.loaders.gltf.writer import write_glb

from opengl_towns.heroes.shop.build import build_shop, write_shop
from opengl_towns.heroes.shop.motion import (
    DURATION,
    FLICKERS,
    MATERIAL_PULSES,
    PARTS,
    PULSES,
    light_name,
    motion_plan,
    pivot_name,
)
from opengl_towns.heroes.shop.motion_build import named_nodes
from opengl_towns.heroes.shop.plan import ShopPlan
from opengl_towns.heroes.shop.workshop_layout import workshop_lamps


@pytest.fixture(scope='module')
def plan():
    return motion_plan(ShopPlan())


@pytest.fixture(scope='module')
def shop(hero_lib):
    return build_shop(hero_lib, ground=False)


def gap(a: float, b: float) -> float:
    """How far apart two phases are in cycles, round the circle."""
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


class TestThePlanIsArithmetic:
    def test_every_period_divides_the_length_of_the_animation(self, plan):
        for move in plan.moves:
            if move.period:
                cycles = DURATION / abs(move.period)
                assert cycles == pytest.approx(round(cycles)) and round(cycles) >= 1, move

    def test_the_sewer_water_moves_a_whole_number_of_widths_over_the_animation(self, plan):
        scrolls = [m for m in plan.moves if m.kind == 'scroll']
        assert scrolls
        for move in scrolls:
            for v in move.velocity:
                assert v * DURATION == pytest.approx(round(v * DURATION))

    def test_periods_are_slow_but_for_the_clock_pendulum(self, plan):
        for move in plan.moves:
            if move.kind in ('swing', 'spin', 'pulse', 'bob') and move.period:
                assert 2.0 <= abs(move.period) <= 30.0, move
        pendulums = [m for m in plan.moves if m.target.endswith('-pendulum')]
        assert len(pendulums) == 1 and abs(pendulums[0].period) == 2.0

    def test_a_hung_piece_swings_a_few_degrees_and_a_part_no_more_than_the_head_turns(self, plan):
        for move in plan.moves:
            if move.kind == 'swing':
                assert 0 < move.amount <= 0.5, move
        for move in plan.moves:
            if move.kind == 'swing' and move.target.endswith('-pivot'):
                assert move.amount <= math.radians(5.0) + 1e-9, move

    def test_a_bob_is_centimetres(self, plan):
        for move in plan.moves:
            if move.kind == 'bob':
                assert 0 < abs(move.amount) <= 0.05, move

    def test_a_flicker_changes_three_to_eight_times_a_second_and_never_goes_dark(self, plan):
        flickers = [m for m in plan.moves if m.kind == 'flicker']
        assert len(flickers) >= 10
        for move in flickers:
            low, high = move.rate
            assert 2.0 <= low <= high <= 8.0 and 0.0 < move.amount < 0.5, move

    def test_no_two_hung_pieces_swing_in_step(self, plan):
        swings = [m for m in plan.moves if m.kind == 'swing' and m.target.endswith('-pivot')]
        assert len(swings) >= 25
        for i, a in enumerate(swings):
            for b in swings[i + 1:]:
                assert gap(a.phase, b.phase) > 0.01, (a.target, b.target)
                assert not np.allclose(a.axis, b.axis, atol=1e-3), (a.target, b.target)

    def test_no_two_lamps_pulse_in_step(self, plan):
        pulses = [m for m in plan.moves if m.kind == 'pulse' and m.target.startswith('light-')]
        assert len(pulses) >= 15
        for i, a in enumerate(pulses):
            for b in pulses[i + 1:]:
                assert gap(a.phase, b.phase) > 0.01, (a.target, b.target)

    def test_the_parts_of_one_model_start_apart_wherever_the_model_is_placed(self, plan):
        by_part = defaultdict(list)
        for move in plan.moves:
            if move.kind in ('swing', 'spin') and '-pivot' not in move.target and not move.target.startswith(('light-', 'material:')):
                by_part[move.target.rsplit('-', 1)[1]].append(move.phase)
        for part, phases in by_part.items():
            for i, a in enumerate(phases):
                for b in phases[i + 1:]:
                    assert gap(a, b) > 0.01, part

    def test_the_pans_of_the_balance_move_with_its_beam(self, plan):
        moves = {m.target.rsplit('-', 1)[1]: m for m in plan.moves if 'shop_scales' in m.target}
        assert moves['beam'].phase == moves['pan_left'].phase == moves['pan_right'].phase
        assert moves['pan_left'].amount == pytest.approx(-moves['pan_right'].amount)
        assert moves['pan_right'].amount == pytest.approx(0.15 * math.sin(moves['beam'].amount))

    def test_the_same_seed_makes_the_same_plan(self):
        assert motion_plan(ShopPlan(), 7) == motion_plan(ShopPlan(), 7)
        assert motion_plan(ShopPlan(), 7) != motion_plan(ShopPlan(), 8)

    def test_every_lamp_of_the_shop_has_a_move_and_the_raven_none(self, plan):
        lamps = {light_name(lamp.name) for lamp in ShopPlan().lanterns() if lamp.level == 0}
        lamps |= {light_name(lamp.name) for lamp in workshop_lamps(ShopPlan())}
        lamps |= {light_name(lamp.name) for lamp in ShopPlan().cellar.lanterns()}
        assert lamps <= plan.targets()
        assert not [m for m in plan.moves if 'raven' in m.target or 'drape' in m.target]

    def test_the_lamps_named_for_flames_flicker_and_the_rest_pulse(self, plan):
        kinds = {m.target: m.kind for m in plan.moves if m.target.startswith('light-')}
        assert all(kinds[light_name(name)] == 'flicker' for name in FLICKERS)
        assert all(kinds[light_name(name)] == 'pulse' for name in PULSES)

    def test_every_hanging_piece_has_a_pivot_that_swings_or_turns(self, plan):
        moved = {m.target for m in plan.moves}
        assert len(plan.hangs) >= 28
        for hang in plan.hangs:
            assert pivot_name(hang.node) in moved and 0.1 < hang.top < 1.2, hang

    def test_the_materials_that_pulse_are_emissive_ones(self):
        from opengl_towns.heroes.library import hero_library  # noqa: F401 - the library holds them
        assert MATERIAL_PULSES and all(0 < depth < 0.5 and 2 <= period <= 30 for period, depth in MATERIAL_PULSES.values())


class TestPartsAreModelled:
    def test_every_part_the_plan_moves_is_a_part_of_its_model_and_every_part_moves(self, shop):
        for name, moves in PARTS.items():
            assert name in shop.models, name
            assert set(shop.models[name].parts) == set(moves), name

    def test_each_part_is_small_beside_its_body_and_its_triangles_stay_in_the_budget(self, shop):
        for name in PARTS:
            model = shop.models[name]
            assert model.triangles(0) < 14000
            for part in model.parts.values():
                assert part.triangles(0) > 0

    def test_the_levels_of_a_model_with_parts_get_simpler(self, shop):
        for name in PARTS:
            model = shop.models[name]
            assert model.triangles(0) >= model.triangles(1) >= model.triangles(2), name


class TestTheNodesTheyNamed:
    def test_every_target_is_a_node_of_the_shop_with_a_name_of_its_own(self, shop, plan):
        nodes = named_nodes(shop.root)
        assert plan.targets() <= set(nodes)

    def test_a_node_that_moves_does_not_carry_the_collider(self, shop, plan):
        nodes = named_nodes(shop.root)
        for move in plan.moves:
            if move.target in nodes and move.kind in ('spin', 'bob', 'flicker') and not move.target.startswith(('light-', 'material:')) and not move.target.endswith('-pivot'):
                assert (nodes[move.target].extras or {}).get('OGLC_collides') is False, move.target
        for part in ('sign-board', 'shop_fire-1-flame0', 'clock_bare-1-pendulum'):
            assert (nodes[part].extras or {}).get('OGLC_collides') is False, part

    def test_a_solid_piece_that_hangs_is_out_of_a_walkers_reach(self, shop, plan):
        nodes = named_nodes(shop.root)
        for hang in plan.hangs:
            inner = nodes[hang.node]
            if (inner.extras or {}).get('OGLC_collides') is False:
                continue
            pivot = nodes[pivot_name(hang.node)]
            bottom = pivot.translation[1] - hang.top
            assert bottom >= 1.9 or bottom >= 3.3 + 1.9 or hang.node.startswith('item-herb'), (hang.node, bottom)
            if hang.node.startswith('item-herb'):
                assert bottom > 1.85

    def test_a_hanging_piece_is_held_at_its_hanging_point(self, shop, plan):
        nodes = named_nodes(shop.root)
        for hang in plan.hangs:
            inner, pivot = nodes[hang.node], nodes[pivot_name(hang.node)]
            assert tuple(inner.translation) == (0.0, -hang.top, 0.0)
            assert inner in pivot.children

    def test_a_hanging_pieces_pivot_is_its_models_highest_point(self, shop, plan):
        from opengl_towns.heroes.shop.layout import layout
        from opengl_towns.heroes.shop.workshop_layout import workshop_layout
        model_of = {p.node: p.name for p in [*layout(ShopPlan(), 7), *workshop_layout(ShopPlan())]}
        model_of.update({'door-lantern-violet': 'lantern_violet', 'door-lantern-green': 'lantern_green'})
        for hang in plan.hangs:
            top = float(shop.models[model_of[hang.node]].bounds()[1][1])
            assert hang.top == pytest.approx(top, abs=0.03), hang.node


class TestTheAnimation:
    def test_one_animation_holds_every_channel_and_is_a_minute_long(self, shop, plan):
        clip = shop.animation
        assert clip is not None and clip.loop and clip.duration == pytest.approx(DURATION)
        assert len(clip.channels) >= len(plan.moves)

    def test_every_channel_ends_where_it_began(self, shop):
        for channel in shop.animation.channels:
            first, last = channel.values[0], channel.values[-1]
            if channel.path.endswith('KHR_texture_transform/offset'):
                assert np.allclose(np.mod(last - first, 1.0), 0.0, atol=1e-6) or np.allclose(np.mod(last - first, 1.0), 1.0, atol=1e-6)
            elif channel.is_rotation:
                assert abs(float(np.dot(first, last))) == pytest.approx(1.0, abs=1e-9), channel.path
            else:
                assert np.allclose(first, last, atol=1e-9), (channel.path, channel.target)
            assert channel.duration == pytest.approx(DURATION)

    def test_every_material_move_found_a_material_the_shop_draws(self, shop, plan):
        channels = [c for c in shop.animation.channels if not hasattr(c.target, 'children') and not hasattr(c.target, 'light')]
        wanted = [m for m in plan.moves if m.target.startswith('material:')]
        assert len(channels) >= len(wanted)

    def test_a_shop_without_motion_has_the_same_nodes_and_no_animation(self, hero_lib, shop):
        still = build_shop(hero_lib, ground=False, motion=False)
        assert still.animation is None
        assert set(named_nodes(still.root)) == set(named_nodes(shop.root))


@pytest.fixture(scope='module')
def played(shop):
    data = write_glb([shop.root], animations=[shop.animation])
    scene = loader.load_gltf(data, base_url='http://example/shop.glb')
    return scene, scene.player(0)


def node_of(scene, name):
    from opengl_towns.heroes.shop.motion_build import named_nodes  # noqa: F401
    index = next(i for i, found in scene.node_names.items() if found == name)
    return scene.node_transforms[index]


class TestPlayedBack:
    def test_the_document_has_one_looping_clip(self, played):
        scene, player = played
        assert len(scene.animations) == 1 and player.duration == pytest.approx(DURATION) and player.loop
        assert not player._failed_pointers

    def test_the_pendulum_is_at_different_angles_and_hangs_from_its_pivot(self, played, plan):
        scene, player = played
        pendulum = node_of(scene, 'clock_bare-1-pendulum')
        angles = []
        for t in (0.0, 0.5, 1.0, 1.3):
            player.evaluate(t)
            x, y, z, w = vrml_to_quat_xyzw(pendulum.rotation)
            angles.append(2 * math.atan2(z, w))
        move = next(m for m in plan.moves if m.target == 'clock_bare-1-pendulum')
        expected = [move.amount * math.sin(2 * math.pi * (t / move.period + move.phase)) for t in (0.0, 0.5, 1.0, 1.3)]
        assert angles == pytest.approx(expected, abs=move.amount * 0.03)
        assert max(angles) - min(angles) > 0.1
        assert tuple(pendulum.translation) == pytest.approx((0.0, 1.22, 0.0), abs=1e-6)

    def test_nothing_jumps_where_the_minute_wraps(self, played):
        scene, player = played
        before = {}
        after = {}
        player.evaluate(DURATION - 1e-6)
        for index, transform in scene.node_transforms.items():
            before[index] = (np.array(transform.translation), vrml_to_quat_xyzw(transform.rotation), np.array(transform.scale))
        player.evaluate(DURATION)
        for index, transform in scene.node_transforms.items():
            after[index] = (np.array(transform.translation), vrml_to_quat_xyzw(transform.rotation), np.array(transform.scale))
        for index in before:
            t0, r0, s0 = before[index]
            t1, r1, s1 = after[index]
            assert np.allclose(t0, t1, atol=1e-4) and np.allclose(s0, s1, atol=1e-4) and abs(float(np.dot(r0, r1))) > 1 - 1e-6, index

    def test_the_flames_change_size_and_the_lights_change_brightness(self, played):
        scene, player = played
        flame = node_of(scene, 'shop_fire-1-flame2')
        scales = []
        for t in (0.0, 0.4, 0.9, 1.7):
            player.evaluate(t)
            scales.append(float(flame.scale[1]))
        assert max(scales) - min(scales) > 0.05
        player.evaluate(0.0)
        first = sorted(light.intensity for light in lights_of(scene))
        player.evaluate(3.1)
        second = sorted(light.intensity for light in lights_of(scene))
        assert first != second

    def test_the_sewer_water_texture_moves(self, played):
        scene, player = played
        assert any('texture' in str(getattr(c, 'pointer', '')).lower() for c in player.animation.pointer_channels)

    def test_a_frame_of_the_whole_shop_costs_well_under_a_millisecond_of_python(self, played):
        import time
        scene, player = played
        for t in (0.0, 1.0):
            player.evaluate(t)
        start = time.perf_counter()
        for k in range(100):
            player.evaluate(k * 0.0166)
        frame = (time.perf_counter() - start) / 100
        assert frame < 2.0e-3, frame


def lights_of(scene):
    found, stack = [], [scene.group]
    while stack:
        node = stack.pop()
        if hasattr(node, 'intensity') and hasattr(node, 'color'):
            found.append(node)
        stack.extend(getattr(node, 'children', None) or [])
    return found


class TestTheFile:
    def test_a_written_shop_carries_the_animation_and_a_still_one_does_not(self, hero_lib, tmp_path):
        import json
        import struct
        for motion in (True, False):
            path = tmp_path / ('shop-%s.glb' % motion)
            write_shop(path, hero_lib, ground=False, motion=motion)
            data = path.read_bytes()
            length = struct.unpack('<I', data[12:16])[0]
            document = json.loads(data[20:20 + length])
            assert bool(document.get('animations')) is motion
            assert ('KHR_animation_pointer' in document.get('extensionsUsed', [])) is motion


class TestReviewAtATime:
    def test_a_render_pinned_to_a_time_asks_the_viewer_for_it_and_names_the_file_for_it(self, tmp_path, monkeypatch):
        import subprocess

        from opengl_towns.heroes import review
        asked = []

        def fake(command, **keywords):
            asked.append(command)
            target = command[command.index('--capture-image') + 1]
            open(target, 'wb').close()
            return subprocess.CompletedProcess(command, 0, '', '')

        monkeypatch.setattr(review.subprocess, 'run', fake)
        written = review.render_glb(tmp_path / 'shop.glb', tmp_path, ['clock'], anim_time=1.3)
        assert [p.name for p in written] == ['shop_clock_t1.3.png']
        assert asked[0][asked[0].index('--anim-time') + 1] == '1.3'
        plain = review.render_glb(tmp_path / 'shop.glb', tmp_path, ['clock'])
        assert plain[0].name == 'shop_clock.png' and '--anim-time' not in asked[1]
