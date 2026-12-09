"""The trophies over the hearth: the keeper's harness and axe on the door side of the stack, Mirelle's leathers and kit on the kitchen side.

The mounts are checked as arithmetic on the models' vertices in the room's frame: in front of the stack and its breast, between the heads at the bar and
the ceiling's timbers, clear of the kegs, the chandeliers, the torches and the gallery, with a light each in front of them.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from opengl_towns.heroes.furnishings_rogue import ROGUE_MOUNT, ROGUE_X
from opengl_towns.heroes.furnishings_trophy import KEEPER_MOUNT, KEEPER_Z
from opengl_towns.heroes.model import Model
from opengl_towns.heroes.tavern import hearth
from opengl_towns.heroes.tavern.layout import Lamp, Placement, lamps, layout
from opengl_towns.heroes.tavern.plan import TavernPlan
from opengl_towns.heroes.trophy_mount import (
    AXE_AT,
    BASE,
    BOARD_BACK,
    BOARD_FRONT,
    KIT_AT,
    SHELF_TOP,
    STACK_RADIUS,
    stack_face,
    w,
)
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.rng import Stream

TROPHIES = ('keeper_harness', 'battle_axe', 'rogue_leathers', 'rogue_kit')
#: The most triangles each piece may hold at levels 0 and 1; level 2 holds under a hundred.
BUDGET = {'keeper_harness': (12000, 6000), 'battle_axe': (2500, 1250), 'rogue_leathers': (9000, 4500), 'rogue_kit': (4000, 2000)}

_BUILT: dict[str, Model] = {}


def built(library, name: str) -> Model:
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def vertices(model: Model, level: int = 0) -> np.ndarray:
    return np.concatenate([np.asarray(p.positions, dtype='f8') for p in model.levels[level].primitives])


def world(points: np.ndarray, item: Placement) -> np.ndarray:
    """``points`` of a model in the room's frame, turned about +y by the placement's yaw and moved to where it stands."""
    c, s = math.cos(item.yaw), math.sin(item.yaw)
    x = points[:, 0] * c + points[:, 2] * s
    z = -points[:, 0] * s + points[:, 2] * c
    return np.stack([x + item.x, points[:, 1] + item.y, z + item.z], axis=1)


@pytest.fixture(scope='module')
def plan() -> TavernPlan:
    return TavernPlan()


@pytest.fixture(scope='module')
def trophies(plan) -> dict[str, Placement]:
    return {item.name: item for item in layout(plan) if item.room == 'trophy'}


def inside_hearth(points: np.ndarray, plan: TavernPlan, margin: float) -> np.ndarray:
    """Which of ``points`` are inside the hearth's solids by more than ``margin``: the block, the two steps of the breast and the octagonal stack."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    hx, hz = plan.hearth_x, plan.hearth_z
    block = (np.abs(x) < hx - margin) & (np.abs(z) < hz - margin) & (y > 0.12) & (y < 2.4 - margin)
    first = (np.abs(x) < hx - 0.1 - margin) & (np.abs(z) < hz - 0.1 - margin) & (y > 2.4) & (y < 3.0)
    second = (np.abs(x) < hx - 0.3 - margin) & (np.abs(z) < hz - 0.2 - margin) & (y > 3.0) & (y < 3.5)
    octagon = (y > 3.5) & (y < 11.0)
    for k in range(8):
        a = 2 * math.pi * (k + 0.5) / 8
        distance = x * math.cos(a) + z * math.sin(a)
        octagon &= distance < STACK_RADIUS * math.cos(math.pi / 8) - margin
    return block | first | second | octagon


class TestRegistry:
    def test_the_four_pieces_are_registered_with_notes(self):
        for name in TROPHIES:
            assert name in FURNISHINGS and FURNISHINGS[name].notes

    @pytest.mark.parametrize('name', TROPHIES)
    def test_each_meets_its_budget_at_three_levels(self, hero_lib, name):
        counts = [built(hero_lib, name).triangles(level) for level in range(3)]
        top, middle = BUDGET[name]
        assert counts[0] <= top and counts[1] <= middle and counts[2] < 100 and counts[0] > counts[1] > counts[2], counts

    @pytest.mark.parametrize('name', TROPHIES)
    def test_each_carries_the_pictures_it_is_drawn_with(self, hero_lib, name):
        used = {p.extras['material'] for p in built(hero_lib, name).levels[0].primitives}
        wanted = {'keeper_harness': {'plate_steel', 'tabard_faded', 'brass', 'leather_black', 'oak_mid', 'plaque_brass', 'relief_wyvern'},
                  'battle_axe': {'plate_steel', 'axe_cheek', 'leather_black', 'iron', 'steel_bright'},
                  'rogue_leathers': {'leather_studded', 'leather_stitched', 'leather_black', 'plaque_brass', 'oak_mid'},
                  'rogue_kit': {'steel_bright', 'steel_blued', 'rope_silk', 'leather_stitched', 'leather_black', 'brass', 'iron'}}[name]
        assert wanted <= used, wanted - used


class TestMountsStandOnTheHearth:
    def test_the_stack_is_the_octagon_the_mount_assumes(self, plan, hero_lib):
        mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=1.0)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=2)
        with frame.active():
            hearth.build_hearth(frame, plan, Stream(3, 'h'))
        points = np.concatenate([np.asarray(p.positions) for p in mesh.mesh('h').primitives])
        ring = points[np.abs(points[:, 1] - 3.5) < 1e-3]
        ring = ring[np.abs(np.hypot(ring[:, 0], ring[:, 2]) - STACK_RADIUS) < 0.02]
        assert len(np.unique(np.round(ring[:, [0, 2]], 3), axis=0)) == 8
        ridge = ring[np.abs(ring[:, 0]) < 1e-3]
        assert ridge[:, 2].max() == pytest.approx(STACK_RADIUS, abs=1e-3) and ridge[:, 2].min() == pytest.approx(-STACK_RADIUS, abs=1e-3)
        # the next vertex round the octagon is where stack_face stops falling at a constant slope
        vertex = STACK_RADIUS * math.sin(math.pi / 4)
        assert np.any(np.isclose(ring[:, 0], vertex, atol=1e-3) & np.isclose(ring[:, 2], vertex, atol=1e-3))
        assert STACK_RADIUS + stack_face(vertex) == pytest.approx(vertex, abs=1e-6) and stack_face(0.0) == 0.0

    def test_the_harness_faces_the_door_and_the_leathers_face_the_kitchen(self, trophies):
        assert (trophies['keeper_harness'].z, trophies['keeper_harness'].yaw) == (STACK_RADIUS, 0.0)
        assert (trophies['rogue_leathers'].z, trophies['rogue_leathers'].yaw) == (-STACK_RADIUS, pytest.approx(math.pi))
        assert trophies['keeper_harness'].x == trophies['rogue_leathers'].x == 0.0

    @pytest.mark.parametrize('name', TROPHIES)
    def test_no_vertex_is_inside_the_stone_of_the_hearth(self, plan, trophies, hero_lib, name):
        points = world(vertices(built(hero_lib, name)), trophies[name])
        assert int(inside_hearth(points, plan, 0.03).sum()) == 0

    @pytest.mark.parametrize(('name', 'mount'), [('keeper_harness', KEEPER_MOUNT), ('rogue_leathers', ROGUE_MOUNT)])
    def test_the_board_stands_clear_of_the_ridge_and_its_stays_reach_the_stone(self, trophies, hero_lib, name, mount):
        item = trophies[name]
        points = world(vertices(built(hero_lib, name)), item)
        depth = (points[:, 2] - item.z) * np.sign(item.z)
        board = depth[(depth > BOARD_BACK - 0.001) & (depth < BOARD_FRONT + 0.001) & (points[:, 1] > BASE + SHELF_TOP + 0.1)]
        assert len(board) > 20 and board.min() == pytest.approx(BOARD_BACK, abs=0.001)
        x = mount.width / 2 - 0.32
        for stay, face in ((mount.upper_stay, stack_face(x)), (mount.lower_stay, -0.6)):
            near = (np.abs(points[:, 1] - (BASE + stay)) < 0.015) & (np.abs(np.abs(points[:, 0]) - x) < 0.015)
            # the upper stays end 2 cm into the face of the stack, the lower ones 2 cm into the face of the breast
            assert depth[near].min() == pytest.approx(face + 0.02, abs=0.005), (stay, depth[near].min(), face)

    @pytest.mark.parametrize('name', ['keeper_harness', 'rogue_leathers'])
    def test_the_shelf_rests_on_the_ledge_of_the_cornice(self, plan, trophies, hero_lib, name):
        item = trophies[name]
        points = world(vertices(built(hero_lib, name)), item)
        shelf = points[np.abs(points[:, 1] - (BASE + SHELF_TOP - 0.1)) < 0.001]
        toward = np.sign(item.z)
        back = ((shelf[:, 2] - item.z) * toward).min()
        # the shelf starts over the ledge, which is the hearth block's front face (1.1 m from the axis) and its cornice (0.2 m more)
        assert plan.hearth_z - 0.01 <= item.z * toward + back <= plan.hearth_z + 0.21

    def test_the_boards_hang_above_the_bar_and_below_the_ring_beam(self, plan, trophies, hero_lib):
        for name in TROPHIES:
            points = world(vertices(built(hero_lib, name)), trophies[name])
            assert points[:, 1].min() > 2.15
            assert points[:, 1].max() < plan.beams - 0.35 - 0.02

    def test_every_board_is_above_head_height_at_the_bar(self, trophies, hero_lib):
        for name in ('keeper_harness', 'rogue_leathers'):
            points = world(vertices(built(hero_lib, name)), trophies[name])
            assert points[:, 1].min() > 2.15 and BASE + SHELF_TOP >= 2.4


class TestTheAxeAndTheKit:
    def test_the_axe_hangs_in_front_of_the_board_over_the_shelf(self, trophies, hero_lib):
        item = trophies['battle_axe']
        points = world(vertices(built(hero_lib, 'battle_axe')), item)
        z = (points[:, 2] - STACK_RADIUS)
        assert z.min() == pytest.approx(BOARD_FRONT, abs=0.002) and z.max() < BOARD_FRONT + 0.12
        assert points[:, 1].min() > BASE + SHELF_TOP + 0.05 and points[:, 1].max() < BASE + SHELF_TOP + KEEPER_MOUNT.height
        assert np.abs(points[:, 0]).max() < KEEPER_MOUNT.width / 2 - 0.04

    def test_the_axe_passes_behind_the_stand_and_clear_of_the_harness(self, trophies, hero_lib):
        axe = world(vertices(built(hero_lib, 'battle_axe')), trophies['battle_axe'])
        keeper = world(vertices(built(hero_lib, 'keeper_harness')), trophies['keeper_harness'])
        in_height = keeper[(keeper[:, 1] > axe[:, 1].min()) & (keeper[:, 1] < axe[:, 1].max()) & (keeper[:, 2] > STACK_RADIUS + BOARD_FRONT + 0.15)]
        assert len(in_height) > 50
        assert axe[:, 2].max() + 0.005 < in_height[:, 2].min()

    def test_the_axe_lies_along_the_board_with_the_head_at_one_end(self, hero_lib):
        points = vertices(built(hero_lib, 'battle_axe'))
        assert points[:, 0].max() - points[:, 0].min() > 1.2
        head = points[points[:, 0] > 0.5]
        assert head[:, 1].max() - head[:, 1].min() > 0.35

    def test_the_kit_hangs_on_mirelles_board_to_the_right_of_the_stand(self, trophies, hero_lib):
        kit = world(vertices(built(hero_lib, 'rogue_kit')), trophies['rogue_kit'])
        leathers = world(vertices(built(hero_lib, 'rogue_leathers')), trophies['rogue_leathers'])
        # her board faces -z, so the board's right is the world's -x
        figure = leathers[(leathers[:, 2] < -STACK_RADIUS - BOARD_FRONT - 0.12) & (leathers[:, 1] > BASE + SHELF_TOP + 0.35)]
        assert len(figure) > 500
        assert kit[:, 0].max() < figure[:, 0].min() - 0.02
        assert kit[:, 0].min() > -ROGUE_MOUNT.width / 2 - 0.0 and kit[:, 0].max() < ROGUE_MOUNT.width / 2
        assert (-kit[:, 2] - STACK_RADIUS).min() == pytest.approx(BOARD_FRONT - 0.001, abs=0.004)
        assert kit[:, 1].min() > BASE + SHELF_TOP and kit[:, 1].max() < BASE + SHELF_TOP + ROGUE_MOUNT.height

    def test_the_boots_stand_on_the_shelf_between_the_candle_and_the_stand(self, hero_lib):
        points = vertices(built(hero_lib, 'rogue_leathers'))
        boots = points[(points[:, 1] > SHELF_TOP + 0.02) & (points[:, 1] < SHELF_TOP + 0.3) & (points[:, 0] < -0.35) & (points[:, 0] > -0.62)]
        assert len(boots) > 100
        assert boots[:, 0].max() < ROGUE_X - 0.1 and boots[:, 2].max() < 0.38

    def test_the_placements_use_the_offsets_the_models_are_drawn_for(self, trophies):
        assert trophies['battle_axe'].x == AXE_AT[0] and trophies['battle_axe'].y == pytest.approx(BASE + AXE_AT[1])
        assert trophies['rogue_kit'].x == -KIT_AT[0] and trophies['rogue_kit'].yaw == pytest.approx(math.pi)


class TestNothingElseIsWhereTheyHang:
    @staticmethod
    def _others(plan, trophies, hero_lib) -> list[tuple[Placement, np.ndarray]]:
        centre = np.array([0.0, 3.4, 0.0])
        out = []
        for item in layout(plan):
            if item.room == 'trophy' or item.name not in FURNISHINGS:
                continue
            if np.hypot(item.x - centre[0], item.z - centre[2]) > 7.0 or item.y > 6.0:
                continue
            out.append((item, world(vertices(built(hero_lib, item.name)), item)))
        return out

    def test_no_other_furnishing_comes_within_fifteen_centimetres_of_a_trophy(self, plan, trophies, hero_lib):
        displays = {name: cKDTree(world(vertices(built(hero_lib, name)), trophies[name])) for name in TROPHIES}
        for item, points in self._others(plan, trophies, hero_lib):
            for name, tree in displays.items():
                distance = tree.query(points)[0].min()
                assert distance > 0.15, (item.name, name, distance)

    def test_the_kegs_the_chandeliers_and_the_torches_are_far_from_the_boards(self, plan, trophies, hero_lib):
        keeper = world(vertices(built(hero_lib, 'keeper_harness')), trophies['keeper_harness'])
        rogue = world(vertices(built(hero_lib, 'rogue_leathers')), trophies['rogue_leathers'])
        for item in layout(plan):
            if item.name in ('keg_on_cradle', 'chandelier_wheel', 'wall_torch') and item.y < 5.0:
                for points in (keeper, rogue):
                    gap = np.hypot(points[:, 0] - item.x, points[:, 2] - item.z).min()
                    assert gap > (1.2 if item.name != 'keg_on_cradle' else 1.4), (item.name, item.x, item.z, gap)

    def test_the_gallery_and_its_underside_are_out_of_reach(self, plan, trophies, hero_lib):
        for name in TROPHIES:
            points = world(vertices(built(hero_lib, name)), trophies[name])
            assert np.hypot(points[:, 0], points[:, 2]).max() < plan.gallery_in - 3.0
            assert plan.gallery < points[:, 1].min() or np.hypot(points[:, 0], points[:, 2]).max() < plan.gallery_in


@pytest.fixture(scope='module')
def trophy_lamps(plan) -> dict[str, Lamp]:
    return {lamp.name: lamp for lamp in lamps(plan) if lamp.name.startswith('trophy')}


class TestTheLights:
    def test_each_display_has_a_warm_light_of_short_range(self, trophy_lamps):
        assert set(trophy_lamps) == {'trophy-keeper', 'trophy-rogue'}
        for lamp in trophy_lamps.values():
            r, g, b = lamp.color
            assert r >= g >= b and r >= 0.9 and b <= 0.5
            assert 0.0 < lamp.range <= 4.0 and 0.0 < lamp.intensity <= 12.0

    @pytest.mark.parametrize(('lamp', 'name'), [('trophy-keeper', 'keeper_harness'), ('trophy-rogue', 'rogue_leathers')])
    def test_the_light_stands_in_front_of_its_display_clear_of_the_model(self, trophy_lamps, trophies, hero_lib, lamp, name):
        light = trophy_lamps[lamp]
        points = world(vertices(built(hero_lib, name)), trophies[name])
        position = np.array([light.x, light.y, light.z])
        assert np.linalg.norm(points - position, axis=1).min() > 0.1
        assert math.copysign(1.0, light.z) == math.copysign(1.0, trophies[name].z)
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        assert np.linalg.norm(centre - position) < light.range

    def test_the_light_does_not_reach_the_alcoves_or_the_gallery(self, plan, trophy_lamps):
        for light in trophy_lamps.values():
            assert math.hypot(light.x, light.z) + light.range < plan.column_ring


class TestTheHarnessCarriesItsHistory:
    def test_the_wyvern_bit_the_left_pauldron_only(self, hero_lib):
        from opengl_towns.heroes.furnishings_trophy import _bite

        dents = _bite()
        assert len(dents) >= 8 and all(d.centre[0] < -0.2 and d.depth > 0.0 for d in dents)
        assert max(d.depth for d in dents) >= 0.02

    def test_only_the_left_shoulder_carries_the_bite(self, hero_lib):
        steel = np.concatenate([np.asarray(p.positions, dtype='f8') for p in built(hero_lib, 'keeper_harness').levels[0].primitives if p.extras['material'] == 'plate_steel'])
        left = cKDTree(steel[steel[:, 0] < -0.2])

        def mismatch(mask: np.ndarray) -> float:
            """The largest distance from a vertex of the right side, mirrored, to the nearest vertex of the left."""
            right = steel[mask & (steel[:, 0] > 0.2)] * np.array([-1.0, 1.0, 1.0])
            return float(left.query(right)[0].max())

        assert mismatch((steel[:, 1] > w(3.78)) & (steel[:, 0] > 0.2)) > 0.01
        assert mismatch((steel[:, 1] < w(3.6)) & (steel[:, 0] > 0.3)) < 1e-4

    def test_the_tabard_bears_its_own_picture(self, hero_lib):
        model = built(hero_lib, 'keeper_harness')
        tabard = [p for p in model.levels[0].primitives if p.extras['material'] == 'tabard_faded']
        assert tabard
        uv = np.concatenate([np.asarray(p.attributes['TEXCOORD_0']) for p in tabard])
        assert uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6

    def test_the_figure_stands_in_the_boards_middle_and_is_a_big_mans(self, hero_lib):
        steel = np.concatenate([np.asarray(p.positions) for p in built(hero_lib, 'keeper_harness').levels[0].primitives if p.extras['material'] == 'plate_steel'])
        body = steel[steel[:, 1] > w(3.3)]
        assert abs((body[:, 0].min() + body[:, 0].max()) / 2) < 0.02
        assert 0.85 < body[:, 0].max() - body[:, 0].min() < 1.05
        assert 0.9 < body[:, 1].max() - w(3.0) < 1.35
        assert KEEPER_Z - 0.2 < (body[:, 2].min() + body[:, 2].max()) / 2 < KEEPER_Z + 0.2


class TestMirellesLeathersAreSlender:
    def test_her_torso_is_narrower_than_his(self):
        from opengl_towns.heroes import furnishings_rogue, furnishings_trophy

        widest = {'hers': max(row[1] for row in furnishings_rogue._TORSO), 'his': max(row[1] for row in furnishings_trophy._TORSO)}
        assert widest['hers'] < 0.85 * widest['his']

    def test_the_mends_are_a_second_leather_over_the_first(self, hero_lib):
        used = {p.extras['material'] for p in built(hero_lib, 'rogue_leathers').levels[0].primitives}
        assert {'leather_studded', 'leather_black'} <= used
        low = {p.extras['material'] for p in built(hero_lib, 'rogue_leathers').levels[2].primitives}
        assert len(low) >= 3


@pytest.fixture(scope='module')
def pictures():
    from opengl_towns.heroes import artwork_armour as a

    return {'steel': a.plate_steel(256), 'brown': a.leather(256, 'leather_stitched'), 'studded': a.leather(256, 'leather_studded'),
            'black': a.leather(256, 'leather_black'), 'tabard': a.tabard_faded(256), 'plaque': a.plaque_brass(256), 'cheek': a.axe_cheek(256)}


class TestTheirPictures:
    """What the drawn textures of the harness and the leathers hold, at 256 pixels."""

    def test_steel_is_metal_with_polished_and_oiled_patches(self, pictures):
        steel = pictures['steel']
        assert float(np.mean(steel.metallic)) > 0.95
        assert 0.1 <= float(np.min(steel.roughness)) < 0.3 and 0.4 < float(np.max(steel.roughness)) < 0.95
        assert float(steel.colour.max()) - float(steel.colour.min()) > 0.3

    def test_leather_is_not_metal_except_for_its_studs_and_is_darker_than_steel(self, pictures):
        assert float(np.max(pictures['brown'].metallic)) == 0.0 and float(np.max(pictures['black'].metallic)) == 0.0
        studs = pictures['studded'].metallic > 0.5
        assert 0.01 < float(studs.mean()) < 0.12
        assert float(pictures['brown'].colour.mean()) < 0.6 * float(pictures['steel'].colour.mean())

    def test_black_leather_is_darker_than_brown_and_worn_brown_at_the_seam(self, pictures):
        assert float(pictures['black'].colour.mean()) < 0.6 * float(pictures['brown'].colour.mean())
        seam = pictures['black'].colour[:, :14].mean(axis=(0, 2))
        middle = pictures['black'].colour[:, 100:156].mean(axis=(0, 2))
        assert seam.mean() > middle.mean()

    def test_a_stitched_seam_runs_down_each_edge_in_pale_waxed_thread(self, pictures):
        colour = pictures['brown'].colour
        column = colour[:, int(0.026 * 256)]
        pale = (column.mean(axis=1) > 0.5).mean()
        assert 0.3 < pale < 0.8
        assert float(colour[:, 100:156].mean()) < 0.35

    def test_the_tabard_is_blue_with_a_gold_device_and_a_frayed_hem(self, pictures):
        colour = pictures['tabard'].colour
        middle = colour[60:190, 60:190].reshape(-1, 3)
        gold = (middle[:, 0] > middle[:, 2] + 0.15)
        blue = (middle[:, 2] > middle[:, 0] + 0.05)
        assert 0.04 < gold.mean() < 0.6 and blue.mean() > 0.2
        hem = colour[-6:].mean(axis=(0, 1))
        assert hem[0] > 0.4

    def test_the_plaque_is_brass_with_dark_engraving_and_the_cheek_is_steel_with_gold_runes(self, pictures):
        plaque, cheek = pictures['plaque'].colour, pictures['cheek'].colour
        assert plaque[..., 0].mean() > plaque[..., 2].mean() + 0.1 and float(plaque.min()) < 0.25
        gold = (cheek[..., 0] > cheek[..., 2] + 0.2)
        assert 0.005 < gold.mean() < 0.1
        assert float(np.mean(pictures['cheek'].metallic)) == 1.0
