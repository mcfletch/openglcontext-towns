from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plan import Feature, TownPlan, World
from openglcontext_towns.rng import Stream
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.waterworks import boat, bridge, crane, wharf

RIVER = np.array([[-300.0, 60.0], [-100.0, 30.0], [100.0, 50.0], [300.0, 20.0]])


def builder(library) -> MeshBuilder:
    return MeshBuilder({n: library[n] for n in library._materials}, cell=1.5)


def test_bridge_builds_walls_arches_and_a_deck(library) -> None:
    mesh = builder(library)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    bridge(frame, np.array([0.0, 0.0]), np.array([22.0, 5.0]), 0.5, 0.5, 6.0, -0.4, Stream(1, 'b'))
    assert mesh.triangle_count() > 200
    assert {'stone_warm', 'cobble_warm', 'stone_blocks'} <= set(mesh.chunks)


def test_wharf_boat_and_crane_build(library) -> None:
    mesh = builder(library)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    wharf(frame, np.array([10.0, 10.0]), np.array([0.0, 1.0]), 0.6, -0.4, Stream(2, 'w'))
    boat(frame, 12.0, -0.2, 16.0, 0.4, Stream(3, 'boat'))
    crane(frame, 0.0, 0.0, 0.0, 0.0)
    positions = np.concatenate([c.arrays()['positions'] for c in mesh.chunks.values()])
    assert np.isfinite(positions).all()
    assert mesh.triangle_count() > 400


def test_a_river_gives_bridges_and_no_plots_in_the_water() -> None:
    terrain = RollingTerrain(6, relief=2.0, river=RIVER, river_width=18.0)
    plan = TownPlan(world=World(seed=4, radius=150.0)).with_feature(Feature('m', 'market', (0.0, 0.0), size=(24.0, 18.0)))
    town = Town(plan, terrain)
    assert town.streets.bridges, 'no road crossed the river'
    for start, end, width in town.streets.bridges:
        assert terrain.water(np.array([(start[0] + end[0]) / 2]), np.array([(start[1] + end[1]) / 2]))[0] or np.linalg.norm(end - start) > 4
        assert width > 2.0
    centres = np.array([p.centre for p in town.plots])
    assert not terrain.water(centres[:, 0], centres[:, 1]).any()


def test_terrain_without_a_river_has_no_water() -> None:
    terrain = RollingTerrain(3, relief=20.0)
    xs = np.linspace(-400, 400, 80)
    assert not terrain.water(xs, xs[::-1]).any()


class _Band:
    """Water between x = 10 and x = 20."""

    def water(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (x > 10.0) & (x < 20.0)


def _crossings(*lines: list[tuple[float, float]]) -> list[tuple[np.ndarray, np.ndarray, float]]:
    from openglcontext_towns.streets import StreetNetwork, _find_bridges
    net = StreetNetwork(lines=[('s%d' % i, 'street', np.array(points)) for i, points in enumerate(lines)])
    return _find_bridges(net, _Band())  # type: ignore[arg-type] # only water() is read


def test_ways_meeting_in_the_water_that_continue_each_other_are_one_bridge() -> None:
    bridges = _crossings([(0.0, 0.0), (15.0, 0.0)], [(15.0, 0.0), (30.0, 0.0)])
    assert len(bridges) == 1
    start, end, _ = bridges[0]
    assert min(start[0], end[0]) < 10.0 and max(start[0], end[0]) > 20.0


def test_ways_leaving_a_point_in_the_water_the_same_way_are_one_bridge() -> None:
    bridges = _crossings([(15.0, 0.0), (30.0, 0.0)], [(15.0, 0.0), (30.0, 3.0)])
    assert len(bridges) == 1


def test_ways_meeting_in_the_water_at_a_right_angle_keep_a_bridge_each() -> None:
    bridges = _crossings([(15.0, 0.0), (30.0, 0.0)], [(15.0, 0.0), (15.0, 30.0)])
    assert len(bridges) == 2


def _positions(mesh: MeshBuilder, material: str) -> np.ndarray:
    return mesh.chunks[material].arrays()['positions']


def test_the_roadway_of_a_bridge_meets_the_road_at_each_end_and_arches_between(library) -> None:
    mesh = builder(library)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    bridge(frame, np.array([0.0, 0.0]), np.array([20.0, 0.0]), 1.0, 1.4, 6.0, -0.4, Stream(1, 'b'))
    deck = _positions(mesh, 'cobble_warm')
    at_start, at_end = deck[deck[:, 0] < 1e-6], deck[deck[:, 0] > 20.0 - 1e-6]
    assert at_start[:, 1] == pytest.approx(1.0) and at_end[:, 1] == pytest.approx(1.4)
    assert deck[:, 1].max() > 1.4 + 0.5


def test_a_bridge_has_a_solid_wall_a_vault_and_a_parapet_the_width_of_the_bridge(library) -> None:
    mesh = builder(library)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    bridge(frame, np.array([0.0, 0.0]), np.array([20.0, 0.0]), 1.0, 1.0, 6.0, -0.4, Stream(1, 'b'))
    walls = _positions(mesh, 'stone_warm')
    assert {round(float(z), 3) for z in walls[:, 2]} >= {-3.0, 3.0}
    stone = _positions(mesh, 'stone_blocks')
    assert stone[:, 2].min() < -2.9 and stone[:, 2].max() > 2.9           # vaults and parapets reach across and along
    assert stone[:, 1].max() > 1.0 + 0.8                                     # a parapet stands over the roadway
    assert walls[:, 1].min() == pytest.approx(-1.4)                          # and the walls go down below the water


def _joined(*lines: list[tuple[float, float]]) -> list[np.ndarray]:
    from openglcontext_towns.streets import join_ways
    return [pts for _i, _k, pts in join_ways([('w%d' % i, 'street', np.array(points)) for i, points in enumerate(lines)])]


def test_a_way_ending_a_little_short_of_another_is_taken_up_to_it() -> None:
    along, ending = _joined([(0.0, 0.0), (20.0, 0.0)], [(10.0, 6.0), (10.0, 1.2)])
    assert ending[-1] == pytest.approx([10.0, 0.0])
    assert any(np.allclose(p, [10.0, 0.0]) for p in along)             # and the other way has a vertex there to meet it


def test_a_way_ending_far_from_any_other_is_left_alone() -> None:
    _, ending = _joined([(0.0, 0.0), (20.0, 0.0)], [(10.0, 30.0), (10.0, 12.0)])
    assert ending[-1] == pytest.approx([10.0, 12.0])


def test_a_way_that_already_meets_another_is_not_moved() -> None:
    _, ending = _joined([(0.0, 0.0), (20.0, 0.0)], [(10.0, 6.0), (10.0, 0.0)])
    assert ending[-1] == pytest.approx([10.0, 0.0])


def _pruned(*lines: list[tuple[float, float]], anchors: tuple[tuple[float, float], ...] = ()) -> list[np.ndarray]:
    from openglcontext_towns.streets import prune_dead_ends
    ring = np.array([[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]])
    kept = prune_dead_ends([('w%d' % i, 'street', np.array(points)) for i, points in enumerate(lines)], ring, [np.array(a) for a in anchors])
    return [pts for _i, _k, pts in kept]


def test_a_street_that_ends_in_nothing_is_cut_back_to_where_it_meets_another() -> None:
    along, across, spur = _pruned([(-99.0, 0.0), (99.0, 0.0)], [(-99.0, 10.0), (99.0, 10.0)], [(0.0, 0.0), (0.0, 20.0), (0.0, 40.0)])
    assert spur[-1] == pytest.approx([0.0, 10.0])                    # it stops where it crosses the street at 10


def test_a_street_that_meets_nothing_at_all_is_dropped() -> None:
    kept = _pruned([(-99.0, 0.0), (99.0, 0.0)], [(-20.0, 30.0), (20.0, 30.0)])
    assert len(kept) == 1


def test_a_street_ending_at_the_wall_or_an_anchor_is_left_alone() -> None:
    kept = _pruned([(-50.0, 0.0), (99.0, 0.0)], [(0.0, 0.0), (0.0, 60.0)], anchors=((0.0, 60.0),))
    assert len(kept) == 2 and kept[0][-1] == pytest.approx([99.0, 0.0]) and kept[1][-1] == pytest.approx([0.0, 60.0])


def test_a_way_the_plan_draws_is_not_pruned() -> None:
    from openglcontext_towns.streets import prune_dead_ends
    ring = np.array([[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]])
    drawn = ('drawn', 'lane', np.array([[-20.0, 30.0], [20.0, 30.0]]))
    kept = prune_dead_ends([drawn], ring, keep={'drawn'})
    assert len(kept) == 1 and kept[0][2] == pytest.approx(drawn[2])
    assert prune_dead_ends([drawn], ring) == []


def hull_triangles(library, length: float = 6.0, yaw: float = 0.7) -> np.ndarray:
    mesh = builder(library)
    boat(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None), 0.0, 0.0, 0.0, yaw, Stream(3, 'boat'), length=length)
    arrays = mesh.chunks['oak_weathered'].arrays()
    return arrays['positions'][arrays['indices'].reshape(-1, 3)].astype('f8')


@pytest.mark.parametrize('length', [4.5, 7.0, 18.0])
def test_a_boat_hull_is_a_closed_skin(library, length) -> None:
    """Every edge of the hull is shared by two triangles, so it has no gap to see through at the keel, the stem or the stern."""
    triangles = hull_triangles(library, length)
    keys = np.round(triangles, 4)
    edges: dict[tuple, int] = {}
    for tri in keys:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((tuple(tri[a]), tuple(tri[b]))))
            edges[edge] = edges.get(edge, 0) + 1
    assert min(edges.values()) >= 2, sum(1 for count in edges.values() if count < 2)


def test_a_boat_hull_faces_outward_and_is_planked_inside(library) -> None:
    triangles = hull_triangles(library)
    volume = float(np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.0)
    assert volume > 0.5                                    # outward winding encloses the water the hull displaces, the liner takes a little of it away
    assert float(triangles[:, :, 1].max()) - float(triangles[:, :, 1].min()) < 1.2


def test_a_treadwheel_crane_has_a_closed_tread_between_its_rims_and_a_load_on_the_hook(library) -> None:
    mesh = builder(library)
    crane(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None), 0.0, 0.0, 0.0, 0.0)
    arrays = mesh.chunks['oak_mid'].arrays()
    triangles = arrays['positions'][arrays['indices'].reshape(-1, 3)].astype('f8')
    wide = triangles[(np.ptp(triangles[:, :, 0], axis=1) > 2.4)]              # across the width of the wheel
    radius = np.hypot(wide.mean(axis=1)[:, 1] - 3.4, wide.mean(axis=1)[:, 2] + 0.3)
    ring = wide[(radius > 2.0) & (radius < 2.6)]
    assert len(ring) >= 36                                                    # two triangles for each of the tread's eighteen planks
    angles = np.arctan2(ring.mean(axis=1)[:, 1] - 3.4, ring.mean(axis=1)[:, 2] + 0.3)
    assert len(np.unique(np.round(angles, 1))) >= 17                          # all the way round
    load = mesh.chunks['oak_weathered'].arrays()['positions']
    assert (np.linalg.norm(load - np.array([0.0, 3.6, 3.9]), axis=1) < 0.7).any()          # a crate hangs under the hook's block


QUAY = [(2.5, np.array([[-12.0, 2.0], [12.0, 2.0]]))]       # a road 5 m wide across the bridge's start, along x


def test_roads_across_a_bridges_sides_leave_gaps_in_them() -> None:
    from openglcontext_towns.waterworks import road_gaps
    a, b = np.array([0.0, 0.0]), np.array([0.0, 20.0])
    gaps = road_gaps(a, b, 3.0, QUAY)
    assert len(gaps) == 1 and gaps[0][0] < 0.0 < 2.0 < 4.5 < gaps[0][1]     # the road's width, along the bridge
    assert road_gaps(a, b, 3.0, []) == []
    assert road_gaps(a, b, 3.0, [(2.5, np.array([[0.0, -5.0], [0.0, 30.0]]))]) == []   # a road along the bridge crosses neither side
    two = road_gaps(a, b, 3.0, QUAY + [(2.5, np.array([[-12.0, 3.0], [12.0, 3.0]]))])
    assert len(two) == 1                                                    # overlapping gaps are one


def _bridge_points(library, roads, houses=False, length=26.0):
    mesh = builder(library)
    bridge(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None), np.array([0.0, 0.0]), np.array([0.0, length]), 1.0, 1.0, 7.0, -0.4, Stream(1, 'b'),
           houses=houses, roads=roads)
    return {name: chunk.arrays()['positions'] for name, chunk in mesh.chunks.items()}


def test_a_bridges_parapet_does_not_stand_across_a_road(library) -> None:
    def parapet(points):
        stone = points['stone_blocks']
        return stone[(stone[:, 1] > 1.4) & (stone[:, 2] > 0.0) & (stone[:, 2] < 4.0)]
    assert len(parapet(_bridge_points(library, []))) > 0
    assert len(parapet(_bridge_points(library, QUAY))) == 0


def test_houses_on_a_bridge_keep_off_a_road_across_its_ends(library) -> None:
    def start(points):
        return min(float(p[:, 2].min()) for name, p in points.items() if name.startswith(('plaster', 'roof')))
    assert start(_bridge_points(library, [], houses=True)) < 4.0
    assert start(_bridge_points(library, QUAY, houses=True)) > 4.5


def test_a_towns_river_has_waves_a_viewer_on_the_bank_can_see() -> None:
    """The engine's FLOWING style is crests of 9 cm over 4.5 m with an 11 m ripple, a mirror from the bank; the town's river is steeper and tighter."""
    from OpenGLContext.scenegraph.water import FLOWING

    from openglcontext_towns.engine import RIVER_STYLE, river_mesh
    from openglcontext_towns.terrain import RollingTerrain
    terrain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=14.0)
    mesh = river_mesh(terrain, (-100.0, -100.0, 200.0, 200.0))
    assert mesh is not None and mesh.waveStyle.name == 'river'
    style = RIVER_STYLE
    assert style.amplitude >= 1.4 * FLOWING.amplitude and style.steepness >= 1.5 * FLOWING.steepness
    assert style.ripple <= FLOWING.ripple / 2.5 and style.speed >= FLOWING.speed and style.moving()


def test_the_river_is_written_as_water_with_its_style_and_loads_moving() -> None:
    """A tile carries the river as a tagged surface; untagged it loads as a flat sheet of glass."""
    from OpenGLContext.loaders import gltf
    from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

    from openglcontext_towns.engine import RIVER_STYLE, river_mesh
    from openglcontext_towns.terrain import RollingTerrain
    terrain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=14.0)
    mesh = river_mesh(terrain, (-100.0, -100.0, 200.0, 200.0))
    assert mesh is not None
    scene = gltf.load_gltf(write_glb([SceneNode(mesh=mesh, name='river')]))
    bodies = scene.hook_data['water']
    assert len(bodies) == 1
    style = bodies[0].style
    assert style.amplitude == pytest.approx(RIVER_STYLE.amplitude) and style.ripple == pytest.approx(RIVER_STYLE.ripple)
    assert style.speed == pytest.approx(RIVER_STYLE.speed) and style.moving()


def test_the_rivers_reflection_of_the_town_can_be_left_out() -> None:
    from OpenGLContext.loaders import gltf
    from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

    from openglcontext_towns.engine import river_mesh
    from openglcontext_towns.plan import World
    from openglcontext_towns.terrain import RollingTerrain
    terrain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=14.0)
    assert World().reflections is True
    for reflect in (True, False):
        mesh = river_mesh(terrain, (-100.0, -100.0, 200.0, 200.0), reflect=reflect)
        assert mesh is not None
        scene = gltf.load_gltf(write_glb([SceneNode(mesh=mesh, name='river')]))
        body, = scene.hook_data['water']
        assert bool(body.mesh.appearance.material.reflector.enabled) is reflect


def test_the_river_rests_between_draws_of_its_reflection_of_the_town() -> None:
    from OpenGLContext.loaders import gltf
    from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

    from openglcontext_towns.engine import RIVER_REFLECTION_REST, river_mesh
    from openglcontext_towns.terrain import RollingTerrain
    terrain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=14.0)
    mesh = river_mesh(terrain, (-100.0, -100.0, 200.0, 200.0))
    assert mesh is not None and RIVER_REFLECTION_REST >= 2
    scene = gltf.load_gltf(write_glb([SceneNode(mesh=mesh, name='river')]))
    body, = scene.hook_data['water']
    assert body.mesh.appearance.material.reflector.rest == RIVER_REFLECTION_REST


def test_a_wharf_has_steps_down_from_a_bank_above_its_deck(library) -> None:
    from openglcontext_towns.waterworks import QUAY_STEP_RISE

    def laid(bank: float | None) -> np.ndarray:
        mesh = builder(library)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
        wharf(frame, np.array([10.0, 10.0]), np.array([0.0, 1.0]), 0.5, -0.4, Stream(2, 'w'), bank=bank)
        chunk = mesh.chunks.get('stone_step')
        return chunk.arrays()['positions'] if chunk is not None else np.zeros((0, 3))

    steps = laid(1.7)
    assert len(steps) > 0
    assert steps[:, 1].max() == pytest.approx(1.7 - QUAY_STEP_RISE, abs=0.1)     # the highest tread is a riser below the bank
    assert steps[:, 2].max() <= 10.0 + 1e-3                                       # and they stand on the land side of the deck's edge
    assert len(laid(0.6)) == 0                                                    # a bank level with the deck needs none
    assert len(laid(None)) == 0


def _town_with_a_river(bank_height: float, walls: bool) -> TownGeometry:
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.textures import synthetic
    terrain = RollingTerrain(6, relief=2.0, river=RIVER, river_width=18.0, bank_height=bank_height)
    plan = (TownPlan(world=World(seed=4, radius=150.0, walls=walls))
            .with_feature(Feature('m', 'market', (0.0, 0.0), size=(24.0, 18.0))))
    import tempfile
    from pathlib import Path
    directory = Path(tempfile.mkdtemp())
    synthetic(directory)
    return TownGeometry(Town(plan, terrain), kit_library(directory))


def _wharves(geometry: TownGeometry, monkeypatch, library) -> list[float]:
    """The bank height over the water at each wharf the town's waterfront built."""
    import openglcontext_towns.tiles as tiles
    banks: list[float] = []
    monkeypatch.setattr(tiles, 'wharf', lambda frame, p, out, deck, water, stream, **kw: banks.append(kw.get('bank')))
    monkeypatch.setattr(tiles, 'boat', lambda *a, **k: None)
    mesh = builder(library)
    geometry.waterfront(mesh, (-150.0, -50.0, 150.0, 130.0), 1)
    return banks


def test_a_quay_is_built_where_the_bank_stands_well_over_the_water(monkeypatch, library) -> None:
    banks = _wharves(_town_with_a_river(1.7, walls=True), monkeypatch, library)
    assert banks and all(b is not None and b - (-0.4) > 1.0 for b in banks)    # the water stands at -0.4 m


def test_no_quay_is_built_on_a_low_bank_in_a_walled_town(monkeypatch, library) -> None:
    assert _wharves(_town_with_a_river(0.5, walls=True), monkeypatch, library) == []


def test_a_low_bank_in_an_open_town_still_has_quays(monkeypatch, library) -> None:
    assert _wharves(_town_with_a_river(0.5, walls=False), monkeypatch, library) != []


def test_a_river_is_made_in_segments_that_each_reflect_only_near_a_viewer() -> None:
    from openglcontext_towns.engine import RIVER_REFLECTION_RANGE, SEGMENT, river_mesh, river_meshes
    terrain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=14.0)
    bounds = (-300.0, -100.0, 300.0, 200.0)
    segments = river_meshes(terrain, bounds)
    assert len(segments) >= 4
    for mesh in segments:
        assert mesh.appearance.material.hook['reflectionRange'] == RIVER_REFLECTION_RANGE
        span = np.ptp(np.asarray(mesh.positions, dtype='f8')[:, [0, 2]], axis=0)
        assert float(np.hypot(*span)) <= SEGMENT * 1.6
    whole = river_mesh(terrain, bounds)
    assert whole is not None
    ends = np.asarray(whole.positions, dtype='f8')[:, [0, 2]]
    covered = np.concatenate([np.asarray(m.positions, dtype='f8')[:, [0, 2]] for m in segments])
    assert covered[:, 0].min() <= ends[:, 0].min() + 1.0 and covered[:, 0].max() >= ends[:, 0].max() - 1.0
    assert river_meshes(terrain, (1000.0, 1000.0, 1100.0, 1100.0)) == []


def test_segments_with_the_reflection_off_stay_off() -> None:
    from openglcontext_towns.engine import river_meshes
    terrain = RollingTerrain(3, relief=2.0, river=RIVER, river_width=14.0)
    for mesh in river_meshes(terrain, (-300.0, -100.0, 300.0, 200.0), reflect=False):
        assert mesh.appearance.material.hook['reflect'] is False
