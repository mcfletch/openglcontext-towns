from __future__ import annotations

import numpy as np
import pytest

from opengl_towns.frame import Frame
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.plan import Feature, TownPlan, World
from opengl_towns.rng import Stream
from opengl_towns.terrain import RollingTerrain
from opengl_towns.town import Town
from opengl_towns.waterworks import boat, bridge, crane, wharf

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
    from opengl_towns.streets import StreetNetwork, _find_bridges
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
    from opengl_towns.streets import join_ways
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
    from opengl_towns.streets import prune_dead_ends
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
    from opengl_towns.streets import prune_dead_ends
    ring = np.array([[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]])
    drawn = ('drawn', 'lane', np.array([[-20.0, 30.0], [20.0, 30.0]]))
    kept = prune_dead_ends([drawn], ring, keep={'drawn'})
    assert len(kept) == 1 and kept[0][2] == pytest.approx(drawn[2])
    assert prune_dead_ends([drawn], ring) == []
