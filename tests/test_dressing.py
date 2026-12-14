"""Yards, hedges, pocket squares, bunting, covered lanes, the plan overlay and the fantasy style."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.alleys import covered_lane
from openglcontext_towns.frame import Frame
from openglcontext_towns.landmarks import bunting
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.overlay import plan_overlay
from openglcontext_towns.rng import Stream
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import Levels, TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.yards import hedge, pocket_square

from .test_town import small_plan


def flat(x: float, z: float) -> float:
    return 0.0


def positions(mesh: MeshBuilder) -> np.ndarray:
    return np.concatenate([p.positions for p in mesh.mesh().primitives])


def test_hedge_stays_along_its_line_and_is_lumpy(library) -> None:
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    hedge(frame, np.array([0.0, 0.0]), np.array([6.0, 0.0]), flat, Stream(1, 'h'))
    pos = positions(mesh)
    assert pos[:, 0].min() > -0.7 and pos[:, 0].max() < 6.7
    assert np.abs(pos[:, 2]).max() < 0.8
    assert 0.8 < pos[:, 1].max() < 1.6
    assert len({p.extras['material'] for p in mesh.mesh().primitives}) >= 2


def test_a_hedge_is_leaf_clumps_over_a_core_and_has_no_sparse_cards(library) -> None:
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    hedge(frame, np.array([0.0, 0.0]), np.array([6.0, 0.0]), flat, Stream(1, 'h'))
    materials = {p.extras['material'] for p in mesh.mesh().primitives}
    assert 'hedge_core' in materials
    assert {m for m in materials if m != 'hedge_core'} <= {'clump_leaf', 'clump_leaf_dark', 'clump_leaf_light'}


def test_pocket_square_builds_within_its_radius(library) -> None:
    mesh = MeshBuilder(library)
    pocket_square(mesh, np.array([10.0, 20.0]), flat, 3, 0, radius=5.0)
    pos = positions(mesh)
    assert len(pos) > 50
    assert np.abs(pos[:, [0, 2]] - np.array([10.0, 20.0])).max() < 7.0


def test_some_pocket_squares_have_a_fountain_at_the_middle(library) -> None:
    centre = np.array([10.0, 20.0])
    with_water = 0
    for seed in range(1, 25):
        mesh = MeshBuilder(library)
        pocket_square(mesh, centre, flat, seed, 0, radius=5.0)
        names = {p.extras['material'] for p in mesh.mesh().primitives}
        with_water += 'puddle' in names
    assert 0 < with_water < 24


def test_bunting_hangs_between_its_ends(library) -> None:
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    a, b = np.array([0.0, 5.0, 0.0]), np.array([10.0, 5.0, 0.0])
    bunting(frame, a, b, Stream(2, 'b'), sag=0.7)
    pos = positions(mesh)
    assert pos[:, 1].max() <= 5.05
    assert pos[:, 1].min() > 3.8


def test_covered_lane_roofs_the_lane(library) -> None:
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    covered_lane(frame, np.array([0.0, 0.0]), np.array([0.0, 12.0]), 0.0, Stream(5, 'lane'))
    pos = positions(mesh)
    assert 2.5 < pos[:, 1].max() < 3.2
    assert pos[:, 2].min() > -1.0 and pos[:, 2].max() < 13.0


@pytest.fixture(scope='module')
def fantasy_town() -> Town:
    plan = small_plan().with_world(style='fantasy')
    return Town(plan, RollingTerrain(3, relief=5.0))


def test_plan_overlay_marks_the_streets(library, fantasy_town: Town) -> None:
    mesh = plan_overlay(fantasy_town, library, (-60, -60, 60, 60), flat)
    pos = np.concatenate([p.positions for p in mesh.primitives])
    assert len(pos) > 100
    assert pos[:, 1].min() >= 0.0


def test_town_geometry_regions_stay_inside_their_bounds(library, fantasy_town: Town) -> None:
    geometry = TownGeometry(fantasy_town, library)
    bounds = (-40.0, -40.0, 40.0, 40.0)
    mesh = geometry.region(bounds, (0.0, 0.0), Levels(30.0, 60.0), ground=False, props=False)
    pos = np.concatenate([p.positions for p in mesh.primitives])
    assert pos[:, 1].max() < 60.0
    # buildings straddling the bounds are whole, but nothing wanders far beyond them
    assert np.abs(pos[:, [0, 2]]).max() < 40.0 + 45.0


def test_yard_pieces_follow_a_slope(library) -> None:
    from openglcontext_towns.yard import fence
    from openglcontext_towns.yards import _lifted, _pieces

    def slope(x: float, z: float) -> float:
        return 0.2 * x

    mesh = MeshBuilder(library)
    for a, b in _pieces(np.array([0.0, 0.0]), np.array([30.0, 0.0])):
        fence(_lifted(mesh, slope, *(a + b) / 2, 0), tuple(a), tuple(b), stream=Stream(1, 'f'))
    pos = positions(mesh)
    # a fence post at the far end stands near 0.2 * 30 = 6 m, not at the origin's ground
    assert pos[:, 1].max() > 6.0
    assert pos[:, 1].min() > -0.2


def test_region_detail_follows_the_nearest_of_several_viewers(library, fantasy_town: Town) -> None:
    geometry = TownGeometry(fantasy_town, library)
    bounds = (-100.0, -100.0, 100.0, 100.0)
    levels = Levels(25.0, 40.0)
    one = geometry.region(bounds, (0.0, 0.0), levels, ground=False, props=False)
    two = geometry.region(bounds, [(0.0, 0.0), (70.0, 70.0)], levels, ground=False, props=False)
    count = lambda mesh: sum(len(p.indices) for p in mesh.primitives)  # noqa: E731
    assert count(two) > count(one)


def test_plan_overlay_stays_inside_its_bounds(library, fantasy_town: Town) -> None:
    bounds = (-50.0, -50.0, 50.0, 50.0)
    mesh = plan_overlay(fantasy_town, library, bounds, flat)
    pos = np.concatenate([p.positions for p in mesh.primitives])
    # a line starting inside the bounds may run a block's length past them
    assert np.abs(pos[:, [0, 2]]).max() < 50.0 + 40.0


def test_retaining_wall_spans_ground_to_terrace(library) -> None:
    from openglcontext_towns.yards import retaining_wall
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    retaining_wall(frame, np.array([0.0, 0.0]), np.array([3.0, 0.0]), 0.0, 1.5)
    pos = positions(mesh)
    assert pos[:, 1].min() < 0.0
    assert 1.6 < pos[:, 1].max() < 2.0
    assert pos[:, 0].min() > -0.1 and pos[:, 0].max() < 3.1


def test_steps_climb_between_terrace_and_ground(library) -> None:
    from openglcontext_towns.yards import steps
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    steps(frame, np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0, -1.5, Stream(1, 's'))
    pos = positions(mesh)
    assert pos[:, 1].max() <= 0.01 and pos[:, 1].min() < -1.4
    assert pos[:, 2].min() > -0.01 and 2.6 < pos[:, 2].max() < 2.8  # eight treads of 0.34 m run out from the wall


def test_clock_gate_stands_over_the_road(library) -> None:
    from openglcontext_towns.fortifications import clock_gate
    mesh = MeshBuilder(library)
    frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
    clock_gate(frame, 10.0, 20.0, 0.0, np.array([0.0, -1.0]), Stream(1, 'g'), size=8.4, height=19.0)
    pos = positions(mesh)
    assert np.abs(pos[:, [0, 2]] - np.array([10.0, 20.0])).max() < 8.4 / 2 + 1.5
    assert 19.0 < pos[:, 1].max() < 28.0
    assert 'clock_face' in {p.extras['material'] for p in mesh.mesh().primitives}


def test_a_long_bridge_carries_houses_on_both_sides(library) -> None:
    from openglcontext_towns.waterworks import bridge
    plain, built = MeshBuilder(library), MeshBuilder(library)
    for mesh, houses in ((plain, False), (built, True)):
        frame = Frame(mesh, (0, 0, 0), 0.0, None, detail=0)
        bridge(frame, np.array([0.0, 0.0]), np.array([0.0, 26.0]), 2.0, 2.0, 7.0, 0.0, Stream(1, 'b'), houses=houses)
    top = lambda m: float(positions(m)[:, 1].max())  # noqa: E731
    assert top(built) > top(plain) + 5.0
    xs = positions(built)[:, 0]
    assert xs.min() < -3.0 and xs.max() > 3.0


def test_church_proportions_follow_the_footprint() -> None:
    from openglcontext_towns.church import church_proportions
    assert church_proportions((14.0, 34.0)) == pytest.approx((16.98, 19.5), abs=0.1)
    small, large = church_proportions((10.0, 22.0)), church_proportions((14.0, 34.0))
    assert small[0] < large[0] and small[1] < large[1]


def test_parishes_add_churches_clear_of_the_main_one() -> None:
    from openglcontext_towns.bin.town import sample_plan
    plan = sample_plan(4, 230.0, 1300, 'english', 6)
    churches = plan.of_kind('church')
    assert 3 <= len(churches) <= 7
    assert len({f.id for f in churches}) == len(churches)


def _near_a_wall(town, point, tolerance: float) -> bool:
    from openglcontext_towns.biography import footprints
    from openglcontext_towns.geometry import distance_to_polyline
    for building in town.buildings:
        for shape in footprints(building):
            if float(distance_to_polyline(np.array([point]), np.vstack([shape, shape[:1]]))[0]) <= tolerance:
                return True
    return False


def test_every_string_of_bunting_is_tied_to_a_wall_at_each_end(library, monkeypatch) -> None:
    from openglcontext_towns import tiles as tiles_module
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import Levels, TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=2.0)), library)
    strings: list[tuple[np.ndarray, np.ndarray]] = []
    monkeypatch.setattr(tiles_module, 'bunting', lambda frame, a, b, stream, **kw: strings.append((np.asarray(a), np.asarray(b))))
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    geometry.festoons(mesh, (-300.0, -300.0, 300.0, 300.0), (0.0, 0.0), Levels(500.0, 500.0))
    assert strings
    for a, b in strings:
        assert _near_a_wall(geometry.town, a[[0, 2]], 0.5) and _near_a_wall(geometry.town, b[[0, 2]], 0.5), (a, b)


def test_a_ladder_leans_on_a_wall_the_building_has(library, monkeypatch) -> None:
    from openglcontext_towns import yards as yards_module
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=2.0)), library)
    placed: list[np.ndarray] = []
    monkeypatch.setattr(yards_module, 'ladder', lambda frame, **kw: placed.append(np.asarray(frame.origin)))
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    for building in geometry.town.buildings:
        geometry.building(mesh, building, 0)
    assert placed
    for origin in placed:
        assert _near_a_wall(geometry.town, origin[[0, 2]], 0.5), origin
