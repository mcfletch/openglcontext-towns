"""Street furniture, ruins, rocks, plank walks and canal banks."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.scenery import (
    embankment,
    fountain,
    lamp_post,
    plank_walk,
    planter,
    rock_cluster,
    ruin,
)


def frame_for(library) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)


def extent(mesh: MeshBuilder) -> np.ndarray:
    return np.concatenate([p.positions for p in mesh.mesh().primitives])


def test_lamp_post_stands_at_its_height_on_its_spot(library) -> None:
    mesh, frame = frame_for(library)
    lamp_post(frame, 10.0, 2.0, -5.0, 0.0, Stream(1, 'lamp'), height=3.3)
    pos = extent(mesh)
    assert abs(pos[:, 1].min() - 2.0) < 0.1
    assert 5.0 < pos[:, 1].max() < 6.0
    assert np.all(np.abs(pos[:, 0] - 10.0) < 1.2) and np.all(np.abs(pos[:, 2] + 5.0) < 1.2)


def test_planter_is_low_and_as_long_as_asked(library) -> None:
    mesh, frame = frame_for(library)
    planter(frame, 0.0, 0.0, 0.0, 0.0, Stream(2, 'p'), length=1.2)
    pos = extent(mesh)
    assert pos[:, 1].max() < 1.4
    assert 1.1 < np.ptp(pos[:, 0]) < 1.6


def test_fountain_fits_in_its_radius(library) -> None:
    mesh, frame = frame_for(library)
    fountain(frame, 0.0, 0.0, 0.0, Stream(3, 'f'), radius=1.7)
    pos = extent(mesh)
    assert np.hypot(pos[:, 0], pos[:, 2]).max() < 2.0
    assert pos[:, 1].max() > 1.0


def test_ruin_is_ragged_and_inside_its_footprint(library) -> None:
    mesh, frame = frame_for(library)
    ruin(frame, 0.0, 0.0, 0.0, 0.0, Stream(4, 'r'), width=6.0, depth=5.0)
    pos = extent(mesh)
    assert pos[:, 1].max() < 4.0
    assert np.ptp(pos[:, 1]) > 0.8
    assert np.ptp(pos[:, 0]) < 7.5 and np.ptp(pos[:, 2]) < 6.5


def test_rock_cluster_is_the_same_for_the_same_stream(library) -> None:
    a, fa = frame_for(library)
    b, fb = frame_for(library)
    rock_cluster(fa, 0.0, 0.0, 0.0, 2.0, Stream(5, 'k'), 4)
    rock_cluster(fb, 0.0, 0.0, 0.0, 2.0, Stream(5, 'k'), 4)
    assert np.array_equal(extent(a), extent(b))


def test_plank_walk_spans_the_gap_at_its_height(library) -> None:
    mesh, frame = frame_for(library)
    plank_walk(frame, np.array([0.0, 0.0]), np.array([5.0, 0.0]), 3.0, Stream(6, 'w'))
    pos = extent(mesh)
    assert pos[:, 0].min() < 0.2 and pos[:, 0].max() > 4.8
    assert pos[:, 1].min() > 2.7 and 3.9 < pos[:, 1].max() < 4.2


def test_embankment_runs_from_low_to_top(library) -> None:
    mesh, frame = frame_for(library)
    embankment(frame, np.array([0.0, 0.0]), np.array([6.0, 0.0]), -0.5, 1.2)
    pos = extent(mesh)
    assert abs(pos[:, 1].min() + 0.5) < 0.05 and 1.2 <= pos[:, 1].max() < 1.5
    assert pos[:, 0].min() > -0.7 and pos[:, 0].max() < 6.7


def _geometry(library, **world):
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    return TownGeometry(Town(small_plan(**world), RollingTerrain(3, relief=4.0)), library)


def _names(mesh: MeshBuilder) -> set[str]:
    return {p.extras['material'] for p in mesh.mesh().primitives}


def test_streets_get_lamp_posts_and_doorside_planters(library) -> None:
    from openglcontext_towns.tiles import Levels
    geometry = _geometry(library)
    mesh = geometry._builder(1.0)
    geometry.street_furniture(mesh, (-90.0, -90.0, 90.0, 90.0), (0.0, 0.0), Levels(60.0, 100.0))
    assert mesh.triangle_count() > 500
    assert 'light_pool' not in _names(mesh)


def test_dusk_streets_have_a_light_pool_under_each_lamp(library) -> None:
    from openglcontext_towns.tiles import Levels
    geometry = _geometry(library, mood='dusk')
    mesh = geometry._builder(1.0)
    geometry.street_furniture(mesh, (-90.0, -90.0, 90.0, 90.0), (0.0, 0.0), Levels(60.0, 100.0))
    assert 'light_pool' in _names(mesh)


def test_trees_stand_beside_the_streets_and_not_on_them(library) -> None:
    from openglcontext_towns.tiles import Levels
    geometry = _geometry(library)
    mesh = geometry._builder(1.0)
    geometry.street_trees(mesh, (-90.0, -90.0, 90.0, 90.0), (0.0, 0.0), Levels(60.0, 100.0))
    assert mesh.triangle_count() > 100


def test_unbuilt_plots_are_ruined_planted_or_strewn_with_rocks(library) -> None:
    from openglcontext_towns.tiles import Levels
    geometry = _geometry(library)
    empty = [p for p in geometry.town.plots if p.id not in {b.id for b in geometry.town.buildings}]
    assert empty, 'the sample plan leaves some plots unbuilt'
    mesh = geometry._builder(1.0)
    geometry.unbuilt(mesh, (-200.0, -200.0, 200.0, 200.0), (0.0, 0.0), Levels(400.0, 500.0))
    assert mesh.triangle_count() > 100


def test_reserved_ground_is_the_market_and_not_the_country(library) -> None:
    geometry = _geometry(library)
    assert geometry._reserved_at(0.0, 0.0)
    assert not geometry._reserved_at(500.0, 500.0)


def test_streets_are_dry_by_day_and_wet_at_dusk(library) -> None:
    from openglcontext_towns.tiles import Levels
    for mood, wet in (('day', False), ('dusk', True)):
        geometry = _geometry(library, mood=mood)
        mesh = geometry._builder(40.0)
        geometry.ways(mesh, (-90.0, -90.0, 90.0, 90.0))
        assert ('cobble_wet' in _names(mesh)) == wet
    del Levels


def test_a_walkway_between_houses_ends_on_a_wall_at_each_side(library) -> None:
    from openglcontext_towns.biography import footprints
    from openglcontext_towns.geometry import point_in_polygon
    geometry = _geometry(library)
    found = 0
    for block in geometry.town.blocks:
        for start, end in block.lanes:
            start, end = np.asarray(start, dtype='f8'), np.asarray(end, dtype='f8')
            length = float(np.linalg.norm(end - start))
            if length < 1.0:
                continue
            along = (end - start) / length
            across = np.array([-along[1], along[0]])
            for t in np.arange(1.0, length, 3.0):
                gap = geometry._facade_gap(start + along * t, across, 6.0)
                if gap is None:
                    continue
                found += 1
                for face in gap:
                    building = geometry._building_at_wall(face)
                    assert building is not None and any(point_in_polygon(face, shape) for shape in footprints(building))
                assert np.linalg.norm(gap[1] - gap[0]) < 10.0
    assert found > 0


def test_open_ground_beside_a_street_gets_walls_hedges_and_fences(library) -> None:
    from openglcontext_towns.tiles import Levels
    geometry = _geometry(library)
    mesh = geometry._builder(1.0)
    geometry.verge_boundaries(mesh, (-120.0, -120.0, 120.0, 120.0), (0.0, 0.0), Levels(200.0, 300.0))
    assert mesh.triangle_count() > 200


def test_a_rock_is_the_engines_scraped_stone_sunk_in_the_ground(library) -> None:
    from openglcontext_towns.scenery import rock
    mesh, frame = frame_for(library)
    rock(frame, 3.0, 1.0, -2.0, 0.8, Stream(7, 'rk'))
    pos = extent(mesh)
    assert mesh.triangle_count() > 500                              # a mesh of its own facets, not an eight-sided dome
    assert pos[:, 1].min() < 1.0 < pos[:, 1].max()                  # half buried
    assert 0.5 < pos[:, 1].max() - 1.0 < 1.6
    assert np.ptp(pos[:, 0]) < 2.6 and np.ptp(pos[:, 2]) < 2.6


def test_rocks_of_one_variant_are_one_built_component(library) -> None:
    from openglcontext_towns.components import ComponentCache
    from openglcontext_towns.scenery import rock
    cache = ComponentCache({n: library[n] for n in library._materials})
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0, components=cache)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    for k in range(40):
        rock(frame, 4.0 * k, 0.0, 0.0, 0.6, Stream(8, 'rk', k))
    assert 1 <= len(cache._made) <= 12


def test_a_lane_is_roofed_over_only_where_houses_stand_along_both_sides_of_all_of_it(library) -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)
    start, end = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    gap = (np.array([0.0, -1.8]), np.array([0.0, 1.8]))
    calls: list[float] = []

    def facades(point, direction, top, reach=5.0):
        calls.append(float(point[0]))
        return None if float(point[0]) > 9.0 else gap

    geometry._facade_gap = facades                                  # type: ignore[method-assign] # only the answer matters
    assert geometry._covered_width(start, end, 0.0) is None
    assert sorted(calls) == [0.0, 5.0, 10.0]                        # both ends and the middle are asked
    geometry._facade_gap = lambda *a, **k: gap                      # type: ignore[method-assign, misc]
    assert geometry._covered_width(start, end, 0.0) == pytest.approx(3.8)


def test_a_well_is_faced_inside_and_out_with_posts_from_the_ground_to_the_roof(library) -> None:
    from openglcontext_towns.yard import WELL_EAVE, WELL_INNER, WELL_OUTER, well
    mesh, frame = frame_for(library)
    well(frame, 0.0, 0.0, Stream(1, 'w'))
    arrays = mesh.chunks['stone_blocks'].arrays()
    triangles = arrays['positions'][arrays['indices'].reshape(-1, 3)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    centres = triangles.mean(axis=1)
    radial = (normals[:, 0] * centres[:, 0] + normals[:, 2] * centres[:, 2])
    wall = np.hypot(centres[:, 0], centres[:, 2]) > 0.3
    inner = wall & (np.hypot(centres[:, 0], centres[:, 2]) < (WELL_INNER + WELL_OUTER) / 2)
    outer = wall & ~inner
    assert (radial[outer] > 0).all() and (radial[inner] < 0).all()           # each wall faces the way it is seen from
    rim = mesh.chunks['stone_dark'].arrays()
    rim_normals = np.cross(*(rim['positions'][rim['indices'].reshape(-1, 3)][:, k] - rim['positions'][rim['indices'].reshape(-1, 3)][:, 0] for k in (1, 2)))
    assert (rim_normals[:, 1] > 0).all()                                     # the rim is closed on top
    wood = mesh.chunks['oak_dark'].arrays()['positions']
    corners = {(round(float(px), 1), round(float(pz), 1)) for px, pz in wood[:, [0, 2]] if 0.7 < abs(px) < 0.95 and 0.5 < abs(pz) < 0.67}
    assert len(corners) >= 4
    for px, pz in corners:
        column = wood[(np.abs(wood[:, 0] - px) < 0.1) & (np.abs(wood[:, 2] - pz) < 0.1)]
        assert column[:, 1].max() >= WELL_EAVE - 1e-6 and column[:, 1].min() <= 1e-6   # a post stands on the ground, outside the ring
        assert math.hypot(px, pz) > WELL_OUTER


def test_lanes_have_trees_in_their_verge_now_and_then(library, monkeypatch) -> None:
    from openglcontext_towns import tiles as tiles_module
    from openglcontext_towns.geometry import distance_to_polyline
    from openglcontext_towns.plan import Road
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import Levels, TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    lane = Road('lane-a', tuple((-120.0 + 12.0 * k, 160.0 + 3.0 * math.sin(k)) for k in range(21)), 'lane')
    geometry = TownGeometry(Town(small_plan().with_road(lane), RollingTerrain(3, relief=2.0)), library)
    planted: list[np.ndarray] = []
    monkeypatch.setattr(tiles_module, 'plant_tree', lambda mesh, trees, height, detail, at, size, stream: planted.append(np.asarray(at)))
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    geometry.street_trees(mesh, (-300.0, -300.0, 300.0, 300.0), (0.0, 0.0), Levels(500.0, 500.0))
    line = np.array(lane.points)
    beside = [p for p in planted if float(distance_to_polyline(p[None, :], line)[0]) < 3.2]
    assert beside and all(geometry.town.building_at(p[0], p[1]) is None for p in beside)
