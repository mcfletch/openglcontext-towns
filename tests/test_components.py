"""Parts built once and placed many times."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.components import ComponentCache, generator_hash
from openglcontext_towns.frame import Frame
from openglcontext_towns.landmarks import market_stall
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.props import barrel
from openglcontext_towns.rng import Stream


def cache_for(library, directory=None) -> ComponentCache:
    return ComponentCache({n: library[n] for n in library._materials}, directory)


def builder_for(library, cache=None) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0, components=cache)
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)


def sorted_points(mesh: MeshBuilder) -> np.ndarray:
    pts = np.concatenate([p.positions for p in mesh.mesh().primitives])
    return pts[np.lexsort(pts.T)]


def test_a_component_is_built_once_however_often_it_is_asked_for(library) -> None:
    cache = cache_for(library)
    built = []

    def build(frame: Frame) -> None:
        built.append(1)
        frame.box('oak_mid', np.zeros(3), np.eye(3), (1.0, 1.0, 1.0))

    for _ in range(5):
        cache.get(('barrel',), build)
    assert len(built) == 1
    assert cache.stats['built'] == 1 and cache.stats['reused'] == 4


def test_placing_a_component_matches_building_in_place(library) -> None:
    cache = cache_for(library)
    component = cache.get(('barrel',), lambda frame: barrel(frame, (0.0, 0.0, 0.0), 0.3, 0.8))
    placed, frame = builder_for(library)
    frame.place(component, (4.0, 1.0, -2.0), yaw=0.0)
    direct, direct_frame = builder_for(library)
    barrel(direct_frame, (4.0, 1.0, -2.0), 0.3, 0.8)
    assert np.allclose(sorted_points(placed), sorted_points(direct), atol=1e-4)


def test_yaw_and_scale_turn_and_enlarge_the_part(library) -> None:
    cache = cache_for(library)

    def plank(frame: Frame) -> None:
        frame.box('oak_mid', np.array([0.0, 0.0, 0.0]), np.eye(3), (2.0, 0.1, 0.4))
    component = cache.get(('plank',), plank)
    mesh, frame = builder_for(library)
    frame.place(component, (0.0, 0.0, 0.0), yaw=math.pi / 2, scale=2.0)
    pts = np.concatenate([p.positions for p in mesh.mesh().primitives])
    assert np.ptp(pts[:, 2]) > 3.9 and np.ptp(pts[:, 0]) < 1.0


def test_components_are_kept_on_disk_and_read_back(library, tmp_path) -> None:
    first = cache_for(library, tmp_path)
    first.get(('stall', 3.0), lambda frame: market_stall(frame, 0.0, 0.0, 0.0, 0.0, Stream(1, 's'), width=3.0))
    assert first.stats['built'] >= 1
    assert list((tmp_path / generator_hash()).glob('*.npz'))
    second = cache_for(library, tmp_path)
    again = second.get(('stall', 3.0), lambda frame: (_ for _ in ()).throw(AssertionError('rebuilt')))
    assert second.stats['loaded'] == 1 and second.stats['built'] == 0
    original = first._made[('stall', 3.0)]
    assert set(again.arrays) == set(original.arrays)
    for name, part in original.arrays.items():
        assert np.allclose(part['positions'], again.arrays[name]['positions'])
        assert np.array_equal(part['indices'], again.arrays[name]['indices'])
    assert len(again.cloths) == len(original.cloths) == 2
    assert again.cloths[0].pinned == original.cloths[0].pinned


def test_a_placed_stall_carries_its_cloth_with_it(library) -> None:
    cache = cache_for(library)
    component = cache.get(('stall',), lambda frame: market_stall(frame, 0.0, 0.0, 0.0, 0.0, Stream(1, 's'), width=3.0))
    mesh, frame = builder_for(library)
    frame.place(component, (10.0, 2.0, 5.0), yaw=math.pi)
    assert len(mesh.cloths) == 2
    sheet = mesh.cloths[0]
    assert abs(float(sheet.positions[:, 0].mean()) - 10.0) < 2.0
    assert float(sheet.positions[:, 1].min()) > 2.0
    assert component.cloths[0].positions[:, 0].mean() != sheet.positions[:, 0].mean()


def test_requests_from_several_threads_build_a_component_once(library) -> None:
    from concurrent.futures import ThreadPoolExecutor
    cache = cache_for(library)
    built = []

    def build(frame: Frame) -> None:
        built.append(1)
        barrel(frame, (0.0, 0.0, 0.0))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: cache.get(('b',), build), range(32)))
    assert len(built) == 1


def test_a_part_inside_a_build_is_shared_with_every_build_that_uses_it(library) -> None:
    cache = cache_for(library)
    for k in range(3):
        cache.get(('crate', k), lambda frame: barrel(frame, (0.0, 0.0, 0.0), 0.3, 0.8))
    assert cache.stats['built'] == 4 and cache.stats['reused'] == 2


def test_a_building_is_built_once_for_one_description_and_placed_where_it_stands(library, tmp_path) -> None:
    from dataclasses import replace

    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    geometry = TownGeometry(Town(small_plan()), library, component_directory=tmp_path)
    spec = geometry.town.buildings[0]
    twin = replace(spec, id='twin', origin=(spec.origin[0] + 40.0, spec.origin[1]))
    first, second = geometry._builder(1.0), geometry._builder(1.0)
    geometry.building(first, spec, 2)
    built = geometry.components.stats['built']
    geometry.building(second, twin, 2)
    assert geometry.components.stats['built'] == built
    a = np.concatenate([p.positions for p in first.mesh().primitives])
    b = np.concatenate([p.positions for p in second.mesh().primitives])
    assert np.allclose(a.min(axis=0) + np.array([40.0, 0.0, 0.0]), b.min(axis=0), atol=1e-3)
    assert list((tmp_path / generator_hash()).glob('*.npz'))


def test_processes_writing_one_part_to_disk_at_once_do_not_trip_over_each_other(library, tmp_path) -> None:
    """Two builds of one town on one machine write the same file; each write is staged in a file of its own."""
    from concurrent.futures import ThreadPoolExecutor
    cache = cache_for(library, tmp_path)
    component = cache.get(('barrel',), lambda frame: frame.box('oak_mid', np.zeros(3), np.eye(3), (1.0, 1.0, 1.0)))
    with ThreadPoolExecutor(8) as pool:
        for future in [pool.submit(cache._write, ('barrel',), component) for _ in range(120)]:
            future.result()
    fresh = cache_for(library, tmp_path)
    assert fresh._read(('barrel',)) is not None
    assert not list(tmp_path.rglob('*.part')) and not list(tmp_path.rglob('*.tmp'))


def test_a_house_beyond_the_near_level_is_painted_massing_not_timber_framing(library, tmp_path) -> None:
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town

    from .test_town import small_plan
    geometry = TownGeometry(Town(small_plan()), library, component_directory=tmp_path)
    spec = next(b for b in geometry.town.buildings if b.house.facade != 'stone')
    near, walking, far = (geometry._builder(1.0) for _ in range(3))
    geometry.building(near, spec, 0)
    geometry.building(walking, spec, 1)
    geometry.building(far, spec, 2)
    names = lambda mesh: {p.extras['material'] for p in mesh.mesh().primitives}  # noqa: E731 - a local shorthand
    assert any(n.startswith(('front_', 'facade_')) for n in names(walking))        # the front is one picture, of the full build's or painted
    assert mesh_triangles(walking) < mesh_triangles(near) / 4


def mesh_triangles(builder) -> int:
    return sum(len(p.indices) // 3 if p.indices is not None else len(p.positions) // 3 for p in builder.mesh().primitives)
