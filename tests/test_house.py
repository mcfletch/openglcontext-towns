from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.house import HouseSpec, build_house
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def make(library, spec: HouseSpec, seed: int = 1) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
    stream = Stream(seed, 'house')
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, Weathering(stream.child('age'), age=0.5, height=8.0, size=(5, 8)))
    with frame.active():
        build_house(frame, spec, stream)
    return mesh


def digest(mesh: MeshBuilder) -> str:
    h = hashlib.sha256()
    for name in sorted(mesh.chunks):
        arrays = mesh.chunks[name].arrays()
        for key in sorted(arrays):
            h.update(arrays[key].tobytes())
    return h.hexdigest()


def test_house_is_deterministic(library) -> None:
    spec = HouseSpec(shop=True, dormers=1, flowers=True, oriel=0.5)
    assert digest(make(library, spec)) == digest(make(library, spec))


def test_house_changes_with_seed(library) -> None:
    spec = HouseSpec()
    assert digest(make(library, spec, 1)) != digest(make(library, spec, 2))


def test_house_uses_expected_materials(library) -> None:
    mesh = make(library, HouseSpec(plaster='plaster_ochre', roof='roof_slate', shutters='shutter_blue'))
    assert {'plaster_ochre', 'roof_slate', 'oak_dark', 'glass', 'door_oak', 'shutter_blue'} <= set(mesh.chunks)


def test_hip_roof_and_stone_house_build(library) -> None:
    mesh = make(library, HouseSpec(hip=True, stone_storeys=1, ground='stone', awning='awning_red', shop=True))
    assert mesh.triangle_count() > 500


def test_house_fits_within_its_dimensions(library) -> None:
    spec = HouseSpec(width=5.0, depth=8.0, jetty=(0.0, 0.5, 0.4))
    mesh = make(library, spec)
    lo = np.min([c.arrays()['positions'].min(axis=0) for c in mesh.chunks.values()], axis=0)
    hi = np.max([c.arrays()['positions'].max(axis=0) for c in mesh.chunks.values()], axis=0)
    assert lo[0] > -2.5 and hi[0] < 7.5
    assert lo[2] > -9.5 and hi[2] < 3.0
    assert lo[1] > -0.7  # doorsteps sink below the doorway


def test_mesh_is_a_valid_extrusions_mesh(library) -> None:
    mesh = make(library, HouseSpec()).mesh()
    mesh.validate()
    assert len(mesh.primitives) == len(mesh.materials)
    assert {p.extras['material'] for p in mesh.primitives} == {m['name'] for m in mesh.materials}


def test_engine_writer_round_trips_the_scene(library, tmp_path) -> None:

    from openglcontext_towns.engine import write_scene
    mesh = make(library, HouseSpec())
    data = write_scene(mesh.mesh(), library, tmp_path / 'house.glb')
    magic, version, total = struct.unpack_from('<III', data)
    assert (magic, version, total) == (0x46546C67, 2, len(data))
    length, _kind = struct.unpack_from('<II', data, 12)
    document = json.loads(data[20:20 + length])
    assert document['asset']['version'] == '2.0'
    assert 0 < len(document['meshes']) <= len(mesh.chunks)  # materials that differ only in tint are one mesh
    assert (tmp_path / 'house.glb').read_bytes() == data


def test_massing_walls_face_outward_and_the_house_is_far_cheaper(library) -> None:
    from openglcontext_towns.house import build_massing
    spec = HouseSpec(width=5.0, depth=8.0, jetty=(0.0, 0.5, 0.4))
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=30.0)
    stream = Stream(1, 'm')
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=2)
    build_massing(frame, spec, stream)
    arrays = [mesh.chunks[next(n for n in mesh.chunks if n.startswith(prefix + spec.plaster[8:]))].arrays() for prefix in ('facade_', 'wall_')]
    positions = np.concatenate([a['positions'] for a in arrays])
    indices = np.concatenate([a['indices'].reshape(-1, 3) + (0 if k == 0 else len(arrays[0]['positions'])) for k, a in enumerate(arrays)])
    centre = np.array([2.5, 3.5, -4.0])
    for tri in indices:
        a, b, c = positions[tri]
        assert np.dot(np.cross(b - a, c - a), (a + b + c) / 3 - centre) > 0
    full = make(library, spec)
    assert mesh.triangle_count() * 30 < full.triangle_count()


def test_lower_detail_is_cheaper_and_still_a_house(library) -> None:
    spec = HouseSpec(shop=True, dormers=1, flowers=True, oriel=0.5, barrels=2, lanterns=2)
    counts = []
    for detail in (0, 1):
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8 if detail == 0 else 3.0)
        stream = Stream(1, 'house')
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, Weathering(stream.child('age'), age=0.5, height=8.0, size=(5, 8)), detail=detail)
        with frame.active():
            build_house(frame, spec, stream)
        counts.append(mesh.triangle_count())
    assert counts[1] < counts[0] * 0.7


def test_outside_stair_climbs_to_a_door_on_the_first_floor(library) -> None:
    from dataclasses import replace
    spec = replace(HouseSpec(width=9.0, depth=7.0, storeys=[2.7, 2.5]), ext_stair=True, door_x=0.1)
    mesh = make(library, spec)
    plain = make(library, replace(spec, ext_stair=False))
    def front(m: MeshBuilder) -> float:
        return float(np.concatenate([p.positions for p in m.mesh().primitives])[:, 2].max())

    # the landing and its parapet stand a metre out from the front wall, which the plain house's wall does not
    assert front(mesh) > front(plain) + 0.8


def test_massing_is_painted_with_windows_and_has_a_door(library) -> None:
    from openglcontext_towns.house import build_massing
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=30.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=2)
    build_massing(frame, HouseSpec(width=8.0, depth=6.0, storeys=[2.7, 2.5]), Stream(1, 'm'))
    names = {p.extras['material'] for p in mesh.mesh().primitives}
    assert {'door_oak'} <= names and any(n.startswith('facade_') for n in names) and any(n.startswith('wall_') for n in names)


def _stack(library, **changes):
    """The vertices of the ridge chimney of a plain two-storey house, and the height of its wall plate."""
    spec = HouseSpec(width=7.0, depth=9.0, storeys=(2.8, 2.5), jetty=(0.0, 0.0), chimney='ridge', door_x=0.7, ext_stair=False,
                     wing=0.0, ivy=0.0, pots=0.0, dormers=0, pitch=42.0, **changes)
    mesh = make(library, spec)
    points = np.concatenate([p.positions for p in mesh.mesh().primitives if p.extras['material'] == 'brick_chimney'])
    return points, sum(spec.storeys), spec


def test_a_ridge_chimney_starts_below_the_roof_whichever_way_the_ridge_runs(library) -> None:
    for axis in ('x', 'z'):
        points, plate, _spec = _stack(library, ridge_axis=axis)
        assert points[:, 1].min() <= plate + 1e-6


def test_a_chimney_on_a_ridge_along_the_depth_stands_over_the_ridge(library) -> None:
    points, _plate, spec = _stack(library, ridge_axis='z')
    assert abs(float(points[:, 0].mean()) - spec.width / 2.0) < 0.05


def test_a_barrel_never_stands_at_the_door(library, monkeypatch) -> None:
    placed: list[tuple[float, float, float]] = []
    monkeypatch.setattr('openglcontext_towns.props.barrel', lambda frame, at, radius: placed.append(at))
    make(library, HouseSpec(width=3.0, barrels=4))
    assert placed == []
    make(library, HouseSpec(width=10.0, barrels=4))
    assert placed
