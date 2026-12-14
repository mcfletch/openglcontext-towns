"""Boxes made together come out the same as boxes made one at a time."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.compose import build_building
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream


def canonical(mesh: MeshBuilder) -> dict[str, np.ndarray]:
    """For each material the vertices of its triangles, one row each (position, normal, uv, tangent, colour), in a fixed order."""
    out = {}
    for name, chunk in mesh.chunks.items():
        a = chunk.arrays()
        rows = np.concatenate([a['positions'], a['normals'], a['uvs'], a['tangents'], a['colors']], axis=1)[a['indices']]
        triangles = np.round(rows.reshape(-1, 3, rows.shape[1]), 4)
        keys = [tuple(sorted(map(tuple, t))) for t in triangles]
        order = sorted(range(len(keys)), key=keys.__getitem__)
        out[name] = triangles[order]
    return out


def same(a: MeshBuilder, b: MeshBuilder) -> None:
    one, other = canonical(a), canonical(b)
    assert one.keys() == other.keys()
    for name in one:
        assert one[name].shape == other[name].shape, name
        assert np.allclose(one[name], other[name], atol=2e-4), name


def tint(points: np.ndarray, material) -> np.ndarray:
    return np.clip(0.5 + 0.1 * np.sin(points), 0, 1)


def bend(points: np.ndarray) -> np.ndarray:
    return points + 0.05 * np.sin(points[:, [2, 0, 1]])


def make(library, batch: bool) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    mesh.batched = batch
    rng = np.random.default_rng(7)
    for k in range(60):
        angle = rng.uniform(0, 6.28)
        axes = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1.0, 0], [-np.sin(angle), 0, np.cos(angle)]]) * rng.uniform(0.5, 2.0, (3, 1))
        mesh.warp = bend if k % 3 else None
        mesh.color = tint if k % 4 else None
        mesh.uv_offset = (0.0, 0.0) if k < 30 else (3.0, 1.5)
        mesh.box(('oak_dark', 'stone_warm')[k % 2], rng.uniform(-5, 5, 3), axes, rng.uniform(0.1, 3.0, 3), long_axis=(None, 0, 2)[k % 3],
                 faces=('xXyYzZ', 'yYzZ', 'xz')[k % 3], color=(0.2, 0.3, 0.4) if k % 7 == 0 else None)
        if k % 5 == 0:
            mesh.quad('oak_dark', (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
        # quads of several sizes, so several divisions into cells, with the optional arguments in turn
        w, h = rng.uniform(0.4, 4.0), rng.uniform(0.4, 3.0)
        base = rng.uniform(-5, 5, 3)
        corners = [base, base + (w, 0, 0), base + (w * 1.1, h, 0.2), base + (0, h, 0)]
        extras = [{}, {'u_axis': (1.0, 0.0, 0.0), 'v_up': (0.0, 1.0, 0.0)}, {'offset': (0.3, 0.7)}, {'flip_uv': True},
                  {'color': (0.9, 0.8, 0.1)}, {'u_axis': (0.0, 0.0, 1.0)}][k % 6]
        mesh.quad(('oak_dark', 'stone_warm')[k % 2], *corners, **extras)
        if k % 8 == 0:
            mesh.quad('oak_dark', *corners, fade=(0.0, 1.0))                      # made at once, among the waiting ones
            mesh.quad('stone_warm', *corners, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    return mesh


def test_boxes_made_together_equal_boxes_made_one_at_a_time(library) -> None:
    same(make(library, True), make(library, False))


def test_a_box_is_made_from_what_it_was_given_not_from_what_the_caller_does_next(library) -> None:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    origin, size, axes = np.zeros(3), np.ones(3), np.eye(3)
    mesh.box('oak_dark', origin, axes, size)
    origin += 10.0
    size *= 5.0
    axes *= 2.0
    positions = mesh.chunks['oak_dark'].arrays()['positions']
    assert positions.min() == pytest.approx(0.0) and positions.max() == pytest.approx(1.0)


@pytest.mark.parametrize('detail', [0, 2])
@pytest.mark.parametrize('spec', [HouseSpec(), HouseSpec(roof_kind='half_hip', dormers=2, chimney='side', front_gable=0.5, turret=1),
                                  HouseSpec(state='burnt'), HouseSpec(wing=0.4, wing_depth=4.0, wing_storeys=1, annex_depth=2.0, trade='smithy')])
def test_a_building_comes_out_the_same_either_way(library, spec: HouseSpec, detail: int) -> None:
    def build(batch: bool) -> MeshBuilder:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
        mesh.batched = batch
        stream = Stream(1, 'batched')
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.3, Weathering(stream.child('age'), age=0.5, height=8.0, size=(5, 8)), detail=detail)
        with frame.active():
            build_building(frame, spec, stream, massing=detail >= 2)
        return mesh
    same(build(True), build(False))


def test_a_box_waiting_is_made_before_the_weathering_changes_under_it(library) -> None:
    """The ridge's sag moves points above the eaves: a box asked for before ``set_roof`` is displaced without it."""
    def build(batch: bool) -> MeshBuilder:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
        mesh.batched = batch
        weathering = Weathering(Stream(1, 'sag'), age=0.5, height=8.0, size=(5, 8))
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, weathering)
        with frame.active():
            mesh.box('oak_dark', (1.0, 5.0, 0.0), np.eye(3), (1.0, 1.0, 1.0))
            weathering.set_roof(0.4, 3.0, 6.0, (0.0, 5.0), 0)
            mesh.box('oak_dark', (3.0, 5.0, 0.0), np.eye(3), (1.0, 1.0, 1.0))
        return mesh
    same(build(True), build(False))
