"""The town gate and its wall: a vaulted passage, a wall that meets the gatehouse, and no tower in the gateway."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.fortifications import CLOCK_GATE_HALF, GATEHOUSE_HALF, clock_gate, gatehouse
from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan


def triangles(mesh: MeshBuilder) -> np.ndarray:
    return np.concatenate([p.positions[p.indices.reshape(-1, 3)] for p in mesh.mesh().primitives if len(p.indices)]).astype('f8')


def built(library, builder) -> np.ndarray:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    builder(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1), 0.0, 0.0, 0.0, np.array([0.0, -1.0]), Stream(1, 'gate'))
    return triangles(mesh)


@pytest.mark.parametrize('builder, spring, width', [(clock_gate, 3.8, 4.6), (gatehouse, 3.6, 5.2)])
def test_the_passage_is_vaulted_to_the_arch_so_nothing_open_shows_above_a_flat_ceiling(library, builder, spring: float, width: float) -> None:
    tris = built(library, builder)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    centre = tris.mean(axis=1)
    inside = (np.abs(centre[:, 0]) < width / 2) & (np.abs(centre[:, 2]) < 3.0)
    vault = inside & (centre[:, 1] > spring + 0.3) & (normals[:, 1] < -0.2 * np.linalg.norm(normals, axis=1))
    assert vault.any(), 'nothing roofs the passage above the springing of the arch'
    assert tris[vault][:, :, 1].max() > spring + 0.8                                          # up to the crown of the arch


def test_a_turret_roof_has_an_underside_that_closes_it_to_the_shaft(library) -> None:
    from openglcontext_towns.house import HouseSpec, build_house
    spec = HouseSpec(width=6.0, depth=7.0, storeys=(2.7, 2.4, 2.3), jetty=(0.0, 0.0, 0.0), turret=1, chimney='none', dormers=0, foundation=0.0)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    build_house(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), spec, Stream(1, 'turret'))
    tris = triangles(mesh)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(normals, axis=1)
    top = 2.7 + 2.4 + 2.3 + 1.7                                                       # where the shaft ends and the roof starts (house._turret)
    ring = (np.abs(tris[:, :, 1] - top).max(axis=1) < 0.02) & (normals[:, 1] < -0.9 * np.linalg.norm(normals, axis=1))
    assert float(area[ring].sum()) > 2.5                                              # the annulus between the shaft and the eave of the cone


def test_the_wall_runs_up_to_each_gatehouse(library, monkeypatch) -> None:
    """The wall stops a little inside the side of the gatehouse, not a road's width short of it."""
    import openglcontext_towns.tiles as tiles
    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    monkeypatch.setattr(tiles, 'wall_run', lambda frame, a, b, ha, hb: pieces.append((np.asarray(a), np.asarray(b))))
    town = Town(small_plan(), RollingTerrain(3, relief=2.0))
    geometry = TownGeometry(town, library)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=2.0)
    geometry.wall(mesh, (-400.0, -400.0, 400.0, 400.0), 1)
    assert len(town.streets.gates)
    for index, gate in enumerate(np.array(town.streets.gates)):
        reach = CLOCK_GATE_HALF if index == 0 else GATEHOUSE_HALF
        ends = [float(np.linalg.norm(p - gate)) for pa, pb in pieces for p in (pa, pb)]
        near = [e for e in ends if e < reach + 4.0]
        assert near, 'no wall near the gate'
        assert min(near) == pytest.approx(reach - 0.3, abs=0.05), (index, sorted(near))                      # up to the gatehouse and a little into it
        assert min(np.linalg.norm(p - gate) for pa, pb in pieces for p in ((pa + pb) / 2,)) > reach - 0.35     # and no wall inside the gateway


def test_no_wall_tower_stands_in_a_gateway(library) -> None:
    town = Town(small_plan(), RollingTerrain(3, relief=2.0))
    geometry = TownGeometry(town, library)
    ring = town.streets.boundary
    for index, gate in enumerate(town.streets.gates):
        reach = CLOCK_GATE_HALF if index == 0 else GATEHOUSE_HALF
        for vertex in ring:
            if geometry.tower_wanted(vertex, 0):
                assert np.linalg.norm(vertex - np.array(gate)) > reach + 5.0


def test_an_arch_has_a_spandrel_on_each_side_and_both_face_out(library) -> None:
    """The stone between the curve of an arch and the corners of its rectangle: the right-hand quads were wound the wrong way and were not drawn."""
    from openglcontext_towns.gothic import arch_opening, arch_rect
    from openglcontext_towns.parts import WallFrame
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    wall = WallFrame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))                                        # facing +z
    arch = arch_rect(1.0, 5.0, 0.0, 3.0, 1.1)
    arch_opening(frame, wall, arch.s0, arch.s1, 0.0, 3.0, stone='stone_blocks', sharp=1.1, reveal=0.5)
    tris = triangles(mesh)
    flat = tris[np.abs(tris[:, :, 2]).max(axis=1) < 1e-6]                                       # in the plane of the wall's face
    normals = np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])
    outward = flat[normals[:, 2] > 1e-9]
    area = 0.5 * np.linalg.norm(np.cross(outward[:, 1] - outward[:, 0], outward[:, 2] - outward[:, 0]), axis=1)
    centre = outward.mean(axis=1)[:, 0]
    assert area[centre < 3.0].sum() > 0.2 and area[centre >= 3.0].sum() > 0.2                  # stone to the left of the crown and to the right
    assert abs(area[centre < 3.0].sum() - area[centre >= 3.0].sum()) < 0.05                    # the same on both sides
    assert not (normals[:, 2] < -1e-9).any()                                                   # and nothing in that plane faces in


@pytest.mark.parametrize('builder, width', [(clock_gate, 4.6), (gatehouse, 5.2)])
def test_the_side_walls_of_the_passage_face_into_it(library, builder, width: float) -> None:
    """Standing in the passage you see its walls: a wall that faces away is not drawn from where you stand, and the gateway is a hole to the outside."""
    tris = built(library, builder)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    on_left = (np.abs(tris[:, :, 0] + width / 2).max(axis=1) < 1e-3) & (np.abs(normals[:, 0]) > 1e-6)
    on_right = (np.abs(tris[:, :, 0] - width / 2).max(axis=1) < 1e-3) & (np.abs(normals[:, 0]) > 1e-6)
    assert on_left.any() and on_right.any()
    assert (normals[on_left][:, 0] > 0).all() and (normals[on_right][:, 0] < 0).all()
