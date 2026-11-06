"""The inside of a building, made when it is wanted: floors, ceilings, inner walls, partitions, a stair and furniture.

:func:`build_interior` takes a :class:`~opengl_towns.biography.BuildingSpec` and returns a mesh in the
building's own frame. It builds the exterior once, at low detail, to learn where its doors and windows are
(the outside and the inside have to agree), then lines each wall on the inside and divides each floor into
rooms. The same spec and seed give the same rooms.
"""
from __future__ import annotations

import numpy as np
from opengl_extrusions import Mesh

from opengl_towns.biography import BuildingSpec
from opengl_towns.frame import Frame
from opengl_towns.house import build_house
from opengl_towns.materials import MaterialLibrary
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.parts import EYE, Opening, WallFrame, beam, wall_panel
from opengl_towns.props import barrel, crate
from opengl_towns.rng import Stream

__all__ = ['build_interior', 'WALL']

WALL = 0.2
UP = np.array([0.0, 1.0, 0.0])


def _inner(openings: list[Opening], mapping) -> list[Opening]:
    return [Opening(*mapping(o), o.kind) if False else Opening(mapping(o)[0], o.t0, mapping(o)[1], o.t1, o.kind) for o in openings]


def build_interior(spec: BuildingSpec, library: MaterialLibrary, seed: int) -> Mesh:
    """Every room of the building, in its local frame (the front door's left corner at the origin, front to +z)."""
    house = spec.house
    materials = {name: library[name] for name in library._materials}
    # the exterior's openings, recorded while it is built at the lowest detail that still places them
    scratch = MeshBuilder(materials, cell=40.0)
    recorder = Frame(scratch, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    recorder.openings = []
    stream = Stream(seed, 'interior', spec.id)
    build_house(recorder, house, stream.child('exterior'))
    recorded: dict[tuple[str, int], list[Opening]] = {(w, i): o for w, i, o in recorder.openings}
    mesh = MeshBuilder(materials, cell=2.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    W, D = house.width, house.depth
    zb = -D
    ys = [0.0]
    for height in house.storeys:
        ys.append(ys[-1] + height)
    zf = []
    acc = 0.0
    for k in range(len(house.storeys)):
        acc += house.jetty[k] if k < len(house.jetty) else 0.0
        zf.append(acc)
    inner = 'plaster_worn'
    for i, h in enumerate(house.storeys):
        y0 = ys[i]
        front = zf[i]
        s = stream.child('floor', i)
        # --- floor and ceiling
        frame.quad('oak_mid', (WALL, y0 + 0.03, front - WALL), (W - WALL, y0 + 0.03, front - WALL), (W - WALL, y0 + 0.03, zb + WALL),
                   (WALL, y0 + 0.03, zb + WALL), cell=3.0)
        top = ys[i + 1]
        frame.quad('oak_weathered', (WALL, top - 0.05, zb + WALL), (W - WALL, top - 0.05, zb + WALL), (W - WALL, top - 0.05, front - WALL),
                   (WALL, top - 0.05, front - WALL), cell=3.0)
        count = max(3, int((front - zb) / 0.5))
        for k in range(count + 1):
            z = zb + WALL + (front - zb - 2 * WALL) * k / count
            beam(frame, 'oak_dark', np.array([WALL, top - 0.12, z]), np.array([W - WALL, top - 0.12, z]), 0.16, 0.2, UP)
        for x in (W * 0.33, W * 0.66):
            beam(frame, 'oak_dark', np.array([x, top - 0.28, zb + WALL]), np.array([x, top - 0.28, front - WALL]), 0.24, 0.22, UP)
        # --- inner walls, each pierced where the outside is
        f_ops = recorded.get(('F', i), [])
        walls = [
            (WallFrame((W - WALL, y0, front - WALL), (-1, 0, 0)), W - 2 * WALL, [Opening(W - o.s1 - WALL, o.t0, W - o.s0 - WALL, o.t1, o.kind) for o in f_ops]),
            (WallFrame((W - WALL, y0, zb + WALL), (0, 0, 1)), front - zb - 2 * WALL,
             [Opening(front - o.s1 - zb - 0.0 - WALL * 2 + 0.0, o.t0, front - o.s0 - zb - WALL * 2 + 0.0, o.t1, o.kind) for o in recorded.get(('R', i), [])]),
            (WallFrame((WALL, y0, front - WALL), (0, 0, -1)), front - zb - 2 * WALL,
             [Opening(front - WALL - (zb + o.s1), o.t0, front - WALL - (zb + o.s0), o.t1, o.kind) for o in recorded.get(('L', i), [])]),
            (WallFrame((WALL, y0, zb + WALL), (1, 0, 0)), W - 2 * WALL, [Opening(W - o.s1 - WALL, o.t0, W - o.s0 - WALL, o.t1, o.kind) for o in recorded.get(('B', i), [])]),
        ]
        for wall, length, openings in walls:
            ok = [o for o in openings if o.s0 > 0.05 and o.s1 < length - 0.05 and o.kind not in ('arch_way', 'oriel')]
            wall_panel(frame, inner, wall, length, h, ok, reveal=0.1)
        # --- partition across the depth, with a doorway; the rooms either side
        split = zb + (front - zb) * (0.52 + 0.06 * s.uniform(-1, 1))
        door_at = s.uniform(0.8, max(0.9, W - 1.8))
        part = WallFrame((0.0 + WALL, y0, split), (1, 0, 0))
        wall_panel(frame, inner, part, W - 2 * WALL, h, [Opening(door_at, 0.0, door_at + 0.95, 2.0, 'door')], reveal=0.12)
        part_back = WallFrame((W - WALL, y0, split), (-1, 0, 0))
        wall_panel(frame, inner, part_back, W - 2 * WALL, h, [Opening(W - 2 * WALL - door_at - 0.95, 0.0, W - 2 * WALL - door_at, 2.0, 'door')], reveal=0.12)
        _furnish(frame, house, spec, i, y0, W, zb, split, front, s)
    return mesh.mesh('interior')


def _furnish(frame: Frame, house, spec: BuildingSpec, storey: int, y0: float, W: float, zb: float, split: float,
             front: float, s: Stream) -> None:
    axes = EYE
    if storey == 0:
        if house.shop:
            # a counter behind the shop window, and shelves along the side wall
            frame.box('oak_mid', np.array([W * 0.45, y0, front - 1.4]), axes, (min(2.6, W * 0.5), 1.0, 0.55), long_axis=0)
            for k in range(4):
                frame.box('oak_dark', np.array([WALL + 0.02, y0 + 0.5 + k * 0.5, split + 0.4]), axes, (0.35, 0.05, front - split - 0.8), long_axis=2)
            frame.box('oak_dark', np.array([WALL + 0.02, y0, split + 0.4]), axes, (0.4, 2.2, 0.06))
            for k in range(3):
                barrel(frame, (W - 0.7, y0, front - 1.0 - k * 0.8), 0.3, 0.8)
        else:
            # a hall: a hearth in the side wall, a table with benches
            frame.box('stone_warm', np.array([W - WALL - 0.9, y0, split + 0.5]), axes, (0.9, 2.4, 1.8))
            frame.box('plain_dark', np.array([W - WALL - 0.92, y0 + 0.2, split + 0.8]), axes, (0.05, 0.8, 1.2))
            tx = W * 0.4
            frame.box('oak_mid', np.array([tx - 1.0, y0 + 0.75, (split + front) / 2 - 0.4]), axes, (2.0, 0.08, 0.8), long_axis=0)
            for dz in (-0.7, 0.7):
                frame.box('oak_dark', np.array([tx - 0.9, y0 + 0.4, (split + front) / 2 - 0.12 + dz]), axes, (1.8, 0.07, 0.25), long_axis=0)
        # the back room: a store
        for k in range(3):
            crate(frame, (WALL + 0.3 + k * 0.9, y0, zb + WALL + 0.3), (0.7, 0.55, 0.6))
        barrel(frame, (W - 0.6, y0, zb + 0.7), 0.32, 0.85)
    else:
        # chambers: a bed, a chest and a stool in each room
        for z0, z1 in ((split, front), (zb, split)):
            zc = (z0 + z1) / 2
            frame.box('oak_dark', np.array([WALL + 0.1, y0 + 0.25, zc - 0.5]), axes, (2.0, 0.35, 1.0), long_axis=0)
            frame.box('sack', np.array([WALL + 0.14, y0 + 0.6, zc - 0.46]), axes, (1.92, 0.12, 0.92))
            frame.box('oak_mid', np.array([W - WALL - 0.7, y0, zc + 0.4]), axes, (0.6, 0.5, 1.0), long_axis=2)
    if storey < len(house.storeys) - 1:
        # the stair: a flight of treads along the back wall to the floor above
        rise = house.storeys[storey]
        steps = 14
        for k in range(steps):
            frame.box('oak_mid', np.array([W - WALL - 1.0, y0 + (k + 1) * rise / steps - 0.1, zb + WALL + 0.2 + k * 0.22]), axes,
                      (0.9, 0.08 + 0.0, 0.3), long_axis=0)
