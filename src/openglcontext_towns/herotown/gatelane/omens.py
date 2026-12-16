"""What the town shows of the attack it expects: the palisade patched with new timber, claw marks on the gate and the stakes, watch
fires outside the wall and an outlying shed given up to the forest.

:func:`plan_omens` returns the places as plain data; :func:`draw_defences` draws what is at the wall and :func:`draw_ruin` the shed.
Metres, x east and z south; no GL.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from openglcontext_towns.farmland import Parcel
from openglcontext_towns.frame import Frame
from openglcontext_towns.geometry import points_in_polygon
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane.wood import CENTRE, wood_edge
from openglcontext_towns.herotown.trees import HeroTrees
from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.rng import Stream

if TYPE_CHECKING:
    from openglcontext_towns.herotown.gatelane.scene import LaneScene

__all__ = ['Repair', 'Claw', 'Omens', 'SHED_CLEARING', 'plan_omens', 'omen_materials', 'draw_defences', 'draw_ruin']

#: How far round the abandoned shed no tree of the forest stands, metres.
SHED_CLEARING = 6.0
#: The furthest south the abandoned shed stands, within the land that is drawn.
_SHED_FURTHEST = 225.0
#: The stakes in one patch of new timber.
_NEW_STAKES = 7
#: How far outward of the palisade's line the new stakes stand, and the claw marks on the old ones, metres.
_PATCHED, _SCORED = 0.24, 0.19
#: The points of the palisade, (x, z), nearest which it has been patched: its north, west and east sides.
_DAMAGED = ((-20.0, -82.0), (-64.0, -10.0), (48.0, 30.0))
#: How far from the gate's middle the outer face of an open leaf stands.
_LEAF_FACE = 2.025


@dataclass(frozen=True)
class Repair:
    """A patch of new stakes: the point of the palisade's line it is centred on, and the units along the wall and out of the town."""

    middle: tuple[float, float]
    along: tuple[float, float]
    outward: tuple[float, float]


@dataclass(frozen=True)
class Claw:
    """A set of three gashes: the middle of them on an outer face, ``up`` above the ground, and the unit along the face."""

    x: float
    up: float
    z: float
    along: tuple[float, float]


@dataclass(frozen=True)
class Omens:
    """Where the signs of the coming attack are."""

    repairs: tuple[Repair, ...]
    claws: tuple[Claw, ...]
    fires: tuple[tuple[float, float], ...]
    #: The abandoned shed: x, z and the yaw its open front is turned by.
    shed: tuple[float, float, float]


def _repair(near: tuple[float, float]) -> Repair:
    """The patch at the middle of the run of the palisade whose middle lies nearest ``near``."""
    runs = [(a, b) for a, b in zip(gl.WALL_LINE, gl.WALL_LINE[1:]) if np.linalg.norm(b - a) > 4.0]
    a, b = min(runs, key=lambda run: float(np.linalg.norm((run[0] + run[1]) / 2.0 - near)))
    middle = (a + b) / 2.0
    along = (b - a) / np.linalg.norm(b - a)
    outward = np.array((along[1], -along[0]))
    if gl.inside(gl.WALL_LINE, middle + outward):
        outward = -outward
    return Repair((float(middle[0]), float(middle[1])), (float(along[0]), float(along[1])), (float(outward[0]), float(outward[1])))


def _shed(seed: int, parcels: Sequence[Parcel]) -> tuple[float, float, float]:
    """A place east of the road, out past the fields by the forest and in no field."""
    for x in np.arange(16.0, 32.0, 2.0):
        edge = CENTRE[1] + float(wood_edge(math.atan2(1.0, x / 180.0), seed))
        for z in np.arange(min(edge - 6.0, _SHED_FURTHEST), 170.0, -3.0):
            around = np.array([(x + dx, z + dz) for dx in (-4.0, 0.0, 4.0) for dz in (-4.0, 0.0, 4.0)])
            if not any(points_in_polygon(around, p.polygon).any() for p in parcels):
                return float(x), float(z), -math.pi / 2.0
    raise ValueError('no room for the abandoned shed beside the road')


def plan_omens(seed: int, parcels: Sequence[Parcel]) -> Omens:
    """The signs of the coming attack round a town whose fields are ``parcels``."""
    stream = Stream(seed, 'omens')
    repairs = tuple(_repair(near) for near in _DAMAGED)
    # on the faces the gate's leaves turned to the wood, which stand open along its passage, and on the old stakes beside each patch
    claws = [Claw(side * _LEAF_FACE, up, gl.GATE_Z - back, (0.0, 1.0)) for side, back, up in ((-1.0, 0.9, 1.9), (1.0, 1.3, 1.35), (1.0, 0.6, 2.3))]
    for n, repair in enumerate(repairs):
        side = stream.child('claw', n).choice((-1.0, 1.0))
        reach = side * (_NEW_STAKES * 0.25 / 2.0 + 0.7)
        claws.append(Claw(repair.middle[0] + repair.along[0] * reach + repair.outward[0] * _SCORED, 1.7,
                          repair.middle[1] + repair.along[1] * reach + repair.outward[1] * _SCORED, repair.along))
    fires = [(-4.6, gl.GATE_Z + 8.0), (4.6, gl.GATE_Z + 8.0)]
    fires += [(r.middle[0] + r.outward[0] * 4.0, r.middle[1] + r.outward[1] * 4.0) for r in repairs[:2]]
    return Omens(repairs, tuple(claws), tuple(fires), _shed(seed, parcels))


def omen_materials(library: MaterialLibrary) -> None:
    """Add fresh timber and the pale wood a claw lays open."""
    old = library['oak_weathered']
    library.add(old.tinted('timber_new', (old.tint[0] * 2.3, old.tint[1] * 1.45, old.tint[2] * 0.85)))
    library.add(Material('claw_gash', tint=(0.62, 0.47, 0.28), double_sided=True, plain_roughness=0.9))


def draw_defences(scene: LaneScene, mesh: MeshBuilder, omens: Omens) -> None:
    """The new stakes, the claw marks and the watch fires outside the wall."""
    stream = Stream(scene.plan.seed, 'omens', 'stakes')
    for n, repair in enumerate(omens.repairs):
        along, out = np.array(repair.along), np.array(repair.outward)
        ends = []
        for k in range(_NEW_STAKES):
            s = stream.child(n, k)
            x, z = np.array(repair.middle) + along * ((k - (_NEW_STAKES - 1) / 2.0) * 0.27) + out * _PATCHED
            frame = Frame(mesh, (x, scene.land(x, z) - 0.3, z), s.child('yaw').uniform(0.0, math.tau), None, detail=0)
            radius, tall = s.child('r').uniform(0.11, 0.14), s.child('h').uniform(4.2, 5.2)
            prism(frame, 'timber_new', (0.0, 0.0, 0.0), radius, tall, sides=7, cap=False)
            prism(frame, 'timber_new', (0.0, tall, 0.0), radius, 0.4, sides=7, radius_top=0.01, cap=False)
        for side in (-1.0, 1.0):
            x, z = np.array(repair.middle) + along * (side * _NEW_STAKES * 0.14) + out * (_PATCHED + 0.14)
            ends.append(np.array((x, scene.land(x, z), z)))
        front = np.array((out[0], 0.0, out[1]))
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
        for up in (1.1, 2.9):
            beam(frame, 'timber_new', ends[0] + (0.0, up, 0.0), ends[1] + (0.0, up + 0.08, 0.0), 0.14, 0.08, front)
    for n, claw in enumerate(omens.claws):
        _gashes(scene, mesh, claw, stream.child('claw', n))
    for x, z in omens.fires:
        scene.brazier(mesh, x, z)


def _gashes(scene: LaneScene, mesh: MeshBuilder, claw: Claw, stream: Stream) -> None:
    """Three slanting cuts, each thick in the middle and drawn to a point at its ends."""
    along = np.array((claw.along[0], 0.0, claw.along[1]))
    base = np.array((claw.x, scene.land(claw.x, claw.z) + claw.up, claw.z))
    slant = stream.child('slant').choice((-1.0, 1.0)) * stream.child('lean').uniform(0.25, 0.55)
    for k in range(3):
        length = stream.child(k).uniform(0.8, 1.15)
        middle = base + along * ((k - 1) * 0.15)
        half = (along * slant + (0.0, 1.0, 0.0)) * length / 2.0
        mesh.quad('claw_gash', middle - half, middle + along * 0.035, middle + half, middle - along * 0.035,
                  uv=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])


def draw_ruin(mesh: MeshBuilder, trees: HeroTrees | None, omens: Omens, height: Callable[[np.ndarray, np.ndarray], np.ndarray],
              seed: int) -> None:
    """The abandoned shed: posts askew, boards gone from its back and side, half its roof fallen in, its door and fence on the
    ground and rank grass grown up round it."""
    x, z, yaw = omens.shed
    ground = float(height(np.array(x), np.array(z)))
    frame = Frame(mesh, (x, ground, z), yaw, None, detail=0)
    stream = Stream(seed, 'omens', 'ruin')
    wide, deep, back, front = 4.6, 3.4, 2.6, 2.0
    ahead = np.array((0.0, 0.0, 1.0))
    for px, pz, top, lean in ((-2.3, -deep, back, 0.0), (2.3, -deep, back, 0.12), (-2.3, 0.0, front, -0.1), (2.3, 0.0, 0.8, 0.3)):
        beam(frame, 'oak_dark', np.array((px, -0.1, pz)), np.array((px + lean, top, pz)), 0.18, 0.18, ahead, both_sides=True)
    for k in range(14):
        s = stream.child('board', k)
        if s.child('gone').chance(0.3):
            continue
        at = -wide / 2.0 + (k + 0.5) * wide / 14.0
        top = back * s.child('h').uniform(0.45, 1.0)
        beam(frame, 'oak_weathered', np.array((at, 0.05, -deep)), np.array((at + s.child('l').uniform(-0.1, 0.1), top, -deep)),
             wide / 14.0 - 0.04, 0.04, ahead, both_sides=True)
    for up in (0.5, 1.2):
        beam(frame, 'oak_weathered', np.array((-2.3, up, -deep)), np.array((-2.3, up - 0.15, -0.2)), 0.18, 0.05,
             np.array((1.0, 0.0, 0.0)), both_sides=True)
    # the half of the roof still up, and the other half slid to the floor
    frame.quad('roof_planks', (-2.6, front, 0.3), (0.1, front - 0.05, 0.2), (0.3, back, -deep - 0.3), (-2.6, back + 0.05, -deep - 0.3),
               cell=0.8)
    frame.quad('oak_dark', (-2.6, back, -deep - 0.3), (0.3, back - 0.05, -deep - 0.3), (0.1, front - 0.1, 0.2), (-2.6, front - 0.05, 0.3),
               cell=0.8)
    frame.quad('roof_planks', (0.3, 0.06, 0.4), (2.7, 0.08, 0.1), (2.4, 1.4, -2.4), (0.4, 1.7, -2.6), cell=0.8)
    for a, b in (((0.2, 2.0, -deep), (1.9, 0.1, 0.9)), ((-0.4, 0.12, 0.8), (1.6, 0.1, 2.1))):
        beam(frame, 'oak_dark', np.array(a), np.array(b), 0.14, 0.12, np.array((0.0, 1.0, 0.0)), both_sides=True)
    for k in range(5):  # the door, flat before it
        at = -1.9 + 0.2 * k
        beam(frame, 'oak_weathered', np.array((at, 0.05, 0.9)), np.array((at - 0.35, 0.07, 2.8)), 0.18, 0.05,
             np.array((0.0, 1.0, 0.0)))
    for k in range(7):  # the fence that stood before it
        s = stream.child('post', k)
        at = -3.6 + 1.2 * k
        tip = np.array((at + s.child('x').uniform(-0.6, 0.6), s.child('y').uniform(0.25, 1.0), 4.0 + s.child('z').uniform(-0.5, 0.5)))
        beam(frame, 'oak_weathered', np.array((at, -0.1, 4.0)), tip, 0.11, 0.11, ahead, both_sides=True)
    if not trees:
        return
    rng = np.random.default_rng(stream.child('grass').integer(0, 2 ** 31 - 1))
    gx, gz = x + rng.uniform(-5.0, 5.0, 90), z + rng.uniform(-5.0, 5.0, 90)
    trees.tufts(mesh, gx, np.asarray(height(gx, gz)) - 0.05, gz, rng.uniform(0.9, 1.9, 90), rng.uniform(0.0, math.pi, 90),
                rng.uniform(0.0, 1.0, 90))
