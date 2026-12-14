"""The timber leaves of the close's gate and postern, and the plain solids a walker bumps into in place of the wall's bays and the apple trunk.

A leaf is drawn with its origin on its hinge, on the ground, in the plane of the wall's centre line, extending along +x (``extends = +1``) or -x
(``-1``) in the wall's own frame, its outside face toward +z. Vertical planks of oak, their tops following the arch above the opening, are
bound across the outside with iron straps that end in eyes on the hinge pintles. :func:`leaf_poses` gives each leaf's hinge in the world and its
yaw shut and open; a leaf opens through a quarter turn into the close.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.arches import Arch
from openglcontext_towns.heroes.cathedral.furnishings_yard_wall import GATE_ARCH, POSTERN_ARCH
from openglcontext_towns.heroes.cathedral.yard_sizes import WALL_HEIGHT, WALL_THICK
from openglcontext_towns.heroes.furnishings_base import nail
from openglcontext_towns.heroes.furnishings_workshop_shapes import lathe, tube
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.heroes.yard_shapes import board, tone
from openglcontext_towns.materials import MaterialLibrary

__all__ = ['LeafPose', 'leaf_poses', 'leaf_model', 'collider_model', 'trunk_collider_model', 'GATE_LEAF', 'POSTERN_LEAF']

#: How far a leaf stops short of its neighbour or the jamb across the opening.
GAP = 0.02


@dataclass(frozen=True)
class LeafPose:
    """Where one leaf hangs: its hinge in the world, the yaw it has shut and the yaw it has open, and which way it extends along the wall's x."""

    hinge: tuple[float, float, float]
    shut: float
    opened: float
    extends: int


def leaf_poses(x: float, z: float, yaw: float, half_clear: float) -> tuple[LeafPose, LeafPose]:
    """The two leaves of an opening ``2 * half_clear`` wide in a wall piece at ``(x, z)`` turned ``yaw``.

    The first hangs from the jamb at local ``-half_clear`` and extends toward +x, the second from the jamb at ``+half_clear`` and extends toward -x. Open,
    a leaf lies along the wall's inside, local -z: its yaw is the wall's plus a quarter turn toward the side it extends.
    """
    c, s = math.cos(yaw), math.sin(yaw)

    def world(local_x: float) -> tuple[float, float, float]:
        return (x + local_x * c, 0.0, z - local_x * s)

    return (LeafPose(world(-half_clear), yaw, yaw + math.pi / 2.0, 1), LeafPose(world(half_clear), yaw, yaw - math.pi / 2.0, -1))


#: The gate's leaf: the width from the hinge to the centre line, the height at the hinge and the arch over the opening.
GATE_LEAF = (GATE_ARCH.span / 2.0 - GAP / 2.0, GATE_ARCH)
#: The postern's door: one leaf the width of the opening.
POSTERN_LEAF = (POSTERN_ARCH.span - GAP, POSTERN_ARCH)


def _leaf(f: Frame, width: float, arch: Arch, extends: int, key: str, *, straps: int) -> None:
    """One leaf from its hinge: planks topped to the arch, straps across the outside face, studs, a ring, a crescent boss and a diagonal brace inside."""
    planks = (9, 5, 1)[min(f.detail, 2)] if width > 1.1 else (6, 4, 1)[min(f.detail, 2)]
    pw = width / planks
    thick = 0.08
    spring = arch.spring
    for k in range(planks):
        s0, s1 = k * pw, (k + 1) * pw
        world_x = (arch.left if extends > 0 else arch.right) + extends * (s0 + s1) / 2.0
        top = arch.height(world_x) if planks > 1 else spring + arch.rise * 0.6
        x0, x1 = sorted((extends * s0, extends * s1))
        board(f, 'door_oak', (x0 + 0.004, 0.03, -thick / 2.0), (x1 - 0.004, top, thick / 2.0), shade=tone(key, k, low=0.78, high=1.05), grain=1)
    if f.detail >= 2:
        return
    face = thick / 2.0 + 0.004
    for k in range(straps):
        y = 0.35 + (spring - 0.7) * k / max(1, straps - 1)
        a, b = sorted((0.0, extends * width * 0.94))
        board(f, 'iron', (a, y, face - 0.004), (b, y + 0.11, face + 0.008), grain=0)
        if f.detail == 0:
            for m in range(7):
                nail(f, (extends * (0.1 + (width - 0.2) * m / 6.0), y + 0.055, face + 0.012), size=0.03)
    if f.detail == 0:
        rise = arch.height((arch.left if extends > 0 else arch.right) + extends * width * 0.5)
        board(f, 'steel_bright', (extends * width * 0.5 - 0.06, rise - 0.5, face), (extends * width * 0.5 + 0.06, rise - 0.38, face + 0.012), grain=0)
        lathe(f, 'iron', (extends * width * 0.86, 1.05, face), [(0.07, 0.0), (0.08, 0.012), (0.03, 0.02), (0.0, 0.02)], count=10, axis=(0.0, 0.0, 1.0))
        ring = [(extends * width * 0.86 + 0.045 * math.cos(t), 1.05 + 0.045 * math.sin(t), face + 0.03) for t in np.linspace(0.0, math.tau, 11)]
        tube(f, 'iron', ring, 0.008, count=4, ends=False)
    # the batten and brace on the inside, which the closed leaf shows to the close
    inner = -thick / 2.0 - 0.012
    a, b = sorted((0.05 * extends, extends * (width - 0.05)))
    board(f, 'oak_dark', (a, 0.4, inner - 0.02), (b, 0.52, inner), grain=0)
    board(f, 'oak_dark', (a, spring - 0.45, inner - 0.02), (b, spring - 0.33, inner), grain=0)
    if f.detail == 0:
        steps = 6
        for m in range(steps):
            t0, t1 = m / steps, (m + 1) / steps
            xa, xb = sorted((extends * (0.1 + (width - 0.2) * t0), extends * (0.1 + (width - 0.2) * t1)))
            y0, y1 = 0.45 + (spring - 0.45 - 0.45) * t0, 0.45 + (spring - 0.45 - 0.45) * t1
            board(f, 'oak_dark', (xa, y0, inner - 0.02), (xb, y1 + 0.1, inner), grain=0)


def leaf_model(library: MaterialLibrary, name: str, width: float, arch: Arch, extends: int, *, straps: int = 3) -> Model:
    """The leaf ``name`` at three levels, hinged at its origin and extending ``extends`` (+1 or -1) along x for ``width`` metres."""
    return build_model(library, name, lambda f: _leaf(f, width, arch, extends, name, straps=straps), levels=(0, 1, 2))


def collider_model(library: MaterialLibrary) -> Model:
    """The solid a walker meets in place of a bay: a box 2.94 m by 2.7 m by 0.44 m inside the bay's core, no bottom, in the wall's frame."""
    def build(f: Frame) -> None:
        inset = 0.03
        f.box('limewash', np.array([-1.5 + inset, 0.0, -WALL_THICK / 2.0 + inset]), np.eye(3), (3.0 - 2.0 * inset, WALL_HEIGHT - 0.1, WALL_THICK - 2.0 * inset), faces='xXzZY')

    return build_model(library, 'yard_wall_collider', build, levels=(0,))


def trunk_collider_model(library: MaterialLibrary) -> Model:
    """A column 0.4 m across and 1.35 m high inside the apple trunk, which the walker meets in place of the trunk."""
    def build(f: Frame) -> None:
        lathe(f, 'bark_apple', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.2, 0.0), (0.17, 1.35), (0.0, 1.35)], count=10)

    return build_model(library, 'yard_trunk_collider', build, levels=(0,))

