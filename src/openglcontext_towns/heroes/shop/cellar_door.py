"""The cellar's two doors that move: the trapdoor in the storeroom's floor, and the heavy door from the cellar to the sewer.

The trap is two leaves hinged along the long sides of the stairwell, each built once and placed shut, lying in the floor, or swung up; the east leaf carries the
hasp and a new padlock on the storeroom side and both leaves carry bolts on the cellar side. The coaming is a low frame of boards round the hole. The sewer door is one
leaf of oak planks hung at the right jamb as seen from the cellar: the cellar face has a lock box of iron with an escutcheon, two barrel bolts, a peephole slot and straps;
the sewer face has a stout hasp, a staple and a heavy padlock. :func:`trap_pose` and :func:`sewer_pose` say where each leaf stands shut and open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, nail, revolve
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.parts import EYE

__all__ = ['trap_length', 'trap_depth', 'build_trap_leaf', 'build_trap_coaming', 'build_sewer_leaf', 'trap_pose', 'sewer_pose', 'LeafPose', 'TRAP_THICKNESS', 'SEWER_LEAF', 'TRAP_SWING', 'SEWER_SWING']

#: The thickness of a trap leaf, and the width, height and thickness of the sewer door's leaf.
TRAP_THICKNESS = 0.05
SEWER_LEAF = (0.93, 1.78, 0.1)
#: How far each leaf swings open.
TRAP_SWING = math.radians(85.0)
SEWER_SWING = math.radians(88.0)
#: The height of the storeroom's floor boards, which the leaves lie flush with.
FLOOR_TOP = 0.02


@dataclass(frozen=True)
class LeafPose:
    """Where a leaf's model stands: its position, its turn about +y shut and open, and the turn about its own x axis (its hinge) that lifts it when open."""

    position: tuple[float, float, float]
    shut: float
    open: float
    open_pitch: float = 0.0


def trap_length(plan: ShopPlan) -> float:
    """The length of a trap leaf along its hinge: the stairwell's, less a gap at each end."""
    x0, x1, z0, z1 = plan.hatches['cellar']
    return z1 - z0 - 0.02


def trap_depth(plan: ShopPlan) -> float:
    """The depth of a trap leaf across the stairwell: half its width, less a gap at the free edge."""
    x0, x1, z0, z1 = plan.hatches['cellar']
    return (x1 - x0) / 2.0 - 0.003


def trap_pose(plan: ShopPlan, which: str) -> LeafPose:
    """The pose of the ``'west'`` or ``'east'`` leaf of the trap.

    A leaf's model has the middle of its hinge edge at the origin on its top surface, the hinge along +x and the leaf running toward -z. The west leaf is hinged on the
    stairwell's west edge and runs east; the east leaf the other way. Open, each stands up about its hinge.
    """
    x0, x1, z0, z1 = plan.hatches['cellar']
    zc = (z0 + z1) / 2.0
    if which == 'west':
        return LeafPose((x0, FLOOR_TOP, zc), -math.pi / 2.0, -math.pi / 2.0, TRAP_SWING)
    if which == 'east':
        return LeafPose((x1, FLOOR_TOP, zc), math.pi / 2.0, math.pi / 2.0, TRAP_SWING)
    raise KeyError(which)


def sewer_pose(plan: ShopPlan) -> LeafPose:
    """The pose of the sewer door's leaf: its hinge at the right jamb seen from the cellar, its cellar face flush with the hall's wall, swinging into the hall."""
    cellar = plan.cellar
    door = cellar.sewer_door
    return LeafPose((door.x1 - 0.01, cellar.floor, cellar.rooms()['cellar'].z1), math.pi, math.pi - SEWER_SWING)


def _ring(frame: Frame, x: float, z: float, y: float, radius: float = 0.05) -> None:
    """A ring pull in a plate: an iron ring lying flat, from eight short bars, on a round plate."""
    revolve(frame, 'cellar_iron_black', (x, y, z), [(0.0, 0.0), (radius + 0.02, 0.0), (radius + 0.02, 0.006), (0.0, 0.006)], 10)
    if frame.detail >= 1:
        return
    for k in range(8):
        a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
        bar(frame, 'iron', (x + radius * math.cos(a0), y + 0.012, z + radius * math.sin(a0)), (x + radius * math.cos(a1), y + 0.012, z + radius * math.sin(a1)), 0.012, 0.012)


def build_trap_leaf(frame: Frame, *, east: bool = False, length: float = 2.38, depth: float = 0.444) -> None:
    """One leaf of the trap, its origin the middle of its hinge edge on its top surface; the leaf runs toward -z and hangs a little below the origin.

    The storeroom face is oak boards with three iron straps and a ring; the east leaf also has a hasp over its free edge with a new padlock. The cellar face has two bolts.
    """
    t = TRAP_THICKNESS
    frame.box('oak_dark', np.array([-length / 2.0, -t, -depth]), EYE, (length, t, depth), long_axis=2)
    if frame.detail >= 2:
        return
    for k in range(3):
        x = -length / 2.0 + length * (k + 0.5) / 3.0
        frame.box('iron', np.array([x - 0.045, 0.0, -depth + 0.02]), EYE, (0.09, 0.008, depth - 0.02))
        frame.box('iron', np.array([x - 0.05, -0.02, -0.07]), EYE, (0.1, 0.032, 0.07))
    if frame.detail == 0:
        for k in range(3):
            x = -length / 2.0 + length * (k + 0.5) / 3.0
            for j in range(4):
                nail(frame, (x, 0.008, -depth + 0.06 + j * (depth - 0.1) / 3.0), size=0.02)
    _ring(frame, -length * 0.22, -depth * 0.68, 0.0)
    # the cellar face: two stout bolts shot across the free edge, with their housings
    for sx in (-0.3, 0.3):
        x = sx * length
        frame.box('cellar_iron_black', np.array([x - 0.05, -t - 0.035, -depth + 0.05]), EYE, (0.1, 0.03, 0.09))
        bar(frame, 'iron', (x, -t - 0.04, -depth + 0.02), (x, -t - 0.04, -depth + 0.16), 0.025, 0.02)
    if not east:
        # a batten along the free edge covers the seam where the two leaves meet
        frame.box('oak_mid', np.array([-length / 2.0, 0.0, -depth - 0.012]), EYE, (length, 0.012, 0.05), long_axis=0)
        # the staple that takes the hasp
        frame.box('iron', np.array([-0.04, -0.01, -depth + 0.03]), EYE, (0.08, 0.04, 0.05))
        return
    # the hasp of an old strap, iron gone brown, folded over the join, and a padlock new from the maker, bright
    frame.box('cellar_rust', np.array([-0.045, 0.0, -depth - 0.14]), EYE, (0.09, 0.012, 0.3))
    frame.box('cellar_rust', np.array([-0.07, 0.0, -depth + 0.1]), EYE, (0.14, 0.02, 0.07))
    if frame.detail == 0:
        frame.box('steel_bright', np.array([-0.06, 0.0, -depth - 0.075]), EYE, (0.12, 0.08, 0.075))
        frame.box('brass', np.array([-0.03, 0.082, -depth - 0.06]), EYE, (0.06, 0.012, 0.04))
        for sx in (-0.045, 0.045):
            bar(frame, 'steel_bright', (sx, 0.08, -depth - 0.04), (sx, 0.15, -depth - 0.04), 0.014, 0.014)
        bar(frame, 'steel_bright', (-0.045, 0.15, -depth - 0.04), (0.045, 0.15, -depth - 0.04), 0.014, 0.014)


def build_trap_coaming(frame: Frame, plan: ShopPlan) -> None:
    """The low frame of boards round the stairwell and the iron hinge plates on the west and east edges, in the building's frame."""
    x0, x1, z0, z1 = plan.hatches['cellar']
    w = 0.07
    top = FLOOR_TOP + 0.03
    for lo, hi in (((x0 - w, z0 - w), (x1 + w, z0)), ((x0 - w, z1), (x1 + w, z1 + w)), ((x0 - w, z0), (x0, z1)), ((x1, z0), (x1 + w, z1))):
        frame.box('oak_mid', np.array([lo[0], FLOOR_TOP - 0.02, lo[1]]), EYE, (hi[0] - lo[0], top - FLOOR_TOP + 0.02, hi[1] - lo[1]), faces='xXyYzZ')
    # a rebate round the hole under the leaves, so that no seam shows the dark below
    for lo, hi in (((x0, z0), (x1, z0 + 0.03)), ((x0, z1 - 0.03), (x1, z1)), ((x0, z0), (x0 + 0.03, z1)), ((x1 - 0.03, z0), (x1, z1))):
        frame.box('oak_dark', np.array([lo[0], FLOOR_TOP - 0.045, lo[1]]), EYE, (hi[0] - lo[0], 0.04, hi[1] - lo[1]), faces='yYxXzZ')
    if frame.detail >= 1:
        return
    zc = (z0 + z1) / 2.0
    for dz in (-0.9, -0.3, 0.3, 0.9):
        for x, sx in ((x0, 1.0), (x1, -1.0)):
            frame.box('iron', np.array([x - 0.0 if sx > 0 else x - 0.12, top, zc + dz - 0.04]), EYE, (0.12, 0.006, 0.08))


def build_sewer_leaf(frame: Frame) -> None:
    """The sewer door's leaf: oak planks 0.1 thick hung from a strap hinge at its origin edge, running along +x, its cellar face at ``z = 0`` toward +z and its sewer face behind it.

    The cellar face has a lock box with a brass escutcheon and keyhole, two barrel bolts, a peephole slot with an iron shutter and three straps with studs; the sewer face has
    a stout hasp over a staple with a heavy padlock, and a lock plate.
    """
    w, h, t = SEWER_LEAF
    frame.box('door_oak', np.array([0.0, 0.0, -t]), EYE, (w, h, t), long_axis=1)
    for y in (0.22, 0.88, 1.52):
        frame.box('iron', np.array([0.0, y - 0.06, 0.0]), EYE, (w * 0.96, 0.12, 0.02))
        frame.box('iron', np.array([-0.04, y - 0.08, -t - 0.02]), EYE, (0.36, 0.16, 0.02))
        frame.box('iron', np.array([-0.03, y - 0.08, -0.01]), EYE, (0.4, 0.16, 0.03))
    if frame.detail >= 2:
        return
    # the cellar face: lock box, escutcheon, bolts and the peephole
    lx, ly = w - 0.3, 0.9
    frame.box('cellar_iron_black', np.array([lx - 0.11, ly - 0.09, 0.0]), EYE, (0.22, 0.18, 0.075))
    frame.box('brass', np.array([lx - 0.03, ly - 0.05, 0.075]), EYE, (0.06, 0.1, 0.008))
    revolve(frame, 'plain_dark', (lx, ly + 0.02, 0.083), [(0.0, 0.0), (0.009, 0.0), (0.009, 0.002), (0.0, 0.002)], 6, axis=(0.0, 0.0, 1.0))
    frame.box('plain_dark', np.array([lx - 0.004, ly - 0.03, 0.083]), EYE, (0.008, 0.032, 0.002))
    for y in (0.45, 1.4):
        frame.box('cellar_iron_black', np.array([w - 0.34, y - 0.03, 0.0]), EYE, (0.3, 0.06, 0.045))
        bar(frame, 'iron', (w - 0.3, y, 0.05), (w - 0.02, y, 0.05), 0.03, 0.025)
        bar(frame, 'iron', (w - 0.2, y, 0.05), (w - 0.2, y + 0.05, 0.05), 0.02, 0.02)
    hx, hy = w * 0.5, 1.38
    frame.box('cellar_iron_black', np.array([hx - 0.1, hy - 0.04, 0.0]), EYE, (0.2, 0.08, 0.03))
    frame.box('plain_dark', np.array([hx - 0.075, hy - 0.015, 0.03]), EYE, (0.15, 0.03, 0.004))
    frame.box('iron', np.array([hx - 0.1, hy + 0.045, 0.02]), EYE, (0.2, 0.012, 0.03))
    if frame.detail == 0:
        for y in (0.22, 0.88, 1.52):
            for k in range(5):
                nail(frame, (0.1 + k * (w - 0.2) / 4.0, y, 0.025), size=0.026)
    # the sewer face: a hasp over a staple with a heavy padlock, a lock plate, and a Z of battens
    for a, b in (((0.04, 0.1), (w - 0.04, 1.65)),):
        bar(frame, 'oak_dark', (a[0], a[1], -t - 0.02), (b[0], b[1], -t - 0.02), 0.09, 0.04)
    frame.box('oak_dark', np.array([0.0, 0.1, -t - 0.04]), EYE, (w, 0.09, 0.04), long_axis=0)
    frame.box('oak_dark', np.array([0.0, 1.62, -t - 0.04]), EYE, (w, 0.09, 0.04), long_axis=0)
    sx, sy = w - 0.26, 0.95
    frame.box('cellar_iron_black', np.array([sx - 0.14, sy - 0.2, -t - 0.045]), EYE, (0.28, 0.4, 0.012))
    frame.box('cellar_rust', np.array([sx - 0.025, sy + 0.14, -t - 0.075]), EYE, (0.05, 0.2, 0.03))
    frame.box('cellar_iron_black', np.array([sx - 0.06, sy - 0.02, -t - 0.075]), EYE, (0.12, 0.17, 0.03))
    if frame.detail >= 1:
        return
    frame.box('steel_blued', np.array([sx - 0.07, sy - 0.14, -t - 0.115]), EYE, (0.14, 0.14, 0.05))
    frame.box('brass', np.array([sx - 0.025, sy - 0.12, -t - 0.168]), EYE, (0.05, 0.05, 0.004))
    for dx in (-0.045, 0.045):
        bar(frame, 'steel_blued', (sx + dx, sy, -t - 0.09), (sx + dx, sy + 0.12, -t - 0.09), 0.022, 0.022)
    bar(frame, 'steel_blued', (sx - 0.045, sy + 0.12, -t - 0.09), (sx + 0.045, sy + 0.12, -t - 0.09), 0.022, 0.022)
