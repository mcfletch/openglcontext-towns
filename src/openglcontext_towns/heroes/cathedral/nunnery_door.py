"""The doors of the nunnery: a plank leaf with battens, iron straps and a ring, the leaves of the porter's door as a pair of states, and the leaves that stand open against the outside of the other doors.

A leaf is drawn with its hinge at the origin, its plank face toward +z and its width along +x (``mirror`` runs it along -x, for a leaf hung at the
right-hand jamb). Turning it about +y by ``pi/2`` swings a leaf hinged at the left jamb of a doorway on a north face inward to lie along -z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, NunneryPlan
from openglcontext_towns.heroes.furnishings_base import bar, box
from openglcontext_towns.heroes.furnishings_workshop_shapes import ring

__all__ = ['build_leaf', 'DoorLeaf', 'standing_leaves', 'porter_leaves', 'LEAF_THICKNESS']

LEAF_THICKNESS = 0.07


def build_leaf(frame: Frame, width: float, height: float, *, mirror: bool = False) -> None:
    """A leaf of vertical planks with two battens behind, three iron straps with studs across the front, a latch and a ring."""
    s = -1.0 if mirror else 1.0
    t = LEAF_THICKNESS / 2.0

    def span(a: float, b: float) -> tuple[float, float]:
        return (min(s * a, s * b), max(s * a, s * b))

    x0, x1 = span(0.0, width)
    box(frame, 'door_oak', (x0, 0.0, -t), (x1, height, t), grain=1)
    if frame.detail >= 2:
        return
    for y in (0.35, height - 0.35):
        a, b = span(0.02, width - 0.02)
        box(frame, 'oak_dark', (a, y - 0.07, -t - 0.035), (b, y + 0.07, -t), bevel=0.005, grain=0)
    for y in (0.3, height / 2.0 + 0.1, height - 0.3):
        a, b = span(0.0, width * 0.92)
        box(frame, 'iron', (a, y - 0.045, t), (b, y + 0.045, t + 0.012), grain=0)
        if frame.detail == 0:
            bar(frame, 'iron', (s * 0.03, y, t + 0.012), (s * 0.03, y, t + 0.04), 0.1, 0.1)
            for k in range(3):
                x = s * (0.18 + (width - 0.3) * k / 2.0)
                box(frame, 'iron', (x - 0.02, y - 0.02, t + 0.012), (x + 0.02, y + 0.02, t + 0.03), grain=1)
    if frame.detail == 0:
        ring(frame, 'iron', (s * (width - 0.12), height * 0.5, t + 0.03), 0.045, 0.008, axis=(0.0, 0.0, 1.0), count=10, sides=4)
        box(frame, 'iron', (s * (width - 0.14) - 0.02, height * 0.5 - 0.02, t + 0.012), (s * (width - 0.14) + 0.02, height * 0.5 + 0.02, t + 0.035), grain=1)


@dataclass(frozen=True)
class DoorLeaf:
    """A leaf to place: the model it uses, where its hinge stands (the range's frame) and the turn about +y it has shut and open."""

    name: str
    width: float
    height: float
    mirror: bool
    hinge: tuple[float, float, float]
    shut: float
    opened: float


def porter_leaves(plan: NunneryPlan) -> list[DoorLeaf]:
    """The two leaves of the north door, set back in the thickness of the wall, that swing inward to lie along the inside of the wall at its jambs."""
    door = plan.opening('north-door')
    z = plan.z_out - plan.wall / 2.0
    half = door.width / 2.0
    return [DoorLeaf('left', half, door.height - 0.05, False, (door.centre - half, 0.0, z), 0.0, math.pi / 2.0),
            DoorLeaf('right', half, door.height - 0.05, True, (door.centre + half, 0.0, z), 0.0, -math.pi / 2.0)]


def standing_leaves(plan: NunneryPlan) -> list[DoorLeaf]:
    """The leaf of each other door, standing open flat against the outside of the wall: a west door's hinged at its north jamb and lying toward +z, the kitchen's yard door hinged at its south jamb and lying toward -z."""
    out = []
    for o in plan.openings(GROUND):
        if o.kind != 'door' or o.wall not in ('west', 'east'):
            continue
        if o.wall == 'west':
            out.append(DoorLeaf(o.name, o.width - 0.02, o.height - 0.05, False, (-plan.x_out - 0.045, 0.0, o.hi - 0.02), -math.pi / 2.0, -math.pi / 2.0))
        else:
            out.append(DoorLeaf(o.name, o.width - 0.02, o.height - 0.05, False, (plan.x_out + 0.045, 0.0, o.lo + 0.02), math.pi / 2.0, math.pi / 2.0))
    return out


def leaf_dimensions(leaf: DoorLeaf) -> tuple[float, float, bool]:
    """The width, height and mirroring of the model of ``leaf``: leaves of one size share a model."""
    return (round(leaf.width, 2), round(leaf.height, 2), leaf.mirror)

