"""Where the furniture of the upper floor's rooms stands: the family's quarters, the three guest rooms and the staff room on the stair's landing, as data.

Each room is a wedge between two radial partitions, its apex at the chimney stack. A piece is placed by polar coordinates and a
side to stand against: its back against the outer wall, or a face against a partition. The paths between the doors, the
beds and the hidden door are tested as arithmetic (``tests/heroes/test_rooms.py``).
"""
from __future__ import annotations

import math

from openglcontext_towns.heroes.furnishings import FURNISHINGS
from openglcontext_towns.heroes.stable_loft import GROUND_PIECES, LOFT_LAMPS, LOFT_PIECES, RAISED, STABLE_AT
from openglcontext_towns.heroes.tavern.layout import Lamp, Placement
from openglcontext_towns.heroes.tavern.plan import ROOM_ROLES, TavernPlan, separation, wrap
from openglcontext_towns.heroes.tavern.upstairs import post_footprint, room_angles

__all__ = ['room_placements', 'stable_placements', 'room_lamps', 'room_span', 'partition_offset', 'STACK_FACE']

#: How far the plastered face of a partition, with its timbers, stands from the partition's plane.
partition_offset = 0.22
#: How far the skirting, and the nosing of a window seat, stand out from the outer wall.
WALL_TRIM = 0.12
#: The stack's flat face toward the middle of the family's room: the apothem of its octagon, and the angle of that face.
STACK_FACE = (1.5 * math.cos(math.radians(22.5)), math.radians(-67.5))
CANDLE = (1.0, 0.72, 0.4)


def room_span(plan: TavernPlan, k: int) -> tuple[float, float]:
    """The angles of the partitions that bound room ``k`` of the sorted partitions, the second after the first."""
    ordered = sorted(room_angles(plan))
    a0, a1 = ordered[k], ordered[(k + 1) % len(ordered)]
    return (a0, a1 if a1 > a0 else a1 + 2.0 * math.pi)


def _size(name: str) -> tuple[float, float, float]:
    return FURNISHINGS[name].size


def _at(radius: float, angle: float) -> tuple[float, float]:
    return radius * math.sin(angle), radius * math.cos(angle)


def _back_radius(plan: TavernPlan, angle: float, width: float) -> float:
    """How far from the axis the back of a piece ``width`` wide stands against the outer wall at ``angle``.

    Its corners clear the wall's trim, and where a post is behind it the whole piece stands in front of the post.
    """
    half = width / 2.0
    radius = math.sqrt((plan.r_in - WALL_TRIM) ** 2 - half ** 2)
    for arc in plan.survivors:
        for post in arc:
            reach, spread = post_footprint(post)
            # a model is up to 10 cm wider, and 5 cm deeper, than its nominal size
            apart = separation(angle, post)
            if apart * plan.r_in < half + spread + 0.1:
                radius = min(radius, (plan.r_in - reach) * math.cos(apart) - 0.05)
    return radius


class _Room:
    """Places pieces in one room of the upper floor."""

    def __init__(self, plan: TavernPlan, k: int) -> None:
        self.plan, self.k = plan, k
        self.floor = plan.upper_floor
        self.out: list[Placement] = []
        self.start, self.end = room_span(plan, k)

    def wall(self, name: str, degrees: float, *, y: float = 0.0, turn: float = 0.0) -> None:
        """``name`` with its back against the outer wall at ``degrees`` and its front toward the axis."""
        angle = math.radians(degrees)
        width, _, depth = _size(name)
        x, z = _at(_back_radius(self.plan, angle, width) - depth / 2.0, angle)
        self.out.append(Placement(name, x, self.floor + y, z, angle + math.pi + turn, 'upstairs'))

    def partition(self, name: str, which: int, radius: float, *, side: str = 'back', gap: float = 0.03) -> None:
        """``name`` against the face of the room's first (0) or second (1) partition at ``radius`` from the axis along it.

        With ``side='back'`` its back is against the partition and its front faces the room; with ``'side'`` its long side is against the
        partition and it runs along it with its front outward.
        """
        p = (self.start, self.end)[which] % (2.0 * math.pi)
        direction = 1.0 if which == 0 else -1.0
        radial = (math.sin(p), math.cos(p))
        across = (math.cos(p) * direction, -math.sin(p) * direction)
        width, _, depth = _size(name)
        reach = partition_offset + (depth if side == 'back' else width) / 2.0 + gap
        x, z = radius * radial[0] + reach * across[0], radius * radial[1] + reach * across[1]
        yaw = math.atan2(across[0], across[1]) if side == 'back' else p
        self.out.append(Placement(name, x, self.floor, z, yaw, 'upstairs'))

    def free(self, name: str, radius: float, degrees: float, yaw: float, *, y: float = 0.0) -> None:
        x, z = _at(radius, math.radians(degrees))
        self.out.append(Placement(name, x, self.floor + y, z, yaw, 'upstairs'))

    def toward_axis(self, name: str, radius: float, degrees: float, *, turn: float = 0.0, y: float = 0.0) -> None:
        """``name`` at ``radius`` and ``degrees`` with its front toward the axis, turned a further ``turn`` radians."""
        self.free(name, radius, degrees, math.radians(degrees) + math.pi + turn, y=y)


def _family(plan: TavernPlan) -> list[Placement]:
    """Torvald's and Mirelle's room: the big bed in the bay, the boy's trundle and toys against the partition, the thief's corner, the map table and shelves, the stove, herbs and laundry."""
    room = _Room(plan, 0)
    # the wall in order from the stone around the hidden door to the bay: the angles leave a hand's breadth between neighbours
    room.wall('weapon_stand', -88.9)
    room.wall('washstand', -83.3)
    room.wall('map_table', -76.5)
    room.toward_axis('candle_stand', plan.r_in - 0.45, -70.35)
    room.wall('bed_double', -63.5)
    room.wall('bookcase_curios', -54.25)
    room.wall('dish_dresser', -46.65)
    room.free('footlocker', plan.r_in - 2.65, -63.5, math.radians(-63.5) + math.pi)
    # against the partition toward the front of the house: the boy's bed, and the dressing table
    room.partition('trundle_bed', 1, 6.3, side='side')
    room.partition('dressing_table', 1, 4.0)
    # the thief's corner, herbs and laundry along the other partition
    room.partition('rogue_corner', 0, 3.9)
    room.partition('herb_stand', 0, 5.5)
    room.partition('laundry_line', 0, 7.3)
    # the stove against the stack, the chair and the cat by it
    stack_x, stack_z = _at(STACK_FACE[0] + 0.48, STACK_FACE[1])
    room.out.append(Placement('stove_small', stack_x, room.floor, stack_z, STACK_FACE[1], 'upstairs'))
    room.toward_axis('armchair', 4.7, -63.0, turn=0.45)
    room.free('cat_basket', 3.7, -73.0, 0.3)
    # rugs laid over one another, the toys on the top one
    room.free('rug_woven', 7.0, -63.5, math.radians(-63.5) + math.pi, y=0.002)
    room.free('rug_braided', 5.6, -60.0, 0.0, y=0.026)
    room.free('rug_rag', 6.2, -51.5, math.radians(-51.5) + 0.5, y=0.05)
    room.free('toys_heap', 5.5, -49.5, 0.6, y=0.07)
    return room.out


def _guest(plan: TavernPlan, k: int) -> list[Placement]:
    """A private guest room: the fine bed, a chair, a chest, a washstand and a rug, clear of the arrow slits and the stair."""
    room = _Room(plan, k)
    mid = math.degrees(wrap((room.start + room.end) / 2.0))
    bed = {1: 22.0, 2: 66.0}.get(k, mid)
    wash, chair = {1: (-12.0, 8.0), 2: (11.0, 10.0)}.get(k, (-10.0, 13.0))
    room.wall('bed_fine', bed)
    room.wall('washstand', bed + wash)
    room.toward_axis('candle_stand', plan.r_in - 0.8, bed - 7.2)
    room.toward_axis('chest', plan.r_in - 3.4, bed, turn=math.pi)
    room.toward_axis('armchair', plan.r_in - 2.9, bed + chair, turn=0.6)
    room.free('rug_woven', plan.r_in - 3.0, bed + 4.0, math.radians(bed), y=0.002)
    return room.out


def _staff(plan: TavernPlan) -> list[Placement]:
    """The room at the head of the stair in the wall: two cots for the barmaids, linen chests, a stack of spare crockery, and the door of the stair kept clear."""
    room = _Room(plan, 4)
    room.wall('bed_plain', -169.0)
    room.wall('bed_plain', -113.0)
    room.wall('chest', -161.0)
    room.wall('washstand', -146.0)
    room.free('rug_hide', plan.r_in - 3.0, -160.0, math.radians(-160.0), y=0.002)
    room.free('bowls_stack', plan.r_in - 0.45, -161.0, 0.0, y=0.55)
    room.free('tankards', plan.r_in - 0.45, -164.0, 0.0, y=0.55)
    room.toward_axis('candle_stand', plan.r_in - 0.8, -140.0)
    return room.out


def stable_placements() -> list[Placement]:
    """The sleeping loft's furniture and the washing trough below it, in the tavern's frame; they stand in the open, outside the tower's zones."""
    from openglcontext_towns.heroes.stable import LOFT
    sx, sz = STABLE_AT
    out = [Placement(name, sx + x, LOFT + RAISED.get(name, 0.0), sz + z, yaw, 'outside') for name, x, z, yaw in LOFT_PIECES]
    return out + [Placement(name, sx + x, 0.0, sz + z, yaw, 'outside') for name, x, z, yaw in GROUND_PIECES]


def room_placements(plan: TavernPlan) -> list[Placement]:
    """The furnishings of every upper room, by role, and of the stable's sleeping loft."""
    out: list[Placement] = stable_placements()
    for k, role in enumerate(ROOM_ROLES):
        if role == 'family':
            out += _family(plan)
        elif role == 'guest':
            out += _guest(plan, k)
        else:
            out += _staff(plan)
    return out


def room_lamps(plan: TavernPlan) -> list[Lamp]:
    """The lights of the upper rooms: one candle for each, a stove's glow and a lantern for the family's, and a candle on the staff room's chest."""
    out: list[Lamp] = []
    for k in range(len(ROOM_ROLES)):
        start, end = room_span(plan, k)
        mid = (start + end) / 2.0
        x, z = _at(plan.r_in - 3.5, mid)
        out.append(Lamp('room-%d' % k, x, plan.upper_floor + 2.0, z, CANDLE, 10.0, 8.0, 'upstairs'))
    x, z = _at(3.2, math.radians(-67.0))
    out.append(Lamp('family-stove', x, plan.upper_floor + 0.5, z, (1.0, 0.5, 0.22), 9.0, 4.5, 'upstairs'))
    x, z = _at(plan.r_in - 2.0, math.radians(-52.0))
    out.append(Lamp('family-lantern', x, plan.upper_floor + 1.6, z, CANDLE, 8.0, 6.0, 'upstairs'))
    for name, x, y, z in LOFT_LAMPS:
        out.append(Lamp(name, STABLE_AT[0] + x, y, STABLE_AT[1] + z, CANDLE, 9.0, 6.0, 'outside'))
    for route in plan.secret_routes:
        out.append(Lamp('secret-%s-landing' % route.name, route.corner[0], plan.upper_floor + 1.5, route.corner[1], CANDLE, 3.0, 3.0, 'upstairs'))
        x, z = route.axis[0] + 0.55 * math.sin(route.shaft), route.axis[1] + 0.55 * math.cos(route.shaft)
        out.append(Lamp('secret-%s-stair' % route.name, x, 2.6, z, CANDLE, 3.0, 3.0, 'upstairs'))
    return out
