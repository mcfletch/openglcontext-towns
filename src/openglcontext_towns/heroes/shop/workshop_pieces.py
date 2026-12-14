"""What a placement of the workshop is, and the small functions that make one: the :class:`Placement` of a piece, the :class:`Lamp` of a light, a piece's footprint and where it stands on a table, under it or on the floor.

:mod:`~openglcontext_towns.heroes.shop.workshop_layout` decides where each piece goes; this module holds what every decision is made of. Positions are in the building's frame (the origin on the front
wall line at ground level, +z toward the street), ``y`` measured from the ground. ``yaw`` is the turn about +y that takes a model's front (+z) to ``(sin yaw, cos yaw)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.heroes.furnishings_workshop import WORKSHOP
from openglcontext_towns.heroes.furnishings_workshop_bounds import BOUNDS
from openglcontext_towns.heroes.shop.plan import Block

__all__ = ['ROOM', 'TABLE_TOPS', 'SHELF_TOP', 'LOW_TOP', 'MIRROR_HEIGHT', 'Placement', 'Lamp', 'Namer', 'footprint', 'footprint_block', 'table_point', 'put', 'on', 'under']

#: The room every placement of this module belongs to.
ROOM = 'workshop'
#: The height of the working surface of each table above the floor.
TABLE_TOPS = {'ws_table_long': 0.86, 'ws_table_mid': 0.8, 'ws_table_side': 0.84, 'ws_table_round': 0.78, 'ws_table_work': 0.9}
#: The height above the floor of the low shelf under each table.
SHELF_TOP = 0.25
#: The height above the floor of the top of the low bookcases, where jars and a tank stand.
LOW_TOP = 0.85
#: The wall mirror hangs this high above the floor.
MIRROR_HEIGHT = 1.25


@dataclass(frozen=True)
class Placement:
    """One piece: the model's name, where its origin stands, the turn about +y, the node's name, what it rests on, and whether it collides.

    ``support`` is the node of the table or case a piece stands on (empty for the floor). ``shown`` is false for the drape state that starts hidden.
    """

    name: str
    x: float
    y: float
    z: float
    yaw: float = 0.0
    room: str = ROOM
    node: str = ''
    solid: bool = True
    support: str = ''
    shown: bool = True
    window: str = ''
    state: str = ''

    @property
    def kind(self) -> str:
        """What sort of thing the model is (``'table'``, ``'cage'``, ``'dish'``...), from the model's record."""
        return WORKSHOP[self.name].kind if self.name in WORKSHOP else ''

    @property
    def tags(self) -> tuple[str, ...]:
        """The model's tags."""
        return WORKSHOP[self.name].tags if self.name in WORKSHOP else ()

    def extras(self) -> dict[str, object]:
        """The ``extras`` of the piece's node: ``prop`` with the piece's name, kind and tags, ``drape`` for a drape, and ``OGLC_collides`` false for what is walked through."""
        out: dict[str, object] = {'prop': {'name': self.name.removeprefix('ws_'), 'kind': self.kind, 'tags': list(self.tags)}}
        if self.window:
            out['drape'] = {'window': self.window, 'state': self.state}
        if not self.solid:
            out['OGLC_collides'] = False
        return out


@dataclass(frozen=True)
class Lamp:
    """One punctual light: where, its colour, its intensity in candela, its range and the room it lights."""

    name: str
    x: float
    y: float
    z: float
    color: tuple[float, float, float]
    intensity: float
    range: float
    room: str = ROOM


class Namer:
    """Numbers the nodes: ``<model>-<n>`` with ``n`` counting from 1 for each model."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def __call__(self, name: str) -> str:
        n = self.counts.get(name, 0) + 1
        self.counts[name] = n
        return '%s-%d' % (name.removeprefix('ws_'), n)


def footprint(p: Placement) -> list[tuple[float, float]]:
    """The four corners of the piece's footprint on the floor, ``(x, z)``, from its model's measured extent turned by its yaw."""
    lo_x, _, lo_z, hi_x, _, hi_z = BOUNDS[p.name]
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    return [(p.x + u * c + v * s, p.z - u * s + v * c) for u, v in ((lo_x, lo_z), (hi_x, lo_z), (hi_x, hi_z), (lo_x, hi_z))]


def footprint_block(p: Placement, level: int = 1) -> Block:
    """The axis-aligned box of the piece's footprint as a :class:`~openglcontext_towns.heroes.shop.plan.Block`, from the floor to the top of the model."""
    pts = footprint(p)
    xs, zs = [q[0] for q in pts], [q[1] for q in pts]
    return Block(p.node or p.name, level, min(xs), max(xs), min(zs), max(zs), p.y + BOUNDS[p.name][1], p.y + BOUNDS[p.name][4])


def table_point(table: Placement, u: float, v: float) -> tuple[float, float]:
    """The ``(x, z)`` of the point ``u`` along and ``v`` across ``table``."""
    c, s = math.cos(table.yaw), math.sin(table.yaw)
    return table.x + u * c + v * s, table.z - u * s + v * c


def put(out: list[Placement], namer: Namer, name: str, x: float, y: float, z: float, yaw: float = 0.0, *, solid: bool = True, support: str = '') -> Placement:
    """Add the piece ``name`` at ``(x, y, z)`` to ``out`` under the next node name for its model."""
    p = Placement(name, x, y, z, yaw, ROOM, namer(name), solid, support)
    out.append(p)
    return p


def on(out: list[Placement], namer: Namer, table: Placement, floor: float, name: str, u: float, v: float, yaw: float = 0.0, lift: float = 0.0) -> Placement:
    """``name`` standing on ``table`` at ``(u, v)`` along and across it, turned ``yaw`` from the table's own turn."""
    x, z = table_point(table, u, v)
    return put(out, namer, name, x, floor + TABLE_TOPS[table.name] + lift, z, table.yaw + yaw, solid=False, support=table.node)


def under(out: list[Placement], namer: Namer, table: Placement, floor: float, name: str, u: float, v: float, yaw: float = 0.0) -> Placement:
    """``name`` standing on the low shelf under ``table`` at ``(u, v)``."""
    x, z = table_point(table, u, v)
    return put(out, namer, name, x, floor + SHELF_TOP, z, table.yaw + yaw, solid=False, support=table.node)
