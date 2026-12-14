"""Where each piece of furniture in the nunnery stands, as data: a model's name, a position, a turn and the room, derived from the :class:`~openglcontext_towns.heroes.cathedral.nunnery_plan.NunneryPlan`.

The layout is a list of :class:`~openglcontext_towns.heroes.cathedral.assembly.Placement` records with no mesh, so the rules (everything inside its
room, nothing overlapping, nothing floating, every route kept clear) are tested as arithmetic. Positions are in the range's frame. A piece
is turned by ``yaw`` radians about +y: its front (+z) faces north at 0, east at pi/2, south at pi and west at -pi/2. A piece against a wall has its back to the wall.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from openglcontext_towns.heroes.cathedral.assembly import Placement
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, HANGING_LAMPS, UPPER, NunneryPlan
from openglcontext_towns.heroes.cathedral.pieces import CATHEDRAL_PIECES, register_pieces
from openglcontext_towns.heroes.furnishings_base import FURNISHINGS
from openglcontext_towns.heroes.shop.plan import Block

__all__ = ['nunnery_layout', 'piece_size', 'footprint', 'WALL_PIECES', 'HANGING_PIECES', 'SURFACE_HEIGHT', 'MISSING', 'solid_blocks', 'rotated', 'RECESS_PIECES', 'RUG_LIFT']

#: Pieces that hang on a wall at a height above the floor.
WALL_PIECES = frozenset({'nun_peg_rail', 'nun_cell_shelf', 'nun_niche', 'tapestry_meadow', 'tapestry_hunt', 'shelf_jars', 'sconce', 'wall_torch'})
#: Pieces that hang from the ceiling by their tops.
HANGING_PIECES = frozenset({'nun_hanging_lamp', 'nun_hanging_herbs'})
#: Pieces that stand in a hearth's recess, on its floor, beyond the room's east wall.
RECESS_PIECES = frozenset({'nun_hearth_fire', 'stew_crane'})
#: Pieces whose models a different part of the site provides and that may not exist yet.
MISSING: tuple[str, ...] = ()
#: The height of the top of each piece that things stand on.
SURFACE_HEIGHT = {'nun_niche': 0.5, 'nun_long_table': 0.775, 'chest': 0.55, 'nun_abbess_desk': 0.76, 'nun_altar': 1.0}
#: How far a rug lies above the floor, so that its top clears the boards.
RUG_LIFT = 0.012
#: The half-turns a piece faces: toward each of the four walls.
NORTH, EAST, SOUTH, WEST = 0.0, math.pi / 2.0, math.pi, -math.pi / 2.0


def piece_size(name: str) -> tuple[float, float, float]:
    """The ``(width, height, depth)`` of the piece ``name``, from this site's registry or the general furnishings."""
    register_pieces()
    if name in CATHEDRAL_PIECES:
        return CATHEDRAL_PIECES[name].size
    return FURNISHINGS[name].size


def rotated(dx: float, dz: float, yaw: float) -> tuple[float, float]:
    """The offset ``(dx, dz)`` of a piece's own frame turned ``yaw`` into the range's frame."""
    return (dx * math.cos(yaw) + dz * math.sin(yaw), -dx * math.sin(yaw) + dz * math.cos(yaw))


def footprint(p: Placement) -> tuple[float, float, float, float]:
    """The ``(x0, x1, z0, z1)`` of the rectangle a placed piece covers on the floor."""
    w, _, d = piece_size(p.name) if p.name not in MISSING else (0.5, 1.0, 0.5)
    c, s = abs(math.cos(p.yaw)), abs(math.sin(p.yaw))
    hx, hz = (w * c + d * s) / 2.0 * p.scale, (w * s + d * c) / 2.0 * p.scale
    return (p.x - hx, p.x + hx, p.z - hz, p.z + hz)


def solid_blocks(placements: Sequence[Placement], level: int, plan: NunneryPlan) -> tuple[Block, ...]:
    """The footprints of the solid pieces on ``level`` standing on the floor, as blocks for :func:`~openglcontext_towns.heroes.cathedral.nunnery_walk.floor`."""
    out = []
    for p in placements:
        if not p.solid or p.name in WALL_PIECES or p.name in HANGING_PIECES or p.name in RECESS_PIECES or abs(p.y - plan.floor_height(level)) > 0.02:
            continue
        if (UPPER if p.y > plan.floor_up - 0.1 else GROUND) != level:
            continue
        x0, x1, z0, z1 = footprint(p)
        out.append(Block(p.node, level, x0, x1, z0, z1, p.y, p.y + piece_size(p.name)[1]))
    return tuple(out)


@dataclass
class _Put:
    """Collects placements and names their nodes ``<prop>-<n>``."""

    plan: NunneryPlan
    out: list[Placement]

    def __init__(self, plan: NunneryPlan) -> None:
        self.plan = plan
        self.out = []
        self._counts: dict[str, int] = {}

    def __call__(self, name: str, x: float, z: float, yaw: float, room: str, *, y: float | None = None, solid: bool = True, scale: float = 1.0, prop: str | None = None) -> Placement:
        level = UPPER if room in self.plan.rooms() and self.plan.rooms()[room].level == UPPER else GROUND
        label = prop or name.removeprefix('nun_')
        self._counts[label] = n = self._counts.get(label, 0) + 1
        height = self.plan.floor_height(level) + (RUG_LIFT if name.startswith('rug_') else 0.0) if y is None else y
        placement = Placement(name, x, height, z, yaw, room, '%s-%d' % (label, n), solid, (('prop', label), ('room', room)), scale)
        self.out.append(placement)
        return placement

    def on(self, table: Placement, dx: float, dz: float, name: str, turn: float = 0.0, *, room: str) -> Placement:
        """``name`` standing on the top of ``table`` at the offset ``(dx, dz)`` in the table's own frame."""
        ox, oz = rotated(dx, dz, table.yaw)
        return self(name, table.x + ox, table.z + oz, table.yaw + turn, room, y=table.y + SURFACE_HEIGHT[table.name], solid=False)


def nunnery_layout(plan: NunneryPlan, *, statue: str = 'statue_goddess_small') -> list[Placement]:
    """Every piece of furniture of the range: the hall, the ground floor's rooms, the landing, the cells, the abbess's room, the sick room, the washroom, the linen store and the oratory."""
    register_pieces()
    put = _Put(plan)
    rooms = plan.rooms()
    _hall(put, plan, rooms)
    _study(put, plan, rooms)
    _library(put, plan, rooms)
    _refectory(put, plan, rooms)
    _kitchen(put, plan, rooms)
    _larder(put, plan, rooms)
    _landing(put, plan, rooms)
    _cells(put, plan, rooms)
    _abbess(put, plan, rooms)
    _sick_room(put, plan, rooms)
    _washroom(put, plan, rooms)
    _linen(put, plan, rooms)
    _oratory(put, plan, rooms, statue)
    _lamps(put, plan)
    return put.out


# ------------------------------------------------------------------ the ground floor


def _hall(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['hall']
    put('bench', -2.6, r.z1 - 0.15, SOUTH, 'hall')
    put('peg_board', r.x0 + 0.15, 19.2, EAST, 'hall')
    put('chest', r.x0 + 0.275, 15.2, EAST, 'hall')
    put('stool', -1.2, 19.8, NORTH, 'hall')
    put('bucket', 1.1, r.z1 - 0.25, NORTH, 'hall')
    put('rug_rag', -0.2, 18.0, 0.0, 'hall', solid=False)
    put('candle_stand', 1.2, 16.0, NORTH, 'hall')


def _study(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['study-hall']
    zc = 10.2
    for k, x in enumerate((-0.6, 1.9)):
        table = put('nun_long_table', x, zc, EAST, 'study-hall', prop='study_table')
        put('nun_long_bench', x - 0.65, zc, EAST, 'study-hall', prop='study_bench')
        put('nun_long_bench', x + 0.65, zc, EAST, 'study-hall', prop='study_bench')
        for dz in (-1.1, 0.1):
            put.on(table, dz, 0.0, 'nun_writing_slope', 0.0, room='study-hall')
        put.on(table, 0.9, -0.1, 'nun_writing_set', 0.3, room='study-hall')
        put.on(table, -0.5, 0.12, 'nun_candlestick', 0.0, room='study-hall')
        if k == 1:
            put.on(table, 1.2, 0.05, 'nun_book_stack', 0.2, room='study-hall')
    put('nun_library_case', 2.0, r.z1 - 0.21, SOUTH, 'study-hall')
    put('nun_library_case', 0.65, r.z1 - 0.21, SOUTH, 'study-hall')
    put('nun_library_case', 2.9, r.z0 + 0.21, NORTH, 'study-hall')
    hearth = plan.hearths()[0]
    put('nun_hearth_fire', plan.x_in + 0.55, hearth.z, WEST, 'study-hall', y=hearth.floor, solid=False, scale=0.95)
    put('chest', r.x0 + 0.275, 12.0, EAST, 'study-hall')
    put('candle_stand', -3.6, r.z0 + 0.3, NORTH, 'study-hall')
    put('candle_stand', 3.2, 8.0, NORTH, 'study-hall')


def _library(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['library']
    for x in (-1.0, 0.35, 1.7, 3.05):
        put('nun_library_case', x, r.z1 - 0.21, SOUTH, 'library')
        put('nun_library_case', x, r.z0 + 0.21, NORTH, 'library')
    put('nun_library_ladder', 1.7, r.z1 - 0.82, SOUTH, 'library')
    for z in (5.4, 0.7, -1.2):
        put('nun_reading_desk', r.x1 - 0.31, z, WEST, 'library')
    put('map_table', 0.5, 1.9, NORTH, 'library')
    put('nun_globe', 2.6, 3.0, NORTH, 'library')
    put('stool', -0.7, 1.9, NORTH, 'library')
    put('stool', 1.7, 1.1, NORTH, 'library')
    put('rug_woven', 0.4, 1.9, EAST, 'library', solid=False)
    put('candle_stand', -3.3, 5.8, NORTH, 'library')
    put('candle_stand', -3.3, -2.6, NORTH, 'library')
    put('bench', r.x0 + 0.15, 4.7, EAST, 'library')


def _refectory(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['refectory']
    for x in (0.4, 2.6):
        for zc in (-6.4, -9.8):
            table = put('nun_long_table', x, zc, EAST, 'refectory', prop='refectory_table')
            put('nun_long_bench', x - 0.65, zc, EAST, 'refectory', prop='refectory_bench')
            put('nun_long_bench', x + 0.65, zc, EAST, 'refectory', prop='refectory_bench')
            put.on(table, -0.9, 0.0, 'nun_candlestick', 0.0, room='refectory')
            put.on(table, 0.5, 0.0, 'nun_candlestick', 0.0, room='refectory')
    put('nun_lectern', 1.5, r.z1 - 0.5, SOUTH, 'refectory')
    put('washstand', r.x0 + 0.21, -4.6, EAST, 'refectory')
    put('candle_stand', -3.3, r.z0 + 0.3, NORTH, 'refectory')
    put('bucket', r.x0 + 0.2, -11.1, NORTH, 'refectory')


def _kitchen(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['kitchen']
    hearth = plan.hearths()[1]
    put('nun_hearth_fire', plan.x_in + 0.6, hearth.z, WEST, 'kitchen', y=hearth.floor, solid=False, scale=1.25)
    put('stew_crane', plan.x_in + 0.55, hearth.z, WEST, 'kitchen', y=hearth.floor, solid=False)
    put('prep_table', 0.3, -13.8, NORTH, 'kitchen')
    put('nun_bread_oven', 2.6, r.z1 - 0.62, SOUTH, 'kitchen')
    put('dish_dresser', 0.0, r.z0 + 0.26, NORTH, 'kitchen')
    put('nun_water_barrel', r.x0 + 0.4, r.z1 - 0.4, NORTH, 'kitchen')
    put('bucket', r.x0 + 0.25, -15.2, NORTH, 'kitchen')
    put('kindling_basket', 3.5, -15.0, NORTH, 'kitchen')
    put('stool', -1.0, -14.9, NORTH, 'kitchen')
    put('stool', 1.6, -15.0, NORTH, 'kitchen')
    put('nun_hanging_herbs', 0.3, -12.6, NORTH, 'kitchen', y=plan.ground_clear - 0.12, solid=False)
    put('rug_rag', -0.9, -13.2, 0.0, 'kitchen', solid=False)


def _larder(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['larder']
    put('nun_larder_shelves', 1.3, r.z0 + 0.26, NORTH, 'larder')
    put('nun_larder_shelves', 2.95, r.z0 + 0.26, NORTH, 'larder')
    put('barrel_big', 3.3, r.z1 - 0.5, NORTH, 'larder')
    put('nun_hanging_herbs', 0.0, r.z0 + 1.2, NORTH, 'larder', y=plan.ground_clear - 0.12, solid=False)
    put('bucket', 0.9, r.z1 - 0.3, NORTH, 'larder')


# ------------------------------------------------------------------ the upper floor


def _landing(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['landing']
    table = put('nun_long_table', -1.0, 19.3, NORTH, 'landing', prop='scriptorium_table')
    put('nun_long_bench', -1.0, 18.55, SOUTH, 'landing', prop='scriptorium_bench')
    put('nun_long_bench', -1.0, 20.0, NORTH, 'landing', prop='scriptorium_bench')
    put.on(table, -0.9, 0.0, 'nun_writing_slope', 0.0, room='landing')
    put.on(table, 0.1, 0.0, 'nun_writing_slope', 0.0, room='landing')
    put.on(table, 1.1, -0.1, 'nun_writing_set', 0.2, room='landing')
    put.on(table, -0.4, 0.15, 'nun_candlestick', 0.0, room='landing')
    put('chest', r.x0 + 0.275, 14.4, EAST, 'landing')
    put('candle_stand', -3.2, 16.4, NORTH, 'landing')
    put('bench', r.x0 + 0.15, 17.0, EAST, 'landing')


def _cells(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    for side, sign in (('w', -1.0), ('e', 1.0)):
        toward = EAST if sign < 0 else WEST
        for k in range(1, plan.cells_per_side + 1):
            name = 'cell-%s%d' % (side, k)
            r = rooms[name]
            outer = sign * plan.x_in
            put('nun_cot', outer - sign * 0.97, r.z0 + 0.5, toward, name)
            chest = put('chest', outer - sign * 0.56, r.z1 - 0.28, SOUTH, name)
            put('nun_candlestick', chest.x, chest.z, 0.0, name, y=plan.floor_up + SURFACE_HEIGHT['chest'], solid=False)
            put('nun_prayer_stool', outer - sign * 2.4, r.z1 - 0.3, toward, name)
            put('nun_peg_rail', outer - sign * 2.2, r.z1 - 0.07, SOUTH, name, y=plan.floor_up + 1.55)
            put('nun_cell_shelf', outer - sign * 0.11, r.z0 + 0.6, toward, name, y=plan.floor_up + 1.55)


def _abbess(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['abbess']
    put('nun_abbess_bed', -2.45, r.z0 + 1.1, NORTH, 'abbess')
    desk = put('nun_abbess_desk', r.x0 + 0.35, -3.6, EAST, 'abbess')
    ox, oz = rotated(0.25, 0.1, desk.yaw)
    put('nun_candlestick', desk.x + ox, desk.z + oz, 0.0, 'abbess', y=plan.floor_up + SURFACE_HEIGHT['nun_abbess_desk'], solid=False)
    ox, oz = rotated(-0.25, 0.18, desk.yaw)
    put('nun_writing_set', desk.x + ox, desk.z + oz, desk.yaw + 0.3, 'abbess', y=plan.floor_up + SURFACE_HEIGHT['nun_abbess_desk'], solid=False)
    put('footlocker', -2.45, r.z0 + 2.7, NORTH, 'abbess')
    put('nun_cell_shelf', r.x0 + 0.11, -1.4, EAST, 'abbess', y=plan.floor_up + 1.5)
    put('rug_woven', -2.2, -1.8, EAST, 'abbess', solid=False)
    put('tapestry_meadow', r.x1 - 0.08, -5.3, WEST, 'abbess', y=plan.floor_up + 0.9, solid=False)
    put('nun_prayer_stool', r.x1 - 0.5, 0.0, WEST, 'abbess')


def _sick_room(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['sick-room']
    for z in (-7.5, -10.5):
        put('nun_cot', r.x0 + 0.97, z, EAST, 'sick-room')
    put('washstand', r.x0 + 0.21, -9.0, EAST, 'sick-room')
    put('chest', r.x1 - 0.275, -11.4, WEST, 'sick-room')
    put('stool', r.x1 - 0.5, -7.0, NORTH, 'sick-room')
    put('bucket', r.x1 - 0.3, -12.3, NORTH, 'sick-room')
    put('nun_peg_rail', -2.4, r.z1 - 0.07, SOUTH, 'sick-room', y=plan.floor_up + 1.55)


def _washroom(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['washroom']
    put('nun_wash_trough', plan.x_in - 0.31, -1.25, WEST, 'washroom')
    put('nun_wash_trough', plan.x_in - 0.31, -4.25, WEST, 'washroom')
    put('bench', r.x0 + 0.15, -4.3, EAST, 'washroom')
    put('nun_bucket_rack', 2.0, r.z1 - 0.2, SOUTH, 'washroom')
    put('washstand', 2.0, r.z0 + 0.21, NORTH, 'washroom')
    put('bucket', 2.9, r.z0 + 0.35, NORTH, 'washroom')
    put('stool', 1.35, -1.3, NORTH, 'washroom')


def _linen(put: _Put, plan: NunneryPlan, rooms: dict) -> None:
    r = rooms['linen-store']
    put('nun_linen_shelves', 2.4, r.z1 - 0.26, SOUTH, 'linen-store')
    put('nun_linen_shelves', 2.4, r.z0 + 0.26, NORTH, 'linen-store')
    put('nun_linen_shelves', plan.x_in - 0.26, -7.7, WEST, 'linen-store')
    put('chest', r.x0 + 0.275, -10.9, EAST, 'linen-store')
    put('bucket', 1.5, -11.9, NORTH, 'linen-store')


def _oratory(put: _Put, plan: NunneryPlan, rooms: dict, statue: str) -> None:
    r = rooms['oratory']
    put('nun_altar', 0.0, r.z0 + 0.32, NORTH, 'oratory')
    put('nun_niche', 0.0, r.z0 + 0.15, NORTH, 'oratory', y=plan.floor_up + 1.25, solid=False)
    put(statue, 0.0, r.z0 + 0.15, NORTH, 'oratory', y=plan.floor_up + 1.25 + 0.5, solid=False)
    for x in (-1.5, 1.5):
        for z in (-17.2, -15.4):
            put('nun_kneeler', x, z, NORTH, 'oratory')
    put('bench', plan.x_in - 0.15, -16.0, WEST, 'oratory')
    put('bench', r.x0 + 0.15, -16.0, EAST, 'oratory')
    put('candle_stand', -1.55, r.z0 + 0.35, NORTH, 'oratory')
    put('candle_stand', 1.55, r.z0 + 0.35, NORTH, 'oratory')


def _room_at(plan: NunneryPlan, level: int, x: float, z: float) -> str:
    """The name of the room of ``level`` that holds ``(x, z)``."""
    return next(name for name, r in plan.rooms().items() if r.level == level and r.x0 <= x <= r.x1 and r.z0 <= z <= r.z1)


def _lamps(put: _Put, plan: NunneryPlan) -> None:
    """A hanging oil lamp for each light that is one: its flame at the light's height, its top at the beams."""
    for lamp in plan.lanterns():
        if lamp.name in HANGING_LAMPS:
            put('nun_hanging_lamp', lamp.x, lamp.z, 0.0, _room_at(plan, lamp.level, lamp.x, lamp.z), y=lamp.y + 0.67, solid=False, prop='lamp')
