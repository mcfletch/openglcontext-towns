"""The furnisher: rules for each kind of room, placing the library's furnishings on a floor plan.

:func:`furnish` gives the same house the same furniture every time. The moves, and the rules every piece keeps, are those of
:class:`~opengl_towns.townhouse.furnisher.Furnisher`; a trade's ground floor is furnished by
:mod:`~opengl_towns.townhouse.traderooms` and a tavern's by :mod:`~opengl_towns.townhouse.taverns`.
"""
from __future__ import annotations

import math

from opengl_towns.biography import BuildingSpec
from opengl_towns.townhouse.floorplan import FloorPlan, Room
from opengl_towns.townhouse.footprints import footprint, size_of
from opengl_towns.townhouse.furnisher import CANDLE, FIRE, INWARD, Furnished, Furnisher, Placement
from opengl_towns.townhouse.walkgrid import WalkGrid

__all__ = ['furnish', 'furnished_grid', 'Furnished', 'Placement']


def _centre(room: Room, dx: float = 0.0, dz: float = 0.0) -> tuple[float, float]:
    x, z = room.rect.centre
    return x + dx, z + dz


# -- the rooms --------------------------------------------------------------------------------


def _hearth_gear(f: Furnisher, room: Room) -> None:
    """The iron in the fireplace, the fire's light, and what stands beside it."""
    hearth = f.plan.hearth
    if hearth is None or not hearth.rect.overlaps(room.rect):
        return
    floor = f.floors[room.storey].storey.floor
    nx, _, yaw = INWARD[hearth.side]
    wall = hearth.rect.x0 if hearth.side == 'L' else hearth.rect.x1
    if room.storey == 0:
        back = min(0.7, (hearth.width - 0.55) / 1.5)
        f.add(Placement('fireback', wall + nx * 0.092, floor + 0.07, hearth.z, yaw, room.id, back, 'hearth'))
        dogs = min(0.66, (hearth.width - 0.6) / 1.3)
        f.add(Placement('firedogs', wall + nx * (0.16 + 0.29 * dogs), floor + 0.07, hearth.z, yaw, room.id, dogs, 'hearth'))
        f.light(room, wall + nx * (hearth.depth - 0.12), floor + 0.55, hearth.z, FIRE, 11.0, 6.5)
    beside = (hearth.side,)
    if room.storey == 0:
        f.against(room, 'log_stack', beside, where='middle')
        f.against(room, 'fire_irons', beside, where='middle')


def _table(f: Furnisher, room: Room, near: tuple[float, float], *, long: bool) -> Placement | None:
    """A table with its seats: a trestle and benches where there is room, a round table and stools where there is less."""
    wide = room.rect.width >= room.rect.depth
    turns = (0.0, math.pi / 2) if wide else (math.pi / 2, 0.0)
    if long:
        table = f.open(room, 'trestle_table', near, turns, around=0.45)
        if table is not None:
            for side in (-1, 1):
                f.beside(table, room, 'bench', 0.0, side * 0.62, 0.0, 0.9)
            return table
    table = f.open(room, 'round_table', near, around=0.35) or f.open(room, 'round_table', near)
    if table is not None:
        for angle in (0.3, 2.5, 4.4):
            f.at(room, 'stool', table.x + math.cos(angle) * 0.72, table.z + math.sin(angle) * 0.72, angle)
    return table


def _lay(f: Furnisher, room: Room, table: Placement) -> None:
    """Bread, plates and drink on a table, and a candle."""
    if table.name == 'trestle_table':
        f.top(table, 'bread_board', -0.55, 0.02, 0.785, 0.2)
        f.top(table, 'trenchers', 0.2, 0.12, 0.785)
        f.top(table, 'tankards', 0.75, -0.05, 0.785, -0.4)
        f.candle_on(table, room, -0.1, -0.18, 0.785)
    else:
        f.top(table, 'tankards', 0.14, 0.1, 0.742, 0.8)
        f.candle_on(table, room, -0.18, -0.12, 0.742)


def _kitchen(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    f.against(room, 'dish_dresser', where='corner')
    table = _table(f, room, _centre(room, -0.4, 0.1), long=room.rect.area >= 15.0)
    if table is not None:
        _lay(f, room, table)
    work = f.against(room, 'prep_table', where='middle')
    if work is not None:
        f.top(work, 'bread_basket', 0.35, 0.0, 0.9)
    hearth = f.plan.hearth
    if hearth is not None and hearth.rect.overlaps(room.rect) and room.storey == 0:
        nx, _, _ = INWARD[hearth.side]
        front = hearth.rect.x1 if hearth.side == 'L' else hearth.rect.x0
        for dz in (hearth.width / 2 + 0.35, -hearth.width / 2 - 0.35):
            x, z = front + nx * 0.55, hearth.z + dz
            # turned toward the fire
            if f.at(room, 'armchair', x, z, math.atan2(hearth.rect.centre[0] - x, hearth.z - z)) is not None:
                break
        f.rug(room, 'rug_rag', front + nx * 0.75, hearth.z, math.pi / 2)
    f.against(room, 'barrel_big')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)
    f.wall_candle(room)


def _hall(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    f.rug(room, 'rug_woven', *_centre(room))
    table = _table(f, room, _centre(room), long=room.rect.area >= 13.0)
    if table is not None:
        _lay(f, room, table)
    f.against(room, 'settle', where='middle')
    f.against(room, 'chest', where='middle')
    f.against(room, 'dish_dresser')
    f.hung(room, 'tapestry_hunt', 0.7, scale=0.65)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)
    f.wall_candle(room)


def _store(f: Furnisher, room: Room) -> None:
    f.against(room, 'cask_rack', where='middle')
    for _ in range(3):
        f.against(room, 'barrel_big')
    f.against(room, 'bottle_rack', where='middle')
    chest = f.against(room, 'chest', where='middle')
    if chest is not None:
        f.candle_on(chest, room, 0.3, 0.0, 0.57)
    f.against(room, 'keg_on_cradle')
    f.against(room, 'log_stack')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _workroom(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    bench = f.against(room, 'prep_table', where='middle')
    if bench is not None:
        f.candle_on(bench, room, 0.55, -0.1, 0.9)
        f.beside(bench, room, 'stool', -0.2, 0.75)
    f.against(room, 'washing_trough', where='middle')
    f.against(room, 'chest', where='middle')
    f.against(room, 'barrel_big')
    f.against(room, 'barrel_big')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _shop(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    # a counter across the room, goods on it, and shelves of stock behind
    counter = f.open(room, 'trestle_table', _centre(room, 0.0, -0.2), (0.0, math.pi / 2), around=0.2) \
        or f.open(room, 'prep_table', _centre(room), (0.0, math.pi / 2))
    if counter is not None:
        height = 0.785 if counter.name == 'trestle_table' else 0.9
        f.top(counter, 'bread_basket', -0.6, 0.0, height)
        f.top(counter, 'bread_basket', -0.1, 0.05, height, 0.7)
        f.candle_on(counter, room, 0.6, 0.0, height)
        f.beside(counter, room, 'stool', 0.2, -0.75)
    f.against(room, 'dish_dresser', where='middle')
    f.against(room, 'bookcase_curios', where='middle', scale=0.9)
    f.against(room, 'bottle_rack')
    f.against(room, 'barrel_big')
    f.against(room, 'barrel_big')
    f.against(room, 'chest')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)
    f.wall_candle(room)


def _solar(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    x, z = _centre(room, -0.2, 0.3)
    f.rug(room, 'rug_woven', x, z, 0.0 if room.rect.width >= room.rect.depth else math.pi / 2)
    table = f.open(room, 'round_table', (x, z), around=0.4) or f.open(room, 'round_table', (x, z))
    if table is not None:
        f.candle_on(table, room, 0.0, 0.0, 0.742)
        f.top(table, 'tankards', 0.2, 0.15, 0.742, 1.9)
        for angle in (math.pi, 0.0):
            cx, cz = table.x + math.cos(angle) * 0.9, table.z + math.sin(angle) * 0.9
            f.at(room, 'armchair', cx, cz, math.atan2(table.x - cx, table.z - cz))
    f.against(room, 'bookcase_curios', where='middle', scale=0.9)
    f.against(room, 'settle', where='middle')
    f.against(room, 'chest')
    stand = f.against(room, 'candle_stand')
    if stand is not None:
        f.light(room, stand.x, stand.y + 1.62, stand.z, CANDLE, 5.0, 6.0)
    if f.spec.kind == 'merchant':
        f.against(room, 'map_table', where='middle')
    else:
        f.against(room, 'dish_dresser')
    for name in ('tapestry_hunt', 'tapestry_arms'):
        f.hung(room, name, 0.7, scale=0.62)
    f.wall_candle(room)
    f.wall_candle(room)
    f.wall_candle(room)


def _bedchamber(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    rich = f.spec.kind in ('merchant', 'inn', 'civic')
    bed = None
    for name in (('bed_fine',) if rich else ()) + ('bed_double', 'bed_plain', 'trundle_bed', 'pallet_straw'):
        bed = f.against(room, name)
        if bed is not None:
            break
    if bed is not None:
        x0, x1, _, z1, _ = size_of(bed.name)
        chest = f.beside(bed, room, 'chest', 0.0, z1 + 0.36) or f.against(room, 'chest', where='middle')
        if chest is not None:
            f.candle_on(chest, room, 0.3, 0.0, 0.57)
        for side in (x1 + 0.6, x0 - 0.6):
            c, s = math.cos(bed.yaw), math.sin(bed.yaw)
            if f.rug(room, 'rug_rag', bed.x + side * c + 0.2 * s, bed.z - side * s + 0.2 * c, bed.yaw + math.pi / 2):
                break
        f.beside(bed, room, 'boots_pair', x1 + 0.2, 0.55) or f.beside(bed, room, 'boots_pair', x0 - 0.2, 0.55)
    f.against(room, 'washstand', where='middle')
    if room.rect.area > 12.0:
        f.against(room, 'bed_plain') or f.against(room, 'trundle_bed')
        f.against(room, 'dressing_table', where='middle')
    else:
        f.against(room, 'footlocker')
    f.against(room, 'stool')
    f.hung(room, 'tapestry_meadow', 0.75, scale=0.55)
    f.hung(room, 'tapestry_arms', 0.75, scale=0.55)
    f.wall_candle(room)
    f.wall_candle(room)


def _garret(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    bed = f.against(room, 'trundle_bed') or f.against(room, 'pallet_straw')
    f.against(room, 'pallet_straw')
    locker = f.against(room, 'footlocker', where='middle')
    if locker is not None:
        f.candle_on(locker, room, 0.25, 0.0, 0.575)
    if bed is not None:
        f.rug(room, 'rug_rag', *_centre(room))
    f.against(room, 'chest', where='middle')
    f.against(room, 'barrel_big')
    f.against(room, 'barrel_big')
    f.against(room, 'stool')
    f.against(room, 'bucket')
    f.against(room, 'cask_rack', where='middle')
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _landing(f: Furnisher, room: Room) -> None:
    _hearth_gear(f, room)
    chest = f.against(room, 'chest', where='middle')
    if chest is not None:
        f.candle_on(chest, room, 0.25, 0.0, 0.57)
    f.against(room, 'bench', where='middle', scale=0.8)
    f.against(room, 'barrel_big')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'tapestry_arms', 0.75, scale=0.55)
    f.wall_candle(room)


_ROOMS = {'kitchen': _kitchen, 'hall': _hall, 'store': _store, 'workroom': _workroom, 'shop': _shop, 'solar': _solar,
          'bedchamber': _bedchamber, 'garret': _garret, 'landing': _landing}


def furnished_grid(plan: FloorPlan, furnished: Furnished, storey: int) -> WalkGrid:
    """A storey's floor with the plan and the furniture blocked."""
    grid = plan.grid(storey)
    ids = {r.id for r in plan.rooms_on(storey)}
    for p in furnished.placements:
        if p.solid and p.room in ids:
            grid.block(footprint(p.name, p.x, p.z, p.yaw, p.scale))
    return grid


def furnish(spec: BuildingSpec, plan: FloorPlan, seed: int) -> Furnished:
    """The furniture and lights of every room of ``plan``."""
    f = Furnisher(plan, spec, seed)
    for room in plan.rooms:
        _ROOMS[room.kind](f, room)
        f.daylight(room)
        if not any(light.room == room.id for light in f.lights):
            x, z = room.rect.centre
            storey = plan.shell.storeys[room.storey]
            f.light(room, x, storey.floor + 1.8, z, CANDLE, 3.0, 5.0)
    return Furnished(tuple(f.placements), tuple(f.lights))
