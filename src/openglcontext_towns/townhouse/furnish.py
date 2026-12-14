"""The furnisher: rules for each kind of room, placing the library's furnishings on a floor plan.

:func:`furnish` gives the same house the same furniture every time. The moves, and the rules every piece keeps, are those of
:class:`~openglcontext_towns.townhouse.furnisher.Furnisher`; a trade's ground floor is furnished by
:mod:`~openglcontext_towns.townhouse.traderooms` and a tavern's by :mod:`~openglcontext_towns.townhouse.taverns`.
"""
from __future__ import annotations

import math
from dataclasses import replace

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.townhouse.floorplan import FloorPlan, Room
from openglcontext_towns.townhouse.footprints import footprint, size_of
from openglcontext_towns.townhouse.furnisher import CANDLE, INWARD, Furnished, Furnisher, Light, Placement
from openglcontext_towns.townhouse.shell import Wing
from openglcontext_towns.townhouse.taverns import inn_recipe, lodging_recipe, tavern_recipe
from openglcontext_towns.townhouse.traderooms import furnish_trade, recipe_for
from openglcontext_towns.townhouse.walkgrid import WalkGrid

__all__ = ['furnish', 'furnished_grid', 'wing_furnished', 'Furnished', 'Placement']

#: The floor, in square metres, that a walker can reach in a room of a cross wing once it is furnished: a margin over the 0.8 the survey asks.
LEAST_REACH = 0.95


def _centre(room: Room, dx: float = 0.0, dz: float = 0.0) -> tuple[float, float]:
    x, z = room.rect.centre
    return x + dx, z + dz


# -- the rooms --------------------------------------------------------------------------------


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
    f.hearth_gear(room)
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
    f.hearth_gear(room)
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
    chest = f.against(room, 'chest', where='middle')
    if chest is not None:
        f.candle_on(chest, room, 0.3, 0.0, 0.57)
    for _ in range(2):
        f.against(room, 'barrel_big')
    f.against(room, 'bottle_rack', where='middle')
    f.against(room, 'keg_on_cradle')
    f.against(room, 'log_stack')
    f.against(room, 'cask_rack', where='middle')
    f.against(room, 'barrel_big')
    f.against(room, 'bucket')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'shelf_jars', 1.3)
    f.wall_candle(room)


def _workroom(f: Furnisher, room: Room) -> None:
    f.hearth_gear(room)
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
    f.hearth_gear(room)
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
    f.hearth_gear(room)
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
    f.hearth_gear(room)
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
    f.hearth_gear(room)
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
    f.hearth_gear(room)
    chest = f.against(room, 'chest', where='middle')
    if chest is not None:
        f.candle_on(chest, room, 0.25, 0.0, 0.57)
    f.against(room, 'bench', where='middle', scale=0.8)
    f.against(room, 'barrel_big')
    f.hung(room, 'shelf_jars', 1.3)
    f.hung(room, 'tapestry_arms', 0.75, scale=0.55)
    f.wall_candle(room)


def _passage(f: Furnisher, room: Room) -> None:
    """A carriage passage stays clear."""


_ROOMS = {'kitchen': _kitchen, 'hall': _hall, 'store': _store, 'workroom': _workroom, 'shop': _shop, 'solar': _solar,
          'bedchamber': _bedchamber, 'garret': _garret, 'landing': _landing, 'landlord': _solar, 'gallery': _landing,
          'passage': _passage}


def furnished_grid(plan: FloorPlan, furnished: Furnished, storey: int) -> WalkGrid:
    """A storey's floor with the plan and the furniture blocked."""
    grid = plan.grid(storey)
    ids = {r.id for r in plan.rooms_on(storey)}
    for p in furnished.placements:
        if p.solid and p.room in ids:
            grid.block(footprint(p.name, p.x, p.z, p.yaw, p.scale))
    return grid


def furnish(spec: BuildingSpec, plan: FloorPlan, seed: int) -> Furnished:
    """The furniture and lights of every room of ``plan``, those of a cross wing's rooms in the main block's coordinates."""
    furnished = _furnish_rooms(spec, plan, seed)
    wing = plan.shell.annex
    if wing is None or plan.wing is None:
        return furnished
    inside = _roomy(plan.wing, _furnish_rooms(replace(spec, id=f'{spec.id}-wing'), plan.wing, seed, plain=True))
    storeys = {r.id: r.storey for r in plan.wing.rooms}
    placements = tuple(_moved(p, storeys[p.room], wing) for p in inside.placements)
    lights = tuple(_lit(light, storeys[light.room], wing) for light in inside.lights)
    return replace(furnished, placements=(*furnished.placements, *placements), lights=(*furnished.lights, *lights))


def _roomy(plan: FloorPlan, furnished: Furnished) -> Furnished:
    """``furnished`` with the last floor pieces of a room of ``plan`` taken out while a walker can reach less than :data:`LEAST_REACH` of its floor.

    A piece that stood on a piece taken out goes with it.
    """
    placements = list(furnished.placements)
    for storey in plan.shell.storeys:
        for room in plan.rooms_on(storey.index):
            while furnished_grid(plan, replace(furnished, placements=tuple(placements)), storey.index).reach(
                    plan.entry(storey.index)).area(room.rect) < LEAST_REACH:
                floor = [k for k, p in enumerate(placements) if p.room == room.id and p.solid]
                if not floor:
                    break
                gone = placements.pop(floor[-1])
                under = footprint(gone.name, gone.x, gone.z, gone.yaw, gone.scale)
                placements = [p for p in placements if not (p.room == room.id and p.how == 'top' and under.contains(p.x, p.z))]
    return replace(furnished, placements=tuple(placements))


def wing_furnished(plan: FloorPlan, furnished: Furnished) -> Furnished:
    """What ``furnished`` holds in the rooms of the wing of ``plan``, in the wing's own coordinates, as :func:`furnish` made it."""
    wing = plan.shell.annex
    if wing is None or plan.wing is None:
        return Furnished((), ())
    storeys = {r.id: r.storey for r in plan.wing.rooms}
    found = []
    for p in furnished.placements:
        name = p.room.removeprefix('wing-')
        if name != p.room and name in storeys:
            x, z = wing.inverse(storeys[name], p.x, p.z)
            found.append(replace(p, x=x, z=z, yaw=p.yaw - math.pi, room=name))
    return Furnished(tuple(found), ())


def _moved(p: Placement, storey: int, wing: Wing) -> Placement:
    """``p``, a furnishing of the wing's on ``storey``, in the main block's coordinates."""
    x, z = wing.point(storey, p.x, p.z)
    return replace(p, x=x, z=z, yaw=p.yaw + math.pi, room=f'wing-{p.room}')


def _lit(light: Light, storey: int, wing: Wing) -> Light:
    x, z = wing.point(storey, light.x, light.z)
    return replace(light, x=x, z=z, room=f'wing-{light.room}')


def _furnish_rooms(spec: BuildingSpec, plan: FloorPlan, seed: int, *, plain: bool = False) -> Furnished:
    """The furniture of ``plan``'s rooms; ``plain`` is for rooms that belong to no trade or inn."""
    f = Furnisher(plan, spec, seed)
    recipe = None if plain else recipe_for(spec) or tavern_recipe(spec)
    lodging = None if plain else lodging_recipe(spec)
    ground = plan.rooms_on(0)
    taken = False
    tags: tuple[tuple[str, Placement], ...] = ()
    for room in plan.rooms:
        inn = inn_recipe(room.kind) if spec.kind == 'inn' and not plain else None
        if inn is not None:
            found, got = furnish_trade(f, [room], inn)
            if room.kind == 'taproom':
                taken, tags = found, got
        elif lodging is not None and room.kind in ('bedchamber', 'garret'):
            furnish_trade(f, [room], lodging)
        elif recipe is None or room.storey > 0:
            _ROOMS[room.kind](f, room)
        elif room is ground[0]:
            taken, tags = furnish_trade(f, ground, recipe)
        f.daylight(room)
        if not any(light.room == room.id for light in f.lights):
            x, z = room.rect.centre
            storey = plan.shell.storeys[room.storey]
            f.light(room, x, storey.floor + 1.8, z, CANDLE, 3.0, 5.0)
    return Furnished(tuple(f.placements), tuple(f.lights), taken, tags)
