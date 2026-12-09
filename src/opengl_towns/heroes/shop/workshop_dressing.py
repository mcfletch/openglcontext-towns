"""What clutters the workshop, as data: the books on every shelf, what stands on top of the bookcases, charts pinned to the walls and notes to the ends of the cases, cords of charts and dried creatures hung from the beams, the hoses and wires between the apparatus, and the extra lights the strongest glows add.

:func:`shelf_runs` puts a run of books (:mod:`~opengl_towns.heroes.furnishings_workshop_books`) in each opening of each bay from the heights :func:`~opengl_towns.heroes.furnishings_workshop_cases.shelf_boards`
gives. Pieces on a case top keep clear of the joists above them (:func:`joist_free`). A wall piece's origin is on the wall at its bottom edge, its front into the room.
"""
from __future__ import annotations

import math

from opengl_towns.heroes.furnishings_workshop_books import (
    SHELF_CLEARS,
    SHELF_STYLES,
    SHELF_WIDTHS,
    shelf_name,
)
from opengl_towns.heroes.furnishings_workshop_bounds import BOUNDS
from opengl_towns.heroes.furnishings_workshop_cases import LOW_WIDTH, TALL, shelf_boards
from opengl_towns.heroes.furnishings_workshop_spans import hose_name, wire_name
from opengl_towns.heroes.shop.plan import ShopPlan
from opengl_towns.heroes.shop.timbers import ceiling_timbers
from opengl_towns.heroes.shop.workshop_pieces import TABLE_TOPS, Lamp, Namer, Placement, put, table_point

__all__ = ['shelf_runs', 'case_tops', 'wall_pieces', 'beam_pieces', 'connections', 'dressing_lamps', 'joist_free', 'WALL_FACING', 'GLOW_LAMPS']

#: The turn that takes a wall piece's front (+z) into the room, for the left, right, rear and front walls.
WALL_FACING = {'left': math.pi / 2, 'right': -math.pi / 2, 'rear': 0.0, 'front': math.pi}
#: The strong glows that add a light of their own: the model, the colour, its intensity in candela, its range in metres and where the light is, as (along, up, across) the model.
GLOW_LAMPS: tuple[tuple[str, str, tuple[float, float, float], float, float, tuple[float, float, float]], ...] = (
    ('ws_still_copper', 'still-green', (0.4, 1.0, 0.5), 3.5, 2.6, (0.27, 0.2, 0.15)),
    ('ws_tesla_coil', 'coil-violet', (0.6, 0.3, 1.0), 3.5, 2.8, (0.0, 0.5, 0.1)),
    ('ws_specimen_jar', 'jar-amber', (1.0, 0.7, 0.3), 3.0, 2.4, (-0.14, 0.3, 0.2)),
    ('ws_runestone', 'rune-orange', (1.0, 0.5, 0.15), 3.0, 2.4, (0.0, 0.3, 0.2)),
)


def joist_free(plan: ShopPlan, z: float, half: float, height: float) -> bool:
    """Whether something ``height`` metres tall standing on a tall case, ``half`` metres either side of ``z``, clears the timbers of the workshop's ceiling.

    The joists and trimmers cross above the cases at 0.18 m over their tops; anything lower than that clears them anywhere.
    """
    if height <= 0.17:
        return True
    for t in ceiling_timbers(plan.inner_left, plan.inner_right, plan.inner_rear, plan.front_inner(1), spacing=1.15, hole=plan.hatches['attic'], stack=plan.breast, summer=True):
        if t.kind != 'summer' and abs(z - t.a[1]) < t.width / 2 + half:
            return False
    return True


def _nearest(values: tuple[int, ...], target: float) -> int:
    return min(values, key=lambda v: abs(v - target))


def _local(p: Placement, u: float, v: float) -> tuple[float, float]:
    """The ``(x, z)`` of the point ``u`` along and ``v`` across ``p``'s own frame."""
    return table_point(p, u, v)


def shelf_runs(plan: ShopPlan, bays: dict[str, Placement], out: list[Placement], namer: Namer) -> None:
    """A run of books in each opening of each bay, standing on its shelf, of the width and clear height of the opening; a width with two styles alternates them, and the clear heights of a bay differ from one opening to the next."""
    floor = plan.workshop_floor
    for index, case in enumerate(plan.bookcases()):
        bay = bays[case.name]
        low = case.height < 1.5
        variant = bay.name[-1]
        inner_cm = (LOW_WIDTH if low else round(case.width * 100)) - 5.6
        width_cm = _nearest(SHELF_WIDTHS, inner_cm if not low else 91)
        for k, (_, surface, clear) in enumerate(shelf_boards(variant, low)):
            clear_cm = _nearest(SHELF_CLEARS, clear * 100)
            styles = SHELF_STYLES[width_cm]
            style = styles[(index + k) % len(styles)]
            put(out, namer, shelf_name(width_cm, clear_cm, style), bay.x, floor + surface, bay.z, bay.yaw, solid=False, support=bay.node)


#: What stands on top of the tall bays, by bay name: the model and the distance along the bay from its middle. The top of a tall bay is 2.3 m up and the joists 2.48 m, so what is taller than 0.18 m
#: is placed between them.
CASE_TOPS: dict[str, tuple[tuple[str, float, float], ...]] = {
    'left-back-0': (('ws_owl_stuffed', -0.05, 0.4), ('ws_candle_stubs', 0.3, 0.0)),
    'left-back-1': (('ws_runestone', 0.0, 0.0),),
    'left-back-2': (('ws_cage_eyeball', -0.2, 0.5), ('ws_scroll_bundle', 0.25, 0.3)),
    'left-front-0': (('ws_skull_candles', -0.3, 0.3), ('ws_scroll_loose_a', 0.18, 0.0), ('ws_jar_named', 0.5, 0.0)),
    'left-front-1': (('ws_cage_spider', -0.15, -0.2), ('ws_book_stack', 0.3, 0.2)),
    'right-0': (('ws_cage_snake', 0.0, 0.0),),
    'right-1': (('ws_scroll_bundle', 0.2, 0.2), ('ws_ink_spill', -0.15, 0.0)),
    'right-2': (('ws_skull_candles', 0.0, 0.0),),
    'right-3': (('ws_cage_raven', 0.0, 0.3),),
    'right-4': (('ws_scroll_loose_a', 0.0, 0.0), ('ws_book_stack', 0.25, 0.0)),
    'rear-0': (('ws_candle_stubs', 0.0, 0.0),),
    'front-tall-1': (('ws_owl_stuffed', 0.0, math.pi), ('ws_scroll_bundle', -0.25, math.pi)),
}


def case_tops(plan: ShopPlan, bays: dict[str, Placement], out: list[Placement], namer: Namer) -> None:
    """The things on top of the tall bays, each resting on the case it is listed against."""
    floor = plan.workshop_floor
    for case in plan.bookcases():
        if case.height < 1.5:
            continue
        bay = bays[case.name]
        for name, along, turn in CASE_TOPS.get(case.name, ()):
            x, z = _local(bay, along, 0.0)
            height = BOUNDS[name][4]
            if not joist_free(plan, z, abs(BOUNDS[name][5] - BOUNDS[name][2]) / 2, height):
                continue
            put(out, namer, name, x, floor + TALL, z, bay.yaw + turn, solid=False, support=bay.node)


def wall_pieces(plan: ShopPlan, bays: dict[str, Placement], out: list[Placement], namer: Namer) -> None:
    """Charts, a board of notes and a slate pinned to the free stretches of wall, notes on the ends of the cases and a speaking tube by the stair's top."""
    floor = plan.workshop_floor
    xl, xr, zr, zf = plan.inner_left, plan.inner_right, plan.inner_rear, plan.front_inner(1)
    # (model, wall, along the wall, height above the floor): along is x on the rear wall and z on the side walls
    pieces = (
        ('ws_board_notes', 'rear', 2.15, 1.15), ('ws_speaking_tube', 'rear', 1.3, 1.05), ('ws_wall_orrery', 'rear', -2.5, 1.4), ('ws_wall_map', 'rear', -1.8, 1.5), ('ws_wall_town', 'rear', -1.05, 1.65),
        ('ws_wall_machine', 'right', -10.45, 1.3), ('ws_slate_chalk', 'right', -9.2, 1.15), ('ws_wall_sigils', 'right', -7.95, 1.6), ('ws_wall_stars', 'right', -0.7, 1.5),
        ('ws_wall_alchemy', 'left', -10.45, 1.45), ('ws_wall_anatomy', 'left', -9.85, 1.5), ('ws_wall_hand', 'left', -9.2, 1.45),
    )
    for name, wall, along, up in pieces:
        yaw = WALL_FACING[wall]
        if wall == 'rear':
            x, z = along, zr
        elif wall == 'front':
            x, z = along, zf
        elif wall == 'left':
            x, z = xl, along
        else:
            x, z = xr, along
        put(out, namer, name, x, floor + up, z, yaw, solid=False)
    # notes pinned to the exposed ends of cases: the end of each run that faces into the room, along the wall
    for name, case_name, toward, up in (('ws_notes_pinned_b', 'left-back-0', (0.0, -1.0), 1.4), ('ws_notes_pinned_a', 'right-4', (0.0, 1.0), 1.4), ('ws_notes_pinned_b', 'right-0', (0.0, -1.0), 1.5)):
        bay = bays[case_name]
        along_x = (math.cos(bay.yaw), -math.sin(bay.yaw))
        sign = 1.0 if along_x[0] * toward[0] + along_x[1] * toward[1] > 0 else -1.0
        end_x, end_z = table_point(bay, sign * BOUNDS[bay.name][3], 0.0)
        put(out, namer, name, end_x, floor + up, end_z, bay.yaw + sign * math.pi / 2, solid=False)


#: What hangs from the beams: the model, ``x`` and ``z`` (the joist's), by name.
HUNG = (
    ('ws_skeleton_hung', -0.3, -5.96), ('ws_dried_bats', -1.6, -7.08), ('ws_dried_herbs', 1.1, -3.72), ('ws_dried_fish', -1.5, -3.72), ('ws_wire_constellation', 0.9, -9.32),
    ('ws_beam_charts_a', -1.45, -1.48), ('ws_beam_charts_b', -1.9, -9.32), ('ws_beam_charts_c', 0.1, -1.48), ('ws_dried_herbs', 1.6, -7.08),
    ('ws_beam_charts_c', 1.2, -10.44), ('ws_dried_bats', -0.3, -8.2), ('ws_wire_constellation', -1.9, -4.9),
)


def beam_pieces(plan: ShopPlan, out: list[Placement], namer: Namer) -> None:
    """The dried creatures, the constellations and the cords of charts, each hung with its top on the ceiling at a joist."""
    ceiling = plan.workshop_floor + plan.workshop_clear
    for name, x, z in HUNG:
        put(out, namer, name, x, ceiling - BOUNDS[name][4], z, 0.0, solid=False)


def connections(out: list[Placement], namer: Namer, tables: dict[str, Placement], floor: float) -> None:
    """The hoses and wires laid between pieces on the tables: each model's length is chosen from :data:`HOSES` or :data:`WIRES` and its ends meet the fittings of the pieces it joins."""
    def lay(table: Placement, name: str, u: float, v: float) -> None:
        x, z = table_point(table, u, v)
        put(out, namer, name, x, floor + TABLE_TOPS[table.name], z, table.yaw, solid=False, support=table.node)

    long_, mid = tables['long'], tables['mid']
    lay(long_, wire_name(50), 0.1, -0.28)
    lay(long_, wire_name(35), 0.625, -0.28)
    lay(mid, hose_name(28), 0.14, -0.14)


def dressing_lamps(placements: list[Placement]) -> list[Lamp]:
    """The lights of the strongest glows: each is at its model's fitting, in the colour of the glow, of 3 to 3.5 candela over 2.4 to 2.8 m."""
    out = []
    for model, name, colour, intensity, light_range, (u, up, v) in GLOW_LAMPS:
        p = next(p for p in placements if p.name == model)
        x, z = _local(p, u, v)
        out.append(Lamp(name, x, p.y + up, z, colour, intensity, light_range))
    return out
