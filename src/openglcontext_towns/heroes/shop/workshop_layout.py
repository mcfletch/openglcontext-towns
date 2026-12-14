"""Where everything in the shopkeeper's workshop stands, as data: the bookcases along the walls, the bed corner, the tables and what lies on them, the cages, the summoning circle, the drapes and the lanterns.

The layout is a list of :class:`Placement` records derived from the :class:`~openglcontext_towns.heroes.shop.plan.ShopPlan` with no mesh, so the rules (everything
inside the room, nothing overlapping, the stair, the hatch, the chimney breast and the ways to the windows, the bed and the circle kept clear, every table
within reach) are tested as arithmetic. Each item is its own placement and its own node; items of one kind share one model.

Positions are in the building's frame (the origin on the front wall line at ground level, +z toward the street), ``y`` measured from the ground. ``yaw`` is the turn
about +y that takes a model's front (+z) to ``(sin yaw, cos yaw)``.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from openglcontext_towns.heroes.furnishings_workshop_bounds import BOUNDS
from openglcontext_towns.heroes.furnishings_workshop_cases import LOW_WIDTH, TALL_WIDTHS, VARIANTS, case_name
from openglcontext_towns.heroes.furnishings_workshop_hangings import (
    DRAPE_HALF,
    DRAPE_WALL,
    LANTERN_COLOURS,
    LANTERN_CORE,
    drape_name,
    lantern_name,
)
from openglcontext_towns.heroes.shop.plan import Block, ShopPlan
from openglcontext_towns.heroes.shop.workshop_dressing import (
    beam_pieces,
    case_tops,
    connections,
    dressing_lamps,
    shelf_runs,
    wall_pieces,
)
from openglcontext_towns.heroes.shop.workshop_pieces import (
    LOW_TOP,
    MIRROR_HEIGHT,
    ROOM,
    SHELF_TOP,
    TABLE_TOPS,
    Lamp,
    Namer,
    Placement,
    footprint,
    footprint_block,
    on,
    put,
    under,
)

__all__ = ['Placement', 'Lamp', 'Hint', 'WORKSHOP_HINTS', 'workshop_layout', 'workshop_lamps', 'footprint', 'footprint_block', 'drape_blocks', 'TABLE_TOPS', 'SHELF_TOP', 'ROOM', 'LOW_TOP']


@dataclass(frozen=True)
class Hint:
    """A sign of the shopkeeper's other work in the workshop: a short name, the piece that shows it, and what it is."""

    name: str
    piece: str
    what: str


#: What shows the shopkeeper's other work, in the workshop. ``piece`` is a model that is placed.
WORKSHOP_HINTS: tuple[Hint, ...] = (
    Hint('two-ledgers', 'ws_ledger_pair', 'two ledgers, one with a second column of figures in a dull red ink that is not ink'),
    Hint('street-drawing', 'ws_drawing_street', 'a drawing of the shop\'s own street front with the windows and the door crossed in red and a line to a ringed rune'),
    Hint('strapped-chair', 'ws_chair_strapped', 'an armchair with leather straps on its arms, its arm ends scored with tooth marks, at the edge of the circle'),
    Hint('chained-book', 'ws_book_chained', 'a black-bound book chained to the bench'),
    Hint('named-jar', 'ws_jar_named', 'a jar of amber liquid with a lock of hair and a label bearing a townsman\'s name'),
    Hint('pink-water', 'ws_washstand', 'the water in the basin is pink with a darker thread in it'),
    Hint('wrong-candles', 'ws_candle_cluster', 'candles of black wax that burn green and violet'),
    Hint('turned-mirror', 'ws_mirror_tall', 'a door-sized mirror turned to the wall with a black cloth over one corner'),
    Hint('tidy-tray', 'ws_instruments', 'in a room of mess one tray of surgical instruments, laid out clean and exactly parallel'),
    Hint('creatures', 'ws_cage_imp', 'an imp, bats, rats, a two-headed snake and an eyeball with legs kept in cages and jars'),
)


def drape_blocks(plan: ShopPlan) -> list[Block]:
    """The cloth of each window's drapes as floor blocks: the span of the drawn cloth from the face of the bookcases (0.4 m from the wall) to the front of its folds."""
    out = []
    for d in plan.drapes():
        front = plan.opening(d.window).wall == 'front'
        wall = plan.front_inner(1) if front else plan.inner_rear
        sign = -1.0 if front else 1.0
        z0, z1 = sorted((wall + sign * 0.4, wall + sign * (DRAPE_WALL + 0.12)))
        out.append(Block('drape-' + d.window, 1, d.x - DRAPE_HALF - 0.08, d.x + DRAPE_HALF + 0.08, z0, z1, plan.workshop_floor, plan.workshop_floor + 2.4))
    return out


def _case_model(width: float, count: int, *, low: bool) -> str:
    """The bay of the nearest width, its variant the ``count``-th of that width along the walls in turn."""
    if low:
        return case_name(LOW_WIDTH, 'ab'[count % 2], True)
    nearest = min(TALL_WIDTHS, key=lambda w: abs(w / 100.0 - width))
    variants = VARIANTS[nearest]
    return case_name(nearest, variants[count % len(variants)])


def _bookcases(plan: ShopPlan, out: list[Placement]) -> dict[str, Placement]:
    placed: dict[str, Placement] = {}
    counts: Counter[tuple[bool, int]] = Counter()
    for case in plan.bookcases():
        low = case.height < 1.5
        key = (low, round(case.width * 100))
        name = _case_model(case.width, counts[key], low=low)
        counts[key] += 1
        p = Placement(name, case.x, plan.workshop_floor, case.z, case.yaw, ROOM, 'bookcase-' + case.name)
        out.append(p)
        placed[case.name] = p
    return placed


def _bed_corner(plan: ShopPlan, out: list[Placement], namer: Namer, floor: float) -> None:
    """The unmade bed along the left wall with the dresser at its head, the washstand at its foot, the rug and the clutter on the floor beside it."""
    xl, rear = plan.inner_left, plan.inner_rear
    put(out, namer, 'ws_bed', xl - BOUNDS['ws_bed'][0], floor, rear - BOUNDS['ws_bed'][2], 0.0)
    put(out, namer, 'ws_rug_worn', xl + 1.28, floor, rear + 1.95, 0.12, solid=False)
    dresser = put(out, namer, 'ws_dresser', xl + 1.55, floor, rear - BOUNDS['ws_dresser'][2], 0.0)
    put(out, namer, 'ws_instruments', dresser.x - 0.2, floor + 1.04, dresser.z - 0.02, 0.05, solid=False, support=dresser.node)
    washstand = put(out, namer, 'ws_washstand', xl - BOUNDS['ws_washstand'][2], floor, rear + 2.56, math.pi / 2)
    put(out, namer, 'ws_mirror_wall', xl, floor + MIRROR_HEIGHT, washstand.z, math.pi / 2, solid=False)
    put(out, namer, 'ws_pillow', xl + 1.28, floor + 0.012, rear + 1.2, math.pi / 2, solid=False)
    put(out, namer, 'ws_cups', xl + 1.9, floor, rear + 1.0, 0.0, solid=False)
    put(out, namer, 'ws_bowl_stew', xl + 1.65, floor, rear + 1.4, 0.0, solid=False)
    put(out, namer, 'ws_chamber_pot', xl + 2.05, floor, rear + 1.6, 0.5, solid=False)
    put(out, namer, 'ws_boot', xl + 1.4, floor + 0.012, rear + 2.05, math.pi, solid=False)
    put(out, namer, 'ws_boot', xl + 1.95, floor + 0.012, rear + 2.05, 0.0, solid=False)
    put(out, namer, 'ws_plate_bone', xl + 1.3, floor, rear + 2.6, 0.3, solid=False)
    put(out, namer, 'ws_loaf_half', xl + 1.78, floor, rear + 2.55, 0.0, solid=False)


def _tables(out: list[Placement], namer: Namer, floor: float) -> dict[str, Placement]:
    """The six tables with their load of books, papers, apparatus and creatures; returns the long bench and the middle table by name for the hoses and wires laid between pieces."""
    long_ = put(out, namer, 'ws_table_long', -1.3, floor, -2.15)
    round_ = put(out, namer, 'ws_table_round', 2.5, floor, -2.6)
    mid = put(out, namer, 'ws_table_mid', 0.3, floor, -7.85)
    side_a = put(out, namer, 'ws_table_side', -2.2, floor, -6.5, math.pi / 2)
    side_b = put(out, namer, 'ws_table_side', 2.3, floor, -4.9, math.pi / 2)
    work = put(out, namer, 'ws_table_work', 2.32, floor, -6.65, -math.pi / 2)
    # the long bench: a still, an hourglass and a crystal wired to a globe along its back; the books, ledgers and papers along its front; scrolls and an ink spill between
    for name, u, v, yaw in (('ws_still_copper', -0.84, -0.28, 0.0), ('ws_hourglass', -0.25, -0.29, 0.0), ('ws_crystal_cradle', 0.37, -0.28, 0.4),
                            ('ws_smoke_globe', 0.85, -0.28, 0.0),
                            ('ws_book_chained', -0.95, 0.25, 0.0), ('ws_papers_pile_b', -0.52, 0.27, 0.0), ('ws_ledger_pair', 0.1, 0.25, 0.05), ('ws_drawing_street', 0.8, 0.23, 0.0),
                            ('ws_inkwell', 1.1, 0.35, 0.0), ('ws_candle_cluster', -0.7, 0.0, 0.0), ('ws_scroll_loose_a', -0.25, 0.0, 0.1), ('ws_candle_stubs', 0.5, 0.0, 0.0)):
        on(out, namer, long_, floor, name, u, v, yaw)
    under(out, namer, long_, floor, 'ws_pot_crusted', -0.55, 0.0, 0.3)
    under(out, namer, long_, floor, 'ws_cage_rats', 0.3, 0.0, 0.0)
    under(out, namer, long_, floor, 'ws_cage_toads', 0.85, 0.0, 0.0)
    # the round table: a gyroscope and a crystal, a star chart open between them and a skull bound with candles
    for name, u, v, yaw in (('ws_gyroscope', -0.24, 0.02, 0.0), ('ws_crystal', 0.24, 0.02, 0.0), ('ws_book_open_stars', 0.0, -0.29, 0.1), ('ws_skull_candles', 0.0, 0.31, 0.3)):
        on(out, namer, round_, floor, name, u, v, yaw)
    # the work table: a pump joined by a hose to the tank, the still and the flasks along its front
    for name, u, v, yaw in (('ws_pump_rig', -0.19, -0.1, 0.0), ('ws_tank_tentacle', 0.42, -0.1, 0.0), ('ws_alembic', -0.3, 0.2, 0.0), ('ws_flask_rack', 0.25, 0.2, 0.0), ('ws_quill_jar', 0.55, 0.22, 0.0)):
        on(out, namer, mid, floor, name, u, v, yaw)
    # the left side table: a half-built clockwork man, a vice with a bone and an armillary
    for name, u, v, yaw in (('ws_vice_bone', -0.48, 0.0, 0.0), ('ws_automaton', 0.0, -0.03, 0.0), ('ws_armillary', 0.48, 0.0, 0.0)):
        on(out, namer, side_a, floor, name, u, v, yaw)
    # the right side table: four flasks over spirit burners and the orrery
    for name, u, v, yaw in (('ws_burner_rack', -0.28, 0.0, 0.0), ('ws_orrery', 0.43, 0.0, 0.0)):
        on(out, namer, side_b, floor, name, u, v, yaw)
    # the work bench: bellows, a tray of weights and the specimen jar wired to its box of dials
    for name, u, v, yaw in (('ws_bellows', -0.5, 0.0, 0.0), ('ws_weights_set', 0.0, 0.0, 0.0), ('ws_specimen_jar', 0.52, 0.0, 0.0)):
        on(out, namer, work, floor, name, u, v, yaw)
    under(out, namer, work, floor, 'ws_papers_pile_b', 0.4, 0.0, 0.0)
    under(out, namer, work, floor, 'ws_scroll_bundle', -0.3, 0.0, 0.0)
    return {'long': long_, 'mid': mid}


def _low_cases(placed: dict[str, Placement], out: list[Placement], namer: Namer, floor: float) -> None:
    """The tops of the low cases under the front windows: the tank's neighbours, two jars and a telescope aimed along the window."""
    tops = {'front-low-0-0': (('ws_book_open_anatomy', -0.28, 0.0, 0.2), ('ws_tome_cloth_flat', 0.11, 0.0, math.pi / 2), ('ws_tome_green_flat', 0.37, 0.0, math.pi / 2)),
            'front-low-1-0': (('ws_jar_jelly', -0.3, 0.0, 0.0), ('ws_jar_named', -0.08, 0.0, 0.5), ('ws_fruit_flies', 0.26, 0.0, 0.3)),
            'front-low-2-0': (('ws_telescope', 0.04, -0.02, math.pi / 2),)}
    for case_name_, items in tops.items():
        case = placed[case_name_]
        for name, u, v, yaw in items:
            put(out, namer, name, case.x + u, floor + LOW_TOP, case.z + v, case.yaw + yaw, solid=False, support=case.node)


def _circle(plan: ShopPlan, out: list[Placement], namer: Namer, floor: float) -> None:
    """The decal and what lies on it: a bowl at the centre, a ring of candles round it, a candle at each point of the star, a knife and a sealed jar; the chair at its edge."""
    cx, cz, _radius = plan.circle
    put(out, namer, 'ws_circle', cx, floor, cz, 0.0, solid=False)
    put(out, namer, 'ws_ritual_bowl', cx, floor + 0.004, cz, 0.0, solid=False)
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.3
        put(out, namer, 'ws_candle_ritual', cx + 0.42 * math.cos(a), floor + 0.004, cz + 0.42 * math.sin(a), 0.0, solid=False)
    for k in range(5):
        a = -math.pi / 2 + 2 * math.pi * k / 5
        put(out, namer, 'ws_candle_ritual', cx + 0.93 * math.cos(a), floor + 0.004, cz + 0.93 * math.sin(a), 0.0, solid=False)
    put(out, namer, 'ws_ritual_knife', cx + 0.3, floor + 0.004, cz - 0.7, 0.9, solid=False)
    put(out, namer, 'ws_jar_sealed', cx + 0.72, floor + 0.004, cz + 0.45, 0.0, solid=False)
    chair_x, chair_z = cx - 0.6, cz - 1.9
    put(out, namer, 'ws_chair_strapped', chair_x, floor, chair_z, math.atan2(cx - chair_x, cz - chair_z))


def _floor(plan: ShopPlan, out: list[Placement], namer: Namer, floor: float) -> None:
    """What stands on the floor against the walls: a tall clock with bare works, a stand of rolled charts, a bucket of scrolls and a frame of stacked cages."""
    for name, x, z, yaw in (('ws_clock_bare', 2.42, -3.35, -math.pi / 2), ('ws_chart_stand', 2.25, -3.95, 0.0), ('ws_scroll_bucket', -2.2, -4.9, 0.0), ('ws_cages_stack', plan.inner_left + 0.75, -1.2, 0.0)):
        put(out, namer, name, x, floor, z, yaw)


def _hangings(plan: ShopPlan, out: list[Placement], namer: Namer, floor: float) -> None:
    """The cages and lanterns on chains from the beams, the drapes at the windows and the tall mirror turned to the wall."""
    ceiling = floor + plan.workshop_clear
    for name, x, z in (('ws_cage_imp', -1.15, -2.15), ('ws_cage_bats', 0.55, -2.05), ('ws_cage_bats', 0.3, -7.85)):
        put(out, namer, name, x, ceiling - BOUNDS[name][4], z, 0.0, solid=False)
    for lamp in plan.lanterns():
        if lamp.level != 1 or not lamp.name.startswith('workshop-') or lamp.name.endswith('fire'):
            continue
        colour = min(LANTERN_COLOURS, key=lambda c: _colour_distance(c, lamp.colour))
        p = Placement(lantern_name(colour), lamp.x, lamp.y - LANTERN_CORE, lamp.z, 0.0, ROOM, 'lantern-' + lamp.name, False)
        out.append(p)
    for d in plan.drapes():
        o = plan.opening(d.window)
        front = o.wall == 'front'
        z = plan.front_inner(1) - DRAPE_WALL if front else plan.inner_rear + DRAPE_WALL
        colour = 'wine' if front else 'midnight'
        yaw = math.pi if front else 0.0
        for state in ('drawn', 'open'):
            out.append(Placement(drape_name(colour, state), d.x, floor, z, yaw, ROOM, 'drape-%s-%s' % (d.window, state), False, '', state == 'open', d.window, state))
    xr = plan.inner_right
    put(out, namer, 'ws_mirror_tall', xr - 0.24, floor, -0.84, -math.pi / 2)


def _colour_distance(name: str, rgb: tuple[float, float, float]) -> float:
    from openglcontext_towns.heroes.library_workshop import GLOW_COLOURS
    return float(sum((a - b) ** 2 for a, b in zip(GLOW_COLOURS[name], rgb, strict=True)))


def workshop_layout(plan: ShopPlan | None = None) -> list[Placement]:
    """Every piece of the workshop's furnishing, drapes and lanterns, as separate placements.

    The bookcases are those of ``plan.bookcases()``, each turned to face into the room, with a run of books on every shelf and things on the tall ones' tops; the drapes of each window come as two nodes,
    ``drape-<window>-drawn`` and ``drape-<window>-open``, of which the ``open`` one starts shown.
    """
    plan = plan or ShopPlan()
    floor = plan.workshop_floor
    out: list[Placement] = []
    namer = Namer()
    placed = _bookcases(plan, out)
    _bed_corner(plan, out, namer, floor)
    tables = _tables(out, namer, floor)
    _low_cases(placed, out, namer, floor)
    _circle(plan, out, namer, floor)
    _hangings(plan, out, namer, floor)
    _floor(plan, out, namer, floor)
    shelf_runs(plan, placed, out, namer)
    case_tops(plan, placed, out, namer)
    wall_pieces(plan, placed, out, namer)
    beam_pieces(plan, out, namer)
    connections(out, namer, tables, floor)
    return out


def workshop_lamps(plan: ShopPlan | None = None) -> list[Lamp]:
    """The punctual lights of the workshop: the six hung lanterns, the fire and the glow of the circle with the plan's colours, intensities and ranges, then one for each strong glow in the apparatus."""
    plan = plan or ShopPlan()
    return [Lamp(lamp.name, lamp.x, lamp.y, lamp.z, lamp.colour, lamp.intensity, lamp.range) for lamp in plan.lanterns() if lamp.level == 1] + dressing_lamps(workshop_layout(plan))
