"""Where everything in the shopkeeper's workshop stands, as data: the bookcases along the walls, the bed corner, the tables and what lies on them, the cages, the summoning circle, the drapes and the lanterns.

The layout is a list of :class:`Placement` records derived from the :class:`~opengl_towns.heroes.shop.plan.ShopPlan` with no mesh, so the rules (everything
inside the room, nothing overlapping, the stair, the hatch, the chimney breast and the ways to the windows, the bed and the circle kept clear, every table
within reach) are tested as arithmetic. Each item is its own placement and its own node; items of one kind share one model.

Positions are in the building's frame (the origin on the front wall line at ground level, +z toward the street), ``y`` measured from the ground. ``yaw`` is the turn
about +y that takes a model's front (+z) to ``(sin yaw, cos yaw)``.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from opengl_towns.heroes.furnishings_workshop import WORKSHOP
from opengl_towns.heroes.furnishings_workshop_bounds import BOUNDS
from opengl_towns.heroes.furnishings_workshop_cases import LOW_WIDTH, TALL_WIDTHS, VARIANTS, case_name
from opengl_towns.heroes.furnishings_workshop_hangings import (
    DRAPE_HALF,
    DRAPE_WALL,
    LANTERN_COLOURS,
    LANTERN_CORE,
    drape_name,
    lantern_name,
)
from opengl_towns.heroes.shop.plan import Block, ShopPlan

__all__ = ['Placement', 'Lamp', 'Hint', 'WORKSHOP_HINTS', 'workshop_layout', 'workshop_lamps', 'footprint', 'footprint_block', 'drape_blocks', 'TABLE_TOPS', 'SHELF_TOP', 'ROOM']

#: The room every placement of this module belongs to.
ROOM = 'workshop'
#: The height of the working surface of each table above the floor.
TABLE_TOPS = {'ws_table_long': 0.86, 'ws_table_mid': 0.8, 'ws_table_side': 0.84, 'ws_table_round': 0.78}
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


class _Namer:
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
    """The axis-aligned box of the piece's footprint as a :class:`~opengl_towns.heroes.shop.plan.Block`, from the floor to the top of the model."""
    pts = footprint(p)
    xs, zs = [q[0] for q in pts], [q[1] for q in pts]
    return Block(p.node or p.name, level, min(xs), max(xs), min(zs), max(zs), p.y + BOUNDS[p.name][1], p.y + BOUNDS[p.name][4])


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


def _table_point(table: Placement, u: float, v: float) -> tuple[float, float]:
    c, s = math.cos(table.yaw), math.sin(table.yaw)
    return table.x + u * c + v * s, table.z - u * s + v * c


def _put(out: list[Placement], namer: _Namer, name: str, x: float, y: float, z: float, yaw: float = 0.0, *, solid: bool = True, support: str = '') -> Placement:
    p = Placement(name, x, y, z, yaw, ROOM, namer(name), solid, support)
    out.append(p)
    return p


def _on(out: list[Placement], namer: _Namer, table: Placement, floor: float, name: str, u: float, v: float, yaw: float = 0.0, lift: float = 0.0) -> Placement:
    """``name`` standing on ``table`` at ``(u, v)`` along and across it, turned ``yaw`` from the table's own turn."""
    x, z = _table_point(table, u, v)
    return _put(out, namer, name, x, floor + TABLE_TOPS[table.name] + lift, z, table.yaw + yaw, solid=False, support=table.node)


def _under(out: list[Placement], namer: _Namer, table: Placement, floor: float, name: str, u: float, v: float, yaw: float = 0.0) -> Placement:
    """``name`` standing on the low shelf under ``table`` at ``(u, v)``."""
    x, z = _table_point(table, u, v)
    return _put(out, namer, name, x, floor + SHELF_TOP, z, table.yaw + yaw, solid=False, support=table.node)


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


def _bed_corner(plan: ShopPlan, out: list[Placement], namer: _Namer, floor: float) -> None:
    """The unmade bed along the left wall with the dresser at its head, the washstand at its foot, the rug and the clutter on the floor beside it."""
    xl, rear = plan.inner_left, plan.inner_rear
    _put(out, namer, 'ws_bed', xl - BOUNDS['ws_bed'][0], floor, rear - BOUNDS['ws_bed'][2], 0.0)
    _put(out, namer, 'ws_rug_worn', xl + 1.28, floor, rear + 1.95, 0.12, solid=False)
    dresser = _put(out, namer, 'ws_dresser', xl + 1.55, floor, rear - BOUNDS['ws_dresser'][2], 0.0)
    _put(out, namer, 'ws_instruments', dresser.x - 0.2, floor + 1.04, dresser.z - 0.02, 0.05, solid=False, support=dresser.node)
    washstand = _put(out, namer, 'ws_washstand', xl - BOUNDS['ws_washstand'][2], floor, rear + 2.56, math.pi / 2)
    _put(out, namer, 'ws_mirror_wall', xl, floor + MIRROR_HEIGHT, washstand.z, math.pi / 2, solid=False)
    _put(out, namer, 'ws_pillow', xl + 1.28, floor + 0.012, rear + 1.2, math.pi / 2, solid=False)
    _put(out, namer, 'ws_cups', xl + 1.9, floor, rear + 1.0, 0.0, solid=False)
    _put(out, namer, 'ws_bowl_stew', xl + 1.65, floor, rear + 1.4, 0.0, solid=False)
    _put(out, namer, 'ws_chamber_pot', xl + 2.05, floor, rear + 1.6, 0.5, solid=False)
    _put(out, namer, 'ws_boot', xl + 1.4, floor + 0.012, rear + 2.05, math.pi, solid=False)
    _put(out, namer, 'ws_boot', xl + 1.95, floor + 0.012, rear + 2.05, 0.0, solid=False)
    _put(out, namer, 'ws_plate_bone', xl + 1.3, floor, rear + 2.6, 0.3, solid=False)
    _put(out, namer, 'ws_loaf_half', xl + 1.78, floor, rear + 2.55, 0.0, solid=False)
    _put(out, namer, 'ws_book_stack', xl + 0.7, floor, rear + 9.8, 0.0, solid=False)


def _tables(out: list[Placement], namer: _Namer, floor: float) -> None:
    """The five tables with their load of books, papers, apparatus, dishes and cages."""
    long_ = _put(out, namer, 'ws_table_long', -1.3, floor, -2.15)
    round_ = _put(out, namer, 'ws_table_round', 0.55, floor, -2.05)
    mid = _put(out, namer, 'ws_table_mid', 0.3, floor, -7.85)
    side_a = _put(out, namer, 'ws_table_side', -2.2, floor, -6.5, math.pi / 2)
    side_b = _put(out, namer, 'ws_table_side', 2.3, floor, -4.9, math.pi / 2)
    # the long bench: three cages along its back, the books, ledgers and papers in front
    for name, u, v, yaw in (('ws_cage_rats', -0.9, -0.22, 0.0), ('ws_cage_toads', -0.32, -0.25, 0.0), ('ws_cage_spider', 0.22, -0.22, 0.0), ('ws_book_open_runes', 0.72, -0.25, 0.0),
                            ('ws_candle_cluster', 1.05, -0.25, 0.0), ('ws_book_chained', -0.88, 0.2, 0.0), ('ws_ledger_pair', -0.12, 0.22, 0.05), ('ws_papers', 0.57, 0.2, 0.0),
                            ('ws_inkwell', 0.95, 0.25, 0.0)):
        _on(out, namer, long_, floor, name, u, v, yaw)
    _under(out, namer, long_, floor, 'ws_pot_crusted', -0.55, 0.0, 0.3)
    # the round table: the crystal and a star chart, an apple core and the cutlery
    for name, u, v, yaw in (('ws_crystal', 0.0, 0.05, 0.0), ('ws_book_open_stars', 0.0, -0.29, 0.1), ('ws_apple_core', 0.27, 0.15, 0.0), ('ws_skull_candles', -0.28, 0.1, 0.3),
                            ('ws_cutlery', -0.02, 0.29, 0.0)):
        _on(out, namer, round_, floor, name, u, v, yaw)
    # the work table: the still, the flasks, the mortar and the hourglass
    for name, u, v, yaw in (('ws_alembic', -0.3, 0.0, 0.0), ('ws_flask_rack', 0.2, -0.13, 0.0), ('ws_mortar', 0.4, 0.16, 0.0), ('ws_hourglass', 0.0, 0.18, 0.0)):
        _on(out, namer, mid, floor, name, u, v, yaw)
    # the left side table: the raven, a loaf, a plate of cheese and the anatomy book
    for name, u, v, yaw in (('ws_cage_raven', -0.45, 0.0, 0.0), ('ws_drawing_street', -0.02, 0.0, math.pi / 2), ('ws_armillary', 0.4, 0.0, 0.0)):
        _on(out, namer, side_a, floor, name, u, v, yaw)
    # the right side table: the snake and the orrery
    for name, u, v, yaw in (('ws_cage_snake', -0.42, 0.0, 0.0), ('ws_coil', -0.07, 0.0, 0.0), ('ws_orrery', 0.37, 0.0, 0.0)):
        _on(out, namer, side_b, floor, name, u, v, yaw)


def _low_cases(placed: dict[str, Placement], out: list[Placement], namer: _Namer, floor: float) -> None:
    """The tops of the low cases under the front windows: the tank, the two jars and the eyeball in its cage."""
    tops = {'front-low-0-0': (('ws_tank_tentacle', -0.17, 0.0, 0.0), ('ws_book_open_anatomy', 0.27, 0.0, 0.2)),
            'front-low-1-0': (('ws_jar_jelly', -0.3, 0.0, 0.0), ('ws_jar_named', -0.08, 0.0, 0.5), ('ws_fruit_flies', 0.26, 0.0, 0.3)),
            'front-low-2-0': (('ws_cage_eyeball', -0.22, 0.0, math.pi), ('ws_scale', 0.24, 0.0, math.pi))}
    for case_name_, items in tops.items():
        case = placed[case_name_]
        for name, u, v, yaw in items:
            x = case.x + u
            _put(out, namer, name, x, floor + LOW_TOP, case.z + v - 0.0, case.yaw + yaw, solid=False, support=case.node)


def _circle(plan: ShopPlan, out: list[Placement], namer: _Namer, floor: float) -> None:
    """The decal and what lies on it: a bowl at the centre, a ring of candles round it, a candle at each point of the star, a knife and a sealed jar; the chair at its edge."""
    cx, cz, _radius = plan.circle
    _put(out, namer, 'ws_circle', cx, floor, cz, 0.0, solid=False)
    _put(out, namer, 'ws_ritual_bowl', cx, floor + 0.004, cz, 0.0, solid=False)
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.3
        _put(out, namer, 'ws_candle_ritual', cx + 0.42 * math.cos(a), floor + 0.004, cz + 0.42 * math.sin(a), 0.0, solid=False)
    for k in range(5):
        a = -math.pi / 2 + 2 * math.pi * k / 5
        _put(out, namer, 'ws_candle_ritual', cx + 0.93 * math.cos(a), floor + 0.004, cz + 0.93 * math.sin(a), 0.0, solid=False)
    _put(out, namer, 'ws_ritual_knife', cx + 0.3, floor + 0.004, cz - 0.7, 0.9, solid=False)
    _put(out, namer, 'ws_jar_sealed', cx + 0.72, floor + 0.004, cz + 0.45, 0.0, solid=False)
    chair_x, chair_z = cx - 0.6, cz - 1.9
    _put(out, namer, 'ws_chair_strapped', chair_x, floor, chair_z, math.atan2(cx - chair_x, cz - chair_z))


def _hangings(plan: ShopPlan, out: list[Placement], namer: _Namer, floor: float) -> None:
    """The cages and lanterns on chains from the beams, the drapes at the windows and the tall mirror turned to the wall."""
    ceiling = floor + plan.workshop_clear
    for name, x, z in (('ws_cage_imp', -1.15, -2.15), ('ws_cage_bats', 0.55, -2.05), ('ws_cage_bats', 0.3, -7.85)):
        _put(out, namer, name, x, ceiling - BOUNDS[name][4], z, 0.0, solid=False)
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
    _put(out, namer, 'ws_mirror_tall', xr - 0.24, floor, -1.0, -math.pi / 2)


def _colour_distance(name: str, rgb: tuple[float, float, float]) -> float:
    from opengl_towns.heroes.library_workshop import GLOW_COLOURS
    return float(sum((a - b) ** 2 for a, b in zip(GLOW_COLOURS[name], rgb, strict=True)))


def workshop_layout(plan: ShopPlan | None = None) -> list[Placement]:
    """Every piece of the workshop's furnishing, drapes and lanterns, as separate placements.

    The bookcases are those of ``plan.bookcases()``, each turned to face into the room; the drapes of each window come as two nodes,
    ``drape-<window>-drawn`` and ``drape-<window>-open``, of which the ``open`` one starts shown.
    """
    plan = plan or ShopPlan()
    floor = plan.workshop_floor
    out: list[Placement] = []
    namer = _Namer()
    placed = _bookcases(plan, out)
    _bed_corner(plan, out, namer, floor)
    _tables(out, namer, floor)
    _low_cases(placed, out, namer, floor)
    _circle(plan, out, namer, floor)
    _hangings(plan, out, namer, floor)
    return out


def workshop_lamps(plan: ShopPlan | None = None) -> list[Lamp]:
    """The punctual lights of the workshop: the six hung lanterns, the fire and the glow of the circle, with the plan's colours, intensities and ranges."""
    plan = plan or ShopPlan()
    return [Lamp(lamp.name, lamp.x, lamp.y, lamp.z, lamp.colour, lamp.intensity, lamp.range) for lamp in plan.lanterns() if lamp.level == 1]
