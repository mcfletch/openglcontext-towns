"""The ground floor of a trade: a shop front at the street and a workshop behind, furnished from a table of what each trade wants.

A :class:`Recipe` lists, for one trade, the :class:`Want` of each piece in the order it is placed: the piece, the move that
places it and the part of the floor it belongs to. :func:`recipe_for` picks the recipe of a house's trade and
:func:`furnish_trade` fills the ground rooms from it, through the moves and rules of
:class:`~openglcontext_towns.townhouse.furnisher.Furnisher`. A want that finds no place is left out, so a small shop has fewer props
than a large one and the plan stays walkable.

Moves:

* ``hearth`` - stands where the fireplace is, in its place: a forge or an oven. The house's fireplace is then not drawn.
* ``wall`` - flush to a wall, on the sides the want prefers; with a ``base`` and ``offsets``, as near the place that offset names
  as it goes.
* ``window`` - against the front wall at its shop opening with its front to the street, so that goods on it show outside.
* ``beside`` - at a given offset from a piece already placed, in that piece's frame.
* ``open`` - free-standing near the middle of its part of the floor, with room to walk round it.
* ``top`` - on a piece already placed.
* ``hung`` - on a wall at height ``hang``, as near its ``base`` as it goes.
* ``above`` - hung from the ceiling over its ``base``.

Parts of the floor: ``front`` is the strip along the street wall of the room a walker enters, ``work`` the rest of it or the other
room, ``any`` both. A piece that finds no place in its own part is tried in the rest of the floor.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.heroes.furnishings import FURNISHINGS
from openglcontext_towns.heroes.trades import TRADE_PIECES
from openglcontext_towns.heroes.trades.goods import scatter_goods
from openglcontext_towns.heroes.trades.kit import TOP_MARGIN, TRADES, Surface
from openglcontext_towns.heroes.trades.kit import surfaces as trade_surfaces
from openglcontext_towns.rng import Stream
from openglcontext_towns.townhouse.floorplan import Room
from openglcontext_towns.townhouse.footprints import footprint
from openglcontext_towns.townhouse.furnisher import CANDLE, FIRE, INWARD, Furnisher, Placement
from openglcontext_towns.townhouse.rect import Rect

__all__ = ['Want', 'Recipe', 'RECIPES', 'recipe_for', 'furnish_trade', 'lay_goods', 'zones', 'floor_material', 'wall', 'window', 'hearth',
           'beside', 'along', 'standing', 'on_top', 'QUARTER']

#: The depth of the shop front's strip, as a part of the room's depth, and its least and greatest depth in metres.
FRONT_SHARE, FRONT_LEAST, FRONT_MOST = 0.42, 1.5, 2.1

QUARTER = math.pi / 2

#: The tags of the pieces a customer is served at, and how deep before one the floor a customer stands on is, in metres.
SERVING = ('counter', 'bar')
SERVE = 1.6

#: How near a tagged piece a walker must be able to stand, in metres.
USE = 0.8

#: How many people a piece seats.
SEATS = {'bench': 2, 'stool': 1}

#: How many places a table with seats is tried at, and how far apart those places are, in metres.
GROUP_TRIES, GROUP_APART = 16, 0.4

#: A flat top of a counter or a table is dressed with goods this thickly unless the want says otherwise.
DENSITY = 0.4


@dataclass(frozen=True)
class Want:
    """One piece a trade's ground floor asks for, how it is placed and what it carries.

    ``pieces`` are alternatives, tried in order; ``scales`` shrinks the piece where it does not fit at full size. ``sides`` are
    the walls a ``wall`` piece tries, in order: ``chimney``, ``back``, ``front``, ``side`` (left and right), ``bar`` (the wall of the piece tagged ``bar``) or
    ``any``.
    ``offsets`` are the ``(dx, dz)`` or ``(dx, dz, turn)`` places of a ``beside``, ``top`` or ``wall`` piece in its base's frame, ``clear``
    the floor kept open before the piece, ``around`` the floor kept open all round an ``open`` piece. ``stock`` lays the trade's
    goods on every top of the piece; ``glow`` is ``(dx, y, dz, candela, reach)`` of a fire in the piece's frame; ``lamp`` is
    ``(dx, dz)`` of a candle on its top. ``gaps`` are the metres of floor left between a ``wall`` piece and the wall, the first that fits; ``hang`` is the height of a ``hung`` piece's lowest point;
    ``loose`` lets a ``beside`` piece stand anywhere near its base where its offsets do not fit; ``whole`` False lets
    the piece cut off a pocket of floor, which a forge or an oven standing at the chimney may have to.

    ``group`` are the wants that belong to this piece, placed straight after it: the benches and the tankards of a table. A want
    with a ``group`` and ``seats`` is tried at one place after another until its group seats at least ``seats`` people, a bench
    counting two; where no place does, it stands where it first fits with what fits round it. ``stand`` is the ``(dx, dz)`` place
    in a tagged piece's frame, at the piece's scale, where a walker uses it; the floor nearest that place stays reachable, so seats
    round a table leave its end open. Without it the place nearest the piece's middle is kept.
    """

    pieces: tuple[str, ...]
    place: str = 'wall'
    zone: str = 'any'
    sides: tuple[str, ...] = ('back', 'side')
    where: str = 'corner'
    base: str = ''
    tag: str = ''
    turn: float = 0.0
    offsets: tuple[tuple[float, ...], ...] = ()
    clear: float = 0.0
    around: float = 0.0
    scales: tuple[float, ...] = (1.0,)
    count: int = 1
    stock: bool = False
    arrangement: str = 'scatter'
    density: float = DENSITY
    glow: tuple[float, float, float, float, float] | None = None
    lamp: tuple[float, float] | None = None
    loose: bool = False
    whole: bool = True
    gaps: tuple[float, ...] = (0.0,)
    hang: float = 1.3
    group: tuple[Want, ...] = ()
    seats: int = 0
    stand: tuple[float, float] | None = None


@dataclass(frozen=True)
class Recipe:
    """What one trade's ground floor holds, in the order it is placed, and the floor it is laid with."""

    trade: str
    wants: tuple[Want, ...]
    #: The material of the ground floor's boards or flags; empty for the house's own flagstones.
    floor: str = ''
    #: The tags of the pieces the trade is worked at, the first the shop has: the forge, the oven, the kiln; empty where there is none.
    work: str | tuple[str, ...] = ''


def wall(*pieces: str, **kw: object) -> Want:
    return Want(pieces, 'wall', **kw)  # type: ignore[arg-type]  # keyword arguments are the Want's own fields


def along(base: str, *pieces: str, offsets: tuple[tuple[float, ...], ...], **kw: object) -> Want:
    """A wall piece as near ``base`` as the offsets say, on the base's own wall."""
    kw.setdefault('sides', ('chimney', 'back', 'side'))
    return Want(pieces, 'wall', base=base, offsets=offsets, **kw)  # type: ignore[arg-type]


def window(*pieces: str, **kw: object) -> Want:
    kw.setdefault('zone', 'front')
    kw.setdefault('stock', True)
    kw.setdefault('tag', 'counter')
    kw.setdefault('lamp', (0.6, 0.0))
    kw.setdefault('scales', (1.0, 0.8, 0.65))
    return Want(pieces, 'window', **kw)  # type: ignore[arg-type]


def hearth(*pieces: str, **kw: object) -> Want:
    kw.setdefault('sides', ('chimney', 'back', 'side'))
    kw.setdefault('whole', False)
    return Want(pieces, 'hearth', **kw)  # type: ignore[arg-type]


def beside(base: str, *pieces: str, offsets: tuple[tuple[float, ...], ...], **kw: object) -> Want:
    return Want(pieces, 'beside', base=base, offsets=offsets, **kw)  # type: ignore[arg-type]


def standing(*pieces: str, **kw: object) -> Want:
    return Want(pieces, 'open', **kw)  # type: ignore[arg-type]


def on_top(base: str, *pieces: str, offsets: tuple[tuple[float, ...], ...]) -> Want:
    return Want(pieces, 'top', base=base, offsets=offsets)


_TILL = on_top('counter', 'shop_till', offsets=((0.5, 0.0), (-0.5, 0.0), (0.0, 0.0)))

SMITHY = Recipe('smithy', (
    hearth('smithy_forge', scales=(1.0, 0.9, 0.8), clear=0.6, tag='forge', glow=(0.0, 0.95, 0.15, 14.0, 7.0)),
    window('shop_counter_long', 'shop_counter'),
    _TILL,
    beside('forge', 'smithy_anvil', tag='anvil', loose=True,
            offsets=((0.0, 1.5), (0.0, 1.35), (0.0, 1.2), (0.45, 1.4), (-0.45, 1.4), (0.0, 1.05), (-0.9, 1.3), (0.9, 1.3),
                     (-1.3, 1.2), (1.3, 1.2))),
    along('forge', 'smithy_bellows', scales=(1.0, 0.85), sides=('chimney',), offsets=((-1.8, 0.0, -QUARTER), (1.8, 0.0, QUARTER))),
    beside('anvil', 'smithy_trough', offsets=((1.2, 0.0), (-1.2, 0.0), (1.1, -0.3), (-1.1, -0.3))),
    wall('smithy_bench', zone='work', sides=('back', 'side')),
    wall('smithy_coal_bin', zone='work', sides=('chimney', 'back', 'side')),
    wall('smithy_tool_rack', zone='work', sides=('back', 'side')),
    wall('smithy_hung_goods', zone='front', sides=('side', 'back'), stock=False),
    wall('smithy_chest', zone='front', sides=('side', 'back')),
    wall('smithy_grindstone', zone='work', sides=('back', 'side')),
    wall('smithy_bar_rack', zone='work', sides=('back', 'side')),
    wall('smithy_nail_barrel', zone='work', sides=('back', 'side')),
), floor='dirt_dark', work='forge')

BAKERY = Recipe('bakery', (
    hearth('bakery_oven', scales=(1.0, 0.85, 0.72), clear=1.0, tag='oven', glow=(0.0, 0.95, 0.55, 12.0, 7.0)),
    window('bakery_counter', 'shop_counter_long', 'shop_counter'),
    _TILL,
    along('oven', 'bakery_woodstack', offsets=((-2.0, 0.0), (2.0, 0.0))),
    wall('bakery_trough', zone='work', sides=('back', 'side'), tag='trough'),
    wall('bakery_flour_bins', zone='work', sides=('back', 'side')),
    wall('bakery_shelves', zone='front', sides=('side', 'back'), stock=True, arrangement='rows', density=0.5),
    standing('bakery_table', zone='work', around=0.5, stock=True, density=0.25),
    wall('bakery_rack', zone='front', sides=('side', 'back'), stock=True, arrangement='rows', density=0.5),
    wall('bakery_boards', zone='work', sides=('back', 'side')),
    wall('bakery_flour_sacks', zone='work', sides=('back', 'side')),
), work=('oven', 'trough'))

BUTCHER = Recipe('butcher', (
    window('butcher_slab_counter', 'shop_counter_long', 'shop_counter'),
    on_top('counter', 'butcher_scales', offsets=((0.55, 0.0), (-0.55, 0.0), (0.0, 0.0))),
    wall('butcher_hook_rail', zone='work', sides=('back', 'side'), clear=0.7, tag='hooks'),
    standing('butcher_chopping_block', zone='work', around=0.5, tag='block'),
    wall('butcher_bench', zone='work', sides=('back', 'side')),
    wall('butcher_knife_rack', zone='work', sides=('back', 'side')),
    wall('butcher_joint_rack', zone='work', sides=('back', 'side')),
    wall('butcher_salting_trough', zone='work', sides=('side', 'back')),
    wall('butcher_tub', zone='work', sides=('back', 'side')),
), work=('hooks', 'block'))

CHANDLER = Recipe('chandler', (
    window('shop_counter', 'shop_counter_long'),
    _TILL,
    wall('chandler_shelves', zone='front', sides=('side', 'back'), stock=True, arrangement='rows', density=0.5),
    wall('chandler_tallow_vat', zone='work', sides=('chimney', 'back', 'side'), clear=0.8, tag='vat'),
    standing('chandler_dipping_frame', zone='work', around=0.55),
    wall('chandler_candle_rack', zone='work', sides=('back', 'side')),
    wall('chandler_wax_blocks', zone='work', sides=('back', 'side')),
    wall('chandler_wall_rack', zone='front', sides=('side', 'back')),
    wall('chandler_stock', zone='work', sides=('back', 'side')),
), floor='floor_worn', work='vat')

POTTER = Recipe('potter', (
    window('shop_counter_long', 'shop_counter'),
    wall('potter_kiln', zone='work', sides=('back', 'side'), scales=(1.0, 0.85, 0.7), clear=0.9,
          glow=(-0.55, 0.45, 0.85, 6.0, 5.0), tag='kiln'),
    standing('potter_kick_wheel', zone='work', around=0.5, tag='wheel'),
    wall('potter_shelves', zone='front', sides=('side', 'back'), stock=True, arrangement='rows', density=0.5),
    wall('potter_clay_bin', zone='work', sides=('back', 'side')),
    standing('potter_wedging_table', zone='work', around=0.4, stock=True, density=0.3),
    wall('potter_glaze_tub', zone='work', sides=('back', 'side')),
    wall('potter_drying_rack', zone='front', sides=('side', 'back'), stock=True, arrangement='rows', density=0.4),
    wall('potter_drying_boards', zone='work', sides=('back', 'side')),
), work=('kiln', 'wheel'))

DRAPER = Recipe('draper', (
    window('shop_counter', 'shop_counter_long'),
    _TILL,
    wall('draper_shelving', zone='any', sides=('side', 'back'), stock=True, arrangement='rows', density=0.5, tag='shelving'),
    standing('draper_table', zone='work', around=0.55, stock=True, density=0.3, tag='cutting', scales=(1.0, 0.8)),
    on_top('cutting', 'draper_scales', offsets=((0.7, 0.0), (-0.7, 0.0), (0.0, 0.0))),
    wall('draper_rail', zone='any', sides=('side', 'back')),
    wall('draper_cabinet', zone='work', sides=('back', 'side')),
    standing('draper_display', zone='front', around=0.5, stock=True, density=0.3, tag='display'),
    beside('counter', 'draper_stool', offsets=((0.0, -0.8), (0.9, -0.8), (-0.9, -0.8))),
), floor='floor_worn', work=('cutting', 'display', 'shelving'))

RECIPES: dict[str, Recipe] = {r.trade: r for r in (SMITHY, BAKERY, BUTCHER, CHANDLER, POTTER, DRAPER)}


def recipe_for(spec: BuildingSpec) -> Recipe | None:
    """The recipe of a house's trade, or None for a house that has none."""
    return RECIPES.get(spec.house.trade)


def floor_material(spec: BuildingSpec, room: Room) -> str | None:
    """The material the trade lays the ground floor of ``room`` with, or None where the house keeps its flagstones."""
    recipe = recipe_for(spec)
    return recipe.floor if recipe is not None and recipe.floor and room.storey == 0 else None


def zones(rooms: Sequence[Room]) -> dict[str, list[tuple[Room, Rect]]]:
    """The parts of the ground floor a want may name, each as the rooms and the floor of each it is placed on.

    The first room is the one a walker enters. Its ``front`` is the strip along the street wall; ``work`` is the second room where
    there is one, and the rest of the first.
    """
    entry, others = rooms[0], list(rooms[1:])
    r = entry.rect
    strip = min(FRONT_MOST, max(FRONT_LEAST, FRONT_SHARE * r.depth))
    front = Rect(r.x0, r.z1 - strip, r.x1, r.z1)
    behind = Rect(r.x0, r.z0, r.x1, r.z1 - strip)
    work = [(o, o.rect) for o in others]
    if behind.depth > 0.6:
        work.append((entry, behind))
    anywhere = [(room, room.rect) for room in rooms]
    return {'front': [(entry, front), *anywhere], 'work': [*(work or [(entry, r)]), *anywhere], 'any': anywhere}


def surfaces(piece: str) -> list[Surface]:
    """The tops of ``piece`` that carry goods: those of a trade's counter or shelving, or the flat top of any other piece."""
    if piece in TRADE_PIECES:
        return trade_surfaces(piece)
    width, height, depth = FURNISHINGS[piece].size
    return [Surface(piece, height, (-width / 2 + TOP_MARGIN, -depth / 2 + TOP_MARGIN, width / 2 - TOP_MARGIN, depth / 2 - TOP_MARGIN))]


def lay_goods(f: Furnisher, base: Placement, categories: Sequence[str], stream: Stream, *, density: float = DENSITY,
              arrangement: str = 'scatter') -> int:
    """Goods of ``categories`` on every top of the piece ``base``; returns how many were laid."""
    c, s = math.cos(base.yaw), math.sin(base.yaw)
    laid = 0
    for index, top in enumerate(surfaces(base.name)):
        for category in categories:
            where = stream.child(base.name, index, category)
            for good in scatter_goods(category, top.rect, where, density / len(categories), arrangement=arrangement, maximum=60):
                f.add(Placement(good.furnishing, base.x + good.x * c + good.z * s, base.y + top.y + good.y,
                                base.z - good.x * s + good.z * c, base.yaw + good.yaw, base.room, how='top'))
                laid += 1
    return laid


#: How far above the origin of a piece that hangs from the ceiling its chain reaches.
CHAIN = {'lantern_hanging': 3.4, 'chandelier_wheel': 4.7}


def _wall_of(p: Placement) -> str:
    """The side of its room a piece stands against, from the way it faces."""
    return min('BLRF', key=lambda side: abs(math.remainder(p.yaw - INWARD[side][2], math.tau)))


class _Fill:
    """A trade recipe being laid out on the ground floor of one house."""

    def __init__(self, f: Furnisher, rooms: Sequence[Room], recipe: Recipe) -> None:
        self.f = f
        self.recipe = recipe
        self.rooms = {room.id: room for room in rooms}
        self.zones = zones(rooms)
        self.tags: dict[str, list[Placement]] = {}
        self.stream = f.stream.child('trade', recipe.trade)
        self.sells = TRADES[recipe.trade].sells if recipe.trade in TRADES else ()
        ground = f.plan.shell.storeys[0]
        shops = [a for a in ground.apertures if a.kind == 'shop' and a.side == 'F']
        widest = max(shops, key=lambda a: a.hi - a.lo, default=None)
        self.aim = (widest.centre, 0.0) if widest is not None else None
        self.taken_hearth = False
        #: The first piece of each want that found no place.
        self.missed: list[str] = []

    # -- placing ------------------------------------------------------------------------------

    def run(self) -> None:
        for want in self.recipe.wants:
            if want.seats:
                self.seat(want)
            else:
                self.lay(want)

    def lay(self, want: Want, avoid: Sequence[tuple[float, float]] = ()) -> list[Placement]:
        """Place ``want`` as many times as it asks, with its group; gives what was placed."""
        out: list[Placement] = []
        for _ in range(want.count):
            with self.f.keeping_floor_whole(want.whole):
                found = self.place(want, avoid)
            if found is None:
                self.missed.append(want.pieces[0])
                continue
            self.after(want, found)
            out.append(found)
            for member in want.group:
                out += self.lay(member)
        return out

    def seat(self, want: Want) -> None:
        """Place ``want`` where its group seats ``want.seats`` people, at the first place that does."""
        rejected: list[tuple[float, float]] = []
        trial = replace(want, count=1)
        for _ in range(GROUP_TRIES):
            state = self.state()
            placed = self.lay(trial, rejected)
            if not placed:
                break
            if sum(SEATS.get(p.name, 0) for p in placed) >= want.seats:
                return
            self.restore(state)
            rejected.append((placed[0].x, placed[0].z))
            # a size that found no place a moment ago finds none now
            trial = replace(trial, scales=tuple(s for s in trial.scales if s <= placed[0].scale))
        self.lay(replace(want, count=1))

    def state(self) -> tuple[object, dict[str, list[Placement]], int, bool]:
        """What :meth:`restore` takes back to: the furnisher's, the tags, the pieces missed and whether the hearth is taken."""
        return self.f.snapshot(), {k: list(v) for k, v in self.tags.items()}, len(self.missed), self.taken_hearth

    def restore(self, state: tuple[object, dict[str, list[Placement]], int, bool]) -> None:
        snapshot, self.tags, missed, self.taken_hearth = state
        self.f.restore(snapshot)  # type: ignore[arg-type]  # the snapshot is the furnisher's own
        del self.missed[missed:]

    def _sides(self, room: Room, want: Want) -> list[str]:
        out: list[str] = []
        chimney = self.f.plan.shell.chimney_side
        for token in want.sides:
            if token == 'chimney':
                letters = [chimney] if chimney else []
            elif token == 'back':
                letters = ['B']
            elif token == 'front':
                letters = ['F']
            elif token == 'bar' and self.tags.get('bar'):
                letters = [_wall_of(self.tags['bar'][-1])]
            elif token == 'side':
                letters = [s for s in self.f.sides(room, want.pieces[0]) if s in 'LR']
            else:
                letters = self.f.sides(room, want.pieces[0])
            out += [s for s in letters if s not in out]
        return out

    def place(self, want: Want, avoid: Sequence[tuple[float, float]] = ()) -> Placement | None:
        f = self.f
        if want.place in ('beside', 'top', 'hung', 'above') or (want.place == 'wall' and want.base):
            bases = self.tags.get(want.base)
            if not bases:
                return None
            base = bases[-1]
            room = self.rooms[base.room]
            for name in want.pieces:
                for scale in want.scales:
                    if want.place in ('wall', 'hung'):
                        with f.confined(None):
                            found = self._move(want, room, name, scale)
                    else:
                        found = self._attach(want, base, room, name, scale)
                    if found is not None:
                        return found
            return None
        for scale in want.scales:
            for name in want.pieces:
                for room, limit in self.zones[want.zone]:
                    with f.confined(limit, through_shop=want.place == 'window'):
                        found = self._move(want, room, name, scale, avoid)
                    if found is not None:
                        return found
        return None

    def _attach(self, want: Want, base: Placement, room: Room, name: str, scale: float) -> Placement | None:
        f = self.f
        for offset in want.offsets:
            dx, dz = offset[0], offset[1]
            turn = offset[2] if len(offset) > 2 else 0.0
            if want.place == 'top':
                height = surfaces(base.name)[0].y
                return f.top(base, name, dx, dz, height, turn)
            if want.place == 'above':
                return self._ceiling(room, name, base.x + dx, base.z + dz)
            found = f.beside(base, room, name, dx, dz, turn, scale)
            if found is not None:
                return found
        if want.loose and want.offsets:
            dx, dz = want.offsets[0][:2]
            c, s = math.cos(base.yaw), math.sin(base.yaw)
            with f.confined(None):
                return f.open(room, name, (base.x + dx * c + dz * s, base.z - dx * s + dz * c), (base.yaw, base.yaw + math.pi),
                              around=0.2, scale=scale)
        return None

    def _ceiling(self, room: Room, name: str, x: float, z: float) -> Placement:
        """A lamp hung from the ceiling over ``(x, z)``, alight."""
        floor = self.f.floors[room.storey].storey
        y = floor.ceiling - 0.05 - CHAIN[name]
        found = self.f.add(Placement(name, x, y, z, 0.0, room.id, how='hung'))
        self.f.light(room, x, y + 2.5, z, CANDLE, 4.0, 5.5)
        return found

    def _move(self, want: Want, room: Room, name: str, scale: float, avoid: Sequence[tuple[float, float]] = ()) -> Placement | None:
        f = self.f
        if want.place == 'hung':
            hooks = self.tags.get(want.base)
            aim = None
            if hooks:
                aim = hooks[-1].x if self._horizontal(hooks[-1], room, want) else hooks[-1].z
            hung = f.hung(room, name, want.hang, self._sides(room, want), scale=scale, aim=aim)
            return hung[0] if hung is not None else None
        if want.place == 'hearth':
            found = f.take_hearth(room, name, scale=scale, clear=want.clear)
            if found is not None:
                self.taken_hearth = True
            elif f.plan.hearth is None:
                found = f.against(room, name, self._sides(room, want), scale=scale)
                if found is not None and want.clear:
                    f.reserve(room, f.front_of(found, want.clear))
            return found
        if want.place == 'window':
            found = f.against(room, name, 'F', scale=scale, turn=math.pi, near=self.aim, where='middle') if self.aim else None
            # a front with no shop opening, or no room at it, gets its counter against a wall, facing in
            return found or f.against(room, name, [s for s in f.sides(room, name) if s in 'FLR'], scale=scale, where='middle')
        if want.place == 'open':
            x, z = room.rect.centre
            wide = room.rect.width >= room.rect.depth
            for around in dict.fromkeys((want.around, want.around / 2, 0.0)):
                found = f.open(room, name, (x, z), (0.0, QUARTER) if wide else (QUARTER, 0.0), around=around, scale=scale,
                               avoid=avoid, apart=GROUP_APART)
                if found is not None:
                    return found
            return None
        sides = self._sides(room, want)
        anchors = self.tags.get(want.base)
        if anchors:
            anchor = anchors[-1]
            c, s = math.cos(anchor.yaw), math.sin(anchor.yaw)
            for dx, dz, *turn in want.offsets:
                near = (anchor.x + dx * c + dz * s, anchor.z - dx * s + dz * c)
                found = f.against(room, name, sides, scale=scale, turn=turn[0] if turn else 0.0, near=near)
                if found is not None:
                    return found
            return None
        for gap in want.gaps:
            found = f.against(room, name, sides, where=want.where, scale=scale, turn=want.turn, gap=gap)
            if found is not None:
                return found
        return None

    def _horizontal(self, base: Placement, room: Room, want: Want) -> bool:
        """Whether the first wall a hung piece tries runs along x."""
        sides = self._sides(room, want)
        return bool(sides) and sides[0] in 'FB'

    def after(self, want: Want, found: Placement) -> None:
        f = self.f
        room = self.rooms[found.room]
        if want.tag:
            self.tags.setdefault(want.tag, []).append(found)
        if want.tag in SERVING:
            # a customer's place before the counter or the bar stays reachable past the stools and tables set round it
            f.require_near(room, f.front_of(found, SERVE), (found.x, found.z))
        elif want.tag and found.solid:
            # so does a place beside any other piece the trade is worked at
            dx, dz = (u * found.scale for u in want.stand) if want.stand else (0.0, 0.0)
            c, s = math.cos(found.yaw), math.sin(found.yaw)
            f.require_near(room, footprint(found.name, found.x, found.z, found.yaw, found.scale).grown(USE),
                           (found.x + dx * c + dz * s, found.z - dx * s + dz * c))
        if want.place not in ('hearth', 'top') and want.clear:
            f.reserve(room, f.front_of(found, want.clear))
        if want.glow is not None:
            dx, y, dz, candela, reach = want.glow
            c, s = math.cos(found.yaw), math.sin(found.yaw)
            f.light(room, found.x + dx * c + dz * s, found.y + y, found.z - dx * s + dz * c, FIRE, candela, reach)
        if want.stock:
            lay_goods(f, found, self.sells, self.stream.child(found.room), density=want.density, arrangement=want.arrangement)
        if want.lamp is not None:
            f.candle_on(found, room, want.lamp[0], want.lamp[1], surfaces(found.name)[0].y)


def furnish_trade(f: Furnisher, rooms: Sequence[Room], recipe: Recipe) -> tuple[bool, tuple[tuple[str, Placement], ...]]:
    """Furnish ``rooms`` from ``recipe``.

    Returns whether a piece took the place of the fireplace, and the pieces the recipe tags ``counter``, ``bar`` and ``work``.
    """
    fill = _Fill(f, rooms, recipe)
    fill.run()
    for room in rooms:
        if not fill.taken_hearth:
            f.hearth_gear(room)
        f.wall_candle(room)
        f.wall_candle(room)
    works = (recipe.work,) if isinstance(recipe.work, str) else recipe.work
    work = next((fill.tags[t] for t in works if fill.tags.get(t)), None)
    named = {'counter': fill.tags.get('counter'), 'bar': fill.tags.get('bar'), 'work': work}
    return fill.taken_hearth, tuple((name, found[0]) for name, found in named.items() if found)
