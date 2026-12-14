"""Where each furnishing and each item of the shop and the storeroom stands, as data: a model's name, a position, a turn, and what a game reads of it.

The layout is a list of :class:`Placement` records derived from the :class:`~openglcontext_towns.heroes.shop.plan.ShopPlan`, with no mesh,
so the rules (every item rests on a board, stays inside its bay, nothing floats or overlaps) are tested as arithmetic. Each item is its own
placement, named ``item-<kind>-<n>``; items of one kind share one model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.heroes.furnishings_shop import SHOP_ITEMS, SHOP_PIECES
from openglcontext_towns.heroes.shop.fireplace import MANTEL_HEIGHT
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.timbers import ceiling_timbers
from openglcontext_towns.rng import Stream

__all__ = ['Placement', 'shop_layout', 'store_layout', 'layout', 'ITEM_FOOTPRINT', 'BOARD']

#: The thickness of a shelf board above its listed height: an item stands on the board's top.
BOARD = 0.015

#: The footprint (width along the shelf, depth) of each shop component, for packing a shelf.
ITEM_FOOTPRINT = {
    'guano_bowl': (0.22, 0.22), 'seed_sack': (0.22, 0.2), 'mortar_pestle': (0.17, 0.17), 'toad_jar': (0.115, 0.115), 'eye_jar': (0.1, 0.1),
    'jar_odd': (0.1, 0.1), 'newt_jar': (0.09, 0.09), 'bottled_light': (0.07, 0.07), 'horn_cup': (0.21, 0.065), 'dried_frogs': (0.24, 0.15), 'teeth_dish': (0.15, 0.15),
    'vial_teal': (0.034, 0.034), 'vial_violet': (0.05, 0.05), 'vial_amber': (0.06, 0.06), 'vial_green': (0.035, 0.035),
    'mandrake_root': (0.17, 0.07), 'crystal_cluster': (0.12, 0.11), 'monkey_head': (0.14, 0.1), 'skull_candle': (0.1, 0.1),
    'candle_violet': (0.045, 0.045), 'feather_cup': (0.095, 0.095), 'spider_bundle': (0.14, 0.1), 'bat_wings': (0.2, 0.15), 'stuffed_raven': (0.16, 0.3),
}


@dataclass(frozen=True)
class Placement:
    """One piece: the model's name, where its origin stands, the turn about +y, the room, and the extras a game reads (``item`` for something for sale)."""

    name: str
    x: float
    y: float
    z: float
    yaw: float = 0.0
    room: str = 'shop'
    node: str = ''
    solid: bool = True

    @property
    def is_item(self) -> bool:
        """Whether the piece is for sale."""
        return self.name in SHOP_ITEMS

    def extras(self) -> dict[str, object] | None:
        """The ``extras`` of the piece's node: for an item, ``{'item': {...}}``; a non-colliding piece says so."""
        out: dict[str, object] = {}
        if self.is_item:
            it = SHOP_ITEMS[self.name]
            out['item'] = {'name': it.name, 'kind': it.kind, 'price': it.price, 'tags': list(it.tags)}
        if not self.solid:
            out['OGLC_collides'] = False
        return out or None


class _Namer:
    """Numbers the nodes: ``item-<kind>-<n>`` for items, ``<kind>-<n>`` for the rest, ``n`` counting from 1 for each kind."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def __call__(self, name: str) -> str:
        n = self.counts.get(name, 0) + 1
        self.counts[name] = n
        return ('item-%s-%d' if name in SHOP_ITEMS else '%s-%d') % (name, n)


def _put(out: list[Placement], namer: _Namer, name: str, x: float, y: float, z: float, yaw: float = 0.0, room: str = 'shop', solid: bool = True) -> None:
    out.append(Placement(name, x, y, z, yaw, room, namer(name), solid))


#: What stands on each board of the shop's shelves, by the board's number from the floor.
TIERS = (
    ('guano_bowl', 'seed_sack', 'mortar_pestle', 'toad_jar', 'guano_bowl'),
    ('eye_jar', 'newt_jar', 'toad_jar', 'bottled_light', 'horn_cup', 'dried_frogs', 'teeth_dish'),
    ('vial_teal', 'vial_violet', 'vial_amber', 'vial_green', 'mandrake_root', 'eye_jar', 'crystal_cluster'),
    ('monkey_head', 'skull_candle', 'candle_violet', 'feather_cup', 'crystal_cluster', 'bottled_light', 'eye_jar'),
    ('vial_teal', 'vial_violet', 'vial_amber', 'vial_green', 'spider_bundle', 'horn_cup', 'bat_wings', 'newt_jar'),
    ('skull_candle', 'candle_violet', 'feather_cup', 'monkey_head', 'candle_violet'),
)


def _pack(stream: Stream, kinds: tuple[str, ...], width: float, gap: float = 0.035) -> list[tuple[str, float]]:
    """A row of items from ``kinds`` that fits in ``width``, as ``(kind, x offset from the bay's middle)``; each next kind differs from the one before."""
    row: list[tuple[str, float]] = []
    x = -width / 2.0
    last = ''
    for _ in range(40):
        choices = [k for k in kinds if k != last] or list(kinds)
        kind = stream.choice(choices)
        w = ITEM_FOOTPRINT[kind][0]
        if x + w > width / 2.0:
            break
        row.append((kind, x + w / 2.0))
        x += w + gap
        last = kind
    shift = (width / 2.0 - x + gap) / 2.0
    return [(k, off + shift) for k, off in row]


def shop_layout(plan: ShopPlan, seed: int = 7, namer: _Namer | None = None) -> list[Placement]:
    """The shop room's furnishings and its stock: counter, shelves with their curiosities, cabinet, fire, rug, lanterns and the things on the counter."""
    out: list[Placement] = []
    namer = namer or _Namer()
    stream = Stream(seed, 'shop')
    counter = plan.counter
    cx, cz = (counter.x0 + counter.x1) / 2.0, (counter.z0 + counter.z1) / 2.0
    top = counter.y1 + 0.05
    _put(out, namer, 'shop_counter_carved', cx, 0.0, cz)
    _put(out, namer, 'shop_counter_stock', cx, 0.0, cz, solid=False)
    # the shelves: three bays on the partition, the boards' contents packed from the tiers above
    x0, x1 = plan.shop_shelf_run
    bays = 3
    bay_w = (x1 - x0) / bays
    heights = plan.shop_shelf_heights()
    odd = 'unplaced'
    z_shelf = plan.shop_back + plan.shelf_depth / 2.0
    for b in range(bays):
        bx = x0 + (b + 0.5) * bay_w
        _put(out, namer, 'shop_shelf_bay', bx, 0.0, z_shelf)
        for tier, h in enumerate(heights):
            row = _pack(stream.child('bay', b, 'tier', tier), TIERS[tier], bay_w - 0.12)
            for kind, off in row:
                if kind == 'stuffed_raven' and tier != 5:
                    continue
                if kind == 'eye_jar' and b == 1 and odd == 'unplaced':
                    kind, odd = 'jar_odd', 'placed'
                depth = ITEM_FOOTPRINT[kind][1]
                z = plan.shop_back + plan.shelf_depth - 0.06 - depth / 2.0 - stream.child('z', b, tier, off).uniform(0.0, 0.05)
                yaw = stream.child('yaw', b, tier, off).uniform(-0.3, 0.3)
                _put(out, namer, kind, bx + off, h + BOARD, z, yaw)
    # the counter: ledger, till, scales, bell, the glass case with its rings and amulets, a skull candle, the raven on its perch
    _put(out, namer, 'shop_ledger', cx - 1.6, top, cz + 0.02, 0.2)
    _put(out, namer, 'shop_till_brass', cx - 0.8, top, cz - 0.05, 0.1)
    _put(out, namer, 'tome_skin', cx - 1.15, top, cz + 0.04, -0.15)
    _put(out, namer, 'shop_scales', cx + 0.25, top, cz - 0.02, 0.0)
    _put(out, namer, 'shop_bell', cx + 0.75, top, cz + 0.2)
    case_x = cx + 1.35
    _put(out, namer, 'shop_case_rings', case_x, top, cz)
    for name, dx, dz in (('ring_gold', -0.2, 0.0), ('ring_jade', -0.08, -0.05), ('ring_gold', 0.04, 0.05), ('amulet_eye', 0.16, -0.02), ('amulet_moon', 0.0, -0.1)):
        _put(out, namer, name, case_x + dx, top + 0.088, cz + dz, stream.child('case', dx).uniform(-0.5, 0.5))
    _put(out, namer, 'stuffed_raven', cx + 1.82, top, cz - 0.05, -0.6)
    _put(out, namer, 'skull_candle', cx - 1.95, top, cz + 0.05, 0.4)
    _put(out, namer, 'candle_violet', cx - 2.08, top, cz - 0.1)
    # the cabinet on the right wall, its three glass shelves holding the dearer curiosities
    cab_x = plan.inner_right - 0.225
    cab_z = -1.6
    _put(out, namer, 'shop_cabinet', cab_x, 0.0, cab_z, -math.pi / 2)
    for h, kinds in ((0.5, ('crystal_ball', 'crystal_cluster')), (0.9, ('eye_jar', 'toad_jar', 'newt_jar')), (1.3, ('vial_violet', 'vial_teal', 'vial_amber', 'crystal_cluster')),
                     (1.65, ('monkey_head', 'bottled_light'))):
        z = cab_z - 0.55
        for k, kind in enumerate(kinds):
            _put(out, namer, kind, cab_x, h + 0.014, z + k * 0.36 + 0.05, math.pi / 2)
    # the fire in its box, the mantel's dressing, the hearth's fittings, the rug, the stool, the herbs on the joists
    breast = plan.breast
    apron = plan.hearth[4] + 0.02
    _put(out, namer, 'shop_fire', plan.inner_left - 0.25, 0.12, plan.fire_z, math.pi / 2)
    for name, dz in (('skull_candle', -0.45), ('candle_violet', -0.15), ('skull_candle', 0.2), ('candle_violet', 0.45)):
        _put(out, namer, name, breast[1] + 0.04, MANTEL_HEIGHT + 0.16, plan.fire_z + dz, math.pi / 2)
    _put(out, namer, 'hearth_fender', breast[1] - 0.14, apron, plan.fire_z, math.pi / 2)
    _put(out, namer, 'hearth_irons', breast[1] + 0.2, apron, plan.fire_z + 0.65, 0.0)
    _put(out, namer, 'log_basket', breast[1] + 0.62, apron, plan.fire_z + 0.55, 0.4)
    _put(out, namer, 'shop_rug', -0.2, 0.0, -1.5, 0.05, solid=False)
    _put(out, namer, 'shop_stool', -1.0, 0.0, -3.75)
    beam_y = plan.ground_clear - 0.21
    z0, z1 = plan.shop_back, -plan.front_stone
    joists = sorted((t for t in ceiling_timbers(plan.inner_left, plan.inner_right, z0, z1, stack=breast, summer=False) if t.kind in ('joist', 'tail')), key=lambda t: t.a[1])
    for k, (bx, nth) in enumerate(((0.9, 0), (0.4, 1), (-0.4, 2), (1.4, 2), (2.5, 1), (1.6, 0))):
        joist = joists[nth % len(joists)]
        _put(out, namer, 'herb_bundle', bx, beam_y - 0.35, joist.a[1], stream.child('herb', k).uniform(0.0, 6.0))
    for lamp in (lamp for lamp in plan.lanterns() if lamp.level == 0 and lamp.name.startswith('shop-') and lamp.name != 'shop-fire'):
        _put(out, namer, 'lantern_' + _lantern_colour(lamp.name), lamp.x, lamp.y - 0.11, lamp.z, 0.0, solid=False)
    return out


def _lantern_colour(name: str) -> str:
    return name.rsplit('-', 1)[1]


def store_layout(plan: ShopPlan, seed: int = 7, namer: _Namer | None = None) -> list[Placement]:
    """The storeroom's racking, the stock on every board and the pieces on its floor; see :mod:`openglcontext_towns.heroes.shop.store_layout`."""
    from openglcontext_towns.heroes.shop.store_layout import store_layout as build

    return list(build(plan, seed, namer))


def layout(plan: ShopPlan, seed: int = 7) -> list[Placement]:
    """Every furnishing and item of the shop and the storeroom."""
    namer = _Namer()
    return [*shop_layout(plan, seed, namer), *store_layout(plan, seed, namer)]


def pieces_missing(placements: list[Placement]) -> list[str]:
    """The names in ``placements`` that no registered piece answers to."""
    return sorted({p.name for p in placements if p.name not in SHOP_PIECES})
