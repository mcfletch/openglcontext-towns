"""Where each furnishing and each item of the shop and the storeroom stands, as data: a model's name, a position, a turn, and what a game reads of it.

The layout is a list of :class:`Placement` records derived from the :class:`~opengl_towns.heroes.shop.plan.ShopPlan`, with no mesh,
so the rules (every item rests on a board, stays inside its bay, nothing floats or overlaps) are tested as arithmetic. Each item is its own
placement, named ``item-<kind>-<n>``; items of one kind share one model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from opengl_towns.heroes.furnishings_shop import SHOP_ITEMS, SHOP_PIECES
from opengl_towns.heroes.shop.fireplace import MANTEL_HEIGHT
from opengl_towns.heroes.shop.plan import ShopPlan
from opengl_towns.heroes.shop.timbers import ceiling_timbers
from opengl_towns.rng import Stream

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
    _put(out, namer, 'shop_counter', cx, 0.0, cz)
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
    _put(out, namer, 'shop_till', cx - 0.8, top, cz - 0.05, 0.1)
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
    for k, (bx, row) in enumerate(((0.9, 0), (0.4, 1), (-0.4, 2), (1.4, 2), (2.5, 1), (1.6, 0))):
        joist = joists[row % len(joists)]
        _put(out, namer, 'herb_bundle', bx, beam_y - 0.35, joist.a[1], stream.child('herb', k).uniform(0.0, 6.0))
    for lamp in (lamp for lamp in plan.lanterns() if lamp.level == 0 and lamp.name.startswith('shop-') and lamp.name != 'shop-fire'):
        _put(out, namer, 'lantern_' + _lantern_colour(lamp.name), lamp.x, lamp.y - 0.11, lamp.z, 0.0, solid=False)
    return out


def _lantern_colour(name: str) -> str:
    return name.rsplit('-', 1)[1]


#: What each theme of crate holds: the items and how many of each, standing or lying.
CRATES = (
    ('store_crate', ('wand_oak', 'wand_bone', 'wand_oak', 'wand_bone', 'wand_oak')),
    ('store_crate', ('scroll_single', 'scroll_single', 'scroll_case', 'scroll_single')),
    ('store_crate', ('potion_red', 'potion_blue', 'potion_red', 'potion_blue', 'potion_red')),
    ('store_crate', ('ring_gold', 'ring_jade', 'amulet_eye', 'amulet_moon', 'ring_jade')),
    ('store_crate', ('boots_soft',)),
    ('store_crate', ('cloak_folded', 'cloak_folded')),
    ('store_crate', ('dagger_curved', 'dagger_curved')),
    ('store_crate', ('orb_glass', 'orb_glass')),
    ('store_crate', ('tome_blue', 'tome_blue')),
    ('store_crate', ('mask_pale',)),
    ('store_crate', ('lamp_brass',)),
    ('store_crate', ('scroll_case', 'scroll_case')),
    ('store_crate', ('potion_blue', 'potion_red', 'potion_blue', 'potion_red')),
    ('store_crate', ('dagger_curved', 'wand_bone', 'dagger_curved')),
    ('store_crate', ('tome_blue', 'scroll_case', 'orb_glass')),
)

#: How far an item of each lying kind sits above the crate's floor, its resting height; the standing ones rest on the crate's floor board.
CRATE_FLOOR = 0.02


def _fill_crate(out: list[Placement], namer: _Namer, stream: Stream, x: float, y: float, z: float, yaw: float, crate: str, items: tuple[str, ...]) -> None:
    """A crate on a board at ``(x, y, z)`` with its items: the crate's floor is ``y``, the items rest on it, side by side along the crate."""
    _put(out, namer, crate, x, y, z, yaw, 'store')
    width = 0.5 if crate == 'store_crate' else 0.34
    c, s = math.cos(yaw), math.sin(yaw)
    n = len(items)
    for k, name in enumerate(items):
        along = (k + 0.5) / n * (width - 0.1) - (width - 0.1) / 2.0
        across = stream.child('c', k).uniform(-0.03, 0.03)
        lift = 0.0
        turn = yaw
        if name in ('wand_oak', 'wand_bone'):
            lift, turn = 0.02 * (k % 2), yaw + stream.child('w', k).uniform(-0.1, 0.1)
            along = stream.child('wa', k).uniform(-0.04, 0.04)
            across = -0.1 + 0.2 * (k / max(n - 1, 1))
        elif name == 'cloak_folded':
            lift = 0.035 * k * 1.1
            along, across = 0.0, 0.0
        elif name == 'tome_blue':
            lift = 0.062 * k
            along, across = 0.0, 0.0
        elif name == 'staff_gnarled':
            along, across, lift = 0.0, 0.0, 0.0
        px = x + c * along + s * across
        pz = z - s * along + c * across
        _put(out, namer, name, px, y + CRATE_FLOOR + lift, pz, turn, 'store')


#: The share of the racks' boards that carry stock, and of those the share that carry a pair of barrels in place of crates.
FILL, BARRELS = 0.85, 0.14


def _scroll_stack(out: list[Placement], namer: _Namer, x: float, y: float, z: float, yaw: float) -> None:
    """A crate holding a pyramid of six scroll cases lying along it, three below, two above them and one on top."""
    _put(out, namer, 'store_crate', x, y, z, yaw, 'store')
    fx, fz = math.sin(yaw), math.cos(yaw)
    for row, count in enumerate((3, 2, 1)):
        for k in range(count):
            off = (k - (count - 1) / 2.0) * 0.105
            _put(out, namer, 'scroll_case', x + fx * off, y + 0.07 + row * 0.092, z + fz * off, yaw + math.pi / 2, 'store')


def store_layout(plan: ShopPlan, seed: int = 7, namer: _Namer | None = None) -> list[Placement]:
    """The storeroom: racking along the left and rear walls and two islands, crates of stock on the boards, barrels, the ladder, the chest, the barrow, the hatch and the stair's half door."""
    out: list[Placement] = []
    namer = namer or _Namer()
    stream = Stream(seed, 'store')
    heights = plan.store_shelf_heights()
    blocks = {b.name: b for b in plan.blocks(0)}
    wall, rear, i1, i2 = blocks['wall-shelves'], blocks['rear-shelves'], blocks['island-1'], blocks['island-2']
    bays: list[tuple[float, float, float, float, str]] = []
    for k in range(4):
        bays.append(((wall.x0 + wall.x1) / 2.0, wall.z1 - 0.5 - k, math.pi / 2, 0.45, 'store_rack_wall'))
    for k in range(4):
        bays.append((rear.x0 + 0.5 + k, (rear.z0 + rear.z1) / 2.0, 0.0, 0.45, 'store_rack_wall'))
    for block in (i1, i2):
        for k in range(3):
            bays.append(((block.x0 + block.x1) / 2.0, block.z1 - 0.5 - k, math.pi / 2, 0.8, 'store_rack_island'))
    for index, (bx, bz, yaw, depth, rack) in enumerate(bays):
        _put(out, namer, rack, bx, 0.0, bz, yaw, 'store')
        # the island's two sides, the wall racks' one: crates face the aisle
        sides = (1.0, -1.0) if rack == 'store_rack_island' else (1.0,)
        for side in sides:
            for tier, h in enumerate(heights):
                tag = (index, tier, side)
                if not stream.child('fill', *tag).chance(FILL):
                    continue
                crate_yaw = yaw if side > 0 else yaw + math.pi
                forward = (math.sin(crate_yaw), math.cos(crate_yaw))
                pos = (bx + forward[0] * (depth / 2.0 - 0.2 if rack == 'store_rack_island' else depth / 2.0 - 0.21),
                       bz + forward[1] * (depth / 2.0 - 0.2 if rack == 'store_rack_island' else depth / 2.0 - 0.21))
                themes = [stream.child('theme', *tag, k).choice(CRATES) for k in range(2)]
                # two crates side by side along the bay
                sx, sz = math.cos(crate_yaw), -math.sin(crate_yaw)
                if (index, tier, side) == (2, 1, 1.0):
                    _scroll_stack(out, namer, pos[0], h, pos[1], crate_yaw)
                    continue
                if tier < 3 and stream.child('barrels', *tag).chance(BARRELS):
                    for k in range(2):
                        off = (k - 0.5) * 0.5
                        _put(out, namer, 'store_barrel', pos[0] + sx * off, h, pos[1] + sz * off, 0.0, 'store')
                    continue
                for k, (crate, items) in enumerate(themes):
                    off = (k - 0.5) * 0.5
                    _fill_crate(out, namer, stream.child('items', *tag, k), pos[0] + sx * off, h + 0.0, pos[1] + sz * off, crate_yaw, crate, items)
    _put(out, namer, 'store_ladder', -2.5, 0.0, -6.35, math.pi / 2, 'store')
    _put(out, namer, 'store_chest', (blocks['chest'].x0 + blocks['chest'].x1) / 2.0, 0.0, (blocks['chest'].z0 + blocks['chest'].z1) / 2.0, 0.0, 'store')
    _put(out, namer, 'store_barrow', (blocks['barrow'].x0 + blocks['barrow'].x1) / 2.0, 0.0, (blocks['barrow'].z0 + blocks['barrow'].z1) / 2.0, math.pi / 2, 'store')
    hatch = plan.hatches['cellar']
    _put(out, namer, 'store_hatch', (hatch[0] + hatch[1]) / 2.0, 0.02, (hatch[2] + hatch[3]) / 2.0, 0.0, 'store', solid=False)
    stair = plan.stair
    _put(out, namer, 'store_stair_gate', (stair.x0 + stair.x1) / 2.0, 0.0, stair.foot + 0.05, 0.0, 'store', solid=False)
    for k, (x, z) in enumerate(((-1.9, -10.15), (-1.4, -10.2))):
        _put(out, namer, 'store_barrel', x, 0.0, z, 0.0, 'store')
        _put(out, namer, 'staff_gnarled', x - 0.05 + 0.1 * k, 0.1, z, 0.0, 'store')
    for lamp in (lamp for lamp in plan.lanterns() if lamp.name.startswith('storeroom-') and lamp.level == 0):
        _put(out, namer, 'lantern_amber', lamp.x, lamp.y - 0.11, lamp.z, 0.0, 'store', solid=False)
    return out


def layout(plan: ShopPlan, seed: int = 7) -> list[Placement]:
    """Every furnishing and item of the shop and the storeroom."""
    namer = _Namer()
    return [*shop_layout(plan, seed, namer), *store_layout(plan, seed, namer)]


def pieces_missing(placements: list[Placement]) -> list[str]:
    """The names in ``placements`` that no registered piece answers to."""
    return sorted({p.name for p in placements if p.name not in SHOP_PIECES})
