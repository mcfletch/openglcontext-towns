"""Where everything in the storeroom stands, as data: the racking, and on each board a group of stock, one group to a board.

A board holds one of eight groups: a pair or trio of treasure chests, two sigil crates, open crates with their stock showing, a row of glass-fronted cases each with one item,
a rack of component bottles, a drilled block of small bottles, or a mixed board of scrolls, tomes and parcels. How many boards of each group stand at each height is fixed by
:data:`TIERS` and which board gets which is drawn from the seed, so the stock of every height is varied and the same on every run. The racks, the iron chest, the barrow, the
ladder, the vitrine, the barrels and the hoist stand on the floor where the plan's blocks are. Every item is its own placement; items of one kind share one model.

The chests and crates are locked or lidded containers and say what they hold in ``extras.container``, as kinds of item; the items in the open crates, cases and racks are nodes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from openglcontext_towns.heroes.furnishings_cellar import CELLAR_PROPS
from openglcontext_towns.heroes.furnishings_store_boxes import CHEST_SIZES, CONTAINERS
from openglcontext_towns.heroes.furnishings_store_cases import CASE_BED, CASE_HOLDS, CASE_SIZES
from openglcontext_towns.heroes.furnishings_store_crates import CRATE_SIGILS, CRATE_SIZE, crate_name
from openglcontext_towns.heroes.furnishings_store_racks import BOTTLES, slots
from openglcontext_towns.heroes.shop.layout import Placement, _Namer
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.rng import Stream

__all__ = ['StorePlacement', 'store_layout', 'TIERS', 'CRATE_THEMES', 'HOIST_DROP']

#: How many boards of each group stand at each height from the floor, in the order of the plan's ``store_shelf_heights``. Each tier has as many boards as there are bays and sides.
TIERS: tuple[dict[str, int], ...] = (
    {'chest': 5, 'sigil': 7, 'open': 3, 'mixed': 3, 'block': 1},
    {'rack_a': 1, 'rack_b': 1, 'block': 1, 'chest': 3, 'case': 4, 'sigil': 4, 'mixed': 3, 'open': 2},
    {'rack_a': 2, 'rack_b': 2, 'case': 4, 'chest': 3, 'sigil': 3, 'mixed': 3, 'open': 2},
    {'rack_a': 1, 'chest': 4, 'case': 3, 'sigil': 6, 'mixed': 3, 'open': 2},
)

#: What each sigil's crates are used for: the kinds of item they hold.
CRATE_THEMES: dict[str, tuple[str, ...]] = {
    'a': ('potion_red', 'potion_blue'), 'b': ('scroll_single', 'scroll_case', 'tome_blue'), 'c': ('ring_gold', 'ring_jade', 'amulet_moon', 'amulet_eye'),
    'd': ('dagger_curved', 'wand_bone', 'mask_pale', 'boots_soft'),
}
#: The kinds of item each thing a chest is made to keep stands for.
_KEPT: dict[str, tuple[str, ...]] = {
    'ring': ('ring_gold', 'ring_jade'), 'amulet': ('amulet_eye', 'amulet_moon'), 'scroll': ('scroll_single', 'scroll_case'), 'book': ('tome_blue', 'tome_skin'),
    'wand': ('wand_oak', 'wand_bone'), 'dagger': ('dagger_curved',), 'component': tuple(b.name for b in BOTTLES), 'powder': ('comp_bone_dust',), 'coin': (), 'gem': ('orb_glass',),
}
#: The height from the floor to the foot of the hoist's chain, so that its top is at the beam.
HOIST_DROP = 1.0
#: The widths of the cases on a board, which hold up to 0.95 m between them.
_CASE_ROWS = (('store_case_wand', 'store_case_ring', 'store_case_pendant'), ('store_case_dagger', 'store_case_pendant'), ('store_case_wand', 'store_case_wand'),
              ('store_case_ring', 'store_case_pendant', 'store_case_ring', 'store_case_ring'), ('store_case_dagger', 'store_case_ring', 'store_case_ring'))
GAP = 0.03


@dataclass(frozen=True)
class StorePlacement(Placement):
    """A :class:`~openglcontext_towns.heroes.shop.layout.Placement` that also carries ``data``, extra keys for the node's ``extras``, and the ``prop`` of a cellar piece."""

    data: tuple[tuple[str, Any], ...] = ()

    def extras(self) -> dict[str, object] | None:
        """The ``extras`` of the node: the item, a cellar piece's ``prop``, the ``data`` keys and ``OGLC_collides`` false for what is walked through."""
        out: dict[str, object] = dict(super().extras() or {})
        if self.name in CELLAR_PROPS:
            prop = CELLAR_PROPS[self.name]
            out['prop'] = {'name': prop.name, 'kind': prop.kind, 'tags': list(prop.tags)}
        out.update(self.data)
        return out or None


class _Put:
    """Appends placements with their node names."""

    def __init__(self, out: list[StorePlacement], namer: _Namer, room: str) -> None:
        self.out, self.namer, self.room = out, namer, room

    def __call__(self, name: str, x: float, y: float, z: float, yaw: float = 0.0, *, solid: bool = True, **data: Any) -> None:
        self.out.append(StorePlacement(name, x, y, z, yaw, self.room, self.namer(name), solid, tuple(data.items())))


class _Board:
    """One side of a rack's board: where its middle stands, which way it faces, its height, and the way along it."""

    def __init__(self, x: float, z: float, yaw: float, y: float, depth: float, tier: int, index: int, side: float) -> None:
        self.yaw, self.y, self.depth, self.tier, self.index, self.side = yaw, y, depth, tier, index, side
        self.forward = (math.sin(yaw), math.cos(yaw))
        self.right = (math.cos(yaw), -math.sin(yaw))
        self.x, self.z = x, z

    def at(self, u: float, v: float = 0.0) -> tuple[float, float]:
        """The world ``(x, z)`` ``u`` metres along the board and ``v`` toward its front, from the middle of the board's seat."""
        return (self.x + self.right[0] * u + self.forward[0] * v, self.z + self.right[1] * u + self.forward[1] * v)


def _holds(stream: Stream, kinds: tuple[str, ...], count: int) -> list[str]:
    """``count`` kinds drawn from ``kinds``, or none when ``kinds`` is empty."""
    return [stream.child('hold', k).choice(kinds) for k in range(count)] if kinds else []


def _chests(put: _Put, board: _Board, stream: Stream) -> None:
    """Two or three chests of different make along the board, now and then a small coffer on one."""
    names = list(CHEST_SIZES)
    row: list[str] = []
    width = 0.0
    for k in range(4):
        pick = stream.child('c', k).choice([n for n in names if n not in row[-1:]])
        if width + CHEST_SIZES[pick][0] > 0.94 - GAP * len(row):
            continue
        row.append(pick)
        width += CHEST_SIZES[pick][0]
    gap = (0.94 - width) / max(len(row), 1)
    u = -0.47 + gap / 2.0
    for k, name in enumerate(row):
        w, h, _d = CHEST_SIZES[name]
        x, z = board.at(u + w / 2.0, 0.0)
        turn = board.yaw + stream.child('y', k).uniform(-0.12, 0.12)
        info = CONTAINERS[name]
        kept = tuple(kind for category in info.keeps for kind in _KEPT[category])
        container = {'name': name, 'kind': info.kind, 'finish': info.finish, 'locked': True, 'lock': 'escutcheon', 'holds': _holds(stream.child('h', k), kept, 2 + k % 3)}
        put(name, x, board.y, z, turn, container=container)
        if k == 0 and board.tier in (0, 3) and stream.child('top').chance(0.5) and name != 'store_coffer_small' and h + CHEST_SIZES['store_coffer_small'][1] < 0.6:
            put('store_coffer_small', x, board.y + h, z, turn + 0.2, container={'name': 'store_coffer_small', 'kind': 'coffer', 'finish': CONTAINERS['store_coffer_small'].finish,
                                                                                    'locked': True, 'lock': 'escutcheon', 'holds': _holds(stream.child('t'), _KEPT['component'], 3)})
        u += w + gap


def _sigils(put: _Put, board: _Board, stream: Stream) -> None:
    """Two sigil crates side by side, each with a second on top in two boards of five."""
    designs = list(CRATE_SIGILS)
    first = stream.child('d').integer(0, len(designs) - 1)
    for k in range(2):
        sigil = designs[(first + k + stream.child('o', k).integer(0, 1)) % len(designs)]
        _w, h, _d = CRATE_SIZE
        x, z = board.at((k - 0.5) * 0.5, 0.0)
        turn = board.yaw + (stream.child('y', k).uniform(-0.05, 0.05) if stream.child('t', k).chance(0.6) else 0.0)
        layers = 2 if stream.child('s', k).chance(0.4) and board.tier != 3 or (board.tier == 3 and stream.child('s', k).chance(0.5)) else 1
        for layer in range(layers):
            kind = sigil if layer == 0 else designs[(designs.index(sigil) + 1) % len(designs)]
            holds = _holds(stream.child('h', k, layer), CRATE_THEMES[kind], 3 + (k + layer) % 3)
            put(crate_name(kind), x, board.y + layer * h, z, turn + (0.08 if layer else 0.0),
                container={'name': crate_name(kind), 'kind': 'crate', 'finish': 'oak, sigil %s' % kind, 'locked': False, 'sigil': kind, 'holds': holds})


#: What each open crate holds, standing in it or lying along it.
OPEN_CRATES: tuple[tuple[str, ...], ...] = (
    ('wand_oak', 'wand_bone', 'wand_oak', 'wand_bone', 'wand_oak'), ('scroll_single', 'scroll_single', 'scroll_case', 'scroll_single'), ('potion_red', 'potion_blue', 'potion_red', 'potion_blue', 'potion_red'),
    ('ring_gold', 'ring_jade', 'amulet_eye', 'amulet_moon', 'ring_jade'), ('boots_soft',), ('cloak_folded', 'cloak_folded'), ('dagger_curved', 'dagger_curved'), ('orb_glass', 'orb_glass'),
    ('tome_blue', 'tome_blue'), ('mask_pale',), ('lamp_brass',), ('scroll_case', 'scroll_case'), ('potion_blue', 'potion_red', 'potion_blue', 'potion_red'),
    ('dagger_curved', 'wand_bone', 'dagger_curved'), ('tome_blue', 'scroll_case', 'orb_glass'),
)
#: How far a standing item rests above the floor of an open crate.
CRATE_FLOOR = 0.02


def _open_crates(put: _Put, board: _Board, stream: Stream) -> None:
    """Two open crates of stock standing in their slats, as in a shop's back room."""
    for k in range(2):
        items = stream.child('t', k).choice(OPEN_CRATES)
        x, z = board.at((k - 0.5) * 0.5, 0.0)
        put('store_crate', x, board.y, z, board.yaw)
        _fill(put, stream.child('items', k), x, board.y, z, board.yaw, items)


def _fill(put: _Put, stream: Stream, x: float, y: float, z: float, yaw: float, items: tuple[str, ...]) -> None:
    """The items of an open crate at ``(x, y, z)``, side by side along it; wands lie across at two heights, cloaks and tomes pile up."""
    c, s = math.cos(yaw), math.sin(yaw)
    n = len(items)
    width = 0.5
    for k, name in enumerate(items):
        along = (k + 0.5) / n * (width - 0.1) - (width - 0.1) / 2.0
        across = stream.child('c', k).uniform(-0.03, 0.03)
        lift, turn = 0.0, yaw
        if name in ('wand_oak', 'wand_bone'):
            lift, turn = 0.02 * (k % 2), yaw + stream.child('w', k).uniform(-0.1, 0.1)
            along = stream.child('wa', k).uniform(-0.04, 0.04)
            across = -0.1 + 0.2 * (k / max(n - 1, 1))
        elif name == 'cloak_folded':
            lift, along, across = 0.035 * k * 1.1, 0.0, 0.0
        elif name == 'tome_blue':
            lift, along, across = 0.062 * k, 0.0, 0.0
        put(name, x + c * along + s * across, y + CRATE_FLOOR + lift, z - s * along + c * across, turn)


def _scroll_pyramid(put: _Put, x: float, y: float, z: float, yaw: float) -> None:
    """Six scroll cases lying along a crate, three below, two above them and one on top."""
    put('store_crate', x, y, z, yaw)
    fx, fz = math.sin(yaw), math.cos(yaw)
    for row, count in enumerate((3, 2, 1)):
        for k in range(count):
            off = (k - (count - 1) / 2.0) * 0.105
            put('scroll_case', x + fx * off, y + 0.07 + row * 0.092, z + fz * off, yaw + math.pi / 2)


def _cases(put: _Put, board: _Board, stream: Stream) -> None:
    """A row of glass-fronted cases with one item in each."""
    row = stream.child('row').choice(_CASE_ROWS)
    width = sum(CASE_SIZES[n][0] for n in row)
    gap = (0.94 - width) / len(row)
    u = -0.47 + gap / 2.0
    for k, name in enumerate(row):
        w, _h, _d = CASE_SIZES[name]
        x, z = board.at(u + w / 2.0, 0.0)
        turn = board.yaw + stream.child('y', k).uniform(-0.05, 0.05)
        put(name, x, board.y, z, turn)
        kind = stream.child('k', k).choice(CASE_HOLDS[name])
        lying_along_z = kind == 'dagger_curved'
        put(kind, x, board.y + CASE_BED[name], z, turn + (math.pi / 2.0 if lying_along_z else 0.0) + (0.0 if kind.startswith(('amulet', 'wand')) else stream.child('i', k).uniform(-0.3, 0.3)))
        u += w + gap


def _bottles(put: _Put, board: _Board, stream: Stream, rack: str) -> None:
    """A rack and every bottle in it: each row is two kinds of bottle, the bottles turned a little so their labels face out."""
    x, z = board.at(0.0, 0.0)
    put(rack, x, board.y, z, board.yaw)
    kinds = [b.name for b in BOTTLES]
    positions = slots(rack)
    rows: dict[float, list[tuple[float, float, float]]] = {}
    for position in positions:
        rows.setdefault(round(position[2], 4), []).append(position)
    for r, key in enumerate(sorted(rows, reverse=True)):
        palette = [stream.child('row', r, k).choice(kinds) for k in range(2)]
        for c, (sx, sy, sz) in enumerate(rows[key]):
            px, pz = board.at(sx, sz)
            kind = palette[(c // 2) % 2] if stream.child('mix', r, c).chance(0.85) else stream.child('odd', r, c).choice(kinds)
            put(kind, px, board.y + sy, pz, board.yaw + stream.child('yaw', r, c).uniform(-0.45, 0.45))


def _mixed(put: _Put, board: _Board, stream: Stream) -> None:
    """Scrolls in a pyramid, a stack of tomes, a cloak and boots, potions and scrolls, or parcels."""
    kind = (board.index * 3 + board.tier + (1 if board.side > 0 else 0)) % 5
    if kind == 0:
        x, z = board.at(-0.2, 0.0)
        _scroll_pyramid(put, x, board.y, z, board.yaw)
        x, z = board.at(0.28, 0.0)
        put('parcel_wrapped', x, board.y, z, board.yaw + 0.2)
        put('parcel_wrapped', x, board.y + 0.1, z, board.yaw - 0.15)
    elif kind == 1:
        for k, u in enumerate((-0.28, 0.12)):
            x, z = board.at(u, 0.0)
            for layer in range(3 + k):
                put('tome_blue', x, board.y + 0.062 * layer, z, board.yaw + stream.child('t', k, layer).uniform(-0.18, 0.18))
        x, z = board.at(0.36, 0.0)
        put('parcel_cloth', x, board.y, z, board.yaw)
    elif kind == 2:
        x, z = board.at(-0.25, 0.0)
        put('boots_soft', x, board.y, z, board.yaw)
        x, z = board.at(0.15, 0.0)
        for layer in range(2):
            put('cloak_folded', x, board.y + 0.035 * layer * 1.1, z, board.yaw + 0.1 * layer)
        x, z = board.at(0.4, 0.0)
        put('parcel_cloth', x, board.y, z, board.yaw)
    elif kind == 3:
        for k in range(6):
            x, z = board.at(-0.4 + k * 0.1, 0.0)
            put('potion_red' if k % 2 else 'potion_blue', x, board.y, z, board.yaw)
        for k in range(3):
            x, z = board.at(-0.3 + k * 0.3, 0.12)
            put('scroll_single', x, board.y, z, board.yaw + math.pi / 2)
    else:
        for k, u in enumerate((-0.3, 0.0, 0.3)):
            x, z = board.at(u, 0.0)
            put('parcel_wrapped' if k != 1 else 'parcel_cloth', x, board.y, z, board.yaw + stream.child('p', k).uniform(-0.3, 0.3))
            if k == 0:
                put('parcel_wrapped', x, board.y + 0.1, z, board.yaw + 0.4)
        x, z = board.at(0.0, 0.0)
        put('mask_pale', x + board.right[0] * 0.0, board.y + 0.14, z, board.yaw)


_GROUPS = {'chest': _chests, 'sigil': _sigils, 'open': _open_crates, 'case': _cases, 'mixed': _mixed}


def _bays(plan: ShopPlan) -> list[tuple[float, float, float, float, str]]:
    """The racks as ``(x, z, yaw, depth, piece)``: the wall's bays, the rear's and the islands'."""
    blocks = {b.name: b for b in plan.blocks(0)}
    wall, rear, i1, i2 = blocks['wall-shelves'], blocks['rear-shelves'], blocks['island-1'], blocks['island-2']
    out: list[tuple[float, float, float, float, str]] = []
    for k in range(round((wall.z1 - wall.z0) / 1.0)):
        out.append(((wall.x0 + wall.x1) / 2.0, wall.z1 - 0.5 - k, math.pi / 2, 0.45, 'store_rack_wall'))
    for k in range(4):
        out.append((rear.x0 + 0.5 + k, (rear.z0 + rear.z1) / 2.0, 0.0, 0.45, 'store_rack_wall'))
    for block in (i1, i2):
        for k in range(3):
            out.append(((block.x0 + block.x1) / 2.0, block.z1 - 0.5 - k, math.pi / 2, 0.8, 'store_rack_island'))
    return out


def store_layout(plan: ShopPlan, seed: int = 7, namer: _Namer | None = None) -> list[StorePlacement]:
    """The storeroom: racking along the left and rear walls and two islands with a group of stock on every board, and the things on the floor."""
    out: list[StorePlacement] = []
    namer = namer or _Namer()
    put = _Put(out, namer, 'store')
    stream = Stream(seed, 'store')
    heights = plan.store_shelf_heights()
    blocks = {b.name: b for b in plan.blocks(0)}
    bays = _bays(plan)
    slots_by_tier: list[list[tuple[int, float]]] = []
    for bx, bz, yaw, _depth, rack in bays:
        put(rack, bx, 0.0, bz, yaw)
    for _tier in heights:
        slots_by_tier.append([(index, side) for index, bay in enumerate(bays) for side in ((1.0, -1.0) if bay[4] == 'store_rack_island' else (1.0,))])
    for tier, height in enumerate(heights):
        groups = [name for name, count in TIERS[tier].items() for _ in range(count)]
        slots_tier = slots_by_tier[tier]
        assert len(groups) == len(slots_tier), (tier, len(groups), len(slots_tier))
        order = sorted(range(len(groups)), key=lambda k: stream.child('shuffle', tier, k).uniform())
        for slot, group_index in zip(slots_tier, order):
            index, side = slot
            bx, bz, yaw, depth, rack = bays[index]
            board_yaw = yaw if side > 0 else yaw + math.pi
            reach = depth / 2.0 - 0.2 if rack == 'store_rack_island' else depth / 2.0 - 0.21
            fx, fz = math.sin(board_yaw), math.cos(board_yaw)
            board = _Board(bx + fx * reach, bz + fz * reach, board_yaw, height, depth, tier, index, side)
            group = groups[group_index]
            tag = stream.child('board', tier, index, side)
            if group.startswith('rack'):
                _bottles(put, board, tag, 'store_vial_' + group)
            elif group == 'block':
                _bottles(put, board, tag, 'store_vial_block')
            else:
                _GROUPS[group](put, board, tag)
    _floor(put, plan, blocks, stream)
    return out


def _floor(put: _Put, plan: ShopPlan, blocks: dict[str, Any], stream: Stream) -> None:
    """The ladder, the iron chest, the barrow, the vitrine, the barrels with the salt and the staffs, the stair's half door, the hoist and the lanterns."""
    put('store_ladder', blocks['ladder'].x0 + 0.04, 0.0, (blocks['ladder'].z0 + blocks['ladder'].z1) / 2.0, math.pi / 2)
    chest = blocks['chest']
    put('store_chest', (chest.x0 + chest.x1) / 2.0, 0.0, (chest.z0 + chest.z1) / 2.0, 0.0)
    barrow = blocks['barrow']
    put('store_barrow', (barrow.x0 + barrow.x1) / 2.0, 0.0, (barrow.z0 + barrow.z1) / 2.0, math.pi / 2)
    vitrine = blocks['vitrine']
    vx, vz = (vitrine.x0 + vitrine.x1) / 2.0, (vitrine.z0 + vitrine.z1) / 2.0
    put('store_vitrine', vx, 0.0, vz, -math.pi / 2)
    kind = 'crystal_ball' if stream.child('vitrine').chance(0.5) else 'orb_glass'
    put(kind, vx, CASE_BED['store_vitrine'], vz, 0.0)
    salt = blocks['salt-barrel']
    put('cellar_barrel_salt', (salt.x0 + salt.x1) / 2.0, 0.0, (salt.z0 + salt.z1) / 2.0, 0.0)
    put('store_barrel', -1.9, 0.0, -10.15, 0.0)
    put('staff_gnarled', -1.95, 0.1, -10.15, 0.0)
    put('staff_gnarled', -1.85, 0.1, -10.19, 0.0)
    stair = plan.stair
    put('store_stair_gate', (stair.x0 + stair.x1) / 2.0, 0.0, stair.foot + 0.05, 0.0, solid=False)
    hx0, hx1, hz0, hz1 = plan.hatches['cellar']
    put('store_hoist', (hx0 + hx1) / 2.0, plan.ground_clear - 0.21 - HOIST_DROP, (hz0 + hz1) / 2.0, math.pi / 2, solid=False)
    for lamp in (lamp for lamp in plan.lanterns() if lamp.name.startswith('storeroom-') and lamp.level == 0):
        put('lantern_amber', lamp.x, lamp.y - 0.11, lamp.z, 0.0, solid=False)
