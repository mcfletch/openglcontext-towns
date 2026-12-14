"""What each trade's interior is made of: its props by role and the goods it sells.

:data:`TRADES` names, for each trade, the pieces that stand against a wall, the free-standing workstations, the counters and tables
whose tops carry goods, the shelving whose boards carry goods, and the categories of goods it sells. :func:`surfaces` turns a counter
or a shelving unit into the rectangles :func:`~openglcontext_towns.heroes.trades.goods.scatter_goods` fills.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass

from openglcontext_towns.heroes.furnishings_base import FURNISHINGS

__all__ = ['TOPS', 'Surface', 'TRADES', 'Trade', 'shelf_rectangles', 'surfaces']

#: Distance kept between a good and the edge of the counter it stands on, in metres.
TOP_MARGIN = 0.06


#: The height in metres of the flat top of each counter or table, where it is lower than the piece's size (a rule, a pin or a shelf stands above it).
TOPS: dict[str, float] = {
    'bakery_table': 0.84, 'butcher_bench': 0.88, 'butcher_slab_counter': 0.91, 'draper_table': 0.90, 'potter_wedging_table': 0.84,
}


@dataclass(frozen=True)
class Trade:
    """The props and goods of one trade, by the part each plays in a room."""

    name: str
    #: Pieces whose back stands against a wall: hearths, ovens, kilns, racks, shelving.
    wall: tuple[str, ...]
    #: Pieces that stand free on the floor: workstations, tubs, stock.
    floor: tuple[str, ...]
    #: Counters and tables, whose tops carry goods.
    counters: tuple[str, ...]
    #: Shelving whose boards carry goods, listed in the trade module's ``SHELVES``.
    shelving: tuple[str, ...]
    #: The categories of :data:`~openglcontext_towns.heroes.trades.goods.CATEGORIES` the trade sells.
    sells: tuple[str, ...]


@dataclass(frozen=True)
class Surface:
    """A flat top in a piece's frame: its height and the rectangle ``(x0, z0, x1, z1)`` goods are laid on, ``z1`` toward the front."""

    piece: str
    y: float
    rect: tuple[float, float, float, float]


TRADES: dict[str, Trade] = {t.name: t for t in (
    Trade('smithy',
          wall=('smithy_forge', 'smithy_tool_rack', 'smithy_hung_goods', 'smithy_bench', 'smithy_coal_bin', 'smithy_bar_rack'),
          floor=('smithy_anvil', 'smithy_bellows', 'smithy_trough', 'smithy_grindstone', 'smithy_nail_barrel', 'smithy_chest'),
          counters=('shop_counter_long',), shelving=(), sells=('smithy',)),
    Trade('bakery',
          wall=('bakery_oven', 'bakery_shelves', 'bakery_woodstack'),
          floor=('bakery_trough', 'bakery_flour_bins', 'bakery_flour_sacks', 'bakery_rack', 'bakery_boards'),
          counters=('bakery_counter', 'bakery_table'), shelving=('bakery_shelves', 'bakery_rack'), sells=('bakery',)),
    Trade('butcher',
          wall=('butcher_knife_rack', 'butcher_joint_rack'),
          floor=('butcher_hook_rail', 'butcher_chopping_block', 'butcher_tub', 'butcher_salting_trough'),
          counters=('butcher_slab_counter', 'butcher_bench'), shelving=(), sells=('butcher', 'fish', 'dairy')),
    Trade('chandler',
          wall=('chandler_wall_rack', 'chandler_shelves'),
          floor=('chandler_tallow_vat', 'chandler_dipping_frame', 'chandler_wax_blocks', 'chandler_candle_rack', 'chandler_stock'),
          counters=('shop_counter',), shelving=('chandler_shelves',), sells=('chandler',)),
    Trade('potter',
          wall=('potter_kiln', 'potter_shelves'),
          floor=('potter_kick_wheel', 'potter_drying_rack', 'potter_drying_boards', 'potter_clay_bin', 'potter_glaze_tub'),
          counters=('potter_wedging_table',), shelving=('potter_shelves', 'potter_drying_rack'), sells=('potter',)),
    Trade('draper',
          wall=('draper_shelving', 'draper_cabinet'),
          floor=('draper_table', 'draper_rail', 'draper_stool', 'draper_display'),
          counters=('draper_table', 'shop_counter'), shelving=(), sells=('draper',)),
    Trade('shop',
          wall=('shop_shelves_3', 'shop_shelves_4', 'shop_shutter_counter'),
          floor=('shop_counter', 'shop_counter_long', 'shop_stock', 'shop_sign_bracket', 'shop_till'),
          counters=('shop_counter', 'shop_counter_long'), shelving=('shop_shelves_3', 'shop_shelves_4'),
          sells=('general', 'produce', 'fish', 'dairy')),
)}


def shelf_rectangles(piece: str) -> list[tuple[float, float, float, float, float]]:
    """The boards of ``piece`` as ``(y, x0, z0, x1, z1)`` in its frame, or an empty list for a piece without any."""
    prefix = piece.split('_', 1)[0]
    module = importlib.import_module('openglcontext_towns.heroes.trades.%s' % prefix)
    return list(getattr(module, 'SHELVES', {}).get(piece, ()))


def surfaces(piece: str) -> list[Surface]:
    """The tops of ``piece`` that carry goods: one for a counter or table, one for each board of a shelving unit.

    A counter or table is a flat top over its footprint, at its height in :data:`TOPS` or else the height of the piece; a shelving unit lists its own boards.
    """
    boards = shelf_rectangles(piece)
    if boards:
        return [Surface(piece, y, (x0, z0, x1, z1)) for y, x0, z0, x1, z1 in boards]
    width, height, depth = FURNISHINGS[piece].size
    return [Surface(piece, TOPS.get(piece, height), (-width / 2 + TOP_MARGIN, -depth / 2 + TOP_MARGIN, width / 2 - TOP_MARGIN, depth / 2 - TOP_MARGIN))]
