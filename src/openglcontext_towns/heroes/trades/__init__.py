"""The props of the trades: what a smithy, bakery, butcher, chandler, potter or draper is furnished with, and the goods they sell.

Importing the package registers every prop in :data:`~openglcontext_towns.heroes.furnishings_base.FURNISHINGS` and every good in
:data:`~openglcontext_towns.heroes.trades.goods.GOODS`. The materials the props are drawn with are
:func:`~openglcontext_towns.heroes.trades.materials.trade_materials`, which :func:`~openglcontext_towns.heroes.library.hero_library` adds.
"""
from __future__ import annotations

from openglcontext_towns.heroes.trades import (
    bakery,
    butcher,
    chandler,
    draper,
    goods_bakery,
    goods_butcher,
    goods_chandler,
    goods_draper,
    goods_fish_dairy,
    goods_general,
    goods_potter,
    goods_produce,
    goods_smithy,
    potter,
    shop,
    smithy,
)
from openglcontext_towns.heroes.trades.goods import (
    CATEGORIES,
    GOODS,
    Good,
    GoodPlacement,
    good,
    goods_in,
    scatter_goods,
)

__all__ = ['MODULES', 'CATEGORIES', 'GOODS', 'Good', 'GoodPlacement', 'TRADE_PIECES', 'good', 'goods_in', 'scatter_goods']

#: The modules whose import registers the goods, and the props' modules.
MODULES = (bakery, butcher, chandler, draper, goods_bakery, goods_butcher, goods_chandler, goods_draper, goods_fish_dairy, goods_general,
           goods_potter, goods_produce, goods_smithy, potter, shop, smithy)

#: The names of the props (not the goods) the trade modules register.
TRADE_PIECES: tuple[str, ...] = (*smithy.PIECES, *bakery.PIECES, *butcher.PIECES, *chandler.PIECES, *potter.PIECES, *draper.PIECES, *shop.PIECES)

