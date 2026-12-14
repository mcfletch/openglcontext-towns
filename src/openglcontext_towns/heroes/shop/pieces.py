"""The modules whose import registers the shop's furnishings: the shop room, the storeroom, the workshop and the cellar."""
from __future__ import annotations

from openglcontext_towns.heroes import (
    furnishings_cellar,
    furnishings_shop_hearth,
    furnishings_shop_pieces,
    furnishings_shop_store,
    furnishings_store_boxes,
    furnishings_store_cases,
    furnishings_store_crates,
    furnishings_store_racks,
    furnishings_workshop,
)

__all__ = ['PIECE_MODULES']

PIECE_MODULES = (furnishings_shop_pieces, furnishings_shop_hearth, furnishings_shop_store, furnishings_workshop, furnishings_cellar, furnishings_store_boxes, furnishings_store_cases,
                 furnishings_store_crates, furnishings_store_racks)
