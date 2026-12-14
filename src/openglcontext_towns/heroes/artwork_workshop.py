"""The workshop's pictures: what each is (size, scale, glow) and the function that draws it.

:mod:`~openglcontext_towns.heroes.artwork` makes an :class:`~openglcontext_towns.heroes.artwork.Art` of each entry of :data:`WORKSHOP_SPECS` and draws it with the
painter of the same name in :data:`WORKSHOP_PAINTERS`.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from openglcontext_towns.heroes.artwork_core import Picture
from openglcontext_towns.heroes.artwork_surfaces import velvet
from openglcontext_towns.heroes.artwork_workshop_books import (
    BOARD_ASPECT,
    CHALK_ASPECT,
    ws_board_notes,
    ws_book_covers,
    ws_book_spines,
    ws_chalk,
    ws_page_edge,
    ws_parchment,
)
from openglcontext_towns.heroes.artwork_workshop_charts import CHART_ASPECTS, CHARTS
from openglcontext_towns.heroes.artwork_workshop_pages import (
    LABEL_ASPECT,
    PAGES,
    SHEET_ASPECT,
    SPREAD_ASPECT,
    STREET_ASPECT,
    ws_circle,
    ws_mirror_grime,
)
from openglcontext_towns.heroes.artwork_workshop_skins import (
    wool,
    ws_chitin,
    ws_eyeball,
    ws_feather,
    ws_fur,
    ws_imp,
    ws_jelly,
    ws_rug,
    ws_runestone,
    ws_scales,
    ws_tabletop,
    ws_toad,
)

__all__ = ['WORKSHOP_SPECS', 'WORKSHOP_PAINTERS', 'VELVET_WINE', 'VELVET_MIDNIGHT']

#: The dyes of the two drapes.
VELVET_WINE = (104, 20, 40)
VELVET_MIDNIGHT = (20, 28, 78)


def _spec(size: int, scale: float, *, tiled: bool, colour: tuple[int, int, int], **named: Any) -> dict[str, Any]:
    return {'size': size, 'scale': scale, 'tiled': tiled, 'colour': colour, **named}


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
WORKSHOP_SPECS: dict[str, dict[str, Any]] = {
    'ws_rug': _spec(512, 1.3, tiled=False, colour=(80, 24, 26), roughness=1.0),
    'ws_tabletop': _spec(512, 1.0, tiled=True, colour=(52, 34, 20), roughness=0.62),
    'ws_fur': _spec(256, 0.18, tiled=True, colour=(70, 56, 46), roughness=0.9),
    'ws_feather': _spec(256, 0.18, tiled=True, colour=(30, 32, 48), roughness=0.5),
    'ws_scales': _spec(256, 0.16, tiled=True, colour=(40, 80, 44), roughness=0.4),
    'ws_toad': _spec(256, 0.14, tiled=True, colour=(90, 84, 44), roughness=0.3),
    'ws_chitin': _spec(256, 0.12, tiled=True, colour=(30, 18, 14), roughness=0.3),
    'ws_imp': _spec(256, 0.2, tiled=True, colour=(110, 34, 30), roughness=0.55, double_sided=True),
    'ws_eyeball': _spec(256, 0.1, tiled=False, colour=(200, 190, 140), roughness=0.4),
    'ws_jelly': _spec(256, 0.2, tiled=False, colour=(60, 120, 160), glows=True, roughness=0.3, double_sided=True),
    'ws_circle': _spec(1024, 3.0, tiled=False, colour=(40, 28, 20), glows=True, roughness=0.75),
    'ws_mirror_grime': _spec(256, 0.5, tiled=False, colour=(120, 120, 110), roughness=0.4, metallic=1.0),
    'ws_spread_runes': _spec(512, 0.3, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=SPREAD_ASPECT),
    'ws_spread_anatomy': _spec(512, 0.3, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=SPREAD_ASPECT),
    'ws_spread_stars': _spec(512, 0.3, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=SPREAD_ASPECT),
    'ws_spread_ledger': _spec(512, 0.3, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=SPREAD_ASPECT),
    'ws_sheet_script': _spec(512, 0.22, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=SHEET_ASPECT),
    'ws_sheet_scrawl': _spec(512, 0.22, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=SHEET_ASPECT),
    'ws_sheet_street': _spec(512, 0.3, tiled=False, colour=(200, 180, 135), double_sided=True, aspect=STREET_ASPECT),
    'ws_label_name': _spec(256, 0.08, tiled=False, colour=(210, 195, 155), double_sided=True, aspect=LABEL_ASPECT),
    'ws_wool_grey': _spec(256, 0.4, tiled=True, colour=(86, 80, 76), double_sided=True),
    'ws_wool_red': _spec(256, 0.4, tiled=True, colour=(112, 28, 26), double_sided=True),
    'ws_linen_old': _spec(256, 0.4, tiled=True, colour=(150, 136, 108), double_sided=True),
    'velvet_wine': _spec(256, 0.5, tiled=True, colour=VELVET_WINE, double_sided=True),
    'velvet_midnight': _spec(256, 0.5, tiled=True, colour=VELVET_MIDNIGHT, double_sided=True),
    # the books' atlases, the edge of their pages, parchment, the slate and the board of notes
    'ws_runestone': _spec(384, 0.2, tiled=False, colour=(14, 14, 16), glows=True, roughness=0.8, aspect=0.55),
    'ws_book_spines': _spec(512, 1.0, tiled=False, colour=(60, 36, 24), roughness=1.0, metallic=1.0),
    'ws_book_covers': _spec(512, 1.0, tiled=False, colour=(60, 36, 24), roughness=1.0, metallic=1.0),
    'ws_page_edge': _spec(256, 0.04, tiled=True, colour=(160, 140, 96), roughness=1.0),
    'ws_parchment': _spec(256, 0.3, tiled=True, colour=(182, 158, 106), double_sided=True),
    'ws_chalk': _spec(512, 1.2, tiled=False, colour=(30, 34, 34), roughness=1.0, aspect=CHALK_ASPECT),
    'ws_board_notes': _spec(512, 1.2, tiled=False, colour=(90, 64, 40), roughness=1.0, aspect=BOARD_ASPECT),
    **{name: _spec(288, 0.5, tiled=False, colour=(200, 175, 125), double_sided=True, aspect=aspect) for name, aspect in CHART_ASPECTS.items()},
}

#: The function that draws each picture, taking its side in pixels.
WORKSHOP_PAINTERS: dict[str, Callable[[int], Picture]] = {
    'ws_rug': ws_rug, 'ws_tabletop': ws_tabletop, 'ws_fur': ws_fur, 'ws_feather': ws_feather, 'ws_scales': ws_scales, 'ws_toad': ws_toad, 'ws_chitin': ws_chitin,
    'ws_imp': ws_imp, 'ws_eyeball': ws_eyeball, 'ws_jelly': ws_jelly, 'ws_circle': ws_circle, 'ws_mirror_grime': ws_mirror_grime,
    **PAGES,
    **CHARTS,
    'ws_runestone': ws_runestone, 'ws_book_spines': ws_book_spines, 'ws_book_covers': ws_book_covers, 'ws_page_edge': ws_page_edge, 'ws_parchment': ws_parchment, 'ws_chalk': ws_chalk, 'ws_board_notes': ws_board_notes,
    'ws_wool_grey': lambda size: wool(size, 'ws_wool_grey', (86, 80, 76), stained=0.7),
    'ws_wool_red': lambda size: wool(size, 'ws_wool_red', (112, 28, 26), stained=0.5),
    'ws_linen_old': lambda size: wool(size, 'ws_linen_old', (150, 136, 108), stained=0.8, weave=40.0),
    'velvet_wine': lambda size: velvet(size, VELVET_WINE),
    'velvet_midnight': lambda size: velvet(size, VELVET_MIDNIGHT),
}
