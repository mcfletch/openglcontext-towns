"""The floor each furnishing of the library covers, so the furnisher can place it without building it.

A figure is ``(x0, x1, z0, z1, top)`` in the model's own frame: the origin on the floor (or, for a thing hung on a wall,
at the wall), its front toward ``+z``. The tests hold the table to the models. The trade props and goods are in
:mod:`~openglcontext_towns.townhouse.tradesizes`, which ``tools/townhouse/sizes.py`` writes.
"""
from __future__ import annotations

import math
from functools import lru_cache

from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.tradesizes import TRADE_SIZES

__all__ = ['SIZES', 'size_of', 'footprint']

SIZES: dict[str, tuple[float, float, float, float, float]] = {
    'armchair': (-0.34, 0.34, -0.33, 0.31, 1.10),
    'barrel_big': (-0.45, 0.45, -0.45, 0.45, 1.10),
    'bed_double': (-0.85, 0.85, -1.08, 1.04, 1.34),
    'bed_fine': (-0.84, 0.84, -1.08, 1.08, 2.21),
    'bed_plain': (-0.50, 0.50, -1.01, 1.01, 0.70),
    'bench': (-1.20, 1.20, -0.16, 0.16, 0.46),
    'bookcase_curios': (-0.60, 0.60, -0.15, 0.21, 2.12),
    'boots_pair': (-0.12, 0.15, -0.15, 0.15, 0.30),
    'bottle_rack': (-0.31, 0.31, -0.15, 0.15, 0.90),
    'bread_basket': (-0.22, 0.22, -0.22, 0.22, 0.23),
    'bread_board': (-0.35, 0.35, -0.17, 0.19, 0.12),
    'bucket': (-0.17, 0.17, -0.17, 0.17, 0.38),
    'candle_arm': (-0.22, 0.22, -0.03, 0.38, 0.51),
    'candle_dish': (-0.06, 0.09, -0.06, 0.06, 0.10),
    'candle_stand': (-0.12, 0.22, -0.19, 0.19, 1.50),
    'cask_rack': (-0.97, 0.97, -0.43, 0.43, 1.50),
    'chest': (-0.56, 0.56, -0.31, 0.31, 0.59),
    'dish_dresser': (-0.58, 0.58, -0.24, 0.27, 1.72),
    'dressing_table': (-0.50, 0.50, -0.25, 0.25, 1.52),
    'fire_irons': (-0.17, 0.17, -0.13, 0.13, 0.84),
    'fireback': (-0.75, 0.75, 0.0, 0.08, 1.00),
    'firedogs': (-0.65, 0.65, -0.29, 0.33, 0.70),
    'footlocker': (-0.57, 0.57, -0.29, 0.30, 0.57),
    'keg_on_cradle': (-0.29, 0.29, -0.41, 0.41, 0.64),
    'kindling_basket': (-0.23, 0.23, -0.23, 0.23, 0.48),
    'log_stack': (-0.46, 0.43, -0.22, 0.22, 0.41),
    'map_table': (-0.70, 0.70, -0.47, 0.47, 1.30),
    'pallet_straw': (-0.45, 0.45, -0.95, 0.95, 0.34),
    'prep_table': (-0.90, 0.90, -0.40, 0.40, 1.02),
    'round_table': (-0.50, 0.50, -0.50, 0.50, 0.74),
    'rug_rag': (-0.80, 0.80, -0.60, 0.60, 0.02),
    'rug_woven': (-1.00, 1.00, -0.65, 0.65, 0.02),
    'settle': (-0.86, 0.86, -0.30, 0.31, 1.40),
    'shelf_jars': (-0.60, 0.60, -0.15, 0.15, 0.90),
    'stool': (-0.17, 0.17, -0.17, 0.17, 0.46),
    'tankards': (-0.26, 0.23, -0.17, 0.17, 0.20),
    'tapestry_arms': (-0.89, 0.89, 0.0, 0.15, 3.01),
    'tapestry_hunt': (-0.89, 0.89, 0.0, 0.15, 3.01),
    'tapestry_meadow': (-0.89, 0.89, 0.0, 0.15, 3.01),
    'trenchers': (-0.25, 0.25, -0.17, 0.17, 0.02),
    'trestle_table': (-1.20, 1.20, -0.40, 0.40, 0.79),
    'trundle_bed': (-0.45, 0.45, -0.80, 0.80, 0.71),
    'washing_trough': (-0.95, 0.95, -0.35, 0.35, 0.98),
    'washstand': (-0.28, 0.36, -0.21, 0.21, 1.10),
    **TRADE_SIZES,
}


def size_of(name: str, scale: float = 1.0) -> tuple[float, float, float, float, float]:
    x0, x1, z0, z1, top = SIZES[name]
    return x0 * scale, x1 * scale, z0 * scale, z1 * scale, top * scale


@lru_cache(maxsize=4096)
def _extent(name: str, yaw: float, scale: float) -> tuple[float, float, float, float]:
    """The floor ``name`` covers about its own origin, turned ``yaw`` and scaled: ``(x0, z0, x1, z1)``."""
    x0, x1, z0, z1, _ = size_of(name, scale)
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(a * c + b * s, -a * s + b * c) for a in (x0, x1) for b in (z0, z1)]
    return min(p[0] for p in corners), min(p[1] for p in corners), max(p[0] for p in corners), max(p[1] for p in corners)


def footprint(name: str, x: float, z: float, yaw: float, scale: float = 1.0) -> Rect:
    """The floor the furnishing covers when it stands at ``(x, z)`` turned ``yaw`` radians about the vertical."""
    x0, z0, x1, z1 = _extent(name, yaw, scale)
    return Rect(x + x0, z + z0, x + x1, z + z1)
