"""The cathedral's pictures: textures drawn in code.

:mod:`~opengl_towns.heroes.artwork` makes an :class:`~opengl_towns.heroes.artwork.Art` of each entry of :data:`CATHEDRAL_SPECS` and draws it with the
painter of the same name in :data:`CATHEDRAL_PAINTERS`; a painter takes the picture's side in pixels and returns a
:class:`~opengl_towns.heroes.artwork_core.Picture`.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from opengl_towns.heroes.artwork_core import Picture

__all__ = ['CATHEDRAL_SPECS', 'CATHEDRAL_PAINTERS']


def spec(size: int, scale: float, *, tiled: bool, colour: tuple[int, int, int], **named: Any) -> dict[str, Any]:
    """The keywords of an :class:`~opengl_towns.heroes.artwork.Art`: its side in pixels, the metres a tile or the picture spans, whether it repeats, and its dominant colour."""
    return {'size': size, 'scale': scale, 'tiled': tiled, 'colour': colour, **named}


#: What each picture is, as the keywords of :class:`~opengl_towns.heroes.artwork.Art`.
CATHEDRAL_SPECS: dict[str, dict[str, Any]] = {}

#: The function that draws each picture, taking its side in pixels.
CATHEDRAL_PAINTERS: dict[str, Callable[[int], Picture]] = {}
