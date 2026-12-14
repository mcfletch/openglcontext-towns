"""The registry of wayside pieces: what a piece is, and the decorator that registers one."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from openglcontext_towns.frame import Frame
from openglcontext_towns.rng import Stream

__all__ = ['SITINGS', 'WAYSIDE', 'Wayside', 'wayside']

#: Where a piece belongs in a village's land.
SITINGS = ('hilltop', 'crossroads', 'roadside', 'field', 'edge-of-wood', 'yard', 'cliff-foot', 'village', 'gate')


@dataclass(frozen=True)
class Wayside:
    """A small outdoor piece built from the kit's parts.

    ``build`` draws it in a local frame: the origin is at ground level, +y is up, the piece faces +z and x runs to its right. Every
    vertex lies within ``radius`` metres (horizontally) of the origin, which is the distance to keep from other pieces.
    ``triangles`` is the most the piece may cost at detail 0.
    """

    name: str
    build: Callable[[Frame, Stream], None]
    radius: float
    reason: str
    siting: str
    triangles: int = 0


#: Every registered piece by name.
WAYSIDE: dict[str, Wayside] = {}


def wayside(name: str, *, radius: float, reason: str, siting: str, triangles: int = 0) -> Callable[[Callable[[Frame, Stream], None]],
                                                                                                  Callable[[Frame, Stream], None]]:
    """Register the decorated build function as the piece ``name``."""
    if siting not in SITINGS:
        raise ValueError('siting is one of %s, not %r' % (', '.join(SITINGS), siting))

    def register(build: Callable[[Frame, Stream], None]) -> Callable[[Frame, Stream], None]:
        if name in WAYSIDE:
            raise ValueError('the wayside piece %r is registered twice' % name)
        WAYSIDE[name] = Wayside(name, build, radius, reason, siting, triangles)
        return build

    return register
