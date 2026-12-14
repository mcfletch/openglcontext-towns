"""Small outdoor pieces for a village's land: bones, graves, crosses, ricks, huts, hides and the rest, each a registered kind.

A kind is a :class:`~openglcontext_towns.wayside_registry.Wayside` in :data:`WAYSIDE`: a build function, the radius it needs, the
reason it stands where it does and the siting it belongs to. :func:`place_wayside` sets one into a frame. Pieces are drawn in their own
frame (origin at ground level, +y up, facing +z) and built once for each kind and variant when the mesh keeps a component cache, so a
field of scarecrows costs one build.
"""
from __future__ import annotations

from openglcontext_towns import wayside_country, wayside_farm, wayside_memorials, wayside_yard  # noqa: F401  (importing a module registers its pieces)
from openglcontext_towns.frame import Frame
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside_registry import SITINGS, WAYSIDE, Wayside

__all__ = ['SITINGS', 'WAYSIDE', 'Wayside', 'VARIANTS', 'kinds', 'place_wayside']

#: How many different builds of each kind exist; a placement takes one of them.
VARIANTS = 3


def kinds(siting: str | None = None) -> list[str]:
    """The registered kinds, sorted, of one ``siting`` or of all."""
    if siting is not None and siting not in SITINGS:
        raise ValueError('siting is one of %s, not %r' % (', '.join(SITINGS), siting))
    return sorted(name for name, piece in WAYSIDE.items() if siting is None or piece.siting == siting)


def place_wayside(frame: Frame, name: str, x: float, z: float, yaw: float, stream: Stream, *, ground: float = 0.0) -> None:
    """Set the piece ``name`` into ``frame`` with its origin at (x, ground, z), turned ``yaw`` radians as :meth:`Frame.part` turns.

    ``stream`` picks which of the :data:`VARIANTS` builds is placed; one placed twice with the same variant is built once.
    """
    try:
        piece = WAYSIDE[name]
    except KeyError:
        raise KeyError('no wayside piece named %r; the kinds are %s' % (name, ', '.join(kinds()))) from None
    variant = stream.integer(0, VARIANTS - 1)
    frame.part(('wayside', name, variant, frame.detail), lambda f: piece.build(f, Stream('wayside', name, variant)), (x, ground, z), yaw)
