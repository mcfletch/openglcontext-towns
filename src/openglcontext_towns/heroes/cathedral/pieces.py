"""The registry of the cathedral site's furnishings and props, and the models built from them.

A piece is a function that draws a model at the origin of a :class:`~openglcontext_towns.frame.Frame`, as in
:mod:`openglcontext_towns.heroes.furnishings_base`: the origin on the floor and centred on the footprint, the front toward +z, y up, metres. It reads
``frame.detail`` (0 everything, 1 medium, 2 massing). Every module of this package whose name begins ``furnishings_`` registers its pieces with
:func:`piece` on import, and :func:`piece_model` builds one at three levels.
"""
from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Furnishing
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.materials import MaterialLibrary

__all__ = ['CATHEDRAL_PIECES', 'PieceInfo', 'PIECE_INFO', 'piece', 'piece_model', 'register_pieces', 'LEVELS', 'known_piece', 'any_model']

#: The levels every piece is built at.
LEVELS = (0, 1, 2)


@dataclass(frozen=True)
class PieceInfo:
    """What the layout and the tests know of a piece beyond its :class:`~openglcontext_towns.heroes.furnishings_base.Furnishing`."""

    name: str
    #: A short kind: ``'seat'``, ``'bed'``, ``'bookcase'``, ``'statue'``, ``'plant'``, and so on.
    kind: str
    #: The most triangles the finest level may hold.
    budget: int
    #: ``'floor'`` stands on the floor or on what it is placed on; ``'hanging'`` hangs by its highest point.
    rests: str = 'floor'
    tags: tuple[str, ...] = ()


#: Every piece by name.
CATHEDRAL_PIECES: dict[str, Furnishing] = {}
#: The kind, budget and tags of each piece by name.
PIECE_INFO: dict[str, PieceInfo] = {}


def piece(name: str, size: tuple[float, float, float], notes: str, *, kind: str, budget: int = 1500, rests: str = 'floor',
          tags: Sequence[str] = ()) -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the piece ``name`` of ``size`` (width, height, depth), of the given ``kind`` and level-0 triangle ``budget``."""

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        if name in CATHEDRAL_PIECES:
            raise ValueError('piece %r is registered twice' % name)
        CATHEDRAL_PIECES[name] = Furnishing(name, build, size, notes)
        PIECE_INFO[name] = PieceInfo(name, kind, budget, rests, tuple(tags))
        return build

    return register


def register_pieces() -> None:
    """Import every ``furnishings_*`` module of this package, which registers its pieces, and the tavern's general furnishings that a layout may name."""
    importlib.import_module('openglcontext_towns.heroes.furnishings')
    package = importlib.import_module('openglcontext_towns.heroes.cathedral')
    for module in pkgutil.iter_modules(package.__path__):
        if module.name.startswith('furnishings_'):
            importlib.import_module('%s.%s' % (package.__name__, module.name))


def piece_model(library: MaterialLibrary, name: str) -> Model:
    """The piece ``name`` built at levels 0, 1 and 2."""
    register_pieces()
    return build_model(library, name, CATHEDRAL_PIECES[name].build, levels=LEVELS)


def known_piece(name: str) -> bool:
    """Whether ``name`` is a piece of this site or one of the tavern's general furnishings (a bench, a stool, a chest, a candle stand)."""
    register_pieces()
    from openglcontext_towns.heroes.furnishings import FURNISHINGS
    return name in CATHEDRAL_PIECES or name in FURNISHINGS


def any_model(library: MaterialLibrary, name: str) -> Model:
    """The model ``name`` from this site's registry or, where it has none, from the tavern's general furnishings."""
    register_pieces()
    if name in CATHEDRAL_PIECES:
        return piece_model(library, name)
    from openglcontext_towns.heroes.furnishings import furnishing_model
    return furnishing_model(library, name)
