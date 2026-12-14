"""The furnishings of the Wyvern's Nest, modelled once each at three levels of detail.

``FURNISHINGS`` maps a name to its :class:`Furnishing`; :func:`furnishing_model` builds one as a
:class:`~openglcontext_towns.heroes.model.Model` with levels 0 (everything), 1 (medium) and 2 (massing). The models themselves are in
the ``furnishings_*`` modules, one for each kind of room.
"""
from __future__ import annotations

from openglcontext_towns.heroes import (
    furnishings_casks,
    furnishings_common,
    furnishings_dormitory,
    furnishings_family,
    furnishings_fixtures,
    furnishings_iron,
    furnishings_kitchen,
    furnishings_private,
    trades,  # noqa: F401 importing registers the trades' props and goods
)
from openglcontext_towns.heroes.furnishings_base import FURNISHINGS, Furnishing
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.materials import MaterialLibrary

__all__ = ['FURNISHINGS', 'Furnishing', 'furnishing_model']

_MODULES = (furnishings_casks, furnishings_common, furnishings_dormitory, furnishings_family, furnishings_fixtures, furnishings_iron, furnishings_kitchen, furnishings_private)


def furnishing_model(library: MaterialLibrary, name: str) -> Model:
    """The furnishing ``name`` built at levels 0, 1 and 2."""
    return build_model(library, name, FURNISHINGS[name].build, levels=(0, 1, 2))
