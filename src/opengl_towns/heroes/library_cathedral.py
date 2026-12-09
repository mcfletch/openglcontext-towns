"""The cathedral's materials: a tint or a finish on a picture the library has, or a plain colour."""
from __future__ import annotations

from opengl_towns.materials import MaterialLibrary

__all__ = ['add_cathedral_materials']


def add_cathedral_materials(library: MaterialLibrary) -> None:
    """Add the cathedral's materials to ``library``, whose kit and artwork must already be in it."""
