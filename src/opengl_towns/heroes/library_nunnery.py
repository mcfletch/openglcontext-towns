"""The nunnery's materials: a tint or a finish on a picture the library has, or a plain colour."""
from __future__ import annotations

from opengl_towns.materials import MaterialLibrary

__all__ = ['add_nunnery_materials']


def add_nunnery_materials(library: MaterialLibrary) -> None:
    """Add the nunnery's materials to ``library``, whose kit and artwork must already be in it."""
    library.add(library['quilt_patch'].tinted('nun_quilt', (0.64, 0.56, 0.5)))
