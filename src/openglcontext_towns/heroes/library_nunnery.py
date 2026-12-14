"""The nunnery's materials: a tint or a finish on a picture the library has, or a plain colour."""
from __future__ import annotations

from openglcontext_towns.materials import MaterialLibrary

__all__ = ['add_nunnery_materials']


def add_nunnery_materials(library: MaterialLibrary) -> None:
    """Add the nunnery's materials to ``library``, whose kit and artwork must already be in it."""
    library.add(library['quilt_patch'].tinted('nun_quilt', (0.64, 0.56, 0.5)))
    library.add(library['ashlar'].tinted('nun_plinth', (1.05, 1.05, 1.0)))
    library.add(library['flagstone'].tinted('nun_flags', (0.82, 0.82, 0.78)))
    library.add(library['nun_planks'].tinted('nun_planks_worn', (1.25, 1.22, 1.15), roughness=0.55))
    library.add(library['nun_flags'].tinted('nun_flags_worn', (1.22, 1.22, 1.2), roughness=0.5))
