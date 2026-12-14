"""The cathedral's materials: darker and finer cuts of its marble, silver and gilt, pale slate and verdigris roofs."""
from __future__ import annotations

from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['add_cathedral_materials']


def add_cathedral_materials(library: MaterialLibrary) -> None:
    """Add the cathedral's materials to ``library``, whose kit and artwork must already be in it."""
    white = library['marble_white']
    library.add(white.tinted('marble_plinth', (0.5, 0.56, 0.68)))
    library.add(white.tinted('marble_statue', (1.02, 1.02, 1.04), scale=1.4))
    library.add(white.tinted('marble_carved', (0.98, 0.98, 1.0), scale=2.0))
    # the generated figures: no pictures, the veins are in their vertex colours
    library.add(Material('marble_figure', tint=(0.74, 0.745, 0.76), plain_roughness=0.45))
    library.add(library['marble_floor'].tinted('marble_floor_dark', (0.62, 0.68, 0.82)))
    library.add(Material('silver', tint=(0.78, 0.82, 0.92), plain_roughness=0.26, plain_metallic=1.0))
    library.add(Material('silver_worn', tint=(0.62, 0.66, 0.74), plain_roughness=0.42, plain_metallic=1.0))
    library.add(Material('gilt', tint=(0.92, 0.74, 0.32), plain_roughness=0.3, plain_metallic=1.0))
    library.add(Material('altar_cloth', tint=(0.86, 0.86, 0.9), plain_roughness=0.9, double_sided=True))
    library.add(library['roof_slate'].tinted('roof_pale_slate', (1.5, 1.95, 2.6)))
    library.add(library['roof_slate_ridge'].tinted('roof_pale_slate_ridge', (1.4, 1.8, 2.4)))
    library.add(library['roof_slate'].tinted('roof_verdigris', (1.0, 2.0, 1.7)))
    library.add(library['roof_slate_ridge'].tinted('roof_verdigris_ridge', (0.9, 1.8, 1.55)))
    library.add(library['roof_slate'].tinted('roof_copper_pale', (2.4, 3.5, 3.6)))
    library.add(library['roof_slate_ridge'].tinted('roof_copper_pale_ridge', (2.1, 3.1, 3.2)))
    # the spires' faces are nearly upright and catch less of the sky than the roofs
    library.add(library['roof_slate'].tinted('spire_copper_pale', (3.6, 5.2, 5.4)))
    library.add(Material('wax_pale', tint=(0.9, 0.86, 0.72), plain_roughness=0.7))
    library.add(Material('wax_drip', tint=(0.8, 0.76, 0.62), plain_roughness=0.75, double_sided=True))
    library.add(Material('lamp_glass', tint=(0.9, 0.2, 0.16), emissive=(1.0, 0.25, 0.18), plain_roughness=0.2))
    library.add(Material('stair_dark', tint=(0.1, 0.11, 0.14), plain_roughness=0.9))
