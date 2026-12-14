"""The cellar's materials that are a tint on a picture the library already has, or a colour and a finish: damp flags and ashlar, rust, salt, chalk, wet stain and old wax."""
from __future__ import annotations

from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['add_cellar_materials']


def add_cellar_materials(library: MaterialLibrary) -> None:
    """Add the cellar's materials to ``library``, whose kit and artwork must already be in it."""
    library.add(library['flagstone'].tinted('cellar_flags', (0.5, 0.54, 0.54), roughness=0.55))
    library.add(library['stone_blocks'].tinted('cellar_ashlar', (0.62, 0.68, 0.66)))
    library.add(library['stone_granite'].tinted('cellar_slab', (0.62, 0.62, 0.6)))
    library.add(library['cellar_brick'].tinted('cellar_brick_dark', (0.72, 0.74, 0.7)))
    library.add(Material('cellar_stain', tint=(0.035, 0.05, 0.04), plain_roughness=0.25, double_sided=True))
    library.add(Material('cellar_rust', tint=(0.34, 0.15, 0.07), plain_roughness=0.75, plain_metallic=0.55))
    library.add(Material('cellar_salt', tint=(0.82, 0.82, 0.76), plain_roughness=0.95))
    library.add(Material('cellar_chalk_mark', tint=(0.8, 0.79, 0.73), plain_roughness=0.95))
    library.add(Material('cellar_moss', tint=(0.1, 0.2, 0.08), plain_roughness=1.0, double_sided=True))
    library.add(Material('cellar_iron_black', tint=(0.04, 0.04, 0.045), plain_roughness=0.5, plain_metallic=0.9))
    library.add(Material('cellar_wax_drip', tint=(0.68, 0.6, 0.44), plain_roughness=0.7))
    library.add(Material('cellar_dark', tint=(0.006, 0.008, 0.008), plain_roughness=1.0, double_sided=True))
