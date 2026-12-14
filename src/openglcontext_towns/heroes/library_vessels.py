"""The materials of the shop's bottles: tinted glass, cork, sealing wax and the ordinary murky liquids."""
from __future__ import annotations

from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['add_vessel_materials', 'GLASS', 'MURKS']

#: The colour and opacity of each bottle glass.
GLASS: dict[str, tuple[tuple[float, float, float], float]] = {
    'green': ((0.28, 0.5, 0.34), 0.42), 'amber': ((0.62, 0.36, 0.1), 0.45), 'blue': ((0.18, 0.3, 0.6), 0.4),
    'clear': ((0.66, 0.76, 0.76), 0.3), 'smoke': ((0.3, 0.32, 0.34), 0.38),
}

#: The ordinary liquids: a tint on the murk picture.
MURKS: dict[str, tuple[float, float, float]] = {
    'green': (0.34, 0.5, 0.22), 'brown': (0.4, 0.25, 0.1), 'amber': (0.78, 0.48, 0.1), 'pale': (0.7, 0.68, 0.5), 'red': (0.42, 0.06, 0.06),
}


def add_vessel_materials(library: MaterialLibrary) -> None:
    """Add the bottle materials to ``library``, whose artwork must already be in it."""
    for name, (colour, alpha) in GLASS.items():
        library.add(Material('vessel_glass_' + name, tint=colour, alpha=alpha, plain_roughness=0.05, plain_metallic=0.0, double_sided=True))
    library.add(Material('glass_glint', tint=(0.95, 0.98, 1.0), alpha=0.3, emissive=(0.06, 0.07, 0.08), plain_roughness=0.1, plain_metallic=0.0, double_sided=True))
    library.add(Material('cork', tint=(0.5, 0.36, 0.22), plain_roughness=0.95))
    library.add(Material('seal_red', tint=(0.4, 0.04, 0.04), plain_roughness=0.35))
    library.add(Material('seal_black', tint=(0.035, 0.03, 0.035), plain_roughness=0.3))
    library.add(Material('seal_green', tint=(0.1, 0.3, 0.14), plain_roughness=0.35))
    library.add(Material('horn', tint=(0.5, 0.4, 0.26), plain_roughness=0.4))
    library.add(Material('twine', tint=(0.55, 0.45, 0.28), plain_roughness=0.95))
    for name, colour in MURKS.items():
        library.add(library['liquid_murk'].tinted('murk_' + name, colour, alpha=0.7))
