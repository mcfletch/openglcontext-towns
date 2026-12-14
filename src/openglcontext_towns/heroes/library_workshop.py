"""The materials of the workshop that are a colour and a finish rather than a drawn picture: glowing cores, liquids, food, wax, cloth, book bindings."""
from __future__ import annotations

from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['add_workshop_materials', 'GLOW_COLOURS']

#: The colours of the magic lights, as linear RGB: the glass cores of the lanterns, the flames of the wrong candles, the liquids.
GLOW_COLOURS: dict[str, tuple[float, float, float]] = {
    'violet': (0.6, 0.3, 1.0), 'teal': (0.2, 0.9, 0.8), 'green': (0.4, 1.0, 0.5), 'amber': (1.0, 0.7, 0.3), 'red': (1.0, 0.18, 0.12),
}

#: The colours of the books' bindings, as linear RGB.
BINDINGS: dict[str, tuple[float, float, float]] = {
    'oxblood': (0.2, 0.025, 0.03), 'green': (0.035, 0.14, 0.06), 'blue': (0.03, 0.055, 0.2), 'tan': (0.36, 0.2, 0.09), 'black': (0.03, 0.028, 0.03),
    'dun': (0.24, 0.19, 0.12), 'plum': (0.12, 0.03, 0.12), 'ochre': (0.3, 0.2, 0.04),
}


def _scaled(colour: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    """``colour`` with each channel multiplied by ``factor``."""
    return (colour[0] * factor, colour[1] * factor, colour[2] * factor)


def add_workshop_materials(library: MaterialLibrary) -> None:
    """Add the workshop's plain materials to ``library``."""
    for name, colour in GLOW_COLOURS.items():
        library.add(Material('ws_glow_' + name, tint=colour, emissive=_scaled(colour, 1.1), plain_roughness=0.3))
        library.add(Material('ws_flame_' + name, tint=colour, emissive=colour, plain_roughness=0.5, double_sided=True))
        library.add(Material('ws_liquid_' + name, tint=_scaled(colour, 0.8), emissive=_scaled(colour, 0.5), plain_roughness=0.1,
                             double_sided=True))
        library.add(Material('ws_halo_' + name, tint=colour, emissive=_scaled(colour, 0.35), alpha=0.3, plain_roughness=0.3, double_sided=True))
        library.add(Material('ws_gem_' + name, tint=colour, emissive=_scaled(colour, 0.55), alpha=0.7, plain_roughness=0.08, double_sided=True))
    for name, colour in (('red', (1.0, 0.1, 0.06)), ('amber', (1.0, 0.7, 0.1)), ('green', (0.3, 1.0, 0.2))):
        library.add(Material('ws_eye_' + name, tint=colour, emissive=_scaled(colour, 1.3), plain_roughness=0.2))
    library.add(Material('ws_water_teal', tint=(0.04, 0.22, 0.2), emissive=(0.01, 0.06, 0.05), alpha=0.22, plain_roughness=0.05, double_sided=True))
    library.add(Material('ws_char', tint=(0.07, 0.045, 0.03), plain_roughness=0.8))
    library.add(Material('ws_wax_black', tint=(0.035, 0.03, 0.035), plain_roughness=0.35))
    library.add(Material('ws_wax_green', tint=(0.12, 0.3, 0.14), plain_roughness=0.4))
    library.add(Material('ws_blood', tint=(0.16, 0.015, 0.015), plain_roughness=0.25, double_sided=True))
    library.add(Material('ws_ink', tint=(0.015, 0.018, 0.035), plain_roughness=0.15))
    library.add(Material('ws_smoke', tint=(0.5, 0.52, 0.5), alpha=0.3, plain_roughness=1.0, double_sided=True))
    library.add(Material('ws_web', tint=(0.9, 0.9, 0.85), alpha=0.28, plain_roughness=1.0, double_sided=True))
    library.add(Material('ws_porcelain', tint=(0.78, 0.78, 0.72), plain_roughness=0.2))
    library.add(Material('ws_water_red', tint=(0.3, 0.025, 0.03), plain_roughness=0.04, double_sided=True))
    library.add(Material('ws_brass_dark', tint=(0.42, 0.32, 0.14), plain_roughness=0.45, plain_metallic=0.95))
    library.add(Material('ws_iron_black', tint=(0.05, 0.05, 0.06), plain_roughness=0.55, plain_metallic=0.85))
    library.add(Material('ws_gilt', tint=(0.85, 0.62, 0.18), plain_roughness=0.3, plain_metallic=0.95))
    library.add(Material('ws_glass', tint=(0.28, 0.36, 0.36), alpha=0.2, plain_roughness=0.3, double_sided=True))
    library.add(Material('ws_glass_green', tint=(0.25, 0.5, 0.34), alpha=0.35, plain_roughness=0.08, double_sided=True))
    library.add(Material('ws_glass_smoke', tint=(0.25, 0.28, 0.3), alpha=0.3, plain_roughness=0.08, double_sided=True))
    library.add(Material('ws_cloth_black', tint=(0.04, 0.04, 0.05), plain_roughness=1.0, double_sided=True))
    # food
    library.add(Material('ws_cheese', tint=(0.78, 0.6, 0.2), plain_roughness=0.55))
    library.add(Material('ws_cheese_mould', tint=(0.36, 0.5, 0.3), plain_roughness=0.85))
    library.add(Material('ws_crust', tint=(0.5, 0.32, 0.14), plain_roughness=0.85))
    library.add(Material('ws_crumb', tint=(0.78, 0.66, 0.42), plain_roughness=0.95))
    library.add(Material('ws_apple', tint=(0.3, 0.04, 0.03), plain_roughness=0.35))
    library.add(Material('ws_apple_core', tint=(0.62, 0.48, 0.26), plain_roughness=0.7))
    library.add(Material('ws_fruit_rot', tint=(0.18, 0.12, 0.06), plain_roughness=0.5))
    library.add(Material('ws_fly', tint=(0.015, 0.015, 0.02), plain_roughness=0.3))
    library.add(Material('ws_gravy', tint=(0.17, 0.09, 0.04), plain_roughness=0.25))
    library.add(Material('ws_grease', tint=(0.5, 0.45, 0.3), plain_roughness=0.2))
    # the books of the shelves
    for name, tint in BINDINGS.items():
        library.add(Material('ws_book_' + name, tint=tint, plain_roughness=0.5))
    library.add(Material('ws_book_pages', tint=(0.42, 0.35, 0.24), plain_roughness=0.95))
    library.add(Material('ws_ribbon', tint=(0.22, 0.015, 0.025), plain_roughness=0.6, double_sided=True))
    library.add(Material('ws_tail', tint=(0.4, 0.26, 0.24), plain_roughness=0.5))
    # cords, rubber, wax seals, patinas and the dried and pickled things of the apparatus
    library.add(Material('ws_cord', tint=(0.5, 0.4, 0.25), plain_roughness=0.95))
    library.add(Material('ws_rubber', tint=(0.1, 0.055, 0.045), plain_roughness=0.45))
    library.add(Material('ws_wax_red', tint=(0.4, 0.035, 0.03), plain_roughness=0.3))
    library.add(Material('ws_string_red', tint=(0.5, 0.04, 0.035), plain_roughness=0.85))
    library.add(Material('ws_verdigris', tint=(0.18, 0.46, 0.36), plain_roughness=0.6, plain_metallic=0.3))
    library.add(Material('ws_dried', tint=(0.22, 0.15, 0.09), plain_roughness=0.85))
    library.add(Material('ws_herb', tint=(0.18, 0.24, 0.08), plain_roughness=0.9, double_sided=True))
    library.add(Material('ws_flesh', tint=(0.52, 0.42, 0.35), plain_roughness=0.4))
    library.add(Material('ws_rust', tint=(0.24, 0.11, 0.06), plain_roughness=0.7, plain_metallic=0.5))
    library.add(Material('ws_slate', tint=(0.07, 0.075, 0.08), plain_roughness=0.9))
    library.add(library['oak_dark'].tinted('ws_oak_stained', (0.55, 0.5, 0.46)))
    library.add(Material('ws_skin_book', tint=(0.5, 0.36, 0.3), plain_roughness=0.7))
