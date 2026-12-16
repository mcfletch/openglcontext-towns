"""The materials a hero building is drawn with: the kit's, the artwork, the skins of the organic models and a few plain ones of its own."""
from __future__ import annotations

from pathlib import Path

from openglcontext_towns.heroes.artwork import artwork_materials, bake_artwork
from openglcontext_towns.heroes.garden_atlas import ATLAS, MATERIAL, install_atlas
from openglcontext_towns.heroes.library_cathedral import add_cathedral_materials
from openglcontext_towns.heroes.library_cellar import add_cellar_materials
from openglcontext_towns.heroes.library_nunnery import add_nunnery_materials
from openglcontext_towns.heroes.library_vessels import add_vessel_materials
from openglcontext_towns.heroes.library_workshop import add_workshop_materials
from openglcontext_towns.heroes.library_yard import add_yard_materials
from openglcontext_towns.heroes.organics import install_organics, organic_materials
from openglcontext_towns.heroes.stonework import bake_stone, stone_materials
from openglcontext_towns.heroes.trades.materials import bake_trade_textures, trade_materials
from openglcontext_towns.kit import kit_library
from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['hero_library']


def hero_library(textures: Path, *, artwork_size: int | None = None) -> MaterialLibrary:
    """The kit's materials with the hero buildings' artwork, the fieldstone and the organic models' skins baked into ``textures`` and added.

    ``artwork_size`` draws every picture at that many pixels a side, for a test or a quick look.
    """
    library = kit_library(textures)
    bake_artwork(textures, artwork_size)
    bake_stone(textures)
    install_organics(textures)
    install_atlas(textures)
    library.add(Material(MATERIAL, texture=ATLAS, mask=True, double_sided=True, metallic=0.0, roughness=0.9))
    for material in (*artwork_materials(), *stone_materials(), *organic_materials()):
        library.add(material)
    library.add(Material('tavern_ember', tint=(1.0, 0.42, 0.1), emissive=(1.0, 0.32, 0.06), plain_roughness=0.9))
    library.add(Material('stew', tint=(0.28, 0.14, 0.06), plain_roughness=0.35))
    library.add(Material('candle', tint=(0.92, 0.86, 0.7), plain_roughness=0.7))
    library.add(Material('flame', tint=(1.0, 0.8, 0.4), emissive=(1.0, 0.62, 0.2), plain_roughness=0.5))
    library.add(Material('pewter', tint=(0.55, 0.56, 0.58), plain_roughness=0.4, plain_metallic=0.9))
    library.add(Material('copper', tint=(0.72, 0.38, 0.22), plain_roughness=0.38, plain_metallic=0.95))
    library.add(Material('brass', tint=(0.74, 0.58, 0.24), plain_roughness=0.35, plain_metallic=0.95))
    library.add(Material('ale', tint=(0.55, 0.32, 0.08), plain_roughness=0.3))
    library.add(Material('parchment', tint=(0.74, 0.66, 0.5), plain_roughness=0.95, double_sided=True))
    library.add(Material('wool_grey', tint=(0.34, 0.32, 0.3), plain_roughness=1.0, double_sided=True))
    library.add(Material('wool_red', tint=(0.5, 0.14, 0.1), plain_roughness=1.0, double_sided=True))
    library.add(Material('linen', tint=(0.78, 0.74, 0.64), plain_roughness=1.0, double_sided=True))
    library.add(Material('leather', tint=(0.28, 0.16, 0.09), plain_roughness=0.6))
    # heavy dark slates: the roofs of a hero building weather in their colours, which the town's roof rule (moss and patches by name) would double
    library.add(Material('slate_heavy', texture='roof_slates_02', scale=1.6, tint=(0.66, 0.68, 0.72)))
    library.add(Material('slate_heavy_ridge', texture='roof_slates_02', diffuse='roof_slate', scale=1.0, tint=(0.55, 0.56, 0.6)))
    library.add(Material('glass_clear', tint=(0.62, 0.74, 0.78), alpha=0.28, double_sided=True, plain_roughness=0.08, plain_metallic=0.0))
    library.add(Material('lead', tint=(0.2, 0.2, 0.22), plain_roughness=0.5, plain_metallic=0.8))
    library.add(Material('candle_wax_old', tint=(0.7, 0.62, 0.45), plain_roughness=0.8))
    library.add(Material('bone', tint=(0.82, 0.76, 0.62), plain_roughness=0.7))
    # bright and blued steel and silk cord
    library.add(Material('steel_bright', tint=(0.78, 0.8, 0.84), plain_roughness=0.2, plain_metallic=1.0))
    library.add(Material('steel_blued', tint=(0.2, 0.22, 0.3), plain_roughness=0.3, plain_metallic=1.0))
    library.add(Material('rope_silk', tint=(0.74, 0.66, 0.5), plain_roughness=0.45))
    _add_shop_materials(library)
    add_workshop_materials(library)
    add_vessel_materials(library)
    add_cellar_materials(library)
    add_cathedral_materials(library)
    add_nunnery_materials(library)
    add_yard_materials(library)
    bake_trade_textures(textures)
    for material in trade_materials():
        library.add(material)
    return library


def _dimmed(colour: tuple[float, float, float], share: float) -> tuple[float, float, float]:
    """``colour`` at ``share`` of its strength."""
    red, green, blue = colour
    return (red * share, green * share, blue * share)


def _add_shop_materials(library: MaterialLibrary) -> None:
    """The magic shop's own materials: bottle glass, blackened glass, the glowing things, the red tile's ridge and the black of crows and soot."""
    library.add(Material('ashlar_pale', texture='ashlar', scale=1.4, tint=(1.25, 1.18, 1.05)))
    library.add(Material('fire_orange', tint=(1.0, 0.4, 0.08), emissive=(1.0, 0.3, 0.04), plain_roughness=0.6, double_sided=True))
    library.add(Material('ashlar_sooted', texture='ashlar', scale=1.4, tint=(0.34, 0.31, 0.28)))
    library.add(Material('hearth_flag', texture='stone_tiles', scale=0.9, tint=(1.0, 0.92, 0.82)))
    library.add(Material('shop_glass', texture='roundel_glass', scale=0.6, alpha=0.55, double_sided=True))
    library.add(Material('jar_glass', tint=(0.4, 0.55, 0.5), alpha=0.1, double_sided=True, plain_roughness=0.35, plain_metallic=0.0))
    library.add(Material('glass_black', tint=(0.015, 0.012, 0.02), plain_roughness=0.9, plain_metallic=0.0, double_sided=True))
    library.add(Material('violet_seep', tint=(0.5, 0.15, 1.0), emissive=(0.55, 0.12, 1.0), plain_roughness=0.6, double_sided=True))
    library.add(Material('glow_green', tint=(0.3, 1.0, 0.5), emissive=(0.25, 1.0, 0.45), plain_roughness=0.5, double_sided=True))
    for name, colour in (('teal', (0.2, 0.9, 0.8)), ('violet', (0.6, 0.3, 1.0)), ('amber', (1.0, 0.7, 0.3)), ('green', (0.4, 1.0, 0.5))):
        library.add(Material('glint_' + name, tint=colour, emissive=_dimmed(colour, 0.55), plain_roughness=0.25, plain_metallic=0.0))
    library.add(Material('tile_red_ridge', texture='tile_red', scale=0.7, tint=(0.78, 0.72, 0.7)))
    library.add(Material('pot_scorched', tint=(0.12, 0.08, 0.06), plain_roughness=0.95))
    library.add(Material('crow', tint=(0.03, 0.03, 0.04), plain_roughness=0.55))
    for name, colour in (('teal', (0.1, 0.75, 0.7)), ('violet', (0.5, 0.2, 0.9)), ('amber', (0.95, 0.6, 0.15)), ('green', (0.3, 0.85, 0.3)), ('red', (0.7, 0.08, 0.1))):
        library.add(Material('liquid_' + name, tint=colour, emissive=_dimmed(colour, 0.25), plain_roughness=0.2))
    library.add(Material('skin_pale', tint=(0.72, 0.6, 0.5), plain_roughness=0.7))
    library.add(Material('scorch', tint=(0.03, 0.025, 0.02), plain_roughness=1.0))
    library.add(Material('eyeball', tint=(0.86, 0.82, 0.74), plain_roughness=0.25))
    library.add(Material('fur_dark', tint=(0.07, 0.05, 0.04), plain_roughness=1.0))
    library.add(Material('skin_dried', tint=(0.38, 0.24, 0.15), plain_roughness=0.85))
    library.add(Material('guano', tint=(0.09, 0.07, 0.06), plain_roughness=0.95))
    library.add(Material('root', tint=(0.5, 0.38, 0.22), plain_roughness=0.9))
    library.add(Material('frog_dried', tint=(0.32, 0.34, 0.14), plain_roughness=0.9))
    library.add(Material('newt', tint=(0.55, 0.28, 0.08), plain_roughness=0.5))
    library.add(Material('crystal_violet', tint=(0.5, 0.25, 0.9), emissive=(0.12, 0.04, 0.3), plain_roughness=0.1))
    library.add(Material('crystal_teal', tint=(0.2, 0.8, 0.8), emissive=(0.04, 0.22, 0.22), plain_roughness=0.1))
    library.add(Material('light_orb', tint=(1.0, 0.95, 0.75), emissive=(1.0, 0.9, 0.6), plain_roughness=0.3))
    library.add(Material('wax_green', tint=(0.35, 0.6, 0.3), emissive=(0.02, 0.06, 0.02), plain_roughness=0.6))
    library.add(Material('wax_violet', tint=(0.5, 0.25, 0.65), emissive=(0.04, 0.01, 0.07), plain_roughness=0.6))
    library.add(Material('flame_green', tint=(0.5, 1.0, 0.5), emissive=(0.3, 1.0, 0.4), plain_roughness=0.5))
    library.add(Material('flame_violet', tint=(0.7, 0.4, 1.0), emissive=(0.6, 0.25, 1.0), plain_roughness=0.5))
