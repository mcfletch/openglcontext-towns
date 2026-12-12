"""The materials a hero building is drawn with: the kit's, the artwork and a few plain ones of its own."""
from __future__ import annotations

from pathlib import Path

from opengl_towns.heroes.artwork import artwork_materials, bake_artwork
from opengl_towns.heroes.stonework import bake_stone, stone_materials
from opengl_towns.heroes.trades.materials import bake_trade_textures, trade_materials
from opengl_towns.heroes.trades.organics import install_organics, organic_materials
from opengl_towns.kit import kit_library
from opengl_towns.materials import Material, MaterialLibrary

__all__ = ['hero_library']


def hero_library(textures: Path, *, artwork_size: int | None = None) -> MaterialLibrary:
    """The kit's materials with the hero buildings' artwork and fieldstone baked into ``textures`` and added.

    ``artwork_size`` draws every picture at that many pixels a side, for a test or a quick look.
    """
    library = kit_library(textures)
    bake_artwork(textures, artwork_size)
    bake_stone(textures)
    for material in [*artwork_materials(), *stone_materials()]:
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
    bake_trade_textures(textures)
    install_organics(textures)
    for material in [*trade_materials(), *organic_materials()]:
        library.add(material)
    return library
