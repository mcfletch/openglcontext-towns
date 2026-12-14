"""The yard's materials: a tint or a finish on a picture the library has, the pictures of :mod:`~openglcontext_towns.heroes.artwork_yard`, the foliage cards and plain colours."""
from __future__ import annotations

from openglcontext_towns.heroes.yard_cards import ATLAS, CARDS, bake_yard_cards
from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['add_yard_materials']

#: Plain colours: name, colour, roughness, metallic.
PLAIN = (
    ('hen_comb', (0.72, 0.05, 0.05), 0.45, 0.0),
    ('hen_beak', (0.78, 0.6, 0.18), 0.5, 0.0),
    ('hen_leg', (0.72, 0.58, 0.24), 0.6, 0.0),
    ('bird_eye', (0.02, 0.015, 0.01), 0.1, 0.0),
    ('chick_down', (0.94, 0.8, 0.26), 0.95, 0.0),
    ('chick_beak', (0.85, 0.5, 0.15), 0.5, 0.0),
    ('apple_red', (0.58, 0.05, 0.04), 0.35, 0.0),
    ('apple_green', (0.5, 0.58, 0.1), 0.35, 0.0),
    ('apple_russet', (0.5, 0.3, 0.12), 0.55, 0.0),
    ('leek_white', (0.82, 0.86, 0.68), 0.5, 0.0),
    ('turnip_white', (0.82, 0.8, 0.74), 0.5, 0.0),
    ('turnip_purple', (0.5, 0.2, 0.42), 0.5, 0.0),
    ('carrot_orange', (0.82, 0.38, 0.06), 0.5, 0.0),
    ('onion_brown', (0.6, 0.38, 0.14), 0.45, 0.0),
    ('bean_pod', (0.32, 0.56, 0.14), 0.5, 0.0),
    ('pumpkin_orange', (0.82, 0.4, 0.08), 0.5, 0.0),
    ('egg_shell', (0.84, 0.76, 0.62), 0.5, 0.0),
    ('egg_shell_brown', (0.6, 0.38, 0.22), 0.5, 0.0),
    ('moss_green', (0.06, 0.14, 0.04), 1.0, 0.0),
    ('lime_plain', (0.86, 0.84, 0.77), 0.95, 0.0),
    ('water_still', (0.06, 0.14, 0.15), 0.04, 0.0),
    ('feather_loose', (0.9, 0.86, 0.76), 0.9, 0.0),
    ('linen_white', (0.9, 0.88, 0.8), 1.0, 0.0),
    ('linen_cream', (0.84, 0.78, 0.62), 1.0, 0.0),
    ('linen_grey', (0.62, 0.6, 0.56), 1.0, 0.0),
    ('rooster_tail', (0.04, 0.16, 0.1), 0.3, 0.2),
    ('cane', (0.6, 0.48, 0.24), 0.7, 0.0),
    ('compost_dark', (0.1, 0.07, 0.045), 1.0, 0.0),
    ('crop_green', (0.07, 0.16, 0.045), 0.9, 0.0),
    ('habit_black', (0.06, 0.055, 0.06), 1.0, 0.0),
)

#: The cut-out cards: the material's name, the card in the atlas and the tint.
CARD_MATERIALS = (
    ('card_apple_leaf', 'apple_leaf', (1.0, 1.0, 1.0)),
    ('card_apple_leaf_dark', 'apple_leaf', (0.72, 0.84, 0.66)),
    ('card_apple_leaf_pale', 'apple_leaf', (1.15, 1.2, 0.9)),
    ('card_apple_fruit', 'apple_fruit', (1.0, 1.0, 1.0)),
    ('card_leek', 'leek', (1.0, 1.0, 1.0)),
    ('card_carrot', 'carrot', (1.0, 1.0, 1.0)),
    ('card_bean', 'bean', (1.0, 1.0, 1.0)),
    ('card_sage', 'sage', (1.0, 1.0, 1.0)),
    ('card_chive', 'chive', (1.0, 1.0, 1.0)),
    ('card_mint', 'mint', (1.0, 1.0, 1.0)),
)


def add_yard_materials(library: MaterialLibrary) -> None:
    """Add the yard's materials to ``library``, whose kit and artwork must already be in it; bakes the foliage atlas into its texture folder."""
    bake_yard_cards(library.textures)
    for name, colour, rough, metal in PLAIN:
        library.add(Material(name, tint=colour, plain_roughness=rough, plain_metallic=metal, double_sided=name.startswith(('linen', 'habit', 'feather'))))
    for name, card, tint in CARD_MATERIALS:
        assert card in CARDS
        library.add(Material(name, texture=ATLAS, tint=tint, mask=True, double_sided=True, metallic=0.0, roughness=0.9))
    library.add(library['cabbage_leaf'].tinted('cabbage_red', (1.3, 0.72, 1.1)))
    library.add(library['cabbage_leaf'].tinted('cabbage_pale', (1.25, 1.3, 1.05)))
    library.add(library['hen_brown'].tinted('rooster_gold', (1.75, 1.4, 0.55)))
    library.add(library['mud'].tinted('compost_mud', (0.5, 0.46, 0.4), roughness=1.0))
    library.add(library['oak_weathered'].tinted('coop_red', (1.35, 0.62, 0.5), roughness=0.9))
    library.add(library['oak_weathered'].tinted('coop_grey', (0.95, 0.92, 0.88), roughness=0.95))
    library.add(library['oak_weathered'].tinted('lath', (1.2, 1.12, 1.0), roughness=0.95))
    library.add(library['oak_mid'].tinted('post_oak', (0.8, 0.74, 0.68), roughness=0.95))
    library.add(library['oak_weathered'].tinted('coop_shakes', (0.78, 0.76, 0.72), roughness=0.95, scale=0.7))
    library.add(library['stone_warm'].tinted('well_stone', (0.95, 0.93, 0.88)))
    library.add(library['stone_blocks'].tinted('bench_stone', (0.8, 0.82, 0.82)))
    library.add(library['stone_grey'].tinted('coping_stone', (1.12, 1.1, 1.05)))
    library.add(library['gravel'].tinted('path_gravel', (1.0, 0.96, 0.88)))
    library.add(library['flagstone'].tinted('path_flags', (0.95, 0.93, 0.88)))
    library.add(library['grass'].tinted('lawn', (0.92, 1.0, 0.82)))
    library.add(Material('straw', tint=(0.62, 0.5, 0.22), plain_roughness=1.0, double_sided=True))
