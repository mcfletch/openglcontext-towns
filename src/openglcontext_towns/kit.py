"""The material set the kit draws with, and the textures made in code (leaded glass)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.facades import BAY, STYLES, TIMBERS, TONES, bake_facades, bake_light_pool
from openglcontext_towns.leafcards import ATLAS, CLUMPS, bake_clump_cards
from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['kit_library', 'bake_generated']


def bake_generated(directory: Path) -> None:
    """Write the textures that are drawn rather than photographed, if they are not there yet."""
    target = Path(directory)
    if (target / 'awning_red_nor_gl.jpg').exists():
        return
    _bake_cloth(target)
    size = 512
    cells_x, cells_y = 3, 4
    lead = 7
    y, x = np.mgrid[0:size, 0:size]
    fx = (x % (size // cells_x)).astype('f4')
    fy = (y % (size // cells_y)).astype('f4')
    cw, ch = size // cells_x, size // cells_y
    edge = np.minimum(np.minimum(fx, cw - fx), np.minimum(fy, ch - fy))
    is_lead = edge < lead / 2
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, (size // 8, size // 8)).astype('f4')
    noise = np.kron(noise, np.ones((8, 8), dtype='f4'))
    tint = 0.5 + 0.12 * np.sin(x / 70.0 + y / 90.0) + 0.04 * noise
    glass = np.stack([0.20 * tint, 0.30 * tint + 0.04, 0.33 * tint + 0.05], axis=2)
    leadc = np.stack([0.20 + 0 * tint, 0.20 + 0 * tint, 0.22 + 0 * tint], axis=2)
    image = np.where(is_lead[..., None], leadc, glass)
    Image.fromarray((np.clip(image, 0, 1) * 255).astype('u1')).save(target / 'leaded_glass_diff.jpg', quality=92)
    height = np.clip(edge / (lead / 2 + 3.0), 0, 1)
    gy, gx = np.gradient(height)
    normal = np.stack([-gx * 6.0, gy * 6.0, np.ones_like(gx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    Image.fromarray(((normal * 0.5 + 0.5) * 255).astype('u1')).save(target / 'leaded_glass_nor_gl.jpg', quality=95)
    rough = np.where(is_lead, 0.55, 0.06 + 0.04 * np.abs(noise))
    arm = np.stack([np.full_like(rough, 1.0), rough, np.where(is_lead, 0.9, 0.0)], axis=2)
    Image.fromarray((np.clip(arm, 0, 1) * 255).astype('u1')).save(target / 'leaded_glass_arm.jpg', quality=95)


def kit_library(textures: Path) -> MaterialLibrary:
    """The materials, with textures read from ``textures``."""
    bake_generated(textures)
    library = MaterialLibrary(textures)

    def add(name: str, texture: str, diffuse: str | None = None, scale: float = 1.5, grain: str = 'v',
            **extra: object) -> None:
        library.add(Material(name, texture=texture, diffuse=diffuse or name, scale=scale, grain=grain,
                             **extra))  # type: ignore[arg-type]

    for tone in ('white', 'cream', 'ochre', 'pink', 'sage', 'terracotta', 'grey', 'worn'):
        source = 'worn_plaster_wall' if tone == 'worn' else 'grey_plaster' if tone == 'grey' else 'white_plaster_rough_01'
        add('plaster_' + tone, source, scale=2.2)
    bake_facades(textures)
    bake_light_pool(textures)
    bake_clump_cards(textures)
    for tone in TONES:
        for style in STYLES:
            for suffix in TIMBERS:
                for prefix in ('facade', 'wall'):
                    name = '%s_%s_%s%s' % (prefix, tone, style, suffix)
                    library.add(Material(name, texture=name, scale=BAY, metallic=0.0, roughness=0.9))
    for tone, source, scale in (('red', 'clay_roof_tiles_02', 1.3), ('orange', 'clay_roof_tiles_03', 1.3),
                                ('brown', 'clay_roof_tiles', 1.4)):
        add('roof_tile_' + tone, source, scale=scale)
        library.add(Material('roof_tile_%s_ridge' % tone, texture=source, diffuse='roof_tile_' + tone,
                             scale=scale * 0.6, tint=(0.85, 0.8, 0.78)))
    add('roof_slate', 'roof_slates_02', scale=1.6)
    library.add(Material('roof_slate_ridge', texture='roof_slates_02', diffuse='roof_slate', scale=1.0,
                         tint=(0.8, 0.8, 0.82)))
    add('thatch_gold', 'reed_roof_04', scale=2.2)
    library.add(Material('thatch_edge', texture='reed_roof_04', diffuse='thatch_gold', scale=1.0, grain='v'))
    add('thatch_grey', 'reed_roof_03', scale=2.2)
    library.add(Material('thatch_grey_ridge', texture='reed_roof_03', diffuse='thatch_grey', scale=1.4,
                         tint=(0.9, 0.85, 0.75)))
    library.add(Material('thatch_gold_ridge', texture='reed_roof_04', diffuse='thatch_gold', scale=1.4,
                         tint=(0.9, 0.85, 0.75)))
    add('oak_dark', 'old_planks_02', scale=0.9)
    add('oak_mid', 'old_planks_02', scale=0.9)
    add('oak_red', 'old_planks_02', scale=0.9)
    add('oak_weathered', 'brown_planks_03', scale=0.9)
    library.add(Material('roof_edge', texture='old_planks_02', diffuse='oak_dark', scale=0.9))
    add('door_oak', 'wooden_gate', scale=1.3)
    for colour in ('green', 'blue', 'red'):
        add('shutter_' + colour, 'worn_shutter', scale=0.9, grain='u')
    add('shutter_brown', 'worn_shutter', scale=0.9, grain='u')
    add('shutter_white', 'worn_shutter', scale=0.9, grain='u')
    add('stone_warm', 'old_stone_wall', scale=1.8)
    add('stone_grey', 'stone_wall', scale=1.6)
    add('stone_blocks', 'sandstone_blocks_05', scale=1.6)
    add('stone_dark', 'rock_wall_08', scale=1.8)
    add('stone_granite', 'stone_wall', scale=1.5)
    add('stone_rubble', 'rustic_stone_wall', scale=1.8)
    add('rock_strata', 'cliff_side', scale=3.2)
    add('rock_cracked', 'marble_cliff_02', scale=3.0)
    add('rock_pale', 'rock_boulder_dry', scale=1.8)
    library.add(Material('stone_step', texture='stone_wall', diffuse='stone_dark', scale=1.2, tint=(1.0, 0.97, 0.92)))
    library.add(Material('brick_chimney', texture='castle_brick_07', scale=1.1))
    add('cobble_warm', 'cobblestone_floor_01', scale=1.0)
    add('dirt_dark', 'brown_mud', scale=2.5)
    add('flagstone', 'stone_tiles', scale=1.4)
    add('roof_planks', 'roof_planks', diffuse='roof_planks', scale=1.5)
    add('gravel', 'gravel_ground_01', scale=1.6)
    library.add(Material('soil', tint=(0.16, 0.11, 0.07), plain_roughness=1.0))
    library.add(Material('hedge', tint=(0.10, 0.25, 0.07), plain_roughness=0.9))
    #: An opening seen from far off: a carriage arch or an arcade bay, painted dark in the coarse builds.
    library.add(Material('opening_dark', tint=(0.04, 0.035, 0.03), plain_roughness=0.95))
    add('cobble_grey', 'cobblestone_floor_08', scale=1.0)
    library.add(Material('sign_board', texture='old_planks_02', diffuse='oak_mid', scale=0.7))
    library.add(Material('glass', texture='leaded_glass', diffuse='leaded_glass', scale=0.45,
                         roughness=1.0, metallic=1.0))
    library.add(Material('light_pool', texture='light_pool', alpha=0.99, double_sided=True, scale=1.0, metallic=0.0, roughness=1.0,
                         emissive=(0.5, 0.3, 0.12)))
    library.add(Material('glass_lit', texture='leaded_glass', diffuse='leaded_glass', scale=0.45, roughness=1.0, metallic=1.0,
                         tint=(1.0, 0.85, 0.55), emissive=(1.0, 0.58, 0.2)))
    library.add(Material('iron', tint=(0.07, 0.07, 0.08), plain_roughness=0.55, plain_metallic=0.85))
    library.add(Material('plain_dark', tint=(0.025, 0.02, 0.018), plain_roughness=1.0))
    library.add(Material('clay_pot', tint=(0.55, 0.28, 0.2), plain_roughness=0.9))
    library.add(Material('plaster_damaged', texture='damaged_plaster', diffuse='plaster_damaged', scale=1.2))
    library.add(Material('brick_patch', texture='rough_plaster_brick', diffuse='brick_patch', scale=0.9))
    library.add(Material('grass', texture='leafy_grass', diffuse='grass', scale=2.5))
    library.add(Material('grass_dry', texture='grass_path_2', diffuse='grass_dry', scale=2.5))
    library.add(Material('yard_mud', texture='brown_mud_leaves_01', diffuse='mud_leaves', scale=2.2))
    library.add(Material('mud', texture='brown_mud', diffuse='dirt_dark', scale=1.6, tint=(1.0, 0.92, 0.82)))
    library.add(Material('stain', tint=(0.07, 0.055, 0.04), plain_roughness=1.0, alpha=0.999))
    library.add(Material('hedge_core', texture='leafy_grass', diffuse='grass', tint=(0.32, 0.46, 0.26), scale=0.8))
    library.add(Material('sail', texture='white_plaster_rough_01', diffuse='plaster_white', tint=(0.92, 0.88, 0.78), double_sided=True, scale=2.0))
    library.add(Material('cobble_wet', texture='cobblestone_floor_01', diffuse='cobble_warm', tint=(0.55, 0.57, 0.62), scale=1.0,
                         roughness=0.35))
    library.add(Material('puddle', tint=(0.07, 0.09, 0.10), plain_roughness=0.03, plain_metallic=0.0))
    library.add(Material('hay', tint=(0.46, 0.36, 0.14), plain_roughness=1.0))
    library.add(Material('sack', tint=(0.30, 0.24, 0.16), plain_roughness=1.0))
    library.add(Material('manure', tint=(0.12, 0.085, 0.05), plain_roughness=1.0))
    library.add(Material('rubbish', tint=(0.22, 0.19, 0.15), plain_roughness=1.0))
    library.add(Material('interior', tint=(0.10, 0.07, 0.05), emissive=(0.05, 0.03, 0.015), plain_roughness=1.0))
    library.add(Material('curtain', tint=(0.62, 0.52, 0.40), plain_roughness=1.0, double_sided=True))
    library.add(Material('ivy', tint=(0.10, 0.26, 0.07), plain_roughness=0.8))
    library.add(Material('ivy_light', tint=(0.20, 0.38, 0.10), plain_roughness=0.8))
    library.add(Material('trim_white', tint=(0.86, 0.84, 0.78), plain_roughness=0.7))
    library.add(Material('overlay_line', tint=(1.0, 1.0, 1.0), plain_roughness=1.0, alpha=0.85, double_sided=True))
    library.add(Material('overlay_heat', tint=(1.0, 1.0, 1.0), plain_roughness=1.0, alpha=0.45, double_sided=True))
    library.add(Material('overlay_zone', tint=(1.0, 1.0, 1.0), plain_roughness=1.0, alpha=0.55, double_sided=True))
    library.add(Material('water', tint=(0.05, 0.13, 0.15), plain_roughness=0.04))
    library.add(Material('clock_face', tint=(0.86, 0.80, 0.62), plain_roughness=0.5))
    library.add(Material('gold', tint=(0.85, 0.62, 0.16), plain_roughness=0.35, plain_metallic=0.9))
    for clump in CLUMPS:
        library.add(Material('clump_' + clump, texture=ATLAS, mask=True, double_sided=True, metallic=0.0, roughness=0.9))
    library.add(Material('loaf', tint=(0.55, 0.36, 0.14), plain_roughness=0.9))
    library.add(Material('meat', tint=(0.50, 0.12, 0.10), plain_roughness=0.6))
    library.add(Material('forge_glow', tint=(1.0, 0.45, 0.12), emissive=(1.0, 0.38, 0.08), plain_roughness=0.8))
    library.add(Material('leaf_light', tint=(0.26, 0.42, 0.12), plain_roughness=0.85))
    library.add(Material('leaf_dark', tint=(0.09, 0.22, 0.07), plain_roughness=0.85))
    library.add(Material('leaf', tint=(0.14, 0.30, 0.08), plain_roughness=0.85))
    library.add(Material('flower_red', tint=(0.75, 0.08, 0.06), plain_roughness=0.7))
    library.add(Material('flower_yellow', tint=(0.9, 0.7, 0.1), plain_roughness=0.7))
    library.add(Material('flower_white', tint=(0.9, 0.88, 0.8), plain_roughness=0.7))
    library.add(Material('flower_pink', tint=(0.85, 0.35, 0.5), plain_roughness=0.7))
    library.add(Material('lamp', tint=(1.0, 0.8, 0.45), emissive=(1.0, 0.65, 0.2), plain_roughness=0.3))
    for colour in ('red', 'blue', 'green', 'ochre'):
        library.add(Material('awning_' + colour, texture='awning_' + colour, diffuse='awning_' + colour,
                             scale=0.9, double_sided=True, roughness=1.0, metallic=0.0))
    # wayside pieces: weathered bone, dyed and undyed cloth hung out or worn by a scarecrow, and rope
    library.add(Material('bone_weathered', tint=(0.74, 0.69, 0.55), plain_roughness=0.75))
    library.add(Material('cloth_linen', tint=(0.72, 0.68, 0.58), plain_roughness=1.0, double_sided=True))
    library.add(Material('cloth_madder', tint=(0.50, 0.15, 0.11), plain_roughness=1.0, double_sided=True))
    library.add(Material('cloth_woad', tint=(0.16, 0.24, 0.42), plain_roughness=1.0, double_sided=True))
    library.add(Material('cloth_weld', tint=(0.66, 0.54, 0.16), plain_roughness=1.0, double_sided=True))
    library.add(Material('cloth_russet', tint=(0.34, 0.22, 0.12), plain_roughness=1.0, double_sided=True))
    library.add(Material('rope', tint=(0.42, 0.33, 0.20), plain_roughness=1.0))
    library.add(Material('stone_monolith', texture='stone_wall', diffuse='stone_granite', scale=4.5))
    return library


def _bake_cloth(target: Path) -> None:
    """Striped canvas, for awnings, with a woven normal map."""
    size = 256
    y, x = np.mgrid[0:size, 0:size]
    stripe = ((x // 32) % 2).astype('f4')
    weave = 0.5 + 0.5 * np.sin(x * 0.9) * np.sin(y * 0.9)
    rng = np.random.default_rng(3)
    grain = rng.normal(0, 0.03, (size, size)).astype('f4')
    palettes = {'red': ((0.62, 0.12, 0.10), (0.88, 0.82, 0.70)), 'blue': ((0.14, 0.28, 0.55), (0.88, 0.84, 0.74)),
                'green': ((0.18, 0.42, 0.22), (0.88, 0.84, 0.72)), 'ochre': ((0.82, 0.58, 0.14), (0.86, 0.80, 0.68))}
    for name, (a, b) in palettes.items():
        colour = np.where(stripe[..., None] > 0.5, np.array(b, 'f4'), np.array(a, 'f4'))
        colour = colour * (0.92 + 0.08 * weave[..., None]) + grain[..., None]
        Image.fromarray((np.clip(colour, 0, 1) * 255).astype('u1')).save(target / ('awning_%s_diff.jpg' % name), quality=92)
    gy, gx = np.gradient(weave)
    normal = np.stack([-gx * 1.2, gy * 1.2, np.ones_like(gx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    for name in palettes:
        Image.fromarray(((normal * 0.5 + 0.5) * 255).astype('u1')).save(target / ('awning_%s_nor_gl.jpg' % name), quality=95)
        arm = np.stack([np.ones((size, size)), np.full((size, size), 0.9), np.zeros((size, size))], axis=2)
        Image.fromarray((arm * 255).astype('u1')).save(target / ('awning_%s_arm.jpg' % name), quality=95)
