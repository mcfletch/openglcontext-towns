"""The CC0 texture sets the kit draws with: fetch them from Poly Haven, grade them, find them.

``oglc-towns-textures fetch`` downloads the photographed sets, ``bake`` writes the colour
graded variants (limewashes, ochres, aged tiles) beside them, and ``all`` does both.
:func:`texture_directory` is where the kit looks: ``$OPENGLCONTEXT_TOWNS_TEXTURES`` or
``~/.cache/openglcontext_towns/textures``. :func:`synthetic` writes flat stand-ins for every
name, so tests and CI run with no download.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.files import write_text

__all__ = ['SETS', 'VARIANTS', 'texture_directory', 'fetch', 'bake', 'synthetic', 'main']

API = 'https://api.polyhaven.com/files/'
AGENT = {'User-Agent': 'openglcontext_towns-texture-fetch/0.1'}
MAPS = {'Diffuse': 'diff', 'nor_gl': 'nor_gl', 'arm': 'arm'}
#: The sets also read at a second size, saved as ``<name>_<size>_<map>.jpg``: walls a hero building shows from arm's length.
LARGE = {'stone_wall': '2k'}

#: The Poly Haven sets read (CC0): plaster, timber, roofs, stone and ground.
SETS = (
    'white_plaster_rough_01', 'white_plaster_rough_02', 'yellow_plaster', 'red_plaster_weathered',
    'worn_plaster_wall', 'clay_plaster', 'grey_plaster', 'damaged_plaster', 'plastered_wall_03',
    'rough_plaster_brick',
    'medieval_wood', 'weathered_peeling_timber', 'beam_wall_01', 'dark_planks', 'oak_wood_planks',
    'old_planks_02', 'brown_planks_03', 'worn_shutter', 'wooden_gate',
    'clay_roof_tiles', 'clay_roof_tiles_02', 'clay_roof_tiles_03', 'roof_tiles', 'grey_roof_tiles',
    'red_slate_roof_tiles_01', 'roof_slates_02', 'thatch_roof_angled', 'reed_roof_03', 'reed_roof_04',
    'roof_planks',
    'medieval_wall_01', 'medieval_wall_02', 'medieval_blocks_02', 'old_stone_wall', 'stone_wall',
    'castle_brick_07', 'rustic_stone_wall', 'rock_wall_08', 'mossy_stone_wall', 'sandstone_blocks_05',
    'cobblestone_floor_01', 'patterned_cobblestone', 'cobblestone_large_01', 'mossy_cobblestone',
    'brown_mud', 'cobblestone_floor_08',
    'stone_tiles', 'gravel_ground_01', 'leafy_grass', 'grass_path_2', 'brown_mud_leaves_01', 'forrest_ground_01',
    'cliff_side', 'marble_cliff_02', 'rock_boulder_dry',
)

#: variant: (source set, tint, low luma, high luma, saturation)
VARIANTS: dict[str, tuple[str, tuple[float, float, float], float, float, float]] = {
    'plaster_white': ('white_plaster_rough_01', (1.0, 0.98, 0.93), 0.52, 0.86, 0.3),
    'plaster_cream': ('white_plaster_rough_01', (1.0, 0.92, 0.74), 0.48, 0.84, 0.5),
    'plaster_ochre': ('white_plaster_rough_01', (1.0, 0.78, 0.42), 0.40, 0.78, 0.9),
    'plaster_pink': ('white_plaster_rough_01', (1.0, 0.78, 0.70), 0.46, 0.82, 0.6),
    'plaster_sage': ('white_plaster_rough_02', (0.88, 0.95, 0.80), 0.55, 0.90, 0.5),
    'plaster_terracotta': ('white_plaster_rough_01', (1.0, 0.66, 0.50), 0.42, 0.85, 1.0),
    'plaster_grey': ('grey_plaster', (0.92, 0.93, 0.95), 0.45, 0.88, 0.3),
    'plaster_worn': ('worn_plaster_wall', (1.0, 0.95, 0.85), 0.45, 0.92, 0.6),
    'roof_tile_red': ('clay_roof_tiles_02', (1.0, 0.86, 0.80), 0.14, 0.62, 1.1),
    'roof_tile_orange': ('clay_roof_tiles_03', (1.0, 0.88, 0.78), 0.16, 0.66, 1.1),
    'roof_tile_brown': ('clay_roof_tiles', (0.95, 0.85, 0.78), 0.10, 0.52, 1.0),
    'roof_slate': ('roof_slates_02', (0.92, 0.96, 1.05), 0.12, 0.46, 0.5),
    'thatch_gold': ('reed_roof_04', (1.0, 0.92, 0.78), 0.42, 0.95, 0.9),
    'thatch_grey': ('reed_roof_03', (0.95, 0.92, 0.86), 0.38, 0.85, 0.7),
    'oak_dark': ('old_planks_02', (0.62, 0.50, 0.40), 0.12, 0.55, 0.7),
    'oak_red': ('old_planks_02', (0.78, 0.22, 0.15), 0.14, 0.58, 1.2),
    'oak_mid': ('old_planks_02', (0.85, 0.68, 0.50), 0.18, 0.70, 0.8),
    'oak_weathered': ('brown_planks_03', (0.9, 0.82, 0.72), 0.22, 0.70, 0.5),
    'door_oak': ('wooden_gate', (1.0, 0.9, 0.8), 0.15, 0.75, 0.9),
    'shutter_green': ('worn_shutter', (0.40, 0.65, 0.45), 0.25, 0.80, 1.4),
    'shutter_blue': ('worn_shutter', (0.35, 0.50, 0.75), 0.25, 0.80, 1.4),
    'shutter_brown': ('worn_shutter', (0.55, 0.38, 0.24), 0.2, 0.62, 0.9),
    'shutter_white': ('worn_shutter', (0.95, 0.94, 0.88), 0.5, 0.92, 0.2),
    'stone_granite': ('stone_wall', (0.82, 0.84, 0.86), 0.22, 0.68, 0.2),
    'stone_rubble': ('rustic_stone_wall', (1.0, 0.93, 0.82), 0.28, 0.80, 0.6),
    'shutter_red': ('worn_shutter', (0.75, 0.30, 0.25), 0.25, 0.80, 1.4),
    'stone_warm': ('old_stone_wall', (1.0, 0.92, 0.80), 0.30, 0.90, 0.7),
    'stone_grey': ('stone_wall', (0.92, 0.94, 0.98), 0.30, 0.88, 0.3),
    'stone_blocks': ('sandstone_blocks_05', (1.0, 0.94, 0.84), 0.34, 0.80, 0.7),
    'stone_dark': ('rock_wall_08', (0.95, 0.95, 1.0), 0.18, 0.60, 0.4),
    'plaster_damaged': ('damaged_plaster', (1.0, 0.92, 0.80), 0.30, 0.80, 0.7),
    'brick_patch': ('rough_plaster_brick', (1.0, 0.88, 0.76), 0.20, 0.70, 0.9),
    'grass': ('leafy_grass', (0.85, 0.95, 0.62), 0.24, 0.62, 1.1),
    'grass_dry': ('grass_path_2', (0.95, 0.9, 0.65), 0.25, 0.65, 0.9),
    'mud_leaves': ('brown_mud_leaves_01', (0.95, 0.85, 0.75), 0.10, 0.45, 0.8),
    'flagstone': ('stone_tiles', (0.96, 0.95, 0.92), 0.34, 0.72, 0.4),
    'gravel': ('gravel_ground_01', (0.98, 0.94, 0.88), 0.30, 0.68, 0.5),
    'dirt_dark': ('brown_mud', (0.95, 0.85, 0.75), 0.10, 0.40, 0.7),
    'cobble_warm': ('cobblestone_floor_01', (1.0, 0.95, 0.86), 0.28, 0.66, 0.7),
    'cobble_grey': ('cobblestone_floor_08', (0.96, 0.96, 1.0), 0.30, 0.68, 0.5),
    'rock_strata': ('cliff_side', (0.88, 0.86, 0.84), 0.28, 0.82, 0.16),
    'rock_cracked': ('marble_cliff_02', (0.92, 0.88, 0.82), 0.30, 0.80, 0.4),
    'rock_pale': ('rock_boulder_dry', (0.92, 0.90, 0.86), 0.30, 0.80, 0.7),
}


def texture_directory() -> Path:
    """Where the kit's maps are read from."""
    named = os.environ.get('OPENGLCONTEXT_TOWNS_TEXTURES')
    if named:
        return Path(named)
    return Path.home() / '.cache' / 'openglcontext_towns' / 'textures'


def _pick(files: dict, kind: str, size: str) -> str | None:
    entry = files.get(kind)
    if not entry:
        return None
    return ((entry.get(size) or {}).get('jpg') or {}).get('url')


def fetch(out: Path, names: tuple[str, ...] | None = None) -> list[str]:
    """Download the sets into ``out``; returns the names that failed."""
    out.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    credits = []
    for name in names or SETS:
        try:
            request = urllib.request.Request(API + name, headers=AGENT)  # noqa: S310 fixed https API
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 fixed https API
                files = json.load(response)
            sizes = [('1k', name)]
            if name in LARGE:
                sizes.append((LARGE[name], '%s_%s' % (name, LARGE[name])))
            for (size, stem), (kind, suffix) in itertools.product(sizes, MAPS.items()):
                target = out / ('%s_%s.jpg' % (stem, suffix))
                if target.exists():
                    continue
                url = _pick(files, kind, size)
                if url is None:
                    raise OSError('no %s map at %s' % (kind, size))
                with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as got:  # noqa: S310 url from the API
                    data = got.read()
                partial = target.with_suffix('.part')
                partial.write_bytes(data)
                partial.replace(target)
            credits.append('%s: https://polyhaven.com/a/%s (CC0)' % (name, name))
        except (OSError, ValueError) as error:
            print('%s: %s' % (name, error), file=sys.stderr)
            failed.append(name)
    write_text(out / 'credits.txt', '\n'.join(credits) + '\n')
    return failed


def grade(source: Path, tint: tuple[float, float, float], low: float, high: float,
          saturation: float) -> Image.Image:
    """A colour map with its levels stretched to [low, high], tinted and re-saturated."""
    pixels = np.asarray(Image.open(source).convert('RGB'), dtype='f4') / 255.0
    luma = pixels @ np.array([0.299, 0.587, 0.114], dtype='f4')
    low_value, high_value = np.percentile(luma, [2, 98])
    scale = (high - low) / max(high_value - low_value, 1e-3)
    stretched = np.clip((luma - low_value) * scale + low, 0, 1)
    chroma = (pixels - luma[..., None]) * saturation
    base = stretched[..., None] * np.asarray(tint, dtype='f4')
    result = np.clip(base + chroma * (stretched / np.maximum(luma, 1e-3))[..., None] * 0.6, 0, 1)
    return Image.fromarray((result * 255).astype('u1'))


def bake(directory: Path) -> None:
    """Write each variant's colour map beside the sets it is graded from."""
    for name, (source, tint, low, high, saturation) in VARIANTS.items():
        grade(directory / ('%s_diff.jpg' % source), tint, low, high, saturation).save(
            directory / ('%s_diff.jpg' % name), quality=90)


def synthetic(directory: Path, size: int = 32) -> None:
    """Flat stand-ins for every set and variant, so geometry tests run without a download."""
    directory.mkdir(parents=True, exist_ok=True)
    flat = {'diff': (150, 140, 130), 'nor_gl': (128, 128, 255), 'arm': (255, 200, 0)}
    names = set(SETS) | set(VARIANTS)
    for name in names:
        for kind, colour in flat.items():
            target = directory / ('%s_%s.jpg' % (name, kind))
            if not target.exists():
                Image.new('RGB', (size, size), colour).save(target, quality=80)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('fetch', 'bake', 'all'))
    parser.add_argument('--out', type=Path, default=None, help='texture directory (default: %s)' % texture_directory())
    args = parser.parse_args(argv)
    out = args.out or texture_directory()
    failed: list[str] = []
    if args.command in ('fetch', 'all'):
        failed = fetch(out)
    if args.command in ('bake', 'all'):
        bake(out)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
