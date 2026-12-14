"""The crops a field carries and the ground pictures drawn for them: colour, normal and arm maps made in code.

Each picture is one repeating tile of ground, :data:`TILE` metres on a side, with its rows running along the picture's
horizontal axis so a field turns them to any direction by turning the texture coordinates. Every map is periodic, since the
noise is filtered in the frequency domain, so neighbouring tiles join without a seam.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['Crop', 'CROPS', 'HEADLAND', 'HEDGE', 'VARIANTS', 'TILE', 'bake_crops', 'add_crop_materials', 'crop_material']

#: The side of the picture of a crop with rows, metres.
TILE = 4.0
#: The suffixes of the colour variants a field's strips take, and the tint each multiplies the picture by.
VARIANTS: dict[str, tuple[float, float, float]] = {'a': (1.0, 1.0, 1.0), 'b': (0.80, 0.88, 0.74), 'c': (1.14, 1.07, 0.88)}
#: The name of the trodden grass and earth round the edge of a field.
HEADLAND = 'headland'
#: The name of the hedge's leaf picture, which repeats every :data:`HEDGE_TILE` metres along and up the hedge.
HEDGE = 'hedge'
HEDGE_TILE = 2.0
#: The version of the drawing code: pictures written by another version are drawn again.
PICTURES_VERSION = 2


@dataclass(frozen=True)
class Crop:
    """What one kind of field looks like.

    ``material`` is the base material name (``crop_wheat``); ``crop_wheat_a`` to ``_c`` are its strip variants.
    ``row_spacing`` is the distance between rows in metres (0 where the ground has none), ``colour`` the mean sRGB colour of
    the picture, ``season_height`` how tall the standing crop is in metres, ``tile`` the metres one picture covers and
    ``reaped`` whether the crop is cut and stooked (a cereal) or stands cut already (stubble).
    """

    name: str
    material: str
    row_spacing: float
    colour: tuple[int, int, int]
    colour_note: str
    season_height: float
    tile: float = TILE
    reaped: bool = False


CROPS: dict[str, Crop] = {c.name: c for c in (
    Crop('wheat', 'crop_wheat', 0.17, (164, 128, 64), 'ripening gold, fine rows, darker between them', 0.95, reaped=True),
    Crop('barley', 'crop_barley', 0.18, (161, 147, 96), 'pale straw with a silver sheen from the bearded ears', 0.85, reaped=True),
    Crop('oats', 'crop_oats', 0.20, (129, 127, 78), 'grey-green, loose and feathery', 1.0, reaped=True),
    Crop('beans', 'crop_beans', 0.50, (83, 86, 47), 'dark green bushes in wide rows over bare earth, with white blossom', 0.8),
    Crop('flax', 'crop_flax', 0.17, (107, 117, 86), 'blue-green, speckled with pale blue flowers', 0.7),
    Crop('ploughed', 'crop_ploughed', 0.50, (83, 60, 41), 'dark brown furrows with lighter ridges', 0.0),
    Crop('stubble', 'crop_stubble', 0.17, (144, 121, 80), 'pale cut straw in rows over earth', 0.12),
    Crop('fallow', 'crop_fallow', 0.0, (100, 97, 52), 'weeds and bare earth in patches, olive-brown', 0.3, tile=6.0),
    Crop('pasture', 'crop_pasture', 0.0, (87, 123, 52), 'short close grass with clover', 0.1, tile=6.0),
    Crop('meadow', 'crop_meadow', 0.0, (141, 156, 69), 'tall yellow-green grass full of buttercup and clover', 0.7, tile=6.0),
)}


def crop_material(crop: str, variant: str = 'a') -> str:
    """The name of the material for ``crop`` in strip colour ``variant`` (``'a'``, ``'b'`` or ``'c'``)."""
    return '%s_%s' % (CROPS[crop].material, variant)


# -- drawing ------------------------------------------------------------------------------------------------------------

def _noise(rng: np.random.Generator, size: int, along: float, across: float) -> np.ndarray:
    """Periodic noise of unit deviation, correlated over ``along`` pixels horizontally and ``across`` pixels vertically."""
    white = rng.standard_normal((size, size))
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    gain = np.exp(-2.0 * np.pi ** 2 * ((fx * along) ** 2 + (fy * across) ** 2))
    out = np.fft.ifft2(np.fft.fft2(white) * gain).real
    return out / max(float(out.std()), 1e-9)


def _smooth(x: np.ndarray, lo: float | np.ndarray, hi: float | np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _mix(a: tuple[int, int, int] | np.ndarray, b: tuple[int, int, int] | np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype='f4') / 255.0 * (1.0 - t[..., None]) + np.asarray(b, dtype='f4') / 255.0 * t[..., None]


def _rows(rng: np.random.Generator, size: int, count: int) -> np.ndarray:
    """A 0..1 ridge profile with ``count`` rows down the picture, wandering a little along their length."""
    v = np.arange(size, dtype='f4')[:, None] / size * count
    wander = _noise(rng, size, size / 3.0, size / 24.0) * 0.07
    return 0.5 + 0.5 * np.cos(2.0 * np.pi * (v + wander))


def _row_crop(rng: np.random.Generator, size: int, k: float, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The colour and height pictures of a crop in rows: plants over earth, each with its streaks, speckle and flowers."""
    spec = _ROWS[name]
    count = max(2, round(TILE / CROPS[name].row_spacing))
    ridge = _rows(rng, size, count)
    n_fine = _noise(rng, size, 1.2 * k, 1.2 * k)
    n_streak = _noise(rng, size, 14.0 * k, 1.0 * k)
    n_patch = _noise(rng, size, 40.0 * k, 40.0 * k)
    cover = np.clip(spec.cover + 0.10 * n_patch, 0.05, 0.98)
    plant = _smooth(ridge, 1.0 - cover, np.minimum(1.0, 1.0 - cover + spec.soft))
    plant = np.clip(plant * (0.85 + 0.15 * n_streak), 0.0, 1.0)
    soil_tone = np.clip(0.5 + 0.25 * _noise(rng, size, 3.0 * k, 3.0 * k), 0.0, 1.0)
    soil = _mix(spec.soil_dark, spec.soil_light, soil_tone)
    leaf = _mix(spec.dark, spec.light, np.clip(0.5 + 0.22 * n_streak + 0.14 * n_patch + 0.1 * n_fine, 0.0, 1.0))
    colour = soil * (1.0 - plant[..., None]) + leaf * plant[..., None]
    if spec.speck_amount > 0.0:
        speck = _smooth(_noise(rng, size, 1.6 * k, 1.6 * k), 2.6 - 4.0 * spec.speck_amount, 3.2 - 4.0 * spec.speck_amount)
        colour = colour * (1.0 - 0.8 * (speck * plant)[..., None]) + np.asarray(spec.speck, 'f4') / 255.0 * 0.8 * (speck * plant)[..., None]
    if spec.flower_amount > 0.0:
        flower = _smooth(_noise(rng, size, 2.0 * k, 2.0 * k), 3.0 - 3.0 * spec.flower_amount, 3.4 - 3.0 * spec.flower_amount)
        colour = colour * (1.0 - (flower * plant)[..., None]) + np.asarray(spec.flower, 'f4') / 255.0 * (flower * plant)[..., None]
    # the passes of the drill: bands a third of the picture wide that stay readable from far enough off for the rows themselves to blur
    v = np.arange(size, dtype='f4')[:, None] / size
    passes = np.tanh(2.5 * np.cos(2.0 * np.pi * (3.0 * v + 0.07 * _noise(rng, size, size / 3.0, size / 24.0))))
    colour = colour * (1.0 + 0.10 * passes)[..., None]
    height = plant * (0.55 + 0.25 * n_fine) + 0.1 * ridge
    return colour, height


@dataclass(frozen=True)
class _RowLook:
    """How a crop in rows is drawn: the share of a row interval the plants fill and how sharply that ends, the colours of the
    earth and the plants, and the speckle and flowers over them (each as a colour and the share of the plants it covers)."""

    cover: float
    soft: float
    soil_dark: tuple[int, int, int]
    soil_light: tuple[int, int, int]
    dark: tuple[int, int, int]
    light: tuple[int, int, int]
    speck: tuple[int, int, int] = (0, 0, 0)
    speck_amount: float = 0.0
    flower: tuple[int, int, int] = (0, 0, 0)
    flower_amount: float = 0.0


_ROWS: dict[str, _RowLook] = {
    'wheat': _RowLook(0.92, 0.3, (70, 50, 30), (110, 84, 50), (176, 128, 46), (244, 200, 104), speck=(248, 220, 136), speck_amount=0.22),
    'barley': _RowLook(0.92, 0.3, (86, 68, 44), (120, 98, 66), (176, 166, 94), (230, 222, 154), speck=(242, 240, 218), speck_amount=0.30),
    'oats': _RowLook(0.88, 0.35, (70, 56, 36), (106, 88, 58), (116, 130, 62), (188, 194, 124), speck=(216, 216, 180), speck_amount=0.18),
    'beans': _RowLook(0.6, 0.3, (66, 46, 32), (122, 94, 64), (24, 56, 22), (96, 148, 62), speck=(24, 28, 22), speck_amount=0.10,
                      flower=(236, 236, 226), flower_amount=0.12),
    'flax': _RowLook(0.88, 0.3, (70, 54, 36), (106, 86, 58), (84, 118, 82), (150, 178, 140), flower=(138, 168, 224), flower_amount=0.30),
    'stubble': _RowLook(0.56, 0.5, (98, 78, 52), (142, 116, 78), (170, 144, 86), (222, 198, 134), speck=(236, 220, 168), speck_amount=0.2),
}


def _ploughed(rng: np.random.Generator, size: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Furrows with rounded ridges, clods and the odd stone."""
    count = max(2, round(TILE / CROPS['ploughed'].row_spacing))
    ridge = _rows(rng, size, count) ** 1.3
    clods = _noise(rng, size, 3.0 * k, 3.0 * k)
    crumb = _noise(rng, size, 1.2 * k, 1.2 * k)
    patch = _noise(rng, size, 60.0 * k, 60.0 * k)
    tone = np.clip(0.12 + 0.62 * ridge + 0.12 * clods + 0.06 * crumb + 0.06 * patch, 0.0, 1.0)
    colour = _mix((52, 36, 24), (126, 94, 64), tone)
    stones = _smooth(_noise(rng, size, 1.5 * k, 1.5 * k), 3.2, 3.8)
    colour = colour * (1.0 - 0.7 * stones[..., None]) + np.asarray((160, 150, 136), 'f4') / 255.0 * 0.7 * stones[..., None]
    height = 0.7 * ridge + 0.2 * np.clip(0.5 + 0.2 * clods, 0, 1) + 0.1 * np.clip(0.5 + 0.2 * crumb, 0, 1)
    return colour, height


def _cover(rng: np.random.Generator, size: int, k: float, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Ground with no rows: fallow weeds and earth, short pasture, flowering meadow, trodden headland."""
    n_big = _noise(rng, size, 36.0 * k, 36.0 * k)
    n_mid = _noise(rng, size, 9.0 * k, 9.0 * k)
    n_fine = _noise(rng, size, 1.3 * k, 1.3 * k)
    n_blade = _noise(rng, size, 1.0 * k, 4.0 * k)
    if name == 'fallow':
        weeds = _smooth(0.5 * n_big + 0.6 * n_mid, -0.7, 0.6)
        earth = _mix((78, 58, 38), (150, 122, 86), np.clip(0.5 + 0.25 * n_mid + 0.15 * n_fine, 0, 1))
        green = _mix((52, 76, 26), (130, 142, 66), np.clip(0.5 + 0.25 * n_blade + 0.2 * n_mid, 0, 1))
        colour = earth * (1.0 - weeds[..., None]) + green * weeds[..., None]
        thistle = _smooth(_noise(rng, size, 2.0 * k, 2.0 * k), 3.0, 3.5)
        colour = colour * (1.0 - 0.7 * thistle[..., None]) + np.asarray((150, 110, 160), 'f4') / 255.0 * 0.7 * thistle[..., None]
        height = 0.4 * weeds + 0.2 * np.clip(0.5 + 0.2 * n_blade, 0, 1) + 0.4 * np.clip(0.5 + 0.2 * n_fine, 0, 1)
    elif name == 'pasture':
        tone = np.clip(0.5 + 0.2 * n_big + 0.14 * n_mid + 0.1 * n_blade, 0, 1)
        colour = _mix((58, 92, 34), (118, 154, 70), tone)
        clover = _smooth(n_mid + 0.4 * n_fine, 0.9, 1.6)
        colour = colour * (1.0 - 0.5 * clover[..., None]) + np.asarray((92, 140, 62), 'f4') / 255.0 * 0.5 * clover[..., None]
        daisy = _smooth(_noise(rng, size, 1.5 * k, 1.5 * k), 3.3, 3.8)
        colour = colour * (1.0 - daisy[..., None]) + np.asarray((236, 234, 220), 'f4') / 255.0 * daisy[..., None]
        height = np.clip(0.5 + 0.2 * n_blade + 0.15 * n_fine, 0, 1)
    elif name == 'meadow':
        tone = np.clip(0.5 + 0.22 * n_big + 0.16 * n_mid + 0.12 * n_blade, 0, 1)
        colour = _mix((92, 120, 44), (178, 184, 88), tone)
        for amount, flower in ((0.17, (238, 204, 44)), (0.09, (214, 98, 122)), (0.07, (238, 238, 226))):
            f = _smooth(_noise(rng, size, 1.7 * k, 1.7 * k), 3.2 - 6.0 * amount, 3.7 - 6.0 * amount)
            colour = colour * (1.0 - f[..., None]) + np.asarray(flower, 'f4') / 255.0 * f[..., None]
        height = np.clip(0.55 + 0.2 * n_blade + 0.15 * n_fine, 0, 1)
    else:
        trodden = _smooth(0.6 * n_big + 0.7 * n_mid, -0.4, 0.7)
        grass = _mix((52, 80, 30), (128, 144, 76), np.clip(0.5 + 0.25 * n_blade + 0.2 * n_mid, 0, 1))
        earth = _mix((86, 68, 44), (156, 130, 94), np.clip(0.5 + 0.25 * n_mid + 0.15 * n_fine, 0, 1))
        colour = grass * (1.0 - trodden[..., None]) + earth * trodden[..., None]
        height = 0.5 * (1.0 - trodden) * np.clip(0.5 + 0.2 * n_blade, 0, 1) + 0.5 * np.clip(0.5 + 0.2 * n_fine, 0, 1)
    return colour, height


def _hedge(rng: np.random.Generator, size: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Leaves of a hedge: dark gaps between clumps, mid and light green leaves over them, and a little blossom."""
    n_big = _noise(rng, size, 14.0 * k, 14.0 * k)
    n_mid = _noise(rng, size, 4.0 * k, 4.0 * k)
    n_leaf = _noise(rng, size, 1.1 * k, 1.1 * k)
    n_fine = _noise(rng, size, 0.6 * k, 0.6 * k)
    lit = np.clip(0.5 + 0.22 * n_big + 0.22 * n_mid + 0.18 * n_leaf, 0.0, 1.0)
    colour = _mix((16, 40, 14), (112, 146, 52), lit ** 1.2)
    gap = _smooth(0.5 * n_big + 0.5 * n_mid + 0.25 * n_leaf, 0.5, 1.4)
    colour = colour * (1.0 - 0.8 * gap[..., None])
    twig = _smooth(n_fine, 1.6, 2.4)
    colour = colour * (1.0 - 0.5 * twig[..., None]) + np.asarray((70, 52, 30), 'f4') / 255.0 * 0.5 * twig[..., None]
    blossom = _smooth(_noise(rng, size, 1.0 * k, 1.0 * k), 2.2, 2.8)
    colour = colour * (1.0 - 0.8 * blossom[..., None]) + np.asarray((238, 232, 220), 'f4') / 255.0 * 0.8 * blossom[..., None]
    height = np.clip(0.55 + 0.2 * n_mid + 0.2 * n_leaf - 0.4 * gap, 0.0, 1.0)
    return colour, height


def _normal_and_arm(colour: np.ndarray, height: np.ndarray, size: int, tile: float, relief: float) -> tuple[np.ndarray, np.ndarray]:
    """A tangent-space normal map from the periodic height picture and an ambient, roughness and metal map."""
    h = height * relief * (size / tile)         # pixels of height per metre of ground: relief is the metres the field varies by
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / 2.0
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) / 2.0
    normal = np.stack([-dx, dy, np.ones_like(dx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    ao = 0.55 + 0.45 * np.clip(height, 0.0, 1.0)
    rough = 0.93 + 0.05 * (1.0 - np.clip(height, 0.0, 1.0))
    arm = np.stack([ao, rough, np.zeros_like(ao)], axis=2)
    return normal * 0.5 + 0.5, arm


#: How far a crop's height picture stands proud of the ground, metres, for the normal map.
_RELIEF = {'wheat': 0.05, 'barley': 0.05, 'oats': 0.05, 'beans': 0.08, 'flax': 0.05, 'ploughed': 0.14, 'stubble': 0.04,
           'fallow': 0.08, 'pasture': 0.03, 'meadow': 0.06, HEADLAND: 0.04, HEDGE: 0.3}


def _write(directory: Path, name: str, colour: np.ndarray, normal: np.ndarray, arm: np.ndarray) -> None:
    for kind, image, quality in (('diff', colour, 90), ('nor_gl', normal, 95), ('arm', arm, 95)):
        target = directory / ('%s_%s.jpg' % (name, kind))
        partial = directory / ('%s_%s.part' % (name, kind))
        Image.fromarray((np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype('u1')).save(partial, format='JPEG', quality=quality)
        partial.replace(target)


def _stamped(directory: Path, size: int) -> bool:
    """Whether the pictures in ``directory`` were drawn by this version of the drawing code at ``size``."""
    marker = directory / 'crop_pictures.stamp'
    return marker.exists() and marker.read_text().strip() == '%d %d' % (PICTURES_VERSION, size)


def bake_crops(directory: Path, size: int = 1024) -> None:
    """Write ``crop_<name>_diff.jpg``, ``_nor_gl.jpg`` and ``_arm.jpg`` for each crop, for ``crop_headland`` and for ``crop_hedge``, where they are absent.

    ``size`` is the side of each picture in pixels. The pictures depend only on the crop's name, so every run draws the same ones; pictures drawn
    at another size or by an earlier version of the drawing code (``crop_pictures.stamp`` records which) are drawn again.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    k = size / 512.0
    current = _stamped(directory, size)
    for index, name in enumerate([*CROPS, HEADLAND, HEDGE]):
        material = CROPS[name].material if name in CROPS else 'crop_' + name
        if current and all((directory / ('%s_%s.jpg' % (material, kind))).exists() for kind in ('diff', 'nor_gl', 'arm')):
            continue
        rng = np.random.default_rng(1000 + index)
        if name in _ROWS:
            colour, height = _row_crop(rng, size, k, name)
        elif name == 'ploughed':
            colour, height = _ploughed(rng, size, k)
        elif name == HEDGE:
            colour, height = _hedge(rng, size, k)
        else:
            colour, height = _cover(rng, size, k, name)
        tile = CROPS[name].tile if name in CROPS else HEDGE_TILE if name == HEDGE else 6.0
        normal, arm = _normal_and_arm(colour, height, size, tile, _RELIEF[name])
        _write(directory, material, colour, normal, arm)
    if not current:
        partial = directory / 'crop_pictures.part'
        partial.write_text('%d %d\n' % (PICTURES_VERSION, size))
        partial.replace(directory / 'crop_pictures.stamp')


def add_crop_materials(library: MaterialLibrary) -> None:
    """Register ``crop_<name>`` and its three strip variants ``crop_<name>_a`` to ``_c`` for every crop, ``headland``, and ``hedge`` (leaves, in place
    of a plain green).

    The pictures are read from ``library.textures``; :func:`bake_crops` writes them.
    """
    for crop in CROPS.values():
        library.add(Material(crop.material, texture=crop.material, scale=crop.tile, metallic=0.0, roughness=0.95))
        for variant, tint in VARIANTS.items():
            library.add(Material('%s_%s' % (crop.material, variant), texture=crop.material, scale=crop.tile, tint=tint,
                                 metallic=0.0, roughness=0.95))
    library.add(Material(HEADLAND, texture='crop_' + HEADLAND, scale=6.0, metallic=0.0, roughness=0.95))
    library.add(Material(HEDGE, texture='crop_' + HEDGE, scale=HEDGE_TILE, metallic=0.0, roughness=0.9))
