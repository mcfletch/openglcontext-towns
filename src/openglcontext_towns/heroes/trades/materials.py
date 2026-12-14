"""The surfaces the trades' props are drawn with: woven cloth, bread crust, wicker, fired clay, forged iron, coal and the metals, glazes, dyes and woods.

The woven and fired surfaces are textures drawn in code: :func:`bake_trade_textures` writes the sets that are missing into the
kit's texture directory (``<name>_diff.jpg``, ``_nor_gl.jpg`` and ``_arm.jpg``) and :func:`trade_materials` makes the materials.
The drawing is NumPy and Pillow only, from fixed seeds, so a bake gives the same files every time. Every picture repeats; the
metres one tile spans are in :data:`SETS`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.files import write_bytes
from openglcontext_towns.materials import Material

__all__ = ['SETS', 'DYES', 'GLAZES', 'Surface', 'bake_trade_textures', 'trade_materials']

#: Pixels along each side of a baked picture.
SIZE = 256


@dataclass(frozen=True)
class Surface:
    """A drawn picture: colour (0 to 1, shape (n, n, 3)), height for the normal map, roughness, metal and occlusion."""

    colour: np.ndarray
    height: np.ndarray
    roughness: np.ndarray
    metal: np.ndarray | float = 0.0
    occlusion: np.ndarray | float = 1.0
    #: How steep the normal map's slopes are.
    relief: float = 3.0


def _noise(seed: int, size: int = SIZE, beta: float = 2.0, floor: float = 0.0) -> np.ndarray:
    """Noise in 0 to 1 that tiles, its detail falling off as ``1 / frequency ** beta``; ``floor`` keeps the smallest detail from vanishing."""
    rng = np.random.default_rng(seed)
    spectrum = np.fft.fft2(rng.normal(size=(size, size)))
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing='ij')
    radius = np.sqrt(fx * fx + fy * fy)
    radius[0, 0] = 1.0
    spectrum *= np.maximum(radius ** (-beta / 2.0), floor)
    spectrum[0, 0] = 0.0
    field = np.fft.ifft2(spectrum).real
    low, high = np.percentile(field, [0.5, 99.5])
    return np.clip((field - low) / max(high - low, 1e-9), 0.0, 1.0)


def _grid(size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size]
    return x.astype('f4'), y.astype('f4')


def _colour(*values: float) -> np.ndarray:
    return np.array(values, dtype='f4')


def _mix(a: np.ndarray, b: np.ndarray, amount: np.ndarray) -> np.ndarray:
    return a + (b - a) * amount[..., None]


def _weave_height(x: np.ndarray, y: np.ndarray, period: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The height of a plain weave and a brightness for each thread, so no two threads match."""
    threads = int(SIZE // period)
    rng = np.random.default_rng(seed)
    warp_tone = rng.normal(0.0, 0.06, threads)
    weft_tone = rng.normal(0.0, 0.06, threads)
    col, row = (x // period).astype(int) % threads, (y // period).astype(int) % threads
    fx, fy = (x % period) / period, (y % period) / period
    over_warp = (col + row) % 2 == 0
    bump_x, bump_y = np.sin(np.pi * fx), np.sin(np.pi * fy)
    # where the warp is on top, its thread runs the length of the cell and the weft ducks under it
    height = np.where(over_warp, 0.55 + 0.45 * bump_x * (0.7 + 0.3 * bump_y), 0.55 + 0.45 * bump_y * (0.7 + 0.3 * bump_x))
    tone = np.where(over_warp, warp_tone[col], weft_tone[row])
    return height, tone


def _cloth(base: tuple[float, float, float], seed: int = 1, period: float = 8.0) -> Surface:
    x, y = _grid()
    height, tone = _weave_height(x, y, period, seed)
    fibre = _noise(seed + 10, beta=0.6, floor=0.05)
    shade = 0.62 + 0.38 * height + tone + 0.12 * (fibre - 0.5)
    colour = np.clip(np.asarray(base, dtype='f4') * shade[..., None], 0.0, 1.0)
    rough = np.clip(0.9 + 0.1 * fibre, 0.0, 1.0)
    return Surface(colour, height + 0.08 * fibre, rough, 0.0, np.clip(0.55 + 0.45 * height, 0.0, 1.0), relief=2.2)


def _patterned(palette: list[tuple[float, float, float]], pattern: Callable[[np.ndarray, np.ndarray], np.ndarray], seed: int) -> Surface:
    """Woven cloth whose threads are dyed by ``pattern`` (thread columns and rows in, an index into ``palette`` out)."""
    x, y = _grid()
    height, tone = _weave_height(x, y, 8.0, seed)
    index = pattern(x // 8, y // 8).astype(int)
    colours = np.asarray(palette, dtype='f4')[index]
    fibre = _noise(seed + 10, beta=0.6, floor=0.05)
    shade = 0.62 + 0.38 * height + tone + 0.1 * (fibre - 0.5)
    return Surface(np.clip(colours * shade[..., None], 0.0, 1.0), height, np.clip(0.9 + 0.1 * fibre, 0.0, 1.0), 0.0,
                   np.clip(0.55 + 0.45 * height, 0.0, 1.0), relief=2.2)


def _stripes(palette: list[tuple[float, float, float]]) -> Surface:
    def pattern(col: np.ndarray, row: np.ndarray) -> np.ndarray:
        return ((col // 4) % 2) + 0 * row

    return _patterned(palette, pattern, 3)


def _checks(palette: list[tuple[float, float, float]]) -> Surface:
    def pattern(col: np.ndarray, row: np.ndarray) -> np.ndarray:
        return (col // 4) % 2 + (row // 4) % 2

    return _patterned(palette, pattern, 4)


def _burlap() -> Surface:
    x, y = _grid()
    rng = np.random.default_rng(5)
    height, tone = _weave_height(x, y, 16.0, 5)
    coarse = _noise(6, beta=1.4)
    colour = _mix(_colour(0.36, 0.27, 0.16), _colour(0.52, 0.41, 0.26), coarse) * (0.6 + 0.4 * height + tone * 1.5)[..., None]
    gaps = (height < 0.62).astype('f4')
    colour = colour * (1.0 - 0.45 * gaps[..., None])
    return Surface(np.clip(colour, 0, 1), height + rng.normal(0, 0.02, height.shape), np.full(height.shape, 1.0, 'f4'), 0.0,
                   np.clip(0.4 + 0.6 * height, 0, 1), relief=3.0)


def _wicker() -> Surface:
    """Split willow in a basket weave: horizontal rods over and under upright stakes."""
    x, y = _grid()
    period = 16.0
    rng = np.random.default_rng(9)
    rods = int(SIZE // period)
    tone = rng.normal(0.0, 0.07, (rods, rods))
    col, row = (x // period).astype(int) % rods, (y // period).astype(int) % rods
    fx, fy = (x % period) / period, (y % period) / period
    over = (col + row) % 2 == 0
    along_x = (col // 1 + row // 1) % 2 == 0
    # each cell is a short rod lying along x or y, rounded across its width
    across = np.where(along_x, fy, fx)
    section = np.sin(np.pi * np.clip(across, 0.04, 0.96))
    grain = _noise(11, beta=0.4, floor=0.05)
    streaks = np.where(along_x, np.sin(fx * 40.0 + grain * 4), np.sin(fy * 40.0 + grain * 4)) * 0.03
    height = np.where(over, section, section * 0.8)
    shade = 0.55 + 0.45 * height + tone[col, row] + streaks
    colour = _mix(_colour(0.58, 0.42, 0.2), _colour(0.78, 0.6, 0.34), grain) * shade[..., None]
    return Surface(np.clip(colour, 0, 1), height, np.full(height.shape, 0.9, 'f4'), 0.0, np.clip(0.35 + 0.65 * section, 0, 1), relief=3.5)


def _crust() -> Surface:
    """Baked bread: golden brown, darker where it caught, blistered, floured in the cracks."""
    big = _noise(21, beta=3.0)
    mid = _noise(22, beta=2.2)
    fine = _noise(23, beta=1.0, floor=0.04)
    gold, brown, dark = _colour(0.70, 0.45, 0.19), _colour(0.52, 0.30, 0.11), _colour(0.30, 0.15, 0.06)
    colour = _mix(gold, brown, np.clip((big - 0.25) * 1.6, 0, 1))
    colour = _mix(colour, dark, np.clip((mid - 0.72) * 3.0, 0, 1) * 0.8)
    blister = np.clip((fine - 0.62) * 4.0, 0, 1)
    colour = colour * (1.0 - 0.1 * blister[..., None]) + 0.07 * blister[..., None]
    flour = np.clip((_noise(24, beta=1.6) - 0.74) * 4.0, 0, 1) * 0.6
    colour = _mix(colour, _colour(0.86, 0.8, 0.68), flour)
    height = 0.5 * mid + 0.35 * fine + 0.25 * blister
    return Surface(np.clip(colour, 0, 1), height, np.clip(0.82 - 0.1 * blister + 0.1 * flour, 0, 1), 0.0, np.clip(0.7 + 0.3 * mid, 0, 1), relief=4.0)


def _terracotta() -> Surface:
    """Unglazed fired clay with the faint rings a thrown pot keeps."""
    x, y = _grid()
    n = _noise(31, beta=2.4)
    fine = _noise(32, beta=0.8, floor=0.05)
    rings = np.sin(y * 2 * np.pi / 16.0 + n * 3.0)
    base = _mix(_colour(0.62, 0.30, 0.17), _colour(0.74, 0.40, 0.22), n)
    soot = np.clip((_noise(33, beta=3.0) - 0.7) * 3.0, 0, 1) * 0.45
    colour = _mix(base, _colour(0.2, 0.12, 0.09), soot) * (0.92 + 0.08 * rings + 0.06 * (fine - 0.5))[..., None]
    return Surface(np.clip(colour, 0, 1), 0.5 + 0.12 * rings + 0.2 * fine, np.clip(0.8 + 0.15 * fine, 0, 1), 0.0, np.clip(0.8 + 0.2 * rings, 0, 1), relief=2.0)


def _iron() -> Surface:
    """Hammered iron: a dark grey scale with bright worn patches and pits."""
    big = _noise(41, beta=2.8)
    mid = _noise(42, beta=1.8)
    fine = _noise(43, beta=0.9, floor=0.05)
    tone = 0.20 + 0.16 * big + 0.05 * (fine - 0.5)
    worn = np.clip((mid - 0.66) * 3.5, 0, 1)
    colour = np.stack([tone * 0.98, tone, tone * 1.06], axis=-1)
    colour = _mix(colour, _colour(0.46, 0.46, 0.48), worn * 0.6)
    pits = np.clip((fine - 0.78) * 5.0, 0, 1)
    colour = colour * (1.0 - 0.4 * pits[..., None])
    rough = np.clip(0.62 - 0.3 * worn + 0.2 * pits + 0.1 * (fine - 0.5), 0.2, 1.0)
    return Surface(np.clip(colour, 0, 1), 0.45 * mid + 0.4 * fine - 0.3 * pits, rough, 1.0, np.clip(0.8 - 0.4 * pits, 0, 1), relief=3.0)


def _coal() -> Surface:
    """Lumps of coal: black, with the odd bright facet."""
    x, y = _grid()
    lumps = _noise(51, beta=2.0)
    facets = _noise(52, beta=1.0, floor=0.04)
    shine = np.clip((facets - 0.7) * 4.0, 0, 1)
    tone = 0.035 + 0.03 * lumps + 0.05 * shine
    colour = np.stack([tone, tone, tone * 1.1], axis=-1)
    return Surface(colour, 0.6 * lumps + 0.5 * facets, np.clip(0.9 - 0.65 * shine, 0.2, 1.0), 0.0, np.clip(0.4 + 0.6 * lumps, 0, 1), relief=5.0)


def _cabbage() -> Surface:
    """Savoy cabbage leaf: puckered green with pale veins."""
    x, y = _grid()
    n = _noise(61, beta=1.8)
    veins = np.abs(np.sin((x * 0.5 + n * 8.0) * 0.25)) * np.abs(np.sin((y * 0.5 + n * 8.0) * 0.25))
    vein = np.clip(1.0 - veins * 3.0, 0, 1)
    colour = _mix(_colour(0.16, 0.30, 0.09), _colour(0.34, 0.5, 0.2), n)
    colour = _mix(colour, _colour(0.66, 0.72, 0.5), vein * 0.5)
    return Surface(np.clip(colour, 0, 1), 0.6 * n + 0.3 * vein, np.clip(0.55 + 0.2 * n, 0, 1), 0.0, np.clip(0.6 + 0.4 * (1 - vein), 0, 1), relief=3.0)


def _lighten(source: str, gain: float, lift: float) -> Callable[[Path], Surface]:
    def build(directory: Path) -> Surface:
        with Image.open(directory / ('%s_diff.jpg' % source)) as picture:
            colour = np.asarray(picture.convert('RGB').resize((SIZE, SIZE)), dtype='f4') / 255.0
        grey = colour @ np.array([0.299, 0.587, 0.114], dtype='f4')
        return Surface(np.clip(colour * gain + lift, 0, 1), grey, np.full(grey.shape, 0.9, 'f4'), 0.0, 1.0, relief=1.5)

    return build


#: The drawn sets: stem to (how it is drawn, metres one tile spans).
SETS: dict[str, tuple[Callable[[], Surface] | Callable[[Path], Surface], float]] = {
    'trade_weave': (lambda: _cloth((0.88, 0.86, 0.82)), 0.25),
    'trade_weave_fine': (lambda: _cloth((0.88, 0.86, 0.82), seed=2, period=4.0), 0.25),
    'trade_burlap': (_burlap, 0.3),
    'trade_wicker': (_wicker, 0.24),
    'trade_crust': (_crust, 0.3),
    'trade_terracotta': (_terracotta, 0.25),
    'trade_iron': (_iron, 0.35),
    'trade_coal': (_coal, 0.3),
    'trade_cabbage': (_cabbage, 0.2),
    'trade_stripe_red': (lambda: _stripes([(0.62, 0.12, 0.1), (0.84, 0.78, 0.64)]), 0.25),
    'trade_stripe_ochre': (lambda: _stripes([(0.78, 0.55, 0.14), (0.3, 0.24, 0.2)]), 0.25),
    'trade_check_blue': (lambda: _checks([(0.82, 0.8, 0.72), (0.5, 0.56, 0.7), (0.14, 0.24, 0.5)]), 0.25),
    'trade_check_green': (lambda: _checks([(0.78, 0.74, 0.6), (0.46, 0.55, 0.36), (0.16, 0.36, 0.2)]), 0.25),
    'trade_ash': (_lighten('oak_mid', 1.45, 0.12), 0.9),
}


def _write(directory: Path, name: str, surface: Surface) -> None:
    def save(kind: str, pixels: np.ndarray, quality: int = 92) -> None:
        out = BytesIO()
        Image.fromarray(np.clip(pixels * 255.0 + 0.5, 0, 255).astype('u1')).save(out, 'JPEG', quality=quality, subsampling=0)
        write_bytes(directory / ('%s_%s.jpg' % (name, kind)), out.getvalue())

    gy, gx = np.gradient(surface.height * surface.relief)
    normal = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    shape = surface.height.shape
    arm = np.stack([np.broadcast_to(surface.occlusion, shape), np.broadcast_to(surface.roughness, shape), np.broadcast_to(surface.metal, shape)], axis=-1)
    save('nor_gl', normal * 0.5 + 0.5, 95)
    save('arm', arm, 95)
    # the colour map is written last: its presence says the set is whole
    save('diff', surface.colour)


def bake_trade_textures(directory: Path) -> None:
    """Write the sets of :data:`SETS` that are not in ``directory`` yet."""
    directory = Path(directory)
    for name, (draw, _scale) in SETS.items():
        if (directory / ('%s_diff.jpg' % name)).exists():
            continue
        _write(directory, name, draw(directory) if name == 'trade_ash' else draw())  # type: ignore[call-arg]


#: Cloth dyes: name to the tint on the plain weave. Madder, woad, weld, walnut, oak gall and the undyed wool and linen.
DYES: dict[str, tuple[float, float, float]] = {
    'madder': (0.62, 0.14, 0.11), 'woad': (0.16, 0.26, 0.52), 'weld': (0.86, 0.66, 0.16), 'lincoln_green': (0.2, 0.38, 0.17),
    'russet': (0.5, 0.26, 0.12), 'walnut': (0.32, 0.22, 0.14), 'murrey': (0.42, 0.14, 0.26), 'oak_gall': (0.1, 0.1, 0.11),
    'undyed_wool': (0.78, 0.72, 0.6), 'linen': (0.86, 0.82, 0.7), 'grey': (0.5, 0.5, 0.5), 'saffron': (0.9, 0.58, 0.1),
}

#: Pottery glazes: name to (tint, roughness). Lead green and amber, tin white, cobalt blue, and the dark treacle of a stoneware jug.
GLAZES: dict[str, tuple[tuple[float, float, float], float]] = {
    'glaze_green': ((0.2, 0.36, 0.12), 0.18), 'glaze_amber': ((0.62, 0.34, 0.08), 0.2), 'glaze_white': ((0.82, 0.8, 0.72), 0.16),
    'glaze_blue': ((0.1, 0.18, 0.42), 0.18), 'glaze_brown': ((0.22, 0.11, 0.05), 0.22), 'glaze_yellow': ((0.78, 0.6, 0.12), 0.2),
}


def trade_materials() -> list[Material]:
    """The trades' materials: every set of :data:`SETS`, a cloth for each dye, the glazes, metals, waxes, foods and woods."""
    out: list[Material] = []
    for name, (_draw, scale) in SETS.items():
        out.append(Material(name, texture=name, scale=scale, metallic=1.0 if name == 'trade_iron' else 0.0, double_sided=name.startswith(('trade_weave', 'trade_stripe', 'trade_check'))))
    cloth = SETS['trade_weave'][1]
    for name, tint in DYES.items():
        out.append(Material('cloth_' + name, texture='trade_weave', scale=cloth, tint=tint, metallic=0.0, double_sided=True))
        out.append(Material('cloth_fine_' + name, texture='trade_weave_fine', scale=cloth, tint=tint, metallic=0.0, double_sided=True))
    for name, (tint, rough) in GLAZES.items():
        out.append(Material(name, tint=tint, plain_roughness=rough))
    out += [
        Material('terracotta', texture='trade_terracotta', scale=0.25, metallic=0.0),
        Material('iron_forged', texture='trade_iron', scale=0.35, metallic=1.0),
        Material('iron_hot', tint=(1.0, 0.38, 0.08), emissive=(1.0, 0.28, 0.04), plain_roughness=0.7),
        Material('iron_cherry', tint=(0.6, 0.12, 0.05), emissive=(0.5, 0.06, 0.02), plain_roughness=0.7),
        Material('soot', tint=(0.03, 0.028, 0.026), plain_roughness=1.0),
        Material('ash', tint=(0.35, 0.34, 0.32), plain_roughness=1.0),
        Material('embers', tint=(0.9, 0.3, 0.06), emissive=(1.0, 0.25, 0.04), plain_roughness=0.9),
        Material('brick_oven', texture='castle_brick_07', scale=1.1, tint=(1.0, 0.82, 0.72)),
        Material('brick_sooted', texture='castle_brick_07', scale=1.1, tint=(0.42, 0.38, 0.36)),
        Material('flour', tint=(0.9, 0.87, 0.8), plain_roughness=1.0),
        Material('dough', tint=(0.6, 0.48, 0.3), plain_roughness=0.85),
        Material('crumb', tint=(0.66, 0.5, 0.26), plain_roughness=0.95),
        Material('hemp', tint=(0.5, 0.4, 0.24), plain_roughness=1.0),
        Material('tallow', tint=(0.9, 0.85, 0.7), plain_roughness=0.6),
        Material('beeswax', tint=(0.78, 0.55, 0.14), plain_roughness=0.5),
        Material('wick', tint=(0.12, 0.1, 0.08), plain_roughness=1.0),
        Material('soap', tint=(0.62, 0.58, 0.42), plain_roughness=0.6),
        Material('fat', tint=(0.86, 0.8, 0.66), plain_roughness=0.55),
        Material('meat_raw', tint=(0.52, 0.1, 0.09), plain_roughness=0.45),
        Material('ham', tint=(0.5, 0.2, 0.14), plain_roughness=0.6),
        Material('sausage', tint=(0.42, 0.17, 0.12), plain_roughness=0.5),
        Material('rind', tint=(0.72, 0.52, 0.2), plain_roughness=0.7),
        Material('cheese_paste', tint=(0.9, 0.74, 0.3), plain_roughness=0.65),
        Material('cheese_rind', tint=(0.58, 0.4, 0.18), plain_roughness=0.8),
        Material('egg_cream', tint=(0.82, 0.76, 0.62), plain_roughness=0.6),
        Material('egg_brown', tint=(0.55, 0.38, 0.22), plain_roughness=0.6),
        Material('apple_red', tint=(0.3, 0.01, 0.005), plain_roughness=0.35),
        Material('apple_green', tint=(0.22, 0.32, 0.03), plain_roughness=0.35),
        Material('onion_skin', tint=(0.35, 0.13, 0.018), plain_roughness=0.5),
        Material('onion_red', tint=(0.13, 0.006, 0.02), plain_roughness=0.5),
        Material('turnip_white', tint=(0.68, 0.65, 0.49), plain_roughness=0.6),
        Material('turnip_purple', tint=(0.22, 0.03, 0.13), plain_roughness=0.6),
        Material('carrot', tint=(0.58, 0.09, 0.002), plain_roughness=0.6),
        Material('greens', tint=(0.02, 0.09, 0.01), plain_roughness=0.7),
        Material('cabbage', texture='trade_cabbage', scale=0.2, metallic=0.0),
        Material('fish_silver', tint=(0.62, 0.66, 0.68), plain_roughness=0.25, plain_metallic=0.5),
        Material('fish_dark', tint=(0.2, 0.26, 0.3), plain_roughness=0.3, plain_metallic=0.3),
        Material('ash_pale', texture='trade_ash', scale=0.9, metallic=0.0),
        Material('burlap', texture='trade_burlap', scale=0.3, metallic=0.0, double_sided=True),
        Material('wicker', texture='trade_wicker', scale=0.24, metallic=0.0, double_sided=True),
        Material('bread_crust', texture='trade_crust', scale=0.3, metallic=0.0),
        Material('coal', texture='trade_coal', scale=0.3, metallic=0.0),
        Material('cloth_stripe_red', texture='trade_stripe_red', scale=0.25, metallic=0.0, double_sided=True),
        Material('cloth_stripe_ochre', texture='trade_stripe_ochre', scale=0.25, metallic=0.0, double_sided=True),
        Material('cloth_check_blue', texture='trade_check_blue', scale=0.25, metallic=0.0, double_sided=True),
        Material('cloth_check_green', texture='trade_check_green', scale=0.25, metallic=0.0, double_sided=True),
        Material('crust_dark', texture='trade_crust', scale=0.3, metallic=0.0, tint=(0.6, 0.48, 0.4)),
        Material('wheat', tint=(0.56, 0.4, 0.14), plain_roughness=0.9),
        Material('pear', tint=(0.46, 0.5, 0.1), plain_roughness=0.4),
        Material('plum', tint=(0.08, 0.015, 0.1), plain_roughness=0.3),
        Material('dust', tint=(0.5, 0.42, 0.3), plain_roughness=1.0),
        Material('honey', tint=(0.26, 0.11, 0.02), plain_roughness=0.3),
        Material('burlap_fine', texture='trade_burlap', scale=0.045, metallic=0.0, double_sided=True, tint=(0.7, 0.66, 0.58)),
        Material('clay_wet', tint=(0.4, 0.33, 0.28), plain_roughness=0.4),
        Material('clay_green', tint=(0.62, 0.5, 0.4), plain_roughness=0.95),
    ]
    return out
