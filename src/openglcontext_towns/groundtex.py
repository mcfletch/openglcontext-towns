"""Ground that is a patchwork rather than one material per cell: a texture painted for each block of the plan.

Each block's image blends five detail textures (grass, dry grass, trodden earth, gravel, leaf litter) by weights worked out
from where the ways and buildings are and from noise at three scales, so earth wears bare along a path, gravel gathers at its
edge, grass dries in patches and leaves collect in hollows, with no cell edges in it.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.noise import fractal_noise

__all__ = ['GroundPainter', 'BLOCK', 'LAYERS']

#: The side of one painted block of ground, metres.
BLOCK = 48.0
#: Detail layers: the colour map each is read from and the metres one repeat of it covers.
LAYERS: dict[str, tuple[str, float]] = {
    'grass': ('grass_diff', 2.6), 'dry': ('grass_dry_diff', 2.4), 'earth': ('brown_mud_diff', 2.2),
    'gravel': ('gravel_ground_01_diff', 1.7), 'leaves': ('brown_mud_leaves_01_diff', 2.0),
}
FALLBACK = {'grass': (92, 110, 52), 'dry': (140, 128, 78), 'earth': (96, 72, 52), 'gravel': (128, 120, 108), 'leaves': (88, 64, 40)}


def _smooth(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class GroundPainter:
    """Paints blocks of ground for one town.

    ``ways`` are points along every street and lane, and ``built`` is a function ``built(x, z) -> bool array`` that is true
    on a building. ``texture_dir`` holds the detail colour maps and receives the painted blocks.
    """

    def __init__(self, texture_dir: Path, seed: int, ways: np.ndarray, built: Callable[[np.ndarray, np.ndarray], np.ndarray], *,
                 pixels_per_metre: float = 20.0, crowding: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                 litter: float = 1.0, dryness: float = 1.0) -> None:
        self.directory = texture_dir
        self.seed = seed
        self.ways = ways
        self.built = built
        #: ``crowding(x, z)`` in 0 to 1: ground this crowded is trodden earth and gravel, not grass.
        self.crowding = crowding
        self.scale = pixels_per_metre
        #: Multipliers of the leaf litter and the dry grass; below 1 the open ground is greener.
        self.litter = litter
        self.dryness = dryness
        self._detail: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def name(self, bx: int, bz: int) -> str:
        tuned = '' if self.litter == 1.0 and self.dryness == 1.0 else '_l%dd%d' % (round(self.litter * 100), round(self.dryness * 100))
        return 'ground_%d_%d_%d%s' % (self.seed, bx, bz, tuned)

    def _layer(self, key: str) -> np.ndarray:
        if key not in self._detail:
            stem, _ = LAYERS[key]
            path = self.directory / (stem + '.jpg')
            if path.exists():
                self._detail[key] = np.asarray(Image.open(path).convert('RGB'), dtype='f4') / 255.0
            else:
                self._detail[key] = np.full((16, 16, 3), np.array(FALLBACK[key], dtype='f4') / 255.0)
        return self._detail[key]

    def _sample(self, key: str, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        image = self._layer(key)
        size = LAYERS[key][1]
        h, w = image.shape[:2]
        u = np.mod(x / size, 1.0) * (w - 1)
        v = np.mod(z / size, 1.0) * (h - 1)
        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = (u - u0)[..., None], (v - v0)[..., None]
        u1, v1 = np.minimum(u0 + 1, w - 1), np.minimum(v0 + 1, h - 1)
        return (image[v0, u0] * (1 - fu) * (1 - fv) + image[v0, u1] * fu * (1 - fv)
                + image[v1, u0] * (1 - fu) * fv + image[v1, u1] * fu * fv)

    def weights(self, x: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        """How much of each layer is at (x, z): arrays of the shape of ``x``, summing to one."""
        flat_x, flat_z = x.ravel(), z.ravel()
        points = np.stack([flat_x, flat_z], axis=1)
        nearest = np.full(len(points), np.inf)
        if len(self.ways):
            for start in range(0, len(self.ways), 256):
                chunk = self.ways[start:start + 256]
                nearest = np.minimum(nearest, np.min(np.hypot(points[:, None, 0] - chunk[None, :, 0], points[:, None, 1] - chunk[None, :, 1]), axis=1))
        way = nearest.reshape(x.shape)
        built = np.asarray(self.built(flat_x, flat_z), dtype=bool).reshape(x.shape).astype('f4')
        n_big = fractal_noise(self.seed + 21, x, z, 38.0, 3)
        n_mid = fractal_noise(self.seed + 22, x, z, 9.0, 3)
        n_small = fractal_noise(self.seed + 23, x, z, 2.6, 2)
        n_hollow = fractal_noise(self.seed + 24, x, z, 14.0, 2)
        trodden = np.clip(1.15 - way / 7.0, 0.0, 1.0) * (0.55 + 0.6 * n_mid)
        trodden = np.maximum(trodden, 0.85 * built)
        if self.crowding is not None:
            crowded = np.asarray(self.crowding(flat_x, flat_z), dtype='f4').reshape(x.shape)
            trodden = np.maximum(trodden, 0.95 * crowded ** 1.5)
        earth = _smooth(trodden + 0.25 * (n_small - 0.5), 0.35, 0.8) + 0.2 * _smooth(n_mid, 0.78, 0.95)
        gravel = _smooth(1.0 - np.abs(way - 5.0) / 4.0, 0.2, 0.9) * _smooth(n_small, 0.5, 0.78) + 0.35 * _smooth(n_mid, 0.82, 0.95) * (1 - built)
        leaves = _smooth(n_hollow, 0.64, 0.84) * (1.0 - 0.7 * trodden) * 0.65 * self.litter
        dry = _smooth(n_big, 0.62, 0.84) * (1.0 - 0.6 * trodden) * 0.6 * self.dryness
        grass = np.clip(1.15 - np.maximum(np.maximum(earth, gravel), np.maximum(leaves, dry)), 0.15, 1.0)
        raw = {'grass': grass, 'dry': dry, 'earth': earth, 'gravel': gravel, 'leaves': leaves}
        total = sum(raw.values())
        return {k: v / np.maximum(total, 1e-6) for k, v in raw.items()}

    def paint_far(self, extent: float, size: int = 2048) -> str:
        """Paint the whole country round the town, ``extent`` metres each way of the origin, as one coarse image.

        It uses the weights of :meth:`weights` without ways or buildings, so it carries on from the blocks at its middle.
        """
        name = 'ground_far_%d_%d' % (self.seed, int(extent))
        target = self.directory / (name + '_diff.jpg')
        with self._lock:
            if target.exists():
                return name
            axis = np.linspace(-extent, extent, size)
            gx, gz = np.meshgrid(axis, axis)
            saved = self.ways, self.built, self.crowding
            self.ways, self.built, self.crowding = np.zeros((0, 2)), lambda x, z: np.zeros(len(x), dtype=bool), None
            try:
                w = self.weights(gx, gz)
            finally:
                self.ways, self.built, self.crowding = saved
            colour = np.zeros((size, size, 3), dtype='f4')
            for key, weight in w.items():
                colour += weight[..., None] * self._sample(key, gx, gz)
            shade = 0.86 + 0.26 * fractal_noise(self.seed + 25, gx, gz, 5.0, 3)
            image = Image.fromarray((np.clip(colour * shade[..., None], 0, 1) * 255).astype('u1'))
            partial = target.with_suffix('.part')
            image.save(partial, format='JPEG', quality=86)
            partial.replace(target)
        return name

    def paint(self, bx: int, bz: int) -> str:
        """Paint block (bx, bz), write ``ground_<seed>_<bx>_<bz>_diff.jpg`` and return the material name."""
        name = self.name(bx, bz)
        target = self.directory / (name + '_diff.jpg')
        with self._lock:
            if target.exists():
                return name
            side = int(BLOCK * self.scale)
            # weights on a coarse grid then enlarged, detail layers at full resolution
            coarse = int(BLOCK / 0.75) + 1
            cx = bx * BLOCK + np.linspace(0.0, BLOCK, coarse)
            cz = bz * BLOCK + np.linspace(0.0, BLOCK, coarse)
            gx, gz = np.meshgrid(cx, cz)
            w = self.weights(gx, gz)
            px = bx * BLOCK + (np.arange(side) + 0.5) / self.scale
            pz = bz * BLOCK + (np.arange(side) + 0.5) / self.scale
            fx, fz = np.meshgrid(px, pz)
            colour = np.zeros((side, side, 3), dtype='f4')
            for key, weight in w.items():
                big = np.asarray(Image.fromarray(weight.astype('f4'), mode='F').resize((side, side), Image.Resampling.BICUBIC), dtype='f4')
                colour += np.clip(big, 0.0, 1.0)[..., None] * self._sample(key, fx, fz)
            # a fine speckle and a broad light and dark, so nothing repeats visibly
            shade = 0.86 + 0.26 * fractal_noise(self.seed + 25, fx, fz, 5.0, 3) + 0.08 * (fractal_noise(self.seed + 26, fx, fz, 0.9, 2) - 0.5)
            image = Image.fromarray((np.clip(colour * shade[..., None], 0, 1) * 255).astype('u1'))
            partial = target.with_suffix('.part')
            image.save(partial, format='JPEG', quality=88)
            partial.replace(target)
        return name
