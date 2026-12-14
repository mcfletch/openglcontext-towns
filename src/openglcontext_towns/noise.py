"""Smooth value noise from the hash random source: the same value for the same place, on every machine."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.rng import hash_u64, unit_array

__all__ = ['value_noise', 'fractal_noise']


def value_noise(seed: int, x: np.ndarray, z: np.ndarray, scale: float) -> np.ndarray:
    """Noise in [0, 1) that varies over about ``scale`` metres."""
    gx = np.asarray(x, dtype='f8') / scale
    gz = np.asarray(z, dtype='f8') / scale
    ix, iz = np.floor(gx), np.floor(gz)
    fx, fz = gx - ix, gz - iz
    sx = fx * fx * (3 - 2 * fx)
    sz = fz * fz * (3 - 2 * fz)
    base = np.uint64(hash_u64(seed, 'noise'))

    def corner(dx: int, dz: int) -> np.ndarray:
        with np.errstate(over='ignore'):  # the hash wraps modulo 2**64 by design
            key = ((ix + dx).astype(np.int64).astype(np.uint64) * np.uint64(73856093)
                   ^ (iz + dz).astype(np.int64).astype(np.uint64) * np.uint64(19349663))
        return unit_array(int(base), key.ravel()).reshape(key.shape)

    c00, c10, c01, c11 = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    return (c00 * (1 - sx) + c10 * sx) * (1 - sz) + (c01 * (1 - sx) + c11 * sx) * sz


def fractal_noise(seed: int, x: np.ndarray, z: np.ndarray, scale: float, octaves: int = 3) -> np.ndarray:
    """Several octaves of value noise, in [0, 1)."""
    total = np.zeros(np.broadcast(x, z).shape)
    amplitude, norm = 1.0, 0.0
    for k in range(octaves):
        total = total + amplitude * value_noise(seed + 101 * k, x, z, scale / (2 ** k))
        norm += amplitude
        amplitude *= 0.5
    return total / norm
