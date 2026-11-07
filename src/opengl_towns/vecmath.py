"""Cross products, lengths and unit vectors for the 3-vectors and rows of 3-vectors the mesh builder works in.

``np.cross`` on a short array spends most of its 20 microseconds moving axes about, and a building takes some 3,000 of them; the
versions here do the arithmetic on the components.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = ['cross', 'norm', 'unit']

Vec = Sequence[float] | np.ndarray


def cross(a: Vec, b: Vec) -> np.ndarray:
    """The cross product of ``a`` and ``b``: each a 3-vector or an array of them, broadcast against one another."""
    a = np.asarray(a, dtype='f8')
    b = np.asarray(b, dtype='f8')
    if a.ndim == 1 and b.ndim == 1:
        a0, a1, a2 = a.tolist()
        b0, b1, b2 = b.tolist()
        return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = ay * bz - az * by
    out[..., 1] = az * bx - ax * bz
    out[..., 2] = ax * by - ay * bx
    return out


def norm(v: Vec) -> float | np.ndarray:
    """The length of a 3-vector, or of each of a row of them."""
    v = np.asarray(v, dtype='f8')
    if v.ndim == 1:
        x, y, z = v.tolist()
        return math.sqrt(x * x + y * y + z * z)
    return np.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2])


def unit(v: Vec) -> np.ndarray:
    """``v`` scaled to length 1, or unchanged where it is shorter than 1e-12."""
    v = np.asarray(v, dtype='f8')
    length = norm(v)
    if v.ndim == 1:
        return v / length if length > 1e-12 else v
    return v / np.maximum(length, 1e-12)[..., None]
