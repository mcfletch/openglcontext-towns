"""Cloth for the engine's soft-body simulation: a gridded sheet, pinned where it is tied, shaped as it would hang.

A sheet is authored already draped (sagging between its ties, with a little ripple), so it looks like cloth where nothing
simulates it. The engine's ``Cloth`` node, or the ``cloth`` ``OGLC_hook`` on a glTF node, makes the sheet a soft body that
hangs and moves in the wind from that shape, with the pinned vertices held where they start.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from openglcontext_towns.vecmath import cross

__all__ = ['ClothSheet', 'awning_sheet', 'hanging_sheet', 'transform_sheet']


@dataclass
class ClothSheet:
    """One piece of cloth: world-space vertices, texture coordinates, triangles and the vertices that are tied."""

    material: str
    positions: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray
    pinned: list[int]
    mass: float = 0.4
    #: A steady push, in newtons, shared among the vertices: enough to make hung cloth stir.
    wind: tuple[float, float, float] = (0.05, 0.0, 0.03)
    extras: dict[str, float] = field(default_factory=dict)

    @property
    def normals(self) -> np.ndarray:
        """Smooth vertex normals, from the triangles."""
        tri = self.indices.reshape(-1, 3)
        p = self.positions
        face = cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        normals = np.zeros_like(p)
        for k in range(3):
            np.add.at(normals, tri[:, k], face)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.where(length > 1e-12, normals / np.maximum(length, 1e-12), np.array([0.0, 1.0, 0.0]))


def transform_sheet(sheet: ClothSheet, matrix: np.ndarray) -> ClothSheet:
    """``sheet`` carried by the 4x4 ``matrix``: its vertices turned, scaled and moved, its wind turned with it."""
    rotation = matrix[:3, :3]
    turn = rotation / float(np.cbrt(abs(np.linalg.det(rotation))))
    wind = tuple(float(v) for v in turn @ np.asarray(sheet.wind, dtype='f8'))
    return ClothSheet(sheet.material, (sheet.positions.astype('f8') @ rotation.T + matrix[:3, 3]).astype('f4'), sheet.uvs, sheet.indices,
                      list(sheet.pinned), sheet.mass, (wind[0], wind[1], wind[2]), dict(sheet.extras))


def _grid(columns: int, rows: int) -> np.ndarray:
    index = np.arange((columns + 1) * (rows + 1)).reshape(rows + 1, columns + 1)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
    return np.stack([a, b, c, a, c, d], axis=1).reshape(-1).astype('u4')


def _bilinear(c00: np.ndarray, c10: np.ndarray, c11: np.ndarray, c01: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    top = c00[None, None, :] * (1 - u)[..., None] + c10[None, None, :] * u[..., None]
    bottom = c01[None, None, :] * (1 - u)[..., None] + c11[None, None, :] * u[..., None]
    return top * (1 - v)[..., None] + bottom * v[..., None]


def awning_sheet(material: str, wall_left: np.ndarray, wall_right: np.ndarray, front_left: np.ndarray, front_right: np.ndarray, *,
                 sag: float | None = None, ripple: float = 0.04, seed: float = 0.0, scale: float = 0.7, mass: float = 0.5) -> ClothSheet:
    """A cloth roof tied along a wall or back rail (``wall_*``) and by its two front corners (``front_*``).

    The free front edge sags between the corners by ``sag`` metres (a tenth of the width by default) and a ripple a few
    centimetres deep runs across it. The cloth is cut longer than the distance between its ties by what that sag and ripple
    use up, so the simulation has slack to hang, give and flutter with; a sheet cut to the span would be as taut as a drum.
    """
    wl, wr, fl, fr = (np.asarray(p, dtype='f8') for p in (wall_left, wall_right, front_left, front_right))
    width = float(np.linalg.norm(wr - wl))
    reach = float(np.linalg.norm((fl + fr) / 2 - (wl + wr) / 2))
    sag = min(0.45, 0.1 * width) if sag is None else sag
    columns, rows = max(4, int(width / 0.35)), max(3, int(reach / 0.35))
    u, v = np.meshgrid(np.linspace(0.0, 1.0, columns + 1), np.linspace(0.0, 1.0, rows + 1))
    points = _bilinear(wl, wr, fr, fl, u, v)
    points[..., 1] -= sag * np.sin(math.pi * u) * v ** 2
    points[..., 1] += ripple * np.sin(u * math.pi * (3 + int(width)) + seed) * v
    # the cloth bellies out and down between the ties along the whole sheet, not only at its free edge
    points[..., 1] -= 0.4 * sag * np.sin(math.pi * u) * np.sin(math.pi * v)
    positions = points.reshape(-1, 3).astype('f4')
    uvs = np.stack([u.ravel() * width / scale, v.ravel() * reach / scale], axis=1).astype('f4')
    corner = rows * (columns + 1)
    pinned = list(range(columns + 1)) + [corner, corner + columns]
    return ClothSheet(material, positions, uvs, _grid(columns, rows), pinned, mass=mass)


def hanging_sheet(material: str, top_left: np.ndarray, top_right: np.ndarray, drop: float, *, sag: float = 0.05,
                  seed: float = 0.0, scale: float = 0.5, mass: float = 0.3) -> ClothSheet:
    """A cloth hung from a line: pinned along its top edge, falling ``drop`` metres below it in loose folds."""
    tl, tr = np.asarray(top_left, dtype='f8'), np.asarray(top_right, dtype='f8')
    width = float(np.linalg.norm(tr - tl))
    columns, rows = max(3, int(width / 0.25)), max(3, int(drop / 0.25))
    u, v = np.meshgrid(np.linspace(0.0, 1.0, columns + 1), np.linspace(0.0, 1.0, rows + 1))
    down = np.array([0.0, -drop, 0.0])
    points = _bilinear(tl, tr, tr + down, tl + down, u, v)
    across = np.array([-(tr - tl)[2], 0.0, (tr - tl)[0]])
    across /= max(float(np.linalg.norm(across)), 1e-9)
    points += across[None, None, :] * (sag * np.sin(u * math.pi * (2 + int(width * 2)) + seed) * v)[..., None]
    positions = points.reshape(-1, 3).astype('f4')
    uvs = np.stack([u.ravel() * width / scale, v.ravel() * drop / scale], axis=1).astype('f4')
    return ClothSheet(material, positions, uvs, _grid(columns, rows), list(range(columns + 1)), mass=mass)
