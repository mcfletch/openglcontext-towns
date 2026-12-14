"""The generated statues: surfaces made from pictures, in levels of detail, and the veined marble they are cut from.

Each ``<name>.glb`` of this package is one figure (see :mod:`openglcontext_towns.glbmodel`): its levels finest first, the coarser ones as ``MSFT_lod`` alternatives of
the finest, y up, the front toward +z, standing on y = 0 on a base of its own, with the vertex normals. ``tools/statues/make.py`` in the repository makes them: a picture
of the figure, its geometry from an image-to-geometry model, the face from a close-up of the same figure, and the reductions.

=========== ==================================== ===========================
Name        Figure                               Triangles by level
=========== ==================================== ===========================
goddess     the Silver Huntress, a bough in hand 50 000, 10 000, 1 600, 600
priestess   veiled, hands together               12 000, 3 000, 600
acolyte     hooded, holding a bowl               12 000, 3 000, 600
stag        the white stag                       12 000, 3 000, 600
=========== ==================================== ===========================
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.frame import Frame
from openglcontext_towns.glbmodel import read_model

__all__ = ['Surface', 'statue_levels', 'veins', 'carve', 'STONE']

#: The material a generated figure is carved from; its colour is in the vertices.
STONE = 'marble_figure'

#: The colour of a vein, as a factor of the stone's.
_VEIN = np.array([0.62, 0.70, 0.88])


@dataclass(frozen=True, eq=False)
class Surface:
    """One level of a figure: its vertices and triangles, and the vertex normals when the file that held it stored them."""

    positions: np.ndarray
    triangles: np.ndarray
    stored_normals: np.ndarray | None = None

    def normals(self) -> np.ndarray:
        """A unit normal for each vertex: the stored ones, or else each vertex's triangles weighted by area."""
        if self.stored_normals is not None:
            return self.stored_normals
        corners = self.positions[self.triangles]
        face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals = np.zeros_like(self.positions)
        for k in range(3):
            np.add.at(normals, self.triangles[:, k], face)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.where(length > 1e-12, normals / np.maximum(length, 1e-12), np.array([0.0, 1.0, 0.0], dtype=normals.dtype))


@cache
def statue_levels(name: str) -> tuple[Surface, ...]:
    """The levels of the figure ``name``, finest first."""
    model = read_model(resources.files(__name__).joinpath(name + '.glb').read_bytes())
    return tuple(Surface(level.positions, level.triangles.astype('i8'), level.normals) for level in model.levels)


def veins(points: np.ndarray) -> np.ndarray:
    """A colour factor ``(r, g, b, 1)`` for each point in metres: white stone with thin, wandering blue veins."""
    p = np.asarray(points, dtype='f8')
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    wander = np.sin(2.3 * y + 1.7 * np.sin(1.9 * x + 0.4) + 1.1 * z) + 0.5 * np.sin(5.2 * x - 4.1 * z + 1.3 * np.sin(3.7 * y)) + 0.25 * np.sin(11.0 * z + 9.0 * y - 7.0 * x)
    first = np.abs(np.sin(2.2 * (x + 0.55 * y - 0.3 * z) + 1.9 * wander))
    second = np.abs(np.sin(3.9 * (z - 0.7 * x + 0.2 * y) + 2.6 * wander + 1.0))
    # a slow field that lets the veins fade in and out, so no vein runs the whole way round a figure
    present = np.clip(0.5 + 0.9 * np.sin(1.3 * x + 0.8 * y + 2.0) * np.sin(1.1 * z - 0.9 * y), 0.0, 1.0)
    line = np.maximum(np.clip(1.0 - first / 0.16, 0.0, 1.0), 0.6 * np.clip(1.0 - second / 0.10, 0.0, 1.0)) * present
    colour = 1.0 - line[:, None] * (1.0 - _VEIN)
    cloud = 1.0 - 0.025 * (0.5 + 0.5 * np.sin(3.1 * x + 2.7 * np.sin(2.3 * z) + 1.9 * y))
    return np.concatenate([colour * cloud[:, None], np.ones((len(p), 1))], axis=1)


def carve(f: Frame, surface: Surface, *, height: float, base: float) -> None:
    """``surface`` scaled to ``height`` metres and stood at the height ``base`` of the frame's model."""
    scale = height / float(surface.positions[:, 1].max() - surface.positions[:, 1].min())
    local = surface.positions.astype('f8') * scale
    local[:, 1] += base - float(np.min(local[:, 1]))
    positions = local @ f.rotation.T + f.origin
    normals = surface.normals().astype('f8') @ f.rotation.T
    attributes = {'POSITION': positions.astype('f4'), 'NORMAL': normals.astype('f4'), 'TEXCOORD_0': np.zeros((len(local), 2), dtype='f4'),
                  'COLOR_0': veins(local).astype('f4')}
    f.mesh.add_primitive(STONE, Primitive(attributes, surface.triangles.reshape(-1).astype('u4')))
