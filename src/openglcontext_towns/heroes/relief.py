"""Walls built in relief: a face cut into small cells, each vertex moved along the face's normal by a height read where the texture is drawn.

The heights cover one tile of the material and are read at the vertex's own texture coordinates, so a stone stands out
where the picture shows a stone and a joint sinks where it shows mortar. The relief fades to nothing at every edge of a
face and at the rim of every hole, so a face meets its neighbours without a crack. The shading normals stay those of the
flat face: the normal map already holds the slope of every stone, and the moved vertices give the parallax, the broken
outline and the shadows that a normal map does not.

:func:`relief_wall` builds a flat face; :func:`~openglcontext_towns.heroes.masonry.ring_face` and
:func:`~openglcontext_towns.heroes.masonry.niche` take a :class:`Relief` for their own faces.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.artwork_core import smoothstep

__all__ = ['Relief', 'relief_wall', 'breaks', 'distance_to_rectangle']

Vec = Sequence[float] | np.ndarray


@dataclass(frozen=True, eq=False)
class Relief:
    """The shape of a surface over one texture tile, and how finely a face is cut to show it. Lengths are in metres."""

    #: ``(n, n)``, 0 at the bottom of the deepest joint to 1 at the face of the proudest stone; row 0 is texture coordinate v = 0.
    heights: np.ndarray
    #: How far the proudest stone stands out of the face.
    proud: float = 0.015
    #: How far the deepest joint lies below the proudest stone.
    depth: float = 0.07
    #: The longest side of a cell.
    cell: float = 0.072
    #: The distance from an edge over which the relief grows from nothing to its full depth.
    margin: float = 0.11

    def steps(self, length: float) -> int:
        """The cells along a side ``length`` long."""
        return max(1, math.ceil(length / self.cell - 1e-9))

    def height(self, uv: np.ndarray) -> np.ndarray:
        """The height, 0 to 1, at texture coordinates ``uv`` (..., 2), which repeat."""
        rows, columns = self.heights.shape
        x = uv[..., 0] * columns - 0.5
        y = uv[..., 1] * rows - 0.5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        h = self.heights
        top = h[y0 % rows, x0 % columns] * (1 - fx) + h[y0 % rows, (x0 + 1) % columns] * fx
        bottom = h[(y0 + 1) % rows, x0 % columns] * (1 - fx) + h[(y0 + 1) % rows, (x0 + 1) % columns] * fx
        return top * (1 - fy) + bottom * fy

    def offsets(self, uv: np.ndarray, edge: np.ndarray) -> np.ndarray:
        """How far each vertex stands out of its face: ``uv`` its texture coordinates, ``edge`` its distance to the face's nearest edge."""
        return (self.proud - self.depth * (1.0 - self.height(uv))) * smoothstep(0.0, self.margin, edge)


def breaks(length: float, relief: Relief, cuts: Sequence[float] = ()) -> np.ndarray:
    """Positions from 0 to ``length`` no further apart than the relief's cell, with every one of ``cuts`` that falls between among them."""
    marks = sorted({0.0, length, *(c for c in cuts if 0.0 < c < length)})
    out = [np.array([0.0])]
    for low, high in zip(marks, marks[1:]):
        out.append(np.linspace(low, high, relief.steps(high - low) + 1)[1:])
    return np.concatenate(out)


def distance_to_rectangle(x: np.ndarray, y: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """The distance of each point from the rectangle, 0 on and inside it."""
    return np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0.0), np.maximum(np.maximum(y0 - y, y - y1), 0.0))


def relief_wall(frame: Frame, material: str, relief: Relief, p0: Vec, p1: Vec, p3: Vec,
                holes: Sequence[tuple[float, float, float, float]] = ()) -> None:
    """A rectangular face in relief: ``p0`` its lower left corner, ``p1`` its lower right and ``p3`` its upper left, seen from the front.

    ``holes`` are openings as ``(s0, t0, s1, t1)``, metres along the face from ``p0`` and up it.
    """
    origin, right_end, up_end = (np.asarray(p, dtype='f8') for p in (p0, p1, p3))
    width, height = float(np.linalg.norm(right_end - origin)), float(np.linalg.norm(up_end - origin))
    right, up = (right_end - origin) / width, (up_end - origin) / height
    s, t = np.meshgrid(breaks(width, relief, [h[k] for h in holes for k in (0, 2)]),
                       breaks(height, relief, [h[k] for h in holes for k in (1, 3)]), indexing='ij')
    edge = np.minimum(np.minimum(s, width - s), np.minimum(t, height - t))
    middle_s, middle_t = (s[:-1, :-1] + s[1:, 1:]) / 2.0, (t[:-1, :-1] + t[1:, 1:]) / 2.0
    cells = np.ones(middle_s.shape, dtype=bool)
    for s0, t0, s1, t1 in holes:
        edge = np.minimum(edge, distance_to_rectangle(s, t, s0, t0, s1, t1))
        cells &= ~((middle_s > s0) & (middle_s < s1) & (middle_t > t0) & (middle_t < t1))
    flat = origin + s[..., None] * right + t[..., None] * up
    world = frame.origin + flat @ frame.rotation.T
    world_right, world_up = frame.direction(right), frame.direction(up)
    normal = np.cross(world_right, world_up)
    uv = np.stack([world @ world_right, -(world @ world_up)], axis=-1) / frame.mesh.materials[material].scale + np.asarray(frame.mesh.uv_offset)
    points = world + relief.offsets(uv, edge)[..., None] * normal
    frame.mesh.surface(material, points, np.broadcast_to(normal, points.shape), uv, cells=cells)
