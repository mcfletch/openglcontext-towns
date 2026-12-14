"""Accumulate triangles per material: quads, polygons and boxes with texture coordinates in metres.

Texture coordinates come from the surface's position along its own axes, divided
by the material's tile size, so adjacent quads of one wall continue the same
texture and a wall of any size shows the texture at the same scale as every other.
A ``warp`` function, given the positions of a primitive, returns them displaced;
large quads are cut into cells first so a displacement reaches the interior.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from opengl_extrusions import Mesh, Primitive

from openglcontext_towns.cloth import transform_sheet
from openglcontext_towns.materials import Material
from openglcontext_towns.vecmath import cross, norm, unit

__all__ = ['MeshBuilder', 'unit_vector', 'rotation_y']


#: A point or direction: a coordinate sequence or an array.
Vec = Sequence[float] | np.ndarray
Warp = Callable[[np.ndarray], np.ndarray]
ColorFn = Callable[[np.ndarray, Material], np.ndarray]


def unit_vector(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    return unit(vector)


def rotation_y(angle: float) -> np.ndarray:
    """A 3x3 rotation about +Y by ``angle`` radians (counter-clockwise seen from above)."""
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


@dataclass
class _Batch:
    """The vertices and triangles collected so far for one material."""

    positions: list[np.ndarray] = field(default_factory=list)
    normals: list[np.ndarray] = field(default_factory=list)
    uvs: list[np.ndarray] = field(default_factory=list)
    tangents: list[np.ndarray] = field(default_factory=list)
    colors: list[np.ndarray] = field(default_factory=list)
    indices: list[np.ndarray] = field(default_factory=list)
    count: int = 0

    def add(self, positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray,
            tangents: np.ndarray, colors: np.ndarray, indices: np.ndarray) -> None:
        self.positions.append(positions)
        self.normals.append(normals)
        self.uvs.append(uvs)
        self.tangents.append(tangents)
        self.colors.append(colors)
        self.indices.append(indices.astype('u4') + np.uint32(self.count))
        self.count += len(positions)

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            'positions': np.concatenate(self.positions).astype('f4'),
            'normals': np.concatenate(self.normals).astype('f4'),
            'uvs': np.concatenate(self.uvs).astype('f4'),
            'tangents': np.concatenate(self.tangents).astype('f4'),
            'colors': np.concatenate(self.colors).astype('f4'),
            'indices': np.concatenate(self.indices).astype('u4'),
        }


@dataclass
class _BoxQueue:
    """Boxes of one material built the same way, waiting to be made together: what they have in common, and what differs."""

    warp: Warp | None
    color_function: ColorFn | None
    origins: list[np.ndarray] = field(default_factory=list)
    axes: list[np.ndarray] = field(default_factory=list)
    sizes: list[np.ndarray] = field(default_factory=list)


@dataclass
class _QuadQueue:
    """Quads of one material and one division into cells, built the same way, waiting to be made together."""

    warp: Warp | None
    color_function: ColorFn | None
    corners: list[np.ndarray] = field(default_factory=list)
    u_axes: list[np.ndarray] = field(default_factory=list)
    v_ups: list[np.ndarray] = field(default_factory=list)
    offsets: list[tuple[float, float]] = field(default_factory=list)


#: How many boxes wait before they are made, so that a large build does not hold them all.
QUEUE_LIMIT = 4096


class MeshBuilder:
    """Collects primitives; ``chunks`` maps a material name to its triangles."""

    def __init__(self, materials: dict[str, Material], *, warp: Warp | None = None,
                 color: ColorFn | None = None, cell: float = 0.75, components: Any = None) -> None:
        self.materials = materials
        self._chunks: dict[str, _Batch] = {}
        self.warp = warp
        self.color = color
        #: Whether ``color`` is applied to a building's vertices once, at :meth:`flush_colors`, rather than to each primitive as it is
        #: added: one call for each material instead of one for each box, with the same colours.
        self.defer_colors = False
        self._deferred: list[tuple[ColorFn, str, _Batch, int]] = []
        self.cell = cell
        #: Added to every texture coordinate, so two buildings of one material do not repeat.
        self.uv_offset = (0.0, 0.0)
        #: Cloth, kept apart from the triangles because the engine simulates it as soft bodies of its own.
        self.cloths: list[Any] = []
        #: Parts built once and placed many times (:class:`~openglcontext_towns.components.ComponentCache`), or None to build each in place.
        self.components: Any = components
        #: Whether boxes and plain quads are collected and made together (see :meth:`box`) or each as it is asked for.
        self.batched = True
        self._queued: dict[tuple[Any, ...], _BoxQueue] = {}
        self._queued_quads: dict[tuple[Any, ...], _QuadQueue] = {}
        self._queued_count = 0

    @property
    def chunks(self) -> dict[str, _Batch]:
        """The triangles collected for each material; boxes still waiting to be made are made first."""
        if self._queued or self._queued_quads:
            self.flush_boxes()
        return self._chunks

    def flush_colors(self) -> None:
        """Apply ``color`` to the vertices added while :attr:`defer_colors` was set: one call for each function and material over all of its
        vertices at once."""
        self.flush_boxes()
        pending, self._deferred = self._deferred, []
        groups: dict[tuple[int, str], list[tuple[ColorFn, _Batch, int]]] = {}
        for function, material, batch, index in pending:
            groups.setdefault((id(function), material), []).append((function, batch, index))
        for (_key, material), items in groups.items():
            function = items[0][0]
            positions = np.concatenate([batch.positions[index] for _f, batch, index in items])
            shaded = function(positions, self.materials[material])
            start = 0
            for _f, batch, index in items:
                count = len(batch.positions[index])
                batch.colors[index][:, :3] = shaded[start:start + count]
                start += count

    def triangle_count(self) -> int:
        return sum(len(i) for chunk in self.chunks.values() for i in chunk.indices) // 3

    # -- primitives ---------------------------------------------------------

    def quad(self, material: str, p0: Vec, p1: Vec, p2: Vec, p3: Vec, *,
             cell: float | None = None, u_axis: Vec | None = None, v_up: Vec | None = None,
             offset: tuple[float, float] = (0.0, 0.0), flip_uv: bool = False,
             color: tuple[float, float, float] | None = None, fade: tuple[float, float] | None = None,
             uv: Sequence[tuple[float, float]] | None = None, shade: Vec | None = None) -> None:
        """A planar quad p0 p1 p2 p3 counter-clockwise seen from the front.

        ``uv`` gives the texture coordinates of p0 p1 p2 p3 outright (a card with a leaf picture on it),
        and ``shade`` the shading normal of every vertex (leaf cards are shaded as if on a sphere).

        ``fade`` is the opacity at the bottom edge and at the top edge (p0 p1, p3 p2), interpolated
        up the quad, for stains that thin out.

        p0 is the lower left, p1 the lower right, p3 the upper left. The quad is
        cut into cells no larger than ``cell`` metres so a warp can bend it.
        """
        p0, p1, p2, p3 = (np.asarray(p, dtype='f8') for p in (p0, p1, p2, p3))
        edge_u = p1 - p0
        edge_v = p3 - p0
        cell = cell or self.cell
        nu = max(1, math.ceil(float(norm(edge_u)) / cell)) if self.warp else 1
        nv = max(1, math.ceil(float(norm(edge_v)) / cell)) if self.warp else 1
        if self.batched and fade is None and uv is None and shade is None:
            self._queue_quad(material, (p0, p1, p2, p3), nu, nv, u_axis, v_up, offset, flip_uv, color)
            return
        normal = unit_vector(cross(edge_u, edge_v))
        if fade is not None:
            nv = max(nv, 3)
        if nu == 1 and nv == 1:
            grid = np.array([[p0, p3], [p1, p2]])              # the four corners, indexed by (s, t)
        else:
            s = np.linspace(0.0, 1.0, nu + 1)
            t = np.linspace(0.0, 1.0, nv + 1)
            # bilinear surface (p2 may differ from p1 + p3 - p0 for trapezoids)
            grid = ((1 - s)[:, None, None] * (1 - t)[None, :, None] * p0
                    + s[:, None, None] * (1 - t)[None, :, None] * p1
                    + s[:, None, None] * t[None, :, None] * p2
                    + (1 - s)[:, None, None] * t[None, :, None] * p3)
        self._emit(material, grid, normal, u_axis, v_up, offset, flip_uv, color, fade, uv, shade)

    def _queue_quad(self, material: str, corners: tuple[np.ndarray, ...], nu: int, nv: int, u_axis: Vec | None, v_up: Vec | None,
                    offset: tuple[float, float], flip_uv: bool, color: tuple[float, float, float] | None) -> None:
        key = (material, nu, nv, flip_uv, None if color is None else tuple(color), id(self.warp), id(self.color), self.defer_colors,
               self.uv_offset, u_axis is not None, v_up is not None)
        queue = self._queued_quads.get(key)
        if queue is None:
            queue = self._queued_quads[key] = _QuadQueue(self.warp, self.color)
        queue.corners.append(np.array(corners))
        if u_axis is not None:
            queue.u_axes.append(np.array(u_axis, dtype='f8'))
        if v_up is not None:
            queue.v_ups.append(np.array(v_up, dtype='f8'))
        queue.offsets.append((float(offset[0]), float(offset[1])))
        self._queued_count += 1
        if self._queued_count >= QUEUE_LIMIT:
            self.flush_boxes()

    def _quads(self, material: str, corners: np.ndarray, nu: int, nv: int, u_axes: np.ndarray | None, v_ups: np.ndarray | None,
               offsets: np.ndarray, flip_uv: bool, color: tuple[float, float, float] | None, warp: Warp | None,
               color_function: ColorFn | None, defer: bool, uv_offset: tuple[float, float]) -> None:
        """``len(corners)`` quads of ``nu`` by ``nv`` cells in one pass: ``corners`` is (n, 4, 3), p0 p1 p2 p3 of each."""
        mat = self.materials[material]
        count = len(corners)
        p0, p1, p2, p3 = corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3]
        reference = unit(cross(p1 - p0, p3 - p0))
        if nu == 1 and nv == 1:
            grid = np.stack([np.stack([p0, p3], axis=1), np.stack([p1, p2], axis=1)], axis=1)           # (n, 2, 2, 3): [s, t]
        else:
            s = np.linspace(0.0, 1.0, nu + 1)[None, :, None, None]
            t = np.linspace(0.0, 1.0, nv + 1)[None, None, :, None]
            grid = ((1 - s) * (1 - t) * p0[:, None, None, :] + s * (1 - t) * p1[:, None, None, :]
                    + s * t * p2[:, None, None, :] + (1 - s) * t * p3[:, None, None, :])
        per = (nu + 1) * (nv + 1)
        edge_u = grid[:, -1, 0] - grid[:, 0, 0]
        edge_v = grid[:, 0, -1] - grid[:, 0, 0]
        axis_u = unit(u_axes if u_axes is not None else edge_u)
        axis_v = unit(v_ups if v_ups is not None else edge_v - axis_u * np.sum(edge_v * axis_u, axis=-1, keepdims=True))
        positions = grid.reshape(count, per, 3)
        u = np.einsum('npk,nk->np', positions, axis_u) / mat.scale + offsets[:, 0:1] + uv_offset[0]
        v = -np.einsum('npk,nk->np', positions, axis_v) / mat.scale + offsets[:, 1:2] + uv_offset[1]
        uvs = np.stack([v, u] if flip_uv else [u, v], axis=-1).reshape(-1, 2)
        flat_positions = positions.reshape(-1, 3)
        if warp is not None:
            flat_positions = warp(flat_positions)
            positions = flat_positions.reshape(count, per, 3)
            grid = positions.reshape(count, nu + 1, nv + 1, 3)
        if nu * nv > 1:
            normals = cross(np.gradient(grid, axis=1), np.gradient(grid, axis=2)).reshape(count, per, 3)
            length = np.linalg.norm(normals, axis=-1, keepdims=True)
            normals = np.where(length > 1e-12, normals / np.maximum(length, 1e-12), reference[:, None, :])
            normals = np.where(np.sum(normals * reference[:, None, :], axis=-1, keepdims=True) < 0, -normals, normals)
        else:
            flat = unit(cross(grid[:, -1, 0] - grid[:, 0, 0], grid[:, 0, -1] - grid[:, 0, 0]))
            flat = np.where(np.linalg.norm(flat, axis=-1, keepdims=True) > 0, flat, reference)
            normals = np.broadcast_to(flat[:, None, :], (count, per, 3))
        tangent = axis_u[:, None, :] - normals * np.sum(normals * axis_u[:, None, :], axis=-1, keepdims=True)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
        handed = np.sign(np.sum(cross(normals, tangent) * axis_v[:, None, :], axis=-1, keepdims=True))
        handed[handed == 0] = 1.0
        tangents = np.concatenate([tangent, handed], axis=-1).reshape(-1, 4)
        if color is not None:
            colors = np.tile(np.append(np.asarray(color, dtype='f8'), 1.0), (len(flat_positions), 1))
        elif color_function is not None and not defer:
            colors = np.concatenate([color_function(flat_positions, mat), np.ones((len(flat_positions), 1))], axis=1)
        else:
            colors = np.ones((len(flat_positions), 4))
        index = np.arange(per).reshape(nu + 1, nv + 1)
        i00, i10, i11, i01 = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
        base = np.stack([i00, i10, i11, i00, i11, i01], axis=1).reshape(-1)
        indices = (base[None, :] + per * np.arange(count)[:, None]).reshape(-1)
        batch = self._chunks.setdefault(material, _Batch())
        batch.add(flat_positions, np.ascontiguousarray(normals).reshape(-1, 3), uvs, tangents, colors, indices)
        if color is None and color_function is not None and defer:
            self._deferred.append((color_function, material, batch, len(batch.colors) - 1))

    def _emit(self, material: str, grid: np.ndarray, normal: np.ndarray,
              u_axis: Vec | None, v_up: Vec | None, offset: tuple[float, float],
              flip_uv: bool, color: tuple[float, float, float] | None,
              fade: tuple[float, float] | None = None, uv: Sequence[tuple[float, float]] | None = None,
              shade: Vec | None = None) -> None:
        mat = self.materials[material]
        nu, nv = grid.shape[0] - 1, grid.shape[1] - 1
        edge_u = grid[-1, 0] - grid[0, 0]
        edge_v = grid[0, -1] - grid[0, 0]
        axis_u = unit_vector(u_axis if u_axis is not None else edge_u)
        if v_up is None:
            v_up = edge_v - axis_u * float(np.dot(edge_v, axis_u))
        axis_v = unit_vector(v_up)
        positions = grid.reshape(-1, 3)
        u = positions @ axis_u / mat.scale + offset[0] + self.uv_offset[0]
        v = -(positions @ axis_v) / mat.scale + offset[1] + self.uv_offset[1]
        uvs = np.stack([v, u] if flip_uv else [u, v], axis=1)
        if uv is not None:
            s_ = np.linspace(0.0, 1.0, nu + 1)[:, None]
            t_ = np.linspace(0.0, 1.0, nv + 1)[None, :]
            c = np.asarray(uv, dtype='f8')
            uvs = ((1 - s_)[..., None] * (1 - t_)[..., None] * c[0] + s_[..., None] * (1 - t_)[..., None] * c[1]
                   + s_[..., None] * t_[..., None] * c[2] + (1 - s_)[..., None] * t_[..., None] * c[3]).reshape(-1, 2)
        if self.warp is not None:
            positions = self.warp(positions)
            grid = positions.reshape(grid.shape)
        if shade is not None:
            normals = np.tile(unit_vector(shade), (len(positions), 1))
        elif nu * nv > 1:
            normals = self._grid_normals(grid, normal)
        else:
            flat = unit_vector(cross(grid[-1, 0] - grid[0, 0], grid[0, -1] - grid[0, 0]))
            normals = np.tile(flat if np.linalg.norm(flat) else normal, (len(positions), 1))
        tangent = axis_u - normals * np.sum(normals * axis_u, axis=1, keepdims=True)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        handed = np.sign(np.sum(cross(normals, tangent) * axis_v, axis=1, keepdims=True))
        handed[handed == 0] = 1.0
        tangents = np.concatenate([tangent, handed], axis=1)
        if color is not None:
            colors = np.tile(np.append(np.asarray(color, dtype='f8'), 1.0), (len(positions), 1))
        elif self.color is not None and not self.defer_colors:
            colors = np.concatenate(
                [self.color(positions, mat), np.ones((len(positions), 1))], axis=1)
        else:
            colors = np.ones((len(positions), 4))
        if fade is not None:
            rows = np.broadcast_to(np.linspace(fade[0], fade[1], nv + 1)[None, :], (nu + 1, nv + 1))
            colors[:, 3] = rows.reshape(-1)
        index = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
        i00 = index[:-1, :-1].ravel()
        i10 = index[1:, :-1].ravel()
        i11 = index[1:, 1:].ravel()
        i01 = index[:-1, 1:].ravel()
        triangles = np.stack([i00, i10, i11, i00, i11, i01], axis=1).reshape(-1)
        batch = self._chunks.setdefault(material, _Batch())
        batch.add(positions, normals, uvs, tangents, colors, triangles)
        if color is None and self.color is not None and self.defer_colors:
            self._deferred.append((self.color, material, batch, len(batch.colors) - 1))

    def surface(self, material: str, points: np.ndarray, normals: np.ndarray, uvs: np.ndarray, *, cells: np.ndarray | None = None,
                skip_empty: bool = False) -> None:
        """A grid of points its caller has already shaped: ``points`` and ``normals`` (n, m, 3), ``uvs`` (n, m, 2).

        Cell (i, j) has the corners (i, j), (i + 1, j), (i + 1, j + 1) and (i, j + 1), counter-clockwise seen from the front,
        and ``cells`` (n - 1, m - 1) says which are drawn. The builder's ``warp`` and ``color`` apply as they do to a quad.
        ``skip_empty`` leaves out the triangles whose corners are at one point or in one line, as a cell at the pole of a sphere has.
        """
        n, m = points.shape[0], points.shape[1]
        index = np.arange(n * m).reshape(n, m)
        corners = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1)
        triangles = corners.reshape(-1, 6) if cells is None else corners[cells]
        if skip_empty and triangles.size:
            flat_points = points.reshape(-1, 3)
            corner = flat_points[triangles.reshape(-1, 3)]
            area = np.linalg.norm(cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
            triangles = triangles.reshape(-1, 3)[area > 1e-12]
        if not triangles.size:
            return
        used, indices = np.unique(triangles.reshape(-1), return_inverse=True)
        # the directions in which u and v grow, from how the points and the texture coordinates change across the grid
        ps, pt = np.gradient(points, axis=0), np.gradient(points, axis=1)
        ts, tt = np.gradient(uvs, axis=0), np.gradient(uvs, axis=1)
        determinant = ts[..., 0] * tt[..., 1] - tt[..., 0] * ts[..., 1]
        sign = np.where(determinant < 0, -1.0, 1.0)[..., None]
        along_u = ((ps * tt[..., 1:2] - pt * ts[..., 1:2]) * sign).reshape(-1, 3)[used]
        along_v = ((pt * ts[..., 0:1] - ps * tt[..., 0:1]) * sign).reshape(-1, 3)[used]
        positions = points.reshape(-1, 3)[used]
        flat_normals = np.ascontiguousarray(normals).reshape(-1, 3)[used]
        tangent = along_u - flat_normals * np.sum(flat_normals * along_u, axis=1, keepdims=True)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        # the bitangent of a glTF tangent points up the picture, which is where v falls
        handed = np.sign(np.sum(cross(flat_normals, tangent) * -along_v, axis=1, keepdims=True))
        handed[handed == 0] = 1.0
        if self.warp is not None:
            positions = self.warp(positions)
        mat = self.materials[material]
        if self.color is not None and not self.defer_colors:
            colors = np.concatenate([self.color(positions, mat), np.ones((len(positions), 1))], axis=1)
        else:
            colors = np.ones((len(positions), 4))
        batch = self._chunks.setdefault(material, _Batch())
        batch.add(positions, flat_normals, uvs.reshape(-1, 2)[used], np.concatenate([tangent, handed], axis=1), colors, indices.reshape(-1))
        if self.color is not None and self.defer_colors:
            self._deferred.append((self.color, material, batch, len(batch.colors) - 1))

    def triangles(self, material: str, positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray, indices: np.ndarray) -> None:
        """Triangles a caller has already shaped: ``positions`` and ``normals`` (n, 3), ``uvs`` (n, 2) and ``indices`` (t, 3) into them.

        Tangents come from how the texture coordinates grow across each triangle. The builder's ``warp`` and ``color`` apply as they do to
        a quad.
        """
        if not len(indices):
            return
        used, flat = np.unique(indices.reshape(-1), return_inverse=True)
        corner = positions[indices]
        tex = uvs[indices]
        e1, e2 = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
        t1, t2 = tex[:, 1] - tex[:, 0], tex[:, 2] - tex[:, 0]
        determinant = t1[:, 0] * t2[:, 1] - t2[:, 0] * t1[:, 1]
        sign = np.where(determinant < 0, -1.0, 1.0)[:, None]
        # the directions in which u and v grow across each triangle, summed at its corners
        along_u = (e1 * t2[:, 1:2] - e2 * t1[:, 1:2]) * sign
        along_v = (e2 * t1[:, 0:1] - e1 * t2[:, 0:1]) * sign
        sum_u, sum_v = np.zeros_like(positions), np.zeros_like(positions)
        for k in range(3):
            np.add.at(sum_u, indices[:, k], along_u)
            np.add.at(sum_v, indices[:, k], along_v)
        points, flat_normals = positions[used], normals[used]
        sum_u, sum_v = sum_u[used], sum_v[used]
        tangent = sum_u - flat_normals * np.sum(flat_normals * sum_u, axis=1, keepdims=True)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        handed = np.sign(np.sum(cross(flat_normals, tangent) * -sum_v, axis=1, keepdims=True))
        handed[handed == 0] = 1.0
        if self.warp is not None:
            points = self.warp(points)
        mat = self.materials[material]
        if self.color is not None and not self.defer_colors:
            colors = np.concatenate([self.color(points, mat), np.ones((len(points), 1))], axis=1)
        else:
            colors = np.ones((len(points), 4))
        batch = self._chunks.setdefault(material, _Batch())
        batch.add(points, flat_normals, uvs[used], np.concatenate([tangent, handed], axis=1), colors, flat)
        if self.color is not None and self.defer_colors:
            self._deferred.append((self.color, material, batch, len(batch.colors) - 1))

    @staticmethod
    def _grid_normals(grid: np.ndarray, reference: np.ndarray) -> np.ndarray:
        du = np.gradient(grid, axis=0)
        dv = np.gradient(grid, axis=1)
        normals = cross(du, dv).reshape(-1, 3)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(length > 1e-12, normals / np.maximum(length, 1e-12), reference)
        flip = np.sum(normals * reference, axis=1, keepdims=True) < 0
        return np.where(flip, -normals, normals)

    def add_primitive(self, material: str, primitive: Primitive, matrix: np.ndarray | None = None) -> None:
        """Take a primitive some other generator made (an extrusion, a lathe, a mesh read from a file).

        ``matrix`` is an optional 4x4 placement. The primitive's own attributes are kept, and
        any it lacks are filled (flat tangents, white vertex colour).
        """
        if matrix is not None:
            primitive = primitive.transformed(matrix)
        count = len(primitive.positions)
        a = primitive.attributes
        zeros = np.zeros((count, 3), dtype='f4')
        tangents = a.get('TANGENT', np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype='f4'), (count, 1)))
        colors = a.get('COLOR_0', np.ones((count, 4), dtype='f4'))
        if colors.shape[1] == 3:
            colors = np.concatenate([colors, np.ones((count, 1), dtype='f4')], axis=1)
        indices = primitive.indices if primitive.indices is not None else np.arange(count, dtype='u4')
        self._chunks.setdefault(material, _Batch()).add(
            primitive.positions.astype('f8'), a.get('NORMAL', zeros).astype('f8'),
            a.get('TEXCOORD_0', np.zeros((count, 2), dtype='f4')).astype('f8'), tangents.astype('f8'),
            colors.astype('f8'), indices)

    def place(self, component: Any, matrix: np.ndarray) -> None:
        """Add a built component, its vertices carried by the 4x4 ``matrix`` (a turn and a move, with at most a uniform scale).

        The builder's ``warp`` bends the placed vertices and its ``color`` tints them, as for anything built in place.
        """
        rotation = np.asarray(matrix, dtype='f8')[:3, :3]
        scale = float(np.cbrt(abs(np.linalg.det(rotation))))
        turn = rotation / scale
        shift = np.asarray(matrix, dtype='f8')[:3, 3]
        for name, part in component.arrays.items():
            positions = part['positions'].astype('f8') @ rotation.T + shift
            if self.warp is not None:
                positions = self.warp(positions)
            normals = part['normals'].astype('f8') @ turn.T
            tangents = np.concatenate([part['tangents'][:, :3].astype('f8') @ turn.T, part['tangents'][:, 3:].astype('f8')], axis=1)
            colors = part['colors'].astype('f8')
            if self.color is not None:
                colors = colors * np.concatenate([self.color(positions, self.materials[name]), np.ones((len(positions), 1))], axis=1)
            self._chunks.setdefault(name, _Batch()).add(positions, normals, part['uvs'].astype('f8') + np.asarray(self.uv_offset),
                                                       tangents, colors, part['indices'])
        for sheet in component.cloths:
            self.cloths.append(transform_sheet(sheet, np.asarray(matrix, dtype='f8')))

    def mesh(self, name: str = 'town') -> Mesh:
        """Everything built so far as an ``opengl_extrusions`` mesh: a primitive for each material.

        The mesh's ``materials`` list names them in primitive order; the engine adapter
        (:mod:`openglcontext_towns.engine`) dresses each from the kit's material library.
        """
        names = list(self.chunks)
        primitives = []
        for index, material in enumerate(names):
            arrays = self.chunks[material].arrays()
            primitives.append(Primitive(
                {'POSITION': arrays['positions'], 'NORMAL': arrays['normals'], 'TEXCOORD_0': arrays['uvs'],
                 'TANGENT': arrays['tangents'], 'COLOR_0': arrays['colors']},
                arrays['indices'], material=index, extras={'material': material}))
        return Mesh(primitives, name, [{'name': n} for n in names])

    def polygon(self, material: str, points: Sequence[Vec], *, u_axis: Vec | None = None,
                v_up: Vec | None = None, offset: tuple[float, float] = (0.0, 0.0),
                color: tuple[float, float, float] | None = None) -> None:
        """A planar convex polygon as a triangle fan, counter-clockwise seen from the front."""
        pts = np.asarray(points, dtype='f8')
        normal = unit_vector(cross(pts[1] - pts[0], pts[2] - pts[0]))
        mat = self.materials[material]
        axis_u = unit_vector(u_axis if u_axis is not None else pts[1] - pts[0])
        if v_up is None:
            v_up = cross(normal, axis_u)
        axis_v = unit_vector(v_up)
        u = pts @ axis_u / mat.scale + offset[0] + self.uv_offset[0]
        v = -(pts @ axis_v) / mat.scale + offset[1] + self.uv_offset[1]
        uvs = np.stack([u, v], axis=1)
        positions = self.warp(pts) if self.warp is not None else pts
        flat = unit_vector(cross(positions[1] - positions[0], positions[2] - positions[0]))
        normals = np.tile(flat, (len(pts), 1))
        tangent = unit_vector(axis_u - flat * float(np.dot(flat, axis_u)))
        handed = 1.0 if float(np.dot(cross(flat, tangent), axis_v)) >= 0 else -1.0
        tangents = np.tile(np.append(tangent, handed), (len(pts), 1))
        if color is not None:
            colors = np.tile(np.append(np.asarray(color, dtype='f8'), 1.0), (len(pts), 1))
        elif self.color is not None and not self.defer_colors:
            colors = np.concatenate([self.color(positions, mat), np.ones((len(pts), 1))], axis=1)
        else:
            colors = np.ones((len(pts), 4))
        fan = np.array([[0, i, i + 1] for i in range(1, len(pts) - 1)]).reshape(-1)
        batch = self._chunks.setdefault(material, _Batch())
        batch.add(positions, normals, uvs, tangents, colors, fan)
        if color is None and self.color is not None and self.defer_colors:
            self._deferred.append((self.color, material, batch, len(batch.colors) - 1))

    # Corner index triples (along the box's three axes) of each face, lower left, lower right, upper right,
    # upper left as seen from outside, and which axis runs across and which up it.
    _FACE_CODES = 'xXyYzZ'
    _FACE_CORNERS = np.array([
        [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
        [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
        [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
        [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)],
        [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]], dtype='f8')
    _FACE_AXES = ((2, 1), (2, 1), (0, 2), (0, 2), (0, 1), (0, 1))
    _FACE_QUADS = np.array([0, 1, 2, 0, 2, 3])

    def box(self, material: str, origin: Vec, axes: np.ndarray, size: Sequence[float], *,
            long_axis: int | None = None, cell: float | None = None,
            faces: str = 'xXyYzZ', color: tuple[float, float, float] | None = None) -> None:
        """A box with a corner at ``origin`` spanning ``size`` along the rows of ``axes``.

        ``faces`` names the faces to emit: lower case is the face at the minimum
        of that axis, upper case the maximum. ``long_axis`` is the axis the grain
        of the material follows; it is that axis on every side face.

        With :attr:`batched` the box waits, with the others of its material built the same way (the same ``long_axis``, ``faces``,
        ``warp``, ``color`` and texture offset), until something reads :attr:`chunks`: the arrays of a whole group are made in one pass, which
        is what a building of four hundred boxes costs a hundredth of in calls. A box is made from copies of what it is given.
        """
        origin_a = np.array(origin, dtype='f8')
        axes_a = np.array(axes, dtype='f8')
        size_a = np.array(size, dtype='f8')
        if not self.batched:
            self._boxes(material, origin_a[None], axes_a[None], size_a[None], long_axis, faces, color, self.warp, self.color,
                        self.defer_colors, self.uv_offset)
            return
        key = (material, long_axis, faces, None if color is None else tuple(color), id(self.warp), id(self.color), self.defer_colors,
               self.uv_offset)
        queue = self._queued.get(key)
        if queue is None:
            queue = self._queued[key] = _BoxQueue(self.warp, self.color)
        queue.origins.append(origin_a)
        queue.axes.append(axes_a)
        queue.sizes.append(size_a)
        self._queued_count += 1
        if self._queued_count >= QUEUE_LIMIT:
            self.flush_boxes()

    def flush_boxes(self) -> None:
        """Make the boxes that are waiting, a group at a time."""
        queued, self._queued, self._queued_count = self._queued, {}, 0
        quads, self._queued_quads = self._queued_quads, {}
        for (material, nu, nv, flip, color, _warp, _color, defer, uv_offset, has_u, has_v), sheets in quads.items():
            self._quads(material, np.array(sheets.corners), nu, nv, np.array(sheets.u_axes) if has_u else None,
                        np.array(sheets.v_ups) if has_v else None, np.array(sheets.offsets), flip, color, sheets.warp, sheets.color_function,
                        defer, uv_offset)
        for (material, long_axis, faces, color, _warp, _color, defer, uv_offset), queue in queued.items():
            self._boxes(material, np.array(queue.origins), np.array(queue.axes), np.array(queue.sizes), long_axis, faces, color,
                        queue.warp, queue.color_function, defer, uv_offset)

    def _boxes(self, material: str, origins: np.ndarray, axes: np.ndarray, sizes: np.ndarray, long_axis: int | None, faces: str,
               color: tuple[float, float, float] | None, warp: Warp | None, color_function: ColorFn | None, defer: bool,
               uv_offset: tuple[float, float]) -> None:
        """``len(origins)`` boxes in one pass of array arithmetic: ``origins`` (n, 3), ``axes`` (n, 3, 3) and ``sizes`` (n, 3)."""
        mat = self.materials[material]
        wanted = [i for i, code in enumerate(self._FACE_CODES) if code in faces]
        if not wanted:
            return
        count = len(origins)
        lengths = np.sqrt(np.einsum('nij,nij->ni', axes, axes))
        unit_axes = np.where(lengths[:, :, None] > 1e-12, axes / np.maximum(lengths, 1e-12)[:, :, None], axes)
        vectors = unit_axes * sizes[:, :, None]
        corners = self._FACE_CORNERS[wanted]                                    # (f, 4, 3) indices
        positions = origins[:, None, None, :] + np.einsum('fcj,njk->nfck', corners, vectors)      # (n, f, 4, 3)
        edge_u = positions[:, :, 1] - positions[:, :, 0]
        edge_v = positions[:, :, 3] - positions[:, :, 0]
        normals = cross(edge_u, edge_v)
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
        across = np.array([self._FACE_AXES[i][0] for i in wanted])
        along = np.array([self._FACE_AXES[i][1] for i in wanted])
        u_dir = edge_u / np.maximum(np.linalg.norm(edge_u, axis=-1, keepdims=True), 1e-12)
        v_dir = edge_v / np.maximum(np.linalg.norm(edge_v, axis=-1, keepdims=True), 1e-12)
        if long_axis is not None:
            on_face = ((across == long_axis) | (along == long_axis))[None, :, None]
            grain = np.broadcast_to(unit_axes[:, long_axis][:, None, :], u_dir.shape)
            other = unit_axes[:, np.where(across == long_axis, along, across)]                  # (n, f, 3)
            gu, gv = (other, grain) if mat.grain == 'v' else (grain, other)
            handed = np.sum(cross(gu, gv) * normals, axis=-1)
            gu = np.where((handed < 0)[..., None], -gu, gu)
            u_dir = np.where(on_face, gu, u_dir)
            v_dir = np.where(on_face, gv, v_dir)
        flat_positions = positions.reshape(-1, 3)
        u = np.sum(positions * u_dir[:, :, None, :], axis=-1) / mat.scale + uv_offset[0]
        v = -np.sum(positions * v_dir[:, :, None, :], axis=-1) / mat.scale + uv_offset[1]
        uvs = np.stack([u, v], axis=-1).reshape(-1, 2)
        if warp is not None:
            flat_positions = warp(flat_positions)
            warped = flat_positions.reshape(positions.shape)
            normals = cross(warped[:, :, 1] - warped[:, :, 0], warped[:, :, 3] - warped[:, :, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
        vertex_normals = np.repeat(normals.reshape(-1, 3), 4, axis=0)
        tangent = u_dir - normals * np.sum(normals * u_dir, axis=-1, keepdims=True)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)
        handed_t = np.sign(np.sum(cross(normals, tangent) * v_dir, axis=-1, keepdims=True))
        handed_t[handed_t == 0] = 1.0
        tangents = np.repeat(np.concatenate([tangent, handed_t], axis=-1).reshape(-1, 4), 4, axis=0)
        if color is not None:
            colors = np.tile(np.append(np.asarray(color, dtype='f8'), 1.0), (len(flat_positions), 1))
        elif color_function is not None and not defer:
            colors = np.concatenate([color_function(flat_positions, mat), np.ones((len(flat_positions), 1))], axis=1)
        else:
            colors = np.ones((len(flat_positions), 4))
        indices = (np.arange(count * len(wanted))[:, None] * 4 + self._FACE_QUADS[None, :]).reshape(-1)
        batch = self._chunks.setdefault(material, _Batch())
        batch.add(flat_positions, vertex_normals, uvs, tangents, colors, indices)
        if color is None and color_function is not None and defer:
            self._deferred.append((color_function, material, batch, len(batch.colors) - 1))
