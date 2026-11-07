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

from opengl_towns.cloth import transform_sheet
from opengl_towns.materials import Material
from opengl_towns.vecmath import cross, norm, unit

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


class MeshBuilder:
    """Collects primitives; ``chunks`` maps a material name to its triangles."""

    def __init__(self, materials: dict[str, Material], *, warp: Warp | None = None,
                 color: ColorFn | None = None, cell: float = 0.75, components: Any = None) -> None:
        self.materials = materials
        self.chunks: dict[str, _Batch] = {}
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
        #: Parts built once and placed many times (:class:`~opengl_towns.components.ComponentCache`), or None to build each in place.
        self.components: Any = components

    def flush_colors(self) -> None:
        """Apply ``color`` to the vertices added while :attr:`defer_colors` was set: one call for each function and material over all of its
        vertices at once."""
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
        normal = unit_vector(cross(edge_u, edge_v))
        cell = cell or self.cell
        nu = max(1, math.ceil(float(norm(edge_u)) / cell)) if self.warp else 1
        nv = max(1, math.ceil(float(norm(edge_v)) / cell)) if self.warp else 1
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
        batch = self.chunks.setdefault(material, _Batch())
        batch.add(positions, normals, uvs, tangents, colors, triangles)
        if color is None and self.color is not None and self.defer_colors:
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
        self.chunks.setdefault(material, _Batch()).add(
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
            self.chunks.setdefault(name, _Batch()).add(positions, normals, part['uvs'].astype('f8') + np.asarray(self.uv_offset),
                                                       tangents, colors, part['indices'])
        for sheet in component.cloths:
            self.cloths.append(transform_sheet(sheet, np.asarray(matrix, dtype='f8')))

    def mesh(self, name: str = 'town') -> Mesh:
        """Everything built so far as an ``opengl_extrusions`` mesh: a primitive for each material.

        The mesh's ``materials`` list names them in primitive order; the engine adapter
        (:mod:`opengl_towns.engine`) dresses each from the kit's material library.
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
        batch = self.chunks.setdefault(material, _Batch())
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
        of the material follows; it is that axis on every side face. All six faces are
        made in one pass of array arithmetic.
        """
        origin = np.asarray(origin, dtype='f8')
        mat = self.materials[material]
        axes = np.asarray(axes, dtype='f8')
        lengths = np.sqrt(np.einsum('ij,ij->i', axes, axes))
        unit = np.where(lengths[:, None] > 1e-12, axes / np.maximum(lengths, 1e-12)[:, None], axes)
        vectors = unit * np.asarray(size, dtype='f8')[:, None]
        wanted = [i for i, code in enumerate(self._FACE_CODES) if code in faces]
        if not wanted:
            return
        corners = self._FACE_CORNERS[wanted]                    # (f, 4, 3) indices
        positions = origin + corners @ vectors                    # (f, 4, 3)
        edge_u = positions[:, 1] - positions[:, 0]
        edge_v = positions[:, 3] - positions[:, 0]
        normals = cross(edge_u, edge_v)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        across = np.array([self._FACE_AXES[i][0] for i in wanted])
        along = np.array([self._FACE_AXES[i][1] for i in wanted])
        u_dir = edge_u / np.maximum(np.linalg.norm(edge_u, axis=1, keepdims=True), 1e-12)
        v_dir = edge_v / np.maximum(np.linalg.norm(edge_v, axis=1, keepdims=True), 1e-12)
        if long_axis is not None:
            on_face = (across == long_axis) | (along == long_axis)
            grain = unit[long_axis]
            other_axis = np.where(across == long_axis, along, across)
            other = unit[other_axis]
            if mat.grain == 'v':
                gu, gv = other, np.tile(grain, (len(wanted), 1))
            else:
                gu, gv = np.tile(grain, (len(wanted), 1)), other
            handed = np.sum(cross(gu, gv) * normals, axis=1)
            gu = np.where((handed < 0)[:, None], -gu, gu)
            u_dir = np.where(on_face[:, None], gu, u_dir)
            v_dir = np.where(on_face[:, None], gv, v_dir)
        flat_positions = positions.reshape(-1, 3)
        u = np.sum(positions * u_dir[:, None, :], axis=2) / mat.scale + self.uv_offset[0]
        v = -np.sum(positions * v_dir[:, None, :], axis=2) / mat.scale + self.uv_offset[1]
        uvs = np.stack([u, v], axis=2).reshape(-1, 2)
        if self.warp is not None:
            flat_positions = self.warp(flat_positions)
            warped = flat_positions.reshape(-1, 4, 3)
            normals = cross(warped[:, 1] - warped[:, 0], warped[:, 3] - warped[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        vertex_normals = np.repeat(normals, 4, axis=0)
        tangent = u_dir - normals * np.sum(normals * u_dir, axis=1, keepdims=True)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        handed_t = np.sign(np.sum(cross(normals, tangent) * v_dir, axis=1, keepdims=True))
        handed_t[handed_t == 0] = 1.0
        tangents = np.repeat(np.concatenate([tangent, handed_t], axis=1), 4, axis=0)
        if color is not None:
            colors = np.tile(np.append(np.asarray(color, dtype='f8'), 1.0), (len(flat_positions), 1))
        elif self.color is not None and not self.defer_colors:
            colors = np.concatenate([self.color(flat_positions, mat), np.ones((len(flat_positions), 1))], axis=1)
        else:
            colors = np.ones((len(flat_positions), 4))
        count = len(wanted)
        indices = (np.arange(count)[:, None] * 4 + self._FACE_QUADS[None, :]).reshape(-1)
        batch = self.chunks.setdefault(material, _Batch())
        batch.add(flat_positions, vertex_normals, uvs, tangents, colors, indices)
        if color is None and self.color is not None and self.defer_colors:
            self._deferred.append((self.color, material, batch, len(batch.colors) - 1))
