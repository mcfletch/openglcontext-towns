"""Smooth surfaces for the workshop's creatures and apparatus: ellipsoids, swept tubes and grids with averaged normals, and the registry of the workshop's models.

The solid shapes of :mod:`~openglcontext_towns.heroes.furnishings_base` are faceted; a fur-covered rat or a glass globe needs one normal across
a whole body. :func:`skin` takes a grid of points and gives each vertex the area-weighted normal of the triangles round it, so a body
shades as one surface, and the seam of a closed grid and the point of a pole shade without a crease.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Furnishing, Point, massing, unit
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.vecmath import cross

__all__ = ['WORKSHOP_PIECES', 'workshop_model', 'skin', 'ellipsoid', 'tube', 'frames_along', 'WORKSHOP', 'WorkshopModel', 'workshop', 'rough', 'lathe', 'turn_to', 'spiral', 'ring', 'cloth_hang', 'cloth_over', 'glass_jar']

Array = np.ndarray


@dataclass(frozen=True)
class WorkshopModel:
    """What the tests and the layout know of a workshop model beyond its :class:`~openglcontext_towns.heroes.furnishings_base.Furnishing`: its kind and triangle budget."""

    name: str
    kind: str
    budget: int
    #: ``'floor'`` rests on the floor or on what it is placed on; ``'hanging'`` hangs by its highest point from a beam or a wall.
    rests: str = 'floor'
    tags: tuple[str, ...] = ()


#: The workshop's models by name.
WORKSHOP: dict[str, WorkshopModel] = {}
#: The furnishing of each workshop model by name, kept apart from the tavern's registry.
WORKSHOP_PIECES: dict[str, Furnishing] = {}


def workshop(name: str, size: tuple[float, float, float], notes: str, *, kind: str, budget: int = 1500, rests: str = 'floor',
             tags: Sequence[str] = ()) -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the furnishing ``name``, of the given ``kind`` and triangle ``budget`` at its finest level."""

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        if name in WORKSHOP_PIECES:
            raise ValueError('workshop model %r is registered twice' % name)
        WORKSHOP_PIECES[name] = Furnishing(name, build, size, notes)
        WORKSHOP[name] = WorkshopModel(name, kind, budget, rests, tuple(tags))
        return build

    return register


def workshop_model(library: MaterialLibrary, name: str) -> Model:
    """The workshop model ``name`` built at levels 0, 1 and 2."""
    return build_model(library, name, WORKSHOP_PIECES[name].build, levels=(0, 1, 2))


def lowered(f: Frame, base: float) -> Frame:
    """A frame ``base`` metres below ``f``'s origin (above it when negative), for a builder that draws in coordinates whose lowest point is at ``y = base``."""
    return Frame(f.mesh, f.point((0.0, -base, 0.0)), f.yaw, None, detail=f.detail)


def rough(f: Frame, material: str, size: tuple[float, float, float], *, lift: float = 0.0, centre: tuple[float, float] = (0.0, 0.0)) -> None:
    """The coarsest level of a small piece: one box of ``size`` (width, height, depth) standing on ``lift`` above the floor."""
    w, h, d = size
    cx, cz = centre
    massing(f, (material, (cx - w / 2, lift, cz - d / 2), (cx + w / 2, lift + h, cz + d / 2)))


def turn_to(frame: Frame, positions: Array, normals: Array | None = None) -> tuple[Array, Array | None]:
    """``positions`` (and ``normals``) from the model's space into the frame's world."""
    moved = positions @ frame.rotation.T + frame.origin
    return moved, None if normals is None else normals @ frame.rotation.T


def _accumulate(grid: Array) -> tuple[Array, Array]:
    """Area-weighted vertex normals of a ``(nu + 1, nv + 1, 3)`` grid and the area-weighted sum of the two triangles of each quad."""
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    n1 = cross(b - a, c - a)
    n2 = cross(c - a, d - a)
    normals = np.zeros_like(grid)
    normals[:-1, :-1] += n1 + n2
    normals[1:, :-1] += n1
    normals[1:, 1:] += n1 + n2
    normals[:-1, 1:] += n2
    return normals, n1 + n2


def skin(f: Frame, material: str, grid: Array, *, around: Point | tuple[Point, Point] | None = None, away: bool = True, closed: bool = False,
         uv: str | tuple[float, float] | tuple[float, float, float, float] = 'metric') -> None:
    """A smooth surface through ``grid`` (columns, rows, 3), added to the model.

    ``around`` is a point inside a closed body, or an axis as ``(point, direction)``: the surface faces away from it (toward it with
    ``away=False``). Without it the surface faces the way its columns and rows turn. ``closed`` says the first and last columns are one
    seam, shaded across. A row whose points are one point (a pole) gets one normal. ``uv`` is ``'metric'`` (a metre of surface is a
    metre of texture, divided by the material's scale), ``'unit'`` (the picture once over the whole grid), ``(repeat_u, repeat_v)`` or a rectangle
    ``(u_left, v_top, u_right, v_bottom)`` of a picture shared with other surfaces, the columns running left to right and the rows bottom to top.
    """
    grid = np.asarray(grid, dtype='f8')
    nu, nv = grid.shape[0] - 1, grid.shape[1] - 1
    normals, _ = _accumulate(grid)
    if closed:
        normals[0] = normals[-1] = normals[0] + normals[-1]
    for j in range(nv + 1):
        if float(np.ptp(grid[:, j], axis=0).max()) < 1e-9:
            normals[:, j] = normals[:, j].sum(axis=0)
    flip = False
    if around is not None:
        if isinstance(around, tuple):
            origin, direction = np.asarray(around[0], dtype='f8'), unit(around[1])
            offset = grid - origin
            offset = offset - np.sum(offset * direction, axis=2, keepdims=True) * direction
        else:
            offset = grid - np.asarray(around, dtype='f8')
        flip = (float(np.sum(normals * offset)) < 0.0) == away
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.where(length > 1e-12, normals / np.maximum(length, 1e-12), np.array([0.0, 1.0, 0.0]))
    if flip:
        normals = -normals
    along_u = np.linalg.norm(np.diff(grid, axis=0), axis=2).sum(axis=0) if nu else np.zeros(nv + 1)
    along_v = np.linalg.norm(np.diff(grid, axis=1), axis=2).sum(axis=1) if nv else np.zeros(nu + 1)
    if uv == 'metric':
        scale = f.mesh.materials[material].scale
        repeat = (max(1.0, round(float(np.max(along_u)) / scale)), max(1.0, round(float(np.max(along_v)) / scale)))
    elif uv == 'unit':
        repeat = (1.0, 1.0)
    elif len(uv) == 2:
        repeat = (float(uv[0]), float(uv[1]))
    else:
        repeat = (1.0, 1.0)
    s = np.linspace(0.0, 1.0, nu + 1)[:, None] * repeat[0]
    t = np.linspace(0.0, 1.0, nv + 1)[None, :] * repeat[1]
    if not isinstance(uv, str) and len(uv) == 4:
        s = uv[0] + (uv[2] - uv[0]) * np.linspace(0.0, 1.0, nu + 1)[:, None]
        t = np.linspace(0.0, 1.0, nv + 1)[None, :]
        uvs = np.stack(np.broadcast_arrays(s, uv[3] + (uv[1] - uv[3]) * t), axis=2)
    else:
        uvs = np.stack(np.broadcast_arrays(s, 1.0 - t), axis=2)
    du = np.gradient(grid, axis=0) if nu else np.zeros_like(grid)
    tangent = du - normals * np.sum(du * normals, axis=2, keepdims=True)
    tlen = np.linalg.norm(tangent, axis=2, keepdims=True)
    tangent = np.where(tlen > 1e-9, tangent / np.maximum(tlen, 1e-9), np.array([1.0, 0.0, 0.0]))
    index = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
    triangles = np.stack([a, c, b, a, d, c] if flip else [a, b, c, a, c, d], axis=1).reshape(-1, 3)
    flat = grid.reshape(-1, 3)
    area = np.linalg.norm(cross(flat[triangles[:, 1]] - flat[triangles[:, 0]], flat[triangles[:, 2]] - flat[triangles[:, 0]]), axis=1)
    triangles = triangles[area > 1e-12]
    positions, turned = turn_to(f, flat, normals.reshape(-1, 3))
    assert turned is not None
    tangents = np.concatenate([tangent.reshape(-1, 3) @ f.rotation.T, np.ones((len(flat), 1))], axis=1)
    attributes: dict[str, Array] = {'POSITION': positions, 'NORMAL': turned, 'TEXCOORD_0': uvs.reshape(-1, 2), 'TANGENT': tangents}
    alpha = float(f.mesh.materials[material].alpha)
    if alpha < 1.0:
        attributes['COLOR_0'] = np.concatenate([np.ones((len(flat), 3)), np.full((len(flat), 1), alpha)], axis=1)
    f.mesh.add_primitive(material, Primitive(attributes, triangles.reshape(-1)))


def ellipsoid(f: Frame, material: str, centre: Point, radii: Point, *, axes: Array | None = None, count: int = 12, rows: int = 8,
              bumps: Callable[[Array], Array] | None = None, uv: str | tuple[float, float] = 'metric', cut: tuple[float, float] = (0.0, 1.0)) -> None:
    """A smooth ellipsoid about ``centre`` with half-sizes ``radii`` along the rows of ``axes`` (the identity by default).

    The poles are along the second axis. ``bumps`` takes the unit directions (n, 3) and returns the factor each radius is
    multiplied by there (warts, a wrinkled hide). ``cut`` keeps the part from pole fraction ``cut[0]`` to ``cut[1]`` of the way from
    the bottom to the top, as a dome or a bowl.
    """
    c = np.asarray(centre, dtype='f8')
    r = np.asarray(radii, dtype='f8')
    ax = np.eye(3) if axes is None else np.asarray(axes, dtype='f8')
    theta = np.linspace(0.0, 2 * math.pi, count + 1)
    phi = np.pi * (cut[0] + (cut[1] - cut[0]) * np.linspace(0.0, 1.0, rows + 1))
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    sp, cp = np.sin(phi)[None, :], np.cos(phi)[None, :]
    local = np.stack(np.broadcast_arrays(st * sp, -cp, ct * sp), axis=2)
    if bumps is not None:
        factor = bumps(local.reshape(-1, 3)).reshape(local.shape[:2])
        scaled = local * (r * factor[..., None])
    else:
        scaled = local * r
    grid = c + scaled @ ax
    skin(f, material, grid, around=c, closed=True, uv=uv)


def frames_along(path: Array) -> tuple[Array, Array, Array]:
    """The tangent and two perpendicular unit vectors at each point of ``path``, carried along it without twisting."""
    p = np.asarray(path, dtype='f8')
    tangents = np.gradient(p, axis=0)
    tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    first = np.array([0.0, 1.0, 0.0]) if abs(tangents[0][1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n1 = unit(first - tangents[0] * float(np.dot(first, tangents[0])))
    normals, binormals = [n1], [unit(cross(tangents[0], n1))]
    for k in range(1, len(p)):
        n = normals[-1] - tangents[k] * float(np.dot(normals[-1], tangents[k]))
        n = unit(n) if float(np.linalg.norm(n)) > 1e-9 else normals[-1]
        normals.append(n)
        binormals.append(unit(cross(tangents[k], n)))
    return tangents, np.array(normals), np.array(binormals)


def tube(f: Frame, material: str, path: Sequence[Point] | np.ndarray, radii: float | Sequence[float], *, count: int = 8, squash: float = 1.0,
         uv: str | tuple[float, float] = 'metric', ends: bool = True) -> None:
    """A smooth tube along ``path`` (a polyline, resampled smoothly if it has fewer than 8 points) of radius ``radii`` (one number or one for each point).

    ``squash`` flattens the section along the first perpendicular. A radius of 0 at an end closes it to a point; with ``ends`` a
    tube whose end radius is not 0 is closed by a ring at 0 just beyond it.
    """
    p = np.asarray(path, dtype='f8')
    rad = np.full(len(p), float(radii)) if isinstance(radii, (int, float)) else np.asarray(radii, dtype='f8')
    if len(p) < 8:
        t = np.linspace(0.0, 1.0, 4 * len(p))
        keys = np.linspace(0.0, 1.0, len(p))
        p = np.stack([np.interp(t, keys, p[:, i]) for i in range(3)], axis=1)
        rad = np.interp(t, keys, rad)
        # a moving average smooths the corners of the resampled polyline
        kernel = np.array([0.25, 0.5, 0.25])
        for i in range(3):
            padded = np.pad(p[:, i], 1, mode='edge')
            p[:, i] = np.convolve(padded, kernel, mode='valid')
    if ends:
        tail = unit(p[-1] - p[-2]) * rad[-1] * 0.5
        head = unit(p[0] - p[1]) * rad[0] * 0.5
        if rad[-1] > 1e-6:
            p = np.vstack([p, p[-1] + tail])
            rad = np.append(rad, 0.0)
        if rad[0] > 1e-6:
            p = np.vstack([p[0] + head, p])
            rad = np.insert(rad, 0, 0.0)
    _, n, b = frames_along(p)
    theta = np.linspace(0.0, 2 * math.pi, count + 1)
    ring = np.cos(theta)[:, None, None] * n[None] * squash + np.sin(theta)[:, None, None] * b[None]
    grid = p[None] + ring * rad[None, :, None]
    skin(f, material, grid, around=p.mean(axis=0), closed=True, uv=uv)


def spiral(centre: Point, radius: float, turns: float, rise: float, count: int, *, start: float = 0.0, taper: float = 1.0) -> Array:
    """The points of a spiral about a vertical axis through ``centre``: ``turns`` turns climbing ``rise`` metres, the radius shrinking to ``taper`` of itself."""
    c = np.asarray(centre, dtype='f8')
    t = np.linspace(0.0, 1.0, count)
    angle = start + 2 * math.pi * turns * t
    r = radius * (1.0 + (taper - 1.0) * t)
    return np.stack([c[0] + r * np.cos(angle), c[1] + rise * t, c[2] + r * np.sin(angle)], axis=1)


def ring(f: Frame, material: str, centre: Point, radius: float, thickness: float, *, axis: Point = (0.0, 1.0, 0.0), count: int = 14, sides: int = 5) -> None:
    """A thin ring (a torus) about ``axis`` through ``centre``."""
    a = unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = unit(ref - a * float(np.dot(ref, a)))
    w = cross(a, u)
    c = np.asarray(centre, dtype='f8')
    angles = np.linspace(0.0, 2 * math.pi, count + 1)
    path = [c + radius * (u * math.cos(t) + w * math.sin(t)) for t in angles]
    tube(f, material, path, thickness, count=sides, ends=False)


def lathe(f: Frame, material: str, origin: Point, profile: Sequence[tuple[float, float]], *, count: int = 16, axis: Point = (0.0, 1.0, 0.0),
          uv: str | tuple[float, float] = 'metric', inside: bool = False) -> None:
    """A smooth surface of revolution about ``axis`` through ``origin`` from ``profile``, ``(radius, distance along the axis)`` points.

    The surface faces away from its axis; ``inside`` makes it face toward it (the inner wall of a bowl).
    """
    prof = np.asarray(profile, dtype='f8')
    a = unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = unit(ref - a * float(np.dot(ref, a)))
    w = cross(a, u)
    theta = np.linspace(0.0, 2 * math.pi, count + 1)
    o = np.asarray(origin, dtype='f8')
    directions = np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * w
    grid = o + directions[:, None, :] * prof[None, :, 0, None] + a * prof[None, :, 1, None]
    skin(f, material, grid, around=(o, a), away=not inside, closed=True, uv=uv)


def cloth_over(f: Frame, material: str, grid: Array) -> None:
    """Cloth lying over a surface, as a smooth skin of ``grid`` (columns, rows, 3) whose upper side is the face."""
    centre = grid.reshape(-1, 3).mean(axis=0)
    skin(f, material, grid, around=centre - np.array([0.0, 50.0, 0.0]))


def cloth_hang(f: Frame, material: str, origin: Point, along: Point, y_top: float, y_bottom: float, edges: Callable[[float], tuple[float, float]], *,
               folds: float = 6.0, amplitude: Callable[[float], float] = lambda t: 0.03, depth: float = 0.05, columns: int = 24, rows: int = 6, phase: float = 0.0,
               outward: Point = (0.0, 0.0, 1.0)) -> None:
    """Cloth hanging from ``y_top`` to ``y_bottom`` in vertical pleats, smooth across its folds (see :func:`~openglcontext_towns.heroes.furnishings_base.drape`).

    ``edges(y)`` gives the left and right edge as distances along ``along`` at height ``y``; ``amplitude(t)`` the depth of the pleats at ``t`` (0 at the bottom, 1 at the top);
    ``folds`` the pleats across the width. At detail 1 the grid has a third of the columns and at detail 2 it is one flat piece.
    """
    if f.detail >= 2:
        columns, rows = 2, 1
    elif f.detail == 1:
        columns, rows = max(4, columns // 3), max(2, rows // 2)
    o = np.asarray(origin, dtype='f8')
    a = unit(along)
    n = unit(outward)
    grid = np.zeros((columns + 1, rows + 1, 3))
    for j in range(rows + 1):
        t = j / rows
        y = y_bottom + (y_top - y_bottom) * t
        left, right = edges(y)
        for i in range(columns + 1):
            s = i / columns
            fold = 0.0 if f.detail >= 2 else amplitude(t) * math.sin(2 * math.pi * folds * s + phase)
            grid[i, j] = o + a * (left + (right - left) * s) + n * (depth + fold) + np.array([0.0, y, 0.0])
    centre = grid.reshape(-1, 3).mean(axis=0)
    skin(f, material, grid, around=centre - n * 50.0)


def glass_jar(f: Frame, x: float, y: float, z: float, *, radius: float = 0.06, height: float = 0.2, glass: str = 'ws_glass', lid: str = 'oak_dark') -> None:
    """A wide-mouthed jar of smooth translucent glass standing on ``(x, y, z)`` with a stopper in its mouth, the inside of the glass seen through its wall."""
    n = 14 if f.detail == 0 else 8
    r, h = radius, height
    lathe(f, glass, (x, y, z), [(0.0, 0.0), (r * 0.85, 0.0), (r, h * 0.1), (r, h * 0.78), (r * 0.8, h * 0.9), (r * 0.66, h * 0.95), (r * 0.66, h)], count=n)
    lathe(f, lid, (x, y + h - 0.012, z), [(0.0, 0.0), (r * 0.72, 0.0), (r * 0.72, 0.03), (0.0, 0.03)], count=n)
