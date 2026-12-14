"""What stands on and between fields: hedgerows, dry-stone walls, post-and-rail fences, gates, stooks, a plough.

Every builder takes world coordinates and a ``height(x, z)`` callable and stands its pieces on the ground under them. Runs of
hedge and wall are swept along the boundary as one surface whose rows follow the terrain; the pieces of a boundary are cut at
fixed distances along each edge, so two tiles that share a boundary build the halves of the same run.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.noise import fractal_noise, value_noise
from openglcontext_towns.parts import beam
from openglcontext_towns.props import blob
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross
from openglcontext_towns.yard import haystack, tree

__all__ = ['PIECE', 'hedge_run', 'wall_run', 'fence_run', 'gate', 'boundary_tree', 'stook', 'plough', 'rick', 'foliage_colour']

Array = np.ndarray
Ground = Callable[[Array, Array], Array]

#: The length of one piece of a boundary, metres: the unit tiles cut a run by, and the distance between rows of a hedge or wall.
PIECE = 3.0
#: The width of the opening a gate or gap leaves in a boundary, metres.
GATE_WIDTH = 3.6
UP = np.array([0.0, 1.0, 0.0])
#: The cross-section of a hedge as (across, up) in units of its half-width and its height, from the left foot over the crown to the right foot.
HEDGE_PROFILE = np.array([(-1.0, 0.0), (-1.06, 0.38), (-0.82, 0.78), (-0.38, 0.98), (0.38, 1.0), (0.82, 0.78), (1.06, 0.38), (1.0, 0.0)])
#: The same at a distance: a low, wide mound.
HEDGE_FAR = np.array([(-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)])
#: The cross-section of a dry-stone wall in metres: a battered face each side and a flat coping.
WALL_FAR = np.array([(-0.40, 0.0), (-0.28, 1.2), (0.28, 1.2), (0.40, 0.0)])
WALL_PROFILE = np.array([(-0.40, 0.0), (-0.31, 0.55), (-0.27, 1.02), (-0.31, 1.2), (0.31, 1.2), (0.27, 1.02), (0.31, 0.55), (0.40, 0.0)])


def foliage_colour(seed: int) -> Callable[[Array, Material], Array]:
    """A vertex colour function that mottles hedge and leaf surfaces: lighter and darker patches with a trace of blossom."""
    def colour(points: Array, material: Material) -> Array:
        x, z = points[:, 0], points[:, 2]
        patch = fractal_noise(seed, x, z, 2.4, 3)
        tone = 0.72 + 0.62 * patch
        warm = fractal_noise(seed + 1, x, z, 7.0, 2) - 0.5
        blossom = np.clip((fractal_noise(seed + 2, x, z, 1.6, 2) - 0.78) * 4.0, 0.0, 0.5)
        return np.stack([tone * (1.0 + 0.35 * warm) + blossom, tone * (1.0 - 0.05 * warm) + blossom, tone * (1.0 - 0.3 * warm) + blossom * 0.8], axis=1)
    return colour


def _sweep(mesh: MeshBuilder, material: str, base: Array, side: Array, across: Array, up: Array, scale: float, caps: tuple[bool, bool]) -> None:
    """A surface through ``base`` (n, 3) with a profile at every station: ``across`` and ``up`` (n, m) in metres, to the side of ``side`` (n, 2)."""
    n, m = across.shape
    if n < 2:
        return
    pts = np.repeat(base[:, None, :], m, axis=1)
    pts[..., 0] += side[:, None, 0] * across
    pts[..., 2] += side[:, None, 1] * across
    pts[..., 1] += up
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(base[:, [0, 2]], axis=0), axis=1))])
    for flip in (False, True):
        grid = pts[:, ::-1] if flip else pts
        du, dv = np.gradient(grid, axis=0), np.gradient(grid, axis=1)
        normals = cross(du, dv)
        outward = grid - (base + UP * (up.max(axis=1, keepdims=True) * 0.45))[:, None, :]
        if float(np.sum(normals * outward)) > 0.0:
            break
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-9)
    profile = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(grid, axis=1), axis=2), axis=1)], axis=1)
    uvs = np.stack([np.broadcast_to(along[:, None], (n, m)) / scale, profile / scale], axis=2)
    mesh.surface(material, grid, normals, uvs)
    for end, enabled in zip((0, n - 1), caps):
        if enabled and m >= 3:
            ring = grid[end]
            heading = grid[min(end + 1, n - 1)].mean(axis=0) - grid[max(end - 1, 0)].mean(axis=0)
            facing = cross(ring[1] - ring[0], ring[2] - ring[0])
            want = -heading if end == 0 else heading
            mesh.polygon(material, ring if float(facing @ want) >= 0.0 else ring[::-1])


def _runs(keep: Array) -> list[tuple[int, int]]:
    """The first and last index of each run of consecutive True values."""
    out, start = [], None
    for k, flag in enumerate(keep.tolist() + [False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            out.append((start, k - 1))
            start = None
    return out


def hedge_run(mesh: MeshBuilder, height: Ground, a: Array, b: Array, keep: Array, seed: int, detail: int, *, material: str = 'hedge') -> None:
    """A hedge along the edge a to b, in the pieces ``keep`` (a bool per piece, counted from ``a``).

    The hedge is a swept surface 1.1 to 1.8 m wide and 1.4 to 2.2 m high whose width and height wander with the noise at each
    station and whose crown and flanks are roughened by it; consecutive kept pieces are one surface. At ``detail`` 0 tufts of
    leaf cards stand along the top, at 2 the hedge is a low three-point mound.
    """
    length = float(np.hypot(*(b - a)))
    for first, last in _runs(keep):
        # one row per piece end, with a second row in the middle of each piece at detail 0
        density = 1 if detail >= 1 else 2
        rows = np.arange(first * density, (last + 1) * density + 1) * (PIECE / density)
        rows = np.minimum(rows, length)
        if detail >= 2 and len(rows) > 2:
            rows = np.append(rows[:-1:2], rows[-1])
        direction = (b - a) / max(length, 1e-9)
        xz = a + direction * rows[:, None]
        ground = np.asarray(height(xz[:, 0], xz[:, 1]), dtype='f8')
        base = np.stack([xz[:, 0], ground - 0.1, xz[:, 1]], axis=1)
        side = np.tile(np.array([-direction[1], direction[0]]), (len(rows), 1))
        profile = HEDGE_FAR if detail >= 2 else HEDGE_PROFILE
        half = 0.58 + 0.3 * value_noise(seed, xz[:, 0], xz[:, 1], 7.0)
        tall = 1.45 + 0.75 * value_noise(seed + 3, xz[:, 0], xz[:, 1], 9.0)
        if detail >= 2:
            half, tall = half * 1.2, tall * 0.75
        across = profile[None, :, 0] * half[:, None]
        up = profile[None, :, 1] * tall[:, None] + 0.1
        # roughen the crown and flanks, leaving the feet where they are
        grow = np.zeros_like(up)
        grow[:, 1:-1] = 1.0
        px = base[:, None, 0] + side[:, None, 0] * across
        pz = base[:, None, 2] + side[:, None, 1] * across
        shag = value_noise(seed + 5, px, pz, 1.1)
        across = across + (shag - 0.5) * 0.30 * grow * np.sign(across)
        up = up + (value_noise(seed + 6, px, pz, 0.9) - 0.5) * 0.45 * grow
        _sweep(mesh, material, base, side, across, up, 2.0, (detail < 2, detail < 2))
        if detail == 0:
            _tufts(mesh, base, side, half, tall, seed)


def _tufts(mesh: MeshBuilder, base: Array, side: Array, half: Array, tall: Array, seed: int) -> None:
    """Crossed leaf cards along the crown of a hedge, one every few metres, to break the outline."""
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    for k in range(1, len(base) - 1, 3):
        lateral = (value_noise(seed + 9, base[k, 0:1], base[k, 2:3], 3.1)[0] - 0.5) * half[k] * 1.1
        centre = (base[k, 0] + side[k, 0] * lateral, base[k, 1] + tall[k] * 0.96, base[k, 2] + side[k, 1] * lateral)
        name = ('leaf', 'leaf_light', 'leaf_dark')[int(value_noise(seed + 10, base[k, 0:1], base[k, 2:3], 2.3)[0] * 2.999)]
        blob(frame, name, centre, 0.34 + 0.14 * float(value_noise(seed + 11, base[k, 0:1], base[k, 2:3], 2.0)[0]), squash=0.9)


def wall_run(mesh: MeshBuilder, height: Ground, a: Array, b: Array, keep: Array, seed: int, detail: int, *, material: str = 'stone_rubble') -> None:
    """A dry-stone wall along the edge a to b in the pieces ``keep``: tapering faces, a coping whose height wavers, rows following the ground."""
    length = float(np.hypot(*(b - a)))
    for first, last in _runs(keep):
        rows = np.minimum(np.arange(first, last + 2) * PIECE, length)
        if detail >= 2 and len(rows) > 2:
            rows = np.append(rows[:-1:2], rows[-1])
        direction = (b - a) / max(length, 1e-9)
        xz = a + direction * rows[:, None]
        ground = np.asarray(height(xz[:, 0], xz[:, 1]), dtype='f8')
        base = np.stack([xz[:, 0], ground - 0.15, xz[:, 1]], axis=1)
        side = np.tile(np.array([-direction[1], direction[0]]), (len(rows), 1))
        profile = WALL_FAR if detail >= 2 else WALL_PROFILE
        across = np.tile(profile[None, :, 0], (len(rows), 1))
        coping = (value_noise(seed + 21, xz[:, 0], xz[:, 1], 2.5) - 0.5) * 0.18
        up = profile[None, :, 1] + 0.15 + np.where(profile[None, :, 1] > 1.0, coping[:, None], 0.0)
        _sweep(mesh, material, base, side, across, up, 1.8, (detail < 2, detail < 2))


def fence_run(mesh: MeshBuilder, height: Ground, a: Array, b: Array, keep: Array, seed: int, detail: int, *, wood: str = 'oak_weathered') -> None:
    """A post-and-rail fence along the edge a to b in the pieces ``keep``: a post at each end of a piece, two rails between."""
    if detail >= 2:
        return
    length = float(np.hypot(*(b - a)))
    direction = (b - a) / max(length, 1e-9)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    for first, last in _runs(keep):
        steps = np.minimum(np.arange(first, last + 2) * PIECE, length)
        xz = a + direction * steps[:, None]
        ground = np.asarray(height(xz[:, 0], xz[:, 1]), dtype='f8')
        post_height = 1.15 + (value_noise(seed + 31, xz[:, 0], xz[:, 1], 5.0) - 0.5) * 0.12
        for k in range(len(steps)):
            lean = (value_noise(seed + 32, xz[k:k + 1, 0], xz[k:k + 1, 1], 1.7)[0] - 0.5) * 0.08
            foot = np.array([xz[k, 0], ground[k] - 0.2, xz[k, 1]])
            beam(frame, wood, foot, foot + np.array([lean, post_height[k] + 0.2, 0.0]), 0.12, 0.12, np.array([1.0, 0.0, 0.0]))
        for k in range(len(steps) - 1):
            for t in (0.45, 0.85):
                p = np.array([xz[k, 0], ground[k] + post_height[k] * t, xz[k, 1]])
                q = np.array([xz[k + 1, 0], ground[k + 1] + post_height[k + 1] * t, xz[k + 1, 1]])
                beam(frame, wood, p, q, 0.07, 0.1, UP, extend=0.04)


def gate(mesh: MeshBuilder, height: Ground, a: Array, b: Array, kind: str, detail: int, *, stone: bool = False) -> None:
    """A gateway between the points ``a`` and ``b`` (x, z): two posts, and a five-bar timber gate where ``kind`` is ``'gate'``.

    The posts are oak, or stone piers with a coping where ``stone`` is set, as at the end of a dry-stone wall.
    """
    if detail >= 2:
        return
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    ground = [float(height(np.array([p[0]]), np.array([p[1]]))[0]) for p in (a, b)]
    post = 1.5
    for p, y in zip((a, b), ground):
        foot = np.array([p[0], y - 0.25, p[1]])
        if stone:
            frame.box('stone_rubble', foot - np.array([0.28, 0.0, 0.28]), np.eye(3), (0.56, post + 0.25, 0.56), long_axis=None)
            frame.box('stone_dark', foot + np.array([-0.34, post + 0.25, -0.34]), np.eye(3), (0.68, 0.1, 0.68), long_axis=None)
        else:
            beam(frame, 'oak_dark', foot, foot + UP * (post + 0.25), 0.2, 0.2, np.array([1.0, 0.0, 0.0]))
    if kind != 'gate':
        return
    along = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
    p0, p1 = a + along * 0.14, b - along * 0.14
    y0 = min(ground)
    rails = [0.2 + 0.22 * k for k in range(4)]
    for r in rails:
        beam(frame, 'oak_weathered', np.array([p0[0], y0 + r + 0.1, p0[1]]), np.array([p1[0], y0 + r + 0.1, p1[1]]), 0.06, 0.1, UP)
    top = rails[-1] + 0.15
    for p in (p0, p1):
        beam(frame, 'oak_weathered', np.array([p[0], y0 + 0.1, p[1]]), np.array([p[0], y0 + top, p[1]]), 0.09, 0.1, np.array([1.0, 0, 0]))
    beam(frame, 'oak_weathered', np.array([p0[0], y0 + 0.3, p0[1]]), np.array([p1[0], y0 + top - 0.1, p1[1]]), 0.06, 0.1, UP)


def boundary_tree(mesh: MeshBuilder, height: Ground, x: float, z: float, stream: Stream, detail: int) -> None:
    """A broadleaf tree standing in a hedgerow at (x, z), 6 to 11 m high."""
    y = float(height(np.array([x]), np.array([z]))[0])
    frame = Frame(mesh, (0.0, y, 0.0), 0.0, None, detail=detail)
    tree(frame, x, z, stream.uniform(6.0, 11.0), stream)


def stook(mesh: MeshBuilder, y: float, x: float, z: float, yaw: float, stream: Stream, detail: int) -> None:
    """A stook of corn: sheaves leaning together over the point (x, z) with their heads tied, straw coloured."""
    frame = Frame(mesh, (0.0, y, 0.0), 0.0, None, detail=1)
    count = 3 if detail >= 1 else 5
    for k in range(count):
        a = yaw + k * math.pi * 2.0 / count + stream.uniform(-0.2, 0.2)
        foot = np.array([x + 0.26 * math.cos(a), -0.02, z + 0.26 * math.sin(a)])
        head = np.array([x + 0.04 * math.cos(a + 1.0), 0.92 + stream.uniform(-0.04, 0.04), z + 0.04 * math.sin(a + 1.0)])
        beam(frame, 'hay', foot, head, 0.2, 0.2, UP, extend=0.0)
    if detail == 0:
        beam(frame, 'sack', np.array([x, 0.62, z]) - np.array([0.13, 0.0, 0.0]), np.array([x, 0.62, z]) + np.array([0.13, 0.0, 0.0]), 0.05, 0.05, UP)


def rick(mesh: MeshBuilder, height: Ground, x: float, z: float, stream: Stream, detail: int) -> None:
    """A haystack, 1.7 to 2.3 m in radius, standing on the ground at (x, z)."""
    if detail >= 2:
        return
    y = float(height(np.array([x]), np.array([z]))[0])
    frame = Frame(mesh, (0.0, y, 0.0), 0.0, None, detail=detail)
    haystack(frame, x, z, stream.uniform(1.7, 2.3), stream.uniform(3.0, 3.8), stream)


def plough(mesh: MeshBuilder, height: Ground, x: float, z: float, yaw: float, detail: int) -> None:
    """A wheeled plough left in the furrow at (x, z), its beam pointing along ``yaw``: a beam, two stilts, a coulter, a share and a wheel."""
    if detail >= 2:
        return
    u = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    n = np.array([-u[2], 0.0, u[0]])
    y = float(height(np.array([x]), np.array([z]))[0])
    frame = Frame(mesh, (0.0, y, 0.0), 0.0, None, detail=detail)
    o = np.array([x, 0.0, z])
    beam(frame, 'oak_weathered', o - u * 1.1 + UP * 0.55, o + u * 1.9 + UP * 0.78, 0.1, 0.14, UP)
    for side in (-0.28, 0.28):
        beam(frame, 'oak_weathered', o - u * 0.9 + n * side * 0.3 + UP * 0.35, o - u * 1.9 + n * side * 1.2 + UP * 1.15, 0.05, 0.07, UP)
    beam(frame, 'iron', o + u * 0.5 + UP * 0.68, o + u * 0.8 + UP * 0.0, 0.04, 0.08, n)
    beam(frame, 'iron', o + u * 0.25 + UP * 0.02, o - u * 0.55 - n * 0.1 + UP * 0.1, 0.1, 0.05, UP)
    beam(frame, 'oak_dark', o - u * 0.45 + UP * 0.2, o - u * 1.1 - n * 0.35 + UP * 0.28, 0.2, 0.04, UP)
    centre = o + u * 1.55 + UP * 0.32
    beam(frame, 'oak_dark', centre - n * 0.24, centre + n * 0.24, 0.07, 0.07, UP)
    for side in (-1, 1):
        for k in range(4):
            a = k * math.pi / 4
            d = np.array([math.cos(a) * u[0], math.sin(a), math.cos(a) * u[2]]) * 0.32
            beam(frame, 'oak_dark', centre + n * 0.24 * side - d, centre + n * 0.24 * side + d, 0.05, 0.04, n)
    hold = o + u * 1.9 + UP * 0.75
    beam(frame, 'iron', hold, hold + UP * 0.25, 0.03, 0.03, n)
