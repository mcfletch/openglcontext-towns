"""Where the river's surface can be seen from, as the boxes of space a viewer stands in.

The river reflects the town in a second draw of the scene, which is worth paying only where a viewer can see the water.
The water lies in a trench between banks and buildings, and a viewer's frustum meeting a river stretch says little about
whether the surface is in view. :func:`water_view_boxes` finds, for a viewer at each of several heights above the ground,
the squares of ground from which a point of the water within ``reach`` metres is in line of sight past the ground and the
buildings; :func:`reflection_zones` writes those as ``OGLC_zone`` boxes that name the river's stretches
(:class:`openglcontext_towns.engine.river_meshes`), so a stretch draws its reflection for a viewer inside one and is the sky's
reflection elsewhere. A viewer above the highest band is inside one box over the whole extent.

Visibility is judged conservatively: buildings occlude by their storeys without the roof, each square is tried from its
corners and middle, and the squares found are grown by one. A viewer at the edge of a box has the reflection already drawn.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode, ZoneNode, zone_box

__all__ = ['BANDS', 'CELL', 'SKY', 'WaterView', 'ZoneBox', 'reflection_zone_nodes', 'reflection_zones', 'town_water_view', 'town_water_zones', 'water_view_boxes']

Array = np.ndarray

#: The side of a square of ground, metres.
CELL = 6.0
#: The heights above the ground a viewer's eye is tried at, (the least, the most) metres each band's box covers: walking, up a stair or
#: bridge or stood on a roof, and low flight.
BANDS: tuple[tuple[float, float], ...] = ((0.0, 4.5), (4.5, 12.0), (12.0, 30.0))
#: The height above the highest ground from which a viewer is in the one box over the extent.
SKY = BANDS[-1][1]
#: The spacing of the ground's heights the lines of sight are tested against, metres.
GRID = 2.0
#: How far a line of sight is let to pass below the surface it meets before it is blocked, so that a bank at the water's edge does not hide the water.
TOLERANCE = 0.25
#: The water is tried at its middle and this share of the way to each bank.
BANK_SHARE = 0.8


@dataclass(frozen=True)
class ZoneBox:
    """A box of space, from ``low`` to ``high`` (x, y, z), from which the water can be seen."""

    low: tuple[float, float, float]
    high: tuple[float, float, float]

    @property
    def centre(self) -> tuple[float, float, float]:
        return tuple((a + b) / 2 for a, b in zip(self.low, self.high, strict=True))  # type: ignore[return-value]

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(b - a for a, b in zip(self.low, self.high, strict=True))  # type: ignore[return-value]


@dataclass(frozen=True)
class WaterView:
    """What :func:`water_view_boxes` found: the boxes, the squares behind them and the squares' size."""

    boxes: list[ZoneBox]
    cells: Array
    origin: tuple[float, float]
    cell: float


def _surface(height: Callable[[Array, Array], Array], footprints: Sequence[tuple[Array, float]], bounds: tuple[float, float, float, float]
             ) -> tuple[Array, Array, Array]:
    """The ground and the tops of the buildings on a grid of :data:`GRID` metres over ``bounds``: x, z of the nodes and the height of each."""
    x0, z0, x1, z1 = bounds
    xs = np.arange(x0, x1 + GRID, GRID)
    zs = np.arange(z0, z1 + GRID, GRID)
    gx, gz = np.meshgrid(xs, zs, indexing='ij')
    ground = np.asarray(height(gx, gz), dtype='f8')
    top = ground.copy()
    for corners, rise in footprints:
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        i0, i1 = max(int((lo[0] - x0) // GRID), 0), min(int((hi[0] - x0) // GRID) + 2, len(xs))
        j0, j1 = max(int((lo[1] - z0) // GRID), 0), min(int((hi[1] - z0) // GRID) + 2, len(zs))
        if i0 >= i1 or j0 >= j1:
            continue
        px, pz = gx[i0:i1, j0:j1], gz[i0:i1, j0:j1]
        inside = np.ones(px.shape, dtype=bool)
        for k in range(len(corners)):
            a, b = corners[k], corners[(k + 1) % len(corners)]
            side = (b[0] - a[0]) * (pz - a[1]) - (b[1] - a[1]) * (px - a[0])
            inside &= side >= 0 if _anticlockwise(corners) else side <= 0
        raised = ground[i0:i1, j0:j1].max() + rise
        top[i0:i1, j0:j1] = np.where(inside, np.maximum(top[i0:i1, j0:j1], raised), top[i0:i1, j0:j1])
    return gx, gz, top


def _anticlockwise(corners: Array) -> bool:
    x, z = corners[:, 0], corners[:, 1]
    return float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)) > 0.0


def _sample(top: Array, bounds: tuple[float, float, float, float], x: Array, z: Array) -> Array:
    """The surface height at points, the nearest node's."""
    i = np.clip(np.rint((x - bounds[0]) / GRID).astype(int), 0, top.shape[0] - 1)
    j = np.clip(np.rint((z - bounds[1]) / GRID).astype(int), 0, top.shape[1] - 1)
    return top[i, j]


def _water_points(course: tuple[Array, Array]) -> Array:
    """Points of the water (x, y, z): the middle of the course and toward each bank, at every point of it."""
    points, widths = course
    direction = np.gradient(points[:, [0, 2]], axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    across = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    out = []
    for share in (-BANK_SHARE, 0.0, BANK_SHARE):
        offset = across * (widths[:, None] * share / 2)
        out.append(np.column_stack([points[:, 0] + offset[:, 0], points[:, 1], points[:, 2] + offset[:, 1]]))
    return np.concatenate(out)


def _sees(eyes: Array, water: Array, top: Array, bounds: tuple[float, float, float, float], reach: float) -> Array:
    """For each eye (x, y, z), whether any point of ``water`` within ``reach`` is in line of sight over the surface ``top``."""
    seen = np.zeros(len(eyes), dtype=bool)
    for k, eye in enumerate(eyes):
        offsets = water - eye
        flat = np.hypot(offsets[:, 0], offsets[:, 2])
        near = np.nonzero(flat <= reach)[0]
        if not len(near):
            continue
        steps = max(int(reach / GRID), 2)
        t = np.linspace(0.0, 1.0, steps + 1)[1:-1]
        along = eye[None, None, :] + offsets[near][:, None, :] * t[None, :, None]
        blocked = _sample(top, bounds, along[..., 0], along[..., 2]) - TOLERANCE > along[..., 1]
        nearest = flat[near][:, None] * t[None, :] < GRID                # the viewer's own footing is not an obstacle
        seen[k] = bool((~(blocked & ~nearest).any(axis=1)).any())
    return seen


def _merge(cells: Array) -> list[tuple[int, int, int, int]]:
    """The true squares of a boolean grid as rectangles (i0, i1, j0, j1), half open: runs along j, joined where the next row has the same run."""
    open_runs: dict[tuple[int, int], int] = {}
    out: list[tuple[int, int, int, int]] = []
    for i in range(cells.shape[0] + 1):
        runs = set()
        if i < cells.shape[0]:
            row = np.concatenate([[False], cells[i], [False]])
            edges = np.flatnonzero(row[1:] != row[:-1])
            runs = {(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)}
        for run, start in list(open_runs.items()):
            if run not in runs:
                out.append((start, i, run[0], run[1]))
                del open_runs[run]
        for run in runs:
            open_runs.setdefault(run, i)
    return out


def _grown(cells: Array) -> Array:
    grown = cells.copy()
    grown[1:] |= cells[:-1]
    grown[:-1] |= cells[1:]
    grown[:, 1:] |= cells[:, :-1]
    grown[:, :-1] |= cells[:, 1:]
    return grown


def water_view_boxes(height: Callable[[Array, Array], Array], course: tuple[Array, Array], bounds: tuple[float, float, float, float], *,
                     footprints: Sequence[tuple[Array, float]] = (), reach: float = 150.0, cell: float = CELL,
                     bands: Sequence[tuple[float, float]] = BANDS) -> WaterView:
    """The boxes of space from which the river ``course`` (points and widths, as :func:`openglcontext_towns.rivers.river_course`) can be seen.

    ``height(x, z)`` is the ground, ``footprints`` the buildings as ``(corners (n, 2), storeys' height)``, ``bounds`` the extent
    (x0, z0, x1, z1) boxes are made over and ``reach`` how far from a viewer water counts as seen. A box covers a run of squares
    of ``cell`` metres and, for one of ``bands``, the heights above the ground the band names. The squares of a band are those from
    which the water is in view for an eye at the middle of the band, grown by one square.
    """
    x0, z0, x1, z1 = bounds
    reach_bounds = (x0 - reach, z0 - reach, x1 + reach, z1 + reach)
    _gx, _gz, top = _surface(height, footprints, reach_bounds)
    water = _water_points(course)
    ni, nj = math.ceil((x1 - x0) / cell), math.ceil((z1 - z0) / cell)
    cx = x0 + (np.arange(ni) + 0.5) * cell
    cz = z0 + (np.arange(nj) + 0.5) * cell
    ground = np.asarray(height(*np.meshgrid(cx, cz, indexing='ij')), dtype='f8')
    # the highest ground a square or its neighbours has, which a viewer on a bank or a bridge stands over
    around = ground.copy()
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted = np.full_like(ground, -np.inf)
        shifted[max(di, 0):ni + min(di, 0), max(dj, 0):nj + min(dj, 0)] = ground[max(-di, 0):ni + min(-di, 0), max(-dj, 0):nj + min(-dj, 0)]
        around = np.maximum(around, shifted)
    low_ground = np.minimum(ground, around)
    boxes: list[ZoneBox] = []
    seen_all = np.zeros((ni, nj), dtype=bool)
    for lowest, highest in bands:
        middle = (lowest + highest) / 2 if lowest else 1.7
        points = [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        cells = np.zeros((ni, nj), dtype=bool)
        for fx, fz in points:
            ex = x0 + (np.arange(ni)[:, None] + fx) * cell + np.zeros((1, nj))
            ez = z0 + (np.arange(nj)[None, :] + fz) * cell + np.zeros((ni, 1))
            eye_y = np.asarray(height(ex, ez), dtype='f8') + middle
            eyes = np.column_stack([ex.ravel(), eye_y.ravel(), ez.ravel()])
            # a viewer inside a building sees only through its windows: not tried
            inside_ground = _sample(top, reach_bounds, ex.ravel(), ez.ravel()) > np.asarray(height(ex, ez), dtype='f8').ravel() + 1.0
            candidates = np.flatnonzero(~inside_ground & _near_water(eyes, water, reach))
            if len(candidates):
                found = _sees(eyes[candidates], water, top, reach_bounds, reach)
                cells.ravel()[candidates[found]] = True
        cells = _grown(cells)
        seen_all |= cells
        for i0, i1, j0, j1 in _merge(cells):
            block = (slice(i0, i1), slice(j0, j1))
            boxes.append(ZoneBox((x0 + i0 * cell, float(low_ground[block].min()) + lowest - 1.0 * (lowest == 0.0), z0 + j0 * cell),
                                 (x0 + i1 * cell, float(around[block].max()) + highest, z0 + j1 * cell)))
    return WaterView(boxes, seen_all, (x0, z0), cell)


def _near_water(eyes: Array, water: Array, reach: float) -> Array:
    """Whether each eye has a point of water within ``reach`` metres across the ground."""
    near = np.zeros(len(eyes), dtype=bool)
    for start in range(0, len(eyes), 2048):
        block = eyes[start:start + 2048]
        d = np.hypot(block[:, None, 0] - water[None, :, 0], block[:, None, 2] - water[None, :, 2])
        near[start:start + 2048] = (d <= reach).any(axis=1)
    return near


def _regions(view: WaterView, bounds: tuple[float, float, float, float], ground_top: float) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """The regions of space the reflection is drawn from, as (name, centre, size): the boxes of ``view``, then the one over the extent from
    :data:`SKY` metres above ``ground_top``, the highest ground, up."""
    regions = [('water-view-%d' % k, box.centre, box.size) for k, box in enumerate(view.boxes)]
    x0, z0, x1, z1 = bounds
    regions.append(('water-sky', ((x0 + x1) / 2, ground_top + SKY + 2000.0, (z0 + z1) / 2), (x1 - x0, 4000.0, z1 - z0)))
    return regions


def reflection_zones(view: WaterView, mirrors: Sequence[SceneNode], bounds: tuple[float, float, float, float], ground_top: float) -> list[ZoneNode]:
    """The ``OGLC_zone`` nodes of :func:`_regions` that let ``mirrors``, the river's stretches written to the same document, draw their reflection."""
    return [ZoneNode(name, zone_box(size), translation=centre, mirrors=tuple(mirrors)) for name, centre, size in _regions(view, bounds, ground_top)]


def reflection_zone_nodes(view: WaterView, mirrors: Sequence[Any], bounds: tuple[float, float, float, float], ground_top: float) -> list[Any]:
    """The scenegraph nodes of :func:`_regions`: a ``Transform`` over a ``Zone`` for each, letting ``mirrors``, the river's shapes, draw their
    reflection for a viewer inside."""
    from OpenGLContext.scenegraph.basenodes import Transform, Zone, ZoneMirrors
    return [Transform(translation=centre, children=[Zone(size=size, settings=[ZoneMirrors(nodes=list(mirrors))])])
            for _name, centre, size in _regions(view, bounds, ground_top)]


def town_water_view(town: object, terrain: object, extent: float, *, reach: float | None = None
                    ) -> tuple[WaterView, tuple[float, float, float, float], float] | None:
    """Where the river of ``terrain`` can be seen from in ``town``, over ``extent`` metres each way from the origin: the :class:`WaterView`, the
    bounds and the height of the highest ground; None where the terrain has no river.

    ``reach`` is how far from a viewer water counts as seen, :data:`openglcontext_towns.engine.RIVER_REFLECTION_RANGE` by default. The buildings
    occlude by the height of their storeys.
    """
    from openglcontext_towns.biography import footprints
    from openglcontext_towns.engine import RIVER_REFLECTION_RANGE
    from openglcontext_towns.rivers import river_course
    bounds = (-extent, -extent, extent, extent)
    course = river_course(terrain, bounds)
    if course is None:
        return None
    occluders = [(corners, float(sum(spec.house.storeys))) for spec in town.buildings for corners in footprints(spec)]  # type: ignore[attr-defined]
    view = water_view_boxes(terrain.height, course, bounds, footprints=occluders,  # type: ignore[attr-defined]
                            reach=RIVER_REFLECTION_RANGE if reach is None else reach)
    ground_top = float(np.max(terrain.height(*np.meshgrid(np.linspace(-extent, extent, 60), np.linspace(-extent, extent, 60)))))  # type: ignore[attr-defined]
    return view, bounds, ground_top


def town_water_zones(town: object, terrain: object, extent: float, mirrors: Sequence[SceneNode], *, reach: float | None = None) -> list[ZoneNode]:
    """The zones that let ``mirrors``, the stretches of the river of ``terrain``, reflect the ``town`` for a viewer who can see the water
    (:func:`town_water_view`); an empty list where the terrain has no river."""
    found = town_water_view(town, terrain, extent, reach=reach)
    if found is None or not mirrors:
        return []
    view, bounds, ground_top = found
    return reflection_zones(view, mirrors, bounds, ground_top)
