"""The plan drawn over the town: zones, ways, plot outlines and the wealth of the ground, draped on the terrain.

The overlay is built from the same stage outputs the generator reads, so what it shows is what the generator
used. It is one mesh of flat, lit-by-itself materials (``overlay_*``), kept apart from the town's own geometry
so a viewer can show it, hide it or load it beside the town.
"""
from __future__ import annotations

import math

import numpy as np
from opengl_extrusions import Mesh

from openglcontext_towns.geometry import points_in_polygon, resample_polyline
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.terrain import Ground
from openglcontext_towns.town import Town

__all__ = ['plan_overlay', 'OVERLAY_LAYERS', 'ZONE_COLOURS']

OVERLAY_LAYERS = ('zones', 'ways', 'plots', 'wealth', 'features')
ZONE_COLOURS = {
    'noble': (0.55, 0.2, 0.8), 'merchant': (0.9, 0.7, 0.1), 'craft': (0.2, 0.7, 0.3), 'tenements': (0.8, 0.4, 0.2),
    'slum': (0.5, 0.15, 0.1), 'market': (0.95, 0.9, 0.3), 'docks': (0.1, 0.5, 0.8), 'park': (0.3, 0.8, 0.3),
    'no-build': (0.9, 0.1, 0.1), 'thieves': (0.3, 0.3, 0.35), 'religious': (0.95, 0.95, 0.95),
}
LIFT = 0.18


def _strip(mesh: MeshBuilder, material: str, a: np.ndarray, b: np.ndarray, width: float, height: Ground, colour: tuple[float, float, float]) -> None:
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-3:
        return
    d = d / length
    n = np.array([-d[1], d[0]]) * width / 2
    ys = [float(height(p[0], p[1])) + LIFT for p in (a, b)]
    mesh.quad(material, np.array([a[0] - n[0], ys[0], a[1] - n[1]]), np.array([a[0] + n[0], ys[0], a[1] + n[1]]),
              np.array([b[0] + n[0], ys[1], b[1] + n[1]]), np.array([b[0] - n[0], ys[1], b[1] - n[1]]), cell=60.0, color=colour)
    # wound the other way too, so the line shows from above whichever way it runs
    mesh.quad(material, np.array([a[0] + n[0], ys[0], a[1] + n[1]]), np.array([a[0] - n[0], ys[0], a[1] - n[1]]),
              np.array([b[0] - n[0], ys[1], b[1] - n[1]]), np.array([b[0] + n[0], ys[1], b[1] + n[1]]), cell=60.0, color=colour)


def plan_overlay(town: Town, library: MaterialLibrary, bounds: tuple[float, float, float, float], height: Ground,
                 layers: tuple[str, ...] = OVERLAY_LAYERS, cell: float = 6.0) -> Mesh:
    """The overlay mesh for the plan inside ``bounds``; ``height(x, z)`` is the ground."""
    mesh = MeshBuilder({name: library[name] for name in library._materials}, cell=60.0)
    x0, z0, x1, z1 = bounds
    xs = np.arange(math.floor(x0 / cell) * cell, x1, cell)
    zs = np.arange(math.floor(z0 / cell) * cell, z1, cell)
    if 'wealth' in layers:
        gx, gz = np.meshgrid(xs + cell / 2, zs + cell / 2)
        pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
        inside = points_in_polygon(pts, town.streets.boundary)
        wealth = town.fields.wealth(pts)
        for (px, pz), w, ok in zip(pts, wealth, inside):
            if not ok:
                continue
            colour = (min(1.0, 2.0 * w), min(1.0, 2.0 * (1 - w)), 0.15)
            _cell(mesh, 'overlay_heat', px, pz, cell, height, colour, LIFT * 0.5)
    if 'zones' in layers:
        for zone in town.plan.zones:
            poly = np.array(zone.polygon, dtype='f8')
            gx, gz = np.meshgrid(xs + cell / 2, zs + cell / 2)
            pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
            for px, pz in pts[points_in_polygon(pts, poly)]:
                _cell(mesh, 'overlay_zone', px, pz, cell, height, ZONE_COLOURS.get(zone.kind, (0.7, 0.7, 0.7)), LIFT * 0.8)
    if 'ways' in layers:
        for _i, kind, line in town.streets.lines:
            dense = resample_polyline(line, 4.0)
            colour = {'main': (1.0, 0.85, 0.2), 'street': (0.2, 0.9, 1.0), 'lane': (0.6, 1.0, 0.6)}.get(kind, (1, 1, 1))
            for a, b in zip(dense[:-1], dense[1:]):
                if x0 <= a[0] <= x1 and z0 <= a[1] <= z1:
                    _strip(mesh, 'overlay_line', a, b, 0.7 if kind != 'main' else 1.1, height, colour)
        for block in town.blocks:
            for lane in block.lanes:
                dense = resample_polyline(np.array(lane, dtype='f8'), 4.0)
                for a, b in zip(dense[:-1], dense[1:]):
                    if x0 <= a[0] <= x1 and z0 <= a[1] <= z1:
                        _strip(mesh, 'overlay_line', a, b, 0.5, height, (0.6, 1.0, 0.6))
    if 'plots' in layers:
        for plot in town.plots:
            poly = plot.polygon
            if not (x0 <= plot.centre[0] <= x1 and z0 <= plot.centre[1] <= z1):
                continue
            for k in range(len(poly)):
                _strip(mesh, 'overlay_line', poly[k], poly[(k + 1) % len(poly)], 0.18, height, (1.0, 1.0, 1.0))
    if 'features' in layers:
        for f in town.plan.features:
            c, s = math.cos(f.angle), math.sin(f.angle)
            half = np.array(f.size) / 2
            corners = [np.array([f.position[0] + a * c - b * s, f.position[1] + a * s + b * c])
                       for a, b in ((-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1]))]
            for k in range(4):
                _strip(mesh, 'overlay_line', corners[k], corners[(k + 1) % 4], 0.5, height, (1.0, 0.4, 0.9))
    return mesh.mesh('overlay')


def _cell(mesh: MeshBuilder, material: str, x: float, z: float, size: float, height: Ground, colour: tuple[float, float, float], lift: float) -> None:
    pts = [(x - size / 2, z - size / 2), (x + size / 2, z - size / 2), (x + size / 2, z + size / 2), (x - size / 2, z + size / 2)]
    ys = [float(height(px, pz)) + lift for px, pz in pts]
    a, b, c, d = [np.array([px, y, pz]) for (px, pz), y in zip(pts, ys)]
    mesh.quad(material, a, d, c, b, cell=60.0, color=colour)
