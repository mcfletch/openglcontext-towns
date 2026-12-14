"""The ribbed vault over the nave and the half dome over the apse, seen from below.

A bay's webs are the higher of two barrels (:class:`~openglcontext_towns.heroes.cathedral.arches.Vault`): a grid of quads follows that surface, and the ribs
are swept along the curves where the arches and the groins lie. The transverse ribs stand on the pier lines and are a model of their own, placed at each
of them, so that each bay draws only its diagonals, its wall ribs and its boss.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import mouldings
from openglcontext_towns.heroes.cathedral.arches import Arch
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.furnishings_base import face, revolve
from openglcontext_towns.heroes.tavern.exterior_trim import moulding

__all__ = ['build_vault_bay', 'build_transverse_rib', 'build_apse_dome', 'apse_dome_arch', 'web_grid', 'DOME_RING']

WEB, RIBS, GILT = 'vault_plaster', 'marble_carved', 'gilt'
#: The width of the flat ring of stone at the foot of the apse dome, between the dome's springing and the apse wall.
DOME_RING = 0.5


def web_grid(plan: CathedralPlan, count_x: int, count_z: int) -> np.ndarray:
    """The surface of one bay's webs as ``(count_x + 1, count_z + 1, 3)`` points: ``x`` from -nave_half to +nave_half, ``z`` from +bay/2 to -bay/2, ``y`` the vault's height."""
    vault = plan.vault
    xs = np.linspace(-plan.nave_half, plan.nave_half, count_x + 1)
    zs = np.linspace(plan.bay / 2.0, -plan.bay / 2.0, count_z + 1)
    grid = np.zeros((count_x + 1, count_z + 1, 3))
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            grid[i, j] = (x, vault.height(float(x), float(z)), z)
    return grid


def build_vault_bay(f: Frame, plan: CathedralPlan) -> None:
    """The webs, the diagonal ribs, the wall ribs and the boss of one bay, at the detail ``f.detail``."""
    count_x, count_z = (24, 12) if f.detail == 0 else (10, 6)
    grid = web_grid(plan, count_x, count_z)
    for i in range(count_x):
        for j in range(count_z):
            p0, p1, p2, p3 = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            f.quad(WEB, tuple(p0), tuple(p3), tuple(p2), tuple(p1), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=8.0)
    if f.detail >= 2:
        return
    vault = plan.vault
    rib = [(0.0, -0.13), (0.1, -0.13), (0.14, -0.06), (0.14, 0.06), (0.1, 0.13), (0.0, 0.13)]
    # the diagonals, in each of the four quadrants from the corner to the boss
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            points = [np.array([sx * x, y, sz * z]) for x, y, z in vault.groin(10 if f.detail == 0 else 5)]
            down = [np.array([0.0, -1.0, 0.0])] * len(points)
            aways = []
            for k in range(len(points)):
                tangent = points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)]
                tangent = tangent / np.linalg.norm(tangent)
                side = np.cross(tangent, np.array([0.0, -1.0, 0.0]))
                aways.append(side / max(float(np.linalg.norm(side)), 1e-9))
            moulding(f, RIBS, points, down, aways, rib, caps=False)
    if plan.look.lattice_ribs:
        _lattice(f, plan)
    # the wall ribs on the clerestory walls, in the planes of the arcade wall's nave face
    wall_arch: Arch = vault.wall
    for sx in (-1.0, 1.0):
        points = [np.array([sx * (plan.nave_half - 0.0), y, -s]) for s, y in ((s, y) for s, y in wall_arch.points(12 if f.detail == 0 else 6))]
        inward = np.array([-sx, 0.0, 0.0])
        moulding(f, RIBS, points, [inward] * len(points), [_curve_normal(points, k, inward) for k in range(len(points))], rib, caps=False)
    # the boss at the crown
    revolve(f, RIBS, (0.0, plan.crown - 0.2, 0.0), [(0.0, -0.32), (0.22, -0.24), (0.34, -0.08), (0.36, 0.2), (0.0, 0.2)], 12 if f.detail == 0 else 6)
    if f.detail == 0:
        revolve(f, GILT, (0.0, plan.crown - 0.52, 0.0), [(0.0, 0.0), (0.12, 0.06), (0.09, 0.18), (0.0, 0.2)], 8)


def _lattice(f: Frame, plan: CathedralPlan) -> None:
    """The palm of ribs of the elvish vault: from each corner of the bay a fan of slender ribs lying on the web, running to points of the ridge and the crown line, so that they cross and meet in a lattice."""
    vault = plan.vault
    half_z = plan.bay / 2.0
    fine = [(0.0, -0.06), (0.05, -0.06), (0.07, -0.02), (0.07, 0.02), (0.05, 0.06), (0.0, 0.06)]
    steps = 10 if f.detail == 0 else 5
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            start = np.array([sx * plan.nave_half, sz * half_z])
            targets = [(0.0, sz * half_z * t) for t in (0.0, 0.35, 0.7)] + [(sx * plan.nave_half * t, 0.0) for t in (0.3, 0.65)]
            for tx, tz in targets:
                points = []
                for k in range(steps + 1):
                    u = k / steps
                    x, z = start[0] + (tx - start[0]) * u, start[1] + (tz - start[1]) * u
                    points.append(np.array([x, vault.height(float(x), float(z)) - 0.01, z]))
                tangent = points[-1] - points[0]
                side = np.cross(tangent / np.linalg.norm(tangent), np.array([0.0, -1.0, 0.0]))
                moulding(f, RIBS, points, [np.array([0.0, -1.0, 0.0])] * len(points), [side / max(float(np.linalg.norm(side)), 1e-9)] * len(points), fine, caps=False)


def _curve_normal(points: list[np.ndarray], k: int, inward: np.ndarray) -> np.ndarray:
    tangent = points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)]
    tangent = tangent / np.linalg.norm(tangent)
    side = np.cross(inward, tangent)
    return side / max(float(np.linalg.norm(side)), 1e-9)


def build_transverse_rib(f: Frame, plan: CathedralPlan) -> None:
    """The arch across the nave at a pier line: the rib, swept along the transverse arch from one springing to the other, ``z = 0`` the pier line."""
    arch = plan.vault.transverse
    points = [np.array([s, t, 0.0]) for s, t in arch.points(16 if f.detail == 0 else 8)]
    rib = [(-0.15, -0.16), (0.15, -0.16), (0.2, -0.08), (0.2, 0.08), (0.15, 0.16), (-0.15, 0.16)] if f.detail == 0 else [(-0.15, -0.16), (0.15, -0.16), (0.15, 0.16), (-0.15, 0.16)]
    along = []
    for k in range(len(points)):
        tangent = points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)]
        tangent = tangent / np.linalg.norm(tangent)
        along.append(np.cross(np.array([0.0, 0.0, 1.0]), tangent))
    moulding(f, RIBS, points, [np.array([0.0, 0.0, 1.0])] * len(points), along, rib)


def apse_dome_arch(plan: CathedralPlan) -> Arch:
    """The profile of the apse's half dome: its height at each distance from the centre of the apse."""
    return Arch(0.0, 2.0 * plan.nave_half, plan.apse_drum, plan.crown - plan.apse_drum)


def build_apse_dome(f: Frame, plan: CathedralPlan) -> None:
    """The half dome over the apse: webs between nine ribs that meet at a boss, over a ring of carved stone at the foot of the apse wall."""
    cz = plan.apse_centre[1]
    dome = apse_dome_arch(plan)
    r_dome = plan.nave_half
    rings = 12 if f.detail == 0 else 6
    sectors = 36 if f.detail == 0 else 18
    radii = np.linspace(0.0, r_dome, rings + 1)

    def at(r: float, a: float) -> np.ndarray:
        return np.array([r * math.cos(a), dome.height(r), cz - r * math.sin(a)])

    angles = np.linspace(0.0, math.pi, sectors + 1)
    down = np.array([0.0, -1.0, 0.0])
    for i in range(rings):
        for j in range(sectors):
            a0, a1 = float(angles[j]), float(angles[j + 1])
            p0, p1, p2, p3 = at(float(radii[i]), a0), at(float(radii[i]), a1), at(float(radii[i + 1]), a1), at(float(radii[i + 1]), a0)
            corners = [p0, p3, p2] if i == 0 else [p0, p1, p2, p3]
            face(f, WEB, corners, down, u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
    # the flat ring of carved stone between the dome and the wall
    for j in range(sectors):
        a0, a1 = float(angles[j]), float(angles[j + 1])
        inner0, inner1 = np.array([r_dome * math.cos(a0), plan.apse_drum, cz - r_dome * math.sin(a0)]), np.array([r_dome * math.cos(a1), plan.apse_drum, cz - r_dome * math.sin(a1)])
        outer0, outer1 = np.array([plan.apse_radius * math.cos(a0), plan.apse_drum, cz - plan.apse_radius * math.sin(a0)]), np.array([plan.apse_radius * math.cos(a1), plan.apse_drum, cz - plan.apse_radius * math.sin(a1)])
        f.quad(RIBS, tuple(outer0), tuple(outer1), tuple(inner1), tuple(inner0))
    if f.detail >= 2:
        return
    rib = [(0.0, -0.1), (0.07, -0.1), (0.1, -0.04), (0.1, 0.04), (0.07, 0.1), (0.0, 0.1)]
    for k in range(plan.apse_windows + 1):
        a = k * math.pi / plan.apse_windows
        points = [at(float(r), a) for r in np.linspace(r_dome, 0.15, 10 if f.detail == 0 else 5)]
        tangent = points[-1] - points[0]
        side = np.cross(tangent / np.linalg.norm(tangent), np.array([0.0, -1.0, 0.0]))
        moulding(f, RIBS, points, [np.array([0.0, -1.0, 0.0])] * len(points), [side / np.linalg.norm(side)] * len(points), rib, caps=False)
    for r in (r_dome * 0.45,):
        points = [at(r, float(a)) for a in angles]
        along = [np.array([-math.sin(float(a)), 0.0, -math.cos(float(a))]) for a in angles]
        moulding(f, RIBS, points, [np.array([0.0, -1.0, 0.0])] * len(points), along, rib, caps=False)
    revolve(f, RIBS, (0.0, plan.crown - 0.2, cz), [(0.0, -0.4), (0.26, -0.3), (0.36, -0.1), (0.38, 0.2), (0.0, 0.2)], 12 if f.detail == 0 else 6)
    # the cornice of the drum
    angles_all = [float(a) for a in np.linspace(0.0, math.pi, plan.apse_facets + 1)]
    pts = [np.array([plan.apse_radius * math.cos(a), plan.apse_drum, cz - plan.apse_radius * math.sin(a)]) for a in angles_all]
    normals = [-np.array([math.cos(a), 0.0, -math.sin(a)]) for a in angles_all]
    moulding(f, RIBS, pts, normals, [np.array([0.0, 1.0, 0.0])] * len(pts), mouldings.CORNICE)
