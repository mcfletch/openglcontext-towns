"""Spike: how close to the full build is a stand-in shell cut to the full build's own silhouettes?

    python spikes/hull_spike.py [--style fantasy] [--seed 4] [--count 12]

For each distinct building the full build (detail 0), the medium build (detail 1, ``build_massing``) and a visual hull of the full build
are compared by the silhouette each leaves from cameras at 40 to 320 m. The hull is the intersection of the full build's front, side and
top silhouettes extruded through a voxel grid, its surface simplified with ``opengl_decimate``. The measure is the area where one
silhouette has a pixel and the other does not, as a fraction of the full build's silhouette: no GL, a fixed camera, nothing realigned.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from opengl_decimate import SimplifyOptions, simplify
from PIL import Image, ImageDraw

from openglcontext_towns.bin.town import sample_plan
from openglcontext_towns.kit import kit_library
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.textures import texture_directory
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

VOXEL = 0.2
DISTANCES = (40.0, 80.0, 160.0, 320.0)
YAWS = (0.0, 40.0, 75.0, 130.0, 220.0)
FOV = 40.0
SIZE = 512


def triangles(component) -> np.ndarray:
    """Every triangle of a component as an (n, 3, 3) array."""
    out = []
    for arrays in component.arrays.values():
        positions, indices = arrays['positions'], arrays['indices'].reshape(-1, 3)
        out.append(positions[indices])
    return np.concatenate(out)


def fill(points: np.ndarray, tris: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = Image.new('1', (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(image)
    for tri in points[tris]:
        draw.polygon([tuple(p) for p in tri], fill=1)
    return np.asarray(image, dtype=bool)


def orthographic(tris: np.ndarray, axes: tuple[int, int], low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The silhouette of ``tris`` on the plane of ``axes``, indexed [second axis, first axis], VOXEL metres a pixel."""
    pts = (tris.reshape(-1, 3)[:, list(axes)] - low[list(axes)]) / VOXEL
    return fill(pts, np.arange(len(pts)).reshape(-1, 3), shape)


def hull(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The visual hull of ``tris`` as a voxel array indexed [x, y, z] and the corner of the grid."""
    low = tris.reshape(-1, 3).min(axis=0) - VOXEL
    high = tris.reshape(-1, 3).max(axis=0) + VOXEL
    n = np.ceil((high - low) / VOXEL).astype(int) + 1
    front = orthographic(tris, (0, 1), low, (n[1], n[0]))          # [y, x]
    side = orthographic(tris, (2, 1), low, (n[1], n[2]))           # [y, z]
    top = orthographic(tris, (0, 2), low, (n[2], n[0]))            # [z, x]
    solid = front.T[:, :, None] & side[None, :, :] & top.T[:, None, :]
    return solid, low


def heights(tris: np.ndarray, low: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The highest point of ``tris`` over each cell of a top view, [x, z], metres above ``low``: each triangle rasterised with its plane's height."""
    out = np.zeros(shape)
    for tri in tris:
        p = (tri - low) / VOXEL
        x0, x1 = int(np.floor(p[:, 0].min())), int(np.ceil(p[:, 0].max()))
        z0, z1 = int(np.floor(p[:, 2].min())), int(np.ceil(p[:, 2].max()))
        x0, z0 = max(x0, 0), max(z0, 0)
        x1, z1 = min(x1, shape[0] - 1), min(z1, shape[1] - 1)
        if x1 < x0 or z1 < z0:
            continue
        gx, gz = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(z0, z1 + 1) + 0.5, indexing='ij')
        d = (p[1, 2] - p[2, 2]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 2] - p[2, 2])
        if abs(d) < 1e-9:
            # an edge-on triangle (a wall): the cells along its top edge take its highest point
            continue
        a = ((p[1, 2] - p[2, 2]) * (gx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (gz - p[2, 2])) / d
        b = ((p[2, 2] - p[0, 2]) * (gx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (gz - p[2, 2])) / d
        c = 1.0 - a - b
        inside = (a >= -0.02) & (b >= -0.02) & (c >= -0.02)
        if inside.any():
            y = a * p[0, 1] + b * p[1, 1] + c * p[2, 1]
            window = out[x0:x1 + 1, z0:z1 + 1]
            np.maximum(window, np.where(inside, y, 0.0), out=window)
    return out


def column_hull(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The columns of a building's top view: a voxel array [x, y, z] filled from the ground to the highest point over each cell."""
    low = tris.reshape(-1, 3).min(axis=0) - VOXEL
    high = tris.reshape(-1, 3).max(axis=0) + VOXEL
    n = np.ceil((high - low) / VOXEL).astype(int) + 1
    top = heights(tris, low, (n[0], n[2]))
    # the wall a column stands against: a height taken from the cells beside it where the triangles over it were edge-on
    ys = np.arange(n[1])[None, :, None] + 0.5
    solid = ys <= top[:, None, :] + 0.5
    solid[:, :int(np.ceil((0.0 - low[1]) / VOXEL)), :] = False
    return solid & (top[:, None, :] > 0.0), low


def surface(solid: np.ndarray, low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The boundary faces of a voxel array as vertices and triangle indices."""
    padded = np.pad(solid, 1)
    quads = []
    for axis in range(3):
        for sign in (-1, 1):
            shifted = np.roll(padded, -sign, axis=axis)
            faces = np.argwhere(padded & ~shifted) - 1
            for cell in faces:
                corner = cell.astype(float)
                if sign > 0:
                    corner[axis] += 1.0
                a, b = [i for i in range(3) if i != axis]
                p = [corner.copy() for _ in range(4)]
                p[1][a] += 1.0
                p[2][a] += 1.0
                p[2][b] += 1.0
                p[3][b] += 1.0
                quads.append((p, sign, axis))
    vertices: dict[tuple[float, ...], int] = {}
    indices = []
    for p, sign, axis in quads:
        ids = [vertices.setdefault(tuple(v), len(vertices)) for v in p]
        order = (0, 1, 2, 0, 2, 3) if (sign > 0) == (axis != 1) else (0, 2, 1, 0, 3, 2)
        indices.extend(ids[i] for i in order)
    positions = np.array(sorted(vertices, key=vertices.get), dtype='f4') * VOXEL + low.astype('f4')
    return positions, np.array(indices, dtype='u4')


def project(tris: np.ndarray, eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = tris.reshape(-1, 3) - eye
    z = rel @ forward
    focal = (SIZE / 2) / math.tan(math.radians(FOV / 2))
    x = SIZE / 2 + focal * (rel @ right) / np.maximum(z, 0.1)
    y = SIZE / 2 - focal * (rel @ up) / np.maximum(z, 0.1)
    return np.stack([x, y], axis=1)


def mask(tris: np.ndarray, eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    pts = project(tris, eye, target)
    return fill(pts, np.arange(len(pts)).reshape(-1, 3), (SIZE, SIZE))


def mismatch(full: np.ndarray, other: np.ndarray) -> float:
    area = max(int(full.sum()), 1)
    return float((full ^ other).sum()) / area


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--style', default='fantasy')
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--columns', action='store_true', help='the hull is the columns of the top view, not the intersection of three silhouettes')
    parser.add_argument('--target', type=int, default=200, help='the hull keeps this many triangles')
    args = parser.parse_args()
    town = Town(sample_plan(args.seed, 230.0, 1300, args.style, 0, 1.0), RollingTerrain(args.seed + 100, relief=6.0))
    library = kit_library(texture_directory())
    geometry = TownGeometry(town, library, component_directory=None)
    seen: set[str] = set()
    specs = []
    for spec in town.buildings:
        key = '%s/%s' % (spec.kind, spec.house.trade)
        if key not in seen:
            seen.add(key)
            specs.append(spec)
    specs = specs[:args.count]
    totals: dict[float, list[list[float]]] = {d: [[], [], []] for d in DISTANCES}
    print('%-22s %7s %7s %7s | %s' % ('building', 'full', 'medium', 'hull', 'mismatch at ' + ', '.join('%dm' % d for d in DISTANCES) + ' (medium / hull)'))
    for spec in specs:
        full = triangles(geometry.house_component(spec, 0, 0.12))
        medium = triangles(geometry.house_component(spec, 1, 0.12))
        solid, low = column_hull(full) if args.columns else hull(full)
        positions, indices = surface(solid, low)
        result = simplify({'POSITION': positions}, indices, SimplifyOptions(target_count=args.target, min_triangle_quality=0.0))
        shell = result.attributes['POSITION'][result.indices.reshape(-1, 3)]
        centre = (full.reshape(-1, 3).min(axis=0) + full.reshape(-1, 3).max(axis=0)) / 2
        cells = []
        for distance in DISTANCES:
            m, h = [], []
            for yaw in YAWS:
                a = math.radians(yaw)
                eye = centre + np.array([math.sin(a) * distance, 3.0 - centre[1], math.cos(a) * distance])
                reference = mask(full, eye, centre)
                m.append(mismatch(reference, mask(medium, eye, centre)))
                h.append(mismatch(reference, mask(shell, eye, centre)))
            totals[distance][0].append(float(np.mean(m)))
            totals[distance][1].append(float(np.mean(h)))
            cells.append('%.2f / %.2f' % (np.mean(m), np.mean(h)))
        print('%-22s %7d %7d %7d | %s' % ('%s %s' % (spec.kind, spec.house.trade), len(full), len(medium), len(shell), '   '.join(cells)))
    print('mean mismatch (area of the difference / area of the full silhouette), medium / hull:')
    for distance in DISTANCES:
        print('  %4.0f m  %.3f / %.3f' % (distance, np.mean(totals[distance][0]), np.mean(totals[distance][1])))


if __name__ == '__main__':
    main()
