"""What a built hero town costs to draw: primitives (draw calls), triangles and instances of each tile, and of the tiles a view loads."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

__all__ = ['TileStats', 'glb_stats', 'tile_stats', 'view_stats']


@dataclass(frozen=True)
class TileStats:
    """One tile's cost: draw calls (primitives of every node that draws), triangles, and instances (the extra placements of a mesh drawn more than once)."""

    draw_calls: int
    triangles: int
    instances: int

    def __add__(self, other: TileStats) -> TileStats:
        return TileStats(self.draw_calls + other.draw_calls, self.triangles + other.triangles, self.instances + other.instances)


def _document(path: Path) -> dict:
    with open(path, 'rb') as handle:
        magic, _version, _length = struct.unpack('<4sII', handle.read(12))
        if magic != b'glTF':
            raise ValueError('%s is not a GLB' % path)
        length, kind = struct.unpack('<II', handle.read(8))
        if kind != 0x4E4F534A:
            raise ValueError('%s has no JSON chunk first' % path)
        return json.loads(handle.read(length))


def glb_stats(path: Path) -> TileStats:
    """The cost of drawing the whole of the GLB at ``path``."""
    doc = _document(path)
    accessors = doc.get('accessors', [])
    meshes = doc.get('meshes', [])
    uses: dict[int, int] = {}
    extra = 0
    for node in doc.get('nodes', []):
        if 'mesh' in node:
            uses[node['mesh']] = uses.get(node['mesh'], 0) + 1
        ext = node.get('extensions', {}).get('EXT_mesh_gpu_instancing')
        if ext and 'mesh' in node:
            counts = [accessors[i]['count'] for i in ext.get('attributes', {}).values()]
            if counts:
                uses[node['mesh']] = uses.get(node['mesh'], 0) + max(counts) - 1
                extra += max(counts) - 1
    calls = triangles = 0
    for index, mesh in enumerate(meshes):
        n = uses.get(index, 0)
        if not n:
            continue
        for prim in mesh.get('primitives', []):
            count = accessors[prim['indices']]['count'] if 'indices' in prim else accessors[prim['attributes']['POSITION']]['count']
            calls += 1
            triangles += count // 3 * n
    instances = extra + sum(n - 1 for n in uses.values() if n > 1)
    return TileStats(calls, triangles, instances)


def tile_stats(directory: Path) -> dict[str, TileStats]:
    """Each tile of the set in ``directory`` by file name."""
    return {path.name: glb_stats(path) for path in sorted((Path(directory) / 'tiles').glob('*.glb'))}


def view_stats(directory: Path, eye: tuple[float, float], *, cell: float, near: float, mid: float) -> dict[str, TileStats]:
    """The cost of the view from ``eye`` (x, z): the cells within ``near`` metres drawn in full, those within ``mid`` at walking detail, the rest far.

    A full cell is counted from its own tile. The walking and far levels are written as groups of cells, so a cell of those bands is counted
    as the mean of its level's groups per cell of the set. ``apron and tavern`` are drawn whole.
    """
    stats = tile_stats(directory)
    full = {n: v for n, v in stats.items() if n.endswith('_full.glb')}
    levels = {1: TileStats(0, 0, 0), 2: TileStats(0, 0, 0)}
    for name, value in stats.items():
        if name.startswith('g1_'):
            levels[1] += value
        elif name.startswith('g2_'):
            levels[2] += value
    cells = max(1, len(full))
    out = {'full': TileStats(0, 0, 0), 'walking': TileStats(0, 0, 0), 'far': TileStats(0, 0, 0), 'apron and tavern': TileStats(0, 0, 0)}
    for name in ('apron.glb', 'tavern.glb'):
        if name in stats:
            out['apron and tavern'] += stats[name]
    for name, value in full.items():
        ix, iz = (int(v) for v in name[:-9].split('_'))
        distance = math.hypot((ix + 0.5) * cell - eye[0], (iz + 0.5) * cell - eye[1])
        if distance < near:
            out['full'] += value
        else:
            band, level = ('walking', levels[1]) if distance < mid else ('far', levels[2])
            out[band] += TileStats(round(level.draw_calls / cells), round(level.triangles / cells), round(level.instances / cells))
    return out
