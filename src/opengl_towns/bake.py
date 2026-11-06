"""A town written as a 3D Tiles dataset: ``tileset.json`` and one small ``.glb`` per tile, streamed by ``oglc-view`` or any 3D Tiles viewer.

The ground is cut into square cells. Each cell is a chain of tiles over the same ground, from walls and roofs seen from a
distance to the buildings with every prop on them, and a tile is drawn in place of its parent once the camera is near enough to
want the finer one (``REPLACE`` refinement). Cells are grouped in a quadtree so a viewer culls whole districts at once. The
ground beyond the town, and the river, are one more tile drawn throughout.

Every tile names its pictures by relative path in ``tiles/textures/``, written once, so a tile holds geometry and not a copy of the kit.
The pictures lie below the tiles because the engine's loader reads a tile's pictures only from the tile's own folder and beneath it.
Parts that repeat are built once (:mod:`opengl_towns.components`) before they are written into any tile.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opengl_towns.engine import MaterialCache, cloth_nodes, river_mesh, scene_nodes
from opengl_towns.materials import MaterialLibrary
from opengl_towns.streaming import TownTiles

__all__ = ['bake_town', 'Baked', 'cell_errors']

#: The geometric error, metres, of drawing each band of a cell instead of the next finer: walls and roofs, then the walking detail.
BAND_ERRORS = (0.0, 8.0, 28.0)
BAND_NAMES = ('full', 'walking', 'distant')
TILE_MARGIN = 2.0


@dataclass
class Baked:
    """What a bake wrote: the tileset, how many tiles and how much data."""

    tileset: Path
    tiles: int
    cells: int
    megabytes: float


def cell_errors() -> tuple[float, ...]:
    """The geometric error of a cell's tiles, distant first."""
    return tuple(reversed(BAND_ERRORS))


class SharedTextures(MaterialCache):
    """A material cache whose pictures are files beside the tileset, named by relative path, not bytes inside each tile."""

    def __init__(self, library: MaterialLibrary, directory: Path) -> None:
        super().__init__(library)
        self.directory = directory
        self._urls: dict[Path, Any] = {}

    def image(self, path: Path) -> Any:
        if path not in self._urls:
            from OpenGLContext.scenegraph.basenodes import ImageTexture
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self.directory / path.name
            if not target.exists():
                partial = target.with_suffix(target.suffix + '.part')
                shutil.copyfile(path, partial)
                partial.replace(target)
            with _working_in(self.directory.parent):
                self._urls[path] = ImageTexture(url=['textures/' + path.name])
        return self._urls[path]


def _box(mesh: Any, cell: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """The tile's bounds: its cell's square, taken up and down to the geometry's height and depth."""
    positions = [p.positions for p in mesh.primitives if len(p.positions)]
    low = np.array([cell[0] - TILE_MARGIN, 1e9, cell[1] - TILE_MARGIN])
    high = np.array([cell[2] + TILE_MARGIN, -1e9, cell[3] + TILE_MARGIN])
    for a in positions:
        low = np.minimum(low, a.min(axis=0))
        high = np.maximum(high, a.max(axis=0))
    return low, high


@contextlib.contextmanager
def _working_in(directory: Path) -> Iterator[None]:
    """Run with ``directory`` as the working directory, which is what a relative picture path is read against while a tile is written."""
    before = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(before)


def _write(mesh: Any, cloths: list[Any], textures: SharedTextures, path: Path, extra: list[Any] | None = None) -> None:
    from OpenGLContext.loaders.gltf.writer import write_glb
    nodes = [*scene_nodes(mesh, textures), *cloth_nodes(cloths, textures), *(extra or [])]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.part')
    with _working_in(path.parent):
        write_glb(nodes, path=str(partial))
    partial.replace(path)


def bake_town(tiles: TownTiles, library: MaterialLibrary, directory: Path, *, extent: float | None = None,
              progress: Callable[[str], None] | None = None, plan_json: str | None = None) -> Baked:
    """Write the town as a 3D Tiles dataset in ``directory`` and return what was written.

    ``extent`` is how far from the origin, metres, cells are made; it defaults to the town's wall radius with a margin. The
    working directory is ``directory/tiles`` while it runs, which is what the pictures' relative paths are read against.
    """
    directory = directory.resolve()
    (directory / 'tiles').mkdir(parents=True, exist_ok=True)
    with _working_in(directory / 'tiles'):
        return _bake(tiles, library, directory, extent, progress, plan_json)


def _bake(tiles: TownTiles, library: MaterialLibrary, directory: Path, extent: float | None,
          progress: Callable[[str], None] | None, plan_json: str | None) -> Baked:
    from OpenGLContext_editor.bake.bounds import BoundingBox
    from OpenGLContext_editor.bake.tileset import REFINE_ADD, REFINE_REPLACE, BakedTile, write_tileset
    say = progress or (lambda text: None)
    directory.mkdir(parents=True, exist_ok=True)
    textures = SharedTextures(library, directory / 'tiles' / 'textures')
    reach = extent if extent is not None else tiles.extent
    c = tiles.cell
    chains: list[tuple[tuple[int, int], BakedTile]] = []
    count = 0
    cells = [(ix, iz) for ix in range(math.floor(-reach / c), math.ceil(reach / c))
             for iz in range(math.floor(-reach / c), math.ceil(reach / c))]
    for n, (ix, iz) in enumerate(cells):
        cell = (ix * c, iz * c, (ix + 1) * c, (iz + 1) * c)
        built = []
        for band in (2, 1, 0):
            mesh, cloths = tiles.build((ix, iz, band))
            if not any(len(p.positions) for p in mesh.primitives):
                continue
            uri = 'tiles/%d_%d_%s.glb' % (ix, iz, BAND_NAMES[band])
            _write(mesh, cloths, textures, directory / uri)
            built.append((band, uri, _box(mesh, cell)))
            count += 1
        if not built:
            continue
        low = np.min([b[2][0] for b in built], axis=0)
        high = np.max([b[2][1] for b in built], axis=0)
        box = BoundingBox(low, high)
        tile: BakedTile | None = None
        for band, uri, _bounds in reversed(built):
            tile = BakedTile(box, BAND_ERRORS[band], [uri], [tile] if tile is not None else [], refine=REFINE_REPLACE)
        assert tile is not None
        chains.append(((ix, iz), tile))
        say('cell %d/%d (%d, %d)' % (n + 1, len(cells), ix, iz))
    apron_mesh, _ = tiles.build(tiles.APRON)
    water = river_mesh(tiles.geometry.terrain, tiles._water_bounds(tiles.APRON))
    from OpenGLContext.loaders.gltf.writer import SceneNode
    _write(apron_mesh, [], textures, directory / 'tiles' / 'apron.glb', [SceneNode(mesh=water, name='river')] if water is not None else [])
    count += 1
    low, high = _box(apron_mesh, (-reach, -reach, reach, reach))
    apron = BakedTile(BoundingBox(low, high), 0.0, ['tiles/apron.glb'], [], refine=REFINE_REPLACE)

    def tree(items: list[tuple[tuple[int, int], BakedTile]]) -> BakedTile:
        if len(items) == 1:
            return items[0][1]
        axis = 0 if (max(i[0][0] for i in items) - min(i[0][0] for i in items)) >= (max(i[0][1] for i in items) - min(i[0][1] for i in items)) else 1
        items = sorted(items, key=lambda i: i[0][axis])
        half = len(items) // 2
        children = [tree(items[:half]), tree(items[half:])]
        box = BoundingBox.joined(child.bounds for child in children)
        assert box is not None
        size = float(max(box.maximum[0] - box.minimum[0], box.maximum[2] - box.minimum[2]))
        error = max(child.geometric_error for child in children) + size * 0.25
        return BakedTile(box, error, [], children, refine=REFINE_REPLACE)

    districts = tree(chains)
    whole = BoundingBox.joined([districts.bounds, apron.bounds])
    assert whole is not None
    root = BakedTile(whole, districts.geometric_error + 100.0, [], [apron, districts], refine=REFINE_ADD)
    path = write_tileset(root, str(directory), extras={'generator': 'opengl_towns', 'cell': c,
                                                      'cellErrors': list(cell_errors()), 'unit': 'metre'})
    document = json.loads(Path(path).read_text())
    document['asset']['extras'] = {'unit': 'metre'}
    partial = Path(path).with_suffix('.part')
    partial.write_text(json.dumps(document, indent=1))
    partial.replace(path)
    if plan_json is not None:
        (directory / 'plan.json').write_text(plan_json)
    total = sum(f.stat().st_size for f in directory.rglob('*') if f.is_file()) / 1e6
    return Baked(Path(path), count, len(chains), total)


def describe(baked: Baked) -> str:
    """One line saying what was written and how to open it."""
    return json.dumps({'tileset': str(baked.tileset), 'tiles': baked.tiles, 'cells': baked.cells, 'megabytes': round(baked.megabytes, 1)})
