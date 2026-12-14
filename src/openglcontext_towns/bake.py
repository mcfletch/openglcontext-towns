"""A town written as a 3D Tiles dataset: ``tileset.json`` and one small ``.glb`` per tile, streamed by ``oglc-view`` or any 3D Tiles viewer.

The ground is cut into square cells. Each cell is a chain of tiles over the same ground, from walls and roofs seen from a
distance to the buildings with every prop on them, and a tile is drawn in place of its parent once the camera is near enough to
want the finer one (``REPLACE`` refinement). Cells are grouped in a quadtree so a viewer culls whole districts at once. The
ground beyond the town, and the river, are one more tile drawn throughout.

Every tile names its pictures by relative path in ``tiles/textures/``, written once, so a tile holds geometry and not a copy of the kit.
The pictures lie below the tiles because the engine's loader reads a tile's pictures only from the tile's own folder and beneath it.
Parts that repeat are built once (:mod:`openglcontext_towns.components`) before they are written into any tile.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from OpenGLContext import atomicfiles

from openglcontext_towns.atlas import atlas_pictures
from openglcontext_towns.engine import MaterialCache, cloth_nodes, river_meshes, scene_nodes, with_still_cloth
from openglcontext_towns.flatten import flatten_far
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.moods import MOODS, environment
from openglcontext_towns.reflectionzones import town_water_zones
from openglcontext_towns.streaming import TownTiles

#: A position in metres.
Point = tuple[float, float, float]

#: The resident tile memory a viewer is asked for, MiB (``asset.extras.memory``): the full-detail tiles around a walker are 10 to 25 MB each.
RESIDENT_MEGABYTES = 1536

__all__ = ['bake_town', 'Baked', 'band_errors']

#: What a viewer's screen-space error is measured in: a tile is replaced by its children once ``error * VIEW_SCALE / distance`` exceeds
#: the threshold in pixels. The scale is the viewport height over twice the tangent of half the field of view, for a 1080-line window
#: and 50 degrees.
VIEW_SCALE = 1160.0
SSE = 16.0


def band_errors(near: float, mid: float) -> tuple[float, float, float]:
    """The geometric error of each band's tile, full (0), walking and distant, for the full detail to be drawn within ``near`` metres
    of the camera and the walking detail within ``mid``.
    """
    return (0.0, near * SSE / VIEW_SCALE, mid * SSE / VIEW_SCALE)

TILE_MARGIN = 2.0


@dataclass
class Baked:
    """What a bake wrote: the tileset, how many tiles and how much data."""

    tileset: Path
    tiles: int
    cells: int
    megabytes: float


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
                atomicfiles.copy_file(str(path), str(target))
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


def _write(mesh: Any, cloths: list[Any], textures: SharedTextures, path: Path, extra: list[Any] | None = None, *, simulate: bool = False,
           casts_shadow: bool = True, shadow_proxy: bool = True) -> None:
    from OpenGLContext.loaders.gltf.writer import write_glb
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.part')
    # the textures are named relative to the tile's directory, and the image nodes read them from the directory they are made in
    with _working_in(path.parent):
        if simulate:
            nodes = [*scene_nodes(mesh, textures, casts_shadow=casts_shadow, shadow_proxy=shadow_proxy), *cloth_nodes(cloths, textures, simulate=True), *(extra or [])]
        else:
            nodes = [*scene_nodes(with_still_cloth(mesh, cloths), textures, casts_shadow=casts_shadow, shadow_proxy=shadow_proxy), *(extra or [])]
        write_glb(nodes, path=str(partial))
    partial.replace(path)


#: What the joined meshes of the distant levels keep as pictures: the walking level its painted walls and roofs, the farthest level nothing.
FAR_KEEP: dict[int, tuple[str, ...]] = {1: ('facade_', 'wall_', 'front_', 'back_', 'left_', 'right_', 'atlas_', 'roof_', 'thatch_'), 2: ()}


def bake_town(tiles: TownTiles, library: MaterialLibrary, directory: Path, *, extent: float | None = None,
              progress: Callable[[str], None] | None = None, plan_json: str | None = None, simulate_cloth: bool = False,
              near: float = 25.0, mid: float = 60.0, camera: tuple[Point, Point] | None = None, mood: str = 'day',
              keep: dict[int, tuple[str, ...]] | None = None) -> Baked:
    """Write the town as a 3D Tiles dataset in ``directory`` and return what was written.

    ``extent`` is how far from the origin, metres, cells are made; it defaults to the town's wall radius with a margin. A viewer draws
    each cell's full detail within ``near`` metres of the camera and its walking detail within ``mid``, at the viewer's default
    screen-space error of 16 pixels; the rest is walls and roofs. The
    working directory is ``directory/tiles`` while it runs, which is what the pictures' relative paths are read against. Awnings are
    written as the draped sheets they are authored as; with ``simulate_cloth`` they carry the hook that makes the engine step each
    as a soft body, which costs the physics service a frame's time for every awning in view. ``camera`` is the eye and the point looked at, in
    metres, that a viewer opens the dataset at (``asset.extras.camera``); without it the viewer opens over the middle of the dataset.
    ``tileset.json`` opens at ``mood``'s hour, and ``tileset-day.json``, ``tileset-dusk.json`` and ``tileset-night.json`` are the same tiles at
    each hour (``asset.extras.environment``: the sky, the light and the haze). ``keep`` maps the walking level (1) and the farthest (2) to the
    material-name prefixes whose pictures are kept there; it defaults to ``FAR_KEEP``.
    """
    directory = directory.resolve()
    (directory / 'tiles').mkdir(parents=True, exist_ok=True)
    with _working_in(directory / 'tiles'):
        return _bake(tiles, library, directory, extent, progress, plan_json, simulate_cloth, band_errors(near, mid), camera, mood, keep or FAR_KEEP)


def _bake(tiles: TownTiles, library: MaterialLibrary, directory: Path, extent: float | None,
          progress: Callable[[str], None] | None, plan_json: str | None, simulate_cloth: bool,
          errors: tuple[float, float, float], camera: tuple[Point, Point] | None = None, mood: str = 'day',
          keep: dict[int, tuple[str, ...]] = FAR_KEEP) -> Baked:
    from OpenGLContext_editor.bake.bounds import BoundingBox
    from OpenGLContext_editor.bake.tileset import REFINE_ADD, REFINE_REPLACE, BakedTile, write_tileset

    from openglcontext_towns.tiles import _join
    say = progress or (lambda text: None)
    directory.mkdir(parents=True, exist_ok=True)
    textures = SharedTextures(library, directory / 'tiles' / 'textures')
    reach = extent if extent is not None else tiles.extent
    c = tiles.cell
    count = 0
    cells = [(ix, iz) for ix in range(math.floor(-reach / c), math.ceil(reach / c))
             for iz in range(math.floor(-reach / c), math.ceil(reach / c))]
    # level 0: each cell's full detail is a tile; the walking and distant detail are kept to join under the cells' groups
    nodes: dict[tuple[int, int], BakedTile] = {}
    kept: dict[tuple[int, int], dict[int, tuple[Any, list[Any]]]] = {}
    for n, (ix, iz) in enumerate(cells):
        cell = (ix * c, iz * c, (ix + 1) * c, (iz + 1) * c)
        full, cloths = tiles.build((ix, iz, 0))
        if not any(len(p.positions) for p in full.primitives):
            continue
        uri = 'tiles/%d_%d_full.glb' % (ix, iz)
        _write(full, cloths, textures, directory / uri, simulate=simulate_cloth)
        count += 1
        low, high = _box(full, cell)
        nodes[(ix, iz)] = BakedTile(BoundingBox(low, high), errors[0], [uri], [], refine=REFINE_REPLACE)
        kept[(ix, iz)] = {band: tiles.build((ix, iz, band)) for band in (1, 2)}
        say('cell %d/%d (%d, %d)' % (n + 1, len(cells), ix, iz))
    # each level up joins 2 by 2 of the level below; the first two levels draw a coarser detail of everything beneath them
    # cell numbers are counted from the least one, so halving them groups neighbours across the origin as well as on one side of it
    low_ix = min(key[0] for key in nodes)
    low_iz = min(key[1] for key in nodes)
    nodes = {(key[0] - low_ix, key[1] - low_iz): tile for key, tile in nodes.items()}
    kept = {(key[0] - low_ix, key[1] - low_iz): value for key, value in kept.items()}
    level = 0
    while len(nodes) > 1:
        level += 1
        parents: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for key in nodes:
            parents.setdefault((key[0] >> 1, key[1] >> 1), []).append(key)
        grown: dict[tuple[int, int], BakedTile] = {}
        for group, members in parents.items():
            children = [nodes[m] for m in members]
            box = BoundingBox.joined(child.bounds for child in children)
            assert box is not None
            band = level if level <= 2 else 0
            uris: list[str] = []
            if band:
                cells_under = [under for under in kept if under[0] >> level == group[0] and under[1] >> level == group[1]]
                joined = None
                sheets: list[Any] = []
                for under in cells_under:
                    mesh, cloths = kept[under][band]
                    joined = mesh if joined is None else _join(joined, mesh)
                    sheets.extend(cloths)
                if joined is not None and any(len(p.positions) for p in joined.primitives):
                    joined = atlas_pictures(flatten_far(joined, library, keep[band]), library)
                    uri = 'tiles/g%d_%d_%d.glb' % (level, group[0], group[1])
                    _write(joined, sheets, textures, directory / uri, simulate=simulate_cloth, casts_shadow=band == 1)
                    count += 1
                    uris = [uri]
                    low, high = _box(joined, (box.minimum[0], box.minimum[2], box.maximum[0], box.maximum[2]))
                    box = BoundingBox(np.minimum(box.minimum, low), np.maximum(box.maximum, high))
            size = float(max(box.maximum[0] - box.minimum[0], box.maximum[2] - box.minimum[2]))
            error = errors[level] if band else max(child.geometric_error for child in children) + size * 0.25
            grown[group] = BakedTile(box, max(error, max(child.geometric_error for child in children)), uris, children, refine=REFINE_REPLACE)
        nodes = grown
        say('level %d: %d groups' % (level, len(nodes)))
    apron_mesh, _ = tiles.build(tiles.APRON)
    water = river_meshes(tiles.geometry.terrain, tiles._water_bounds(tiles.APRON), reflect=tiles.geometry.town.plan.world.reflections)
    from OpenGLContext.loaders.gltf.writer import SceneNode
    stretches = [SceneNode(mesh=sheet, name='river-%d' % k) for k, sheet in enumerate(water)]
    zones = town_water_zones(tiles.geometry.town, tiles.geometry.terrain, reach, stretches)
    _write(apron_mesh, [], textures, directory / 'tiles' / 'apron.glb', [*stretches, *zones], casts_shadow=False)
    count += 1
    low, high = _box(apron_mesh, (-reach, -reach, reach, reach))
    apron = BakedTile(BoundingBox(low, high), 0.0, ['tiles/apron.glb'], [], refine=REFINE_REPLACE)
    districts = next(iter(nodes.values()))
    whole = BoundingBox.joined([districts.bounds, apron.bounds])
    assert whole is not None
    root = BakedTile(whole, districts.geometric_error + 100.0, [], [apron, districts], refine=REFINE_ADD)
    extras: dict[str, Any] = {'unit': 'metre', 'memory': RESIDENT_MEGABYTES}
    if camera is not None:
        extras['camera'] = {'eye': [float(v) for v in camera[0]], 'target': [float(v) for v in camera[1]]}
    path = write_tileset(root, str(directory))
    document = json.loads(Path(path).read_text())
    for hour in MOODS:
        document['asset']['extras'] = {**extras, 'environment': environment(hour)}
        text = json.dumps(document, indent=1)
        atomicfiles.write_text(str(Path(path).with_name('tileset-%s.json' % hour)), text)
        if hour == mood:
            atomicfiles.write_text(path, text)
    if plan_json is not None:
        atomicfiles.write_text(str(directory / 'plan.json'), plan_json)
    total = sum(f.stat().st_size for f in directory.rglob('*') if f.is_file()) / 1e6
    return Baked(Path(path), count, len(kept), total)


def describe(baked: Baked) -> str:
    """One line saying what was written and how to open it."""
    return json.dumps({'tileset': str(baked.tileset), 'tiles': baked.tiles, 'cells': baked.cells, 'megabytes': round(baked.megabytes, 1)})
