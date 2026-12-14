"""A review gallery of a town's buildings: each as its full, medium and far build side by side, with a camera for every building.

A baked town takes a long time to make and shows each building in one level of detail at a time. The gallery builds a few hundred
chosen buildings once, in the three levels a tileset draws (full, the medium level of the walking tiles and the far level of the
distant ones), and stands the three of each in a row on flat ground, so differences between the levels (a tower the far build lacks, a
different pattern of timbers, a different tone) can be seen from one camera. ``PageUp`` and ``PageDown`` in ``oglc-view`` step through
the cameras of a tile. The gallery is a 3D Tiles dataset of blocks of fifty buildings, so the viewer streams it as the camera moves;
``gallery.json`` lists each building with its camera and the ``oglc-view`` command that stands in front of it.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OpenGLContext import atomicfiles
from OpenGLContext.loaders.gltf.writer import camera_node

from openglcontext_towns.atlas import atlas_pictures
from openglcontext_towns.bake import FAR_KEEP, SharedTextures, _working_in, _write
from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.engine import scene_nodes
from openglcontext_towns.files import write_text
from openglcontext_towns.flatten import flatten_far
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.moods import environment
from openglcontext_towns.tiles import CELLS, TownGeometry

__all__ = ['SLOT', 'CELL_DEPTH', 'Gallery', 'build_gallery', 'cell_origin', 'select_buildings', 'signature']

#: The width of the space each build of a building stands in, metres; a cell is three of them in a row.
SLOT = 20.0
#: The distance from one row of cells to the next, metres.
CELL_DEPTH = 60.0
#: The space between cells along a row, metres.
CELL_GAP = 8.0
#: How far the camera stands back from a cell, how high, and its field of view.
CAMERA_DISTANCE = 30.0
CAMERA_HEIGHT = 3.0
CAMERA_FOV = 62.0
#: The levels shown, left to right: full, the medium level of the walking tiles and the far level.
LEVELS = (0, 1, 2)


def signature(spec: BuildingSpec) -> tuple[Any, ...]:
    """What a building looks like, as a tuple: buildings with the same signature are alike to the eye."""
    h = spec.house
    return (spec.kind, h.trade, h.arcade, h.civic, bool(h.turret), h.front_gable > 0.0, h.cross_wing > 0.0, h.annex_depth > 0.0, h.bay is not None,
            h.recess > 0.0, h.wing > 0.0, h.porch, h.hip, h.roof_kind, len(h.storeys), h.ridge_axis, h.facade, h.stone_storeys > 0, h.roof.startswith('thatch'))


def select_buildings(buildings: Sequence[BuildingSpec], count: int) -> list[BuildingSpec]:
    """``count`` of ``buildings``, taken one from each signature in turn so that the rarest kinds are in before any kind repeats.

    The order inside a signature is by a hash of the building's id, so the same town gives the same selection.
    """
    groups: dict[tuple[Any, ...], list[BuildingSpec]] = defaultdict(list)
    for spec in buildings:
        groups[signature(spec)].append(spec)
    for members in groups.values():
        members.sort(key=lambda b: hashlib.sha1(b.id.encode(), usedforsecurity=False).hexdigest())
    ordered = sorted(groups.items(), key=lambda item: (len(item[1]), repr(item[0])))
    chosen: list[BuildingSpec] = []
    rank = 0
    while len(chosen) < min(count, len(buildings)):
        for _key, members in ordered:
            if rank < len(members) and len(chosen) < count:
                chosen.append(members[rank])
        rank += 1
    return chosen


def cell_origin(index: int, columns: int) -> tuple[float, float]:
    """The (x, z) of the left end of cell ``index``'s row of three builds, cells filling rows of ``columns`` away from the origin."""
    row, column = divmod(index, columns)
    return column * (3 * SLOT + CELL_GAP), -row * CELL_DEPTH


@dataclass
class Gallery:
    path: Path
    entries: list[dict[str, Any]] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)


def build_gallery(geometry: TownGeometry, library: Any, directory: Path, *, count: int = 500, columns: int = 10, per_file: int = 50,
                  progress: Callable[[str], None] | None = None) -> Gallery:
    """Write ``directory/tileset.json``, a 3D Tiles dataset with a tile of ``per_file`` buildings in each block, and ``gallery.json``.

    The blocks stand side by side in one world, so a viewer streams them as the camera moves and no tile is larger than a city's. Each
    building is three builds in a row (full, medium, far); ``gallery.json`` lists every building with the camera that looks at them
    and the ``oglc-view`` command that stands there. Returns the entries.
    """
    from OpenGLContext_editor.bake.bounds import BoundingBox
    from OpenGLContext_editor.bake.tileset import REFINE_ADD, BakedTile, write_tileset

    say = progress or (lambda text: None)
    directory = directory.resolve()                              # the writer changes directory while it works
    chosen = select_buildings(geometry.town.buildings, count)
    tiles = directory / 'tiles'
    tiles.mkdir(parents=True, exist_ok=True)
    textures = SharedTextures(library, tiles / 'textures')
    entries: list[dict[str, Any]] = []
    blocks: list[BakedTile] = []
    paths: list[Path] = []
    for number, start in enumerate(range(0, len(chosen), per_file)):
        block = chosen[start:start + per_file]
        path = tiles / ('block-%02d.glb' % number)
        made, low, high = _write_block(geometry, library, textures, path, block, first=start, columns=columns)
        entries.extend(made)
        blocks.append(BakedTile(BoundingBox(low, high), 0.0, ['tiles/' + path.name], [], refine=REFINE_ADD))
        paths.append(path)
        say('%d/%d buildings' % (min(start + per_file, len(chosen)), len(chosen)))
    whole = BoundingBox.joined([b.bounds for b in blocks])
    assert whole is not None
    root = BakedTile(whole, 1000.0, [], blocks, refine=REFINE_ADD)
    tileset = Path(write_tileset(root, str(directory)))
    document = json.loads(tileset.read_text())
    first = entries[0] if entries else None
    document['asset']['extras'] = {'unit': 'metre', 'memory': 1536, 'environment': environment('day'),
                                   **({'camera': {'eye': first['eye'], 'target': first['target']}} if first else {})}
    for entry in entries:
        entry['view'] = 'oglc-view %s --eye %s --look-at %s' % (tileset, ','.join('%g' % v for v in entry['eye']), ','.join('%g' % v for v in entry['target']))
    atomicfiles.write_text(str(tileset), json.dumps(document, indent=1))
    write_text(directory / 'gallery.json', json.dumps(entries, indent=1))
    return Gallery(tileset, entries, paths)


def _write_block(geometry: TownGeometry, library: Any, textures: SharedTextures, path: Path, block: Sequence[BuildingSpec], *, first: int,
                 columns: int) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """One tile of the gallery: ``block`` laid out where its numbers put it in the world, three builds of each, a camera for each.

    Returns the entries, and the corners of the tile's bounds.
    """
    meshes = {level: MeshBuilder(geometry._materials, cell=CELLS[level]) for level in LEVELS}
    ground = meshes[0]
    entries: list[dict[str, Any]] = []
    cameras = []
    for index, spec in enumerate(block):
        x0, z0 = cell_origin(first + index, columns)
        house = spec.house
        triangles = []
        for step, level in enumerate(LEVELS):
            component = geometry.house_component(spec, level, 0.12)
            matrix = np.eye(4)
            matrix[:3, 3] = (x0 + step * SLOT + (SLOT - house.width) / 2.0, 0.0, z0 + house.depth / 2.0)
            meshes[level].place(component, matrix)
            triangles.append(int(component.triangle_count))
        centre = x0 + 1.5 * SLOT
        name = '%03d_%s' % (first + index, spec.kind + ('_' + house.trade if house.trade else ''))
        eye, target = [centre, CAMERA_HEIGHT, z0 + CAMERA_DISTANCE], [centre, 4.0, z0]
        cameras.append(camera_node(name, tuple(eye), tuple(target), yfov=math.radians(CAMERA_FOV)))
        entries.append({'camera': name, 'file': 'tiles/' + path.name, 'id': spec.id, 'kind': spec.kind, 'trade': house.trade,
                        'signature': [str(v) for v in signature(spec)], 'at': target, 'eye': eye, 'target': target, 'triangles': triangles})
    rows = {cell_origin(first + k, columns)[1] for k in range(len(block))}
    x_low, x_high = -SLOT, columns * (3 * SLOT + CELL_GAP)
    z_high, z_low = max(rows) + CELL_DEPTH, min(rows) - CELL_DEPTH
    ground.quad('flagstone', (x_low, -0.02, z_high), (x_high, -0.02, z_high), (x_high, -0.02, z_low), (x_low, -0.02, z_low), cell=40.0,
                u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    medium = atlas_pictures(flatten_far(meshes[1].mesh(), library, FAR_KEEP[1]), library)
    far = flatten_far(meshes[2].mesh(), library, FAR_KEEP[2])
    # the textures are named relative to the tile's directory, and the image nodes made here read them from the directory they are made in
    with _working_in(path.parent):
        extra = [*scene_nodes(medium, textures, casts_shadow=False), *scene_nodes(far, textures, casts_shadow=False), *cameras]
    # no shadow proxy: a viewer of the gallery draws it as a second, untextured copy of the full builds
    _write(ground.mesh(), [], textures, path, extra, shadow_proxy=False)
    return entries, np.array([x_low, -0.02, z_low]), np.array([x_high, 25.0, z_high])
