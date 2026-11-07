"""A review gallery of a town's buildings: each as its full, medium and far build side by side, with a camera for every building.

A baked town takes a long time to make and shows each building in one level of detail at a time. The gallery builds a few hundred
chosen buildings once, in the three levels a tileset draws (full, the medium level of the walking tiles and the far level of the
distant ones), and stands the three of each in a row on flat ground, so differences between the levels (a tower the far build lacks, a
different pattern of timbers, a different tone) can be seen from one camera. ``PageUp`` and ``PageDown`` in ``oglc-view`` step through
the cameras. The gallery is several files of fifty buildings, since the viewer does not load one of a few hundred megabytes;
``gallery.json`` lists each camera with the file and the building it shows.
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
from OpenGLContext.loaders.gltf.writer import camera_node

from opengl_towns.bake import FAR_KEEP, SharedTextures, _write
from opengl_towns.biography import BuildingSpec
from opengl_towns.engine import scene_nodes
from opengl_towns.files import write_text
from opengl_towns.flatten import flatten_far
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.tiles import CELLS, TownGeometry

__all__ = ['SLOT', 'CELL_DEPTH', 'Gallery', 'build_gallery', 'cell_origin', 'select_buildings', 'signature']

#: The width of the space each build of a building stands in, metres; a cell is three of them in a row.
SLOT = 20.0
#: The distance from one row of cells to the next, metres.
CELL_DEPTH = 36.0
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
    """Write ``gallery-NN.glb`` files of ``per_file`` buildings each, and ``gallery.json``: ``count`` of the town's buildings, three builds
    of each, a camera for each.

    A file of a few hundred buildings is too large for the viewer to load, so the gallery is several; each holds a block of cells with a
    camera over each. Returns the entries of ``gallery.json``, each the camera's name, the file it is in, the building's id, kind,
    trade and signature, the point the camera looks at and the triangles of the three builds.
    """
    say = progress or (lambda text: None)
    directory = directory.resolve()                              # the writer changes directory while it works
    chosen = select_buildings(geometry.town.buildings, count)
    directory.mkdir(parents=True, exist_ok=True)
    textures = SharedTextures(library, directory / 'textures')
    entries: list[dict[str, Any]] = []
    files = [chosen[start:start + per_file] for start in range(0, len(chosen), per_file)]
    for number, block in enumerate(files):
        path = directory / ('gallery-%02d.glb' % number)
        entries.extend(_write_block(geometry, library, textures, path, block, first=number * per_file, columns=columns))
        say('%d/%d buildings' % (min((number + 1) * per_file, len(chosen)), len(chosen)))
    write_text(directory / 'gallery.json', json.dumps(entries, indent=1))
    return Gallery(directory / 'gallery-00.glb', entries, [directory / ('gallery-%02d.glb' % n) for n in range(len(files))])


def _write_block(geometry: TownGeometry, library: Any, textures: SharedTextures, path: Path, block: Sequence[BuildingSpec], *, first: int,
                 columns: int) -> list[dict[str, Any]]:
    """One file of the gallery: ``block`` laid out from the origin, three builds of each, a camera for each."""
    meshes = {level: MeshBuilder(geometry._materials, cell=CELLS[level]) for level in LEVELS}
    ground = meshes[0]
    entries: list[dict[str, Any]] = []
    cameras = []
    for index, spec in enumerate(block):
        x0, z0 = cell_origin(index, columns)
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
        cameras.append(camera_node(name, (centre, CAMERA_HEIGHT, z0 + CAMERA_DISTANCE), (centre, 4.0, z0), yfov=math.radians(CAMERA_FOV)))
        entries.append({'camera': name, 'file': path.name, 'id': spec.id, 'kind': spec.kind, 'trade': house.trade,
                        'signature': [str(v) for v in signature(spec)], 'at': [centre, 4.0, z0], 'triangles': triangles})
    rows = (len(block) + columns - 1) // columns
    x1, z1 = columns * (3 * SLOT + CELL_GAP), -(rows - 1) * CELL_DEPTH - CELL_DEPTH
    ground.quad('flagstone', (-SLOT, -0.02, CELL_DEPTH), (x1, -0.02, CELL_DEPTH), (x1, -0.02, z1), (-SLOT, -0.02, z1), cell=40.0,
                u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    medium = flatten_far(meshes[1].mesh(), library, FAR_KEEP[1])
    far = flatten_far(meshes[2].mesh(), library, FAR_KEEP[2])
    extra = [*scene_nodes(medium, textures, casts_shadow=False), *scene_nodes(far, textures, casts_shadow=False), *cameras]
    _write(ground.mesh(), [], textures, path, extra)
    return entries
