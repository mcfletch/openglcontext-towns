"""Contact sheets of the trades' props: each model drawn from several sides on a software rasteriser and laid out as one picture.

:func:`contact_sheet` builds each named furnishing (or good), writes a glTF file of it on a pale floor with a camera for every view,
draws the views through the engine's viewer offscreen (:func:`~openglcontext_towns.heroes.review.render_glb`) and pastes them, labelled,
into a single PNG. The views are drawn in parallel.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode, camera_node, write_glb
from PIL import Image, ImageDraw

from openglcontext_towns.engine import MaterialCache, scene_nodes
from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.model import Model
from openglcontext_towns.heroes.review import render_glb
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder

__all__ = ['VIEWS', 'contact_sheet', 'model_views']

#: The views: name to (turn about y in radians from the front, rise in radians, distance in radii, share of the model's height looked at).
VIEWS: dict[str, tuple[float, float, float, float]] = {
    'front': (0.0, 0.18, 2.5, 0.5),
    'left': (math.radians(40), 0.4, 2.5, 0.5),
    'right': (math.radians(-40), 0.4, 2.5, 0.5),
    'back': (math.radians(180), 0.3, 2.5, 0.5),
    'high': (math.radians(25), 1.1, 2.6, 0.4),
    'close': (math.radians(-25), 0.3, 1.5, 0.55),
}


def model_views(model: Model, library: MaterialLibrary, path: Path, views: Sequence[str], *, level: int = 0) -> list[str]:
    """Write ``model`` on a floor with one camera for each of ``views`` to ``path``; returns the cameras' names."""
    low, high = model.bounds()
    centre = (low + high) / 2.0
    radius = float(np.linalg.norm(high - low)) / 2.0
    cache = MaterialCache(library)
    floor = [SceneNode(mesh=p, name='floor') for p in _floor(library, cache, max(radius * 5.0, 1.0), 'flagstone' if radius > 0.4 else 'oak_weathered')]
    nodes = [*floor, SceneNode(mesh=model.primitives(cache, level), name=model.name)]
    names = []
    for view in views:
        turn, rise, distance, share = VIEWS[view]
        target = np.array([centre[0], low[1] + (high[1] - low[1]) * share, centre[2]])
        eye = target + np.array([math.sin(turn) * math.cos(rise), math.sin(rise), math.cos(turn) * math.cos(rise)]) * distance * radius
        nodes.append(camera_node(view, eye.tolist(), target.tolist(), yfov=math.radians(40)))
        names.append(view)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_glb(nodes, path=str(path))
    return names


def _floor(library: MaterialLibrary, cache: MaterialCache, half: float, material: str) -> list:
    """The meshes of a square floor of ``material`` ``2 * half`` across, a hair below y = 0."""
    mesh = MeshBuilder({n: library[n] for n in library._materials})
    mesh.quad(material, (-half, -0.002, half), (half, -0.002, half), (half, -0.002, -half), (-half, -0.002, -half))
    return [node.mesh for node in scene_nodes(mesh.mesh('floor'), cache)]


def contact_sheet(names: Sequence[str], library: MaterialLibrary, out: Path, *, views: Sequence[str] = ('left', 'back'), level: int = 0,
                  size: tuple[int, int] = (480, 360), columns: int = 0, workers: int = 6) -> Path:
    """Draw each of ``names`` from each of ``views`` and write the sheet to ``out`` (a PNG); returns ``out``.

    Each row is one model, labelled with its name and its triangle count at ``level``. The pictures of each view are kept beside the
    sheet in a folder named for it.
    """
    out = Path(out)
    work = out.with_suffix('')
    work.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, str]] = []
    counts = {}
    for name in names:
        model = furnishing_model(library, name)
        counts[name] = model.triangles(level)
        glb = work / ('%s.glb' % name)
        model_views(model, library, glb, views, level=level)
        jobs.extend((glb, view) for view in views)
    pixels = '%dx%d' % size

    def draw(job: tuple[Path, str]) -> Path:
        return render_glb(job[0], work, [job[1]], size=pixels)[0]

    with ThreadPoolExecutor(workers) as pool:
        files = list(pool.map(draw, jobs))
    per_row = len(views)
    columns = columns or 1
    rows_each = math.ceil(len(names) / columns)
    sheet = Image.new('RGB', (size[0] * per_row * columns, size[1] * rows_each), (40, 40, 44))
    painter = ImageDraw.Draw(sheet)
    for index, name in enumerate(names):
        column, row = divmod(index, rows_each)
        for k in range(per_row):
            picture = Image.open(files[index * per_row + k]).convert('RGB')
            sheet.paste(picture, ((column * per_row + k) * size[0], row * size[1]))
        painter.rectangle((column * per_row * size[0], row * size[1], column * per_row * size[0] + 260, row * size[1] + 18), fill=(0, 0, 0))
        painter.text((column * per_row * size[0] + 4, row * size[1] + 3), '%s  L%d %d tris' % (name, level, counts[name]), fill=(255, 255, 255))
    sheet.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m openglcontext_towns.heroes.trades.review NAME... --out sheet.png``: a contact sheet of furnishings."""
    import argparse

    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.textures import texture_directory

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('names', nargs='+', help='furnishing names (the goods are good_<name>)')
    parser.add_argument('--out', type=Path, required=True, help='the PNG to write')
    parser.add_argument('--views', nargs='+', default=['left', 'back'], choices=sorted(VIEWS))
    parser.add_argument('--level', type=int, default=0, choices=(0, 1, 2))
    parser.add_argument('--columns', type=int, default=1)
    args = parser.parse_args(argv)
    print(contact_sheet(args.names, hero_library(texture_directory()), args.out, views=args.views, level=args.level, columns=args.columns))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
