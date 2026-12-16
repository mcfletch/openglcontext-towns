"""The garden's leaf atlas: one picture holding every leaf and small plant the vegetable beds draw on cards.

``tools/organics/leaves.py`` makes it; :func:`cell_uv` says where in it a named picture lies.
"""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from openglcontext_towns.files import write_bytes

__all__ = ['ATLAS', 'ATLAS_FILE', 'CELL', 'CELLS', 'COLUMNS', 'MATERIAL', 'cell_uv', 'install_atlas']

#: The texture's name, as a material gives it, and the file that holds it.
ATLAS = 'garden_leaves'
ATLAS_FILE = ATLAS + '_diff.png'
#: The material every card of the atlas is drawn with.
MATERIAL = 'garden_leaves'
#: Pixels a side of one cell, and cells to a row.
CELL, COLUMNS = 384, 4
#: What each cell shows, in reading order.
CELLS = ('leek', 'chard', 'beet', 'carrot', 'sage', 'parsley', 'chives', 'marigold', 'daisy', 'geranium', 'bean', 'strawberry', 'potato',
         'sunflower_head', 'sunflower_leaf', 'onion')


def cell_uv(name: str) -> tuple[float, float, float, float]:
    """The texture coordinates of ``name``'s cell as ``(left, top, right, bottom)``, v running down the picture."""
    index = CELLS.index(name)
    rows = (len(CELLS) + COLUMNS - 1) // COLUMNS
    column, row = index % COLUMNS, index // COLUMNS
    return (column / COLUMNS, row / rows, (column + 1) / COLUMNS, (row + 1) / rows)


def install_atlas(textures: Path) -> None:
    """Write the atlas into the texture folder ``textures``, where the material reads it."""
    textures = Path(textures)
    textures.mkdir(parents=True, exist_ok=True)
    picture = (files(__package__) / 'data' / ATLAS_FILE).read_bytes()
    path = textures / ATLAS_FILE
    if not path.exists() or path.read_bytes() != picture:
        write_bytes(path, picture)
