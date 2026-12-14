"""The fieldstone of the Wyvern's Nest: its texture set, its two materials and the relief its walls are built in.

The picture is Poly Haven's ``stone_wall`` (CC0, https://polyhaven.com/a/stone_wall), a rubble wall of fitted stones
15 to 40 cm across in earth mortar, photographed 2 m square. :func:`bake_stone` mutes its colour, darkens its joints
and roughens its surface into the set ``tower_fieldstone`` in the texture directory. It reads the 2048 pixel
photograph (``stone_wall_2k``, 1024 pixels to the metre) that ``oglc-towns-textures fetch`` downloads, and the
1024 pixel one where only that is there.

``data/stone_wall_height.png`` is the same set's displacement map reduced to 128 pixels, 16 mm to a sample:
:func:`stone_relief` builds walls from it.
"""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.files import write_bytes
from openglcontext_towns.heroes.relief import Relief
from openglcontext_towns.materials import Material

__all__ = ['STONE', 'TILE', 'SOURCES', 'bake_stone', 'stone_materials', 'stone_relief']

#: The name of the baked texture set.
STONE = 'tower_fieldstone'
#: The metres one tile of it spans.
TILE = 2.0
#: The photographed sets it can be baked from, the first that is there being used.
SOURCES = ('stone_wall_2k', 'stone_wall')

#: How much of the photograph's saturation is kept, and what its colour is multiplied by.
SATURATION = 0.45
TINT = (0.84, 0.815, 0.775)

_KINDS = ('diff', 'nor_gl', 'arm')


def _read(directory: Path, name: str, kind: str) -> np.ndarray:
    with Image.open(directory / ('%s_%s.jpg' % (name, kind))) as picture:
        return np.asarray(picture.convert('RGB'), dtype='f4') / 255.0


def _write(directory: Path, kind: str, pixels: np.ndarray) -> None:
    out = BytesIO()
    Image.fromarray(np.clip(pixels * 255.0 + 0.5, 0, 255).astype('u1')).save(out, 'JPEG', quality=92, subsampling=0)
    write_bytes(directory / ('%s_%s.jpg' % (STONE, kind)), out.getvalue())


def bake_stone(directory: Path) -> None:
    """Write the ``tower_fieldstone`` set into ``directory``, unless it is there at the size of the best photograph that is."""
    directory = Path(directory)
    source = next((name for name in SOURCES if all((directory / ('%s_%s.jpg' % (name, kind))).exists() for kind in _KINDS)), None)
    if source is None:
        raise FileNotFoundError('no photograph of the tower\'s stone in %s: run oglc-towns-textures fetch' % directory)
    with Image.open(directory / ('%s_diff.jpg' % source)) as picture:
        size = picture.size
    if all((directory / ('%s_%s.jpg' % (STONE, kind))).exists() for kind in _KINDS):
        with Image.open(directory / ('%s_diff.jpg' % STONE)) as picture:
            if picture.size == size:
                return
    colour, arm = (_read(directory, source, kind) for kind in ('diff', 'arm'))
    occlusion, roughness = arm[..., 0], arm[..., 1]
    luma = (colour @ np.array([0.299, 0.587, 0.114], dtype='f4'))[..., None]
    muted = (luma + (colour - luma) * SATURATION) * np.array(TINT, dtype='f4')
    write_bytes(directory / ('%s_nor_gl.jpg' % STONE), (directory / ('%s_nor_gl.jpg' % source)).read_bytes())
    # weathered stone and earth mortar: rough all over, so a lamp beside the wall does not glint on the edges of the stones
    rough = np.clip(0.55 + 0.4 * roughness + 0.25 * (1.0 - occlusion), 0.75, 1.0)
    _write(directory, 'arm', np.stack([occlusion ** 1.6, rough, np.zeros_like(rough)], axis=2))
    # the joints are darkened in the colour as well, since the light of lamps and sky reaches them where occlusion is not applied.
    # The colour map is written last: its size is what says the set is whole.
    _write(directory, 'diff', muted * (0.35 + 0.65 * occlusion ** 1.5)[..., None])


def stone_materials() -> list[Material]:
    """``fieldstone``, and ``fieldstone_sooted``, the same wall browned by the smoke of the room."""
    clean = Material('fieldstone', texture=STONE, scale=TILE, metallic=0.0)
    return [clean, clean.tinted('fieldstone_sooted', (0.56, 0.50, 0.45))]


@lru_cache(maxsize=1)
def stone_relief() -> Relief:
    """The relief of the fieldstone wall, registered with its picture."""
    with Image.open(Path(__file__).parent / 'data' / 'stone_wall_height.png') as picture:
        heights = np.asarray(picture.convert('L'), dtype='f8') / 255.0
    return Relief(heights)
