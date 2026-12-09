"""The pictures a hero building is dressed in, drawn in code: carved panels, stained glass, tapestries, stone and floor.

Every picture is a texture set written into the kit's texture directory: ``<stem>_diff.png``, ``<stem>_nor_gl.jpg`` and
``<stem>_arm.jpg`` (ambient occlusion, roughness, metal), and ``<stem>_emi.png`` for a picture that glows. :data:`ARTWORK`
says what each is and how a material draws it; :func:`bake_artwork` writes the files that are missing and
:func:`artwork_materials` makes the materials.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from opengl_towns.materials import Material

__all__ = ['ARTWORK', 'Art', 'bake_artwork', 'artwork_materials']


@dataclass(frozen=True)
class Art:
    """One picture: how it is made and how a material draws it."""

    #: The texture set's stem and the material's name.
    name: str
    #: Pixels along each side of the picture.
    size: int
    #: Metres one tile spans for a picture that repeats, or the width in metres of a picture drawn once.
    scale: float
    #: Whether the picture is drawn once over a panel (texture coordinates 0 to 1) or repeats.
    tiled: bool
    #: Flat colour of the stand-in, 0 to 255.
    colour: tuple[int, int, int]
    glows: bool = False
    roughness: float = 1.0
    metallic: float = 0.0
    double_sided: bool = False
    #: Width over height of a picture drawn once.
    aspect: float = 1.0


def _art(name: str, colour: tuple[int, int, int], *, size: int = 1024, scale: float = 1.0, tiled: bool = True, **named: object) -> Art:
    return Art(name, size, scale, tiled, colour, **named)  # type: ignore[arg-type]


ARTWORK: dict[str, Art] = {art.name: art for art in (
    # walls and floors
    _art('fieldstone', (128, 118, 104), scale=2.4),
    _art('fieldstone_sooted', (70, 62, 56), scale=2.4),
    _art('floor_worn', (92, 66, 42), scale=2.0),
    _art('bar_top', (84, 56, 32), scale=1.0, roughness=0.55),
    _art('plaster_smoked', (150, 134, 110), scale=2.0),
    # carved bas-relief panels in dark oak, 2 wide by 3 high
    *(_art('relief_' + beast, (74, 50, 30), size=1024, scale=0.6, tiled=False, aspect=2 / 3)
      for beast in ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')),
    _art('relief_band', (70, 48, 30), size=512, scale=1.0),
    _art('door_glyphs', (60, 42, 28), size=1024, scale=1.3, tiled=False, aspect=1.3 / 2.3),
    # stained glass lancets, 9 wide by 16 high, lit from inside
    *(_art('glass_' + beast, (60, 90, 120), size=1024, scale=0.9, tiled=False, glows=True, roughness=0.15,
           aspect=9 / 16) for beast in ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')),
    _art('glass_rose', (60, 90, 120), size=1024, scale=1.2, tiled=False, glows=True, roughness=0.15),
    # hangings
    *(_art('tapestry_' + subject, (120, 70, 50), size=1024, scale=1.4, tiled=False, aspect=7 / 11, double_sided=True)
      for subject in ('hunt', 'dragon', 'arms', 'meadow')),
    _art('velvet_red', (110, 20, 30), size=256, scale=0.5, double_sided=True),
    _art('velvet_green', (24, 70, 44), size=256, scale=0.5, double_sided=True),
    _art('velvet_blue', (24, 36, 90), size=256, scale=0.5, double_sided=True),
    _art('sign_wyrm', (150, 110, 60), size=512, scale=0.9, tiled=False, aspect=0.9 / 0.7),
)}


def bake_artwork(directory: Path) -> None:
    """Write every picture of :data:`ARTWORK` that the texture directory lacks."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for art in ARTWORK.values():
        diffuse = directory / ('%s_diff.png' % art.name)
        if diffuse.exists():
            continue
        side = min(art.size, 64)
        Image.new('RGB', (side, side), art.colour).save(diffuse)
        Image.new('RGB', (side, side), (128, 128, 255)).save(directory / ('%s_nor_gl.jpg' % art.name), quality=90)
        Image.new('RGB', (side, side), (255, int(art.roughness * 255), int(art.metallic * 255))).save(
            directory / ('%s_arm.jpg' % art.name), quality=90)
        if art.glows:
            Image.new('RGB', (side, side), tuple(c // 2 for c in art.colour)).save(directory / ('%s_emi.png' % art.name))


def artwork_materials() -> list[Material]:
    """The materials that draw each picture."""
    return [Material(art.name, texture=art.name, scale=art.scale, roughness=art.roughness, metallic=art.metallic,
                     double_sided=art.double_sided) for art in ARTWORK.values()]
