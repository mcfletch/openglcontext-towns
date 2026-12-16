"""The pictures a hero building is dressed in, drawn in code: carved panels, stained glass, tapestries and floor.

Every picture is a texture set written into the kit's texture directory: ``<stem>_diff.png``, ``<stem>_nor_gl.jpg`` and
``<stem>_arm.jpg`` (ambient occlusion, roughness, metal), and ``<stem>_emi.png`` for a picture that glows. :data:`ARTWORK`
says what each is and how a material draws it; :func:`bake_artwork` draws and writes the sets that are missing and
:func:`artwork_materials` makes the materials. The drawing is NumPy and Pillow only, from fixed seeds, so a bake gives the
same files every time. The painters are in the ``artwork_*`` modules beside this one.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from PIL import Image

from openglcontext_towns.heroes.artwork_cathedral import CATHEDRAL_PAINTERS, CATHEDRAL_SPECS
from openglcontext_towns.heroes.artwork_cellar import CELLAR_PAINTERS, CELLAR_SPECS
from openglcontext_towns.heroes.artwork_cloth import (
    tapestry_arms,
    tapestry_dragon,
    tapestry_hunt,
    tapestry_meadow,
)
from openglcontext_towns.heroes.artwork_core import Painter, Picture, write_picture
from openglcontext_towns.heroes.artwork_fire import FIRE_PAINTERS, FIRE_SPECS
from openglcontext_towns.heroes.artwork_glass import glass_beast, glass_rose
from openglcontext_towns.heroes.artwork_leather import LEATHER_TONES, leather
from openglcontext_towns.heroes.artwork_nunnery import NUNNERY_PAINTERS, NUNNERY_SPECS
from openglcontext_towns.heroes.artwork_relief import door_glyphs, relief_band, relief_beast
from openglcontext_towns.heroes.artwork_rooms import (
    MAP_ASPECT,
    map_parchment,
    quilt_patch,
    rug_braided,
    rug_rag,
)
from openglcontext_towns.heroes.artwork_shop import (
    DOOR_ASPECT,
    EYE_ASPECT,
    LABEL_ASPECT,
    ashlar,
    door_runes,
    label_neat,
    label_spiky,
    roundel_glass,
    sign_eye,
    tile_red,
)
from openglcontext_towns.heroes.artwork_signs import (
    GATE_ASPECT,
    NOTICE_VARIANTS,
    WYVERN_ASPECT,
    notice,
    sign_gate,
    sign_wyvern,
)
from openglcontext_towns.heroes.artwork_surfaces import (
    bar_top,
    floor_worn,
    plaster_smoked,
    velvet,
)
from openglcontext_towns.heroes.artwork_vessels import VESSEL_PAINTERS, VESSEL_SPECS
from openglcontext_towns.heroes.artwork_workshop import WORKSHOP_PAINTERS, WORKSHOP_SPECS
from openglcontext_towns.heroes.artwork_yard import YARD_PAINTERS, YARD_SPECS
from openglcontext_towns.materials import Material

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
    #: The picture's dominant colour, 0 to 255; velvet is dyed with it.
    colour: tuple[int, int, int]
    glows: bool = False
    roughness: float = 1.0
    metallic: float = 0.0
    double_sided: bool = False
    #: Width over height of a picture drawn once.
    aspect: float = 1.0
    #: Whether the picture is drawn at its own proportions, ``size`` pixels wide and ``size / aspect`` high, in place of a square that the surface stretches.
    native: bool = False
    #: Whether the material draws the picture as a cut-out (openings where its alpha is low), and the constant opacity of a blended one (below 1).
    mask: bool = False
    alpha: float = 1.0

    def height_for(self, side: int) -> int:
        """The height in pixels of the picture drawn ``side`` pixels wide."""
        return round(side / self.aspect) if self.native else side


def _art(name: str, colour: tuple[int, int, int], *, size: int = 1024, scale: float = 1.0, tiled: bool = True, **named: object) -> Art:
    return Art(name, size, scale, tiled, colour, **named)  # type: ignore[arg-type]


ARTWORK: dict[str, Art] = {art.name: art for art in (
    # floors and surfaces
    _art('floor_worn', (92, 66, 42), scale=3.2),
    _art('bar_top', (84, 56, 32), scale=1.0, roughness=0.55),
    _art('plaster_smoked', (150, 134, 110), scale=2.0),
    # carved bas-relief panels in dark oak, 2 wide by 3 high
    *(_art('relief_' + beast, (74, 50, 30), size=1024, scale=0.6, tiled=False, aspect=2 / 3)
      for beast in ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')),
    _art('relief_band', (70, 48, 30), size=512, scale=1.0),
    _art('door_glyphs', (60, 42, 28), size=1024, scale=1.3, tiled=False, aspect=1.09 / 2.66),
    # stained glass lancets, 9 wide by 16 high, lit from inside
    *(_art('glass_' + beast, (60, 90, 120), size=1024, scale=0.9, tiled=False, glows=True, roughness=0.15,
           aspect=9 / 16) for beast in ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')),
    _art('glass_rose', (60, 90, 120), size=1024, scale=1.2, tiled=False, glows=True, roughness=0.15),
    # hangings, 7 wide by 11 high
    *(_art('tapestry_' + subject, (120, 70, 50), size=1024, scale=1.4, tiled=False, aspect=7 / 11, double_sided=True)
      for subject in ('hunt', 'dragon', 'arms', 'meadow')),
    _art('velvet_red', (110, 20, 30), size=256, scale=0.5, double_sided=True),
    _art('velvet_green', (24, 70, 44), size=256, scale=0.5, double_sided=True),
    _art('velvet_blue', (24, 36, 90), size=256, scale=0.5, double_sided=True),
    _art('sign_wyvern', (120, 90, 60), size=512, scale=0.9, tiled=False, aspect=WYVERN_ASPECT),
    _art('sign_gate', (130, 50, 40), size=512, scale=0.8, tiled=False, aspect=GATE_ASPECT),
    # the magic shop: ashlar, red clay tiles, the runed door, the sign and bottle-glass roundels
    _art('ashlar', (122, 116, 104), scale=2.4),
    _art('tile_red', (150, 70, 44), scale=1.3),
    _art('door_runes', (52, 34, 20), size=1024, scale=1.2, tiled=False, glows=True, aspect=DOOR_ASPECT),
    _art('sign_eye', (60, 40, 90), size=512, scale=0.9, tiled=False, aspect=EYE_ASPECT),
    _art('roundel_glass', (70, 120, 120), size=512, scale=0.6, roughness=0.2, double_sided=True),
    *(_art(label, (200, 180, 130), size=128, scale=0.08, tiled=False, aspect=LABEL_ASPECT) for label in ('label_neat', 'label_spiky')),
    # the workshop: stained wood, creature skins, drawn pages, the clouded mirror, the summoning circle and the drapes' velvets
    *(Art(name, **spec) for name, spec in WORKSHOP_SPECS.items()),
    # the cellar: old brick, sewer water, the chalk ring and the sigils on the crates
    *(Art(name, **spec) for name, spec in CELLAR_SPECS.items()),
    # the cathedral of the Silver Huntress, its nunnery and its close
    *(Art(name, **spec) for name, spec in CATHEDRAL_SPECS.items()),
    *(Art(name, **spec) for name, spec in NUNNERY_SPECS.items()),
    *(Art(name, **spec) for name, spec in YARD_SPECS.items()),
    # the fire: charred wood and embers
    *(Art(name, **spec) for name, spec in FIRE_SPECS.items()),
    # the shop's bottles: glowing potions and cloudy liquids
    *(Art(name, **spec) for name, spec in VESSEL_SPECS.items()),
    # leathers
    *(_art(name, tone, scale=0.3, roughness=1.0, metallic=1.0) for name, tone in LEATHER_TONES.items()),
    # the living rooms: a patchwork quilt, two rugs and a map
    _art('quilt_patch', (150, 100, 80), size=512, scale=1.2, double_sided=True),
    _art('rug_braided', (150, 100, 80), size=512, scale=1.7, tiled=False),
    _art('rug_rag', (150, 100, 80), size=512, scale=1.4, tiled=False),
    _art('map_parchment', (190, 165, 120), size=512, scale=0.9, tiled=False, aspect=MAP_ASPECT, double_sided=True),
    # parchment notices for the jobs board
    *(_art('notice_' + variant, (214, 196, 150), size=512, scale=0.3, tiled=False, aspect=0.72, double_sided=True)
      for variant in NOTICE_VARIANTS),
)}


#: The six beasts of the siege, in the order of their windows.
SIEGE = ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')


def _painters() -> dict[str, Callable[[Art, int], Picture]]:
    """The function that draws each picture, by name; each takes the art and the side in pixels."""
    table: dict[str, Callable[[Art, int], Picture]] = {}

    def plain(painter: Painter) -> Callable[[Art, int], Picture]:
        return lambda art, size: painter(size)

    painter: Painter
    for name, painter in (('floor_worn', floor_worn),
                          ('bar_top', bar_top), ('plaster_smoked', plaster_smoked), ('relief_band', relief_band),
                          ('door_glyphs', door_glyphs), ('glass_rose', glass_rose), ('tapestry_hunt', tapestry_hunt),
                          ('tapestry_dragon', tapestry_dragon), ('tapestry_arms', tapestry_arms),
                          ('tapestry_meadow', tapestry_meadow), ('sign_wyvern', sign_wyvern), ('sign_gate', sign_gate),
                          ('ashlar', ashlar), ('tile_red', tile_red), ('door_runes', door_runes), ('sign_eye', sign_eye),
                          ('roundel_glass', roundel_glass), ('label_neat', label_neat), ('label_spiky', label_spiky)):
        table[name] = plain(painter)
    for name, painter in WORKSHOP_PAINTERS.items():
        table[name] = plain(painter)
    for name, painter in CELLAR_PAINTERS.items():
        table[name] = plain(painter)
    for name, painter in VESSEL_PAINTERS.items():
        table[name] = plain(painter)
    for name, painter in (*CATHEDRAL_PAINTERS.items(), *NUNNERY_PAINTERS.items(), *YARD_PAINTERS.items(), *FIRE_PAINTERS.items()):
        table[name] = plain(painter)
    for beast in SIEGE:
        table['relief_' + beast] = plain(partial(relief_beast, name=beast))
        table['glass_' + beast] = plain(partial(glass_beast, name=beast))
    for tone in ('red', 'green', 'blue'):
        table['velvet_' + tone] = lambda art, size: velvet(size, art.colour)
    for name in LEATHER_TONES:
        table[name] = lambda art, size: leather(size, art.name)
    for name, painter in (('quilt_patch', quilt_patch), ('rug_braided', rug_braided), ('rug_rag', rug_rag), ('map_parchment', map_parchment)):
        table[name] = plain(painter)
    for variant in NOTICE_VARIANTS:
        table['notice_' + variant] = plain(partial(notice, variant=variant))
    return table


def _files(art: Art) -> list[str]:
    """The names of the files of ``art``'s texture set."""
    names = ['%s_diff.png', '%s_nor_gl.jpg', '%s_arm.jpg']
    if art.glows:
        names.append('%s_emi.png')
    return [pattern % art.name for pattern in names]


def _current(directory: Path, art: Art, side: int) -> bool:
    """Whether ``directory`` holds the complete texture set of ``art`` drawn at ``side`` pixels."""
    if not all((directory / name).exists() for name in _files(art)):
        return False
    with Image.open(directory / ('%s_diff.png' % art.name)) as picture:
        return picture.size[0] == side


def bake_artwork(directory: Path, size: int | None = None) -> None:
    """Draw and write every picture of :data:`ARTWORK` whose texture set is not in ``directory`` complete and at its size.

    ``size`` replaces every picture's own side in pixels, which lets a test bake the whole table quickly.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    painters = _painters()
    for art in ARTWORK.values():
        side = size or art.size
        if _current(directory, art, side):
            continue
        write_picture(directory, art.name, painters[art.name](art, side))


def artwork_materials() -> list[Material]:
    """The materials that draw each picture."""
    return [Material(art.name, texture=art.name, scale=art.scale, roughness=art.roughness, metallic=art.metallic,
                     double_sided=art.double_sided, mask=art.mask, alpha=art.alpha) for art in ARTWORK.values()]
