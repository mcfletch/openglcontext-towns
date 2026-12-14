"""The elvish church's own furnishings: the communion rail as a screen of tracery."""
from __future__ import annotations

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import tracery
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.walls import wall_frame
from openglcontext_towns.heroes.furnishings_base import box, massing

STONE, CARVED = 'marble_white', 'marble_carved'


@piece('elf_rail', (2.2, 0.98, 0.62), 'a section of the elvish communion rail: a slender marble rail over a screen of tracery, with a blue velvet cushion along the kneeling step before it',
       kind='rail', budget=7000, tags=('rail',))
def rail(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (STONE, (-1.1, 0.0, -0.05), (1.1, 0.95, 0.05)), ('velvet_blue', (-1.1, 0.0, 0.1), (1.1, 0.18, 0.5)))
        return
    box(f, STONE, (-1.1, 0.0, -0.12), (1.1, 0.08, 0.12), grain=0)
    box(f, CARVED, (-1.1, 0.93, -0.06), (1.1, 0.98, 0.06), bevel=0.015, grain=0)
    wall = wall_frame((-1.1, 0.0, 0.0), (1.0, 0.0, 0.0))
    tracery.dress(f, wall, tracery.parapet_lace(0.0, 2.2, 0.08, 0.93, bar=0.035), 0.0, thickness=0.045)
    box(f, STONE, (-1.1, 0.0, 0.12), (1.1, 0.1, 0.5), grain=0)
    box(f, 'velvet_blue', (-1.05, 0.1, 0.18), (1.05, 0.2, 0.42), bevel=0.04, grain=0)
