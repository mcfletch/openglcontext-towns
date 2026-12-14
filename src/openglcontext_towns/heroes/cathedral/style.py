"""The cathedral's architectural styles as data: the numbers and names the builders read to draw one church in two manners.

``gothic`` is a human church: heavy clustered piers, solid walls with windows cut in them, saturated glass, a stout spire, flyers that carry the vault. ``elvish`` is
grown and spun: sharper arches, slender fans of shafts that branch into a lattice of ribs, walls carved in relief, tracery across every window, hanging in the head of
every arch, round the great door and as the balcony's parapet, pale glass that filters the light, needle spires over open lanterns and slender bough-shaped flyers. Its
statues are the generated figures of :mod:`~openglcontext_towns.heroes.cathedral.statuary`. The builders are shared: a style changes their profile, materials and ornament, and
the elvish parts that have no gothic counterpart are builders of their own.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ['Style', 'STYLES', 'style_named', 'GOTHIC', 'ELVISH']


@dataclass(frozen=True)
class Style:
    """The data of one style."""

    name: str
    #: How pointed the arches are: 1 is the lancet, 2 the semi-ellipse (see :class:`~openglcontext_towns.heroes.cathedral.arches.Arch`).
    sharp: float
    #: The material of the plain faces of the walls.
    wall: str
    #: The shafts in the cluster at each pier, and a shaft's radius in metres.
    shafts: int
    shaft_radius: float
    #: The roof's slates, their ridge, and the spires' covering.
    roof: str
    roof_ridge: str
    spire_cover: str
    #: The suffix a window's picture name takes (``glass_goddess`` or ``glass_goddess_fine``).
    glass_suffix: str
    #: Whether the church has its tracery: across every window, in the head of each arch, round the great door and as its balcony's parapet.
    lace: bool
    #: The height of the spires, the half-width of a flyer's section and whether the vault carries a lattice of extra ribs.
    spire_height: float
    flyer_half: float
    lattice_ribs: bool
    #: How much of the sky's light reaches the nave, and whether pools of dappled light lie on the floor.
    indoor_sky: float
    dapples: bool
    #: The pieces that are the goddess behind the altar, her small image and her attendants by turns.
    statue_high: str
    statue_small: str
    attendants: tuple[str, ...]
    #: The piece that stands beside the great statue, or None where the great statue carries its own deer.
    beast: str | None
    #: The colour of the candle light; the share of the gothic lamps' power each lamp gives; and how far the coloured lamps are washed toward white.
    candle: tuple[float, float, float]
    lamp_power: float
    lamp_wash: float
    #: How far inside the apse wall the lamps that colour its light stand, in metres, and their share of the power the other lamps have.
    glass_standoff: float
    glass_power: float
    #: The intensity in candela of each of the two glows beside the great door.
    portal_glow: float
    #: The piece a section of the communion rail is.
    rail: str
    #: The size of the section of the balcony's top and bottom rails, as a share of the gothic ones.
    balcony_rail: float


GOTHIC = Style('gothic', 1.5, 'marble_white', 3, 0.13, 'roof_pale_slate', 'roof_pale_slate_ridge', 'roof_verdigris', '', False, 49.0, 0.28, False, 0.45, False,
               'cath_statue_goddess_high', 'statue_goddess_small', ('cath_statue_attendant',), None,
               (1.0, 0.72, 0.42), 1.0, 0.0, 0.8, 1.0, 5.0, 'cath_rail', 1.0)
ELVISH = Style('elvish', 1.18, 'lace_stone', 7, 0.065, 'roof_copper_pale', 'roof_copper_pale_ridge', 'spire_copper_pale', '_fine', True, 62.0, 0.12, True, 0.65, True,
               'elf_statue_goddess_high', 'elf_statue_goddess_small', ('elf_statue_priestess', 'elf_statue_acolyte'), 'elf_statue_stag',
               (0.88, 0.94, 1.0), 0.4, 0.4, 2.6, 0.55, 0.7, 'elf_rail', 0.35)

#: Every style by name.
STYLES: dict[str, Style] = {s.name: s for s in (GOTHIC, ELVISH)}


def style_named(name: str) -> Style:
    """The style called ``name``; a name no style has raises ``KeyError`` listing the ones there are."""
    try:
        return STYLES[name]
    except KeyError:
        raise KeyError('no style %r: the styles are %s' % (name, ', '.join(sorted(STYLES)))) from None
