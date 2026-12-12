"""What the exterior of a house says about its inside: the storeys, the walls' inner faces, and every opening.

:func:`shell_of` builds the exterior once and records its openings, so the inside agrees with the outside. Everything is in
the building's own coordinates: ``x`` across the front from the left corner, ``y`` up, ``z`` toward the street, the front
wall of the ground floor at ``z = 0`` and the back wall at ``z = -depth``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from opengl_towns.biography import BuildingSpec
from opengl_towns.compose import wing_layout
from opengl_towns.frame import Frame
from opengl_towns.house import HouseSpec, build_house
from opengl_towns.materials import MaterialLibrary
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.parts import Opening
from opengl_towns.rng import Stream
from opengl_towns.townhouse.rect import Rect

__all__ = ['Aperture', 'Storey', 'Shell', 'shell_of', 'exterior_stream', 'interior_house', 'WALL', 'GROUND_FLOOR', 'UPPER_FLOOR',
           'CEILING_DROP', 'BEAM_DROP']

#: How far inside the exterior wall's plane the room's face of the wall stands: past the window's reveal and the door's lining.
WALL = 0.26
#: The height of the ground floor's boards above the street, level with the top of the threshold.
GROUND_FLOOR = 0.08
#: The height of an upper floor's boards above the storey's base.
UPPER_FLOOR = 0.02
#: How far below the next storey's base the ceiling boards are.
CEILING_DROP = 0.04
#: How far below the next storey's base the lowest beam of a ceiling reaches.
BEAM_DROP = 0.24
#: The lowest the edge of a roof may come over a door that is walked through, and the least it overhangs its wall.
EAVE_CLEAR = 2.1
LEAST_EAVE = 0.08
#: The least height of a storey's walls. A stair rising through lower storeys one above another leaves less than the
#: headroom a walker needs.
LEAST_STOREY = 2.5
#: How far open the front door stands: past square, so the leaf is out of the way of the doorway.
DOOR_AJAR = 1.15


#: The kinds of opening that are open from the sill up and are not walked through: a walker has no landing inside one and no door zone is kept before it.
OPEN_SILLS = ('window', 'oriel', 'shop')


@dataclass(frozen=True)
class Aperture:
    """An opening in an outside wall: which wall (``F``, ``B``, ``L``, ``R``), where along it and how high.

    ``lo`` and ``hi`` are ``x`` on the front and back walls and ``z`` on the sides; ``sill`` and ``head`` are above the
    storey's base. ``kind`` is that of :class:`~opengl_towns.parts.Opening`: ``window``, ``door``, ``shop``, ``oriel``,
    ``arch_way``.
    """

    side: str
    lo: float
    hi: float
    sill: float
    head: float
    kind: str

    @property
    def centre(self) -> float:
        return (self.lo + self.hi) / 2.0


@dataclass(frozen=True)
class Storey:
    """One floor of the house: its levels, the inner faces of its walls and the openings through them."""

    index: int
    #: The height of the storey's base and of the next one's, as the exterior builds them.
    base: float
    top: float
    #: The z of the front wall's outer plane, which a jetty moves toward the street.
    front: float
    #: The floor between the inner faces of the four walls.
    inner: Rect
    apertures: tuple[Aperture, ...]

    @property
    def floor(self) -> float:
        """The height a walker stands at."""
        return GROUND_FLOOR if self.index == 0 else self.base + UPPER_FLOOR

    @property
    def ceiling(self) -> float:
        """The height of the ceiling boards."""
        return self.top - CEILING_DROP

    @property
    def height(self) -> float:
        return self.top - self.base

    @property
    def headroom(self) -> float:
        """The clear height under the lowest beam."""
        return self.top - BEAM_DROP - self.floor

    def on(self, side: str) -> list[Aperture]:
        """The openings in the wall ``side``."""
        return [a for a in self.apertures if a.side == side]


@dataclass(frozen=True)
class Shell:
    """The house's walls and openings, storey by storey."""

    width: float
    depth: float
    storeys: tuple[Storey, ...]
    #: The side wall the chimney stands on or nearest to, ``L`` or ``R``; None for a house with no chimney.
    chimney_side: str | None
    #: Where along the depth the chimney's middle is.
    chimney_z: float
    #: Where a cross wing stands in front of the main block, as the ``x`` of its two sides, and how far it stands out; None for a
    #: house without one. The wing has no inside.
    wing: tuple[float, float] | None = None
    wing_proj: float = 0.0
    #: Whether the back wall is built without the door the house's spec gives it.
    no_back_door: bool = False

    @property
    def front_door(self) -> Aperture | None:
        return next((a for a in self.storeys[0].on('F') if a.kind == 'door'), None)


def exterior_stream(spec: BuildingSpec, seed: int) -> Stream:
    """The random stream the exterior of ``spec`` is built from."""
    return Stream(seed, 'townhouse', spec.id)


def interior_house(house: HouseSpec, back_door: bool = True) -> HouseSpec:
    """The house as it is built with its inside.

    The front door is in the plane of the wall and stands open and every casement is shut. Every storey is raised to at least
    2.5 m, and the eaves of a low house are shortened where they would come down across the doorway. The back wall has no
    door where ``back_door`` is false.
    """
    storeys = tuple(max(h, LEAST_STOREY) for h in house.storeys)
    eaves = house.eave_overhang
    if house.ridge_axis == 'x':
        # the underside of the eaves is the wall's height less the roof's thickness and its fall over the overhang
        slope = math.tan(math.radians(house.pitch))
        eaves = min(eaves, max((sum(storeys) - house.roof_thick - EAVE_CLEAR) / slope, LEAST_EAVE))
    return replace(house, door_ajar=DOOR_AJAR, open_windows=0.0, recess=0.0, storeys=storeys, eave_overhang=eaves,
                   back_door=house.back_door and back_door)


def _aperture(side: str, o: Opening, width: float, depth: float, front: float) -> Aperture:
    if side == 'F':
        lo, hi = o.s0, o.s1
    elif side == 'B':
        lo, hi = width - o.s1, width - o.s0
    elif side == 'R':
        lo, hi = front - o.s1, front - o.s0
    else:
        lo, hi = -depth + o.s0, -depth + o.s1
    return Aperture(side, lo, hi, o.t0, o.t1, o.kind)


def shell_of(spec: BuildingSpec, seed: int, library: MaterialLibrary, back_door: bool = True) -> Shell:
    """The shell of the house ``spec``: its exterior is built at the middle level of detail and its openings recorded.

    A house with a cross wing has the shell of its main block, whose front wall is at ``z = 0``.
    """
    house = interior_house(spec.house, back_door)
    layout = wing_layout(house)
    stream = exterior_stream(spec, seed)
    span: tuple[float, float] | None = None
    proj = 0.0
    if layout is not None:
        proj = house.cross_wing_proj
        house, wing, x0 = layout
        span = (x0, x0 + wing.width)
        stream = stream.child('main')
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
    frame.openings = []
    build_house(frame, house, stream)
    recorded: dict[tuple[str, int], list[Opening]] = {(wall, storey): found for wall, storey, found in frame.openings}
    width, depth = house.width, house.depth
    storeys = []
    base, front = 0.0, 0.0
    for i, height in enumerate(house.storeys):
        front += house.jetty[i] if i < len(house.jetty) else 0.0
        apertures = tuple(_aperture(side, o, width, depth, front) for side in 'FBLR' for o in recorded.get((side, i), []))
        inner = Rect(WALL, -depth + WALL, width - WALL, front - WALL)
        storeys.append(Storey(i, base, base + height, front, inner, apertures))
        base += height
    chimney_z = -depth + depth * 0.45
    if house.chimney == 'side':
        side: str | None = 'R' if stream.child('chim').chance(0.5) else 'L'
    elif house.chimney == 'ridge':
        # the stack is on the ridge; its flue bends to it in the roof space from the nearer side wall
        side = 'L' if house.ridge_axis == 'x' else 'R'
    else:
        side = None
    return Shell(width, depth, tuple(storeys), side, chimney_z, span, proj, not back_door and spec.house.back_door)
