"""Where everything in the cathedral stands: the nave, its two storeys of arcades, the balconies, the apse, the west front and the great doors.

The plan holds numbers and rules and nothing that draws, so the arches, the clearances and the counts are tested without a mesh.
Lengths are metres. The frame is the church's: the origin is on the centre line of the west front at ground level, +z toward the plaza the
doors face, +x to the right of someone facing the doors from the plaza (the south side), y up. The west front's outer face is the plane
``z = 0`` and the church runs back to ``z = -length``, so the altar is at the east end, far down -z.

Across the church, from the centre line: the nave's clear half-width, the arcade wall (piers and the wall above them), the aisle and the
outer wall. Along it: the west wall, then ``bays`` bays of ``bay`` metres between pier centre lines, then the apse. Piers stand at
``pier_z(k)`` for ``k`` from 0 to ``bays``; bay ``k`` lies between piers ``k`` and ``k + 1``.

Each bay carries a lower arcade onto the aisle and an upper arcade onto the balcony; the first ``stair_bays`` bays, at the west end, hold
the stair that climbs to the balcony instead, so their upper arcade is blind.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.heroes.cathedral.arches import SHARP, Arch, Vault, half_circle_angles
from openglcontext_towns.heroes.cathedral.style import Style, style_named

__all__ = ['CathedralPlan', 'Opening', 'Stair', 'Portal', 'Step', 'Tower', 'ROSE_SIDES', 'SEATS_PER_BENCH']

#: The number of points on the outline of a round opening.
ROSE_SIDES = 48
#: The people one balcony bench seats.
SEATS_PER_BENCH = 4


@dataclass(frozen=True)
class Opening:
    """A window or a doorway in a wall: its middle along the wall, its width, the height of its sill, where its arch springs and how far the arch rises.

    ``centre`` and ``width`` are along the wall (``s``), ``sill``, ``spring`` and the crown are heights (``t``). A ``round`` opening is a circle of
    radius ``width / 2`` about ``(centre, spring)``. ``glass`` names the picture drawn on its glass, and ``name`` what a game reads from it.
    """

    name: str
    centre: float
    width: float
    sill: float
    spring: float
    rise: float
    glass: str = ''
    kind: str = 'lancet'
    sharp: float = SHARP

    @property
    def arch(self) -> Arch:
        """The arch over the opening."""
        return Arch(self.centre, self.width, self.spring, self.rise, self.sharp)

    @property
    def head(self) -> float:
        """The height of the crown (the top of the circle of a round opening)."""
        return self.spring + self.width / 2.0 if self.kind == 'round' else self.spring + self.rise

    @property
    def left(self) -> float:
        """The left jamb along the wall."""
        return self.centre - self.width / 2.0

    @property
    def right(self) -> float:
        """The right jamb along the wall."""
        return self.centre + self.width / 2.0

    @property
    def height(self) -> float:
        """The height from sill to crown."""
        return self.head - self.sill

    def outline(self, count: int = 14) -> list[tuple[float, float]]:
        """The closed outline, counter-clockwise seen from the front: the sill left to right, up the right jamb, over the head and down the left."""
        if self.kind == 'round':
            r = self.width / 2.0
            return [(self.centre + r * math.cos(2.0 * math.pi * k / ROSE_SIDES), self.spring + r * math.sin(2.0 * math.pi * k / ROSE_SIDES)) for k in range(ROSE_SIDES)]
        if self.kind == 'rect':
            return [(self.left, self.sill), (self.right, self.sill), (self.right, self.head), (self.left, self.head)]
        points = self.arch.points(count)
        return [(self.left, self.sill), (self.right, self.sill), *reversed(points)]


@dataclass(frozen=True)
class Stair:
    """A straight stair along a wall: ``count`` risers of ``rise`` metres, a tread ``going`` deep, ``width`` wide, its foot at ``z0`` and rising toward -z."""

    x0: float
    x1: float
    z0: float
    count: int
    rise: float
    going: float

    @property
    def width(self) -> float:
        """The clear width of a tread."""
        return self.x1 - self.x0

    @property
    def treads(self) -> int:
        """The number of treads: one fewer than the risers, the floor above being the last."""
        return self.count - 1

    @property
    def total_rise(self) -> float:
        """The height gained."""
        return self.count * self.rise

    @property
    def z_top(self) -> float:
        """Where the last tread ends and the floor above begins."""
        return self.z0 - self.treads * self.going

    @property
    def comfort(self) -> float:
        """Twice the rise plus the going: between 0.6 and 0.7 m is comfortable."""
        return 2.0 * self.rise + self.going

    def tread_top(self, n: int) -> float:
        """The height of tread ``n`` (1 to ``treads``)."""
        return n * self.rise

    def height_at(self, z: float) -> float:
        """The height of the tread under ``z``: 0 before the foot, the floor above at the top."""
        if z >= self.z0:
            return 0.0
        if z <= self.z_top:
            return self.total_rise
        return self.tread_top(int((self.z0 - z) / self.going) + 1)


@dataclass(frozen=True)
class Step:
    """One riser across the church: the ``z`` of its edge and the height of its top. Everything toward -z of the edge stands at that height."""

    z: float
    top: float


@dataclass(frozen=True)
class Portal:
    """The great doors and the portal round them.

    The leaves stand ``leaf_z`` metres behind the west face; the opening is ``width`` wide and ``leaf_height`` high under a lintel, with the
    tympanum between the lintel and the innermost arch. ``orders`` archivolts step outward from the opening, each ``order_width`` wider on
    either side, and ``wicket`` is the small door in the left leaf (as seen from the plaza).
    """

    width: float = 5.4
    leaf_height: float = 8.6
    leaf_z: float = -1.1
    tympanum_rise: float = 3.0
    orders: int = 4
    order_width: float = 0.42
    wicket_width: float = 1.05
    wicket_height: float = 2.15
    leaf_thickness: float = 0.16

    @property
    def leaf_width(self) -> float:
        """Each of the two leaves."""
        return self.width / 2.0

    @property
    def arch(self) -> Arch:
        """The innermost arch, over the tympanum."""
        return Arch(0.0, self.width, self.leaf_height, self.tympanum_rise)

    def order_arch(self, k: int) -> Arch:
        """The archivolt of order ``k`` (0 is the innermost), each wider and a little taller than the one inside."""
        span = self.width + 2.0 * self.order_width * k
        return Arch(0.0, span, self.leaf_height, self.tympanum_rise * span / self.width)

    @property
    def outer(self) -> Arch:
        """The outermost archivolt."""
        return self.order_arch(self.orders)


@dataclass(frozen=True)
class Tower:
    """A west tower: its footprint on the ground and the heights of its stages and spire."""

    x0: float
    x1: float
    z0: float
    z1: float
    belfry: float
    cornice: float
    spire: float
    #: Where the upper stages end along z: they are square on plan, narrower than the base that stands over the aisle's first bay.
    upper_z1: float = -4.8


@dataclass(frozen=True)
class CathedralPlan:
    """The dimensions of the cathedral."""

    # across the church
    nave_half: float = 5.0
    pier: float = 1.0
    aisle: float = 3.0
    wall: float = 0.8
    # along the church
    west_wall: float = 1.6
    bay: float = 5.4
    bays: int = 8
    pier_depth: float = 1.2
    stair_bays: int = 2
    # heights
    lower_spring: float = 3.0
    lower_rise: float = 2.7
    balcony: float = 6.2
    balustrade: float = 1.1
    upper_rise: float = 2.5
    vault_spring: float = 17.0
    vault_rise: float = 6.0
    cornice: float = 24.0
    eaves: float = 13.2
    pitch: float = 47.0
    # the apse
    apse_facets: int = 18
    apse_windows: int = 9
    apse_window_arc: float = 14.0
    apse_sill: float = 3.4
    apse_spring: float = 14.5
    apse_rise: float = 2.2
    apse_drum: float = 17.0
    # the balcony's stair and the sanctuary
    stair_rise: float = 0.2
    stair_going: float = 0.28
    stair_width: float = 1.4
    step_rise: float = 0.18
    walker: float = 0.6
    portal: Portal = Portal()
    #: The name of the architectural style, which :attr:`look` reads (see :mod:`~openglcontext_towns.heroes.cathedral.style`).
    style: str = 'gothic'

    @property
    def look(self) -> Style:
        """The data of the plan's style."""
        return style_named(self.style)

    def picture(self, name: str) -> str:
        """The picture of the window ``name`` in this style."""
        return name + self.look.glass_suffix

    # ------------------------------------------------------------------ across

    @property
    def pier_x(self) -> float:
        """The centre line of the arcade piers."""
        return self.nave_half + self.pier / 2.0

    @property
    def arcade_x(self) -> float:
        """The outer face of the arcade wall: where the aisle begins."""
        return self.nave_half + self.pier

    @property
    def aisle_x(self) -> float:
        """The inner face of the outer wall: where the aisle ends."""
        return self.arcade_x + self.aisle

    @property
    def outer_x(self) -> float:
        """The outer face of the aisle wall."""
        return self.aisle_x + self.wall

    @property
    def buttress_x(self) -> float:
        """How far the buttresses stand out from the centre line."""
        return self.outer_x + 1.2

    @property
    def clerestory_x(self) -> float:
        """The outer face of the clerestory wall, above the aisle roof."""
        return self.arcade_x

    # ------------------------------------------------------------------ along

    def pier_z(self, k: int) -> float:
        """The ``z`` of the centre of pier ``k``, 0 at the west wall."""
        return -(self.west_wall + self.pier_depth / 2.0 + self.bay * k)

    def bay_z(self, k: int) -> float:
        """The ``z`` of the middle of bay ``k``."""
        return (self.pier_z(k) + self.pier_z(k + 1)) / 2.0

    @property
    def arcade_end(self) -> float:
        """The ``z`` of the last pier, where the nave ends and the apse begins."""
        return self.pier_z(self.bays)

    @property
    def apse_radius(self) -> float:
        """The inner radius of the apse: the semicircle runs through the centres of the last piers."""
        return self.pier_x

    @property
    def apse_outer(self) -> float:
        """The outer radius of the apse wall."""
        return self.apse_radius + self.wall

    @property
    def length(self) -> float:
        """The overall length, west face to the outside of the apse."""
        return -(self.arcade_end - self.apse_outer)

    @property
    def aisle_end(self) -> float:
        """The ``z`` of the inner face of the wall that closes each aisle's east end."""
        return self.arcade_end - self.pier_depth / 2.0

    @property
    def inner_length(self) -> float:
        """From the west wall's inner face to the end of the apse."""
        return -(self.arcade_end - self.apse_radius) - self.west_wall

    # ------------------------------------------------------------------ arches and vaults

    @property
    def lower_arch(self) -> Arch:
        """The lower arcade's arch, in bay coordinates (``s = 0`` at the middle of the bay)."""
        return Arch(0.0, self.bay - self.pier_depth, self.lower_spring, self.lower_rise, self.look.sharp)

    @property
    def upper_arch(self) -> Arch:
        """The upper arcade's arch over the balcony."""
        return Arch(0.0, self.bay - self.pier_depth, self.balcony + self.balustrade, self.upper_rise, self.look.sharp)

    @property
    def vault(self) -> Vault:
        """The vault over one bay of the nave."""
        return Vault(2.0 * self.nave_half, self.bay, self.vault_spring, self.vault_rise, self.look.sharp)

    @property
    def crown(self) -> float:
        """The height of the nave's vault at its crown."""
        return self.vault_spring + self.vault_rise

    @property
    def ridge(self) -> float:
        """The height of the nave roof's ridge."""
        return self.cornice + (self.arcade_x + 0.4) * math.tan(math.radians(self.pitch))

    @property
    def aisle_ridge(self) -> float:
        """The height where the aisle roof meets the clerestory wall."""
        return self.eaves + (self.aisle_x + self.wall + 0.35 - self.arcade_x) * 0.55

    # ------------------------------------------------------------------ openings of a bay

    def clerestory_window(self) -> Opening:
        """The tall window in the clerestory wall of every bay."""
        return Opening('clerestory', 0.0, 2.4, 15.8, 19.2, 2.8, glass=self.picture('glass_clerestory'), sharp=self.look.sharp)

    def aisle_window(self) -> Opening:
        """The window in the aisle's outer wall at the lower level."""
        return Opening('aisle-lower', 0.0, 1.4, 1.9, 3.6, 2.0, glass=self.picture('glass_boughs'), sharp=self.look.sharp)

    def gallery_window(self) -> Opening:
        """The window in the aisle's outer wall at the balcony's level."""
        return Opening('aisle-upper', 0.0, 2.0, 7.6, 10.2, 2.1, glass=self.picture('glass_stars'), sharp=self.look.sharp)

    def bay_openings(self, k: int) -> list[Opening]:
        """The openings of the outer aisle wall of bay ``k``: a lower window and a balcony window, with a door in the south wall of the bay that meets the cloister."""
        if k == self.door_bay:
            return [self.gallery_window()]
        return [self.aisle_window(), self.gallery_window()]

    @property
    def door_bay(self) -> int:
        """The bay of the south aisle wall that holds the door to the cloister walk."""
        return 5

    def cloister_door(self) -> Opening:
        """The door from the south aisle to the cloister walk, a small pointed door in the middle of its bay."""
        return Opening('cloister-door', 0.0, 1.6, 0.0, 2.7, 1.1, kind='door', sharp=self.look.sharp)

    # ------------------------------------------------------------------ the apse

    @property
    def apse_centre(self) -> tuple[float, float]:
        """The ``(x, z)`` the apse's semicircle is struck from."""
        return (0.0, self.arcade_end)

    def apse_window_angles(self) -> list[tuple[float, float]]:
        """The angular range of each apse window, from the +x end of the half circle (0) to the -x end (pi), in radians."""
        half = math.radians(self.apse_window_arc) / 2.0
        centres = [(a + b) / 2.0 for a, b in half_circle_angles(self.apse_windows)]
        return [(c - half, c + half) for c in centres]

    def apse_window(self, index: int) -> Opening:
        """The apse window ``index`` as an opening in angle (radians) rather than distance; its sill and head are heights."""
        a, b = self.apse_window_angles()[index]
        centre = (a + b) / 2.0
        names = self.apse_glass()
        return Opening('apse-%d' % index, centre, b - a, self.apse_sill, self.apse_spring, self.apse_rise, glass=names[index], sharp=self.look.sharp)

    def apse_glass(self) -> list[str]:
        """The picture of each apse window: the goddess in the middle and four panels of her legend on either side."""
        legend = ['glass_legend_moon', 'glass_legend_bough', 'glass_legend_deer', 'glass_legend_bow']
        return [self.picture(n) for n in (*legend, 'glass_goddess', *reversed(legend))]

    @property
    def apse_dome(self) -> Arch:
        """The arch the half dome over the apse is cut from, across its diameter."""
        return Arch(0.0, 2.0 * self.apse_radius, self.apse_drum, self.vault_spring + self.vault_rise - self.apse_drum, self.look.sharp)

    # ------------------------------------------------------------------ the west front

    @property
    def rose(self) -> Opening:
        """The round window over the great doors."""
        return Opening('rose', 0.0, 6.0, 0.0, 19.0, 3.0, glass=self.picture('glass_rose_goddess'), kind='round')

    def door_opening(self) -> Opening:
        """The rectangular opening of the doorway in the west wall; the portal's arches are on the outside only."""
        p = self.portal
        return Opening('great-doors', 0.0, p.width, 0.0, p.leaf_height, 0.0, kind='rect')

    @property
    def towers(self) -> tuple[Tower, Tower]:
        """The towers at the west end, over the first bay of each aisle: the north tower (-x) and the south tower (+x)."""
        z1 = self.pier_z(1)
        south = Tower(self.nave_half, self.outer_x, 0.0, z1, 27.0, 35.0, 49.0, -(self.outer_x - self.nave_half))
        north = Tower(-self.outer_x, -self.nave_half, 0.0, z1, 27.0, 35.0, 49.0, -(self.outer_x - self.nave_half))
        return (north, south)

    @property
    def tower_window(self) -> Opening:
        """The lancet in the west face of each tower's lower stage, beside the portal; ``centre`` is the distance from the tower's inner face."""
        return Opening('tower-west', 2.4, 1.6, 5.0, 9.4, 2.4, glass=self.picture('glass_boughs'), sharp=self.look.sharp)

    @property
    def belfry_opening(self) -> Opening:
        """The louvred opening in each face of the belfry, ``centre`` measured along the face from its left end."""
        return Opening('belfry', 2.4, 2.0, 28.0, 31.0, 2.4)

    def portal_statues(self) -> list[tuple[float, float, float, float]]:
        """The jamb figures of the portal as ``(x, y, z, yaw)``: three on each side, standing against the ring faces of the orders, on pedestals a metre up."""
        p = self.portal
        out = []
        for side in (-1.0, 1.0):
            for k in (1, 2, 3):
                x = side * (p.width / 2.0 + p.order_width * (k + 0.5))
                z = -0.22 * (4 - k) + 0.12
                out.append((x, 1.0, z, 0.0))
        return out

    # ------------------------------------------------------------------ the balcony

    @property
    def balcony_bays(self) -> list[int]:
        """The bays whose upper arcade opens onto a balcony."""
        return list(range(self.stair_bays, self.bays))

    @property
    def stair(self) -> Stair:
        """The stair on each side, climbing along the outer wall from the west wall to the balcony."""
        count = round(self.balcony / self.stair_rise)
        return Stair(self.aisle_x - self.stair_width, self.aisle_x, -self.west_wall - 0.4, count, self.balcony / count, self.stair_going)

    @property
    def balcony_z0(self) -> float:
        """The ``z`` where the balcony floor begins at its west end, the west face of the first pier that has a balcony."""
        return self.pier_z(self.stair_bays) + self.pier_depth / 2.0

    @property
    def stair_ceiling(self) -> float:
        """The height of the flat ceiling over the aisle in the stair bays."""
        return self.eaves - 0.6

    @property
    def balcony_z1(self) -> float:
        """The ``z`` where the balcony floor ends, east end."""
        return self.aisle_end

    def balcony_rows(self) -> tuple[tuple[float, float], ...]:
        """The ``(x_front, x_back)`` of the two rows of seats on the balcony, measured from the nave."""
        return ((5.35, 5.95), (6.75, 7.35))

    @property
    def balcony_walk(self) -> tuple[float, float]:
        """The clear ``(x0, x1)`` of the balcony walkway behind the seats."""
        return (self.balcony_rows()[1][1] + 0.05, self.aisle_x)

    # ------------------------------------------------------------------ the sanctuary

    def steps(self) -> list[Step]:
        """The risers from the nave to the altar: three across the church at the choir, two more across the apse."""
        rise = self.step_rise
        z = self.pier_z(self.bays - 2)
        out = [Step(z - k * 0.3, (k + 1) * rise) for k in range(3)]
        z_altar = self.arcade_end + 0.9
        out += [Step(z_altar - k * 0.3, (4 + k) * rise) for k in range(2)]
        return out

    def floor_at(self, z: float) -> float:
        """The height of the floor along the centre line at ``z``."""
        top = 0.0
        for step in self.steps():
            if z <= step.z:
                top = step.top
        return top

    @property
    def altar_floor(self) -> float:
        """The height of the floor the altar stands on."""
        return self.steps()[-1].top

    @property
    def altar_z(self) -> float:
        """The ``z`` of the altar table's centre."""
        return self.arcade_end - 2.3

    @property
    def statue_z(self) -> float:
        """The ``z`` of the great statue, before the central apse window."""
        return self.arcade_end - 4.2

    @property
    def rail_z(self) -> float:
        """The ``z`` of the communion rail, a step out from the choir's first riser."""
        return self.steps()[0].z + 0.7

    # ------------------------------------------------------------------ the doors that open

    def door_bay_z(self) -> float:
        """The ``z`` of the middle of the bay that holds the cloister door."""
        return self.bay_z(self.door_bay)

    @property
    def clear_nave(self) -> float:
        """The width of the nave floor between the piers: the processional runs down its middle."""
        return 2.0 * self.nave_half

    # ------------------------------------------------------------------ queries a test or an application asks

    def balcony_seats(self) -> int:
        """How many people the balconies seat: ``SEATS_PER_BENCH`` to a bench, one bench to a row in each bay, both sides."""
        return 2 * len(self.balcony_bays) * len(self.balcony_rows()) * SEATS_PER_BENCH

    def main_floor_seats(self) -> int:
        """How many seats stand on the main floor: none, the congregation stands or kneels."""
        return 0

    def pier_blocks(self) -> list[tuple[float, float, float, float]]:
        """The footprint ``(x0, x1, z0, z1)`` of every pier, both sides, 0 to ``bays``."""
        out = []
        for k in range(self.bays + 1):
            z = self.pier_z(k)
            for sign in (-1.0, 1.0):
                x0, x1 = sorted((sign * self.nave_half, sign * self.arcade_x))
                out.append((x0, x1, z - self.pier_depth / 2.0, z + self.pier_depth / 2.0))
        return out
