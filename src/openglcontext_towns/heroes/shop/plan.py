"""Where everything in the magic shop stands: the shell of a narrow street building, its three levels, the stair between them and the places the furnishings go.

The plan holds numbers and layout rules and nothing that draws, so the clearances, the stair and the walking routes are tested
without a mesh. Lengths are metres. The frame is the building's: the origin is on the street frontage's centre line at ground
level, +z toward the street, +x to the right of someone facing the door from the street, y up. The ground floor's front wall
stands on the line ``z = 0``; the building runs back to ``z = -depth``. Each upper storey overhangs the one below at the front.

Levels are numbered 0 (the shop and the storeroom), 1 (the workshop, the top habitable floor) and 2 (the attic in the roof).
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openglcontext_towns.heroes.shop.cellar_plan import CellarPlan

__all__ = ['ShopPlan', 'Room', 'Opening', 'Block', 'Lantern', 'Lane', 'Bookcase', 'Drape', 'Hint', 'StairPlan', 'Ladder', 'HINTS', 'LEVEL_NAMES']

#: What each level holds.
LEVEL_NAMES = ('ground floor', 'workshop', 'attic')

#: Opening kinds. A ``slit`` is a barred light too small and too high to be walked up to.
KINDS = ('door', 'window', 'slit', 'hatch')


@dataclass(frozen=True)
class Room:
    """A named rectangle of floor: ``x0 < x1`` and ``z0 < z1`` in the building's frame, the height of its floor and its clear height to the beams."""

    name: str
    level: int
    x0: float
    x1: float
    z0: float
    z1: float
    floor: float
    height: float

    @property
    def width(self) -> float:
        """The extent along x."""
        return self.x1 - self.x0

    @property
    def depth(self) -> float:
        """The extent along z."""
        return self.z1 - self.z0

    @property
    def centre(self) -> tuple[float, float]:
        """The ``(x, z)`` of the middle."""
        return ((self.x0 + self.x1) / 2.0, (self.z0 + self.z1) / 2.0)

    def contains(self, x: float, z: float, margin: float = 0.0) -> bool:
        """Whether ``(x, z)`` is inside the room, ``margin`` metres from every edge."""
        return self.x0 + margin <= x <= self.x1 - margin and self.z0 + margin <= z <= self.z1 - margin


@dataclass(frozen=True)
class Block:
    """Something fixed that stands on a floor: a footprint ``x0 < x1``, ``z0 < z1`` and the heights of its underside and top."""

    name: str
    level: int
    x0: float
    x1: float
    z0: float
    z1: float
    y0: float = 0.0
    y1: float = 2.0

    def overlaps(self, other: Block, gap: float = 0.0) -> bool:
        """Whether the two footprints come within ``gap`` metres of each other."""
        return (self.x0 - gap < other.x1 and other.x0 - gap < self.x1 and self.z0 - gap < other.z1 and other.z0 - gap < self.z1)

    def near(self, x: float, z: float, radius: float) -> bool:
        """Whether a disc of ``radius`` metres at ``(x, z)`` touches the footprint."""
        cx, cz = min(max(x, self.x0), self.x1), min(max(z, self.z0), self.z1)
        return math.hypot(x - cx, z - cz) < radius


@dataclass(frozen=True)
class Opening:
    """A door, window, slit or hatch: the wall it is cut in, its centre along that wall, its width, and the heights of its sill and head (absolute, from the ground).

    ``wall`` is ``'front'``, ``'rear'`` or ``'partition'`` (walls along x, the opening's ``centre`` is an x) or ``'floor'`` (a hatch in a floor,
    ``centre`` is its x and ``z`` its middle). The party walls ``'left'`` and ``'right'`` never carry one.
    """

    name: str
    wall: str
    kind: str
    level: int
    centre: float
    width: float
    sill: float
    head: float
    z: float = 0.0

    @property
    def height(self) -> float:
        """The height of the opening."""
        return self.head - self.sill

    @property
    def x0(self) -> float:
        """The left jamb."""
        return self.centre - self.width / 2.0

    @property
    def x1(self) -> float:
        """The right jamb."""
        return self.centre + self.width / 2.0


@dataclass(frozen=True)
class Lantern:
    """A magic lantern or a fire: its place, colour (linear RGB), intensity in candela and the range of its light in metres."""

    name: str
    level: int
    x: float
    y: float
    z: float
    colour: tuple[float, float, float]
    intensity: float
    range: float
    #: The length of chain above a hung lantern's cap, 0 where it stands on something.
    hang: float = 0.0


@dataclass(frozen=True)
class Lane:
    """A way kept clear of furnishing: a polyline of ``(x, z)`` points and its width. A walker 0.6 m wide goes along it."""

    name: str
    level: int
    points: tuple[tuple[float, float], ...]
    width: float = 0.7

    def segments(self) -> Iterator[tuple[tuple[float, float], tuple[float, float]]]:
        """The straight runs of the lane."""
        return zip(self.points, self.points[1:])

    def touches(self, block: Block) -> bool:
        """Whether the lane's band comes within its half width of ``block``'s footprint."""
        for (ax, az), (bx, bz) in self.segments():
            steps = max(2, int(math.hypot(bx - ax, bz - az) / 0.05))
            for k in range(steps + 1):
                t = k / steps
                if block.near(ax + (bx - ax) * t, az + (bz - az) * t, self.width / 2.0):
                    return True
        return False


@dataclass(frozen=True)
class Bookcase:
    """A bookcase against an outer wall: its wall, the ``(x, z)`` of its middle, its width along the wall, its depth into the room and height; ``yaw`` turns +z (its front) about +y."""

    name: str
    wall: str
    x: float
    z: float
    width: float
    depth: float
    height: float
    yaw: float

    def block(self, level: int = 1) -> Block:
        """The footprint on the floor."""
        along_x = self.wall in ('front', 'rear')
        hx, hz = (self.width / 2.0, self.depth / 2.0) if along_x else (self.depth / 2.0, self.width / 2.0)
        return Block(self.name, level, self.x - hx, self.x + hx, self.z - hz, self.z + hz, 0.0, self.height)


@dataclass(frozen=True)
class Drape:
    """The velvet drapes of a window: the window's name, the height of the pole, how wide they are drawn across, and the cloth. Each is built in a drawn and an open state."""

    window: str
    x: float
    z: float
    pole: float
    span: float
    cloth: str


@dataclass(frozen=True)
class Hint:
    """A sign of the shopkeeper's other work: a short name, where it is, and what it is."""

    name: str
    where: str
    what: str


@dataclass(frozen=True)
class StairPlan:
    """The steep stair from the storeroom to the workshop, along the right party wall.

    It rises toward the rear. ``risers`` steps of ``rise`` metres each, ``risers - 1`` treads of depth ``going`` between the foot and the
    workshop floor, which is the last riser's top. The first tread begins at ``foot`` and the last ends at ``top``.
    """

    x0: float
    x1: float
    foot: float
    risers: int
    going: float
    total_rise: float

    @property
    def rise(self) -> float:
        """The height of one riser."""
        return self.total_rise / self.risers

    @property
    def treads(self) -> int:
        """The number of treads: one fewer than the risers, the floor above being the last."""
        return self.risers - 1

    @property
    def top(self) -> float:
        """The ``z`` where the last tread ends and the workshop floor begins."""
        return self.foot - self.treads * self.going

    @property
    def run(self) -> float:
        """The horizontal length of the stair."""
        return self.treads * self.going

    @property
    def width(self) -> float:
        """The clear width of a tread."""
        return self.x1 - self.x0

    @property
    def angle(self) -> float:
        """The pitch of the stair, degrees."""
        return math.degrees(math.atan2(self.rise, self.going))

    def tread_top(self, n: int) -> float:
        """The height of tread ``n`` (1 to ``treads``) above the storeroom floor."""
        return n * self.rise

    def tread_z(self, n: int) -> tuple[float, float]:
        """The ``z`` where tread ``n`` begins (nearer the foot) and where it ends."""
        return (self.foot - (n - 1) * self.going, self.foot - n * self.going)

    def height_at(self, z: float) -> float:
        """The height of the tread surface at ``z``: 0 before the foot, the floor above at the top."""
        if z >= self.foot:
            return 0.0
        if z <= self.top:
            return self.total_rise
        return self.tread_top(int((self.foot - z) / self.going) + 1)


@dataclass(frozen=True)
class Ladder:
    """The ladder-stair to the attic: two stringers and flat steps, climbing toward the street (+z).

    ``x`` is its centre line and ``width`` the span of its stringers' outer faces. The stringers stand on the workshop floor ``y0`` at
    ``foot`` and meet the attic floor ``y1`` at ``top``. A walker climbs it by walking into it, each of its ``steps`` risers lower than
    the walker's step height.
    """

    x: float
    width: float
    foot: float
    top: float
    y0: float
    y1: float
    steps: int

    @property
    def rise(self) -> float:
        """The height of one step."""
        return (self.y1 - self.y0) / self.steps

    @property
    def angle(self) -> float:
        """The pitch of the ladder, degrees."""
        return math.degrees(math.atan2(self.y1 - self.y0, self.top - self.foot))

    def z_at(self, y: float) -> float:
        """The ``z`` of the line through the steps' edges at the height ``y``."""
        return self.foot + (self.top - self.foot) * (y - self.y0) / (self.y1 - self.y0)


#: Everything that shows the shopkeeper's other work. The first column is the name the document's nodes and the tests use.
HINTS: tuple[Hint, ...] = (
    Hint('lintel-sigil', 'front, the foliage band of the door lintel', 'a small sigil among the carved leaves, the same ward as on the door, repeated over the storeroom door inside'),
    Hint('stained-drain', 'street, the grate in front of the step', 'the grate and the stones round it are stained dark'),
    Hint('blackened-glass', 'front, the workshop windows', 'the glass is blackened from inside and a violet glow seeps at its edges at night'),
    Hint('scorched-pot', 'roof, the chimney', 'the pot is scorched and its mouth glows faintly green at night'),
    Hint('scraped-hatch', 'street, the cellar hatch in the paving', 'the iron is new and bright, and the stone at its lip is scraped by something dragged'),
    Hint('eaves-crows', 'ridge, eaves and gutter', 'crows sit on the ridge and the eave, and bones lie in the left gutter'),
    Hint('barred-inside', 'workshop windows', 'iron bars on the inside of the glass, none outside'),
    Hint('odd-ashlar', 'front, left of the window', 'one ashlar is cut with a different hand\'s mark'),
    Hint('worn-step', 'the door step', 'the wear on the step runs toward the storeroom door, not the counter'),
    Hint('eye-knocker', 'the front door', 'the knocker is an eye with a glowing green iris, set in the sigil at head height'),
    Hint('wrong-candles', 'the mantel and the shelves', 'some candles burn green and violet, and their wax is not wax'),
    Hint('second-hand', 'the shelves of the shop, second bay', 'one jar is labelled in a tall angular hand that is not the shopkeeper\'s (item jar_odd)'),
    Hint('skin-book', 'the shop shelves, among the books for sale', 'one tome is bound in something that is not leather'),
    Hint('scorched-rug', 'the shop floor before the counter', 'a rug lies over a scorched ring'),
    Hint('stained-stair', 'the storeroom stair', 'the treads are polished along a path and stained dark at the foot'),
    Hint('iron-chest', 'the storeroom, the rear corner', 'a locked iron-bound chest with a second lock'),
    Hint('new-padlock', 'the storeroom floor', 'the cellar trapdoor has a new padlock on an old hasp'),
    Hint('two-columns', 'the counter', 'the ledger keeps two columns of figures, one in ink that is not ink'),
)


@dataclass(frozen=True)
class ShopPlan:
    """The dimensions and layout of the magic shop."""

    #: The building's footprint: the width along x, the depth back from the front wall, and the thickness of the party walls, the rear wall, the front wall's stone and the partition.
    width: float = 7.0
    depth: float = 11.5
    party: float = 0.5
    rear: float = 0.5
    front_stone: float = 0.6
    partition: float = 0.3
    #: The first floor's front wall and the attic gable's: how far each overhangs, and how thick the timber walls are.
    jetty: float = 0.45
    gable_jetty: float = 0.4
    timber: float = 0.25
    #: Heights: the underside of the ground floor's beams, the workshop's floor, the underside of its beams, the attic floor, the wall plate and the roof's pitch in degrees.
    ground_clear: float = 2.9
    workshop_floor: float = 3.3
    workshop_clear: float = 2.8
    attic_floor: float = 6.3
    plate: float = 6.5
    pitch: float = 48.0
    #: The roof's overhang at the eaves and over the gable, and the street paving's depth.
    eave_over: float = 0.35
    gable_over: float = 0.45
    street: float = 2.0
    #: The stair's treads: the number of risers and the depth of a tread.
    risers: int = 17
    going: float = 0.24
    #: The width of the person who walks the building, for the clearances.
    walker: float = 0.6

    # ------------------------------------------------------------------ the shell

    @property
    def x_left(self) -> float:
        """The outer face of the left party wall."""
        return -self.width / 2.0

    @property
    def x_right(self) -> float:
        """The outer face of the right party wall."""
        return self.width / 2.0

    @property
    def inner_left(self) -> float:
        """The left party wall's room face."""
        return self.x_left + self.party

    @property
    def inner_right(self) -> float:
        """The right party wall's room face."""
        return self.x_right - self.party

    @property
    def z_rear(self) -> float:
        """The outer face of the rear wall."""
        return -self.depth

    @property
    def inner_rear(self) -> float:
        """The rear wall's room face."""
        return self.z_rear + self.rear

    def front_plane(self, level: int) -> float:
        """The ``z`` of the outer face of the front wall at ``level``: the stone's, the first storey's jetty and the gable's."""
        return (0.0, self.jetty, self.jetty + self.gable_jetty)[level]

    def front_inner(self, level: int) -> float:
        """The ``z`` of the front wall's room face at ``level``."""
        return self.front_plane(level) - (self.front_stone if level == 0 else self.timber)

    @property
    def eaves(self) -> float:
        """The height of the eaves' edge, the wall plate."""
        return self.plate

    @property
    def ridge(self) -> float:
        """The height of the ridge over the building's width."""
        return self.plate + (self.width / 2.0) * math.tan(math.radians(self.pitch))

    def roof_height(self, x: float) -> float:
        """The height of the roof's underside at ``x`` over the attic, the rafters' line."""
        return self.plate + max(0.0, self.width / 2.0 - abs(x)) * math.tan(math.radians(self.pitch)) - 0.12

    def footprint(self, level: int = 0) -> Room:
        """The whole building at ``level`` as a rectangle, outside the walls; the front is the level's overhang."""
        return Room('footprint', level, self.x_left, self.x_right, self.z_rear, self.front_plane(level), 0.0, self.plate)

    # ------------------------------------------------------------------ rooms

    @property
    def partition_z(self) -> tuple[float, float]:
        """The ``z`` of the partition's two faces: the shop side (nearer the street) and the storeroom side."""
        z = self.shop_back
        return (z, z - self.partition)

    @property
    def shop_back(self) -> float:
        """The ``z`` of the shop's back wall, the face of the partition the shelves stand against."""
        return -5.3

    def rooms(self) -> dict[str, Room]:
        """The named rectangles of the building, in the building's frame."""
        xl, xr = self.inner_left, self.inner_right
        shop = Room('shop', 0, xl, xr, self.shop_back, -self.front_stone, 0.0, self.ground_clear)
        store = Room('storeroom', 0, xl, xr, self.inner_rear, self.partition_z[1], 0.0, self.ground_clear)
        up = Room('workshop', 1, xl, xr, self.inner_rear, self.front_inner(1), self.workshop_floor, self.workshop_clear)
        stair = self.stair
        attic = Room('attic', 2, xl, xr, self.inner_rear, self.front_inner(2), self.attic_floor, self.ridge - self.attic_floor)
        street = Room('street', 0, self.x_left - 1.0, self.x_right + 1.0, 0.0, self.street, 0.0, 6.0)
        bed = Room('bed-corner', 1, xl, xl + 2.3, self.inner_rear, self.inner_rear + 2.8, self.workshop_floor, self.workshop_clear)
        circle = Room('summoning-circle', 1, self.circle[0] - self.circle[2], self.circle[0] + self.circle[2],
                      self.circle[1] - self.circle[2], self.circle[1] + self.circle[2], self.workshop_floor, self.workshop_clear)
        run = Room('stair', 0, stair.x0, stair.x1, stair.top, stair.foot, 0.0, self.ground_clear)
        hole = Room('stairwell', 1, *self.stairwell, self.workshop_floor, self.workshop_clear)
        landing = Room('landing', 1, stair.x0 - 0.1, stair.x1, self.inner_rear, stair.top, self.workshop_floor, self.workshop_clear)
        hatch = self.hatches['attic']
        return {r.name: r for r in (shop, store, up, attic, street, bed, circle, run, hole, landing, Room('attic-hatch', 1, *hatch, self.workshop_floor, self.workshop_clear))}

    @property
    def stair(self) -> StairPlan:
        """The stair along the right party wall, rising toward the rear."""
        return StairPlan(self.inner_right - 0.9, self.inner_right, -6.4, self.risers, self.going, self.workshop_floor)

    @property
    def stairwell(self) -> tuple[float, float, float, float]:
        """``(x0, x1, z0, z1)`` of the opening in the workshop floor over the stair: from the last tread's end to where a walker has 2 m clear under the joists."""
        stair = self.stair
        floor_under = self.workshop_floor - 0.3
        n = int((floor_under - 2.0) / stair.rise)
        return (stair.x0 - 0.1, stair.x1, stair.top, stair.tread_z(n + 1)[0])

    @property
    def hatches(self) -> dict[str, tuple[float, float, float, float]]:
        """The openings in floors: the attic's, in the workshop's ceiling, and the cellar's, the stairwell in the storeroom's floor, as ``(x0, x1, z0, z1)``.

        The attic's is 0.9 m wide and 2.1 m long, long enough for a walker's whole body to pass the ceiling while climbing, and inboard of
        the right wall to where the roof leaves more than 2 m over the attic floor. The cellar's is 0.9 m wide and 2.4 m long in the aisle between the left wall's shelving and the first island; the stair goes down it toward the rear wall.
        """
        return {'attic': (1.12, 2.02, -3.75, -1.65), 'cellar': (-2.5, -1.6, -9.5, -7.1)}

    @property
    def ladder(self) -> Ladder:
        """The ladder from the workshop to the attic, in the attic's hatch, its foot toward the rear, pitched at 56 degrees."""
        x0, x1, _z0, z1 = self.hatches['attic']
        return Ladder((x0 + x1) / 2.0, x1 - x0 - 0.04, z1 - 2.13, z1 - 0.13, self.workshop_floor, self.attic_floor, 12)

    @property
    def circle(self) -> tuple[float, float, float]:
        """The summoning circle on the workshop floor: ``(x, z, radius)``."""
        return (-0.3, -5.6, 1.5)

    @property
    def fire_z(self) -> float:
        """The ``z`` of the fireplaces' centre line, in the left party wall: the shop's below and the workshop's above share the stack."""
        return -3.85

    @property
    def breast(self) -> tuple[float, float, float, float]:
        """``(x0, x1, z0, z1)`` of the chimney breast: the stack stands in the left party wall and projects into the room."""
        return (self.inner_left, self.inner_left + 0.6, self.fire_z - 0.95, self.fire_z + 0.95)

    @property
    def firebox(self) -> tuple[float, float, float, float]:
        """``(z0, z1, height, depth)`` of the firebox cut into the stack: 1.0 m across, 1.12 m high and 0.45 m deep into the party wall."""
        return (self.fire_z - 0.5, self.fire_z + 0.5, 1.12, 0.45)

    @property
    def hearth(self) -> tuple[float, float, float, float, float]:
        """``(x0, x1, z0, z1, rise)`` of the flagstone apron before the fire: 0.95 m out from the breast's face and 0.3 m wider than the firebox on each side, ``rise`` above the floor."""
        z0, z1, _height, _depth = self.firebox
        return (self.inner_left, self.breast[1] + 0.95, z0 - 0.3, z1 + 0.3, 0.04)

    @property
    def chimney(self) -> tuple[float, float, float]:
        """The ``(x, z, size)`` of the stack where it leaves the roof, a square size across, on the left slope."""
        return (self.inner_left - 0.05 + 0.45, self.fire_z, 1.1)

    # ------------------------------------------------------------------ openings

    def openings(self) -> list[Opening]:
        """Every door, window, slit and hatch, with its place in its wall."""
        w1 = self.workshop_floor
        out = [
            Opening('front-door', 'front', 'door', 0, 1.2, 1.3, 0.0, 2.35),
            Opening('shop-window', 'front', 'window', 0, -1.55, 1.7, 0.95, 2.15),
            Opening('storeroom-door', 'partition', 'door', 0, -1.9, 0.95, 0.0, 2.1),
            Opening('storeroom-slit', 'rear', 'slit', 0, 0.4, 0.3, 2.1, 2.7),
            Opening('cellar-hatch', 'floor', 'hatch', 0, (self.hatches['cellar'][0] + self.hatches['cellar'][1]) / 2.0, self.hatches['cellar'][1] - self.hatches['cellar'][0], 0.0, 0.0,
                    z=(self.hatches['cellar'][2] + self.hatches['cellar'][3]) / 2.0),
            Opening('attic-hatch', 'floor', 'hatch', 1, (self.hatches['attic'][0] + self.hatches['attic'][1]) / 2.0, self.hatches['attic'][1] - self.hatches['attic'][0],
                    self.attic_floor, self.attic_floor, z=(self.hatches['attic'][2] + self.hatches['attic'][3]) / 2.0),
            Opening('attic-window', 'front', 'window', 2, 0.0, 0.9, self.attic_floor + 0.8, self.attic_floor + 2.2),
            Opening('rear-window', 'rear', 'window', 1, 0.0, 1.1, w1 + 0.9, w1 + 2.1),
        ]
        for k, x in enumerate((-2.0, 0.0, 2.0)):
            out.append(Opening('workshop-window-%d' % (k + 1), 'front', 'window', 1, x, 1.0, w1 + 0.9, w1 + 2.1))
        return out

    def opening(self, name: str) -> Opening:
        """The opening called ``name``."""
        return next(o for o in self.openings() if o.name == name)

    def windows(self, level: int | None = None) -> list[Opening]:
        """The windows a person can walk up to, at ``level`` or all of them."""
        return [o for o in self.openings() if o.kind == 'window' and (level is None or o.level == level)]

    def wall_z(self, opening: Opening) -> float:
        """The ``z`` of the outer face of the wall ``opening`` is cut in."""
        if opening.wall == 'front':
            return self.front_plane(opening.level)
        if opening.wall == 'rear':
            return self.z_rear
        if opening.wall == 'partition':
            return self.partition_z[0]
        return opening.z

    def reach_point(self, opening: Opening, depth: float = 0.75) -> tuple[float, float]:
        """The ``(x, z)`` on the floor a walker stands on to reach ``opening``, ``depth`` into the room from its room face."""
        if opening.wall == 'front':
            return (opening.centre, self.front_inner(opening.level) - depth)
        if opening.wall == 'rear':
            return (opening.centre, self.inner_rear + depth)
        if opening.wall == 'partition':
            return (opening.centre, self.partition_z[0] + depth)
        return (opening.centre, opening.z)

    def door_points(self, opening: Opening) -> tuple[tuple[float, float], tuple[float, float]]:
        """The ``(x, z)`` on each side of a door, ``0.5`` m from its leaf: nearer the street first."""
        if opening.wall == 'front':
            return ((opening.centre, 0.5), (opening.centre, self.front_inner(0) - 0.5))
        z0, z1 = self.partition_z
        return ((opening.centre, z0 + 0.5), (opening.centre, z1 - 0.5))

    # ------------------------------------------------------------------ fixed fittings

    @property
    def counter(self) -> Block:
        """The shop counter, across the room from the chimney breast to the gap at the right-hand wall."""
        return Block('counter', 0, self.inner_left + 0.7, 1.9, -3.0, -2.35, 0.0, 1.0)

    @property
    def counter_gap(self) -> tuple[float, float]:
        """The ``x`` range between the counter's end and the right wall: the keeper's way through, with a hinged flap."""
        return (self.counter.x1, self.inner_right)

    @property
    def shop_shelf_run(self) -> tuple[float, float]:
        """The ``x`` range of the shelves on the shop's back wall: three bays of ``shelf_bay`` from the right wall toward the door, which stands beside the fire, leaving 0.75 m of wall between its jamb and the first bay."""
        return (self.inner_right - self.shelf_bays * self.shelf_bay, self.inner_right)

    @property
    def shelf_bays(self) -> int:
        """How many bays of shelves the shop's back wall holds."""
        return 3

    @property
    def shelf_bay(self) -> float:
        """The width of one bay of the shop's shelves."""
        return 1.225

    @property
    def shelf_depth(self) -> float:
        """How far the shop shelves project into the room."""
        return 0.4

    def shop_shelf_heights(self) -> tuple[float, ...]:
        """The heights of the boards of the shop's shelves, from the floor: six, the top within reach of a ladder."""
        return (0.25, 0.7, 1.15, 1.6, 2.05, 2.5)

    def store_shelf_heights(self) -> tuple[float, ...]:
        """The heights of the boards of the storeroom's shelving: four, heavy planks on posts."""
        return (0.15, 0.85, 1.55, 2.2)

    def blocks(self, level: int) -> list[Block]:
        """The fixed things on the floor of ``level`` a walker goes round."""
        xl, xr = self.inner_left, self.inner_right
        if level == 0:
            sx0, sx1 = self.shop_shelf_run
            stair = self.stair
            out = [
                self.counter,
                Block('chimney-breast', 0, *self.breast[:2], *self.breast[2:], 0.0, self.ground_clear),
                Block('shop-shelves', 0, sx0, sx1, self.shop_back, self.shop_back + self.shelf_depth, 0.0, 2.6),
                Block('curiosity-cabinet', 0, xr - 0.45, xr, -2.3, -0.9, 0.0, 2.0),
                Block('stair', 0, stair.x0, stair.x1, stair.top, stair.foot, 0.0, self.workshop_floor),
                Block('stair-screen', 0, stair.x0 - 0.1, stair.x0, stair.top, stair.foot - 0.5, 0.0, 1.1),
                Block('wall-shelves', 0, xl, xl + 0.45, -9.9, -6.9, 0.0, 2.5),
                Block('rear-shelves', 0, -2.0, 2.0, self.inner_rear, self.inner_rear + 0.45, 0.0, 2.5),
                Block('island-1', 0, -1.5, -0.7, -9.5, -6.5, 0.0, 2.4),
                Block('island-2', 0, 0.25, 1.05, -9.5, -6.5, 0.0, 2.4),
                Block('chest', 0, xl, xl + 0.9, self.inner_rear, self.inner_rear + 0.55, 0.0, 0.7),
                Block('barrow', 0, 0.6, 1.9, -10.3, -9.7, 0.0, 0.6),
                Block('ladder', 0, xl, xl + 0.25, -6.85, -6.35, 0.0, 2.5),
                Block('cellar-stairwell', 0, *self.hatches['cellar'], -2.5, 0.0),
                Block('salt-barrel', 0, xl, xl + 0.62, -6.31, -5.69, 0.0, 0.9),
                Block('staff-barrel', 0, -2.11, -1.69, -10.36, -9.94, 0.0, 0.55),
                Block('vitrine', 0, xr - 0.6, xr - 0.1, -10.95, -10.45, 0.0, 1.3),
            ]
            return out
        if level == 1:
            bx0, bx1, bz0, bz1 = self.breast
            hx0, hx1, hz0, hz1 = self.stairwell
            bed = self.rooms()['bed-corner']
            out = [Block('chimney-breast', 1, bx0, bx1, bz0, bz1, self.workshop_floor, self.workshop_floor + self.workshop_clear),
                   Block('stairwell', 1, hx0, hx1, hz0, hz1, self.workshop_floor, self.workshop_floor + 1.0),
                   Block('bed-corner', 1, bed.x0, bed.x1, bed.z0, bed.z1, self.workshop_floor, self.workshop_floor + 1.0),
                   Block('attic-ladder', 1, self.ladder.x - self.ladder.width / 2.0, self.ladder.x + self.ladder.width / 2.0, self.ladder.foot, self.ladder.top,
                         self.workshop_floor, self.attic_floor)]
            out += [bc.block(1) for bc in self.bookcases()]
            return out
        return []

    def stair_headroom(self) -> list[float]:
        """The clear height over each tread's front edge, to the underside of whatever is above it: the workshop's joists where there is floor, the beams' bottom where there is the hole."""
        stair = self.stair
        hx0, hx1, hz0, hz1 = self.stairwell
        joists = self.workshop_floor - 0.3
        out = []
        for n in range(1, stair.treads + 1):
            z0, z1 = stair.tread_z(n)
            under_floor = not (hz0 <= (z0 + z1) / 2.0 <= hz1)
            above = joists if under_floor else self.workshop_floor + self.workshop_clear
            out.append(above - stair.tread_top(n))
        return out

    # ------------------------------------------------------------------ the workshop

    @property
    def workshop_exit(self) -> tuple[float, float]:
        """The ``(x, z)`` where a walker leaves the stair's top landing onto the workshop floor."""
        stair = self.stair
        return (stair.x0 - 0.55, (self.inner_rear + stair.top) / 2.0)

    def lanes(self) -> list[Lane]:
        """The ways kept clear in the workshop, each from the stair's exit: furnishing stays off them.

        The spine runs from the stair toward the front windows, bearing left past the attic ladder.
        """
        ex, ez = self.workshop_exit
        spine = (ex, ez + 0.5)
        ladder = self.ladder
        past = self.hatches['attic'][0] - 0.57
        bend = ladder.foot - 0.77
        route = ((ex, -9.9), (ex, bend), (past, ladder.foot), (past, -0.9))
        w1 = self.windows(1)
        lanes = [
            Lane('spine', 1, ((ex, ez), spine, *route)),
            Lane('circle', 1, ((ex, -6.3), (self.circle[0] + self.circle[2] - 0.3, -6.0))),
            Lane('bed', 1, ((ex, -9.0), (self.rooms()['bed-corner'].x1 + 0.4, -9.0))),
            Lane('fire', 1, ((past, -3.5), (self.breast[1] + 0.5, -3.5))),
            Lane('attic', 1, ((ex, bend), (ladder.x, ladder.foot - 0.4))),
            Lane('rear-window', 1, ((ex, -10.0), (0.0, -10.0))),
        ]
        front = [self.reach_point(o, 0.8) for o in w1 if o.wall == 'front']
        lanes.append(Lane('front-windows', 1, ((past, front[0][1]), *[(x, z) for x, z in sorted(front, reverse=True)])))
        return lanes

    def bookcases(self) -> list[Bookcase]:
        """The bookcases lining the outer walls of the workshop: tall between and beside the windows, low under them, none where a window, the stair, the ladder or the chimney breast is."""
        out: list[Bookcase] = []
        xl, xr = self.inner_left, self.inner_right
        depth, tall, low = 0.4, 2.3, 0.85
        fr = self.front_inner(1)

        def along(wall: str, a: float, b: float, height: float, prefix: str) -> None:
            count = max(1, round((b - a) / 1.0))
            step = (b - a) / count
            for k in range(count):
                c = a + (k + 0.5) * step
                if wall == 'left':
                    out.append(Bookcase('%s-%d' % (prefix, k), wall, xl + depth / 2.0, c, step - 0.03, depth, height, math.radians(90.0)))
                elif wall == 'right':
                    out.append(Bookcase('%s-%d' % (prefix, k), wall, xr - depth / 2.0, c, step - 0.03, depth, height, math.radians(-90.0)))
                elif wall == 'rear':
                    out.append(Bookcase('%s-%d' % (prefix, k), wall, c, self.inner_rear + depth / 2.0, step - 0.03, depth, height, 0.0))
                else:
                    out.append(Bookcase('%s-%d' % (prefix, k), wall, c, fr - depth / 2.0, step - 0.03, depth, height, math.radians(180.0)))

        bz0 = self.breast[2]
        bed = self.rooms()['bed-corner']
        along('left', bed.z1 + 0.1, bz0 - 0.1, tall, 'left-back')
        along('left', self.breast[3] + 0.1, fr - depth - 0.1, tall, 'left-front')
        hx0, hx1, hz0, hz1 = self.stairwell
        along('right', hz1 + 0.5, self.hatches['attic'][2] + 0.33, tall, 'right')
        rear = self.opening('rear-window')
        along('rear', rear.x1 + 0.15, 1.2, tall, 'rear')
        front = sorted((o for o in self.windows(1) if o.wall == 'front'), key=lambda o: o.centre)
        for k, o in enumerate(front):
            along('front', o.x0, o.x1, low, 'front-low-%d' % k)
        for k, (a, b) in enumerate(zip(front, front[1:])):
            along('front', a.x1 + 0.1, b.x0 - 0.1, tall, 'front-tall-%d' % k)
        return out

    def drapes(self) -> list[Drape]:
        """The drapes of each workshop window, a pole above the head wider than the window by the cloth bunched at each side."""
        out = []
        for o in self.windows(1):
            z = self.front_inner(1) - 0.12 if o.wall == 'front' else self.inner_rear + 0.12
            out.append(Drape(o.name, o.centre, z, o.head + 0.2, o.width + 0.9, 'velvet_red'))
        return out

    # ------------------------------------------------------------------ the lights

    def lanterns(self) -> list[Lantern]:
        """The magic lanterns and the fires: the shop's lit low, the workshop's hung from its beams."""
        teal, violet, amber, green = (0.2, 0.9, 0.8), (0.6, 0.3, 1.0), (1.0, 0.7, 0.3), (0.4, 1.0, 0.5)
        fire = (1.0, 0.45, 0.15)
        wh = self.workshop_floor
        beam = wh + self.workshop_clear
        lamp_y = self.ground_clear - 0.51
        out = [
            Lantern('shop-fire', 0, self.inner_left + 0.8, 0.55, self.fire_z, fire, 20.0, 3.6),
            Lantern('shop-teal', 0, -1.4, lamp_y, -1.5, teal, 4.5, 2.6, 0.31),
            Lantern('shop-violet', 0, 0.3, lamp_y, -2.7, violet, 4.5, 2.6, 0.31),
            Lantern('shop-amber', 0, -0.8, lamp_y, -4.5, amber, 4.5, 2.4, 0.31),
            Lantern('storeroom-amber', 0, -0.2, lamp_y, -8.2, amber, 4.5, 3.0, 0.31),
            Lantern('storeroom-rear', 0, 0.4, lamp_y, -9.95, amber, 4.5, 3.0, 0.31),
            Lantern('storeroom-door', 0, self.opening('storeroom-door').centre + 0.25, lamp_y, -6.6, amber, 3.5, 2.4, 0.31),
            Lantern('door-left', 0, 0.15, 2.45, 0.28, violet, 4.0, 3.5),
            Lantern('door-right', 0, 2.25, 2.45, 0.28, green, 4.0, 3.5),
            Lantern('workshop-fire', 1, self.inner_left + 0.8, wh + 0.55, self.fire_z, fire, 10.0, 3.4),
        ]
        spots = ((-1.9, -1.8, violet), (2.45, -1.2, teal), (-1.9, -5.6, green), (1.9, -5.0, amber), (-1.6, -9.3, teal), (0.4, -8.6, violet))
        for k, (x, z, colour) in enumerate(spots):
            out.append(Lantern('workshop-%d' % (k + 1), 1, x, beam - 0.51, z, colour, 7.0, 4.4, 0.31))
        out.append(Lantern('circle-glow', 1, self.circle[0], wh + 0.15, self.circle[1], violet, 3.0, 2.4))
        return out

    # ------------------------------------------------------------------ the street

    @property
    def step(self) -> tuple[float, float, float, float, float]:
        """The door step ``(x0, x1, z0, z1, height)``: wider than the door, one riser high."""
        door = self.opening('front-door')
        return (door.x0 - 0.3, door.x1 + 0.3, 0.0, 0.5, 0.15)

    @property
    def cellar(self) -> CellarPlan:
        """The cellar under the building and the sewer under the street."""
        from openglcontext_towns.heroes.shop.cellar_plan import CellarPlan

        return CellarPlan(self)

    @property
    def cellar_door(self) -> tuple[float, float, float, float]:
        """The hatch in the paving, ``(x0, x1, z0, z1)``: the manhole over the sewer, which the cellar's front door opens on."""
        return (2.45, 3.35, 0.25, 1.05)

    @property
    def sign(self) -> tuple[float, float, float, float]:
        """The hanging sign's iron bracket: ``(x, y, z, reach)``, fixed to the first floor's front at ``(x, y)`` and reaching ``reach`` metres toward the street."""
        return (self.x_right - 0.35, 3.8, self.front_plane(1), 1.3)

    @property
    def sign_height(self) -> float:
        """The underside of the sign board over the street: clear of a person and of a rider."""
        return 2.5
