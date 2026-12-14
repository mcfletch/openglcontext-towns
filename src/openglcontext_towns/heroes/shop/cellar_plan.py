"""The cellar under the magic shop: a hall of groin vaults on stone piers below the storeroom and the shop, the stair down from the storeroom's trapdoor, and the sewer
that runs under the street beside the front wall.

The plan holds numbers and layout rules and nothing that draws, so the vault's height, the stair's headroom and the ways through the cellar are tested without a
mesh. The frame is the building's (:mod:`openglcontext_towns.heroes.shop.plan`): ``y = 0`` is the top of the storeroom's floor and the cellar's floor is below it, so every
height here is negative. Lengths are metres.

The hall is 6 m wide and 10 m deep, three bays across and five along, each bay a square 2 m on a side under a groin vault: two barrel vaults of equal height crossing at
right angles, so that each side of a bay is an arch open to the crown. The vault is carried on the walls, on pilasters along them and on free piers at the bays' corners.
The stair goes down from the storeroom under a stairwell in the floor above; the front wall opens through a heavy door to a sewer, a brick barrel vault under the street
with a dry ledge along the cellar's side and a channel of dark water below it, and the street's hatch is a manhole over the sewer with an iron ladder to the ledge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.heroes.shop.plan import Block, Hint, Lantern, Opening, Room, ShopPlan
from openglcontext_towns.heroes.shop.walk import STEP, Floor

__all__ = ['CELLAR_LEVEL', 'CELLAR_HINTS', 'CellarPlan', 'CellarStair', 'Prop', 'Bracket', 'BRACKET_REACH', 'LANTERN_CENTRE']

#: The level number of the cellar and the sewer.
CELLAR_LEVEL = -1
#: How far a lantern's flame stands out from the face its bracket is on, how far the model's origin does, and the height of the glass centre over the model's origin.
BRACKET_REACH, BRACKET_BACK, LANTERN_CENTRE = 0.235, 0.135, 0.14

#: Signs in the cellar of what the shopkeeper does with it.
CELLAR_HINTS: tuple[Hint, ...] = (
    Hint('heavy-sewer-lock', 'the cellar side of the sewer door', 'a lock box of iron with a keyhole, two bolts, a bar bracket and a bar of oak beside it'),
    Hint('scraped-sill', 'the floor before the sewer door', 'the flags are scraped in an arc by a door that opens inward, and worn in a path to the stair'),
    Hint('wet-footprints', 'the floor between the sewer door and the stair', 'dark prints of boots that have walked through the channel, dry at the stair'),
    Hint('trap-bolts', 'the underside of the storeroom trapdoor', 'two iron bolts and a hasp on the cellar side, so that it can be fastened from below'),
    Hint('chalk-marks', 'the floor before the altar slab', 'a ring of chalk marks, worn at the edges by feet, with candle stubs on the slab'),
    Hint('loose-stone', 'the right wall near the sewer', 'one ashlar stands a finger out of the wall; behind it is a stash'),
)


@dataclass(frozen=True)
class Prop:
    """What a game reads of a cellar piece that is not for sale: its name, its kind and its tags."""

    name: str
    kind: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Bracket:
    """An iron bracket on the face of a pier or wall at ``x`` (the face's own coordinate), ``z`` and height ``y``, turned ``yaw`` about +y to face the hall.

    The lantern's flame stands :data:`BRACKET_REACH` out from the face along the direction ``(sin yaw, cos yaw)``.
    """

    name: str
    x: float
    z: float
    y: float
    yaw: float

    @property
    def out(self) -> tuple[float, float]:
        """The horizontal direction the bracket faces, as ``(x, z)``."""
        return (math.sin(self.yaw), math.cos(self.yaw))

    @property
    def flame(self) -> tuple[float, float, float]:
        """The ``(x, y, z)`` of the lantern's light."""
        return (self.x + self.out[0] * BRACKET_REACH, self.y, self.z + self.out[1] * BRACKET_REACH)

    @property
    def origin(self) -> tuple[float, float, float]:
        """Where the lantern's model stands: its back plate on the face, its glass centre at the flame."""
        return (self.x + self.out[0] * BRACKET_BACK, self.y - LANTERN_CENTRE, self.z + self.out[1] * BRACKET_BACK)


@dataclass(frozen=True)
class CellarStair:
    """The steep stair from the storeroom's stairwell down to the cellar floor, going toward -z.

    ``risers`` steps of ``rise`` metres each, ``risers - 1`` treads of depth ``going`` between the storeroom's floor and the cellar's, which is the last riser's
    foot. The first tread begins at ``top``, the stairwell's near edge, and the last ends at ``foot``.
    """

    x0: float
    x1: float
    top: float
    risers: int
    going: float
    drop: float

    @property
    def rise(self) -> float:
        """The height of one riser."""
        return self.drop / self.risers

    @property
    def treads(self) -> int:
        """The number of treads: one fewer than the risers, the cellar's floor being the last."""
        return self.risers - 1

    @property
    def run(self) -> float:
        """The horizontal length of the stair."""
        return self.treads * self.going

    @property
    def foot(self) -> float:
        """The ``z`` where the last tread ends and the cellar's floor begins."""
        return self.top - self.run

    @property
    def width(self) -> float:
        """The clear width of a tread."""
        return self.x1 - self.x0

    @property
    def angle(self) -> float:
        """The pitch of the stair, degrees."""
        return math.degrees(math.atan2(self.rise, self.going))

    def tread_top(self, n: int) -> float:
        """The height (negative) of tread ``n``, 1 to ``treads``, from the top."""
        return -n * self.rise

    def tread_z(self, n: int) -> tuple[float, float]:
        """The ``z`` where tread ``n`` begins (nearer the top) and where it ends."""
        return (self.top - (n - 1) * self.going, self.top - n * self.going)


@dataclass(frozen=True)
class CellarPlan:
    """The dimensions and layout of the cellar and the sewer, derived from the shop's plan."""

    shop: ShopPlan
    #: The height of the cellar's floor, of the crown of its vaults and the rise of each arch from its springing to the crown.
    floor: float = -2.5
    crown: float = -0.45
    rise: float = 0.8
    #: The side of a bay, and of a free pier; a pilaster against a wall is as wide and ``pilaster`` deep.
    bay: float = 2.0
    pier: float = 0.5
    pilaster: float = 0.3
    #: The depth of the cellar's hall from the rear wall, and the wall between the hall and the sewer.
    length: float = 10.0
    wall: float = 0.9
    #: The sewer: how far it runs either side of the building's centre line, its width and the depth of its channel below the ledge.
    reach: float = 4.5
    sewer_width: float = 2.0
    channel_depth: float = 0.3
    #: The stair's number of risers and the depth of a tread, and the height of the water's surface above the channel's floor.
    risers: int = 12
    going: float = 0.2
    water_depth: float = 0.15

    # ------------------------------------------------------------------ the shell

    @property
    def spring(self) -> float:
        """The height at which an arch leaves its pier."""
        return self.crown - self.rise

    @property
    def channel_floor(self) -> float:
        """The height of the bottom of the sewer's channel."""
        return self.floor - self.channel_depth

    @property
    def water(self) -> float:
        """The height of the surface of the sewer's water."""
        return self.channel_floor + self.water_depth

    @property
    def radius(self) -> float:
        """The radius of an arch: a circle through the springing at both piers and the crown."""
        a = self.bay / 2.0
        return (a * a + self.rise * self.rise) / (2.0 * self.rise)

    def arch(self, t: float) -> float:
        """The height of an arch ``t`` metres from the middle of its span, ``|t|`` up to half the bay; the springing at the pier."""
        a = self.bay / 2.0
        t = min(abs(t), a)
        return self.crown - self.radius + math.sqrt(self.radius * self.radius - t * t)

    @property
    def z_front(self) -> float:
        """The ``z`` of the front wall's face in the hall."""
        return self.shop.inner_rear + self.length

    def rooms(self) -> dict[str, Room]:
        """The named volumes: the hall, and the sewer with the street's width and its ledge."""
        shop = self.shop
        height = self.crown - self.floor
        hall = Room('cellar', CELLAR_LEVEL, shop.inner_left, shop.inner_right, shop.inner_rear, self.z_front, self.floor, height)
        z0 = self.z_front + self.wall
        sewer = Room('sewer', CELLAR_LEVEL, -self.reach, self.reach, z0, z0 + self.sewer_width, self.floor, height)
        return {'cellar': hall, 'sewer': sewer}

    def bays(self) -> list[tuple[float, float, float, float]]:
        """``(x0, x1, z0, z1)`` of every bay of the hall, columns from the left and rows from the rear wall."""
        hall = self.rooms()['cellar']
        count_x, count_z = round(hall.width / self.bay), round(hall.depth / self.bay)
        return [(hall.x0 + i * self.bay, hall.x0 + (i + 1) * self.bay, hall.z0 + j * self.bay, hall.z0 + (j + 1) * self.bay) for j in range(count_z) for i in range(count_x)]

    def bay_at(self, x: float, z: float) -> tuple[float, float, float, float]:
        """The bay containing ``(x, z)``, the nearest one for a point outside the hall."""
        hall = self.rooms()['cellar']
        i = min(max(int((x - hall.x0) // self.bay), 0), round(hall.width / self.bay) - 1)
        j = min(max(int((z - hall.z0) // self.bay), 0), round(hall.depth / self.bay) - 1)
        return (hall.x0 + i * self.bay, hall.x0 + (i + 1) * self.bay, hall.z0 + j * self.bay, hall.z0 + (j + 1) * self.bay)

    def vault_height(self, x: float, z: float) -> float:
        """The height of the vault's underside at ``(x, z)``: the higher of the two arches that cross over the point's bay."""
        x0, x1, z0, z1 = self.bay_at(x, z)
        return max(self.arch(x - (x0 + x1) / 2.0), self.arch(z - (z0 + z1) / 2.0))

    def clear_height(self, x: float, z: float) -> float:
        """The height of the vault over the cellar's floor at ``(x, z)``."""
        return self.vault_height(x, z) - self.floor

    def piers(self) -> list[Block]:
        """The free piers on the bays' inner corners, the pilasters along the walls and the corner posts, each from the floor to the springing."""
        hall = self.rooms()['cellar']
        half, depth = self.pier / 2.0, self.pilaster
        xs = [hall.x0 + k * self.bay for k in range(round(hall.width / self.bay) + 1)]
        zs = [hall.z0 + k * self.bay for k in range(round(hall.depth / self.bay) + 1)]
        out: list[Block] = []
        for x in xs:
            for z in zs:
                inner_x, inner_z = hall.x0 < x < hall.x1, hall.z0 < z < hall.z1
                if inner_x and inner_z:
                    out.append(Block('pier-%d-%d' % (round((x - hall.x0) / self.bay), round((z - hall.z0) / self.bay)), CELLAR_LEVEL, x - half, x + half, z - half, z + half, self.floor, self.spring))
                elif inner_z:
                    side = 1.0 if x == hall.x0 else -1.0
                    out.append(Block('pilaster-%d-%d' % (round((x - hall.x0) / self.bay), round((z - hall.z0) / self.bay)), CELLAR_LEVEL, min(x, x + side * depth), max(x, x + side * depth),
                                     z - half, z + half, self.floor, self.spring))
                elif inner_x:
                    side = 1.0 if z == hall.z0 else -1.0
                    out.append(Block('pilaster-%d-%d' % (round((x - hall.x0) / self.bay), round((z - hall.z0) / self.bay)), CELLAR_LEVEL, x - half, x + half,
                                     min(z, z + side * depth), max(z, z + side * depth), self.floor, self.spring))
                else:
                    sx, sz = (1.0 if x == hall.x0 else -1.0), (1.0 if z == hall.z0 else -1.0)
                    out.append(Block('corner-%d-%d' % (round((x - hall.x0) / self.bay), round((z - hall.z0) / self.bay)), CELLAR_LEVEL, min(x, x + sx * depth), max(x, x + sx * depth),
                                     min(z, z + sz * depth), max(z, z + sz * depth), self.floor, self.spring))
        return out

    # ------------------------------------------------------------------ the stair

    @property
    def stair(self) -> CellarStair:
        """The stair under the storeroom's stairwell."""
        x0, x1, _z0, z1 = self.shop.hatches['cellar']
        return CellarStair(x0, x1, z1, self.risers, self.going, -self.floor)

    def stair_headroom(self) -> list[float]:
        """The clear height over each tread for a walker 0.3 m ahead of its front edge: the open stairwell above, or the vault where the floor above is solid."""
        stair = self.stair
        _x0, _x1, hz0, hz1 = self.shop.hatches['cellar']
        out = []
        for n in range(1, stair.treads + 1):
            ahead = stair.tread_z(n)[1] - 0.3
            above = self.shop.ground_clear if hz0 <= ahead <= hz1 else self.vault_height((stair.x0 + stair.x1) / 2.0, ahead)
            out.append(above - stair.tread_top(n))
        return out

    # ------------------------------------------------------------------ the sewer

    @property
    def ledge(self) -> tuple[float, float]:
        """The ``z`` range of the dry ledge along the cellar's side of the sewer, at the height of the cellar's floor."""
        sewer = self.rooms()['sewer']
        return (sewer.z0, sewer.z0 + 0.8)

    @property
    def channel(self) -> tuple[float, float]:
        """The ``z`` range of the channel that holds the water."""
        sewer = self.rooms()['sewer']
        return (self.ledge[1], sewer.z1)

    def sewer_height(self, z: float) -> float:
        """The height of the sewer vault's underside at ``z``: a barrel vault along x with the same arch as a bay's."""
        sewer = self.rooms()['sewer']
        return self.arch(z - (sewer.z0 + sewer.z1) / 2.0)

    @property
    def sewer_door(self) -> Opening:
        """The door in the cellar's front wall to the sewer: its leaf, its lock box and bar on the cellar side."""
        return Opening('sewer-door', 'cellar-front', 'door', CELLAR_LEVEL, 0.0, 0.95, self.floor, self.floor + 1.8)

    @property
    def manhole(self) -> tuple[float, float, float, float]:
        """``(x0, x1, z0, z1)`` of the shaft from the street's hatch down through the sewer's vault."""
        return self.shop.cellar_door

    @property
    def ladder(self) -> tuple[float, float]:
        """The ``(x, z)`` of the iron ladder's rails' middle: on the shaft's wall nearer the cellar, reaching to the ledge."""
        x0, x1, z0, _z1 = self.manhole
        return ((x0 + x1) / 2.0, z0 + 0.12)

    # ------------------------------------------------------------------ the things standing in the hall

    def blocks(self) -> list[Block]:
        """The fixed things on the cellar's floor a walker goes round: the altar slab, the wine rack, the barrels, the crates, the chain post and the sacks."""
        hall = self.rooms()['cellar']
        f = self.floor
        return [
            Block('altar', CELLAR_LEVEL, -0.7, 0.7, hall.z0 + 0.1, hall.z0 + 0.8, f, f + 0.95),
            Block('wine-rack', CELLAR_LEVEL, hall.x0, hall.x0 + 0.45, -6.7, -5.3, f, f + 1.3),
            Block('salt-barrels', CELLAR_LEVEL, hall.x0, hall.x0 + 0.95, -2.7, -1.4, f, f + 0.95),
            Block('crates-left', CELLAR_LEVEL, hall.x0, hall.x0 + 0.65, -4.6, -3.3, f, f + 1.0),
            Block('crates-right', CELLAR_LEVEL, hall.x1 - 0.7, hall.x1, -8.7, -7.3, f, f + 1.15),
            Block('crates-sigil', CELLAR_LEVEL, hall.x1 - 0.65, hall.x1, -6.7, -5.5, f, f + 0.9),
            Block('sacks', CELLAR_LEVEL, 1.6, 2.7, hall.z0 + 0.05, hall.z0 + 0.8, f, f + 0.8),
            Block('post', CELLAR_LEVEL, hall.x1 - 0.85, hall.x1 - 0.55, -4.4, -4.1, f, self.spring),
            Block('trunk', CELLAR_LEVEL, hall.x1 - 0.8, hall.x1, -2.7, -1.5, f, f + 0.55),
        ]

    def walk_blocks(self) -> list[Block]:
        """What a walker on the cellar's floor goes round: the piers and the fixed things."""
        return [*self.piers(), *self.blocks()]

    # ------------------------------------------------------------------ the lights

    def brackets(self) -> list[Bracket]:
        """The iron brackets that carry the cellar's lanterns, each on the face of a pier or of a wall and turned to face the hall."""
        hall = self.rooms()['cellar']
        half = self.pier / 2.0
        y = self.floor + 1.4
        return [
            Bracket('cellar-stair', -1.0 - half, -9.0, y, -math.pi / 2),
            Bracket('cellar-middle', 1.0 + half, -5.0, y, math.pi / 2),
            Bracket('cellar-door', -1.0 - half, -3.0, y, -math.pi / 2),
            Bracket('cellar-wine', hall.x0, -4.0, y, math.pi / 2),
            Bracket('cellar-crates', hall.x1, -6.1, y, -math.pi / 2),
            Bracket('cellar-sewer', 0.9, self.z_front - self.pilaster, y, math.pi),
            Bracket('cellar-rear', 1.8, hall.z0, y, 0.0),
        ]

    def lanterns(self) -> list[Lantern]:
        """The lanterns on their brackets, a violet candle light at the altar and the faint green glow of the sewer."""
        amber, green, violet = (1.0, 0.62, 0.25), (0.35, 1.0, 0.45), (0.6, 0.3, 1.0)
        hall = self.rooms()['cellar']
        sewer = self.rooms()['sewer']
        out = [Lantern(b.name, CELLAR_LEVEL, *b.flame, amber, 4.0, 4.6) for b in self.brackets()]
        out.append(Lantern('cellar-altar', CELLAR_LEVEL, 0.0, self.floor + 1.15, hall.z0 + 0.45, violet, 1.2, 2.2))
        out.append(Lantern('sewer-glow', CELLAR_LEVEL, 0.0, self.water + 0.6, (sewer.z0 + sewer.z1) / 2.0 + 0.3, green, 2.8, 5.0))
        x0, x1, z0, z1 = self.manhole
        out.append(Lantern('sewer-manhole', CELLAR_LEVEL, (x0 + x1) / 2.0, -0.9, (z0 + z1) / 2.0 + 0.2, (0.7, 0.8, 1.0), 2.5, 3.2))
        return out

    # ------------------------------------------------------------------ routes

    def route_clearance(self, start: tuple[float, float], goal: tuple[float, float], below: Floor) -> float:
        """The lowest clear height over the cellar's floor, at the middle of each cell of the shortest route from ``start`` to ``goal`` (a walker's head is over the middle)."""
        return min((self.clear_height(x, z) for x, z in _shortest_path(below, start, goal)), default=math.inf)


def _shortest_path(below: Floor, start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]]:
    """The ``(x, z)`` of each cell on a shortest 8-connected route over the free cells of ``below`` from ``start`` to ``goal``, or an empty list."""
    from collections import deque

    rows, cols = below.free.shape
    r0, c0 = below.cell(*start)
    r1, c1 = below.cell(*goal)
    if not (0 <= r0 < rows and 0 <= c0 < cols and below.free[r0, c0] and 0 <= r1 < rows and 0 <= c1 < cols and below.free[r1, c1]):
        return []
    came: dict[tuple[int, int], tuple[int, int] | None] = {(r0, c0): None}
    queue = deque([(r0, c0)])
    while queue:
        cell = queue.popleft()
        if cell == (r1, c1):
            break
        r, c = cell
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nxt = (r + dr, c + dc)
                if 0 <= nxt[0] < rows and 0 <= nxt[1] < cols and below.free[nxt] and nxt not in came:
                    came[nxt] = cell
                    queue.append(nxt)
    if (r1, c1) not in came:
        return []
    out = []
    at: tuple[int, int] | None = (r1, c1)
    while at is not None:
        out.append((below.x0 + at[1] * STEP, below.z0 + at[0] * STEP))
        at = came[at]
    return out[::-1]
