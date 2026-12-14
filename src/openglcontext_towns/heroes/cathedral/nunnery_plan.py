"""Where everything in the nunnery stands: a two-storey range with a hall and stair, a study hall, a library, a refectory and a kitchen below, and a dormitory of cells, the abbess's room and an oratory above.

The plan holds numbers and rules and nothing that draws, so the rooms, the openings, the stair and the walking routes are tested without a mesh.
Lengths are metres. The frame is the range's own: the origin is at the middle of its footprint on the ground, +z toward the plaza (the north
face, where the door is), +x toward the east face and the poultry yard, +y up. The covered walk runs down the west face. A ground floor at
``y = 0`` and an upper floor at ``floor_up``. :meth:`NunneryPlan.to_site` turns a point of this frame into a point of the close's frame
(:mod:`openglcontext_towns.heroes.cathedral.site`).

Walls are described by their middle line: ``axis`` ``'x'`` runs along x at ``z = pos`` and ``'z'`` runs along z at ``x = pos``. An opening's
``centre`` is its middle along that line. Rooms are rectangles inside the walls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from openglcontext_towns.heroes.cathedral.site import SitePlan
from openglcontext_towns.heroes.shop.plan import Block, Lane, Lantern, Room, StairPlan

__all__ = ['HANGING_LAMPS', 'NunneryPlan', 'Wall', 'Opening', 'Hearth', 'KINDS', 'GROUND', 'UPPER', 'LIGHT_BUDGET', 'NODE_BUDGET', 'EXTERIOR_TRIANGLES', 'SHELL_TRIANGLES']

#: The levels: 0 is the ground floor and 1 the upper floor.
GROUND, UPPER = 0, 1

#: Opening kinds. A ``slit`` is a small window of a cell, a ``hatch`` a serving hatch that is looked and passed through but not walked, a ``hearth`` a fireplace.
KINDS = ('door', 'window', 'slit', 'hatch', 'hearth')

#: The lights that are a hanging oil lamp.
HANGING_LAMPS = ('hall', 'study-lamp', 'library-north', 'library-south', 'refectory-north', 'refectory-south', 'kitchen-lamp', 'landing', 'dormitory', 'oratory')

#: The most point lights the whole range may hold.
LIGHT_BUDGET = 14
#: The most nodes the range writes, counting the coarser levels of each placed model.
NODE_BUDGET = 720
#: The most triangles each level of the exterior and of a floor's shell may hold, finest first.
EXTERIOR_TRIANGLES = (22000, 11000, 600)
SHELL_TRIANGLES = (6500, 2000)

#: The range's outer walls: the north face (+z), the south, the west toward the covered walk and the east.
OUTER = ('north', 'south', 'west', 'east')


@dataclass(frozen=True)
class Wall:
    """A wall's middle line: its name, level (``-1`` for an outer wall, which stands through both floors), axis, position, extent ``a`` to ``b`` and thickness."""

    name: str
    level: int
    axis: str
    pos: float
    a: float
    b: float
    thickness: float

    def rect(self) -> tuple[float, float, float, float]:
        """The footprint ``(x0, x1, z0, z1)``."""
        h = self.thickness / 2.0
        if self.axis == 'x':
            return (self.a, self.b, self.pos - h, self.pos + h)
        return (self.pos - h, self.pos + h, self.a, self.b)

    @property
    def length(self) -> float:
        """The extent along the wall."""
        return self.b - self.a


@dataclass(frozen=True)
class Opening:
    """A door, window, slit, hatch or hearth: the wall it is cut in, its middle along that wall, its width, and the absolute heights of its sill and head."""

    name: str
    wall: str
    kind: str
    level: int
    centre: float
    width: float
    sill: float
    head: float

    @property
    def height(self) -> float:
        """The height of the opening."""
        return self.head - self.sill

    @property
    def lo(self) -> float:
        """The end of the opening that is lower along the wall."""
        return self.centre - self.width / 2.0

    @property
    def hi(self) -> float:
        """The end that is higher along the wall."""
        return self.centre + self.width / 2.0


@dataclass(frozen=True)
class Hearth:
    """A fireplace in the east wall: its room, the ``z`` of its middle, its opening's width and height, how far the chimney stack stands out from the wall's face and how far above the ridge it rises."""

    name: str
    room: str
    z: float
    width: float
    height: float
    stack_out: float
    stack_wide: float
    top: float
    #: The height of the hearth's floor.
    floor: float = 0.15


def _room(name: str, level: int, x0: float, x1: float, z0: float, z1: float, floor: float, height: float) -> Room:
    return Room(name, level, x0, x1, z0, z1, floor, height)


@dataclass(frozen=True)
class NunneryPlan:
    """The dimensions and layout of the nunnery range."""

    site: SitePlan = field(default_factory=SitePlan)
    #: The footprint: the width along x and the length along z (outer faces), and the thickness of the outer walls, of the ground floor's partitions and of the upper floor's light walls.
    width: float = 9.0
    length: float = 42.0
    wall: float = 0.6
    partition: float = 0.3
    light_wall: float = 0.12
    #: The clear height of each floor to the underside of its beams, the thickness of the floor between them, the roof's pitch (degrees) and its overhang at the eaves and the gables.
    ground_clear: float = 3.3
    floor_depth: float = 0.4
    upper_clear: float = 3.5
    pitch: float = 45.0
    eave_over: float = 0.6
    gable_over: float = 0.5
    #: The height of the stone plinth, and of a lintel.
    plinth: float = 0.55
    #: The width of the person who walks the building, for the clearances.
    walker: float = 0.6
    #: The tallest a person is: the headroom a stair and a doorway must clear.
    head: float = 1.9
    #: Ground floor room depths from the north end, and the upper floor's boundaries.
    ground_depths: tuple[tuple[str, float], ...] = (('hall', 6.0), ('study-hall', 7.0), ('library', 10.2), ('refectory', 7.8), ('kitchen', 5.3), ('larder', 3.0))
    #: The stair: the number of risers, the depth of a tread, the width and the ``z`` of the foot.
    risers: int = 19
    going: float = 0.26
    stair_width: float = 1.2
    stair_foot: float = 19.1
    cell_pitch: float = 2.9
    corridor: float = 1.6

    # ------------------------------------------------------------------ the shell

    @property
    def x_out(self) -> float:
        """The outer face of the east wall (and, negated, of the west wall)."""
        return self.width / 2.0

    @property
    def x_in(self) -> float:
        """The inner face of the east wall."""
        return self.width / 2.0 - self.wall

    @property
    def z_out(self) -> float:
        """The outer face of the north wall (and, negated, of the south wall)."""
        return self.length / 2.0

    @property
    def z_in(self) -> float:
        """The inner face of the north wall."""
        return self.length / 2.0 - self.wall

    @property
    def floor_up(self) -> float:
        """The height of the upper floor."""
        return self.ground_clear + self.floor_depth

    @property
    def plate(self) -> float:
        """The height of the wall plate, where the roof begins."""
        return self.floor_up + self.upper_clear

    @property
    def ridge(self) -> float:
        """The height of the ridge."""
        return self.plate + self.width / 2.0 * math.tan(math.radians(self.pitch))

    def to_site(self, x: float, z: float) -> tuple[float, float]:
        """The point of the close's frame that is ``(x, z)`` of this frame: the range's middle is the middle of ``site.range``."""
        cx, cz = self.site.range.centre
        return (cx + x, cz + z)

    def floor_height(self, level: int) -> float:
        """The height of the floor of ``level``."""
        return self.floor_up if level == UPPER else 0.0

    def clear(self, level: int) -> float:
        """The clear height of ``level``."""
        return self.upper_clear if level == UPPER else self.ground_clear

    # ------------------------------------------------------------------ the rooms

    def ground_edges(self) -> list[float]:
        """The ``z`` of the middle of each ground partition, north to south: one fewer than the rooms."""
        z = self.z_in
        edges = []
        for _, depth in self.ground_depths[:-1]:
            z -= depth
            edges.append(z - self.partition / 2.0)
            z -= self.partition
        return edges

    def cell_edges(self) -> list[float]:
        """The ``z`` of the walls between the cells of a side of the dormitory, from the landing's south end: five lines for four cells."""
        return [self.landing_south - self.cell_pitch * k for k in range(self.cells_per_side + 1)]

    @property
    def cells_per_side(self) -> int:
        """The cells on each side of the corridor."""
        return 4

    @property
    def landing_south(self) -> float:
        """The ``z`` of the wall that closes the landing on the south and begins the cells."""
        return 12.0

    @property
    def oratory_north(self) -> float:
        """The ``z`` of the middle of the wall between the corridor's end and the oratory."""
        return -12.75

    @property
    def west_split(self) -> float:
        """The wall between the abbess's room and the sick room on the west side."""
        return -6.4

    @property
    def east_split(self) -> float:
        """The wall between the washroom and the linen store on the east side."""
        return -5.6

    def rooms(self) -> dict[str, Room]:
        """Every room by name. A room's rectangle runs to the faces of its walls."""
        x, z = self.x_in, self.z_in
        out: dict[str, Room] = {}
        top = z
        edges = self.ground_edges()
        for k, (name, _) in enumerate(self.ground_depths):
            bottom = edges[k] + self.partition / 2.0 if k < len(edges) else -z
            out[name] = _room(name, GROUND, -x, x, bottom, top, 0.0, self.ground_clear)
            top = edges[k] - self.partition / 2.0 if k < len(edges) else top
        up = self.floor_up
        h = self.upper_clear
        lw = self.light_wall / 2.0
        c = self.corridor / 2.0
        spine = c + self.light_wall
        out['landing'] = _room('landing', UPPER, -x, x, self.landing_south + lw, z, up, h)
        out['corridor'] = _room('corridor', UPPER, -c, c, self.oratory_north + lw, self.landing_south + lw, up, h)
        cells = self.cell_edges()
        for k in range(self.cells_per_side):
            out['cell-w%d' % (k + 1)] = _room('cell-w%d' % (k + 1), UPPER, -x, -spine, cells[k + 1] + lw, cells[k] - lw, up, h)
            out['cell-e%d' % (k + 1)] = _room('cell-e%d' % (k + 1), UPPER, spine, x, cells[k + 1] + lw, cells[k] - lw, up, h)
        south = self.oratory_north
        out['abbess'] = _room('abbess', UPPER, -x, -spine, self.west_split + lw, cells[-1] - lw, up, h)
        out['sick-room'] = _room('sick-room', UPPER, -x, -spine, south + lw, self.west_split - lw, up, h)
        out['washroom'] = _room('washroom', UPPER, spine, x, self.east_split + lw, cells[-1] - lw, up, h)
        out['linen-store'] = _room('linen-store', UPPER, spine, x, south + lw, self.east_split - lw, up, h)
        out['oratory'] = _room('oratory', UPPER, -x, x, -z, south - lw, up, h)
        return out

    def open_pairs(self) -> list[tuple[str, str]]:
        """The pairs of rooms that open into each other with no wall between: the landing and the corridor."""
        return [('landing', 'corridor')]

    def level_rooms(self, level: int) -> list[Room]:
        """The rooms of ``level``."""
        return [room for room in self.rooms().values() if room.level == level]

    # ------------------------------------------------------------------ the walls

    def walls(self, level: int) -> list[Wall]:
        """The walls seen on ``level``: the four outer walls, which stand through both floors, and the partitions of that level."""
        zo, xo = self.z_out - self.wall / 2.0, self.x_out - self.wall / 2.0
        outer = [Wall('north', -1, 'x', zo, -self.x_out, self.x_out, self.wall), Wall('south', -1, 'x', -zo, -self.x_out, self.x_out, self.wall),
                 Wall('west', -1, 'z', -xo, -self.z_out, self.z_out, self.wall), Wall('east', -1, 'z', xo, -self.z_out, self.z_out, self.wall)]
        x = self.x_in
        if level == GROUND:
            return outer + [Wall('p%d' % (k + 1), GROUND, 'x', z, -x, x, self.partition) for k, z in enumerate(self.ground_edges())]
        lw = self.light_wall
        c = self.corridor / 2.0 + lw / 2.0
        cells = self.cell_edges()
        south = self.oratory_north
        walls = [Wall('spine-w', UPPER, 'z', -c, south, cells[0], lw), Wall('spine-e', UPPER, 'z', c, south, cells[0], lw),
                 Wall('oratory', UPPER, 'x', south, -x, x, lw)]
        west_lines = [*cells, self.west_split]
        east_lines = [*cells, self.east_split]
        walls += [Wall('cw%d' % k, UPPER, 'x', z, -x, -c, lw) for k, z in enumerate(west_lines)]
        walls += [Wall('ce%d' % k, UPPER, 'x', z, c, x, lw) for k, z in enumerate(east_lines)]
        return outer + walls

    def wall_named(self, name: str) -> Wall:
        """The wall called ``name``, of either level."""
        for level in (GROUND, UPPER):
            for wall in self.walls(level):
                if wall.name == name:
                    return wall
        raise KeyError(name)

    # ------------------------------------------------------------------ the openings

    def openings(self, level: int | None = None) -> list[Opening]:
        """Every opening of the range, or of ``level``."""
        out = self._ground_openings() + self._upper_openings()
        return out if level is None else [o for o in out if o.level == level]

    def opening(self, name: str) -> Opening:
        """The opening called ``name``."""
        for o in self.openings():
            if o.name == name:
                return o
        raise KeyError(name)

    def openings_in(self, wall: str, level: int | None = None) -> list[Opening]:
        """The openings of the wall ``wall`` (on ``level`` where given)."""
        return [o for o in self.openings(level) if o.wall == wall]

    def _ground_openings(self) -> list[Opening]:
        rooms = self.rooms()
        edges = self.ground_edges()
        out = [Opening('north-door', 'north', 'door', GROUND, 0.0, 1.4, 0.0, 2.5),
               Opening('north-window-w', 'north', 'window', GROUND, -2.2, 0.7, 1.3, 2.3), Opening('north-window-e', 'north', 'window', GROUND, 2.2, 0.7, 1.3, 2.3)]
        # the doors between the rooms stand in a line at x = -2.4, and the refectory's serving hatch is in the wall to the kitchen
        for k in range(len(edges)):
            out.append(Opening('door-%s' % rooms[self.ground_depths[k + 1][0]].name, 'p%d' % (k + 1), 'door', GROUND, -2.4, 1.0, 0.0, 2.2))
        out.append(Opening('serving-hatch', 'p4', 'hatch', GROUND, 1.8, 1.2, 0.95, 1.95))
        out.append(Opening('stair-light', 'north', 'slit', GROUND, 3.4, 0.25, 2.6, 3.1))
        # the doors to the covered walk, the windows on both faces
        spec = {'hall': ((17.4,), (), ()), 'study-hall': ((10.7,), (13.0, 8.4), (13.2,)), 'library': ((1.5,), (5.4, 3.5, -0.4, -2.2), (5.4, 3.5, 0.7, -1.2)),
                'refectory': ((-7.6,), (-5.3, -9.9), (-5.2, -7.6, -10.0)), 'kitchen': ((-14.4,), (-12.5,), (-16.0,)), 'larder': ((), (-19.0,), (-19.0,))}
        for name, (doors, west, east) in spec.items():
            for z in doors:
                out.append(Opening('west-door-%s' % name, 'west', 'door', GROUND, z, 1.0, 0.0, 2.2))
            big = name in ('library', 'study-hall')
            for k, z in enumerate(west):
                out.append(Opening('west-window-%s-%d' % (name, k + 1), 'west', 'window', GROUND, z, 0.95 if big else 0.7, 1.0 if big else 1.2, 2.6 if big else 2.3))
            for k, z in enumerate(east):
                kind = 'door' if (name == 'kitchen' and z == -16.0) else 'window'
                out.append(Opening('east-%s-%s-%d' % ('door' if kind == 'door' else 'window', name, k + 1), 'east', kind, GROUND, z, 1.0 if kind == 'door' else (0.95 if big else 0.7),
                                   0.0 if kind == 'door' else (1.0 if big else 1.2), 2.2 if kind == 'door' else (2.6 if big else 2.3)))
        for h in self.hearths():
            out.append(Opening('hearth-%s' % h.room, 'east', 'hearth', GROUND, h.z, h.width, 0.0, h.height))
        out.append(Opening('larder-slit', 'south', 'slit', GROUND, 0.0, 0.3, 1.5, 2.2))
        return out

    def _upper_openings(self) -> list[Opening]:
        up = self.floor_up
        rooms = self.rooms()
        out = [Opening('landing-north-w', 'north', 'window', UPPER, -2.4, 0.8, up + 1.1, up + 2.4), Opening('landing-north-e', 'north', 'window', UPPER, 2.4, 0.8, up + 1.1, up + 2.4),
               Opening('landing-west-1', 'west', 'window', UPPER, 18.0, 0.8, up + 1.1, up + 2.4), Opening('landing-west-2', 'west', 'window', UPPER, 14.4, 0.8, up + 1.1, up + 2.4),
               Opening('landing-east', 'east', 'window', UPPER, 16.8, 0.8, up + 1.1, up + 2.4)]
        cells = self.cell_edges()
        for k in range(self.cells_per_side):
            z = (cells[k] + cells[k + 1]) / 2.0
            out += [Opening('cell-w%d-window' % (k + 1), 'west', 'slit', UPPER, z, 0.6, up + 1.3, up + 2.3), Opening('cell-e%d-window' % (k + 1), 'east', 'slit', UPPER, z + (0.85 if k == 0 else 0.0), 0.6, up + 1.3, up + 2.3),
                    Opening('cell-w%d-door' % (k + 1), 'spine-w', 'door', UPPER, z, 0.85, up, up + 2.05), Opening('cell-e%d-door' % (k + 1), 'spine-e', 'door', UPPER, z, 0.85, up, up + 2.05)]
        for name, wall in (('abbess', 'spine-w'), ('sick-room', 'spine-w'), ('washroom', 'spine-e'), ('linen-store', 'spine-e')):
            room = rooms[name]
            out.append(Opening('%s-door' % name, wall, 'door', UPPER, (room.z0 + room.z1) / 2.0, 0.95, up, up + 2.05))
        out += [Opening('abbess-window-1', 'west', 'window', UPPER, -0.2, 0.8, up + 1.1, up + 2.4), Opening('abbess-window-2', 'west', 'window', UPPER, -3.6, 0.8, up + 1.1, up + 2.4),
                Opening('sick-room-window-1', 'west', 'slit', UPPER, -8.2, 0.6, up + 1.3, up + 2.3), Opening('sick-room-window-2', 'west', 'slit', UPPER, -11.0, 0.6, up + 1.3, up + 2.3),
                Opening('washroom-window-1', 'east', 'slit', UPPER, -0.6, 0.6, up + 1.3, up + 2.3), Opening('washroom-window-2', 'east', 'slit', UPPER, -3.6, 0.6, up + 1.3, up + 2.3),
                Opening('linen-store-window', 'east', 'slit', UPPER, -9.0, 0.6, up + 1.3, up + 2.3),
                Opening('oratory-door', 'oratory', 'door', UPPER, 0.0, 1.1, up, up + 2.2),
                Opening('oratory-window-w', 'west', 'window', UPPER, -16.6, 0.8, up + 1.2, up + 2.8), Opening('oratory-window-e', 'east', 'window', UPPER, -16.6, 0.8, up + 1.2, up + 2.8),
                Opening('oratory-window-s', 'south', 'window', UPPER, 2.6, 0.8, up + 1.2, up + 2.8)]
        return out

    # ------------------------------------------------------------------ chimneys

    def hearths(self) -> list[Hearth]:
        """The fireplaces: one in the study hall and one, wider, in the kitchen, each in the east wall under a stack on its outer face."""
        top = self.plate + 1.8
        return [Hearth('study-hall', 'study-hall', 10.7, 1.7, 1.6, 0.9, 2.3, top), Hearth('kitchen', 'kitchen', -13.5, 2.4, 1.9, 1.1, 3.1, top)]

    # ------------------------------------------------------------------ the stair

    @property
    def stair(self) -> StairPlan:
        """The stair in the hall along the east wall, rising south from the foot to the upper floor."""
        return StairPlan(self.x_in - self.stair_width, self.x_in, self.stair_foot, self.risers, self.going, self.floor_up)

    @property
    def stairwell(self) -> tuple[float, float, float, float]:
        """The hole in the upper floor over the stair, ``(x0, x1, z0, z1)``: from the stair's top to the first tread a person of ``head`` metres clears the floor above."""
        stair = self.stair
        n = 1
        while n <= stair.treads and self.ground_clear - stair.tread_top(n) >= self.head:
            n += 1
        return (stair.x0 - 0.05, self.x_in, stair.top, stair.tread_z(n)[0] + 0.15)

    def stair_headroom(self, n: int) -> float:
        """The clear height over tread ``n``: to the floor above, or to the roof's beams where the stairwell is open."""
        x0, x1, z0, z1 = self.stairwell
        za, zb = self.stair.tread_z(n)
        if x0 <= (self.stair.x0 + self.stair.x1) / 2.0 <= x1 and z0 <= (za + zb) / 2.0 <= z1:
            return self.ground_clear + self.floor_depth + self.upper_clear - self.stair.tread_top(n)
        return self.ground_clear - self.stair.tread_top(n)

    # ------------------------------------------------------------------ fixed blocks, routes and lights

    def blocks(self, level: int) -> list[Block]:
        """What is fixed to a floor: the stair on the ground floor and its balustrade, the hearths' aprons."""
        out: list[Block] = []
        if level == GROUND:
            s = self.stair
            out.append(Block('stair', GROUND, s.x0, s.x1, s.top, s.foot, 0.0, self.floor_up))
            for h in self.hearths():
                out.append(Block('hearth-%s' % h.room, GROUND, self.x_in - 0.45, self.x_in, h.z - h.width / 2.0, h.z + h.width / 2.0, 0.0, h.floor))
        else:
            x0, x1, z0, z1 = self.stairwell
            out.append(Block('stairwell', UPPER, x0, x1, z0, z1, self.floor_up, self.floor_up + 1.0))
        return out

    def lanes(self, level: int) -> list[Lane]:
        """The ways a walker keeps open, as polylines of ``(x, z)``: the line of doors down the ground floor, the way from each door to it, the corridor and each cell's door to it."""
        lanes: list[Lane] = []
        if level == GROUND:
            line = -2.4
            zs = [self.z_in - 1.2, *self.ground_edges(), -self.z_in + 1.2]
            lanes.append(Lane('enfilade', GROUND, tuple((line, z) for z in zs), 0.8))
            lanes.append(Lane('north-door', GROUND, ((0.0, self.z_out - 0.3), (0.0, self.stair_foot), (line, self.stair_foot - 0.6)), 0.8))
            stair = self.stair
            lanes.append(Lane('stair-foot', GROUND, ((0.0, self.stair_foot + 0.45), ((stair.x0 + stair.x1) / 2.0, self.stair_foot + 0.45)), 0.8))
            for o in self.openings(GROUND):
                if o.wall == 'west' and o.kind == 'door':
                    lanes.append(Lane(o.name, GROUND, ((-self.x_in + 0.1, o.centre), (line, o.centre)), 0.8))
            kitchen = next(o for o in self.openings(GROUND) if o.name.startswith('east-door-kitchen'))
            lanes.append(Lane('yard-door', GROUND, ((self.x_in - 0.1, kitchen.centre), (self.x_in - 1.6, kitchen.centre), (line, self.rooms()['kitchen'].z0 + 1.2)), 0.8))
        else:
            stair = self.stair
            lanes.append(Lane('oratory-aisle', UPPER, ((0.0, self.oratory_north - 0.3), (0.0, -19.0)), 0.8))
            lanes.append(Lane('stair-top', UPPER, (((stair.x0 + stair.x1) / 2.0, stair.top - 0.5), (0.0, self.landing_south + 0.5), (0.0, self.oratory_north + 0.6)), 0.8))
            for room in self.level_rooms(UPPER):
                if room.name.startswith(('cell-', 'abbess', 'sick', 'wash', 'linen')):
                    door = self.opening('%s-door' % room.name)
                    wall = self.wall_named(door.wall)
                    side = 1.0 if wall.pos < 0 else -1.0
                    lanes.append(Lane(door.name, UPPER, ((0.0, door.centre), (wall.pos + side * -0.7, door.centre)), 0.8))
        return lanes

    def lanterns(self) -> list[Lantern]:
        """The point lights: at most :data:`LIGHT_BUDGET` for the whole range, each in a room.

        The names in :data:`HANGING_LAMPS` are lit by a hanging oil lamp whose flame is at the light's height; the others are the hearths' fires, the
        abbess's candle and the lantern at the door.
        """
        warm = (1.0, 0.74, 0.46)
        fire = (1.0, 0.5, 0.2)
        up = self.floor_up
        rooms = self.rooms()

        def at(name: str, level: int, x: float, y: float, z: float, colour: tuple[float, float, float], intensity: float, reach: float, hang: float = 0.0) -> Lantern:
            return Lantern(name, level, x, y, z, colour, intensity, reach, hang)

        return [
            at('door-lantern', GROUND, 0.9, 2.6, self.z_out + 0.5, warm, 6.0, 6.0),
            at('hall', GROUND, -1.0, 2.45, 17.4, warm, 7.0, 8.0, 0.4),
            at('study-hearth', GROUND, self.x_in - 0.5, 1.0, 10.7, fire, 5.0, 7.0),
            at('study-lamp', GROUND, -0.5, 2.45, 10.5, warm, 9.0, 9.0, 0.5),
            at('library-north', GROUND, 0.0, 2.45, 3.4, warm, 8.0, 9.0, 0.5),
            at('library-south', GROUND, 0.0, 2.45, -0.2, warm, 8.0, 9.0, 0.5),
            at('refectory-north', GROUND, 0.0, 2.45, -6.0, warm, 8.0, 9.0, 0.5),
            at('refectory-south', GROUND, 0.0, 2.45, -9.4, warm, 8.0, 9.0, 0.5),
            at('kitchen-fire', GROUND, self.x_in - 0.6, 0.9, -13.5, fire, 7.0, 8.0),
            at('kitchen-lamp', GROUND, -0.6, 2.45, -14.2, warm, 7.0, 8.0, 0.5),
            at('landing', UPPER, -0.6, up + 2.65, 16.8, warm, 7.0, 8.0, 0.5),
            at('dormitory', UPPER, 0.0, up + 2.65, (self.landing_south + self.cell_edges()[-1]) / 2.0, warm, 7.0, 9.0, 0.4),
            at('abbess', UPPER, (rooms['abbess'].x0 + rooms['abbess'].x1) / 2.0, up + 1.0, (rooms['abbess'].z0 + rooms['abbess'].z1) / 2.0, warm, 4.0, 5.0),
            at('oratory', UPPER, 0.0, up + 2.65, -17.6, (1.0, 0.82, 0.6), 6.0, 7.0, 0.5),
        ]

    # ------------------------------------------------------------------ the covered walks

    @property
    def walk_posts(self) -> list[float]:
        """The ``z`` of each post of the covered walk, from the north end of the range to the south, spaced evenly."""
        count = self.walk_bays
        return [self.z_out - self.length * k / count for k in range(count + 1)]

    @property
    def walk_bays(self) -> int:
        """How many bays the covered walk along the front has: each between 3 and 4 m."""
        return round(self.length / 3.5)

    @property
    def walk_width(self) -> float:
        """The clear width of the covered walk, from the range's west face to the line of the posts."""
        return self.site.walk.width

    @property
    def walk_eave(self) -> float:
        """The height of the walk's lean-to roof at its outer edge."""
        return 3.0

    @property
    def walk_roof(self) -> float:
        """The height at which the lean-to roof meets the range's west wall."""
        return 4.0

