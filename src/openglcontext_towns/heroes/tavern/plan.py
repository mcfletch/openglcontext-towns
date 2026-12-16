"""Where everything in the Wyvern's Nest stands: the dimensions of the tower, the rings of the common room, and the angle of every opening.

The plan holds numbers and layout rules and nothing that draws, so the placing of columns, alcoves, tables and windows is
tested without a mesh. Lengths are metres, angles radians from +z toward +x (the front door is angle 0), and heights are
from the floor of the common room.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.rng import Stream

__all__ = ['TavernPlan', 'Table', 'Alcove', 'Window', 'RISE', 'SecretRoute', 'Tread', 'ROOM_ROLES', 'STEP_COUNT', 'SHAFT_RADIUS', 'NEWEL_RADIUS', 'HEADROOM',
           'RING_BEAM_DROP', 'TIMBER_DROP', 'GALLERY_DEPTH']

TAU = 2.0 * math.pi

#: The rise of one step of the stair along the wall.
RISE = 0.17
#: How far below ``TavernPlan.beams`` lie the undersides of the ring beam on the columns and of the radial timbers across it.
RING_BEAM_DROP = 0.4
TIMBER_DROP = 0.22
#: The thickness of the gallery's floor.
GALLERY_DEPTH = 0.26
#: The radius of the stone base of a column.
COLUMN_BASE = 0.4
#: How far the middle of each bench stands from the middle of its table.
BENCH_OFFSET = 0.6

#: What each room of the upper floor is for, in the order of the sorted partitions.
ROOM_ROLES = ('family', 'guest', 'guest', 'guest', 'landing')

#: The steps of a stair in the wall from the upper floor to the ground, the radius of its round shaft and of the newel the steps wind round.
STEP_COUNT = 42
SHAFT_RADIUS = 0.95
NEWEL_RADIUS = 0.18
#: The least clear height over a step.
HEADROOM = 2.0
#: The upper stage's arrow slits: the width outside and in the room, and the angle kept from the ends of an arc, and from a partition or a door.
UPPER_SLIT_WIDTH = 0.22
UPPER_SPLAY_WIDTH = 0.9
UPPER_SLIT_EDGE = math.radians(6.0)
UPPER_SLIT_CLEAR = math.radians(8.0)


def wrap(angle: float) -> float:
    """``angle`` in the range -pi to pi."""
    return (angle + math.pi) % TAU - math.pi


def separation(a: float, b: float) -> float:
    """The angle between two directions, 0 to pi."""
    return abs(wrap(a - b))


@dataclass(frozen=True)
class Alcove:
    """A recess in the thickness of the wall: its centre angle, width, depth, and the cloth that curtains it."""

    angle: float
    width: float
    depth: float
    curtain: str
    drawn: bool


@dataclass(frozen=True)
class Window:
    """A stained-glass window cut through the wall: its centre angle, the heights of sill and head, the width inside the room, and the glass in it."""

    angle: float
    sill: float
    head: float
    width: float
    glass: str


@dataclass(frozen=True)
class Table:
    """A trestle table with a bench each side: its centre and its yaw, the turn about +y that lays its long side along the tangent at its angle."""

    x: float
    z: float
    yaw: float


@dataclass(frozen=True)
class Tread:
    """One step of a winding stair: its number from the foot, the height of its top, and the angles about the shaft's axis at its descending edge and its far edge."""

    index: int
    top: float
    start: float
    end: float


@dataclass(frozen=True)
class SecretRoute:
    """A hidden way from a room of the upper floor to the foot of the tower: a doorway in the room's stone wall, a corridor and landing in the thickness of the wall, a winding stair in a round shaft, and a postern.

    Angles about the tower are radians from +z toward +x. The shaft's axis stands at ``axis_radius`` and ``shaft``, and the postern is
    outward of it at the same angle. The corridor runs along the wall's tangent at the door from the shaft to a corner, where a short
    passage turns through the wall to the room. About the shaft's axis ``psi`` is measured from the outward direction toward
    increasing tower angle, and a stair that winds toward increasing ``psi`` as it rises has ``turn`` +1.
    """

    name: str
    room: int
    door: float
    shaft: float
    r_in: float = 9.5
    r_out: float = 12.0
    axis_radius: float = 10.65
    upper_floor: float = 7.25
    door_width: float = 0.9
    door_height: float = 2.05
    postern_width: float = 0.8
    postern_height: float = 1.85
    lead_width: float = 0.9

    @property
    def postern(self) -> float:
        """The angle of the postern in the outer face."""
        return self.shaft

    @property
    def turn(self) -> int:
        """+1 where the treads wind toward increasing ``psi`` as they rise, -1 where toward decreasing."""
        return 1 if wrap(self.door - self.shaft) > 0.0 else -1

    @property
    def rise(self) -> float:
        """The height of one step."""
        return self.upper_floor / STEP_COUNT

    @property
    def axis(self) -> tuple[float, float]:
        """The ``(x, z)`` of the shaft's axis."""
        return (self.axis_radius * math.sin(self.shaft), self.axis_radius * math.cos(self.shaft))

    @property
    def corner(self) -> tuple[float, float]:
        """The ``(x, z)`` where the corridor meets the passage to the room: at the corridor's radius, under the door's angle."""
        return (self.axis_radius * math.sin(self.door), self.axis_radius * math.cos(self.door))

    @property
    def door_point(self) -> tuple[float, float]:
        """The ``(x, z)`` of the middle of the doorway in the room's face."""
        return (self.r_in * math.sin(self.door), self.r_in * math.cos(self.door))

    @property
    def inward(self) -> np.ndarray:
        """The unit ``(x, z)`` direction from the corner through the passage to the room."""
        return np.array([-math.sin(self.door), -math.cos(self.door)])

    @property
    def lead_direction(self) -> np.ndarray:
        """The unit ``(x, z)`` direction of the corridor, from the shaft toward its corner: the wall's tangent at the door."""
        tangent = np.array([math.cos(self.door), -math.sin(self.door)])
        return tangent if float((np.array(self.corner) - np.array(self.axis)) @ tangent) > 0.0 else -tangent

    def frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The axis and the unit directions outward and toward increasing tower angle, as ``(x, z)`` arrays."""
        return (np.array(self.axis), np.array([math.sin(self.shaft), math.cos(self.shaft)]),
                np.array([math.cos(self.shaft), -math.sin(self.shaft)]))

    def point(self, psi: float, radius: float, y: float = 0.0) -> np.ndarray:
        """The world point at angle ``psi`` and ``radius`` about the shaft's axis and height ``y``."""
        axis, outward, across = self.frame()
        flat = axis + radius * (math.cos(psi) * outward + math.sin(psi) * across)
        return np.array([flat[0], y, flat[1]])

    def psi_of(self, point: np.ndarray) -> float:
        """The angle about the shaft's axis of the ``(x, z)`` point."""
        axis, outward, across = self.frame()
        d = np.asarray(point, dtype='f8')[-2:] - axis if len(point) == 2 else np.array([point[0], point[2]]) - axis
        return math.atan2(float(d @ across), float(d @ outward))

    def corridor_mouth(self, lateral: float) -> np.ndarray:
        """The ``(x, z)`` where the line along the corridor ``lateral`` metres toward the room's side of its middle meets the shaft's wall."""
        axis, corner, ell = np.array(self.axis), np.array(self.corner), self.lead_direction
        q = corner + lateral * self.inward - axis
        along = float(q @ ell)
        s = along - math.sqrt(along * along - float(q @ q) + SHAFT_RADIUS ** 2)
        return corner + lateral * self.inward - s * ell

    @property
    def landing(self) -> tuple[float, float]:
        """The angles about the axis, as ``turn`` times ``psi``, between which the corridor opens into the shaft: the landing's descending edge, then its far edge."""
        edges = sorted(self.turn * self.psi_of(self.corridor_mouth(side * self.lead_width / 2.0)) for side in (-1.0, 1.0))
        return (edges[0], edges[1])

    @property
    def foot_half_angle(self) -> float:
        """Half the angle the postern's opening spans about the shaft's axis."""
        return math.asin(self.postern_width / 2.0 / SHAFT_RADIUS)

    @property
    def step_angle(self) -> float:
        """The angle one winding step turns through: the stair makes three turns and as far again as takes it from the foot's opening to the landing."""
        return (self.landing[0] + 6.0 * math.pi - self.foot_half_angle) / (STEP_COUNT - 1)

    @property
    def headroom(self) -> float:
        """The clear height over a tread: the whole steps in a turn, less the thickness of the step above."""
        return (math.floor(TAU / self.step_angle) - 1) * self.rise

    @property
    def tread_width(self) -> float:
        """The clear width of a tread, from the newel to the wall of the shaft."""
        return SHAFT_RADIUS - NEWEL_RADIUS

    @property
    def walking_radius(self) -> float:
        """The radius about the axis of the line a walker follows."""
        return (SHAFT_RADIUS + NEWEL_RADIUS) / 2.0

    @property
    def going(self) -> float:
        """The depth of a tread along the walking line."""
        return self.walking_radius * self.step_angle

    def treads(self) -> list[Tread]:
        """The steps from the foot up, as angles about the axis. The first begins where the postern's opening ends; the last is the landing, which spans the corridor's mouth."""
        first = self.turn * self.foot_half_angle
        out = [Tread(k + 1, (k + 1) * self.rise, first + self.turn * k * self.step_angle, first + self.turn * (k + 1) * self.step_angle)
               for k in range(STEP_COUNT - 1)]
        start = first + self.turn * (STEP_COUNT - 1) * self.step_angle
        out.append(Tread(STEP_COUNT, self.upper_floor, start, start + self.turn * (self.landing[1] - self.landing[0])))
        return out

    def lead_rects(self) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
        """The corridor and the passage to the room as footprints: ``(centre, unit direction, length, width)`` in ``(x, z)``."""
        mouth, corner, door = self.corridor_mouth(0.0), np.array(self.corner), np.array(self.door_point)
        ell = self.lead_direction
        end = corner + ell * self.lead_width / 2.0
        run = float(np.linalg.norm(end - mouth))
        into = door - corner
        reach = float(np.linalg.norm(into))
        return [((mouth + end) / 2.0, ell, run, self.lead_width), (corner + into / 2.0, into / reach, reach, self.door_width)]

    def lead_points(self, spacing: float) -> list[tuple[float, float]]:
        """Points ``spacing`` apart over the corridor and the passage, outside the shaft's own disc."""
        points = []
        axis = np.array(self.axis)
        for centre, direction, length, width in self.lead_rects():
            across = np.array([direction[1], -direction[0]])
            for s in np.arange(-length / 2.0, length / 2.0 + 1e-9, spacing):
                for t in np.arange(-width / 2.0, width / 2.0 + 1e-9, spacing):
                    p = centre + direction * s + across * t
                    if float(np.linalg.norm(p - axis)) > SHAFT_RADIUS:
                        points.append((float(p[0]), float(p[1])))
        return points

    def walking_line(self) -> list[np.ndarray]:
        """The line a walker follows from the doorway in the room's face to the sill of the postern, as ``(x, y, z)`` points that never rise."""
        top = self.upper_floor
        mouth = self.corridor_mouth(0.0)
        line = [np.array([self.door_point[0], top, self.door_point[1]]), np.array([self.corner[0], top, self.corner[1]]),
                np.array([mouth[0], top, mouth[1]])]
        for tread in reversed(self.treads()):
            line.append(self.point((tread.start + tread.end) / 2.0, self.walking_radius, tread.top))
        line.append(self.point(0.0, SHAFT_RADIUS, 0.0))
        line.append(np.array([self.r_out * math.sin(self.postern), 0.0, self.r_out * math.cos(self.postern)]))
        return line


@dataclass(frozen=True)
class TavernPlan:
    """The dimensions and layout of the tavern."""

    #: Inside radius of the tower, and its outside radius at the foot, and how much the face leans in a metre of height.
    r_in: float = 9.5
    r_out: float = 12.0
    batter: float = 0.03
    #: The height of the common room's ceiling boards, the underside of the radial timbers, and the top of the upper floor.
    ceiling: float = 7.1
    beams: float = 6.7
    upper_floor: float = 7.25
    #: Where the original stone stops being a full wall on the outside and the timber stage begins, and the eaves.
    stone_top: float = 8.1
    eaves: float = 12.7
    #: The hearth block: half its length along x and half its width along z.
    hearth_x: float = 1.7
    hearth_z: float = 1.1
    #: The cooking gap around the hearth, the lane staff walk in, and the bar's thickness.
    pots: float = 1.5
    lane: float = 1.2
    bar: float = 0.65
    #: The timber columns' ring, and the gallery: its height, rail and inner radius.
    column_ring: float = 8.0
    columns: int = 16
    gallery: float = 2.9
    gallery_in: float = 6.5
    rail: float = 1.0
    #: The front door.
    door_width: float = 2.2
    door_height: float = 2.7
    seed: int = 7

    @property
    def wall(self) -> float:
        """The thickness of the wall at the foot."""
        return self.r_out - self.r_in

    def outer_radius(self, y: float) -> float:
        """The outside radius at height ``y``: the face leans in as it rises, up to the stone's top."""
        return self.r_out - self.batter * max(0.0, min(y, self.stone_top))

    @property
    def front_door_z(self) -> float:
        """The z of the front door's leaves when they are shut."""
        return self.outer_radius(1.0) - 0.75

    @property
    def stadium(self) -> tuple[float, float]:
        """Half the length and half the width of the bar's outer face: the hearth, the cooking gap, the lane and the counter."""
        return (self.hearth_x + self.pots + self.lane + self.bar, self.hearth_z + self.pots + self.lane + self.bar)

    @property
    def column_angles(self) -> list[float]:
        """The angle of each column, the first half a step from the door so a column never stands in the doorway."""
        step = TAU / self.columns
        return [wrap(step * (k + 0.5)) for k in range(self.columns)]

    @property
    def stair(self) -> tuple[float, float]:
        """The angles at which the stair along the wall begins at the floor and reaches the gallery."""
        return (math.radians(9.0), math.radians(47.0))

    @property
    def mural_stair(self) -> tuple[float, float]:
        """The angle of the gallery door of the stair in the wall and of its door at the upper floor."""
        return (math.radians(-165.0), math.radians(-125.0))

    @property
    def mural_steps(self) -> int:
        """The steps of the stair in the wall."""
        return math.ceil((self.upper_floor - self.gallery) / 0.19)

    @property
    def upper_slit(self) -> tuple[float, float]:
        """The sill and head of an arrow slit of the upper stage, at the outside face."""
        return (self.upper_floor + 1.65, self.upper_floor + 2.85)

    @property
    def upper_splay(self) -> tuple[float, float]:
        """The sill and head of the same slit in the room."""
        return (self.upper_floor + 1.55, self.upper_floor + 2.95)

    @property
    def passage(self) -> float:
        """The angle of the passage through the wall to the annex's corridor."""
        return math.radians(90.0)

    @property
    def stable_door(self) -> float:
        """The angle of a small yard door in the rear wall of the common room's kitchen side."""
        return math.radians(180.0)

    @property
    def secret_routes(self) -> tuple[SecretRoute, ...]:
        """The hidden way out of the tower: from the family's room to a postern at the foot of the rear wall. The dormitory's way out is in the stable."""
        common = {'r_in': self.r_in, 'r_out': self.r_out, 'upper_floor': self.upper_floor, 'axis_radius': self.r_in + 1.15}
        return (SecretRoute('family', 0, math.radians(-99.5), math.radians(-110.0), **common),)

    @property
    def jobs_board_angle(self) -> float:
        """The angle, from the axis, of the jobs board that stands by the west end of the bar."""
        return math.atan2(-5.75, 2.2)

    @property
    def survivors(self) -> list[tuple[float, float]]:
        """The arcs of the upper stage where the old stone still stands, as angles in radians; the rest is timber and plaster."""
        return [(math.radians(a), math.radians(b)) for a, b in ((-30, 27), (58, 108), (-172, -118), (150, 180), (-112, -86))]

    def alcoves(self) -> list[Alcove]:
        """The curtained recesses round the wall, none in the way of the door, the stairs or the passage."""
        stream = Stream(self.seed, 'alcoves')
        keep_clear = [0.0, self.mural_stair[0], self.passage, self.stable_door]
        out = []
        count = 9
        for k in range(count):
            angle = wrap(math.radians(30.0) + k * TAU / count)
            if any(separation(angle, c) < math.radians(15.0) for c in keep_clear):
                continue
            if self.stair[0] - math.radians(15.0) < angle < self.stair[1] + math.radians(15.0):
                continue
            curtain = stream.child('curtain', k).choice(('velvet_red', 'velvet_red', 'velvet_green', 'velvet_blue'))
            out.append(Alcove(angle, 1.9, 1.75, curtain, stream.child('drawn', k).uniform(0, 1) < 0.45))
        return out

    def upper_slits(self) -> list[float]:
        """The angles of the arrow slits of the upper stage, in the arcs where the old stone stands: one or two to an arc, clear of the partitions, the doors, the stair in the wall and the broken teeth."""
        from openglcontext_towns.heroes.tavern.tower import broken_top
        from openglcontext_towns.heroes.tavern.upstairs import room_angles
        keep = [*room_angles(self), self.mural_stair[1], *[r.door for r in self.secret_routes]]
        out: list[float] = []
        for a0, a1 in self.survivors:
            steps = int((a1 - a0 - 2.0 * UPPER_SLIT_EDGE) / math.radians(2.0))
            candidates = [a0 + UPPER_SLIT_EDGE + k * math.radians(2.0) for k in range(steps + 1)]
            usable = [c for c in candidates if all(separation(c, k) > UPPER_SLIT_CLEAR for k in keep)
                      and not self._opens_into_the_stair(c)
                      and min(broken_top(self, c + d) for d in (-math.radians(2.0), 0.0, math.radians(2.0))) >= self.stone_top + 2.4]
            wanted = 2 if a1 - a0 > math.radians(45.0) else 1
            for k in range(wanted):
                target = a0 + (a1 - a0) * (k + 1) / (wanted + 1)
                options = [c for c in usable if all(separation(c, o) > math.radians(15.0) for o in out)]
                if options:
                    out.append(min(options, key=lambda c: abs(c - target)))
        return sorted(wrap(a) for a in out)

    def _opens_into_the_stair(self, angle: float) -> bool:
        """Whether a slit of the upper stage at ``angle`` would cut the stair in the wall, whose roof climbs above the slit's sill."""
        from openglcontext_towns.heroes.tavern.inside import MURAL_HEADROOM
        splay = math.asin(UPPER_SPLAY_WIDTH / 2.0 / self.r_in)
        door = math.asin(1.15 / 2.0 / self.r_in)
        start, end = self.mural_stair
        foot, head = start + door, end - door
        share = max(0.0, (self.upper_splay[0] - MURAL_HEADROOM - self.gallery) / (self.upper_floor - self.gallery))
        return angle + splay > foot + (head - foot) * share and angle - splay < end + door

    def alcove_face(self, alcove: Alcove) -> float:
        """How far from the axis the front of the alcove's lintel stands: what hangs over the alcove's mouth hangs inside this."""
        return math.sqrt(self.r_in ** 2 - (alcove.width / 2.0) ** 2) - 0.35

    def arrow_slits(self) -> list[float]:
        """The angles of the arrow slits of the lowest level: one through the back of each alcove, behind its booth."""
        return [alcove.angle for alcove in self.alcoves()]

    def windows(self) -> list[Window]:
        """The stained-glass windows of the mezzanine: one for each of the beasts, set into the wall above the gallery's floor and clear of the doors, the stairs and the hidden stairs' shafts."""
        beasts = ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')
        # the second entry of the stair in the wall keeps windows out from under its lower steps
        taken = [0.0, self.passage, self.stable_door, self.mural_stair[0], self.mural_stair[0] + math.radians(10.0), *self.stair, *[r.shaft for r in self.secret_routes]]
        candidates = [wrap(math.radians(5.0) + k * TAU / 36.0) for k in range(36)]
        chosen: list[float] = []
        for beast_index in range(len(beasts)):
            target = wrap(math.radians(20.0) + beast_index * TAU / len(beasts))
            best = min((c for c in candidates if all(separation(c, t) > math.radians(14.0) for t in taken + chosen)),
                       key=lambda c: separation(c, target))
            chosen.append(best)
        return [Window(angle, self.gallery + 0.15, self.gallery + 1.85, 1.5, 'glass_' + beast) for angle, beast in zip(chosen, beasts)]

    def bar_reach(self, angle: float) -> float:
        """How far the bar's customers' face, with its overhang, reaches from the axis along the ray at ``angle``."""
        from openglcontext_towns.heroes.masonry import rounded_loop
        sx, sz = self.stadium
        points = rounded_loop(sx + 0.1, sz + 0.1, 2.5, per_corner=12)
        dx, dz = math.sin(angle), math.cos(angle)
        best = 0.0
        for (ax, az), (bx, bz) in zip(points, points[1:] + points[:1]):
            ex, ez = bx - ax, bz - az
            det = dx * (-ez) - dz * (-ex)
            if abs(det) < 1e-9:
                continue
            t = (ax * (-ez) - az * (-ex)) / det
            u = (dx * az - dz * ax) / det
            if t > 0.0 and 0.0 <= u <= 1.0:
                best = max(best, t)
        return best

    def tables(self) -> list[Table]:
        """The trestle tables, in the ring between the bar and the columns, a bench along each long side, with room to walk between one and the next.

        None stands in front of the door, the passages or the jobs board, or beside the stair, where the floor inside the columns is the way past it.
        """
        out: list[Table] = []
        # the outer bench, half 0.15 deep, stops short of the bases of the columns
        furthest = self.column_ring - COLUMN_BASE - BENCH_OFFSET - 0.18
        stair_middle = (self.stair[0] + self.stair[1]) / 2.0
        stair_half = math.degrees(self.stair[1] - self.stair[0]) / 2.0
        keep_clear = [(0.0, 14.0), (self.passage, 12.0), (self.stable_door, 10.0), (self.jobs_board_angle, 12.0),
                      (stair_middle, stair_half + 14.0), (self.mural_stair[0], 8.0)]
        angle = math.radians(14.0)
        while angle < TAU + math.radians(14.0) - 1e-6:
            a = wrap(angle)
            radius = min((self.bar_reach(a) + self.column_ring) / 2.0 + 0.05, furthest)
            if not any(separation(a, centre) < math.radians(width) for centre, width in keep_clear):
                out.append(Table(radius * math.sin(a), radius * math.cos(a), a))
            angle += 3.4 / radius
        return out
