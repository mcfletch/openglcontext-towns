"""Where everything in the Sleeping Wyrm stands: the dimensions of the tower, the rings of the common room, and the angle of every opening.

The plan holds numbers and layout rules and nothing that draws, so the placing of columns, alcoves, tables and windows is
tested without a mesh. Lengths are metres, angles radians from +z toward +x (the front door is angle 0), and heights are
from the floor of the common room.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from opengl_towns.rng import Stream

__all__ = ['TavernPlan', 'Table', 'Alcove', 'Window', 'RISE']

TAU = 2.0 * math.pi

#: The rise of one step of the stair along the wall.
RISE = 0.17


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
    """An opening through the wall: its centre angle, the heights of sill and head, the width, and the glass in it."""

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
class TavernPlan:
    """The dimensions and layout of the tavern."""

    #: Inside radius of the tower, and its outside radius at the foot, and how much the face leans in a metre of height.
    r_in: float = 9.5
    r_out: float = 12.0
    batter: float = 0.04
    #: The height of the common room's ceiling boards, the underside of the radial timbers, and the top of the upper floor.
    ceiling: float = 5.2
    beams: float = 4.8
    upper_floor: float = 5.35
    #: Where the original stone stops being a full wall on the outside and the timber stage begins, and the eaves.
    stone_top: float = 6.2
    eaves: float = 10.8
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
    door_width: float = 1.7
    door_height: float = 2.6
    seed: int = 7

    @property
    def wall(self) -> float:
        """The thickness of the wall at the foot."""
        return self.r_out - self.r_in

    def outer_radius(self, y: float) -> float:
        """The outside radius at height ``y``: the face leans in as it rises, up to the stone's top."""
        return self.r_out - self.batter * max(0.0, min(y, self.stone_top))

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
        return (math.radians(-150.0), math.radians(-125.0))

    @property
    def passage(self) -> float:
        """The angle of the passage through the wall to the annex's corridor."""
        return math.radians(90.0)

    @property
    def stable_door(self) -> float:
        """The angle of a small yard door in the rear wall of the common room's kitchen side."""
        return math.radians(180.0)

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
        keep_clear = [0.0, *self.stair, self.mural_stair[0], self.passage, self.stable_door]
        out = []
        count = 9
        for k in range(count):
            angle = wrap(math.radians(30.0) + k * TAU / count)
            if any(separation(angle, c) < math.radians(15.0) for c in keep_clear):
                continue
            curtain = stream.child('curtain', k).choice(('velvet_red', 'velvet_red', 'velvet_green', 'velvet_blue'))
            out.append(Alcove(angle, 1.9, 1.75, curtain, stream.child('drawn', k).uniform(0, 1) < 0.45))
        return out

    def windows(self) -> list[Window]:
        """The stained-glass windows of the common room: one for each of the beasts, set between the alcoves."""
        beasts = ('dragon', 'wyvern', 'serpent', 'wolf', 'basilisk', 'griffin')
        taken = [a.angle for a in self.alcoves()] + [0.0, self.passage, self.stable_door, self.mural_stair[0]]
        candidates = [wrap(math.radians(5.0) + k * TAU / 36.0) for k in range(36)]
        chosen: list[float] = []
        for beast_index in range(len(beasts)):
            target = wrap(math.radians(20.0) + beast_index * TAU / len(beasts) * 1.0)
            best = min((c for c in candidates if all(separation(c, t) > math.radians(11.0) for t in taken + chosen)),
                       key=lambda c: separation(c, target))
            chosen.append(best)
        return [Window(angle, 3.05, 4.75, 0.95, 'glass_' + beast) for angle, beast in zip(chosen, beasts)]

    def bar_reach(self, angle: float) -> float:
        """How far the bar's customers' face, with its overhang, reaches from the axis along the ray at ``angle``."""
        from opengl_towns.heroes.masonry import rounded_loop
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
        """The trestle tables, in the ring between the bar and the columns, a bench along each long side, clear of the door, the stair, the passages and the jobs board."""
        out: list[Table] = []
        keep_clear = [(0.0, 14.0), (self.passage, 12.0), (self.stable_door, 10.0), (self.jobs_board_angle, 12.0),
                      (self.stair[0], 6.0), (self.mural_stair[0], 8.0)]
        angle = math.radians(14.0)
        while angle < TAU + math.radians(14.0) - 1e-6:
            a = wrap(angle)
            radius = (self.bar_reach(a) + self.column_ring) / 2.0 + 0.05
            if not any(separation(a, centre) < math.radians(width) for centre, width in keep_clear):
                out.append(Table(radius * math.sin(a), radius * math.cos(a), a))
            angle += 3.05 / radius
        return out
