"""Where the wall, the gates and the furnishings of the Wyvern's Nest's court stand, as data.

The holding is a rectangle of fieldstone curtain wall that takes in the forecourt, the tower, the annex, the stable, the rear
court and the kitchen garden. Its east side starts and ends on the annex's corners and its west side on the stable's, so those
two buildings are part of the wall where they stand. Positions are in the tavern's frame (metres, origin at the tower's
centre, +z toward the street, +x to the right of someone facing the door). A wall model draws its length along its own x with
the outside toward +z; a piece's ``yaw`` turns that outside toward the world, so +z is the street front (yaw 0), +x the east
side (yaw 90 degrees), -z the rear (180 degrees) and -x the west side (-90 degrees).

The plan holds no mesh: :func:`wall_pieces` and :func:`court_spots` are lists of records and the rules they obey (the
street gate is wide enough for a cart, the ground at the hidden doors is clear, every bay meets the next) are tested as
arithmetic. :mod:`opengl_towns.heroes.court_models` draws each named piece.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from opengl_towns.heroes.tavern.plan import TavernPlan
from opengl_towns.rng import hash_u64

__all__ = ['HEIGHT', 'THICKNESS', 'PIER', 'BAY', 'FRONT_Z', 'REAR_Z', 'WEST_X', 'EAST_X', 'STREET_GATE', 'REAR_GATE', 'POSTERN', 'GATE_CLEAR',
           'Piece', 'Spot', 'Patch', 'wall_pieces', 'court_spots', 'keep_clear', 'court_lamps', 'footprint', 'inside_holding',
           'run_pieces', 'tower_foot', 'STABLE_STRIPS']

#: Height of the wall to the top of its coping, its thickness and the width of a pier, metres.
HEIGHT, THICKNESS, PIER = 2.8, 0.8, 1.3
#: The length of one bay of the wall before it is stretched or squeezed (up to 15 percent) to fit between two piers.
BAY = 4.0

#: Centre lines of the four sides: the street front, the rear, the west side against the stable and the east side against the annex.
FRONT_Z, REAR_Z, WEST_X, EAST_X = 23.0, -51.5, -21.8, 22.4

#: The street gate stands at x = 0 in the front; the rear gate in the rear wall at the end of the garden's path; the postern in the east side.
STREET_GATE = (0.0, FRONT_Z)
REAR_GATE = (0.0, REAR_Z)
POSTERN = (EAST_X, -20.0)
#: Clear width between the street gate's piers: a loaded cart is 3.5 m across.
GATE_CLEAR = 4.4
#: How far a gate model reaches either side of its centre line: its piers' outer faces.
GATE_REACH = {'street_gate': 3.8, 'rear_gate': 2.6, 'wall_postern': 1.6}

#: The porch's right pier (its outer face) and the plane its hanging sign's arm starts in; the skull's height above the door's lintel.
PORCH_PIER_X, PORCH_SIGN_Z, SKULL_Y = 2.45, 13.27, 3.05

#: The wall's ends at the buildings it joins: the stable's front and back corners (z) and the annex's (z), at the pier centres.
STABLE_FRONT, STABLE_BACK = -7.85, -14.6
ANNEX_FRONT, ANNEX_BACK = 5.4, -5.4


@dataclass(frozen=True)
class Piece:
    """One placed piece of the wall: the model's name, where its centre stands, the turn about +y and the stretch along its length."""

    name: str
    x: float
    z: float
    yaw: float = 0.0
    stretch: float = 1.0


@dataclass(frozen=True)
class Spot:
    """One furnishing of the court: the model's name, where its origin stands, its height above the ground and its turn."""

    name: str
    x: float
    z: float
    yaw: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class Patch:
    """A square of ground that is kept clear: its centre, its half-side and the turn of its sides."""

    x: float
    z: float
    half: float
    yaw: float = 0.0
    name: str = ''


def tower_foot(plan: TavernPlan, angle: float, reach: float = 1.6) -> tuple[float, float]:
    """The point on the ground ``reach`` metres out from the tower's foot at ``angle`` (from +z toward +x)."""
    r = plan.outer_radius(0.0) + reach
    return r * math.sin(angle), r * math.cos(angle)


def keep_clear(plan: TavernPlan | None = None) -> list[Patch]:
    """The 3 m by 3 m patch of ground at the foot of the tower where a hidden stair comes out, at -110 degrees."""
    plan = plan or TavernPlan()
    return [Patch(*tower_foot(plan, math.radians(angle)), 1.5, math.radians(angle), 'postern-%d' % angle) for angle in (-110.0,)]


#: Strips of ground the stable's stair and hidden door need: (x0, z0, x1, z1), 2 m deep along the front (the stall doors' side) and behind the rear wall.
STABLE_STRIPS = ((-21.5, -8.3, -11.3, -6.2), (-21.5, -16.4, -11.3, -14.2))


def _outward(yaw: float) -> tuple[float, float]:
    return math.sin(yaw), math.cos(yaw)


def run_pieces(a: tuple[float, float], b: tuple[float, float], yaw: float, *, first: int = 0) -> list[Piece]:
    """The bays and piers from ``a`` to ``b`` along a straight side, the centre lines of its two end piers.

    Bays are as near ``BAY`` long as the run allows, every one stretched to the same length; a pier stands on every second joint.
    ``first`` is the index of the run's first bay in the sequence that picks the bay models.
    """
    length = math.dist(a, b)
    count = max(1, round(length / BAY))
    out: list[Piece] = []
    ux, uz = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    for k in range(count):
        mid = (k + 0.5) * length / count
        out.append(Piece(bay_name(first + k), a[0] + ux * mid, a[1] + uz * mid, yaw, length / count / BAY))
    for k in range(2, count, 2):
        at = k * length / count
        out.append(Piece('wall_pier', a[0] + ux * at, a[1] + uz * at, yaw))
    return out


#: The bay models, in the order a run takes them. Most are plain; some carry ivy; one is mended with a patch of other stone.
BAYS = ('wall_bay_a', 'wall_bay_b', 'wall_bay_ivy', 'wall_bay_c', 'wall_bay_a', 'wall_bay_ivy', 'wall_bay_b', 'wall_bay_mended')


def bay_name(index: int) -> str:
    """The model of the ``index``-th bay of the wall, from a fixed shuffle so neighbours differ and the run is the same each time."""
    return BAYS[hash_u64(0x57a11, 'bay', index) % len(BAYS)]


def wall_pieces() -> list[Piece]:
    """Every piece of the wall: bays, piers, the gates and the postern, going round from the street gate's west side."""
    west_in, east_in = STREET_GATE[0] - GATE_REACH['street_gate'] + 0.3, STREET_GATE[0] + GATE_REACH['street_gate'] - 0.3
    pieces: list[Piece] = [Piece('street_gate', *STREET_GATE, 0.0)]
    pieces += run_pieces((WEST_X, FRONT_Z), (west_in, FRONT_Z), 0.0, first=0)
    pieces += run_pieces((east_in, FRONT_Z), (EAST_X, FRONT_Z), 0.0, first=20)
    # the east side: the front corner down to the annex, then from the annex's back corner to the rear corner, with the postern in it
    pieces += run_pieces((EAST_X, FRONT_Z), (EAST_X, ANNEX_FRONT), math.pi / 2, first=40)
    post_a, post_b = POSTERN[1] + GATE_REACH['wall_postern'] - 0.3, POSTERN[1] - GATE_REACH['wall_postern'] + 0.3
    pieces += run_pieces((EAST_X, ANNEX_BACK), (EAST_X, post_a), math.pi / 2, first=60)
    pieces += run_pieces((EAST_X, post_b), (EAST_X, REAR_Z), math.pi / 2, first=80)
    pieces.append(Piece('wall_postern', *POSTERN, math.pi / 2))
    # the rear: the garden's path runs out through the rear gate
    gate = REAR_GATE[0]
    pieces += run_pieces((EAST_X, REAR_Z), (gate + GATE_REACH['rear_gate'] - 0.3, REAR_Z), math.pi, first=100)
    pieces += run_pieces((gate - GATE_REACH['rear_gate'] + 0.3, REAR_Z), (WEST_X, REAR_Z), math.pi, first=120)
    pieces.append(Piece('rear_gate', *REAR_GATE, math.pi))
    # the west side: the rear corner to the stable's back corner, and the stable's front corner to the street front
    pieces += run_pieces((WEST_X, REAR_Z), (WEST_X, STABLE_BACK), -math.pi / 2, first=140)
    pieces += run_pieces((WEST_X, STABLE_FRONT), (WEST_X, FRONT_Z), -math.pi / 2, first=160)
    # the ends: a pier at each corner and where the wall meets a building
    for x, z, yaw in ((WEST_X, FRONT_Z, 0.0), (EAST_X, FRONT_Z, 0.0), (EAST_X, REAR_Z, math.pi), (WEST_X, REAR_Z, math.pi),
                      (EAST_X, ANNEX_FRONT, math.pi / 2), (EAST_X, ANNEX_BACK, math.pi / 2), (WEST_X, STABLE_FRONT, -math.pi / 2),
                      (WEST_X, STABLE_BACK, -math.pi / 2)):
        pieces.append(Piece('wall_pier', x, z, yaw))
    return pieces


def court_spots(plan: TavernPlan | None = None) -> list[Spot]:
    """Everything else of the court, by area: the forecourt's rails and trough, the stable's tying place, the woodyard, the back court."""
    plan = plan or TavernPlan()
    wall_in = FRONT_Z - THICKNESS / 2
    out: list[Spot] = [
        # the forecourt: rails for the guests' horses on either side of the way to the porch, a block to climb from, a trough with a pump
        Spot('hitching_rail', -9.0, 16.2), Spot('hitching_rail', 9.0, 16.2),
        Spot('hitching_rail', -10.5, wall_in - 0.9), Spot('hitching_rail', 10.5, wall_in - 0.9),
        Spot('mounting_block', -6.2, 16.9, 0.15), Spot('mounting_block', 6.4, 20.6, -0.2),
        Spot('trough_pump', -15.0, 17.5, math.pi / 2), Spot('hay_bundles', -14.8, 21.2, 0.3),
        Spot('hitching_ring', -6.0, wall_in, math.pi, 0.9), Spot('hitching_ring', 6.0, wall_in, math.pi, 0.9),
        Spot('horse_litter', -9.0, 17.0), Spot('horse_litter', 9.0, 17.0, 0.4), Spot('horse_litter', -10.5, wall_in - 1.7, 0.2),
        Spot('horse_litter', 10.5, wall_in - 1.7, -0.3),
        # before the stable: a rail, a trough, feed and a hay rack on the west wall; the strip along the stable's front stays clear
        Spot('hitching_rail', -18.8, -4.8), Spot('trough_wood', -15.8, -3.9, 0.1), Spot('hay_rack', WEST_X + THICKNESS / 2, -2.6, math.pi / 2),
        Spot('feed_sacks', -20.2, -3.4, 0.4), Spot('horse_litter', -18.8, -4.1, 0.2),
        # the woodyard against the stable's east gable
        Spot('woodpile', -10.12, -11.3, math.pi / 2), Spot('chopping_block', -6.6, -12.8, 0.4), Spot('drying_stack', -8.6, -17.0, 0.2),
        Spot('round_logs', -4.2, -17.8, -0.15), Spot('woodyard_barrow', -5.2, -15.3, 0.7),
        # the back court
        Spot('hen_coop', -15.0, -18.8, 0.3), Spot('kennel', 8.4, -14.8, -0.4), Spot('washing_line', 12.5, -19.5),
        # the signs: the painted board on a post outside the gate, the hanging sign on the porch's right pier and the skull over the door
        Spot('post_sign', -5.3, FRONT_Z + 1.4, 0.0),
        Spot('hanging_sign', PORCH_PIER_X, PORCH_SIGN_Z, 0.0),
        Spot('wyvern_skull', 0.0, plan.outer_radius(3.3) - 0.02, 0.0, SKULL_Y),
    ]
    return out


def court_lamps() -> list[tuple[str, float, float, float]]:
    """The lights of the court as (name, x, y, z): a lantern on each pier of the street gate."""
    reach = GATE_REACH['street_gate'] - 0.8
    return [('gate-%d' % k, k * reach, 3.1, FRONT_Z + 0.9) for k in (-1, 1)]


def footprint(spot: Spot, size: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """The axis-aligned box ``(x0, z0, x1, z1)`` that holds a spot's model of ``size`` (width, height, depth) after its turn."""
    c, s = abs(math.cos(spot.yaw)), abs(math.sin(spot.yaw))
    half_x = (size[0] * c + size[2] * s) / 2.0
    half_z = (size[0] * s + size[2] * c) / 2.0
    return spot.x - half_x, spot.z - half_z, spot.x + half_x, spot.z + half_z


def inside_holding(x: float, z: float, margin: float = 0.0) -> bool:
    """Whether the point lies inside the wall's inner faces, ``margin`` metres from them."""
    half = THICKNESS / 2.0 + margin
    return WEST_X + half <= x <= EAST_X - half and REAR_Z + half <= z <= FRONT_Z - half
