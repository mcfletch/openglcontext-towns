"""The stable's loft as the common sleeping room: its gable windows, the way up and the hidden way out, and where the beds stand.

Coordinates are the stable's own (the origin at the centre of its footprint, +z toward the stall doors, the floor at y = 0, the
loft's boards at y = :data:`~openglcontext_towns.heroes.stable.LOFT`). The hidden way out is a shaft in the rear corner of the tack nook, walled
in plaster, with a ladder from the loft to the ground; it opens in the loft through a trapdoor under strewn hay, and at the foot
through a low stone-faced door in the rear wall, at :data:`REAR_DOOR`.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import face
from openglcontext_towns.heroes.tavern import exterior_trim as xt
from openglcontext_towns.heroes.tavern.secret import SWING, LeafPose
from openglcontext_towns.parts import EYE, Opening, WallFrame, beam

__all__ = ['SHAFT', 'TRAP', 'REAR_DOOR', 'REAR_LEAF', 'TRAP_LEAF', 'rear_openings', 'floor_regions', 'build_shaft', 'build_gable_end', 'build_trapdoor_leaf',
           'loft_pose', 'GABLE_WINDOW', 'loft_headroom', 'STABLE_AT', 'LOFT_PIECES', 'GROUND_PIECES', 'RAISED', 'LOFT_LAMPS']

#: The inside of the shaft in the stable's rear corner: x from, x to, z from, z to.
SHAFT = (3.5, 4.3, -2.0, -1.1)
#: The opening in the loft's boards over the shaft, as x from, x to, z from, z to.
TRAP = (3.55, 4.25, -1.95, -1.15)
#: The low door in the rear wall: the x of its middle, its width and its height.
REAR_DOOR = (3.9, 0.7, 1.15)
#: The rear door's stone leaf, and the trapdoor's leaf as width, depth and thickness.
REAR_LEAF = (0.66, 1.12, 0.12)
TRAP_LEAF = (0.7, 0.8, 0.06)
#: The gable window: half its width, its sill and head, on the middle of each gable end.
GABLE_WINDOW = (0.36, 3.3, 4.3)

#: Where the stable stands in the tavern's frame, the same as its entry in the building's yard.
STABLE_AT = (-16.5, -11.5)
#: What stands in the loft: (model, x, z, yaw) in stable coordinates, on the loft's boards; and on the ground floor beneath.
LOFT_PIECES = (('bed_plain', -3.3, -0.9, math.pi / 2), ('bed_plain', -1.2, -0.9, math.pi / 2), ('bed_plain', 0.9, -0.9, math.pi / 2),
               ('bed_plain', -3.3, 0.9, -math.pi / 2), ('bed_plain', -1.2, 0.9, -math.pi / 2), ('pallet_straw', 3.35, 1.0, math.pi / 2),
               ('trestle_table', 1.15, 0.85, 0.0), ('bench', 1.15, 1.45, math.pi), ('footlocker', 2.55, -1.0, 0.0),
               ('peg_board', -4.5, 0.7, math.pi / 2), ('peg_board', -4.5, -0.7, math.pi / 2),
               ('boots_pair', -3.9, -0.9, 0.3), ('boots_pair', -1.8, 0.9, 2.6), ('boots_pair', 1.4, -0.9, 1.0), ('candle_dish', 1.0, 0.85, 0.0))
GROUND_PIECES = (('washing_trough', 3.7, 1.5, math.pi / 2),)
#: Pieces that stand on another piece, and how high.
RAISED = {'candle_dish': 0.78}
#: The loft's lights: (name, x, y, z) in stable coordinates.
LOFT_LAMPS = (('loft-table', 1.15, 3.4, 0.7), ('loft-beds', -2.2, 3.3, 0.0), ('loft-hatch', 3.8, 3.3, 0.6))


def loft_headroom(z: float, pitch_degrees: float = 44.0, eave: float = 2.55, loft: float = 2.6, thatch: float = 0.27) -> float:
    """The clear height over the loft's boards at depth ``z``, under the thatch."""
    ridge = eave + 2.5 * math.tan(math.radians(pitch_degrees))
    return ridge - thatch - abs(z) * math.tan(math.radians(pitch_degrees)) - loft


def rear_openings() -> list[tuple[float, float, float, float]]:
    """The opening in the rear wall's stone footing, as ``(x0, x1, y0, y1)`` for the footing's builder."""
    x, w, h = REAR_DOOR
    return [(x - w / 2.0, x + w / 2.0, 0.0, h)]


def floor_regions(hatch: tuple[float, float, float, float], half_x: float, half_z: float) -> list[tuple[float, float, float, float]]:
    """The rectangles of boards ``(z0, z1, x0, x1)`` that make the loft's floor with its two openings, the ladder's hatch and the trapdoor's."""
    t = TRAP
    return [(-half_z, t[2], -half_x, half_x), (t[2], t[3], -half_x, t[0]), (t[2], t[3], t[1], half_x), (t[3], hatch[2], -half_x, half_x),
            (hatch[2], hatch[3], -half_x, hatch[0]), (hatch[2], hatch[3], hatch[1], half_x), (hatch[3], half_z, -half_x, half_x)]


def build_shaft(frame: Frame, floor: float) -> None:
    """The shaft in the rear corner: plaster walls on its two open sides, a flagged floor, a ladder to the trapdoor, and the stone reveal of the low door in the rear wall."""
    x0, x1, z0, z1 = SHAFT
    top = floor - 0.12
    frame.box('plaster_smoked', np.array([x0 - 0.1, 0.0, z0]), EYE, (0.1, top, z1 - z0 + 0.1))
    frame.box('plaster_smoked', np.array([x0 - 0.1, 0.0, z1]), EYE, (x1 - x0 + 0.1, top, 0.1))
    frame.quad('stone_step', (x0, 0.02, z1), (x1, 0.02, z1), (x1, 0.02, z0), (x0, 0.02, z0))
    for z in (-1.7, -1.35):
        frame.box('oak_dark', np.array([x0 + 0.02, 0.0, z - 0.025]), EYE, (0.05, floor + 0.7, 0.05), long_axis=1)
    if frame.detail < 2:
        for k in range(10):
            y = 0.2 + k * 0.27
            frame.box('oak_mid', np.array([x0 + 0.02, y, -1.7]), EYE, (0.04, 0.04, 0.4), long_axis=2)
    # the reveal of the door through the footing: jambs, sill and a stone lintel, from the shaft's wall to the outer face
    cx, w, h = REAR_DOOR
    zi, zo = -2.0, -2.5
    for sx in (-1, 1):
        x = cx + sx * w / 2.0
        face(frame, 'stone_warm', [np.array(p) for p in ((x, 0.0, zi), (x, 0.0, zo), (x, h, zo), (x, h, zi))], np.array([-sx, 0.0, 0.0]))
    face(frame, 'stone_warm', [np.array(p) for p in ((cx - w / 2, h, zi), (cx + w / 2, h, zi), (cx + w / 2, h, zo), (cx - w / 2, h, zo))], np.array([0.0, -1.0, 0.0]))
    face(frame, 'stone_step', [np.array(p) for p in ((cx - w / 2, 0.02, zi), (cx + w / 2, 0.02, zi), (cx + w / 2, 0.02, zo - 0.02), (cx - w / 2, 0.02, zo - 0.02))],
         np.array([0.0, 1.0, 0.0]))
    frame.box('stone_blocks', np.array([cx - w / 2 - 0.12, h, zo - 0.04]), EYE, (w + 0.24, 0.18, 0.2), long_axis=0)
    # the rim of the trapdoor's opening, a low frame of boards
    t = TRAP
    for (a, b, c, d) in ((t[0], t[1], t[2] - 0.05, t[2]), (t[0], t[1], t[3], t[3] + 0.05), (t[0] - 0.05, t[0], t[2], t[3]), (t[1], t[1] + 0.05, t[2], t[3])):
        frame.box('oak_dark', np.array([a, floor, c]), EYE, (b - a, 0.05, d - c), long_axis=0)


def _piece(frame: Frame, material: str, xe: float, outward: float, z0: float, z1: float, y0: float, y1: float, half: float, height: float, eave: float) -> None:
    """The part of the gable's triangle between ``z0`` and ``z1`` and ``y0`` and ``y1``, drawn on both sides."""
    def reach(y: float) -> float:
        return half * (1.0 - (y - eave) / height)

    corners = []
    for y in (y0, y1):
        lo, hi = max(z0, -reach(y)), min(z1, reach(y))
        corners.append((lo, hi, y))
    (lo0, hi0, ya), (lo1, hi1, yb) = corners
    if hi0 - lo0 < 1e-4:
        return
    pts = [np.array((xe, ya, lo0)), np.array((xe, ya, hi0))]
    pts += [np.array((xe, yb, hi1))] if hi1 - lo1 < 1e-4 else [np.array((xe, yb, hi1)), np.array((xe, yb, lo1))]
    want = np.array([outward, 0.0, 0.0])
    face(frame, material, pts, want, u_axis=np.array([0.0, 0.0, 1.0]), v_up=np.array([0.0, 1.0, 0.0]))
    face(frame, material, pts, -want, u_axis=np.array([0.0, 0.0, 1.0]), v_up=np.array([0.0, 1.0, 0.0]))


def build_gable_end(frame: Frame, end: bool, half_x: float, half_z: float, eave: float, pitch: float) -> None:
    """A gable end of the stable with a leaded clear casement in the middle of it: plaster in pieces round the opening, framed in timber, the window's casing outside and in."""
    tan = math.tan(math.radians(pitch))
    height = half_z * tan
    outward = 1.0 if end else -1.0
    xe = outward * (half_x - 0.02)
    w, y0, y1 = GABLE_WINDOW
    plaster = 'plaster_smoked'
    _piece(frame, plaster, xe, outward, -half_z, half_z, eave, y0, half_z, height, eave)
    _piece(frame, plaster, xe, outward, -half_z, -w, y0, y1, half_z, height, eave)
    _piece(frame, plaster, xe, outward, w, half_z, y0, y1, half_z, height, eave)
    _piece(frame, plaster, xe, outward, -half_z, half_z, y1, eave + height, half_z, height, eave)
    right = np.array([0.0, 0.0, -outward])
    wall = WallFrame(np.array([outward * half_x, 0.0, 0.0]), right)
    window = Opening(-w, y0, w, y1, 'window')
    xt.casement(frame, wall, window)
    if frame.detail >= 2:
        return
    # the timbers: a tie beam, a king post above the window, a sill and head round it and two raking braces
    off = np.array([outward * 0.04, 0.0, 0.0])
    normal = np.array([outward, 0.0, 0.0])

    def timber(a: tuple[float, float], b: tuple[float, float], width: float) -> None:
        beam(frame, 'oak_dark', np.array([outward * half_x, a[1], a[0]]) + off, np.array([outward * half_x, b[1], b[0]]) + off, width, 0.12, normal)

    timber((-half_z + 0.05, eave + 0.1), (half_z - 0.05, eave + 0.1), 0.2)
    timber((0.0, y1 + 0.2), (0.0, eave + height - 0.12), 0.14)
    for z in (-w - 0.1, w + 0.1):
        timber((z, eave + 0.1), (z, y1 + 0.1), 0.1)
    for sgn in (-1, 1):
        timber((sgn * half_z * 0.97, eave + 0.15), (sgn * half_z * 0.4, eave + height * 0.55), 0.1)


def build_trapdoor_leaf(frame: Frame) -> None:
    """The trapdoor's leaf: boards of the loft's floor, hinged on the south edge, strewn with hay.

    The origin is the middle of the hinge edge on the boards' top surface, the leaf runs along +x and toward -z, hanging a little below the origin.
    """
    w, d, t = TRAP_LEAF
    rng = np.random.default_rng(1708)
    frame.box('oak_dark', np.array([-w / 2.0, -t, -d]), EYE, (w, t, d), long_axis=2)
    frame.box('iron', np.array([-w / 2.0 + 0.06, -t - 0.01, -0.02]), EYE, (0.12, 0.012, 0.18))
    frame.box('iron', np.array([w / 2.0 - 0.18, -t - 0.01, -0.02]), EYE, (0.12, 0.012, 0.18))
    frame.box('oak_dark', np.array([-w / 2.0, -t - 0.05, -d + 0.04]), EYE, (w, 0.05, 0.06), long_axis=0)
    if frame.detail >= 2:
        return
    for _ in range(34 if frame.detail == 0 else 10):
        x, z = float(rng.uniform(-w / 2.0 + 0.05, w / 2.0 - 0.05)), float(rng.uniform(-d + 0.05, -0.05))
        a = float(rng.uniform(0.0, math.pi))
        end = np.array([x + 0.14 * math.cos(a), 0.012, z + 0.14 * math.sin(a)])
        beam(frame, 'hay', np.array([x, 0.004, z]), end, 0.012, 0.008, np.array([0.0, 1.0, 0.0]))


def loft_pose(which: str, origin: tuple[float, float], floor: float) -> LeafPose:
    """The pose in the world of the loft's ``'door'`` (the trapdoor) or of the rear ``'postern'`` of the stable at ``origin`` as ``(x, z)``.

    The postern's model is the postern leaf with its hinge foot at the origin and its outer face at z = 0; it stands in the low doorway
    hinged on the side of larger x and swings outward. The trapdoor's model has the middle of its hinge edge at the origin; it lies in the
    opening and swings up about its hinge through the pose's pitch.
    """
    ox, oz = origin
    if which == 'postern':
        cx, w, _ = REAR_DOOR
        return LeafPose((ox + cx + w / 2.0 - 0.02, 0.0, oz - 2.5 + 0.1), math.pi, math.pi - SWING)
    t = TRAP
    return LeafPose((ox + (t[0] + t[1]) / 2.0, floor, oz + t[3]), 0.0, 0.0, math.radians(88.0))
