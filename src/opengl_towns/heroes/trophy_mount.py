"""Where the trophies of the common room hang, and the oak board, shelf and stays that hold them to the hearth.

The hearth's stack is an octagon of circumradius :data:`STACK_RADIUS` with a ridge toward the door and another toward the kitchen. Under it the
breast steps back, and the hearth block ends in a cornice whose flat top is a ledge. A mount is an oak board standing a hand's breadth in front of the ridge
with a shelf on the ledge, two struts bedded in the cornice and four iron stays into the stack and the breast. Its model origin is the ridge,
at :data:`BASE` metres above the floor; the model's own +z is away from the hearth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import band, bar, box, extrude, relief_panel, revolve
from opengl_towns.heroes.furnishings_vessels import candle

__all__ = ['AXE_AT', 'KIT_AT', 'LAMP_AT', 'bolt', 'STACK_RADIUS', 'BASE', 'BOARD_BACK', 'BOARD_FRONT', 'SHELF_TOP', 'LEDGE_BACK', 'Mount', 'build_mount', 'stack_face', 'w', 'candle_positions']

#: The circumradius of the octagonal stack above the hearth's breast, which is also how far its ridge stands from the hearth's axis.
STACK_RADIUS = 1.5
#: The height above the floor, in metres, of a mount model's y = 0: the underside of the cornice at the hearth block's front, where the struts end.
BASE = 2.2
#: Where the board's back face and its front face stand in front of the ridge.
BOARD_BACK, BOARD_FRONT = 0.05, 0.11
#: The top of the shelf in a mount model's y, and the depth the ledge gives it behind the ridge.
SHELF_TOP = 0.3
LEDGE_BACK = -0.4


#: Where the axe and the thief's kit hang on their boards, as ``(across, up)`` from the board's centre line and in a mount's y: the axe's haft sits
#: over the shelf; the kit stands to the right of the stand.
AXE_AT = (-0.06, SHELF_TOP + 0.08)
KIT_AT = (0.46, SHELF_TOP + 0.05)
#: Where a candle-light stands in front of a mount, as ``(up, out)`` in a mount's y and z: below the harness's hem, a little forward of its tabard.
LAMP_AT = (0.5, 0.85)


def w(world_y: float) -> float:
    """A mount model's y for the height ``world_y`` above the floor."""
    return world_y - BASE


def stack_face(x: float) -> float:
    """How far behind the ridge (negative) the octagon's face is at ``x`` across the ridge, up to the first vertex 1.06 m out."""
    vertex = STACK_RADIUS * math.sin(math.pi / 4.0)
    drop = STACK_RADIUS * (1.0 - math.cos(math.pi / 4.0))
    return -drop * min(abs(x), vertex) / vertex


@dataclass(frozen=True)
class Mount:
    """A board: how wide and how high it stands above the shelf, and where its stays reach the stack and the breast."""

    width: float
    height: float
    #: The heights of the upper stays (into the stack) and the lower ones (into the breast), in the model's y.
    upper_stay: float
    lower_stay: float
    #: The carved relief (``relief_wyvern``) set in the board's upper corners, or '' for none.
    relief: str = ''


def candle_positions(mount: Mount) -> list[tuple[float, float]]:
    """The ``(x, z)`` of the two candles on the shelf."""
    return [(s * (mount.width / 2.0 - 0.1), 0.3) for s in (-1, 1)]


def _arch(mount: Mount) -> list[tuple[float, float]]:
    """The board's outline, counter-clockwise from the lower left: straight sides and a shallow arched head."""
    half, top = mount.width / 2.0, SHELF_TOP + mount.height
    spring = top - 0.14
    arch = [(half * math.cos(math.pi * k / 8.0), spring + 0.14 * math.sin(math.pi * k / 8.0)) for k in range(9)]
    return [(-half, SHELF_TOP), (half, SHELF_TOP), *arch[:-1], (-half, spring)]


def bolt(f: Frame, x: float, y: float, z: float, radius: float, *, material: str = 'iron') -> None:
    """A round bolt head standing on a washer at ``(x, y, z)``, facing +z; a flat disc at detail 1 and nothing at detail 2."""
    if f.detail >= 2:
        return
    sides = 10 if f.detail == 0 else 5
    profile = [(0.0, 0.0), (radius * 1.5, 0.0), (radius * 1.5, 0.004), (radius, 0.004), (radius, 0.012), (radius * 0.6, 0.02), (0.0, 0.022)]
    revolve(f, material, (x, y, z), profile if f.detail == 0 else [profile[0], profile[1], profile[5], profile[6]], sides, axis=(0.0, 0.0, 1.0))


def build_mount(f: Frame, mount: Mount) -> None:
    """The board, its moulding, the shelf with its fascia, the struts, the stays and the two candles."""
    half = mount.width / 2.0
    top = SHELF_TOP + mount.height
    # the shelf rests on the ledge and reaches 0.4 in front of the board; its front carries a band of runes and a brass plaque
    box(f, 'oak_mid', (-half - 0.04, SHELF_TOP - 0.1, LEDGE_BACK), (half + 0.04, SHELF_TOP, 0.4), bevel=0.012, grain=0)
    if f.detail == 0:
        band(f, -half, half, SHELF_TOP - 0.085, SHELF_TOP - 0.015, 0.4005)
        box(f, 'oak_dark', (-half - 0.05, SHELF_TOP - 0.115, 0.38), (half + 0.05, SHELF_TOP - 0.1, 0.42), bevel=0.006, grain=0)
        f.quad('plaque_brass', (-0.13, SHELF_TOP - 0.092, 0.402), (0.13, SHELF_TOP - 0.092, 0.402), (0.13, SHELF_TOP - 0.008, 0.402), (-0.13, SHELF_TOP - 0.008, 0.402),
               uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        for sx in (-0.15, 0.15):
            bolt(f, sx, SHELF_TOP - 0.05, 0.402, 0.008, material='brass')
    # struts from the shelf's front corners down to the cornice
    for s in (-1, 1):
        x = s * (half - 0.14)
        bar(f, 'oak_dark', (x, SHELF_TOP - 0.1, 0.36), (x, 0.045, LEDGE_BACK + 0.02), 0.08, 0.075, bevel=0.01, up=(1.0, 0.0, 0.0))
    # the board: its arched silhouette 0.06 thick, a moulding round the edge, and a raised panel
    extrude(f, 'oak_mid', _arch(mount), (0.0, 0.0, BOARD_BACK), (1, 0, 0), (0, 1, 0), (0.0, 0.0, BOARD_FRONT - BOARD_BACK), grain=(0.0, 1.0, 0.0))
    if f.detail == 0:
        outline = _arch(mount)
        for k, (a, b) in enumerate(zip(outline, [*outline[1:], outline[0]])):
            if k == 0:
                continue
            bar(f, 'oak_dark', (a[0], a[1], BOARD_FRONT + 0.012), (b[0], b[1], BOARD_FRONT + 0.012), 0.05, 0.024, bevel=0.004, up=(0.0, 0.0, 1.0))
        if mount.relief:
            for sx in (-1, 1):
                relief_panel(f, mount.relief, sx * (half - 0.17), SHELF_TOP + mount.height * 0.66, BOARD_FRONT + 0.03, 0.2, moulding=0.02, depth=0.015)
        box(f, 'oak_dark', (-half + 0.07, SHELF_TOP, BOARD_FRONT), (half - 0.07, SHELF_TOP + 0.06, BOARD_FRONT + 0.012), bevel=0.004, grain=0)
        band(f, -half + 0.08, half - 0.08, SHELF_TOP + 0.01, SHELF_TOP + 0.055, BOARD_FRONT + 0.0125)
        for sx in (-1, 1):
            for y in (SHELF_TOP + 0.14, top - 0.34):
                bolt(f, sx * (half - 0.1), y, BOARD_FRONT + 0.012, 0.022)
    # iron stays: the upper pair into the stack's faces, the lower pair into the breast, and a bolt head on the board's front for each
    for s in (-1, 1):
        x = s * (half - 0.32)
        for y, depth in ((mount.upper_stay, stack_face(x)), (mount.lower_stay, -0.6)):
            bar(f, 'iron', (x, y, BOARD_BACK), (x, y, depth + 0.02), 0.026, 0.026, bevel=0.004)
            if f.detail == 0:
                box(f, 'iron', (x - 0.05, y - 0.05, depth), (x + 0.05, y + 0.05, depth + 0.02), bevel=0.004)
                bolt(f, x, y, BOARD_FRONT, 0.026)
    # a candle in a pewter dish at each end of the shelf
    for x, z in candle_positions(mount):
        revolve(f, 'pewter', (x, SHELF_TOP, z), [(0.0, 0.0), (0.04, 0.0), (0.065, 0.012), (0.068, 0.02), (0.06, 0.02), (0.056, 0.014), (0.0, 0.008)], 12 if f.detail == 0 else 6)
        candle(f, x, SHELF_TOP + 0.008, z, 0.14, 0.018)


def mount_massing_boxes(mount: Mount) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """The two boxes of the coarsest level: the board and the shelf, as ``(material, low, high)``."""
    half = mount.width / 2.0
    return [('oak_mid', (-half, SHELF_TOP, BOARD_BACK), (half, SHELF_TOP + mount.height, BOARD_FRONT)),
            ('oak_mid', (-half - 0.04, SHELF_TOP - 0.1, LEDGE_BACK), (half + 0.04, SHELF_TOP, 0.4))]

