"""Tools of the draper's counter: a pair of shears and the brass rule let into a counter's edge."""
from __future__ import annotations

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, extrude
from openglcontext_towns.heroes.trades.draper_cloth import sub_frame
from openglcontext_towns.heroes.trades.shapes import lathe, ring

__all__ = ['NAIL', 'ELL', 'draw_shears', 'brass_rule', 'thread_spool']

#: A nail, the draper's unit of cloth: two and a quarter inches in metres.
NAIL = 0.05715
#: An ell, 20 nails (45 inches).
ELL = 20 * NAIL


def _blade(f: Frame, x_pivot: float, z_pivot: float, sign: float, y: float) -> None:
    """One half of a pair of shears: a blade running from the pivot toward +x and a shank and bow toward -x, at height ``y``."""
    thickness = 0.0045
    blade = [(0.0, 0.0), (0.12, 0.0), (0.136, sign * 0.0065), (0.001, sign * 0.0215)]
    extrude(f, 'steel_bright', blade, (x_pivot, y, z_pivot), (1, 0, 0), (0, 0, 1), (0.0, thickness, 0.0))
    shank = [(0.0, 0.0), (-0.052, sign * 0.012), (-0.052, sign * 0.0215), (0.001, sign * 0.0215)]
    extrude(f, 'steel_blued', shank, (x_pivot, y, z_pivot), (1, 0, 0), (0, 0, 1), (0.0, thickness, 0.0))
    ring(f, 'steel_blued', (x_pivot - 0.081, y + thickness / 2, z_pivot + sign * 0.026), 0.0215, 0.0042, axis='y', sides=5 if f.detail == 0 else 3,
         segments=12 if f.detail == 0 else 6)


def draw_shears(f: Frame, position: tuple[float, float, float] = (0.0, 0.0, 0.0), yaw: float = 0.0) -> None:
    """A pair of cloth shears lying open with its pivot at ``position`` and its blades pointing along +x turned ``yaw``.

    The shears are 0.24 long, 0.126 across and 0.013 high, resting 2 mm above ``position``. Detail 1 has simpler bows and no rivet.
    """
    g = sub_frame(f, (position[0], position[1] + 0.002, position[2]), yaw)
    _blade(g, 0.0, 0.012, 1.0, 0.0)
    _blade(sub_frame(g, (0.0, 0.0045, -0.012)), 0.0, 0.0, -1.0, 0.0)
    if f.detail == 0:
        disc(g, 'brass', (0.0, 0.0094, 0.0), 0.0045, 8)
        bar(g, 'steel_blued', (0.0, 0.0, 0.0), (0.0, 0.0094, 0.0), 0.006, 0.006)


def brass_rule(f: Frame, x0: float, y: float, z: float, length: float = ELL, *, width: float = 0.02) -> None:
    """A brass strip let into a flat top at height ``y``, its front edge at depth ``z``, from ``x0`` for ``length`` along x.

    Its marks are a nail apart (``NAIL``), every fifth one longer, with a brass stud at each end. Detail 1 draws the strip and
    detail 2 leaves it out.
    """
    if f.detail >= 2:
        return
    box(f, 'brass', (x0, y - 0.002, z - width), (x0 + length, y + 0.0015, z), bevel=0.0006, grain=0)
    if f.detail > 0:
        return
    top = y + 0.0016
    marks = int(round(length / NAIL))
    for k in range(marks + 1):
        long = k % 5 == 0
        x = x0 + k * NAIL
        reach = width * (0.62 if long else 0.34)
        f.quad('iron', (x - 0.0008, top, z), (x + 0.0008, top, z), (x + 0.0008, top, z - reach), (x - 0.0008, top, z - reach))
    for x in (x0 + 0.01, x0 + length - 0.01):
        disc(f, 'brass', (x, y + 0.0018, z - width / 2), 0.0045, 6)


def thread_spool(f: Frame, base: tuple[float, float, float], thread: str, *, columns: int = 10) -> None:
    """A turned wooden spool wound with ``thread`` (a material name) standing on ``base``, 0.052 across and 0.065 high."""
    x, y, z = base
    flange, core, wound = 0.026, 0.009, 0.021
    profile = [(0.0, 0.0), (flange, 0.0), (flange, 0.004), (core, 0.006), (core, 0.059), (flange, 0.061), (flange, 0.065), (0.0, 0.065)]
    lathe(f, 'oak_mid', (x, y, z), profile, columns, crease=60.0)
    lathe(f, thread, (x, y, z), [(core, 0.006), (wound, 0.007), (wound * 1.04, 0.0325), (wound, 0.058), (core, 0.059)], columns, crease=60.0)
