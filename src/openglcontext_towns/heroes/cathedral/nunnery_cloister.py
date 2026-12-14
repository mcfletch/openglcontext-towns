"""The covered walks: the lean-to along the west face of the range, carried on oak posts on stone feet, and the gabled walk that crosses the garth from the church.

Both are in their own frames. The walk along the range is in the range's frame; the walk across the garth has its origin on the centre line at
the church end and runs toward +x.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.nunnery_plan import NunneryPlan
from openglcontext_towns.heroes.furnishings_base import bar, box
from openglcontext_towns.parts import EYE, gable_roof

__all__ = ['build_walk', 'build_cross_walk', 'walk_posts', 'CROSS_PITCH']

SLATE, RIDGE, EDGE = 'slate_heavy', 'slate_heavy_ridge', 'roof_edge'
POST = 0.26
PLATE = (0.2, 0.24)
CROSS_PITCH = 38.0


def walk_posts(plan: NunneryPlan, gap: tuple[float, float] | None = None) -> list[float]:
    """The ``z`` of each post of the walk along the range, from the north end to the south.

    Where the walk across the garth joins, in ``gap`` (its ``z`` extent), the posts near it are left out and a post stands at each side of the opening.
    """
    posts = plan.walk_posts
    if gap is None:
        return posts
    lo, hi = gap
    kept = [z for z in posts if not (lo - 0.45 < z < hi + 0.45)]
    return sorted([*kept, hi + 0.15, lo - 0.15], reverse=True)


def _post(frame: Frame, x: float, z: float, top: float) -> None:
    frame.box('nun_plinth', np.array([x - 0.24, 0.0, z - 0.24]), EYE, (0.48, 0.45, 0.48), faces='xXyYzZ')
    frame.box('stone_step', np.array([x - 0.27, 0.0, z - 0.27]), EYE, (0.54, 0.1, 0.54), faces='xXyYzZ')
    box(frame, 'oak_mid', (x - POST / 2, 0.45, z - POST / 2), (x + POST / 2, top, z + POST / 2), bevel=0.012, grain=1)


def build_walk(frame: Frame, plan: NunneryPlan, gap: tuple[float, float] | None = None) -> None:
    """The lean-to walk along the west face from the north end to the south: a flagged floor, a post and a pair of braces at each bay, a plate, rafters and a slate roof that falls away from the wall."""
    wall_x = -plan.x_out
    post_x = wall_x - plan.walk_width + POST / 2 + 0.05
    eave_x = wall_x - plan.walk_width - 0.3
    z0, z1 = plan.z_out, -plan.z_out
    eave, high = plan.walk_eave, plan.walk_roof
    slope = (high - eave) / (wall_x - eave_x)
    plate_y = eave + (post_x - eave_x) * slope - 0.28
    frame.quad('nun_flags', (wall_x - plan.walk_width, 0.015, z0), (wall_x, 0.015, z0), (wall_x, 0.015, z1), (wall_x - plan.walk_width, 0.015, z1), cell=3.0,
               u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    # the roof: the slope, its edge board, the underside and a lead flashing where it meets the wall
    frame.quad(SLATE, (eave_x, eave, z0 + 0.15), (eave_x, eave, z1 - 0.15), (wall_x, high, z1 - 0.15), (wall_x, high, z0 + 0.15), cell=2.0)
    frame.quad(EDGE, (eave_x - 0.001, eave - 0.1, z1 - 0.15), (eave_x - 0.001, eave - 0.1, z0 + 0.15), (eave_x - 0.001, eave, z0 + 0.15), (eave_x - 0.001, eave, z1 - 0.15))
    posts = walk_posts(plan, gap)
    if frame.detail >= 2:
        for z in posts:
            box(frame, 'oak_mid', (post_x - POST / 2, 0.0, z - POST / 2), (post_x + POST / 2, plate_y + 0.28, z + POST / 2), grain=1)
        return
    frame.quad('oak_weathered', (wall_x, high - 0.12, z0 + 0.15), (wall_x, high - 0.12, z1 - 0.15), (eave_x, eave - 0.12, z1 - 0.15), (eave_x, eave - 0.12, z0 + 0.15), cell=2.0)
    for z in posts:
        _post(frame, post_x, z, plate_y)
    # the plate along the posts, and rafters from the plate up to the wall
    box(frame, 'oak_dark', (post_x - PLATE[0] / 2, plate_y, z1), (post_x + PLATE[0] / 2, plate_y + PLATE[1], z0), bevel=0.01, grain=2)
    if frame.detail == 0:
        for z in posts:
            for sign in (-1.0, 1.0):
                if z1 <= z + sign * 0.55 <= z0:
                    bar(frame, 'oak_mid', (post_x, plate_y - 0.55, z), (post_x, plate_y, z + sign * 0.55), 0.1, 0.12, bevel=0.008, up=(1.0, 0.0, 0.0))
        count = int((z0 - z1) / 0.7)
        for k in range(count + 1):
            z = z0 - k * (z0 - z1) / count
            bar(frame, 'oak_dark', (wall_x, high - 0.12, z), (post_x, plate_y + 0.05, z), 0.1, 0.1, bevel=0.006, up=(0.0, 0.0, 1.0))


def build_cross_walk(frame: Frame, plan: NunneryPlan, length: float) -> None:
    """The walk from the church across the garth: ``length`` metres along +x from the church end, a flagged floor between two rows of posts every 3 m, a plate on each row and a gabled slate roof."""
    half = plan.site.cross_walk_width / 2.0
    frame.quad('nun_flags', (0.0, 0.015, half), (length, 0.015, half), (length, 0.015, -half), (0.0, 0.015, -half), cell=3.0, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    eave = 2.75
    count = max(2, round(length / 3.0))
    xs = [length * k / count for k in range(count + 1)]
    for x in xs[:-1] if frame.detail < 2 else xs[::2]:
        for sign in (-1.0, 1.0):
            _post(frame, x + 0.15, sign * (half - 0.2), eave)
    if frame.detail < 2:
        for sign in (-1.0, 1.0):
            box(frame, 'oak_dark', (0.0, eave, sign * (half - 0.2) - PLATE[0] / 2), (length, eave + PLATE[1], sign * (half - 0.2) + PLATE[0] / 2), bevel=0.01, grain=0)
        for x in xs:
            box(frame, 'oak_dark', (x - 0.06, eave, -half + 0.1), (x + 0.06, eave + 0.15, half - 0.1), grain=2)
    gable_roof(frame, tile=SLATE, edge=EDGE, x0=0.0, x1=length, z_back=-half - 0.1, z_front=half + 0.1, y_eave=eave + PLATE[1], ridge_axis='x', pitch=CROSS_PITCH, eave_over=0.3, gable_over=0.0,
               ridge_cap=RIDGE if frame.detail < 2 else None, cell=2.0)
