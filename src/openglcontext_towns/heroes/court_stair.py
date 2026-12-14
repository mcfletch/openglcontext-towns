"""The stone stair up to the wall-walk: a straight flight of twenty steps against the wall's inner face, with a landing at the top and a low kerb on the open side.

The model is centred on its footprint, 6.8 m long by 1.3 m wide, with the wall at local z = -0.65 and the stair standing out toward +z. The flight rises toward
-x from the ground at x = +3.4 to the walk's height (4.0 m) at x = -2.6, 0.2 m a step with a going of 0.3 m, and the landing runs on to x = -3.4. The steps are
worn lower in their middles. The stair's collider is the plain slope under it, so a walker climbs it as a ramp where the eye sees steps.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court import STAIR, WALK
from openglcontext_towns.heroes.court_wall import block_solid
from openglcontext_towns.heroes.furnishings_base import extrude
from openglcontext_towns.heroes.grounds import SEED, Stamps, noise, tone
from openglcontext_towns.parts import EYE
from openglcontext_towns.rng import Stream

__all__ = ['build_wall_stair', 'build_stair_collider', 'LENGTH', 'WIDTH', 'slope_height']

STEPS, RISER, GOING = STAIR
#: Length along the wall including the landing, and the width out from the wall.
LANDING = 0.8
LENGTH = STEPS * GOING + LANDING
WIDTH = 1.3
Z0 = -WIDTH / 2.0


def slope_height(x: float) -> float:
    """The height of the flight's surface at local ``x``: 0 at the foot (x = +3.4), rising 0.2 m for each 0.3 m, the walk's height from the top step on."""
    return float(min(max((LENGTH / 2.0 - x) / GOING * RISER, 0.0), STEPS * RISER))


def build_wall_stair(frame: Frame) -> None:
    """The flight, landing and kerb: see the module's description."""
    detail = frame.detail
    stream = Stream(SEED, 'wall_stair')
    foot = LENGTH / 2.0
    if detail >= 2:
        extrude(frame, 'stone_step', [(foot, 0.0), (-foot, 0.0), (-foot, WALK), (foot - STEPS * GOING, WALK)], (0.0, 0.0, Z0), (1, 0, 0), (0, 1, 0), (0, 0, WIDTH))
        return
    if detail == 1:
        groups = 5
        for g in range(groups):
            n = STEPS // groups
            x_hi = foot - g * n * GOING
            x_lo = x_hi - n * GOING
            top = (g + 1) * n * RISER
            frame.box('stone_step', np.array([x_lo, 0.0, Z0]), EYE, (x_hi - x_lo, top, WIDTH), faces='xXyYzZ', long_axis=0)
        frame.box('stone_step', np.array([-foot, 0.0, Z0]), EYE, (LANDING, WALK, WIDTH), faces='xXyYzZ', long_axis=0)
        frame.box('stone_grey', np.array([-foot, WALK, Z0 + WIDTH - 0.15]), EYE, (LANDING, 0.22, 0.15), faces='xXyYzZ')
        return
    for k in range(1, STEPS + 1):
        x_hi = foot - (k - 1) * GOING
        x_lo = x_hi - GOING
        top = k * RISER
        s = stream.child('step', k)
        tint = tone(s, 0.8, 1.0)
        # each tread is worn lower in its middle third than at its ends
        for z0, z1, dish in ((Z0, Z0 + WIDTH * 0.3, 0.0), (Z0 + WIDTH * 0.3, Z0 + WIDTH * 0.75, 0.016), (Z0 + WIDTH * 0.75, Z0 + WIDTH, 0.0)):
            frame.box('stone_step', np.array([x_lo, 0.0, z0]), EYE, (GOING, top - dish, z1 - z0), faces='xXyYzZ', long_axis=0, color=tint)
        frame.box('stone_grey', np.array([x_lo, top, Z0 + WIDTH - 0.15]), EYE, (GOING, 0.2, 0.15), faces='xXyYzZ', long_axis=0, color=tint)
    frame.box('stone_step', np.array([-foot, 0.0, Z0]), EYE, (LANDING, WALK, WIDTH), faces='xXyYzZ', long_axis=0)
    frame.box('stone_grey', np.array([-foot, WALK, Z0 + WIDTH - 0.15]), EYE, (LANDING, 0.22, 0.15), faces='xXyYzZ')
    rng = noise(stream.child('shape'))
    with Stamps(frame) as st:
        for k in range(14):
            s = stream.child('weed', k)
            st.cards(s.choice(('leaf_light', 'leaf')), (s.uniform(-foot, foot), 0.1, Z0 + WIDTH + s.uniform(0.0, 0.2)), 0.3, 0.22, yaw=s.uniform(0, 3), count=2,
                     colour=tone(s, 0.7, 1.0))
        small = block_solid(0.7)
        for k in range(8):
            s = stream.child('stone', k)
            size = s.uniform(0.04, 0.09)
            st.add('stone_grey', small, (s.uniform(-foot, foot), 0.0, Z0 + WIDTH + s.uniform(0.0, 0.25)), scale=(size, size * 0.7, size), roll=s.uniform(0, 6), wobble=rng, wobble_amount=0.08,
                   colour=tone(s, 0.6, 0.9), box_uv=True)


def build_stair_collider(frame: Frame) -> None:
    """The slope a walker climbs: a prism under the flight's line from the foot to the top step, with the landing level at the walk's height."""
    foot = LENGTH / 2.0
    extrude(frame, 'stone_rubble', [(foot, 0.0), (-foot, 0.0), (-foot, WALK), (foot - STEPS * GOING, WALK)], (0.0, 0.0, Z0 + 0.1), (1, 0, 0), (0, 1, 0), (0, 0, WIDTH - 0.2))
