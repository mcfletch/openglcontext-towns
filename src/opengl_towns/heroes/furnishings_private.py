"""Furniture of the private rooms and the upper floor: settles, chairs, beds, chests, stands."""
from __future__ import annotations

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import (
    band, bar, box, extrude, furnishing, massing, nail, plank, relief_panel, revolve, turned_leg,
)

BODY = 'oak_mid'
TRIM = 'oak_dark'


def finial(f: Frame, x: float, y: float, z: float, scale: float = 1.0, material: str = TRIM) -> None:
    """A turned acorn finial standing on ``(x, y, z)``."""
    s = scale
    profile = [(0.022 * s, 0.0), (0.03 * s, 0.018 * s), (0.021 * s, 0.038 * s), (0.034 * s, 0.058 * s), (0.036 * s, 0.072 * s),
               (0.022 * s, 0.092 * s), (0.0, 0.1 * s)]
    if f.detail > 0:
        profile = [(0.022 * s, 0.0), (0.034 * s, 0.058 * s), (0.0, 0.1 * s)]
    revolve(f, material, (x, y, z), profile, 10 if f.detail == 0 else 6)


def cushion(f: Frame, material: str, x0: float, x1: float, y0: float, z0: float, z1: float, rise: float = 0.085) -> None:
    """A stuffed cushion resting on a seat at ``y0``: a rounded block with a domed top, ``rise`` metres high."""
    zc = (z0 + z1) / 2
    r = rise
    if f.detail > 0:
        section = [(zc, y0), (z1, y0), (z1 - 0.02, y0 + r), (z0 + 0.02, y0 + r), (z0, y0)]
        section = [(zc, y0), (z1, y0), (z1 - 0.02, y0 + r), (zc, y0 + r), (z0 + 0.02, y0 + r), (z0, y0)]
    else:
        section = [(zc, y0), (z1 - 0.015, y0), (z1, y0 + r * 0.15), (z1 + 0.004, y0 + r * 0.45), (z1 - 0.025, y0 + r * 0.82),
                   (z1 - 0.1, y0 + r * 0.97), (zc, y0 + r), (z0 + 0.1, y0 + r * 0.97), (z0 + 0.025, y0 + r * 0.82), (z0 - 0.004, y0 + r * 0.45),
                   (z0, y0 + r * 0.15), (z0 + 0.015, y0)]
    extrude(f, material, section, (x0, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (x1 - x0, 0, 0), grain=(0.0, 0.0, 1.0))
    if f.detail == 0:
        for k in range(3):
            x = x0 + (x1 - x0) * (k + 0.5) / 3
            box(f, 'brass', (x - 0.011, y0 + r - 0.008, zc - 0.011), (x + 0.011, y0 + r + 0.006, zc + 0.011), bevel=0.003)


@furnishing('settle', (1.7, 1.4, 0.6), 'a high-backed bench with a carved dragon panel, turned finials, arms darkened by hands and a red velvet cushion')
def settle(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.85, 0.0, -0.3), (0.85, 0.5, 0.3)), (BODY, (-0.85, 0.5, -0.3), (0.85, 1.38, -0.22)),
                (TRIM, (-0.85, 0.5, -0.3), (-0.77, 0.72, 0.3)), (TRIM, (0.77, 0.5, -0.3), (0.85, 0.72, 0.3)))
        return
    # base: end boards, a panelled front, the seat
    for s in (-1, 1):
        x0, x1 = (0.775, 0.85) if s > 0 else (-0.85, -0.775)
        box(f, BODY, (x0, 0.0, -0.3), (x1, 0.5, 0.3), bevel=0.01, grain=1)
        box(f, BODY, (x0, 0.5, -0.3), (x1, 1.3, -0.22), bevel=0.01, grain=1)
        box(f, BODY, (x0 + 0.015, 0.5, -0.22), (x1 - 0.015, 0.72, 0.24), bevel=0.008, grain=1)
        # arm, darkened by hands, and the turned post under its front
        bar(f, TRIM, (s * 0.8125, 0.74, -0.27), (s * 0.8125, 0.74, 0.31), 0.095, 0.045, bevel=0.012)
        turned_leg(f, BODY, s * 0.8125, 0.265, 0.5, 0.72, 0.034)
        finial(f, s * 0.8125, 1.3, -0.26)
        nail(f, (s * 0.8125, 0.755, 0.2), size=0.012)
    box(f, TRIM, (-0.775, 0.0, 0.26), (0.775, 0.06, 0.3), bevel=0.008, grain=0)
    # front: top rail with runes, two stiles, three raised panels
    box(f, BODY, (-0.775, 0.38, 0.26), (0.775, 0.45, 0.3), bevel=0.008, grain=0)
    band(f, -0.74, 0.74, 0.39, 0.44, 0.3005)
    box(f, BODY, (-0.775, 0.06, 0.26), (0.775, 0.12, 0.3), bevel=0.008, grain=0)
    for x in (-0.26, 0.26):
        box(f, BODY, (x - 0.035, 0.12, 0.26), (x + 0.035, 0.38, 0.3), bevel=0.008, grain=1)
    for x0, x1 in ((-0.74, -0.295), (-0.225, 0.225), (0.295, 0.74)):
        box(f, TRIM, (x0, 0.14, 0.275), (x1, 0.36, 0.292), bevel=0.01, grain=1)
    plank(f, BODY, -0.78, 0.78, 0.45, 0.5, -0.24, 0.3, cup=0.005, worn=[(-0.78, -0.4), (-0.15, 0.2), (0.45, 0.78)], worn_material='oak_weathered')
    cushion(f, 'velvet_red', -0.46, 0.46, 0.5 + 0.005, -0.2, 0.27)
    # back: boards on both sides of the panel, rails, crest
    for x0 in np.arange(-0.77, 0.77, 0.2):
        for lo, hi in ((x0, min(x0 + 0.195, 0.77)),):
            if abs((lo + hi) / 2) < 0.2:
                continue
            box(f, BODY, (lo, 0.12, -0.3), (hi, 1.18, -0.24), bevel=0.007, grain=1)
    box(f, BODY, (-0.2, 0.12, -0.3), (0.2, 1.18, -0.24), bevel=0.004, grain=1)
    relief_panel(f, 'relief_dragon', 0.0, 0.84, -0.225, 0.3, frame_material=TRIM, moulding=0.03, depth=0.005)
    box(f, TRIM, (-0.78, 0.53, -0.3), (0.78, 0.6, -0.2), bevel=0.01, grain=0)
    band(f, -0.74, 0.74, 0.54, 0.59, -0.1995)
    crest = [(0.0, 1.18), (0.775, 1.18), (0.775, 1.27), (0.6, 1.29), (0.38, 1.32), (0.18, 1.36), (0.0, 1.375), (-0.18, 1.36), (-0.38, 1.32),
             (-0.6, 1.29), (-0.775, 1.27), (-0.775, 1.18)]
    extrude(f, BODY, crest, (0.0, 0.0, -0.3), (1, 0, 0), (0, 1, 0), (0, 0, 0.075), grain=(1.0, 0.0, 0.0))
    band(f, -0.5, 0.5, 1.2, 1.265, -0.2245)
    for x in (-0.38, 0.38):
        nail(f, (x, 1.23, -0.226), size=0.014)
