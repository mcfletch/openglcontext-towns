"""Dirt and litter: mud patches, puddles, rubbish, hay, sacks and the stains that run down walls.

Everything is placed from a stream, so the same street is dirty in the same places every
time. Ground items sit a hair above the ground (``LIFT``) so they draw over it without
z-fighting.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.props import blob
from openglcontext_towns.rng import Stream

__all__ = ['LIFT', 'ground_color', 'blotch', 'puddle', 'litter_pile', 'stain', 'scatter_street']

#: How far above the ground a patch lies, in metres.
LIFT = 0.012


def meadow_color(seed: int) -> Callable[[np.ndarray, object], np.ndarray]:
    """A colour function for grass: broad light and dark swathes with a dry, yellower tint in places."""
    def color(points: np.ndarray, material: object) -> np.ndarray:
        x, z = points[:, 0], points[:, 2]
        swathe = fractal_noise(seed, x, z, 23.0, 3)
        broad = fractal_noise(seed + 1, x, z, 110.0, 2)
        dry = np.clip(fractal_noise(seed + 3, x, z, 40.0, 2) * 2.4 - 0.9, 0, 1)
        lush = np.clip(fractal_noise(seed + 7, x, z, 17.0, 2) * 2.2 - 1.0, 0, 1)
        shade = 0.55 + 0.45 * swathe + 0.25 * broad
        r = shade * (1 + 0.38 * dry - 0.12 * lush)
        g = shade * (1 + 0.08 * lush)
        b = shade * (1 - 0.45 * dry - 0.1 * lush)
        return np.stack([np.clip(r, 0, 1), np.clip(g, 0, 1), np.clip(b, 0, 1)], axis=1)
    return color


def ground_color(seed: int, wet: float = 0.5) -> Callable[[np.ndarray, object], np.ndarray]:
    """A colour function for ground quads: broad dark patches, wet hollows and a mud tint."""
    def color(points: np.ndarray, material: object) -> np.ndarray:
        x, z = points[:, 0], points[:, 2]
        patches = fractal_noise(seed, x, z, 9.0, 3)
        wetness = np.clip((fractal_noise(seed + 5, x, z, 5.0, 2) - 0.45) * 3.0, 0, 1) * wet
        shade = 0.62 + 0.55 * patches
        shade = shade * (1 - 0.35 * wetness)
        mud = np.clip(fractal_noise(seed + 9, x, z, 14.0, 2) * 1.6 - 0.55, 0, 1)
        r = shade * (1 - mud * 0.32)
        g = shade * (1 - mud * 0.45)
        b = shade * (1 - mud * 0.62)
        return np.stack([np.clip(r, 0, 1), np.clip(g, 0, 1), np.clip(b, 0, 1)], axis=1)
    return color


def _blob_outline(stream: Stream, cx: float, cz: float, radius: float, points: int = 12,
                  stretch: tuple[float, float] = (1.0, 1.0), angle: float = 0.0) -> list[tuple[float, float]]:
    out = []
    for k in range(points):
        a = 2 * math.pi * k / points
        r = radius * stream.uniform(0.65, 1.0)
        px, pz = math.cos(a) * r * stretch[0], math.sin(a) * r * stretch[1]
        ca, sa = math.cos(angle), math.sin(angle)
        out.append((cx + px * ca - pz * sa, cz + px * sa + pz * ca))
    return out


def blotch(mesh: MeshBuilder, material: str, cx: float, cz: float, y: float, radius: float, stream: Stream, *,
           stretch: tuple[float, float] = (1.0, 1.0), angle: float = 0.0, colour: tuple[float, float, float] | None = None) -> None:
    """An irregular flat patch lying on the ground: mud, a puddle, spilt straw."""
    ring = _blob_outline(stream, cx, cz, radius, 12, stretch, angle)
    # counter-clockwise seen from above is clockwise in (x, z) with z toward the viewer: wind for an upward face
    pts = [np.array([px, y + LIFT, pz]) for px, pz in ring][::-1]
    saved = mesh.warp
    mesh.warp = None
    try:
        mesh.polygon(material, pts, u_axis=np.array([1.0, 0, 0]), v_up=np.array([0, 0, -1.0]), color=colour)
    finally:
        mesh.warp = saved


def puddle(mesh: MeshBuilder, cx: float, cz: float, y: float, radius: float, stream: Stream) -> None:
    """A shallow puddle: a mud rim and dark still water over it that reflects the sky."""
    blotch(mesh, 'mud', cx, cz, y, radius * 1.25, stream.child('rim'), colour=(0.55, 0.45, 0.35))
    blotch(mesh, 'puddle', cx, cz, y + 0.004, radius, stream.child('water'),
           stretch=(1.0, stream.uniform(0.5, 0.9)), angle=stream.uniform(0, math.pi))


def litter_pile(frame: Frame, x: float, y: float, z: float, stream: Stream, kind: str = 'rubbish') -> None:
    """A heap of something on the ground: rubbish, hay, manure or sacks."""
    material = {'rubbish': 'rubbish', 'hay': 'hay', 'manure': 'manure', 'sacks': 'sack'}[kind]
    count = stream.integer(3, 6)
    for _ in range(count):
        r = stream.uniform(0.12, 0.28)
        blob(frame, material, (x + stream.uniform(-0.35, 0.35), y + r * 0.55, z + stream.uniform(-0.3, 0.3)), r,
             squash=0.65 if kind != 'sacks' else 0.9)
    if kind == 'rubbish':
        for _ in range(stream.integer(2, 4)):
            frame.box('oak_weathered', np.array([x + stream.uniform(-0.4, 0.4), y, z + stream.uniform(-0.3, 0.3)]),
                      np.array([[math.cos(0.5), 0, math.sin(0.5)], [0, 1, 0], [-math.sin(0.5), 0, math.cos(0.5)]]),
                      (stream.uniform(0.3, 0.7), 0.05, 0.07), long_axis=0)


def stain(frame: Frame, material: str, p0: Sequence[float], p1: Sequence[float], length: float,
          strength: float = 0.55, *, up: bool = False) -> None:
    """A streak that fades out down a wall from the edge ``p0``-``p1`` (local points) over ``length`` metres.

    The streak lies a hair proud of the wall and faces the same way; the caller passes the
    points in the order that winds it to face outward.
    """
    a, b = np.asarray(p0, dtype='f8'), np.asarray(p1, dtype='f8')
    drop = np.array([0.0, -length, 0.0])
    # lower-left, lower-right, upper-right, upper-left: faint at the lower edge, strongest at the top
    frame.quad(material, tuple(a + drop), tuple(b + drop), tuple(b), tuple(a), cell=0.4, fade=(0.0, strength))


def scatter_street(mesh: MeshBuilder, frame: Frame, *, x0: float, x1: float, z0: float, z1: float, y: float,
                   stream: Stream, mud: float = 1.0, litter: float = 1.0, puddles: float = 1.0) -> None:
    """Mud, puddles and litter over a rectangle of street."""
    area = abs(x1 - x0) * abs(z1 - z0)
    for _ in range(int(area / 14.0 * mud)):
        s = stream.child('mud', _)
        blotch(mesh, 'mud', s.uniform(x0, x1), s.uniform(z0, z1), y, s.uniform(0.5, 1.6), s,
               stretch=(s.uniform(1.0, 2.5), 1.0), angle=s.uniform(0, math.pi), colour=(0.75, 0.7, 0.65))
    for _ in range(int(area / 60.0 * puddles)):
        s = stream.child('puddle', _)
        puddle(mesh, s.uniform(x0, x1), s.uniform(z0, z1), y, s.uniform(0.35, 1.0), s)
    for _ in range(int(area / 45.0 * litter)):
        s = stream.child('litter', _)
        litter_pile(frame, s.uniform(x0, x1), y, s.uniform(z0, z1), s,
                    s.choice(('rubbish', 'hay', 'manure', 'sacks'), (3.0, 2.0, 1.5, 1.0)))
