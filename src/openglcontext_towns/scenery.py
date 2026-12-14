"""Street furniture and scenery: lamp posts, planters, fountains, rocks, ruins, plank walkways and stone embankments."""
from __future__ import annotations

import math

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import rotation_y
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.props import blob, ivy_patch
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['lamp_post', 'planter', 'fountain', 'rock', 'rock_cluster', 'ruin', 'plank_walk', 'embankment']

UP = np.array([0.0, 1.0, 0.0])
EYE = np.eye(3)


def lamp_post(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, height: float = 3.3) -> None:
    """An iron-banded timber post with a curled bracket and a glowing lantern, its arm reaching toward ``yaw``."""
    del stream
    height = round(height, 2)
    frame.part(('lamp_post', height), lambda f: _lamp_post(f, height), (x, y, z), yaw)


def _lamp_post(frame: Frame, height: float) -> None:
    out = np.array([0.0, 0.0, 1.0])
    base = np.zeros(3)
    beam(frame, 'oak_dark', base, base + UP * height, 0.15, 0.15, np.array([1.0, 0.0, 0.0]))
    frame.box('stone_dark', base - np.array([0.16, 0.0, 0.16]), EYE, (0.32, 0.3, 0.32))
    for h in (0.9, height - 0.5):
        frame.box('iron', base + UP * h - np.array([0.09, 0.0, 0.09]), EYE, (0.18, 0.06, 0.18))
    arm = base + UP * (height - 0.2) + out * 0.55
    beam(frame, 'iron', base + UP * (height - 0.25), arm, 0.05, 0.05, UP)
    beam(frame, 'iron', base + UP * (height - 0.9), base + UP * (height - 0.3) + out * 0.5, 0.04, 0.04, UP)
    lantern = arm - UP * 0.42
    frame.box('lamp', lantern - np.array([0.1, 0.0, 0.1]), EYE, (0.2, 0.32, 0.2))
    for dx in (-0.11, 0.11):
        for dz in (-0.11, 0.11):
            beam(frame, 'iron', lantern + np.array([dx, 0.0, dz]), lantern + np.array([dx, 0.34, dz]), 0.025, 0.025, UP)
    prism(frame, 'iron', tuple(lantern + UP * 0.34), 0.17, 0.16, sides=4, radius_top=0.02)


def planter(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, length: float = 1.0) -> None:
    """A timber box of soil, greenery and flowers. Eight plantings are built, and a planter is one of them."""
    variant = stream.integer(0, 7)
    length = round(length, 1)
    frame.part(('planter', length, variant), lambda f: _planter(f, length, Stream(11, 'planter', length, variant)), (x, y, z), yaw)


def _planter(frame: Frame, length: float, stream: Stream) -> None:
    u = np.array([1.0, 0.0, 0.0])
    n = np.array([0.0, 0.0, 1.0])
    x = y = z = 0.0
    axes = np.stack([u, UP, n])
    base = np.array([x, y, z]) - u * length / 2 - n * 0.2
    frame.box('oak_mid', base, axes, (length, 0.42, 0.4), long_axis=0)
    frame.box('oak_dark', base + UP * 0.4, axes, (length, 0.04, 0.4))
    leaves = ('leaf', 'leaf_light', 'ivy_light')
    for k in range(5):
        centre = np.array([x, y, z]) + u * (-length / 2 + length * (k + 0.5) / 5) + UP * 0.55
        blob(frame, stream.child('l', k).choice(leaves), tuple(centre), stream.child('r', k).uniform(0.16, 0.24), squash=0.9)
        if stream.child('f', k).chance(0.6):
            blob(frame, 'flower_pink' if stream.child('c', k).chance(0.5) else 'flower_white', tuple(centre + UP * 0.2 + n * 0.04), 0.07)


def fountain(frame: Frame, x: float, y: float, z: float, stream: Stream, *, radius: float = 1.7) -> None:
    """A stone fountain: an eight-sided basin with a kerb and water, a pedestal, a bowl and a jet."""
    sides = stream.choice((6, 8, 10))
    prism(frame, 'stone_blocks', (x, y, z), radius, 0.62, sides=sides, cap=False)
    prism(frame, 'stone_dark', (x, y + 0.62, z), radius + 0.08, 0.1, sides=sides)
    prism(frame, 'puddle', (x, y + 0.5, z), radius - 0.12, 0.02, sides=sides)
    prism(frame, 'stone_blocks', (x, y + 0.5, z), 0.3, 1.0, sides=sides, radius_top=0.22)
    prism(frame, 'stone_blocks', (x, y + 1.45, z), 0.62, 0.22, sides=sides, radius_top=0.82)
    prism(frame, 'puddle', (x, y + 1.62, z), 0.7, 0.02, sides=sides)
    prism(frame, 'stone_blocks', (x, y + 1.5, z), 0.1, 0.55, sides=6, radius_top=0.07)
    prism(frame, 'stone_dark', (x, y + 2.0, z), 0.12, 0.1, sides=6)


#: How many different stones of each material are made; every rock is one of them, turned and sized.
STONES = 8


def rock(frame: Frame, x: float, y: float, z: float, radius: float, stream: Stream, material: str = 'stone_rubble') -> None:
    """A boulder of ``radius`` metres at (x, y, z) sunk part way into the ground, with a smaller one against it.

    Each is a stone of the engine's ``natural.stone``: flat discs pressed into a sphere, then lumped and grained. The stones are
    built once and placed as many times as there are rocks.
    """
    for k in range(2):
        s = stream.child('lump', k)
        r = radius * (1.0 if k == 0 else s.uniform(0.4, 0.65))
        ox, oz = (0.0, 0.0) if k == 0 else (s.uniform(-0.7, 0.7) * radius, s.uniform(-0.7, 0.7) * radius)
        _boulder(frame, material, x + ox, y, z + oz, r, s)


def _stone(material: str, variant: int) -> Primitive:
    """Stone number ``variant`` of ``material``, about the origin and about a metre in radius."""
    from OpenGLContext.scenegraph import natural
    rng = np.random.default_rng(Stream('stone', material, variant).integer(0, 2 ** 31 - 1))
    geometry = natural.stone(rng, (1.0, rng.uniform(0.75, 1.0), rng.uniform(0.9, 1.2)), divisions=2)
    return Primitive({'POSITION': geometry.positions, 'NORMAL': geometry.normals, 'TEXCOORD_0': geometry.texcoords,
                      'TANGENT': geometry.tangents}, np.asarray(geometry.indices, dtype='u4'))


def _boulder(frame: Frame, material: str, x: float, y: float, z: float, r: float, stream: Stream) -> None:
    variant = stream.integer(0, STONES - 1)
    yaw = stream.uniform(0.0, math.tau)
    centre = (x, y + 0.15 * r, z)
    component = frame.cached(('stone', material, variant), lambda f: f.mesh.add_primitive(material, _stone(material, variant)))
    if component is not None:
        frame.place(component, centre, yaw, r)
        return
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_y(frame.yaw + yaw) * r
    matrix[:3, 3] = frame.point(centre)
    frame.mesh.add_primitive(material, _stone(material, variant), matrix)


def rock_cluster(frame: Frame, x: float, y: float, z: float, spread: float, stream: Stream, count: int = 4) -> None:
    """``count`` boulders scattered within ``spread`` metres of (x, z)."""
    for k in range(count):
        s = stream.child('r', k)
        a = s.uniform(0.0, math.tau)
        d = s.uniform(0.0, spread)
        rock(frame, x + math.cos(a) * d, y, z + math.sin(a) * d, s.uniform(0.45, 1.2), s, s.choice(('stone_rubble', 'stone_granite')))


def ruin(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, width: float = 6.5, depth: float = 5.0) -> None:
    """A roofless house of broken walls: runs of stone whose tops step down to rubble, a window gap, fallen beams and ivy."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    origin = np.array([x, y, z])
    runs = ((origin, u, width, 0), (origin + u * width, n, depth, 1), (origin, n, depth, 2))
    for start, direction, length, k in runs:
        columns = int(length / 0.55)
        peak = stream.child('peak', k).uniform(2.4, 3.8)
        decay = stream.child('decay', k).uniform(-1.0, 1.0)
        for i in range(columns):
            t = i / max(columns - 1, 1)
            height = max(0.3, peak * (1 - 0.8 * abs(t - 0.5 - 0.35 * decay)) * stream.child('h', k, i).uniform(0.55, 1.0))
            if 0.4 < t < 0.55 and k == 0:
                height = min(height, 0.9)           # a window sill left where the opening was
            p = start + direction * (i * length / columns)
            normal = cross(direction, UP)
            frame.box('stone_rubble', p - normal * 0.25, np.stack([direction, UP, normal]), (length / columns + 0.02, height, 0.5), cell=2.0)
    for k in range(7):
        sk = stream.child('rubble', k)
        rock(frame, x + sk.uniform(0.5, width - 0.5), y, z + sk.uniform(0.5, depth - 0.5), sk.uniform(0.25, 0.55), sk)
    for k in range(3):
        sk = stream.child('beam', k)
        a = origin + u * sk.uniform(1.0, width - 1.0) + n * sk.uniform(1.0, depth - 1.0)
        beam(frame, 'oak_weathered', a + UP * 0.15, a + u * sk.uniform(-1.8, 1.8) + n * sk.uniform(-1.8, 1.8) + UP * sk.uniform(0.15, 0.9), 0.18, 0.14, UP)
    ivy_patch(frame, origin + n * 0.26 + u * 0.3, u, width * 0.45, 2.0, n, stream.child('ivy'), density=0.8)
    ivy_patch(frame, origin + n * 0.3 + u * 0.1, n, depth * 0.5, 1.8, -u, stream.child('ivy2'), density=0.6)


def plank_walk(frame: Frame, a: np.ndarray, b: np.ndarray, y: float, stream: Stream, *, width: float = 1.15) -> None:
    """A walkway of planks with a rail along each side, from ``a`` to ``b`` (x, z) at height ``y``."""
    a3, b3 = np.array([a[0], y, a[1]]), np.array([b[0], y, b[1]])
    along = b3 - a3
    length = float(np.linalg.norm(along))
    if length < 1.0:
        return
    u = along / length
    n = cross(UP, u)
    axes = np.stack([u, UP, n])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    for k in range(int(length / 0.22)):
        s = stream.child('p', k)
        frame.box('oak_weathered', a3 + u * (k * 0.22) - axes[2] * width / 2 + UP * s.uniform(-0.01, 0.015), axes,
                  (0.2, 0.05, width + s.uniform(-0.05, 0.05)), long_axis=2)
    for side in (-1, 1):
        for k in range(int(length / 1.4) + 1):
            p = a3 + u * min(k * 1.4, length) + axes[2] * side * (width / 2 - 0.04)
            beam(frame, 'oak_dark', p, p + UP * 1.0, 0.07, 0.07, u)
        beam(frame, 'oak_dark', a3 + axes[2] * side * (width / 2 - 0.04) + UP * 1.0, b3 + axes[2] * side * (width / 2 - 0.04) + UP * 1.0, 0.07, 0.06, UP)
    beam(frame, 'oak_dark', a3 - UP * 0.1 - axes[2] * width / 2, b3 - UP * 0.1 - axes[2] * width / 2, 0.12, 0.14, UP)
    beam(frame, 'oak_dark', a3 - UP * 0.1 + axes[2] * width / 2, b3 - UP * 0.1 + axes[2] * width / 2, 0.12, 0.14, UP)


def embankment(frame: Frame, a: np.ndarray, b: np.ndarray, y_low: float, y_top: float, *, thickness: float = 0.55) -> None:
    """A rubble wall holding a bank, from the foot at ``y_low`` to a coping at ``y_top``, along the line a-b (x, z)."""
    a3, b3 = np.array([a[0], 0.0, a[1]]), np.array([b[0], 0.0, b[1]])
    along = b3 - a3
    length = float(np.linalg.norm(along))
    if length < 0.2 or y_top - y_low < 0.1:
        return
    u = along / length
    axes = np.stack([u, UP, cross(u, UP)])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    frame.box('stone_rubble', a3 + UP * y_low - axes[2] * thickness / 2, axes, (length + 0.05, y_top - y_low, thickness), cell=2.0)
    frame.box('stone_dark', a3 + UP * y_top - axes[2] * (thickness / 2 + 0.06), axes, (length + 0.05, 0.14, thickness + 0.12))
