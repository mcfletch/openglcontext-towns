"""Water and what stands on it: the river's surface, stone bridges, and wharves with cranes and boats."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.gothic import arch_opening, arch_rect
from opengl_towns.parts import WallFrame, beam, prism, wall_panel
from opengl_towns.props import barrel, crate
from opengl_towns.rng import Stream

__all__ = ['bridge', 'wharf', 'boat', 'crane']

UP = np.array([0.0, 1.0, 0.0])


def bridge(frame: Frame, a: np.ndarray, b: np.ndarray, deck_a: float, deck_b: float, width: float, water: float,
           stream: Stream, *, houses: bool = False) -> None:
    """A stone bridge from ``a`` to ``b`` (x, z): arched side walls, a parapet, a cobbled deck, cutwaters.

    With ``houses``, narrow timber houses stand along both sides of the roadway over the middle of the span,
    their backs overhanging the water.
    """
    along = np.array([b[0] - a[0], 0.0, b[1] - a[1]])
    length = float(np.linalg.norm(along))
    if length < 2.0:
        return
    u = along / length
    side = np.cross(UP, u)
    rise = max(deck_a, deck_b)
    spans = max(1, round(length / 7.0))
    span = length / spans
    base = water - 1.2
    height = rise - base
    for sgn in (-1, 1):
        n_out = side * sgn
        right = np.cross(UP, n_out)
        start = np.array([a[0], 0.0, a[1]]) + n_out * width / 2
        origin = start if float(np.dot(right, u)) > 0 else start + u * length
        wf = WallFrame(origin + UP * base, right)
        ops = [arch_rect(span * (k + 0.5) - span * 0.36, span * (k + 0.5) + span * 0.36, 0.0, 1.2, 1.0) for k in range(spans)]
        wall_panel(frame, 'stone_warm', wf, length, height, ops, reveal=0.6)
        for o in ops:
            arch_opening(frame, wf, o.s0, o.s1, 0.0, 1.2, stone='stone_blocks', sharp=1.0, reveal=0.6, glass=None, mouldings=1)
        frame.box('stone_blocks', wf.at(0.0, height, -0.55), np.stack([wf.right, wf.up, wf.normal]), (length, 1.0, 0.55))
    # the deck
    frame.quad('cobble_warm', tuple(np.array([a[0], deck_a + 0.02, a[1]]) - side * width / 2),
               tuple(np.array([b[0], deck_b + 0.02, b[1]]) - side * width / 2),
               tuple(np.array([b[0], deck_b + 0.02, b[1]]) + side * width / 2),
               tuple(np.array([a[0], deck_a + 0.02, a[1]]) + side * width / 2), cell=3.0, u_axis=u, v_up=side)
    if houses:
        bridge_houses(frame, a, b, rise + 0.02, width, stream)
    # the underside, so the arches show a soffit
    frame.quad('stone_warm', tuple(np.array([a[0], water + 1.1, a[1]]) + side * width / 2),
               tuple(np.array([b[0], water + 1.1, b[1]]) + side * width / 2),
               tuple(np.array([b[0], water + 1.1, b[1]]) - side * width / 2),
               tuple(np.array([a[0], water + 1.1, a[1]]) - side * width / 2), cell=4.0)


def bridge_houses(frame: Frame, a: np.ndarray, b: np.ndarray, deck: float, width: float, stream: Stream,
                  roadway: float = 5.0) -> None:
    """Two rows of narrow houses along a bridge, gables to the roadway, with a clear stretch at each end."""
    from opengl_towns.house import HouseSpec, build_house
    along = np.array([b[0] - a[0], b[1] - a[1]])
    length = float(np.linalg.norm(along))
    if length < 20.0:
        return
    u = along / length
    side = np.array([-u[1], u[0]])
    plasters = ('plaster_cream', 'plaster_white', 'plaster_ochre', 'plaster_pink', 'plaster_grey')
    for sgn in (-1, 1):
        face = -side * sgn                      # the way the fronts look: toward the roadway
        yaw = math.atan2(face[0], face[1])
        x_axis = np.array([math.cos(yaw), -math.sin(yaw)])
        t, k = 3.0, 0
        while t < length - 3.0:
            s = stream.child('bh', sgn, k)
            w = s.uniform(3.4, 5.0)
            if t + w > length - 3.0:
                break
            depth = s.uniform(3.6, 4.6)
            floors = s.integer(2, 4)
            spec = HouseSpec(width=w, depth=depth, storeys=(2.5, 2.3, 2.2)[:floors], jetty=(0.0, 0.45, 0.3)[:floors],
                             ridge_axis='z', pitch=52.0, plaster=s.choice(plasters), roof=s.choice(('roof_tile_red', 'roof_tile_brown')),
                             style=('panel', 'panel', 'close')[:floors], shutters=None, window_boxes=0.0, chimney='ridge', dormers=0,
                             ground='plaster', facade='timber', rear=False, plinth=0.0)
            centre = a + u * (t + w / 2)
            origin = centre + side * sgn * roadway / 2 - x_axis * w / 2
            f = Frame(frame.mesh, (float(origin[0]), deck, float(origin[1])), yaw, frame.weathering, detail=frame.detail)
            with f.active() if f.weathering is not None else _null():
                build_house(f, spec, s.child('house'))
            t += w + s.uniform(0.15, 0.9)
            k += 1


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def crane(frame: Frame, x: float, y: float, z: float, yaw: float) -> None:
    """A treadwheel harbour crane: a timber tower, a jib and a great wheel."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    for sx in (-1, 1):
        for sz in (-1, 1):
            p = base + u * sx * 1.1 + n * sz * 1.1
            beam(frame, 'oak_dark', p, base + UP * 6.0 + u * sx * 0.35 + n * sz * 0.35, 0.28, 0.28, n)
    for h in (1.5, 3.2, 4.8):
        for sx, sz, ex, ez in ((-1, -1, 1, -1), (1, -1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
            k = 1.0 - h / 6.5 * 0.7
            beam(frame, 'oak_dark', base + UP * h + u * sx * 1.1 * k + n * sz * 1.1 * k, base + UP * h + u * ex * 1.1 * k + n * ez * 1.1 * k, 0.16, 0.16, UP)
    beam(frame, 'oak_dark', base + UP * 5.6 - n * 1.0, base + UP * 7.6 + n * 4.2, 0.3, 0.3, u)
    beam(frame, 'iron', base + UP * 7.4 + n * 4.0, base + UP * 4.2 + n * 4.0, 0.03, 0.03, u)
    frame.box('oak_mid', base + UP * 4.0 + n * 3.9 - u * 0.2, np.stack([u, UP, n]), (0.4, 0.4, 0.4))
    # the wheel, a ring of spokes and a tread
    for k in range(10):
        a = 2 * math.pi * k / 10
        beam(frame, 'oak_dark', base + UP * 3.4 + n * (-0.3), base + UP * (3.4 + 2.2 * math.sin(a)) + n * (-0.3 + 2.2 * math.cos(a)) + u * 1.3, 0.14, 0.14, u)
        beam(frame, 'oak_dark', base + UP * 3.4 + n * (-0.3) - u * 1.3, base + UP * (3.4 + 2.2 * math.sin(a)) + n * (-0.3 + 2.2 * math.cos(a)) - u * 1.3, 0.14, 0.14, u)
    for k in range(18):
        a0, a1 = 2 * math.pi * k / 18, 2 * math.pi * (k + 1) / 18
        for off in (-1.3, 1.3):
            beam(frame, 'oak_mid', base + UP * (3.4 + 2.3 * math.sin(a0)) + n * (-0.3 + 2.3 * math.cos(a0)) + u * off,
                 base + UP * (3.4 + 2.3 * math.sin(a1)) + n * (-0.3 + 2.3 * math.cos(a1)) + u * off, 0.16, 0.16, u)


def boat(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, length: float = 6.0) -> None:
    """A clinker-built boat: a hull of overlapping strakes, ribs, thwarts, and perhaps a stack of cargo."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    stations = 9
    for k in range(stations - 1):
        t0, t1 = k / (stations - 1), (k + 1) / (stations - 1)
        w0, w1 = 1.1 * math.sin(math.pi * (0.06 + 0.88 * t0)) ** 0.7, 1.1 * math.sin(math.pi * (0.06 + 0.88 * t1)) ** 0.7
        l0, l1 = (t0 - 0.5) * length, (t1 - 0.5) * length
        lift0, lift1 = 0.45 * abs(2 * t0 - 1) ** 2.2, 0.45 * abs(2 * t1 - 1) ** 2.2
        for side in (-1, 1):
            for strake in range(3):
                f0, f1 = strake / 3, (strake + 1) / 3
                p00 = base + u * l0 + n * side * w0 * (0.35 + 0.65 * f0) + UP * (0.6 * f0 + lift0 - 0.2)
                p01 = base + u * l0 + n * side * w0 * (0.35 + 0.65 * f1) + UP * (0.6 * f1 + lift0 - 0.2)
                p10 = base + u * l1 + n * side * w1 * (0.35 + 0.65 * f0) + UP * (0.6 * f0 + lift1 - 0.2)
                p11 = base + u * l1 + n * side * w1 * (0.35 + 0.65 * f1) + UP * (0.6 * f1 + lift1 - 0.2)
                quad = (p00, p10, p11, p01) if side > 0 else (p10, p00, p01, p11)
                frame.quad('oak_weathered', *[tuple(p) for p in quad], cell=3.0)
    for frac in (-0.25, 0.0, 0.25):
        beam(frame, 'oak_dark', base + u * frac * length - n * 0.9 + UP * 0.35, base + u * frac * length + n * 0.9 + UP * 0.35, 0.22, 0.05, UP)
    frame.quad('oak_dark', tuple(base - u * length * 0.42 - n * 0.6 + UP * 0.12), tuple(base + u * length * 0.42 - n * 0.6 + UP * 0.12),
               tuple(base + u * length * 0.42 + n * 0.6 + UP * 0.12), tuple(base - u * length * 0.42 + n * 0.6 + UP * 0.12), cell=3.0)
    if stream.chance(0.6):
        for k in range(3):
            barrel(frame, tuple(base + u * (k - 1) * 0.9 + UP * 0.1), 0.3, 0.75)


def barge(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream, *, length: float = 16.0) -> None:
    """A river barge: a long clinker hull with a deckhouse, a mast and a square linen sail."""
    boat(frame, x, y, z, yaw, stream, length=length)
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    mast_at = base + u * length * 0.12
    height = length * 0.8
    beam(frame, 'oak_dark', mast_at, mast_at + UP * height, 0.16, 0.16, n)
    yard = mast_at + UP * height * 0.88
    beam(frame, 'oak_dark', yard - n * length * 0.22, yard + n * length * 0.22, 0.1, 0.1, UP)
    corners = [yard - n * length * 0.22, yard + n * length * 0.22, mast_at + n * length * 0.2 + UP * height * 0.3,
               mast_at - n * length * 0.2 + UP * height * 0.3]
    for order in (corners, corners[::-1]):
        frame.quad('sail', *[tuple(p) for p in order], cell=3.0)
    cabin = base - u * length * 0.28
    frame.box('oak_mid', cabin - n * 0.8 + UP * 0.2, np.stack([u, UP, n]), (length * 0.18, 1.3, 1.6), cell=3.0)
    frame.box('roof_planks', cabin - n * 0.9 + UP * 1.5 - u * 0.1, np.stack([u, UP, n]), (length * 0.18 + 0.2, 0.12, 1.8), cell=3.0)


def wharf(frame: Frame, shore: np.ndarray, out: np.ndarray, y_deck: float, water: float, stream: Stream, *,
          length: float = 18.0, reach: float = 3.4, crane_at: float | None = 0.5) -> None:
    """A timber quay along the bank at ``shore`` (x, z), reaching ``out`` (a unit vector over the water)."""
    out3 = np.array([out[0], 0.0, out[1]])
    along = np.cross(UP, out3)
    base = np.array([shore[0], y_deck, shore[1]]) - along * length / 2
    axes = np.stack([along, UP, out3])      # along x up = out, so the box runs from the bank over the water
    frame.box('oak_mid', base - UP * 0.12, axes, (length, 0.12, reach), long_axis=2, cell=4.0)
    for k in range(int(length / 2.2) + 1):
        for r in (0.3, reach - 0.3):
            p = base + along * k * 2.2 + out3 * r
            beam(frame, 'oak_dark', np.array([p[0], water - 1.5, p[2]]), np.array([p[0], y_deck + 0.8, p[2]]), 0.3, 0.3, along)
    beam(frame, 'oak_dark', base + out3 * (reach - 0.15) + UP * 0.1, base + along * length + out3 * (reach - 0.15) + UP * 0.1, 0.25, 0.25, UP)
    beam(frame, 'oak_dark', base + out3 * 0.3 + UP * 0.4, base + along * length + out3 * 0.3 + UP * 0.4, 0.3, 0.3, UP)
    for k in range(0, int(length / 3.0) + 1):
        p = base + along * k * 3.0 + out3 * (reach - 0.3)
        prism(frame, 'oak_dark', (p[0], y_deck, p[2]), 0.14, 0.85, sides=6)
    if crane_at is not None:
        p = base + along * length * crane_at + out3 * (reach * 0.5)
        crane(frame, p[0], y_deck, p[2], math.atan2(out3[0], out3[2]) + math.pi / 2)
    for k in range(3):
        s = stream.child('stack', k)
        p = base + along * s.uniform(0.1, 0.9) * length + out3 * s.uniform(0.6, reach - 0.8)
        if s.chance(0.5):
            barrel(frame, (p[0], y_deck, p[2]), 0.32, 0.85)
        else:
            crate(frame, (p[0], y_deck, p[2]), (0.7, 0.6, 0.6))
