"""Parts the butcher's props and the meat, fish and dairy goods share: iron hooks, sausage strings, stave vessels, boards, blades and rounded cuts."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TypedDict

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, box, extrude, face, obox, unit
from openglcontext_towns.heroes.organics import ORGANICS, load_organic, place_organic, stored
from openglcontext_towns.heroes.trades.shapes import lathe, lumpiness, parametric, smooth_path, tube
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['count', 'turned', 'rounded_block', 'taper', 'board', 'resample', 'sausage_string', 's_hook', 'stave_vessel', 'blade', 'cleaver', 'knife',
           'hanger_stand', 'ring_strap', 'place_coarser', 'oriented', 'Turn']


def count(f: Frame, fine: int, coarse: int, far: int) -> int:
    """``fine`` at detail 0, ``coarse`` at detail 1 and ``far`` at detail 2."""
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


def turned(x: float, z: float, yaw: float) -> tuple[float, float]:
    """The point ``(x, z)`` turned ``yaw`` radians about the vertical axis, in the sense the shapes' ``turn`` argument turns."""
    return x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)


def _power(value: float, exponent: float) -> float:
    return 0.0 if abs(value) < 1e-9 else math.copysign(abs(value) ** exponent, value)


def rounded_block(f: Frame, material: str, centre: Point, half: Point, *, roundness: float = 0.3, columns: int = 12, rows: int = 8,
                  base: float | None = None, turn: float = 0.0) -> None:
    """A solid block of half-sizes ``half`` with flat faces and rounded edges, a superellipsoid: a pat of butter, a slab of bacon, a chop.

    ``roundness`` runs from 0 (a box) to 1 (an ellipsoid). ``base`` sets the height of the underside, and ``turn`` is a rotation about y.
    """
    c = np.asarray(centre, dtype='f8')
    a, b, d = (float(v) for v in half)
    if base is not None:
        c = c.copy()
        c[1] = base + b
    cs, sn = math.cos(turn), math.sin(turn)

    def shape(u: float, v: float) -> np.ndarray:
        omega, eta = 2 * math.pi * u, math.pi * (v - 0.5)
        ring = _power(math.cos(eta), roundness)
        x = a * ring * _power(math.cos(omega), roundness)
        z = d * ring * _power(math.sin(omega), roundness)
        return c + np.array([x * cs + z * sn, b * _power(math.sin(eta), roundness), -x * sn + z * cs])

    parametric(f, material, shape, columns, rows, centre=c, mapping='blend')


def board(f: Frame, x: float, z: float, width: float, depth: float, *, y: float = 0.0, thickness: float = 0.022, yaw: float = 0.0,
          material: str = 'oak_mid') -> float:
    """A chamfered wooden board standing on height ``y`` at ``(x, z)``, ``width`` along x before it is turned ``yaw``; returns the height of its top."""
    axes = np.array([[math.cos(yaw), 0.0, -math.sin(yaw)], [0.0, 1.0, 0.0], [math.sin(yaw), 0.0, math.cos(yaw)]])
    obox(f, material, (x, y + thickness / 2, z), axes, (width / 2, thickness / 2, depth / 2), bevel=0.004, grain=0)
    return y + thickness


def resample(points: Sequence[Point], total: int) -> list[np.ndarray]:
    """``total`` points spaced evenly in length along the polyline through ``points``."""
    p = np.asarray(points, dtype='f8')
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    at = np.linspace(0.0, lengths[-1], total)
    return [np.array([np.interp(s, lengths, p[:, axis]) for axis in range(3)]) for s in at]


def sausage_string(f: Frame, points: Sequence[Point], links: int, radius: float, *, material: str = 'sausage', ends: bool = True) -> None:
    """A string of ``links`` sausages of ``radius`` along a smooth curve through ``points``, each link bulging between two tied ends.

    The curve is drawn as one tube whose radius swells and narrows, so the whole string is shaded as one surface; ``ends`` draws a short
    twist of hemp cord beyond each end.
    """
    per_link = count(f, 4, 3, 2)
    path = smooth_path(points, 6)
    centreline = resample(path, links * per_link + 1)
    radii = []
    for k in range(len(centreline)):
        phase = (k % per_link) / per_link if k < len(centreline) - 1 else 1.0
        radii.append(radius * (0.38 + 0.62 * math.sin(math.pi * phase) ** 0.55))
    tube(f, material, centreline, radii, count(f, 5, 4, 3))
    if ends and f.detail < 2:
        for tip, neighbour in ((centreline[0], centreline[1]), (centreline[-1], centreline[-2])):
            tube(f, 'hemp', [tip, tip + unit(tip - neighbour) * radius * 1.3], 0.0035, 3, caps=False)


def s_hook(f: Frame, pole: Point, drop: float, *, wire: float = 0.0055, over: float = 0.04, curl: float = 0.022) -> np.ndarray:
    """An iron S-hook hung over a rail running along x through ``pole``, its shaft ``drop`` long; returns the point its lower curl carries a load at.

    The upper curl of radius ``over`` goes round the rail, so the hook's plane is the one across the rail; the lower curl, of radius
    ``curl``, opens upward toward the rail's back.
    """
    px, py, pz = (float(v) for v in pole)
    steps = count(f, 4, 3, 0)
    hang = np.array([px, py - drop - 2 * curl - wire, pz + over - curl])
    if f.detail >= 2:
        return hang

    def at(d: float, h: float) -> np.ndarray:
        return np.array([px, py + h, pz + d])

    path = [at(over * math.cos(t), over * math.sin(t)) for t in np.radians(np.linspace(250.0, 0.0, steps + 1))]
    path.append(at(over, -drop))
    centre_d, centre_h = over - curl, -drop
    path += [at(centre_d + curl * math.cos(t), centre_h + curl * math.sin(t)) for t in np.radians(np.linspace(-20.0, -240.0, steps + 1))]
    tube(f, 'iron_forged', path, wire, count(f, 4, 3, 3))
    return hang


def ring_strap(f: Frame, centre: Point, radius: float, y0: float, y1: float, *, material: str = 'iron_forged', columns: int = 24, grow: float = 0.0) -> None:
    """A flat band round a vertical cylinder about ``centre``, from height ``y0`` to ``y1``, standing ``0.006`` proud of ``radius`` (``grow`` more at ``y1``)."""
    r0, r1 = radius, radius + grow
    lathe(f, material, centre, [(r0, y0), (r0 + 0.006, y0), (r1 + 0.006, y1), (r1, y1)], columns, crease=20.0)


def stave_vessel(f: Frame, base: Point, bottom: float, top: float, height: float, *, staves: int = 16, hoops: Sequence[float] = (0.25, 0.7),
                 hoop_material: str = 'iron_forged', woods: Sequence[str] = ('oak_mid', 'oak_weathered'), inner: str = 'oak_dark',
                 wall: float = 0.014, floor: float = 0.025, ears: float = 0.0) -> None:
    """A vessel of flat staves standing on ``base``: a tub, a pail or a keg, ``bottom`` the outer radius at the floor and ``top`` at the rim.

    ``hoops`` are heights as fractions of ``height``. A hoop is a flat band round the staves. The inside is one surface of
    ``inner`` wood down to a floor ``floor`` above the base, ``wall`` inside the staves. ``ears`` is how far two opposite
    staves rise above the rim, to carry a handle through them.
    """
    b = np.asarray(base, dtype='f8')
    columns = count(f, 24, 14, 8)

    def radius(y: float) -> float:
        return bottom + (top - bottom) * y / height

    ins = wall
    profile = [(0.0, 0.0), (bottom - 0.003, 0.0), (top - 0.003, height), (top - ins, height), (bottom - ins, floor), (0.0, floor)]
    lathe(f, 'plain_dark', b, profile, columns, materials=['oak_dark', 'plain_dark', woods[0], inner, inner], crease=30.0)
    sides = staves if f.detail == 0 else max(8, staves // 2)
    gap = 0.07 * 2 * math.pi / sides
    for k in range(sides):
        a0 = 2 * math.pi * k / sides + gap / 2
        a1 = 2 * math.pi * (k + 1) / sides - gap / 2
        mid = (a0 + a1) / 2
        low = [b + np.array([bottom * math.cos(a), 0.0, bottom * math.sin(a)]) for a in (a0, a1)]
        high = [b + np.array([top * math.cos(a), height, top * math.sin(a)]) for a in (a0, a1)]
        wood = woods[k % len(woods)]
        face(f, wood, [low[0], low[1], high[1], high[0]], np.array([math.cos(mid), 0.0, math.sin(mid)]),
             u_axis=(-math.sin(mid), 0.0, math.cos(mid)), v_up=(0.0, 1.0, 0.0))
    for h in hoops:
        y = height * h
        ring_strap(f, b, radius(y), y - 0.012, y + 0.012, material=hoop_material, columns=columns, grow=(top - bottom) * 0.024 / height)
    if ears > 0.0 and f.detail < 2:
        for sign in (1, -1):
            x = sign * (top - 0.012)
            box(f, woods[0], b + np.array([x - 0.009, height - 0.004, -0.032]), b + np.array([x + 0.009, height + ears, 0.032]), bevel=0.003, grain=1)


def blade(f: Frame, material: str, origin: Point, along: Point, up: Point, outline: Sequence[tuple[float, float]], thickness: float) -> None:
    """A flat plate whose ``outline`` of ``(s, t)`` points is drawn in the plane of ``along`` and ``up`` at ``origin``, ``thickness`` through it."""
    a = unit(along)
    u = unit(np.asarray(up, dtype='f8') - a * float(np.dot(up, a)))
    n = cross(a, u)
    extrude(f, material, outline, np.asarray(origin, dtype='f8') - n * thickness / 2, a, u, n * thickness)


def _handle(f: Frame, material: str, a: np.ndarray, b: np.ndarray, radius: float, *, flat: np.ndarray | None = None) -> None:
    """A handle along ``a`` to ``b``, swelling a little in the middle; ``flat`` is the direction it is narrower in."""
    steps = count(f, 4, 3, 2)
    points = [a + (b - a) * k / steps for k in range(steps + 1)]
    radii = [radius * (0.8 + 0.3 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
    tube(f, material, points, radii, count(f, 6, 5, 4), squash=0.75, up=tuple(flat) if flat is not None else (0.0, 1.0, 0.0))


def cleaver(f: Frame, origin: Point, along: Point, up: Point, *, length: float = 0.17, height: float = 0.1, handle: float = 0.13, rise: float = 0.35,
            wood: str = 'oak_dark') -> None:
    """A butcher's cleaver: a broad rectangular blade with its edge at ``origin`` along ``along`` and its back ``height`` toward ``up``, and a wooden handle.

    The handle leaves the blade's back end along ``-along``, lifted ``rise`` (a slope of rise over run) toward ``up``.
    """
    o = np.asarray(origin, dtype='f8')
    a = unit(along)
    u = unit(np.asarray(up, dtype='f8') - a * float(np.dot(up, a)))
    outline = [(0.0, 0.0), (length, 0.0), (length + 0.004, 0.012), (length, height), (0.0, height), (-0.006, height - 0.012), (-0.006, height * 0.7)]
    blade(f, 'steel_bright', o, a, u, outline, 0.004)
    if f.detail == 0:
        # the hole near the back of the blade, a dark disc on each side
        n = cross(a, u)
        for side in (1.0, -1.0):
            centre = o + a * (length * 0.84) + u * (height * 0.78) + n * 0.0021 * side
            ring = [centre + (a * math.cos(t) + u * math.sin(t)) * 0.0085 for t in np.linspace(0.0, 2 * math.pi, 8, endpoint=False)]
            face(f, 'plain_dark', ring, n * side)
    start = o + a * -0.004 + u * height * 0.84
    end = start - a * handle + u * handle * rise
    _handle(f, wood, start, end, 0.0145, flat=cross(a, u))
    if f.detail == 0:
        for k in (0.25, 0.7):
            p = start + (end - start) * k
            tube(f, 'iron', [p - cross(a, u) * 0.0125, p + cross(a, u) * 0.0125], 0.0035, 4, caps=True)


def knife(f: Frame, origin: Point, along: Point, up: Point, kind: str = 'butcher', *, wood: str = 'oak_dark') -> None:
    """A knife with its heel at ``origin``, the blade running along ``along`` with its back toward ``up``, and a handle behind the heel.

    ``kind`` is ``butcher`` (broad, belly curved), ``boning`` (narrow, curved tip) or ``skinning`` (short, deep belly, upswept point).
    """
    o = np.asarray(origin, dtype='f8')
    a = unit(along)
    u = unit(np.asarray(up, dtype='f8') - a * float(np.dot(up, a)))
    shapes = {
        'butcher': [(0.0, 0.0), (0.09, -0.004), (0.17, 0.004), (0.215, 0.022), (0.2, 0.034), (0.13, 0.04), (0.0, 0.04)],
        'boning': [(0.0, 0.0), (0.08, -0.002), (0.15, 0.004), (0.18, 0.018), (0.1, 0.022), (0.0, 0.024)],
        'skinning': [(0.0, 0.0), (0.05, -0.012), (0.11, -0.006), (0.14, 0.012), (0.1, 0.03), (0.0, 0.03)],
    }
    blade(f, 'steel_bright', o, a, u, shapes[kind], 0.0028)
    inset = max(t for _s, t in shapes[kind]) * 0.5
    start = o + u * inset + a * 0.004
    _handle(f, wood, start, start - a * 0.115, 0.0125, flat=cross(a, u))
    if f.detail == 0:
        tube(f, 'brass', [start - a * 0.002 - cross(a, u) * 0.012, start - a * 0.002 + cross(a, u) * 0.012], 0.006, 5, caps=True)


def hanger_stand(f: Frame, width: float, height: float, hooks: Sequence[float], *, hook_drop: float = 0.05) -> list[np.ndarray]:
    """A small gallows for hanging game or fish on a counter: a weighted foot, a post and a crossbar with iron hooks, standing at the origin.

    ``width`` is the crossbar's length and ``height`` the height of its underside; ``hooks`` are x positions along it. Returns the point
    each hook carries a load at.
    """
    foot = max(0.07, width * 0.2)
    box(f, 'oak_dark', (-foot, 0.0, -0.045), (foot, 0.03, 0.045), bevel=0.006, grain=0)
    lathe(f, 'oak_mid', (0.0, 0.03, 0.0), [(0.0, 0.0), (0.019, 0.0), (0.016, 0.08), (0.014, height - 0.03 - 0.06), (0.018, height - 0.03), (0.0, height - 0.03)],
          count(f, 10, 6, 4))
    bar_y = height - 0.012
    box(f, 'oak_mid', (-width / 2, bar_y - 0.012, -0.014), (width / 2, bar_y + 0.012, 0.014), bevel=0.004, grain=0)
    # a diagonal brace between the post and the bar on each side
    if f.detail < 2:
        for sign in (-1, 1):
            tube(f, 'oak_dark', [np.array([sign * 0.012, height - 0.17, 0.0]), np.array([sign * width * 0.28, bar_y - 0.012, 0.0])], 0.008, 4, caps=False)
    return [s_hook(f, (x, bar_y, 0.0), hook_drop, wire=0.0035, over=0.02, curl=0.014) for x in hooks]


def place_coarser(f: Frame, name: str, at: Point, *, steps: int = 1, height: float | None = None, width: float | None = None, length: float | None = None,
                  yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, anchor: str = 'base') -> None:
    """:func:`~openglcontext_towns.heroes.organics.place_organic` drawn ``steps`` levels coarser than the frame's own.

    A prop that holds several organic models spends its triangles on them; each is one level coarser than the prop, which at the
    size of a hung carcass or a fish costs little in looks and keeps the prop in a budget.
    """
    saved = f.detail
    f.detail = min(2, saved + steps)
    try:
        place_organic(f, name, at, height=height, width=width, length=length, yaw=yaw, pitch=pitch, roll=roll, anchor=anchor)
    finally:
        f.detail = saved


def taper(f: Frame, material: str, centre: Point, half: Point, profile: Callable[[float], float], *, columns: int = 12, rows: int = 10,
          base: float | None = None, flat: float = 0.0, turn: float = 0.0, stream: Stream | None = None, lump: float = 0.0) -> None:
    """A solid along x whose radius follows ``profile(t)``, ``t`` 0 at the -x end and 1 at the +x end: a leg of mutton, a fish, a root.

    ``half`` is the half-length along x, half-height and half-depth at a profile of 1. ``flat`` and ``base`` cut the underside flat, as
    for :func:`~openglcontext_towns.heroes.trades.shapes.blob`; ``turn`` is a rotation about y.
    """
    c = np.asarray(centre, dtype='f8')
    a, b, d = (float(v) for v in half)
    if base is not None:
        c = c.copy()
        c[1] = base + b * (1.0 - 2.0 * flat)
    bump = lumpiness(stream, lump) if stream is not None and lump > 0.0 else (lambda u, v: 1.0)
    cs, sn = math.cos(turn), math.sin(turn)

    def shape(u: float, v: float) -> np.ndarray:
        ring_radius = max(profile(v), 0.0) * bump(u, v)
        theta = 2 * math.pi * u
        y = math.sin(theta)
        if flat and y < -1.0 + 2.0 * flat:
            y = -1.0 + 2.0 * flat
        x, z = a * (2.0 * v - 1.0), math.cos(theta) * d * ring_radius
        return c + np.array([x * cs + z * sn, y * b * ring_radius, -x * sn + z * cs])

    parametric(f, material, shape, columns, rows, centre=c, mapping='blend')


class Turn(TypedDict):
    """The ``yaw``, ``pitch`` and ``roll`` keywords of :func:`place_organic`, in radians."""

    yaw: float
    pitch: float
    roll: float


def oriented(name: str, target: str, heading: float = 0.0) -> Turn:
    """The ``yaw``, ``pitch`` and ``roll`` that turn the organic model ``name`` so its longest dimension lies along ``target`` (``'x'`` or ``'y'``).

    The stored models differ in the axis their length lies along, so a prop that hangs a carcass or lays a fish down asks the model
    rather than assuming one. ``heading`` is a turn about the vertical axis added after the model is laid along the axis.
    """
    extent = load_organic(name).extent if name in stored() else np.asarray(ORGANICS[name].extent, dtype='f8')
    longest = int(np.argmax(extent))
    if target == 'y':
        pose = {1: (0.0, 0.0, 0.0), 2: (0.0, math.pi / 2, 0.0), 0: (0.0, 0.0, math.pi / 2)}[longest]
    elif target == 'x':
        pose = {0: (0.0, 0.0, 0.0), 1: (0.0, 0.0, math.pi / 2), 2: (math.pi / 2, 0.0, 0.0)}[longest]
    else:
        raise ValueError("target is 'x' or 'y', not %r" % (target,))
    return Turn(yaw=pose[0] + heading, pitch=pose[1], roll=pose[2])
