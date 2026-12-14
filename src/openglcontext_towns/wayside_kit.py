"""Building blocks shared by the wayside pieces: turned boxes, tubes, lofts, ground patches, wheels, boards and draped cloth.

Every function draws into a :class:`~openglcontext_towns.frame.Frame` and reads ``frame.detail`` to drop what is too small to see:
tubes lose sides, rings lose segments and ``near`` and ``fine`` say whether small parts are drawn at all.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import rotation_y
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['UP', 'Point', 'fine', 'near', 'lod', 'turn', 'block', 'tube', 'path_tube', 'ring_tube', 'ring_points', 'loft', 'disc',
           'ground_patch', 'wheel', 'board', 'drape', 'lump', 'rod', 'timber', 'Placement', 'organic_stored']

UP = np.array([0.0, 1.0, 0.0])
Point = Sequence[float] | np.ndarray


def fine(frame: Frame) -> bool:
    """Whether the frame builds everything (detail 0)."""
    return frame.detail == 0


def near(frame: Frame) -> bool:
    """Whether the frame builds small parts (detail 0 or 1)."""
    return frame.detail < 2


def lod(frame: Frame, near_value: int, mid_value: int, far_value: int) -> int:
    """``near_value`` at detail 0, ``mid_value`` at detail 1 and ``far_value`` at detail 2."""
    return (near_value, mid_value, far_value)[min(frame.detail, 2)]


def turn(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """The rotation that rolls about z, then pitches about x, then turns about y (radians)."""
    cx, sx, cz, sz = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    about_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rotation_y(yaw) @ about_x @ about_z


def block(frame: Frame, material: str, centre: Point, size: Sequence[float], *, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
          standing: bool = False, faces: str = 'xXYzZ', long_axis: int | None = None) -> None:
    """A box of ``size`` (x, y, z) turned by ``yaw``, ``pitch`` and ``roll``, about ``centre`` or, with ``standing``, with the middle of
    its foot at ``centre``. The underside is left out unless ``faces`` includes it."""
    axes = turn(yaw, pitch, roll).T
    middle = np.asarray(centre, dtype='f8')
    if standing:
        middle = middle + axes[1] * size[1] / 2.0
    origin = middle - 0.5 * np.asarray(size, dtype='f8') @ axes
    frame.box(material, origin, axes, size, faces=faces, long_axis=long_axis)


def timber(frame: Frame, material: str, a: Point, b: Point, width: float, depth: float | None = None, *, normal: Point = UP) -> None:
    """A squared timber from ``a`` to ``b``, ``width`` across and ``depth`` along ``normal`` (the width again by default)."""
    a, b = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    along = b - a
    length = float(np.linalg.norm(along))
    if length < 1e-4:
        return
    along = along / length
    first = np.asarray(normal, dtype='f8')
    side = first - along * float(np.dot(first, along))
    if float(np.linalg.norm(side)) < 1e-3:
        side = np.array([1.0, 0.0, 0.0]) - along * along[0]
    side = side / float(np.linalg.norm(side))
    other = cross(along, side)
    axes = np.stack([along, side, other])
    depth = width if depth is None else depth
    origin = a - side * depth / 2.0 - other * width / 2.0
    frame.box(material, origin, axes, (length, depth, width), long_axis=0, faces='xXyYzZ' if fine(frame) else 'yYzZ')


def _sides(frame: Frame, sides: int) -> int:
    return (sides, max(3, sides - 2), 3)[min(frame.detail, 2)]


def tube(frame: Frame, material: str, a: Point, b: Point, radius: float, radius_end: float | None = None, *, sides: int = 6,
         caps: bool = True) -> None:
    """A round rod or cone frustum from ``a`` (``radius``) to ``b`` (``radius_end``, the same by default)."""
    p, q = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    axis = q - p
    length = float(np.linalg.norm(axis))
    if length < 1e-5:
        return
    axis = axis / length
    reference = UP if abs(axis[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    first = reference - axis * float(np.dot(reference, axis))
    first = first / float(np.linalg.norm(first))
    second = cross(first, axis)
    top = radius if radius_end is None else radius_end
    count = _sides(frame, sides)
    angles = [2.0 * math.pi * k / count for k in range(count)]
    foot = [p + radius * (math.cos(t) * first + math.sin(t) * second) for t in angles]
    head = [q + max(top, 0.002) * (math.cos(t) * first + math.sin(t) * second) for t in angles]
    for k in range(count):
        k1 = (k + 1) % count
        frame.quad(material, tuple(foot[k1]), tuple(foot[k]), tuple(head[k]), tuple(head[k1]), cell=10.0)
    if caps and fine(frame):
        if top > 0.004:
            frame.polygon(material, [tuple(c) for c in head[::-1]])
        if radius > 0.004:
            frame.polygon(material, [tuple(c) for c in foot])


def rod(frame: Frame, material: str, a: Point, b: Point, radius: float, *, sides: int = 4) -> None:
    """A thin round rod without end caps."""
    tube(frame, material, a, b, radius, sides=sides, caps=False)


def path_tube(frame: Frame, material: str, points: Sequence[Point], radius: float, radius_end: float | None = None, *, sides: int = 5,
              closed: bool = False) -> None:
    """A rod through ``points`` that tapers from ``radius`` to ``radius_end``."""
    end = radius if radius_end is None else radius_end
    pts = list(points) + ([points[0]] if closed else [])
    count = len(pts) - 1
    for k in range(count):
        r0 = radius + (end - radius) * k / count
        r1 = radius + (end - radius) * (k + 1) / count
        tube(frame, material, pts[k], pts[k + 1], r0, r1, sides=sides, caps=False)


def ring_tube(frame: Frame, material: str, centre: Point, normal: Point, radius: float, thickness: float, *, segments: int = 12,
              sides: int = 4) -> None:
    """A closed loop of rod: a hoop of ``radius`` metres about ``centre`` lying in the plane across ``normal``."""
    count = lod(frame, segments, max(6, segments * 2 // 3), max(5, segments // 2))
    n = np.asarray(normal, dtype='f8')
    n = n / float(np.linalg.norm(n))
    reference = UP if abs(n[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    first = cross(n, reference)
    first = first / float(np.linalg.norm(first))
    second = cross(n, first)
    c = np.asarray(centre, dtype='f8')
    points = [c + radius * (math.cos(2 * math.pi * k / count) * first + math.sin(2 * math.pi * k / count) * second) for k in range(count)]
    path_tube(frame, material, points, thickness, sides=sides, closed=True)


def ring_points(centre: Point, rx: float, rz: float, sides: int, *, y: float | None = None, phase: float = 0.0,
                stream: Stream | None = None, wobble: float = 0.0) -> list[tuple[float, float, float]]:
    """``sides`` points round an ellipse about ``centre`` in the order a loft wants, each moved by up to ``wobble`` of its radius."""
    cx, cy, cz = (float(v) for v in centre)
    height = cy if y is None else y
    out = []
    for k in range(sides):
        angle = phase + 2.0 * math.pi * k / sides
        scale = 1.0 if stream is None else 1.0 + stream.uniform(-wobble, wobble)
        out.append((cx + rx * scale * math.cos(angle), height, cz + rz * scale * math.sin(angle)))
    return out


def loft(frame: Frame, material: str, rings: Sequence[Sequence[Point]], *, top: bool = True, bottom: bool = False) -> None:
    """A skin over rings of equally many points, each ring above the last and its points running from +x toward +z."""
    for lower, upper in zip(rings, rings[1:]):
        count = len(lower)
        for k in range(count):
            k1 = (k + 1) % count
            frame.quad(material, tuple(lower[k1]), tuple(lower[k]), tuple(upper[k]), tuple(upper[k1]), cell=10.0)
    if top:
        frame.polygon(material, [tuple(p) for p in rings[-1]][::-1])
    if bottom:
        frame.polygon(material, [tuple(p) for p in rings[0]])


def disc(frame: Frame, material: str, centre: Point, radius: float, *, sides: int = 10, stream: Stream | None = None,
         wobble: float = 0.0, rx: float | None = None) -> None:
    """A flat patch lying face up at ``centre``, ``radius`` metres across in z and ``rx`` in x (the radius by default)."""
    count = _sides(frame, sides) if sides > 6 else sides
    ground_patch(frame, material, [(p[0], p[2]) for p in ring_points(centre, radius if rx is None else rx, radius, count, stream=stream,
                                                                    wobble=wobble)], float(centre[1]))


def ground_patch(frame: Frame, material: str, outline: Sequence[tuple[float, float]], y: float) -> None:
    """A convex polygon lying face up at height ``y`` over the (x, z) ``outline``, in whichever order it is given."""
    points = [(x, y, z) for x, z in outline]
    a, b, c = np.array(points[0]), np.array(points[1]), np.array(points[2])
    if float(cross(b - a, c - a)[1]) < 0.0:
        points = points[::-1]
    frame.polygon(material, points, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))


def lump(frame: Frame, material: str, centre: Point, radius: float, squash: float = 1.0) -> None:
    """A rounded lump of ``material`` (foliage cards for a leaf or flower material), left out at detail 2 where it is under 0.12 m."""
    from openglcontext_towns.props import blob
    if frame.detail >= 2 and radius < 0.12:
        return
    blob(frame, material, tuple(float(v) for v in centre), radius, squash=squash)


def wheel(frame: Frame, material: str, tyre: str, centre: Point, radius: float, axis: Point, *, spokes: int = 6, width: float = 0.07) -> None:
    """A spoked wheel about ``centre`` turning on ``axis``: a hub, spokes, and a rim wrapped in a ``tyre`` of iron."""
    a = np.asarray(axis, dtype='f8')
    a = a / float(np.linalg.norm(a))
    c = np.asarray(centre, dtype='f8')
    reference = UP if abs(a[1]) < 0.95 else np.array([1.0, 0.0, 0.0])
    first = cross(a, reference)
    first = first / float(np.linalg.norm(first))
    second = cross(a, first)
    count = lod(frame, spokes, spokes, max(3, spokes // 2))
    tube(frame, material, c - a * width * 0.7, c + a * width * 0.7, radius * 0.16, sides=6)
    for k in range(count):
        t = 2.0 * math.pi * k / count
        direction = math.cos(t) * first + math.sin(t) * second
        timber(frame, material, c + direction * radius * 0.12, c + direction * radius * 0.94, width * 0.7, width * 0.7, normal=a)
    ring_tube(frame, tyre, c, a, radius, width * 0.55, segments=16, sides=4)


def board(frame: Frame, material: str, centre: Point, length: float, height: float, thickness: float, *, yaw: float = 0.0,
          pointed: bool = True, tilt: float = 0.0) -> None:
    """A flat board lying along its own +x, ``length`` long with a pointed end when ``pointed``, turned by ``yaw`` about y and ``tilt`` about z."""
    rotation = turn(yaw, 0.0, tilt)
    c = np.asarray(centre, dtype='f8')
    half_l, half_h, half_t = length / 2.0, height / 2.0, thickness / 2.0
    tip = half_l if not pointed else half_l - height * 0.5
    outline = [(-half_l, -half_h), (tip, -half_h), (half_l, 0.0), (tip, half_h), (-half_l, half_h)] if pointed else \
        [(-half_l, -half_h), (half_l, -half_h), (half_l, half_h), (-half_l, half_h)]

    def at(x: float, y: float, z: float) -> tuple[float, float, float]:
        p = c + rotation @ np.array([x, y, z])
        return (float(p[0]), float(p[1]), float(p[2]))

    front = [at(x, y, half_t) for x, y in outline]
    back = [at(x, y, -half_t) for x, y in outline][::-1]
    frame.polygon(material, front)
    frame.polygon(material, back)
    count = len(outline)
    for k in range(count):
        (x0, y0), (x1, y1) = outline[k], outline[(k + 1) % count]
        frame.quad(material, at(x0, y0, -half_t), at(x1, y1, -half_t), at(x1, y1, half_t), at(x0, y0, half_t), cell=10.0)


def drape(frame: Frame, material: str, left: Point, right: Point, drop: float, stream: Stream, *, columns: int = 5, rows: int = 3,
          billow: float = 0.05, hem: float = 0.04) -> None:
    """Cloth hung from the line ``left`` to ``right`` and falling ``drop`` metres, rippled across its face and ragged at the hem."""
    a, b = np.asarray(left, dtype='f8'), np.asarray(right, dtype='f8')
    along = b - a
    face = cross(along, UP)
    face = face / max(float(np.linalg.norm(face)), 1e-6)
    columns = lod(frame, columns, max(2, columns - 2), 1)
    rows = lod(frame, rows, max(1, rows - 1), 1)
    phase = stream.uniform(0.0, 6.28)
    ragged = [stream.uniform(0.0, hem) for _ in range(columns + 1)]

    def at(i: int, j: int) -> np.ndarray:
        s, t = i / columns, j / rows
        ripple = billow * math.sin(2.0 * math.pi * 1.5 * s + phase) * t
        return a + along * s - UP * (drop - ragged[i] * (j / rows) * 1.0) * t + face * ripple

    for i in range(columns):
        for j in range(rows):
            frame.quad(material, tuple(at(i, j + 1)), tuple(at(i + 1, j + 1)), tuple(at(i + 1, j)), tuple(at(i, j)), cell=10.0)


def organic_stored(frame: Frame, name: str) -> bool:
    """Whether the stored organic model ``name`` can be drawn into this frame: its file is present and the mesh's materials include its skin."""
    from openglcontext_towns.heroes.organics import FAR, stored
    materials = frame.mesh.materials
    return name in stored() and 'org_' + name in materials and FAR in materials


class Placement:
    """A turned, moved and optionally enlarged space inside a piece, for a part that is built once and set in more than once.

    Coordinates given to its methods are in the part's own space; ``origin`` is where that space sits in the piece's frame.
    """

    def __init__(self, origin: Point, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, scale: float = 1.0) -> None:
        self.origin = np.asarray(origin, dtype='f8')
        self.rotation = turn(yaw, pitch, roll)
        self.scale = scale

    def point(self, local: Point) -> np.ndarray:
        """The frame's coordinates of the point ``local``."""
        return self.origin + self.rotation @ (np.asarray(local, dtype='f8') * self.scale)

    def block(self, frame: Frame, material: str, centre: Point, size: Sequence[float], *, yaw: float = 0.0, pitch: float = 0.0,
              roll: float = 0.0, faces: str = 'xXYzZ') -> None:
        """A box about ``centre`` (see :func:`block`) in the part's space."""
        axes = (self.rotation @ turn(yaw, pitch, roll)).T
        middle = self.point(centre)
        scaled = np.asarray(size, dtype='f8') * self.scale
        frame.box(material, middle - 0.5 * scaled @ axes, axes, (float(scaled[0]), float(scaled[1]), float(scaled[2])), faces=faces)

    def tube(self, frame: Frame, material: str, a: Point, b: Point, radius: float, radius_end: float | None = None, *, sides: int = 6,
             caps: bool = True) -> None:
        """A rod or cone (see :func:`tube`) in the part's space."""
        tube(frame, material, self.point(a), self.point(b), radius * self.scale, None if radius_end is None else radius_end * self.scale,
             sides=sides, caps=caps)

    def lump(self, frame: Frame, material: str, centre: Point, radius: float, squash: float = 1.0) -> None:
        """A lump (see :func:`lump`) in the part's space."""
        lump(frame, material, self.point(centre), radius * self.scale, squash)
