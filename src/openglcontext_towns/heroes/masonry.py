"""Round walls: faces on a cylinder or a frustum with rectangular gaps cut in them, the reveals through the thickness, and the floors and ledges they meet.

Angles are measured from +z toward +x, so a point at angle ``a`` and radius ``r`` is ``(r sin a, y, r cos a)`` and the
front of a building is angle 0. A face is cut into columns of at most ``step`` radians, so a chord's kink from the
circle stays under a few centimetres, and the texture follows the arc length so a stone pattern runs round the wall
without a seam. The gaps are rectangles in angle and height; a lintel, a sill or an arch is drawn by the caller. A face
given a :class:`~openglcontext_towns.heroes.relief.Relief` is built with its stones standing out of it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.relief import Relief, breaks, distance_to_rectangle, relief_wall

__all__ = ['Gap', 'polar', 'ring_face', 'reveal', 'ring_floor', 'ring_band', 'arc_gap', 'wedge', 'revolve', 'stair_arc', 'rounded_loop', 'loop_wall', 'niche']

TAU = 2.0 * math.pi
Vec = Sequence[float] | np.ndarray


def polar(radius: float, angle: float, y: float = 0.0) -> np.ndarray:
    """The point at ``radius`` and ``angle`` (from +z toward +x) at height ``y``."""
    return np.array([radius * math.sin(angle), y, radius * math.cos(angle)])


@dataclass(frozen=True)
class Gap:
    """A rectangular opening in a face: angles ``a0`` to ``a1`` and heights ``y0`` to ``y1``."""

    a0: float
    a1: float
    y0: float
    y1: float


def arc_gap(centre: float, width: float, radius: float, y0: float, y1: float) -> Gap:
    """The gap whose chord is ``width`` metres wide on the circle of ``radius``, centred on angle ``centre``."""
    half = math.asin(min(1.0, width / (2.0 * radius)))
    return Gap(centre - half, centre + half, y0, y1)


def _breaks(low: float, high: float, step: float, extra: Sequence[float]) -> list[float]:
    count = max(1, math.ceil((high - low) / step))
    values = {low + (high - low) * k / count for k in range(count + 1)}
    values.update(v for v in extra if low < v < high)
    ordered = sorted(values)
    merged = [ordered[0]]
    for value in ordered[1:]:
        if value - merged[-1] > 1e-6:
            merged.append(value)
    return merged


def ring_face(frame: Frame, material: str | Callable[[float, float], str], r0: float, r1: float, y0: float, y1: float, gaps: Sequence[Gap] = (), *,
              outward: bool = True, a0: float = 0.0, a1: float = TAU, step: float = math.radians(2.0),
              rows: Sequence[float] = (), top: Callable[[float], float] | None = None, relief: Relief | None = None,
              relief_between: tuple[float, float] | None = None) -> None:
    """A face of the cylinder whose radius is ``r0`` at height ``y0`` and ``r1`` at ``y1``, from angle ``a0`` to ``a1``, with ``gaps`` left open.

    ``outward`` faces away from the axis (an outside wall) and otherwise toward it (an inside wall). ``rows`` adds
    breaks in height. ``top`` gives the height of the face's upper edge at an angle, for a wall with a broken top,
    in place of ``y1``; the face is cut at ``y1`` where ``top`` is None. ``material`` may be a function of a
    column's angle and a row's height that names the material of that piece, for a streak of soot or a patch of repair.
    A gap may reach across the angle 0 (its ``a0`` below 0 or its ``a1`` above a full turn).

    With ``relief`` the face is cut into the relief's cells and its stones stand out of it, fading to the plain face at
    its edges and at the rim of each gap. The plain parts of such a face are cut at the same angles as its relief, so the
    two share every edge. ``relief_between`` keeps the relief to those heights, the rest of the face
    staying plain, for a wall whose foot is panelled or whose top is out of reach. A full circle in relief has a whole
    number of texture tiles round it, so the picture and its relief close on themselves.
    """
    angle_breaks = _breaks(a0, a1, step, [v + turn for g in gaps for v in (g.a0, g.a1) for turn in (-TAU, 0.0, TAU)])
    foot, head = relief_between or (y0, y1)
    foot, head = max(foot, y0), min(head, y1)
    height_breaks = _breaks(y0, y1, max(y1 - y0, 1e-3), [v for g in gaps for v in (g.y0, g.y1)] + list(rows) + [foot, head])
    mean = (r0 + r1) / 2.0
    full = a1 - a0 > TAU - 1e-6

    def texture_radius(tile: float) -> float:
        """The radius arc lengths are measured on for the texture: on a full circle in relief, one that holds whole tiles."""
        if relief is None or not full:
            return mean
        return max(1, round(TAU * mean / tile)) * tile / TAU

    rise = (r1 - r0) / max(y1 - y0, 1e-9)

    def radius(y: float) -> float:
        return r0 + rise * (y - y0)

    def cuts(left: float, right: float) -> int:
        """The cells across the piece of the face between the angles ``left`` and ``right``."""
        return 1 if relief is None else relief.steps((right - left) * mean)

    def raised(chosen: str, left: float, right: float, low: float, high_left: float, high_right: float, high: float) -> None:
        """One piece of the face in relief."""
        assert relief is not None
        around = left + (right - left) * np.linspace(0.0, 1.0, cuts(left, right) + 1)
        if not outward:
            around = around[::-1]
        upper = high_left + (high_right - high_left) * (around - left) / (right - left)
        up = np.linspace(0.0, 1.0, len(breaks(high - low, relief)))
        angle = np.broadcast_to(around[:, None], (len(around), len(up)))
        y = low + (upper - low)[:, None] * up[None, :]
        edge = np.minimum(y - foot, head - y)
        if top is not None:
            edge = np.minimum(edge, np.array([top(a) for a in around])[:, None] - y)
        if not full:
            edge = np.minimum(edge, np.minimum(angle - a0, a1 - angle) * mean)
        for g in gaps:
            for turn in (-TAU, 0.0, TAU):
                edge = np.minimum(edge, distance_to_rectangle(angle * mean, y, (g.a0 + turn) * mean, g.y0, (g.a1 + turn) * mean, g.y1))
        side = 1.0 if outward else -1.0
        normal = side * np.stack([np.sin(angle), np.full(angle.shape, -rise), np.cos(angle)], axis=-1) / math.hypot(1.0, rise)
        across = r0 + rise * (y - y0)
        flat = np.stack([across * np.sin(angle), y, across * np.cos(angle)], axis=-1)
        world = frame.origin + flat @ frame.rotation.T
        world_normal = normal @ frame.rotation.T
        tile = frame.mesh.materials[chosen].scale
        uv = np.stack([side * angle * texture_radius(tile), -world[..., 1]], axis=-1) / tile + np.asarray(frame.mesh.uv_offset)
        points = world + relief.offsets(uv, np.maximum(edge, 0.0))[..., None] * world_normal
        frame.mesh.surface(chosen, points, world_normal, uv)

    def flat_piece(chosen: str, left: float, right: float, low: float, high_left: float, high_right: float, high: float) -> None:
        """One flat quad of the face."""
        p00, p10 = polar(radius(low), left, low), polar(radius(low), right, low)
        p11, p01 = polar(radius(high), right, high_right), polar(radius(high), left, high_left)
        if not outward:
            p00, p10, p11, p01 = p10, p00, p01, p11
            u_axis = p10 - p00
            start = right
            direction = -1.0
        else:
            u_axis = p10 - p00
            start = left
            direction = 1.0
        axis = u_axis / max(float(np.linalg.norm(u_axis)), 1e-9)
        scale = frame.mesh.materials[chosen].scale
        offset = ((start * texture_radius(scale) * direction) - float(np.dot(frame.point(p00), frame.direction(axis)))) / scale
        frame.quad(chosen, p00, p10, p11, p01, u_axis=frame.direction(axis), v_up=frame.direction((0.0, 1.0, 0.0)),
                   offset=(offset, 0.0))

    for left, right in zip(angle_breaks, angle_breaks[1:]):
        centre_angle = (left + right) / 2.0
        for low, high in zip(height_breaks, height_breaks[1:]):
            middle = (low + high) / 2.0
            if any(g.y0 < middle < g.y1 and any(g.a0 < centre_angle + turn < g.a1 for turn in (-TAU, 0.0, TAU)) for g in gaps):
                continue
            if top is not None:
                top_left, top_right = top(left), top(right)
                if low >= max(top_left, top_right) - 1e-6:
                    continue
                high_left, high_right = max(min(high, top_left), low), max(min(high, top_right), low)
            else:
                high_left = high_right = high
            chosen = material(centre_angle, middle) if callable(material) else material
            if relief is not None and foot < middle < head:
                raised(chosen, left, right, low, high_left, high_right, high)
                continue
            count = cuts(left, right)
            for k in range(count):
                s, t = k / count, (k + 1) / count
                flat_piece(chosen, left + (right - left) * s, left + (right - left) * t, low,
                           high_left + (high_right - high_left) * s, high_left + (high_right - high_left) * t, high)


def reveal(frame: Frame, material: str, outer: Gap, r_outer: float, inner: Gap, r_inner: float, *, r_head: float | None = None,
           relief: Relief | None = None) -> None:
    """The four faces that join a gap in the outside face to its gap in the inside face (a window or a door through a wall).

    The faces look into the opening: the sill, the lintel's underside and the two cheeks. The inner gap may be
    larger than the outer one, which splays the opening toward the room. Where the outside face leans, ``r_outer`` is
    its radius at the sill and ``r_head`` its radius at the head. With ``relief`` the two cheeks of an opening
    whose sill and head are level, a passage to walk through, are built in it.
    """
    top = r_outer if r_head is None else r_head
    a = [polar(r_outer, outer.a0, outer.y0), polar(r_outer, outer.a1, outer.y0),
         polar(top, outer.a1, outer.y1), polar(top, outer.a0, outer.y1)]
    b = [polar(r_inner, inner.a0, inner.y0), polar(r_inner, inner.a1, inner.y0),
         polar(r_inner, inner.a1, inner.y1), polar(r_inner, inner.a0, inner.y1)]
    # sill (faces up), right cheek (faces -angle), lintel underside (faces down), left cheek (faces +angle).
    # A cheek's texture runs level through the wall, so its courses lie as the wall's do.
    up = frame.direction((0.0, 1.0, 0.0))
    level = np.array([1.0, 0.0, 1.0])
    frame.quad(material, a[0], a[1], b[1], b[0])
    frame.quad(material, a[2], a[3], b[3], b[2])
    if relief is not None and (outer.y0, outer.y1) == (inner.y0, inner.y1):
        relief_wall(frame, material, relief, b[1], a[1], b[2])
        relief_wall(frame, material, relief, a[0], b[0], a[3])
        return
    frame.quad(material, a[1], a[2], b[2], b[1], u_axis=frame.direction((a[1] - b[1]) * level), v_up=up)
    frame.quad(material, a[3], a[0], b[0], b[3], u_axis=frame.direction((b[0] - a[0]) * level), v_up=up)


def ring_floor(frame: Frame, material: str, r_in: float, r_out: float, y: float, *, up: bool = True, a0: float = 0.0,
               a1: float = TAU, step: float = math.radians(4.0), gaps: Sequence[tuple[float, float]] = (),
               boards: tuple[float, float] | None = None) -> None:
    """A horizontal ring from ``r_in`` to ``r_out`` at height ``y`` facing up, or down where ``up`` is False; ``gaps`` are angle spans left open.

    ``boards`` is the (x, z) direction the grain of the boards runs in, one direction across the whole ring, for a floor of planks.
    """
    lefts, rights = iter_pairs(_breaks(a0, a1, step, [v for g in gaps for v in g]))
    for left, right in zip(lefts, rights):
        middle = (left + right) / 2.0
        if any(g0 < middle < g1 for g0, g1 in gaps):
            continue
        ring = [polar(r_in, left, y), polar(r_in, right, y), polar(r_out, right, y), polar(r_out, left, y)]
        if boards is not None:
            u_axis, v_up = np.array([boards[0], 0.0, boards[1]]), np.array([-boards[1], 0.0, boards[0]])
        else:
            u_axis, v_up = (ring[2] - ring[3], ring[0] - ring[3]) if up else (ring[1] - ring[0], ring[3] - ring[0])
        if up:
            frame.quad(material, ring[3], ring[2], ring[1], ring[0], u_axis=frame.direction(u_axis), v_up=frame.direction(v_up))
        else:
            frame.quad(material, ring[0], ring[1], ring[2], ring[3], u_axis=frame.direction(u_axis), v_up=frame.direction(v_up))


def iter_pairs(values: Sequence[float]) -> tuple[list[float], list[float]]:
    """``values`` as two lists: each value but the last, and each value but the first."""
    return list(values[:-1]), list(values[1:])


def ring_band(frame: Frame, material: str, r_in: float, r_out: float, y0: float, y1: float, *, a0: float = 0.0,
              a1: float = TAU, step: float = math.radians(4.0)) -> None:
    """A solid ring of rectangular section: the four faces of a ring beam or a course of masonry, outer, inner, top and bottom."""
    ring_face(frame, material, r_out, r_out, y0, y1, a0=a0, a1=a1, step=step, outward=True)
    ring_face(frame, material, r_in, r_in, y0, y1, a0=a0, a1=a1, step=step, outward=False)
    ring_floor(frame, material, r_in, r_out, y1, up=True, a0=a0, a1=a1, step=step)
    ring_floor(frame, material, r_in, r_out, y0, up=False, a0=a0, a1=a1, step=step)


def wedge(frame: Frame, material: str, r_in: float, r_out: float, angle: float, y0: float, y1: float, *, facing: float) -> None:
    """The radial end face of a wall at ``angle``: it looks toward -angle where ``facing`` is negative and toward +angle where it is positive."""
    inner0, outer0 = polar(r_in, angle, y0), polar(r_out, angle, y0)
    outer1, inner1 = polar(r_out, angle, y1), polar(r_in, angle, y1)
    if facing < 0:
        frame.quad(material, outer0, inner0, inner1, outer1)
    else:
        frame.quad(material, inner0, outer0, outer1, inner1)


#: The turn of a surface of revolution whose texture is laid out about one middle: the spacing of a cone roof's lead rolls.
TEXTURE_BAY = math.radians(15.0)


def revolve(frame: Frame, material: str, profile: Sequence[tuple[float, float]], *, a0: float = 0.0, a1: float = TAU,
            step: float = math.radians(7.5), outward: bool = True, ripple: Callable[[float, float], float] | None = None) -> None:
    """A surface of revolution: ``profile`` is ``(radius, height)`` from the bottom up, turned from angle ``a0`` to ``a1``.

    The texture runs along the arc and up the slope in metres, so a roof's tiles and slates are one size
    everywhere on a cone. Each :data:`TEXTURE_BAY` of the turn is laid out about its own middle, so on a cone the courses
    break at the edges of the bays; on a drum they run unbroken. ``outward`` faces away from the axis. ``ripple`` returns an extra radius for a point of
    the surface, for a sagging or uneven roof.
    """
    scale = frame.mesh.materials[material].scale
    count = max(1, math.ceil((a1 - a0) / step))
    angles = [a0 + (a1 - a0) * k / count for k in range(count + 1)]
    slant = [0.0]
    for (ra, ya), (rb, yb) in zip(profile, profile[1:]):
        slant.append(slant[-1] + math.hypot(rb - ra, yb - ya))
    for left, right in zip(angles, angles[1:]):
        for index in range(len(profile) - 1):
            (ra, ya), (rb, yb) = profile[index], profile[index + 1]

            def at(radius: float, angle: float, y: float) -> np.ndarray:
                extra = ripple(angle, y) if ripple is not None else 0.0
                return polar(max(radius + extra, 0.0), angle, y)

            p00, p10, p11, p01 = at(ra, left, ya), at(ra, right, ya), at(rb, right, yb), at(rb, left, yb)
            # measured from the bay's middle: an arc length from angle 0 would shear a cone more the farther round it is
            middle = (math.floor((left + right) / 2.0 / TEXTURE_BAY) + 0.5) * TEXTURE_BAY
            start = middle * profile[0][0]
            u0, u1 = (start + (left - middle) * ra) / scale, (start + (right - middle) * ra) / scale
            u2, u3 = (start + (right - middle) * rb) / scale, (start + (left - middle) * rb) / scale
            v0, v1 = -slant[index] / scale, -slant[index + 1] / scale
            if outward:
                frame.quad(material, p00, p10, p11, p01, uv=[(u0, v0), (u1, v0), (u2, v1), (u3, v1)])
            else:
                frame.quad(material, p10, p00, p01, p11, uv=[(u1, v0), (u0, v0), (u3, v1), (u2, v1)])


def stair_arc(frame: Frame, tread: str, riser: str, side: str, r_a: float, r_b: float, a_start: float, a_end: float,
              y_start: float, y_end: float, count: int, *, solid_from: float | None = None) -> None:
    """A flight of ``count`` treads round the axis between radii ``r_a`` (inner) and ``r_b``, climbing as the angle grows.

    The first tread's top is one rise above ``y_start`` and the last is at ``y_end``. With ``solid_from`` the stair is
    a mass down to that height and its inner side is drawn; without it only treads and risers are.
    """
    up = np.array([0.0, 1.0, 0.0])
    rise = (y_end - y_start) / count
    for k in range(count):
        left = a_start + (a_end - a_start) * k / count
        right = a_start + (a_end - a_start) * (k + 1) / count
        y_lo, y_hi = y_start + k * rise, y_start + (k + 1) * rise
        frame.quad(tread, polar(r_a, left, y_hi), polar(r_b, left, y_hi), polar(r_b, right, y_hi), polar(r_a, right, y_hi),
                   u_axis=polar(1.0, left + math.pi / 2, 0.0), v_up=polar(1.0, left, 0.0))
        frame.quad(riser, polar(r_a, left, y_lo), polar(r_b, left, y_lo), polar(r_b, left, y_hi), polar(r_a, left, y_hi))
        if solid_from is not None:
            frame.quad(side, polar(r_a, right, solid_from), polar(r_a, left, solid_from), polar(r_a, left, y_hi), polar(r_a, right, y_hi))
    del up


def rounded_loop(half_x: float, half_z: float, corner: float, per_corner: int = 6) -> list[tuple[float, float]]:
    """The outline of a rectangle with rounded corners as (x, z) points, going from +z toward +x and round (clockwise seen from above)."""
    points: list[tuple[float, float]] = []
    centres = [(half_x - corner, half_z - corner, 0.0), (half_x - corner, -half_z + corner, 0.5 * math.pi),
               (-half_x + corner, -half_z + corner, math.pi), (-half_x + corner, half_z - corner, 1.5 * math.pi)]
    for cx, cz, start in centres:
        for k in range(per_corner + 1):
            a = start + 0.5 * math.pi * k / per_corner
            points.append((cx + corner * math.sin(a), cz + corner * math.cos(a)))
    return points


def loop_wall(frame: Frame, material: str, loop: Sequence[tuple[float, float]], y0: float, y1: float, *,
              outward: bool = True, skip: Callable[[float, float], bool] | None = None, closed: bool = True) -> None:
    """A vertical wall standing on a clockwise ``loop`` of (x, z) points, facing outward or inward; ``skip`` takes a segment's middle and says to leave it out."""
    count = len(loop)
    run = 0.0
    for k in range(count if closed else count - 1):
        a, b = loop[k], loop[(k + 1) % count]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if length > 1e-6 and not (skip and skip(*middle)):
            p0, p1 = np.array([a[0], y0, a[1]]), np.array([b[0], y0, b[1]])
            p2, p3 = np.array([b[0], y1, b[1]]), np.array([a[0], y1, a[1]])
            scale = frame.mesh.materials[material].scale
            if outward:
                frame.quad(material, p0, p1, p2, p3, uv=[(run / scale, -y0 / scale), ((run + length) / scale, -y0 / scale),
                                                         ((run + length) / scale, -y1 / scale), (run / scale, -y1 / scale)])
            else:
                frame.quad(material, p1, p0, p3, p2, uv=[((run + length) / scale, -y0 / scale), (run / scale, -y0 / scale),
                                                         (run / scale, -y1 / scale), ((run + length) / scale, -y1 / scale)])
        run += length


#: How far the floor and ceiling of a niche reach into the masonry round it.
NICHE_LAP = 0.07


def niche(frame: Frame, theta: float, rho0: float, width: float, depth: float, y0: float, y1: float, *, side: str, back: str,
          floor: str, ceiling: str, slit: tuple[float, float, float] | None = None, relief: Relief | None = None) -> None:
    """A rectangular recess cut into the wall: its mouth at radial distance ``rho0`` on the ray at ``theta``, ``width`` across, ``depth`` deep.

    The four faces look into the recess: two sides, the back, the floor and the ceiling. ``slit`` is the (width, sill, head) of an
    opening cut through the middle of the back. With ``relief`` the sides and the back are built in it.
    """
    radial = np.array([math.sin(theta), 0.0, math.cos(theta)])
    across = np.array([math.cos(theta), 0.0, -math.sin(theta)])
    half = width / 2.0

    def at(u: float, rho: float, y: float) -> np.ndarray:
        return radial * rho + across * u + np.array([0.0, y, 0.0])

    near, far = rho0, rho0 + depth
    # the floor and ceiling run on past the sides and the back, which relief and weathering move off their lines
    wide, deep = half + NICHE_LAP, far + NICHE_LAP
    frame.quad(floor, at(-wide, near, y0), at(-wide, deep, y0), at(wide, deep, y0), at(wide, near, y0))
    frame.quad(ceiling, at(-wide, near, y1), at(wide, near, y1), at(wide, deep, y1), at(-wide, deep, y1))
    # sides face each other across the recess, the back faces the room
    if relief is not None:
        relief_wall(frame, side, relief, at(-half, far, y0), at(-half, near, y0), at(-half, far, y1))
        relief_wall(frame, side, relief, at(half, near, y0), at(half, far, y0), at(half, near, y1))
        holes = [] if slit is None else [(half - slit[0] / 2.0, slit[1] - y0, half + slit[0] / 2.0, slit[2] - y0)]
        relief_wall(frame, back, relief, at(half, far, y0), at(-half, far, y0), at(half, far, y1), holes)
        return
    frame.quad(side, at(-half, far, y0), at(-half, near, y0), at(-half, near, y1), at(-half, far, y1))
    frame.quad(side, at(half, near, y0), at(half, far, y0), at(half, far, y1), at(half, near, y1))
    if slit is None:
        frame.quad(back, at(half, far, y0), at(-half, far, y0), at(-half, far, y1), at(half, far, y1))
    else:
        w, sill, head = slit[0] / 2.0, slit[1], slit[2]
        frame.quad(back, at(half, far, y0), at(w, far, y0), at(w, far, y1), at(half, far, y1))
        frame.quad(back, at(-w, far, y0), at(-half, far, y0), at(-half, far, y1), at(-w, far, y1))
        frame.quad(back, at(w, far, y0), at(-w, far, y0), at(-w, far, sill), at(w, far, sill))
        frame.quad(back, at(w, far, head), at(-w, far, head), at(-w, far, y1), at(w, far, y1))
