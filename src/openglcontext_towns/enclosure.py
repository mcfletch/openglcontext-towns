"""An irregular closed outline round a set of places: the line of a palisade or a hedge that follows what it encloses.

:func:`grown_outline` takes the points that must lie inside, each with the margin to keep from it, and returns a polygon that
encloses the discs they make, lies between their union and their convex hull, and bulges and indents irregularly. One edge is
the gate: a straight run of known width centred on a given point, which is where a palisade's gate-house stands. The polygon is a
closed ring in the form :func:`openglcontext_towns.fortifications.palisade_pieces` takes.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.geometry import area, convex_hull, simplify_polyline
from openglcontext_towns.rng import Stream

__all__ = ['grown_outline', 'offset_outline', 'outline_roughness']

Array = np.ndarray

#: How many directions round the centre the outline is measured in.
SAMPLES = 144
#: How steeply the wall falls back from the gate's line beside the gate edge, and how much of the wall beside the edge is replaced by it.
FALL = 0.4
GATE_CLEAR = 7.0


def _wrap(angle: Array | float) -> Array | float:
    return (angle + math.pi) % math.tau - math.pi


def _union_extent(centre: Array, points: Array, margins: Array, angles: Array) -> Array:
    """How far from ``centre`` along each of ``angles`` the union of the discs (``points``, ``margins``) reaches."""
    delta = points - centre
    rho = np.hypot(delta[:, 0], delta[:, 1])
    phi = np.arctan2(delta[:, 1], delta[:, 0])
    rel = _wrap(angles[:, None] - phi[None, :])
    lateral = rho[None, :] * np.sin(rel)
    reach = rho[None, :] * np.cos(rel) + np.sqrt(np.maximum(margins[None, :] ** 2 - lateral ** 2, 0.0))
    reach = np.where(np.abs(lateral) <= margins[None, :], reach, 0.0)
    return np.maximum(reach.max(axis=1), 0.0)


def _hull_extent(centre: Array, discs: Array, margins: Array, angles: Array) -> Array:
    """How far from ``centre`` along each of ``angles`` the convex hull of the discs reaches."""
    turn = np.linspace(0.0, math.tau, 24, endpoint=False)
    rim = (discs[:, None, :] + margins[:, None, None] * np.stack([np.cos(turn), np.sin(turn)], axis=1)[None]).reshape(-1, 2)
    hull = convex_hull(rim)
    out = np.zeros(len(angles))
    for k, theta in enumerate(angles):
        d = np.array([math.cos(theta), math.sin(theta)])
        best = 0.0
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            e = b - a
            denom = d[0] * e[1] - d[1] * e[0]
            if abs(denom) < 1e-12:
                continue
            w = a - centre
            t = (w[0] * e[1] - w[1] * e[0]) / denom
            u = (w[0] * d[1] - w[1] * d[0]) / denom
            if t > best and -1e-9 <= u <= 1.0 + 1e-9:
                best = t
        out[k] = best
    return out


def _smooth(profile: Array, width: int) -> Array:
    """``profile`` averaged over ``width`` neighbours each side, round the circle."""
    if width <= 0:
        return profile
    kernel = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / width) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate([profile[-3 * width:], profile, profile[:3 * width]])
    return np.convolve(padded, kernel, mode='valid')


def grown_outline(points: Array, margins: Array | float, *, gate: tuple[float, float], outward: tuple[float, float] = (0.0, 1.0),
                  gate_half: float = 9.0, seed: int = 0, hull: float = 0.35, roughness: float = 3.0, bulges: int = 3,
                  bulge: tuple[float, float] = (3.0, 7.0), straighten: float = 0.9, centre: tuple[float, float] | None = None,
                  height: Callable[[Array, Array], Array] | None = None, slope_limit: float = 0.35, slide: float = 8.0) -> Array:
    """A closed outline (n, 2), counter-clockwise by signed area, keeping every ``points[i]`` at least ``margins[i]`` metres inside.

    The outline lies between the union of the discs of radius ``margins[i]`` about the points and, with ``hull`` 1, their convex
    hull; ``hull`` 0.55 takes a little over half of the way out to it. ``roughness`` metres of low-frequency irregularity and
    ``bulges`` swellings of ``bulge`` (low, high) metres are added outward only, so the margins hold. The result is straightened
    to runs within ``straighten`` metres of the curve, which becomes the palisade's straight lengths and corners.

    The gate stands at ``gate`` on the outline, its wall running across ``outward`` (the unit vector pointing out of the
    enclosure there). Edge 0 of the result is the straight gate edge ``2 * gate_half`` metres long, from the gate's side
    counter-clockwise ahead of it to the side behind it, so ``palisade_pieces(ring, 0, half)`` places the gate-house at its middle.
    The wall falls back from the gate's line beside the gate edge at a slope of 0.4, so no part of it stands out beyond the gate. The
    margins hold beside the gate only where the gate is at the outermost reach of the places: a place within its margin of the line
    the wall falls along has the wall cut through its margin.

    With ``height`` (the ground's height at x, z) a vertex on ground steeper than ``slope_limit`` moves up to ``slide`` metres
    along its radius, outward only, to the nearest ground that is not.
    """
    pts = np.asarray(points, dtype='f8')
    m = np.broadcast_to(np.asarray(margins, dtype='f8'), (len(pts),)).copy()
    stream = Stream(seed, 'outline')
    mid = np.asarray(centre if centre is not None else pts.mean(axis=0), dtype='f8')
    angles = np.arange(SAMPLES) * math.tau / SAMPLES
    all_pts = np.vstack([pts, mid[None, :]])
    all_m = np.concatenate([m + straighten, [2.0]])
    union = _union_extent(mid, all_pts, all_m, angles)
    far = _hull_extent(mid, all_pts, all_m, angles)
    soft = np.maximum(_smooth(union, 2), union)
    base = hull * far + (1.0 - hull) * soft
    wobble = np.zeros(SAMPLES)
    for harmonic in range(2, 7):
        wobble += roughness / harmonic * np.sin(harmonic * angles + stream.uniform(0.0, math.tau)) * stream.uniform(0.4, 1.0)
    swell = np.zeros(SAMPLES)
    for k in range(bulges):
        s = stream.child('bulge', k)
        centre_angle = s.uniform(0.0, math.tau)
        width = s.uniform(0.12, 0.3)
        swell += s.uniform(*bulge) * np.exp(-0.5 * (_wrap(angles - centre_angle) / width) ** 2)
    profile = np.maximum(union, base + wobble + swell)
    profile = np.maximum(_smooth(profile, 1), profile)
    ring = mid + profile[:, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if height is not None:
        ring = _off_the_slopes(ring, mid, union, height, slope_limit, slide)
    ring = _fit_gate(ring, np.asarray(gate, dtype='f8'), np.asarray(outward, dtype='f8'), gate_half)
    ring = _straighten(ring, straighten, gate_half)
    if area(ring) < 0.0:
        ring = ring[::-1]
    return ring


def _off_the_slopes(ring: Array, centre: Array, floor: Array, height: Callable[[Array, Array], Array], limit: float, slide: float) -> Array:
    """``ring`` with each vertex on ground steeper than ``limit`` moved outward along its radius to ground that is not."""
    def steepness(p: Array) -> Array:
        gx = (height(p[:, 0] + 1.5, p[:, 1]) - height(p[:, 0] - 1.5, p[:, 1])) / 3.0
        gz = (height(p[:, 0], p[:, 1] + 1.5) - height(p[:, 0], p[:, 1] - 1.5)) / 3.0
        return np.hypot(gx, gz)

    direction = ring - centre
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    out = ring.copy()
    steep = steepness(out) > limit
    for step in np.arange(1.0, slide + 1.0, 1.0):
        if not steep.any():
            break
        moved = ring + direction * step
        better = steep & (steepness(moved) <= limit)
        out[better] = moved[better]
        steep &= ~better
    return out


def _fit_gate(ring: Array, gate: Array, outward: Array, half: float) -> Array:
    """``ring`` with the vertices near the gate replaced by the gate edge, and the wall near it kept back from the gate's line."""
    o = outward / np.linalg.norm(outward)
    t = np.array([-o[1], o[0]])
    rel = ring - gate
    along, depth = rel @ t, rel @ o
    # the wall falls away behind the gate's line
    limit = -FALL * np.maximum(np.abs(along) - half, 0.0)
    moved = ring + o[None, :] * np.minimum(limit - depth, 0.0)[:, None]
    rel = moved - gate
    window = (np.abs(rel @ t) < half + GATE_CLEAR) & (rel @ o > -30.0)
    # the vertices are in counter-clockwise order about the middle, so the ones after the gate come first
    middle = moved.mean(axis=0)
    around = np.arctan2(moved[:, 1] - middle[1], moved[:, 0] - middle[0])
    gate_around = math.atan2(gate[1] - middle[1], gate[0] - middle[0])
    rest = sorted((k for k in range(len(moved)) if not window[k]), key=lambda k: float((around[k] - gate_around) % math.tau))
    return np.vstack([(gate - t * half)[None, :], (gate + t * half)[None, :], moved[rest]])


def _straighten(ring: Array, tolerance: float, half: float) -> Array:
    """``ring`` with the vertices that lie within ``tolerance`` of a straight run between their neighbours removed, keeping the gate edge."""
    body = np.vstack([ring[1:], ring[:1]])
    kept = simplify_polyline(body, tolerance)
    return np.vstack([kept[-1:], kept[:-1]])


def offset_outline(ring: Array, distance: float) -> Array:
    """``ring`` (counter-clockwise) moved outward by ``distance`` metres at every vertex, along the mean of its two edges' normals."""
    pts = np.asarray(ring, dtype='f8')
    before = pts - np.roll(pts, 1, axis=0)
    after = np.roll(pts, -1, axis=0) - pts
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)  # noqa: E731 - a one-line normaliser
    nb, na = unit(before), unit(after)
    # the outward normal of a counter-clockwise ring is the edge direction turned a quarter clockwise
    out_b, out_a = np.stack([nb[:, 1], -nb[:, 0]], axis=1), np.stack([na[:, 1], -na[:, 0]], axis=1)
    mean = unit(out_b + out_a)
    scale = 1.0 / np.maximum((mean * out_a).sum(axis=1, keepdims=True), 0.4)
    return pts + mean * scale * distance


def outline_roughness(ring: Array) -> float:
    """How far the outline departs from a smooth oval: the largest distance of a vertex from the ellipse of best fit to the ring, in metres."""
    pts = np.asarray(ring, dtype='f8')
    c = pts.mean(axis=0)
    rel = pts - c
    cov = np.cov(rel.T)
    values, vectors = np.linalg.eigh(cov)
    local = rel @ vectors
    half = 2.0 * np.sqrt(values)
    # scale the best-fit ellipse so its area is the ring's
    half *= math.sqrt(abs(area(pts)) / (math.pi * half[0] * half[1]))
    radius = np.hypot(local[:, 0] / half[0], local[:, 1] / half[1])
    return float(np.abs(radius - 1.0).max() * float(half.mean()))
