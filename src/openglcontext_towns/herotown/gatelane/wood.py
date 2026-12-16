"""The forest round the fields: where its edge runs, and the trees standing in it and before it, as plain data.

The edge (:func:`wood_edge`) is a radius from the middle of the town that changes with the bearing, so the forest comes in as
tongues and draws back in bays. Behind it (:func:`plan_wood`) firs and broadleaves grow in stands of different heights, young
trees and bushes line the edge, and a few stragglers stand on the rough ground before it. Metres, x east and z south; no GL.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from openglcontext_towns.farmland import Parcel
from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane.imperial import END, ROAD_X
from openglcontext_towns.rng import Stream

__all__ = ['Wild', 'CENTRE', 'DEPTH', 'wood_edge', 'plan_wood', 'gate_road']

Array = np.ndarray

#: The middle of the town, which the fields and the forest are measured from, (x, z).
CENTRE = (0.0, 40.0)
#: How far from the middle of the road no tree stands: past its ditches.
ROAD_CLEAR = 7.5
#: How far the forest goes back from its edge, metres.
DEPTH = 135.0
#: The mean distance of the forest's edge from ``CENTRE``, and the waves that move it in and out: how many in a turn, how far.
_EDGE = 196.0
_WAVES = ((2, 22.0), (5, 16.0), (11, 10.0), (23, 5.0))


@dataclass(frozen=True)
class Wild:
    """A tree or bush growing uncared for: its kind, where, how it is turned, how tall and which of the kind's models."""

    species: str
    x: float
    z: float
    yaw: float
    height: float
    variant: int


def gate_road() -> Array:
    """The middle of the imperial road out of the gate, straight and due south into the forest."""
    return np.array([(ROAD_X, gl.GATE_Z - 4.0), (ROAD_X, END)])


def wood_edge(bearing: npt.ArrayLike, seed: int) -> Array:
    """The distance from ``CENTRE`` at which the forest begins, on the bearings ``atan2(z, x)``."""
    stream = Stream(seed, 'wood-edge')
    angle = np.asarray(bearing, dtype='f8')
    edge = np.full(angle.shape, _EDGE)
    for waves, far in _WAVES:
        edge = edge + far * np.sin(waves * angle + stream.child(waves).uniform(0.0, math.tau))
    return edge


def _patches(stream: Stream, size: float) -> tuple[float, float, float, float]:
    """The bearings and phases of two crossing waves ``size`` metres long, whose product is positive and negative in patches."""
    a, b = stream.child('a').uniform(0.0, math.tau), stream.child('p').uniform(0.0, math.tau)
    return math.cos(a) * math.tau / size, math.sin(a) * math.tau / size, b, stream.child('q').uniform(0.0, math.tau)


def _patch(waves: tuple[float, float, float, float], x: float, z: float) -> float:
    """-1 to 1, changing over tens of metres."""
    kx, kz, p, q = waves
    return math.sin(kx * x + kz * z + p) * math.sin(-kz * x * 1.3 + kx * z * 1.3 + q)


def _tree(stream: Stream, x: float, z: float, depth: float, conifers: tuple[float, float, float, float],
          tallness: tuple[float, float, float, float]) -> Wild:
    """The tree that grows at (x, z), ``depth`` metres into the forest (negative before its edge)."""
    dark = _patch(conifers, x, z) > 0.05
    weights = (6.0, 1.0, 0.6) if dark else (0.5, 2.0, 1.6)
    kind = stream.child('s').choice(('fir', 'oak', 'maple'), weights)
    young = depth < 10.0 and stream.child('young').chance(0.55)
    if young or depth < 0.0:
        tall = stream.child('h').uniform(2.0, 8.0)
        if tall < 4.0:
            kind = 'maple'   # a bush
    else:
        tall = (12.5 + 4.0 * _patch(tallness, x, z)) * stream.child('h').uniform(0.6, 1.3)
        if stream.child('old').chance(0.05):
            tall = stream.child('great').uniform(19.0, 24.0)
    return Wild(kind, x, z, stream.child('y').uniform(0.0, math.tau), tall, stream.child('v').integer(0, 7))


def plan_wood(seed: int, parcels: Sequence[Parcel], clearings: Sequence[tuple[float, float, float]] = ()) -> list[Wild]:
    """The trees of the forest and the stragglers before its edge, clear of the palisade, the road, ``parcels`` and ``clearings``,
    each of those an (x, z, radius)."""
    stream = Stream(seed, 'wood')
    conifers, tallness = _patches(stream.child('conifers'), 190.0), _patches(stream.child('tall'), 110.0)
    spots: list[tuple[float, float, float]] = []   # bearing, distance from CENTRE, depth

    depth = 0.0
    row = 0
    while depth < DEPTH:
        spacing = 3.8 + depth * 0.035
        count = int(math.tau * (_EDGE + depth) / spacing)
        for i in range(count):
            t = stream.child(row, i)
            bearing = math.tau * (i + t.child('a').uniform(-0.45, 0.45)) / count
            back = max(depth + t.child('r').uniform(-0.4, 0.6) * spacing * 1.6, 0.0)
            spots.append((bearing, float(wood_edge(bearing, seed)) + back, back))
        depth += spacing * 1.6
        row += 1
    for n in range(300):
        t = stream.child('straggler', n)
        bearing = t.child('a').uniform(0.0, math.tau)
        # thickest close under the trees
        before = 3.5 + 24.0 * t.child('r').uniform(0.0, 1.0) ** 2
        spots.append((bearing, float(wood_edge(bearing, seed)) - before, -before))

    where = np.array(spots)
    at = np.stack([CENTRE[0] + where[:, 1] * np.cos(where[:, 0]), CENTRE[1] + where[:, 1] * np.sin(where[:, 0])], axis=1)
    free = distance_to_polyline(at, gate_road()) > ROAD_CLEAR
    free &= ~points_in_polygon(at, gl.village_polygon())
    for parcel in parcels:
        free &= ~points_in_polygon(at, parcel.polygon)
    for x, z, radius in clearings:
        free &= np.hypot(at[:, 0] - x, at[:, 1] - z) > radius
    return [_tree(stream.child('tree', n), float(at[n, 0]), float(at[n, 1]), float(where[n, 2]), conifers, tallness)
            for n in map(int, np.flatnonzero(free))]
