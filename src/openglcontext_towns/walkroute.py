"""A route a walker takes through a town, for a session to play back (``oglc-view --walk-route``).

The route is made from the graph of the ways a person walks (:attr:`Town.road_graph <openglcontext_towns.town.Town.road_graph>`): it
starts by the market, follows the ways it has walked least, goes straight on where it can and turns back only at a dead end, and
stays within ``extent`` metres of the middle, where a dataset has tiles. The corners are cut a little and the points are a metre
and a half apart, each at ``eye_height`` above the ground ``height`` answers.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from openglcontext_towns.files import write_text
from openglcontext_towns.graph import RoadGraph

__all__ = ['EYE_HEIGHT', 'SPACING', 'gallery_route', 'route_through', 'write_route']

#: Metres from the ground to a walker's eyes.
EYE_HEIGHT = 1.7

#: Metres between the points of a route.
SPACING = 1.5

#: Metres a corner of the route is cut back by.
ROUNDING = 2.5


def _way(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _edges_near(graph: RoadGraph, extent: float) -> dict[int, list[int]]:
    pts = np.asarray(graph.points, dtype='f8')
    inside = {i for i, p in enumerate(pts) if abs(p[0]) <= extent and abs(p[1]) <= extent}
    out: dict[int, list[int]] = defaultdict(list)
    for a, b in graph.edges:
        if a in inside and b in inside:
            out[a].append(b)
            out[b].append(a)
    return out


def _component(adjacent: dict[int, list[int]], start: int) -> set[int]:
    seen, queue = {start}, [start]
    while queue:
        n = queue.pop()
        for m in adjacent[n]:
            if m not in seen:
                seen.add(m)
                queue.append(m)
    return seen


def walk_nodes(graph: RoadGraph, extent: float, length: float) -> list[int]:
    """The nodes of a walk of about ``length`` metres, from the node nearest the middle

    A way walked once is not taken again while another is left; where each has been, the walk goes straight on.
    """
    adjacent = _edges_near(graph, extent)
    if not adjacent:
        return []
    pts = np.asarray(graph.points, dtype='f8')
    start = min(adjacent, key=lambda n: float(np.hypot(*pts[n])))
    allowed = _component(adjacent, start)
    used: dict[tuple[int, int], int] = defaultdict(int)
    path, previous, walked = [start], None, 0.0
    while walked < length:
        here = path[-1]
        options = [m for m in adjacent[here] if m in allowed]
        if not options:
            break
        if previous is not None and len(options) > 1:
            options = [m for m in options if m != previous] or options

        def cost(m: int, here: int = here, previous: int | None = previous) -> tuple[int, float]:
            turn = 0.0
            if previous is not None:
                a = pts[here] - pts[previous]
                b = pts[m] - pts[here]
                turn = abs(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))
            return used[_way(here, m)], turn

        chosen = min(options, key=cost)
        used[_way(here, chosen)] += 1
        walked += float(np.hypot(*(pts[chosen] - pts[here])))
        previous = here
        path.append(chosen)
    return path


def route_through(graph: RoadGraph, height: Callable[[np.ndarray, np.ndarray], np.ndarray], *, extent: float, length: float = 900.0,
                  eye_height: float = EYE_HEIGHT, spacing: float = SPACING) -> np.ndarray:
    """Eye positions (n, 3) along a walk of about ``length`` metres, ``spacing`` metres apart"""
    nodes = walk_nodes(graph, extent, length)
    if len(nodes) < 2:
        return np.zeros((0, 3))
    pts = np.asarray(graph.points, dtype='f8')[nodes]
    pts = _smoothed(pts, ROUNDING)
    legs = np.hypot(*np.diff(pts, axis=0).T)
    along = np.concatenate([[0.0], np.cumsum(legs)])
    samples = np.arange(0.0, along[-1], spacing)
    x = np.interp(samples, along, pts[:, 0])
    z = np.interp(samples, along, pts[:, 1])
    return np.stack([x, np.asarray(height(x, z), dtype='f8') + eye_height, z], axis=1)


def _smoothed(pts: np.ndarray, rounding: float) -> np.ndarray:
    """``pts`` with each corner cut: the corner becomes the two points ``rounding`` metres either side of it"""
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        before, corner, after = pts[i - 1], pts[i], pts[i + 1]
        for other in (before, after):
            gap = other - corner
            distance = float(np.hypot(*gap))
            out.append(corner + gap / distance * min(rounding, distance / 2.0) if distance > 1e-9 else corner)
    out.append(pts[-1])
    return np.asarray(out)


def write_route(path: Path, points: np.ndarray, *, speed: float = 3.0) -> None:
    """The route as the JSON ``oglc-view --walk-route`` reads"""
    write_text(path, json.dumps({'speed': speed, 'points': [[round(float(v), 2) for v in p] for p in points]}))


def gallery_route(eyes: Sequence[Sequence[float]], *, length: float = 900.0, spacing: float = SPACING) -> np.ndarray:
    """Eye positions (n, 3) along the rows of a gallery: the eyes that look at its buildings, a row at a time, each row the other way

    A row is the eyes with one z, in order of x. The route ends in the row that takes it past ``length`` metres.
    """
    rows: dict[float, list[np.ndarray]] = defaultdict(list)
    for eye in eyes:
        rows[round(float(eye[2]), 1)].append(np.asarray(eye, dtype='f8'))
    stops: list[np.ndarray] = []
    walked, reverse = 0.0, False
    for z in sorted(rows):
        for point in sorted(rows[z], key=lambda e: float(e[0]), reverse=reverse):
            if stops:
                walked += float(np.linalg.norm(point - stops[-1]))
            stops.append(point)
        reverse = not reverse
        if walked >= length:
            break
    if len(stops) < 2:
        return np.zeros((0, 3))
    line = np.asarray(stops)
    legs = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(legs)])
    samples = np.arange(0.0, along[-1], spacing)
    return np.stack([np.interp(samples, along, line[:, axis]) for axis in range(3)], axis=1)
