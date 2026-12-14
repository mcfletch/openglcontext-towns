"""A planar road graph from polylines: crossings split, junctions shared, blocks read off as faces."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from openglcontext_towns.geometry import area

__all__ = ['RoadGraph', 'Face', 'build_graph', 'join_ends', 'REACH']

#: Widths (metres) of each kind of way, kerb to kerb.
WIDTHS = {'main': 8.0, 'street': 5.4, 'lane': 2.8, 'wall': 7.0, 'edge': 2.0}
#: Importance when two kinds share an edge: the larger wins.
RANK = {'edge': 0, 'lane': 1, 'street': 2, 'main': 3, 'wall': 4}


#: How far a lane's end is carried on to reach a way's centreline, metres. A block's edge stands a half width and a verge from the
#: centreline of the way it fronts, up to 4.6 m, and a lane that meets the way at an angle has further to go along its own line.
REACH = 9.0
#: How far past a way's centreline a lane that joins it is drawn, metres; the snap of :func:`build_graph` makes the two ends one point.
OVERSHOOT = 0.05


@dataclass
class Face:
    """A block of ground bounded by ways: its outline and the kind of way along each edge."""

    polygon: np.ndarray
    kinds: list[str]
    nodes: list[int]


@dataclass
class RoadGraph:
    points: list[tuple[float, float]] = field(default_factory=list)
    edges: dict[tuple[int, int], str] = field(default_factory=dict)

    def neighbours(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for a, b in self.edges:
            out[a].append(b)
            out[b].append(a)
        return out

    def edge_kind(self, a: int, b: int) -> str:
        return self.edges.get((a, b)) or self.edges[(b, a)]

    def faces(self) -> list[Face]:
        """Every bounded face, each counter-clockwise."""
        edges = dict(self.edges)
        while True:  # prune dead ends: they bound no block
            degree: dict[int, int] = defaultdict(int)
            for a, b in edges:
                degree[a] += 1
                degree[b] += 1
            dead = {n for n, d in degree.items() if d < 2}
            if not dead:
                break
            edges = {e: k for e, k in edges.items() if e[0] not in dead and e[1] not in dead}
        adj: dict[int, list[int]] = defaultdict(list)
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        pts = np.array(self.points, dtype='f8')
        for n, lst in adj.items():
            lst.sort(key=lambda m: math.atan2(pts[m][1] - pts[n][1], pts[m][0] - pts[n][0]))
        seen: set[tuple[int, int]] = set()
        faces: list[Face] = []
        for a, b in list(edges) + [(b, a) for a, b in edges]:
            if (a, b) in seen:
                continue
            ring = []
            u, v = a, b
            guard = 0
            while (u, v) not in seen and guard < 10000:
                seen.add((u, v))
                ring.append(u)
                nb = adj[v]
                i = nb.index(u)
                w = nb[(i - 1) % len(nb)]
                u, v = v, w
                guard += 1
            if len(ring) < 3:
                continue
            poly = pts[ring]
            if area(poly) <= 1.0:
                continue  # the outer face winds the other way
            kinds = [self.edge_kind(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]
            faces.append(Face(poly, kinds, ring))
        return faces


def build_graph(polylines: list[tuple[np.ndarray, str]], snap: float = 0.4) -> RoadGraph:
    """Split every polyline where it crosses another and join them at shared points."""
    segs: list[tuple[np.ndarray, np.ndarray, str]] = []
    for line, kind in polylines:
        for a, b in zip(line[:-1], line[1:]):
            if np.linalg.norm(b - a) > 1e-3:
                segs.append((np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8'), kind))
    n = len(segs)
    if n == 0:
        return RoadGraph()
    a = np.array([s[0] for s in segs])
    b = np.array([s[1] for s in segs])
    r = b - a
    cuts: list[list[float]] = [[] for _ in range(n)]
    for i in range(n):
        lo = np.minimum(a[i], b[i]) - 1e-6
        hi = np.maximum(a[i], b[i]) + 1e-6
        close = np.flatnonzero(
            (np.maximum(a[:, 0], b[:, 0]) >= lo[0]) & (np.minimum(a[:, 0], b[:, 0]) <= hi[0])
            & (np.maximum(a[:, 1], b[:, 1]) >= lo[1]) & (np.minimum(a[:, 1], b[:, 1]) <= hi[1]))
        close = close[close != i]
        if close.size == 0:
            continue
        s = r[close]
        denom = r[i, 0] * s[:, 1] - r[i, 1] * s[:, 0]
        ok = np.abs(denom) > 1e-9
        d = a[close] - a[i]
        t = np.where(ok, (d[:, 0] * s[:, 1] - d[:, 1] * s[:, 0]) / np.where(ok, denom, 1.0), -1.0)
        u = np.where(ok, (d[:, 0] * r[i, 1] - d[:, 1] * r[i, 0]) / np.where(ok, denom, 1.0), -1.0)
        hit = ok & (t > 1e-6) & (t < 1 - 1e-6) & (u >= -1e-6) & (u <= 1 + 1e-6)
        cuts[i].extend(t[hit].tolist())
    graph = RoadGraph()
    index: dict[tuple[int, int], int] = {}

    def node(p: np.ndarray) -> int:
        key = (round(p[0] / snap), round(p[1] / snap))
        for dx in (0, 1, -1):
            for dz in (0, 1, -1):
                k = (key[0] + dx, key[1] + dz)
                if k in index:
                    q = np.array(graph.points[index[k]])
                    if abs(q[0] - p[0]) < snap and abs(q[1] - p[1]) < snap:
                        return index[k]
        index[key] = len(graph.points)
        graph.points.append((float(p[0]), float(p[1])))
        return index[key]

    for i, (p, q, kind) in enumerate(segs):
        ts = sorted({0.0, 1.0, *cuts[i]})
        ids = [node(p + (q - p) * t) for t in ts]
        for n0, n1 in zip(ids[:-1], ids[1:]):
            if n0 == n1:
                continue
            key = (n0, n1) if (n0, n1) in graph.edges else (n1, n0) if (n1, n0) in graph.edges else (n0, n1)
            old = graph.edges.get(key)
            if old is None or RANK[kind] > RANK[old]:
                graph.edges[key] = kind
    return graph


def join_ends(polylines: list[tuple[np.ndarray, str]], *, reach: float = REACH, kind: str = 'lane') -> list[tuple[np.ndarray, str]]:
    """The polylines with each end of a ``kind`` line carried on, along its own direction, to the first other line within ``reach``.

    A lane cut through a block ends at the block's edge, which is a verge short of the centreline of the way beside it. Carried on to
    that centreline, the lane and the way share a point, so :func:`build_graph` makes a junction there and the two are one surface.
    An end with no line ahead of it within ``reach`` stays where it is.
    """
    owners = [i for i, (line, _kind) in enumerate(polylines) for _ in range(len(line) - 1)]
    if not owners:
        return list(polylines)
    starts = np.vstack([np.asarray(line, dtype='f8')[:-1] for line, _kind in polylines])
    runs = np.vstack([np.asarray(line, dtype='f8')[1:] for line, _kind in polylines]) - starts
    owner = np.array(owners)
    out: list[tuple[np.ndarray, str]] = []
    for i, (line, line_kind) in enumerate(polylines):
        line = np.array(line, dtype='f8')
        if line_kind == kind and len(line) >= 2:
            for end, inner in ((0, 1), (-1, -2)):
                heading = line[end] - line[inner]
                length = float(np.linalg.norm(heading))
                if length < 1e-9:
                    continue
                hit = _first_hit(line[end], heading / length, starts, runs, owner != i, reach)
                if hit is not None:
                    line[end] = line[end] + heading / length * (hit + OVERSHOOT)
        out.append((line, line_kind))
    return out


def _first_hit(origin: np.ndarray, heading: np.ndarray, starts: np.ndarray, runs: np.ndarray, usable: np.ndarray, reach: float) -> float | None:
    """The distance along ``heading`` from ``origin`` to the first of the segments ``usable`` marks, if it is within ``reach``."""
    denom = heading[0] * runs[:, 1] - heading[1] * runs[:, 0]
    ok = usable & (np.abs(denom) > 1e-9)
    safe = np.where(ok, denom, 1.0)
    d = starts - origin
    along = (d[:, 0] * runs[:, 1] - d[:, 1] * runs[:, 0]) / safe
    across = (d[:, 0] * heading[1] - d[:, 1] * heading[0]) / safe
    hits = ok & (along > 1e-6) & (along <= reach) & (across >= -1e-6) & (across <= 1.0 + 1e-6)
    return float(along[hits].min()) if bool(hits.any()) else None
