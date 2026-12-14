"""Road surfaces from centrelines: each way offset by its half width, trimmed where it meets the offsets of its neighbours.

A way is a chain of edges between two nodes that are junctions or ends; a node with two edges of one kind inside a chain is a
bend. Around a junction the ways are taken in order of angle. Where one way's left offset line meets the next way's right offset
line is a corner; both ways end at it, so the surface has one border running from a way into the junction and out along the next
way. A corner too far from the node (a sharp angle, or the tip of an outer bend) is a bevel of two points. A way is the ribbon
between its left and right offsets, mitred at bends and ending at its corners; the junction is the polygon of the corners round
a node. A way that ends at a node nothing else reaches is closed square across its width.

The result is the geometry alone, in plan: ``ways`` and ``junctions``, and ``kerbs``, the borders along which stone is laid.
Heights, materials and the ground round the road are the caller's.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from openglcontext_towns.geometry import point_in_polygon

__all__ = ['Kerb', 'Way', 'RoadSurface', 'Paving', 'build_surface', 'MITRE_INSIDE', 'MITRE_OUTSIDE', 'MITRE_BEND', 'MERGE']

#: How far from the node a corner may be, in half widths of the wider way, before it is a bevel: inside the angle between two
#: ways, and on the outside of a bend, where the tip of the mitre runs away fastest.
MITRE_INSIDE = 6.0
MITRE_OUTSIDE = 2.5
#: The longest a mitre may run at a bend inside a way, in half widths.
MITRE_BEND = 2.5
#: Junction nodes joined by a way shorter than this many half widths of the widest way at either are one junction.
MERGE = 2.0


@dataclass(frozen=True)
class Kerb:
    """A border of the surface along which kerb stones are laid: its points in plan, the kind of way, and whether it closes a way's end."""

    points: np.ndarray
    kind: str
    end: bool = False
    #: Which side of the direction the points run in faces away from the road: 1 the left, -1 the right.
    side: int = 1


@dataclass(frozen=True)
class Way:
    """One way's surface: its left and right edges, as many points each, from its first node to its last."""

    nodes: tuple[int, ...]
    kind: str
    left: np.ndarray
    right: np.ndarray

    @property
    def polygon(self) -> np.ndarray:
        """The outline, counter-clockwise: the right edge forward and the left edge back."""
        return np.concatenate([self.right, self.left[::-1]])

    @property
    def inverted(self) -> bool:
        """Whether the corners at its ends have crossed, so that its outline is wound the wrong way: the way is shorter than the
        junctions at its ends take of it, and their polygons cover what it would."""
        x, y = self.polygon[:, 0], self.polygon[:, 1]
        return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) < 0.0


class Paving:
    """Where the surface is paved: the union of the outlines of its ways and junctions, asked of one point at a time."""

    def __init__(self, outlines: Sequence[np.ndarray]) -> None:
        self.outlines = [np.asarray(o, dtype='f8') for o in outlines]
        self._low = np.array([o.min(axis=0) for o in self.outlines]).reshape(-1, 2)
        self._high = np.array([o.max(axis=0) for o in self.outlines]).reshape(-1, 2)

    def covers(self, point: Sequence[float] | np.ndarray) -> bool:
        """Whether ``point`` (x, z) lies inside any outline."""
        p = np.asarray(point, dtype='f8')
        near = np.flatnonzero(np.all((self._low <= p) & (p <= self._high), axis=1))
        return any(point_in_polygon(p, self.outlines[k]) for k in near)


@dataclass
class RoadSurface:
    ways: dict[tuple[int, ...], Way] = field(default_factory=dict)
    #: Each junction's polygon, counter-clockwise; none where the ways pass straight through or end.
    junctions: dict[int, np.ndarray] = field(default_factory=dict)
    #: The kind of way each junction is paved as: that of its widest way.
    junction_kinds: dict[int, str] = field(default_factory=dict)
    kerbs: list[Kerb] = field(default_factory=list)
    #: The nodes at which one way ends.
    ends: list[int] = field(default_factory=list)

    @cached_property
    def paving(self) -> Paving:
        """The paved ground: every way that is not inverted and every junction."""
        return Paving([*(w.polygon for w in self.ways.values() if not w.inverted), *self.junctions.values()])


def _left(direction: np.ndarray) -> np.ndarray:
    return np.array([-direction[1], direction[0]])


def _corner(node: np.ndarray, d_i: np.ndarray, h_i: float, d_j: np.ndarray, h_j: float, gap: float) -> list[np.ndarray]:
    """The points where the left side of way i and the right side of the next way j end: one where the offset lines meet near
    enough, two (a bevel) where they do not."""
    on_i = node + _left(d_i) * h_i
    on_j = node - _left(d_j) * h_j
    det = float(d_i[0] * (-d_j[1]) - d_i[1] * (-d_j[0]))
    if abs(det) > 1e-9:
        rhs = on_j - on_i
        t = (rhs[0] * (-d_j[1]) - rhs[1] * (-d_j[0])) / det
        meeting = on_i + d_i * t
        limit = (MITRE_INSIDE if gap < math.pi else MITRE_OUTSIDE) * max(h_i, h_j)
        if float(np.linalg.norm(meeting - node)) <= limit:
            return [meeting]
    if float(np.linalg.norm(on_i - on_j)) < 1e-9:
        return [on_i]
    return [on_i, on_j]


def _bend(here: np.ndarray, before: np.ndarray, after: np.ndarray, half: float) -> np.ndarray:
    """The offset of a bend at ``here`` to its left by ``half``, mitred and no longer than ``MITRE_BEND`` half widths."""
    d0 = here - before
    d1 = after - here
    d0, d1 = d0 / float(np.linalg.norm(d0)), d1 / float(np.linalg.norm(d1))
    n0, n1 = _left(d0), _left(d1)
    m = n0 + n1
    length = float(np.linalg.norm(m))
    if length < 1e-9:
        return here + n0 * half
    offset = m / length * half * math.sqrt(2.0 / (1.0 + float(np.dot(n0, n1))))
    reach = float(np.linalg.norm(offset))
    if reach > MITRE_BEND * half:
        offset = offset / reach * MITRE_BEND * half
    return here + offset


def _merged(pts: np.ndarray, edges: Mapping[tuple[int, int], str],
            halves: Mapping[str, float]) -> tuple[np.ndarray, dict[tuple[int, int], str]]:
    """The nodes with each cluster of junctions closer than ``MERGE`` half widths made one node at its middle, and the edges re-pointed.

    Edges inside a cluster are dropped, and of several edges now between the same two nodes the widest is kept.
    """
    degree: dict[int, list[str]] = defaultdict(list)
    for (a, b), kind in edges.items():
        degree[a].append(kind)
        degree[b].append(kind)
    parent = {n: n for n in degree}

    def find(n: int) -> int:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a, b in edges:
        if len(degree[a]) < 3 or len(degree[b]) < 3:
            continue
        reach = MERGE * max(halves[k] for k in (*degree[a], *degree[b]))
        if float(np.linalg.norm(pts[a] - pts[b])) < reach:
            parent[find(a)] = find(b)
    clusters: dict[int, list[int]] = defaultdict(list)
    for n in parent:
        clusters[find(n)].append(n)
    moved = pts.copy()
    for members in clusters.values():
        if len(members) > 1:
            moved[members] = pts[members].mean(axis=0)
    out: dict[tuple[int, int], str] = {}
    for (a, b), kind in edges.items():
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        key = (min(ra, rb), max(ra, rb))
        if key not in out or halves[kind] > halves[out[key]]:
            out[key] = kind
    # each kept node stands where its cluster's middle is
    for root, members in clusters.items():
        moved[root] = moved[members[0]]
    return moved, out


def _chains(around: Mapping[int, Sequence[tuple[int, str]]]) -> list[tuple[list[int], str]]:
    """The ways: runs of nodes from a junction or an end to the next, through nodes where two edges of one kind meet."""
    def through(node: int) -> bool:
        ways = around[node]
        return len(ways) == 2 and ways[0][1] == ways[1][1]

    seen: set[tuple[int, int]] = set()
    chains: list[tuple[list[int], str]] = []

    def walk(start: int, first: int, kind: str) -> None:
        chain = [start, first]
        seen.add((start, first))
        while through(chain[-1]) and chain[-1] != start:
            nxt = next(other for other, _k in around[chain[-1]] if other != chain[-2])
            seen.add((chain[-1], nxt))
            chain.append(nxt)
        seen.add((chain[-1], chain[-2]))
        chains.append((chain, kind))

    for node in sorted(around):
        if through(node):
            continue
        for other, kind in around[node]:
            if (node, other) not in seen:
                walk(node, other, kind)
    for node in sorted(around):                      # rings with no junction on them
        for other, kind in around[node]:
            if (node, other) not in seen and (other, node) not in seen:
                walk(node, other, kind)
    return chains


def build_surface(points: Sequence[Sequence[float]], edges: Mapping[tuple[int, int], str], halves: Mapping[str, float]) -> RoadSurface:
    """The surfaces and kerbs of the ways ``edges`` (node pairs to a kind of way) between ``points``, each kind ``halves[kind]`` either side of its centreline."""
    pts = np.asarray(points, dtype='f8')
    pts, edges = _merged(pts, edges, halves)
    around: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for (a, b), kind in edges.items():
        around[a].append((b, kind))
        around[b].append((a, kind))
    chains = _chains(around)
    junction_nodes = {n for chain, _k in chains for n in (chain[0], chain[-1])}
    left_end: dict[tuple[int, int], np.ndarray] = {}
    right_end: dict[tuple[int, int], np.ndarray] = {}
    result = RoadSurface()
    bevels: list[tuple[np.ndarray, np.ndarray, str, np.ndarray]] = []
    # the ends of ways meeting at each junction or end are kept per (node, next node of the way), whichever chain it belongs to
    for node in sorted(junction_nodes):
        ways = around[node]
        here = pts[node]
        directions = []
        for other, _kind in ways:
            d = pts[other] - here
            directions.append(d / float(np.linalg.norm(d)))
        angles = [math.atan2(d[1], d[0]) for d in directions]
        order = sorted(range(len(ways)), key=lambda k: angles[k])
        if len(ways) == 1:
            other, kind = ways[0]
            h = halves[kind]
            left_end[(node, other)] = here + _left(directions[0]) * h
            right_end[(node, other)] = here - _left(directions[0]) * h
            result.ends.append(node)
            result.kerbs.append(Kerb(np.array([right_end[(node, other)], left_end[(node, other)]]), kind, end=True, side=1))
            continue
        boundary: list[np.ndarray] = []
        for position, i in enumerate(order):
            j = order[(position + 1) % len(order)]
            gap = (angles[j] - angles[i]) % (2 * math.pi) or 2 * math.pi
            corner = _corner(here, directions[i], halves[ways[i][1]], directions[j], halves[ways[j][1]], gap)
            left_end[(node, ways[i][0])] = corner[0]
            right_end[(node, ways[j][0])] = corner[-1]
            boundary.extend(corner)
            if len(corner) == 2:
                kind = max((ways[i][1], ways[j][1]), key=lambda k: halves[k])
                bevels.append((corner[0], corner[1], kind, here))
        polygon = np.array(boundary)
        if len(polygon) >= 3 and _shoelace(polygon) > 1e-9:
            result.junctions[node] = polygon
            result.junction_kinds[node] = max((kind for _other, kind in ways), key=lambda k: halves[k])
    for chain, kind in chains:
        h = halves[kind]
        left, right = [left_end[(chain[0], chain[1])]], [right_end[(chain[0], chain[1])]]
        for k in range(1, len(chain) - 1):
            before, here, after = pts[chain[k - 1]], pts[chain[k]], pts[chain[k + 1]]
            left.append(_bend(here, before, after, h))
            right.append(_bend(here, after, before, h))
        left.append(right_end[(chain[-1], chain[-2])])
        right.append(left_end[(chain[-1], chain[-2])])
        left, right = _inside_the_corners(left, right, pts[chain[1]] - pts[chain[0]], pts[chain[-1]] - pts[chain[-2]])
        way = Way(tuple(chain), kind, np.array(left), np.array(right))
        result.ways[way.nodes] = way
        if not way.inverted:
            result.kerbs.append(Kerb(way.right, kind, side=-1))
            result.kerbs.append(Kerb(way.left, kind, side=1))
    for p, q, kind, here in bevels:
        outward = _left(q - p)
        result.kerbs.append(Kerb(np.array([p, q]), kind, side=1 if float(np.dot(outward, (p + q) / 2 - here)) >= 0 else -1))
    return result


def _inside_the_corners(left: list[np.ndarray], right: list[np.ndarray], first: np.ndarray, last: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The edges of a way without the bend vertices that the trimmed corners at its ends have passed.

    Where the corner of a sharp junction is taken further along the way than its first vertex, the edge would run to that vertex and
    back; the vertex lies under the junction, so it goes, on both edges, which keep as many points each as one another.
    """
    first, last = first / max(float(np.linalg.norm(first)), 1e-9), last / max(float(np.linalg.norm(last)), 1e-9)
    while len(left) > 2 and (float(np.dot(left[1] - left[0], first)) < 0.0 or float(np.dot(right[1] - right[0], first)) < 0.0):
        del left[1], right[1]
    while len(left) > 2 and (float(np.dot(left[-1] - left[-2], last)) < 0.0 or float(np.dot(right[-1] - right[-2], last)) < 0.0):
        del left[-2], right[-2]
    return left, right


def _shoelace(polygon: np.ndarray) -> float:
    x, y = polygon[:, 0], polygon[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0
