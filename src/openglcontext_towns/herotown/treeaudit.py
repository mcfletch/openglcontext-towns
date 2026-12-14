"""Measures of a tree model that say whether it is one tree: its wood in one piece, its leaves near the wood, its foot on the ground.

Every length is a fraction of the model's height, so the same limit applies to a tree of any size. The models are arrays: bark and leaf
positions ``(n, 3)`` and triangle indices.
"""
from __future__ import annotations

import numpy as np

__all__ = ['wood_pieces', 'leaf_reach', 'foot_spread', 'foot_height', 'problems', 'WELD', 'JOIN', 'REACH', 'FOOT_LIMIT', 'FOOT_RISE']

Array = np.ndarray

#: Vertices closer than this, as a fraction of the model's height, are one vertex.
WELD = 1e-5
#: Wood pieces with vertices within this share of the tree's height are one piece. The grown trees' branches are separate tubes that
#: start on their parent's axis, so the nearest vertices of a branch and its parent are a metamer apart: the shipped models need 0.005
#: to 0.0125 to be one piece, and the forest demo's maples (0.04 to 0.08) and fir (0.017) are not.
JOIN = 0.015
#: The farthest a leaf card's centre is from the wood, as a share of the height, at the near level and at the walking level. A level
#: merges its cards into larger ones standing where thin twigs were dropped: the shipped levels reach 0.36 and 0.51.
REACH = (0.40, 0.55)
#: The farthest the wood within ``FOOT_RISE`` of the ground reaches from the trunk's axis. The widest flare of the shipped models, an
#: oak's, is 0.07; a root arm of the forest demo's fir reaches 0.24.
FOOT_LIMIT = 0.09
FOOT_RISE = 0.03


def _nearest(points: Array, queries: Array) -> Array:
    """The distance from each of ``queries`` to the nearest of ``points``."""
    out = np.empty(len(queries))
    for start in range(0, len(queries), 512):
        block = queries[start:start + 512]
        out[start:start + 512] = np.sqrt(((block[:, None, :] - points[None, :, :]) ** 2).sum(axis=2).min(axis=1))
    return out


def wood_pieces(positions: Array, indices: Array, tolerance: float) -> int:
    """The number of separate pieces of the wood.

    Triangles that share a vertex position are one piece, and so are pieces with vertices within ``tolerance`` of each other:
    a side branch is its own tube that starts inside its parent's, and its first ring is as far from the parent's rings as the
    parent is thick.
    """
    triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    used = np.unique(triangles)
    points = np.asarray(positions, dtype='f8')[used]
    _, welded = np.unique(np.round(points / WELD).astype(np.int64), axis=0, return_inverse=True)
    welded = np.asarray(welded).ravel()
    renumber = np.full(len(positions), -1, dtype=np.int64)
    renumber[used] = welded
    parent = list(range(int(welded.max()) + 1))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    corners = renumber[triangles]
    for a, b in np.unique(np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]]), axis=0):
        join(int(a), int(b))
    for start in range(0, len(points), 256):
        block = points[start:start + 256]
        close = ((block[:, None, :] - points[None, :, :]) ** 2).sum(axis=2) <= tolerance * tolerance
        for i, j in zip(*np.nonzero(close), strict=True):
            join(int(welded[start + i]), int(welded[j]))
    return len({find(a) for a in range(len(parent))})


def leaf_reach(wood: Array, leaf_positions: Array, leaf_indices: Array) -> float:
    """The farthest any leaf triangle's centre is from the nearest vertex of the wood."""
    triangles = np.asarray(leaf_indices, dtype=np.int64).reshape(-1, 3)
    centres = np.asarray(leaf_positions, dtype='f8')[triangles].mean(axis=1)
    return float(_nearest(np.asarray(wood, dtype='f8'), centres).max())


def foot_height(wood: Array) -> float:
    """The lowest point of the wood: how far its foot is above (positive) or below (negative) the ground it was modelled on."""
    return float(np.asarray(wood)[:, 1].min())


def foot_spread(wood: Array, height: float) -> float:
    """The farthest the wood within ``height`` of its lowest point reaches from the trunk's axis through the origin.

    A swelling at the foot of the trunk is wide and short; a root arm lying on the ground is long and thin, and cuts through or
    hovers over ground that is not level.
    """
    points = np.asarray(wood, dtype='f8')
    low = points[points[:, 1] <= points[:, 1].min() + height]
    return float(np.hypot(low[:, 0], low[:, 2]).max())


def problems(bark_positions: Array, bark_indices: Array, leaf_positions: Array, leaf_indices: Array, level: int) -> list[str]:
    """What is wrong with the model at ``level`` (0 near, 1 walking): the wood in pieces, a leaf card far from it, a foot off the ground or on root arms."""
    found = []
    pieces = wood_pieces(bark_positions, bark_indices, JOIN)
    if pieces != 1:
        found.append('the wood is %d pieces' % pieces)
    reach = leaf_reach(bark_positions, leaf_positions, leaf_indices)
    if reach > REACH[min(level, 1)]:
        found.append('a leaf card is %.2f of the height from the wood' % reach)
    if abs(foot_height(bark_positions)) > 0.003:
        found.append('the foot is %.3f of the height off the ground' % foot_height(bark_positions))
    spread = foot_spread(bark_positions, FOOT_RISE)
    if spread > FOOT_LIMIT:
        found.append('the wood at the foot reaches %.2f of the height from the trunk' % spread)
    return found
