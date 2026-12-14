"""Blocks: the ground between streets, inset from the road edge, with backland lanes cut through the big ones."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openglcontext_towns.fields import THIEVES_CROWDING, Fields
from openglcontext_towns.geometry import (
    area,
    centroid,
    ensure_ccw,
    inset_polygon,
    oriented_box,
    simplify_polyline,
    split_polygon,
)
from openglcontext_towns.graph import Face
from openglcontext_towns.rng import Stream, hash_u64

__all__ = ['Block', 'blocks_from_faces', 'subdivide', 'half_widths', 'HALF_WIDTH']

#: Half the width of each kind of way: how far a block's edge stands back from its centreline.
#: A block in a crowded quarter is cut across when it is wider than this, metres.
DENSE_BLOCK = 22.0

HALF_WIDTH = {'main': 4.6, 'street': 3.3, 'lane': 1.7, 'wall': 4.5, 'edge': 1.0}

#: The verge between a way's paving and the front of the buildings along it, metres; a crowded town's streets and lanes have 0.4 of it less.
VERGE = {'main': 0.9, 'street': 0.8, 'lane': 0.4, 'wall': 1.5}


def half_widths(crowding: float = 0.0) -> dict[str, float]:
    """:data:`HALF_WIDTH` for a town of this crowding: half the paved width of the way and its verge, so a crowded town's streets and lanes are closer."""
    from openglcontext_towns.roads import way_widths
    out = dict(HALF_WIDTH)
    for kind, width in way_widths(crowding).items():
        out[kind] = width / 2.0 + VERGE[kind] * (1.0 - (0.4 * crowding if kind in ('street', 'lane') else 0.0))
    return out


@dataclass
class Block:
    """A block of buildable ground: its outline and the kind of way along each edge."""

    polygon: np.ndarray
    kinds: list[str]
    id: str = ''
    depth: int = 0
    #: Lane chords cut through this block's ancestors, for drawing the lanes.
    lanes: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.id:
            c = centroid(self.polygon)
            self.id = 'b%012x' % (hash_u64(round(c[0] * 2), round(c[1] * 2), round(area(self.polygon))) & 0xFFFFFFFFFFFF)

    @property
    def area(self) -> float:
        return area(self.polygon)


def blocks_from_faces(faces: list[Face], keep_clear: bool = False, halves: dict[str, float] | None = None) -> list[Block]:
    """Each face inset by half the width of the ways around it; faces too small to build on are dropped.

    A face that will not inset whole (a sharp wedge, a narrow sliver) is cut in two across its long
    axis and each half tried again, so one bad corner does not lose the ground beside it. A face that only a thinner margin insets is
    taken at 0.7 of the road's half width; with ``keep_clear`` the margins tried stay outside the road's own width (0.9, then 0.82),
    so that no plot is cut over a road, and a face that will not take them is split instead.
    """
    blocks: list[Block] = []
    halves = halves if halves is not None else HALF_WIDTH
    for face in faces:
        polygon, kinds = simplify_face(ensure_ccw(face.polygon), list(face.kinds))
        blocks.extend(_inset_block(polygon, kinds, 0, (1.0, 0.9, 0.82) if keep_clear else (1.0, 0.7), halves))
    return blocks


def simplify_face(polygon: np.ndarray, kinds: list[str], tolerance: float = 0.3) -> tuple[np.ndarray, list[str]]:
    """Merge the edges of each run of one kind of way that are straight to within ``tolerance`` metres.

    A curved street is a chain of short edges; an inset of the chain is a chain of mitres, and the
    short edges where streets meet make them sharp. Fewer, longer edges inset cleanly.
    """
    n = len(polygon)
    start = next((i for i in range(n) if kinds[i] != kinds[i - 1]), 0)
    order = [(start + i) % n for i in range(n)]
    out_pts: list[np.ndarray] = []
    out_kinds: list[str] = []
    i = 0
    while i < n:
        kind = kinds[order[i]]
        j = i
        while j + 1 < n and kinds[order[j + 1]] == kind:
            j += 1
        run = np.array([polygon[order[k]] for k in range(i, j + 1)] + [polygon[order[(j + 1) % n]]])
        simple = simplify_polyline(run, tolerance)
        for k in range(len(simple) - 1):
            out_pts.append(simple[k])
            out_kinds.append(kind)
        i = j + 1
    keep = [k for k in range(len(out_pts)) if np.linalg.norm(out_pts[k] - out_pts[(k + 1) % len(out_pts)]) > 0.3]
    pts = np.array([out_pts[k] for k in keep])
    return (pts, [out_kinds[k] for k in keep]) if len(pts) >= 3 else (polygon, kinds)


def _inset_block(polygon: np.ndarray, kinds: list[str], depth: int, scales: tuple[float, ...], halves: dict[str, float]) -> list[Block]:
    if abs(area(polygon)) < 150.0:
        return []
    distances = np.array([halves[k] for k in kinds])
    for scale in scales:
        inset = inset_polygon(polygon, distances * scale)
        if inset is not None:
            return [Block(inset, kinds)] if area(inset) >= 150.0 else []
    if depth >= 4:
        return []
    centre, axes, size = oriented_box(polygon)
    cut = split_polygon(polygon, centre, axes[1])
    if cut is None:
        return []
    out: list[Block] = []
    for piece in cut[:2]:
        out.extend(_inset_block(piece, _kinds_for(polygon, kinds, piece), depth + 1, scales, halves))
    return out


def _kinds_for(original: np.ndarray, original_kinds: list[str], part: np.ndarray) -> list[str]:
    """The kind of each edge of a piece cut from ``original``: its parent's, or a lane where it was cut."""
    kinds = []
    n = len(original)
    for i in range(len(part)):
        a, b = part[i], part[(i + 1) % len(part)]
        mid = (a + b) / 2
        kind = 'lane'
        for j in range(n):
            p, q = original[j], original[(j + 1) % n]
            d = q - p
            length = float(np.linalg.norm(d))
            if length < 1e-9:
                continue
            t = float(np.dot(mid - p, d)) / (length * length)
            if 0.0 <= t <= 1.0 and float(np.linalg.norm(p + t * d - mid)) < 1e-4:
                kind = original_kinds[j]
                break
        kinds.append(kind)
    return kinds


def subdivide(block: Block, fields: Fields, seed: int, max_depth: int = 9) -> list[Block]:
    """Cut backland lanes through a block that is too deep or too long; returns the leaf blocks.

    A block deeper than two plots and a lane's width is cut along its long axis, so the new halves
    have frontage on the lane; a block much longer than a street's usual run is cut across. Cut
    positions come from the block's id, so a block that is not edited cuts the same way every time.
    """
    polygon = ensure_ccw(block.polygon)
    centre, axes, size = oriented_box(polygon)
    wealth = float(fields.wealth(centre[None, :])[0])
    age = float(fields.age(centre[None, :])[0])
    # a thieves' quarter and a poor one are built close, with a lane to every few houses
    crowd = min(1.0, float(fields.crowding_at(centre[None, :])[0]) / THIEVES_CROWDING)
    if wealth < 0.2:
        crowd = 1.0
    depth_plot = 11.0 + 10.0 * wealth - 3.0 * crowd
    stream = Stream(seed, 'lanes', block.id)
    if block.depth >= max_depth or block.area <= 450.0:
        return [block]
    long_cut = size[1] > 2.0 * depth_plot + 7.0
    if not long_cut and size[0] <= (40.0 + 20.0 * wealth) * (1.0 - crowd) + DENSE_BLOCK * crowd:
        return [block]
    lane_half = half_widths(fields.plan.world.crowding)['lane'] * (0.8 + 0.5 * (1.0 - age))
    parts: list[Block] | None = None
    # a cut can leave a piece too thin to inset; try other angles and positions before settling for none
    for attempt in range(6):
        s = stream.child('try', attempt)
        # a lane is laid straight, down the middle of the block behind both rows of houses; it is only tilted or moved when the
        # straight cut leaves a piece too thin to build on
        tilt = s.uniform(-0.28, 0.28) * 0.25 * attempt
        c, sn = math.cos(tilt), math.sin(tilt)
        spread = 0.04 + 0.04 * attempt
        if long_cut:
            offset = s.uniform(-spread, spread) * size[1]
            point, direction = centre + axes[1] * offset, axes[0] * c + axes[1] * sn
        else:
            offset = s.uniform(-spread, spread) * size[0]
            point, direction = centre + axes[0] * offset, axes[1] * c - axes[0] * sn
        result = split_polygon(polygon, point, direction)
        if result is None:
            continue
        first, second, chord = result
        built: list[Any] = []
        for piece in (first, second):
            kinds = _kinds_for(polygon, block.kinds, piece)
            distances = np.array([lane_half if k == 'lane' else 0.0 for k in kinds])
            inset = inset_polygon(piece, distances)
            if inset is None and attempt == 5:
                inset = piece  # the lane is drawn over the plots' edge rather than between them
            if inset is None or area(inset) < 120.0:
                built = []
                break
            built.append(Block(inset, kinds, depth=block.depth + 1, lanes=[*block.lanes, chord]))
        if built:
            parts = built
            break
    if parts is None:
        return [block]
    leaves: list[Block] = []
    for part in parts:
        leaves.extend(subdivide(part, fields, seed, max_depth))
    return leaves
