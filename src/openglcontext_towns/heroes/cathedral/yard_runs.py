"""Straight runs of wall and fence as arithmetic: bays of a nominal length stretched to fit between piers, gates and the ends.

A run goes from ``a`` to ``b``. A model placed on it draws its length along its own x and its outside toward +z, and the run's ``yaw`` turns that
outside toward the world: 0 faces +z, a quarter turn +x, a half turn -z and minus a quarter turn -x. The yaw of a run from ``a`` to ``b`` is
therefore fixed by its direction: the local +x of a model turned by ``yaw`` points along ``(cos yaw, -sin yaw)`` in (x, z).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from openglcontext_towns.rng import hash_u64

__all__ = ['Placed', 'split_run', 'run_pieces', 'run_yaw', 'MAX_STRETCH']

#: How far a bay may be stretched or squeezed from its nominal length to fit.
MAX_STRETCH = 0.15


@dataclass(frozen=True)
class Placed:
    """One model placed on the ground: its name, where its origin stands, its turn about +y and the stretch along its length."""

    name: str
    x: float
    z: float
    yaw: float = 0.0
    stretch: float = 1.0
    y: float = 0.0


def run_yaw(a: tuple[float, float], b: tuple[float, float]) -> float:
    """The yaw that lays a model's length from ``a`` toward ``b``: its local +x along ``b - a``."""
    return math.atan2(-(b[1] - a[1]), b[0] - a[0]) + 0.0


def split_run(length: float, openings: Sequence[tuple[float, float]], nominal: float) -> list[tuple[float, float]]:
    """The stretches of a run of ``length`` between its ``openings`` (centre, width), each cut into whole bays of about ``nominal`` metres.

    Returns the ``(start, end)`` of every bay along the run.
    """
    edges = [0.0]
    for centre, width in sorted(openings):
        edges += [centre - width / 2.0, centre + width / 2.0]
    edges.append(length)
    bays: list[tuple[float, float]] = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        span = end - start
        if span < 0.2:
            continue
        count = max(1, round(span / nominal))
        bays += [(start + span * k / count, start + span * (k + 1) / count) for k in range(count)]
    return bays


def run_pieces(a: tuple[float, float], b: tuple[float, float], bay: Callable[[int], str], nominal: float, *,
               openings: Sequence[tuple[float, float, str]] = (), pier: str | None = None, yaw: float | None = None, first: int = 0) -> list[Placed]:
    """The bays, piers and openings of the run from ``a`` to ``b``.

    ``openings`` are ``(centre along the run, width, model)``; each is placed at its centre and the bays stop at its edges. ``bay(k)`` names the model
    of the ``k``-th bay. A pier stands on every second joint inside a stretch, so a stretch of four bays has one at its middle. ``yaw`` is the
    run's own unless given.
    """
    length = math.dist(a, b)
    ux, uz = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    turn = run_yaw(a, b) if yaw is None else yaw
    out: list[Placed] = []

    def at(s: float) -> tuple[float, float]:
        return a[0] + ux * s, a[1] + uz * s

    bays = split_run(length, [(c, w) for c, w, _ in openings], nominal)
    for k, (start, end) in enumerate(bays):
        x, z = at((start + end) / 2.0)
        out.append(Placed(bay(first + k), x, z, turn, (end - start) / nominal))
    if pier is not None:
        stretch = 0
        for (_, end), (start, _) in zip(bays, bays[1:], strict=False):
            if abs(end - start) > 1e-6:
                stretch = 0
                continue
            stretch += 1
            if stretch % 2 == 0:
                x, z = at(end)
                out.append(Placed(pier, x, z, turn))
    for centre, _, name in openings:
        x, z = at(centre)
        out.append(Placed(name, x, z, turn))
    return out


def pick_name(names: Sequence[str], seed: int, kind: str, index: int) -> str:
    """The model in ``names`` chosen for the ``index``-th piece of ``kind``: a fixed shuffle, so neighbours differ and the run is the same every build."""
    return names[hash_u64(seed, kind, index) % len(names)]
