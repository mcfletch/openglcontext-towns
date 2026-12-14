"""Hoses and wires that join the workshop's apparatus: black rubber hoses that lie on the table between two pieces and copper wires that sag through the air from one to the next.

A span is a model of one length, laid along its own x with its middle at the origin; the layout turns it to run from one piece to the other. Each length in :data:`HOSES` and :data:`WIRES`
(centimetres, end to end) is its own model, so a connection takes the length nearest its two ends and its ends overlap the pieces' fittings by a few centimetres.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_workshop_shapes import lathe, rough, tube, workshop

__all__ = ['HOSES', 'WIRES', 'hose_name', 'wire_name', 'HOSE_END', 'WIRE_END']

#: The lengths, in centimetres, of the hoses and of the wires.
HOSES = (28, 40, 55, 75, 100, 130)
WIRES = (35, 50, 70, 100, 140, 190)
#: How high above the surface the ends of a hose and of a wire are held.
HOSE_END = 0.11
WIRE_END = 0.3
HOSE_RADIUS = 0.009
WIRE_RADIUS = 0.0028


def hose_name(length_cm: int) -> str:
    """The model name of the hose ``length_cm`` long."""
    return 'ws_hose_%d' % length_cm


def wire_name(length_cm: int) -> str:
    """The model name of the wire ``length_cm`` long."""
    return 'ws_wire_%d' % length_cm


def _path(length: float, end: float, mid: float, wander: float, count: int) -> list[tuple[float, float, float]]:
    """Points from one end to the other at height ``end``, falling to ``mid`` at the middle along a parabola, drifting ``wander`` metres sideways."""
    half = length / 2.0
    return [(x, mid + (end - mid) * (x / half) ** 2, wander * math.sin(math.pi * (x / half + 1.0) * 1.5) * (1.0 - abs(x / half) ** 3)) for x in np.linspace(-half, half, count)]


def _hose(f: Frame, cm: int) -> None:
    length = cm / 100.0
    if f.detail >= 2:
        rough(f, 'ws_rubber', (length, HOSE_END, 0.03), centre=(0.0, 0.0))
        return
    count = 14 if f.detail == 0 else 8
    path = _path(length, HOSE_END, HOSE_RADIUS, min(0.03, length * 0.05), count)
    tube(f, 'ws_rubber', path, HOSE_RADIUS, count=8 if f.detail == 0 else 4, ends=False)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            x, y, z = path[0 if sx < 0 else -1]
            lathe(f, 'ws_brass_dark', (x - sx * 0.012, y, z), [(HOSE_RADIUS * 1.3, 0.0), (HOSE_RADIUS * 1.3, 0.016)], count=8, axis=(sx, 0.0, 0.0))


def _wire(f: Frame, cm: int) -> None:
    length = cm / 100.0
    if f.detail >= 2:
        rough(f, 'copper', (length, 0.04, 0.04), lift=0.2)
        return
    count = 14 if f.detail == 0 else 8
    mid = max(0.06, WIRE_END - 0.07 - 0.14 * length)
    path = _path(length, WIRE_END, mid, min(0.05, length * 0.06), count)
    tube(f, 'copper', path, WIRE_RADIUS, count=6 if f.detail == 0 else 3, ends=False)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            x, y, z = path[0 if sx < 0 else -1]
            lathe(f, 'ws_porcelain', (x, y - 0.008, z), [(0.0, 0.0), (0.006, 0.0), (0.006, 0.016), (0.0, 0.016)], count=6)


def _register() -> None:
    for cm in HOSES:
        def hose(f: Frame, cm: int = cm) -> None:
            _hose(f, cm)

        workshop(hose_name(cm), (cm / 100.0, HOSE_END + 0.01, min(0.03, cm * 0.0005) * 1.4 + 0.03), 'a black rubber hose %d cm long with brass collars at its ends, sagging onto the table between its ends' % cm, kind='hose', budget=400,
                 tags=('hose', 'connection'))(hose)
    for cm in WIRES:
        def wire(f: Frame, cm: int = cm) -> None:
            _wire(f, cm)

        mid = max(0.06, WIRE_END - 0.07 - 0.14 * cm / 100.0)
        workshop(wire_name(cm), (cm / 100.0, WIRE_END - mid + 0.012, min(0.05, cm * 0.0006) * 1.4 + 0.02), 'a copper wire %d cm long on porcelain beads, sagging through the air between its ends' % cm, kind='wire', budget=400,
                 tags=('wire', 'connection'))(wire)


_register()
