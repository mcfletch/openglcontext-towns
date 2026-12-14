"""Cutting the rooms out of a house's exterior.

Some parts of a town house are whole solids that reach back through its walls: a front gable is a small house of its own
standing 3 m into the main one, and a turret is a column on a corner. :func:`carve` removes whatever of a mesh lies inside
a set of boxes, and :func:`interior_boxes` gives the boxes that are a house's rooms. The exterior seen from the street is
unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from openglcontext_towns.townhouse.floorplan import front_door_leaf
from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.shell import Shell, Wing

__all__ = ['carve', 'interior_boxes', 'wing_boxes', 'wing_doorways', 'Box']

#: A box as its low and high corners.
Box = tuple[tuple[float, float, float], tuple[float, float, float]]
#: How near a side of a box a point counts as being on it.
ON = 1e-6


def interior_boxes(shell: Shell) -> list[Box]:
    """The boxes between the inner faces of the walls, storey by storey, less where the open front door swings."""
    boxes: list[Box] = []
    door = shell.front_door
    for storey in shell.storeys:
        room = storey.inner.grown(-0.005)
        low = storey.base if storey.index else -0.5
        if storey.index == 0 and door is not None:
            head = door.head + 0.1
            leaf = front_door_leaf(shell)
            boxes += [_box(piece, low, head) for piece in (room.without(leaf) if leaf is not None else [room])]
            low = head
        boxes.append(_box(room, low, storey.top))
    # a surface lying where two storeys meet is on a side of both their boxes, so a thin box straddles the meeting
    for below, above in zip(shell.storeys, shell.storeys[1:]):
        shared = below.inner.clipped(above.inner)
        if shared is not None:
            boxes.append(_box(shared.grown(-0.005), above.base - 0.02, above.base + 0.02))
    return boxes


#: How far the rooms of a cross wing reach into the thickness of the main block's wall, so that the wall's outer face and the timbers on it are cut away.
INTO_WALL = 0.04


def wing_boxes(wing: Wing) -> list[Box]:
    """The boxes between the inner faces of the walls of a cross wing, in the main block's coordinates, storey by storey."""
    boxes: list[Box] = []
    shells = wing.shell.storeys
    for storey in shells:
        r = storey.inner
        room = wing.rect(storey.index, Rect(r.x0 + 0.005, r.z0 + 0.005, r.x1 - 0.005, r.z1 + INTO_WALL))
        boxes.append(_box(room, storey.base if storey.index else -0.5, storey.top))
    for below, above in zip(shells, shells[1:]):
        shared = below.inner.clipped(above.inner)
        if shared is not None:
            boxes.append(_box(wing.rect(above.index, shared.grown(-0.005)), above.base - 0.02, above.base + 0.02))
    return boxes


#: How far the clear opening of a doorway into a wing stands inside its timber lining, which is 0.07 m wide and 0.07 m deep at the head.
LINING = 0.072


def wing_doorways(shell: Shell) -> list[Box]:
    """The clear opening of the doorway into the wing on each storey of ``shell``, through the main block's front wall.

    Whatever of the exterior stands in it, such as the underside of a plaster panel at a jettied wall's head, is cut away.
    """
    boxes: list[Box] = []
    for storey in shell.storeys:
        for a in storey.on('F'):
            if a.kind == 'wing_door':
                boxes.append(((a.lo + LINING, storey.floor, storey.inner.z1 - 0.005),
                              (a.hi - LINING, storey.base + a.head - LINING, storey.front - INTO_WALL + 0.005)))
    return boxes


def _box(rect: Rect, low: float, high: float) -> Box:
    return (rect.x0, low, rect.z0), (rect.x1, high, rect.z1)


def carve(attributes: Mapping[str, np.ndarray], indices: np.ndarray, boxes: Sequence[Box]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The mesh of ``attributes`` (``POSITION`` among them) and triangle ``indices`` with what lies inside ``boxes`` cut away.

    A triangle crossing a side of a box is cut along it, every attribute interpolated; one lying on a side is kept.
    """
    names = ['POSITION', *(n for n in attributes if n != 'POSITION')]
    triangles = np.asarray(indices).reshape(-1, 3)
    corners = np.asarray(attributes['POSITION'])[triangles]
    low, high = corners.min(axis=1), corners.max(axis=1)
    touched = np.zeros(len(triangles), dtype=bool)
    for a, b in boxes:
        touched |= np.all((low < np.asarray(b) - ON) & (high > np.asarray(a) + ON), axis=1)
    if not touched.any():
        return dict(attributes), np.asarray(indices)
    columns = [np.asarray(attributes[n], dtype='f8').reshape(len(attributes[n]), -1) for n in names]
    vertices = np.concatenate(columns, axis=1)
    made: list[np.ndarray] = []
    fans: list[tuple[int, int, int]] = []
    count = len(vertices)
    for triangle in triangles[touched]:
        pieces = [vertices[triangle]]
        for box in boxes:
            pieces = [part for piece in pieces for part in _outside(piece, box)]
        for piece in pieces:
            made.append(piece)
            fans += [(count, count + k, count + k + 1) for k in range(1, len(piece) - 1)]
            count += len(piece)
    vertices = np.concatenate([vertices, *made]) if made else vertices
    faces = np.concatenate([triangles[~touched], np.asarray(fans, dtype=triangles.dtype).reshape(-1, 3)])
    used = np.unique(faces)
    renumber = np.zeros(len(vertices), dtype=np.int64)
    renumber[used] = np.arange(len(used))
    out: dict[str, np.ndarray] = {}
    at = 0
    for name, column in zip(names, columns):
        width = column.shape[1]
        source = np.asarray(attributes[name])
        out[name] = vertices[used, at:at + width].astype(source.dtype).reshape(len(used), *source.shape[1:])
        at += width
    return out, renumber[faces].astype(np.asarray(indices).dtype).reshape(-1)


def _outside(polygon: np.ndarray, box: Box) -> list[np.ndarray]:
    """The convex pieces of a convex polygon that are outside ``box``; the position is the first three columns."""
    pieces: list[np.ndarray] = []
    for axis in range(3):
        for bound, sign in ((box[0][axis], -1.0), (box[1][axis], 1.0)):
            beyond = sign * (polygon[:, axis] - bound)
            if np.all(beyond >= -ON):
                return [*pieces, polygon]
            if np.all(beyond <= ON):
                continue
            pieces.append(_clip(polygon, beyond))
            polygon = _clip(polygon, -beyond)
    return pieces


def _clip(polygon: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The part of a convex polygon where ``keep``, linear over it and given at its corners, is not negative."""
    out = []
    for i, point in enumerate(polygon):
        j = (i + 1) % len(polygon)
        if keep[i] >= 0:
            out.append(point)
        if (keep[i] > 0 > keep[j]) or (keep[i] < 0 < keep[j]):
            t = keep[i] / (keep[i] - keep[j])
            out.append(point + t * (polygon[j] - point))
    return np.array(out)
