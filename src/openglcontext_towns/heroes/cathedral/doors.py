"""Doors that open and shut, as pairs of nodes: ``<name>-closed`` and ``<name>-open``, one shown, driven by :class:`~openglcontext_towns.heroes.doorcontrol.DoorControl`.

A door is one or more leaves. Each leaf is a model hung at a hinge and turned about it, shut or open. The pair a building is written with shows
one state; the leaf that is shown collides and the hidden one does not, so the collision mesh the engine builds once from every node is the one
of the door's state when the file is written.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from OpenGLContext.loaders.gltf.writer import SceneNode

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.model import Model, placed

__all__ = ['Leaf', 'door_pair', 'NO_COLLISION']

#: The extras of a node a walker passes through.
NO_COLLISION = {'OGLC_collides': False}


@dataclass(frozen=True)
class Leaf:
    """One leaf of a door: its model, the hinge's position and the yaw (radians about +y) it has shut and open."""

    name: str
    model: Model
    hinge: tuple[float, float, float]
    shut: float
    opened: float
    #: How the application reads the leaf.
    extras: dict[str, object] | None = None
    #: The model the leaf is in the open pose, where it is not the shut one (a leaf with a door in it, carried round with that door shut).
    open_model: Model | None = None


def door_pair(base: str, leaves: Sequence[Leaf], cache: MaterialCache, *, opened: bool = False, coverage: Sequence[float] | None = None,
              open_children: Sequence[SceneNode] = (), closed_children: Sequence[SceneNode] = ()) -> tuple[SceneNode, SceneNode]:
    """The nodes ``<base>-closed`` and ``<base>-open``: every leaf in its shut pose in the first and its open pose in the second.

    ``opened`` says which is shown. ``open_children`` (zones that show the interior to a camera before the open door) go in the open node,
    ``closed_children`` in the shut one. The node of the state that is not shown has ``OGLC_collides: false`` on its leaves.
    """
    shut_nodes, open_nodes = [], []
    for leaf in leaves:
        mine = dict(leaf.extras or {})
        quiet = {**mine, **NO_COLLISION}
        shut_nodes.append(placed(leaf.model, cache, leaf.hinge, leaf.shut, name='%s-closed-%s' % (base, leaf.name), extras=quiet if opened else (mine or None), coverage=coverage))
        open_nodes.append(placed(leaf.open_model or leaf.model, cache, leaf.hinge, leaf.opened, name='%s-open-%s' % (base, leaf.name), extras=(mine or None) if opened else quiet, coverage=coverage))
    closed = SceneNode(name=base + '-closed', visible=not opened, children=[*shut_nodes, *closed_children])
    open_node = SceneNode(name=base + '-open', visible=opened, children=[*open_nodes, *open_children])
    return closed, open_node


def swing(degrees: float) -> float:
    """``degrees`` as the yaw of an open leaf."""
    return math.radians(degrees)
