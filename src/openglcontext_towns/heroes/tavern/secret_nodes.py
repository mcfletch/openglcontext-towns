"""The document's nodes for the hidden ways out: each door and each postern is a pair of nodes, one shut and one open, and the tower's stair has its own zones.

For a route named ``family`` the nodes are ``secret-family-door-closed`` and ``secret-family-door-open``, and
``secret-family-postern-closed`` and ``secret-family-postern-open``; the stable's loft has ``secret-dormitory-door-...`` (its trapdoor)
and ``secret-dormitory-postern-...`` (its rear door). An application shows one of a pair and hides the other (see
:class:`~openglcontext_towns.heroes.doorcontrol.DoorControl`). Under each open tower postern a zone shows the stair and the rooms it climbs to
to a camera in front of it, so the dark stair is seen through the opening. A zone round the stair, corridor and doorway gives a camera
in the wall the light of indoors; :mod:`~openglcontext_towns.heroes.tavern.sight` has the areas drawn from there.
The engine builds its collision mesh once from every node, so the leaf that is hidden when the file is written does not collide.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import partial

from OpenGLContext.loaders.gltf.writer import SceneNode, ZoneNode, zone_box

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes import stable_loft
from openglcontext_towns.heroes.model import Model, build_model, placed
from openglcontext_towns.heroes.stable import LOFT
from openglcontext_towns.heroes.tavern import secret
from openglcontext_towns.heroes.tavern.plan import SecretRoute, TavernPlan
from openglcontext_towns.heroes.tavern.secret import LeafPose
from openglcontext_towns.heroes.tavern.sight import postern_sight, sight_node
from openglcontext_towns.materials import MaterialLibrary

__all__ = ['SecretNodes', 'secret_nodes', 'door_names', 'turn']

#: How far in front of an open postern, and how wide, a camera is shown the interior.
POSTERN_REACH = 6.0
POSTERN_WIDTH = 7.0


def door_names(route: SecretRoute) -> dict[str, str]:
    """The base names of ``route``'s two doors as ``{'door': ..., 'postern': ...}``; the nodes add ``-closed`` and ``-open``."""
    return {which: 'secret-%s-%s' % (route.name, which) for which in ('door', 'postern')}


@dataclass
class SecretNodes:
    """The nodes to add to the document: those of the tower, those of the hidden ways that are out of doors (the stable's), and the models built for them by name."""

    nodes: list[SceneNode]
    outdoors: list[SceneNode]
    models: dict[str, Model]


@dataclass(frozen=True)
class _Door:
    """One leaf of the hidden ways: the base name of its pair of nodes, the builder of its model, where it stands, and the route it belongs to (a tower route or None for the stable's)."""

    base: str
    builder: Callable[[Frame], None]
    pose: LeafPose
    route: SecretRoute | None
    postern: bool


def _doors(plan: TavernPlan, stable_at: tuple[float, float]) -> list[_Door]:
    """Every door of every hidden way: the tower's two for each route, and the stable's trapdoor and rear door."""
    out: list[_Door] = []
    for route in plan.secret_routes:
        names = door_names(route)
        out.append(_Door(names['door'], secret.build_bookcase_leaf, secret.leaf_pose(plan, route, 'door'), route, False))
        out.append(_Door(names['postern'], partial(secret.build_postern_leaf, plinth=True), secret.leaf_pose(plan, route, 'postern'), route, True))
    out.append(_Door('secret-dormitory-door', stable_loft.build_trapdoor_leaf, stable_loft.loft_pose('door', stable_at, LOFT), None, False))
    out.append(_Door('secret-dormitory-postern', partial(secret.build_postern_leaf, size=stable_loft.REAR_LEAF), stable_loft.loft_pose('postern', stable_at, LOFT), None, True))
    return out


def turn(yaw: float, pitch: float = 0.0) -> tuple[float, float, float, float]:
    """The xyzw quaternion for a turn of ``pitch`` radians about +x followed by ``yaw`` about +y."""
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return (cy * sp, sy * cp, -sy * sp, cy * cp)


def secret_nodes(library: MaterialLibrary, cache: MaterialCache, plan: TavernPlan, *, areas: dict[str, SceneNode], hidden: tuple[SceneNode, ...],
                 environment: float, open_doors: Collection[str] = (), stable_at: tuple[float, float] = stable_loft.STABLE_AT) -> SecretNodes:
    """Every leaf, pair of nodes and zone of the hidden ways; ``open_doors`` names the doors that start open, as ``'family-door'`` or ``'dormitory-postern'``.

    ``areas`` holds the interior's nodes by area, for the zone before an open postern to show; ``hidden`` the stand-ins hidden
    from a camera in the wall, ``environment`` the share of the sky's light that reaches the stair, and ``stable_at`` where the
    stable stands.
    """
    no_collision = {'OGLC_collides': False}
    nodes: list[SceneNode] = []
    outdoors: list[SceneNode] = []
    models: dict[str, Model] = {}
    for door in _doors(plan, stable_at):
        base, pose = door.base, door.pose
        models[base] = build_model(library, base, door.builder, levels=(0, 1))
        opened = base.removeprefix('secret-') in open_doors
        shut = placed(models[base], cache, pose.position, pose.shut, name=base + '-closed-leaf', extras=no_collision if opened else None)
        swung = placed(models[base], cache, pose.position, pose.open, name=base + '-open-leaf', extras=None if opened else no_collision)
        if pose.open_pitch:
            swung.rotation = turn(pose.open, pose.open_pitch)
        children = [swung]
        if door.postern and door.route is not None:
            sight = postern_sight(base + '-near', plan, door.route, POSTERN_REACH, POSTERN_WIDTH)
            children.append(sight_node(sight, areas))
        pair = [SceneNode(name=base + '-closed', visible=not opened, children=[shut]), SceneNode(name=base + '-open', visible=opened, children=children)]
        (nodes if door.route is not None else outdoors).extend(pair)
    for route in plan.secret_routes:
        nodes += _stair_zones(route, hidden, environment)
    return SecretNodes(nodes, outdoors, models)


def _stair_zones(route: SecretRoute, hidden: tuple[SceneNode, ...], environment: float) -> list[SceneNode]:
    """The zones round a route's shaft, corridor and doorway: a camera in the wall has indoor light, and the stand-ins are hidden from it."""
    centre, size = secret.zone_extent(route)
    name = 'secret-%s-view' % route.name
    light = SceneNode(name=name, translation=centre, zone=ZoneNode(name, zone_box(size), priority=5, blend=0.2, environment={'intensity': environment}))
    hide = SceneNode(name=name + '-hide', translation=centre, zone=ZoneNode(name + '-hide', zone_box(size), priority=5, hides=hidden))
    return [light, hide]
