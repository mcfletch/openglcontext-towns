"""The shop's motion made into nodes and one glTF animation: the pivots of the hanging pieces, and a channel for every move of the plan.

:func:`hang` puts each hanging piece under a pivot node at its hanging point; :func:`animation` turns a :class:`~openglcontext_towns.heroes.shop.motion.MotionPlan`
into an :class:`~OpenGLContext.loaders.gltf.animationwriter.Animation` over the nodes of a built shop. One animation holds every channel, since the
viewer plays one at a time and its clock is shared.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from OpenGLContext.loaders.gltf.animationwriter import (
    Animation,
    AnimationChannel,
    bob,
    flicker,
    pulse,
    scroll,
    spin,
    swing,
)
from OpenGLContext.loaders.gltf.writer import SceneNode

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.shop.motion import DURATION, Hang, MotionPlan, Move, pivot_name

__all__ = ['hang', 'animation', 'named_nodes']

#: A material's emissive colour is 0 to 1 in glTF; a pulse moves it down from its colour rather than up past it.
MATERIAL_PROPERTY = {'emissive': 'emissiveFactor'}


def named_nodes(root: SceneNode) -> dict[str, SceneNode]:
    """Every node under ``root`` by its name (the last of two alike); the coarser levels of a node are not among them."""

    def walk(node: SceneNode) -> Iterator[SceneNode]:
        yield node
        for child in node.children:
            yield from walk(child)

    return {node.name: node for node in walk(root) if node.name}


def hang(root: SceneNode, hangs: tuple[Hang, ...]) -> list[SceneNode]:
    """Put each hanging node under a pivot node placed ``top`` above its origin; the pivot takes the node's place, the node hangs from it.

    Returns the pivots, in the order of ``hangs``. A node that is not under ``root`` raises ``KeyError``.
    """
    wanted = {h.node: h for h in hangs}
    pivots: dict[str, SceneNode] = {}

    def visit(parent: SceneNode) -> None:
        children = []
        for child in parent.children:
            if child.name in wanted:
                top = wanted[child.name].top
                at = np.asarray(child.translation if child.translation is not None else (0.0, 0.0, 0.0), dtype='f8')
                pivot = SceneNode(name=pivot_name(child.name), translation=tuple(float(v) for v in at + (0.0, top, 0.0)), children=[child])
                child.translation = (0.0, -top, 0.0)
                pivots[child.name] = pivot
                children.append(pivot)
            else:
                visit(child)
                children.append(child)
        parent.children = children

    visit(root)
    missing = [name for name in wanted if name not in pivots]
    if missing:
        raise KeyError('no node to hang: %s' % ', '.join(missing))
    return [pivots[h.node] for h in hangs]


def _channels(move: Move, nodes: dict[str, SceneNode], cache: MaterialCache) -> list[AnimationChannel]:
    """The channels of ``move``: one for a node, one for each material the shop draws with the named one."""
    kind, duration = move.kind, DURATION
    if move.target.startswith('material:'):
        name, _, texture = move.target[len('material:'):].partition('/')
        found: list[AnimationChannel] = []
        for appearance in cache.appearances_like(name):
            material = appearance.material
            if kind == 'scroll':
                found.append(scroll(material, texture, move.velocity, duration))
                continue
            colour = tuple(min(float(c), 1.0) for c in material.emissiveColor)
            found.append(pulse(material, MATERIAL_PROPERTY[move.channel], tuple(c / (1.0 + move.amount) for c in colour), move.amount, move.period, phase=move.phase, duration=duration))
        return found
    return [_channel(move, nodes[move.target])]


def _channel(move: Move, node: SceneNode) -> AnimationChannel:
    kind, duration = move.kind, DURATION
    if kind == 'swing':
        return swing(node, move.axis, move.amount, move.period, phase=move.phase, duration=duration)
    if kind == 'spin':
        return spin(node, move.axis, move.period, phase=move.phase, duration=duration)
    if kind == 'bob':
        return bob(node, move.axis, move.amount, move.period, phase=move.phase, duration=duration)
    if kind == 'flicker':
        base: object = (1.0, 1.0, 1.0) if move.channel == 'scale' else node.light.intensity  # type: ignore[union-attr] # a light's move names a node that carries one
        return flicker(node, move.channel, base, move.amount, move.seed, duration, rate=move.rate)
    if kind == 'pulse':
        return pulse(node, move.channel, node.light.intensity, move.amount, move.period, phase=move.phase, duration=duration)  # type: ignore[union-attr]
    raise ValueError('a move of kind %r' % kind)


def animation(plan: MotionPlan, root: SceneNode, cache: MaterialCache, name: str = 'life') -> Animation:
    """One looping animation holding a channel for each move of ``plan``, over the nodes under ``root`` and the materials of ``cache``.

    A move that names a node the shop has not got raises ``KeyError`` naming it.
    """
    nodes = named_nodes(root)
    absent = sorted({m.target for m in plan.moves if not m.target.startswith('material:') and m.target not in nodes})
    if absent:
        raise KeyError('the plan moves nodes the shop does not have: %s' % ', '.join(absent[:8]))
    return Animation(name, [channel for move in plan.moves for channel in _channels(move, nodes, cache)])
