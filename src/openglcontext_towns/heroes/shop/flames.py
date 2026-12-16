"""The flames of the shop's fires: three plumes over the logs and a few sparks (:mod:`~openglcontext_towns.heroes.flames`)."""
from __future__ import annotations

from OpenGLContext.loaders.gltf.writer import SceneNode

from openglcontext_towns.heroes.flames import FLAME, SPARKS, flame_sheet
from openglcontext_towns.heroes.model import quaternion_y

__all__ = ['FLAMES', 'flame_sheet', 'fire_effects']

#: Where each plume stands in the fire's own frame (across the hearth, up, out), and how big it is.
FLAMES = (((-0.19, 0.23, 0.08), 0.9), ((0.01, 0.27, -0.01), 1.15), ((0.19, 0.22, 0.09), 0.85))


def _scaled(hook: dict[str, object], size: float, seed: int) -> dict[str, object]:
    return {**hook, 'scale': size, 'seed': seed}


def fire_effects(name: str, position: tuple[float, float, float], yaw: float) -> SceneNode:
    """The node ``<name>-flames`` that stands the flames and sparks over a fire placed at ``position`` turned ``yaw``."""
    emitters = [SceneNode(name='%s-flame-%d' % (name, k), translation=at, hook=_scaled({**FLAME, 'texture': flame_sheet()}, size, 11 + k))
                for k, (at, size) in enumerate(FLAMES)]
    emitters.append(SceneNode(name='%s-sparks' % name, translation=(0.0, 0.26, 0.0), hook=_scaled(SPARKS, 1.0, 29)))
    return SceneNode(name='%s-flames' % name, translation=position, rotation=quaternion_y(yaw), children=emitters, extras={'OGLC_collides': False})
