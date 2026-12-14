"""What each part of the site hands to the document: its nodes, the models it built and the pieces it placed."""
from __future__ import annotations

from dataclasses import dataclass, field

from OpenGLContext.loaders.gltf.writer import SceneNode

from openglcontext_towns.heroes.model import Model

__all__ = ['Placement', 'Shell', 'SitePart']


@dataclass(frozen=True)
class Placement:
    """One piece: the model's name, where its origin stands, the turn about +y, the room, the node's name and what a game reads of it.

    ``extras`` is written to the node as given (a ``prop`` name, ``seat`` and ``reserved`` for a seat, and so on). A piece with ``solid`` false is
    passed through by a walker.
    """

    name: str
    x: float
    y: float
    z: float
    yaw: float = 0.0
    room: str = ''
    node: str = ''
    solid: bool = True
    extras: tuple[tuple[str, object], ...] = ()
    scale: float = 1.0

    def node_extras(self) -> dict[str, object] | None:
        """The ``extras`` of the piece's node."""
        out: dict[str, object] = dict(self.extras)
        if not self.solid:
            out['OGLC_collides'] = False
        return out or None


@dataclass(frozen=True)
class Shell:
    """A wall or roof of a building, with what the inside of the building needs of it (:mod:`openglcontext_towns.heroes.cathedral.sight`).

    ``node`` draws it outdoors, placing ``model`` at ``position`` turned ``yaw`` radians about +y. ``openings`` is the model of its windows and
    doorways as they are seen from inside, placed the same way, or None where it has none. ``casts`` is the level of detail of ``model`` that
    casts its shadow while the camera is inside.
    """

    node: SceneNode
    model: Model
    position: tuple[float, float, float]
    yaw: float
    openings: Model | None = None
    casts: int = -1


@dataclass
class SitePart:
    """The result of assembling one part of the site (the church, the nunnery, the yard).

    ``nodes`` are the children to add to the document's root, in order. ``named`` holds the nodes a test or an application looks for by name
    (the door pairs, the interior groups). ``models`` holds every model built, by name, ``placements`` every piece placed and ``missing`` the names
    of pieces the layout asked for that no model exists for. ``shells`` are the walls and roofs of the part's building.
    """

    nodes: list[SceneNode]
    named: dict[str, SceneNode] = field(default_factory=dict)
    models: dict[str, Model] = field(default_factory=dict)
    placements: list[Placement] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    shells: list[Shell] = field(default_factory=list)
