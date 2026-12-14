"""What a camera indoors is drawn of the outdoors.

Three places indoors look out through one opening: the common room and gallery through the front door, the annex's north room
through its windows, and the foot of the hidden stair through the family's postern. A camera in one of them is drawn only what
lies where its opening looks, and nothing out of doors while a door that is its only opening is shut. Everywhere else indoors
looks out several ways, and there, as out of doors, everything is drawn. :func:`seen_through` is the rule for what lies where
an opening looks. A change to the walls, doors or windows may open a view that these places do not have.

The document's nodes:

- ``outdoors-...`` - the things out of doors, in groups named for the openings they can be seen through, ``outdoors-door``,
  ``outdoors-door-north`` and the rest, with ``outdoors-unseen`` for what shows through none;
- ``outlook-linings`` - the parts of the tower and annex that face indoors: the panes and splays of the windows and slits, the
  passages through the wall and the annex's doors and casements. The common room and the hidden stair are drawn these in place
  of ``exterior``;
- ``outlook-porch`` - the porch and the wall about it, which the common room sees through the open door;
- ``outlook-shell-shadow`` and ``outlook-shadow-<place>`` - the shadows of what is hidden, each one mesh drawn into the shadow
  maps only: the rest of the building at its finest level, and the things out of doors at their coarsest. Under a door's closed
  node, ``outlook-shadow-<place>-shut`` has the shadows of what the open door shows.

Each place has ``OGLC_zone``\\ s round it named ``outlook-...-hide`` and ``-show``, and, for a place whose opening is a door,
``-shut`` under the door's closed node.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from opengl_extrusions import Mesh
from OpenGLContext.loaders.gltf.writer import SceneNode, ZoneNode
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.meshsplit import selected
from openglcontext_towns.heroes.model import Model, placed
from openglcontext_towns.heroes.tavern import tower
from openglcontext_towns.heroes.tavern.annex import Annex
from openglcontext_towns.heroes.tavern.plan import SHAFT_RADIUS, SecretRoute, TavernPlan
from openglcontext_towns.heroes.tavern.sight import Sight, box, common_room, in_wall

__all__ = ['DOOR', 'NORTH', 'postern', 'Place', 'places', 'seen_through', 'Outlook', 'outlook_nodes']

#: The openings that look out of doors, besides each hidden route's postern (:func:`postern`).
DOOR = 'door'
NORTH = 'north'

#: How far to each side of the porch's opening the view through the front door is taken to reach, and how much it widens for each metre further out.
DOOR_MARGIN = 0.1
DOOR_SPREAD = 1.2
#: A triangle of the building faces indoors where any of it is this far inside the outer face.
SKIN = 0.12
#: The priority of an outlook zone. The zones naming one node all hide it or all show it, so any value serves.
PRIORITY = 1
#: The material the shadow meshes wear. It is never drawn.
SHADOW_MATERIAL = 'stone_warm'
#: Points spread over a triangle, as weights of its corners.
_SAMPLES = np.array([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (1.0 / 3.0,) * 3])
_NO_COLLISION = {'OGLC_collides': False}

#: A mesh in the building's frame, as its positions and the indices of its triangles.
Soup = tuple[np.ndarray, np.ndarray]


def postern(route: SecretRoute) -> str:
    """The name of the opening that is ``route``'s postern."""
    return 'postern-' + route.name


def seen_through(low: Sequence[float], high: Sequence[float], plan: TavernPlan) -> frozenset[str]:
    """The openings through which a thing that fills the box from ``low`` to ``high`` may be seen.

    The front door looks forward between the porch's piers, and wider the further out. The north room looks past the annex's
    north face and past its east end. A postern looks at everything on its own side of the tower.
    """
    out: set[str] = set()
    mouth = plan.outer_radius(2.0) + tower.PORCH_REACH
    aside = max(low[0], -high[0], 0.0)
    if high[2] > plan.front_door_z and aside <= tower.PORCH_CLEAR + DOOR_MARGIN + DOOR_SPREAD * max(high[2] - mouth, 0.0):
        out.add(DOOR)
    if high[2] > Annex.z1 or high[0] > Annex.x1:
        out.add(NORTH)
    for route in plan.secret_routes:
        ahead = (math.sin(route.postern), math.cos(route.postern))
        if max(ahead[0] * x + ahead[1] * z for x in (low[0], high[0]) for z in (low[2], high[2])) > plan.r_out - 0.5:
            out.add(postern(route))
    return frozenset(out)


@dataclass(frozen=True)
class Place:
    """Somewhere indoors that looks out through one opening.

    ``regions`` are the boxes and drums a camera is in there. With ``whole_shell`` the building's outside is drawn from it;
    without, only the parts that face indoors.
    """

    name: str
    opening: str
    regions: tuple[Sight, ...]
    whole_shell: bool = False


def places(plan: TavernPlan) -> list[Place]:
    """The places indoors that look out through one opening."""
    x0, x1, z0, z1 = Annex.rooms()[0]
    north_room = box('north-room', (), (x0, x1), (-0.1, Annex.lower - 0.15), (z0, z1))
    # the drum stops at the face of the wall, short of the passage to the annex
    out = [Place('hall', DOOR, tuple(common_room(plan, (), plan.r_in, plan.ceiling))),
           Place('north-room', NORTH, (north_room,), whole_shell=True)]
    for route in plan.secret_routes:
        stair = in_wall('stair-' + route.name, (), route.shaft, (plan.r_in + 0.15, plan.r_out - 0.3), SHAFT_RADIUS + 0.25, (-0.1, 4.5))
        out.append(Place('stair-' + route.name, postern(route), (stair,)))
    return out


def _faces_indoors(corners: np.ndarray, plan: TavernPlan) -> np.ndarray:
    """Which of the building's triangles, given as ``(n, 3, 3)`` corners, reach inside its tower or its annex."""
    points = np.einsum('kj,njc->nkc', _SAMPLES, corners)
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    face = plan.r_out - plan.batter * np.clip(y, 0.0, plan.stone_top)
    in_tower = (np.hypot(x, z) < face - SKIN) & (y < plan.upper_floor)
    in_annex = (x > Annex.x0) & (x < Annex.x1 - 0.08) & (np.abs(z) < Annex.z1 - 0.08) & (y < Annex.lower - 0.05)
    inside = in_tower | in_annex
    for route in plan.secret_routes:
        # the postern's passage up to the face, and the lintel on the face, whose underside is seen from in it
        out_by, aside = x * math.sin(route.postern) + z * math.cos(route.postern), x * math.cos(route.postern) - z * math.sin(route.postern)
        inside |= (np.abs(aside) < route.postern_width) & (out_by > plan.r_in) & (out_by < plan.r_out + 0.15) & (y < route.postern_height + 0.3)
    return (inside & (y > -0.5)).any(axis=1)


def _in_porch(corners: np.ndarray, plan: TavernPlan) -> np.ndarray:
    """Which of the building's triangles are of the porch or the wall about it, in front of the front door."""
    x, y, z = corners[..., 0], corners[..., 1], corners[..., 2]
    return ((z > plan.front_door_z + 0.1) & (np.abs(x) < 3.2) & (y < 6.0)).all(axis=1) & ~_faces_indoors(corners, plan)


def _local(node: SceneNode) -> np.ndarray:
    """The matrix that places ``node`` in its parent."""
    out = np.eye(4)
    if node.rotation is not None:
        x, y, z, w = node.rotation
        out[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                       [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                       [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    if node.scale is not None:
        out[:3, :3] *= np.asarray(node.scale, dtype='f8')
    if node.translation is not None:
        out[:3, 3] = node.translation
    return out


def _meshes(node: SceneNode, parent: np.ndarray, *, coarse: bool, casting: bool = False) -> Iterator[Soup]:
    """The meshes of ``node`` and everything under it, where they stand; with ``coarse`` each at its coarsest level.

    With ``casting``, only those that cast a shadow. A node under ``node`` that starts hidden is left out.
    """
    placement = parent @ _local(node)
    drawn = node.lod[-1] if coarse and node.lod else node
    if drawn.mesh is not None and not (casting and (node.extras or {}).get('OGLC_castsShadow') is False):
        for mesh in drawn.mesh if isinstance(drawn.mesh, (list, tuple)) else (drawn.mesh,):
            assert isinstance(mesh, PBRMesh)
            positions = np.asarray(mesh.positions, dtype='f8') @ placement[:3, :3].T + placement[:3, 3]
            yield positions, np.asarray(mesh.indices, dtype='u4').reshape(-1, 3)
    for child in node.children:
        if child.visible:
            yield from _meshes(child, placement, coarse=coarse, casting=casting)


def _soups(mesh: Mesh) -> list[Soup]:
    """The primitives of ``mesh``, each as its positions and triangles."""
    return [(np.asarray(p.positions), np.asarray(p.triangles, dtype='u4')) for p in mesh.primitives]


def _caster(name: str, cache: MaterialCache, parts: Sequence[Soup]) -> SceneNode:
    """A node that holds ``parts`` as one mesh, drawn into the shadow maps and nowhere else."""
    offsets = np.cumsum([0] + [len(positions) for positions, _ in parts[:-1]])
    positions = np.concatenate([p for p, _ in parts]).astype('f4')
    indices = np.concatenate([triangles + np.uint32(offset) for (_, triangles), offset in zip(parts, offsets, strict=True)])
    mesh = PBRMesh(positions=positions, indices=indices.reshape(-1), appearance=cache.appearance(SHADOW_MATERIAL))
    return SceneNode(mesh=[mesh], name=name, extras={**_NO_COLLISION, 'OGLC_shadowOnly': True})


def _zone(name: str, region: Sight, *, hides: Sequence[SceneNode] = (), shows: Sequence[SceneNode] = ()) -> SceneNode:
    zone = ZoneNode(name, region.shape, priority=PRIORITY, hides=tuple(hides), shows=tuple(shows))
    return SceneNode(name=name, translation=region.translation, rotation=region.rotation, zone=zone)


@dataclass
class Outlook:
    """The nodes to add to the document's root, and the models of the stand-ins by name."""

    nodes: list[SceneNode]
    models: dict[str, Model]


def outlook_nodes(cache: MaterialCache, plan: TavernPlan, *, shell: SceneNode, shell_model: Model, outdoors: Sequence[SceneNode],
                  doors: Mapping[str, tuple[SceneNode, SceneNode]]) -> Outlook:
    """Group the ``outdoors`` nodes by the openings they show through, and make the stand-ins and zones.

    ``shell`` is the node of the building's outside and ``shell_model`` its model, of which the stand-ins are parts. ``doors``
    has, for each opening that is a door, its closed node and its open node; what only matters while the door is open or shut
    is added to their children.
    """
    groups: dict[frozenset[str], list[SceneNode]] = {}
    cast: dict[frozenset[str], list[Soup]] = {}
    for node in outdoors:
        soups = list(_meshes(node, np.eye(4), coarse=False))
        points = np.concatenate([positions for positions, _ in soups])
        low, high = points.min(axis=0), points.max(axis=0)
        key = seen_through(low.tolist(), high.tolist(), plan)
        groups.setdefault(key, []).append(node)
        if node.visible:
            cast.setdefault(key, []).extend(_meshes(node, np.eye(4), coarse=True, casting=True))
    wrappers = {key: SceneNode(name='-'.join(['outdoors', *sorted(key)]) if key else 'outdoors-unseen', children=groups[key])
                for key in sorted(groups, key=sorted)}

    finest = shell_model.levels[0]
    linings = Model('outlook-linings', [selected(finest, lambda c: _faces_indoors(c, plan))])
    porch = Model('outlook-porch', [selected(finest, lambda c: _in_porch(c, plan))])
    rest = selected(finest, lambda c: ~(_faces_indoors(c, plan) | _in_porch(c, plan)))
    linings_node = placed(linings, cache, (0.0, 0.0, 0.0), name=linings.name, extras=_NO_COLLISION)
    porch_node = placed(porch, cache, (0.0, 0.0, 0.0), name=porch.name, extras=_NO_COLLISION)
    shell_shadow = _caster('outlook-shell-shadow', cache, _soups(rest))
    doors[DOOR][1].children = [*doors[DOOR][1].children, porch_node]

    nodes: list[SceneNode] = [*wrappers.values(), linings_node, shell_shadow]
    for place in places(plan):
        hidden = [wrapper for key, wrapper in wrappers.items() if place.opening not in key]
        in_view = [wrapper for key, wrapper in wrappers.items() if place.opening in key]
        shows: list[SceneNode] = []
        if not place.whole_shell:
            shows += [linings_node, shell_shadow]
            hidden.append(shell)
        if place.opening == DOOR:
            shows.append(porch_node)
        door = doors.get(place.opening)
        casters = [soup for key, soups in cast.items() if place.opening not in key for soup in soups]
        if casters:
            shadow = _caster('outlook-shadow-' + place.name, cache, casters)
            shows.append(shadow)
            nodes.append(shadow)
        # a shut door hides what its opening looks at too, and its shadow goes under the closed node
        behind = [soup for key, soups in cast.items() if place.opening in key for soup in soups]
        if place.opening == DOOR:
            behind += _soups(porch.levels[0])
        if door is not None and behind:
            shadow = _caster('outlook-shadow-%s-shut' % place.name, cache, behind)
            shows.append(shadow)
            door[0].children = [*door[0].children, shadow]
        for region in place.regions:
            name = 'outlook-' + region.name.removeprefix('sight-')
            nodes.append(_zone(name + '-hide', region, hides=hidden))
            if shows:
                nodes.append(_zone(name + '-show', region, shows=shows))
            if door is not None:
                door[0].children = [*door[0].children, _zone(name + '-shut', region, hides=in_view)]
    return Outlook(nodes, {linings.name: linings, porch.name: porch})
