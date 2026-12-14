"""The areas of the tavern's interior that are drawn from each place in it.

A :class:`Sight` is a region and the areas of :mod:`~openglcontext_towns.heroes.tavern.areas` that can be seen from somewhere in it.
The document has one ``OGLC_zone`` for each. For a camera inside several, the areas of all of them are drawn, and for a camera
inside none, no area is. The regions overlap where one place looks into another, so nothing appears or vanishes in view as a
camera walks from one to the next. A change to the walls, doors or windows may open a view that these lists do not have.

From the common room and the gallery, which are one open volume, the hall is drawn, with the stair in the wall, the annex's
shell and the hidden stair. Upstairs every room is drawn: the doors stand open round the chimney stack, and each room is in sight of the others.
The annex's corridor looks into the hall and into both private rooms. A private room looks no further than the passage through
the tower's wall, which is drawn with the annex, so the hall is not drawn from it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from OpenGLContext.loaders.gltf.writer import SceneNode, ZoneNode, zone_box

from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern import secret
from openglcontext_towns.heroes.tavern.annex import Annex
from openglcontext_towns.heroes.tavern.areas import SHELL_CUT, UPPER_ROOMS
from openglcontext_towns.heroes.tavern.plan import SHAFT_RADIUS, SecretRoute, TavernPlan

__all__ = ['Sight', 'indoor_sights', 'common_room', 'box', 'in_wall', 'doorstep_sights', 'postern_sight', 'sight_node',
           'HALL', 'UPSTAIRS', 'ANNEX']

#: The areas drawn from the common room and the gallery. The annex's shell shows through the passage, and a sliver of the hidden
#: stair past the end of the gallery; each is a few meshes.
HALL = ('hall', 'mural-stair', 'annex', 'secret')
#: The areas drawn from the floor above.
UPSTAIRS = (*UPPER_ROOMS, 'secret', 'mural-stair')
#: The annex's shell and both its private rooms, which look into each other through their hatches.
ANNEX = ('annex', 'annex-north', 'annex-south')

#: The priority of a sight's zone. Zones that show never disagree, so any value serves.
PRIORITY = 1


@dataclass(frozen=True)
class Sight:
    """A region, as a ``KHR_implicit_shapes`` shape placed in the building, and the areas drawn for a camera inside it."""

    name: str
    shows: tuple[str, ...]
    shape: dict
    translation: tuple[float, float, float]
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


def _yawed(angle: float) -> tuple[float, float, float, float]:
    return (0.0, math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0))


def box(name: str, shows: tuple[str, ...], x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> Sight:
    """A box square to the axes, given by its extent along each."""
    centre = ((x[0] + x[1]) / 2.0, (y[0] + y[1]) / 2.0, (z[0] + z[1]) / 2.0)
    return Sight(name, shows, zone_box((x[1] - x[0], y[1] - y[0], z[1] - z[0])), centre)


def in_wall(name: str, shows: tuple[str, ...], angle: float, radius: tuple[float, float], half_width: float, y: tuple[float, float]) -> Sight:
    """A box in the tower's wall at ``angle``: from one radius to another, ``half_width`` to each side, between two heights."""
    x, height, z = polar((radius[0] + radius[1]) / 2.0, angle, (y[0] + y[1]) / 2.0)
    return Sight(name, shows, zone_box((2.0 * half_width, y[1] - y[0], radius[1] - radius[0])), (float(x), float(height), float(z)), _yawed(angle))


def _drum(name: str, shows: tuple[str, ...], radius: float, y: tuple[float, float]) -> Sight:
    """A cylinder about the tower's axis between two heights."""
    shape = {'type': 'cylinder', 'cylinder': {'radiusTop': radius, 'radiusBottom': radius, 'height': y[1] - y[0]}}
    return Sight(name, shows, shape, (0.0, (y[0] + y[1]) / 2.0, 0.0))


def _indoors(plan: TavernPlan) -> float:
    """The radius that holds the recess of every doorway and window, to just behind the shut front door."""
    return plan.outer_radius(1.0) - 0.9


def indoor_sights(plan: TavernPlan) -> list[Sight]:
    """The regions inside the building: the tower's two floors, the openings in its wall, the stairs and the annex."""
    return [*common_room(plan, HALL, plan.r_in + 0.25, SHELL_CUT + 0.05), _drum('sight-upstairs', UPSTAIRS, _indoors(plan), (SHELL_CUT, 15.0)),
            *_wall_stair(plan), *_hidden_stair(plan), *_annex()]


def common_room(plan: TavernPlan, shows: tuple[str, ...], radius: float, top: float) -> list[Sight]:
    """The common room and gallery as a drum of ``radius`` up to ``top``, and a box for each recess in their wall that a camera can stand in."""
    out = [_drum('sight-hall', shows, radius, (-0.5, top))]
    for k, alcove in enumerate(plan.alcoves()):
        out.append(in_wall('sight-alcove-%d' % k, shows, alcove.angle, (plan.r_in - 0.1, plan.r_in + 1.8), alcove.width / 2.0 + 0.2, (-0.1, 2.9)))
    for k, window in enumerate(plan.windows()):
        out.append(in_wall('sight-window-%d' % k, shows, window.angle, (plan.r_in - 0.1, plan.r_in + 2.1), window.width / 2.0 + 0.2,
                           (plan.gallery - 0.3, window.head + 0.3)))
    for name, angle, width, height in (('sight-front-door', 0.0, plan.door_width, plan.door_height), ('sight-yard-door', plan.stable_door, 1.3, 2.25)):
        out.append(in_wall(name, shows, angle, (plan.r_in - 0.1, _indoors(plan)), width / 2.0 + 0.3, (-0.1, height + 0.3)))
    return out


def _wall_stair(plan: TavernPlan) -> list[Sight]:
    """The stair in the wall from the gallery to the floor above, in two parts: the staff's room shows from low on it, and every room from its head."""
    low, high = plan.mural_stair
    middle = low + (high - low) * 0.6
    out: list[Sight] = []
    for name, shows, a0, a1, heights in (('sight-wall-stair-foot', (*HALL, 'staff'), low - math.radians(5.0), middle, (plan.gallery - 0.1, 8.4)),
                                         ('sight-wall-stair-head', (*UPSTAIRS, 'hall'), middle, high + math.radians(5.0), (4.8, plan.upper_floor + 2.7))):
        radius = (plan.r_in - 0.15, plan.r_in + 1.75)
        out.append(in_wall(name, shows, (a0 + a1) / 2.0, radius, radius[1] * math.sin((a1 - a0) / 2.0) + 0.05, heights))
    return out


def _hidden_stair(plan: TavernPlan) -> list[Sight]:
    """The hidden stair's shaft, which looks up into the rooms it leads to, and the passage at its head."""
    out: list[Sight] = []
    for route in plan.secret_routes:
        out.append(in_wall('sight-hidden-stair-%s' % route.name, ('secret', 'family', 'staff', 'guest-front', 'guest-east'), route.shaft,
                           (plan.r_in + 0.15, plan.r_out + 0.05), SHAFT_RADIUS + 0.25, (-0.1, SHELL_CUT + 0.1)))
        centre, size = secret.zone_extent(route)
        out.append(box('sight-hidden-head-%s' % route.name, UPSTAIRS, (centre[0] - size[0] / 2.0, centre[0] + size[0] / 2.0),
                       (SHELL_CUT, centre[1] + size[1] / 2.0), (centre[2] - size[2] / 2.0, centre[2] + size[2] / 2.0)))
    return out


def _annex() -> list[Sight]:
    """The annex: its rooms; the passage and corridor, which look into the hall; and the store above, which does through the tower's window."""
    a = Annex
    x1, z = a.x1 - 0.35, a.z1 - 0.4
    return [box('sight-annex', ANNEX, (10.4, x1), (-0.1, a.top() + 0.3), (-z, z)),
            box('sight-corridor', ('hall', 'mural-stair', *ANNEX), (9.0, x1), (-0.1, a.lower), (-a.corridor - 0.1, a.corridor + 0.1)),
            box('sight-store', ('hall',), (10.4, x1), (a.lower, a.top() + 0.3), (-z, z))]


def doorstep_sights(plan: TavernPlan, door_z: float, reach: float) -> list[Sight]:
    """Outside the open front door, as far as ``reach`` metres from it: what shows through the doorway, and what through the windows from the forecourt.

    The doorway looks into the hall. From the forecourt the rooms at the front of the upper floor and the annex's north room
    also show, through their windows.
    """
    return [box('door-near', ('hall', 'mural-stair', 'annex'), (-4.5, 4.5), (0.0, 5.5), (door_z - 2.2, door_z + reach)),
            box('door-windows', ('family', 'guest-front', 'guest-east', 'annex-north'), (-4.5, 4.5), (0.0, 5.5), (door_z + 0.6, door_z + reach))]


def postern_sight(name: str, plan: TavernPlan, route: SecretRoute, reach: float, width: float) -> Sight:
    """In front of an open postern, a box ``width`` square centred half of ``reach`` metres out: the stair behind it and the rooms it climbs to."""
    x, _, z = (float(v) for v in polar(plan.r_out + reach / 2.0, route.postern, 0.0))
    return box(name, ('secret', 'family', 'staff'), (x - width / 2.0, x + width / 2.0), (0.0, 5.0), (z - width / 2.0, z + width / 2.0))


def sight_node(sight: Sight, areas: dict[str, SceneNode]) -> SceneNode:
    """The zone of ``sight``, which shows the nodes of ``areas`` it names."""
    zone = ZoneNode(sight.name, sight.shape, priority=PRIORITY, shows=tuple(areas[name] for name in sight.shows))
    return SceneNode(name=sight.name, translation=sight.translation, rotation=sight.rotation, zone=zone)
