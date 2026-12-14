"""What a camera inside the church leaves undrawn.

The church's windows are leaded glass that nothing is seen through, so a camera inside sees the world only through an open door. Everything outside
the walls belongs to one of three sectors:

- ``beyond`` - no doorway looks out on it; it is hidden from anywhere inside;
- ``west`` - what lies before the great doors, which they and the wicket in them look out on; it is hidden while both are shut;
- ``cloister`` - what the cloister door looks out on; it is hidden while that door is shut.

:func:`hide_from_inside` gathers each sector's nodes under ``sight-exterior-<sector>`` (the church's own walls) and ``sight-close-<sector>`` (the
nunnery and the close), which zones hide from a camera in any of the shapes of :func:`inside_shapes`. The shapes lie within the walls, so a camera
in a doorway draws everything. The zones of ``west`` and ``cloister`` are children of the shut door's node, so they are out of force while it is open.

A camera inside still needs two things of the hidden walls, and each sector's ``sight-within-<sector>`` node, shown by the same shapes, holds them:

- ``sight-windows-<sector>`` - the windows and doorways (linings, glass, mullions and thresholds), and whatever of a wall reaches through it into
  the church (:func:`reaching_in`), joined into one mesh for each material;
- ``sight-shadow-<sector>`` - the walls and roofs at their coarsest level (the buttresses at their middle one) and the windows as they are drawn,
  joined into one mesh that is drawn into the shadow maps only and keeps the sun out.

The plaza is in no sector and is always drawn.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode, ZoneNode, zone_box

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.heroes.cathedral.assembly import Shell, SitePart
from openglcontext_towns.heroes.cathedral.doors import NO_COLLISION
from openglcontext_towns.heroes.cathedral.inside_bay import roof_underside
from openglcontext_towns.heroes.cathedral.modelops import merged_model, selected_model
from openglcontext_towns.heroes.cathedral.nunnery_plan import NunneryPlan
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.site import Rect, SitePlan
from openglcontext_towns.heroes.model import Model, placed

__all__ = ['BEYOND', 'WEST', 'CLOISTER', 'SECTORS', 'sector_of', 'node_bounds', 'inside_shapes', 'reaching_in', 'hide_from_inside']

BEYOND, WEST, CLOISTER = 'beyond', 'west', 'cloister'
SECTORS = (BEYOND, WEST, CLOISTER)
#: The priority of the zones that hide the outside; no other zone names the nodes they name.
PRIORITY = 5
#: How far inside the ends of the nunnery range a line of sight must meet it for the range to count as in the way.
CORNER_MARGIN = 0.5
#: How far past the face of a wall, in metres, a part of it must reach to be seen from inside.
PROUD = 0.02
#: How far above the ceiling over a balcony a part of the outside is still taken to show beneath it.
UNDER_ROOF = 0.1
#: The points of a triangle, as weights of its corners, that are asked whether they are inside the church.
SAMPLES = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)], dtype='f8') / 4.0


def _matrix(node: SceneNode) -> np.ndarray:
    """The node's local transform as a 4 by 4 matrix for column vectors."""
    if node.matrix is not None:
        return np.asarray(node.matrix, dtype='f8').reshape(4, 4).T
    x, y, z, w = node.rotation if node.rotation is not None else (0.0, 0.0, 0.0, 1.0)
    turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    out = np.eye(4)
    out[:3, :3] = turn * np.asarray(node.scale if node.scale is not None else (1.0, 1.0, 1.0), dtype='f8')
    out[:3, 3] = node.translation if node.translation is not None else (0.0, 0.0, 0.0)
    return out


def node_bounds(node: SceneNode, parent: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """The lowest and highest corner of everything ``node`` and its children draw, or None for a node that draws nothing."""
    here = _matrix(node) if parent is None else parent @ _matrix(node)
    found: list[np.ndarray] = []
    if node.mesh is not None:
        meshes: Sequence[Any] = node.mesh if isinstance(node.mesh, (list, tuple)) else [node.mesh]
        for mesh in meshes:
            points = np.asarray(mesh.positions, dtype='f8') @ here[:3, :3].T + here[:3, 3]
            found += [points.min(axis=0), points.max(axis=0)]
    for child in node.children:
        bounds = node_bounds(child, here)
        if bounds is not None:
            found += bounds
    if not found:
        return None
    return np.min(found, axis=0), np.max(found, axis=0)


def _meets(rect: Rect, start: tuple[float, float], end: tuple[float, float]) -> bool:
    """Whether the line on the ground from ``start`` to ``end`` (each ``(x, z)``) passes through ``rect``, less :data:`CORNER_MARGIN` at its two ends."""
    enter, leave = 0.0, 1.0
    for axis, low, high in ((0, rect.x0, rect.x1), (1, rect.z1 + CORNER_MARGIN, rect.z0 - CORNER_MARGIN)):
        run = end[axis] - start[axis]
        if abs(run) < 1e-9:
            if not low <= start[axis] <= high:
                return False
            continue
        near, far = sorted(((low - start[axis]) / run, (high - start[axis]) / run))
        enter, leave = max(enter, near), min(leave, far)
    return enter <= leave


def sector_of(low: Sequence[float] | np.ndarray, high: Sequence[float] | np.ndarray, site: SitePlan, *, behind_range: bool = True) -> str:
    """The sector of a thing outside the church whose bounds are ``low`` to ``high``, in the site's frame.

    The cloister door sees a wedge as wide as a ray through its opening can slant, less what the nunnery range stands in front of. ``behind_range``
    false says the range is not in the way, for what is seen through its own windows.
    """
    plan = site.church
    if high[2] > plan.portal.leaf_z:
        return WEST
    door, door_z = plan.cloister_door(), plan.door_bay_z()
    depth = high[0] - plan.outer_x
    aside = max(low[2] - door_z, door_z - high[2], 0.0)
    if depth <= 0.0 or aside > door.width / 2.0 + door.width * depth / plan.wall:
        return BEYOND
    if behind_range and high[1] < NunneryPlan().plate:
        # every ray out of the door crosses its outer face between these two points, and the range is convex: a thing hidden from both is hidden from all
        eyes = ((plan.outer_x, door_z - door.width / 2.0), (plan.outer_x, door_z + door.width / 2.0))
        if all(_meets(site.range, eye, (x, z)) for eye in eyes for x in (low[0], high[0]) for z in (low[2], high[2])):
            return BEYOND
    return CLOISTER


def inside_shapes(plan: CathedralPlan) -> list[tuple[str, tuple[float, float, float], dict[str, Any]]]:
    """The shapes that together are the inside of the church, each as ``(label, centre, KHR_implicit_shapes shape)``: the nave up to the vault's
    springing, the nave with its aisles up to their eaves, and the apse. None reaches into the thickness of a wall.
    """
    west, floor = -plan.west_wall, -0.5

    def box(label: str, half: float, top: float, east: float) -> tuple[str, tuple[float, float, float], dict[str, Any]]:
        return (label, (0.0, (floor + top) / 2.0, (west + east) / 2.0), zone_box((2.0 * half, top - floor, west - east)))

    radius = plan.apse_radius - 0.1
    apse = {'type': 'cylinder', 'cylinder': {'height': plan.apse_drum - floor, 'radiusBottom': radius, 'radiusTop': radius}}
    return [box('nave', plan.nave_half, plan.vault_spring, plan.arcade_end), box('aisles', plan.aisle_x, plan.eaves, plan.aisle_end),
            ('apse', (plan.apse_centre[0], (floor + plan.apse_drum) / 2.0, plan.apse_centre[1]), apse)]


def _under_the_ceilings(points: np.ndarray, plan: CathedralPlan) -> np.ndarray:
    """Which of ``points`` are where the ceilings rise above :func:`inside_shapes`: over the balconies, under the slope of the roof, and up into the nave's vault."""
    x, y, z = np.abs(points[..., 0]), points[..., 1], points[..., 2]
    along = (z < -plan.west_wall - PROUD) & (z > plan.aisle_end + PROUD)
    low, high = roof_underside(plan)
    balcony = (x > plan.arcade_x) & (x < plan.aisle_x - PROUD) & (y < np.interp(x, (plan.arcade_x, plan.aisle_x), (high, low)) + UNDER_ROOF)
    arch = np.sqrt(np.clip(1.0 - (x / plan.nave_half) ** 2, 0.0, 1.0))
    vault = (x < plan.nave_half - PROUD) & (y < plan.vault_spring + (plan.crown - plan.vault_spring) * arch) & (z > plan.arcade_end)
    found: np.ndarray = along & (balcony | vault)
    return found


def _within(points: np.ndarray, plan: CathedralPlan) -> np.ndarray:
    """Which of ``points`` (``(..., 3)``) are inside the church: above the floor, and more than :data:`PROUD` within one of :func:`inside_shapes`
    or under a ceiling that rises above them.
    """
    found = _under_the_ceilings(points, plan)
    for _label, centre, shape in inside_shapes(plan):
        offset = np.abs(points - np.asarray(centre))
        if shape['type'] == 'box':
            found |= np.all(offset < np.asarray(shape['box']['size']) / 2.0 - PROUD, axis=-1)
        else:
            cylinder = shape['cylinder']
            found |= (np.hypot(offset[..., 0], offset[..., 2]) < cylinder['radiusBottom'] - PROUD) & (offset[..., 1] < cylinder['height'] / 2.0 - PROUD)
    return found & (points[..., 1] > PROUD)


def reaching_in(model: Model, position: Sequence[float], yaw: float, plan: CathedralPlan) -> Model:
    """The triangles of a wall placed at ``position`` turned ``yaw`` radians that reach into the church: a pier of the apse standing in the end of an
    aisle, a tower's corner shaft in the nave. The result is in the model's own frame.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    def inside(corners: np.ndarray) -> np.ndarray:
        placed_at = corners @ turn.T + np.asarray(position)
        found: np.ndarray = _within(np.einsum('kj,njd->nkd', SAMPLES, placed_at), plan).any(axis=1)
        return found

    return selected_model(model, inside, model.name + '-within')


def _stand_in(sector: str, shells: Sequence[Shell], plan: CathedralPlan, cache: MaterialCache) -> SceneNode:
    """The node ``sight-within-<sector>``: what the church sees of ``shells``, and the shadow they cast."""
    seen = [(s.openings, s.position, s.yaw) for s in shells if s.openings is not None]
    seen += [(reaching_in(s.model, s.position, s.yaw, plan), s.position, s.yaw) for s in shells]
    windows = merged_model('sight-windows-%s' % sector, seen)
    # each wall at the level it casts with, and the windows as they are drawn: a coarser reveal lets the sun onto the glass
    casting = [(Model(s.model.name, [s.model.levels[s.casts]]), s.position, s.yaw) for s in shells] + seen
    shadow = merged_model('sight-shadow-%s' % sector, casting, material=plan.look.wall)
    return SceneNode(name='sight-within-%s' % sector, children=[
        placed(windows, cache, (0.0, 0.0, 0.0), name=windows.name, extras={**NO_COLLISION, 'OGLC_castsShadow': False}),
        placed(shadow, cache, (0.0, 0.0, 0.0), name=shadow.name, extras={**NO_COLLISION, 'OGLC_shadowOnly': True})])


def _zones(sector: str, plan: CathedralPlan, hidden: Sequence[SceneNode], shown: SceneNode) -> list[SceneNode]:
    """For each shape of the inside, a zone that hides ``hidden`` and one that shows ``shown``."""
    out = []
    for label, centre, shape in inside_shapes(plan):
        hide, show = 'sight-%s-%s-hide' % (sector, label), 'sight-%s-%s-show' % (sector, label)
        out.append(SceneNode(name=hide, translation=centre, zone=ZoneNode(hide, shape, priority=PRIORITY, hides=tuple(hidden))))
        out.append(SceneNode(name=show, translation=centre, zone=ZoneNode(show, shape, priority=PRIORITY, shows=(shown,))))
    return out


def hide_from_inside(site: SitePlan, cache: MaterialCache, church: SitePart, nunnery: SitePart, yard: SitePart) -> list[SceneNode]:
    """The children of the site's root: the nodes of the three parts, with everything outside the church gathered by sector, and each sector's zones and stand-in.

    The church's ``church-exterior`` has its children gathered by sector in place, and the zones and stand-ins of the ``west`` and ``cloister``
    sectors are added to ``wicket-closed`` and ``cloister-door-closed``. The nunnery's floors stay where they are: its own zones show them, and
    never to a camera in the church.
    """
    plan = site.church
    exterior = church.named['church-exterior']
    walls: dict[str, list[SceneNode]] = {sector: [] for sector in SECTORS}
    sectors_of_shells: dict[str, list[Shell]] = {sector: [] for sector in SECTORS}
    for node in exterior.children:
        bounds = node_bounds(node)
        assert bounds is not None, node.name
        sector = sector_of(*bounds, site)
        walls[sector].append(node)
        sectors_of_shells[sector] += [shell for shell in church.shells if shell.node is node]

    floors = (nunnery.named['nunnery-ground'], nunnery.named['nunnery-upper'])
    close: dict[str, list[SceneNode]] = {sector: [] for sector in SECTORS}
    kept: list[SceneNode] = []
    for node in [*nunnery.nodes, *yard.nodes]:
        bounds = None if any(node is floor for floor in floors) else node_bounds(node)
        if bounds is None:
            kept.append(node)
            continue
        close[sector_of(*bounds, site, behind_range=node is not nunnery.named['nunnery-standin'])].append(node)

    wrappers = {sector: [SceneNode(name='sight-%s-%s' % (kind, sector), children=nodes[sector]) for kind, nodes in (('exterior', walls), ('close', close)) if nodes[sector]]
                for sector in SECTORS}
    exterior.children = [w for sector in SECTORS for w in wrappers[sector] if w.name == 'sight-exterior-%s' % sector]
    outdoors = [w for sector in SECTORS for w in wrappers[sector] if w.name == 'sight-close-%s' % sector]

    root = [*church.nodes, *kept, *outdoors]
    doors = {BEYOND: None, WEST: church.named['wicket-closed'], CLOISTER: church.named['cloister-door-closed']}
    for sector, door in doors.items():
        shown = _stand_in(sector, sectors_of_shells[sector], plan, cache)
        added = [shown, *_zones(sector, plan, wrappers[sector], shown)]
        if door is None:
            root += added
        else:
            door.children = [*door.children, *added]
    return root
