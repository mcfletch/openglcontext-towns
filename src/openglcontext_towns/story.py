"""The edit log of a town: how a story changes the environment it is told in.

A :class:`TownState` is a plan and an ordered log of :class:`Edit` records. Applying an edit returns a new state; the same log applied to
the same plan gives the same plan, so a saved game is a plan file and a log. Each edit also says which part of the world it changes
(:meth:`TownState.touched`, :meth:`TownState.cells`), so that a viewer builds again only the tiles that part overlaps. The edits are the
ones a plan already holds, as an LLM harness can name them: place, remove and rename a feature, set the world's settings, add a zone and
repaint a building. A bad edit raises :class:`EditError` with a message that says what to change. :func:`find_buildings` and
:func:`describe_building` answer what a story needs to know about the town.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from openglcontext_towns.plan import Feature, TownPlan, World, Zone
from openglcontext_towns.town import Town

if TYPE_CHECKING:
    from openglcontext_towns.streaming import TownTiles

__all__ = ['building_locator', 'tell', 'Edit', 'EditError', 'TownState', 'EDITS', 'find_buildings', 'describe_building', 'find_path', 'tool_definitions', 'call_tool']

Bounds = tuple[float, float, float, float]


class EditError(ValueError):
    """An edit that cannot be applied, said so that the caller can change it."""


@dataclass(frozen=True)
class Edit:
    """One change: its ``kind`` (a key of :data:`EDITS`), the ``target`` it changes (a feature, a zone or a building id) and its ``params``."""

    kind: str
    target: str
    params: dict[str, Any]


def _feature(plan: TownPlan, target: str) -> Feature:
    found = plan.feature(target)
    if found is None:
        raise EditError('no feature %r in the plan; the features are %s' % (target, ', '.join(f.id for f in plan.features) or 'none'))
    return found


def _place(plan: TownPlan, edit: Edit) -> TownPlan:
    for needed in ('kind', 'position'):
        if needed not in edit.params:
            raise EditError("placing %r needs a %r (and may give 'size', 'angle', 'name' and 'asset')" % (edit.target, needed))
    p = edit.params
    feature = Feature(edit.target, str(p['kind']), (float(p['position'][0]), float(p['position'][1])),
                      (float(p['size'][0]), float(p['size'][1])) if 'size' in p else (24.0, 24.0), float(p.get('angle', 0.0)),
                      str(p.get('name', '')), p.get('asset'))
    return (plan.without(edit.target) if plan.feature(edit.target) else plan).with_feature(feature)


def _remove(plan: TownPlan, edit: Edit) -> TownPlan:
    _feature(plan, edit.target)
    return plan.without(edit.target)


def _rename(plan: TownPlan, edit: Edit) -> TownPlan:
    feature = _feature(plan, edit.target)
    if 'name' not in edit.params:
        raise EditError("renaming %r needs a 'name'" % edit.target)
    return plan.without(edit.target).with_feature(replace(feature, name=str(edit.params['name'])))


def _set_world(plan: TownPlan, edit: Edit) -> TownPlan:
    names = {f.name for f in fields(World)}
    for name in edit.params:
        if name not in names:
            raise EditError('the world has no setting %r; the settings are %s' % (name, ', '.join(sorted(names))))
    return plan.with_world(**edit.params)


def _add_zone(plan: TownPlan, edit: Edit) -> TownPlan:
    for needed in ('kind', 'polygon'):
        if needed not in edit.params:
            raise EditError("a zone needs a %r (and may give 'strength')" % needed)
    polygon = tuple((float(x), float(z)) for x, z in edit.params['polygon'])
    if len(polygon) < 3:
        raise EditError('a zone polygon needs at least 3 points')
    zone = Zone(edit.target, str(edit.params['kind']), polygon, float(edit.params.get('strength', 1.0)))
    return replace(plan, zones=(*(z for z in plan.zones if z.id != edit.target), zone))


def _repaint(plan: TownPlan, edit: Edit) -> TownPlan:
    if not edit.params:
        raise EditError('repainting %r needs the fields to change, such as plaster, roof or shutters' % edit.target)
    return plan.with_override(edit.target, **edit.params)


def _state_edit(state: str) -> Callable[[TownPlan, Edit], TownPlan]:
    def edit(plan: TownPlan, edit: Edit) -> TownPlan:
        return plan.with_override(edit.target, state=state)
    return edit


def _door(amount: float | None) -> Callable[[TownPlan, Edit], TownPlan]:
    """The edit that leaves a building's front door ``amount`` open, or the ``amount`` of the edit's params (default 1) when None."""
    def edit(plan: TownPlan, edit: Edit) -> TownPlan:
        value = float(edit.params.get('amount', 1.0)) if amount is None else amount
        if not 0.0 <= value <= 1.0:
            raise EditError('a door is open from 0 (shut) to 1 (wide), not %s' % value)
        return plan.with_override(edit.target, door_ajar=value)
    return edit


#: The edits, by name.
EDITS: dict[str, Callable[[TownPlan, Edit], TownPlan]] = {
    'place': _place, 'remove': _remove, 'rename': _rename, 'set_world': _set_world, 'add_zone': _add_zone, 'repaint': _repaint,
    'burn': _state_edit('burnt'), 'collapse': _state_edit('ruin'), 'restore': _state_edit(''),
    'open': _door(None), 'close': _door(0.0),
}


def _around(position: tuple[float, float], size: tuple[float, float], margin: float = 2.0) -> Bounds:
    reach = math.hypot(size[0], size[1]) / 2.0 + margin
    return (position[0] - reach, position[1] - reach, position[0] + reach, position[1] + reach)


@dataclass(frozen=True)
class TownState:
    """A plan and the edits made to it, in order. ``locate(building_id)`` says where a building stands (its bounds), for the edits that change one."""

    plan: TownPlan
    log: tuple[Edit, ...] = ()
    locate: Callable[[str], Bounds | None] | None = None

    def apply(self, edit: Edit) -> TownState:
        """The state after ``edit``; this one is unchanged."""
        handler = EDITS.get(edit.kind)
        if handler is None:
            raise EditError('no edit %r; the edits are %s' % (edit.kind, ', '.join(EDITS)))
        return replace(self, plan=handler(self.plan, edit), log=(*self.log, edit))

    def apply_all(self, edits: tuple[Edit, ...] | list[Edit]) -> TownState:
        state = self
        for edit in edits:
            state = state.apply(edit)
        return state

    def touched(self, edit: Edit) -> Bounds | None:
        """The ``(x0, z0, x1, z1)`` in metres that ``edit`` changes, or None where it changes the whole world (the hour, the settings)."""
        if edit.kind == 'set_world':
            return None
        if edit.kind == 'add_zone':
            points = edit.params.get('polygon', [])
            if not points:
                return None
            xs, zs = [float(p[0]) for p in points], [float(p[1]) for p in points]
            return (min(xs), min(zs), max(xs), max(zs))
        if edit.kind == 'place':
            size = edit.params.get('size', (24.0, 24.0))
            return _around((float(edit.params['position'][0]), float(edit.params['position'][1])), (float(size[0]), float(size[1])))
        if edit.kind in ('remove', 'rename'):
            feature = self.plan.feature(edit.target)
            return _around(feature.position, feature.size) if feature is not None else None
        if edit.kind in ('repaint', 'burn', 'collapse', 'restore', 'open', 'close'):
            return self.locate(edit.target) if self.locate is not None else None
        return None

    def cells(self, edit: Edit, cell: float) -> set[tuple[int, int]] | None:
        """The ``(ix, iz)`` of the tiles ``cell`` metres square that ``edit`` changes, or None for every tile."""
        bounds = self.touched(edit)
        if bounds is None:
            return None
        x0, z0, x1, z1 = bounds
        return {(ix, iz) for ix in range(math.floor(x0 / cell), math.floor(x1 / cell) + 1) for iz in range(math.floor(z0 / cell), math.floor(z1 / cell) + 1)}

    def log_json(self) -> list[dict[str, Any]]:
        return [{'kind': e.kind, 'target': e.target, 'params': e.params} for e in self.log]

    @classmethod
    def from_json(cls, plan: TownPlan, text: str, locate: Callable[[str], Bounds | None] | None = None) -> TownState:
        """The state of ``plan`` after the log in ``text`` (what :meth:`log_json` wrote)."""
        return cls(plan, locate=locate).apply_all([Edit(e['kind'], e['target'], e['params']) for e in json.loads(text)])


def tell(state: TownState, edit: Edit, tiles: TownTiles, node: Any = None) -> TownState:
    """Apply ``edit`` to ``state`` and to the tiles ``tiles`` builds: the new state, with its plan the one the tiles are made from from now on.

    With ``node``, the ``GeneratedTiles`` that streams them, the tiles the edit touches (:meth:`TownState.cells`) are dropped from it and made
    again as the camera is near them, and no others. A building's edit needs ``state.locate``; where there is none the town of ``tiles`` locates it.
    """
    if state.locate is None:
        state = replace(state, locate=building_locator(tiles.geometry.town))
    after = state.apply(edit)
    stale = tiles.retell(after.plan, state.cells(edit, tiles.cell))
    if node is not None:
        node.invalidate(stale)
    return after


def building_locator(town: Town) -> Callable[[str], Bounds | None]:
    """The ``locate`` of a :class:`TownState` for ``town``: a building's id to the bounds of its footprint, or None for an id the town does not have."""
    def locate(building_id: str) -> Bounds | None:
        spec = town.building(building_id)
        return None if spec is None else _around((float(spec.origin[0]), float(spec.origin[1])), (spec.house.width, spec.house.depth))
    return locate


def find_buildings(town: Town, *, kind: str | None = None, trade: str | None = None, near: tuple[float, float] | None = None,
                   radius: float | None = None) -> list[dict[str, Any]]:
    """The buildings of ``town`` of a ``kind`` or a ``trade``, within ``radius`` metres of ``near``: each as its id, kind, trade, position, width,
    storeys and distance from ``near``, nearest first, or by id without a ``near``."""
    found = []
    for spec in town.buildings:
        if (kind and spec.kind != kind) or (trade and spec.house.trade != trade):
            continue
        distance = math.hypot(spec.origin[0] - near[0], spec.origin[1] - near[1]) if near is not None else 0.0
        if radius is not None and near is not None and distance > radius:
            continue
        found.append({'id': spec.id, 'kind': spec.kind, 'trade': spec.house.trade, 'position': [float(spec.origin[0]), float(spec.origin[1])],
                      'width': float(spec.house.width), 'storeys': len(spec.house.storeys), 'distance': distance})
    return sorted(found, key=(lambda b: (b['distance'], b['id'])) if near is not None else (lambda b: b['id']))


def describe_building(town: Town, building_id: str) -> dict[str, Any]:
    """What a story needs to know of a building: what it is, its size, how many storeys, its doors and the features that make it itself."""
    spec = town.building(building_id)
    if spec is None:
        raise EditError('no building %r; find_buildings lists them' % building_id)
    house = spec.house
    doors = ['front']
    if house.back_door:
        doors.append('back')
    if house.arch is not None:
        doors.append('carriage arch')
    if house.ext_stair:
        doors.append('first floor by an outside stair')
    marks = [name for name, on in (('arcade', house.arcade), ('civic hall', house.civic), ('turret', bool(house.turret)), ('clock', house.clock),
                                   ('porch', house.porch), ('cross wing', house.cross_wing > 0.0), ('rear wing', house.wing > 0.0),
                                   ('annex', house.annex_depth > 0.0), ('bay window', house.bay is not None)) if on]
    return {'id': spec.id, 'kind': spec.kind, 'trade': house.trade, 'position': [float(spec.origin[0]), float(spec.origin[1])], 'yaw': float(spec.yaw),
            'width': float(house.width), 'depth': float(house.depth), 'storeys': len(house.storeys), 'roof': house.roof, 'walls': house.plaster,
            'doors': doors, 'features': marks, 'years': float(spec.years)}


def _barricade_line(feature: Feature) -> tuple[np.ndarray, np.ndarray]:
    """The two ends, (x, z), of the line a barricade closes: its width, turned by its angle, about its position."""
    half = feature.size[0] / 2.0
    along = np.array([math.cos(feature.angle), -math.sin(feature.angle)])
    centre = np.array(feature.position, dtype='f8')
    return centre - along * half, centre + along * half


def _crosses(a: np.ndarray, b: np.ndarray, p: np.ndarray, q: np.ndarray) -> bool:
    """Whether the segment ``a`` to ``b`` crosses the segment ``p`` to ``q``."""
    def side(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
        return float((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))
    return side(a, b, p) * side(a, b, q) < 0.0 and side(p, q, a) * side(p, q, b) < 0.0


def find_path(town: Town, start: tuple[float, float], goal: tuple[float, float]) -> dict[str, Any]:
    """The way along the town's roads from ``start`` to ``goal`` (x, z): the points of the road graph it passes, joined to the two ends, and its length in metres."""
    import heapq

    graph = town.road_graph
    points = np.asarray(graph.points, dtype='f8')
    neighbours = graph.neighbours()

    def nearest(p: tuple[float, float]) -> int:
        return int(np.argmin(np.hypot(points[:, 0] - p[0], points[:, 1] - p[1])))

    first, last = nearest(start), nearest(goal)
    barricades = [_barricade_line(f) for f in town.plan.of_kind('barricade')]

    def blocked(a: int, b: int) -> bool:
        return any(_crosses(points[a], points[b], p, q) for p, q in barricades)
    best = {first: 0.0}
    came: dict[int, int] = {}
    queue = [(0.0, first)]
    while queue:
        cost, node = heapq.heappop(queue)
        if node == last:
            break
        if cost > best.get(node, math.inf):
            continue
        for other in neighbours[node]:
            if barricades and blocked(node, other):
                continue
            step = cost + float(np.hypot(*(points[node] - points[other])))
            if step < best.get(other, math.inf):
                best[other], came[other] = step, node
                heapq.heappush(queue, (step, other))
    if last not in best:
        raise EditError('no road joins %s to %s%s' % (start, goal, '; a barricade closes the way' if barricades else ''))
    nodes = [last]
    while nodes[-1] != first:
        nodes.append(came[nodes[-1]])
    nodes.reverse()
    way = [[float(start[0]), float(start[1])], *([float(points[n][0]), float(points[n][1])] for n in nodes), [float(goal[0]), float(goal[1])]]
    length = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(way, way[1:]))
    return {'points': way, 'length': length}


_PARAMS = {
    'place': ({'kind': 'a kind of feature the tile builder has a model for: church, castle, townhall, guildhall, market, barricade (size[0] is its width across a street) or gibbet', 'position': '[x, z] in metres',
               'size': '[width, depth] in metres', 'angle': 'radians', 'name': 'its name'}, ('kind', 'position')),
    'remove': ({}, ()),
    'rename': ({'name': 'the new name'}, ('name',)),
    'set_world': ({'mood': 'day, dusk or night', 'squalor': '0 to 1', 'darkness': '0 to 1', 'density': '1 to 3', 'max_slope': 'rise over run'}, ()),
    'add_zone': ({'kind': 'slum, thieves, craft, market ...', 'polygon': '[[x, z], ...] at least 3 points', 'strength': '0 to 1'}, ('kind', 'polygon')),
    'burn': ({}, ()), 'collapse': ({}, ()), 'restore': ({}, ()), 'open': ({'amount': '0 shut to 1 wide open; 1 if left out'}, ()), 'close': ({}, ()),
    'repaint': ({'plaster': 'a plaster material', 'roof': 'a roof material', 'shutters': 'a shutter material'}, ()),
}
_DESCRIPTIONS = {
    'place': 'Put a feature on the map, or move one with the same id. target is the new feature\'s id.',
    'remove': 'Take a feature off the map. target is its id.',
    'rename': 'Name a feature. target is its id.',
    'set_world': 'Change the world\'s settings: the hour, squalor, darkness, density. Every tile is built again.',
    'add_zone': 'Add a zone (a slum, a thieves\' quarter): a polygon with a kind and a strength. target is the zone\'s id.',
    'burn': 'Burn out a building: its walls stand blackened and its roof is gone but for a few rafters. target is its id.',
    'collapse': 'Bring a building down to a low wall and rubble. target is its id.',
    'restore': 'Put a burnt or fallen building back as it was. target is its id.',
    'open': 'Open the front door of a building (params.amount, 0 to 1, how far). target is its id.',
    'close': 'Shut the front door of a building. target is its id.',
    'repaint': 'Change the look of one building. target is its id; params are the fields to change.',
}


def tool_definitions() -> list[dict[str, Any]]:
    """The edits and the queries as tool definitions: each a ``name``, a ``description`` and a JSON Schema ``input_schema``, for a harness to register."""
    tools: list[dict[str, Any]] = []
    for name in EDITS:
        properties, required = _PARAMS[name]
        tools.append({'name': name, 'description': _DESCRIPTIONS[name],
                      'input_schema': {'type': 'object',
                                       'properties': {'target': {'type': 'string', 'description': 'the id of what is changed'},
                                                      'params': {'type': 'object', 'description': 'what to change',
                                                                 'properties': {k: {'description': v} for k, v in properties.items()}, 'required': list(required)}},
                                       'required': ['target', 'params']}})
    tools.append({'name': 'find_buildings', 'description': 'The buildings of the town by kind, trade and nearness, nearest first.',
                  'input_schema': {'type': 'object', 'properties': {'kind': {'type': 'string'}, 'trade': {'type': 'string'},
                                                                    'near': {'type': 'array', 'items': {'type': 'number'}, 'description': '[x, z]'},
                                                                    'radius': {'type': 'number'}}}})
    tools.append({'name': 'describe_building', 'description': 'What a building is: kind, trade, size, storeys, doors, features.',
                  'input_schema': {'type': 'object', 'properties': {'id': {'type': 'string'}}, 'required': ['id']}})
    tools.append({'name': 'path', 'description': 'The way along the roads between two places and its length in metres.',
                  'input_schema': {'type': 'object', 'properties': {'start': {'type': 'array', 'items': {'type': 'number'}}, 'goal': {'type': 'array', 'items': {'type': 'number'}}},
                                   'required': ['start', 'goal']}})
    return tools


def call_tool(state: TownState, town: Town, name: str, arguments: dict[str, Any]) -> tuple[TownState, Any]:
    """Run the tool ``name`` with ``arguments``: an edit returns the new state and a sentence saying what changed, a query returns the state and the
    answer. A call that cannot be made returns the state unchanged and the message, as a string, that says what to change."""
    try:
        if name in EDITS:
            if state.locate is None:
                state = replace(state, locate=building_locator(town))
            edit = Edit(name, str(arguments.get('target', '')), dict(arguments.get('params', {})))
            after = state.apply(edit)
            area = state.touched(edit)
            where = 'the whole world' if area is None else 'x %.0f to %.0f, z %.0f to %.0f' % (area[0], area[2], area[1], area[3])
            return after, '%s %s done; the change is over %s' % (name, edit.target, where) + ('; the town is now called %s' % edit.params['name'] if name == 'rename' else '')
        if name == 'find_buildings':
            near = tuple(arguments['near']) if arguments.get('near') else None
            return state, find_buildings(town, kind=arguments.get('kind'), trade=arguments.get('trade'), near=near, radius=arguments.get('radius'))
        if name == 'describe_building':
            return state, describe_building(town, str(arguments.get('id', '')))
        if name == 'path':
            return state, find_path(town, tuple(arguments['start']), tuple(arguments['goal']))
    except (EditError, KeyError) as error:
        return state, str(error.args[0] if isinstance(error, EditError) else 'the call needs %s' % error)
    return state, 'no tool %r; the tools are %s' % (name, ', '.join(t['name'] for t in tool_definitions()))
