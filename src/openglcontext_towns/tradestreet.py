"""A street lined with one of each trade and special building, written as a glTF to walk along.

A town shows its bakers, smiths and inns a few at a time among thousands of houses. The trade street stands the first of each in one row
facing a cobbled street, at their own size and with their signs and fronts, so that what makes a bakery differ from a smithy, or an
arcaded merchant's house from a civic hall, can be judged from the street without looking for them. ``oglc-view`` opens the file; the
cameras ``start`` and ``end`` stand at the two ends of the street, and one named for each building (``bakery``, ``smithy``) stands
across the street from its front.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.engine import write_scene
from openglcontext_towns.grime import grime_mesh
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.tiles import CELLS, TownGeometry
from openglcontext_towns.views import View

__all__ = ['FRONTS', 'TradeStreet', 'build_trade_street', 'pick_fronts']

#: The kinds of building and trade the street shows, in the order along it: a label each.
FRONTS = ('civic', 'arcade', 'inn', 'tavern', 'bakery', 'smithy', 'butcher', 'chandler', 'potter', 'draper', 'merchant', 'shop', 'house')
#: The width of the gap between buildings and of the street in front of them, metres.
GAP = 1.5
STREET = 7.0


@dataclass
class TradeStreet:
    path: Path
    length: float
    fronts: list[dict[str, Any]] = field(default_factory=list)


def _matches(label: str, spec: BuildingSpec) -> bool:
    house = spec.house
    if label == 'arcade':
        return bool(house.arcade)
    if label == 'civic':
        return bool(house.civic)
    if label in ('civic', 'merchant', 'shop', 'house'):
        return spec.kind == label and not house.arcade and not house.civic and not house.trade
    return house.trade == label


def pick_fronts(buildings: list[BuildingSpec]) -> list[tuple[str, BuildingSpec]]:
    """The first building of each of :data:`FRONTS` the town has, in the order of FRONTS, taking the widest of the first few so that the
    street shows a building at its best."""
    out = []
    for label in FRONTS:
        found = [b for b in buildings if _matches(label, b) and b.house.width >= 4.5]
        if found:
            out.append((label, max(found[:8], key=lambda b: b.house.width)))
    return out


def build_trade_street(geometry: TownGeometry, library: Any, directory: Path) -> TradeStreet:
    """Write ``directory/trade-street.glb``: the fronts of :func:`pick_fronts` in a row along +x, doors toward a cobbled street, with the cameras
    ``start`` and ``end``. Returns the file, the length of the row and where each building stands."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    mesh = MeshBuilder(geometry._materials, cell=CELLS[0])
    x = 0.0
    fronts: list[dict[str, Any]] = []
    deepest = 0.0
    for label, spec in pick_fronts(geometry.town.buildings):
        house = spec.house
        component = geometry.house_component(spec, 0, 0.12)
        matrix = np.eye(4)
        matrix[:3, 3] = (x, 0.0, 0.0)                      # the front wall on the line z = 0, the building behind it
        mesh.place(component, matrix)
        fronts.append({'label': label, 'id': spec.id, 'x0': x, 'x1': x + house.width, 'width': house.width, 'storeys': len(house.storeys)})
        x += house.width + GAP
        deepest = max(deepest, house.depth)
    length = max(x - GAP, 1.0)
    ground = (-4.0, 0.0, length + 4.0)             # x from, unused, x to
    mesh.quad('flagstone', (ground[0], -0.02, 3.0), (ground[2], -0.02, 3.0), (ground[2], -0.02, -deepest), (ground[0], -0.02, -deepest), cell=40.0,
              u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    mesh.quad('cobble_warm', (ground[0], -0.01, STREET + 3.0), (ground[2], -0.01, STREET + 3.0), (ground[2], -0.01, 3.0), (ground[0], -0.01, 3.0), cell=40.0,
              u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    eye_z = 3.0 + STREET / 2.0
    views = [View('start', (-2.0, 1.7, eye_z), (length * 0.4, 3.0, eye_z - 2.0), 62.0),
             View('end', (length + 2.0, 1.7, eye_z), (length * 0.6, 3.0, eye_z - 2.0), 62.0)]
    for front in fronts:
        # across the street from the building's door, looking at the middle of its front
        middle = (front['x0'] + front['x1']) / 2.0
        views.append(View(front['label'], (middle, 1.7, 3.0 + STREET - 0.5), (middle, 2.2, 0.0), 55.0))
    path = directory / 'trade-street.glb'
    write_scene(grime_mesh(mesh.mesh(), *geometry.town.plan.world.grime), library, path, views=views)
    return TradeStreet(path, length, fronts)

