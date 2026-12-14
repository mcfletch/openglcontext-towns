"""The close assembled: the wall with its gate and postern, the fences, the ground, every bed, bird and prop, each as a node of the document.

:func:`build_yard` returns a :class:`~openglcontext_towns.heroes.cathedral.assembly.SitePart` whose ``nodes`` are the children to add to the document's root.
Every model is built once and shared by the nodes that place it, three levels of detail each through ``MSFT_lod`` coverage figures. A node that
a game reads carries ``extras`` with a ``prop`` (``'hen_house'``, ``'well'``, ``'apple_tree'``, ``'vegetable_bed'`` and so on). The wall's bays and the beds are drawn by nodes that do not collide,
each beside a plain box inside it that does, so the engine's collider holds a dozen triangles for each; the apple tree's limbs are passed through and its trunk is
a column. The gates in the lath fences and the birds are passed through. The gate and the postern are door pairs, ``yard-gate-closed`` and ``yard-gate-open``,
``yard-postern-closed`` and ``yard-postern-open``, driven by :class:`~openglcontext_towns.heroes.doorcontrol.DoorControl`.
"""
from __future__ import annotations

import math

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.assembly import Placement, SitePart
from openglcontext_towns.heroes.cathedral.doors import Leaf, door_pair
from openglcontext_towns.heroes.cathedral.pieces import any_model
from openglcontext_towns.heroes.cathedral.site import SitePlan
from openglcontext_towns.heroes.cathedral.yard_doors import (
    GATE_LEAF,
    POSTERN_LEAF,
    collider_model,
    leaf_model,
    leaf_poses,
    trunk_collider_model,
)
from openglcontext_towns.heroes.cathedral.yard_ground import ground_model
from openglcontext_towns.heroes.cathedral.yard_plan import Spot, YardPlan
from openglcontext_towns.heroes.cathedral.yard_runs import Placed
from openglcontext_towns.heroes.cathedral.yard_sizes import GATE_REACH
from openglcontext_towns.heroes.model import Model, build_model, placed
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.views import View

__all__ = ['build_yard', 'VIEWS', 'coverage', 'BED_COLLIDER', 'NO_COLLISION']

NO_COLLISION: dict[str, object] = {'OGLC_collides': False}

#: Where each kind of model changes level: (near, far) distances in metres, as the share of the window its bounding sphere fills.
REACH = {'wall': (45.0, 120.0), 'small': (22.0, 60.0), 'prop': (32.0, 90.0), 'bed': (28.0, 80.0), 'tree': (60.0, 170.0), 'leaf': (45.0, 120.0)}

#: The height of the solid a walker meets in place of a bed, which is drawn without colliding: 6 cm under the soil, so that it is hidden inside the frame.
BED_COLLIDER = 0.24
#: Models a walker passes through: birds, small things on the ground and cloth.
PASSES = ('yard_hen', 'yard_hen_brown', 'yard_hen_speckled', 'yard_rooster', 'yard_chick', 'yard_water_dish', 'yard_egg_basket', 'yard_watering_can',
          'yard_cane_teepee', 'yard_washing_line', 'yard_fence_gate')

VIEWS = (
    View('yard-gate', (18.0, 1.7, 8.0), (18.0, 1.9, -4.0), 62.0),
    View('yard-forecourt', (12.4, 1.7, -6.1), (34.0, 1.6, -6.4), 62.0),
    View('yard-garth', (12.3, 1.7, -9.0), (18.0, 1.5, -22.0), 66.0),
    View('yard-fountain', (24.0, 1.6, -9.0), (18.0, 0.9, -17.0), 62.0),
    View('yard-tree', (21.5, 1.6, -29.0), (14.2, 2.2, -24.0), 64.0),
    View('yard-garden', (13.0, 1.9, -33.6), (19.0, 0.4, -45.0), 62.0),
    View('yard-poultry', (39.4, 1.55, -33.0), (45.4, 0.7, -39.5), 62.0),
    View('yard-henhouse', (44.2, 1.4, -34.2), (45.6, 0.8, -39.6), 56.0),
    View('yard-woodyard', (44.8, 1.6, -26.0), (50.6, 0.9, -19.8), 62.0),
    View('yard-well', (40.0, 1.7, -22.0), (42.4, 1.5, -25.6), 60.0),
    View('yard-aerial', (30.0, 46.0, 20.0), (31.0, 0.0, -34.0), 58.0),
)


def coverage(radius: float, near: float, far: float, *, fov_degrees: float = 60.0) -> list[float]:
    """The screen-coverage figures of a three-level chain whose second level takes over at ``near`` metres and third at ``far``.

    Coverage is the bounding sphere's share of the window's height: ``radius / (distance * tan(fov / 2))``.
    """
    scale = radius / math.tan(math.radians(fov_degrees) / 2.0)
    return [min(1.0, scale / near), min(1.0, scale / far), 0.0]


def _coverage(model: Model, kind: str) -> list[float]:
    low, high = model.bounds()
    return coverage(float(np.linalg.norm(high - low)) / 2.0, *REACH[kind])


class _Builder:
    """What one build holds: the library and cache, the models made so far and the part being filled."""

    def __init__(self, library: MaterialLibrary, cache: MaterialCache, plan: YardPlan) -> None:
        self.library = library
        self.cache = cache
        self.plan = plan
        self.part = SitePart(nodes=[])
        self._box: Model | None = None

    def model(self, name: str) -> Model | None:
        """The model ``name``, built on first use; ``None`` and a note in ``missing`` where no model is registered."""
        if name not in self.part.models:
            try:
                self.part.models[name] = any_model(self.library, name)
            except KeyError:
                if name not in self.part.missing:
                    self.part.missing.append(name)
                return None
        return self.part.models[name]

    def box(self) -> Model:
        """A unit box on the ground (1 m by 1 m by 1 m, centred, no bottom), scaled by the nodes that stand in for a model."""
        if self._box is None:
            def build(f: Frame) -> None:
                f.box('limewash', np.array([-0.5, 0.0, -0.5]), np.eye(3), (1.0, 1.0, 1.0), faces='xXzZY')

            self._box = build_model(self.library, 'yard_box_collider', build, levels=(0,))
        return self._box

    def proxy(self, name: str, x: float, z: float, yaw: float, width: float, height: float, depth: float) -> SceneNode:
        """The node that a walker meets in place of a drawn node: a box ``width`` by ``height`` by ``depth`` at ``(x, z)`` turned ``yaw``."""
        node = placed(self.box(), self.cache, (x, 0.0, z), yaw, name=name, extras={'OGLC_castsShadow': False})
        node.scale = (width, height, depth)
        return node

    def spot(self, spot: Spot) -> None:
        """The node of one spot, with a proxy collider for the larger kinds."""
        model = self.model(spot.name)
        if model is None:
            return
        kind = 'tree' if spot.name == 'yard_tree_apple' else 'bed' if spot.name.startswith('yard_bed') else 'small' if spot.name in PASSES else 'prop'
        extras: dict[str, object] = dict(spot.node_extras())
        is_bed = spot.name.startswith('yard_bed')
        node_name = '%s-%d' % (spot.name.replace('_', '-'), len(self.part.placements))
        if spot.name == 'yard_tree_apple':
            node_name = 'yard-tree'
        if is_bed or spot.name in PASSES or spot.name == 'yard_tree_apple':
            extras.update(NO_COLLISION)
        node = placed(model, self.cache, (spot.x, spot.y, spot.z), spot.yaw, name=node_name, coverage=_coverage(model, kind), extras=extras or None)
        self.part.nodes.append(node)
        self.part.named.setdefault(node_name, node)
        self.part.placements.append(Placement(spot.name, spot.x, spot.y, spot.z, spot.yaw, 'close', node_name, solid=spot.name not in PASSES, extras=spot.node_extras()))
        if is_bed:
            self.part.nodes.append(self.proxy('%s-collider' % node_name, spot.x, spot.z, spot.yaw, 1.1, BED_COLLIDER, 2.9))
        if spot.name == 'yard_tree_apple':
            self.part.nodes.append(self.trunk(spot))

    def trunk(self, spot: Spot) -> SceneNode:
        """The column that stands in for the apple tree's trunk."""
        model = self.part.models.setdefault('yard_trunk_collider', trunk_collider_model(self.library))
        return placed(model, self.cache, (spot.x, 0.0, spot.z), 0.0, name='yard-tree-trunk-collider', extras={'OGLC_castsShadow': False})

    def piece(self, item: Placed, extras: dict[str, object] | None = None, *, name: str | None = None, collide: bool = True) -> SceneNode | None:
        """The node of one length of wall or fence: stretched along its length, and with a collider box beside it where it is drawn without colliding."""
        model = self.model(item.name)
        if model is None:
            return None
        kind = 'wall' if item.name.startswith(('yard_wall', 'yard_gate')) else 'small'
        quiet = dict(extras or {})
        if not collide:
            quiet.update(NO_COLLISION)
        node = placed(model, self.cache, (item.x, item.y, item.z), item.yaw, name=name or item.name, coverage=_coverage(model, kind), extras=quiet or None)
        if item.stretch != 1.0:
            node.scale = (item.stretch, 1.0, 1.0)
        return node


def _wall(b: _Builder) -> None:
    """The wall: bays (drawn without colliding, each beside a collider box), piers, and the gate and the postern as structures with their leaves."""
    collider = b.part.models.setdefault('yard_wall_collider', collider_model(b.library))
    for k, item in enumerate(b.plan.wall):
        is_bay = item.name.startswith('yard_wall_bay')
        node = b.piece(item, {'prop': 'wall'} if is_bay or item.name == 'yard_wall_pier' else {'prop': item.name.replace('yard_', '')}, name='%s-%d' % (item.name.replace('_', '-'), k),
                       collide=not is_bay)
        if node is None:
            continue
        b.part.nodes.append(node)
        if is_bay:
            proxy = placed(collider, b.cache, (item.x, 0.0, item.z), item.yaw, name='yard-wall-collider-%d' % k, extras={'OGLC_castsShadow': False})
            if item.stretch != 1.0:
                proxy.scale = (item.stretch, 1.0, 1.0)
            b.part.nodes.append(proxy)
        b.part.placements.append(Placement(item.name, item.x, 0.0, item.z, item.yaw, 'close', node.name or '', solid=not is_bay))


def _doors(b: _Builder, gate_open: bool) -> None:
    """The gate's and the postern's leaves as door pairs."""
    gate = b.plan.gate
    postern = next(p for p in b.plan.wall if p.name == 'yard_wall_postern')
    width, arch = GATE_LEAF
    leaves: dict[str, Model] = {
        'yard_gate_leaf_w': leaf_model(b.library, 'yard_gate_leaf_w', width, arch, 1),
        'yard_gate_leaf_e': leaf_model(b.library, 'yard_gate_leaf_e', width, arch, -1),
    }
    pwidth, parch = POSTERN_LEAF
    leaves['yard_postern_leaf'] = leaf_model(b.library, 'yard_postern_leaf', pwidth, parch, -1, straps=2)
    b.part.models.update(leaves)
    west, east = leaf_poses(gate.x, gate.z, gate.yaw, GATE_REACH['yard_gate'] - 1.0)
    pair = door_pair('yard-gate', [Leaf('west', leaves['yard_gate_leaf_w'], west.hinge, west.shut, west.opened, {'prop': 'gate_leaf', 'door': 'yard-gate'}),
                                   Leaf('east', leaves['yard_gate_leaf_e'], east.hinge, east.shut, east.opened, {'prop': 'gate_leaf', 'door': 'yard-gate'})], b.cache,
                     opened=gate_open, coverage=_coverage(leaves['yard_gate_leaf_w'], 'leaf'))
    for node in pair:
        b.part.nodes.append(node)
        b.part.named[node.name or ''] = node
    _, hinge_b = leaf_poses(postern.x, postern.z, postern.yaw, parch.span / 2.0)
    pair = door_pair('yard-postern', [Leaf('door', leaves['yard_postern_leaf'], hinge_b.hinge, hinge_b.shut, hinge_b.opened, {'prop': 'postern_door', 'door': 'yard-postern'})], b.cache,
                     opened=False, coverage=_coverage(leaves['yard_postern_leaf'], 'leaf'))
    for node in pair:
        b.part.nodes.append(node)
        b.part.named[node.name or ''] = node


def build_yard(library: MaterialLibrary, cache: MaterialCache, site: SitePlan | None = None, *, seed: int = 7, gate_open: bool = False) -> SitePart:
    """The close: wall, gate, postern, fences, ground and every model the plan places.

    ``gate_open`` shows the gate's open pair instead of its shut one. The returned part's ``named`` holds ``yard-gate-closed``, ``yard-gate-open``,
    ``yard-postern-closed``, ``yard-postern-open``, ``yard-ground`` and ``yard-tree``.
    """
    plan = YardPlan(site or SitePlan(), seed)
    b = _Builder(library, cache, plan)
    ground = ground_model(library, plan)
    b.part.models['yard_ground'] = ground
    ground_node = placed(ground, cache, (0.0, 0.0, 0.0), 0.0, name='yard-ground', extras={'prop': 'ground'})
    b.part.nodes.append(ground_node)
    b.part.named['yard-ground'] = ground_node
    _wall(b)
    _doors(b, gate_open)
    for fence in plan.fences:
        for k, item in enumerate(fence.pieces()):
            is_gate = item.name == 'yard_fence_gate'
            node = b.piece(item, {'prop': 'gate' if is_gate else 'fence'}, name='yard-%s-%d' % (fence.name.replace('_', '-'), k), collide=not is_gate)
            if node is not None:
                b.part.nodes.append(node)
    for spot in plan.all_spots():
        b.spot(spot)
    return b.part

