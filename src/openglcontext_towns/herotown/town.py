"""The hero town as a :class:`~openglcontext_towns.town.Town` and its geometry.

:class:`HeroTown` takes its buildings from a :class:`~openglcontext_towns.herotown.layout.HeroLayout`: each slot becomes a plot and
``derive_building`` makes the house, so every ordinary building comes from the generator. :class:`HeroGeometry` builds a region of it:
the ground, the hill's faces, the causeway, the palisade, the well, the fields, the tree clumps, the small features and the farmyards.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property

import numpy as np
from opengl_extrusions import Mesh

from openglcontext_towns.biography import BuildingSpec, _apply_override, derive_building
from openglcontext_towns.farmland import add_crop_materials, bake_crops
from openglcontext_towns.fortifications import palisade_gate, palisade_pieces, palisade_run, palisade_tower
from openglcontext_towns.frame import Frame
from openglcontext_towns.groundtex import BLOCK
from openglcontext_towns.herotown.animals import (
    draw,
    furniture,
    gate_side,
    livestock_materials,
    stock,
    wallow,
    yard_stock,
)
from openglcontext_towns.herotown.hillrock import draw_hill, hill_materials
from openglcontext_towns.herotown.layout import HeroLayout
from openglcontext_towns.herotown.meadow import Meadow
from openglcontext_towns.herotown.network import plaza_entries, plaza_radius
from openglcontext_towns.herotown.site import GATE, PALISADE_TOWER_EVERY, WELL
from openglcontext_towns.herotown.trees import HeroTrees
from openglcontext_towns.herotown.village import HALF_WIDTH, Pen, Slot
from openglcontext_towns.landmarks import warding_line
from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plots import Plot
from openglcontext_towns.reliefshade import relief_tint, terrain_normals
from openglcontext_towns.rng import Stream
from openglcontext_towns.streets import StreetNetwork
from openglcontext_towns.tiles import Focus, Levels, TownGeometry, _distance, _join
from openglcontext_towns.town import Town
from openglcontext_towns.wayside import place_wayside
from openglcontext_towns.wayside_kit import disc
from openglcontext_towns.yard import cart, fence, haystack, trough, well

__all__ = ['HeroTown', 'HeroGeometry', 'hero_materials']

Array = np.ndarray
Bounds = tuple[float, float, float, float]

#: How far from the middle of the village, metres, the ground is painted as a patchwork; beyond it is meadow.
PAINTED_REACH = 150.0
#: The factor on the painted ground's colour that matches it to the meadow.
PAINTED_TINT = (0.78, 1.0, 0.9)
#: How much of the engine's leaf litter and dry grass the painted ground keeps.
PAINTED_LITTER = 0.3
PAINTED_DRYNESS = 0.3
#: The tint of the meadow's grass picture.
MEADOW_TINT = (0.78, 1.12, 0.92)
#: The cell of the ground at each detail, metres.
GROUND_CELL = (2.0, 4.0, 8.0)
#: How far a field's surface lies above the ground at each detail, metres: the ground under it is drawn 0.03 m below the terrain, and the lift
#: covers the difference between the two surfaces' triangles and the depth buffer's resolution at the distance the detail is seen from.
FIELD_LIFT = (0.03, 0.08, 0.2)
#: A way's material and its half width in metres, by kind.
WAY_MATERIAL = {'main': ('village_gravel', 3.6), 'street': ('village_gravel', 2.4), 'lane': ('lane_dirt', 1.3), 'road': ('gravel', 3.2),
                'track': ('lane_dirt', 1.6), 'path': ('lane_dirt', 0.9)}
#: How many steps of 1 cm a village way lies above the lowest, by kind: the wider ways lie over the narrower ones that join them.
WAY_RANK = {'lane': 0, 'street': 1, 'main': 2}
#: The stakes of the palisade stand this tall; the gate-house spans PALISADE_GATE_HALF either side of the gate.
GATE_HALF = 5.6


def _plot_of(slot: Slot, kind: str) -> Plot:
    """The generator's plot for a layout slot."""
    a, o = slot.along, slot.inward
    front = np.array([slot.x, slot.z])
    p0, p1 = front - a * slot.width / 2.0, front + a * slot.width / 2.0
    return Plot(slot.id, 'hero', slot.polygon, (p0, p1), o, slot.depth, kind, slot.wealth, slot.age, 0.55 if slot.role in ('smithy', 'bakery') else 0.3)


def kind_of(slot: Slot) -> str | None:
    """The generator's kind for a slot: a hovel on the poorest ground, a merchant's house on the richest, a plain house between."""
    if slot.role in ('smithy', 'bakery'):
        return 'shop'
    if slot.role == 'barn':
        return 'hovel'
    return 'hovel' if slot.wealth < 0.16 else 'merchant' if slot.wealth >= 0.62 else 'house'


class HeroTown(Town):
    """The town of a layout: its buildings are the generator's, on the layout's plots.

    ``style`` and ``styling_seed`` are the generator's inputs: they change how each building looks and never where it stands.
    """

    def __init__(self, layout: HeroLayout, *, style: str = 'fantasy', styling_seed: int | None = None) -> None:
        plan = layout.to_plan(style=style)
        if styling_seed is not None:
            plan = plan.with_world(seed=styling_seed)
        for slot in layout.buildings:
            plan = plan.with_override(slot.id, turret=0)
        super().__init__(plan, layout.site.terrain)
        self.layout = layout

    @cached_property
    def streets(self) -> StreetNetwork:
        lay = self.layout
        lines = [(lane.id, lane.kind, np.asarray(lane.points, dtype='f8')) for lane in lay.lanes]
        lines.append(('road', 'main', lay.road))
        lines.extend(('track-%d' % k, 'lane', np.asarray(t, dtype='f8')) for k, t in enumerate(lay.tracks))
        return StreetNetwork(lines=lines, boundary=np.asarray(lay.site.ring, dtype='f8'), gates=[np.array(GATE)], core=np.array(WELL))

    @cached_property
    def blocks(self) -> list:  # type: ignore[override]
        return []

    @cached_property
    def plots(self) -> list[Plot]:  # type: ignore[override]
        return [_plot_of(s, 'lane') for s in self.layout.buildings]

    @cached_property
    def candidate_plots(self) -> list[Plot]:  # type: ignore[override]
        return self.plots

    @cached_property
    def buildings(self) -> list[BuildingSpec]:  # type: ignore[override]
        out: list[BuildingSpec] = []
        for slot in self.layout.buildings:
            kind = kind_of(slot)
            trade = slot.role if slot.role in ('smithy', 'bakery') else None
            plot_kind = 'street' if trade else 'lane'
            spec = derive_building(_plot_of(slot, plot_kind), self.plan, self.seed, with_override=False, force_kind=kind, force_trade=trade)
            if spec is not None:
                out.append(_apply_override(spec, self.plan.override_for(spec.id)))
        return out


def hero_materials(textures: object, *, crop_size: int = 1024) -> tuple[MaterialLibrary, HeroTrees]:
    """The kit's materials with the crops', the tree models' and the grass cards', the livestock models' skins, and the tree models; ``crop_size`` is the crop pictures' side in pixels."""
    from pathlib import Path

    from openglcontext_towns.kit import kit_library
    directory = Path(str(textures))
    library = kit_library(directory)
    bake_crops(directory, size=crop_size)
    add_crop_materials(library)
    # the meadow's picture is olive; the land round the village reads as grass when it leans green
    library.add(replace(library['grass'], tint=MEADOW_TINT))
    library.add(replace(library['gravel'], name='lane_dirt', tint=(0.92, 0.80, 0.62)))
    library.add(replace(library['gravel'], name='village_gravel', tint=(1.0, 0.94, 0.82)))
    hill_materials(library)
    for material in livestock_materials(directory):
        library.add(material)
    return library, HeroTrees(library)


class HeroGeometry(TownGeometry):
    """Builds a region of a :class:`HeroTown`."""

    def __init__(self, town: HeroTown, library: MaterialLibrary, trees: HeroTrees, **kwargs: object) -> None:
        super().__init__(town, library, **kwargs)  # type: ignore[arg-type]
        self.layout = town.layout
        self.site = town.layout.site
        # open ground between the lanes is grass, with litter and dry patches only here and there, so the painted ground meets the meadow without a seam
        self.painter.litter = PAINTED_LITTER
        self.painter.dryness = PAINTED_DRYNESS
        self.fieldmap = town.layout.fields()
        self.hero_trees = trees
        if trees:
            self.trees = trees.catalogue(library)
            self.fieldmap.tree_planter = trees.boundary
        self.meadow = Meadow(self.layout)
        #: The vertex colour of ground that shows its relief: darker in hollows and lighter on crests (:func:`~openglcontext_towns.reliefshade.relief_tint`).
        self.relief = relief_tint(self.height)
        self.apron_tint = self.relief

    def string_across(self, frame: Frame, a: np.ndarray, b: np.ndarray, stream: Stream) -> None:
        """A rope of iron bells, herbs, garlic, bone wards and rags across the lane; the hero town hangs no festival flags."""
        warding_line(frame, a, b, stream)

    # the ground is the terrain: no road grading, since the layout's lanes lie on the hills as they are
    def height(self, x: float | np.ndarray, z: float | np.ndarray) -> np.ndarray:
        return np.asarray(self.terrain.height(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')), dtype='f8')

    # -- ground ---------------------------------------------------------------------------------------------------

    def hero_ground(self, mesh: MeshBuilder, bounds: Bounds, cell: float,
                    keep: Callable[[Array, Array], Array] | None = None) -> None:
        """Ground over ``bounds``: painted near the village, meadow beyond, none where a field or the hill's faces and flank are,
        and none of the cells whose middle ``keep(x, z)`` answers False for."""
        x0, z0, x1, z1 = bounds
        i0, i1 = math.ceil(x0 / cell - 0.5), math.ceil(x1 / cell - 0.5)
        j0, j1 = math.ceil(z0 / cell - 0.5), math.ceil(z1 / cell - 0.5)
        if i1 <= i0 or j1 <= j0:
            return
        xs, zs = (i0 + np.arange(i1 - i0 + 1)) * cell, (j0 + np.arange(j1 - j0 + 1)) * cell
        cx, cz = np.meshgrid((xs[:-1] + xs[1:]) / 2.0, (zs[:-1] + zs[1:]) / 2.0)
        hill = self.site.hill
        # a field's own surface covers the cells it fills whole; the cells its outline cuts stay, under the field's edge
        cells = ~(hill.in_band(cx, cz) | self.fieldmap.whole_cells(xs, zs))
        if keep is not None:
            cells &= keep(cx, cz)
        if not cells.any():
            return
        gx, gz = np.meshgrid(xs, zs)
        heights = hill.bed_height(gx, gz) - 0.03
        normals = terrain_normals(self.height, gx, gz)
        points = np.stack([gx, heights, gz], axis=2)
        saved = mesh.color
        mesh.color = self.relief
        centre = np.array(self.town.plan.world.centre)
        painted = np.hypot(cx - centre[0], cz - centre[1]) < PAINTED_REACH
        meadow = cells & ~painted
        if meadow.any():
            mesh.materials['grass'] = self._materials['grass']
            scale = self._materials['grass'].scale
            mesh.surface('grass', points, normals, np.stack([gx / scale, gz / scale], axis=2), cells=meadow)
        if (cells & painted).any():
            # the painted blocks run yellower than the meadow's picture; this brings the two to one green
            mesh.color = lambda p, m: np.asarray(self.relief(p, m)) * np.asarray(PAINTED_TINT)
            bx, bz = np.floor(cx / BLOCK).astype(int), np.floor(cz / BLOCK).astype(int)
            for key in {(int(a), int(b)) for a, b in zip(bx[cells & painted], bz[cells & painted])}:
                name = self.painter.paint(*key)
                if name not in self._materials:
                    material = Material(name, texture=name, scale=BLOCK, metallic=0.0, roughness=0.95)
                    self.library.add(material)
                    self._materials[name] = material
                mesh.materials[name] = self._materials[name]
                u = (gx - key[0] * BLOCK) / BLOCK
                v = (gz - key[1] * BLOCK) / BLOCK
                mesh.surface(name, points, normals, np.stack([u, v], axis=2), cells=cells & painted & (bx == key[0]) & (bz == key[1]))
        mesh.color = saved

    def land(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        """The ground of ``bounds`` at ``detail`` (0 near to 2 far): meadow and village ground in cells of ``GROUND_CELL[detail]`` metres, with each
        field's surface laid over it ending on the field's outline."""
        cell = GROUND_CELL[detail]
        self.hero_ground(mesh, bounds, cell)
        self.fieldmap.ground(mesh, bounds, self.height, cell=cell, lift=FIELD_LIFT[detail], library=self.library, shade=self.relief)

    def ribbon(self, mesh: MeshBuilder, material: str, line: Array, half: float, bounds: Bounds, lift: float = 0.05, step: float = 3.0,
               surface: Callable[[Array, Array], Array] | None = None, warp: Callable[[Array, Array], tuple[Array, Array]] | None = None) -> None:
        """A flat strip of ``material`` along ``line`` (n, 2), ``half`` metres each side of it, lying on ``surface`` (the ground by default),
        for the part inside ``bounds``; ``warp(x, z)`` moves the stations of the line to where they are drawn."""
        x0, z0, x1, z1 = bounds
        pts = np.asarray(line, dtype='f8')
        seg = np.hypot(*np.diff(pts, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(2, int(s[-1] / step) + 1)
        t = np.linspace(0.0, s[-1], n)
        x, z = np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])
        if warp is not None:
            x, z = warp(x, z)
        tx, tz = np.gradient(x), np.gradient(z)
        norm = np.maximum(np.hypot(tx, tz), 1e-9)
        nx, nz = -tz / norm, tx / norm
        # with a ``surface`` the strip is level across: both edges take the surface's height at the line
        centre = None if surface is None else np.asarray(surface(x, z), dtype='f8')
        mesh.materials[material] = self._materials[material]
        scale = self._materials[material].scale
        saved = mesh.color
        mesh.color = None
        for i in range(n - 1):
            mx, mz = (x[i] + x[i + 1]) / 2.0, (z[i] + z[i + 1]) / 2.0
            if not (x0 <= mx < x1 and z0 <= mz < z1):
                continue
            corners = []
            for k in (i, i + 1):
                for side in (-1.0, 1.0):
                    px, pz = x[k] + nx[k] * half * side, z[k] + nz[k] * half * side
                    # a way follows the ground, not the causeway's raised road beside it
                    y = float(centre[k]) if centre is not None else float(self.site.hill.terrain_height(px, pz))
                    corners.append(np.array([px, y + lift, pz]))
            a, b, c, d = corners   # the corners at -side and +side of this station, then of the next
            uv = [(t[i] / scale, -half / scale), (t[i] / scale, half / scale), (t[i + 1] / scale, half / scale), (t[i + 1] / scale, -half / scale)]
            mesh.quad(material, a, b, d, c, cell=40.0, uv=uv)
        mesh.color = saved

    def ways_of_the_land(self, mesh: MeshBuilder, bounds: Bounds, detail: int = 0) -> None:
        lay = self.layout
        for lane in lay.lanes:
            material, half = WAY_MATERIAL[lane.kind]
            # a wider way lies above the narrower ones that join it, so a branch's square end does not show across the street
            self.ribbon(mesh, material, lane.points, HALF_WIDTH[lane.kind], bounds, lift=0.05 + 0.01 * WAY_RANK[lane.kind])
        material, half = WAY_MATERIAL['road']
        self.ribbon(mesh, material, lay.road, half, bounds)
        self.ribbon(mesh, material, np.array([[GATE[0], GATE[1]], [GATE[0], lay.road[:, 1][np.argmin(abs(lay.road[:, 0]))]]]), half, bounds)
        for track in lay.tracks:
            self.ribbon(mesh, WAY_MATERIAL['track'][0], track, WAY_MATERIAL['track'][1], bounds)
        for path in lay.paths:
            self.ribbon(mesh, WAY_MATERIAL['path'][0], path, WAY_MATERIAL['path'][1], bounds, lift=FIELD_LIFT[detail] + 0.03, warp=self.fieldmap.warp)

    # -- the hill ---------------------------------------------------------------------------------------------------

    def hill_parts(self, mesh: MeshBuilder, bounds: Bounds, detail: int = 0) -> None:
        """The hill (:func:`~openglcontext_towns.herotown.hillrock.draw_hill`) and the plaza paving inside ``bounds``."""
        draw_hill(self, mesh, bounds, detail, GROUND_CELL[detail])
        x0, z0, x1, z1 = bounds
        if x0 <= WELL[0] < x1 and z0 <= WELL[1] < z1:
            self.plaza(mesh)

    def plaza(self, mesh: MeshBuilder) -> None:
        """A paved disc round the well and the well on it."""
        mesh.materials['flagstone'] = self._materials['flagstone']
        saved = mesh.color
        mesh.color = None
        entries = plaza_entries(self.layout.lanes, self.site.hill)
        for k in range(48):
            a0, a1 = math.tau * k / 48.0, math.tau * (k + 1) / 48.0
            r0 = 0.8
            e0, e1 = (float(plaza_radius(a, entries, self.seed)) for a in (a0, a1))
            pts = [(WELL[0] + r0 * math.cos(a0), WELL[1] + r0 * math.sin(a0)), (WELL[0] + e0 * math.cos(a0), WELL[1] + e0 * math.sin(a0)),
                   (WELL[0] + e1 * math.cos(a1), WELL[1] + e1 * math.sin(a1)), (WELL[0] + r0 * math.cos(a1), WELL[1] + r0 * math.sin(a1))]
            ring = [np.array([x, float(self.height(x, z)) + 0.07, z]) for x, z in pts]
            mesh.quad('flagstone', ring[0], ring[3], ring[2], ring[1], cell=40.0,
                      uv=[((p[0] - WELL[0]) / 1.5, (p[2] - WELL[1]) / 1.5) for p in (ring[0], ring[3], ring[2], ring[1])])
        mesh.color = saved
        ground = float(self.height(WELL[0], WELL[1])) + 0.07
        frame = Frame(mesh, (0.0, ground, 0.0), 0.0, None, detail=0)
        well(frame, WELL[0], WELL[1], Stream(self.seed, 'well'))

    # -- the palisade ------------------------------------------------------------------------------------------------

    def palisade(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        x0, z0, x1, z1 = bounds
        pieces, towers = palisade_pieces(self.site.ring, 0, GATE_HALF, tower_every=PALISADE_TOWER_EVERY)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
        for k, (a, b) in enumerate(pieces):
            mid = (a + b) / 2.0
            if x0 <= mid[0] < x1 and z0 <= mid[1] < z1:
                # the ring is counter-clockwise by signed area, so the run's walkway (on its left) is outside unless the run is turned about
                palisade_run(frame, b, a, float(self.height(b[0], b[1])), float(self.height(a[0], a[1])), stream=Stream(self.seed, 'palisade', k))
        for k, (tx, tz) in enumerate(towers):
            if x0 <= tx < x1 and z0 <= tz < z1:
                palisade_tower(frame, float(tx), float(tz), float(self.height(tx, tz)), stream=Stream(self.seed, 'tower', k))
        if x0 <= GATE[0] < x1 and z0 <= GATE[1] < z1:
            palisade_gate(frame, GATE[0], GATE[1], float(self.height(GATE[0], GATE[1])), np.array([0.0, -1.0]), Stream(self.seed, 'gate'), open_leaves=math.pi / 2)

    # -- the fields, trees and small features -------------------------------------------------------------------------

    def trees_in(self, mesh: MeshBuilder, bounds: Bounds, detail: int, focus: Focus, levels: Levels) -> None:
        x0, z0, x1, z1 = bounds
        trees = self.hero_trees
        if not trees:
            return
        for clump in self.layout.clumps:
            if not (x0 - clump.radius <= clump.x < x1 + clump.radius and z0 - clump.radius <= clump.z < z1 + clump.radius):
                continue
            for k, tree in enumerate(clump.trees):
                x, z = clump.x + tree.dx, clump.z + tree.dz
                if not (x0 <= x < x1 and z0 <= z < z1):
                    continue
                variant = int(Stream(self.seed, 'variant', clump.id, k).integer(0, 7))
                trees.plant(mesh, self.height, tree.species, x, z, tree.yaw, tree.height, variant, detail)
        if detail <= 1:
            self.meadow_in(mesh, bounds, detail)

    def meadow_in(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        """The grass tufts of the meadow in ``bounds``: thick under and round the clumps, thinner across the open ground."""
        tufts = self.meadow.tufts(bounds, detail)
        if len(tufts):
            ground = self.height(tufts.x, tufts.z) - 0.03
            self.hero_trees.tufts(mesh, tufts.x, ground, tufts.z, tufts.scale, tufts.yaw, tufts.pick)

    def waysides(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        x0, z0, x1, z1 = bounds
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
        for k, p in enumerate(self.layout.features):
            if x0 <= p.x < x1 and z0 <= p.z < z1:
                place_wayside(frame, p.kind, p.x, p.z, p.yaw, Stream(self.seed, 'wayside', k), ground=float(self.height(p.x, p.z)))

    def pens_in(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        x0, z0, x1, z1 = bounds
        for pen in self.layout.pens:
            c = pen.polygon.mean(axis=0)
            if x0 <= c[0] < x1 and z0 <= c[1] < z1:
                self.pen(mesh, pen, detail)

    def pen(self, mesh: MeshBuilder, pen: Pen, detail: int) -> None:
        """A fenced pen with its gate toward the lane, a trough, a rick, a wallow for pigs and the animals of its kind."""
        poly = pen.polygon
        c = poly.mean(axis=0)
        ground = float(self.height(c[0], c[1]))
        frame = Frame(mesh, (0.0, ground, 0.0), 0.0, None, detail=detail)
        s = Stream(self.seed, 'pen', pen.id)
        gate = gate_side(pen)
        for i in range(4):
            a, b = poly[i], poly[(i + 1) % 4]
            if i == gate:
                m = (a + b) / 2.0
                u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
                fence(frame, a, m - u * 0.9, stream=s)
                fence(frame, m + u * 0.9, b, stream=s)
            else:
                fence(frame, a, b, stream=s)
        if pen.kind in ('pigs', 'hens'):
            mesh.materials['yard_mud'] = self._materials['yard_mud']
        things = furniture(pen)
        trough(frame, things[0][0], things[0][1], 1.8, s.uniform(0.0, math.pi))
        haystack(frame, things[1][0], things[1][1], 1.1, 1.5, s.child('hay'))
        if pen.kind == 'cattle':
            cart(frame, things[2][0], things[2][1], s.uniform(0.0, math.pi), s.child('cart'))
        mud = wallow(pen)
        if mud is not None:
            y = float(self.height(mud[0], mud[1])) - ground
            disc(frame, 'yard_mud', (mud[0], y + 0.05, mud[1]), mud[2], sides=12, stream=s.child('wallow'), wobble=0.12)
            disc(frame, 'puddle', (mud[0], y + 0.06, mud[1]), mud[2] * 0.6, sides=10, stream=s.child('wet'), wobble=0.15)
        draw(frame, stock(pen, self.seed, self._ground), ground)

    def _ground(self, x: float, z: float) -> float:
        """The height an animal's feet are at: the painted ground lies 0.03 m under the terrain, and the feet sink a little into it."""
        return float(self.height(x, z)) - 0.04

    def yard_animals(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        """The hens and pigs loose in the farmyards that fall in ``bounds``."""
        x0, z0, x1, z1 = bounds
        yards = [p for p in self.layout.features if x0 <= p.x < x1 and z0 <= p.z < z1]
        draw(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), yard_stock(yards, self.seed, self._ground))

    # -- the region ----------------------------------------------------------------------------------------------------

    def region(self, bounds: Bounds, focus: Focus, levels: Levels | None = None, *, ground: bool = True, props: bool = True, apron: bool = True,
               cloths: list | None = None) -> Mesh:
        levels = levels or Levels()
        x0, z0, x1, z1 = bounds
        near, mid, far = self._builder(1.0), self._builder(4.0), self._builder(40.0)
        for spec in self.town.buildings:
            ox, oz = spec.origin
            if not (x0 <= ox < x1 and z0 <= oz < z1):
                continue
            distance = _distance(focus, ox, oz)
            if distance < levels.near:
                self.building(near, spec, 0)
            elif distance < levels.mid:
                self.building(mid, spec, 1)
            else:
                self.building(far, spec, 2)
        middle = ((x0 + x1) / 2, (z0 + z1) / 2)
        reach = max(0.0, _distance(focus, *middle) - math.hypot(x1 - x0, z1 - z0) / 2)
        detail = 0 if reach < levels.near else 1 if reach < levels.mid else 2
        builder = (near, mid, far)[detail]
        self.palisade(builder, bounds, detail)
        self.hill_parts(builder, bounds, detail)
        self.waysides(builder, bounds, detail)
        self.pens_in(builder, bounds, detail)
        self.yard_animals(builder, bounds, detail)
        self.trees_in(builder, bounds, detail, focus, levels)
        if ground:
            self.land(far, bounds, detail)
            if props and detail <= 1:
                self.fieldmap.furniture(builder, bounds, self.height, detail=detail, stream_seed=self.seed)
            self.ways_of_the_land(far, bounds, detail)
            if apron:
                self.apron(far, bounds)
        if cloths is not None:
            cloths.extend(c for b in (near, mid, far) for c in b.cloths)
        merged = near.mesh('near')
        for other in (mid, far):
            merged = _join(merged, other.mesh())
        return merged


def _causeway_line(hill: object) -> Array:
    """The causeway's centre line (n, 2), sampled every 1.5 m, with 4 m more at each end so its surface meets the ground cells left out beside it."""
    path = np.asarray(hill.causeway.points, dtype='f8')  # type: ignore[attr-defined]
    head = path[0] + (path[0] - path[1]) / max(float(np.linalg.norm(path[0] - path[1])), 1e-9) * 4.0
    tail = path[-1] + (path[-1] - path[-2]) / max(float(np.linalg.norm(path[-1] - path[-2])), 1e-9) * 4.0
    path = np.vstack([head, path, tail])
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], max(2, int(s[-1] / 1.5)))
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)
