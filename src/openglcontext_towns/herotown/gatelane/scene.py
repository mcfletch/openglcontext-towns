"""The gate lane built as meshes: its houses with their dressing, its paving, the things standing about, the wall and the gate.

:class:`LaneScene` holds the materials and the land, and draws each part of a :class:`~openglcontext_towns.herotown.gatelane.layout.Gatelane`
into a :class:`~openglcontext_towns.meshbuilder.MeshBuilder`. It holds no GL. Flames are drawn as geometry of the ``flame`` material;
:func:`openglcontext_towns.herotown.gatelane.lights.glow_lights` reads where the lit materials ended up.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.alleys import lane_bridge
from openglcontext_towns.cloth import hanging_sheet
from openglcontext_towns.compose import build_building
from openglcontext_towns.fortifications import GATE_TOWER, palisade_gate, palisade_run, palisade_tower
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane import ways as gw
from openglcontext_towns.herotown.gatelane.fields import field_materials
from openglcontext_towns.herotown.gatelane.imperial import road_materials
from openglcontext_towns.herotown.gatelane.omens import omen_materials
from openglcontext_towns.herotown.gatelane.outland import outland_materials
from openglcontext_towns.herotown.town import hero_materials
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.landmarks import warding_line
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import EYE, Opening, beam, prism
from openglcontext_towns.props import barrel, blob, bracket_lantern, crate, hanging_pot
from openglcontext_towns.rng import Stream
from openglcontext_towns.tiles import CELLS
from openglcontext_towns.yard import cart, well

__all__ = ['LaneScene', 'Spot', 'FLAME', 'FLAME_CORE', 'WATCH_FIRES', 'bake_flame', 'bake_night_pane']

#: How many times brighter than a white surface the lit windows, the lanterns and the flames are.
WINDOW_STRENGTH, LAMP_STRENGTH, FLAME_STRENGTH = 3.0, 4.0, 2.2
#: The material of a flame: emissive, so that it shows in the dark and a light can be placed where it is drawn.
FLAME = 'flame'
#: The glowing heart of a fire whose light and moving flame stand at its spot, drawn as :data:`FLAME` is.
FLAME_CORE = 'flame_core'
#: How far the paving lies above the land, so that it covers the ground painted outside the wall where the two meet.
PAVING_LIFT = 0.06
#: The side of a cell of paving, metres.
PAVING_CELL = 0.4
#: How far a building's walls lean and sag: less than the town's fantasy style, which would open gaps between party walls.
LEAN = 1.2
#: How dirty the walls are.
SQUALOR = 0.45
UP = np.array([0.0, 1.0, 0.0])
#: Where the watch fires stand on the stronghold's curtain wall, before its gate, under its tower and on the tower's finial, as (x, metres above the hill's top, z).
WATCH_FIRES = ((-20.0, 4.4, 27.6), (20.6, 4.4, 27.6), (-7.0, 4.4, 27.9), (7.0, 4.4, 27.9), (-21.5, 4.4, 2.0), (22.0, 4.4, 2.0),
               (-9.0, 0.0, 17.0), (9.0, 0.0, 17.0), (0.4, 23.4, 5.0))


def bake_night_pane(textures: Path) -> None:
    """Write the colour and glow pictures of a lit leaded window, unless they are there: diamonds of thick glass, each its own
    shade of candle light, brightest low in the middle, in dark lead."""
    glow_path = textures / 'night_pane_emi.png'
    if glow_path.exists():
        return
    size = 256
    y, x = np.mgrid[0:size, 0:size] / float(size)
    u, v = (x + y) * 4.0, (x - y) * 4.0
    lead = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v))) < 0.055
    rng = np.random.default_rng(11)
    shades = rng.uniform(0.55, 1.0, (64, 64))
    pane = shades[np.floor(u).astype(int) % 64, np.floor(v).astype(int) % 64]
    candle = np.exp(-(((x - 0.45) / 0.55) ** 2 + ((y - 0.62) / 0.6) ** 2))
    bright = pane * (0.25 + 0.75 * candle)
    colour = np.stack([1.0 * bright ** 0.6, 0.56 * bright, 0.16 * bright ** 1.6], axis=2)
    colour[lead] = (0.02, 0.015, 0.01)
    # the glow carries the look of the pane: the colour picture is dark so the lamp standing before it does not wash it out
    Image.fromarray((colour * 0.25 * 255).astype('u1')).save(textures / 'night_pane_diff.png')
    Image.fromarray((np.clip(colour, 0.0, 1.0) * 255).astype('u1')).save(glow_path)


def bake_flame(textures: Path) -> None:
    """Write the colour and glow pictures of a flame, unless they are there: several ragged tongues cut out by the alpha, red at
    their edges and tips and yellow at the heart."""
    glow_path = textures / 'flame_emi.png'
    if glow_path.exists():
        return
    size = 192
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / float(size)
    up = 1.0 - y
    heat = np.zeros_like(x)
    # each tongue: where it stands, how high and wide it is, and how it curls
    for at, tall, wide, curl in ((0.5, 0.96, 0.2, 0.07), (0.32, 0.62, 0.12, -0.06), (0.68, 0.7, 0.13, 0.08), (0.43, 0.5, 0.1, 0.05),
                                 (0.6, 0.42, 0.1, -0.05)):
        along = np.clip(up / tall, 0.0, 1.0)
        half = wide * np.clip(1.0 - along, 0.0, 1.0) ** 0.9 * np.clip((up + 0.04) * 4.0, 0.0, 1.0) * (1.0 + 0.22 * np.sin(up * 37.0 + at * 20.0))
        across = np.abs(x - at - curl * np.sin(along * 7.0) * along) / np.maximum(half, 1e-6)
        heat = np.maximum(heat, np.where((across < 1.0) & (up < tall), 0.12 + 0.88 * (1.0 - across) * (1.0 - 0.75 * along), 0.0))
    colour = np.stack([np.clip(heat * 2.5, 0.0, 1.0), 0.75 * heat ** 1.4, 0.4 * heat ** 3], axis=2)
    alpha = (heat > 0.0).astype('f8')[..., None]
    Image.fromarray((np.concatenate([colour * 0.2, alpha], axis=2) * 255).astype('u1'), 'RGBA').save(textures / 'flame_diff.png')
    Image.fromarray((colour * 255).astype('u1')).save(glow_path)


@dataclass
class Spot:
    """A place an effect stands: ``fire`` or ``smoke``, its position and its size."""

    kind: str
    position: tuple[float, float, float]
    scale: float = 1.0


@dataclass
class LaneScene:
    """The gate lane's materials and land, and the drawing of each part of it into meshes."""

    plan: gl.Gatelane
    textures: object
    site: object
    crop_size: int = 1024
    spots: list[Spot] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.library, self.trees = hero_materials(self.textures, crop_size=self.crop_size)
        # house roofs of split boards take a ridge board of their own
        self.library.add(replace(self.library['roof_planks'], name='roof_planks_ridge', diffuse='roof_planks', texture='roof_planks', tint=(0.7, 0.62, 0.52)))
        # the trees and grass are seen at night: neither their leaves nor their pictures shine by themselves
        for name in list(self.library._materials):
            if name.startswith('hero_') and name.endswith(('_card', '_leaves')):
                # the grass cards' pictures are far darker than the trees'
                tint = (0.9, 1.15, 1.0) if name.startswith('hero_grass') else (0.35, 0.45, 0.45)
                self.library.add(replace(self.library[name], tint=tint, emissive=(0.0, 0.0, 0.0)))
        # sacking and onion skins: browner than the town's, which is pale under a lamp
        self.library.add(replace(self.library['sack'], tint=(0.13, 0.085, 0.045)))
        # lit windows are leaded panes with a candle behind: the glow is a picture, so the lead lines show
        bake_night_pane(self.library.textures)
        self.library.add(replace(self.library['glass_lit'], diffuse='night_pane', tint=(1.0, 1.0, 1.0), emissive=(0.0, 0.0, 0.0),
                                 emissive_strength=WINDOW_STRENGTH))
        self.library.add(replace(self.library['lamp'], emissive_strength=LAMP_STRENGTH))
        # roof moss is green enough under the lamps: the thatch it grows on is browner
        for name in ('thatch_gold', 'thatch_grey'):
            self.library.add(replace(self.library[name], tint=(0.78, 0.6, 0.5)))
        self.library.add(replace(self.library['flagstone'], name='old_slab', tint=(0.4, 0.38, 0.38)))
        for name, shade in (('flagstone', 0.62), ('cobble_grey', 0.7), ('cobble_wet', 0.8)):
            r, g, b = self.library[name].tint
            self.library.add(replace(self.library[name], tint=(r * shade, g * shade, b * shade)))
        bake_flame(self.library.textures)
        self.library.add(Material(FLAME, texture='flame', mask=True, double_sided=True, emissive=(1.0, 1.0, 1.0), scale=1.0,
                                  metallic=0.0, roughness=1.0, emissive_strength=FLAME_STRENGTH))
        # lit from its spot rather than from its faces
        self.library.add(replace(self.library[FLAME], name=FLAME_CORE))
        self.library.add(Material('ember', tint=(0.5, 0.12, 0.03), emissive=(0.8, 0.16, 0.02), plain_roughness=1.0))
        self.library.add(Material('ward_paint', tint=(0.55, 0.09, 0.05), plain_roughness=0.8))
        self.library.add(Material('wax', tint=(0.86, 0.78, 0.55), emissive=(0.1, 0.07, 0.03), plain_roughness=0.6))
        self.library.add(Material('bronze', tint=(0.42, 0.28, 0.12), plain_roughness=0.4, plain_metallic=0.9))
        field_materials(self.library)
        omen_materials(self.library)
        road_materials(self.library)
        outland_materials(self.library)
        self.materials = {name: self.library[name] for name in self.library._materials}

    def builder(self, cell: float = CELLS[0]) -> MeshBuilder:
        return MeshBuilder(self.materials, cell=cell)

    def land(self, x: float, z: float) -> float:
        """The height of what is stood on at (x, z), under any paving."""
        return gl.ground_height(self.site.hill, x, z)  # type: ignore[attr-defined]

    def floor(self, house: gl.House) -> tuple[float, float]:
        """The height of the house's ground floor, which is that of the highest ground along its front door, and how far its footing
        goes down to the land."""
        base = max(self._doorway_ground(house))
        hill = self.site.hill  # type: ignore[attr-defined]
        corners = gl.footprint(house)
        points = np.concatenate([corners, (corners + np.roll(corners, -1, axis=0)) / 2.0])
        low = float(np.min(hill.bed_height(points[:, 0], points[:, 1])))
        return base, max(0.0, base - low) + 0.12

    def _doorway_ground(self, house: gl.House) -> list[float]:
        """The drawn ground's height outside the front door, at its two sides and its middle."""
        s0, s1 = gl.door_span(house)
        out = []
        for s in (s0 + 0.1, (s0 + s1) / 2.0, s1 - 0.1):
            x, z = (float(v) for v in house.front_point(s, gl.DOOR_OUT))
            out.append(self.land(x, z) + PAVING_LIFT + gl.ground_rise(x, z))
        return out

    def doorstep(self, mesh: MeshBuilder, house: gl.House) -> None:
        """The stone before the front door, level with its sill, which takes up the fall of the ground across the doorway."""
        ground = self._doorway_ground(house)
        base, thick = max(ground), max(ground) - min(ground) + 0.12
        s0, s1 = gl.door_span(house)
        origin = (float(house.origin[0]), base, float(house.origin[1]))
        frame = Frame(mesh, origin, house.yaw, None, detail=0)
        frame.box('flagstone', np.array([s0 - 0.08, -thick, -0.1]), EYE, (s1 - s0 + 0.16, thick - 0.004, gl.DOOR_OUT + 0.28))

    # -- houses ---------------------------------------------------------------------------------

    def spec(self, house: gl.House, drop: float) -> HouseSpec:
        """The generator's description of ``house``."""
        s = Stream(self.plan.seed, 'gatelane', 'spec', house.id)
        thatch = house.roof.startswith('thatch')
        levels = len(house.storeys)
        chimney = s.child('chimney').choice(('side', 'ridge', 'none'), (1.0, 2.0, 1.0))
        clear = gl.walls_clear(house, self.plan.ways)       # for what stands against a side or the back
        return HouseSpec(
            width=house.width, depth=house.depth, storeys=house.storeys, jetty=house.jetty, ridge_axis=house.ridge, pitch=house.pitch,
            roof=house.roof, roof_edge='thatch_edge' if thatch else 'roof_edge', roof_thick=0.28 if thatch else 0.11,
            plaster=house.plaster, timber=house.timber, stone='stone_rubble', ground='plaster', stone_storeys=house.stone_storeys,
            facade=house.facade, style=tuple(s.child('style', k).choice(('panel', 'close', 'grid'), (5.0, 0.5, 1.0)) for k in range(levels)),
            chimney='ridge' if chimney == 'side' and not clear else chimney, water_butt=clear,
            dormers=1 if house.ridge == 'x' and house.width > 4.6 and not thatch and s.child('dormer').chance(0.3) else 0,
            shutters=house.shutters, door_x=house.door, plinth=0.4,
            lit=house.lit, window_boxes=0.3 * house.wealth, open_windows=0.08, ivy=0.0, pots=0.0, lanterns=0, barrels=0,
            gable_overhang=0.22, eave_overhang=0.45, rear=True, back_door=house.row > 0, foundation=math.ceil(drop / 0.25) * 0.25,
            front_gable=s.child('fg').uniform(0.4, 0.55) if house.row == 0 and levels >= 3 and house.ridge == 'x' and house.width >= 5.0 and s.child('fg2').chance(0.35) else 0.0,
            front_gable_at=s.child('fga').uniform(0.3, 0.7))

    def house(self, mesh: MeshBuilder, house: gl.House, detail: int = 0) -> None:
        """One house with what is fixed to it: at ``detail`` 0 its barred door, wards, shutters and lamp too."""
        base, drop = self.floor(house)
        spec = self.spec(house, drop)
        origin = (float(house.origin[0]), base, float(house.origin[1]))
        stream = Stream(self.plan.seed, 'gatelane', 'build', house.id)
        weathering = Weathering(stream.child('age'), age=stream.child('years').uniform(0.45, 1.0), height=sum(spec.storeys),
                                size=(spec.width, spec.depth), irregularity=LEAN, squalor=SQUALOR, soot=0.0)
        frame = Frame(mesh, origin, house.yaw, weathering, detail=detail)
        mesh.uv_offset = (stream.uniform(0, 9), stream.uniform(0, 9))
        with frame.active():
            frame.openings = []
            build_building(frame, spec, stream, massing=detail >= 2)
        mesh.uv_offset = (0.0, 0.0)
        self.doorstep(mesh, house)
        if detail == 0:
            front: Sequence[Opening] = next((found for wall, storey, found in frame.openings if wall == 'F' and storey == 0), [])
            plain = Frame(mesh, origin, house.yaw, None, detail=0)
            self._ground_floor(plain, house, front, stream.child('dress'))
        if stream.child('smoke').chance(0.12):
            top = base + sum(spec.storeys) + 3.0
            self.spots.append(Spot('smoke', (float(house.centre[0]), top, float(house.centre[1])), 0.6))

    def _ground_floor(self, frame: Frame, house: gl.House, openings: Sequence[Opening], s: Stream) -> None:
        """What a family that fears the night does to its front: bars across the door, a ward over it, shutters drawn, a lamp."""
        for k, o in enumerate(openings):
            if o.kind == 'door':
                if s.child('bar', k).chance(0.45):
                    for y in (0.75, 1.45):
                        frame.box('oak_dark', np.array([o.s0 - 0.18, y, -0.02]), EYE, (o.s1 - o.s0 + 0.36, 0.11, 0.07), long_axis=0)
                        for x in (o.s0 - 0.14, o.s1 + 0.04):
                            frame.box('iron', np.array([x, y - 0.03, -0.01]), EYE, (0.1, 0.17, 0.09))
                if s.child('ward', k).chance(0.55):
                    self._ward(frame, (o.s0 + o.s1) / 2.0, o.t1 + 0.28, s.child('glyph', k))
                if s.child('lamp', k).chance(0.55):
                    bracket_lantern(frame, (min(o.s1 + 0.3, house.width - 0.2), 2.45, 0.02), (0.0, 0.0, 1.0), 0.42)
            elif o.kind == 'window' and o.t1 - o.t0 > 0.4 and s.child('shut', k).chance(0.25):
                self._shutters(frame, o, house.shutters)

    def _ward(self, frame: Frame, x: float, y: float, s: Stream) -> None:
        frame.box('oak_weathered', np.array([x - 0.17, y - 0.17, 0.0]), EYE, (0.34, 0.34, 0.035))
        for k in range(3):
            a = s.child('a', k).uniform(0.0, math.pi)
            axes = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            frame.box('ward_paint', np.array([x, y, 0.04]) - axes[0] * 0.13 - axes[1] * 0.015, axes, (0.26, 0.03, 0.012))

    def _shutters(self, frame: Frame, o: Opening, material: str) -> None:
        width, height = o.s1 - o.s0, o.t1 - o.t0
        for half in (0, 1):
            frame.box(material, np.array([o.s0 + half * width / 2.0 + 0.008, o.t0, 0.015]), EYE, (width / 2.0 - 0.016, height, 0.05), long_axis=1)
        for y in (o.t0 + 0.12, o.t1 - 0.16):
            frame.box('iron', np.array([o.s0 - 0.03, y, 0.068]), EYE, (width + 0.06, 0.045, 0.015))

    # -- the things standing about ---------------------------------------------------------------

    def item(self, mesh: MeshBuilder, item: gl.Item) -> None:
        """One thing by a house front."""
        ground = self.land(item.x, item.z) + PAVING_LIFT + gl.ground_rise(item.x, item.z)
        frame = Frame(mesh, (item.x, ground, item.z), item.yaw, None, detail=0)
        s = Stream(self.plan.seed, 'gatelane', 'item', round(item.x, 2), round(item.z, 2), item.kind)
        getattr(self, '_' + item.kind)(frame, item, s)

    def _barrel(self, f: Frame, item: gl.Item, s: Stream) -> None:
        barrel(f, (0.0, 0.0, 0.0), 0.22, s.uniform(0.62, 0.8), wood=s.choice(('oak_mid', 'oak_weathered')))

    def _butt(self, f: Frame, item: gl.Item, s: Stream) -> None:
        barrel(f, (0.0, 0.0, 0.0), 0.25, 0.95, wood='oak_dark')
        prism(f, 'puddle', (0.0, 0.93, 0.0), 0.19, 0.01, sides=10)

    def _crates(self, f: Frame, item: gl.Item, s: Stream) -> None:
        crate(f, (-0.26, 0.0, -0.2), (0.52, 0.38, 0.4))
        if s.chance(0.6):
            crate(f, (-0.18 + s.uniform(-0.06, 0.06), 0.38, -0.16), (0.36, 0.3, 0.32), wood='oak_mid')

    def _woodpile(self, f: Frame, item: gl.Item, s: Stream) -> None:
        for row in range(s.integer(3, 6)):
            for k in range(4):
                at = (-0.33 + k * 0.17 + (row % 2) * 0.07, row * 0.14, -0.22)
                f.box(s.child('w', row, k).choice(('oak_weathered', 'oak_red', 'oak_mid')), np.array(at), EYE,
                      (0.14, 0.135, 0.42 + s.child('l', row, k).uniform(-0.04, 0.04)), long_axis=2)

    def _logs(self, f: Frame, item: gl.Item, s: Stream) -> None:
        for at in ((-0.22, 0.09), (0.06, 0.09), (-0.08, 0.24)):
            beam(f, 'oak_weathered', np.array([at[0] - 0.02, at[1], -0.3]), np.array([at[0] + 0.02, at[1], 0.2]), 0.16, 0.16, UP, both_sides=True)

    def _bench(self, f: Frame, item: gl.Item, s: Stream) -> None:
        f.box('oak_mid', np.array([-0.55, 0.4, -0.18]), EYE, (1.1, 0.07, 0.3), long_axis=0)
        for x in (-0.48, 0.4):
            f.box('oak_dark', np.array([x, 0.0, -0.15]), EYE, (0.08, 0.4, 0.24), long_axis=1)

    def _sacks(self, f: Frame, item: gl.Item, s: Stream) -> None:
        stood = [(-0.15, 0.0, -0.03), (0.17, 0.0, 0.0)] + ([(0.02, 0.4, -0.04)] if s.chance(0.5) else [])
        for k, (x, y, z) in enumerate(stood):
            tall, belly = s.child('h', k).uniform(0.34, 0.46), s.child('w', k).uniform(0.15, 0.18)
            prism(f, 'sack', (x, y, z), belly * 0.85, tall * 0.55, sides=11, radius_top=belly, cap=False)
            prism(f, 'sack', (x, y + tall * 0.55, z), belly, tall * 0.32, sides=11, radius_top=belly * 0.5)
            prism(f, 'sack', (x, y + tall * 0.87, z), 0.04, tall * 0.1, sides=7, radius_top=0.07)

    def _pots(self, f: Frame, item: gl.Item, s: Stream) -> None:
        for k, x in enumerate((-0.16, 0.14)):
            tall = s.child('h', k).uniform(0.18, 0.34)
            prism(f, 'clay_pot', (x, 0.0, 0.0), 0.09, tall, sides=8, radius_top=0.13)
            if s.child('g', k).chance(0.7):
                blob(f, 'leaf' if k else 'leaf_light', (x, tall + 0.1, 0.0), 0.13, squash=0.8)

    def _basket(self, f: Frame, item: gl.Item, s: Stream) -> None:
        prism(f, 'oak_weathered', (0.0, 0.0, 0.0), 0.13, 0.26, sides=10, radius_top=0.2, cap=False)
        for k in range(5):
            blob(f, s.child('c', k).choice(('loaf', 'flower_yellow', 'leaf_dark')), (s.child('x', k).uniform(-0.09, 0.09), 0.24, s.child('z', k).uniform(-0.09, 0.09)), 0.07)

    def _broom(self, f: Frame, item: gl.Item, s: Stream) -> None:
        beam(f, 'oak_weathered', np.array([0.0, 0.25, 0.02]), np.array([0.08, 1.45, -0.18]), 0.035, 0.035, np.array([0.0, 0.0, 1.0]), both_sides=True)
        for k in range(11):
            x, z = s.child('x', k).uniform(-0.13, 0.13), s.child('z', k).uniform(-0.05, 0.08)
            beam(f, 'sack', np.array([0.0, 0.3, 0.02]), np.array([x, 0.0, 0.02 + z]), 0.018, 0.018, np.array([0.0, 0.0, 1.0]), both_sides=True)

    def _ladder(self, f: Frame, item: gl.Item, s: Stream) -> None:
        for dx in (-0.2, 0.2):
            beam(f, 'oak_weathered', np.array([dx, 0.0, 0.12]), np.array([dx, 2.7, -0.2]), 0.06, 0.05, np.array([0.0, 0.0, 1.0]), both_sides=True)
        for k in range(1, 8):
            y, z = 0.34 * k, 0.12 - 0.32 * 0.34 * k / 2.7
            beam(f, 'oak_weathered', np.array([-0.2, y, z]), np.array([0.2, y, z]), 0.035, 0.035, UP, both_sides=True)

    def _herbs(self, f: Frame, item: gl.Item, s: Stream) -> None:
        for k, x in enumerate((-0.18, 0.0, 0.17)):
            beam(f, 'rope', np.array([x, item.y, 0.0]), np.array([x, item.y - 0.12, 0.0]), 0.012, 0.012, np.array([0.0, 0.0, 1.0]), both_sides=True)
            leaf = s.child('m', k).choice(('sack', 'leaf_dark', 'ivy'))
            for j in range(7):
                end = np.array([x + s.child('x', k, j).uniform(-0.09, 0.09), item.y - 0.12 - s.child('y', k, j).uniform(0.2, 0.34),
                                s.child('z', k, j).uniform(-0.04, 0.06)])
                beam(f, leaf, np.array([x, item.y - 0.12, 0.0]), end, 0.026, 0.012, np.array([0.0, 0.0, 1.0]), both_sides=True)

    def _string_of_onions(self, f: Frame, item: gl.Item, s: Stream) -> None:
        for k in range(6):
            blob(f, 'sack' if k % 3 else 'oak_red', (s.child('x', k).uniform(-0.04, 0.04), item.y - 0.075 * k, 0.0), 0.045)

    def _pot_hanging(self, f: Frame, item: gl.Item, s: Stream) -> None:
        hanging_pot(f, (0.0, item.y + 0.2, -0.16), (0.0, 0.0, 1.0), s)

    def _lantern_unlit(self, f: Frame, item: gl.Item, s: Stream) -> None:
        f.box('iron', np.array([-0.01, item.y - 0.02, -0.18]), EYE, (0.02, 0.02, 0.22))
        f.box('iron', np.array([-0.07, item.y - 0.26, -0.02]), EYE, (0.14, 0.22, 0.14))

    def _cloth(self, f: Frame, item: gl.Item, s: Stream) -> None:
        material = s.choice(('cloth_linen', 'cloth_russet', 'cloth_madder', 'cloth_woad'), (3.0, 2.0, 1.0, 1.0))
        width = s.uniform(0.45, 0.8)
        f.mesh.cloths.append(hanging_sheet(material, f.point((-width / 2.0, item.y, -0.1)), f.point((width / 2.0, item.y, -0.1)),
                                           s.uniform(0.5, 0.95), sag=0.06, seed=s.uniform(0.0, 9.0)))

    # -- fire -----------------------------------------------------------------------------------------

    def tongue(self, mesh: MeshBuilder, x: float, y: float, z: float, tall: float, wide: float, turn: float = 0.0,
               material: str = FLAME) -> None:
        """A flame's picture on three upright faces crossed about (x, y, z), ``tall`` by ``wide`` metres."""
        for k in range(3):
            a = turn + math.pi * k / 3.0
            across = np.array([math.cos(a), 0.0, math.sin(a)]) * wide / 2.0
            foot = np.array([x, y, z])
            mesh.quad(material, foot - across, foot + across, foot + across + UP * tall, foot - across + UP * tall,
                      uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])

    def flame(self, mesh: MeshBuilder, x: float, y: float, z: float, size: float) -> None:
        """A fire ``size`` metres tall at (x, y, z): a low core of glowing tongues, and the spot where its moving flame stands."""
        for k, (tall, wide) in enumerate(((0.4, 0.4), (0.3, 0.3))):
            self.tongue(mesh, x, y, z, tall * size, wide * size, k * 1.5, FLAME_CORE)
        self.spots.append(Spot('fire', (x, y, z), size))

    def torch(self, mesh: MeshBuilder, base: Sequence[float], outward: Sequence[float]) -> None:
        """A burning brand in an iron cresset on a wall at ``base``, leaning ``outward``."""
        b = np.asarray(base, dtype='f8')
        d = np.asarray(outward, dtype='f8')
        d /= np.linalg.norm(d)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
        head = b + d * 0.28 + UP * 0.35
        beam(frame, 'oak_dark', b - UP * 0.2, head, 0.07, 0.07, d, both_sides=True)
        beam(frame, 'iron', b + UP * 0.05, b + d * 0.2 + UP * 0.2, 0.05, 0.05, UP, both_sides=True)
        prism(frame, 'iron', tuple(head), 0.09, 0.09, sides=6, radius_top=0.11, cap=False)
        self.flame(mesh, float(head[0]), float(head[1]) + 0.05, float(head[2]), 0.6)

    def brazier(self, mesh: MeshBuilder, x: float, z: float) -> None:
        """An iron basket of fire on three legs."""
        y = self.land(x, z) + PAVING_LIFT + gl.ground_rise(x, z)
        frame = Frame(mesh, (x, y, z), 0.0, None, detail=0)
        for k in range(3):
            a = math.tau * k / 3.0
            beam(frame, 'iron', np.array([0.28 * math.cos(a), 0.0, 0.28 * math.sin(a)]), np.array([0.16 * math.cos(a), 0.62, 0.16 * math.sin(a)]),
                 0.045, 0.045, np.array([math.cos(a), 0.0, math.sin(a)]), both_sides=True)
        prism(frame, 'iron', (0.0, 0.6, 0.0), 0.2, 0.22, sides=8, radius_top=0.33, cap=False)
        prism(frame, 'ember', (0.0, 0.74, 0.0), 0.27, 0.03, sides=8)
        self.flame(mesh, x, y + 0.72, z, 0.75)

    # -- the paving -----------------------------------------------------------------------------------

    def paving(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float] | None = None, cell: float = PAVING_CELL) -> None:
        """The paved and trodden ground of the gate lane's quarter."""
        wall = gl.SLICE_GROUND
        x0, z0 = wall.min(axis=0) if bounds is None else bounds[:2]
        x1, z1 = wall.max(axis=0) if bounds is None else bounds[2:]
        xs = np.arange(x0, x1 + cell * 0.999, cell)
        zs = np.arange(z0, z1 + cell * 0.999, cell)
        gx, gz = np.meshgrid(xs, zs)
        heights = gl.street_height(self.site.hill, gx, gz) + PAVING_LIFT  # type: ignore[attr-defined]
        rise = np.array([[gl.ground_rise(x, z) for x in xs] for z in zs])
        heights = heights + rise
        dx = np.gradient(heights, cell, axis=1)
        dz = np.gradient(heights, cell, axis=0)
        normals = np.stack([-dx, np.ones_like(dx), -dz], axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        points = np.stack([gx, heights, gz], axis=2)
        cx, cz = (xs[:-1] + xs[1:]) / 2.0, (zs[:-1] + zs[1:]) / 2.0
        names: np.ndarray = np.full((len(cz), len(cx)), '', dtype=object)
        # the hill draws the ground of its own band, but for the street up it
        hidden = np.asarray(self.site.hill.in_band(*np.meshgrid(cx, cz)))  # type: ignore[attr-defined]
        for j, z in enumerate(cz):
            for i, x in enumerate(cx):
                if gl.in_street(x, z) or (not hidden[j, i] and gl.inside(wall, (x, z))):
                    names[j, i] = gl.ground_material(x, z)
        for name in sorted(set(names.ravel()) - {''}):
            scale = self.materials[name].scale
            mesh.surface(name, points, normals, np.stack([gx / scale, gz / scale], axis=2), cells=names == name)
        self._street_sides(mesh)

    def ring_paving(self, mesh: MeshBuilder, sector: str, cell: float = 0.8) -> None:
        """One quarter's ground round the hill: the ring lane, and the trodden earth between its houses out to the palisade."""
        wall = gl.village_polygon()
        low, high = wall.min(axis=0), wall.max(axis=0)
        xs, zs = np.arange(low[0], high[0] + cell, cell), np.arange(low[1], high[1] + cell, cell)
        gx, gz = np.meshgrid(xs, zs)
        hill = self.site.hill  # type: ignore[attr-defined]
        heights = np.asarray(hill.height(gx, gz)) + PAVING_LIFT
        dz, dx = np.gradient(heights, cell)
        normals = np.stack([-dx, np.ones_like(dx), -dz], axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        cx, cz = np.meshgrid((xs[:-1] + xs[1:]) / 2.0, (zs[:-1] + zs[1:]) / 2.0)
        lane = gl.ring_distance(cx, cz) < gl.RING_HALF + 0.4
        # the hill draws the ground of its own band, but for the lane round it
        wanted = lane | ~np.asarray(hill.in_band(cx, cz))
        wanted &= {'ring-north': cz < -42.0, 'ring-west': (cz >= -42.0) & (cx < 0.0), 'ring-east': (cz >= -42.0) & (cx >= 0.0)}[sector]
        names: np.ndarray = np.full(cx.shape, '', dtype=object)
        for j, i in zip(*np.nonzero(wanted)):
            x, z = float(cx[j, i]), float(cz[j, i])
            if gl.inside(wall, (x, z)) and not gl.inside(gl.SLICE_GROUND, (x, z)):
                names[j, i] = gl.ground_material(x, z)
        points = np.stack([gx, heights, gz], axis=2)
        for name in sorted(set(names.ravel()) - {''}):
            scale = self.materials[name].scale
            mesh.surface(name, points, normals, np.stack([gx / scale, gz / scale], axis=2), cells=names == name)

    def _street_sides(self, mesh: MeshBuilder) -> None:
        """A stone facing under each edge of the raised street, which shows where no house stands against it."""
        hill = self.site.hill  # type: ignore[attr-defined]
        size = self.materials['stone_rubble'].scale
        for side, line in gl.LINES.items():
            outward = -1.0 if side == 'west' else 1.0
            for a, b in zip(line, line[1:]):
                length = float(np.linalg.norm(b - a))
                if max(a[1], b[1]) > gl.APPROACH[0, 1] or length < 1e-6:
                    continue
                count = max(1, int(math.ceil(length / 0.8)))
                marks = a + (b - a) * np.linspace(0.0, 1.0, count + 1)[:, None]
                # the unit normal away from the street
                away = np.array([(b - a)[1], -(b - a)[0]]) / length
                if away[0] * outward < 0:
                    away = -away
                edge = marks + away * (gl.STREET_MARGIN - 0.25)
                open_at = [gl.mouth_near(*mark, gw.OPENING_GAP / 2.0 + 0.1) for mark in marks.tolist()]
                top = gl.street_height(hill, edge[:, 0], edge[:, 1]) + PAVING_LIFT
                beyond = marks + away * (gl.STREET_MARGIN + 0.6)
                foot = np.minimum(hill.bed_height(beyond[:, 0], beyond[:, 1]), top) - 0.2
                for i in range(count):
                    if open_at[i] or open_at[i + 1] or max(top[i] - foot[i], top[i + 1] - foot[i + 1]) < 0.35:
                        continue
                    p, q = edge[i], edge[i + 1]
                    corners = [np.array([p[0], foot[i], p[1]]), np.array([q[0], foot[i + 1], q[1]]),
                               np.array([q[0], top[i + 1], q[1]]), np.array([p[0], top[i], p[1]])]
                    uv = [(c[0] / size + c[2] / size, c[1] / size) for c in corners]
                    normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
                    if normal[0] * away[0] + normal[2] * away[1] < 0:
                        corners, uv = corners[::-1], uv[::-1]
                    mesh.quad('stone_rubble', *corners, uv=uv)

    def opening(self, mesh: MeshBuilder, opening: gw.Opening) -> None:
        """The arched passage of ``opening``: the room built over it between the two houses, and its stair down to the side street."""
        hill = self.site.hill  # type: ignore[attr-defined]
        mouth, out = gl.opening_mouth(opening)
        across = np.array((-out[1], out[0]))
        floor = gl.ground_height(hill, float(mouth[0]), float(mouth[1])) + PAVING_LIFT
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
        # over the higher side of the road's slope
        sides = [gl.ground_height(hill, *(mouth + across * s).tolist()) for s in (-1.2, 1.2)]
        lane_bridge(frame, mouth + out * 1.4, out, max(floor, *sides) + 3.0, Stream(self.plan.seed, 'opening', opening.id),
                    span=gw.OPENING_GAP + 0.3, length=2.4, height=2.1)
        axes = np.array([[across[0], 0.0, across[1]], [0.0, 1.0, 0.0], [-across[1], 0.0, across[0]]])
        for start, end, top in gl.stair_profile(hill, opening):
            near, far = mouth + out * start, mouth + out * end
            foot = min(float(hill.bed_height(*p)) for p in (near, far)) - 0.3
            corner = near - across * gw.OPENING_GAP / 2.0
            frame.box('flagstone', np.array([corner[0], foot, corner[1]]), axes, (gw.OPENING_GAP, top - foot, end - start))

    def old_road(self, mesh: MeshBuilder) -> None:
        """The empire's paved road showing through the lane: what is left of its great slabs, some missing, none quite level."""
        s = Stream(self.plan.seed, 'gatelane', 'old road')
        z, row = 93.0, 0
        while z < 153.0:
            length = s.child('len', row).uniform(0.7, 1.15)
            x = gl.old_road_x(z + length / 2.0) - 1.15
            for k in range(3):
                width = s.child('w', row, k).uniform(0.6, 0.95)
                middle = (x + width / 2.0, z + length / 2.0)
                half = gl.open_width(middle[1]) / 2.0
                centre = gl.centre_x(middle[1])
                if (centre is not None and not 101.0 < middle[1] < 115.0 and abs(middle[0] - centre) + width / 2.0 < half - 0.7
                        and s.child('there', row // 3, k).chance(0.6) and s.child('broken', row, k).chance(0.85)):
                    corners = []
                    for cx, cz in ((x, z), (x, z + length - 0.05), (x + width - 0.05, z + length - 0.05), (x + width - 0.05, z)):
                        lift = s.child('tilt', row, k, round(cx, 1), round(cz, 1)).uniform(-0.008, 0.016)
                        corners.append(np.array([cx, self.land(cx, cz) + PAVING_LIFT + gl.ground_rise(cx, cz) + 0.018 + lift, cz]))
                    scale = self.materials['old_slab'].scale
                    mesh.quad('old_slab', *corners, uv=[(c[0] / scale, c[2] / scale) for c in corners])
                x += width
            z += length
            row += 1

    # -- the yard, the gate and the wall -------------------------------------------------------------

    def yard(self, mesh: MeshBuilder) -> None:
        """The well on its steps, the shrine, the benches and the cart, the watch fire and the ropes of wards."""
        wx, wz = gl.WELL
        ground = self.land(wx, wz) + PAVING_LIFT
        frame = Frame(mesh, (0.0, ground, 0.0), 0.0, None, detail=0)
        for k, (radius, top) in enumerate(((2.1, 0.17), (1.55, 0.34))):
            prism(frame, 'stone_blocks' if k else 'flagstone', (wx, 0.0, wz), radius, top, sides=10)
        raised = Frame(mesh, (0.0, ground + 0.34, 0.0), 0.0, None, detail=0)
        well(raised, wx, wz, Stream(self.plan.seed, 'well'))
        bracket_lantern(raised, (wx - 1.15, 2.1, wz + 0.55), (-1.0, 0.0, 0.3), 0.3)
        self._shrine(mesh, -5.9, 103.4, ground)
        low = Frame(mesh, (0.0, ground, 0.0), 0.0, None, detail=0)
        cart(low, 4.8, 104.0, 1.2, Stream(self.plan.seed, 'cart'))
        self.brazier(mesh, -5.6, 110.6)
        s = Stream(self.plan.seed, 'wards')
        for k, (a, b) in enumerate((((-6.6, 5.0, 112.5), (6.9, 4.8, 104.0)), ((-7.0, 4.9, 104.5), (6.6, 5.2, 113.0)))):
            warding_line(low, np.array(a), np.array(b), s.child(k), sag=0.8, wards=14)

    def _shrine(self, mesh: MeshBuilder, x: float, z: float, ground: float) -> None:
        frame = Frame(mesh, (x, ground, z), math.pi / 2.0, None, detail=0)
        frame.box('stone_blocks', np.array([-0.6, 0.0, -0.3]), EYE, (1.2, 0.8, 0.6))
        for sx in (-0.55, 0.35):
            frame.box('stone_grey', np.array([sx, 0.8, -0.3]), EYE, (0.2, 1.1, 0.35))
        frame.box('roof_planks', np.array([-0.75, 1.9, -0.4]), EYE, (1.5, 0.12, 0.7))
        frame.box('oak_dark', np.array([-0.35, 0.8, -0.3]), EYE, (0.7, 0.9, 0.06))
        self._ward(frame, 0.0, 1.35, Stream(self.plan.seed, 'shrine'))
        s = Stream(self.plan.seed, 'candles')
        for k in range(11):
            cx, cz = -0.36 + 0.072 * k, s.child('z', k).uniform(-0.05, 0.2)
            tall = s.child('h', k).uniform(0.08, 0.22)
            prism(frame, 'wax', (cx, 0.8, cz), 0.022, tall, sides=6)
            lit = frame.point((cx, 0.8 + tall, cz))
            self.tongue(mesh, float(lit[0]), float(lit[1]), float(lit[2]), 0.07, 0.04)
        for k in range(4):
            blob(frame, s.child('f', k).choice(('flower_white', 'flower_yellow', 'leaf')), (-0.45 + 0.3 * k, 0.86, 0.22), 0.07)

    def lane_fixtures(self, mesh: MeshBuilder) -> None:
        """The torches and braziers along the lane, the room built across it, the washing strung over it and the bell by the gate."""
        for (wx, wz), (ox, oz) in gl.lane_torches(self.plan):
            self.torch(mesh, (wx + 0.03 * ox, self.land(wx, wz) + 2.1, wz + 0.03 * oz), (ox, 0.0, oz))
        # fires beside the way up, to the stronghold's gate
        for x, z in ((-4.9, 93.5), (11.6, 70.5), (3.4, 57.0)):
            self.brazier(mesh, x, z)
        self.brazier(mesh, -3.1, 153.6)
        self.brazier(mesh, 3.3, 153.4)
        s = Stream(self.plan.seed, 'lane')
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
        z = 141.5
        centre = gl.centre_x(z)
        assert centre is not None
        lane_bridge(frame, np.array([centre, z]), np.array([0.0, 1.0]), self.land(centre, z) + 3.0, s.child('bridge'),
                    span=gl.open_width(z) + 0.6, length=2.6, height=2.3)
        for k, z in enumerate((148.0, 128.0, 120.5)):
            centre = gl.centre_x(z)
            assert centre is not None
            self._washing(mesh, centre, z, gl.open_width(z) + 1.4, 6.0 + s.child('wy', k).uniform(-0.3, 0.6), s.child('wash', k))
        self._bell(mesh, 3.0, 149.2)

    def _washing(self, mesh: MeshBuilder, x: float, z: float, span: float, height: float, s: Stream) -> None:
        y = self.land(x, z) + height
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
        beam(frame, 'rope', np.array([x - span / 2.0, y, z]), np.array([x + span / 2.0, y, z + s.uniform(-0.5, 0.5)]), 0.015, 0.015, UP, both_sides=True)
        at, k = x - span / 2.0 + 0.6, 0
        while at < x + span / 2.0 - 0.9:
            width = s.child('w', k).uniform(0.35, 0.65)
            if s.child('hang', k).chance(0.7):
                material = s.child('m', k).choice(('cloth_linen', 'cloth_russet', 'cloth_madder', 'cloth_woad', 'cloth_weld'), (1.0, 3.0, 1.5, 1.5, 0.5))
                mesh.cloths.append(hanging_sheet(material, np.array([at, y - 0.02, z]), np.array([at + width, y - 0.02, z]),
                                                 s.child('d', k).uniform(0.4, 0.85), sag=0.07, seed=k * 1.7))
            at += width + 0.12
            k += 1

    def _bell(self, mesh: MeshBuilder, x: float, z: float) -> None:
        """The bell that is rung when something comes out of the wood."""
        frame = Frame(mesh, (x, self.land(x, z) + PAVING_LIFT, z), 0.0, None, detail=0)
        for dx in (-0.5, 0.5):
            beam(frame, 'oak_dark', np.array([dx, 0.0, 0.0]), np.array([dx * 0.8, 2.7, 0.0]), 0.14, 0.14, np.array([0.0, 0.0, 1.0]), both_sides=True)
        beam(frame, 'oak_dark', np.array([-0.55, 2.7, 0.0]), np.array([0.55, 2.7, 0.0]), 0.14, 0.14, UP, both_sides=True)
        prism(frame, 'bronze', (0.0, 2.08, 0.0), 0.26, 0.14, sides=10, radius_top=0.18, cap=False)
        prism(frame, 'bronze', (0.0, 2.22, 0.0), 0.18, 0.34, sides=10, radius_top=0.11, cap=True)
        beam(frame, 'rope', np.array([0.0, 2.1, 0.0]), np.array([0.06, 1.0, 0.1]), 0.02, 0.02, np.array([0.0, 0.0, 1.0]), both_sides=True)

    def watch_fires(self, mesh: MeshBuilder) -> None:
        """The fires the stronghold's watch keeps on its walls, which light the tower from below."""
        top = float(self.site.top)  # type: ignore[attr-defined]
        for x, up, z in WATCH_FIRES:
            frame = Frame(mesh, (x, top + up, z), 0.0, None, detail=0)
            prism(frame, 'iron', (0.0, 0.0, 0.0), 0.3, 0.45, sides=8, radius_top=0.45, cap=False)
            prism(frame, 'ember', (0.0, 0.38, 0.0), 0.38, 0.04, sides=8)
            self.flame(mesh, x, top + up + 0.42, z, 2.2 if up > 20.0 else 1.3)

    def wall(self, mesh: MeshBuilder, detail: int = 0) -> None:
        """The palisade, its watch towers with their fires, and the gate, its leaves standing open for whoever comes up the road."""
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
        towers = []
        for k, (a, b) in enumerate(zip(gl.WALL_LINE, gl.WALL_LINE[1:])):
            if abs(a[0]) <= gl.GATE_HALF and abs(b[0]) <= gl.GATE_HALF:
                continue  # the gate-house stands here
            palisade_run(frame, a, b, self.land(*a), self.land(*b), height=4.4, stream=Stream(self.plan.seed, 'wall', k))
        for k, (x, z) in enumerate(gl.TOWERS):
            towers.append((x, z))
            palisade_tower(frame, x, z, self.land(x, z), stream=Stream(self.plan.seed, 'tower', k), height=6.6)
        gate = self.land(0.0, gl.GATE_Z)
        palisade_gate(frame, 0.0, gl.GATE_Z, gate, np.array([0.0, -1.0]), Stream(self.plan.seed, 'gate'), open_leaves=math.pi / 2)
        for x in (-2.55, 2.55):
            self.torch(mesh, (x, gate + 2.5, gl.GATE_Z - GATE_TOWER / 2.0 - 0.03), (0.0, 0.0, -1.0))
        for x, z in towers:
            self.flame(mesh, x + 1.0, self.land(x, z) + 5.2, z - 1.0, 0.5)
