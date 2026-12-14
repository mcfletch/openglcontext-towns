"""The hero town's layout as plain data: the site, the village, the road, the tree clumps, the fields and the small features.

Nothing here builds a mesh and nothing here draws a building. A layout says where each building stands, which way it faces, what it is
(``house``, ``smithy``, ``bakery`` or ``barn``) and how well off its owner is; the generator turns each into a house, so a changed
generator changes the buildings and leaves this layout as it is.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.enclosure import offset_outline
from openglcontext_towns.farmland import FieldMap, Parcel, allocate_parcels, field_paths
from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.clumps import Clump, clump_centres, make_clumps
from openglcontext_towns.herotown.network import rim_point
from openglcontext_towns.herotown.site import GATE, PALISADE_CENTRE, ROAD_Z, WELL, Site, make_site
from openglcontext_towns.herotown.village import (
    Lane,
    Pen,
    Slot,
    Yard,
    assign_roles,
    open_ground,
    pens_of,
    place_slots,
    place_yards,
    village_lanes,
)
from openglcontext_towns.plan import Feature, Road, TownPlan, World
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside import WAYSIDE

__all__ = ['HeroLayout', 'Placement', 'build_layout', 'feature_kinds', 'FIELD_REACH', 'LAND_RADIUS']

Array = np.ndarray

#: How far the fields reach beyond the palisade, metres.
FIELD_REACH = 400.0
#: The radius of the land that is built, from the middle of the palisade, metres.
LAND_RADIUS = 540.0
#: Fields start this far from the palisade's middle at the least: the palisade's reach plus the common ground outside the gate.
FIELD_START = 150.0
#: How far a clump stands from the palisade, the road and a field's inside, metres.
CLUMP_CLEAR = 26.0
#: The common ground outside the palisade that neither clumps nor fields take, metres.
COMMON_GROUND = 26.0


@dataclass(frozen=True)
class Placement:
    """A small feature: the wayside piece ``kind`` at (x, z) turned ``yaw`` radians."""

    kind: str
    x: float
    z: float
    yaw: float


@dataclass(frozen=True)
class HeroLayout:
    """Everything that stands in the hero town and where."""

    site: Site
    lanes: tuple[Lane, ...]
    slots: tuple[Slot, ...]
    pens: tuple[Pen, ...]
    road: Array
    tracks: tuple[Array, ...]
    clumps: tuple[Clump, ...]
    parcels: tuple[Parcel, ...]
    paths: tuple[Array, ...]
    features: tuple[Placement, ...]
    seed: int

    @property
    def buildings(self) -> tuple[Slot, ...]:
        """The slots that are buildings (not pens)."""
        return tuple(s for s in self.slots if s.role != 'pen')

    def fields(self) -> FieldMap:
        return FieldMap(self.parcels, self.seed)

    def to_plan(self, *, style: str = 'fantasy') -> TownPlan:
        """The town plan of this layout: a ``fantasy`` town with no stone wall, a well, an inn at the hilltop and the lanes as roads."""
        world = World(seed=self.seed, style=style, centre=PALISADE_CENTRE, radius=LAND_RADIUS * 0.95, walls=False, reflections=False,
                      density=1.0, designs=6, max_slope=1.2)
        plan = TownPlan(world=world)
        plan = plan.with_feature(Feature('well', 'well', WELL, (4.0, 4.0)))
        plan = plan.with_feature(Feature('wyverns-nest', 'inn', (0.0, 0.0), (48.0, 76.0), 0.0, "The Wyvern's Nest"))
        for lane in self.lanes:
            plan = plan.with_road(Road(lane.id, tuple((float(x), float(z)) for x, z in lane.points), lane.kind))
        return plan


def _road_line() -> Array:
    """The road that passes the gate: east and west across the land at about ROAD_Z, winding over the hills."""
    x = np.arange(-LAND_RADIUS - 80.0, LAND_RADIUS + 81.0, 20.0)
    z = ROAD_Z + 11.0 * np.sin(x / 140.0) + 5.0 * np.sin(x / 53.0 + 1.3) * np.abs(np.sin(x / 400.0))
    return np.stack([x, z], axis=1)


def _tracks(road: Array) -> tuple[Array, ...]:
    """Two cart tracks leaving the road for the north, one each side, so the road has crossings."""
    out = []
    for x0, drift in ((-240.0, 40.0), (255.0, -45.0)):
        z0 = float(np.interp(x0, road[:, 0], road[:, 1]))
        zs = np.linspace(z0, -LAND_RADIUS + 40.0, 28)
        t = (z0 - zs) / (z0 - zs[-1])
        xs = x0 + drift * t + 14.0 * np.sin(t * 7.0)
        out.append(np.stack([xs, zs], axis=1))
    return tuple(out)


def _feature_sites(layout_seed: int, site: Site, slots: Sequence[Slot], pens: Sequence[Pen], road: Array, tracks: Sequence[Array],
                   clumps: Sequence[Clump], parcels: Sequence[Parcel], yards: Sequence[Yard] = ()) -> list[Placement]:
    """One or more of each wayside piece, set where its siting says: at the crossings, along the road, at the gate, in the fields, in the yards,
    in the village, at a wood's edge, at the cliff's foot and below the tavern."""
    def yaw_of(s: Stream) -> float:
        return s.uniform(0.0, math.tau)

    out: list[Placement] = []
    stream = Stream(layout_seed, 'features')
    # crossroads: where each track leaves the road
    for k, track in enumerate(tracks):
        x, z = float(track[0][0]), float(track[0][1])
        out.append(Placement(('signpost', 'wayside_cross')[k % 2], x + 4.5, z - 4.5, math.pi * 0.25))
    out.append(Placement('gibbet_empty', float(tracks[0][0][0]) - 9.0, float(tracks[0][0][1]) - 9.0, 0.6))
    # at the gate: the posts either side of the way in and the ruts before it
    out.append(Placement('gatepost_eagle', GATE[0], GATE[1] + 7.0, 0.0))
    out.append(Placement('rut_puddles', GATE[0] + 9.0, GATE[1] + 8.0, 0.0))
    # along the road: milestones every so far, a shrine and a bit of the old imperial paving
    out.append(Placement('imperial_milestone', 92.0, float(np.interp(92.0, road[:, 0], road[:, 1])) - 5.0, math.pi / 2))
    out.append(Placement('imperial_milestone', -160.0, float(np.interp(-160.0, road[:, 0], road[:, 1])) - 5.0, math.pi / 2))
    out.append(Placement('shrine_niche', -310.0, float(np.interp(-310.0, road[:, 0], road[:, 1])) - 5.5, math.pi))
    out.append(Placement('paved_road_fragment', 330.0, float(np.interp(330.0, road[:, 0], road[:, 1])), 0.0))
    # the tavern's story: bones at the foot of the north cliff, cairns where the stone falls
    hill = site.hill
    foot = [rim_point(hill, bearing, offset) for bearing, offset in ((178.0, 15.5), (-146.0, 17.0), (152.0, 16.0), (-95.0, 15.5))]
    for name, point, yaw in zip(('wyvern_bones', 'grave_markers', 'stone_cairn', 'stone_cairn'), foot, (0.4, 0.2, 1.0, 0.3)):
        out.append(Placement(name, float(point[0]), float(point[1]), yaw))
    # the village: a dovecote, a trough and pump, a swing by the plaza, each on the free ground nearest where it belongs
    taken = [s.polygon for s in slots] + [y.outline for y in yards]
    for name, (x, z), half, yaw in (('trough_and_pump', (17.0, 114.0), 1.6, math.pi / 2), ('swing', (26.0, 100.0), 2.4, 0.0),
                                   ('dovecote', (-24.0, 120.0), 2.2, 0.0)):
        spot = open_ground(site, site.lanes, taken, (x, z), half)
        if spot is not None:
            taken.append(np.array([[spot[0] - half, spot[1] - half], [spot[0] + half, spot[1] - half], [spot[0] + half, spot[1] + half],
                                   [spot[0] - half, spot[1] + half]]))
            out.append(Placement(name, spot[0], spot[1], yaw))
    # the yards: sheds, coops and gardens behind the houses
    out.extend(Placement(y.kind, y.x, y.z, y.yaw) for y in yards)
    # the fields: one of each piece in a parcel of its own, at the headland
    field_kinds = ['scarecrow', 'hay_wagon', 'hay_rick', 'well_head_field', 'plough', 'harrow', 'shepherds_hut', 'boundary_hedgerow_gap',
                   'leaning_barn_ruin', 'standing_stone', 'scarecrow', 'hay_rick']
    order = sorted(range(len(parcels)), key=lambda i: stream.child('parcel-order', i).uniform())
    flat = {'plough', 'harrow'}
    for k, name in enumerate(field_kinds):
        for i in order[k * 3:k * 3 + 12]:
            p = parcels[i]
            if (p.crop in ('ploughed', 'pasture', 'meadow', 'fallow', 'stubble')) != (name in flat | {'shepherds_hut', 'standing_stone'}) and name in flat:
                continue
            c = p.polygon.mean(axis=0)
            out.append(Placement(name, float(c[0]), float(c[1]), yaw_of(stream.child('yaw', k))))
            break
    # a wood's edge: the pieces that belong where the trees begin
    for k, name in enumerate(('charcoal_clamp', 'fox_den', 'hunters_hide')):
        c = clumps[(k * 7 + 3) % len(clumps)]
        a = stream.child('edge', k).uniform(0.0, math.tau)
        out.append(Placement(name, c.x + math.cos(a) * (c.radius + 4.0), c.z + math.sin(a) * (c.radius + 4.0), a + math.pi))
    return out


def build_layout(seed: int = 7) -> HeroLayout:
    """The layout for ``seed``: the same seed gives the same land, village, road, clumps, fields and features."""
    site = make_site(seed)
    lanes = village_lanes(site)
    slots = assign_roles(place_slots(site, lanes, seed), site, seed)
    yards = place_yards(site, lanes, slots, seed)
    site = site.fitted([s.polygon for s in slots], [y.outline for y in yards])
    pens = pens_of(slots, seed)
    road = _road_line()
    tracks = _tracks(road)
    centre = np.array(PALISADE_CENTRE)
    ring_wide = offset_outline(np.array(site.ring), COMMON_GROUND)

    def slope_ok(x: Array, z: Array, limit: float) -> Array:
        h = site.terrain.height
        gx = (h(x + 2.0, z) - h(x - 2.0, z)) / 4.0
        gz = (h(x, z + 2.0) - h(x, z - 2.0)) / 4.0
        return np.hypot(gx, gz) < limit

    def clump_ground(x: Array, z: Array) -> Array:
        pts = np.stack([x, z], axis=1)
        ok = np.hypot(x - centre[0], z - centre[1]) < LAND_RADIUS
        ok &= ~points_in_polygon(pts, ring_wide)
        ok &= site.hill_distance(x, z) > 90.0
        ok &= distance_to_polyline(pts, road) > 18.0
        for track in tracks:
            ok &= distance_to_polyline(pts, track) > 14.0
        ok &= slope_ok(x, z, 0.30)
        return ok

    centres = clump_centres((-LAND_RADIUS, centre[1] - LAND_RADIUS, LAND_RADIUS, centre[1] + LAND_RADIUS), clump_ground, seed=seed, spacing=96.0, max_gap=130.0)
    clumps = make_clumps(centres, seed=seed)
    taken = [(c.x, c.z, c.radius + 6.0) for c in clumps]

    def field_ground(x: Array, z: Array) -> Array:
        ok = site.hill_distance(x, z) > 70.0
        ok &= slope_ok(x, z, 0.28)
        for cx, cz, r in taken:
            ok &= np.hypot(x - cx, z - cz) > r
        return ok

    parcels = allocate_parcels(centre, FIELD_START, 528.0, seed=seed, allowed=field_ground,
                               keep_out=[ring_wide], roads=[road, *tracks], height=site.terrain.height)
    paths = field_paths(parcels, centre, (GATE[0], GATE[1] + 13.0), seed=seed, sectors=12)
    features = _feature_sites(seed, site, slots, pens, road, tracks, clumps, parcels, yards)
    return HeroLayout(site, tuple(lanes), tuple(slots), tuple(pens), road, tracks, tuple(clumps), tuple(parcels), tuple(paths), tuple(features), seed)


def feature_kinds(layout: HeroLayout) -> set[str]:
    """The distinct wayside pieces the layout places."""
    return {p.kind for p in layout.features if p.kind in WAYSIDE}
