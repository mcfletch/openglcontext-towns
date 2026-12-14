"""Where everything in the close stands: the wall and its gates, the paths, the garth, the kitchen garden and the poultry yard.

The plan is data and rules. Positions are in the church's frame (see :mod:`openglcontext_towns.heroes.cathedral.site`): +z toward the plaza, +x
toward the nunnery, metres, the ground at y = 0. Each model's footprint is its size in
:data:`~openglcontext_towns.heroes.cathedral.yard_sizes.YARD_SIZES`, so what the plan keeps clear is what the model occupies.

The wall closes the close on the plaza side, the east and the south, and returns along the north side from the end of the church's aisle to
the south wall. The gate stands in the plaza side at the site's gate; a postern in the east wall leads out to the fields. The paths run from
the gate along the forecourt to the range's north door and on along the east side of the range to the poultry yard, and from the forecourt
through the garth to the cross walk; the kitchen garden's paths run from the cross walk and from the range's covered walk. The fountain
stands where the garth's two paths cross, the apple tree in the quarter of the garth beside the church, and the kitchen garden's beds fill the
four quarters its paths make. In the poultry yard the hen house stands in a run fenced with laths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

from openglcontext_towns.heroes.cathedral.site import Rect, SitePlan
from openglcontext_towns.heroes.cathedral.yard_runs import MAX_STRETCH, Placed, pick_name, run_pieces
from openglcontext_towns.heroes.cathedral.yard_sizes import GATE_REACH, WALL_THICK, YARD_SIZES
from openglcontext_towns.rng import Stream, hash_u64

__all__ = ['YardPlan', 'PathRun', 'Spot', 'Bed', 'Fence', 'GAP', 'footprint', 'BED_KINDS', 'WALL_BAY', 'MAX_STRETCH']

#: The clear space kept between two things of the close, metres.
GAP = 0.15
#: The narrowest path.
MIN_PATH = 1.0
#: The nominal length of a bay of the wall and of a section of fence.
WALL_BAY = 3.0
FENCE_BAY = 2.0

#: The wall's bay models, taken in a fixed shuffle.
WALL_BAYS = ('yard_wall_bay_a', 'yard_wall_bay_a', 'yard_wall_bay_b', 'yard_wall_bay_a', 'yard_wall_bay_c', 'yard_wall_bay_a', 'yard_wall_bay_a')
#: The crops of the kitchen garden, one model of bed for each.
BED_KINDS = ('cabbage', 'leek', 'beans', 'herbs', 'roots', 'soil')


@dataclass(frozen=True)
class PathRun:
    """A path of ``width`` metres along a polyline of ``(x, z)`` points whose segments run along an axis, with its ``surface`` material."""

    name: str
    points: tuple[tuple[float, float], ...]
    width: float
    surface: str = 'gravel'

    def rects(self) -> list[Rect]:
        """One rectangle for each segment, running half a width beyond the ends so that joined segments overlap."""
        half = self.width / 2.0
        out = []
        for (x0, z0), (x1, z1) in zip(self.points, self.points[1:], strict=False):
            out.append(Rect(min(x0, x1) - half, max(x0, x1) + half, max(z0, z1) + half, min(z0, z1) - half))
        return out

    def distance(self, x: float, z: float) -> float:
        """The distance from ``(x, z)`` to the path's centre line."""
        best = math.inf
        for (x0, z0), (x1, z1) in zip(self.points, self.points[1:], strict=False):
            dx, dz = x1 - x0, z1 - z0
            length = dx * dx + dz * dz
            t = max(0.0, min(1.0, ((x - x0) * dx + (z - z0) * dz) / length)) if length else 0.0
            best = min(best, math.hypot(x - x0 - t * dx, z - z0 - t * dz))
        return best

    def touches(self, other: PathRun) -> bool:
        """Whether the two paths overlap where they end or cross."""
        return any(a.overlaps(b) for a in self.rects() for b in other.rects())

    def contains(self, x: float, z: float) -> bool:
        """Whether ``(x, z)`` lies on the path's surface."""
        return any(r.contains(x, z) for r in self.rects())


@dataclass(frozen=True)
class Spot:
    """One model of the close: its name, where its origin stands, its turn about +y, the area it stands in and what a game reads of it."""

    name: str
    x: float
    z: float
    yaw: float = 0.0
    zone: str = ''
    prop: str = ''
    y: float = 0.0
    extras: tuple[tuple[str, object], ...] = ()
    #: Standing on a path or against a wall is intended: the spot is exempt from keeping clear of paths.
    on_path: bool = False

    @property
    def size(self) -> tuple[float, float, float]:
        """The model's width, height and depth."""
        return YARD_SIZES[self.name]

    def node_extras(self) -> tuple[tuple[str, object], ...]:
        """The extras of the node: the prop's name first, then the spot's own."""
        return ((('prop', self.prop),) if self.prop else ()) + self.extras


@dataclass(frozen=True)
class Bed(Spot):
    """A vegetable bed: a spot that grows ``crop``."""

    crop: str = ''


@dataclass(frozen=True)
class Fence:
    """A run of lath fence from ``a`` to ``b``, with a gate at each distance of ``gates`` along it."""

    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    gates: tuple[float, ...] = ()
    zone: str = ''

    def pieces(self) -> list[Placed]:
        """The sections and the gates, each placed at its middle and stretched to fit."""
        width = YARD_SIZES['yard_fence_gate'][0]
        openings = [(s, width, 'yard_fence_gate') for s in self.gates]
        return run_pieces(self.a, self.b, lambda k: 'yard_fence_lath', FENCE_BAY, openings=openings)


def footprint(x: float, z: float, yaw: float, size: tuple[float, float, float]) -> Rect:
    """The axis-aligned rectangle that holds a model of ``size`` (width, height, depth) at ``(x, z)`` turned ``yaw``."""
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    half_x = (size[0] * c + size[2] * s) / 2.0
    half_z = (size[0] * s + size[2] * c) / 2.0
    return Rect(x - half_x, x + half_x, z + half_z, z - half_z)


def spot_rect(spot: Spot) -> Rect:
    """The footprint of ``spot``."""
    return footprint(spot.x, spot.z, spot.yaw, spot.size)


@dataclass(frozen=True)
class YardPlan:
    """Everything in the close, laid out on the site's rectangles."""

    site: SitePlan = field(default_factory=SitePlan)
    seed: int = 7
    #: Width of the paths: the forecourt's way, the garth's, the garden's and the poultry yard's.
    forecourt_width: float = 2.0
    garth_path: float = 1.4
    garden_path: float = 1.2
    poultry_path: float = 1.4

    # ------------------------------------------------------------------ the wall

    @property
    def wall_corners(self) -> dict[str, tuple[float, float]]:
        """The centre line of the wall at its four corners: plaza-east, east-south, south-north and the return's end at the church."""
        close = self.site.close
        half = WALL_THICK / 2.0
        return {
            'plaza_east': (close.x1 + half, close.z0 + half),
            'south_east': (close.x1 + half, close.z1 - half),
            'south_north': (close.x0 - half, close.z1 - half),
            'return_end': (close.x0 - half, self.site.church.aisle_end),
        }

    @property
    def postern(self) -> tuple[float, float]:
        """The ``(x, z)`` of the postern in the east wall."""
        return (self.site.close.x1 + WALL_THICK / 2.0, -29.0)

    @cached_property
    def wall(self) -> list[Placed]:
        """Every piece of the wall: bays, piers, the gate and the postern, going from the church round by the plaza, the east and the south sides."""
        corner = self.wall_corners
        close = self.site.close

        def bay(k: int) -> str:
            return pick_name(WALL_BAYS, self.seed, 'bay', k)

        gate_s = self.site.gate_x - close.x0
        plaza_start = (close.x0, corner['plaza_east'][1])
        plaza_len = corner['plaza_east'][0] - plaza_start[0]
        pieces = run_pieces(plaza_start, corner['plaza_east'], bay, WALL_BAY, openings=[(gate_s, 2.0 * GATE_REACH['yard_gate'], 'yard_gate')], pier='yard_wall_pier', first=0)
        assert plaza_len > gate_s
        post_s = corner['plaza_east'][1] - self.postern[1]
        pieces += run_pieces(corner['plaza_east'], corner['south_east'], bay, WALL_BAY, openings=[(post_s, 2.0 * GATE_REACH['yard_wall_postern'], 'yard_wall_postern')],
                             pier='yard_wall_pier', first=20)
        pieces += run_pieces(corner['south_east'], corner['south_north'], bay, WALL_BAY, pier='yard_wall_pier', first=40)
        pieces += run_pieces(corner['south_north'], corner['return_end'], bay, WALL_BAY, pier='yard_wall_pier', first=60)
        for name in ('plaza_east', 'south_east', 'south_north', 'return_end'):
            x, z = corner[name]
            pieces.append(Placed('yard_wall_pier', x, z, 0.0))
        return pieces

    @property
    def gate(self) -> Placed:
        """The gate's placement: its centre on the wall's centre line at the site's gate."""
        return next(p for p in self.wall if p.name == 'yard_gate')

    # ------------------------------------------------------------------ the paths

    @cached_property
    def paths(self) -> list[PathRun]:
        """The paths, each joined to another where it ends."""
        site, close = self.site, self.site.close
        gate_x, door_x = site.gate_x, site.door_x
        walk_z = close.z0 - 2.25
        poultry_x = site.range.x1 + 3.0
        garth_mid = self.fountain[1]
        court = self.fountain_court
        garden = site.kitchen_garden
        garden_gate_z = garden.z0
        garden_mid = (garden.z0 + garden.z1) / 2.0
        run = self.run_rect
        return [
            PathRun('gate_walk', ((gate_x, close.z0 - self.forecourt_width / 2.0), (gate_x, walk_z), (poultry_x, walk_z)), self.forecourt_width, 'flags'),
            PathRun('door_walk', ((door_x, walk_z), (door_x, site.range.z0 + 0.8)), 1.6, 'flags'),
            PathRun('garth_axis', ((gate_x, walk_z), (gate_x, garth_mid + court)), self.garth_path),
            PathRun('garth_axis_south', ((gate_x, garth_mid - court), (gate_x, site.cross_walk.z0)), self.garth_path),
            PathRun('garth_cross', ((site.garth.x0 + 0.9, garth_mid), (gate_x - court, garth_mid)), self.garth_path),
            PathRun('garth_cross_east', ((gate_x + court, garth_mid), (site.garth.x1, garth_mid)), self.garth_path),
            PathRun('fountain_court', ((gate_x, garth_mid), (gate_x, garth_mid)), 2.0 * court, 'flags'),
            PathRun('garden_axis', ((gate_x, garden_gate_z), (gate_x, garden.z1 + 0.9)), self.garden_path),
            PathRun('garden_cross', ((garden.x0 + 0.9, garden_mid), (garden.x1, garden_mid)), self.garden_path),
            PathRun('poultry_walk', ((poultry_x, walk_z), (poultry_x, -48.0)), self.poultry_path),
            PathRun('run_walk', ((poultry_x, run.centre[1]), (run.x0, run.centre[1])), self.garden_path),
            PathRun('woodyard_walk', ((poultry_x, -19.5), (site.poultry_yard.x1 - 4.0, -19.5)), self.garden_path),
            PathRun('postern_walk', ((poultry_x, self.postern[1]), (site.close.x1 - self.poultry_path / 2.0, self.postern[1])), self.poultry_path),
        ]

    @property
    def walks(self) -> list[PathRun]:
        """The covered walks as centre lines: the cross walk from the church door and the walk along the range."""
        cross, front = self.site.cross_walk, self.site.walk
        return [PathRun('cross_walk', ((cross.x0, cross.centre[1]), (cross.x1, cross.centre[1])), cross.depth, 'flags'),
                PathRun('front_walk', ((front.centre[0], front.z0), (front.centre[0], front.z1)), front.width, 'flags')]

    @property
    def fountain(self) -> tuple[float, float]:
        """The fountain's centre: where the garth's axis and its cross path meet, a third of the way down the garth."""
        garth = self.site.garth
        return (self.site.gate_x, garth.z0 - 0.4 * garth.depth)

    @property
    def fountain_court(self) -> float:
        """The radius of the paved ring round the fountain."""
        return 2.1

    # ------------------------------------------------------------------ the poultry yard

    @property
    def run_rect(self) -> Rect:
        """The hen run's fence line, centre of its posts."""
        poultry = self.site.poultry_yard
        x0 = poultry.x0 + 4.0
        return Rect(x0, x0 + 8.0, -33.0, -41.2)

    @property
    def fences(self) -> list[Fence]:
        """The lath fences: the hen run on four sides with its gate in the west side, and the kitchen garden's four sides with a gate on the cross walk and one at the range's walk."""
        run, garden = self.run_rect, self.site.kitchen_garden
        gx = (garden.x0 + 0.4, garden.x1 - 0.3)
        gz = (garden.z0 - 0.35, garden.z1 + 0.35)
        run_mid = run.depth / 2.0
        return [
            Fence('run_north', (run.x0, run.z0), (run.x1, run.z0), zone='poultry_yard'),
            Fence('run_east', (run.x1, run.z0), (run.x1, run.z1), zone='poultry_yard'),
            Fence('run_south', (run.x1, run.z1), (run.x0, run.z1), zone='poultry_yard'),
            Fence('run_west', (run.x0, run.z1), (run.x0, run.z0), gates=(run_mid,), zone='poultry_yard'),
            Fence('garden_north', (gx[0], gz[0]), (gx[1], gz[0]), gates=(self.site.gate_x - gx[0],), zone='kitchen_garden'),
            Fence('garden_west', (gx[0], gz[0]), (gx[0], gz[1]), zone='kitchen_garden'),
            Fence('garden_south', (gx[0], gz[1]), (gx[1], gz[1]), zone='kitchen_garden'),
            Fence('garden_east', (gx[1], gz[0]), (gx[1], gz[1]), gates=(gz[0] - self.garden_cross_z,), zone='kitchen_garden'),
        ]

    @property
    def garden_cross_z(self) -> float:
        """The ``z`` of the kitchen garden's cross path."""
        return next(p for p in self.paths if p.name == 'garden_cross').points[0][1]

    # ------------------------------------------------------------------ the zones

    @property
    def zones(self) -> dict[str, Rect]:
        """The areas things are placed in, by name."""
        site = self.site
        garden = site.kitchen_garden
        return {
            'forecourt': site.forecourt,
            'garth': site.garth,
            'kitchen_garden': Rect(garden.x0, garden.x1, garden.z0 - 0.1, garden.z1),
            'poultry_yard': site.poultry_yard,
            'range_east': Rect(site.range.x1, site.range.x1 + 1.0, site.range.z0, site.range.z1),
            'run': self.run_rect,
        }

    # ------------------------------------------------------------------ the edging

    @cached_property
    def edging(self) -> list[Rect]:
        """The stone kerbs along both sides of the garth's paths, each a strip a hand thick, broken where another path crosses and cut at the garth's edge."""
        garth = self.site.garth
        blockers = [(p.name, r) for p in (*self.paths, *self.walks) for r in p.rects()]
        out: list[Rect] = []
        thick = 0.1
        for path in self.paths:
            if not path.name.startswith('garth_'):
                continue
            for (x0, z0), (x1, z1) in zip(path.points, path.points[1:], strict=False):
                half = path.width / 2.0
                along_x = abs(x1 - x0) > abs(z1 - z0)
                lo, hi = (min(x0, x1), max(x0, x1)) if along_x else (min(z0, z1), max(z0, z1))
                for side in (-1.0, 1.0):
                    line = (z0 if along_x else x0) + side * half
                    spans = [(lo, hi)]
                    for name, rect in blockers:
                        if name == path.name:
                            continue
                        across = (rect.z1, rect.z0) if along_x else (rect.x0, rect.x1)
                        if not across[0] + 0.01 < line < across[1] - 0.01:
                            continue
                        cut = (rect.x0, rect.x1) if along_x else (rect.z1, rect.z0)
                        spans = [piece for a, b in spans for piece in ((a, min(b, cut[0])), (max(a, cut[1]), b)) if piece[1] - piece[0] > 0.0]
                    for a, b in spans:
                        a, b = (max(a, garth.x0), min(b, garth.x1)) if along_x else (max(a, garth.z1), min(b, garth.z0))
                        if b - a < 0.25:
                            continue
                        near, far = (line, line + side * thick) if side > 0 else (line - thick, line)
                        out.append(Rect(a, b, far, near) if along_x else Rect(near, far, b, a))
        return out

    # ------------------------------------------------------------------ the beds

    @cached_property
    def beds(self) -> list[Bed]:
        """The kitchen garden's beds: two rows of three in each quarter the paths leave, two columns in the south-east quarter, whose east end is the working corner.

        The crops are dealt out in a fixed shuffle, so every kind grows in more than one quarter.
        """
        garden = self.site.kitchen_garden
        axis = next(p for p in self.paths if p.name == 'garden_axis').points[0][0]
        cross = self.garden_cross_z
        half = self.garden_path / 2.0
        width, length, gap = YARD_SIZES['yard_bed_cabbage'][0], YARD_SIZES['yard_bed_cabbage'][2], 0.36
        west = (garden.x0 + 0.9, axis - half - 0.3)
        east = (axis + half + 0.3, garden.x1 - 0.9)
        north_top, south_top = garden.z0 - 0.9, cross - half - 0.3
        slots: list[tuple[float, float]] = []
        for (x0, x1), top, columns in ((west, north_top, 3), (east, north_top, 3), (west, south_top, 3), (east, south_top, 2)):
            used = columns * width + (columns - 1) * gap
            start = x0 + ((x1 - x0) - used) / 2.0 if columns == 3 else x0
            for row in range(2):
                for col in range(columns):
                    slots.append((start + width / 2.0 + col * (width + gap), top - length / 2.0 - row * (length + gap)))
        order = sorted(range(len(slots)), key=lambda k: hash_u64(self.seed, 'bed', k))
        kinds = {slot: BED_KINDS[rank % len(BED_KINDS)] for rank, slot in enumerate(order)}
        return [Bed('yard_bed_' + kinds[k], x, z, 0.0, 'kitchen_garden', 'vegetable_bed', crop=kinds[k], extras=(('crop', kinds[k]),)) for k, (x, z) in enumerate(slots)]

    # ------------------------------------------------------------------ the other models

    @property
    def tree(self) -> Spot:
        """The apple tree: in the quarter of the garth beside the church, its crown clear of the buttresses and of the paths."""
        garth = self.site.garth
        return Spot('yard_tree_apple', self.site.church.buttress_x + 3.2, garth.z1 + 6.7, 0.0, 'garth', 'apple_tree', extras=(('fruit', 'apple'),))

    @cached_property
    def spots(self) -> list[Spot]:
        """Every model that stands alone, except the beds, the hens and the lengths of wall and fence."""
        site = self.site
        fx, fz = self.fountain
        garden = site.kitchen_garden
        poultry = site.poultry_yard
        run = self.run_rect
        east = site.range.x1
        diag = self.fountain_court + 1.0
        out = [
            self.tree,
            Spot('yard_fountain', fx, fz, 0.0, 'garth', 'fountain', extras=(('water', True),), on_path=True),
            Spot('yard_bench_stone', fx - diag, fz + diag, math.radians(-45.0), 'garth', 'bench', extras=(('seat', True),)),
            Spot('yard_bench_stone', fx + diag, fz - diag, math.radians(135.0), 'garth', 'bench', extras=(('seat', True),)),
            Spot('yard_bench_stone', 13.6, site.close.z0 - 1.1, 0.0, 'forecourt', 'bench', extras=(('seat', True),)),
            Spot('yard_watering_can', 22.9, -45.0, 0.6, 'kitchen_garden', 'watering_can'),
            Spot('yard_wheelbarrow', 23.2, -47.4, math.radians(100.0), 'kitchen_garden', 'wheelbarrow'),
            Spot('yard_skep_stand', 23.3, -43.3, math.pi / 2.0, 'kitchen_garden', 'beehives', extras=(('bees', True),)),
            Spot('yard_cane_teepee', 23.3, garden.z1 + 1.0, 0.0, 'kitchen_garden', 'cane_teepee'),
            Spot('yard_rain_barrel', east + 0.44, -14.0, math.pi / 2.0, 'range_east', 'rain_barrel', extras=(('water', True),)),
            Spot('yard_rain_barrel', east + 0.44, -33.0, math.pi / 2.0, 'range_east', 'rain_barrel', extras=(('water', True),)),
            Spot('yard_washing_line', poultry.x0 + 7.5, -13.0, 0.0, 'poultry_yard', 'washing_line'),
            Spot('yard_well', poultry.x0 + 5.1, -25.5, math.pi / 2.0, 'poultry_yard', 'well', extras=(('water', True),)),
            Spot('yard_woodpile', poultry.x1 - 0.6, -19.5, -math.pi / 2.0, 'poultry_yard', 'woodpile'),
            Spot('yard_chopping_block', poultry.x1 - 2.4, -19.5, 0.4, 'poultry_yard', 'chopping_block'),
            Spot('yard_compost_heap', poultry.x1 - 2.2, -45.0, 0.0, 'poultry_yard', 'compost'),
            Spot('yard_hen_house', run.centre[0], run.z1 + 1.6, 0.0, 'run', 'hen_house', extras=(('eggs', True),)),
            Spot('yard_feed_trough', run.centre[0] + 1.8, run.z0 - 2.4, 0.2, 'run', 'feed_trough'),
            Spot('yard_water_dish', run.centre[0] - 1.8, run.z0 - 1.9, 0.0, 'run', 'water_dish'),
            Spot('yard_egg_basket', run.centre[0] + 1.7, run.z1 + 1.2, 0.5, 'run', 'egg_basket'),
        ]
        return out

    @cached_property
    def hens(self) -> list[Spot]:
        """The birds in the run: six hens of three plumages, a rooster and three chicks, each clear of the fence, the coop and one another."""
        run = self.run_rect
        inner = Rect(run.x0 + 0.5, run.x1 - 0.5, run.z0 - 0.5, run.z1 + 0.5)
        taken = [spot_rect(s) for s in self.spots if s.zone == 'run']
        plan = [('yard_hen', 'hen')] * 2 + [('yard_hen_brown', 'hen')] * 2 + [('yard_hen_speckled', 'hen')] * 2 + [('yard_rooster', 'rooster')] + [('yard_chick', 'chick')] * 3
        out: list[Spot] = []
        for index, (name, prop) in enumerate(plan):
            stream = Stream(self.seed, 'hen', index)
            for attempt in range(200):
                s = stream.child(attempt)
                x, z, yaw = s.uniform(inner.x0, inner.x1), s.uniform(inner.z1, inner.z0), s.uniform(-math.pi, math.pi)
                box = footprint(x, z, yaw, YARD_SIZES[name])
                if inner.contains(x, z) and not any(box.overlaps(t, 0.15) for t in taken):
                    taken.append(box)
                    out.append(Spot(name, x, z, yaw, 'run', prop))
                    break
            else:
                raise ValueError('no place for %s %d in the run' % (name, index))
        return out

    def all_spots(self) -> list[Spot]:
        """Every standing model: the spots, the beds and the birds."""
        return [*self.spots, *self.beds, *self.hens]
