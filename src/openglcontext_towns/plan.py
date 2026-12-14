"""The town document: everything a person or an agent has decided, as plain immutable data.

Generated output is never stored here. A :class:`TownPlan` is small, saves as JSON, and the
town is derived from it and the seed. Every edit returns a new plan sharing the records it
did not touch, so undo is moving back to an earlier plan.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

__all__ = ['World', 'Feature', 'Road', 'Zone', 'Reserve', 'TownPlan', 'FEATURE_KINDS', 'ZONE_KINDS', 'ROAD_KINDS']

Point = tuple[float, float]

#: Landmark kinds the generator knows how to build or reserve.
FEATURE_KINDS = (
    'market', 'church', 'cathedral', 'castle', 'townhall', 'guildhall', 'well', 'cross', 'gate',
    'bridge', 'wharf', 'inn', 'custom',
)
ZONE_KINDS = (
    'noble', 'merchant', 'craft', 'tenements', 'slum', 'market', 'docks', 'park', 'no-build', 'thieves',
    'religious',
)
ROAD_KINDS = ('main', 'street', 'lane')


@dataclass(frozen=True)
class World:
    seed: int = 1
    year: int = 1300
    style: str = 'english'
    centre: Point = (0.0, 0.0)
    radius: float = 240.0
    walls: bool = True
    #: Whether the river mirrors the town. Each reflection is a second draw of the town, about half of a frame beside a river.
    reflections: bool = True
    #: How tightly the town is built. 1 is the open town: gardens behind the houses, open lots, trees along the streets. Up to 3 the
    #: streets lie closer, plots narrow, houses rise a storey or two, front and back yards shrink to paved courts and every lot is built on;
    #: at 3 the only open ground is a major road or a public square. Values outside 1 to 3 are held to it.
    density: float = 1.0
    #: The hour the town is drawn at: ``day``, ``dusk`` or ``night``. Dusk and night light some windows.
    mood: str = 'day'
    #: How many designs each kind and size of ordinary house is drawn from, so that most of a town's houses are repeats built
    #: once (see ``biography.pool_designs``). 0 gives every house a design of its own.
    designs: int = 6
    #: How the streets are laid out: ``radial`` (routes from the gates to the market, with rings across them) or ``grid`` (a planned
    #: grid of straight streets). Empty takes the style's own.
    layout: str = ''
    #: How run down the town is, 0 to 1: dirt thrown up from the street and over the walls rises with it.
    squalor: float = 0.0
    #: The steepest ground, as rise over run, that a plot is built on: 0.45 is 24 degrees. A town on a mountainside raises it, and its
    #: buildings stand on terraces and deep footings.
    max_slope: float = 0.45
    #: How black with soot the town is, 0 to 1: at 1 every wall, roof and beam is darkened to a third of its colour.
    darkness: float = 0.0

    @property
    def slope_limit(self) -> float:
        """``max_slope`` held to 0.1 to 1.5, which is 6 to 56 degrees."""
        return min(max(self.max_slope, 0.1), 1.5)

    @property
    def grime(self) -> tuple[float, float]:
        """``(squalor, darkness)``, each held to 0 to 1."""
        return min(max(self.squalor, 0.0), 1.0), min(max(self.darkness, 0.0), 1.0)

    @property
    def crowding(self) -> float:
        """``density`` as 0 for the open town to 1 for the packed city."""
        return min(max((self.density - 1.0) / 2.0, 0.0), 1.0)


@dataclass(frozen=True)
class Feature:
    id: str
    kind: str
    position: Point
    size: Point = (24.0, 24.0)
    angle: float = 0.0
    name: str = ''
    asset: str | None = None


@dataclass(frozen=True)
class Road:
    id: str
    points: tuple[Point, ...]
    kind: str = 'street'


@dataclass(frozen=True)
class Zone:
    id: str
    kind: str
    polygon: tuple[Point, ...]
    strength: float = 1.0


@dataclass(frozen=True)
class Reserve:
    id: str
    polygon: tuple[Point, ...]
    purpose: str = 'empty'


@dataclass(frozen=True)
class TownPlan:
    world: World = field(default_factory=World)
    features: tuple[Feature, ...] = ()
    roads: tuple[Road, ...] = ()
    zones: tuple[Zone, ...] = ()
    reserves: tuple[Reserve, ...] = ()
    #: Per-building patches keyed by building id: ``{field: value}``.
    overrides: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = ()

    # -- reading ----------------------------------------------------------------

    def feature(self, id: str) -> Feature | None:
        return next((f for f in self.features if f.id == id), None)

    def of_kind(self, *kinds: str) -> list[Feature]:
        return [f for f in self.features if f.kind in kinds]

    def override_for(self, building_id: str) -> dict[str, Any]:
        for key, items in self.overrides:
            if key == building_id:
                return dict(items)
        return {}

    # -- editing: each returns a new plan ------------------------------------------

    def with_world(self, **changes: Any) -> TownPlan:
        return replace(self, world=replace(self.world, **changes))

    def with_feature(self, feature: Feature) -> TownPlan:
        kept = tuple(f for f in self.features if f.id != feature.id)
        return replace(self, features=(*kept, feature))

    def without(self, id: str) -> TownPlan:
        return replace(
            self,
            features=tuple(f for f in self.features if f.id != id),
            roads=tuple(r for r in self.roads if r.id != id),
            zones=tuple(z for z in self.zones if z.id != id),
            reserves=tuple(r for r in self.reserves if r.id != id),
        )

    def with_road(self, road: Road) -> TownPlan:
        kept = tuple(r for r in self.roads if r.id != road.id)
        return replace(self, roads=(*kept, road))

    def with_zone(self, zone: Zone) -> TownPlan:
        kept = tuple(z for z in self.zones if z.id != zone.id)
        return replace(self, zones=(*kept, zone))

    def with_reserve(self, reserve: Reserve) -> TownPlan:
        kept = tuple(r for r in self.reserves if r.id != reserve.id)
        return replace(self, reserves=(*kept, reserve))

    def with_override(self, building_id: str, **patch: Any) -> TownPlan:
        merged = self.override_for(building_id)
        merged.update(patch)
        kept = tuple(o for o in self.overrides if o[0] != building_id)
        return replace(self, overrides=(*kept, (building_id, tuple(sorted(merged.items())))))

    def without_override(self, building_id: str) -> TownPlan:
        return replace(self, overrides=tuple(o for o in self.overrides if o[0] != building_id))

    # -- files ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            'world': asdict(self.world),
            'features': [asdict(f) for f in self.features],
            'roads': [asdict(r) for r in self.roads],
            'zones': [asdict(z) for z in self.zones],
            'reserves': [asdict(r) for r in self.reserves],
            'overrides': {key: dict(items) for key, items in self.overrides},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TownPlan:
        def pts(seq: Any) -> tuple[Point, ...]:
            return tuple((float(p[0]), float(p[1])) for p in seq)

        w = data.get('world', {})
        world = World(**{**w, 'centre': tuple(w.get('centre', (0.0, 0.0)))}) if w else World()
        return cls(
            world=world,
            features=tuple(
                Feature(id=f['id'], kind=f['kind'], position=tuple(f['position']),
                        size=tuple(f.get('size', (24.0, 24.0))), angle=f.get('angle', 0.0),
                        name=f.get('name', ''), asset=f.get('asset'))
                for f in data.get('features', [])),
            roads=tuple(Road(id=r['id'], points=pts(r['points']), kind=r.get('kind', 'street'))
                        for r in data.get('roads', [])),
            zones=tuple(Zone(id=z['id'], kind=z['kind'], polygon=pts(z['polygon']), strength=z.get('strength', 1.0))
                        for z in data.get('zones', [])),
            reserves=tuple(Reserve(id=r['id'], polygon=pts(r['polygon']), purpose=r.get('purpose', 'empty'))
                           for r in data.get('reserves', [])),
            overrides=tuple((k, tuple(sorted(v.items()))) for k, v in data.get('overrides', {}).items()),
        )

    @classmethod
    def from_json(cls, text: str) -> TownPlan:
        return cls.from_dict(json.loads(text))

    def digest(self) -> str:
        """A short hash of the whole document; changes whenever any decision changes."""
        return hashlib.sha256(json.dumps(_canonical(self.to_dict()), sort_keys=True).encode()).hexdigest()[:16]


def _canonical(value: Any) -> Any:
    """The document with every number a float, so 10 and 10.0 hash alike."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return float(value)
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value
