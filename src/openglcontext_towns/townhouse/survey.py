"""The floor planner and the furnisher run over every building of a town, with nothing drawn.

A building is **walkable** when it has a floor plan and, once furnished, a body can still reach every room and both ends of
the stair on every storey of the floor grid. :mod:`openglcontext_towns.townhouse.walkcheck` asks the stronger question of a built
house, with the engine's character controller.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.town import Town
from openglcontext_towns.townhouse.floorplan import FloorPlan, PlanError, door_landing, plan_house
from openglcontext_towns.townhouse.furnish import Furnished, furnish, furnished_grid, wing_furnished
from openglcontext_towns.townhouse.furnisher import OPEN_SILLS

__all__ = ['Result', 'Survey', 'examine', 'survey']


@dataclass(frozen=True)
class Result:
    """One building: ``outcome`` is ``walkable``, ``unplanned`` or ``blocked``, and ``reason`` says why it is not walkable.

    ``trade`` is the trade of a shop or tavern, empty for other buildings.
    """

    id: str
    kind: str
    storeys: int
    outcome: str
    reason: str
    trade: str = ''


@dataclass(frozen=True)
class Survey:
    """The buildings examined."""

    results: tuple[Result, ...]

    def counts(self) -> dict[str, int]:
        """How many buildings had each outcome."""
        return dict(Counter(r.outcome for r in self.results))

    def report(self) -> str:
        """The figures as text: the whole, then by kind of building, by storeys and by trade, then why the rest fail."""
        counts = Counter(r.outcome for r in self.results)
        total = len(self.results)
        lines = ['%d buildings: %d walkable (%.0f%%), %d with no floor plan, %d blocked'
                 % (total, counts['walkable'], 100.0 * counts['walkable'] / max(total, 1), counts['unplanned'], counts['blocked'])]
        for title, key in (('by kind', lambda r: r.kind), ('by storeys', lambda r: '%d storeys' % r.storeys)):
            lines.append(title + ':')
            for group in sorted({key(r) for r in self.results}):
                members = [r for r in self.results if key(r) == group]
                walkable = sum(r.outcome == 'walkable' for r in members)
                lines.append('  %-10s %4d of %-4d (%.0f%%)' % (group, walkable, len(members), 100.0 * walkable / len(members)))
        trades = sorted({r.trade for r in self.results if r.trade})
        if trades:
            lines.append('by trade:')
            for trade in trades:
                members = [r for r in self.results if r.trade == trade]
                walkable = sum(r.outcome == 'walkable' for r in members)
                lines.append('  %-10s %4d of %-4d (%.0f%%)' % (trade, walkable, len(members), 100.0 * walkable / len(members)))
        reasons = Counter(r.reason for r in self.results if r.outcome != 'walkable')
        if reasons:
            lines.append('why not:')
            lines += ['  %4d  %s' % (count, reason) for reason, count in reasons.most_common()]
        return '\n'.join(lines)


def _blocked(plan: FloorPlan, furnished: Furnished) -> str:
    """The first thing on the furnished floors a walker cannot reach, or an empty string; the rooms of a cross wing are looked at as a house of their own."""
    if plan.wing is not None and (reason := _blocked(plan.wing, wing_furnished(plan, furnished))):
        return f'wing: {reason}'
    for storey in plan.shell.storeys:
        reach = furnished_grid(plan, furnished, storey.index).reach(plan.entry(storey.index))
        for room in plan.rooms_on(storey.index):
            if reach.area(room.rect) < 0.8:
                return f'cannot reach {room.kind}'
        if plan.stair is not None and not all(reach.has(*plan.stair.entry(lane), within=0.15) for lane in ('up', 'down')):
            return 'cannot reach the stair'
        if not all(reach.has(*door_landing(storey, a), within=0.15) for a in storey.apertures if a.kind not in OPEN_SILLS):
            return 'cannot reach a door'
    return ''


def examine(spec: BuildingSpec, seed: int, library: MaterialLibrary) -> Result:
    """Plan and furnish one building."""
    storeys = len(spec.house.storeys)
    try:
        plan = plan_house(spec, seed, library)
    except PlanError as err:
        return Result(spec.id, spec.kind, storeys, 'unplanned', str(err), spec.house.trade)
    reason = _blocked(plan, furnish(spec, plan, seed))
    return Result(spec.id, spec.kind, storeys, 'blocked' if reason else 'walkable', reason, spec.house.trade)


def survey(town: Town, library: MaterialLibrary, buildings: Sequence[BuildingSpec] | None = None) -> Survey:
    """Examine ``buildings``, by default every building of ``town``."""
    return Survey(tuple(examine(b, town.seed, library) for b in (town.buildings if buildings is None else buildings)))
