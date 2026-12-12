"""Which house of the town is built."""
from __future__ import annotations

from opengl_towns.biography import BuildingSpec
from opengl_towns.materials import MaterialLibrary
from opengl_towns.rng import Stream
from opengl_towns.town import Town
from opengl_towns.townhouse.floorplan import PlanError, plan_floors
from opengl_towns.townhouse.shell import shell_of

__all__ = ['DEFAULT_ID', 'DEFAULT_STYLE', 'candidates', 'pick']

#: A three-storey timber house of the fantasy sample town, 6.8 m by 5.5 m.
DEFAULT_ID = 'p4fd291f4f34a'
DEFAULT_STYLE = 'fantasy'


def candidates(town: Town, trade: str = '') -> list[BuildingSpec]:
    """The ordinary houses and shops of two storeys or more with room for a stair; only those of ``trade`` where one is given."""
    return [b for b in town.buildings
            if b.kind in ('house', 'shop', 'merchant', 'tenement') and len(b.house.storeys) >= 2
            and b.house.width >= 5.2 and b.house.depth >= 4.4 and (not trade or b.house.trade == trade)]


def pick(town: Town, number: int, library: MaterialLibrary, trade: str = '') -> BuildingSpec:
    """The house that ``number`` names: a candidate, of ``trade`` where one is given, drawn by it for which a floor plan exists."""
    found = candidates(town, trade)
    if not found:
        raise PlanError('the town has no %s to build' % (trade or 'house'))
    stream = Stream(town.seed, 'townhouse-pick', number)
    for attempt in range(200):
        spec = found[stream.child(attempt).integer(0, len(found) - 1)]
        try:
            plan_floors(spec, shell_of(spec, town.seed, library))
        except PlanError:
            continue
        return spec
    raise PlanError('no house of this town can be planned')
