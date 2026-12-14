"""A tavern's ground floor and the rooms it lets, as recipes for :mod:`~openglcontext_towns.townhouse.traderooms`.

A house or tenement the town marks as a tavern gets a common room on its ground floor: a bar standing off a wall with its back
shelves, casks and bottles behind it and stools before it, trestle tables with benches and a lamp over each, a settle and a
barrel or two against the walls. The fireplace of the plan stays, with its gear. The upper floor's bedchambers and garrets are
rooms to let, each with beds, chests and a washstand; its solar and landing stay the landlord's.
"""
from __future__ import annotations

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.townhouse.traderooms import Recipe, Want, beside, on_top, standing, wall

__all__ = ['TAVERN', 'LODGING', 'KITCHEN', 'DORMITORY', 'tavern_recipe', 'lodging_recipe', 'inn_recipe']

def _table(n: int) -> Want:
    """A trestle table with its benches or stools, the tankards and trenchers on it and a lantern over it, where it seats someone."""
    tag = f'table{n}'
    return standing('trestle_table', 'round_table', around=0.45, tag=tag, scales=(1.0, 0.8, 0.65), seats=2, stand=(1.4, 0.0), group=(
        beside(tag, 'bench', scales=(0.9,), offsets=((0.0, 0.62), (0.0, -0.62)), count=2),
        beside(tag, 'stool', offsets=((0.0, 0.75), (0.75, 0.0), (0.0, -0.75), (-0.75, 0.0)), count=4),
        on_top(tag, 'tankards', offsets=((0.75, -0.05, -0.4),)),
        on_top(tag, 'trenchers', offsets=((0.2, 0.12),)),
        Want(('lantern_hanging',), 'above', base=tag, offsets=((0.0, 0.0),)),
    ))


def _bar_stools() -> Want:
    return beside('bar', 'bar_stool', count=3, offsets=((-0.8, 0.75), (0.0, 0.75), (0.8, 0.75), (-0.4, 0.75), (0.4, 0.75)))


TAVERN = Recipe('tavern', (
    wall('shop_counter_long', 'shop_counter', sides=('back', 'side'), gaps=(1.0, 0.0), tag='bar', where='middle'),
    on_top('bar', 'tankards', offsets=((0.6, 0.0, 0.3),)),
    on_top('bar', 'dice_and_cups', offsets=((-0.5, 0.05),)),
    _bar_stools(),
    Want(('shelf_jars',), 'hung', sides=('bar',), base='bar', hang=1.3, count=2),
    Want(('bottle_rack', 'cask_rack'), 'wall', sides=('bar',), base='bar', offsets=((0.0, -1.0),), where='middle'),
    wall('keg_on_cradle', 'barrel_big', zone='work', sides=('bar', 'back', 'side'), count=2),
    _table(0), _table(1), _table(2), _table(3),
    wall('settle', zone='front', sides=('side', 'back')),
    wall('barrel_big', zone='front', sides=('side', 'back')),
    wall('chest', zone='any', sides=('side', 'back')),
), work=('table0', 'table1', 'table2', 'table3'))

#: A room let to travellers: beds as the floor allows, a chest at the foot of each, a washstand and pegs.
LODGING = Recipe('lodging', (
    wall('bed_plain', 'pallet_straw', sides=('back', 'side'), tag='bed', count=3),
    beside('bed', 'chest', offsets=((0.0, 1.35), (0.0, -1.35), (0.9, 0.0))),
    wall('washstand', sides=('side', 'back'), where='middle'),
    wall('footlocker', sides=('side', 'back')),
    wall('stool', sides=('side', 'back')),
    Want(('wall_pegs',), 'hung', sides=('side', 'back'), hang=1.4),
))


#: An inn's kitchen: the fire's gear, a long table to prepare at, a trough, a dresser, casks and fuel.
KITCHEN = Recipe('kitchen', (
    standing('prep_table', around=0.4, tag='work', scales=(1.0, 0.8), stand=(1.2, 0.0)),
    wall('washing_trough', sides=('side', 'back'), where='middle'),
    wall('dish_dresser', sides=('side', 'back'), where='middle'),
    wall('barrel_big', sides=('side', 'back'), count=2),
    wall('log_stack', sides=('chimney', 'side', 'back')),
    wall('kindling_basket', sides=('chimney', 'side', 'back')),
    Want(('shelf_jars',), 'hung', sides=('side', 'back'), hang=1.3, count=2),
    wall('bucket', sides=('side', 'back')),
    wall('stool', sides=('side', 'back')),
), work='work')

#: The garret of an inn: pallets in rows and a chest for each few of them.
DORMITORY = Recipe('dormitory', (
    wall('pallet_straw', 'trundle_bed', sides=('back', 'side', 'front'), tag='bed', count=6),
    beside('bed', 'chest', offsets=((0.0, 1.35), (0.0, -1.35), (0.9, 0.0))),
    wall('washstand', sides=('side', 'back'), where='middle'),
    wall('footlocker', sides=('side', 'back'), count=2),
    wall('stool', sides=('side', 'back')),
    Want(('wall_pegs',), 'hung', sides=('side', 'back'), hang=1.4, count=2),
))

INN_RECIPES = {'taproom': TAVERN, 'kitchen': KITCHEN, 'guest': LODGING, 'garret': DORMITORY}


def inn_recipe(kind: str) -> Recipe | None:
    """The recipe for a room of an inn of the kind ``kind``, or None where the room is furnished by rule."""
    return INN_RECIPES.get(kind)


def tavern_recipe(spec: BuildingSpec) -> Recipe | None:
    """The recipe for the ground floor of ``spec`` where it is a tavern."""
    return TAVERN if spec.house.trade == 'tavern' else None


def lodging_recipe(spec: BuildingSpec) -> Recipe | None:
    """The recipe for the bedchambers and garrets of ``spec`` where it is a tavern."""
    return LODGING if spec.house.trade == 'tavern' else None

