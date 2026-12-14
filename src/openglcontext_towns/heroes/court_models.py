"""The registry of the court's models: the wall, the gates, the places to tie a horse and the signs.

Each entry is a :class:`~openglcontext_towns.heroes.grounds.Furnishing` that draws into a frame at its origin (on the ground, front toward
+z) and reads ``frame.detail``. :func:`court_model` builds one at three levels; :func:`model_size` looks a name up in this
registry, in the grounds' and in the furnishings'.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court_gate import build_postern, build_rear_gate, build_street_gate
from openglcontext_towns.heroes.court_signs import build_hanging_sign, build_post_sign, build_wyvern_skull
from openglcontext_towns.heroes.court_stair import build_stair_collider, build_wall_stair
from openglcontext_towns.heroes.court_tack import (
    build_feed_sacks,
    build_hay_bundles,
    build_hay_rack,
    build_hitching_rail,
    build_horse_litter,
    build_mounting_block,
    build_trough_pump,
    build_trough_wood,
    build_well,
)
from openglcontext_towns.heroes.court_wall import (
    BAY_VARIANTS,
    COLLIDER_PATTERNS,
    VARIANTS,
    build_collider,
    build_pier,
)
from openglcontext_towns.heroes.furnishings import FURNISHINGS
from openglcontext_towns.heroes.grounds import GROUNDS, Furnishing
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.materials import MaterialLibrary

__all__ = ['COURT', 'court_model', 'model_size', 'any_model', 'collider_for', 'COLLIDER_PATTERNS']

COURT: dict[str, Furnishing] = {}


def _register(*entries: Furnishing) -> None:
    for entry in entries:
        COURT[entry.name] = entry


DESCRIPTIONS = {
    'a': 'four metres of fieldstone curtain wall 5.1 m high: a flagged wall-walk at 4.0 m, a parapet and three crenellated merlons on the outer side',
    'b': 'a bay with moss on its lower courses',
    'ivy': 'a bay with ivy climbing its outside face',
    'c': 'a mossy bay with a merlon reduced to a stump and stones fallen from the top heaped at its foot',
    'mended': 'a bay with a length rebuilt in squared blocks and tied with iron',
    'broken_a': 'a bay with merlons shattered and missing, scorched stone and rubble in the walk',
    'broken_b': 'a bay with a stump and a missing merlon, scorched and with rubble in the walk',
    'loops': 'a bay with two arrow loops through the wall below the parapet',
    'blocked': 'a bay with an old arrow loop blocked with newer masonry and a broken merlon',
    'scar': 'a bay whose inner face shows where the garrison stair was taken away and filled in',
}

_register(
    *(Furnishing(name, BAY_VARIANTS[name], (4.2, 5.3, 2.3), DESCRIPTIONS[name[len('wall_bay_'):]]) for name in BAY_VARIANTS),
    Furnishing('street_gate', build_street_gate, (7.8, 6.8, 3.95), 'the street gate: ashlar piers and a segmental arch cut by the portcullis groove and slot, a raised floor with the filled sockets, a gate chamber and corbelled machicolation parapet above, iron-bound leaves standing open; 4.4 m clear'),
    Furnishing('rear_gate', build_rear_gate, (5.4, 5.2, 2.55), 'the rear gate: two ashlar piers under an oak lintel with the wall-walk and parapet over it and plank leaves standing open; 2.8 m clear'),
    Furnishing('wall_postern', build_postern, (3.3, 5.2, 1.9), 'a stone-framed doorway 1.1 m wide in the wall with a plank door ajar and the wall-walk over it'),
    Furnishing('hitching_rail', build_hitching_rail, (3.7, 1.41, 0.57), 'two hewn oak posts and a round rail 3.4 m long at 1.1 m, worn pale on top, with three iron rings and a hank of rope'),
    Furnishing('mounting_block', build_mounting_block, (0.94, 0.8, 0.77), 'a mounting block of two squared stones, 0.75 m to the top step'),
    Furnishing('trough_pump', build_trough_pump, (2.7, 1.63, 1.4), 'a stone trough 2 m long with an iron hand pump on a post at one end, a bucket and a wet patch'),
    Furnishing('trough_wood', build_trough_wood, (2.0, 0.62, 1.08), 'a plank trough on trestles, banded in iron and full of water'),
    Furnishing('hay_rack', build_hay_rack, (1.5, 1.9, 0.95), 'a slatted oak hay rack for a stable wall, hay pulled through and fallen below; the origin is at the wall'),
    Furnishing('feed_sacks', build_feed_sacks, (1.65, 0.83, 0.83), 'three sacks of oats, a hooped bucket and grain spilled on the ground'),
    Furnishing('hay_bundles', build_hay_bundles, (2.6, 1.52, 1.49), 'three bales of hay with loose hay about them and a pitchfork stuck in the stack'),
    Furnishing('horse_litter', build_horse_litter, (3.0, 0.08, 2.3), 'the ground under a hitching rail: trampled earth, hoof prints, dung and straw'),
    Furnishing('hanging_sign', build_hanging_sign, (2.0, 2.05, 0.13), 'the inn sign: a wrought-iron scroll bracket from the porch pier and a carved frame holding the wyvern on its nest'),
    Furnishing('post_sign', build_post_sign, (1.4, 2.73, 0.81), 'a signpost with a cross arm and a painted board of the nest, for the street gate'),
    Furnishing('wyvern_skull', build_wyvern_skull, (0.46, 0.69, 0.61), 'a wyvern skull on a carved oak shield and corbel; the origin is at the wall'),
    Furnishing('wall_stair', build_wall_stair, (6.9, 4.25, 1.65), 'a straight stone stair of twenty steps up to the wall-walk with a landing and a kerb on its open side; collides as a slope'),
    Furnishing('court_well', build_well, (3.2, 1.87, 3.0), 'a well head of fieldstone on a flagged apron with a windlass and a bucket'),
    Furnishing('wall_pier', build_pier, (1.75, 4.02, 2.35), 'an ashlar buttress 1.4 m along the wall and 1.9 m across with quoins, a moulded foot and a sloped cap, at corners and every 8 m; the wall-walk runs over it'),
)


def collider_for(name: str) -> tuple[str, Callable[[Frame], None]] | None:
    """The name and builder of the solid a walker meets in place of the model ``name``, or None where the model's own mesh is solid.

    A bay stands in as a box under its walk, its parapet's sill and its whole merlons; the stair as the slope under its steps.
    """
    if name == 'wall_stair':
        return 'stair_collider', build_stair_collider
    if name.startswith('wall_bay_'):
        pattern = VARIANTS[name[len('wall_bay_'):]].merlons
        return 'wall_collider_%s' % pattern, partial(build_collider, merlons=pattern)
    return None


def court_model(library: MaterialLibrary, name: str) -> Model:
    """The court model ``name`` at detail 0, 1 and 2."""
    return build_model(library, name, COURT[name].build, levels=(0, 1, 2))


def model_size(name: str) -> tuple[float, float, float]:
    """The stated size (width, height, depth) of ``name``, found in the court's registry, the grounds' or the furnishings'."""
    for registry in (COURT, GROUNDS, FURNISHINGS):
        if name in registry:
            return registry[name].size
    raise KeyError(name)


def any_model(library: MaterialLibrary, name: str) -> Model:
    """The model ``name`` from whichever registry holds it."""
    if name in COURT:
        return court_model(library, name)
    if name in GROUNDS:
        from openglcontext_towns.heroes.grounds import grounds_model
        return grounds_model(library, name)
    from openglcontext_towns.heroes.furnishings import furnishing_model
    return furnishing_model(library, name)
