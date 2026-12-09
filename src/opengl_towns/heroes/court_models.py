"""The registry of the court's models: the wall, the gates, the places to tie a horse and the signs.

Each entry is a :class:`~opengl_towns.heroes.grounds.Furnishing` that draws into a frame at its origin (on the ground, front toward
+z) and reads ``frame.detail``. :func:`court_model` builds one at three levels; :func:`model_size` looks a name up in this
registry, in the grounds' and in the furnishings'.
"""
from __future__ import annotations

from opengl_towns.heroes.court_gate import build_postern, build_rear_gate, build_street_gate
from opengl_towns.heroes.court_signs import build_hanging_sign, build_post_sign, build_wyvern_skull
from opengl_towns.heroes.court_tack import (
    build_feed_sacks,
    build_hay_bundles,
    build_hay_rack,
    build_hitching_rail,
    build_horse_litter,
    build_mounting_block,
    build_trough_pump,
    build_trough_wood,
)
from opengl_towns.heroes.court_wall import BAY_VARIANTS, build_pier
from opengl_towns.heroes.furnishings import FURNISHINGS
from opengl_towns.heroes.grounds import GROUNDS, Furnishing
from opengl_towns.heroes.model import Model, build_model
from opengl_towns.materials import MaterialLibrary

__all__ = ['COURT', 'court_model', 'model_size', 'any_model']

COURT: dict[str, Furnishing] = {}


def _register(*entries: Furnishing) -> None:
    for entry in entries:
        COURT[entry.name] = entry


_register(
    Furnishing('wall_bay_a', BAY_VARIANTS['wall_bay_a'], (4.2, 3.0, 1.7), 'four metres of fieldstone curtain wall with coping, faced on both sides'),
    Furnishing('wall_bay_b', BAY_VARIANTS['wall_bay_b'], (4.2, 3.0, 1.7), 'a bay with moss on its lower courses'),
    Furnishing('wall_bay_ivy', BAY_VARIANTS['wall_bay_ivy'], (4.2, 3.0, 1.7), 'a bay with ivy climbing its outside face'),
    Furnishing('wall_bay_c', BAY_VARIANTS['wall_bay_c'], (4.2, 3.0, 1.7), 'a mossy bay with stones fallen from the coping heaped at its foot'),
    Furnishing('wall_bay_mended', BAY_VARIANTS['wall_bay_mended'], (4.2, 3.0, 1.7), 'a bay with a length rebuilt in squared blocks and tied with iron'),
    Furnishing('street_gate', build_street_gate, (7.8, 5.4, 3.9), 'the street gate: ashlar piers, a round arch, fieldstone and coping above it, lanterns and iron-bound leaves standing open; 4.4 m clear'),
    Furnishing('rear_gate', build_rear_gate, (5.4, 3.2, 2.45), 'the rear gate: two ashlar piers under an oak lintel with plank leaves standing open; 2.8 m clear'),
    Furnishing('wall_postern', build_postern, (3.3, 2.8, 1.6), 'a stone-framed doorway 1.1 m wide in the wall with a plank door ajar'),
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
    Furnishing('wall_pier', build_pier, (1.64, 4.04, 1.74), 'an ashlar pier 1.3 m square with quoins, a moulded foot and a pyramid cap, at corners and every 8 m'),
)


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
        from opengl_towns.heroes.grounds import grounds_model
        return grounds_model(library, name)
    from opengl_towns.heroes.furnishings import furnishing_model
    return furnishing_model(library, name)
