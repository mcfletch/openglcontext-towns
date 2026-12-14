"""What stands on a plot: a building's kind, size, materials and age, from the plot's place and history.

Every field of a building comes from the plot's wealth, age and centrality, the town's year, and a
stream seeded by the plot's id, so the same plot holds the same building every time and an edit to
a neighbour changes nothing here. A plan's per-building override is applied last.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from dataclasses import fields as dc_fields
from typing import Any

import numpy as np

from openglcontext_towns.geometry import point_in_polygon
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.plan import TownPlan
from openglcontext_towns.plots import Plot
from openglcontext_towns.rng import Stream
from openglcontext_towns.roofs import roof_rise

__all__ = ['BuildingSpec', 'derive_building', 'KINDS']

KINDS = ('hovel', 'tenement', 'house', 'shop', 'merchant', 'inn')

_PLASTER = (('plaster_white', 3.0), ('plaster_cream', 3.2), ('plaster_ochre', 2.0), ('plaster_pink', 1.2),
            ('plaster_sage', 1.0), ('plaster_terracotta', 1.2), ('plaster_worn', 1.5), ('plaster_grey', 0.6))
_SHUTTERS = (('shutter_green', 3.0), ('shutter_blue', 2.4), ('shutter_red', 2.0), (None, 1.0))
_TILES = (('roof_tile_red', 3.0), ('roof_tile_orange', 2.0), ('roof_tile_brown', 2.5))

#: What each architectural style builds with. ``facade`` weights the wall construction, ``pitch`` is the roof
#: pitch range in degrees, ``jetty`` scales the overhang of upper floors and ``ext_stair`` is the chance of an
#: outside stair to a first-floor door.
STYLES: dict[str, dict[str, Any]] = {
    'english': {'facade': (('timber', 0.62), ('plaster', 0.28), ('stone', 0.10)), 'tiles': _TILES, 'pitch': (42, 53),
                'plaster': _PLASTER, 'shutters': _SHUTTERS, 'jetty': 1.0, 'stone': 'stone_warm', 'ext_stair': 0.0,
                'thatch': True, 'dormers': 0.6, 'ridge_z': 0.75},
    'fantasy': {'facade': (('timber', 0.72), ('plaster', 0.12), ('stone', 0.16)),
                'tiles': (('roof_tile_orange', 3.0), ('roof_tile_red', 2.0), ('roof_slate', 2.0)), 'pitch': (54, 66),
                'plaster': (('plaster_white', 5.0), ('plaster_cream', 2.0), ('plaster_pink', 0.4), ('plaster_sage', 0.4)),
                'timber': (('oak_red', 3.0), ('oak_mid', 2.0), ('oak_dark', 1.0)),
                'shutters': (('shutter_green', 2.0), ('shutter_blue', 1.5), ('shutter_red', 1.5), ('shutter_brown', 1.5), (None, 1.0)),
                'jetty': 1.3, 'stone': 'stone_warm', 'ext_stair': 0.15, 'thatch': True, 'dormers': 0.7, 'ridge_z': 0.6,
                'balcony': 0.25, 'stone_ground': 0.4},
    'german': {'facade': (('plaster', 0.55), ('timber', 0.33), ('stone', 0.12)),
               'tiles': (('roof_tile_brown', 3.0), ('roof_tile_red', 3.0), ('roof_slate', 1.0)), 'pitch': (50, 58),
               'plaster': (('plaster_cream', 3.0), ('plaster_ochre', 2.4), ('plaster_pink', 1.6), ('plaster_sage', 1.2),
                           ('plaster_white', 2.0), ('plaster_terracotta', 1.0)),
               'shutters': (('shutter_green', 3.0), ('shutter_red', 2.0), ('shutter_blue', 1.5), (None, 2.0)), 'jetty': 0.45, 'timber': (('oak_dark', 2.0), ('oak_red', 2.0)),
               'stone': 'stone_warm', 'ext_stair': 0.0, 'thatch': False, 'dormers': 0.7, 'ridge_z': 0.55},
    'breton': {'facade': (('stone', 0.72), ('timber', 0.18), ('plaster', 0.10)), 'tiles': (('roof_slate', 1.0),),
               'pitch': (44, 52), 'plaster': _PLASTER[:3] + _PLASTER[6:],
               'shutters': (('shutter_white', 3.0), ('shutter_blue', 2.0), ('shutter_red', 1.5), ('shutter_green', 1.0), (None, 1.0)),
               'jetty': 0.3, 'stone': 'stone_granite', 'ext_stair': 0.0, 'thatch': False, 'dormers': 0.9, 'ridge_z': 0.3},
    'italian': {'facade': (('stone', 0.72), ('plaster', 0.28)),
                'tiles': (('roof_tile_orange', 2.0), ('roof_tile_brown', 3.0)), 'pitch': (19, 26),
                'plaster': (('plaster_ochre', 3.0), ('plaster_terracotta', 3.0), ('plaster_cream', 2.0), ('plaster_pink', 1.0)),
                'shutters': (('shutter_brown', 3.0), ('shutter_green', 2.0), (None, 1.5)), 'jetty': 0.0,
                'stone': 'stone_rubble', 'ext_stair': 0.3, 'thatch': False, 'dormers': 0.0, 'ridge_z': 0.2},
}


@dataclass
class BuildingSpec:
    """One building: where it stands and what it is built from."""

    id: str
    kind: str
    house: HouseSpec
    #: Position of the building's front-left corner as seen from the street, and its heading.
    origin: tuple[float, float]
    yaw: float
    #: Years since the building was built; drives lean, sag, dirt.
    years: float
    wear: float
    plot: Plot | None = None
    overridden: tuple[str, ...] = ()
    notes: dict[str, Any] = field(default_factory=dict)


def _pick(stream: Stream, table: tuple) -> Any:
    return stream.choice([t[0] for t in table], [t[1] for t in table])


def derive_building(plot: Plot, plan: TownPlan, seed: int, *, with_override: bool = True, force_kind: str | None = None,
                    force_trade: str | None = None) -> BuildingSpec | None:
    """The building on ``plot``, or None where the plot is left as a yard; ``force_trade`` names the trade of a ``shop`` (one of :data:`SHOP_TRADES`)."""
    year = plan.world.year
    style = STYLES.get(plan.world.style, STYLES['english'])
    s = Stream(seed, 'building', plot.id)
    w, c, a = plot.wealth, plot.centrality, plot.age
    width = plot.width
    on_street = plot.kind in ('main', 'street')
    crowd = plot.crowding
    if width < 2.6 - 0.6 * crowd:
        return None
    # --- what it is
    if force_kind is not None:
        kind = force_kind
    elif width >= 7.6 and plot.kind == 'main' and c < 0.7 and s.child('inn').chance(0.5):
        kind = 'inn'
    elif width >= 8.8 and plot.kind in ('main', 'street') and 0.25 < c < 0.95 and w > (0.15 if c > 0.5 else 0.25) and s.child('civic').chance(0.55 if c > 0.5 else 0.2):
        kind = 'civic'
    elif w < 0.10 * (1.0 - crowd):
        kind = 'hovel'
    elif w < 0.20:
        kind = 'tenement'
    elif w >= 0.55 or width > 8.5:
        kind = 'merchant'
    elif (on_street and c > 0.18 and s.child('shop').chance(0.4 + 0.45 * c)) or (plot.kind == 'lane' and c > 0.3 and s.child('shop').chance(0.22)):
        kind = 'shop'
    else:
        kind = 'house'
    # --- how big
    storeys_n = {'hovel': 1, 'tenement': 2, 'house': 2, 'shop': 2, 'merchant': 3, 'inn': 3, 'civic': 3}[kind]
    if kind in ('tenement', 'house', 'shop') and (c > 0.45 or width < 4.6) and s.child('up').chance(0.55):
        storeys_n += 1
    if kind == 'merchant' and s.child('up').chance(0.3):
        storeys_n += 1
    if kind == 'hovel' and s.child('loft').chance(0.3):
        storeys_n = 2
    # a crowded town builds up: a storey or two more, to four (five on a wide plot), and the poorest houses are tenements, not hovels
    if crowd > 0.0 and kind != 'civic':
        storeys_n = max(storeys_n, min(storeys_n + int(CROWDED_STOREYS * crowd + s.child('tall').uniform()), CROWDED_LIMIT + (width >= 6.5)))
    ground = s.child('g').uniform(2.7, 3.1) + (0.3 if kind in ('shop', 'inn', 'merchant') else 0.7 if kind == 'civic' else 0.0)
    heights = (ground if kind != 'hovel' else 2.2,) + tuple(s.child('h', k).uniform(2.25, 2.6) + (0.6 if kind == 'civic' else 0.0) for k in range(1, storeys_n))
    heights = heights[:storeys_n] if len(heights) >= storeys_n else heights + (2.1,) * (storeys_n - len(heights))
    jetty = [0.0]
    for k in range(1, storeys_n):
        base = s.child('j', k).uniform(0.34, 0.55) * style['jetty'] if kind != 'hovel' else 0.0
        jetty.append(base * (1.15 if plot.kind == 'lane' else 1.0))
    # a jetty may not close the street: the two sides together leave at least a metre and a half of sky
    cap = {'main': 1.8, 'street': 1.0, 'lane': 0.55, 'wall': 1.4}[plot.kind]
    total = sum(jetty)
    if total > cap:
        jetty = [j * cap / total for j in jetty]
    # a crowded plot is built over nearly to its back: what a yard is left is a paved court
    depth = min(plot.depth - (1.6 + 1.6 * (1.0 - w)) * (1.0 - 0.85 * crowd), 6.0 + 9.0 * w + 2.0 * s.child('d').uniform() + 8.0 * crowd)
    depth = max(depth, 4.0)
    if kind == 'inn':
        depth = min(plot.depth - 6.0, 8.0)
    # --- materials
    thatch_p = np.clip((1.0 - w) * 0.9 - 0.45 * c + (0.25 if year < 1250 else 0.0), 0.0, 0.85)
    thatched = style['thatch'] and (kind == 'hovel' or (kind in ('tenement', 'house') and s.child('thatch').chance(thatch_p)))
    if thatched:
        roof, edge, thick, pitch = ('thatch_gold' if s.child('tg').chance(0.6) else 'thatch_grey'), 'thatch_edge', 0.3, s.child('p').uniform(48, 55)
        if roof == 'thatch_grey':
            edge = 'thatch_edge'
    elif style is STYLES['english'] and kind in ('merchant', 'inn') and s.child('slate').chance(0.4):
        roof, edge, thick, pitch = 'roof_slate', 'roof_edge', 0.11, s.child('p').uniform(44, 50)
    else:
        lo, hi = style['pitch']
        roof, edge, thick, pitch = _pick(s.child('tile'), style['tiles']), 'roof_edge', 0.11, s.child('p').uniform(lo, hi)
    plaster = _pick(s.child('plaster'), style['plaster'] if w > 0.2 else _PLASTER[4:7] + _PLASTER[:2])
    facade = _pick(s.child('facade'), style['facade'])
    if kind == 'hovel' and style is STYLES['english']:
        facade = 'timber'
    stone_storeys = 1 if (kind in ('merchant', 'inn') and s.child('stone').chance(0.45)) or (
        kind != 'hovel' and s.child('stone2').chance(style.get('stone_ground', 0.0))) else 0
    wall_styles = tuple(s.child('style', k).choice(('panel', 'close', 'grid'), (4.0, 1.0 + 3.0 * w, 1.0 + w)) for k in range(storeys_n))
    narrow = width < 5.6
    ridge = 'z' if (narrow and s.child('ridge').chance(style['ridge_z'])) or kind == 'tenement' and s.child('ridge').chance(style['ridge_z'] * 0.8) else 'x'
    if ridge == 'z' and width > 7.5:
        ridge = 'x'
    chimney = s.child('chim').choice(('side', 'ridge', 'ridge', 'none') if kind != 'hovel' else ('ridge', 'none'))
    shop = kind == 'shop'
    house = HouseSpec(
        width=width, depth=depth, storeys=heights, jetty=tuple(jetty), ridge_axis=ridge, pitch=pitch,
        roof=roof, roof_edge=edge, roof_thick=thick, plaster=plaster,
        timber=_pick(s.child('timber'), style.get('timber', (('oak_dark', 1.0),))),
        ground='plaster', stone_storeys=stone_storeys, facade=facade, stone=style['stone'], ext_stair=(style['ext_stair'] > 0 and storeys_n >= 2 and s.child('xs').chance(style['ext_stair'])), style=wall_styles, chimney=chimney,
        dormers=(1 + int(width > 6.5 and w > 0.35)) if ridge == 'x' and storeys_n >= (2 if style is STYLES['breton'] else 3) and kind != 'hovel' and not thatched and s.child('dor').chance(style['dormers']) else 0,
        shutters=_pick(s.child('shut'), style['shutters']) if kind != 'hovel' else None,
        door_x=s.child('door').uniform(0.08, 0.7), shop=shop, awning=(s.child('awn').choice(('awning_red', 'awning_blue', 'awning_green', 'awning_ochre')) if shop and s.child('awn2').chance(0.65) else None),
        sign=(shop or kind == 'inn') and s.child('sign').chance(0.55),
        flowers=False, window_boxes=0.1 + 0.4 * w * (0.5 + c), open_windows=0.2, ivy=min(0.75, (0.15 + 0.25 * (1.0 - c) * (0.4 + w)) * (1.9 if plan.world.style in ('fantasy', 'german') else 1.0)),
        pots=0.3 * w, lanterns=(1 if kind == 'shop' and s.child('lan').chance(0.4) else 2 if kind == 'inn' else 0),
        barrels=(1 if kind in ('shop', 'tenement') and s.child('bar').chance(0.35) else 2 if kind == 'inn' else 0),
        oriel=(s.child('oriel').uniform(0.3, 0.7) if storeys_n >= 2 and width > 5.4 and w > 0.45 and s.child('or2').chance(0.35) else None),
        arch=0.5 if kind == 'inn' else None,
        balcony=(s.child('bal').uniform(0.55, 0.9) if storeys_n >= 2 and width > 6.0 and kind != 'hovel' and s.child('bal2').chance(style.get('balcony', 0.06)) else None),
        plinth=s.child('plinth').uniform(0.35, 0.65),
        lit={'day': 0.0, 'dusk': 0.4, 'night': 0.55}.get(plan.world.mood, 0.0),
        hip=(ridge == 'x' and not thatched and kind != 'hovel' and s.child('hip').chance(0.3 if kind in ('merchant', 'inn') else 0.16)))
    if kind == 'inn':
        house = replace(house, storeys=house.storeys[:3] if len(house.storeys) >= 3 else house.storeys, door_x=0.05)
    # --- age: how long it has stood, from the town's year and where in the town it is
    oldest = 25.0 + 230.0 * (1.0 - a) ** 1.3
    years = float(min(oldest * s.child('years').uniform(0.25, 1.0), year - 1000.0))
    wear = float(np.clip(1.0 - math.exp(-years / 90.0) + 0.25 * (1.0 - w) * s.child('neglect').uniform(), 0.15, 1.0))
    # --- placement: the front stands on the frontage, extending into the plot
    p0, p1 = plot.front
    inward = plot.inward
    out = -inward
    yaw = math.atan2(out[0], out[1])
    corner = p1
    fitted = _fit_depth(plot, corner, inward, width, depth, MIN_DEPTH - crowd)
    along = -(p1 - p0) / max(plot.width, 1e-6)
    cut = 0.0
    step = 0.8 - 0.4 * crowd
    while fitted is None and width - cut - step >= MIN_WIDTH - crowd:
        # a plot cut to a wedge by its block holds a narrower house, at whichever end of the frontage it fits
        cut += step
        for shift in (0.0, cut):
            corner = p1 + along * shift
            fitted = _fit_depth(plot, corner, inward, width - cut, depth, MIN_DEPTH - crowd)
            if fitted is not None:
                break
    if fitted is None:
        return None
    width -= cut
    house = replace(house, depth=fitted, width=width)
    house = replace(house, pitch=_capped_pitch(house))
    if house.ridge_axis == 'x' and not house.hip and not thatched and kind != 'hovel':
        shape = s.child('rkind').uniform()
        if shape < 0.14:
            house = replace(house, roof_kind='half_hip')
        elif shape < 0.22:
            house = replace(house, roof_kind='gambrel')
    fantasy = plan.world.style in ('fantasy', 'german')
    if len(heights) >= 2 and width >= 5.4 and kind not in ('hovel',) and s.child('fgable').chance(0.42 if fantasy else 0.18):
        house = replace(house, front_gable=s.child('fgable', 'w').uniform(0.38, 0.55), front_gable_at=s.child('fgable', 'a').uniform(0.2, 0.8))
    if len(heights) >= 2 and width >= 5.0 and kind not in ('hovel', 'shop') and s.child('turret').chance(0.3 if plan.world.style == 'fantasy' else 0.08):
        house = replace(house, turret=1 if s.child('turret', 's').chance(0.5) else -1)
    wing_chance = {'merchant': 0.7, 'inn': 0.5, 'house': 0.45, 'shop': 0.4, 'tenement': 0.2}.get(kind, 0.0) * (1.0 - crowd)
    if fitted >= 8.0 and width >= 5.2 and s.child('wing').chance(wing_chance):
        # the wing takes its depth from the plot's: a main block of at least 5 m and a wing behind it fill what the plot holds
        wing_depth = min(s.child('wing', 'd').uniform(3.0, 4.6), fitted - 5.0)
        house = replace(house, depth=fitted - wing_depth, wing=s.child('wing', 'w').uniform(0.38, 0.58),
                        wing_side=(0 if (kind == 'merchant' and width >= 7.0 and s.child('wing', 'u').chance(0.5)) else 1 if s.child('wing', 's').chance(0.5) else -1),
                        wing_depth=wing_depth, wing_storeys=1 if len(heights) < 3 or s.child('wing', 'h').chance(0.6) else 2,
                        back_door=False)
    house = _specialise(house, kind, plot, plan, s, c, w, storeys_n, force_trade)
    cross_chance = {'merchant': 0.55, 'house': 0.5, 'inn': 0.45, 'shop': 0.4, 'tenement': 0.3}.get(kind, 0.0) * (1.3 if fantasy else 1.0) * (1.0 - 0.6 * crowd)
    if (plot.kind != 'wall' and house.depth >= 6.4 and width >= 5.6 and house.front_gable <= 0.0 and house.turret == 0 and house.arch is None
            and s.child('xwing').chance(cross_chance)):
        house = replace(house, cross_wing=s.child('xwing', 'w').uniform(0.34, 0.46), cross_wing_side=1 if s.child('xwing', 's').chance(0.5) else -1,
                        cross_wing_proj=s.child('xwing', 'p').uniform(1.6, 2.8), balcony=None, oriel=None)
    if kind == 'inn':
        house = _inn_form(house, s.child('inn-form'), fitted, width)
    # the depth the plot allows behind the front, which the annex may use beyond the main block's own
    available = _fit_depth(plot, corner, inward, width, plot.depth, 3.0) or fitted
    house = _outgrowths(house, kind, plot, s.child('outgrowth'), width, w, crowd, available)
    spec = BuildingSpec(plot.id, kind, house, (float(corner[0]), float(corner[1])), yaw, years, wear, plot)
    if house.annex_depth > 0.0 and not _annex_inside(spec):
        spec = replace(spec, house=replace(house, annex_depth=0.0))
    return _apply_override(spec, plan.override_for(plot.id)) if with_override else spec


#: The chance by kind of a lean-to annex on the back of a house that has no rear wing.
ANNEX_CHANCE = {'hovel': 0.35, 'tenement': 0.25, 'house': 0.3, 'shop': 0.3, 'merchant': 0.2}


def _outgrowths(house: HouseSpec, kind: str, plot: Plot, s: Stream, width: float, wealth: float, crowd: float, available: float) -> HouseSpec:
    """A house with the small volumes its plot and its household give it: a lean-to annex on the back, a bow window on the ground floor,
    and the doorway of a stone ground floor set back into the wall.
    """
    open_ground = 1.0 - crowd
    # the annex stands in what the plot has behind the house and, beyond that, takes depth from the main block, which keeps 4.6 m
    spare = max(0.0, available - house.depth)
    room = spare + max(0.0, house.depth - 4.6)
    if (house.wing == 0.0 and house.cross_wing == 0.0 and house.arch is None and not house.arcade and room >= 1.9
            and s.child('annex').chance(ANNEX_CHANCE.get(kind, 0.0) * open_ground)):
        depth = min(room, s.child('annex', 'd').uniform(2.0, 2.8))
        taken = max(0.0, depth - spare)
        house = replace(house, depth=house.depth - taken, annex_depth=depth, annex_span=s.child('annex', 'w').uniform(0.45, 0.85),
                        annex_side=s.child('annex', 's').choice((-1, 0, 1), (1.0, 0.6, 1.0)), back_door=False)
    if (kind in ('house', 'merchant', 'tenement') and plot.kind in ('main', 'street') and width >= 5.2 and not house.shop and not house.trade
            and not house.arcade and house.arch is None and house.cross_wing == 0.0 and not house.ext_stair and house.entrance
            and s.child('bay').chance(0.3 + 0.35 * wealth)):
        # on the side of the front away from the door
        house = replace(house, bay=0.72 if house.door_x < 0.4 else 0.27)
    flat_ground = house.stone_storeys >= 1 or house.facade == 'stone'
    if kind in ('house', 'merchant', 'civic', 'inn') and flat_ground and house.entrance and not house.arcade and s.child('recess').chance(0.4):
        house = replace(house, recess=s.child('recess', 'd').uniform(0.6, 0.9))
    return house


def _annex_inside(spec: BuildingSpec) -> bool:
    """Whether the annex's footprint lies inside the building's plot, to a tenth of its size."""
    assert spec.plot is not None
    annex = footprints(spec)[1]
    shrunk = annex + (annex.mean(axis=0) - annex) * 0.1
    return all(point_in_polygon(p, spec.plot.polygon) for p in shrunk)


def _inn_form(house: HouseSpec, s: Stream, depth: float, width: float) -> HouseSpec:
    """One of the shapes an inn takes: a coaching inn (a carriageway through the front, a wing along each side of the yard behind),
    a galleried inn (a timber gallery across the upper floor), a corner inn with a stair turret, or the plain block.
    """
    form = s.choice(('coaching', 'gallery', 'turret', 'plain'), (2.0, 2.0, 1.5, 1.0))
    if form == 'coaching' and depth >= 7.0 and width >= 9.0:
        wing_depth = min(s.uniform(3.0, 4.2), depth - 4.2)
        return replace(house, depth=depth - wing_depth, wing=s.uniform(0.28, 0.36), wing_side=0, wing_depth=wing_depth,
                       wing_storeys=len(house.storeys) - 1 if len(house.storeys) > 2 else 1, back_door=False, arch=0.5)
    if form == 'gallery' and len(house.storeys) >= 2 and width > 6.0:
        return replace(house, balcony=s.uniform(0.5, 0.9), oriel=None)
    if form == 'turret' and len(house.storeys) >= 2 and house.turret == 0:
        return replace(house, turret=1 if s.chance(0.5) else -1)
    return house


#: The tallest a roof rises above its walls, metres: a deep house gets a shallower pitch rather than a roof two storeys high.
MAX_ROOF_RISE = 3.9
MIN_PITCH = 28.0


def _capped_pitch(house: HouseSpec) -> float:
    """The house's pitch, lowered where its roof, of its kind and with its eaves, would lift the ridge above :data:`MAX_ROOF_RISE`."""
    span = house.depth if house.ridge_axis == 'x' else house.width

    def rise(pitch: float) -> float:
        return roof_rise(house.roof_kind, span, house.eave_overhang, pitch)

    if rise(house.pitch) <= MAX_ROOF_RISE:
        return house.pitch
    low, high = MIN_PITCH, house.pitch
    if rise(low) >= MAX_ROOF_RISE:
        return low
    for _ in range(24):
        middle = (low + high) / 2.0
        low, high = (middle, high) if rise(middle) <= MAX_ROOF_RISE else (low, middle)
    return low


def _fit_depth(plot: Plot, corner: np.ndarray, inward: np.ndarray, width: float, depth: float, least: float | None = None) -> float | None:
    """The deepest building up to ``depth`` and at least ``least`` (:data:`MIN_DEPTH`) whose side walls, along their length, lie inside the plot."""
    least = MIN_DEPTH if least is None else least
    step = 0.6 if least >= MIN_DEPTH else 0.3
    along = -(plot.front[1] - plot.front[0]) / max(plot.width, 1e-6)
    d = depth
    while d >= least:
        marks = (0.3, d * 0.5, d - 0.01)
        sides = [corner + along * inset + inward * t for t in marks for inset in (0.1, width - 0.1)]
        if all(point_in_polygon(p, plot.polygon) for p in sides):
            return d
        d -= step
    return None


def _apply_override(spec: BuildingSpec, patch: dict[str, Any]) -> BuildingSpec:
    """A plan's per-building patch: HouseSpec fields by name, plus ``years`` and ``scale``."""
    if not patch:
        return spec
    names = {f.name for f in dc_fields(HouseSpec)}
    house_changes: dict[str, Any] = {k: (tuple(v) if isinstance(v, list) else v) for k, v in patch.items() if k in names}
    house = replace(spec.house, **house_changes)
    if 'scale' in patch:
        house = replace(house, width=house.width * float(patch['scale']), depth=house.depth * float(patch['scale']))
    years = float(patch.get('years', spec.years))
    wear = float(np.clip(1.0 - math.exp(-years / 90.0), 0.1, 1.0)) if 'years' in patch else spec.wear
    return replace(spec, house=house, years=years, wear=wear, overridden=tuple(sorted(patch)))


def vary_neighbours(specs: list[BuildingSpec], seed: int, style_name: str = 'english') -> list[BuildingSpec]:
    """Make buildings that stand side by side differ: not the same colour, roof, wall or height as the one before.

    ``specs`` come in frontage order, so a building's neighbour is the previous spec of the same block and way
    whose plot touches it. Each is changed against the one before it as that was derived, so editing one
    building does not ripple down the street.
    """
    style = STYLES.get(style_name, STYLES['english'])
    out: list[BuildingSpec] = []
    last_by_run: dict[tuple[str, str], BuildingSpec] = {}
    for spec in specs:
        plot = spec.plot
        if plot is None:
            out.append(spec)
            continue
        key = (plot.block, plot.kind)
        before = last_by_run.get(key)
        last_by_run[key] = spec
        if before is None or before.plot is None or np.linalg.norm(before.plot.centre - plot.centre) > (before.plot.width + plot.width) * 0.9:
            out.append(spec)
            continue
        h, p = spec.house, before.house
        s = Stream(seed, 'vary', spec.id)
        changes: dict[str, Any] = {}
        if h.plaster == p.plaster:
            others = [name for name, _w in style['plaster'] if name != p.plaster]
            if others:
                changes['plaster'] = s.child('pl').choice(others)
        if h.roof == p.roof and not h.roof.startswith('thatch'):
            tiles = [name for name, _w in style['tiles'] if name != p.roof]
            if tiles:
                changes['roof'] = s.child('rf').choice(tiles)
        if h.facade == p.facade and s.child('fc').chance(0.5):
            options = [f for f, _w in style['facade'] if f != p.facade and f != 'stone'] if h.facade != 'stone' else []
            if options:
                changes['facade'] = s.child('fc2').choice(options)
        if len(h.storeys) == len(p.storeys) and s.child('hh').chance(0.6):
            wanted = len(h.storeys) + (1 if len(h.storeys) < 3 else -1)
            heights = tuple(h.storeys[k] if k < len(h.storeys) else 2.4 for k in range(wanted))
            changes['storeys'] = heights
            changes['jetty'] = tuple(h.jetty[k] if k < len(h.jetty) else 0.4 for k in range(wanted))
            changes['style'] = tuple(h.style[min(k, len(h.style) - 1)] for k in range(wanted))
        if h.ridge_axis == p.ridge_axis and h.width < 6.5 and s.child('rg').chance(0.5):
            changes['ridge_axis'] = 'z' if h.ridge_axis == 'x' else 'x'
        if h.shutters == p.shutters and s.child('sh').chance(0.7):
            choices = [c for c, _w in style['shutters'] if c != p.shutters]
            if choices:
                changes['shutters'] = s.child('sh2').choice(choices)
        out.append(replace(spec, house=replace(h, **changes)) if changes else spec)
    return out


#: The kinds of building that are drawn from shared designs; landmarks, inns and merchants' houses each stand alone.
INFILL = ('hovel', 'tenement', 'house', 'shop')


def pool_designs(specs: list[BuildingSpec], seed: int, designs: int) -> list[BuildingSpec]:
    """Have ordinary houses share designs: houses of one kind, width and height are copies of one of ``designs`` patterns.

    A group is a kind, a width to the metre, a number of storeys, thatch or tile, a ridge direction and roof form, and which of a wing, a gable bay, a turret and an annex the house has. A design's bow window and recessed door are the lead's, and its annex as deep as the shallowest in the group. A design is the first house (by plot id) of its group, made as wide and deep as the narrowest and shallowest house of the
    group so it fits every plot, and a wing as long and as deep as the smallest in the group, and the smallest jetties. ``specs`` come in frontage order; a
    house takes the next pattern when the one before it on the same run of frontage has the pattern it would have taken, so
    neighbours differ. Placement, plot and orientation stay each house's own.
    """
    if designs <= 0:
        return specs
    keys: dict[str, tuple[tuple[object, ...], int]] = {}
    last_by_run: dict[tuple[str, str], tuple[tuple[object, ...], int]] = {}
    for spec in specs:
        if spec.kind not in INFILL or spec.plot is None:
            continue
        h = spec.house
        group = (spec.kind, round(h.width), len(h.storeys), h.roof.startswith('thatch'), h.ridge_axis, h.hip, h.roof_kind,
                 h.wing_side if h.wing > 0.0 else 9, h.front_gable > 0.0, h.turret, h.trade, h.arcade, h.porch,
                 h.cross_wing_side if h.cross_wing > 0.0 else 9, h.annex_depth > 0.0)
        pattern = Stream(seed, 'pattern', spec.id).integer(0, designs - 1)
        run = (spec.plot.block, spec.plot.kind)
        if last_by_run.get(run) == (group, pattern):
            pattern = (pattern + 1) % designs
        last_by_run[run] = (group, pattern)
        keys[spec.id] = (group, pattern)
    members: dict[tuple[tuple[object, ...], int], list[BuildingSpec]] = {}
    for spec in specs:
        if spec.id in keys:
            members.setdefault(keys[spec.id], []).append(spec)
    made: dict[tuple[tuple[object, ...], int], tuple[BuildingSpec, HouseSpec]] = {}
    for key, group_specs in members.items():
        lead = min(group_specs, key=lambda b: b.id)
        width = min(b.house.width for b in group_specs)
        depth = min(b.house.depth for b in group_specs)
        jetty = tuple(min(b.house.jetty[i] for b in group_specs) for i in range(len(lead.house.jetty)))
        house = replace(lead.house, width=width, depth=depth, jetty=jetty)
        if house.cross_wing > 0.0 and depth - house.cross_wing_proj < MIN_DEPTH:
            house = replace(house, cross_wing_proj=depth - MIN_DEPTH)
            if house.cross_wing_proj < 0.8:
                house = replace(house, cross_wing=0.0, cross_wing_proj=0.0)
        if house.annex_depth > 0.0:
            # an annex stands in the depth the shallowest plot of the group leaves behind its house
            house = replace(house, annex_depth=min(b.house.annex_depth for b in group_specs))
        sides = {b.house.wing_side for b in group_specs}
        if any(b.house.wing <= 0.0 for b in group_specs) or len(sides) > 1:
            house = replace(house, wing=0.0, wing_depth=0.0, back_door=True)
        else:
            house = replace(house, wing=min(b.house.wing for b in group_specs), wing_depth=min(b.house.wing_depth for b in group_specs))
        made[key] = (lead, replace(house, pitch=_capped_pitch(house)))
    out = []
    for spec in specs:
        if spec.id not in keys:
            out.append(spec)
            continue
        lead, house = made[keys[spec.id]]
        out.append(replace(spec, house=house, years=lead.years, wear=lead.wear))
    return out


def footprints(spec: BuildingSpec) -> list[np.ndarray]:
    """The ground a building occupies as (4, 2) corner arrays, with its jetties and rear wings: the main block, then each wing, then a
    cross wing at the frontage.
    """
    h = spec.house
    origin = np.array(spec.origin)
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)
    x_axis, z_axis = np.array([c, -s]), np.array([s, c])
    front = sum(h.jetty)

    def rect(x0: float, x1: float, z0: float, z1: float) -> np.ndarray:
        return np.array([origin + x_axis * x0 + z_axis * z1, origin + x_axis * x1 + z_axis * z1,
                         origin + x_axis * x1 + z_axis * z0, origin + x_axis * x0 + z_axis * z0])

    crossed = h.cross_wing > 0.0 and h.cross_wing_proj >= 0.8
    set_back = h.cross_wing_proj if crossed else 0.0
    out = [rect(0.0, h.width, -h.depth - 0.0, front - set_back)]
    if h.wing > 0.0 and h.wing_depth > 0.0:
        wide = h.width * h.wing
        sides = ((0.0, wide), (h.width - wide, h.width))
        chosen = sides if h.wing_side == 0 else (sides[1],) if h.wing_side > 0 else (sides[0],)
        out.extend(rect(x0, x1, -h.depth - h.wing_depth, -h.depth) for x0, x1 in chosen)
    if crossed:
        wide = max(3.2, h.width * h.cross_wing)
        x0, x1 = (0.0, wide) if h.cross_wing_side < 0 else (h.width - wide, h.width)
        out.append(rect(x0, x1, -h.depth, front))
    if h.annex_depth > 0.8:
        from openglcontext_towns.annexes import annex_span_x
        a0, a1 = annex_span_x(h)
        out.append(rect(a0, a1, -h.depth - h.annex_depth, -h.depth))
    if h.bay is not None:
        # the bow window's projection stands in front of the ground floor
        wide = 2.0
        b0 = max(0.4, min(h.width - wide - 0.4, h.bay * h.width - wide / 2))
        out.append(rect(b0, b0 + wide, 0.0, 0.7))
    return out


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two convex quadrilaterals share more than an edge (a separating-axis test)."""
    for poly in (a, b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            axis /= max(float(np.linalg.norm(axis)), 1e-12)
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() + 0.05 or pb.max() <= pa.min() + 0.05:
                return False
    return True


#: The narrowest and the shallowest a building is made to be when it is fitted to the ground it is given, metres.
MIN_WIDTH = 3.4
MIN_DEPTH = 4.0
#: The storeys a fully crowded town's houses gain: one, and a second for two in five.
CROWDED_STOREYS = 1.4
#: The most storeys a house on crowded ground is built to, a plot 6.5 m wide or more one more.
CROWDED_LIMIT = 4


def _set_back(spec: BuildingSpec, by: float) -> BuildingSpec:
    """``spec`` standing ``by`` metres back from the frontage, its depth lessened to keep its back wall where it was."""
    plot = spec.plot
    inward = plot.inward if plot is not None else -np.array([math.sin(spec.yaw), math.cos(spec.yaw)])
    house = replace(spec.house, depth=spec.house.depth - by)
    return replace(spec, house=house, origin=(float(spec.origin[0] + inward[0] * by), float(spec.origin[1] + inward[1] * by)))


def _narrowed(spec: BuildingSpec, by: float, far: bool) -> BuildingSpec:
    """``spec`` ``by`` metres narrower, the side the origin is on kept (or, with ``far``, the other side)."""
    house = replace(spec.house, width=spec.house.width - by)
    if not far:
        return replace(spec, house=house)
    x_axis = np.array([math.cos(spec.yaw), -math.sin(spec.yaw)])
    return replace(spec, house=house, origin=(float(spec.origin[0] + x_axis[0] * by), float(spec.origin[1] + x_axis[1] * by)))


def _smaller(spec: BuildingSpec, *, set_back: bool = False) -> Iterator[BuildingSpec]:
    """Versions of ``spec`` for a lot that cannot hold it, each smaller than the one before: without its rear wing, then
    shallower, then (with ``set_back``) standing back from the frontage, then narrower on either side.
    """
    h = spec.house
    base = spec
    # on crowded ground a lot is built on whatever its shape: houses may be shallower and narrower there
    crowd = spec.plot.crowding if spec.plot is not None else 0.0
    least_depth, least_width = MIN_DEPTH - crowd, MIN_WIDTH - crowd
    if h.wing > 0.0 or h.cross_wing > 0.0 or h.annex_depth > 0.0 or h.bay is not None:
        # the volumes that stand out of the box go first: the annex, the bay and the wings
        base = replace(spec, house=replace(h, wing=0.0, wing_depth=0.0, back_door=True if h.wing > 0.0 or h.annex_depth > 0.0 else h.back_door,
                                           cross_wing=0.0, cross_wing_proj=0.0, annex_depth=0.0, bay=None))
        yield base
    if set_back:
        for by in (0.4, 0.8, 1.2, 1.6, *((2.0, 2.4, 3.0) if crowd > 0.0 else ())):
            if base.house.depth - by >= least_depth:
                yield _set_back(base, by)
    depth = base.house.depth
    while depth - 0.6 >= least_depth - 1e-9 and not set_back:
        depth -= 0.6
        yield replace(base, house=replace(base.house, depth=max(least_depth, depth)))
    for by in (0.8, 1.6, 2.4, 3.2, 4.0, 5.0, *((6.0, 7.0) if crowd > 0.0 else ())):
        if base.house.width - by < least_width:
            break
        yield _narrowed(base, by, far=False)
        yield _narrowed(base, by, far=True)


def resolve_overlaps(specs: list[BuildingSpec]) -> list[BuildingSpec]:
    """Buildings in frontage order, none standing inside another: a building that meets an earlier one is made smaller (see
    :func:`_smaller`) until it fits beside it, and is dropped only if the smallest version still does not.
    """
    accepted: dict[tuple[int, int], list[tuple[BuildingSpec, list[np.ndarray]]]] = {}
    out: list[BuildingSpec] = []
    cell = 30.0

    def clear(candidate: BuildingSpec) -> bool:
        cx, cz = int(candidate.origin[0] // cell), int(candidate.origin[1] // cell)
        nearby = [item for dx in (-1, 0, 1) for dz in (-1, 0, 1) for item in accepted.get((cx + dx, cz + dz), ())]
        shapes = footprints(candidate)
        return not any(_overlap(a, b) for _other, theirs in nearby for a in shapes for b in theirs)

    for spec in specs:
        fitted: BuildingSpec | None = spec if clear(spec) else next((v for v in _smaller(spec) if clear(v)), None)
        if fitted is None:
            continue
        out.append(fitted)
        accepted.setdefault((int(fitted.origin[0] // cell), int(fitted.origin[1] // cell)), []).append((fitted, footprints(fitted)))
    return out


def clear_of_roads(specs: list[BuildingSpec], roads: Sequence[tuple[float, np.ndarray]]) -> list[BuildingSpec]:
    """The buildings none of whose footprint lies over a road: ``roads`` are (half width, centreline) pairs.

    A building fronting a way stands at its edge, a half width from the centreline. One that reaches further in, because a
    plot's side runs along the way or two blocks' lanes cross, is set back or made narrower until it clears, and is dropped only
    if the smallest version still reaches the road.
    """
    from openglcontext_towns.geometry import distance_to_polyline

    def blocked(spec: BuildingSpec) -> bool:
        samples = np.concatenate([np.concatenate([shape, shape.mean(axis=0, keepdims=True), (shape + np.roll(shape, -1, axis=0)) / 2.0])
                                  for shape in footprints(spec)])
        low, high = samples.min(axis=0), samples.max(axis=0)
        for half, line in roads:
            reach = half + 1.0
            if (line[:, 0].max() < low[0] - reach or line[:, 0].min() > high[0] + reach
                    or line[:, 1].max() < low[1] - reach or line[:, 1].min() > high[1] + reach):
                continue
            if float(distance_to_polyline(samples, line).min()) < half - 0.4:
                return True
        return False

    out = []
    for spec in specs:
        fitted = spec if not blocked(spec) else next((v for v in _smaller(spec, set_back=True) if not blocked(v)), None)
        if fitted is not None:
            out.append(fitted)
    return out


#: The least footprint, in square metres, of a house that is a tavern: its common room needs tables with room to sit at them.
TAVERN_FOOTPRINT = 34.0

#: A shop's trade, by weight; the smithy and the potter are for the edges of town, the baker and the draper for the middle.
SHOP_TRADES = (('bakery', 3.0), ('butcher', 2.0), ('chandler', 1.5), ('potter', 1.0), ('draper', 1.5), ('smithy', 1.2))


def _specialise(house: HouseSpec, kind: str, plot: Plot, plan: TownPlan, s: Stream, c: float, w: float, storeys_n: int,
                force_trade: str | None = None) -> HouseSpec:
    """The features that give a kind of building its look: a civic hall's stone and steps, an arcade, a trade's front, a porch."""
    on_street = plot.kind in ('main', 'street')
    trade = ''
    if kind == 'shop':
        table = [(name, weight * (0.35 if (name == 'smithy' and c > 0.5) or (name == 'draper' and c < 0.3) else 1.0)) for name, weight in SHOP_TRADES]
        trade = force_trade or s.child('trade').choice([t[0] for t in table], [t[1] for t in table])
    elif kind == 'inn':
        trade = 'inn'
    elif kind in ('house', 'tenement') and on_street and house.width * house.depth >= TAVERN_FOOTPRINT and s.child('ale').chance(0.1):
        trade = 'tavern'
    if trade:
        house = replace(house, trade=trade)
    if trade == 'smithy':
        house = replace(house, chimney='side', ground='stone', stone_storeys=max(house.stone_storeys, 1))
    if trade == 'bakery':
        house = replace(house, chimney='side')
    if kind == 'civic':
        n = storeys_n
        house = replace(house, facade='stone', ground='stone', stone_storeys=n, roof='roof_slate' if plan.world.style != 'italian' else house.roof, roof_edge='roof_edge', roof_thick=0.11,
                        ridge_axis='x', hip=True, roof_kind='gable', pitch=min(house.pitch, 38.0), shutters=None, ivy=0.02, pots=0.0,
                        window_boxes=0.0, flowers=False, open_windows=0.0, front_gable=0.34, front_gable_at=0.5, turret=0, oriel=None,
                        balcony=None, arch=None, door_x=0.5 - 0.5 / max(house.width, 4.0), chimney='ridge', dormers=0, civic=True,
                        clock=s.child('clock').chance(0.55), style=('panel',) * n, lanterns=2, barrels=0, awning=None, shop=False,
                        sign=False, wing=0.0, wing_depth=0.0, back_door=True, ext_stair=False, plinth=0.0)
    arcade_chance = {'civic': 0.55, 'merchant': 0.6 if c > 0.5 else 0.3, 'inn': 0.2}.get(kind, 0.0)
    # the streets round the square are arcaded as the main road is
    if (plot.kind == 'main' or (plot.kind == 'street' and c > 0.5)) and house.width >= 7.5 and len(house.storeys) >= 2 and not house.ext_stair \
            and s.child('arcade').chance(arcade_chance):
        jetty = (-2.4, 2.4, *([0.0] * (len(house.jetty) - 2)))
        storeys = (max(house.storeys[0], 3.5), *house.storeys[1:])
        house = replace(house, arcade=True, jetty=jetty[:len(house.jetty)], storeys=storeys, arch=None, entrance=True, shop=False, sign=False,
                        awning=None, oriel=None, balcony=None)
    if (kind in ('house', 'merchant', 'tenement') and on_street and not house.arcade and not house.shop and not trade
            and house.width >= 4.6 and s.child('porch').chance(0.22)):
        house = replace(house, porch=True)
    return house


def space_civic(specs: list[BuildingSpec], apart: float = 45.0) -> list[BuildingSpec]:
    """Civic halls at least ``apart`` metres from one another: a hall within that of an earlier one is a stone merchant's house."""
    kept: list[np.ndarray] = []
    out = []
    for spec in specs:
        if spec.kind == 'civic':
            here = np.array(spec.origin)
            if any(float(np.linalg.norm(here - other)) < apart for other in kept):
                h = spec.house
                n = len(h.storeys)
                jetty = (0.0, *([0.3] * (n - 1)))
                spec = replace(spec, kind='merchant', house=replace(h, civic=False, clock=False, arcade=False, jetty=jetty, hip=False, entrance=True))
            else:
                kept.append(here)
        out.append(spec)
    return out
