"""The storeroom's racks of material-component bottles: stepped oak racks and a drilled block, each holding dozens of bottles that are separate items.

A rack is a piece (``store_vial_rack_a``, ``store_vial_rack_b``, ``store_vial_block``) drawn without its bottles; :func:`slots` gives the place of every bottle's base relative to
the rack's origin, which is the middle of its footprint on the board it stands on, its front toward +z. The bottles are items of eight kinds (``comp_*``), drawn by
:func:`~openglcontext_towns.heroes.furnishings_shop_glass.vessel` in the shapes and glass of a chemist's shelf, and every bottle of a kind shares one mesh.
"""
from __future__ import annotations

from dataclasses import dataclass

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import box, massing, revolve
from openglcontext_towns.heroes.furnishings_shop import item, piece
from openglcontext_towns.heroes.furnishings_shop_glass import vessel

__all__ = ['BOTTLES', 'RACKS', 'RACK_SIZES', 'slots', 'Bottle']


@dataclass(frozen=True)
class Bottle:
    """One kind of component bottle: how it is drawn and what a game reads of it."""

    name: str
    display: str
    price: int
    tags: tuple[str, ...]
    shape: str
    radius: float
    height: float
    glass: str
    liquid: str
    closure: str = 'cork'
    seal: str = 'seal_red'
    twine: bool = False
    label: str | None = 'label_neat'
    fill: float = 0.75
    notes: str = ''


#: The eight kinds of component bottle.
BOTTLES: tuple[Bottle, ...] = (
    Bottle('comp_nightshade', 'Distilled nightshade', 22, ('component', 'poison', 'plant'), 'phial', 0.017, 0.12, 'vessel_glass_blue', 'potion_violet', notes='a tall phial of blue glass holding a violet distillate'),
    Bottle('comp_quicksilver', 'Quicksilver', 48, ('component', 'metal', 'reagent'), 'flask', 0.026, 0.1, 'vessel_glass_clear', 'murk_pale', 'wax', 'seal_black', notes='a pear-shaped flask of silver liquid under black wax'),
    Bottle('comp_ember_oil', 'Ember oil', 28, ('component', 'oil', 'fire'), 'round', 0.03, 0.09, 'vessel_glass_amber', 'potion_amber', twine=True, notes='a round bottle of amber glass holding a glowing oil'),
    Bottle('comp_moss_tincture', 'Grave-moss tincture', 16, ('component', 'plant', 'tincture'), 'squat', 0.028, 0.08, 'vessel_glass_green', 'murk_green', twine=True, notes='a squat green jar of cloudy tincture tied with twine'),
    Bottle('comp_bone_dust', 'Bone dust', 12, ('component', 'bone', 'powder'), 'squat', 0.027, 0.075, 'vessel_glass_smoke', 'murk_pale', 'wax', 'seal_red', notes='a smoked-glass jar of grey powder sealed with red wax'),
    Bottle('comp_cinnabar', 'Cinnabar', 32, ('component', 'mineral', 'pigment'), 'phial', 0.018, 0.11, 'vessel_glass_clear', 'murk_red', 'wire', notes='a clear phial of red mineral held shut with wire'),
    Bottle('comp_marsh_water', 'Marsh water', 9, ('component', 'water', 'swamp'), 'round', 0.028, 0.085, 'vessel_glass_green', 'murk_brown', label='label_spiky', notes='a green bottle of brown water with a label in an angular hand'),
    Bottle('comp_star_tears', 'Star tears', 66, ('component', 'water', 'divination'), 'phial', 0.016, 0.1, 'vessel_glass_clear', 'potion_teal', 'wire', notes='a clear phial of a glowing teal liquid, held shut with wire'),
)


def _register(bottle: Bottle) -> None:
    size = (2 * bottle.radius + 0.004, bottle.height + 0.02, 2 * bottle.radius + 0.004)

    def build(f: Frame) -> None:
        vessel(f, 0.0, 0.0, 0.0, shape=bottle.shape, radius=bottle.radius, height=bottle.height, glass=bottle.glass, liquid=bottle.liquid, fill=bottle.fill, closure=bottle.closure,
               seal=bottle.seal, twine=bottle.twine, label=bottle.label)

    item(bottle.name, size, bottle.display, bottle.price, bottle.tags, bottle.glass, bottle.notes)(build)


for _bottle in BOTTLES:
    _register(_bottle)


#: The width, height and depth of each rack without its bottles.
RACK_SIZES: dict[str, tuple[float, float, float]] = {'store_vial_rack_a': (0.92, 0.2, 0.33), 'store_vial_rack_b': (0.96, 0.28, 0.4), 'store_vial_block': (0.46, 0.04, 0.3)}
#: Every rack's name, in the order of its capacity.
RACKS = ('store_vial_block', 'store_vial_rack_a', 'store_vial_rack_b')

#: The stepped racks: bottles to a step, steps, the spacing of the bottles and the depth and rise of a step.
_STEPPED = {'store_vial_rack_a': (8, 3, 0.1, 0.1, 0.08), 'store_vial_rack_b': (10, 4, 0.09, 0.09, 0.08)}
_BASE = 0.04
_BLOCK = (6, 4, 0.07)


def slots(name: str) -> list[tuple[float, float, float]]:
    """The ``(x, y, z)`` of the base of each bottle the rack ``name`` holds, from its origin; the front row first."""
    out: list[tuple[float, float, float]] = []
    if name == 'store_vial_block':
        cols, rows, pitch = _BLOCK
        for r in range(rows):
            for c in range(cols):
                out.append(((c - (cols - 1) / 2.0) * pitch, _BASE, (r - (rows - 1) / 2.0) * -pitch))
        return out
    per, steps, pitch, depth, rise = _STEPPED[name]
    w, _h, d = RACK_SIZES[name]
    for s in range(steps):
        z = d / 2.0 - 0.07 - s * depth
        for c in range(per):
            out.append(((c - (per - 1) / 2.0) * pitch, _BASE + s * rise, z))
    return out


def _holes(f: Frame, name: str) -> None:
    """A dark ring on the board round the foot of each bottle: the hole it stands in."""
    if f.detail >= 1:
        return
    for x, y, z in slots(name):
        revolve(f, 'plain_dark', (x, y, z), [(0.0, 0.001), (0.03, 0.001), (0.03, 0.0)], 8)


def _stepped(f: Frame, name: str) -> None:
    per, steps, pitch, depth, rise = _STEPPED[name]
    w, h, d = RACK_SIZES[name]
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    for sx in (-1.0, 1.0):
        # a cheek at each end, stepped up toward the back
        for s in range(steps):
            z1 = d / 2.0 - 0.01 - s * depth
            box(f, 'oak_dark', (sx * (w / 2 - 0.02) - 0.02, 0.0, z1 - depth - 0.01 if s == steps - 1 else z1 - depth), (sx * (w / 2 - 0.02) + 0.02, _BASE + s * rise - 0.001, z1), grain=0)
    for s in range(steps):
        z1 = d / 2.0 - 0.01 - s * depth
        z0 = z1 - depth - (0.01 if s == steps - 1 else 0.0)
        box(f, 'oak_mid', (-w / 2, _BASE + s * rise - 0.02, z0), (w / 2, _BASE + s * rise, z1), bevel=0.003, grain=0)
        box(f, 'oak_dark', (-w / 2, _BASE + s * rise - 0.02, z1), (w / 2, _BASE + s * rise + 0.012, z1 + 0.012), grain=0)
        box(f, 'oak_dark', (-w / 2, 0.0, z0), (w / 2, _BASE + s * rise - 0.02, z0 + 0.012), grain=0)
    z_back = d / 2.0 - 0.01 - steps * depth
    box(f, 'oak_dark', (-w / 2, 0.0, z_back - 0.012), (w / 2, h, z_back), grain=1)
    _holes(f, name)


@piece('store_vial_rack_a', RACK_SIZES['store_vial_rack_a'], 'a rack of oak in three steps, each step a board with a front lip and a ring of dark holes where a bottle stands; made for twenty-four bottles')
def store_vial_rack_a(f: Frame) -> None:
    _stepped(f, 'store_vial_rack_a')


@piece('store_vial_rack_b', RACK_SIZES['store_vial_rack_b'], 'a rack of oak in four steps for forty bottles, the steps rising 8 cm each toward a back board, with stepped end cheeks')
def store_vial_rack_b(f: Frame) -> None:
    _stepped(f, 'store_vial_rack_b')


@piece('store_vial_block', RACK_SIZES['store_vial_block'], 'a block of oak drilled in four rows of six, holding twenty-four small bottles, with a rail along the back')
def store_vial_block(f: Frame) -> None:
    w, h, d = RACK_SIZES['store_vial_block']
    box(f, 'oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2), bevel=0.004 if f.detail == 0 else 0.0, grain=0)
    if f.detail >= 2:
        return
    box(f, 'oak_dark', (-w / 2, h, -d / 2), (w / 2, h + 0.01, -d / 2 + 0.012), grain=0)
    _holes(f, 'store_vial_block')
