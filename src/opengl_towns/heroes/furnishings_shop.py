"""The registry of the magic shop's furnishings, and the strange components that stand on its shelves.

A piece is a function that draws a model at the origin of a :class:`~opengl_towns.frame.Frame`, as in
:mod:`opengl_towns.heroes.furnishings_base`. Pieces that can be bought or sold are items: :func:`item` registers one with the facts a game
reads from the node that places it (``extras.item``: name, kind, price and tags). The shop's own registry is ``SHOP_PIECES``; its models are
built by :func:`shop_model`, each at three levels, the coarsest a single box.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import Furnishing, bar, box, revolve
from opengl_towns.heroes.furnishings_shop_glass import vessel
from opengl_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, ring, spiral, tube
from opengl_towns.heroes.model import Model, build_model
from opengl_towns.materials import MaterialLibrary

__all__ = ['SHOP_PIECES', 'SHOP_ITEMS', 'Item', 'piece', 'item', 'shop_model', 'sphere', 'LEVELS']

#: The levels every piece is built at.
LEVELS = (0, 1, 2)


@dataclass(frozen=True)
class Item:
    """What a game reads of something that can be bought or sold: its kind, display name, price in copper and tags."""

    kind: str
    name: str
    price: int
    tags: tuple[str, ...] = field(default_factory=tuple)


#: Every piece of the shop by name.
SHOP_PIECES: dict[str, Furnishing] = {}
#: The pieces that are items, by name.
SHOP_ITEMS: dict[str, Item] = {}


def piece(name: str, size: tuple[float, float, float], notes: str) -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the piece ``name`` of the given size (width, height, depth)."""

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        if name in SHOP_PIECES:
            raise ValueError('piece %r is registered twice' % name)
        SHOP_PIECES[name] = Furnishing(name, build, size, notes)
        return build

    return register


def item(name: str, size: tuple[float, float, float], display: str, price: int, tags: Sequence[str], mass: str, notes: str = '') -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as an item: a piece that is also for sale.

    ``mass`` is the material of the single box the coarsest level is drawn as. A level 0 or 1 builder draws the item standing on the floor
    and centred on its footprint.
    """

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        w, h, d = size

        def drawn(frame: Frame) -> None:
            if frame.detail >= 2:
                frame.box(mass, np.array([-w / 2, 0.0, -d / 2]), np.eye(3), (w, h, d), faces='xXYzZ')
                return
            build(frame)

        piece(name, size, notes or display)(drawn)
        SHOP_ITEMS[name] = Item(name, display, price, tuple(tags))
        return build

    return register


def shop_model(library: MaterialLibrary, name: str) -> Model:
    """The piece ``name`` built at levels 0, 1 and 2."""
    return build_model(library, name, SHOP_PIECES[name].build, levels=LEVELS)


def sphere(f: Frame, material: str, centre: Sequence[float], radius: float, count: int = 10, *, squash: float = 1.0) -> None:
    """A ball of ``radius`` about ``centre``, ``squash`` times as tall as it is wide."""
    rings = 4 if f.detail == 0 else 3
    cx, cy, cz = centre
    profile = [(radius * math.sin(math.pi * k / rings), -radius * squash * math.cos(math.pi * k / rings)) for k in range(rings + 1)]
    revolve(f, material, (cx, cy, cz), profile, count if f.detail == 0 else max(5, count // 2))


# ------------------------------------------------------------------------------------------------ the components


@item('eye_jar', (0.1, 0.13, 0.1), 'Jar of preserved eyes', 45, ('component', 'eye', 'preserved'), 'glass_clear', 'a squat jar of murky green brine, corked and tied, with three eyes looking out')
def eye_jar(f: Frame) -> None:
    v = vessel(f, 0.0, 0.0, 0.0, shape='squat', radius=0.05, height=0.12, glass='vessel_glass_clear', liquid='murk_green', fill=0.86, closure='cork', label='label_neat', twine=True)
    for k, (dx, dy, dz) in enumerate(((0.0, 0.04, 0.0), (0.02, 0.066, 0.014), (-0.02, 0.088, -0.01))):
        r = 0.017
        ellipsoid(f, 'ws_eyeball', (dx, dy, dz), (r, r, r), count=10 if f.detail == 0 else 6, rows=6 if f.detail == 0 else 4)
    assert v.fill_y > 0.1


@item('jar_odd', (0.1, 0.135, 0.1), 'Jar, label in another hand', 1, ('component', 'unlabelled', 'unknown'), 'jar_glass', 'a smoked-glass jar of violet liquid with a pale thing in it, sealed in black wax, its label in a tall angular hand')
def jar_odd(f: Frame) -> None:
    vessel(f, 0.0, 0.0, 0.0, shape='squat', radius=0.05, height=0.12, glass='vessel_glass_smoke', liquid='potion_violet', fill=0.9, closure='wax', seal='seal_black', label='label_spiky')
    ellipsoid(f, 'skin_pale', (0.0, 0.055, 0.0), (0.024, 0.026, 0.02), count=10 if f.detail == 0 else 6, rows=6 if f.detail == 0 else 4)
    if f.detail == 0:
        ellipsoid(f, 'glint_green', (0.0, 0.063, 0.0185), (0.006, 0.006, 0.004), count=6, rows=4)


@item('monkey_head', (0.14, 0.17, 0.1), 'Shrunken monkey head', 120, ('component', 'monkey', 'cursed'), 'skin_dried', 'a dried head on a cord, the lips sewn shut')
def monkey_head(f: Frame) -> None:
    sphere(f, 'skin_dried', (0.0, 0.1, 0.0), 0.05, 10, squash=1.15)
    box(f, 'fur_dark', (-0.052, 0.14, -0.052), (0.052, 0.17, 0.052), bevel=0.01)
    for sx in (-1.0, 1.0):
        sphere(f, 'skin_dried', (sx * 0.055, 0.1, 0.0), 0.016, 6)
        if f.detail == 0:
            sphere(f, 'plain_dark', (sx * 0.02, 0.115, 0.043), 0.008, 5)
    if f.detail == 0:
        box(f, 'bone', (-0.025, 0.063, 0.045), (0.025, 0.071, 0.05))
        bar(f, 'rope_silk', (0.0, 0.0, 0.0), (0.0, 0.05, 0.0), 0.01, 0.01)
    box(f, 'oak_dark', (-0.04, 0.0, -0.04), (0.04, 0.03, 0.04), bevel=0.005)


def _phial(f: Frame, shape: str, radius: float, height: float, glass: str, potion: str, closure: str, **kw: object) -> None:
    vessel(f, 0.0, 0.0, 0.0, shape=shape, radius=radius, height=height, glass=glass, liquid='potion_' + potion, fill=0.72, closure=closure, **kw)  # type: ignore[arg-type]


@item('vial_teal', (0.033, 0.115, 0.033), 'Vial of teal shimmer', 30, ('potion', 'shimmer'), 'glint_teal', 'a tall phial of blue glass, corked, holding a liquid that shimmers teal')
def vial_teal(f: Frame) -> None:
    _phial(f, 'phial', 0.016, 0.105, 'vessel_glass_blue', 'teal', 'cork')


@item('vial_violet', (0.05, 0.1, 0.05), 'Vial of violet shimmer', 38, ('potion', 'shimmer'), 'glint_violet', 'a pear-shaped flask sealed in black wax, holding a liquid that shimmers violet')
def vial_violet(f: Frame) -> None:
    _phial(f, 'flask', 0.025, 0.085, 'vessel_glass_clear', 'violet', 'wax', seal='seal_black')


@item('vial_amber', (0.06, 0.09, 0.06), 'Vial of amber shimmer', 25, ('potion', 'shimmer'), 'glint_amber', 'a round apothecary bottle of amber glass, corked and tied, holding a liquid that shimmers amber')
def vial_amber(f: Frame) -> None:
    _phial(f, 'round', 0.029, 0.08, 'vessel_glass_amber', 'amber', 'cork', twine=True)


@item('vial_green', (0.035, 0.11, 0.035), 'Vial of green shimmer', 34, ('potion', 'shimmer'), 'glint_green', 'a phial of green glass held shut with iron wire, holding a liquid that shimmers green')
def vial_green(f: Frame) -> None:
    _phial(f, 'phial', 0.017, 0.1, 'vessel_glass_green', 'green', 'wire')


@item('guano_bowl', (0.22, 0.1, 0.22), 'Bowl of bat guano', 6, ('component', 'bat', 'reagent'), 'clay_pot', 'a clay bowl heaped with dark balls')
def guano_bowl(f: Frame) -> None:
    n = 12 if f.detail == 0 else 7
    r, h = 0.11, 0.06
    revolve(f, 'clay_pot', (0.0, 0.0, 0.0), [(r * 0.4, 0.0), (r * 0.72, h * 0.35), (r, h), (r * 0.9, h), (r * 0.62, h * 0.4)], n)
    stream = np.random.default_rng(3)
    for _k in range(12 if f.detail == 0 else 6):
        a = stream.uniform(0, 2 * math.pi)
        d = stream.uniform(0, r * 0.62)
        sphere(f, 'guano', (d * math.cos(a), h * 0.55 + 0.02 * (1 - d / r), d * math.sin(a)), 0.026, 6)


@item('mandrake_root', (0.17, 0.22, 0.07), 'Mandrake root', 80, ('component', 'plant', 'scream'), 'root', 'a forked root shaped like a small person')
def mandrake_root(f: Frame) -> None:
    sphere(f, 'root', (0.0, 0.17, 0.0), 0.035, 8, squash=1.2)
    box(f, 'root', (-0.03, 0.07, -0.025), (0.03, 0.14, 0.025), bevel=0.01)
    for sx in (-1.0, 1.0):
        bar(f, 'root', (sx * 0.02, 0.08, 0.0), (sx * 0.035, 0.0, 0.01), 0.025, 0.02)
        bar(f, 'root', (sx * 0.03, 0.13, 0.0), (sx * 0.075, 0.07, 0.02), 0.018, 0.016)
    for k in range(3):
        bar(f, 'leaf_dark', (0.0, 0.2, 0.0), (-0.03 + k * 0.03, 0.22, 0.0), 0.014, 0.005)


@item('dried_frogs', (0.24, 0.03, 0.15), 'Dried frogs, a string', 12, ('component', 'frog'), 'frog_dried', 'three flattened frogs strung on a cord')
def dried_frogs(f: Frame) -> None:
    for k in range(3):
        x = -0.065 + k * 0.065
        box(f, 'frog_dried', (x - 0.025, 0.0, -0.05), (x + 0.025, 0.014, 0.05), bevel=0.004)
        sphere(f, 'frog_dried', (x, 0.012, 0.056), 0.016, 6)
        for sx in (-1.0, 1.0):
            bar(f, 'frog_dried', (x + sx * 0.02, 0.01, 0.03), (x + sx * 0.05, 0.01, 0.06), 0.012, 0.006)
            bar(f, 'frog_dried', (x + sx * 0.02, 0.01, -0.04), (x + sx * 0.045, 0.01, -0.075), 0.012, 0.006)
    bar(f, 'rope_silk', (-0.1, 0.014, 0.0), (0.1, 0.014, 0.0), 0.006, 0.006)


@item('newt_jar', (0.09, 0.12, 0.09), 'Jar of newts', 18, ('component', 'newt', 'preserved'), 'glass_clear', 'a round green-glass jar of amber spirits with a newt coiled in it')
def newt_jar(f: Frame) -> None:
    vessel(f, 0.0, 0.0, 0.0, shape='round', radius=0.045, height=0.11, glass='vessel_glass_green', liquid='murk_amber', fill=0.82, closure='cork', label='label_neat', twine=True)
    path = spiral((0.0, 0.026, 0.0), 0.02, 1.4, 0.035, 10 if f.detail == 0 else 6)
    tube(f, 'newt', path, [0.0, 0.006, 0.008, 0.008, 0.007, 0.007, 0.006, 0.005, 0.004, 0.0][:len(path)] if len(path) == 10 else 0.006, count=6 if f.detail == 0 else 4)
    ellipsoid(f, 'newt', (float(path[-1][0]), float(path[-1][1]), float(path[-1][2])), (0.009, 0.006, 0.007), count=6, rows=4)


@item('spider_bundle', (0.14, 0.062, 0.1), 'Case of dried spiders', 22, ('component', 'spider'), 'oak_dark', 'a shallow oak case with a glass lid, a few dried spiders pinned on cork')
def spider_bundle(f: Frame) -> None:
    w, h, d = 0.14, 0.05, 0.1
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, 0.03, d / 2), bevel=0.003, grain=0)
    box(f, 'cork', (-w / 2 + 0.008, 0.03, -d / 2 + 0.008), (w / 2 - 0.008, 0.034, d / 2 - 0.008))
    for sx in (-1.0, 1.0):
        box(f, 'oak_dark', (sx * w / 2 - (0.006 if sx > 0 else 0.0) - 0.0, 0.03, -d / 2), (sx * w / 2 + (0.0 if sx > 0 else 0.006), h + 0.012, d / 2), bevel=0.002, grain=1)
    for sz in (-1.0, 1.0):
        box(f, 'oak_dark', (-w / 2, 0.03, sz * d / 2 - (0.006 if sz > 0 else 0.0)), (w / 2, h + 0.012, sz * d / 2 + (0.0 if sz > 0 else 0.006)), bevel=0.002, grain=0)
    if f.detail == 0:
        for k, (px, pz, a) in enumerate(((-0.04, -0.015, 0.3), (0.02, 0.02, 1.2), (0.05, -0.02, 2.4), (-0.015, 0.025, 4.0))):
            ellipsoid(f, 'crow', (px, 0.04, pz), (0.011, 0.007, 0.012), count=8, rows=5)
            for leg in range(8):
                side = -1.0 if leg < 4 else 1.0
                t = (leg % 4 - 1.5) * 0.45 + a
                bar(f, 'crow', (px, 0.041, pz), (px + 0.026 * math.cos(t), 0.04, pz + side * 0.022), 0.0016, 0.0016)
    f.quad('glass_glint', (-w / 2 + 0.006, h + 0.011, d / 2 - 0.006), (w / 2 - 0.006, h + 0.011, d / 2 - 0.006), (w / 2 - 0.006, h + 0.011, -d / 2 + 0.006), (-w / 2 + 0.006, h + 0.011, -d / 2 + 0.006))


@item('teeth_dish', (0.15, 0.07, 0.15), 'Dish of teeth and small bones', 15, ('component', 'bone'), 'bone', 'a brass dish of teeth, knucklebones and a few small skulls')
def teeth_dish(f: Frame) -> None:
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.075, 0.03), (0.075, 0.035), (0.0, 0.035)], 12 if f.detail == 0 else 7)
    rng = np.random.default_rng(11)
    for _k in range(14 if f.detail == 0 else 6):
        a, d = rng.uniform(0, 6.28), rng.uniform(0.0, 0.055)
        box(f, 'bone', (d * math.cos(a) - 0.008, 0.03, d * math.sin(a) - 0.008), (d * math.cos(a) + 0.008, 0.042, d * math.sin(a) + 0.008), bevel=0.003)
    sphere(f, 'bone', (0.0, 0.05, 0.0), 0.02, 7)


@item('feather_cup', (0.095, 0.265, 0.1), 'Cup of raven feathers', 14, ('component', 'feather'), 'crow', 'a pewter cup with a fan of long black raven feathers')
def feather_cup(f: Frame) -> None:
    lathe(f, 'pewter', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.04, 0.012), (0.045, 0.07), (0.047, 0.074), (0.04, 0.072), (0.036, 0.012), (0.0, 0.01)], count=14 if f.detail == 0 else 8)
    for k in range(7 if f.detail == 0 else 4):
        a = k * 0.9
        lean = 0.008 + 0.005 * (k % 3)
        c, s_ = math.cos(a), math.sin(a)
        path = [(0.0, 0.06, 0.0), (lean * 0.6 * c, 0.13, lean * 0.6 * s_), (lean * 1.6 * c, 0.2, lean * 1.6 * s_), (lean * 3.0 * c, 0.268 - 0.01 * (k % 2), lean * 3.0 * s_)]
        tube(f, 'crow', path, [0.003, 0.005, 0.0045, 0.0], count=4)
        if f.detail == 0:
            ellipsoid(f, 'ws_feather', (lean * 1.5 * c, 0.19, lean * 1.5 * s_), (0.011, 0.07, 0.0025), count=6, rows=4, axes=np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]]))


@item('bottled_light', (0.07, 0.13, 0.07), 'Bottled light', 160, ('component', 'light', 'rare'), 'glint_amber', 'a wired flask of clear glass with a small pale flame floating in it')
def bottled_light(f: Frame) -> None:
    vessel(f, 0.0, 0.0, 0.0, shape='flask', radius=0.034, height=0.12, glass='vessel_glass_clear', liquid=None, closure='wire')
    flame = [(0.0, 0.0), (0.01, 0.004), (0.015, 0.014), (0.011, 0.026), (0.006, 0.037), (0.0, 0.05)]
    lathe(f, 'light_orb', (0.0, 0.022, 0.0), flame, count=12 if f.detail == 0 else 6)
    if f.detail == 0:
        ellipsoid(f, 'ws_halo_amber', (0.0, 0.05, 0.0), (0.028, 0.04, 0.028), count=12, rows=7)


@item('crystal_cluster', (0.14, 0.16, 0.12), 'Crystal cluster', 70, ('component', 'crystal'), 'crystal_violet', 'a fist of six-sided violet and teal crystals growing from a dark stone')
def crystal_cluster(f: Frame) -> None:
    ellipsoid(f, 'stone_dark', (0.0, 0.016, 0.0), (0.062, 0.02, 0.048), count=10 if f.detail == 0 else 6, rows=5 if f.detail == 0 else 3)
    rng = np.random.default_rng(5)
    for k in range(7):
        x, z = rng.uniform(-0.045, 0.045), rng.uniform(-0.035, 0.035)
        h = rng.uniform(0.07, 0.145)
        lean = (rng.uniform(-0.25, 0.25), 1.0, rng.uniform(-0.25, 0.25))
        r = rng.uniform(0.011, 0.018)
        revolve(f, 'crystal_violet' if k % 3 else 'crystal_teal', (x, 0.025, z), [(r * 0.9, 0.0), (r, h * 0.1), (r, h * 0.78), (r * 0.12, h)], 6, axis=lean, phase=rng.uniform(0.0, 1.0))


@item('seed_sack', (0.22, 0.2, 0.18), 'Sack of strange seeds', 28, ('component', 'seed'), 'sack', 'an open sack of seeds, some of which are moving')
def seed_sack(f: Frame) -> None:
    revolve(f, 'sack', (0.0, 0.0, 0.0), [(0.07, 0.0), (0.1, 0.05), (0.1, 0.12), (0.085, 0.17), (0.09, 0.2), (0.07, 0.2), (0.0, 0.14)], 10 if f.detail == 0 else 6)
    rng = np.random.default_rng(9)
    for _k in range(10 if f.detail == 0 else 4):
        sphere(f, 'glint_green', (rng.uniform(-0.05, 0.05), 0.16 + rng.uniform(0, 0.02), rng.uniform(-0.05, 0.05)), 0.01, 5)


@item('bat_wings', (0.2, 0.03, 0.15), 'Pair of bat wings', 9, ('component', 'bat'), 'fur_dark', 'two folded bat wings tied with thread')
def bat_wings(f: Frame) -> None:
    for sz in (-1.0, 1.0):
        box(f, 'fur_dark', (-0.1, 0.0, sz * 0.035 - 0.03), (0.1, 0.012, sz * 0.035 + 0.03), bevel=0.003)
        bar(f, 'bone', (-0.1, 0.012, sz * 0.035), (0.1, 0.014, sz * 0.05), 0.006, 0.006)
    box(f, 'rope_silk', (-0.01, 0.0, -0.075), (0.01, 0.03, 0.075))


@item('toad_jar', (0.115, 0.14, 0.115), 'Jar with something moving', 65, ('component', 'live', 'unknown'), 'glass_clear', 'a wide jar of pale murk with a toad-coloured thing in it that is never quite where it was')
def toad_jar(f: Frame) -> None:
    vessel(f, 0.0, 0.0, 0.0, shape='squat', radius=0.056, height=0.125, glass='vessel_glass_clear', liquid='murk_pale', fill=0.88, closure='wax', seal='seal_green', label='label_neat')
    n, rows = (12, 8) if f.detail == 0 else (6, 4)
    ellipsoid(f, 'ws_toad', (0.0, 0.05, 0.0), (0.03, 0.022, 0.026), count=n, rows=rows)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            tube(f, 'ws_toad', [(sx * 0.022, 0.046, 0.01), (sx * 0.038, 0.04, 0.022), (sx * 0.044, 0.032, 0.01)], 0.006, count=5)
            ellipsoid(f, 'ws_toad', (sx * 0.012, 0.068, 0.014), (0.007, 0.006, 0.007), count=6, rows=4)


@item('skull_candle', (0.12, 0.22, 0.12), 'Skull candle', 20, ('candle', 'skull'), 'bone', 'a small skull with a green candle melted into it')
def skull_candle(f: Frame) -> None:
    sphere(f, 'bone', (0.0, 0.05, 0.0), 0.05, 10, squash=0.95)
    box(f, 'bone', (-0.03, 0.0, -0.02), (0.03, 0.03, 0.045), bevel=0.006)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            sphere(f, 'plain_dark', (sx * 0.02, 0.06, 0.042), 0.013, 6)
    revolve(f, 'wax_green', (0.0, 0.085, 0.0), [(0.022, 0.0), (0.022, 0.12), (0.0, 0.122)], 8 if f.detail == 0 else 5)
    if f.detail == 0:
        revolve(f, 'flame_green', (0.0, 0.207, 0.0), [(0.0, 0.0), (0.008, 0.005), (0.011, 0.016), (0.006, 0.03), (0.0, 0.045)], 6)


@item('candle_violet', (0.05, 0.14, 0.05), 'Violet candle', 4, ('candle',), 'wax_violet', 'a candle that burns violet')
def candle_violet(f: Frame) -> None:
    revolve(f, 'wax_violet', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.022, 0.0), (0.02, 0.1), (0.0, 0.102)], 8 if f.detail == 0 else 5)
    if f.detail == 0:
        revolve(f, 'flame_violet', (0.0, 0.1, 0.0), [(0.0, 0.0), (0.008, 0.005), (0.011, 0.016), (0.006, 0.03), (0.0, 0.045)], 6)


@item('mortar_pestle', (0.16, 0.12, 0.16), 'Mortar and pestle', 30, ('tool',), 'stone_dark', 'a black stone mortar with a stained pestle')
def mortar_pestle(f: Frame) -> None:
    revolve(f, 'stone_dark', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.075, 0.03), (0.08, 0.075), (0.065, 0.075), (0.05, 0.03), (0.0, 0.025)], 12 if f.detail == 0 else 7)
    bar(f, 'stone_dark', (0.0, 0.03, 0.0), (0.03, 0.12, -0.02), 0.026, 0.026)


@item('horn_cup', (0.21, 0.11, 0.065), 'Drinking horn', 40, ('component', 'horn'), 'bone', 'a drinking horn with a brass rim and tip, lying in an oak cradle')
def horn_cup(f: Frame) -> None:
    box(f, 'oak_dark', (-0.09, 0.0, -0.032), (0.09, 0.012, 0.032), bevel=0.003, grain=0)
    for px, top in ((-0.03, 0.05), (0.055, 0.062)):
        box(f, 'oak_dark', (px - 0.008, 0.012, -0.03), (px + 0.008, top - 0.012, -0.012), bevel=0.002, grain=1)
        box(f, 'oak_dark', (px - 0.008, 0.012, 0.012), (px + 0.008, top - 0.012, 0.03), bevel=0.002, grain=1)
    path = [(-0.092, 0.08, 0.0), (-0.05, 0.058, 0.0), (-0.005, 0.047, 0.0), (0.04, 0.051, 0.0), (0.078, 0.068, 0.0), (0.098, 0.098, 0.0)]
    tube(f, 'horn', path, [0.028, 0.024, 0.02, 0.016, 0.011, 0.006], count=12 if f.detail == 0 else 6)
    ring(f, 'brass', (-0.092, 0.08, 0.0), 0.028, 0.004, axis=(1.0, 0.35, 0.0), count=12 if f.detail == 0 else 7, sides=4)
    if f.detail == 0:
        ellipsoid(f, 'brass', (0.099, 0.1, 0.0), (0.007, 0.007, 0.007), count=6, rows=4)


@item('stuffed_raven', (0.16, 0.44, 0.29), 'Stuffed raven', 90, ('creature', 'raven'), 'crow', 'a raven on a turned perch, one glass eye')
def stuffed_raven(f: Frame) -> None:
    box(f, 'oak_dark', (-0.08, 0.0, -0.08), (0.08, 0.02, 0.08), bevel=0.006)
    bar(f, 'oak_dark', (0.0, 0.02, 0.0), (0.0, 0.2, 0.0), 0.025, 0.025)
    bar(f, 'oak_dark', (-0.07, 0.2, 0.0), (0.07, 0.2, 0.0), 0.02, 0.02)
    revolve(f, 'crow', (0.0, 0.22, 0.0), [(0.0, 0.0), (0.045, 0.03), (0.055, 0.1), (0.035, 0.2), (0.0, 0.22)], 9 if f.detail == 0 else 5)
    sphere(f, 'crow', (0.0, 0.4, 0.04), 0.035, 8)
    box(f, 'bone', (-0.012, 0.385, 0.07), (0.012, 0.4, 0.12), bevel=0.003)
    bar(f, 'crow', (0.0, 0.25, -0.03), (0.0, 0.2, -0.17), 0.05, 0.012)
    if f.detail == 0:
        sphere(f, 'glint_amber', (0.028, 0.405, 0.062), 0.009, 5)


@item('herb_bundle', (0.12, 0.35, 0.12), 'Hanging herbs', 3, ('component', 'herb'), 'leaf_dark', 'a bunch of dried herbs hung by a cord')
def herb_bundle(f: Frame) -> None:
    bar(f, 'rope_silk', (0.0, 0.3, 0.0), (0.0, 0.35, 0.0), 0.008, 0.008)
    for k in range(9 if f.detail == 0 else 4):
        a = k * 0.7
        bar(f, 'leaf_dark' if k % 2 else 'hay', (0.0, 0.3, 0.0), (0.05 * math.cos(a), 0.0, 0.05 * math.sin(a)), 0.02, 0.01)
